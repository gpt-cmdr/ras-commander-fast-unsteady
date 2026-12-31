//! The same-mesh gate law and the gate-table columns against stock BaldEagle p06 (HEC-RAS 7.0.2,
//! one core): Sayers Dam's gate group (width 7 ft, height 15 ft, invert 593 ft, sluice
//! coefficient 0.65, weir coefficient 3.0, two openings, as p06's `Gate Groups/Attributes` row),
//! rows of the one-minute `DSS Hydrograph Output` gate table that fall on the end of a
//! computation step.
//!
//! The value references are free-sluice rows whose step had outer iteration 0. Selecting rows by
//! outer iteration was first proposed as an assumption; the p06 rows confirm it on their
//! own: on all 3161 such rows the free-sluice law at the reported stages
//! is within 1e-6 relative of Gate Flow, and on rows of steps with more outer iterations it is
//! not (up to 2.5e-3). Rows between two steps, the band between weir and sluice flow, and weir
//! rows are not used as value references: no weir step of p06 has outer iteration 0.

use super::*;
use crate::forcing::tests::two_cell_area;
use crate::same_mesh_layout::{SameMeshGate, SameMeshOpening};

/// One native gate-table row: the DSS row index, the reported head-water and tail-water stages,
/// Gate Flow, Gate Area and Gate Submergence.
struct Row {
    row: usize,
    hw: f32,
    tw: f32,
    flow: f32,
    area: f32,
    submergence: f32,
}

/// Free-sluice rows whose step had outer iteration 0, picked by head (40.9 to 66.8 ft: no such row
/// has a lower head) and submergence (the first two have the tail water below the invert).
const SLUICE: [Row; 8] = [
    row(1737, 633.88855, 592.9116, 933.5547, 14.0, 0.0),
    row(1885, 636.4844, 592.9932, 962.7323, 14.0, 0.0),
    row(2782, 647.07715, 593.324, 1073.6082, 14.0, 0.005990971),
    row(2884, 647.88153, 593.3014, 1081.5635, 14.0, 0.0054916763),
    row(3730, 652.9993, 593.3453, 1130.8685, 14.0, 0.005754662),
    row(4945, 658.0002, 593.4447, 1177.0536, 14.0, 0.0068415524),
    row(6947, 659.7843, 593.84314, 1193.0979, 14.0, 0.012624818),
    row(6970, 659.78424, 593.8432, 1193.0975, 14.0, 0.012625744),
];

/// The largest relative difference of the engine's Gate Flow from the native observed for each
/// row of [`SLUICE`], in order (Linux, Rust `powf`).
const FLOW_BOUND: [f64; 8] = [
    7.2e-7, 7.0e-7, 8.0e-7, 8.0e-7, 7.6e-7, 7.3e-7, 7.2e-7, 7.2e-7,
];

/// The last dry row: the head water is below the invert.
const DRY: Row = row(169, 592.9911, 585.3519, 0.0, 0.0, 0.0);

/// The row of largest stage submergence, (TW - invert) / (HW - invert) = 0.0252 (DSS row 652).
/// Native reports 313.1801 cfs of free gate flow there. Its step had outer iteration 2, so it is
/// not a value reference.
const MOST_SUBMERGED: [f32; 2] = [597.60114, 593.11584];

const fn row(row: usize, hw: f32, tw: f32, flow: f32, area: f32, submergence: f32) -> Row {
    Row {
        row,
        hw,
        tw,
        flow,
        area,
        submergence,
    }
}

/// Sayers Dam as a one-face connection of the two-cell test area: both openings on face 2, head
/// water in cell 0 and tail water in cell 1 (the two openings share their stages in these rows).
fn sayers() -> (SameMeshLink, FlowArea) {
    let opening = |name: &str| SameMeshOpening {
        name: name.into(),
        station: 5.0,
        headwater_cell: 0,
        tailwater_cell: 1,
    };
    let layout = SameMeshLayout {
        name: "BaldEagleCr Sayers Dam".into(),
        structure: 0,
        area: 0,
        node_pointer: 0,
        face_points: vec![2, 3],
        stations: vec![0.0, 10.0],
        faces: vec![2],
        headwater_cells: vec![0],
        tailwater_cells: vec![1],
        crest: Vec::new(),
        gates: vec![SameMeshGate {
            name: "Gate #1".into(),
            openings: vec![opening("1"), opening("2")],
        }],
    };
    let gate = Gate {
        width: 7.0,
        height: 15.0,
        invert: 593.0,
        sluice_coefficient: 0.65,
        orifice_coefficient: 0.8,
        weir_coefficient: 3.0,
        broad_crested: true,
        two_g: 2.0 * 32.174,
        openings: vec![
            Opening {
                face: 2,
                headwater_cell: 0,
                tailwater_cell: 1,
            };
            2
        ],
        schedule: Series::constant(2.0),
    };
    let link = SameMeshLink {
        layout,
        gate: Some(Arc::new(gate)),
        outlet: None,
        culvert: None,
        equation_overflow: None,
        user_curve: None,
        crest: vec![CrestRange {
            last: 0.0,
            stepped: false,
        }],
        zero_initial_weir_flow: false,
        weir_low_station: f32::NAN,
        extends_above_last_knot: false,
        reads: Mutex::default(),
        drowned: Mutex::default(),
        breach: None,
    };
    (link, two_cell_area())
}

/// The gate-table row the engine writes when the law was evaluated at the accepted stages:
/// Gate Flow, Gate Opening, Stage HW, Stage TW, Gate Area, Gate Submergence.
fn gate_row(link: &SameMeshLink, area: &FlowArea, hw: f32, tw: f32) -> [f32; 6] {
    let stage = [hw, tw, hw, tw].map(f64::from);
    let breach = BreachState::default();
    link.result_sample(
        (area, &crate::cell_beds::CellBeds::of(&area.mesh)),
        [&stage; 2],
        &stage,
        &stage,
        &[0.0; 3],
        0.0,
        &[],
        &breach,
        &|_| 0.0,
    )
    .unwrap()
    .gate
}

/// Gate Flow of the two openings is the free-sluice law at the reported stages.
#[test]
fn free_sluice_gate_flow_matches_the_outer_iteration_zero_rows() {
    let (link, area) = sayers();
    let gate = link.gate.as_ref().unwrap();
    for (r, bound) in SLUICE.iter().zip(FLOW_BOUND) {
        let flow = gate_row(&link, &area, r.hw, r.tw)[0];
        let law = gate.discharge(2.0, r.hw - 593.0, r.tw - 593.0).unwrap();
        assert_eq!(flow.to_bits(), (2.0 * law).to_bits(), "row {}", r.row);
        let rel = (f64::from(flow) - f64::from(r.flow)) / f64::from(r.flow);
        assert!(
            rel.abs() <= bound,
            "row {}: {rel:e} against {bound:e}",
            r.row
        );
    }
}

/// Gate Opening and the two stages are the gate table's second to fourth columns.
#[test]
fn gate_table_columns_follow_the_native_order() {
    let (link, area) = sayers();
    for r in SLUICE.iter().chain([&DRY]) {
        let [_, opening, hw, tw, _, _] = gate_row(&link, &area, r.hw, r.tw);
        assert_eq!(opening, 2.0, "row {}", r.row);
        assert_eq!(hw.to_bits(), r.hw.to_bits(), "row {}", r.row);
        assert_eq!(tw.to_bits(), r.tw.to_bits(), "row {}", r.row);
    }
}

/// Gate Area is the area of one opening: width times the head, up to the opening.
#[test]
fn gate_area_is_one_opening() {
    let (link, area) = sayers();
    for r in SLUICE.iter().chain([&DRY]) {
        let open_area = gate_row(&link, &area, r.hw, r.tw)[4];
        assert_eq!(open_area.to_bits(), r.area.to_bits(), "row {}", r.row);
    }
}

/// Gate Submergence is (TW - invert) / (HW - invert) with the tail water above the invert, else 0.
#[test]
fn gate_submergence_is_tail_over_head_above_the_invert() {
    let (link, area) = sayers();
    for r in SLUICE.iter().chain([&DRY]) {
        let submergence = gate_row(&link, &area, r.hw, r.tw)[5];
        assert_eq!(
            submergence.to_bits(),
            r.submergence.to_bits(),
            "row {}",
            r.row
        );
    }
}

/// A dry row reports no gate flow.
#[test]
fn dry_row_reports_no_gate_flow() {
    let (link, area) = sayers();
    let flow = gate_row(&link, &area, DRY.hw, DRY.tw)[0];
    assert_eq!(flow.to_bits(), DRY.flow.to_bits());
}

/// At p06's largest submergence the law stays in the free range, as native's gate flow does.
#[test]
fn most_submerged_row_stays_free() {
    let (link, _) = sayers();
    let gate = link.gate.as_ref().unwrap();
    let [hw, tw] = MOST_SUBMERGED;
    let q = gate.discharge(2.0, hw - 593.0, tw - 593.0);
    assert!(q.is_some_and(|q| q > 0.0), "{q:?}");
}
