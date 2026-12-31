//! A stepped crest face is never read above its last knot: the run stops first, under
//! `geometry.same_mesh_crest_above_last_knot`. A flat face keeps the cap row, and a gate face
//! keeps its crest table beside the gate transfer. A gate state outside the graded submerged band
//! stops the states a step takes, not the stages the solver passes through.

use super::*;
use crate::forcing::tests::two_cell_area;
use crate::same_mesh_weir::Overflow;
use crate::same_mesh_weir::dw::tests::{level_on_the_interior_face, low_beds};

/// A one-face connection on the interior face 2 of the two-cell test area (head water in cell 0,
/// tail water in cell 1) whose table ends at the knot `last`.
pub(crate) fn link(last: f32, stepped: bool, gated: bool) -> (SameMeshLink, FlowArea) {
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
        gates: Vec::new(),
    };
    let gate = gated.then(|| Gate {
        width: 7.0,
        height: 15.0,
        invert: 100.0,
        sluice_coefficient: 0.65,
        orifice_coefficient: 0.8,
        weir_coefficient: 3.0,
        broad_crested: true,
        two_g: 2.0 * 32.174,
        openings: vec![Opening {
            face: 2,
            headwater_cell: 0,
            tailwater_cell: 1,
        }],
        schedule: Series::constant(2.0),
    });
    let link = SameMeshLink {
        layout,
        gate: gate.map(Arc::new),
        outlet: None,
        culvert: None,
        equation_overflow: None,
        user_curve: None,
        crest: vec![CrestRange { last, stepped }],
        zero_initial_weir_flow: false,
        weir_low_station: f32::NAN,
        extends_above_last_knot: false,
        reads: Mutex::default(),
        drowned: Mutex::default(),
        breach: None,
    };
    (link, two_cell_area())
}

/// [`link`] with a level weir-equation crest at 100 ft and no gate.
pub(crate) fn weir_link() -> (SameMeshLink, FlowArea) {
    let (mut link, area) = link(101.0, false, false);
    link.equation_overflow = Some(Overflow::Dw(level_on_the_interior_face(100.0, 0.0)));
    (link, area)
}

/// A run says from when a weir-equation crest was drowned, and forgets it at hour 0.
#[test]
fn a_drowned_weir_crest_is_reported_with_the_hour_it_began() {
    let beds = low_beds();
    let step = |link: &SameMeshLink, hour: f32, stage: [f64; 2]| {
        let water = WeirWater {
            stage: &stage,
            start: &stage,
            beds: &beds,
        };
        link.record_submergence(water, hour);
    };
    let (weir, _) = weir_link();
    step(&weir, 0.0, [104.0, 99.0]);
    step(&weir, 1.0, [104.0, 103.7]);
    assert_eq!(weir.drowned_warning(), None);
    for (hour, tail) in [(2.0, 103.9), (3.0, 104.0 - 1e-3), (4.0, 101.0)] {
        step(&weir, hour, [104.0, tail]);
    }
    let warning = weir.drowned_warning().unwrap();
    assert!(warning.contains("from hour 2.0000 "), "{warning}");
    assert!(warning.contains("(at most 1.000)"), "{warning}");
    step(&weir, 0.0, [104.0, 99.0]);
    assert_eq!(weir.drowned_warning(), None);
    // Level water passes no flow and is drowned all the same, except in a film.
    step(&weir, 1.0, [100.005, 100.005]);
    assert_eq!(weir.drowned_warning(), None);
    step(&weir, 2.0, [104.0, 104.0]);
    assert!(weir.drowned_warning().unwrap().contains("(at most 1.000)"));
    // Overflow through the mesh has no submergence.
    let (mesh, _) = link(101.0, false, false);
    step(&mesh, 1.0, [104.0, 103.9]);
    assert_eq!(mesh.drowned_warning(), None);
}

/// A weir-equation crest below a cell bed is refused by name; the rounding of the profile is not.
#[test]
fn a_weir_crest_below_a_cell_bed_is_refused() {
    let raised = |feet| {
        let weir = Overflow::Dw(level_on_the_interior_face(100.0, feet));
        refuse_raised_crest("Levee", &weir)
    };
    assert_eq!(raised(0.004), Ok(()));
    let refusal = raised(2.5).unwrap_err();
    assert!(
        refusal.starts_with("Levee: ") && refusal.contains("2.50 ft"),
        "{refusal}"
    );
}

/// A crest whose overflow the mesh faces carry leaves the step-start active grid alone; one with
/// a gate seeds it.
#[test]
fn only_a_connection_with_outlets_seeds_the_active_grid() {
    let seeds = |gated| -> Vec<usize> { link(101.0, false, gated).0.active_grid_seeds().collect() };
    assert!(seeds(false).is_empty());
    assert_eq!(seeds(true), [0, 1]);
}

#[test]
fn the_opt_in_reads_a_stepped_face_above_its_last_knot() {
    let (mut link, area) = link(101.0, true, false);
    assert!(check(&link, &area, 102.0, 1.0).is_err());
    link.extend_above_last_knot();
    assert_eq!(check(&link, &area, 102.0, 1.0), Ok(()));
}

/// The row above the crest top is the section itself: past the top the area grows by the
/// face's width per foot and the wetted perimeter holds, so R = A/P at any stage there.
#[test]
fn the_section_above_the_crest_top_grows_by_the_face_width() {
    let crest = [[0.0, 650.0], [10.0, 652.0], [30.0, 651.0]];
    let face = clip_profile(&crest, 0.0, 30.0);
    let knots = crest_knots(&crest, 0.0, 30.0).unwrap();
    let table = section_table(&face, &knots, 0.06);
    let (top_area, top_perimeter) = section(&face, 652.0);
    for above in [0.6, 3.0, 40.0] {
        let (h, radius) = crate::htab::face_section(&table, 25.0, 652.0 + above, 1.0);
        let area = top_area + 30.0 * above;
        assert!((h.area / area - 1.0).abs() < 1e-6, "{above}: {}", h.area);
        assert!((h.perimeter / top_perimeter - 1.0).abs() < 1e-6, "{above}");
        assert!(
            (radius / (area / top_perimeter) - 1.0).abs() < 1e-6,
            "{above}: {radius}"
        );
    }
}

/// A 2 ft opening in a level 104 ft crest over 10 ft. Cut to 103 ft, the 0.5 ft knots land on the
/// crest, and above it only the opening conveys; cut to 103.2 ft, they pass it, and the whole face
/// does (derived Chippewa_2D p02 breaches, HEC-RAS 7.0.2).
#[test]
fn crest_at_the_last_knot_adds_nothing_above_it() {
    let at = |bottom: f32, water: f64| {
        let crest = [
            [0.0, 104.0],
            [4.0, 104.0],
            [4.0, bottom],
            [6.0, bottom],
            [6.0, 104.0],
            [10.0, 104.0],
        ];
        let knots = crest_knots(&crest, 0.0, 10.0).unwrap();
        let table = section_table(&clip_profile(&crest, 0.0, 10.0), &knots, 0.06);
        let (h, _) = crate::htab::face_section(&table, 10.0, water, 1.0);
        (*knots.last().unwrap(), h.area, h.perimeter)
    };
    let close = |(knot, area, perimeter): (f32, f64, f64), expected: [f64; 3]| {
        let found = [f64::from(knot), area, perimeter];
        let near = found
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(near, "{found:?} {expected:?}");
    };
    close(at(103.0, 105.0), [104.0, 4.0, 4.0]);
    close(at(103.0, 109.0), [104.0, 12.0, 4.0]);
    close(at(103.2, 105.0), [104.2, 11.6, 11.6]);
}

/// Both cells at `stage`: the face reads that stage.
fn check(link: &SameMeshLink, area: &FlowArea, stage: f64, hour: f32) -> Result<(), String> {
    let water = (area, &CellBeds::of(&area.mesh));
    link.check_crest_reads(water, &[stage; 4], hour, &BreachState::default())
}

#[test]
fn the_key_is_stable_and_reported_by_solve() {
    assert_eq!(
        CREST_ABOVE_LAST_KNOT_KEY,
        "geometry.same_mesh_crest_above_last_knot"
    );
    assert!(crate::same_mesh::STOP_KEYS.contains(&CREST_ABOVE_LAST_KNOT_KEY));
}

#[test]
fn a_read_at_or_below_the_last_knot_does_not_stop() {
    let (link, area) = link(101.0, true, false);
    for stage in [99.0, 100.2, 100.9, 101.0] {
        assert_eq!(check(&link, &area, stage, 3.0), Ok(()), "{stage}");
    }
}

#[test]
fn a_stepped_face_read_above_its_last_knot_stops_with_the_key() {
    let (link, area) = link(101.0, true, false);
    let stop = check(&link, &area, 102.0, 12.5).unwrap_err();
    assert_eq!(
        stop,
        "geometry.same_mesh_crest_above_last_knot: BaldEagleCr Sayers Dam: the crest table of \
         mesh face 2 would be read 1.0000 ft above its last knot (101.00000 ft) in the step \
         starting 12.5000 h after the simulation start (0 in a warm-up step). The section above \
         the last knot has not been compared with HEC-RAS in this kind of plan, so the run stops \
         here and writes no results."
    );
    // Unequal stages: the face reads the upper cell's stage.
    let stages = [101.5, 100.9, 101.5, 100.9];
    let water = (&area, &CellBeds::of(&area.mesh));
    let stop = link
        .check_crest_reads(water, &stages, 0.0, &BreachState::default())
        .unwrap_err();
    assert!(stop.contains("would be read 0.5000 ft above"), "{stop}");
}

/// BaldEagle N1 and p06's Sayers Dam: the crest range 657 to 683 ft gives a stepped face the last
/// knot 683.00098 ft. The retained 7.0.2 results stay below it (highest headwater or tailwater cell
/// reports 670.63 and 667.07 ft); a stage above it stops the run.
#[test]
fn sayers_dams_stepped_faces_stop_above_the_683_ft_knot() {
    let crest = [
        [-0.08, 683.0],
        [0.0, 683.0],
        [1774.3, 683.0],
        [1774.3, 657.0],
        [2374.3, 657.0],
        [2374.3, 683.0],
        [6823.917, 683.0],
    ];
    let knots = crest_knots(&crest, 1762.955, 1965.452).unwrap();
    let last = knots[knots.len() - 1];
    assert_eq!(last.to_bits(), 683.0_f32.to_bits() + 16);
    let (link, area) = link(last, knots.len() > 1, false);
    for stage in [657.5, 667.0745, 670.6347, f64::from(last)] {
        assert_eq!(check(&link, &area, stage, 1.0), Ok(()), "{stage}");
    }
    let stop = check(&link, &area, 683.002, 1.0).unwrap_err();
    assert!(stop.starts_with(CREST_ABOVE_LAST_KNOT_KEY), "{stop}");
    // A flat face of the same crest has one knot and is not a stepped face.
    let flat = crest_knots(&crest, 1965.452, 2211.492).unwrap();
    assert_eq!(flat.len(), 1);
}

#[test]
fn a_flat_face_keeps_the_cap_row() {
    let (link, area) = link(101.0, false, false);
    assert_eq!(check(&link, &area, 110.0, 1.0), Ok(()));
}

#[test]
fn the_opt_in_zeros_only_the_initial_ungated_segment_flow() {
    let (mut link, area) = link(101.0, false, false);
    let sample = |link: &SameMeshLink, hour| {
        let stage = [104.0, 103.0, 104.0, 103.0];
        let breach = BreachState::default();
        let flow = [0.0, 0.0, 6.0];
        link.result_sample(
            (&area, &CellBeds::of(&area.mesh)),
            [&stage; 2],
            &stage,
            &stage,
            &flow,
            hour,
            &[],
            &breach,
            &|_| 0.0,
        )
        .unwrap()
        .segment_flows
    };
    let reference = sample(&link, 0.0);
    assert_eq!(reference[0].abs(), 6.0);
    link.zero_initial_weir_flow = true;
    assert_eq!(sample(&link, 0.0), [0.0, 0.0]);
    assert_eq!(sample(&link, -0.0), [0.0, 0.0]);
    assert_eq!(sample(&link, 1.0), reference);
}

fn outlet(link: &SameMeshLink, area: &FlowArea, stage: &[f64]) -> Transfer {
    let water = WeirWater {
        stage,
        start: stage,
        beds: &CellBeds::of(&area.mesh),
    };
    link.outlet_transfers(area, water, 1.0).unwrap()[0]
}

#[test]
fn a_stepped_gate_face_keeps_its_crest_table_and_is_checked() {
    let (link, area) = link(101.0, true, true);
    // The gate face keeps its crest flux beside the gate transfer, so its table is read above
    // the last knot like any other stepped face.
    let stop = check(&link, &area, 110.0, 1.0).unwrap_err();
    assert!(stop.starts_with(CREST_ABOVE_LAST_KNOT_KEY), "{stop}");
    let transfer = outlet(&link, &area, &[105.0, 100.0, 105.0, 100.0]);
    assert!(matches!(
        transfer.mode,
        TransferMode::AddBetweenCells { cells } if cells == area.mesh.faces[transfer.face].cells
    ));
}

#[test]
fn the_graded_submerged_band_runs_and_states_beyond_it_stop() {
    let (link, area) = link(101.0, true, true);
    // Head 5 ft and tail 4 ft above the 100 ft invert with a 2 ft opening: submergence 0.8.
    let submerged = [105.0, 104.0, 105.0, 104.0];
    let free = [105.0, 100.0, 105.0, 100.0];
    let evaluate = |stage: &[f64]| outlet(&link, &area, stage);
    let [low, high] = [evaluate(&submerged), evaluate(&free)];
    assert!(low.discharge > 0.0 && low.discharge < high.discharge);
    assert_eq!((low.face, low.cell, low.sign), (2, 0, 1.0));
    assert_eq!(link.check_gate_state(&free, 1.0), Ok(()));
    assert_eq!(link.check_gate_state(&submerged, 1.0), Ok(()));
    // At 0.9 of the head water, and with the tail water above it, the run stops.
    for stage in [[105.0, 104.5, 105.0, 104.5], [104.0, 105.0, 104.0, 105.0]] {
        let stop = link.check_gate_state(&stage, 1.0).unwrap_err();
        assert!(stop.starts_with(GATE_RANGE_KEY), "{stop}");
        assert!(stop.contains("is submerged"), "{stop}");
    }
    // Tail water above the head water: the flow leaves the tail water cell.
    let reverse = evaluate(&[100.0, 105.0, 100.0, 105.0]);
    assert_eq!((reverse.cell, reverse.sign), (1, -1.0));
    assert_eq!(reverse.discharge, high.discharge);
}

#[test]
fn a_gate_holds_its_flow_without_a_tangent_at_every_head() {
    let (link, area) = link(101.0, true, true);
    // Weir flow through the 2 ft opening (head 1.5 ft), the band (2.2 ft), and free and submerged
    // flow under the gate (5 ft).
    for (head, tail) in [(101.5, 99.0), (102.2, 99.0), (105.0, 99.0), (105.0, 104.0)] {
        let t = outlet(&link, &area, &[head, tail, head, tail]);
        assert!(t.discharge > 0.0, "{head}");
        assert_eq!(t.slope, 0.0, "{head}");
    }
}
