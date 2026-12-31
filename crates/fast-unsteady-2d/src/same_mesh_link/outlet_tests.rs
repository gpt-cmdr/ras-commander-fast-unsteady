//! An outlet rating curve beside a gate group whose openings lie in two face intervals, on rows of
//! a one-core HEC-RAS 7.0.2 result (elevations less a constant). The curve lifts the tail water
//! above the head water, so the gates run in reverse and submerged while it flows forward.

use super::*;
use crate::forcing::tests::two_cell_area;
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use crate::same_mesh_layout::{SameMeshGate, SameMeshOpening};
use crate::same_mesh_outlet::CurveRecord;

/// Native values of one output row.
struct Row {
    headwater: [f64; 2],
    tailwater: [f64; 2],
    curve: f32,
    gate: f32,
    area: f32,
    submergence: f32,
    segments: [f32; 2],
}

const ROWS: [Row; 3] = [
    Row {
        headwater: [101.5576, 101.5467],
        tailwater: [101.57404, 101.68243],
        curve: 135.45898,
        gate: -52.490185,
        area: 2.7344673,
        submergence: 0.88536674,
        segments: [-11.866785, 94.77783],
    },
    Row {
        headwater: [102.03015, 101.78265],
        tailwater: [102.68896, 102.9856],
        curve: 1056.4385,
        gate: -226.48062,
        area: 6.433246,
        submergence: 0.5310507,
        segments: [-74.030426, 904.12354],
    },
    Row {
        headwater: [101.6361, 101.5873],
        tailwater: [102.0334, 102.2063],
        curve: 290.40527,
        gate: -120.836624,
        area: 4.2330046,
        submergence: 0.618963,
        segments: [-40.17753, 209.68501],
    },
];

/// The connection: head water in cells 0 and 1, tail water in cells 2 and 3; three openings in
/// the first interval and five in the second, which also holds the curve's station. The second
/// face runs from tail water to head water.
fn connection() -> (SameMeshLink, FlowArea) {
    let cell = |center, minimum_elevation, faces| Cell {
        center,
        minimum_elevation,
        surface_area: 100.0,
        faces,
    };
    let face = |cells, points, y| Face {
        cells,
        points,
        unit_normal: [0.0, y],
        length: 10.0,
        minimum_elevation: 105.0,
    };
    let oriented = |face, orientation| OrientedFace { face, orientation };
    let mesh = Mesh::with_edge_vectors(
        vec![
            cell([5.0, 5.0], 99.8869, 0..1),
            cell([15.0, 5.0], 99.8828, 1..2),
            cell([5.0, 15.0], 99.3764, 2..3),
            cell([15.0, 15.0], 99.3764, 3..4),
        ],
        vec![face([0, 2], [0, 1], 1.0), face([3, 1], [2, 1], -1.0)],
        vec![[0.0, 10.0], [10.0, 10.0], [20.0, 10.0]],
        4,
        vec![
            oriented(0, 1),
            oriented(1, -1),
            oriented(0, -1),
            oriented(1, 1),
        ],
    );
    let mut area = two_cell_area();
    area.mesh = mesh.into();
    let stations = [36.0, 41.0, 46.0, 51.0, 56.0, 61.0, 67.0, 72.0];
    let interval = |station: f32| usize::from(station > 48.4187);
    let opening = |station: f32| SameMeshOpening {
        name: format!("{station}"),
        station,
        headwater_cell: interval(station),
        tailwater_cell: 2 + interval(station),
    };
    let layout = SameMeshLayout {
        name: "Dam".into(),
        structure: 0,
        area: 0,
        node_pointer: 2,
        face_points: vec![0, 1, 2],
        stations: vec![8.6586, 48.4187, 107.24],
        faces: vec![0, 1],
        headwater_cells: vec![0, 1],
        tailwater_cells: vec![2, 3],
        crest: Vec::new(),
        gates: vec![SameMeshGate {
            name: "Gate #1".into(),
            openings: stations.map(opening).to_vec(),
        }],
    };
    let gate = Gate {
        width: 3.0,
        height: 3.0,
        invert: 100.73,
        sluice_coefficient: 0.6,
        orifice_coefficient: 0.8,
        weir_coefficient: 3.0,
        broad_crested: true,
        two_g: 2.0 * 32.174,
        openings: stations
            .map(|station| Opening {
                face: interval(station),
                headwater_cell: interval(station),
                tailwater_cell: 2 + interval(station),
            })
            .to_vec(),
        schedule: Series::constant(3.0),
    };
    let record = CurveRecord {
        structure: 0,
        station: 53.5,
        by_flow: false,
        curve: vec![[101.5, 0.0], [102.5, 2600.0], [103.0, 4000.0]],
    };
    let flat = CrestRange {
        last: 105.0,
        stepped: false,
    };
    let link = SameMeshLink {
        outlet: Some(Arc::new(OutletCurve::bind(record, &layout))),
        layout,
        gate: Some(Arc::new(gate)),
        culvert: None,
        equation_overflow: None,
        user_curve: None,
        crest: vec![flat; 2],
        zero_initial_weir_flow: false,
        weir_low_station: f32::NAN,
        extends_above_last_knot: false,
        reads: Mutex::default(),
        drowned: Mutex::default(),
        breach: None,
    };
    (link, area)
}

fn stage(row: &Row) -> [f64; 4] {
    let ([a, b], [c, d]) = (row.headwater, row.tailwater);
    [a, b, c, d]
}

fn transfers(link: &SameMeshLink, area: &FlowArea, stage: &[f64]) -> Vec<Transfer> {
    let water = WeirWater {
        stage,
        start: stage,
        beds: &CellBeds::of(&area.mesh),
    };
    link.outlet_transfers(area, water, 1.0).unwrap()
}

fn sample(
    link: &SameMeshLink,
    area: &FlowArea,
    stage: &[f64],
    taken: &[Transfer],
) -> MeshLinkSample {
    let beds = CellBeds::of(&area.mesh);
    let breach = BreachState::default();
    let water = (area, &beds);
    let accepted = [stage; 2];
    link.result_sample(
        water,
        accepted,
        stage,
        stage,
        &[0.0; 2],
        1.0,
        taken,
        &breach,
        &|_| 0.0,
    )
    .unwrap()
}

/// The outlet curve and the reversed, submerged gates follow the native rows. Native's column
/// values are relaxed over the outer iterations, hence the tolerance.
#[test]
fn the_curve_and_the_reversed_gates_follow_the_native_rows() {
    let (link, area) = connection();
    for row in &ROWS {
        let stage = stage(row);
        assert_eq!(link.check_gate_state(&stage, 1.0), Ok(()));
        let taken = transfers(&link, &area, &stage);
        assert_eq!(taken.len(), 9);
        for taken in [&taken[..], &[]] {
            let s = sample(&link, &area, &stage, taken);
            let near = |found: f32, native: f32, tolerance: f32| {
                assert!((found - native).abs() <= tolerance, "{found} {native}");
            };
            near(s.structure[5], row.curve, 0.5);
            near(s.structure[4], row.gate, 0.15);
            near(s.structure[0], row.curve + row.gate, 0.6);
            near(s.gate[0], row.gate, 0.15);
            near(s.gate[4], row.area, 2e-3);
            near(s.gate[5], row.submergence, 1e-3);
            near(s.segment_flows[0], row.segments[0], 0.1);
            near(s.segment_flows[1], row.segments[1], 1.5);
            // The stages are those of the interval that holds the openings' middle, the second.
            let second = [stage[1] as f32, stage[3] as f32];
            assert_eq!([s.structure[2], s.structure[3]], second);
            assert_eq!([s.gate[2], s.gate[3]], second);
        }
    }
}

/// The curve moves water from its own interval's head-water cell to that interval's tail-water
/// cell, against the higher tail water, and is there at zero flow too.
#[test]
fn the_curve_flows_forward_between_its_own_cells() {
    let (link, area) = connection();
    let taken = transfers(&link, &area, &stage(&ROWS[1]));
    let curve = taken[8];
    assert_eq!((curve.face, curve.cell), (1, 1));
    assert_eq!(curve.cells(&area.mesh), [3, 1]);
    assert!(curve.headwater_flow() > 0.0 && curve.sign == -1.0 && curve.slope == 0.0);
    assert!(taken[..8].iter().all(|gate| gate.headwater_flow() < 0.0));
    let low = transfers(&link, &area, &[101.0, 101.0, 100.5, 100.5]);
    assert_eq!((low.len(), low[8].discharge), (9, 0.0));
    // Only the head water at the face point counts, not the tail water.
    let drained = transfers(&link, &area, &[102.03015, 101.78265, 99.0, 99.0]);
    assert_eq!(drained[8].discharge, curve.discharge);
}

/// A curve that has emptied its head-water cell stops the run; a dry cell without its flow does not.
#[test]
fn an_emptied_head_water_cell_stops_the_run() {
    let (link, area) = connection();
    let beds = CellBeds::of(&area.mesh);
    let taken = transfers(&link, &area, &stage(&ROWS[1]));
    let dry = [101.9, beds.levels()[1], 102.6, 102.9];
    let check = |taken: &[Transfer], group, stage: &[f64]| {
        link.check_outlet_source(taken, group, &beds, stage, 2.0)
    };
    assert_eq!(check(&taken, 0, &stage(&ROWS[1])), Ok(()));
    let stop = check(&taken, 0, &dry).unwrap_err();
    assert!(
        stop.starts_with(GATE_RANGE_KEY) && stop.contains("cell 1 "),
        "{stop}"
    );
    // Another connection's transfers, and no flow, leave it alone.
    assert_eq!(check(&taken, 1, &dry), Ok(()));
    let still = transfers(&link, &area, &dry);
    assert_eq!((still[8].discharge, check(&still, 0, &dry)), (0.0, Ok(())));
}

#[test]
fn the_outlet_curve_counts_as_an_outlet_and_adds_its_column() {
    let (mut link, _) = connection();
    assert!(link.output_geometry().outlet_curve);
    assert_eq!(link.gate_faces(), [0, 1]);
    link.gate = None;
    assert!(link.has_outlets() && !link.is_overflow_only());
    assert_eq!(link.gate_faces(), [1]);
    link.outlet = None;
    assert!(!link.has_outlets() && link.is_overflow_only());
    assert!(!link.output_geometry().outlet_curve);
}

/// Weir flow through the opening runs at any submergence and in both directions; above the opening
/// the stop still holds.
#[test]
fn only_a_state_above_the_opening_stops() {
    let (link, _) = connection();
    let at = |head: f64, tail: f64| link.check_gate_state(&[head, head, tail, tail], 1.0);
    for (head, tail) in [(103.7, 103.6), (103.6, 103.7), (101.5, 101.49)] {
        assert_eq!(at(head, tail), Ok(()), "{head} {tail}");
    }
    for (head, tail) in [(104.0, 103.9), (103.9, 104.0)] {
        assert!(at(head, tail).unwrap_err().starts_with(GATE_RANGE_KEY));
    }
}
