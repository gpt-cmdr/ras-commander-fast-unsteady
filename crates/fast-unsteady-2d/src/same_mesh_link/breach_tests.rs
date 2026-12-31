//! A breach of the one-face connection of `crest_stop_tests`, with and without a gate.

use super::crest_stop_tests::link;
use super::*;
use crate::breach::tests::small_breach;
use crate::dw::InteriorFlux;

/// The time step (s). `small_breach` forms in an hour and grows 5 ft in it, so its pipe reaches
/// 103.5 ft in the first step, below the crest, and the crest in the second.
const STEP: f64 = 1800.0;

/// The connection under a level crest at 104 ft that `small_breach` opens.
fn breached(gated: bool) -> (SameMeshLink, FlowArea) {
    let (mut link, area) = link(104.0, false, gated);
    link.layout.crest = vec![[0.0, 104.0], [10.0, 104.0]];
    link.breach = Some(Arc::new(
        LinkBreach::new(small_breach(), &link.layout, f32::NAN).unwrap(),
    ));
    (link, area)
}

/// Head water above the trigger in cell 0, tail water in cell 1.
const STAGE: [f64; 4] = [106.0, 101.5, 106.0, 101.5];

/// The tail water above the head water.
const REVERSED: [f64; 4] = [101.5, 106.0, 101.5, 106.0];

/// The transfers of a piping step, and its output row.
fn piping_step(gated: bool) -> (Vec<Transfer>, MeshLinkSample) {
    piping_step_at(gated, 1.0, &STAGE)
}

/// [`piping_step`] in a step that ends at `end` and moves `fraction` of the connection's flow.
fn piping_step_at(gated: bool, fraction: f32, end: &[f64; 4]) -> (Vec<Transfer>, MeshLinkSample) {
    let (link, area) = breached(gated);
    let beds = CellBeds::of(&area.mesh);
    let mut states = [BreachState::default()];
    link.begin_breach_step(&mut states[0], (&area, &beds), &STAGE, [STEP, 2.0 * STEP])
        .unwrap();
    assert!(states[0].piping());
    let transfers = StructureFlux {
        links: &[&link],
        breaches: &states,
        area: &area,
        beds: &beds,
        start: &STAGE,
        before: &STAGE,
        hour: 1.0,
        last: Default::default(),
        tolerance: None,
        applied: Default::default(),
        entered: Default::default(),
        last_read_start: Default::default(),
        fraction,
    }
    .evaluate(end)
    .unwrap();
    let sample = link
        .result_sample(
            (&area, &beds),
            [end; 2],
            end,
            end,
            &[0.0; 3],
            1.0,
            &transfers,
            &states[0],
            &|_| 0.0,
        )
        .unwrap();
    (transfers, sample)
}

#[test]
fn the_pipe_beside_a_gate_moves_water_between_the_cells() {
    let (transfers, sample) = piping_step(true);
    let [gate, pipe] = transfers.as_slice() else {
        panic!("{transfers:?}");
    };
    let breach_flow = sample.breach.unwrap().values[6];
    assert!(breach_flow > 0.0);
    assert_eq!(pipe.headwater_flow(), breach_flow);
    assert_eq!(
        sample.segment_flows[0],
        gate.headwater_flow() + pipe.headwater_flow()
    );
}

/// A combined warm-up step moves part of the flow, and its settled test sees that part.
#[test]
fn a_warm_up_step_moves_part_of_the_flow_the_law_gives() {
    let (whole, _) = piping_step(true);
    let (part, _) = piping_step_at(true, 0.25, &STAGE);
    assert_eq!(whole.len(), part.len());
    for (whole, part) in whole.iter().zip(&part) {
        assert_eq!(part.headwater_flow(), 0.25 * whole.headwater_flow());
        assert_eq!(part.slope, 0.25 * whole.slope);
        assert_eq!(part.evaluated, 0.25 * whole.evaluated);
    }
}

#[test]
fn the_pipe_of_an_ungated_connection_is_reported_but_moves_no_water() {
    let (transfers, sample) = piping_step(false);
    assert!(transfers.is_empty(), "{transfers:?}");
    let breach_flow = sample.breach.unwrap().values[6];
    assert!(breach_flow > 0.0);
    let [total, weir, ..] = sample.structure;
    assert_eq!(
        [total, weir, sample.segment_flows[0]],
        [breach_flow, 0.0, breach_flow]
    );
}

/// Where the tail water rises above the head water the pipe flows back: beside a gate it takes the
/// water from the tail-water cell, and without one it is reported and moves nothing.
#[test]
fn the_pipe_flows_back_under_a_higher_tail_water() {
    let (transfers, sample) = piping_step_at(true, 1.0, &REVERSED);
    let pipe = transfers.last().unwrap();
    let breach_flow = sample.breach.unwrap().values[6];
    assert!(breach_flow < 0.0);
    assert_eq!(pipe.headwater_flow(), breach_flow);

    let (transfers, sample) = piping_step_at(false, 1.0, &REVERSED);
    assert!(transfers.is_empty(), "{transfers:?}");
    assert_eq!(sample.breach.unwrap().values[6], breach_flow);
    assert_eq!(sample.structure[0], breach_flow);
    assert_eq!(sample.segment_flows[0], breach_flow);
}

/// A face is read above its last knot without a stop once the breach has cut it, not before.
#[test]
fn a_face_the_breach_has_cut_does_not_stop_above_its_last_knot() {
    let (mut link, area) = breached(false);
    link.crest[0].stepped = true;
    let beds = CellBeds::of(&area.mesh);
    let mut state = BreachState::default();
    let mut stops = [1.0, 2.0, 3.0].map(|step| step * STEP).map(|start| {
        link.begin_breach_step(&mut state, (&area, &beds), &STAGE, [start, start + STEP])
            .unwrap();
        link.check_crest_reads((&area, &beds), &STAGE, 1.0, &state)
            .is_err()
    });
    assert_eq!(stops, [true, true, false]);
    // A face beside the cut keeps the stop.
    link.crest.push(link.crest[0]);
    link.layout.faces.push(2);
    stops[2] = link
        .check_crest_reads((&area, &beds), &STAGE, 1.0, &state)
        .is_err();
    assert_eq!(stops, [true; 3]);
}

/// In the step in which the pipe collapses the breach reports its face as the step read it,
/// uncut: HEC-RAS 7.0.2 reports 68.56 cfs over 1,174.08 ft2 there on derived Chippewa_2D p02, the
/// whole face's velocity times its area.
#[test]
fn the_collapse_step_reports_the_uncut_face() {
    let (link, area) = breached(false);
    let beds = CellBeds::of(&area.mesh);
    let mut state = BreachState::default();
    for start in [STEP, 2.0 * STEP] {
        link.begin_breach_step(&mut state, (&area, &beds), &STAGE, [start, start + STEP])
            .unwrap();
    }
    assert!(!state.piping() && state.cut_faces().next().is_none());
    let sample = link
        .result_sample(
            (&area, &beds),
            [&STAGE; 2],
            &STAGE,
            &STAGE,
            &[0.0, 0.0, 21.0],
            2.0,
            &[],
            &state,
            &|_| 7.0,
        )
        .unwrap();
    assert_eq!(sample.breach.unwrap().values[6..9], [21.0, 3.0, 7.0]);
}

/// The opening a step ends with is cut into the crest for the next one, and is known before it
/// so that the volume of the step's output counts the lowered beds.
#[test]
fn the_crest_is_cut_one_step_after_the_opening() {
    let (link, area) = breached(false);
    let beds = CellBeds::of(&area.mesh);
    let mut state = BreachState::default();
    let mut step = |start: f64| {
        link.begin_breach_step(&mut state, (&area, &beds), &STAGE, [start, start + STEP])
            .unwrap();
        let read = state.cut_faces().map(|cut| (cut.face, cut.invert()));
        let next = state.new_cut().collect::<Vec<_>>();
        (state.piping(), read.collect::<Vec<_>>(), next)
    };
    assert_eq!(step(STEP), (true, vec![], vec![]));
    let opening = vec![(2, 99.0)];
    assert_eq!(step(2.0 * STEP), (false, vec![], opening.clone()));
    assert_eq!(step(3.0 * STEP), (false, opening, vec![]));
}

/// The breach starts at the higher of the two waters beside it, also where that is the tail
/// water, and its pipe opens where its top reaches that water. No breach starts in the first step.
/// Derived BaldEagle p03 with the sides of the dam changed over (HEC-RAS 7.0.2): the head water
/// stood at 589.3 ft, below the trigger of 589.35 ft, and the pool at 593.5 ft. The breach started
/// in the second step, and its pipe stayed one up to a top of 592.03 ft, over the head water.
#[test]
fn the_higher_water_starts_the_breach_and_opens_the_pipe() {
    let (link, area) = breached(false);
    let beds = CellBeds::of(&area.mesh);
    let mut state = BreachState::default();
    let mut step = |start: f64| {
        link.begin_breach_step(&mut state, (&area, &beds), &REVERSED, [start, start + STEP])
            .unwrap();
        (state.started_at(), state.piping())
    };
    assert_eq!(step(0.0), (None, false));
    // The top at 103.5 ft stands over the head water at 101.5 ft.
    assert_eq!(step(STEP), (Some(STEP), true));
    assert_eq!(step(2.0 * STEP), (Some(STEP), false));
}

/// A pipe beside a gate may draw from a wet cell on either side, not from a dry one, unless the
/// pipe lies above the water. Without a gate it moves no water, and the run goes on either way.
#[test]
fn a_gated_pipe_does_not_draw_from_a_dry_cell() {
    let ends_well = |gated: bool, end: fn([f64; 2]) -> [f64; 2]| {
        let (link, area) = breached(gated);
        let beds = CellBeds::of(&area.mesh);
        let mut state = BreachState::default();
        link.begin_breach_step(&mut state, (&area, &beds), &STAGE, [STEP, 2.0 * STEP])
            .unwrap();
        assert!(state.piping());
        let end = end([beds.levels()[0], beds.levels()[1]]);
        link.check_breach(&state, &beds, &end).is_ok()
    };
    let wet: [fn([f64; 2]) -> [f64; 2]; 2] = [|_| [106.0, 101.5], |_| [101.5, 106.0]];
    let dry: [fn([f64; 2]) -> [f64; 2]; 2] =
        [|bed| [bed[0], bed[0] - 1.0], |bed| [bed[1] - 1.0, bed[1]]];
    assert_eq!(wet.map(|end| ends_well(true, end)), [true; 2]);
    assert_eq!(dry.map(|end| ends_well(true, end)), [false; 2]);
    assert_eq!(dry.map(|end| ends_well(false, end)), [true; 2]);
}
