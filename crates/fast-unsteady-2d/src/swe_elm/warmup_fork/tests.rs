use super::*;
use crate::swe_elm::step::StepControls;
use crate::swe_elm::test_strip::{CELLS, EAST, Plan, WEST, strip};

const STEPS: usize = 12;

fn transition() -> Transition {
    Transition {
        steps: STEPS,
        step_seconds: 2.0,
        ramp_hours: 0.002,
        stage_tolerance: 1e-7,
        volume_tolerance: 1e-7,
        maximum_sweeps: 20,
    }
}

/// An inflow on the west wall that starts at `flow[0]` cfs and reaches `flow[1]` after half a
/// minute, over a held stage on the east wall.
fn storm(flow: [f32; 2]) -> [BoundaryLine; 2] {
    let face = |index| {
        vec![BoundaryFace {
            index,
            fraction: 1.0,
        }]
    };
    [
        BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0 / 120.0], flow.to_vec()),
                energy_slope: 0.001,
            },
            faces: face(WEST),
        },
        BoundaryLine {
            name: "Outlet".into(),
            kind: BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![2.0, 2.0]),
                use_initial_stage: true,
            },
            faces: face(EAST),
        },
    ]
}

fn step(engine: &mut SweElm<'_>, seconds: f64, ramp: Option<f32>) -> Result<AreaIteration, String> {
    let t = transition();
    let controls = StepControls {
        seconds: t.step_seconds,
        stage_tolerance: t.stage_tolerance,
        volume_tolerance: t.volume_tolerance,
        maximum_sweeps: t.maximum_sweeps,
    };
    Ok(engine.step(seconds, ramp, controls)?.diagnostic)
}

fn warm_step(engine: &mut SweElm<'_>, k: usize) -> Result<AreaIteration, String> {
    let t = transition();
    let weight = k as f32 * (t.step_seconds / 3600.0) as f32 / t.ramp_hours;
    step(engine, 0.0, Some(weight.min(1.0)))
}

/// The part of the record these tests vary: the transition and the boundary lines.
fn manifest(transition: Transition, lines: &[BoundaryLine]) -> Manifest {
    let mut out = Writer::default();
    transition.write(&mut out);
    write_lines(lines, &mut out);
    Manifest {
        record: out.0,
        steps: transition.steps,
    }
}

fn warmed(plan: &Plan, lines: &[BoundaryLine], steps: usize) -> Snapshot {
    let area = strip();
    let mut engine = plan.engine_with(&area, lines);
    engine.track_face_outputs();
    let mut diagnostic = AreaIteration::default();
    for k in 1..=steps {
        diagnostic = warm_step(&mut engine, k).unwrap();
    }
    Snapshot::take(manifest(transition(), lines), steps, diagnostic, &engine)
}

/// Storms that differ after model start continue from one warm-up exactly as from their own,
/// step by step and in every value the next step or the output reads.
#[test]
fn forked_storms_follow_their_own_runs_bitwise() {
    let (plan, area) = (Plan::new("fork-bitwise"), strip());
    let first = storm([8.0, 20.0]);
    let snapshot = warmed(&plan, &first, STEPS);
    let mut ends = Vec::new();
    for later in [20.0, 60.0, 0.0] {
        let lines = storm([8.0, later]);
        let [mut alone, mut forked] = [(); 2].map(|()| {
            let mut engine = plan.engine_with(&area, &lines);
            engine.track_face_outputs();
            engine
        });
        let start = alone.warm_state().encode();
        let mut own = AreaIteration::default();
        for k in 1..=STEPS {
            own = warm_step(&mut alone, k).unwrap();
        }
        let taken = snapshot
            .adopt(&manifest(transition(), &lines), &mut forked)
            .unwrap();
        assert_eq!(format!("{own:?}"), format!("{taken:?}"));
        assert_ne!(
            start,
            alone.warm_state().encode(),
            "the warm-up moves water"
        );
        assert_eq!(alone.warm_state().encode(), forked.warm_state().encode());
        for k in 1..=25 {
            let seconds = 2.0 * f64::from(k);
            let a = step(&mut alone, seconds, None).unwrap();
            let b = step(&mut forked, seconds, None).unwrap();
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "step {k}");
            assert_eq!(
                alone.warm_state().encode(),
                forked.warm_state().encode(),
                "step {k} towards {later} cfs"
            );
        }
        ends.push(alone.state().stage[..CELLS].to_vec());
    }
    assert!(
        ends[0] != ends[1] && ends[1] != ends[2],
        "the storms differ"
    );
}

#[test]
fn the_record_tells_every_warm_up_input_apart_and_no_later_forcing() {
    let base = manifest(transition(), &storm([8.0, 20.0]));
    assert_eq!(base, manifest(transition(), &storm([8.0, 60.0])));

    let t = transition();
    let transitions = [
        Transition {
            steps: STEPS + 1,
            ..t
        },
        Transition {
            steps: STEPS - 1,
            ..t
        },
        Transition {
            step_seconds: 2.0_f64.next_up(),
            ..t
        },
        Transition {
            ramp_hours: t.ramp_hours.next_up(),
            ..t
        },
        Transition {
            stage_tolerance: 1e-6,
            ..t
        },
        Transition {
            volume_tolerance: 1e-6,
            ..t
        },
        Transition {
            maximum_sweeps: 21,
            ..t
        },
    ];
    let mut others: Vec<Manifest> = transitions
        .into_iter()
        .map(|t| manifest(t, &storm([8.0, 20.0])))
        .collect();
    let mut lines = [(); 6].map(|()| storm([8.0, 20.0]));
    lines[0] = storm([8.0_f32.next_up(), 20.0]);
    lines[1][0].faces[0].fraction = 0.5;
    lines[2][0].faces[0].index = 0;
    lines[3].swap(0, 1);
    if let BoundaryKind::Stage {
        use_initial_stage, ..
    } = &mut lines[4][1].kind
    {
        *use_initial_stage = false;
    }
    if let BoundaryKind::Flow { energy_slope, .. } = &mut lines[5][0].kind {
        *energy_slope = 0.002;
    }
    others.extend(lines.iter().map(|lines| manifest(t, lines)));
    for (k, other) in others.iter().enumerate() {
        assert_ne!(base, *other, "change {k}");
        assert_ne!(base.key(), other.key(), "change {k}");
    }
}

/// A snapshot one step off, of another warm-up, damaged, or of other outputs is refused, and the
/// engine stays as it was.
#[test]
fn a_snapshot_that_does_not_fit_is_refused() {
    let (plan, area, lines) = (Plan::new("fork-guard"), strip(), storm([8.0, 20.0]));
    let mut engine = plan.engine_with(&area, &lines);
    engine.track_face_outputs();
    let before = engine.warm_state().encode();
    let wanted = manifest(transition(), &lines);
    let mut refused = |snapshot: &Snapshot, why: &str| {
        let error = snapshot.adopt(&wanted, &mut engine).unwrap_err();
        assert!(error.contains(why), "{error}");
        assert_eq!(engine.warm_state().encode(), before);
    };
    refused(&warmed(&plan, &lines, STEPS - 1), "after warm-up step 11");
    refused(&warmed(&plan, &lines, STEPS + 1), "after warm-up step 13");
    refused(
        &warmed(&plan, &storm([9.0, 20.0]), STEPS),
        "another warm-up",
    );
    let mut damaged = warmed(&plan, &lines, STEPS);
    damaged.checksum ^= 1;
    refused(&damaged, "changed since it was taken");

    let mut untracked = plan.engine_with(&area, &lines);
    let error = warmed(&plan, &lines, STEPS)
        .adopt(&wanted, &mut untracked)
        .unwrap_err();
    assert!(error.contains("does not fit"), "{error}");
}

#[test]
fn only_plan_labels_meteorology_and_boundary_tables_are_left_out() {
    let information = "Plan Data/Plan Information";
    assert!(left_out(information, Some("Plan Title")));
    for name in [
        "Computation Time Step Base",
        "Simulation Start Time",
        "Geometry Filename",
        "An attribute of a later release",
    ] {
        assert!(!left_out(information, Some(name)), "{name}");
    }
    assert!(!left_out("Plan Data/Plan Parameters", Some("Plan Title")));
    assert!(left_out("Event Conditions/Meteorology", None));
    for path in [
        "Plan Data",
        "Event Conditions",
        "Event Conditions/Unsteady",
        "Event Conditions/Unsteady/Initial Conditions",
    ] {
        assert!(!left_out(path, None), "{path}");
    }
}

#[test]
fn history_dependent_faer_options_are_not_forked() {
    let exact = fast_unsteady_linalg::faer_spd::FaerOptions::default();
    assert_eq!(solver_history(&exact), None);
    let mut lossy = [exact; 4];
    lossy[0].reuse.enabled = true;
    lossy[1].woodbury.max_rank = 8;
    lossy[2].tile_ic_delta = 0.05;
    lossy[3].strip_diag = true;
    assert!(lossy.iter().all(|o| solver_history(o).is_some()));
}
