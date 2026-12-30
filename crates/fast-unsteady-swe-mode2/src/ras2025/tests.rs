//! Tests that reach the parts [`super::run`] keeps to itself: small tasks on many threads, and
//! problems no file holds.

#[allow(dead_code)]
#[path = "../../tests/common/ras2025_case.rs"]
pub(super) mod case;

use super::diffusion::Mixing;
use super::par::SERIAL;
use super::problem::{Boundary, Problem, Series};
use super::run::{Report, run_in_tasks_of};
use super::weather::Rain;
use crate::quarantine::{PhysicsMode, UnqualifiedMode2Token};
use case::{Case, Scratch, rain_cases, write};

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::Ras2025Explicit)
}

pub(super) fn problem(name: &str, case: &Case) -> Problem {
    let file = Scratch::new(&format!("unit-{name}"));
    write(&file.0, case);
    super::load(&file.0).unwrap()
}

pub(super) fn plain_or_symmetric(symmetric: bool) -> Problem {
    problem(
        &format!("form-{symmetric}"),
        &Case::new(symmetric, true, 3, 0.0),
    )
}

/// Three symmetric levels, with an inch of rain an hour or none.
pub(super) fn with_rain_or_not(name: &str, rain: bool) -> Problem {
    let mut p = problem(&format!("{name}-{rain}"), &Case::new(true, true, 3, 0.0));
    p.rain = rain.then(|| Rain::constant(p.mesh.nc, 1.0, 1.0));
    p
}

/// Every number of a report but the wall time, by its bits.
fn bits(r: &Report) -> Vec<u64> {
    let rows = [
        &r.rows.depth,
        &r.rows.velocity,
        &r.rows.flow,
        &r.rows.culvert_flow,
        &r.rows.culvert_velocity,
    ];
    let saved = rows
        .into_iter()
        .flatten()
        .flatten()
        .map(|x| u64::from(x.to_bits()));
    let l = r.ledger;
    let sums = [
        r.start_volume,
        r.end_volume,
        l.inflow,
        l.outflow,
        l.sources,
        l.not_entered,
        l.rain,
        l.rain_missed,
    ];
    let counts = [r.steps, r.retries, r.refined, r.warm_up_steps];
    let sums = sums.iter().chain(&r.rows.time).map(|x| x.to_bits());
    saved.chain(sums).chain(counts).collect()
}

/// The meshes here are far smaller than a task, so the grain is brought down to a single cell or
/// face: every loop of the engine is then cut to pieces and spread over the threads.
#[test]
fn any_threads_and_any_grain_give_the_same_bits() {
    let fast = |levels| Case::new(true, true, levels, 0.0);
    let thin = [0.6, 0.3, 0.05];
    let mut outlet = Case::new(true, true, 3, 0.0);
    outlet.outlet = true;
    let mut cases = vec![
        (
            "plain",
            Case::new(false, true, 3, 0.0).moving([2.0, 0.8, 0.1], 5.0, [300.0, 600.0]),
        ),
        ("one-level", Case::new(true, false, 1, 1.0)),
        ("levels", fast(4)),
        (
            "refined",
            fast(3).moving(thin, 25.0, [300.0, 2000.0]).least_step(),
        ),
        ("refused", outlet.moving([3.0; 3], 5.0, [1500.0, 500.0])),
    ];
    cases.push((
        "warm-up",
        fast(3).with(
            "Boundary Conditions",
            case::i64_attr("Warmup Time", 40_000_000),
        ),
    ));
    cases.push((
        "mixed-refined",
        fast(3)
            .moving(thin, 25.0, [300.0, 2000.0])
            .least_step()
            .mixed([20.0, 0.3, 0.1, 0.3]),
    ));
    cases.extend(Case::mixed_and_global());
    cases.push(("stage", fast(3).stage([99.0, 106.0])));
    cases.push((
        "plain-stage",
        Case::new(false, true, 3, 0.0).stage([106.0, 96.0]),
    ));
    cases.extend(case::piped_cases());
    cases.extend(
        rain_cases()
            .into_iter()
            .map(|(name, case, ..)| (name, case)),
    );
    for (name, case) in cases {
        let mut p = problem(name, &case);
        // Water inside the area too, so that a source is summed.
        p.boundaries.push(Boundary::Source {
            name: "spring".into(),
            cells: vec![(7, 0.25), (3, 0.75)],
            series: Series::constant(12.0),
        });
        let one = run_in_tasks_of(&token(), &p, 1, SERIAL).unwrap();
        assert!(
            one.ledger.sources > 0.0 && one.volume_error().abs() < 1e-13,
            "{name}"
        );
        match name {
            "refined" | "mixed-refined" => assert!(one.refined > 0),
            "refused" => assert!(one.retries > 0),
            _ => {}
        }
        for (threads, grain) in [(2, 1), (4, 1), (8, 1), (8, 3), (1, 1)] {
            let r = run_in_tasks_of(&token(), &p, threads, grain).unwrap();
            assert!(
                bits(&r) == bits(&one),
                "{name}: {threads} threads, tasks of {grain}"
            );
        }
    }
}

#[test]
fn a_face_has_one_boundary_whatever_the_order_and_kind() {
    let whole = problem("owners", &Case::new(true, true, 1, 1.0));
    let flow = |name: &str, faces: &[u32]| Boundary::Flow {
        name: name.into(),
        faces: faces.to_vec(),
        series: Series::constant(1.0),
    };
    let outlet = |name: &str, faces: &[u32]| Boundary::NormalDepth {
        name: name.into(),
        faces: faces.to_vec(),
        slope: 0.01,
    };
    let stage = |name: &str, faces: &[u32]| Boundary::Stage {
        name: name.into(),
        faces: faces.to_vec(),
        series: Series::constant(101.0),
    };
    let refusal = |boundaries: Vec<Boundary>| {
        let p = Problem {
            boundaries,
            ..whole.clone()
        };
        let said = p.check().unwrap_err();
        // The same answer from a run, before an engine is made.
        assert_eq!(super::run(&token(), &p).unwrap_err(), said);
        assert!(said.is_refusal());
        said.to_string()
    };
    for (lines, say) in [
        (
            vec![flow("a", &[0]), flow("b", &[0])],
            r#""a" and "b" both act on face 0"#,
        ),
        (
            vec![flow("b", &[0]), flow("a", &[0])],
            r#""b" and "a" both act on face 0"#,
        ),
        (
            vec![flow("a", &[0, 6]), outlet("d", &[12, 6])],
            r#""a" and "d" both act on face 6"#,
        ),
        (
            vec![outlet("d", &[5]), outlet("e", &[5])],
            r#""d" and "e" both act on face 5"#,
        ),
        (
            vec![stage("s", &[0, 6]), flow("a", &[12, 6])],
            r#""s" and "a" both act on face 6"#,
        ),
        (
            vec![outlet("d", &[5]), stage("s", &[5])],
            r#""d" and "s" both act on face 5"#,
        ),
        (vec![stage("s", &[1])], "face 1 is not on the perimeter"),
        (vec![flow("a", &[0, 6, 0])], r#""a" names face 0 twice"#),
        (vec![outlet("d", &[5, 5])], r#""d" names face 5 twice"#),
        (vec![flow("a", &[1])], "face 1 is not on the perimeter"),
        (vec![flow("a", &[999])], "face 999 is not on the perimeter"),
        (vec![flow("a", &[])], "acts on no face"),
    ] {
        let said = refusal(lines);
        assert!(said.contains(say), "{say}: {said}");
    }
    let apart = vec![flow("a", &[0]), flow("b", &[6]), outlet("d", &[5, 11])];
    Problem {
        boundaries: apart,
        ..whole.clone()
    }
    .check()
    .unwrap();
}

#[test]
fn a_problem_changed_by_hand_is_checked_again() {
    type Spoil = fn(&mut Problem);
    let whole = problem("by-hand", &Case::new(true, true, 1, 1.0));
    let spoils: [(&str, Spoil); 16] = [
        ("do not fit the mesh", |p| p.depth.truncate(3)),
        ("negative depth", |p| p.depth[0] = f64::NAN),
        ("not a number", |p| p.velocity[0] = f64::INFINITY),
        ("disagree in length", |p| p.mesh.dist.truncate(3)),
        ("out of range", |p| p.mesh.b[0] = 99),
        ("levels", |p| p.plan.levels = 5),
        ("times", |p| p.plan.duration = 0),
        ("output interval", |p| p.plan.output_every += 1),
        ("safety factor NaN", |p| p.plan.safety = f64::NAN),
        ("least outflow step", |p| {
            p.plan.least_outflow_step = f64::INFINITY
        }),
        ("implicit factor", |p| p.plan.implicit = -0.5),
        ("one global step with 3 levels", |p| {
            (p.plan.global, p.plan.levels) = (true, 3)
        }),
        ("base eddy viscosity of NaN", |p| {
            p.plan.mixing = Some(Mixing {
                base: f64::NAN,
                ..Mixing::default()
            })
        }),
        ("US Customary", |p| p.constants.gravity = 9.80665),
        ("do not rise", |p| {
            let Boundary::Flow { series, .. } = &mut p.boundaries[0] else {
                unreachable!()
            };
            series.ticks[1] = 0;
        }),
        ("friction slope is -1", |p| {
            p.boundaries = vec![Boundary::NormalDepth {
                name: "out".into(),
                faces: vec![5],
                slope: -1.0,
            }];
        }),
    ];
    for (say, spoil) in spoils {
        let mut p = whole.clone();
        spoil(&mut p);
        let said = super::run(&token(), &p).unwrap_err().to_string();
        assert!(said.contains(say), "{say}: {said}");
    }
}

#[test]
fn a_migrated_perimeter_line_can_start_and_end_inside() {
    let p = plain_or_symmetric(true);
    let arc = [[5.0, 20.0], [19.0, 100.0], [45.0, 220.0]];
    let faces = |points: &[[f64; 2]]| super::lines::place(&p.mesh, points);
    assert!(matches!(faces(&arc),Ok(super::lines::Placed::Faces(f)) if f.len()==3));
    assert!(matches!(
        faces(&[arc[0], arc[2]]),
        Ok(super::lines::Placed::Cells(_))
    ));
    assert!(faces(&[arc[0], [-200.0, 100.0], arc[2]]).is_err());
}
