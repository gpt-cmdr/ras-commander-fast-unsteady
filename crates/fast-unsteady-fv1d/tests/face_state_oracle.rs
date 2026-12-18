//! Supplementary 7.0.1 reference values — not a parity gate.
//! Reduced observations from HEC-RAS 7.0.1 Linux runs.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_fv1d::advection::{
    AdvectingCell, AdvectingFace, UpstreamTrack, departure_speed, junction_departure_speed,
    junction_departure_velocity, reach_departure_velocity, starting_departures,
};
use fast_unsteady_fv1d::boundary::{self, Boundary};
use fast_unsteady_fv1d::clock::Schedule;
use fast_unsteady_fv1d::continuity::{CellStorage, FrozenContinuity, IterationLimits};
use fast_unsteady_fv1d::grid::Grid;
use fast_unsteady_fv1d::initial::FaceProfile;
use fast_unsteady_fv1d::momentum::FaceMomentum;
use serde::Deserialize;
use std::fs::File;
use std::path::PathBuf;

const LINUX_701_SHA256: &str = "caae44088b52fb66cbfd7eeca92d0ec8a3f5d7abff2c03eea05e7fca344c250f";

#[derive(Deserialize)]
struct Fixture {
    native: String,
    cells: Vec<f32>,
    frames: Vec<Frame>,
    inflow: Vec<(usize, f64, f64, f64)>,
    system: Option<FirstSystem>,
}

#[derive(Deserialize)]
struct FirstSystem {
    a: Vec<f64>,
    b: Vec<f64>,
    ia: Vec<usize>,
    ja: Vec<usize>,
}

#[derive(Deserialize)]
struct DepartureSample {
    faces: Vec<[f64; 3]>,
    cells: Vec<[f64; 2]>,
    external: bool,
    seed: f64,
    departure: Option<f64>,
}

#[derive(Deserialize)]
struct JunctionDeparture {
    origin: [f64; 3],
    previous_velocity: Vec<f64>,
    entry: usize,
    remaining: f64,
    speed: f64,
    interpolation_length: f64,
    branches: Vec<JunctionBranch>,
    seed: Option<f64>,
    departure: f64,
}

#[derive(Deserialize)]
struct JunctionBranch {
    faces: Vec<[f64; 3]>,
    cells: Vec<[f64; 2]>,
    length: f64,
    flow: f64,
}

#[derive(Deserialize)]
struct ConvergenceFixture {
    inner: Vec<Vec<f64>>,
    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    first_trial: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct FeedbackFixture {
    velocity: Vec<[f64; 4]>,
    discharge: Vec<[f64; 6]>,
    stages: Vec<(usize, Vec<f64>, f64, f64)>,
}

#[derive(Deserialize)]
struct TransitSample {
    face: usize,
    upstream_stage: f64,
    downstream_stage: f64,
    effective_length: f64,
}

#[derive(Deserialize)]
struct Frame {
    dt: f64,
    g: f64,
    theta: f64,
    faces: Vec<FaceState>,
}

#[derive(Deserialize)]
struct FaceState {
    stage: f64,
    area: [f64; 3],
    radius: [f64; 3],
    conveyance: [f64; 3],
    velocity: f64,
    explicit_velocity: f64,
    lengths: [f64; 3],
    factor: f64,
    distribution: f64,
    pressure: Option<f64>,
    constant: Option<f64>,
    boundary_volume: Option<f64>,
}

#[derive(Debug, Default)]
struct Difference {
    count: usize,
    exact: usize,
    max_abs: f64,
    max_scaled: f64,
}

impl Difference {
    fn observe(&mut self, actual: f64, expected: f64) {
        assert!(actual.is_finite() && expected.is_finite());
        let abs = (actual - expected).abs();
        self.max_abs = self.max_abs.max(abs);
        self.max_scaled = self.max_scaled.max(abs / expected.abs().max(1.0));
        self.count += 1;
        self.exact += usize::from(actual.to_bits() == expected.to_bits());
    }

    fn check(&self, label: &str, scaled_tol: f64) {
        assert!(self.count > 0, "no observations for {label}");
        assert!(self.max_scaled <= scaled_tol, "{label}: {self:?}");
        println!(
            "  {label}: {}/{} bitwise, max abs {:.3e}, max scaled {:.3e}",
            self.exact, self.count, self.max_abs, self.max_scaled
        );
    }
}

#[test]
#[ignore = "requires the retained one-core native 7.0.1 face-state traces"]
fn face_terms_reproduce_native_state() {
    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    for (case, env, expected_warmup, expected_inflows, expected_solves, expected_lengths) in [
        ("JH", "FAST_UNSTEADY_Q1D_JH_HDF", 20, 884, 1513, 72),
        ("3R", "FAST_UNSTEADY_Q1D_3R_HDF", 0, 1728, 1378, 102),
    ] {
        let fixture: Fixture =
            serde_json::from_reader(File::open(root.join(case).join("components.json")).unwrap())
                .unwrap();
        assert_eq!(fixture.native, LINUX_701_SHA256);
        assert!(fixture.frames.len() >= 130);

        let bundle = Bundle::open(&PathBuf::from(std::env::var_os(env).unwrap()), None).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let geometry = XGeometry::read(&bundle.summary.execution_sidecar.path).unwrap();
        let transits: Vec<TransitSample> =
            serde_json::from_reader(File::open(root.join(case).join("lengths.json")).unwrap())
                .unwrap();
        assert_eq!(transits.len(), expected_lengths);
        verify_transport_lengths(&grid, &geometry, &transits);
        let lengths = grid.dual_face_lengths(&geometry).unwrap();
        let bc = boundary::read(&bundle.h5, &grid).unwrap();
        let schedule = Schedule::read(&bundle.summary).unwrap();
        let profile = FaceProfile::computed(&bundle).unwrap();
        let native_velocity: Vec<f32> =
            serde_json::from_reader(File::open(root.join(case).join("startup.json")).unwrap())
                .unwrap();
        let velocity = profile.velocities_ft_s(&grid).unwrap();
        assert_eq!(velocity.len(), native_velocity.len());
        let mut startup = Difference::default();
        for (actual, expected) in velocity.into_iter().zip(native_velocity) {
            startup.observe(actual, f64::from(expected));
        }
        startup.check("initial face velocities (ft/s)", 0.0);
        let stage = profile.cell_stages(&grid).unwrap();
        // These stages are the native float32 starting projection promoted to double.
        assert_eq!(
            stage,
            fixture.cells.into_iter().map(f64::from).collect::<Vec<_>>()
        );

        println!("{case}: {} face-state frames", fixture.frames.len());
        let balance = verify_first_system(
            &grid,
            &geometry,
            &bc,
            &profile,
            &fixture.frames[0],
            schedule.steps().next().unwrap().elapsed_hours,
            fixture.system.as_ref().unwrap(),
        );
        let convergence: ConvergenceFixture =
            serde_json::from_reader(File::open(root.join(case).join("convergence.json")).unwrap())
                .unwrap();
        let iteration = IterationLimits::read(&bundle.summary).unwrap();
        verify_inner_decisions(iteration, &convergence, expected_solves);
        let outer: Vec<(usize, f64, bool)> =
            serde_json::from_reader(File::open(root.join(case).join("outer.json")).unwrap())
                .unwrap();
        assert_eq!(outer.len(), convergence.inner.len());
        for &(count, stage_change, continued) in &outer {
            assert_eq!(iteration.continues_outer(count, stage_change), continued);
        }
        println!("  outer continuation: {0}/{0} matched", outer.len());
        #[cfg(any(feature = "faer", feature = "mkl-link"))]
        verify_first_inner_solution(&grid, balance, &stage, iteration, &convergence);
        #[cfg(not(any(feature = "faer", feature = "mkl-link")))]
        drop(balance);
        let [
            mut area,
            mut radius,
            mut conveyance,
            mut friction,
            mut distribution,
            mut pressure,
            mut constant,
            mut outflow,
        ] = std::array::from_fn::<_, 8, _>(|_| Difference::default());
        for frame in fixture.frames {
            assert_eq!(frame.faces.len(), grid.faces().len());
            assert_eq!(frame.theta, 1.0);
            for (i, state) in frame.faces.into_iter().enumerate() {
                let zones = grid.face_zones(i, state.stage).unwrap();
                for j in 0..3 {
                    area.observe(zones.area_ft2[j], state.area[j]);
                    radius.observe(zones.hydraulic_radius_ft[j], state.radius[j]);
                    conveyance.observe(zones.conveyance[j], state.conveyance[j]);
                }
                let resistance = zones.resistance(state.velocity, frame.g, frame.dt);
                friction.observe(resistance.momentum_multiplier, state.factor);
                distribution.observe(resistance.distribution_scale, state.distribution);

                assert_eq!(lengths[i], state.lengths, "{case}, face {}", i + 1);
                let terms = zones.momentum(
                    lengths[i],
                    state.velocity,
                    state.explicit_velocity,
                    frame.g,
                    frame.dt,
                    frame.theta,
                );
                if let Some(obs) = state.pressure {
                    pressure.observe(terms.pressure_ft2, obs);
                }
                if let Some(obs) = state.constant {
                    constant.observe(terms.constant_ft3, obs);
                }
                if let Some(obs) = state.boundary_volume {
                    let Some(Boundary::NormalDepth { slope }) = bc[i] else {
                        panic!("expected normal depth at face {}", i + 1);
                    };
                    let [kc, kl, kr] = zones.conveyance;
                    outflow.observe(-slope.normal_flow((kc + kl) + kr) * frame.dt, obs);
                }
            }
        }

        area.check("area (ft²)", 2e-13);
        radius.check("hydraulic radius (ft)", 2e-13);
        conveyance.check("conveyance", 2e-12);
        friction.check("momentum multiplier", 2e-12);
        distribution.check("distribution scale", 2e-12);
        pressure.check("off-diagonal magnitude (ft²)", 2e-12);
        constant.check("internal explicit face volume (ft³)", 2e-12);
        outflow.check("normal-depth face volume (ft³)", 2e-12);

        let mut inflow = Difference::default();
        let mut time = Difference::default();
        assert_eq!(fixture.inflow.len(), expected_inflows);
        let inlet_count = bc
            .iter()
            .filter(|b| matches!(b, Some(Boundary::FlowHydrograph { .. })))
            .count();
        assert_eq!(schedule.steps().count(), 864 + expected_warmup);
        assert_eq!(
            schedule.steps().filter(|s| s.warmup).count(),
            expected_warmup
        );
        assert_eq!(fixture.inflow.len(), schedule.steps().count() * inlet_count);
        for (step, observations) in schedule
            .steps()
            .zip(fixture.inflow.chunks_exact(inlet_count))
        {
            for &(face, hours, dt, observed_volume) in observations {
                time.observe(step.elapsed_hours, hours);
                assert_eq!(step.dt_seconds, dt);
                let q = bc[face - 1]
                    .as_ref()
                    .unwrap()
                    .inflow_at_hours(step.elapsed_hours)
                    .unwrap();
                inflow.observe(f64::from(q), (observed_volume / dt) as f32 as f64);
            }
        }
        time.check("inflow clock (hours)", 2e-15);
        inflow.check("inflow hydrograph (cfs)", 0.0);
        assert_eq!(inflow.count, inflow.exact);
    }
}

fn verify_transport_lengths(grid: &Grid, geometry: &XGeometry, samples: &[TransitSample]) {
    let mut error = Difference::default();
    for sample in samples {
        let [left, channel, right] = geometry.nodes[sample.face].len.map(f64::from);
        let upstream = grid.face_zones(sample.face, sample.upstream_stage).unwrap();
        let downstream = grid
            .face_zones(sample.face + 1, sample.downstream_stage)
            .unwrap();
        let cell = AdvectingCell::from_wet_areas(
            [channel, left, right],
            upstream.area_ft2,
            downstream.area_ft2,
        )
        .unwrap();
        error.observe(cell.effective_length_ft, sample.effective_length);
    }
    error.check("reach transport length (ft)", 2e-14);
}

#[test]
#[ignore = "requires the retained native 7.0.1 characteristic trace"]
fn reach_characteristics_reproduce_native_departures() {
    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    for (case, expected_seeds, expected_departures) in [("JH", 72, 56), ("3R", 102, 96)] {
        let samples: Vec<DepartureSample> =
            serde_json::from_reader(File::open(root.join(case).join("advection.json")).unwrap())
                .unwrap();
        let mut seeds = Difference::default();
        let mut departures = Difference::default();
        for sample in samples {
            let (faces, cells) = advection_inputs(&sample.faces, &sample.cells);
            let face = faces.len() - 1;
            seeds.observe(
                departure_speed(
                    faces[face],
                    faces[face - 1],
                    cells[face - 1].channel_length_ft,
                ),
                sample.seed,
            );
            let departure = reach_departure_velocity(&faces, &cells, face, 300.0, sample.external);
            match sample.departure {
                Some(expected) => departures.observe(departure.unwrap(), expected),
                None => assert!(departure.is_none()),
            }
        }
        println!("{case}:");
        assert_eq!(seeds.count, expected_seeds);
        assert_eq!(departures.count, expected_departures);
        seeds.check("initial characteristic speed (ft/s)", 2e-14);
        departures.check("departure velocity (ft/s)", 2e-14);
    }
}

#[test]
#[ignore = "requires the retained one-core native 7.0.1 junction trace"]
fn junction_characteristics_reproduce_native_departures() {
    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    for (case, expected_seeds, expected_departures) in [("JH", 16, 32), ("3R", 6, 12)] {
        let samples: Vec<JunctionDeparture> =
            serde_json::from_reader(File::open(root.join(case).join("junction.json")).unwrap())
                .unwrap();
        let mut seed = Difference::default();
        let mut departure = Difference::default();
        for sample in samples {
            let branch_geometry: Vec<_> = sample
                .branches
                .iter()
                .map(|branch| advection_inputs(&branch.faces, &branch.cells))
                .collect();
            let tracks: Vec<_> = branch_geometry
                .iter()
                .zip(&sample.branches)
                .map(|((faces, cells), branch)| UpstreamTrack {
                    faces,
                    cells,
                    junction_length_ft: branch.length,
                    trial_discharge_cfs: branch.flow,
                })
                .collect();
            if let Some(expected) = sample.seed {
                seed.observe(
                    junction_departure_speed(advecting_face(sample.origin), &tracks).unwrap(),
                    expected,
                );
            }
            departure.observe(
                junction_departure_velocity(
                    &tracks,
                    &sample.previous_velocity,
                    sample.entry,
                    sample.interpolation_length,
                    sample.remaining,
                    sample.speed,
                )
                .unwrap(),
                sample.departure,
            );
        }
        println!("{case}:");
        assert_eq!(seed.count, expected_seeds);
        assert_eq!(departure.count, expected_departures);
        seed.check("initial junction speed (ft/s)", 2e-14);
        departure.check("junction departure (ft/s)", 2e-14);
    }
}

#[test]
#[ignore = "requires the retained one-core native 7.0.1 outer feedback trace"]
fn outer_feedback_reconstructs_native_flux_and_velocity() {
    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    for (case, env, velocity_count, flux_count, stage_count) in [
        ("JH", "FAST_UNSTEADY_Q1D_JH_HDF", 54, 36, 66),
        ("3R", "FAST_UNSTEADY_Q1D_3R_HDF", 68, 34, 72),
    ] {
        let fixture: FeedbackFixture =
            serde_json::from_reader(File::open(root.join(case).join("feedback.json")).unwrap())
                .unwrap();
        assert_eq!(fixture.velocity.len(), velocity_count);
        assert_eq!(fixture.discharge.len(), flux_count);
        assert_eq!(fixture.stages.len(), stage_count);
        let mut velocity = Difference::default();
        let mut discharge = Difference::default();
        for [old, solved, lagged_area, expected] in fixture.velocity {
            velocity.observe(
                AdvectingFace::after_outer_solve(old, solved, lagged_area).trial_velocity_ft_s,
                expected,
            );
        }
        for [pressure_ft2, constant_ft3, up, down, dt, expected] in fixture.discharge {
            discharge.observe(
                FaceMomentum {
                    pressure_ft2,
                    constant_ft3,
                }
                .discharge_cfs(up, down, dt),
                expected,
            );
        }
        println!("{case}:");
        velocity.check("next-pass characteristic velocity (ft/s)", 2e-15);
        discharge.check("post-solve flux (cfs)", 2e-12);
        let bundle = Bundle::open(&PathBuf::from(std::env::var_os(env).unwrap()), None).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let mut stage_error = Difference::default();
        for (face, stages, q, expected) in fixture.stages {
            stage_error.observe(grid.wet_face_stage(face - 1, &stages, q).unwrap(), expected);
        }
        stage_error.check("time-centered projected stage (ft)", 2e-15);
    }
}

#[test]
#[ignore = "requires the retained wet inlet search and float32 velocity trace"]
fn wet_inlet_search_matches_native_forcing() {
    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    for (case, env, count) in [
        ("JH", "FAST_UNSTEADY_Q1D_JH_HDF", 8),
        ("3R", "FAST_UNSTEADY_Q1D_3R_HDF", 16),
    ] {
        let bundle = Bundle::open(&PathBuf::from(std::env::var_os(env).unwrap()), None).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let bc = boundary::read(&bundle.h5, &grid).unwrap();
        let schedule = Schedule::read(&bundle.summary).unwrap();
        let trace: Vec<(usize, usize, f64, f64, f64)> =
            serde_json::from_reader(File::open(root.join(case).join("inlet.json")).unwrap())
                .unwrap();
        let times: Vec<_> = schedule.steps().take(8).collect();
        let mut previous = vec![None; bc.len()];
        let mut stage_error = Difference::default();
        let mut velocity_error = Difference::default();
        assert_eq!(trace.len(), count);
        for (step, face, adjacent, expected_stage, expected_velocity) in trace {
            let forcing = bc[face - 1]
                .as_ref()
                .unwrap()
                .inlet_forcing(
                    &grid,
                    face - 1,
                    adjacent,
                    times[step - 1].elapsed_hours,
                    previous[face - 1],
                )
                .unwrap();
            stage_error.observe(forcing.stage_ft, expected_stage);
            velocity_error.observe(forcing.velocity_ft_s, expected_velocity);
            if (forcing.stage_ft - expected_stage).abs() > 1e-12 {
                println!(
                    "{case} step {step} face {face} computed {forcing:?} expected {expected_stage} {expected_velocity}",
                );
            }
            previous[face - 1] = Some(forcing.search_stage_ft);
        }
        println!("{case}:");
        stage_error.check("inlet stage (ft)", 2e-15);
        velocity_error.check("inlet velocity (ft/s)", 2e-16);
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
#[test]
#[ignore = "requires the retained native FV cell history"]
fn wet_steps_from_bundle() {
    use fast_unsteady_fv1d::step::{WetStep, WetStepState};
    use fast_unsteady_linalg::LinearSolver;

    let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_Q1D_TRACE_ROOT").unwrap());
    let backends: &[fn() -> Box<dyn LinearSolver>] = &[
        #[cfg(feature = "faer")]
        || Box::new(fast_unsteady_fv1d::DefaultSolver::default()),
        #[cfg(feature = "mkl-link")]
        || Box::new(fast_unsteady_fv1d::native_parity_solver()),
    ];
    #[derive(Deserialize)]
    struct AcceptedStep {
        passes: usize,
        solves: usize,
        outer_change: f64,
        stage: Vec<f64>,
        velocity: Vec<f64>,
        flow: Vec<f64>,
    }

    for (case, env, steps, faces, cells) in [
        ("JH", "FAST_UNSTEADY_Q1D_JH_HDF", 884, 12, 10),
        ("3R", "FAST_UNSTEADY_Q1D_3R_HDF", 864, 20, 18),
    ] {
        let expected: Vec<AcceptedStep> =
            serde_json::from_reader(File::open(root.join(case).join("accepted.json")).unwrap())
                .unwrap();
        assert_eq!(expected.len(), steps);
        let path = PathBuf::from(std::env::var_os(env).unwrap());
        let bundle = Bundle::open(&path, None).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let geometry = XGeometry::read(&bundle.summary.execution_sidecar.path).unwrap();
        let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
        let profile = FaceProfile::computed(&bundle).unwrap();
        let schedule = Schedule::read(&bundle.summary).unwrap();
        let step = WetStep {
            grid: &grid,
            geometry: &geometry,
            boundaries: &boundaries,
            iteration: IterationLimits::read(&bundle.summary).unwrap(),
            gravity_ft_s2: 32.174,
        };
        for make_solver in backends {
            let mut solver = make_solver();
            step.prepare_solver(&mut *solver).unwrap();
            let mut state = WetStepState::starting(
                profile.cell_stages(&grid).unwrap(),
                profile.velocities_ft_s(&grid).unwrap(),
            );
            let [mut stages, mut velocity, mut discharge, mut convergence] =
                std::array::from_fn::<_, 4, _>(|_| Difference::default());
            let mut solve_time = std::time::Duration::ZERO;
            let mut count_differences = Vec::new();
            println!("{case} {}", solver.name());
            for (i, (input, accepted)) in schedule.steps().zip(&expected).enumerate() {
                let start = std::time::Instant::now();
                let solution = step
                    .advance(&mut *solver, &state, input.dt_seconds, input.elapsed_hours)
                    .unwrap_or_else(|e| panic!("{case} step {}: {e}", i + 1));
                solve_time += start.elapsed();
                if (solution.passes, solution.solves) != (accepted.passes, accepted.solves) {
                    count_differences.push((
                        i + 1,
                        solution.passes,
                        solution.solves,
                        accepted.passes,
                        accepted.solves,
                    ));
                }
                convergence.observe(solution.stage_change_ft, accepted.outer_change);
                for (difference, actual, reference) in [
                    (&mut stages, &solution.state.cell_stage_ft, &accepted.stage),
                    (
                        &mut velocity,
                        &solution.state.face_velocity_ft_s,
                        &accepted.velocity,
                    ),
                    (&mut discharge, &solution.face_discharge_cfs, &accepted.flow),
                ] {
                    assert_eq!(actual.len(), reference.len());
                    for (&a, &b) in actual.iter().zip(reference) {
                        difference.observe(a, b);
                    }
                }
                state = solution.state;
            }
            println!(
                "  {} steps, hydraulic loop elapsed {:.3} ms",
                steps,
                solve_time.as_secs_f64() * 1000.0
            );
            println!("  count differences: {count_differences:?}");
            assert!(count_differences.is_empty());
            assert_eq!(stages.count, cells * steps);
            assert_eq!(velocity.count, faces * steps);
            assert_eq!(discharge.count, faces * steps);
            stages.check("accepted cell stages (ft)", 4e-14);
            velocity.check("accepted face velocity (ft/s)", 2e-10);
            discharge.check("accepted face discharge (cfs)", 2e-10);
            convergence.check("accepted outer stage change (ft)", 1e-10);
        }
    }
}

fn advecting_face(
    [trial_velocity_ft_s, previous_velocity_ft_s, trial_area_ft2]: [f64; 3],
) -> AdvectingFace {
    AdvectingFace {
        trial_velocity_ft_s,
        previous_velocity_ft_s,
        trial_area_ft2,
    }
}

fn advection_inputs(
    faces: &[[f64; 3]],
    cells: &[[f64; 2]],
) -> (Vec<AdvectingFace>, Vec<AdvectingCell>) {
    let faces = faces.iter().copied().map(advecting_face).collect();
    let cells = cells
        .iter()
        .map(|&[channel_length_ft, effective_length_ft]| AdvectingCell {
            channel_length_ft,
            effective_length_ft,
        })
        .collect();
    (faces, cells)
}

fn verify_first_system(
    grid: &Grid,
    geometry: &XGeometry,
    bcs: &[Option<Boundary>],
    profile: &FaceProfile,
    frame: &Frame,
    first_hour: f64,
    observed: &FirstSystem,
) -> FrozenContinuity {
    let lengths = grid.dual_face_lengths(geometry).unwrap();
    let stage = profile.cell_stages(grid).unwrap();
    let velocity = profile.velocities_ft_s(grid).unwrap();
    let projected = grid.starting_face_stages(&stage).unwrap();
    let mut face_error = Difference::default();
    let mut zones = Vec::with_capacity(projected.len());
    for (i, ((&cell_stage, bc), state)) in projected.iter().zip(bcs).zip(&frame.faces).enumerate() {
        let face_stage = match bc {
            Some(boundary @ Boundary::FlowHydrograph { .. }) => {
                boundary
                    .inlet_forcing(grid, i, cell_stage, first_hour, None)
                    .unwrap()
                    .stage_ft
            }
            _ => cell_stage,
        };
        face_error.observe(face_stage, state.stage);
        zones.push(grid.face_zones(i, face_stage).unwrap());
    }
    assert_eq!(face_error.count, projected.len());
    face_error.check("first computed face stages (ft)", 2e-15);
    let areas: Vec<_> = zones.iter().map(|z| z.area_ft2).collect();
    let departure = starting_departures(grid, geometry, &areas, &velocity, frame.dt).unwrap();
    let mut departure_error = Difference::default();
    let terms: Vec<_> = frame
        .faces
        .iter()
        .enumerate()
        .map(|(i, state)| {
            let zones = zones[i];
            let constant_ft3 = match &bcs[i] {
                Some(bc @ Boundary::FlowHydrograph { .. }) => {
                    f64::from(bc.inflow_at_hours(first_hour).unwrap()) * frame.dt
                }
                Some(Boundary::NormalDepth { slope }) => {
                    let [kc, kl, kr] = zones.conveyance;
                    slope.normal_flow((kc + kl) + kr) * frame.dt
                }
                Some(Boundary::StageHydrograph { .. }) => {
                    panic!("unexpected stage hydrograph in the wet reach fixture")
                }
                None => {
                    departure_error.observe(departure[i], state.explicit_velocity);
                    return zones.momentum(
                        lengths[i],
                        velocity[i],
                        departure[i],
                        frame.g,
                        frame.dt,
                        frame.theta,
                    );
                }
            };
            FaceMomentum {
                pressure_ft2: 0.0,
                constant_ft3,
            }
        })
        .collect();
    departure_error.check("first-pass computed departures (ft/s)", 2e-14);
    let storage: Vec<_> = grid
        .cells()
        .iter()
        .zip(&stage)
        .map(|(cell, &stage)| {
            let properties = cell.at_stage(stage).unwrap();
            CellStorage {
                previous_volume: properties.volume,
                trial_volume: properties.volume,
                trial_surface_area: properties.surface_area,
            }
        })
        .collect();
    let order = grid.cell_face_order(geometry).unwrap();
    let mut balance = FrozenContinuity::new(grid, &order, &terms).unwrap();
    let (matrix, rhs) = balance.assemble(&stage, &storage).unwrap();

    assert!(
        matrix
            .pattern
            .row_ptr
            .iter()
            .zip(&observed.ia)
            .all(|(a, b)| a + 1 == *b)
    );
    assert!(
        matrix
            .pattern
            .col_idx
            .iter()
            .zip(&observed.ja)
            .all(|(a, b)| a + 1 == *b)
    );
    assert_eq!(matrix.values.len(), observed.a.len());
    assert_eq!(rhs.len(), observed.b.len());
    assert_eq!(matrix.pattern.row_ptr.len(), observed.ia.len());
    assert_eq!(matrix.pattern.col_idx.len(), observed.ja.len());
    let mut a_error = Difference::default();
    let mut b_error = Difference::default();
    for (&actual, &expected) in matrix.values.iter().zip(&observed.a) {
        a_error.observe(actual, expected);
    }
    for (&actual, &expected) in rhs.iter().zip(&observed.b) {
        b_error.observe(actual, expected);
    }
    a_error.check("first frozen matrix (ft²)", 2e-12);
    b_error.check("first frozen RHS (ft³)", 2e-9);
    balance
}

fn verify_inner_decisions(
    iteration: IterationLimits,
    observed: &ConvergenceFixture,
    expected_solves: usize,
) {
    let mut decisions = 0;
    for frame in &observed.inner {
        assert!(iteration.continues_inner(0, 0.0));
        assert!(!frame.is_empty());
        for (index, &residual) in frame.iter().enumerate() {
            assert_eq!(
                iteration.continues_inner(index + 1, residual),
                index + 1 != frame.len(),
            );
            decisions += 1;
        }
    }
    assert_eq!(decisions, expected_solves);
    println!("  inner continuation: {decisions}/{expected_solves} matched");
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
fn verify_first_inner_solution(
    grid: &Grid,
    mut balance: FrozenContinuity,
    stage: &[f64],
    iteration: IterationLimits,
    observed: &ConvergenceFixture,
) {
    use fast_unsteady_linalg::LinearSolver;

    let previous_volume: Vec<_> = grid
        .cells()
        .iter()
        .zip(stage)
        .map(|(cell, &stage)| cell.at_stage(stage).unwrap().volume)
        .collect();
    let expected = observed.first_trial.last().unwrap();
    let backends: &[fn() -> Box<dyn LinearSolver>] = &[
        #[cfg(feature = "faer")]
        || Box::new(fast_unsteady_fv1d::DefaultSolver::default()),
        #[cfg(feature = "mkl-link")]
        || Box::new(fast_unsteady_fv1d::native_parity_solver()),
    ];
    for backend in backends {
        let mut solver = backend();
        balance.analyze(&mut *solver).unwrap();
        let result = balance
            .solve_stages(
                &mut *solver,
                grid.cells(),
                &previous_volume,
                stage,
                iteration,
            )
            .unwrap();
        assert_eq!(result.solves, observed.inner[0].len());
        let mut stage_error = Difference::default();
        assert_eq!(expected.len(), result.stage_ft.len());
        for (&actual, &expected) in result.stage_ft.iter().zip(expected) {
            stage_error.observe(actual, expected);
        }
        stage_error.check(solver.name(), 2e-12);
        assert!((result.residual_ft - observed.inner[0].last().unwrap()).abs() < 2e-10);
    }
}
