//! Crossing checks against retained one-core Windows 7.0.2 and Linux 7.0.1 runs.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_fv1d::{clock::Schedule, crossing::read_crossings, grid::Grid};
use std::path::PathBuf;

/// Supplementary 7.0.1 reference values — not a parity gate.
#[test]
#[ignore = "requires all three retained bridge/culvert bundles and the 3Reach startup capture"]
fn crossing_faces_and_submerged_responses_match_native() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let capture = std::fs::read(path("FAST_UNSTEADY_Q1D_CROSSING_CAPTURE")).unwrap();
    let samples: Vec<(usize, f32, f32, f32, f32, f32)> = serde_json::from_slice(&capture).unwrap();
    assert_eq!(samples.len(), 21);

    for name in [
        "FAST_UNSTEADY_Q1D_CROSSING_JH_P01",
        "FAST_UNSTEADY_Q1D_CROSSING_JH_P02",
        "FAST_UNSTEADY_Q1D_CROSSING_3R_P01",
    ] {
        let bundle = Bundle::open(&path(name), None).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let crossings = read_crossings(&bundle, &grid).unwrap();
        let faces: Vec<_> = crossings.iter().map(|crossing| crossing.faces).collect();
        assert_eq!(faces, [[2, 3], [9, 10], [16, 17]], "{name}");
        if name != "FAST_UNSTEADY_Q1D_CROSSING_3R_P01" {
            continue;
        }
        let stage_cells: Vec<_> = crossings
            .iter()
            .map(|crossing| crossing.stage_cells)
            .collect();
        assert_eq!(stage_cells, [[2, 3], [8, 9], [14, 15]], "{name}");
        let mut stages = vec![f64::NAN; grid.cells().len()];
        for &(face, head, tail, flow, d_head, d_tail) in &samples {
            let crossing = crossings.iter().find(|c| c.faces[0] == face - 1).unwrap();
            let [headwater_cell, tailwater_cell] = crossing.stage_cells;
            stages[headwater_cell] = f64::from(head);
            stages[tailwater_cell] = f64::from(tail);
            let rating = crossing
                .response_at_cells(&stages)
                .unwrap_or_else(|| panic!("face {face} at {head} and {tail}"));
            assert_eq!(
                [
                    rating.flow_cfs,
                    rating.d_flow_d_headwater,
                    rating.d_flow_d_tailwater,
                ]
                .map(f32::to_bits),
                [flow, d_head, d_tail].map(f32::to_bits),
                "face {face} at {head} and {tail}"
            );
            assert!(!rating.checks_outer_stage(flow));
            assert!(rating.checks_outer_stage(flow * 0.99));
        }
    }
}

/// Supplementary 7.0.1 reference values — not a parity gate.
#[test]
#[ignore = "requires the JunctionHydraulics p01 FV bundle and one-core warm-up trace"]
fn crossing_warmup_responses_match_native() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_CROSSING_JH_P01"), None).unwrap();
    let capture = std::fs::read(path("FAST_UNSTEADY_Q1D_CROSSING_JH_CAPTURE")).unwrap();
    type Sample = (usize, usize, f32, f32, f32, f32, f32, f32);
    let samples: Vec<Sample> = serde_json::from_slice(&capture).unwrap();
    let schedule = Schedule::read(&bundle.summary).unwrap();
    let grid = Grid::read(&bundle.h5).unwrap();
    let crossings = read_crossings(&bundle, &grid).unwrap();
    assert_eq!(samples.len(), 45);
    for (step, face, initial, head, tail, flow, d_head, d_tail) in samples {
        let crossing = crossings.iter().find(|c| c.faces[0] == face - 1).unwrap();
        let rating = crossing
            .response(head, tail)
            .unwrap()
            .with_warmup_flow(initial, schedule.warmup_rating_weight(step));
        assert_eq!(
            [
                rating.flow_cfs,
                rating.d_flow_d_headwater,
                rating.d_flow_d_tailwater,
            ]
            .map(f32::to_bits),
            [flow, d_head, d_tail].map(f32::to_bits),
            "step {step} face {face} at {head} and {tail}"
        );
    }
}

#[test]
#[ignore = "requires the three retained crossing bundles and Windows 7.0.2 results"]
fn crossing_ratings_match_sampled_native_outputs() {
    use fast_unsteady_bundle::hdf::H5;

    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let prefix = "FAST_UNSTEADY_Q1D_CROSSING";
    let base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let datasets = [
        "Bridges/Butte Cr. Butte Cr. 0.22/Bridge Variables",
        "Culverts/Fall River Upper Reach 10.1/Culvert Variables",
        "Bridges/Fall River Lower Reach 9.55/Bridge Variables",
    ];
    for case in ["3R_P01", "JH_P01", "JH_P02"] {
        let bundle = Bundle::open(&path(&format!("{prefix}_{case}")), None).unwrap();
        let native = H5::open(&path(&format!("{prefix}_{case}_RESULT"))).unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let crossings = read_crossings(&bundle, &grid).unwrap();
        assert_eq!(crossings.len(), datasets.len(), "{case}");
        for (crossing, dataset) in crossings.iter().zip(datasets) {
            let (shape, data) = native.f32_array(&format!("{base}/{dataset}")).unwrap();
            assert_eq!(shape, [73, 3], "{case} {dataset}");
            // Time zero is a steady-state output. Subsequent rows contain rated flow.
            for (row, &[flow, head, tail]) in data.as_chunks::<3>().0.iter().enumerate().skip(1) {
                let response = crossing.response(head, tail).unwrap();
                assert_eq!(
                    response.flow_cfs.to_bits(),
                    flow.to_bits(),
                    "{case} {dataset} row {row} at {head} and {tail}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires the three retained crossing bundles and Windows 7.0.2 results"]
fn crossing_steady_profiles_match_native() {
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_fd1d::initial::InitialState;
    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    let prefix = "FAST_UNSTEADY_Q1D_CROSSING";
    let output = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";
    for case in ["3R_P01", "JH_P01", "JH_P02"] {
        let bundle = Bundle::open(&path(&format!("{prefix}_{case}")), None).unwrap();
        let native = H5::open(&path(&format!("{prefix}_{case}_RESULT"))).unwrap();
        let initial = InitialState::computed_with_crossings(&bundle).unwrap();
        for (name, rust) in [("WSE", initial.z), ("Q", initial.q)] {
            let (shape, native) = native
                .f32_array(&format!("{output}/Starting Differences {name}"))
                .unwrap();
            assert_eq!(shape[1] as usize, rust.len());
            let differences: Vec<_> = rust
                .iter()
                .zip(native)
                .enumerate()
                .filter_map(|(index, (&actual, expected))| {
                    (actual.to_bits() != expected.to_bits()).then_some((index, actual, expected))
                })
                .collect();
            assert!(differences.is_empty(), "{case} {name} {differences:?}");
        }
    }
}

/// Supplementary 7.0.1 reference values — not a parity gate.
#[cfg(feature = "faer")]
#[test]
#[ignore = "requires the retained 3Reach and JunctionHydraulics Linux sparse-system captures"]
fn crossing_momentum_and_outer_passes_match_native_start() {
    use fast_unsteady_fd1d::steady::XGeometry;
    use fast_unsteady_fv1d::{
        DefaultSolver, boundary,
        continuity::IterationLimits,
        initial::FaceProfile,
        step::{CrossingStep, WetStep, WetStepState},
    };
    use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError};

    #[derive(serde::Deserialize)]
    struct Capture {
        n: usize,
        ia: Vec<usize>,
        ja: Vec<usize>,
        a: Vec<f64>,
        b: Vec<f64>,
        stage: Vec<f64>,
        velocity: Vec<f64>,
        accepted: Vec<f64>,
    }

    #[derive(Default)]
    struct FirstSystem {
        solver: DefaultSolver,
        recorded: Option<(CsrMatrix, Vec<f64>)>,
    }

    impl LinearSolver for FirstSystem {
        fn name(&self) -> &'static str {
            self.solver.name()
        }

        fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
            self.solver.analyze(pattern)
        }

        fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
            self.solver.factor(matrix)
        }

        fn solve(&mut self, rhs: &[f64], solution: &mut [f64]) -> Result<(), SolverError> {
            self.solver.solve(rhs, solution)
        }

        fn factor_solve(
            &mut self,
            matrix: &CsrMatrix,
            rhs: &[f64],
            solution: &mut [f64],
        ) -> Result<(), SolverError> {
            if self.recorded.is_none() {
                self.recorded = Some((matrix.clone(), rhs.to_vec()));
            }
            self.solver.factor_solve(matrix, rhs, solution)
        }
    }

    let path = |name: &str| PathBuf::from(std::env::var_os(name).unwrap());
    for (label, passes, solves) in [("3R", 4, 5), ("JH", 10, 13)] {
        let capture: Capture = serde_json::from_slice(
            &std::fs::read(path(&format!("FAST_UNSTEADY_Q1D_CROSSING_{label}_FIRST"))).unwrap(),
        )
        .unwrap();
        let bundle = Bundle::open(
            &path(&format!("FAST_UNSTEADY_Q1D_CROSSING_{label}_P01")),
            None,
        )
        .unwrap();
        let grid = Grid::read(&bundle.h5).unwrap();
        let geometry =
            XGeometry::read_with_crossings(&bundle.summary.execution_sidecar.path).unwrap();
        let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
        let crossings = read_crossings(&bundle, &grid).unwrap();
        let profile = FaceProfile::computed_with_crossings(&bundle).unwrap();
        let computed = profile
            .cell_stages_with_crossings(&grid, &crossings)
            .unwrap();
        assert_eq!(
            computed,
            capture.stage[..capture.n],
            "{label} starting cells"
        );
        let previous = WetStepState::starting(computed, profile.velocities_ft_s(&grid).unwrap());
        for (actual, native) in previous.face_velocity_ft_s.iter().zip(&capture.velocity) {
            assert_eq!((*actual as f32).to_bits(), (*native as f32).to_bits());
        }
        let step = WetStep {
            grid: &grid,
            geometry: &geometry,
            boundaries: &boundaries,
            iteration: IterationLimits::read(&bundle.summary).unwrap(),
            gravity_ft_s2: 32.174,
        };
        let schedule = Schedule::read(&bundle.summary).unwrap();
        let time = schedule.steps().next().unwrap();
        let mut solver = FirstSystem::default();
        step.prepare_solver(&mut solver).unwrap();
        let result = step
            .advance_with_crossings(
                &mut solver,
                &previous,
                time.dt_seconds,
                time.elapsed_hours,
                CrossingStep {
                    crossings: &crossings,
                    starting_discharge_cfs: &profile.discharge_cfs,
                    warmup_weight: schedule.warmup_rating_weight(1),
                },
            )
            .unwrap();
        let (matrix, rhs) = solver.recorded.unwrap();
        let max_abs_diff = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        assert_eq!(matrix.pattern.n, capture.n);
        assert_eq!(
            matrix.pattern.row_ptr,
            capture.ia.iter().map(|i| i - 1).collect::<Vec<_>>()
        );
        assert_eq!(
            matrix.pattern.col_idx,
            capture.ja.iter().map(|i| i - 1).collect::<Vec<_>>()
        );
        let matrix_error = max_abs_diff(&matrix.values, &capture.a);
        let rhs_error = max_abs_diff(&rhs, &capture.b);
        let stage_error = max_abs_diff(&result.state.cell_stage_ft, &capture.accepted);
        println!(
            "{label}: matrix {matrix_error:.3e} ft^2, RHS {rhs_error:.3e} ft^3, accepted {stage_error:.3e} ft"
        );
        assert!(matrix_error < 5e-10, "{label}: {matrix_error} ft^2");
        assert!(rhs_error < 2e-8, "{label}: {rhs_error} ft^3");
        assert!(stage_error < 1e-11, "{label}: {stage_error} ft");
        assert_eq!((result.passes, result.solves), (passes, solves));
    }
}
