#![cfg(any(feature = "faer", feature = "mkl-link"))]

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_fd1d::steady::XGeometry;
use fast_unsteady_fv1d::boundary::{self, Boundary};
use fast_unsteady_fv1d::clock::Schedule;
use fast_unsteady_fv1d::continuity::{CellStorage, Continuity, FaceFlux, IterationLimits};
use fast_unsteady_fv1d::grid::Grid;
use fast_unsteady_fv1d::initial::FaceProfile;
use fast_unsteady_fv1d::step::{WetStep, WetStepState};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use serde::Deserialize;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

const CASES: [(&str, &str, &str, usize, usize); 2] = [
    ("JH_p04_fv", "cap2", "FAST_UNSTEADY_Q1D_JH_HDF", 10, 41),
    ("3R_p02_fv", "cap1", "FAST_UNSTEADY_Q1D_3R_HDF", 18, 39),
];

#[derive(Deserialize)]
struct Capture {
    phase: i32,
    mtype: i32,
    prec: usize,
    n: usize,
    nnz: usize,
    pattern: String,
    inst: String,
    stem: String,
    ticks: u64,
}

struct System {
    matrix: CsrMatrix,
    rhs: Vec<f64>,
    expected: Vec<f64>,
    ticks: u64,
}

fn read<const N: usize, T>(root: &Path, file: &str, parse: impl Fn([u8; N]) -> T) -> Vec<T> {
    let bytes = fs::read(root.join(file)).unwrap();
    let (parts, extra) = bytes.as_chunks::<N>();
    assert!(extra.is_empty(), "{file}");
    parts.iter().copied().map(parse).collect()
}

fn load(root: &Path, plan: &str, capture: &str) -> (f64, Vec<System>) {
    let path = root.join(plan).join(capture);
    let events = fs::read_to_string(path.join("events.jsonl")).unwrap();
    let events: Vec<serde_json::Value> = events
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let ticks_per_second = events.iter().find(|e| e["kind"] == "hello").unwrap()["freq"]
        .as_f64()
        .unwrap();
    let systems = events
        .into_iter()
        .filter(|e| e["kind"] == "in" && (e["phase"] == 13 || e["phase"] == 23))
        .map(|e| {
            assert_eq!(e["error"], 0);
            let e: Capture = serde_json::from_value(e).unwrap();
            assert_eq!((e.mtype, e.prec), (2, 8));
            let one_to_zero = |raw| usize::try_from(i32::from_le_bytes(raw) - 1).unwrap();
            let row_ptr = read(
                &path,
                &format!("patterns/{}.ia.i32", e.pattern),
                one_to_zero,
            );
            let col_idx = read(
                &path,
                &format!("patterns/{}.ja.i32", e.pattern),
                one_to_zero,
            );
            let data = |kind| {
                read(
                    &path,
                    &format!("{}/{}.{kind}.f64", e.inst, e.stem),
                    f64::from_le_bytes,
                )
            };
            let values = data("a");
            let rhs = data("b");
            let expected = data("x");
            assert_eq!(values.len(), e.nnz);
            assert_eq!(rhs.len(), e.n);
            assert_eq!(expected.len(), e.n);
            assert!(e.phase == 23 || e.stem.ends_with("_ph13"));
            let pattern = CsrPattern {
                n: e.n,
                row_ptr,
                col_idx,
            };
            System {
                matrix: CsrMatrix { pattern, values },
                rhs,
                expected,
                ticks: e.ticks,
            }
        })
        .collect();
    (ticks_per_second, systems)
}

fn verify(solver: &mut dyn LinearSolver, root: &Path, bitwise: bool) {
    for (plan, capture, _, n, count) in CASES {
        let (freq, systems) = load(root, plan, capture);
        assert_eq!(systems.len(), count, "{plan} capture coverage");
        assert_eq!(systems[0].matrix.pattern.n, n);
        solver.analyze(&systems[0].matrix.pattern).unwrap();
        let mut x = vec![0.0; n];
        let (identical, max_error, max_relative_residual) = replay(solver, &systems, &mut x);
        assert!(
            max_relative_residual <= 1e-12,
            "{plan}: residual {max_relative_residual:e}"
        );
        if bitwise {
            assert_eq!(identical, count, "{plan}: max |Δx|={max_error:e}");
        } else {
            assert!(max_error <= 1e-12, "{plan}: max |Δx|={max_error:e}");
        }

        // Report the same captured phase-23 systems after symbolic setup. Native ticks include
        // the capture hook. The Rust timing runs the actual backend with data already in memory.
        let mut native: Vec<_> = systems[1..].iter().map(|s| s.ticks as f64 / freq).collect();
        native.sort_by(f64::total_cmp);
        let repeat = 128;
        let mut samples = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            for _ in 0..repeat {
                for s in &systems[1..] {
                    solver.factor_solve(&s.matrix, &s.rhs, &mut x).unwrap();
                    black_box(&x);
                }
            }
            samples.push(start.elapsed().as_secs_f64() / (repeat * (count - 1)) as f64);
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{plan} {} n={n} bitwise={identical}/{count} max_abs_dx={max_error:.3e} max_rel_residual={max_relative_residual:.3e} native_us={:.3} rust_us={:.3}",
            solver.name(),
            native[native.len() / 2] * 1e6,
            samples[samples.len() / 2] * 1e6,
        );
    }
}

fn replay(solver: &mut dyn LinearSolver, systems: &[System], x: &mut [f64]) -> (usize, f64, f64) {
    let (mut identical, mut max_error, mut max_relative_residual) = (0, 0.0_f64, 0.0_f64);
    for (call, system) in systems.iter().enumerate() {
        solver.factor_solve(&system.matrix, &system.rhs, x).unwrap();
        let same = x
            .iter()
            .zip(&system.expected)
            .all(|(&a, &b)| a.to_bits() == b.to_bits());
        identical += usize::from(same);
        for (&a, &b) in x.iter().zip(&system.expected) {
            assert!(
                a.is_finite(),
                "non-finite correction in captured solve {}",
                call + 1
            );
            max_error = max_error.max((a - b).abs());
        }
        let residual = relative_residual(system, x);
        assert!(
            residual.is_finite(),
            "non-finite residual in captured solve {}",
            call + 1
        );
        max_relative_residual = max_relative_residual.max(residual);
    }
    (identical, max_error, max_relative_residual)
}

fn relative_residual(system: &System, x: &[f64]) -> f64 {
    let p = &system.matrix.pattern;
    let mut product = vec![0.0; p.n];
    for i in 0..p.n {
        for k in p.row_ptr[i]..p.row_ptr[i + 1] {
            let j = p.col_idx[k];
            let value = system.matrix.values[k];
            product[i] += value * x[j];
            if i != j {
                product[j] += value * x[i];
            }
        }
    }
    let sq_norm = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    for (product, &rhs) in product.iter_mut().zip(&system.rhs) {
        *product -= rhs;
    }
    (sq_norm(&product) / sq_norm(&system.rhs)).sqrt()
}

#[test]
#[ignore = "requires retained native Q1D geometry and captures"]
fn bundle_topology_and_boundaries_match_native_inputs() {
    let captures = capture_root();
    for (plan, capture, hdf_env, n, count) in CASES {
        let path: PathBuf = std::env::var_os(hdf_env).expect(hdf_env).into();
        let hdf = H5::open(&path).unwrap();
        let grid = Grid::read(&hdf).unwrap_or_else(|err| panic!("{plan}: {err}"));
        let pattern = grid.matrix_pattern();
        assert_eq!(pattern.n, n, "{plan}");
        pattern.validate_spd_upper().unwrap();
        let (_, systems) = load(&captures, plan, capture);
        assert_eq!(systems.len(), count, "{plan}");
        for system in &systems {
            assert_eq!(pattern, system.matrix.pattern, "{plan}");
        }
        let expected = if plan == "JH_p04_fv" {
            [
                (0, true, 0.00262_f32),
                (7, false, 0.0004),
                (11, false, 0.0008),
            ]
        } else {
            [
                (0, true, 0.000525_f32),
                (6, true, 0.001),
                (19, false, 0.0004),
            ]
        };
        let boundaries = boundary::read(&hdf, &grid).unwrap();
        assert_eq!(
            boundaries.iter().flatten().count(),
            expected.len(),
            "{plan}"
        );
        for (face, inflow, expected_slope) in expected {
            let slope = match (inflow, boundaries[face].as_ref().unwrap()) {
                (true, Boundary::FlowHydrograph { slope, samples }) => {
                    assert_eq!(samples.len(), 73, "{plan}");
                    assert_eq!(samples[0].elapsed_days, 0.0);
                    assert!(samples[0].discharge_cfs > 0.0);
                    *slope
                }
                (false, Boundary::NormalDepth { slope }) => *slope,
                (.., actual) => panic!("{plan}: unexpected boundary {actual:?} at face {face}"),
            };
            assert_eq!(slope.value(), f64::from(expected_slope), "{plan}");
        }

        check_continuity_matrix(&grid, &systems[0].matrix, plan);
    }
}

fn check_continuity_matrix(grid: &Grid, native: &CsrMatrix, plan: &str) {
    // Subtract captured face responses from the native diagonal to identify the storage term.
    // This checks the decomposition and HDF area values without inferring a stage solution.
    let p = &native.pattern;
    let diagonal = row_sums(native);
    let cells: Vec<_> = grid
        .cells()
        .iter()
        .zip(&diagonal)
        .map(|(table, &area)| {
            let row = table
                .rows()
                .iter()
                .min_by(|a, b| (a.area - area).abs().total_cmp(&(b.area - area).abs()))
                .unwrap();
            assert!(
                (row.area - area).abs() < 2e-9,
                "{plan}: unexpected storage area {area}"
            );
            CellStorage {
                previous_volume: row.volume,
                trial_volume: row.volume,
                trial_surface_area: row.area,
            }
        })
        .collect();
    let dt_seconds = 300.0;
    let fluxes: Vec<_> = grid
        .faces()
        .iter()
        .map(|face| {
            let response = face
                .upstream
                .zip(face.downstream)
                .map_or(0.0, |(up, down)| {
                    let (row, col) = (up.min(down), up.max(down));
                    let start = p.row_ptr[row];
                    let offset = p.col_idx[start..p.row_ptr[row + 1]]
                        .binary_search(&col)
                        .unwrap();
                    -native.values[start + offset] / dt_seconds
                });
            FaceFlux {
                discharge: 0.0,
                stage_response: response,
            }
        })
        .collect();
    let mut continuity = Continuity::new(grid);
    let (matrix, rhs) = continuity.assemble(dt_seconds, &cells, &fluxes).unwrap();
    for (value, expected) in matrix.values.iter().zip(&native.values) {
        assert!(
            (value - expected).abs() < 2e-9,
            "{plan}: {value} vs {expected}"
        );
    }
    assert!(rhs.iter().all(|&v| v == 0.0), "{plan}");
}

fn row_sums(matrix: &CsrMatrix) -> Vec<f64> {
    let p = &matrix.pattern;
    let mut sums: Vec<_> = p.row_ptr[..p.n].iter().map(|&i| matrix.values[i]).collect();
    for i in 0..p.n {
        for k in (p.row_ptr[i] + 1)..p.row_ptr[i + 1] {
            sums[i] += matrix.values[k];
            sums[p.col_idx[k]] += matrix.values[k];
        }
    }
    sums
}

#[test]
#[ignore = "requires finite-volume bundles and native results"]
fn steady_face_profile_matches_native() {
    const SD: &str =
        "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";
    let captures = capture_root();
    let oracle_names = ["FAST_UNSTEADY_Q1D_JH_ORACLE", "FAST_UNSTEADY_Q1D_3R_ORACLE"];
    for ((plan, capture, input, n, _), oracle) in CASES.into_iter().zip(oracle_names) {
        let path = |name| PathBuf::from(std::env::var_os(name).expect(name));
        let bundle = Bundle::open(&path(input), None).unwrap();
        let state = FaceProfile::computed(&bundle).unwrap();
        let hdf = H5::open(&path(oracle)).unwrap();
        for (field, values) in [("WSE", &state.elevation_ft), ("Q", &state.discharge_cfs)] {
            let (shape, rows) = hdf
                .f32_array(&format!("{SD}/Starting Differences {field}"))
                .unwrap();
            assert_eq!(shape, [3, values.len() as u64], "{input} {field}");
            for (face, (&computed, &expected)) in values.iter().zip(&rows).enumerate() {
                assert_eq!(
                    computed.to_bits(),
                    f64::from(expected).to_bits(),
                    "{input} face {} {field}: {computed} vs {expected}",
                    face + 1
                );
            }
        }

        // The mean of the computed bounding cross-section stages identifies the storage
        // segment for each ordinary reach cell in the first native matrix.
        let grid = Grid::read(&bundle.h5).unwrap();
        let (_, systems) = load(&captures, plan, capture);
        let areas = row_sums(&systems[0].matrix);
        let mut face_stages = vec![Vec::new(); n];
        for (face, &stage) in grid.faces().iter().zip(&state.elevation_ft) {
            for cell in [face.upstream, face.downstream].into_iter().flatten() {
                face_stages[cell].push(stage);
            }
        }
        let mut checked = 0;
        for (i, levels) in face_stages.iter().enumerate() {
            if let [left, right] = levels.as_slice() {
                let trial = grid.cells()[i].at_stage((left + right) * 0.5).unwrap();
                assert!(
                    (trial.surface_area - areas[i]).abs() < 2e-9,
                    "{plan}: cell {}",
                    i + 1
                );
                checked += 1;
            }
        }
        assert_eq!(checked, n - 1, "{plan}");
    }
}

#[test]
#[ignore = "requires the MixedFlow FV bundle and native results"]
fn mixed_flow_steady_face_profile_matches_native() {
    const SD: &str =
        "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections";
    let path = |name| PathBuf::from(std::env::var_os(name).expect(name));
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_MIXED_BUNDLE"), None).unwrap();
    let native = H5::open(&path("FAST_UNSTEADY_Q1D_MIXED_ORACLE")).unwrap();
    let profile = FaceProfile::computed(&bundle).unwrap();
    for (field, values) in [("WSE", profile.elevation_ft), ("Q", profile.discharge_cfs)] {
        let (shape, rows) = native
            .f32_array(&format!("{SD}/Starting Differences {field}"))
            .unwrap();
        assert_eq!(shape, [3, values.len() as u64], "MixedFlow {field}");
        for (face, (computed, expected)) in values.into_iter().zip(rows).enumerate() {
            assert_eq!(
                computed.to_bits(),
                f64::from(expected).to_bits(),
                "MixedFlow face {} {field}: {computed} vs {expected}",
                face + 1
            );
        }
    }
}

#[test]
#[ignore = "requires the MixedFlow FV bundle, native results and first Windows pressure capture"]
fn mixed_flow_stage_boundary_matches_first_native_system() {
    let path = |name| PathBuf::from(std::env::var_os(name).expect(name));
    let bundle = Bundle::open(&path("FAST_UNSTEADY_Q1D_MIXED_BUNDLE"), None).unwrap();
    let native = H5::open(&path("FAST_UNSTEADY_Q1D_MIXED_ORACLE")).unwrap();
    let captures = path("FAST_UNSTEADY_Q1D_MIXED_CAPTURES");
    let (_, systems) = load(&captures, "Mixed_p02_fv", "windows-first");

    let grid = Grid::read(&bundle.h5).unwrap();
    let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
    let Some(outlet @ Boundary::StageHydrograph { .. }) =
        boundaries.last().and_then(Option::as_ref)
    else {
        panic!("expected a downstream stage hydrograph");
    };
    let output = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    let (shape, stages) = native
        .f32_array(&format!("{output}/Cross Sections/Cells"))
        .unwrap();
    let interval_s =
        fast_unsteady_results::time::parse_interval(&bundle.summary.plan.output_interval).unwrap();
    assert_eq!(shape[0], 96);
    for (index, row) in stages.chunks_exact(shape[1] as usize).enumerate() {
        let hour = index as f64 * interval_s as f64 / 3600.0;
        let stage = outlet.stage_at_hours(hour).unwrap();
        assert_eq!(stage.to_bits(), f64::from(*row.last().unwrap()).to_bits());
    }

    let geometry = XGeometry::read(&bundle.summary.execution_sidecar.path).unwrap();
    let initial = FaceProfile::computed(&bundle).unwrap();
    let state = WetStepState::starting(
        initial.cell_stages(&grid).unwrap(),
        initial.velocities_ft_s(&grid).unwrap(),
    );
    let engine = WetStep {
        grid: &grid,
        geometry: &geometry,
        boundaries: &boundaries,
        iteration: IterationLimits::read(&bundle.summary).unwrap(),
        gravity_ft_s2: 32.174,
    };
    let time = Schedule::read(&bundle.summary)
        .unwrap()
        .steps()
        .next()
        .unwrap();
    let mut solver = FirstSystemCheck(&systems[0]);
    engine.prepare_solver(&mut solver).unwrap();
    let stopped = engine
        .advance(&mut solver, &state, time.dt_seconds, time.elapsed_hours)
        .unwrap_err();
    assert_eq!(stopped, "backend error: verified first MixedFlow system");
}

#[test]
#[ignore = "requires the MixedFlow FV pre-solve bundle"]
fn mixed_flow_inlet_search_matches_native_during_hydrograph_rise() {
    let path = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_Q1D_MIXED_BUNDLE").expect("MixedFlow FV pre-solve bundle"),
    );
    let bundle = Bundle::open(&path, None).unwrap();
    let grid = Grid::read(&bundle.h5).unwrap();
    let boundaries = boundary::read(&bundle.h5, &grid).unwrap();
    let inlet = boundaries[0].as_ref().unwrap();
    let time = Schedule::read(&bundle.summary).unwrap().steps();

    // Windows 7.0.2, one core, capture material-divergence. Step 1443
    // retained its search seed when the discharge first began rising.
    let mut seed = Some(71.86659244273011_f64 as f32);
    let frames = [
        (71.67872996731566, 71.87154238394069, 13.371878623962402),
        (71.65652436551132, 71.86906435009459, 13.394250869750977),
        (71.67096956393434, 71.86906437327501, 13.398894309997559),
        (71.67202463486912, 71.86906439643938, 13.40353775024414),
        (71.67854209599238, 71.86906428664807, 13.408182144165039),
    ];
    for (i, ((adjacent, stage, velocity), step)) in
        frames.into_iter().zip(time.skip(1443)).enumerate()
    {
        let forcing = inlet
            .inlet_forcing(&grid, 0, adjacent, step.elapsed_hours, seed)
            .unwrap();
        assert_eq!(forcing.stage_ft, stage, "step {} inlet stage", 1444 + i);
        assert_eq!(
            forcing.velocity_ft_s,
            velocity,
            "step {} inlet velocity",
            1444 + i
        );
        seed = Some(forcing.search_stage_ft);
    }
}

struct FirstSystemCheck<'a>(&'a System);

impl LinearSolver for FirstSystemCheck<'_> {
    fn name(&self) -> &'static str {
        "first-system-check"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        assert_eq!(pattern, &self.0.matrix.pattern);
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        assert_eq!(matrix.pattern, self.0.matrix.pattern);
        assert_bitwise(&matrix.values, &self.0.matrix.values, "matrix");
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], _x: &mut [f64]) -> Result<(), SolverError> {
        assert_bitwise(rhs, &self.0.rhs, "RHS");
        Err(SolverError::Backend(
            "verified first MixedFlow system".into(),
        ))
    }
}

fn assert_bitwise(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{label} entry {}",
            index + 1
        );
    }
}

fn capture_root() -> PathBuf {
    std::env::var_os("FAST_UNSTEADY_Q1D_CAPTURES")
        .expect("point FAST_UNSTEADY_Q1D_CAPTURES at the native captures directory")
        .into()
}

#[cfg(feature = "faer")]
#[test]
#[ignore = "requires retained native Q1D captures"]
fn faer_replays_native_q1d() {
    verify(
        &mut fast_unsteady_fv1d::DefaultSolver::default(),
        &capture_root(),
        false,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
#[ignore = "requires retained native Q1D captures and the oneMKL 2026.1 runtime"]
fn mkl_replays_native_q1d_bitwise() {
    verify(
        &mut fast_unsteady_fv1d::native_parity_solver(),
        &capture_root(),
        true,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
#[ignore = "requires the full retained Windows JunctionHydraulics capture and oneMKL 2026.1"]
fn mkl_replays_full_junction_hydraulics_capture_bitwise() {
    let root = PathBuf::from(
        std::env::var_os("FAST_UNSTEADY_Q1D_FULL_CAPTURE")
            .expect("point FAST_UNSTEADY_Q1D_FULL_CAPTURE at the Windows captures directory"),
    );
    let (_, systems) = load(&root, "JH_p04_fv", "p3-full");
    assert_eq!(systems.len(), 1513);
    let first = &systems[0].matrix.pattern;
    assert_eq!(first.n, 10);
    let mut solver = fast_unsteady_fv1d::native_parity_solver();
    solver.analyze(first).unwrap();
    let (identical, max_error, max_residual) = replay(&mut solver, &systems, &mut [0.0; 10]);
    assert_eq!(identical, systems.len(), "max |Δx|={max_error:e}");
    assert!(max_residual <= 1e-12, "relative residual {max_residual:e}");
    println!("JunctionHydraulics p04 FV: {identical} captured corrections bitwise");
}
