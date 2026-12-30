//! The verification suite of Mode 2: analytic problems, the island solver, the volume limiter and
//! the regulatory quarantine. Everything here runs on the CPU engine; the CUDA comparison is the
//! ignored test at the end (it needs the library) and the `m2_gpu` example.

use std::sync::Arc;

use fast_unsteady_swe_mode2::analytic::{GridSpec, grid};
use fast_unsteady_swe_mode2::island::kron_solve;
use fast_unsteady_swe_mode2::problems::{OnCpu, ponds_run, sheet_run, square_run, stoker_run};
use fast_unsteady_swe_mode2::{
    Config, Engine, HLL_PROOF_PACKS, Mode2Error, Mode2Provenance, NATIVE_702_PARITY_TIER,
    PhysicsMode, REFUSAL_EXIT_CODE, State, UnqualifiedMode2Token, output,
};

const SX: PhysicsMode = PhysicsMode::SweSx;
const HLL: PhysicsMode = PhysicsMode::SweHllTsg;

fn token(mode: PhysicsMode) -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(mode)
}

/// A small deterministic generator: the tests need awkward numbers, not random ones.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn stoker_bore_speed_converges_and_volume_closes() {
    for mode in [SX, HLL] {
        let mut last = f64::INFINITY;
        for (n, sub) in [(200, 4), (400, 8), (800, 16)] {
            let r = stoker_run(&OnCpu, mode, n, sub, &[], 1, |_| {})
                .unwrap()
                .report;
            assert_eq!(r["graded"], true, "{mode:?} N={n}: {}", r["grader_error"]);
            let err = r["bore_error_pct"].as_f64().unwrap().abs();
            assert!(err < 1.0, "{mode:?} N={n}: bore speed off by {err} %");
            assert!(
                r["mass_closure"].as_f64().unwrap() <= 1.0e-13,
                "{mode:?} N={n}: {}",
                r["mass_closure"]
            );
            assert!(r["min_volume"].as_f64().unwrap() >= 0.0);
            last = err;
        }
        // The gate: under half a percent on 800 cells.
        assert!(last < 0.5, "{mode:?} N=800: bore speed off by {last} %");
    }
}

#[test]
fn stoker_needs_its_momentum_advection() {
    // Without the advection the bore cannot be graded at all: the test of the term's presence.
    let r = stoker_run(&OnCpu, SX, 400, 8, &[], 1, |c| c.advect = false)
        .unwrap()
        .report;
    assert_eq!(r["graded"], false);
    assert!(r["mass_closure"].as_f64().unwrap() <= 1.0e-13);
}

#[test]
fn stiff_cells_in_the_bore_path_are_solved_as_micro_islands() {
    let n = 400;
    let refine = [n / 2 + n / 10, n / 2 + n / 5, n / 2 + 3 * n / 10];
    let r = stoker_run(&OnCpu, SX, n, 8, &refine, 8, |_| {})
        .unwrap()
        .report;
    assert_eq!(r["graded"], true, "{}", r["grader_error"]);
    assert!(
        r["bore_error_pct"].as_f64().unwrap().abs() < 1.5,
        "{}",
        r["bore_error_pct"]
    );
    assert!(r["mass_closure"].as_f64().unwrap() <= 1.0e-13);
    assert!(
        r["islands"].as_u64().unwrap() > 0,
        "the split cells must have been solved implicitly"
    );
    // Three split cells and their neighbours: a handful of unknowns, never a percolating set.
    assert!(
        r["implicit_cells_max"].as_u64().unwrap() <= 32,
        "{}",
        r["implicit_cells_max"]
    );
    // A strip is a tree: Kron reduction leaves no dense core.
    assert_eq!(r["kron_core_max"], 0);
    // The same cells forced explicit break the run: the islands are what carries it.
    let bad = stoker_run(&OnCpu, SX, n, 8, &refine, 8, |c| c.semi = false)
        .unwrap()
        .report;
    assert_eq!(bad["graded"], false);
}

#[test]
fn steep_sheet_flow_stays_inside_the_ritter_bound_with_tilt_only() {
    for dx in [10.0, 5.0] {
        let r = sheet_run(&OnCpu, HLL, dx, |_| {}).unwrap().report;
        assert_eq!(r["inside_bound"], true, "dx {dx}: {}", r["tips"]);
        assert_eq!(r["finite"], true);
        assert!(r["mass_closure"].as_f64().unwrap() <= 1.0e-13);
        assert!(r["min_volume"].as_f64().unwrap() >= 0.0);
    }
    // A flat surface in each cell runs away down the slope: the reason the tilt exists.
    let flat = sheet_run(&OnCpu, HLL, 5.0, |c| c.tilt = false)
        .unwrap()
        .report;
    assert_eq!(flat["inside_bound"], false);
}

#[test]
fn ponds_at_rest_keep_every_bit() {
    for mode in [SX, HLL] {
        for (dx, scale, shift) in [(10.0, 1.0, 0.0), (7.3, 0.731, 0.123_456_7)] {
            let r = ponds_run(&OnCpu, mode, 400, dx, scale, shift)
                .unwrap()
                .report;
            assert_eq!(r["bitwise_at_rest"], true, "{mode:?} dx {dx}");
            assert_eq!(r["max_abs_velocity"], 0.0);
            assert_eq!(r["max_volume_drift"], 0.0);
        }
    }
}

#[test]
fn a_two_dimensional_dam_break_keeps_its_symmetry_and_its_volume() {
    for mode in [SX, HLL] {
        let r = square_run(&OnCpu, mode, 32, 120, |_| {}).unwrap().report;
        assert_eq!(r["finite"], true);
        assert!(
            r["mass_closure"].as_f64().unwrap() <= 1.0e-13,
            "{mode:?}: {}",
            r["mass_closure"]
        );
        assert!(
            r["max_relative_asymmetry"].as_f64().unwrap() < 1.0e-12,
            "{mode:?}: {}",
            r["max_relative_asymmetry"]
        );
        assert!(
            r["max_speed"].as_f64().unwrap() > 0.1,
            "the dam break must move"
        );
    }
}

#[test]
fn the_thread_count_does_not_change_a_bit() {
    // 96 x 96 cells: large enough for the kernels to split across threads.
    let one = square_run(&OnCpu, SX, 96, 12, |c| c.threads = 1)
        .unwrap()
        .state;
    let four = square_run(&OnCpu, SX, 96, 12, |c| c.threads = 4)
        .unwrap()
        .state;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&one.vol), bits(&four.vol));
    assert_eq!(bits(&one.eta), bits(&four.eta));
    assert_eq!(bits(&one.u), bits(&four.u));
    assert_eq!(bits(&one.qlag), bits(&four.qlag));
}

/// Dense solve with partial pivoting, the reference for the Kron reduction.
fn dense(n: usize, diag: &[f64], edges: &[(u32, u32, f64)], rhs: &[f64]) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = diag[i];
    }
    for &(i, j, w) in edges {
        let (i, j) = (i as usize, j as usize);
        a[i * n + i] += w;
        a[j * n + j] += w;
        a[i * n + j] -= w;
        a[j * n + i] -= w;
    }
    let mut b = rhs.to_vec();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&x, &y| a[x * n + k].abs().total_cmp(&a[y * n + k].abs()))
            .unwrap();
        for j in 0..n {
            a.swap(k * n + j, p * n + j);
        }
        b.swap(k, p);
        for i in k + 1..n {
            let m = a[i * n + k] / a[k * n + k];
            for j in k..n {
                a[i * n + j] -= m * a[k * n + j];
            }
            b[i] -= m * b[k];
        }
    }
    for k in (0..n).rev() {
        for j in k + 1..n {
            b[k] -= a[k * n + j] * b[j];
        }
        b[k] /= a[k * n + k];
    }
    b
}

#[test]
fn kron_reduction_solves_islands_exactly() {
    let mut rng = Lcg(7);
    // (cells, edges as pairs, expected core): a path, a star, a ring, a ladder, a grid, a clique.
    let path: Vec<(u32, u32)> = (0..11).map(|i| (i, i + 1)).collect();
    let star: Vec<(u32, u32)> = (1..9).map(|i| (0, i)).collect();
    let ring: Vec<(u32, u32)> = (0..9).map(|i| (i, (i + 1) % 9)).collect();
    let mut grid5 = Vec::new();
    for j in 0..5u32 {
        for i in 0..5u32 {
            if i + 1 < 5 {
                grid5.push((j * 5 + i, j * 5 + i + 1));
            }
            if j + 1 < 5 {
                grid5.push((j * 5 + i, (j + 1) * 5 + i));
            }
        }
    }
    let clique: Vec<(u32, u32)> = (0..7u32)
        .flat_map(|i| (i + 1..7).map(move |j| (i, j)))
        .collect();
    for (name, n, pairs, tree) in [
        ("path", 12, path, true),
        ("star", 9, star, true),
        ("ring", 9, ring, true),
        ("grid", 25, grid5, false),
        ("clique", 7, clique, false),
    ] {
        for scale in [1.0, 1.0e-6, 1.0e6] {
            let edges: Vec<(u32, u32, f64)> = pairs
                .iter()
                .map(|&(i, j)| (i, j, scale * (0.1 + rng.next())))
                .collect();
            let diag: Vec<f64> = (0..n).map(|_| scale * (0.05 + rng.next())).collect();
            let rhs: Vec<f64> = (0..n).map(|_| scale * (rng.next() - 0.5)).collect();
            let (x, core) = kron_solve(n, &diag, &edges, &rhs, 256).unwrap();
            let want = dense(n, &diag, &edges, &rhs);
            for i in 0..n {
                assert!(
                    (x[i] - want[i]).abs() <= 1.0e-11 * want[i].abs().max(1.0),
                    "{name} x{scale}: unknown {i}: {} against {}",
                    x[i],
                    want[i]
                );
            }
            if tree {
                assert_eq!(
                    core, 0,
                    "{name}: cells of at most two neighbours leave no core"
                );
            } else {
                assert!(core > 0 && core <= n, "{name}: core {core}");
            }
        }
    }
    // A core larger than the limit is refused with its size, never solved approximately.
    let big: Vec<(u32, u32, f64)> = (0..7u32)
        .flat_map(|i| (i + 1..7).map(move |j| (i, j, 1.0)))
        .collect();
    let refused = kron_solve(7, &[1.0; 7], &big, &[1.0; 7], 3).unwrap_err();
    assert!(refused > 3);
}

/// A strip of `n` flat cells `dx` long and one wide, at rest but for a gentle stage slope.
fn strip(n: usize, dx: f64, depth: f64) -> (Arc<fast_unsteady_swe_mode2::Mesh>, Vec<f64>) {
    let spec = GridSpec {
        xs: (0..=n).map(|i| i as f64 * dx).collect(),
        ys: vec![0.0, 1.0],
        node_z: None,
        cell_z: Some(vec![0.0; n]),
        manning: 0.02,
        gravity: 9.81,
        table_rows: 2,
    };
    let mesh = Arc::new(grid(&spec).unwrap());
    let eta = (0..n)
        .map(|i| depth + 0.05 * (i as f64 / n as f64))
        .collect();
    (mesh, eta)
}

#[test]
fn a_river_like_mesh_is_refused_and_left_untouched() {
    // Deep water over short cells at a long step: every wet cell would have to go implicit. That
    // is a river mesh, not a micro-island case, and swe-sx refuses it.
    let (mesh, eta) = strip(600, 0.5, 4.0);
    let tk = token(SX);
    let cfg = Config::new(&tk, 9.81);
    let st0 = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let mut engine = Engine::cpu(&tk, mesh.clone(), cfg, st0.clone()).unwrap();
    let err = engine.step(1.0).unwrap_err();
    match &err {
        Mode2Error::Percolation {
            implicit_cells,
            wet_cells,
            limit_fraction,
            step,
        } => {
            assert!(
                *implicit_cells as f64 > 0.5 * *wet_cells as f64,
                "{implicit_cells} of {wet_cells}"
            );
            assert_eq!((*limit_fraction, *step), (0.10, 0));
        }
        other => panic!("expected a percolation refusal, got {other}"),
    }
    assert!(err.is_refusal());
    assert_eq!(err.exit_code(), REFUSAL_EXIT_CODE);
    assert!(err.to_string().contains("hecras-702"), "{err}");
    // The refusal changed nothing: the state is the initial one, bit for bit.
    let after = engine.state().unwrap();
    assert_eq!(
        after.vol.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        st0.vol.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(after.eta, st0.eta);
    assert_eq!((engine.steps(), engine.time()), (0, 0.0));
    // The same mesh at an explicit step is no percolation case and runs.
    let rep = engine.step(0.01).unwrap();
    assert_eq!(rep.implicit_wet_cells, 0);
}

#[test]
fn no_volume_goes_below_zero_whatever_the_step() {
    // Hostile runs: a bumpy bed that is partly dry, large velocities in every direction, and a
    // step far beyond any stability limit. The scheme is then wrong, and the limiter must still
    // hold: no cell below zero, no number that is not a number, volume conserved to rounding.
    let n = 28;
    for mode in [SX, HLL] {
        for (seed, factor) in [(11u64, 5.0), (23, 40.0), (97, 400.0)] {
            let mut rng = Lcg(seed);
            let nodes: Vec<f64> = (0..=n).map(|i| i as f64 * 3.0).collect();
            let spec = GridSpec {
                xs: nodes.clone(),
                ys: nodes,
                node_z: None,
                cell_z: Some((0..n * n).map(|_| 1.3 * rng.next()).collect()),
                manning: 0.03,
                gravity: 9.81,
                table_rows: 2,
            };
            let mesh = Arc::new(grid(&spec).unwrap());
            let eta: Vec<f64> = (0..n * n)
                .map(|c| {
                    if rng.next() < 0.6 {
                        mesh.bed[c] + 2.0 * rng.next()
                    } else {
                        mesh.bed[c]
                    }
                })
                .collect();
            let u: Vec<f64> = (0..mesh.nf).map(|_| 60.0 * (rng.next() - 0.5)).collect();
            let tk = token(mode);
            let mut cfg = Config::new(&tk, 9.81);
            cfg.semi = false; // explicit everywhere: the limiter alone stands between the step and a negative volume
            let st0 = State::from_stage(&mesh, &eta, &u, None).unwrap();
            let v0 = st0.volume(&mesh);
            let mut engine = Engine::cpu(&tk, mesh.clone(), cfg, st0).unwrap();
            let mut limited = 0;
            for _ in 0..30 {
                let dt = factor / engine.wave_rate().max(1.0e-9);
                limited += engine.step(dt).unwrap().finish.limited;
                let st = engine.state().unwrap();
                assert!(
                    st.vol.iter().all(|v| *v >= 0.0 && v.is_finite()),
                    "{mode:?} seed {seed}: a volume below zero"
                );
                assert!(
                    st.u.iter().chain(&st.eta).all(|v| v.is_finite()),
                    "{mode:?} seed {seed}: not a number"
                );
            }
            let v1 = engine.state().unwrap().volume(&mesh);
            assert!(
                (v1 - v0).abs() <= 1.0e-12 * v0,
                "{mode:?} seed {seed}: volume {v0} became {v1}"
            );
            assert!(
                limited > 0,
                "{mode:?} seed {seed}: the limiter was never needed, the test is too gentle"
            );
        }
    }
}

#[test]
fn the_opt_in_is_mandatory_and_names_its_physics() {
    // No key, or the keys of something else: a refusal with exit code 3.
    for keys in [
        vec![],
        vec!["solver.gpu_swe", "event.2d_rainfall"],
        vec!["physics.swe_hll_tsg"],
    ] {
        let err =
            UnqualifiedMode2Token::from_allowed_features(SX, keys.iter().copied()).unwrap_err();
        assert_eq!(err, Mode2Error::NotOptedIn { mode: SX });
        assert_eq!(err.exit_code(), 3);
        assert!(
            err.to_string()
                .contains("--allow-unqualified-feature physics.swe_sx"),
            "{err}"
        );
    }
    assert!(UnqualifiedMode2Token::from_allowed_features(SX, ["physics.swe_sx"]).is_ok());
    assert!(UnqualifiedMode2Token::from_allowed_features(HLL, ["physics.mode2"]).is_ok());
    // A token for one physics does not start the other.
    let (mesh, eta) = strip(8, 5.0, 1.0);
    let hll = token(HLL);
    let sx = token(SX);
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let wrong = Engine::cpu(&hll, mesh.clone(), Config::new(&sx, 9.81), st.clone());
    assert_eq!(wrong.err(), Some(Mode2Error::NotOptedIn { mode: SX }));
    assert!(Engine::cpu(&sx, mesh, Config::new(&sx, 9.81), st).is_ok());
}

#[test]
fn every_result_says_it_is_not_parity_qualified() {
    let (mesh, eta) = strip(12, 5.0, 1.0);
    let tk = token(HLL);
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let mut engine = Engine::cpu(&tk, mesh.clone(), Config::new(&tk, 9.81), st).unwrap();
    engine.step(0.05).unwrap();
    let provenance: Mode2Provenance = engine.provenance().clone();
    assert!(!provenance.regulatory_parity_qualified());
    let receipt = provenance.receipt();
    assert_eq!(receipt["regulatory_parity_eligible"], false);
    assert_eq!(receipt["RegulatoryParityQualified"], false);
    assert_eq!(
        receipt["Native702ParityTier"],
        "NON_PARITY_CONSERVATIVE_SWE"
    );
    assert_eq!(receipt["physics_mode"], "swe-hll-tsg");

    let dir = std::env::temp_dir().join(format!("fu-mode2-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mode2.hdf");
    let _ = std::fs::remove_file(&path);
    let state = engine.state().unwrap();
    output::write_results(&path, &mesh, &state, &provenance).unwrap();
    let attrs = output::read_provenance(&path).unwrap();
    assert_eq!(attrs["PhysicsMode"], "swe-hll-tsg");
    assert_eq!(attrs["RegulatoryParityQualified"], "0");
    assert_eq!(attrs["Native702ParityTier"], NATIVE_702_PARITY_TIER);
    assert_eq!(attrs["FormalProofPacks"], HLL_PROOF_PACKS);
    assert_eq!(attrs["Engine"], "cpu");
    let stages = output::read_stage(&path).unwrap();
    assert_eq!(
        stages.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        state.eta.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // A result is never written over another file.
    assert!(output::write_results(&path, &mesh, &state, &provenance).is_err());
    // Nor under the name of another physics or of an engine there is none of.
    let other = dir.join("crossed.hdf");
    let crossed = Mode2Provenance::new(&token(PhysicsMode::Ras2025Explicit), "cpu");
    let mut unknown = provenance.clone();
    unknown.engine = "opencl".into();
    for (by, say) in [(crossed, "swe-hll-tsg or swe-sx"), (unknown, "opencl")] {
        let e = output::write_results(&other, &mesh, &state, &by).unwrap_err();
        assert!(e.is_refusal() && e.to_string().contains(say), "{e}");
        assert!(!other.exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mode2_output_preserves_root_projection_and_keeps_quarantine_file_type() {
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_h5::Attr;

    const WKT1: &str = r#"PROJCS["NAD83 / Texas Central (ftUS)",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6269"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4269"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",29.6666666666667],PARAMETER["central_meridian",-100.333333333333],PARAMETER["standard_parallel_1",31.8833333333333],PARAMETER["standard_parallel_2",30.1166666666667],PARAMETER["false_easting",2296583.333],PARAMETER["false_northing",9842500],UNIT["US survey foot",0.304800609601219,AUTHORITY["EPSG","9003"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","2277"]]"#;

    let (mesh, eta) = strip(12, 5.0, 1.0);
    let tk = token(HLL);
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None).unwrap();
    let mut engine = Engine::cpu(&tk, mesh.clone(), Config::new(&tk, 9.81), st).unwrap();
    engine.step(0.05).unwrap();
    let provenance: Mode2Provenance = engine.provenance().clone();
    let state = engine.state().unwrap();

    let dir = std::env::temp_dir().join(format!("fu-mode2-proj-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // With Projection in input root attrs: preserved byte-for-byte; File Type stays Mode 2 quarantine.
    let with_proj = dir.join("with_proj.hdf");
    let input_root_attrs = vec![
        Attr::text("File Type", "HEC-RAS Results"),
        Attr::text("File Version", "HEC-RAS 7.0.2 October 2026"),
        Attr::text("Projection", WKT1),
        Attr::text("Units System", "US Customary"),
    ];
    output::write_results_with_root_attrs(
        &with_proj,
        &mesh,
        &state,
        &provenance,
        &input_root_attrs,
    )
    .unwrap();
    let h = H5::open(&with_proj).unwrap();
    let root = h.attrs("").unwrap();
    assert_eq!(
        root.get("File Type").and_then(|v| v.as_text()),
        Some(output::FILE_TYPE)
    );
    assert_eq!(root.get("Projection").and_then(|v| v.as_text()), Some(WKT1));
    assert_eq!(
        root.get("Units System").and_then(|v| v.as_text()),
        Some("US Customary")
    );
    assert_eq!(
        root.get("File Version").and_then(|v| v.as_text()),
        Some("HEC-RAS 7.0.2 October 2026")
    );

    // Without Projection in input root attrs: no Projection attribute added.
    let without_proj = dir.join("without_proj.hdf");
    let no_proj_attrs = vec![
        Attr::text("File Type", "HEC-RAS Results"),
        Attr::text("Units System", "US Customary"),
    ];
    output::write_results_with_root_attrs(
        &without_proj,
        &mesh,
        &state,
        &provenance,
        &no_proj_attrs,
    )
    .unwrap();
    let h2 = H5::open(&without_proj).unwrap();
    let root2 = h2.attrs("").unwrap();
    assert!(!root2.contains_key("Projection"));
    assert_eq!(
        root2.get("File Type").and_then(|v| v.as_text()),
        Some(output::FILE_TYPE)
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// CPU against the CUDA library, bit for bit: the final states of separate runs, and then every
/// half step of both engines driven in lockstep. Needs the library: set
/// `FAST_UNSTEADY_GPU_MODE2_LIB`. Runs on the library's host reference, and on the device named
/// by `FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE` when that is set.
#[test]
#[ignore = "needs the Mode 2 CUDA library (FAST_UNSTEADY_GPU_MODE2_LIB)"]
fn the_cuda_library_gives_the_bits_of_the_cpu_engine() {
    use fast_unsteady_swe_mode2::Tally;
    use fast_unsteady_swe_mode2::gpu::{Library, OnBoth, OnCuda, bit_differences};
    use std::sync::atomic::Ordering;
    let lib = Library::load().unwrap();
    let mut devices = vec![-1];
    if let Ok(d) = std::env::var("FAST_UNSTEADY_GPU_MODE2_TEST_DEVICE") {
        devices.push(d.parse().unwrap());
    }
    for device in devices {
        let dev = OnCuda {
            lib: lib.clone(),
            device,
        };
        let n = 200;
        let refine = [n / 2 + n / 10, n / 2 + n / 5];
        let pairs = [
            (
                stoker_run(&OnCpu, SX, n, 4, &refine, 8, |_| {}).unwrap(),
                stoker_run(&dev, SX, n, 4, &refine, 8, |_| {}).unwrap(),
            ),
            (
                stoker_run(&OnCpu, HLL, n, 4, &[], 1, |_| {}).unwrap(),
                stoker_run(&dev, HLL, n, 4, &[], 1, |_| {}).unwrap(),
            ),
            (
                sheet_run(&OnCpu, HLL, 10.0, |_| {}).unwrap(),
                sheet_run(&dev, HLL, 10.0, |_| {}).unwrap(),
            ),
            (
                square_run(&OnCpu, SX, 24, 60, |_| {}).unwrap(),
                square_run(&dev, SX, 24, 60, |_| {}).unwrap(),
            ),
            (
                square_run(&OnCpu, HLL, 24, 60, |_| {}).unwrap(),
                square_run(&dev, HLL, 24, 60, |_| {}).unwrap(),
            ),
            (
                ponds_run(&OnCpu, SX, 100, 7.3, 0.731, 0.123_456_7).unwrap(),
                ponds_run(&dev, SX, 100, 7.3, 0.731, 0.123_456_7).unwrap(),
            ),
        ];
        for (k, (cpu, gpu)) in pairs.iter().enumerate() {
            assert_eq!(
                bit_differences(&cpu.state, &gpu.state),
                vec![],
                "device {device}, problem {k}"
            );
            assert_eq!(
                gpu.report["engine"],
                if device >= 0 {
                    "cuda"
                } else {
                    "cuda-host-reference"
                }
            );
        }
        // In lockstep a difference would end the run with the step and the array it is in.
        let tally = Arc::new(Tally::default());
        let both = OnBoth {
            lib: lib.clone(),
            device,
            tally: tally.clone(),
        };
        let run = stoker_run(&both, SX, n, 4, &refine, 8, |_| {}).unwrap();
        assert_eq!(run.report["engine"], "lockstep");
        square_run(&both, HLL, 24, 60, |_| {}).unwrap();
        assert_eq!(
            tally.steps.load(Ordering::Relaxed),
            160 + 60,
            "device {device}"
        );
        assert!(tally.values.load(Ordering::Relaxed) > 1_000_000);
    }
}
