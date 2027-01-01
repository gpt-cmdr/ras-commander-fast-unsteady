//! The GPU engine of Mode 2b against the CPU one, bit for bit, on the made-up mesh of
//! `tests/ras2025.rs` — which already holds the CPU engine to HEC-RAS 2025's own numbers.
//!
//! The library (`fast_unsteady_gpu_ras2025`) is loaded the way a run loads it. Without one, the
//! comparisons skip and say so; the loader and quarantine tests always run. With one, device `-1`
//! (the library's host reference: the same bodies in a loop) always compares, and device 0
//! compares when an engine starts on it. Build the library with
//! `crates/fast-unsteady-gpu-dw-cuda/cuda/build_plugin.sh` (or `.ps1`) and set
//! `FAST_UNSTEADY_GPU_RAS2025_LIB` to run these in full.

#[path = "common/ras2025_case.rs"]
mod case;

use case::{Case, Scratch, i64_attr, write};
use fast_unsteady_swe_mode2::output::read_provenance;
use fast_unsteady_swe_mode2::ras2025::gpu::{GpuEngine, Library, run_gpu, run_on_device};
use fast_unsteady_swe_mode2::ras2025::{self, problem::Problem, run::Report};
use fast_unsteady_swe_mode2::{Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token};
use std::sync::Arc;

fn token() -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::Ras2025Explicit)
}

fn load(name: &str, case: &Case) -> Problem {
    let file = Scratch::new(name);
    write(&file.0, case);
    ras2025::load(&file.0).unwrap()
}

/// Every saved number of a report, as bits.
fn bits(r: &Report) -> Vec<u64> {
    let mut out: Vec<u64> = r.rows.time.iter().map(|x| x.to_bits()).collect();
    for rows in [
        &r.rows.depth,
        &r.rows.velocity,
        &r.rows.flow,
        &r.rows.culvert_flow,
        &r.rows.culvert_velocity,
        &r.rows.culvert_depth,
    ] {
        out.extend(rows.iter().flatten().map(|x| u64::from(x.to_bits())));
    }
    for x in [
        r.start_volume,
        r.end_volume,
        r.ledger.inflow,
        r.ledger.outflow,
        r.ledger.sources,
        r.ledger.not_entered,
        r.ledger.rain,
        r.ledger.rain_missed,
    ] {
        out.push(x.to_bits());
    }
    out
}

fn same(name: &str, cpu: &Report, gpu: &Report) {
    assert_eq!(
        (gpu.steps, gpu.retries, gpu.refined, gpu.warm_up_steps),
        (cpu.steps, cpu.retries, cpu.refined, cpu.warm_up_steps),
        "{name}: the step control parted"
    );
    let (a, b) = (bits(cpu), bits(gpu));
    assert_eq!(a.len(), b.len(), "{name}: the rows parted");
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x, y, "{name}: saved number {i} parted");
    }
}

/// The cases of `tests/ras2025.rs` that between them use plain and symmetric steps, advection on
/// and off, three levels, the outflow floor, a refinement, a refusal, an outlet, one global step and
/// turbulent mixing, the last two after a warm-up as well.
fn cases() -> Vec<(&'static str, Case)> {
    let dry = |flow| {
        let mut case = Case::new(true, true, 1, 1.0);
        (case.depth, case.flow) = (Some([0.0; 3]), flow);
        case
    };
    let outlet = |symmetric, implicit| {
        let mut case = Case::new(symmetric, true, 3, implicit);
        case.outlet = true;
        case.moving([3.0; 3], 5.0, [1500.0, 500.0])
    };
    let thin = [0.6, 0.3, 0.05];
    let warm = |case: Case| case.with("Boundary Conditions", i64_attr("Warmup Time", 40_000_000));
    let mut all = vec![
        ("fb", Case::new(false, false, 1, 1.0)),
        ("fbf", Case::new(true, true, 1, 1.0)),
        ("lts", Case::new(true, true, 3, 0.0)),
        ("surge", dry([4000.0, 6000.0])),
        ("trickle", dry([0.3, 0.6])),
        (
            "least-step",
            Case::new(true, true, 1, 0.0)
                .moving([0.3; 3], 20.0, [20.0, 40.0])
                .least_step(),
        ),
        (
            "finer",
            Case::new(true, true, 3, 0.0)
                .moving(thin, 25.0, [20.0, 40.0])
                .least_step(),
        ),
        (
            "plain-levels",
            Case::new(false, true, 3, 0.0).moving([2.0, 0.8, 0.1], 5.0, [300.0, 600.0]),
        ),
        ("outlet-fbf", outlet(true, 0.0)),
        ("outlet-plain", outlet(false, 1.0)),
        (
            "mixed-finer",
            Case::new(true, true, 3, 0.0)
                .moving(thin, 25.0, [300.0, 2000.0])
                .least_step()
                .mixed([20.0, 0.3, 0.1, 0.3]),
        ),
        (
            "mixed-refused",
            dry([4000.0, 6000.0]).global().mixed([2.0, 0.3, 0.1, 0.3]),
        ),
        (
            "mixed-warm-up",
            warm(outlet(true, 0.0).global().mixed([2.0, 0.3, 0.1, 0.05])),
        ),
        ("global-warm-up", warm(outlet(true, 0.0).global())),
        (
            "stage-tide",
            Case::new(false, true, 1, 1.0).stage([99.0, 106.0]),
        ),
        (
            "stage-lts",
            Case::new(true, true, 3, 0.0).stage([106.0, 96.0]),
        ),
        ("stage-dry", dry([4000.0, 6000.0]).stage([98.0, 103.0])),
        ("stage-warm-up", {
            let warm = case::i64_attr("Warmup Time", 40_000_000);
            Case::new(true, true, 3, 0.0)
                .stage([100.5, 103.0])
                .with("Boundary Conditions", warm)
        }),
        ("stage-outlet-plain", {
            let mut case = Case::new(false, true, 3, 1.0);
            case.outlet = true;
            case.outlet_line = [110.0, -5.0, 190.0, -5.0];
            case.moving([3.0; 3], 5.0, [1500.0, 500.0])
                .stage([101.0, 104.0])
        }),
        (
            "stage-finer",
            Case::new(true, true, 3, 0.0)
                .moving(thin, 25.0, [20.0, 40.0])
                .stage([99.0, 101.0])
                .least_step(),
        ),
        (
            "stage-global",
            Case::new(true, true, 1, 0.0).global().stage([99.0, 106.0]),
        ),
        (
            "stage-global-mixed",
            warm(Case::new(true, true, 1, 0.0))
                .global()
                .stage([106.0, 96.0])
                .mixed([2.0, 0.3, 0.1, 0.05]),
        ),
    ];
    all.extend(Case::mixed_and_global());
    all.extend(case::piped_cases());
    all.push((
        "rain-stage-mixing-culverts",
        Case::new(true, true, 1, 0.0)
            .global()
            .mixed([2.0, 0.3, 0.1, 0.05])
            .stage([106.0, 96.0])
            .piped()
            .rained_on(case::Rain::Constant(60.0, 1.0)),
    ));
    all.extend(
        case::rain_cases()
            .into_iter()
            .map(|(name, case, ..)| (name, case)),
    );
    all
}

fn library() -> Option<Arc<Library>> {
    match Library::load() {
        Ok(lib) => Some(lib),
        Err(e) => {
            eprintln!("ras2025 GPU comparisons skipped: {e}");
            None
        }
    }
}

#[test]
fn the_host_reference_gives_the_cpu_bits() {
    let Some(lib) = library() else { return };
    eprintln!(
        "comparing against {} (built with fmad: {})",
        lib.path().display(),
        lib.built_with_fmad()
    );
    for (name, case) in cases() {
        let p = load(&format!("gpu-{name}"), &case);
        let cpu = ras2025::run(&token(), &p).unwrap();
        let gpu = run_gpu(&token(), &p, lib.clone(), -1).unwrap();
        same(name, &cpu, &gpu);
    }
}

#[test]
fn first_step_dry_rain_matches_the_cpu_with_and_without_the_extra_key() {
    let Some(lib) = library() else { return };
    let mode = PhysicsMode::Ras2025Explicit;
    let opted = UnqualifiedMode2Token::from_allowed_features(
        mode,
        [case::DRY_RAIN_KEY, mode.feature_key()],
    )
    .unwrap();
    let global = Case::new(true, true, 1, 1.0)
        .global()
        .moving([0.0; 3], 0.0, [0.0; 2])
        .rained_on(case::Rain::Gridded(case::Raster::over_the_mesh(
            &[11.0, 18.0],
            54.0,
        )));
    let mut storms = vec![("first-step", case::dry_rain()), ("delayed-global", global)];
    storms.extend(case::rain_cases().into_iter().map(|(n, c, ..)| (n, c)));
    let mut devices = vec![-1];
    for (name, case) in storms {
        let p = load(&format!("gpu-dry-{name}"), &case);
        if name == "first-step" && GpuEngine::new(lib.clone(), &p, 0).is_ok() {
            devices.push(0);
        }
        for grant in [&token(), &opted] {
            let cpu = ras2025::run(grant, &p).unwrap();
            if grant.first_step_dry_rain() {
                assert_eq!(cpu.ledger.rain_missed, 0.0, "{name}");
            }
            for &device in &devices {
                let gpu = run_gpu(grant, &p, lib.clone(), device).unwrap();
                same(name, &cpu, &gpu);
            }
        }
    }
}

#[test]
fn a_cuda_device_gives_the_cpu_bits() {
    let Some(lib) = library() else { return };
    let first = &cases()[2]; // three symmetric levels with advection
    let p = load("gpu-device-probe", &first.1);
    let probe = run_gpu(&token(), &p, lib.clone(), 0);
    let probe = match probe {
        Ok(r) => r,
        Err(e) => {
            eprintln!("no CUDA device comparison: {e}");
            return;
        }
    };
    same(first.0, &ras2025::run(&token(), &p).unwrap(), &probe);
    for (name, case) in cases() {
        if name == first.0 {
            continue;
        }
        let p = load(&format!("gpu-dev-{name}"), &case);
        let cpu = ras2025::run(&token(), &p).unwrap();
        let gpu = run_gpu(&token(), &p, lib.clone(), 0).unwrap();
        same(name, &cpu, &gpu);
    }
}

/// The CPU engine refuses such a step as well: `engine.rs` tests it from inside.
#[test]
fn a_step_with_a_value_that_is_not_a_number_is_refused() {
    let Some(lib) = library() else { return };
    let p = load("gpu-nan", &Case::new(false, true, 1, 1.0));
    for device in [-1, 0] {
        let mut e = match GpuEngine::new(lib.clone(), &p, device) {
            Ok(e) => e,
            Err(e) if device == 0 => return eprintln!("no CUDA device comparison: {e}"),
            Err(e) => panic!("{e}"),
        };
        e.set(&p.depth, &p.velocity).unwrap();
        e.limits(0, 1.0).unwrap();
        assert!(e.step(1000, false).unwrap(), "device {device}");
        e.set(&p.depth, &vec![f64::NAN; p.velocity.len()]).unwrap();
        e.limits(0, 1.0).unwrap();
        assert!(!e.step(1000, false).unwrap(), "device {device}");
    }
}

#[test]
fn another_physics_opt_in_does_not_run_it_on_a_device() {
    let p = load("gpu-token", &Case::new(true, true, 1, 1.0));
    let other = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    // The token is checked before the library is loaded, so this refuses the same way with no
    // library anywhere near the test.
    let refused = run_on_device(&other, &p, 0).unwrap_err();
    assert!(matches!(
        refused,
        Mode2Error::NotOptedIn {
            mode: PhysicsMode::Ras2025Explicit
        }
    ));
}

#[test]
fn a_gpu_result_carries_the_quarantine_provenance() {
    let made_by = Mode2Provenance::new(&token(), "gpu");
    assert_eq!(made_by.engine, "gpu");
    assert!(!made_by.regulatory_parity_qualified());
    assert_eq!(made_by.formal_proof_packs(), "none");
    let receipt = made_by.receipt();
    assert_eq!(receipt["physics_mode"], "ras2025-explicit");
    assert_eq!(receipt["RegulatoryParityQualified"], false);
    assert_eq!(receipt["FormalProofPacks"], "none");
    // The writer takes it, and the file says which engine made it.
    let p = load("gpu-written-in", &Case::new(true, true, 1, 1.0));
    let r = ras2025::run(&token(), &p).unwrap();
    let out = Scratch::new("gpu-written-out");
    ras2025::output::write(&out.0, &p, &r, &made_by).unwrap();
    let said = read_provenance(&out.0).unwrap();
    assert_eq!(said["Engine"], "gpu");
}
