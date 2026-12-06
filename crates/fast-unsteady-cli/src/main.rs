//! `fast-unsteady`: command-line driver.
//!
//! Exit codes: 0 success; 1 usage or I/O error; 2 invalid or incomplete bundle; 3 refused (an
//! unsupported plan feature; nothing was written).

mod dispatch;

use dispatch::Route;
use fast_unsteady_2d::route::{Backend, Engine as Engine2d};
use fast_unsteady_bundle::{Bundle, BundleError};
use fast_unsteady_fd1d::{engine::Engine, libm, model::Model, report};
use fast_unsteady_fv1d::plan::PlanResult;
use fast_unsteady_results::{PLACEHOLDER_SOLUTION, PRODUCER, computed_1d, placeholder_1d};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// The `libm` block of the solve report. `two_d_pow` is present on 2D routes only.
fn libm_report(source: &libm::PowfSource, two_d: Option<&libm::PowfSource>) -> serde_json::Value {
    let mut report = json!({
        "unsteady_friction_powf": source,
        "steady_conveyance_powf": "fixed_two_thirds",
        "steady_other_powf": "f64_promoted",
    });
    if let Some(two_d) = two_d {
        report["two_d_pow"] = json!(two_d);
    }
    report
}

/// The report fields that would use Rust math although `--require-intel-libm` asks for Intel.
fn missing_intel_libm(
    friction: &libm::PowfSource,
    two_d: Option<&libm::PowfSource>,
) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if *friction == libm::PowfSource::Rust {
        missing.push("unsteady_friction_powf");
    }
    if two_d == Some(&libm::PowfSource::Rust) {
        missing.push("two_d_pow");
    }
    missing
}

fn intel_libm_detail(missing: &[&str]) -> String {
    format!(
        "--require-intel-libm: {} would use Rust math; set FAST_UNSTEADY_INTEL_LIBM to the \
         x64\\libmmd.dll shipped with HEC-RAS 7.0.2 (Windows only)",
        missing.join(" and ")
    )
}

/// `--require-intel-libm` refusal: nothing was written.
fn intel_libm_refused(libm: &serde_json::Value, missing: &[&str]) -> ExitCode {
    print(&json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": libm,
        "refusals": [{
            "key": "libm.intel_required",
            "detail": intel_libm_detail(missing),
            "support": "refused",
            "planned": "unknown",
        }],
    }));
    ExitCode::from(3)
}

/// One-line warning for a 2D route on Windows that runs on Rust `pow`/`powf`.
fn rust_2d_pow_warning(windows: bool, two_d: Option<&libm::PowfSource>) -> Option<&'static str> {
    (windows && two_d == Some(&libm::PowfSource::Rust)).then_some(
        "fast-unsteady: warning: the 2D engine uses Rust pow/powf because the Intel libm is not \
         loaded, so results can differ from native HEC-RAS 7.0.2; set FAST_UNSTEADY_INTEL_LIBM \
         (docs/libm.md)",
    )
}

const USAGE: &str = "\
ras-commander-fast-unsteady (1D finite difference, 1D finite volume, 2D diffusion wave and
SWE-ELM, and 1D finite difference coupled to 2D diffusion wave)

USAGE:
  fast-unsteady inspect <PLAN_HDF> [--x XNN]
      Open the pre-solve bundle (<project>.p##.tmp.hdf, or a completed <project>.p##.hdf),
      validate it, identify the .b## and .x## sidecars and print a JSON report.
  fast-unsteady capabilities <PLAN_HDF> [--x XNN] [--allow-unqualified-ruleset]
      Classify every plan feature as supported or refused (JSON). Exit 3 when refused.
      The report names the HEC-RAS rule set (ruleset): 7.0 for HEC-RAS 7.0.x bundles, 6.6
      for HEC-RAS 6.6 bundles. The 6.6 rule set covers 2D-only plans and is not yet
      qualified: it is refused unless --allow-unqualified-ruleset is given, and solve then
      records HEC-RAS 6.6 (unqualified) in the report and in Results/Unsteady.
      --allow-unqualified-feature KEY admits one unqualified 2D-only feature for a
      qualification run: event.2d_rainfall or plan.2d_adaptive_time_step. The capability
      report marks it admitted unqualified; nothing else is relaxed.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer] [--threads N] [--x XNN]
        [--rust-mode strict] [--spd-cache-mb N] [--allow-unqualified-ruleset] [--require-intel-libm]
        [--allow-unqualified-feature event.2d_rainfall|plan.2d_adaptive_time_step]...
        [--correct-face-courant-record]
      Refuse unsupported features before writing anything; otherwise run the engine the
      plan content selects (FD 1D, FV 1D, 2D DW, 2D SWE-ELM, or FD 1D + 2D DW) and write a
      native-layout Results tree. --solver picks the sparse linear solver for FV 1D, 2D, and
      FD 1D plans that select the PARDISO solver: mkl (the default; oneMKL PARDISO, the L1
      proof solver) or faer (opt-in; not bitwise on SWE-ELM and some FV plans, see the
      README). A build without linked oneMKL falls back to faer and says so. --backend and
      --fv-backend are deprecated aliases of --solver. engine_report.solver records the
      solver that ran and engine_report.solver_choice why. --rust-mode strict is the default
      (turbo is not in this build).
      --spd-cache-mb sets the per-thread byte budget of the SPD pattern cache (0: off).
      --ic-oracle applies to FD 1D only. --threads N gives SWE-ELM plans N workers for their
      face loops (default 1); the result is bitwise the one-thread result. Other routes
      run one worker.
      The initial stages are the steady backwater profile computed from the bundle; with
      --ic-oracle they are read from a native results HDF of the same plan instead (labelled).
      Native HEC-RAS defects are reproduced by default (docs/native-defects.md). A correction
      flag selects the corrected behaviour for one defect; the report's corrections field and
      the Results/Unsteady attribute Fast Unsteady Corrections record it.
      --correct-face-courant-record (ND-1): the 2D summary Maximum Face Courant keeps each
      face's largest Courant number (native compares it with the stored time of maximum).
      --require-intel-libm (or FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1) refuses, exit 3 with
      nothing written, unless the Intel libm named by FAST_UNSTEADY_INTEL_LIBM is loaded for
      every power function the route uses. libm in the report records the selection.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --placeholder [--x XNN]
      As P0: write a schema-only placeholder (every hydraulic value NaN, marked).
  fast-unsteady time <PLAN_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer] [--repeat N] [--x XNN]
        [--require-intel-libm]
      Load once, run the engine N times (default 20) and print wall-time statistics (JSON).
  fast-unsteady strip-results <PLAN_HDF> <OUT_TMP_HDF>
      Copy a plan HDF without its Results tree (derives a pre-solve-shaped HDF from a
      completed native run, for testing).
";

fn fail(code: u8, msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("fast-unsteady: {msg}");
    ExitCode::from(code)
}

fn bundle_error(e: BundleError) -> ExitCode {
    if let BundleError::Invalid(checks) = &e {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"verdict": "invalid", "validation": checks}))
                .unwrap()
        );
    }
    fail(2, e)
}

struct Args {
    positional: Vec<String>,
    x: Option<String>,
    out: Option<PathBuf>,
    placeholder: bool,
    ic_oracle: Option<PathBuf>,
    backend: Option<String>,
    repeat: usize,
    threads: usize,
    faer_threads: Option<usize>,
    rust_mode: String,
    spd_cache_mb: Option<usize>,
    allow_unqualified_ruleset: bool,
    allow_unqualified: Vec<String>,
    corrections: fast_unsteady_2d::corrections::Corrections,
    require_intel_libm: bool,
}

impl Args {
    fn dispatch_options(&self) -> dispatch::Options {
        let has = |key: &str| self.allow_unqualified.iter().any(|k| k == key);
        dispatch::Options {
            allow_unqualified_ruleset: self.allow_unqualified_ruleset,
            allow_unqualified_rain: has(fast_unsteady_2d::route::UNQUALIFIED_RAIN),
            allow_unqualified_adaptive: has(fast_unsteady_2d::route::UNQUALIFIED_ADAPTIVE),
        }
    }
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        positional: Vec::new(),
        x: None,
        out: None,
        placeholder: false,
        ic_oracle: None,
        backend: None,
        repeat: 20,
        threads: 1,
        faer_threads: None,
        rust_mode: "strict".into(),
        spd_cache_mb: None,
        allow_unqualified_ruleset: false,
        allow_unqualified: Vec::new(),
        corrections: Default::default(),
        require_intel_libm: false,
    };
    let mut it = args.iter();
    while let Some(s) = it.next() {
        match s.as_str() {
            "--x" => a.x = Some(it.next().ok_or("--x needs a value")?.clone()),
            "--out" => a.out = Some(it.next().ok_or("--out needs a value")?.into()),
            "--placeholder" => a.placeholder = true,
            "--allow-unqualified-ruleset" => a.allow_unqualified_ruleset = true,
            fast_unsteady_2d::corrections::CORRECT_FACE_COURANT_RECORD => {
                a.corrections.face_courant_record = true
            }
            "--allow-unqualified-feature" => {
                let key = it
                    .next()
                    .ok_or("--allow-unqualified-feature needs a capability key")?;
                if !dispatch::UNQUALIFIED_FEATURE_KEYS.contains(&key.as_str()) {
                    return Err(format!(
                        "--allow-unqualified-feature accepts {:?}, not {key}",
                        dispatch::UNQUALIFIED_FEATURE_KEYS
                    ));
                }
                a.allow_unqualified.push(key.clone());
            }
            "--require-intel-libm" => a.require_intel_libm = true,
            "--ic-oracle" => {
                a.ic_oracle = Some(it.next().ok_or("--ic-oracle needs a value")?.into())
            }
            flag @ ("--solver" | "--backend" | "--fv-backend") => {
                let backend = it.next().ok_or(format!("{flag} needs mkl or faer"))?;
                if !matches!(backend.as_str(), "faer" | "mkl") {
                    return Err(format!("unsupported solver {backend}"));
                }
                if a.backend.is_some() {
                    return Err("give one of --solver, --backend or --fv-backend".into());
                }
                a.backend = Some(backend.clone());
            }
            "--rust-mode" => {
                let mode = it.next().ok_or("--rust-mode needs strict")?;
                match mode.as_str() {
                    "strict" => a.rust_mode = mode.clone(),
                    "turbo" => {
                        return Err("--rust-mode turbo is not available in this build".into());
                    }
                    _ => return Err(format!("unknown rust mode {mode}")),
                }
            }
            "--spd-cache-mb" => {
                a.spd_cache_mb = Some(
                    it.next()
                        .ok_or("--spd-cache-mb needs a value")?
                        .parse()
                        .map_err(|_| "--spd-cache-mb needs an integer")?,
                );
            }
            "--threads" => {
                a.threads = it
                    .next()
                    .ok_or("--threads needs a value")?
                    .parse()
                    .map_err(|_| "--threads needs an integer")?;
                if a.threads == 0 {
                    return Err("--threads must be at least 1".into());
                }
            }
            "--faer-threads" => {
                let n: usize = it
                    .next()
                    .ok_or("--faer-threads needs a value")?
                    .parse()
                    .map_err(|_| "--faer-threads needs an integer")?;
                if n == 0 {
                    return Err("--faer-threads must be at least 1".into());
                }
                a.faer_threads = Some(n);
            }
            "--repeat" => {
                a.repeat = it
                    .next()
                    .ok_or("--repeat needs a value")?
                    .parse()
                    .map_err(|_| "--repeat needs an integer")?
            }
            f if f.starts_with("--") => return Err(format!("unknown flag {f}")),
            p => a.positional.push(p.to_owned()),
        }
    }
    Ok(a)
}

/// faer backend options and the factorization kinds analysed (faer builds only).
fn faer_report() -> serde_json::Value {
    #[cfg(feature = "faer")]
    {
        let o = fast_unsteady_linalg::faer_spd::options();
        let (simplicial, supernodal) = fast_unsteady_linalg::faer_spd::kind_counts();
        json!({
            "direct": o.direct,
            "supernodal": format!("{:?}", o.supernodal),
            "ordering": format!("{:?}", o.ordering),
            "tuned_relax": o.tuned_relax,
            "fast_1rhs_solve": o.fast_1rhs_solve,
            "threads": o.threads,
            "small_rhs": o.small_rhs,
            "analyses_simplicial": simplicial,
            "analyses_supernodal": supernodal,
        })
    }
    #[cfg(not(feature = "faer"))]
    serde_json::Value::Null
}

fn print(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}

/// The user-facing solver name (`mkl` or `faer`) for a backend label.
fn solver_of(backend: &str) -> &'static str {
    if backend.starts_with("mkl") || backend.starts_with("oneMKL") {
        "mkl"
    } else if backend.starts_with("faer") {
        "faer"
    } else {
        "native-skyline"
    }
}

/// Applies `--solver` to FD 1D plans that select the PARDISO solver (oneMKL by default).
fn select_fd_solver(requested: Option<&str>) -> Result<(), String> {
    use fast_unsteady_fd1d::{SparseBackend, set_sparse_backend};
    match requested {
        None => Ok(()),
        Some("mkl") => set_sparse_backend(SparseBackend::Mkl),
        Some("faer") => set_sparse_backend(SparseBackend::Faer),
        Some(other) => Err(format!("unsupported solver {other}")),
    }
}

fn solve_fv(
    b: &Bundle,
    backend: Option<&str>,
    crossings: bool,
) -> Result<(PlanResult, &'static str), String> {
    let solve = if crossings {
        fast_unsteady_fv1d::plan::solve_crossings
    } else {
        fast_unsteady_fv1d::plan::solve
    };
    // oneMKL PARDISO is the default whenever it is linked; faer is the opt-in.
    let default = if cfg!(feature = "mkl-link") {
        "mkl"
    } else {
        "faer"
    };
    let _ = (b, solve);
    match backend.unwrap_or(default) {
        #[cfg(feature = "faer")]
        "faer" => solve(b, &mut fast_unsteady_fv1d::DefaultSolver::default())
            .map(|r| (r, "faer-sparse-llt")),
        #[cfg(feature = "mkl-link")]
        "mkl" => {
            solve(b, &mut fast_unsteady_fv1d::native_parity_solver()).map(|r| (r, "mkl-pardiso"))
        }
        name => Err(format!("FV backend {name} is unavailable in this build")),
    }
}

/// A routed plan whose engine rejected it at solve time: nothing was written.
fn refused_at_solve(libm: &Option<serde_json::Value>, route: Route, detail: String) -> ExitCode {
    print(&json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": libm,
        "refusals": [{
            "key": "route.solve_rejected",
            "detail": format!("{}: {detail}", route.name()),
            "support": "refused",
            "planned": "unknown",
        }],
    }));
    ExitCode::from(3)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    // Profiling aid: FAST_UNSTEADY_PROFILE_REPEAT=N repeats a `solve` N times in one process
    // (the output is removed between runs) so a sampling profiler sees enough samples.
    let repeat: usize = std::env::var("FAST_UNSTEADY_PROFILE_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    if repeat > 1 && argv.first().map(String::as_str) == Some("solve") {
        let out = argv
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| argv.get(i + 1))
            .map(PathBuf::from);
        for _ in 1..repeat {
            let result = run(&argv);
            if result != ExitCode::SUCCESS {
                return result;
            }
            if let Some(o) = &out {
                let _ = std::fs::remove_file(o);
            }
        }
    }
    run(&argv)
}

fn run(argv: &[String]) -> ExitCode {
    let Some(cmd) = argv.first() else {
        eprint!("{USAGE}");
        return ExitCode::from(1);
    };
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match parse(&argv[1..]) {
        Ok(a) => a,
        Err(e) => return fail(1, format!("{e}\n\n{USAGE}")),
    };
    let require_intel_libm = match libm::intel_required_by_env() {
        Ok(by_env) => args.require_intel_libm || by_env,
        Err(e) => return fail(1, e),
    };
    if let Some(mb) = args.spd_cache_mb {
        let mut options = fast_unsteady_linalg::spd_reuse::Options::from_env();
        options.pattern_cache = mb > 0;
        options.budget_bytes = mb.saturating_mul(1 << 20);
        // The options are read by the first solver, after this point.
        let _ = fast_unsteady_linalg::spd_reuse::configure(options);
    }
    #[cfg(feature = "faer")]
    if let Some(n) = args.faer_threads {
        if n > 1 && !cfg!(feature = "faer-parallel") {
            return fail(
                1,
                "--faer-threads > 1 requires a build with the `faer-parallel` feature",
            );
        }
        let mut options = fast_unsteady_linalg::faer_spd::FaerOptions::from_env();
        options.threads = n;
        let _ = fast_unsteady_linalg::faer_spd::configure(options);
    }
    match cmd.as_str() {
        "inspect" | "capabilities" => {
            let [hdf] = args.positional.as_slice() else {
                return fail(1, USAGE);
            };
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let (caps, _) = match dispatch::assess(&b, args.dispatch_options()) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            if cmd == "inspect" {
                print(
                    &json!({"schema": "fast-unsteady-inspect/v1", "bundle": b.summary, "capabilities": caps}),
                );
                ExitCode::SUCCESS
            } else {
                print(&serde_json::to_value(&caps).unwrap());
                if caps.is_supported() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(3)
                }
            }
        }
        "solve" => {
            let [hdf] = args.positional.as_slice() else {
                return fail(1, USAGE);
            };
            let Some(out) = args.out.clone() else {
                return fail(1, "solve needs --out");
            };
            if out.exists() {
                return fail(1, format!("refusing to overwrite {}", out.display()));
            }
            let powf_source = if args.placeholder {
                None
            } else {
                match libm::try_source() {
                    Ok(source) => Some(source),
                    Err(e) => return fail(1, e),
                }
            };
            // Placeholder solves compute no hydraulics, so the requirement does not apply.
            if let Some(source) = powf_source.as_ref()
                && require_intel_libm
            {
                let missing = missing_intel_libm(source, None);
                if !missing.is_empty() {
                    return intel_libm_refused(&libm_report(source, None), &missing);
                }
            }
            let t_open = Instant::now();
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let open_s = t_open.elapsed().as_secs_f64();
            // Refusal happens here, before anything is read for writing or written.
            let (caps, route) = match dispatch::assess(&b, args.dispatch_options()) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            let Some(route) = route else {
                print(&json!({
                    "schema": "fast-unsteady-solve/v1",
                    "verdict": "refused",
                    "output_written": false,
                    "libm": null,
                    "refusals": caps.refusals().collect::<Vec<_>>(),
                }));
                return ExitCode::from(3);
            };
            if route != Route::Fd1d && (args.placeholder || args.ic_oracle.is_some()) {
                return fail(
                    1,
                    format!(
                        "--placeholder and --ic-oracle apply to FD 1D plans only (route {})",
                        route.name()
                    ),
                );
            }
            if route == Route::Fd1d
                && let Err(e) = select_fd_solver(args.backend.as_deref())
            {
                return fail(1, e);
            }
            let two_d_pow = matches!(route, Route::TwoD(_)).then(fast_unsteady_2d::libm_source);
            if let Some(source) = powf_source.as_ref() {
                let missing = missing_intel_libm(source, two_d_pow.as_ref());
                if require_intel_libm && !missing.is_empty() {
                    return intel_libm_refused(&libm_report(source, two_d_pow.as_ref()), &missing);
                }
            }
            if let Some(warning) = rust_2d_pow_warning(cfg!(windows), two_d_pow.as_ref()) {
                eprintln!("{warning}");
            }
            let t0 = Instant::now();
            let libm = powf_source
                .as_ref()
                .map(|source| libm_report(source, two_d_pow.as_ref()));
            let mut engine_report = serde_json::Value::Null;
            let mut xs_count = b.summary.cross_sections as usize;
            let tree = match route {
                Route::Fv1d { crossings } => {
                    let (result, backend) = match solve_fv(&b, args.backend.as_deref(), crossings) {
                        Ok(r) => r,
                        Err(e) => return refused_at_solve(&libm, route, e),
                    };
                    engine_report = json!({
                        "engine": "fv1d",
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "solver": solver_of(backend),
                        "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                        "backend": backend,
                        "ic_source": "computed",
                        "powf": powf_source,
                        "run_s": result.hydraulic_time.as_secs_f64(),
                        "simulation_steps": result.simulation_steps,
                        "warmup_steps": result.warmup_steps,
                        "solves": result.solves,
                    });
                    result.tree
                }
                Route::TwoD(engine) => {
                    let cells = fast_unsteady_2d::route::physical_cells(&b).ok();
                    let (backend, reason) = match args.backend.as_deref() {
                        Some(name) => (
                            Backend::parse(name).expect("--solver is validated"),
                            "--solver",
                        ),
                        None if Backend::Mkl.available() => (Backend::Mkl, "default"),
                        None if Backend::Faer.available() => (
                            Backend::Faer,
                            "default fallback: this build has no linked oneMKL",
                        ),
                        None => return refused_at_solve(&libm, route, "no 2D solver".into()),
                    };
                    let solved = match fast_unsteady_2d::route::solve(
                        &b,
                        engine,
                        backend,
                        args.threads,
                        args.corrections,
                    ) {
                        Ok(s) => s,
                        Err(e) => return refused_at_solve(&libm, route, e),
                    };
                    eprint!("{}", fast_unsteady_2d::prof::report());
                    let reuse = fast_unsteady_linalg::spd_reuse::options();
                    let stats = fast_unsteady_linalg::spd_reuse::cache_stats();
                    engine_report = json!({
                        "engine": engine.name(),
                        "route": route.name(),
                        "rust_mode": args.rust_mode,
                        "backend": backend.name(),
                        "solver": backend.name(),
                        "solver_choice": reason,
                        "cells": cells,
                        "spd_reuse": {
                            "pattern_cache": reuse.pattern_cache,
                            "factor_skip": reuse.skip_equal,
                            "budget_bytes": reuse.budget_bytes,
                            "hits": stats.hits,
                            "misses": stats.misses,
                            "evictions": stats.evictions,
                            "oversize": stats.oversize,
                            "skipped_factorizations": stats.skipped_factorizations,
                            "peak_bytes": stats.peak_bytes,
                        },
                        "faer": faer_report(),
                        "linear_solver": solved.linear_solver,
                        "mkl_threads": (backend == Backend::Mkl)
                            .then_some(fast_unsteady_2d::route::MKL_THREADS),
                        "ic_source": "computed",
                        "powf": powf_source,
                        "run_s": solved.run_s,
                        "threads": if engine == Engine2d::SweElm { args.threads } else { 1 },
                        "placeholder_reach": engine != Engine2d::CoupledDiffusionWave,
                    });
                    solved.tree
                }
                Route::Fd1d => {
                    let xs = match b.cross_sections() {
                        Ok(x) => x,
                        Err(e) => return fail(2, e),
                    };
                    xs_count = xs.len();
                    if args.placeholder {
                        match placeholder_1d(&b.summary, &xs) {
                            Ok(t) => t,
                            Err(e) => return fail(3, format!("refused: {e}")),
                        }
                    } else {
                        let model = match Model::from_bundle(&b, args.ic_oracle.as_deref()) {
                            Ok(m) => m,
                            Err(r) => {
                                print(&json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "refused", "output_written": false,
                                    "libm": libm, "refusals": [r]}));
                                return ExitCode::from(if r.invalid { 2 } else { 3 });
                            }
                        };
                        let t_load = t0.elapsed().as_secs_f64();
                        let t1 = Instant::now();
                        let out = match Engine::new(&model).run() {
                            Ok(o) => o,
                            Err(r) => {
                                print(&json!({"schema": "fast-unsteady-solve/v1",
                                    "verdict": "failed", "output_written": false,
                                    "libm": libm, "error": r}));
                                return ExitCode::from(3);
                            }
                        };
                        let t_run = t1.elapsed().as_secs_f64();
                        let v = report::values(&model, &out, t_run);
                        engine_report = json!({"engine": "fd1d", "route": route.name(),
                            "solver": solver_of(model.linear_solver()),
                            "solver_choice": if args.backend.is_some() { "--solver" } else { "default" },
                            "linear_solver": model.linear_solver(), "ic_source": model.ic.source,
                            "powf": powf_source,
                            "ic_flows_match_oracle": model.ic.flows_match_oracle,
                            "load_s": t_load, "run_s": t_run, "summary": out});
                        match computed_1d(&b.summary, &xs, &v) {
                            Ok(t) => t,
                            Err(e) => return fail(1, e),
                        }
                    }
                }
            };
            let t_engine_end = t0.elapsed().as_secs_f64();
            let t_img = Instant::now();
            let mut image =
                match fast_unsteady_h5::image::read_image_passthrough(Path::new(hdf), &["Results"])
                {
                    Ok(i) => i,
                    Err(e) => return fail(1, e),
                };
            let image_s = t_img.elapsed().as_secs_f64();
            let equations = fast_unsteady_bundle::ruleset::TwoDEquations::from_plan_parameters(
                &b.summary.plan_parameters,
            );
            let ruleset = b.summary.ruleset.map(|r| {
                if r.qualified_2d(
                    equations,
                    fast_unsteady_linalg::mkl_version().map(|(v, _)| v),
                ) {
                    r.label().to_owned()
                } else {
                    format!("{} (unqualified)", r.label())
                }
            });
            let mut tree = tree;
            let corrections = args.corrections.applied();
            tree.record_corrections(&corrections);
            let (n_ds, n_groups) = (tree.datasets.len(), tree.groups.len());
            tree.apply(&mut image);
            let t_w = Instant::now();
            if let Err(e) = fast_unsteady_h5::write_new(&image, &out) {
                return fail(1, e);
            }
            let write_s = t_w.elapsed().as_secs_f64();
            print(&json!({
                "schema": "fast-unsteady-solve/v1",
                "verdict": "written",
                "producer": PRODUCER,
                "ruleset": b.summary.ruleset,
                "ruleset_label": ruleset,
                "mkl_runtime": fast_unsteady_linalg::mkl_version().map(|(_, text)| text),
                "corrections": corrections,
                "placeholder": args.placeholder,
                "solution": if args.placeholder { PLACEHOLDER_SOLUTION } else { "computed" },
                "libm": libm,
                "engine_report": engine_report,
                "total_s": t0.elapsed().as_secs_f64(),
                "phases_s": {"bundle_open": open_s, "model_engine_tree": t_engine_end,
                    "read_image": image_s, "encode_write": write_s},
                "input": hdf,
                "input_kind": b.summary.input_kind,
                "output": out,
                "output_bytes": std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0),
                "cross_sections": xs_count,
                "results_groups": n_groups,
                "results_datasets": n_ds,
                "capabilities": caps,
            }));
            ExitCode::SUCCESS
        }
        "time" => {
            let [hdf] = args.positional.as_slice() else {
                return fail(1, USAGE);
            };
            let powf_source = match libm::try_source() {
                Ok(source) => source,
                Err(e) => return fail(1, e),
            };
            let missing = missing_intel_libm(&powf_source, None);
            if require_intel_libm && !missing.is_empty() {
                return fail(3, format!("refused: {}", intel_libm_detail(&missing)));
            }
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let route = match dispatch::assess(&b, args.dispatch_options()) {
                Ok((_, Some(route))) => route,
                Ok((caps, None)) => {
                    let keys: Vec<_> = caps.refusals().map(|f| f.key.as_str()).collect();
                    return fail(3, format!("refused: {keys:?}"));
                }
                Err(e) => return fail(1, e),
            };
            if matches!(route, Route::TwoD(_)) {
                return fail(1, "time supports 1D plans only; use solve for 2D plans");
            }
            if let Route::Fv1d { crossings } = route {
                if args.ic_oracle.is_some() {
                    return fail(1, "the FV engine requires computed initial conditions");
                }
                let mut hydraulic = Vec::with_capacity(args.repeat.max(1));
                let mut with_output = Vec::with_capacity(args.repeat.max(1));
                let (mut solves, mut steps, mut backend) = (0, 0, "");
                for _ in 0..args.repeat.max(1) {
                    let start = Instant::now();
                    let (r, name) = match solve_fv(&b, args.backend.as_deref(), crossings) {
                        Ok(r) => r,
                        Err(e) => return fail(3, e),
                    };
                    hydraulic.push(r.hydraulic_time.as_secs_f64());
                    with_output.push(start.elapsed().as_secs_f64());
                    (solves, steps, backend) =
                        (r.solves, r.simulation_steps + r.warmup_steps, name);
                    std::hint::black_box(&r.tree);
                }
                hydraulic.sort_by(f64::total_cmp);
                with_output.sort_by(f64::total_cmp);
                print(&json!({
                    "schema": "fast-unsteady-time/v1",
                    "engine": "fv1d",
                    "solver": solver_of(backend),
                    "backend": backend,
                    "input": hdf,
                    "repeat": hydraulic.len(),
                    "run_s_min": hydraulic[0],
                    "run_s_median": hydraulic[hydraulic.len() / 2],
                    "run_s_max": hydraulic[hydraulic.len() - 1],
                    "through_results_tree_s_median": with_output[with_output.len() / 2],
                    "solves_per_run": solves,
                    "steps": steps,
                }));
                return ExitCode::SUCCESS;
            }
            if let Err(e) = select_fd_solver(args.backend.as_deref()) {
                return fail(1, e);
            }
            let t0 = Instant::now();
            let model = match Model::from_bundle(&b, args.ic_oracle.as_deref()) {
                Ok(m) => m,
                Err(r) => return fail(3, r),
            };
            let load = t0.elapsed().as_secs_f64();
            let mut runs = Vec::with_capacity(args.repeat);
            let mut solves = 0;
            for _ in 0..args.repeat.max(1) {
                let t = Instant::now();
                let out = match Engine::new(&model).run() {
                    Ok(o) => o,
                    Err(r) => return fail(3, r),
                };
                runs.push(t.elapsed().as_secs_f64());
                solves = out.solves;
                std::hint::black_box(&out);
            }
            let mut sorted = runs.clone();
            sorted.sort_by(f64::total_cmp);
            // Computed initial profile alone (steady standard step; reads the small .b## text).
            let mut ic_runs = Vec::new();
            if model.steady.is_some() {
                for _ in 0..args.repeat.max(1) {
                    let t = Instant::now();
                    let r = model.computed_initial(&b);
                    ic_runs.push(t.elapsed().as_secs_f64());
                    std::hint::black_box(&r);
                }
            }
            ic_runs.sort_by(f64::total_cmp);
            print(&json!({
                "schema": "fast-unsteady-time/v1",
                "libm": libm_report(&powf_source, None),
                "ic_source": model.ic.source,
                "ic_s_median": ic_runs.get(ic_runs.len() / 2),
                "input": hdf,
                "load_s": load,
                "repeat": runs.len(),
                "run_s_min": sorted[0],
                "run_s_median": sorted[sorted.len() / 2],
                "run_s_max": sorted[sorted.len() - 1],
                "solves_per_run": solves,
                "steps": model.steps + model.params.warmup_steps as usize,
                "us_per_solve_median": sorted[sorted.len() / 2] * 1e6 / solves.max(1) as f64,
            }));
            ExitCode::SUCCESS
        }
        "strip-results" => {
            let [input, output] = args.positional.as_slice() else {
                return fail(1, USAGE);
            };
            let mut image =
                match fast_unsteady_h5::image::read_image_excluding(Path::new(input), &["Results"])
                {
                    Ok(i) => i,
                    Err(e) => return fail(1, e),
                };
            fast_unsteady_h5::image::remove_subtree(&mut image, "Results");
            if let Err(e) = fast_unsteady_h5::write_new(&image, Path::new(output)) {
                return fail(1, e);
            }
            print(&json!({
                "schema": "fast-unsteady-strip/v1",
                "input": input,
                "output": output,
                "top_level_groups": fast_unsteady_h5::image::top_level_groups(&image),
                "datasets": image.datasets.len(),
            }));
            ExitCode::SUCCESS
        }
        other => fail(1, format!("unknown command {other}\n\n{USAGE}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libm::PowfSource;

    fn intel() -> PowfSource {
        PowfSource::IntelDll(r"C:\HEC\x64\libmmd.dll".into())
    }

    #[test]
    fn two_d_pow_is_reported_on_2d_routes_only() {
        let one_d = libm_report(&PowfSource::Rust, None);
        assert!(one_d.get("two_d_pow").is_none(), "{one_d}");
        assert_eq!(one_d["unsteady_friction_powf"], "Rust");

        let rust = libm_report(&PowfSource::Rust, Some(&PowfSource::Rust));
        assert_eq!(rust["two_d_pow"], "Rust");

        let loaded = libm_report(&intel(), Some(&intel()));
        assert_eq!(
            loaded["two_d_pow"],
            json!({"IntelDll": r"C:\HEC\x64\libmmd.dll"})
        );
        assert_eq!(loaded["two_d_pow"], loaded["unsteady_friction_powf"]);
    }

    #[test]
    fn requirement_refuses_rust_and_accepts_intel() {
        assert!(missing_intel_libm(&intel(), None).is_empty());
        assert!(missing_intel_libm(&intel(), Some(&intel())).is_empty());
        assert_eq!(
            missing_intel_libm(&PowfSource::Rust, None),
            ["unsteady_friction_powf"]
        );
        assert_eq!(
            missing_intel_libm(&intel(), Some(&PowfSource::Rust)),
            ["two_d_pow"]
        );
        assert_eq!(
            missing_intel_libm(&PowfSource::Rust, Some(&PowfSource::Rust)),
            ["unsteady_friction_powf", "two_d_pow"]
        );
        let detail = intel_libm_detail(&["two_d_pow"]);
        assert!(
            detail.starts_with("--require-intel-libm: two_d_pow"),
            "{detail}"
        );
        assert!(detail.contains("FAST_UNSTEADY_INTEL_LIBM"), "{detail}");
    }

    #[test]
    fn rust_2d_pow_warns_on_windows_only() {
        let warning = rust_2d_pow_warning(true, Some(&PowfSource::Rust)).expect("warning");
        assert!(!warning.contains('\n'), "one line: {warning}");
        assert!(warning.contains("FAST_UNSTEADY_INTEL_LIBM"), "{warning}");
        assert_eq!(rust_2d_pow_warning(false, Some(&PowfSource::Rust)), None);
        assert_eq!(rust_2d_pow_warning(true, Some(&intel())), None);
        assert_eq!(rust_2d_pow_warning(true, None), None);
    }

    #[test]
    fn require_flag_parses() {
        let args = parse(&["x.hdf".into(), "--require-intel-libm".into()]).unwrap();
        assert!(args.require_intel_libm);
        assert!(!parse(&["x.hdf".into()]).unwrap().require_intel_libm);
    }
}
