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

fn libm_report(source: &libm::PowfSource) -> serde_json::Value {
    json!({
        "unsteady_friction_powf": source,
        "steady_conveyance_powf": "fixed_two_thirds",
        "steady_other_powf": "f64_promoted",
    })
}

const USAGE: &str = "\
ras-commander-fast-unsteady (1D finite difference, 1D finite volume, 2D diffusion wave and
SWE-ELM, and 1D finite difference coupled to 2D diffusion wave)

USAGE:
  fast-unsteady inspect <PLAN_HDF> [--x XNN]
      Open the pre-solve bundle (<project>.p##.tmp.hdf, or a completed <project>.p##.hdf),
      validate it, identify the .b## and .x## sidecars and print a JSON report.
  fast-unsteady capabilities <PLAN_HDF> [--x XNN] [--solver mkl|faer|amg]
      Classify every plan feature as supported or refused (JSON). Exit 3 when refused.
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer|amg] [--threads N] [--x XNN]
        [--rust-mode strict] [--spd-cache-mb N]
      Refuse unsupported features before writing anything; otherwise run the engine the
      plan content selects (FD 1D, FV 1D, 2D DW, 2D SWE-ELM, or FD 1D + 2D DW) and write a
      native-layout Results tree. --solver picks the sparse linear solver for FV 1D, 2D, and
      FD 1D plans that select the PARDISO solver: mkl (the default; oneMKL PARDISO, the L1
      proof solver), faer (opt-in; not bitwise on SWE-ELM and some FV plans, see the README),
      or amg (opt-in pure-Rust O(N) double-pairwise aggregation AMG-FCG for symmetric SPD 2D
      DW and 1D-2D coupled plans; refused on 2D SWE-ELM with solver.amg_route_unqualified and
      for unsymmetric 1D FV / FD 1D plans).
      AMG reached L2 or better on nine qualified plans. In one-thread synthetic tests,
      full refresh plus solve at 100k/500k rows was 2.5x/5.3x faster than faer AMD and
      1.7x/3.0x faster than faer ND. Whole-plan elapsed time was 1.0–3.8x the default
      oneMKL time on those nine plans, with lower peak working set.
      A build without linked oneMKL falls back to faer and says so. --backend and
      --fv-backend are deprecated aliases of --solver. engine_report.solver records the
      solver that ran and engine_report.solver_choice why. --rust-mode strict is the default
      (turbo is not in this build).
      --spd-cache-mb sets the per-thread byte budget of the SPD pattern cache (0: off).
      --ic-oracle applies to FD 1D only. --threads N gives SWE-ELM plans N workers for their
      face loops (default 1); the result is bitwise the one-thread result. Other routes
      run one worker.
      The initial stages are the steady backwater profile computed from the bundle; with
      --ic-oracle they are read from a native results HDF of the same plan instead (labelled).
  fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --placeholder [--x XNN]
      As P0: write a schema-only placeholder (every hydraulic value NaN, marked).
  fast-unsteady time <PLAN_HDF> [--ic-oracle <NATIVE_HDF>] [--solver mkl|faer] [--repeat N] [--x XNN]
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
    rust_mode: String,
    spd_cache_mb: Option<usize>,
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
        rust_mode: "strict".into(),
        spd_cache_mb: None,
    };
    let mut it = args.iter();
    while let Some(s) = it.next() {
        match s.as_str() {
            "--x" => a.x = Some(it.next().ok_or("--x needs a value")?.clone()),
            "--out" => a.out = Some(it.next().ok_or("--out needs a value")?.into()),
            "--placeholder" => a.placeholder = true,
            "--ic-oracle" => {
                a.ic_oracle = Some(it.next().ok_or("--ic-oracle needs a value")?.into())
            }
            flag @ ("--solver" | "--backend" | "--fv-backend") => {
                let backend = it.next().ok_or(format!("{flag} needs mkl, faer, or amg"))?;
                if !matches!(backend.as_str(), "faer" | "mkl" | "amg") {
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
            "small_rhs": o.small_rhs,
            "ordering": format!("{:?}", o.ordering),
            "threads": o.threads,
            "analyses_simplicial": simplicial,
            "analyses_supernodal": supernodal,
        })
    }
    #[cfg(not(feature = "faer"))]
    serde_json::Value::Null
}

/// The observer-only non-convergence counters of a 2D solve; a path the route does not have is
/// `null`. They never feed back into a result.
fn telemetry_report(t: &fast_unsteady_2d::telemetry::SolveTelemetry) -> serde_json::Value {
    json!({
        "coupling_sweeps": t.coupling.map(|c| json!({
            "steps": c.steps,
            "discarded_sweeps": c.discarded_sweeps,
            "steps_at_retry_cap": c.steps_at_retry_cap,
            "steps_unconverged_at_retry_cap": c.steps_unconverged_at_cap,
        })),
        "coupled_river": t.coupled_river.map(|(engine, nonconverged)| json!({
            "nonconverged_steps": nonconverged,
            "best_iterate_restores": engine.best_iterate_restores,
            "above_table_assemblies": engine.above_table_assemblies,
            "above_table_nodes": engine.above_table_nodes,
            "zero_pivot_rows": engine.zero_pivot_rows,
        })),
        "swe_elm_sweeps": t.swe_elm.map(|s| json!({
            "steps": s.steps,
            "sweep_cap_hits": s.sweep_cap_hits,
        })),
    })
}

fn print(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}

/// The user-facing solver name (`mkl`, `faer`, or `amg`) for a backend label.
fn solver_of(backend: &str) -> &'static str {
    if backend.starts_with("mkl") || backend.starts_with("oneMKL") {
        "mkl"
    } else if backend.starts_with("faer") {
        "faer"
    } else if backend.starts_with("amg") {
        "amg"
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
        Some("amg") => Err(
            "solver amg is for symmetric SPD 2D systems only; FD 1D requires LU/skyline (use --solver mkl or --solver faer)"
                .into(),
        ),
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
        "amg" => Err(
            "solver amg is for symmetric SPD 2D systems only; FV 1D requires LU (use --solver mkl or --solver faer)"
                .into(),
        ),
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

/// The report of a plan HDF the results copy cannot reproduce, found before the engine ran:
/// nothing was computed or written, as the capability refusals above it.
fn refused_before_solve_report(
    libm: &Option<serde_json::Value>,
    refusal: &fast_unsteady_bundle::capability::Feature,
) -> serde_json::Value {
    json!({
        "schema": "fast-unsteady-solve/v1",
        "verdict": "refused",
        "output_written": false,
        "libm": libm,
        "refusals": [refusal],
    })
}

fn refused_before_solve(
    libm: &Option<serde_json::Value>,
    refusal: &fast_unsteady_bundle::capability::Feature,
) -> ExitCode {
    print(&refused_before_solve_report(libm, refusal));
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
    if let Some(mb) = args.spd_cache_mb {
        let mut options = fast_unsteady_linalg::spd_reuse::Options::from_env();
        options.pattern_cache = mb > 0;
        options.budget_bytes = mb.saturating_mul(1 << 20);
        // The options are read by the first solver, after this point.
        let _ = fast_unsteady_linalg::spd_reuse::configure(options);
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
            let requested_solver = if cmd == "capabilities" {
                args.backend.as_deref()
            } else {
                None
            };
            let (caps, route) = match dispatch::assess_for_solver(&b, requested_solver) {
                Ok(c) => c,
                Err(e) => return fail(1, e),
            };
            // A plan `solve` would refuse before the engine runs (its HDF cannot be copied into
            // the results file) is refused here too, with the same key.
            let (caps, _) = dispatch::with_copy_check(caps, route, Path::new(hdf));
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
            let Some(out) = args.out else {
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
            let t_open = Instant::now();
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let open_s = t_open.elapsed().as_secs_f64();
            // Refusal happens here, before anything is read for writing or written.
            let (caps, route) = match dispatch::assess_for_solver(&b, args.backend.as_deref()) {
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
            let libm = powf_source.as_ref().map(libm_report);
            // The results file is the plan HDF plus the `Results` groups. Check that the plan HDF
            // can be copied (no references, variable-length types, external storage, null
            // dataspaces or unsupported filters; every header field fits) before the engine
            // runs, so a plan the copy refuses fails here and not after the solve. The plan HDF
            // is read once more and its metadata decoded, not its dataset values.
            let t_pre = Instant::now();
            if let Some(refusal) = dispatch::copy_refusal(Path::new(hdf), route) {
                return refused_before_solve(&libm, &refusal);
            }
            let preflight_s = t_pre.elapsed().as_secs_f64();
            let t0 = Instant::now();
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
                    let solved =
                        match fast_unsteady_2d::route::solve(&b, engine, backend, args.threads) {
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
                        "nonconvergence": telemetry_report(&solved.telemetry),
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
                "placeholder": args.placeholder,
                "solution": if args.placeholder { PLACEHOLDER_SOLUTION } else { "computed" },
                "libm": libm,
                "engine_report": engine_report,
                "total_s": t0.elapsed().as_secs_f64(),
                "phases_s": {"bundle_open": open_s, "preflight": preflight_s,
                    "model_engine_tree": t_engine_end,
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
            let b = match Bundle::open(Path::new(hdf), args.x.as_deref()) {
                Ok(b) => b,
                Err(e) => return bundle_error(e),
            };
            let route = match dispatch::assess(&b) {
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
                "libm": libm_report(&powf_source),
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

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn parse_accepts_amg_solver_for_capabilities() {
        let argv = s(&["capabilities", "plan.p01.hdf", "--solver", "amg"]);
        let args = parse(&argv[1..]).unwrap();
        assert_eq!(args.positional, ["plan.p01.hdf"]);
        assert_eq!(args.backend.as_deref(), Some("amg"));
    }

    #[test]
    fn telemetry_report_names_every_counter_and_nulls_absent_paths() {
        use fast_unsteady_2d::telemetry::{CouplingTally, SolveTelemetry, SweepTally};
        let report = telemetry_report(&SolveTelemetry {
            coupling: Some(CouplingTally {
                steps: 10,
                discarded_sweeps: 7,
                steps_at_retry_cap: 3,
                steps_unconverged_at_cap: 2,
            }),
            coupled_river: Some((Default::default(), 4)),
            swe_elm: None,
        });
        assert_eq!(
            report["coupling_sweeps"]["steps_unconverged_at_retry_cap"],
            2
        );
        assert_eq!(report["coupling_sweeps"]["discarded_sweeps"], 7);
        assert_eq!(report["coupled_river"]["nonconverged_steps"], 4);
        assert_eq!(report["coupled_river"]["best_iterate_restores"], 0);
        assert!(report["swe_elm_sweeps"].is_null());
        let swe = telemetry_report(&SolveTelemetry {
            swe_elm: Some(SweepTally {
                steps: 5,
                sweep_cap_hits: 1,
            }),
            ..Default::default()
        });
        assert_eq!(swe["swe_elm_sweeps"]["sweep_cap_hits"], 1);
        assert!(swe["coupling_sweeps"].is_null());
    }

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("fu-cli-pre-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// A plan HDF with, optionally, a `DIMENSION_LIST` (a variable-length reference sequence)
    /// that the results copy cannot reproduce.
    fn plan_hdf(name: &str, copyable: bool) -> PathBuf {
        use fast_unsteady_h5::build::{attr_str, f32_dataset};
        use fast_unsteady_h5::{Attr, File, H5Type, Values};
        let mut image = File {
            attrs: vec![attr_str("File Type", "HEC-RAS Plan")],
            ..Default::default()
        };
        image.datasets.push(f32_dataset(
            "Geometry/Elevation",
            &[2],
            &[1.0, 2.0],
            Vec::new(),
        ));
        if !copyable {
            image.datasets[0].attrs.push(Attr {
                name: "DIMENSION_LIST".into(),
                dtype: H5Type::RefVlen,
                shape: Some(vec![1]),
                values: Values::DimensionList(vec![0]),
            });
        }
        let path = scratch(name);
        fast_unsteady_h5::write_new(&image, &path).unwrap();
        path
    }

    fn supported_report() -> fast_unsteady_bundle::capability::CapabilityReport {
        fast_unsteady_bundle::capability::CapabilityReport {
            schema: "fast-unsteady-capabilities/v1",
            verdict: "supported",
            features: Vec::new(),
        }
    }

    /// `capabilities` and `solve` agree: a supported plan whose HDF cannot be copied is refused
    /// by both with `input.plan_hdf_not_copyable`, and a copyable plan is untouched.
    #[test]
    fn a_plan_hdf_the_copy_cannot_reproduce_is_refused_by_capabilities_and_solve() {
        let route = Route::Fd1d;
        let bad = plan_hdf("vlen.hdf", false);
        let (report, routed) = dispatch::with_copy_check(supported_report(), Some(route), &bad);
        assert_eq!(report.verdict, "refused");
        assert!(routed.is_none(), "a refused plan has no route");
        let refusals: Vec<_> = report.refusals().collect();
        assert_eq!(refusals.len(), 1);
        assert_eq!(refusals[0].key, "input.plan_hdf_not_copyable");
        assert!(
            refusals[0].detail.starts_with("fd1d: "),
            "{}",
            refusals[0].detail
        );
        assert!(
            refusals[0].detail.contains("variable-length"),
            "{}",
            refusals[0].detail
        );

        // `solve` reports the same refusal before the engine runs.
        let refusal = dispatch::copy_refusal(&bad, route).expect("refused");
        assert_eq!(refusal.key, refusals[0].key);
        assert_eq!(refusal.detail, refusals[0].detail);
        let solve = refused_before_solve_report(&None, &refusal);
        assert_eq!(solve["schema"], "fast-unsteady-solve/v1");
        assert_eq!(solve["verdict"], "refused");
        assert_eq!(solve["output_written"], false);
        assert_eq!(solve["refusals"][0]["key"], "input.plan_hdf_not_copyable");
        assert_eq!(solve["refusals"][0]["support"], "refused");
        assert_eq!(solve["refusals"][0]["planned"], "unknown");
        let _ = std::fs::remove_file(&bad);

        let good = plan_hdf("ok.hdf", true);
        assert!(dispatch::copy_refusal(&good, route).is_none());
        let (report, routed) = dispatch::with_copy_check(supported_report(), Some(route), &good);
        assert_eq!(report.verdict, "supported");
        assert_eq!(routed, Some(route));
        // An unrouted (already refused) plan is not read at all.
        let missing = scratch("missing.hdf");
        let (report, routed) = dispatch::with_copy_check(supported_report(), None, &missing);
        assert!(report.is_supported() && routed.is_none());
        let _ = std::fs::remove_file(&good);
    }

    #[test]
    fn parse_accepts_amg_solver_and_rejects_unknown() {
        let amg = parse(&s(&["plan.p01.hdf", "--out", "out.hdf", "--solver", "amg"])).unwrap();
        assert_eq!(amg.backend.as_deref(), Some("amg"));
        assert_eq!(solver_of("amg-spd"), "amg");

        let fd_err = select_fd_solver(Some("amg")).unwrap_err();
        assert!(fd_err.contains("symmetric SPD 2D"), "{fd_err}");

        assert!(parse(&s(&["plan.p01.hdf", "--solver", "bogus"])).is_err());
    }
}
