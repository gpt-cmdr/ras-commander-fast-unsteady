//! Standalone, explicitly opted-in Mode 2 runs. No path here writes a Mode 1 result.
use super::{Args, ExitCode, Path, fail, json, memory, print, timing};
use fast_unsteady_swe_mode2::{
    LtsConfig, Mode2Error, Mode2Provenance, PhysicsMode, UnqualifiedMode2Token, hecras,
    lts_gpu::{LtsLibrary, LtsOnCuda},
    lts_real::{LtsOnCpu, LtsSpec, driven_run},
    native_drive, output, ras2025,
};
use std::time::Instant;
mod infiltration;

/// Runs a research physics that the caller named and opted in to; `None` for anything else.
pub(super) fn admitted(args: &Args, flags: &[String]) -> Option<ExitCode> {
    use fast_unsteady_2d::route::PhysicsMode as Asked;
    let run: fn(&Args, &[String]) -> ExitCode = match args.physics {
        Asked::SweSx => solve,
        Asked::Ras2025Explicit => solve_ras2025,
        Asked::HecRas702 | Asked::SweHllTsg => return None,
    };
    args.allows(args.physics.opt_in_key()?)
        .then(|| run(args, flags))
}

/// Runs a prepared HEC-RAS 2025 file with the explicit scheme of that release.
fn solve_ras2025(args: &Args, flags: &[String]) -> ExitCode {
    const NAME: &str = "ras2025-explicit";
    let [input] = args.positional.as_slice() else {
        return fail(2, format!("{NAME} needs one prepared .r2r.h5 file"));
    };
    let Some(out) = args.out.as_deref() else {
        return fail(2, format!("{NAME} requires --out pointing to a new file"));
    };
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--physics" | "--allow-unqualified-feature" | "--out" | "--threads" | "--solver" => {
                it.next();
            }
            s if s == input => {}
            _ => return fail(2, format!("{NAME} does not support {flag}")),
        }
    }
    let gpu = match args.backend.as_deref().or(args.vram_flag.as_deref()) {
        None => false,
        Some("gpu") => true,
        Some(other) => {
            return fail(
                2,
                format!(
                    "{NAME} does not use {other}. Omit --solver for the CPU or use --solver gpu for its CUDA engine."
                ),
            );
        }
    };
    if gpu && flags.iter().any(|flag| flag == "--threads") {
        return fail(
            2,
            format!("{NAME}: --threads is for the CPU engine, not for --solver gpu"),
        );
    }
    match drive_ras2025(args, Path::new(input), out, gpu) {
        Ok(receipt) => {
            print(&receipt);
            ExitCode::SUCCESS
        }
        Err(e) => {
            print(
                &json!({"verdict":"refused","physics":NAME,"output_written":false,
                          "regulatory_parity_qualified":false,"detail":e.to_string()}),
            );
            fail(e.exit_code() as u8, e)
        }
    }
}

fn drive_ras2025(
    args: &Args,
    input: &Path,
    out: &Path,
    gpu: bool,
) -> Result<serde_json::Value, Mode2Error> {
    let t_total = Instant::now();
    let token = UnqualifiedMode2Token::from_allowed_features(
        PhysicsMode::Ras2025Explicit,
        args.allow_unqualified.iter().map(String::as_str),
    )?;
    let taken = out
        .try_exists()
        .map_err(|e| Mode2Error::Input(e.to_string()))?;
    if taken {
        return Err(Mode2Error::Input(format!(
            "refusing to overwrite {}",
            out.display()
        )));
    }
    let t_read = Instant::now();
    let extension = ras2025::infiltration::Extension::from_allowed_features(
        args.allow_unqualified.iter().map(String::as_str),
        infiltration::read,
    );
    let problem = ras2025::multi_area::load_with(input, extension.as_ref())?;
    let loss_settings = infiltration::settings(&problem).map_err(Mode2Error::Input)?;
    let read_s = t_read.elapsed().as_secs_f64();
    let engine = if gpu { "gpu" } else { "cpu" };
    let t_solve = Instant::now();
    let report = if gpu {
        ras2025::multi_area::run_on_device(&token, &problem, 0)?
    } else {
        ras2025::multi_area::run_on(&token, &problem, args.threads)?
    };
    let solve_s = t_solve.elapsed().as_secs_f64();
    let provenance = Mode2Provenance::new(&token, engine);
    let t_write = Instant::now();
    ras2025::multi_area::write(out, &problem, &report, &provenance)?;
    let write_s = t_write.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    let area_summary = |p: &ras2025::Problem, r: &ras2025::Report| {
        let mut summary = json!({
            "cells": p.mesh.nc,
            "faces": p.mesh.nf,
            "rows": r.rows.time.len(),
            "steps": r.steps,
            "warm_up_steps": r.warm_up_steps,
            "refused_steps": r.retries,
            "refined_steps": r.refined,
            "start_volume_ft3": r.start_volume,
            "end_volume_ft3": r.end_volume,
            "boundary_inflow_ft3": r.ledger.inflow,
            "boundary_outflow_ft3": r.ledger.outflow,
            "internal_sources_ft3": r.ledger.sources,
            "inflow_not_entered_ft3": r.ledger.not_entered,
            "rain_ft3": r.ledger.rain,
            "rain_not_taken_ft3": r.ledger.rain_missed,
            "volume_error": r.volume_error(),
            "wall_s": r.wall_s,
        });
        if let (Some(layer), Some(cells)) = (&p.infiltration, &r.rain_by_cell) {
            summary["infiltration_method"] = json!(layer.method());
            infiltration::add_totals(&mut summary, cells.iter().copied().sum());
            summary["rain_by_cell"] = json!({
                "rain_gross_ft3": cells.iter().map(|v| v.gross).collect::<Vec<_>>(),
                "infiltration_loss_ft3": cells.iter().map(|v| v.loss).collect::<Vec<_>>(),
                "rain_excess_ft3": cells.iter().map(|v| v.excess).collect::<Vec<_>>(),
                "rain_not_taken_ft3": cells.iter().map(|v| v.missed).collect::<Vec<_>>(),
            });
        }
        summary
    };
    let run_summary = if problem.is_single() {
        area_summary(&problem.areas[0], &report.areas[0])
    } else {
        let total_ledger = report.total_ledger();
        let rows = report.areas.first().map_or(0, |r| r.rows.time.len());
        json!({
            "areas": problem.areas.len(),
            "cells": problem.total_cells(),
            "faces": problem.total_faces(),
            "rows": rows,
            "steps": report.total_steps(),
            "warm_up_steps": report.total_warm_up_steps(),
            "refused_steps": report.total_retries(),
            "refined_steps": report.total_refined(),
            "start_volume_ft3": report.total_start_volume(),
            "end_volume_ft3": report.total_end_volume(),
            "boundary_inflow_ft3": total_ledger.inflow,
            "boundary_outflow_ft3": total_ledger.outflow,
            "internal_sources_ft3": total_ledger.sources,
            "inflow_not_entered_ft3": total_ledger.not_entered,
            "rain_ft3": total_ledger.rain,
            "rain_not_taken_ft3": total_ledger.rain_missed,
            "volume_error": report.total_volume_error(),
            "wall_s": report.wall_s,
        })
    };
    let mut receipt = json!({
        "physics": "ras2025-explicit",
        "execution_target": engine,
        "threads": (!gpu).then_some(args.threads),
        "device": serde_json::Value::Null,
        "execution_backend": if gpu { "gpu" } else { "cpu" },
        "device_note": serde_json::Value::Null,
        "gpu_delegation": serde_json::Value::Null,
        "truncated_hours": serde_json::Value::Null,
        "timings": timing::benchmark_report(&timing::BenchmarkTimings {
            read_s: Some(read_s),
            setup_s: None,
            solve_s: Some(solve_s),
            write_s: Some(write_s),
            total_s,
        }),
        "memory": memory::report(None),
        "output_written": true,
        "out": out,
        "provenance": provenance.receipt(),
        "regulatory_parity_qualified": false,
        "reference_solver_version": ras2025::load::REFERENCE_VERSION,
        "run": run_summary,
    });
    if token.first_step_dry_rain() {
        receipt["unqualified_features_used"] = json!([super::dispatch::FIRST_STEP_DRY_RAIN]);
    }
    if !problem.is_single() {
        let per_area: Vec<_> = problem
            .areas
            .iter()
            .zip(&report.areas)
            .map(|(p, r)| {
                let mut summary = area_summary(p, r);
                summary["area"] = json!(p.area);
                summary
            })
            .collect();
        receipt["areas"] = serde_json::Value::Array(per_area);
        if let Some(total) = report.total_rain() {
            infiltration::add_totals(&mut receipt["run"], total);
        }
    }
    if extension.is_some() {
        let fields = receipt.as_object_mut().unwrap();
        fields.extend(loss_settings);
        fields
            .entry("unqualified_features_used")
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .unwrap()
            .push(json!(super::dispatch::RAS2025_INFILTRATION));
    }
    Ok(receipt)
}

fn solve(args: &Args, flags: &[String]) -> ExitCode {
    let [input] = args.positional.as_slice() else {
        return fail(
            2,
            "swe-sx needs one plan with saved initial conditions and output times",
        );
    };
    let Some(out) = args.out.as_deref() else {
        return fail(2, "swe-sx requires --out pointing to a new file");
    };
    // Restrict the research driver to controls it actually implements.
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--physics"
            | "--allow-unqualified-feature"
            | "--out"
            | "--threads"
            | "--solver"
            | "--rain-scale"
            | "--mode2-sidecar" => {
                it.next();
            }
            s if s == input => {}
            _ => return fail(2, format!("swe-sx does not support {flag}")),
        }
    }
    let gpu = match args.backend.as_deref().or(args.vram_flag.as_deref()) {
        None => false,
        Some("gpu-amg-vram") => true,
        Some(other) => {
            return fail(
                2,
                format!(
                    "swe-sx does not use {other}. Omit --solver for CPU or use --solver gpu-amg-vram for CUDA LTS."
                ),
            );
        }
    };
    match drive(args, Path::new(input), out, gpu) {
        Ok(receipt) => {
            print(&receipt);
            ExitCode::SUCCESS
        }
        Err(e) => {
            print(
                &json!({"verdict":"refused","physics":"swe-sx","output_written":false,
                          "regulatory_parity_qualified":false,"detail":e.to_string()}),
            );
            fail(e.exit_code() as u8, e)
        }
    }
}

fn drive(
    args: &Args,
    input: &Path,
    out: &Path,
    gpu: bool,
) -> Result<serde_json::Value, Mode2Error> {
    let t_total = Instant::now();
    let token = UnqualifiedMode2Token::from_allowed_features(
        PhysicsMode::SweSx,
        args.allow_unqualified.iter().map(String::as_str),
    )?;
    if out
        .try_exists()
        .map_err(|e| Mode2Error::Input(e.to_string()))?
    {
        return Err(Mode2Error::Input(format!(
            "refusing to overwrite {}",
            out.display()
        )));
    }
    let t_read = Instant::now();
    let loaded = hecras::load(input)?;
    let rows = loaded.rows(None)?;
    if rows.times.len() < 2
        || rows
            .times
            .windows(2)
            .any(|w| !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0])
    {
        return Err(Mode2Error::Input(
            "swe-sx requires increasing saved output times".into(),
        ));
    }
    let native = native_drive::read(input, args.mode2_sidecar.as_deref(), &loaded, 0)?;
    let read_s = t_read.elapsed().as_secs_f64();
    let mut cfg = LtsConfig::new(loaded.mesh.gravity);
    cfg.threads = args.threads;
    cfg.eddy = native_drive::plan_eddy(input)?;
    let (l_max, f_cfl) = (cfg.l_max, cfg.f_cfl);
    let spec = LtsSpec {
        row0: 0,
        row1: rows.times.len() - 1,
        stop_after_s: 0.0,
        rain: vec![args.rain_scale.unwrap_or(1.)],
        extra: vec![],
        budget_s: 0.0,
        log: 0,
        profile: false,
        timed: false,
        keep_every: 0,
        breach_at: vec![],
    };
    let t_solve = Instant::now();
    let run = if gpu {
        let on = LtsOnCuda {
            lib: LtsLibrary::load()?,
            device: 0,
        };
        driven_run(&on, &loaded, &rows, &native, None, &spec, cfg)?
    } else {
        driven_run(&LtsOnCpu, &loaded, &rows, &native, None, &spec, cfg)?
    };
    let solve_s = t_solve.elapsed().as_secs_f64();
    let engine = if gpu { "cuda-lts" } else { "cpu-lts" };
    let provenance = Mode2Provenance::new(&token, engine);
    let state = run
        .states
        .first()
        .ok_or_else(|| Mode2Error::Input("no final Mode 2 state".into()))?;
    loaded.verify_source()?;
    let t_write = Instant::now();
    output::write_results_with_root_attrs(
        out,
        &native.driven.mesh,
        state,
        &provenance,
        &loaded.root_attrs,
    )?;
    let write_s = t_write.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    let peak_device_bytes = gpu
        .then(|| run.report["engine_device_bytes"].as_u64())
        .flatten()
        .filter(|&b| b > 0);
    let device = gpu
        .then(|| run.report["device_name"].as_str().map(str::to_owned))
        .flatten();
    Ok(json!({
        "physics": "swe-sx",
        "execution_target": engine,
        "threads": (!gpu).then_some(args.threads),
        "device": device,
        "execution_backend": if gpu { "gpu" } else { "cpu" },
        "device_note": serde_json::Value::Null,
        "gpu_delegation": serde_json::Value::Null,
        "truncated_hours": serde_json::Value::Null,
        "timings": timing::benchmark_report(&timing::BenchmarkTimings {
            read_s: Some(read_s),
            setup_s: None,
            solve_s: Some(solve_s),
            write_s: Some(write_s),
            total_s,
        }),
        "memory": memory::report(peak_device_bytes),
        "output_written": true,
        "out": out,
        "provenance": provenance.receipt(),
        "regulatory_parity_qualified": false,
        "l_max": l_max,
        "f_cfl": f_cfl,
        "rain_forcing": rows.forcing.name(),
        "run": run.report,
    }))
}
