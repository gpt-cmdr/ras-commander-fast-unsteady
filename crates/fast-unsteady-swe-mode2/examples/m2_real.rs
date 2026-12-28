//! Stage 1 gate of Mode 2 on a real mesh: marches a HEC-RAS 2D flow area between saved rows of a
//! native result on the CPU engine and records how the stages compare.
//!
//! usage: m2_real --hdf <result.hdf> --out <record.json> --rows <first>,<last>
//!        [--physics swe-sx|swe-hll-tsg] [--dt <seconds>] [--courant <share>] [--threads <n>]
//!        [--label <text>] [--no-advect] [--c-scale <x>] [--band-lo] [--save <mode2.hdf>]
//!        [--max-steps <n>]
//!
//! Exit code 3 when Mode 2 refuses the run (for example a river mesh whose implicit islands
//! percolate). Nothing here is a regulatory result.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fast_unsteady_swe_mode2::problems::OnCpu;
use fast_unsteady_swe_mode2::real::{RealSpec, real_run};
use fast_unsteady_swe_mode2::{Mode2Error, PhysicsMode, hecras, output};
use serde_json::{Value, json};

struct Args {
    hdf: PathBuf,
    out: PathBuf,
    save: Option<PathBuf>,
    label: String,
    spec: RealSpec,
    threads: usize,
    advect: bool,
    c_scale: Option<f64>,
    band_lo: bool,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        hdf: PathBuf::new(),
        out: PathBuf::from("m2_real.json"),
        save: None,
        label: String::new(),
        spec: RealSpec {
            mode: PhysicsMode::SweSx,
            row0: 0,
            row1: 1,
            dt: 2.0,
            courant: 0.0,
            wet_depth: 0.01,
            max_steps: 0,
        },
        threads: std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16),
        advect: true,
        c_scale: None,
        band_lo: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let number = |v: String| {
            v.parse::<f64>()
                .map_err(|_| format!("{v:?} is not a number"))
        };
        match flag.as_str() {
            "--hdf" => args.hdf = value()?.into(),
            "--out" => args.out = value()?.into(),
            "--save" => args.save = Some(value()?.into()),
            "--label" => args.label = value()?,
            "--physics" => {
                let v = value()?;
                args.spec.mode =
                    PhysicsMode::parse(&v).ok_or_else(|| format!("--physics {v:?}"))?;
            }
            "--rows" => {
                let v = value()?;
                let (a, b) = v.split_once(',').ok_or_else(|| format!("--rows {v:?}"))?;
                args.spec.row0 = a.parse().map_err(|_| format!("--rows {v:?}"))?;
                args.spec.row1 = b.parse().map_err(|_| format!("--rows {v:?}"))?;
            }
            "--dt" => args.spec.dt = number(value()?)?,
            "--courant" => args.spec.courant = number(value()?)?,
            "--max-steps" => args.spec.max_steps = number(value()?)? as u64,
            "--threads" => args.threads = number(value()?)? as usize,
            "--c-scale" => args.c_scale = Some(number(value()?)?),
            "--no-advect" => args.advect = false,
            "--band-lo" => args.band_lo = true,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if args.hdf.as_os_str().is_empty() {
        return Err("--hdf <result.hdf> is required".into());
    }
    Ok(args)
}

fn run(args: &Args) -> Result<Value, Mode2Error> {
    let started = Instant::now();
    let loaded = hecras::load(&args.hdf)?;
    let rows = loaded.rows(None)?;
    let load_s = started.elapsed().as_secs_f64();
    let (not_convex, slope_ratio) = loaded.mesh.storage_slope_falls();
    println!(
        "{}: {} cells, {} interior faces, {} boundary cells, {not_convex} cell tables not convex (least slope ratio \
         {slope_ratio:.4}), loaded in {load_s:.1} s",
        loaded.report.area,
        loaded.report.cells,
        loaded.report.interior_faces,
        loaded.report.boundary_cells
    );
    let outcome = real_run(&OnCpu, &loaded, &rows, &args.spec, |c| {
        c.threads = args.threads.max(1);
        c.advect = args.advect;
        c.band_lo = args.band_lo;
        if let Some(s) = args.c_scale {
            c.c_scale = s;
        }
    })?;
    let mut record = outcome.report;
    record["load"] = json!({
        "units": loaded.report.units, "gravity": loaded.report.gravity,
        "cells": loaded.report.cells, "ghost_cells": loaded.report.ghost_cells,
        "faces": loaded.report.faces, "interior_faces": loaded.report.interior_faces,
        "cell_rows": loaded.report.cell_rows, "face_rows": loaded.report.face_rows,
        "cell_rows_dropped": loaded.report.cell_rows_dropped, "face_rows_dropped": loaded.report.face_rows_dropped,
        "cell_volumes_raised": loaded.report.cell_volumes_raised, "face_areas_raised": loaded.report.face_areas_raised,
        "face_lengths_replaced": loaded.report.face_lengths_replaced,
        "boundary_cells": loaded.report.boundary_cells, "seconds": load_s,
        "cell_tables_not_convex": not_convex, "storage_slope_ratio_min": slope_ratio,
    });
    record["advect"] = json!(args.advect);
    if let Some(path) = &args.save {
        let token =
            fast_unsteady_swe_mode2::UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(args.spec.mode);
        let provenance = fast_unsteady_swe_mode2::Mode2Provenance::new(&token, "cpu");
        output::write_results_with_root_attrs(
            path,
            &loaded.mesh,
            &outcome.state,
            &provenance,
            &loaded.root_attrs,
        )?;
        record["saved"] = json!(path.display().to_string());
    }
    Ok(record)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("m2_real: {e}");
            return ExitCode::from(2);
        }
    };
    let (mut record, code) = match run(&args) {
        Ok(r) => (r, 0),
        Err(e) => {
            eprintln!("m2_real: {e}");
            let refused = json!({
                "refused": e.is_refusal(), "error": e.to_string(), "exit_code": e.exit_code(),
                "physics": args.spec.mode.cli_name(),
            });
            (refused, e.exit_code())
        }
    };
    record["label"] = json!(args.label);
    record["hdf"] = json!(
        args.hdf
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
    );
    if code == 0 {
        let last = &record["windows"]
            .as_array()
            .and_then(|w| w.last())
            .cloned()
            .unwrap_or(Value::Null);
        println!(
            "{} {}: steps {} dt {}..{} s, |dWSE| median {} p99 {} max {}, closure {}, implicit cells max {}, \
             Kron core max {}, {:.2} M cell-updates/s",
            args.label,
            record["physics"],
            record["steps"],
            record["dt_min_s"],
            record["dt_max_s"],
            last["abs_stage_difference"]["median"],
            last["abs_stage_difference"]["p99"],
            last["abs_stage_difference"]["max"],
            record["mass_closure"],
            record["implicit_cells_max"],
            record["kron_core_max"],
            record["cell_updates_per_s"].as_f64().unwrap_or(0.0) / 1.0e6,
        );
    }
    if let Err(e) = std::fs::write(&args.out, serde_json::to_string_pretty(&record).unwrap()) {
        eprintln!("m2_real: {}: {e}", args.out.display());
        return ExitCode::from(1);
    }
    println!("wrote {}", args.out.display());
    ExitCode::from(code as u8)
}
