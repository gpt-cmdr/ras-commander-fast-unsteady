//! Stage 3 of Mode 2: the CUDA engine against the CPU engine, bit for bit, and its throughput.
//!
//! usage: m2_gpu --out <dir> [--lib <library>] [--device <n> | --device host]
//!        [--analytic] [--quick]
//!        [--real <label>,<result.hdf>,<first row>,<last row>,<dt>[,<physics>[,<courant>[,<steps>]]]]...
//!        [--bit-steps <n>] [--threads <n>] [--no-cpu-full] [--dump-states <dir>] [--tag <text>]
//!        [--lockstep]
//!
//! `--analytic` runs every verification problem on both engines and compares the final states.
//! Each `--real` runs a real mesh for `--bit-steps` steps on both engines and compares, then the
//! whole window on the device for throughput (and on the CPU too, unless `--no-cpu-full`, to
//! compare the final states of the whole run). With `<courant>` over 0 the step follows the
//! explicit wave limit (`<dt>` is then the largest step); `<steps>` over 0 stops the long run
//! after that many steps, for an explicit run whose whole window is out of reach.
//!
//! `--dump-states` writes the final state of every real run as raw bytes
//! (`<case>.<physics>.<span>.<engine>.state`), so that runs made by different jobs can be compared
//! by digest: the whole window on the CPU of one machine against the device of another.
//!
//! `--lockstep` runs the same problems (each real mesh for `--bit-steps` steps) with both engines
//! driven as one instead: after each half of every step the flags, every face, every cell and
//! the whole state of the two are compared, and the first difference is reported with its step,
//! half, array, elements and values. It is the tool for finding where a device parts from the CPU.
//!
//! Writes `bitmatch.json` and `throughput.csv` into the directory. The exit code is 1 if any
//! comparison found a differing bit. Nothing here is a regulatory result.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use fast_unsteady_swe_mode2::gpu::{Library, OnBoth, OnCuda, bit_differences};
use fast_unsteady_swe_mode2::problems::{
    Launch, OnCpu, Outcome, ponds_run, sheet_run, square_run, stoker_run,
};
use fast_unsteady_swe_mode2::real::{RealSpec, real_run};
use fast_unsteady_swe_mode2::{Config, Mode2Error, PhysicsMode, State, Tally, hecras};
use serde_json::{Value, json};

struct RealCase {
    label: String,
    hdf: PathBuf,
    row0: usize,
    row1: usize,
    dt: f64,
    mode: PhysicsMode,
    courant: f64,
    max_steps: u64,
}

struct Args {
    out: PathBuf,
    lib: Option<PathBuf>,
    device: i32,
    analytic: bool,
    quick: bool,
    real: Vec<RealCase>,
    bit_steps: u64,
    threads: usize,
    cpu_full: bool,
    dump: Option<PathBuf>,
    tag: String,
    lockstep: bool,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        out: PathBuf::from("."),
        lib: None,
        device: 0,
        analytic: false,
        quick: false,
        real: Vec::new(),
        bit_steps: 20,
        threads: std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16),
        cpu_full: true,
        dump: None,
        tag: String::new(),
        lockstep: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => args.out = value()?.into(),
            "--lib" => args.lib = Some(value()?.into()),
            "--device" => {
                let v = value()?;
                args.device = if v == "host" {
                    -1
                } else {
                    v.parse().map_err(|_| format!("--device {v:?}"))?
                };
            }
            "--analytic" => args.analytic = true,
            "--quick" => args.quick = true,
            "--no-cpu-full" => args.cpu_full = false,
            "--lockstep" => args.lockstep = true,
            "--tag" => args.tag = value()?,
            "--dump-states" => args.dump = Some(value()?.into()),
            "--bit-steps" => {
                args.bit_steps = value()?.parse().map_err(|_| "--bit-steps".to_string())?
            }
            "--threads" => args.threads = value()?.parse().map_err(|_| "--threads".to_string())?,
            "--real" => {
                let v = value()?;
                let parts: Vec<&str> = v.split(',').collect();
                if parts.len() < 5 {
                    return Err(format!(
                        "--real {v:?}: want label,hdf,row0,row1,dt[,physics[,courant[,steps]]]"
                    ));
                }
                let number = |s: &str| {
                    s.parse::<f64>()
                        .map_err(|_| format!("--real {v:?}: {s:?} is not a number"))
                };
                let mode = match parts.get(5) {
                    Some(name) => PhysicsMode::parse(name)
                        .ok_or_else(|| format!("--real {v:?}: physics {name:?}"))?,
                    None => PhysicsMode::SweSx,
                };
                args.real.push(RealCase {
                    label: parts[0].to_string(),
                    hdf: parts[1].into(),
                    row0: number(parts[2])? as usize,
                    row1: number(parts[3])? as usize,
                    dt: number(parts[4])?,
                    mode,
                    courant: parts.get(6).map_or(Ok(0.0), |s| number(s))?,
                    max_steps: parts.get(7).map_or(Ok(0.0), |s| number(s))? as u64,
                });
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(args)
}

/// One comparison: the differing arrays of two final states.
fn compare(label: &str, cpu: &State, dev: &State, records: &mut Vec<Value>, extra: Value) -> bool {
    let diffs = bit_differences(cpu, dev);
    let same = diffs.is_empty();
    let values = 4 * cpu.vol.len() + 2 * cpu.u.len();
    println!(
        "{} {label}: {} doubles compared{}",
        if same { "BITMATCH" } else { "MISMATCH" },
        values,
        if same {
            String::new()
        } else {
            format!(", differing: {diffs:?}")
        }
    );
    let mut rec = json!({
        "label": label,
        "bit_identical": same,
        "doubles_compared": values,
        "flags_compared": cpu.flags.len(),
        "differences": diffs.iter().map(|(name, count, first)| json!({ "array": name, "elements": count, "first": first })).collect::<Vec<_>>(),
    });
    for (key, value) in extra.as_object().into_iter().flatten() {
        rec[key.as_str()] = value.clone();
    }
    records.push(rec);
    same
}

type Problem = Box<dyn Fn(&dyn Runner) -> Result<Outcome, Mode2Error>>;

/// The verification problems, with their labels.
fn problems(quick: bool) -> Vec<(String, Problem)> {
    let (sx, hll) = (PhysicsMode::SweSx, PhysicsMode::SweHllTsg);
    let mut list: Vec<(String, Problem)> = Vec::new();
    let sizes: &[(usize, usize)] = if quick {
        &[(200, 4)]
    } else {
        &[(200, 4), (400, 8), (800, 16)]
    };
    for &(n, sub) in sizes {
        list.push((
            format!("stoker swe-sx N={n}"),
            Box::new(move |on| on.stoker(sx, n, sub, &[], 1)),
        ));
        list.push((
            format!("stoker swe-hll-tsg N={n}"),
            Box::new(move |on| on.stoker(hll, n, sub, &[], 1)),
        ));
        let refine = [n / 2 + n / 10, n / 2 + n / 5, n / 2 + 3 * n / 10];
        list.push((
            format!("stoker swe-sx N={n}, 3 cells split in 8 (micro-islands)"),
            Box::new(move |on| on.stoker(sx, n, sub, &refine, 8)),
        ));
    }
    let cells: &[f64] = if quick { &[20.0] } else { &[20.0, 5.0, 2.0] };
    for &dx in cells {
        list.push((
            format!("sheet swe-hll-tsg dx={dx}"),
            Box::new(move |on| on.sheet(hll, dx)),
        ));
    }
    for mode in [sx, hll] {
        let name = mode.cli_name();
        list.push((
            format!("ponds {name}"),
            Box::new(move |on| on.ponds(mode, 500, 10.0, 1.0, 0.0)),
        ));
        list.push((
            format!("ponds {name}, awkward numbers"),
            Box::new(move |on| on.ponds(mode, 500, 7.3, 0.731, 0.123_456_7)),
        ));
        let n = if quick { 24 } else { 64 };
        list.push((
            format!("square {name}"),
            Box::new(move |on| on.square(mode, n, 200)),
        ));
    }
    list
}

fn analytic(dev: &OnCuda, quick: bool, records: &mut Vec<Value>) -> Result<bool, Mode2Error> {
    let mut all = true;
    for (label, run) in problems(quick) {
        let cpu = run(&OnCpu)?;
        let gpu = run(dev)?;
        // The measures of the two runs must agree as well as the states.
        let mut a = cpu.report.clone();
        let mut b = gpu.report.clone();
        a["engine"] = Value::Null;
        b["engine"] = Value::Null;
        let extra = json!({ "kind": "analytic", "reports_identical": a == b, "steps": cpu.report["steps"] });
        all &= compare(&label, &cpu.state, &gpu.state, records, extra) && a == b;
    }
    Ok(all)
}

/// Every problem asked for with the two engines in lockstep. A run that parts is reported and
/// the next one goes on: the answer is whether all stayed in step.
fn lockstep(args: &Args, lib: &Arc<Library>, records: &mut Vec<Value>) -> Result<bool, Mode2Error> {
    let mut all = true;
    let mut one = |label: &str, run: &dyn Fn(&OnBoth) -> Result<Outcome, Mode2Error>| {
        let pair = OnBoth {
            lib: lib.clone(),
            device: args.device,
            tally: Arc::new(Tally::default()),
        };
        let found = run(&pair);
        let steps = pair.tally.steps.load(Ordering::Relaxed);
        let values = pair.tally.values.load(Ordering::Relaxed);
        match &found {
            Ok(_) => println!("LOCKSTEP {label}: {steps} steps, {values} numbers compared"),
            Err(e) => println!("PARTED {label}: after {steps} steps in step: {e}"),
        }
        all &= found.is_ok();
        records.push(json!({
            "label": label, "in_step": found.is_ok(), "steps_in_step": steps, "numbers_compared": values,
            "error": found.as_ref().err().map(|e| e.to_string()),
        }));
    };
    if args.analytic {
        for (label, run) in problems(args.quick) {
            one(&label, &|pair| run(pair));
        }
    }
    for case in &args.real {
        let loaded = hecras::load(&case.hdf)?;
        let rows = loaded.rows(None)?;
        let threads = args.threads.max(1);
        let spec = RealSpec {
            mode: case.mode,
            row0: case.row0,
            row1: case.row1,
            dt: case.dt,
            courant: case.courant,
            wet_depth: 0.01,
            max_steps: if args.bit_steps > 0 {
                args.bit_steps
            } else {
                case.max_steps
            },
        };
        let label = format!(
            "{} {} first {} steps",
            case.label,
            case.mode.cli_name(),
            spec.max_steps
        );
        one(&label, &|pair| {
            real_run(pair, &loaded, &rows, &spec, |c: &mut Config| {
                c.threads = threads
            })
        });
    }
    Ok(all)
}

/// The analytic problems on a launcher, as an object-safe trait (the runs are generic).
trait Runner {
    fn stoker(
        &self,
        mode: PhysicsMode,
        n: usize,
        sub: usize,
        refine: &[usize],
        parts: usize,
    ) -> Result<Outcome, Mode2Error>;
    fn sheet(&self, mode: PhysicsMode, dx: f64) -> Result<Outcome, Mode2Error>;
    fn ponds(
        &self,
        mode: PhysicsMode,
        steps: usize,
        dx: f64,
        scale: f64,
        shift: f64,
    ) -> Result<Outcome, Mode2Error>;
    fn square(&self, mode: PhysicsMode, n: usize, steps: usize) -> Result<Outcome, Mode2Error>;
}

impl<L: Launch> Runner for L {
    fn stoker(
        &self,
        mode: PhysicsMode,
        n: usize,
        sub: usize,
        refine: &[usize],
        parts: usize,
    ) -> Result<Outcome, Mode2Error> {
        stoker_run(self, mode, n, sub, refine, parts, |_| {})
    }
    fn sheet(&self, mode: PhysicsMode, dx: f64) -> Result<Outcome, Mode2Error> {
        sheet_run(self, mode, dx, |_| {})
    }
    fn ponds(
        &self,
        mode: PhysicsMode,
        steps: usize,
        dx: f64,
        scale: f64,
        shift: f64,
    ) -> Result<Outcome, Mode2Error> {
        ponds_run(self, mode, steps, dx, scale, shift)
    }
    fn square(&self, mode: PhysicsMode, n: usize, steps: usize) -> Result<Outcome, Mode2Error> {
        square_run(self, mode, n, steps, |_| {})
    }
}

fn csv_row(tag: &str, label: &str, engine: &str, r: &Value) -> String {
    let last = r["windows"]
        .as_array()
        .and_then(|w| w.last())
        .cloned()
        .unwrap_or(Value::Null);
    let n = |v: &Value| v.as_f64().map_or(String::new(), |x| format!("{x}"));
    // the difference from native means something only if the run reached the native row
    let reached = last["complete"] == true;
    let d = |v: &Value| if reached { n(v) } else { String::new() };
    [
        tag.to_string(),
        label.to_string(),
        r["physics"].as_str().unwrap_or("").to_string(),
        engine.to_string(),
        n(&r["cells"]),
        n(&r["faces"]),
        n(&r["steps"]),
        n(&r["dt_max_s"]),
        n(&r["wall_s"]),
        format!(
            "{:.4}",
            r["cell_updates_per_s"].as_f64().unwrap_or(0.0) / 1.0e6
        ),
        n(&r["seconds_begin"]),
        n(&r["seconds_islands"]),
        n(&r["seconds_finish"]),
        n(&r["mass_closure"]),
        n(&r["implicit_cells_max"]),
        n(&r["kron_core_max"]),
        d(&last["abs_stage_difference"]["median"]),
        d(&last["abs_stage_difference"]["p99"]),
        d(&last["abs_stage_difference"]["max"]),
        format!(
            "{:.1}",
            r["engine_device_bytes"].as_f64().unwrap_or(0.0) / 1048576.0
        ),
        format!(
            "{:.1}",
            (r["device_total_bytes"].as_f64().unwrap_or(0.0)
                - r["device_free_bytes"].as_f64().unwrap_or(0.0))
                / 1048576.0
        ),
        format!(
            "{:.1}",
            r["device_total_bytes"].as_f64().unwrap_or(0.0) / 1048576.0
        ),
        r["truncated"].to_string(),
    ]
    .join(",")
}

const CSV_HEAD: &str = "tag,case,physics,engine,cells,faces,steps,dt_s,wall_s,M_cell_updates_per_s,seconds_begin,\
seconds_islands,seconds_finish,mass_closure,implicit_cells_max,kron_core_max,dwse_median,dwse_p99,dwse_max,\
engine_device_MiB,device_used_MiB,device_total_MiB,truncated";

fn real(
    args: &Args,
    dev: &OnCuda,
    records: &mut Vec<Value>,
    csv: &mut Vec<String>,
    runs: &mut Vec<Value>,
) -> Result<bool, Mode2Error> {
    let mut all = true;
    for case in &args.real {
        let loaded = hecras::load(&case.hdf)?;
        let rows = loaded.rows(None)?;
        println!(
            "{}: {} cells, {} faces",
            case.label, loaded.mesh.nc, loaded.mesh.nf
        );
        let threads = args.threads.max(1);
        let tune = |c: &mut Config| c.threads = threads;
        let mut spec = RealSpec {
            mode: case.mode,
            row0: case.row0,
            row1: case.row1,
            dt: case.dt,
            courant: case.courant,
            wet_depth: 0.01,
            max_steps: args.bit_steps,
        };
        let mut note = |label: &str, engine: &str, mut report: Value| {
            csv.push(csv_row(&args.tag, label, engine, &report));
            report["case"] = json!(label);
            report["tag"] = json!(args.tag);
            runs.push(report);
        };
        let dump = |span: &str, engine: &str, state: &State| -> Result<(), Mode2Error> {
            if let Some(dir) = &args.dump {
                let name = format!(
                    "{}.{}.{span}.{engine}.state",
                    case.label,
                    case.mode.cli_name()
                );
                std::fs::create_dir_all(dir)
                    .and_then(|()| state.write_raw(&dir.join(&name)))
                    .map_err(|e| Mode2Error::Input(format!("{name}: {e}")))?;
            }
            Ok(())
        };
        if args.bit_steps > 0 {
            let cpu = real_run(&OnCpu, &loaded, &rows, &spec, tune)?;
            let gpu = real_run(dev, &loaded, &rows, &spec, tune)?;
            let first = format!("first{}", args.bit_steps);
            dump(&first, "cpu", &cpu.state)?;
            dump(&first, dev_name(dev), &gpu.state)?;
            let label = format!(
                "{} {} first {} steps",
                case.label,
                case.mode.cli_name(),
                args.bit_steps
            );
            let extra = json!({ "kind": "real", "steps": cpu.report["steps"], "cells": loaded.mesh.nc, "faces": loaded.mesh.nf });
            all &= compare(&label, &cpu.state, &gpu.state, records, extra);
            note(
                &format!("{} (first {} steps)", case.label, args.bit_steps),
                "cpu",
                cpu.report,
            );
            note(
                &format!("{} (first {} steps)", case.label, args.bit_steps),
                dev_name(dev),
                gpu.report,
            );
        }
        spec.max_steps = case.max_steps;
        let (span, file_span, row_label) = if case.max_steps > 0 {
            (
                format!("{} steps", case.max_steps),
                format!("steps{}", case.max_steps),
                format!("{} ({} steps)", case.label, case.max_steps),
            )
        } else {
            (
                "whole window".to_string(),
                "whole".to_string(),
                case.label.clone(),
            )
        };
        let gpu = real_run(dev, &loaded, &rows, &spec, tune)?;
        dump(&file_span, dev_name(dev), &gpu.state)?;
        println!(
            "  {} {span} on {}: {:.2} M cell-updates/s, {:.2} s, closure {}",
            case.label,
            dev_name(dev),
            gpu.report["cell_updates_per_s"].as_f64().unwrap_or(0.0) / 1.0e6,
            gpu.report["wall_s"].as_f64().unwrap_or(0.0),
            gpu.report["mass_closure"]
        );
        if args.cpu_full {
            let cpu = real_run(&OnCpu, &loaded, &rows, &spec, tune)?;
            println!(
                "  {} {span} on cpu ({threads} threads): {:.2} M cell-updates/s, {:.2} s",
                case.label,
                cpu.report["cell_updates_per_s"].as_f64().unwrap_or(0.0) / 1.0e6,
                cpu.report["wall_s"].as_f64().unwrap_or(0.0)
            );
            let label = format!("{} {} {span}", case.label, case.mode.cli_name());
            let extra = json!({ "kind": "real", "steps": cpu.report["steps"], "cells": loaded.mesh.nc, "faces": loaded.mesh.nf });
            all &= compare(&label, &cpu.state, &gpu.state, records, extra);
            dump(&file_span, "cpu", &cpu.state)?;
            note(&row_label, "cpu", cpu.report);
        }
        note(&row_label, dev_name(dev), gpu.report);
    }
    Ok(all)
}

fn dev_name(dev: &OnCuda) -> &'static str {
    if dev.device >= 0 {
        "cuda"
    } else {
        "cuda-host-reference"
    }
}

fn run(args: &Args) -> Result<bool, Mode2Error> {
    let lib: Arc<Library> = match &args.lib {
        Some(path) => Library::load_from(path)?,
        None => Library::load()?,
    };
    println!(
        "library {} (built with -fmad={})",
        lib.path().display(),
        lib.built_with_fmad()
    );
    let dev = OnCuda {
        lib: lib.clone(),
        device: args.device,
    };
    let (mut records, mut csv, mut runs) = (Vec::new(), vec![CSV_HEAD.to_string()], Vec::new());
    let mut locks = Vec::new();
    let mut all = true;
    if args.lockstep {
        all &= lockstep(args, &lib, &mut locks)?;
    } else {
        if args.analytic {
            all &= analytic(&dev, args.quick, &mut records)?;
        }
        all &= real(args, &dev, &mut records, &mut csv, &mut runs)?;
    }
    let compared: usize = records
        .iter()
        .map(|r| r["doubles_compared"].as_u64().unwrap_or(0) as usize)
        .sum();
    let doc = json!({
        "stage": "3 CPU against CUDA, bit for bit",
        "tag": args.tag,
        "library": lib.path().display().to_string(),
        "device_code_built_with_fmad": lib.built_with_fmad(),
        "device": args.device,
        "comparisons": records.len(),
        "bit_identical": records.iter().filter(|r| r["bit_identical"] == true).count(),
        "doubles_compared": compared,
        "all_bit_identical": all,
        "records": records,
        "runs": runs,
        "lockstep_runs": locks.len(),
        "lockstep_in_step": locks.iter().filter(|r| r["in_step"] == true).count(),
        "lockstep": locks,
    });
    std::fs::create_dir_all(&args.out)
        .map_err(|e| Mode2Error::Input(format!("{}: {e}", args.out.display())))?;
    let write = |name: &str, text: String| {
        std::fs::write(args.out.join(name), text)
            .map_err(|e| Mode2Error::Input(format!("{name}: {e}")))
    };
    write("bitmatch.json", serde_json::to_string_pretty(&doc).unwrap())?;
    write("throughput.csv", csv.join("\n") + "\n")?;
    if args.lockstep {
        println!(
            "{} of {} lockstep runs stayed in step; wrote {}",
            doc["lockstep_in_step"],
            doc["lockstep_runs"],
            args.out.display()
        );
    } else {
        println!(
            "{} of {} comparisons bit-identical ({compared} doubles); wrote {}",
            doc["bit_identical"],
            doc["comparisons"],
            args.out.display()
        );
    }
    Ok(all)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("m2_gpu: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("m2_gpu: {e}");
            ExitCode::from(e.exit_code() as u8)
        }
    }
}
