//! `advise`: predict the cheapest and the fastest way to run a 2D plan before running it.
//!
//! The static part opens the plan and takes no hydraulic step: mesh, settings, rain and inflow
//! ([`fast_unsteady_2d::features`]) and the exact fill and work of the sparse Cholesky factor of
//! its pressure matrix. `--probe-steps N` then takes steps of the plan until N of them have
//! solved a system, and again from the peak of its storm when the start leaves the mesh dry. Some
//! of these steps also count the iterations of the multigrid solver on the same systems, and a GPU
//! in this machine runs the same steps. [`trace`] turns the steps into the totals of the storm, and
//! [`model`] those into seconds, dollars and memory on each machine of [`hardware`]. The JSON
//! report goes to stdout, a table of it to stderr.
//!
//! A probe is a process of its own, [`PROBE`]: it takes the way of `solve` to the engine, but its
//! steps end in [`fast_unsteady_2d::route::probe`], which hands back no result to write.

mod hardware;
mod model;
mod process;
mod trace;

use fast_unsteady_2d::features::{AreaFeatures, PlanFeatures};
use fast_unsteady_2d::storm::Storm;
use fast_unsteady_2d::{step_stats, volume_balance};
use fast_unsteady_bundle::hdf::Value as Setting;
use fast_unsteady_bundle::{Bundle, OpenOptions};
use hardware::Hardware;
pub(crate) use hardware::local_memory_gib;
use process::{Ended, run_within};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};
use trace::{Clock, Totals, Trace};

const SCHEMA: &str = "fast-unsteady-advise/v2";
/// The command of a probe's process. It is `advise`'s own: its arguments are those of
/// [`probe_arguments`].
pub const PROBE: &str = "advise-probe";
/// The most solving steps a probe takes.
const MAX_PROBE_STEPS: u64 = 1000;
/// The time stepping of a probe, seconds: the default and the most, a day.
const PROBE_SECONDS: u64 = 300;
const MAX_PROBE_SECONDS: u64 = 86_400;
/// What the process of a probe may take beyond its time stepping: reading a large plan, its last
/// warm-up steps, and the step and the samples under way when its time is up.
const PROBE_MARGIN: Duration = Duration::from_secs(1800);
/// Steps of a probe that count multigrid iterations, beside the first one that solves.
const SAMPLED_STEPS: u64 = 8;
/// A start with a smaller coupled share is reported as dry.
const DRY_ONSET: f64 = 0.15;
/// A start with a larger one already shows the wet storm.
const WET_ONSET: f64 = 0.9;
/// The iteration limit of a device probe: its default of 1000 can stop on stiff meshes.
const DEVICE_ITERATIONS_ENV: &str = "FAST_UNSTEADY_GPU_AMG_MAX_ITERS";
const DEVICE_ITERATIONS: &str = "5000";

/// Which part of the storm is probed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Window {
    /// The start, and the peak of rain and inflow when the start leaves the mesh dry.
    Auto,
    Onset,
    /// The start and the peak.
    Peak,
}

#[derive(Debug, PartialEq)]
struct Request {
    plan: PathBuf,
    x: Option<String>,
    probe_steps: Option<u64>,
    /// The most seconds of the time loop of each probe.
    probe_seconds: u64,
    window: Window,
    /// Probe this machine's GPU: `None` when it has one that can.
    gpu_probe: Option<bool>,
    hardware: Option<Vec<String>>,
    /// Dollars an hour of this machine.
    usd_per_hour: Option<f64>,
    /// The flags passed on to the probe's `solve`.
    rest: Vec<String>,
}

fn parse(args: &[String]) -> Result<Request, String> {
    let (mut plan, mut x, mut probe_steps, mut hardware) = (None, None, None, None);
    let (mut window, mut gpu_probe, mut usd_per_hour) = (Window::Auto, None, None);
    let mut probe_seconds = PROBE_SECONDS;
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--probe-steps" => {
                let v = value()?;
                let steps = v.parse().ok().filter(|n| (1..=MAX_PROBE_STEPS).contains(n));
                probe_steps = Some(steps.ok_or_else(|| {
                    format!("--probe-steps needs an integer from 1 to {MAX_PROBE_STEPS}, got {v}")
                })?);
            }
            "--probe-seconds" => {
                let v = value()?;
                let seconds = (v.parse().ok()).filter(|n| (1..=MAX_PROBE_SECONDS).contains(n));
                probe_seconds = seconds.ok_or_else(|| {
                    format!(
                        "--probe-seconds needs an integer from 1 to {MAX_PROBE_SECONDS}, got {v}"
                    )
                })?;
            }
            "--probe-window" => {
                window = match value()?.as_str() {
                    "auto" => Window::Auto,
                    "onset" => Window::Onset,
                    "peak" => Window::Peak,
                    v => return Err(format!("--probe-window is auto, onset or peak, not {v}")),
                };
            }
            "--gpu-probe" => {
                gpu_probe = match value()?.as_str() {
                    "auto" => None,
                    "on" => Some(true),
                    "off" => Some(false),
                    v => return Err(format!("--gpu-probe is auto, on or off, not {v}")),
                };
            }
            "--usd-per-hour" => {
                let v = value()?;
                let usd = v
                    .parse()
                    .ok()
                    .filter(|usd: &f64| usd.is_finite() && *usd > 0.0);
                usd_per_hour =
                    Some(usd.ok_or_else(|| {
                        format!("--usd-per-hour needs a positive number, got {v}")
                    })?);
            }
            "--hardware" => {
                let names: Vec<String> = value()?.split(',').map(|s| s.trim().to_owned()).collect();
                let unknown = |name: &&String| {
                    !hardware::CATALOG_NAMES.contains(&name.as_str())
                        && name.as_str() != hardware::LOCAL
                };
                if let Some(unknown) = names.iter().find(unknown) {
                    return Err(format!(
                        "--hardware: unknown {unknown:?}; known: {}, {}",
                        hardware::LOCAL,
                        hardware::CATALOG_NAMES.join(", ")
                    ));
                }
                hardware = Some(names);
            }
            "--x" => {
                let v = value()?;
                rest.extend([a.clone(), v.clone()]);
                x = Some(v);
            }
            "--out" | "--repeat" | "--placeholder" | "--ic-oracle" => {
                return Err(format!(
                    "{a} does not go with advise, which writes no result"
                ));
            }
            flag if flag.starts_with("--") => {
                rest.push(flag.to_owned());
                if crate::ensemble::takes_value(flag) {
                    rest.push(value()?);
                }
            }
            path if plan.is_none() => plan = Some(PathBuf::from(path)),
            other => return Err(format!("advise takes one plan, got also {other}")),
        }
    }
    if gpu_probe == Some(true) && probe_steps.is_none() {
        return Err("--gpu-probe on needs --probe-steps, the steps the GPU is to run".into());
    }
    Ok(Request {
        plan: plan.ok_or("advise needs a plan HDF")?,
        x,
        probe_steps,
        probe_seconds,
        window,
        gpu_probe,
        hardware,
        usd_per_hour,
        rest,
    })
}

/// The Cholesky factor of one area's pressure matrix.
#[derive(Debug, Clone, Copy, Default)]
struct Factor {
    /// Stored values of the supernodal factor.
    nnz_l: f64,
    nnz_l_exact: f64,
    /// `sum c_j^2` over the column counts of `L`.
    flops: f64,
    supernodes: usize,
    root_columns: usize,
    analysis_s: f64,
}

#[cfg(feature = "faer")]
fn factor(area: &AreaFeatures) -> Result<Option<Factor>, String> {
    use fast_unsteady_linalg::faer_spd::{FaerOptions, ordering_stats};
    let s = ordering_stats(&area.pattern, &FaerOptions::from_env(), None)
        .map_err(|e| format!("symbolic analysis of {:?}: {e}", area.name))?;
    Ok(Some(Factor {
        nnz_l: s.nnz_l as f64,
        nnz_l_exact: s.nnz_l_exact as f64,
        flops: s.flops_exact,
        supernodes: s.supernodes,
        root_columns: s.root_cols,
        analysis_s: s.ordering_s + s.symbolic_s,
    }))
}

/// A build without faer reports no factor.
#[cfg(not(feature = "faer"))]
fn factor(_: &AreaFeatures) -> Result<Option<Factor>, String> {
    Ok(None)
}

fn area_report(area: &AreaFeatures, factor: Option<&Factor>) -> Value {
    let cells = area.cells.max(1) as f64;
    json!({
        "name": area.name,
        "equation": area.equation,
        "theta": area.theta,
        "cells": area.cells,
        "faces": area.faces,
        "couplings": area.couplings,
        "cell_area_ft2": area.cell_area_ft2.as_ref().map(|a| json!({
            "minimum": a.minimum,
            "p01": a.p01,
            "median": a.median,
            "p99": a.p99,
            "maximum": a.maximum,
            "contrast": a.contrast(),
            "contrast_p99_p01": a.contrast_p99_p01(),
        })),
        "cholesky": factor.map(|f| json!({
            "nnz_l": f.nnz_l,
            "nnz_l_exact": f.nnz_l_exact,
            "nnz_l_exact_per_cell": f.nnz_l_exact / cells,
            "fill_ratio": f.nnz_l_exact / (area.cells + area.couplings).max(1) as f64,
            "flops": f.flops,
            "flops_per_cell": f.flops / cells,
            "factor_bytes": 8.0 * f.nnz_l,
            "factor_per_ccd_l3": 8.0 * f.nnz_l / model::CCD_L3_BYTES,
            "supernodes": f.supernodes,
            "root_columns": f.root_columns,
            "analysis_seconds": f.analysis_s,
        })),
    })
}

/// A directory of its own for the probe's files, removed with its contents.
struct ProbeDir(PathBuf);

impl ProbeDir {
    fn new() -> std::io::Result<Self> {
        let base = std::env::temp_dir();
        for k in 0.. {
            let dir = base.join(format!("fast-unsteady-advise-{}-{k}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                made => return made.map(|()| Self(dir)),
            }
        }
        unreachable!("a free name exists")
    }
}

impl Drop for ProbeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The solver flags the probe adds to the caller's: faer, on every core of one L3 cache. `solve`
/// runs faer on one thread, with the unpruned factor, unless `--faer-threads` says otherwise.
fn probe_solver(rest: &[String]) -> Vec<String> {
    let value = |flag: &str| {
        let at = rest.iter().position(|f| f == flag)?;
        rest.get(at + 1).cloned()
    };
    let mut flags = Vec::new();
    if !cfg!(feature = "faer") || value("--solver").is_some_and(|solver| solver != "faer") {
        return flags;
    }
    if value("--solver").is_none() {
        flags.extend(["--solver".to_owned(), "faer".to_owned()]);
    }
    let threads = value("--threads").unwrap_or_else(|| {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = cores.min(model::CCD_CORES).to_string();
        flags.extend(["--threads".to_owned(), threads.clone()]);
        threads
    });
    if cfg!(feature = "faer-parallel") && value("--faer-threads").is_none() {
        flags.extend(["--faer-threads".to_owned(), threads]);
    }
    flags
}

/// The flags of a device probe: the caller's without a solver choice, on the device path.
fn device_solver(rest: &[String]) -> Vec<String> {
    let mut flags = Vec::new();
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = crate::ensemble::takes_value(flag)
            .then(|| it.next())
            .flatten();
        if !matches!(flag.as_str(), "--solver" | "--faer-threads") {
            flags.push(flag.clone());
            flags.extend(value.cloned());
        }
    }
    for flag in [
        "--solver",
        "gpu-amg-vram",
        "--allow-unqualified-feature",
        "solver.gpu_dw_vram",
        "--allow-unqualified-feature",
        "solver.gpu_swe",
    ] {
        flags.push(flag.to_owned());
    }
    flags
}

/// The settings of a probe as the arguments of [`PROBE`], before the plan and its flags. They are
/// not environment variables, which a run would pass on to others or take from another's shell.
fn probe_arguments(probe: &step_stats::Probe) -> [String; 5] {
    [
        probe.record.to_string_lossy().into_owned(),
        probe.steps.to_string(),
        probe.limit.as_secs().to_string(),
        probe.forcing_start_s.to_string(),
        probe.sample_every.to_string(),
    ]
}

/// The command line of a probe's process, read back: the one for the solve route, and the probe.
pub fn read_probe(args: &[String]) -> Result<(Vec<String>, step_stats::Probe), String> {
    let [record, steps, limit, start, every, plan @ ..] = args else {
        return Err(format!("{PROBE} is started by advise --probe-steps"));
    };
    let count = |text: &String| {
        let n = text.parse().ok().filter(|&n: &u64| n > 0);
        n.ok_or_else(|| format!("{PROBE}: {text:?} is not a positive integer"))
    };
    let start = start.parse().ok();
    let probe = step_stats::Probe {
        record: record.into(),
        steps: count(steps)?,
        limit: Duration::from_secs(count(limit)?),
        forcing_start_s: start
            .filter(|s: &f64| s.is_finite() && *s >= 0.0)
            .ok_or_else(|| format!("{PROBE}: the start is not a number of seconds"))?,
        sample_every: count(every)?,
    };
    let command = std::iter::once(PROBE.to_owned()).chain(plan.iter().cloned());
    Ok((command.collect(), probe))
}

/// Why a probe's process gave no steps: its refusals, or the last thing it said.
fn failure(ended: &Ended) -> String {
    let report: Value = serde_json::from_slice(&ended.stdout).unwrap_or_default();
    let refusals = report["refusals"].as_array().into_iter().flatten();
    let refusals: Vec<_> = refusals
        .map(|r| {
            let text = |key: &str| r[key].as_str().unwrap_or("unknown").to_owned();
            format!("{}: {}", text("key"), text("detail"))
        })
        .collect();
    let stderr = String::from_utf8_lossy(&ended.stderr);
    // A panic closes with a hint on backtraces, which says nothing of the cause.
    let said = |line: &&str| !line.trim().is_empty() && !line.contains("RUST_BACKTRACE");
    let last = stderr.lines().rev().find(said).unwrap_or("no message");
    if refusals.is_empty() {
        last.to_owned()
    } else {
        refusals.join("; ")
    }
}

/// One probe: its steps, and the solver and the threads its process says it ran on.
struct Taken {
    trace: Trace,
    solver: String,
    threads: usize,
    wall_s: f64,
}

/// Take steps of the plan with `flags` until `steps` of them have solved a system or the time is
/// up, the rain and the boundary series starting `start_s` into the window. On the host every
/// `sample_every`-th solving step also counts multigrid iterations.
fn probe(
    req: &Request,
    flags: &[String],
    steps: u64,
    start_s: f64,
    sample_every: u64,
) -> Result<Taken, String> {
    let dir = ProbeDir::new().map_err(|e| format!("a directory for the probe: {e}"))?;
    let limit = Duration::from_secs(req.probe_seconds);
    let probe = step_stats::Probe {
        record: dir.0.join("steps.csv"),
        steps,
        limit,
        forcing_start_s: start_s,
        sample_every,
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut command = Command::new(exe);
    command
        .arg(PROBE)
        .args(probe_arguments(&probe))
        .arg(&req.plan)
        .args(flags);
    // What the environment says of records, limits, balances and the probes of earlier builds is
    // about other runs.
    for (name, _) in std::env::vars_os() {
        if step_stats::is_probe_setting(&name) {
            command.env_remove(&name);
        }
    }
    for name in [
        step_stats::STEP_STATS_ENV,
        step_stats::STOP_AFTER_STEPS_ENV,
        volume_balance::VOLUME_BALANCE_ENV,
    ] {
        command.env_remove(name);
    }
    if std::env::var_os(DEVICE_ITERATIONS_ENV).is_none() {
        command.env(DEVICE_ITERATIONS_ENV, DEVICE_ITERATIONS);
    }
    let started = Instant::now();
    let ended = run_within(&mut command, limit + PROBE_MARGIN)?;
    let wall_s = started.elapsed().as_secs_f64();
    let Some(status) = ended.status else {
        let limit = (limit + PROBE_MARGIN).as_secs();
        let said = failure(&ended);
        return Err(format!(
            "it was stopped after {limit} s without an end: {said}"
        ));
    };
    if !status.success() {
        return Err(format!("it ended with {status}: {}", failure(&ended)));
    }
    let report: Value = serde_json::from_slice(&ended.stdout)
        .map_err(|e| format!("it gave no report of itself: {e}"))?;
    let solver = report["solver"].as_str().ok_or("it names no solver")?;
    let threads = report["threads"].as_u64().ok_or("it names no threads")?;
    let text =
        std::fs::read_to_string(&probe.record).map_err(|e| format!("read the step record: {e}"))?;
    Ok(Taken {
        trace: Trace::parse(&text, start_s, sample_every)?,
        solver: solver.to_owned(),
        threads: usize::try_from(threads).unwrap_or(1).max(1),
        wall_s,
    })
}

/// The probes of one solver: from the start of the window and, if taken, from the peak.
#[derive(Debug, Default)]
struct Probes {
    onset: Trace,
    peak: Option<Trace>,
    solver: String,
    threads: usize,
    wall_s: f64,
}

impl Probes {
    /// A probe of the start, and a second one from where `peak` says, if it does.
    fn take(
        req: &Request,
        flags: &[String],
        steps: u64,
        sample_every: u64,
        peak: impl FnOnce(&Trace) -> Option<f64>,
    ) -> Result<Self, String> {
        let first = probe(req, flags, steps, 0.0, sample_every)?;
        let mut probes = Self {
            solver: first.solver,
            threads: first.threads,
            wall_s: first.wall_s,
            peak: None,
            onset: first.trace,
        };
        if let Some(start) = peak(&probes.onset) {
            let second = probe(req, flags, steps, start, sample_every)?;
            probes.wall_s += second.wall_s;
            probes.peak = Some(second.trace);
        }
        Ok(probes)
    }

    fn traces(&self) -> (&Trace, Option<&Trace>) {
        (&self.onset, self.peak.as_ref())
    }

    fn all(&self) -> impl Iterator<Item = &Trace> {
        std::iter::once(&self.onset).chain(&self.peak)
    }

    /// Whether any step solved a system: only then the steps say what the storm costs.
    fn solved(&self) -> bool {
        self.all().any(|trace| trace.solving().next().is_some())
    }

    /// The solves whose multigrid iterations were counted, and those sampled that gave no count.
    fn sampled(&self) -> [f64; 2] {
        let traces = self.all().map(Trace::sampled);
        traces.fold([0.0, 0.0], |sum, of| [sum[0] + of[0], sum[1] + of[1]])
    }

    /// Whether solves were counted beyond the first solving step.
    fn sampled_on(&self) -> bool {
        self.all()
            .any(|trace| trace.sampled()[0] > 0.0 && !trace.stand_in())
    }
}

/// The start of the storm's peak, when a second probe there tells more than the first.
fn peak_start(onset: &Trace, storm: Option<&Storm>, window: Window) -> Option<f64> {
    let start = storm?.peak_start(onset.span_s());
    let dry = onset.last_coupled().is_none_or(|share| share < WET_ONSET);
    let wanted = match window {
        Window::Auto => dry,
        Window::Onset => false,
        Window::Peak => true,
    };
    // Before the end of the first probe the peak is in it.
    (wanted && start > 0.0 && start >= onset.span_s()).then_some(start)
}

#[allow(clippy::unnecessary_lazy_evaluations)]
fn probe_report(trace: &Trace) -> Value {
    let solving = trace.solving();
    let count = solving.clone().count();
    let mean =
        |of: fn(&trace::Row) -> f64| solving.clone().map(of).sum::<f64>() / count.max(1) as f64;
    let cells = mean(|row| row.cells);
    let share = |cells_in: f64| (cells > 0.0).then(|| cells_in / cells);
    let [sampled, failed] = trace.sampled();
    json!({
        "forcing_start_seconds": trace.start_s,
        "steps": trace.rows.len(),
        "solving_steps": count,
        "simulated_seconds": trace.span_s(),
        "last_step_seconds": trace.rows.last().map(|row| row.step_s),
        "solves_per_step": mean(|row| row.solves),
        "iterations_per_solve": trace.iterations(),
        "sampled_solves": sampled,
        "failed_samples": failed,
        "ms_per_step": mean(|row| row.wall_ms),
        "solve_ms_per_step": mean(|row| row.solve_ms),
        "wet_fraction": share(mean(|row| row.wet)),
        "coupled_fraction": share(mean(|row| row.coupled)),
        "last_coupled_fraction": trace.last_coupled(),
    })
}

/// The counts of a plan nothing was probed of: a wet mesh and rough means.
fn prior(features: &PlanFeatures) -> Totals {
    let steps = if features.courant_stepping {
        features.steps_at_base as f64 * model::PRIOR.courant_steps
    } else {
        features.steps_at_base as f64
    };
    let solves = steps * model::PRIOR.solves_per_step;
    Totals {
        steps,
        solves,
        coupled_solves: solves,
        coupled_steps: steps,
        iterations: solves * model::PRIOR.iterations_per_solve,
        ..Totals::default()
    }
}

fn is_swe(features: &PlanFeatures) -> bool {
    !features
        .areas
        .iter()
        .all(|area| area.equation.starts_with("Diffusion Wave"))
}

fn storm_report(features: &PlanFeatures) -> Value {
    match &features.storm {
        Ok(Some(storm)) => json!({"rain_ft": storm.rain_ft, "inflow_ft": storm.inflow_ft}),
        Ok(None) => Value::Null,
        Err(e) => json!({"error": e}),
    }
}

/// The machines asked for; without a request the rented ones and this one.
fn machines(req: &Request) -> (Vec<Hardware>, Option<String>) {
    let wanted = |name: &str| {
        let names = req.hardware.as_ref();
        names.is_none_or(|names| names.iter().any(|n| n == name))
    };
    let mut found = hardware::catalog();
    found.retain(|h| wanted(&h.name) && (req.hardware.is_some() || h.usd_per_hour.is_some()));
    let mut no_gpu = None;
    if wanted(hardware::LOCAL) {
        let cpu = hardware::local_cpu(req.usd_per_hour);
        match hardware::local_gpu(&cpu, req.usd_per_hour) {
            Ok(gpu) => found.push(gpu),
            Err(e) => no_gpu = Some(e),
        }
        found.push(cpu);
    }
    (found, no_gpu)
}

/// The host's probes: of a plan whose time loop records its steps, which is a 2D-only one.
fn host_probes(
    req: &Request,
    flags: &[String],
    steps: u64,
    two_d_only: bool,
    storm: Option<&Storm>,
) -> Result<Probes, String> {
    if !two_d_only {
        return Err(
            "the plan couples its 2D area to a 1D reach, whose time loop neither records its \
             steps nor stops early; only 2D-only plans can be probed"
                .into(),
        );
    }
    let every = (steps / SAMPLED_STEPS).max(1);
    Probes::take(req, flags, steps, every, |onset| {
        peak_start(onset, storm, req.window)
    })
}

/// The same steps on this machine's GPU, and the memory bandwidth of the card.
fn device_probes(
    req: &Request,
    flags: &[String],
    steps: u64,
    host: &Probes,
) -> Result<(Probes, f64), String> {
    if !cfg!(feature = "gpu-amg") {
        return Err("this build has no gpu-amg".into());
    }
    let bandwidth = hardware::local_gpu_bandwidth()?;
    // The device counts the iterations of all its solves.
    let probes = Probes::take(req, &device_solver(flags), steps, 1, |_| {
        host.peak.as_ref().map(|peak| peak.start_s)
    })?;
    Ok((probes, bandwidth))
}

fn invalid(e: &str) -> ExitCode {
    eprintln!("fast-unsteady: {e}");
    ExitCode::from(2)
}

pub fn run(args: &[String]) -> ExitCode {
    let req = match parse(args) {
        Ok(req) => req,
        Err(e) => return invalid(&e),
    };
    // A flag the probe's solve would refuse is a usage error with or without a probe.
    if let Err(e) = crate::parse(&req.rest) {
        return invalid(&e);
    }
    if let Some(refusal) = crate::batch_physics_refusal(&req.rest) {
        return crate::setting_refused("advise", &refusal);
    }
    let open_options = OpenOptions {
        allow_sibling_execution_sidecar: req.rest.iter().any(|f| f == "--x-from-sibling-plan"),
    };
    let bundle =
        match Bundle::open_with_options(Path::new(&req.plan), req.x.as_deref(), open_options) {
            Ok(bundle) => bundle,
            Err(e) => return crate::bundle_error(e),
        };
    let read = PlanFeatures::read(&bundle).and_then(|features| {
        if features.areas.is_empty() {
            return Err("advise needs a plan with a 2D flow area".into());
        }
        let factors = features.areas.iter().map(factor);
        let factors = factors.collect::<Result<Vec<_>, _>>()?;
        bundle.h5.verify_source()?;
        Ok((features, factors))
    });
    let (features, factors) = match read {
        Ok(read) => read,
        Err(e) => return invalid(&e),
    };
    let only = bundle.summary.plan_parameters.get("2D Only");
    let two_d_only = only.and_then(Setting::as_text) == Some("True");
    drop(bundle);
    let (machines, no_gpu) = machines(&req);
    let storm = features.storm.as_ref().ok().and_then(Option::as_ref);

    let mut flags = req.rest.clone();
    flags.extend(probe_solver(&req.rest));
    let on_host = req
        .probe_steps
        .map(|steps| host_probes(&req, &flags, steps, two_d_only, storm));
    let probed = on_host.as_ref().and_then(|p| p.as_ref().ok());
    // The start, the peak or both: a dry start leaves the peak what it is.
    let host = probed.filter(|p| p.solved());
    let asked = req.gpu_probe == Some(true);
    let on_device = match (req.probe_steps, probed) {
        (Some(_), None) if asked => Some(Err("not started, as the host's failed".to_owned())),
        (Some(steps), Some(probes)) if asked || (req.gpu_probe.is_none() && probes.solved()) => {
            Some(device_probes(&req, &flags, steps, probes))
        }
        _ => None,
    };
    let device = on_device.as_ref().and_then(|p| p.as_ref().ok());

    let clock = Clock {
        window_s: features.window_seconds as f64,
        shortest_s: features.shortest_step_seconds,
    };
    let (counts, on_card) = match host {
        Some(host) => trace::totals(
            host.traces(),
            device.map(|(probes, _)| probes.traces()),
            storm,
            &clock,
            model::PRIOR.iterations_per_solve,
        ),
        None => (prior(&features), None),
    };
    let warmup = features.warmup_steps as f64;
    let sum = |of: fn(&Factor) -> f64| factors.iter().flatten().map(of).sum::<f64>();
    let mut load = model::Workload {
        cells: features.cells() as f64,
        faces: features.faces() as f64,
        window_hours: features.window_seconds as f64 / 3600.0,
        swe_elm: is_swe(&features),
        nnz_l: sum(|f| f.nnz_l),
        flops: sum(|f| f.flops),
        factor_unknown: factors.iter().any(Option::is_none),
        output_rows: features.output_rows as f64,
        ..model::Workload::default()
    };
    load.count(&counts, warmup);
    let whole = model::warmup_scale(&counts, warmup);
    load.device = on_card
        .zip(device)
        .map(|(sum, (_, bandwidth))| model::DeviceWork {
            solves: sum.solves * whole,
            iterations: sum.iterations * whole,
            solve_seconds: sum.solve_s * whole,
            host_seconds: sum.other_s * whole,
            bandwidth: *bandwidth,
        });
    // The CPU rows are faer's: the time of another solver says nothing of them.
    let measured = model::Measured {
        cpu: host.filter(|p| p.solver == "faer").map(|p| {
            let seconds = (counts.solve_s + counts.other_s) * whole;
            (p.threads, seconds)
        }),
    };
    let model = model::Model {
        load: &load,
        measured,
    };
    let advice = model.advise(&machines);

    let [sampled, failed] = host.map_or([0.0, 0.0], Probes::sampled);
    let basis = Basis {
        probed: host.is_some(),
        direct: host.is_some_and(|p| matches!(p.solver.as_str(), "faer" | "mkl")),
        sampled: host.is_some_and(Probes::sampled_on) && failed == 0.0,
    };
    let dry_onset = probed.and_then(|p| p.onset.dry(DRY_ONSET));
    let report_of = |probes: &Probes| {
        json!({
            "onset": probe_report(&probes.onset),
            "peak": probes.peak.as_ref().map(probe_report),
            "solver": probes.solver,
            "threads": probes.threads,
            "wall_seconds": probes.wall_s,
        })
    };
    let error = |e: &String| json!({"error": e});
    let areas = features.areas.iter().zip(&factors);
    let report = json!({
        "schema": SCHEMA,
        "plan": req.plan,
        "features": {
            "cells": features.cells(),
            "faces": features.faces(),
            "window_seconds": features.window_seconds,
            "base_step_seconds": features.base_step_seconds,
            "shortest_step_seconds": features.shortest_step_seconds,
            "courant_stepping": features.courant_stepping,
            "steps_at_base": features.steps_at_base,
            "warmup_steps": features.warmup_steps,
            "output_rows": features.output_rows,
            "storm": storm_report(&features),
            "areas": areas.map(|(a, f)| area_report(a, f.as_ref())).collect::<Vec<_>>(),
        },
        "probe": on_host.as_ref().map(|p| p.as_ref().map_or_else(error, report_of)),
        "device_probe": on_device.as_ref().map(|p| p.as_ref().map_or_else(error, |(p, _)| report_of(p))),
        "local_gpu": no_gpu,
        "workload": load,
        "equation_model": if load.swe_elm { "swe-elm" } else { "diffusion-wave" },
        "counts_from": if host.is_some() { "probe" } else { "prior" },
        "iterations_from": match host {
            Some(host) if host.sampled_on() => "probe",
            Some(_) if sampled > 0.0 => "first_solving_step",
            _ => "prior",
        },
        "dry_onset": dry_onset,
        "typical_error": {
            "cpu": typical_error(&load, &basis, false),
            "gpu": typical_error(&load, &basis, true),
        },
        "advice": advice,
        "unqualified": true,
    });
    crate::print(&report);
    eprint!("{}", model::table(&load, &advice));
    if let Some(probes) = probed.filter(|_| dry_onset == Some(true)) {
        let share = 100.0 * probes.onset.last_coupled().unwrap_or(0.0);
        let seen = match &probes.peak {
            _ if !probes.solved() => {
                "no probed step solved a system, so the counts are priors".to_owned()
            }
            Some(peak) => format!(
                "the wet part of the storm is taken from a probe at its peak, {:.1} h in",
                peak.start_s / 3600.0
            ),
            None => "no later part was probed, so the times lean to the dry side".to_owned(),
        };
        eprintln!("note: the start of the storm couples {share:.1}% of the cells; {seen}");
    }
    if host.is_some() && load.device.is_none() && !basis.sampled {
        let cause = if failed > 0.0 {
            let all = sampled + failed;
            format!("{failed:.0} of the {all:.0} multigrid solves sampled did not converge")
        } else if sampled > 0.0 {
            "the multigrid solves of the first solving step alone were counted".to_owned()
        } else {
            "no multigrid solve was counted".to_owned()
        };
        let times = if sampled == 0.0 {
            let prior = model::PRIOR.iterations_per_solve;
            format!("assume {prior:.0} iterations a solve")
        } else if failed > 0.0 {
            "leave them out".to_owned()
        } else {
            "rest on them".to_owned()
        };
        eprintln!("note: {cause}: the GPU times {times}, and their error is unknown");
    }
    if sampled > 0.0 && counts.iterations == 0.0 {
        eprintln!("note: the multigrid solver solves a mesh this small directly: 0 iterations");
    }
    if let (Some(_), Some(Err(e))) = (host, &on_device) {
        eprintln!("note: GPU times come from the CPU's multigrid sample, no device probe: {e}");
    }
    if load.swe_elm {
        eprintln!("note: SWE-ELM: constants of four meshes, good to a factor of about 2");
    }
    if let Some(Err(e)) = &on_host {
        eprintln!("fast-unsteady: advise: the probe failed, so the counts are priors: {e}");
        return ExitCode::from(1);
    }
    if let Some(Err(e)) = on_device.as_ref().filter(|_| asked) {
        eprintln!("fast-unsteady: advise: the device probe failed: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// What the counts of a storm rest on.
struct Basis {
    /// Steps of the plan that solved a system, not priors.
    probed: bool,
    /// They were solved by faer or MKL, as those behind the published errors.
    direct: bool,
    /// Multigrid iterations were counted along the probe, and no sampled solve gave up.
    sampled: bool,
}

/// The mean error of the predicted seconds on plans whose meshes were left out of the fit
/// (`docs/advise.md`); `None` where the counts are not those the errors were measured with, and
/// only the order of the machines means something. For SWE-ELM it is the error on the one plan
/// that was probed, which the fit had seen.
fn typical_error(load: &model::Workload, basis: &Basis, gpu: bool) -> Option<f64> {
    let on_device = load.device.is_some();
    let measured = match gpu {
        true => on_device || (basis.direct && basis.sampled),
        false => basis.direct && load.cpu_known(),
    };
    if !basis.probed || !measured {
        return None;
    }
    Some(match (load.swe_elm, gpu, on_device) {
        (true, false, _) => 0.67,
        (true, true, _) => 0.50,
        (false, false, _) => 0.16,
        (false, true, true) => 0.18,
        (false, true, false) => 0.34,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_its_flags_and_passes_solve_flags_on() {
        let req = parse(&s(&[
            "a.p01.hdf",
            "--probe-steps",
            "10",
            "--threads",
            "4",
            "--hardware",
            "a10,e5-32c",
        ]))
        .unwrap();
        assert_eq!(req.plan, PathBuf::from("a.p01.hdf"));
        assert_eq!(req.probe_steps, Some(10));
        assert_eq!(req.rest, s(&["--threads", "4"]));
        assert_eq!(req.hardware, Some(s(&["a10", "e5-32c"])));
        assert_eq!((req.window, req.gpu_probe), (Window::Auto, None));
        let flags = ["a.hdf", "--probe-window", "peak", "--gpu-probe", "off"];
        let own = ["--hardware", "local", "--usd-per-hour", "0.5"];
        let req = parse(&s(&[&flags[..], &own[..]].concat())).unwrap();
        assert_eq!((req.window, req.gpu_probe), (Window::Peak, Some(false)));
        assert_eq!((req.usd_per_hour, req.rest), (Some(0.5), vec![]));
        for (args, message) in [
            (vec![], "needs a plan"),
            (vec!["a.hdf", "b.hdf"], "one plan"),
            (vec!["a.hdf", "--out", "b.hdf"], "writes no result"),
            (vec!["a.hdf", "--probe-steps", "0"], "from 1 to"),
            (vec!["a.hdf", "--probe-steps"], "needs a value"),
            (vec!["a.hdf", "--hardware", "abacus"], "unknown \"abacus\""),
            (vec!["a.hdf", "--probe-seconds", "0"], "from 1 to 86400"),
            (vec!["a.hdf", "--probe-seconds", "86401"], "from 1 to 86400"),
            (
                vec!["a.hdf", "--probe-seconds", "18446744073709551615"],
                "from 1 to 86400",
            ),
            (vec!["a.hdf", "--gpu-probe", "on"], "needs --probe-steps"),
            (vec!["a.hdf", "--probe-window", "noon"], "onset or peak"),
            (vec!["a.hdf", "--gpu-probe", "maybe"], "on or off"),
            (vec!["a.hdf", "--usd-per-hour", "-1"], "positive number"),
        ] {
            let e = parse(&s(&args)).unwrap_err();
            assert!(e.contains(message), "{args:?}: {e}");
        }
    }

    #[cfg(feature = "faer-parallel")]
    #[test]
    fn the_probe_uses_the_threaded_factor() {
        assert_eq!(
            probe_solver(&s(&["--threads", "4"])),
            s(&["--solver", "faer", "--faer-threads", "4"])
        );
        let chosen = s(&["--solver", "faer", "--threads", "4", "--faer-threads", "2"]);
        assert_eq!(probe_solver(&chosen), s(&[]));
        assert_eq!(probe_solver(&s(&["--solver", "mkl"])), s(&[]));
        assert_eq!(probe_solver(&[]).len(), 6);
    }

    #[test]
    fn a_device_probe_keeps_the_features_and_drops_the_host_solver() {
        let flags = s(&[
            "--solver",
            "faer",
            "--threads",
            "4",
            "--faer-threads",
            "4",
            "--allow-unqualified-feature",
            "event.2d_rainfall",
        ]);
        let device = device_solver(&flags);
        assert_eq!(
            device[..4],
            flags[2..4]
                .iter()
                .chain(&flags[6..])
                .cloned()
                .collect::<Vec<_>>()
        );
        assert_eq!(device[4..6], s(&["--solver", "gpu-amg-vram"]));
        assert!(crate::parse(&device).is_ok());
    }

    #[test]
    fn a_probe_reads_what_it_was_started_with() {
        let probe = step_stats::Probe {
            record: PathBuf::from("a dir/steps.csv"),
            steps: 80,
            limit: Duration::from_secs(300),
            forcing_start_s: 1.0 / 3.0,
            sample_every: 10,
        };
        let plan = s(&["p.hdf", "--threads", "4"]);
        let line = [&probe_arguments(&probe)[..], &plan[..]].concat();
        let (command, read) = read_probe(&line).unwrap();
        assert_eq!(read, probe);
        assert_eq!(command, s(&[PROBE, "p.hdf", "--threads", "4"]));
        // By hand, and with a limit of none, a start before the storm or a stride of none.
        assert!(read_probe(&s(&["p.hdf"])).unwrap_err().contains("advise"));
        for (at, bad) in [(1, "0"), (2, "-1"), (3, "-5"), (3, "nan"), (4, "0")] {
            let mut line = line.clone();
            line[at] = bad.into();
            assert!(read_probe(&line).is_err(), "{at} {bad}");
        }
    }

    #[test]
    fn a_failed_probe_is_reported_by_its_cause() {
        let ended = |stdout: &str, stderr: &str| Ended {
            status: None,
            stdout: stdout.into(),
            stderr: stderr.into(),
        };
        let refused =
            r#"{"refusals": [{"key": "a.b", "detail": "no"}, {"key": "c", "detail": "nor"}]}"#;
        assert_eq!(failure(&ended(refused, "x\n")), "a.b: no; c: nor");
        let panic = "thread 'main' panicked at a.rs:1:2:\nthe cause\nnote: run with \
                     `RUST_BACKTRACE=1` environment variable to display a backtrace\n\n";
        assert_eq!(failure(&ended("", panic)), "the cause");
        assert_eq!(failure(&ended("", "")), "no message");
    }

    /// An error is quoted only for counts like those it was measured with.
    #[test]
    fn the_error_is_that_of_the_same_kind_of_counts() {
        let load = model::Workload::default();
        let basis = |probed, direct, sampled| Basis {
            probed,
            direct,
            sampled,
        };
        let of = |load: &model::Workload, basis: Basis| {
            [false, true].map(|gpu| typical_error(load, &basis, gpu))
        };
        assert_eq!(of(&load, basis(true, true, true)), [Some(0.16), Some(0.34)]);
        assert_eq!(of(&load, basis(false, false, false)), [None, None]);
        // No multigrid count, or an incomplete one; a probe with another solver.
        assert_eq!(of(&load, basis(true, true, false)), [Some(0.16), None]);
        assert_eq!(of(&load, basis(true, false, true)), [None, None]);
        let unknown = model::Workload {
            factor_unknown: true,
            ..load.clone()
        };
        assert_eq!(of(&unknown, basis(true, true, true)), [None, Some(0.34)]);
        // A device counts for itself.
        let device = model::Workload {
            device: Some(model::DeviceWork {
                solves: 1.0,
                iterations: 1.0,
                solve_seconds: 1.0,
                host_seconds: 1.0,
                bandwidth: 1.0,
            }),
            ..load
        };
        assert_eq!(
            of(&device, basis(true, true, false)),
            [Some(0.16), Some(0.18)]
        );
    }

    #[test]
    fn a_dry_start_is_probed_again_at_the_peak() {
        let trace = |coupled: f64| Trace {
            start_s: 0.0,
            rows: vec![trace::Row {
                hours: 1.0 / 60.0,
                step_s: 60.0,
                cells: 100.0,
                coupled,
                solves: 1.0,
                ..trace::Row::default()
            }],
        };
        let storm = Storm::of(60.0, vec![0.0, 0.0, 0.1, 0.9, 1.0]);
        let start = |coupled, window| peak_start(&trace(coupled), Some(&storm), window);
        assert_eq!(start(5.0, Window::Auto), Some(120.0));
        assert_eq!(start(95.0, Window::Auto), None);
        assert_eq!(start(95.0, Window::Peak), Some(120.0));
        assert_eq!(start(5.0, Window::Onset), None);
        assert_eq!(peak_start(&trace(5.0), None, Window::Peak), None);
        // One that solved nothing is as dry as can be.
        assert_eq!(start(0.0, Window::Auto), Some(120.0));
        let mut none = trace(0.0);
        none.rows[0].solves = 0.0;
        let again = peak_start(&none, Some(&storm), Window::Auto);
        assert_eq!(again, Some(120.0));
        // Rain that peaks at once is in the first probe.
        let early = Storm::of(60.0, vec![0.0, 0.9, 1.0]);
        assert_eq!(peak_start(&trace(5.0), Some(&early), Window::Auto), None);
    }
}
