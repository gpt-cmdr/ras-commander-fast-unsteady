//! The cost model of `advise`: seconds, dollars and memory of a storm on each machine.
//!
//! Every term is a count (flops of the factor, bytes of the factor and the state, solves, steps,
//! multigrid iterations) times a constant fitted to runs of this engine. The constants are seconds
//! per 1e9 of the counted unit unless noted. `docs/advise.md` has their errors on meshes left out
//! of the fit.

use super::hardware::{Hardware, Processor};
use super::trace::Totals;
use fast_unsteady_2d::route;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// The L3 cache one core complex of the Genoa CPUs shares.
pub const CCD_L3_BYTES: f64 = 32.0 * 1024.0 * 1024.0;
/// Cores that share it. More threads than that do not speed one factorization up.
pub const CCD_CORES: usize = 8;

/// The counts a plan without a probe is given: rough means over the fitted plans.
pub struct Prior {
    pub solves_per_step: f64,
    /// Steps a Courant-controlled run takes per step of the base interval.
    pub courant_steps: f64,
    pub iterations_per_solve: f64,
}

pub const PRIOR: Prior = Prior {
    solves_per_step: 3.0,
    courant_steps: 2.0,
    iterations_per_solve: 30.0,
};

/// What one storm asks of the engine.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Workload {
    pub cells: f64,
    pub faces: f64,
    pub window_hours: f64,
    /// SWE-ELM, which has constants of its own; else diffusion wave.
    pub swe_elm: bool,
    /// Steps that solve a system, the warm-up included, and those that do not.
    pub steps: f64,
    pub dry_steps: f64,
    /// Linear solves of all steps with the direct solver.
    pub solves: f64,
    /// Shares of the cells with a nonzero off-diagonal entry, over the solves and the steps.
    pub coupled_per_solve: f64,
    pub coupled_per_step: f64,
    /// Iterations of the CPU's multigrid solver on the same systems.
    pub iterations_per_solve: f64,
    pub nnz_l: f64,
    pub flops: f64,
    /// `nnz_l` and `flops` are not known, which is not to say none: the build has no faer to
    /// analyse the factor with.
    pub factor_unknown: bool,
    pub output_rows: f64,
    /// The solver work of a probe on a device.
    pub device: Option<DeviceWork>,
}

/// One storm as a device probe saw it, over its whole window.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct DeviceWork {
    pub solves: f64,
    pub iterations: f64,
    /// Seconds in the solver, on a device of `bandwidth` GB/s, and on its host.
    pub solve_seconds: f64,
    pub host_seconds: f64,
    pub bandwidth: f64,
}

/// The threads of the probe on this machine and the seconds it gives the time loop of one storm.
/// The device's are in [`DeviceWork`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Measured {
    pub cpu: Option<(usize, f64)>,
}

impl Workload {
    /// Take the counts of `sum`, with the warm-up steps as costly as the others.
    pub fn count(&mut self, sum: &Totals, warmup_steps: f64) {
        let whole = warmup_scale(sum, warmup_steps);
        self.steps = sum.steps * whole;
        self.dry_steps = sum.dry_steps;
        self.solves = sum.solves * whole;
        self.coupled_per_solve = sum.coupled_solves / sum.solves.max(1e-9);
        self.coupled_per_step = sum.coupled_steps / sum.steps.max(1e-9);
        self.iterations_per_solve = sum.iterations / sum.solves.max(1e-9);
    }

    /// Whether the time and memory of a CPU run can be told: a diffusion wave spends most of them
    /// on the factor, SWE-ELM next to nothing.
    pub fn cpu_known(&self) -> bool {
        self.swe_elm || !self.factor_unknown
    }

    /// The same storm with every cell wet.
    fn all_wet(&self) -> Self {
        let mut wet = self.clone();
        let wider = 1.0 / self.coupled_per_solve.max(1e-3);
        if let Some(device) = &mut wet.device {
            device.solve_seconds *= wider;
        }
        wet.coupled_per_solve = 1.0;
        wet.coupled_per_step = 1.0;
        wet
    }

    /// Solves and iterations of the device's solver, from the CPU's. Its inexact solves take one
    /// more outer iteration on a mostly dry mesh.
    fn device_counts(&self) -> (f64, f64) {
        let solves = self.solves * (2.1 - 0.95 * self.coupled_per_solve);
        (
            solves,
            self.solves * (4.0 + 0.9 * self.iterations_per_solve),
        )
    }
}

pub fn warmup_scale(sum: &Totals, warmup_steps: f64) -> f64 {
    1.0 + warmup_steps / (sum.steps + sum.dry_steps).max(1.0)
}

/// Share of a memory a configuration may fill.
const FILL: f64 = 0.92;
/// The largest batch measured.
const MAX_BATCH: usize = 32;
const GIB: f64 = (1u64 << 30) as f64;

/// Below this coupled share the solver settings [`DRY_SETTINGS`] pay (`docs/advise.md`).
const MOSTLY_DRY: f64 = 0.1;
const DRY_SETTINGS: &str = "FAST_UNSTEADY_FAER_STRIP_DIAG=1 FAST_UNSTEADY_FAER_STRIP_MAX_FRAC=0.1";
/// Iterations per solve from which a mesh is reported as stiff for multigrid.
const STIFF: f64 = 60.0;

/// Constants of a diffusion-wave storm on faer.
mod cpu {
    /// Arithmetic per flop of the factor of the coupled cells.
    pub const FLOP: f64 = 0.008_17;
    /// Per cell and solve.
    pub const SOLVE: f64 = 153.9;
    /// Share of the solve's arithmetic that threads do not speed up.
    pub const SOLVE_SERIAL: f64 = 0.3;
    /// Per cell and step, and more per coupled cell; a step that solves nothing against one that
    /// does; the share that threads do not speed up.
    pub const STEP: f64 = 406.9;
    pub const WET: f64 = 141.7;
    pub const DRY: f64 = 0.214;
    pub const STEP_SERIAL: f64 = 0.349;
    /// Passes over the factor in a solve; bytes per cell of a solve and of a step.
    pub const FACTOR_PASSES: f64 = 4.46;
    pub const SOLVE_BYTES: f64 = 43.6;
    pub const STEP_BYTES: f64 = 150.1;
    /// Loading a plan, per cell.
    pub const LOAD: f64 = 4726.0;
    /// Factors below this many flops run on one thread.
    pub const SMALL_FLOPS: f64 = 1e8;
}

/// Constants of a diffusion-wave storm in device memory. Three parts take their time from three
/// things: the host's part of the solver (the multigrid hierarchy) from the host's cores, the
/// launches of an iteration from nothing in the table, and the bytes from the card's bandwidth.
/// Only the bytes grow with every storm of a batch.
mod device {
    /// Bytes per wet cell of a solve and of an iteration.
    pub const SOLVE_BYTES: f64 = 2571.0;
    pub const ITERATION_BYTES: f64 = 761.0;
    /// Launches: seconds per 1000 iterations, once per batch.
    pub const ITERATION: f64 = 0.2035;
    /// The most of a probe's solver time that is taken for launches.
    pub const MOST_LAUNCHES: f64 = 0.8;
    /// On the host, per wet cell and solve, and per cell and step.
    pub const HOST_SOLVE: f64 = 4.263;
    pub const HOST_STEP: f64 = 90.3;
    /// Host time of each further storm of a batch, against the first.
    pub const HOST_NEXT: f64 = 0.0912;
    /// Loading a plan, per cell, and each storm of a batch.
    pub const LOAD: f64 = 7373.0;
    pub const LOAD_STORM: f64 = 125.0;
    /// The share of the mesh a dry cell still costs.
    pub const DRY: f64 = 0.1;
}

/// Constants of an SWE-ELM storm: seconds per 1000 solves, per cell and solve, and more per
/// coupled cell, on eight threads or a small device. Nearly all of its time is outside the
/// solver, so the memory of the machine does not enter.
mod swe {
    pub const CPU: [f64; 3] = [5.17, 38.8, 27.6];
    pub const CPU_SERIAL: f64 = 0.325;
    pub const DEVICE: [f64; 3] = [2.3, 34.7, 13.2];
    pub const NEXT_STORM: f64 = 0.491;
}

fn swe_seconds(w: &Workload, [solve, cell, wet]: [f64; 3]) -> f64 {
    w.solves * (solve / 1e3 + w.cells / 1e9 * (cell + wet * w.coupled_per_solve))
}

/// Seconds of the time loop of one storm on `threads` cores while `lanes` storms share the
/// machine: arithmetic over the threads, and bytes over the lane's part of the bandwidth.
fn cpu_loop(w: &Workload, lanes: usize, threads: usize, processor: &Processor) -> f64 {
    let &Processor::Cpu {
        bandwidth,
        core_bandwidth,
        core_time,
        ..
    } = processor
    else {
        return f64::NAN;
    };
    let parts = threads as f64;
    if w.swe_elm {
        let speed = |threads: f64| 1.0 / threads + swe::CPU_SERIAL;
        return swe_seconds(w, swe::CPU) * speed(parts) / speed(8.0);
    }
    let cells = w.cells / 1e9;
    let solving = if w.flops > cpu::SMALL_FLOPS {
        threads.min(CCD_CORES)
    } else {
        1
    };
    let solve_speed = match solving {
        1 => 1.0,
        n => 1.0 / n as f64 + cpu::SOLVE_SERIAL,
    };
    let wet_solves = w.solves * w.coupled_per_solve;
    let solve = cpu::FLOP * wet_solves * w.flops / 1e9 + cpu::SOLVE * w.solves * cells;
    let step = cpu::STEP * cells * (w.steps + cpu::DRY * w.dry_steps)
        + cpu::WET * cells * w.steps * w.coupled_per_step;
    let bytes = cpu::FACTOR_PASSES * 8.0 * w.nnz_l / 1e9 * wet_solves
        + cpu::SOLVE_BYTES * cells * w.solves
        + cpu::STEP_BYTES * cells * (w.steps + w.dry_steps);
    let lane_bandwidth = (bandwidth / lanes as f64).min(core_bandwidth * parts);
    let work = solve * solve_speed + step * (1.0 / parts + cpu::STEP_SERIAL);
    work * core_time + bytes / lane_bandwidth
}

/// Seconds of the time loop of a batch of `storms` advanced together on one device.
fn device_loop(w: &Workload, storms: usize, host_time: f64, bandwidth: f64) -> f64 {
    let further = storms as f64 - 1.0;
    if w.swe_elm {
        let one = match w.device {
            Some(d) => d.solve_seconds * d.bandwidth / bandwidth + d.host_seconds,
            None => swe_seconds(w, swe::DEVICE),
        };
        return one * (1.0 + swe::NEXT_STORM * further);
    }
    let launch = |iterations: f64| device::ITERATION * iterations / 1e3;
    let (host, launches, bytes) = match w.device {
        Some(probed) => {
            let most = device::MOST_LAUNCHES * probed.solve_seconds;
            let launches = launch(probed.iterations).min(most);
            let bytes = (probed.solve_seconds - launches) * probed.bandwidth;
            (probed.host_seconds, launches, bytes)
        }
        None => {
            let cells = w.cells / 1e9;
            let (solves, iterations) = w.device_counts();
            let wet = cells * (device::DRY + (1.0 - device::DRY) * w.coupled_per_solve);
            let steps = w.steps + 0.35 * w.dry_steps;
            let host = device::HOST_SOLVE * wet * solves + device::HOST_STEP * cells * steps;
            let bytes = device::SOLVE_BYTES * solves + device::ITERATION_BYTES * iterations;
            (host, launch(iterations), wet * bytes)
        }
    };
    host * host_time * (1.0 + device::HOST_NEXT * further)
        + launches
        + (1.0 + further) * bytes / bandwidth
}

/// Host memory of a run of `storms` at once: one mesh, and the state, factor and buffered output
/// of each storm. GiB, on the high side of the runs measured.
fn host_gib(w: &Workload, storms: usize, factor: bool) -> f64 {
    let mcells = w.cells / 1e6;
    let output = w.output_rows * (w.cells + w.faces) * 4.0 / GIB;
    let factor = if factor { 8.0 * w.nnz_l / GIB } else { 0.0 };
    3.6 * mcells + storms as f64 * (1.55 * mcells + output + factor)
}

/// Device memory of a batch, GiB, with every cell wet and the packed subgrid tables.
fn vram_gib(w: &Workload, storms: usize) -> f64 {
    let mcells = w.cells / 1e6;
    (250.0 + 850.0 * mcells + storms as f64 * (90.0 + 930.0 * mcells)) / 1024.0
}

/// Peak memory of one storm on native HEC-RAS 7.0.2, GiB: within a fifth of eight of the ten
/// plans measured from 0.05 to 1.5 million cells. Each of its storms holds its own mesh.
fn native_gib(w: &Workload) -> f64 {
    0.3 + 9.5 * w.cells / 1e6
}

/// Why a report has no CPU rows ([`Workload::cpu_known`]).
const NO_CPU_ROWS: &str = "this build has no faer, so the work of the Cholesky factor, most of a \
                           CPU run, is unknown: no CPU rows, and no pick between CPU and GPU; \
                           advise from a build with the faer feature";

/// The Cargo features that commands need, and whether this program has them.
const FEATURES: [(&str, bool); 3] = [
    ("faer", cfg!(feature = "faer")),
    ("faer-parallel", cfg!(feature = "faer-parallel")),
    ("gpu-amg", cfg!(feature = "gpu-amg")),
];

fn built_with(feature: &str) -> bool {
    FEATURES.contains(&(feature, true))
}

/// The most of `limit` things at once that `fits`.
fn most(limit: usize, fits: impl Fn(usize) -> bool) -> usize {
    (1..=limit).take_while(|&n| fits(n)).last().unwrap_or(0)
}

/// One way to run storms on one machine.
#[derive(Debug, Clone, Serialize)]
struct Choice {
    hardware: String,
    solver: &'static str,
    /// `WxTc`: workers and threads of each; `BN`: storms of a device batch.
    config: String,
    storms_at_once: usize,
    /// Seconds until the storms that run at once are all done.
    seconds: f64,
    /// The same steps with every cell wet from the start.
    seconds_all_wet: f64,
    /// Cells times simulated seconds per second of wall time: does not depend on the step.
    cell_sim_seconds_per_second: f64,
    usd_per_100_storms: Option<f64>,
    usd_per_mcell_sim_hour: Option<f64>,
    host_gib: f64,
    vram_gib: Option<f64>,
    /// Without the plan, the output and the opt-ins the plan itself needs.
    command: String,
    /// The Cargo features a build needs to run it at this speed, and whether this one has them.
    build_features: Vec<&'static str>,
    in_this_build: bool,
}

/// The model of one plan on the machines it is asked about.
pub struct Model<'a> {
    pub load: &'a Workload,
    pub measured: Measured,
}

impl Model<'_> {
    /// Seconds of `storms` at once on `h`, with `threads` cores each on a CPU. On this machine
    /// the model is scaled to the time its probe took.
    fn seconds(&self, h: &Hardware, w: &Workload, storms: usize, threads: usize) -> f64 {
        let cells = w.cells / 1e9;
        match h.processor {
            Processor::Cpu { .. } => {
                let probed = self.measured.cpu.filter(|_| h.local);
                let scale = probed.map_or(1.0, |(threads, seconds)| {
                    seconds / cpu_loop(self.load, 1, threads, &h.processor).max(1e-9)
                });
                scale * cpu_loop(w, storms, threads, &h.processor) + cpu::LOAD * cells
            }
            Processor::Gpu {
                bandwidth, host, ..
            } => {
                let load = device::LOAD * host + device::LOAD_STORM * storms as f64;
                device_loop(w, storms, host, bandwidth) + load * cells
            }
        }
    }

    fn choice(&self, h: &Hardware, storms: usize, threads: usize) -> Choice {
        let w = self.load;
        let cpu = h.is_cpu();
        let opt_in = if w.swe_elm {
            route::UNQUALIFIED_GPU_SWE
        } else {
            route::UNQUALIFIED_GPU_DW_VRAM
        };
        let on_device = format!("--solver gpu-amg-vram --allow-unqualified-feature {opt_in}");
        let command = match (cpu, storms) {
            (true, 1) => {
                format!("solve --solver faer --threads {threads} --faer-threads {threads}")
            }
            (true, _) => format!(
                "solve-ensemble --solver faer --cpu-workers {storms} \
                 --cpu-threads-per-worker {threads} --cpu-pin auto"
            ),
            (false, 1) => format!("solve {on_device}"),
            (false, _) => format!("solve-ensemble {on_device} ({storms} storms per batch)"),
        };
        let build_features = match (cpu, threads) {
            (true, 1) => vec!["faer"],
            (true, _) => vec!["faer", "faer-parallel"],
            (false, _) => vec!["gpu-amg"],
        };
        let config = if cpu {
            format!("{storms}x{threads}c")
        } else {
            format!("B{storms}")
        };
        let seconds = self.seconds(h, w, storms, threads);
        let work = storms as f64 * w.cells * w.window_hours;
        let usd = h.usd_per_hour.map(|usd| usd * seconds / 3600.0);
        Choice {
            hardware: h.name.clone(),
            solver: if cpu { "faer" } else { "gpu-amg-vram" },
            config,
            storms_at_once: storms,
            seconds,
            seconds_all_wet: self.seconds(h, &w.all_wet(), storms, threads),
            cell_sim_seconds_per_second: work * 3600.0 / seconds,
            usd_per_100_storms: usd.map(|usd| 100.0 * usd / storms as f64),
            usd_per_mcell_sim_hour: usd.map(|usd| 1e6 * usd / work),
            host_gib: host_gib(w, storms, cpu),
            vram_gib: (!cpu).then(|| vram_gib(w, storms)),
            command,
            in_this_build: build_features.iter().all(|feature| built_with(feature)),
            build_features,
        }
    }

    /// The most storms at once that fit `h` with `threads` cores each: by its cores alone, or its
    /// card's memory, when nobody could say how much memory it has.
    fn capacity(&self, h: &Hardware, threads: usize) -> usize {
        let w = self.load;
        let host = |n: usize, factor| {
            let needed = host_gib(w, n, factor);
            h.host_gib.is_none_or(|gib| needed <= FILL * gib)
        };
        match h.processor {
            Processor::Cpu { cores, .. } => most(cores / threads, |n| host(n, true)),
            Processor::Gpu { vram_gib: size, .. } => most(MAX_BATCH, |n| {
                host(n, false) && vram_gib(w, n) <= FILL * size
            }),
        }
    }

    fn choices(&self, h: &Hardware) -> Vec<Choice> {
        let mut found = Vec::new();
        match h.processor {
            Processor::Cpu { .. } if !self.load.cpu_known() => {}
            Processor::Cpu { cores, .. } => {
                for threads in [2, 4, CCD_CORES] {
                    let most = self.capacity(h, threads);
                    found.extend((most > 1).then(|| self.choice(h, most, threads)));
                }
                let mut alone = vec![CCD_CORES.min(cores), cores];
                alone.dedup();
                for threads in alone {
                    let fits = self.capacity(h, threads) > 0;
                    found.extend(fits.then(|| self.choice(h, 1, threads)));
                }
            }
            Processor::Gpu { .. } => {
                let most = self.capacity(h, 1);
                let sizes = [1, 2, 4, 8, 12, 16, 24, MAX_BATCH];
                let sizes = sizes.into_iter().filter(|&n| n < most);
                let sizes = sizes.chain((most > 0).then_some(most));
                found.extend(sizes.map(|n| self.choice(h, n, 1)));
            }
        }
        found
    }

    /// What a machine's memory allows, ours and native HEC-RAS's.
    fn memory(&self, h: &Hardware) -> Value {
        let native = native_gib(self.load);
        let native_most = h.host_gib.map(|gib| (FILL * gib / native).floor());
        let cores = match h.processor {
            Processor::Cpu { cores, .. } => cores,
            Processor::Gpu { vcpus, .. } => vcpus as usize,
        };
        let lanes = (cores / 2).max(1) as f64;
        json!({
            "name": h.name,
            "description": h.description,
            "usd_per_hour": h.usd_per_hour,
            "fitted": h.measured,
            // Without it the counts below leave the memory of the machine out.
            "host_memory_known": h.host_gib.is_some(),
            "cpu_workers_max": (h.is_cpu() && self.load.cpu_known())
                .then(|| [2, 4, CCD_CORES].map(|t| json!({"threads": t, "workers": self.capacity(h, t)}))),
            "gpu_batch_max": (!h.is_cpu()).then(|| self.capacity(h, 1)),
            "native_storms_max": native_most,
            // Fewer native storms fit than there are pairs of cores to run them.
            "native_ram_wall": h.is_cpu().then(|| native_most.map(|most| most < lanes)),
        })
    }

    /// Every configuration on `machines`, the cheapest and the fastest. `robust` says whether the
    /// pick is the same with the whole mesh wet.
    pub fn advise(&self, machines: &[Hardware]) -> Value {
        let w = self.load;
        let found: Vec<Choice> = machines.iter().flat_map(|h| self.choices(h)).collect();
        let left_out = !w.cpu_known() && machines.iter().any(Hardware::is_cpu);
        let pick = |goal: fn(&Choice, f64) -> Option<f64>| {
            if left_out {
                return None;
            }
            let least = |time: fn(&Choice) -> f64| {
                let costs = found.iter().filter_map(|c| Some((c, goal(c, time(c))?)));
                costs.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(c, _)| c)
            };
            let best = least(|c| c.seconds)?;
            let wet = least(|c| c.seconds_all_wet)?;
            let mut pick = json!(best);
            pick["robust"] =
                ((&best.hardware, &best.config) == (&wet.hardware, &wet.config)).into();
            Some(pick)
        };
        json!({
            "lowest_cost": pick(|c, seconds| Some(c.usd_per_100_storms? * seconds / c.seconds)),
            "lowest_latency": pick(|_, seconds| Some(seconds)),
            "no_cpu_rows": left_out.then_some(NO_CPU_ROWS),
            "hardware": machines.iter().map(|h| self.memory(h)).collect::<Vec<_>>(),
            "host_gib_per_storm": w.cpu_known()
                .then(|| host_gib(w, 1, true) - host_gib(w, 0, true)),
            "host_gib_shared": host_gib(w, 0, true),
            "vram_gib_per_storm": vram_gib(w, 1) - vram_gib(w, 0),
            "vram_gib_shared": vram_gib(w, 0),
            "native_gib_per_storm": native_gib(w),
            "mostly_dry_settings": (!w.swe_elm && w.coupled_per_step <= MOSTLY_DRY)
                .then_some(DRY_SETTINGS),
            "multigrid": {
                "iterations_per_solve": w.iterations_per_solve,
                "stiff": w.iterations_per_solve >= STIFF,
                "factor_flops_per_cell_iteration": (!w.factor_unknown)
                    .then(|| w.flops / w.cells.max(1.0) / w.iterations_per_solve.max(1.0)),
                "device_solves": w.device.map_or(w.device_counts().0, |d| d.solves),
                "device_iterations": w.device.map_or(w.device_counts().1, |d| d.iterations),
                "device_measured": w.device.is_some(),
            },
            "configurations": found,
        })
    }
}

/// The report for a terminal.
pub fn table(w: &Workload, advice: &Value) -> String {
    let factor = if w.factor_unknown {
        "factor unknown".to_owned()
    } else {
        let mib = 8.0 * w.nnz_l / f64::from(1 << 20);
        format!("factor {mib:.0} MiB and {:.2} Gflop", w.flops / 1e9)
    };
    let mut out = format!(
        "{}, {:.0} cells, {:.0} steps, {:.0} solves, {:.1}% of the cells coupled, {:.0} multigrid \
         iterations a solve, {factor}\n\
         {:<11}{:<14}{:<8}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}\n",
        if w.swe_elm {
            "SWE-ELM"
        } else {
            "diffusion wave"
        },
        w.cells,
        w.steps,
        w.solves,
        100.0 * w.coupled_per_step,
        w.iterations_per_solve,
        "hardware",
        "solver",
        "config",
        "seconds",
        "all wet",
        "Mcell-s/s",
        "$/100",
        "$/Mcell-h",
        "host GiB",
        "VRAM GiB"
    );
    let empty = Vec::new();
    let text = |v: &Value| v.as_str().unwrap_or("-").to_owned();
    let number =
        |v: Option<f64>, digits: usize| v.map_or("-".to_owned(), |x| format!("{x:.digits$}"));
    // The features the commands need and this program lacks.
    let mut lacking = BTreeSet::new();
    for c in advice["configurations"].as_array().unwrap_or(&empty) {
        let star = if c["in_this_build"] == false { "*" } else { "" };
        let needs = c["build_features"].as_array().unwrap_or(&empty);
        let needs = needs.iter().filter_map(Value::as_str);
        lacking.extend(needs.filter(|feature| !built_with(feature)));
        let best = |goal: &str| {
            let b = &advice[goal];
            b["hardware"] == c["hardware"] && b["config"] == c["config"]
        };
        let mark = match (best("lowest_cost"), best("lowest_latency")) {
            (true, true) => "  <- cheapest and fastest",
            (true, false) => "  <- cheapest",
            (false, true) => "  <- fastest",
            (false, false) => "",
        };
        let speed = c["cell_sim_seconds_per_second"].as_f64();
        out.push_str(&format!(
            "{:<11}{:<14}{:<8}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{:>10}{mark}\n",
            text(&c["hardware"]),
            text(&c["solver"]) + star,
            text(&c["config"]),
            number(c["seconds"].as_f64(), 1),
            number(c["seconds_all_wet"].as_f64(), 1),
            number(speed.map(|v| v / 1e6), 1),
            number(c["usd_per_100_storms"].as_f64(), 3),
            number(c["usd_per_mcell_sim_hour"].as_f64(), 5),
            number(c["host_gib"].as_f64(), 1),
            number(c["vram_gib"].as_f64(), 1),
        ));
    }
    if !lacking.is_empty() {
        let features: Vec<_> = lacking.into_iter().collect();
        out.push_str(&format!(
            "note: * takes a build with {}, which this one is not\n",
            features.join(" and ")
        ));
    }
    if let Some(why) = advice["no_cpu_rows"].as_str() {
        out.push_str(&format!("note: {why}\n"));
    }
    if advice["mostly_dry_settings"].is_string() {
        out.push_str(&format!(
            "note: a mostly dry mesh: {DRY_SETTINGS} (opt-in) spares faer the dry rows\n"
        ));
    }
    if advice["multigrid"]["stiff"] == true {
        out.push_str(&format!(
            "note: stiff for multigrid ({:.0} iterations a solve): the direct solver has the \
             advantage, and the device path needs FAST_UNSTEADY_GPU_AMG_MAX_ITERS=5000\n",
            w.iterations_per_solve
        ));
    }
    for h in advice["hardware"].as_array().unwrap_or(&empty) {
        if h["host_memory_known"] == false {
            out.push_str(&format!(
                "note: the memory of {} is unknown: its storms at once are not limited by it\n",
                text(&h["name"])
            ));
        }
        if h["native_ram_wall"] == true {
            out.push_str(&format!(
                "note: native HEC-RAS needs about {:.1} GiB a storm: the memory of {} holds {:.0} \
                 at once, fewer than its cores could run\n",
                advice["native_gib_per_storm"].as_f64().unwrap_or(0.0),
                text(&h["name"]),
                h["native_storms_max"].as_f64().unwrap_or(0.0),
            ));
        }
    }
    for (goal, name) in [("lowest_cost", "cheapest"), ("lowest_latency", "fastest")] {
        if advice[goal]["robust"] == false {
            out.push_str(&format!(
                "note: with every cell wet another configuration is the {name}\n"
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::hardware::{self, catalog};
    use super::*;

    /// The counts of three benchmarked storms, from their step records.
    fn wet_534k() -> Workload {
        Workload {
            cells: 533_639.0,
            faces: 1_103_719.0,
            window_hours: 10.0,
            steps: 60.0,
            solves: 429.0,
            coupled_per_solve: 0.985,
            coupled_per_step: 0.985,
            iterations_per_solve: 26.6,
            nnz_l: 24_251_941.0,
            flops: 1.760_977e9,
            output_rows: 2.0,
            device: Some(DeviceWork {
                solves: 429.0,
                iterations: 8383.0,
                solve_seconds: 14.9,
                host_seconds: 2.8,
                bandwidth: 288.0,
            }),
            ..Workload::default()
        }
    }

    fn dry_1512k() -> Workload {
        Workload {
            cells: 1_511_766.0,
            faces: 3_103_758.0,
            window_hours: 3.0,
            steps: 79.0,
            dry_steps: 120.0,
            solves: 86.0,
            coupled_per_solve: 0.0201,
            coupled_per_step: 0.0201,
            iterations_per_solve: 3.3,
            nnz_l: 84_455_375.0,
            flops: 17.669_807e9,
            output_rows: 19.0,
            device: Some(DeviceWork {
                solves: 171.0,
                iterations: 1505.0,
                solve_seconds: 1.5,
                host_seconds: 12.1,
                bandwidth: 288.0,
            }),
            ..Workload::default()
        }
    }

    fn stiff_300k() -> Workload {
        Workload {
            cells: 300_219.0,
            faces: 610_000.0,
            window_hours: 6.0,
            steps: 120.0,
            solves: 847.0,
            coupled_per_solve: 0.99,
            coupled_per_step: 0.99,
            iterations_per_solve: 72.0,
            nnz_l: 12_000_000.0,
            flops: 0.9e9,
            output_rows: 7.0,
            ..Workload::default()
        }
    }

    fn machine(name: &str) -> Hardware {
        catalog().into_iter().find(|h| h.name == name).unwrap()
    }

    fn model(load: &Workload) -> Model<'_> {
        Model {
            load,
            measured: Measured::default(),
        }
    }

    fn near(predicted: f64, measured: f64, tolerance: f64) {
        let error = predicted / measured - 1.0;
        assert!(error.abs() < tolerance, "{predicted} s for {measured} s");
    }

    #[test]
    fn predicts_the_measured_packs_and_batches() {
        // Makespans of the published runs, seconds.
        let e5 = machine("e5-32c");
        for (w, lanes, threads, measured) in [
            (wet_534k(), 4, 8, 27.4),
            (wet_534k(), 8, 4, 40.9),
            (wet_534k(), 16, 2, 73.0),
            (dry_1512k(), 4, 8, 49.9),
            (dry_1512k(), 8, 4, 68.2),
            (dry_1512k(), 16, 2, 108.7),
        ] {
            near(model(&w).choice(&e5, lanes, threads).seconds, measured, 0.3);
        }
        for (w, name, storms, measured) in [
            (wet_534k(), "a10", 16, 114.8),
            (wet_534k(), "a100", 32, 104.9),
            (wet_534k(), "rtx6000", 16, 118.8),
            (dry_1512k(), "a10", 12, 46.2),
            (dry_1512k(), "a100", 24, 83.4),
        ] {
            let choice = model(&w).choice(&machine(name), storms, 1);
            near(choice.seconds, measured, 0.35);
        }
    }

    #[test]
    fn a_faster_card_gains_on_the_bytes_only() {
        // A 508k-cell plan by its record on a GTX 1660 Ti, on two rented cards.
        let w = Workload {
            cells: 507_853.0,
            faces: 1_107_815.0,
            window_hours: 1.0,
            steps: 182.0,
            solves: 700.0,
            coupled_per_solve: 0.9,
            coupled_per_step: 0.9,
            device: Some(DeviceWork {
                solves: 942.0,
                iterations: 35_173.0,
                solve_seconds: 81.6,
                host_seconds: 13.3,
                bandwidth: 288.0,
            }),
            ..stiff_300k()
        };
        for (name, storms, measured) in [
            ("a100", 1, 47.2),
            ("a100", 16, 253.2),
            ("rtx6000", 1, 68.4),
            ("rtx6000", 12, 390.6),
        ] {
            let choice = model(&w).choice(&machine(name), storms, 1);
            near(choice.seconds, measured, 0.2);
        }
    }

    #[test]
    fn a_dry_mesh_costs_less_and_a_batch_is_cheaper_than_a_storm() {
        let w = dry_1512k();
        let (model, a10) = (model(&w), machine("a10"));
        let one = model.choice(&a10, 1, 1);
        let eight = model.choice(&a10, 8, 1);
        assert!(one.seconds < one.seconds_all_wet);
        assert!(one.seconds < eight.seconds);
        assert!(eight.usd_per_100_storms < one.usd_per_100_storms);
        // The metrics that do not depend on the step or the number of storms.
        let speed = w.cells * 3.0 * 3600.0 / one.seconds;
        near(one.cell_sim_seconds_per_second, speed, 1e-9);
        let usd = 1.29 * eight.seconds / 3600.0 / (8.0 * 1.511_766 * 3.0);
        near(eight.usd_per_mcell_sim_hour.unwrap(), usd, 1e-9);
    }

    #[test]
    fn iterations_make_a_stiff_mesh_dear_for_the_device_only() {
        let stiff = stiff_300k();
        let mild = Workload {
            iterations_per_solve: 10.0,
            ..stiff.clone()
        };
        let seconds = |w: &Workload, name| model(w).choice(&machine(name), 1, 8).seconds;
        assert!(seconds(&stiff, "a10") > 1.3 * seconds(&mild, "a10"));
        assert_eq!(seconds(&stiff, "e5-32c"), seconds(&mild, "e5-32c"));
        let advice = model(&stiff).advise(&catalog());
        assert_eq!(advice["multigrid"]["stiff"], true);
        assert!(table(&stiff, &advice).contains("stiff for multigrid"));
        // A probe on a device that found more work than the sample replaces it.
        let probed = Workload {
            device: Some(DeviceWork {
                solves: 2189.0,
                iterations: 184_000.0,
                solve_seconds: 166.0,
                host_seconds: 11.0,
                bandwidth: 288.0,
            }),
            ..stiff.clone()
        };
        assert!(seconds(&probed, "a10") > 1.5 * seconds(&stiff, "a10"));
        assert_eq!(
            model(&probed).advise(&catalog())["multigrid"]["device_measured"],
            true
        );
    }

    #[test]
    fn this_machine_is_scaled_to_its_probe() {
        let w = wet_534k();
        let local = Hardware {
            local: true,
            ..machine("e5-32c")
        };
        let measured = Measured {
            cpu: Some((8, 40.0)),
        };
        let model = Model { load: &w, measured };
        let load = cpu::LOAD * w.cells / 1e9;
        near(model.choice(&local, 1, 8).seconds, 40.0 + load, 1e-9);
        // Others are not.
        let other = model.choice(&machine("e5-32c"), 1, 8).seconds;
        assert!(other < 40.0, "{other}");
    }

    #[test]
    fn swe_elm_has_constants_of_its_own() {
        // A 122k-cell plan of 120 steps: 32.3 s on eight cores, 19.5 s on a GTX 1660 Ti.
        let w = Workload {
            cells: 122_457.0,
            swe_elm: true,
            window_hours: 1.0,
            steps: 120.0,
            solves: 2530.0,
            coupled_per_solve: 0.98,
            coupled_per_step: 0.98,
            ..stiff_300k()
        };
        near(
            model(&w).choice(&machine("e5-32c"), 1, 8).seconds,
            32.3,
            0.25,
        );
        near(model(&w).choice(&machine("a10"), 1, 1).seconds, 19.5, 0.25);
        let text = table(&w, &model(&w).advise(&catalog()));
        assert!(text.starts_with("SWE-ELM"));
    }

    #[test]
    fn capacities_stay_inside_measured_memory() {
        // Peaks of the published runs: 57.8 GiB of 16 workers; 2661 MiB of one storm with packed
        // tables on a device; 14.5 GiB of native HEC-RAS.
        let w = dry_1512k();
        let model = model(&w);
        assert!(host_gib(&w, 16, true) > 57.8 && host_gib(&w, 16, true) < 1.2 * 57.8);
        assert!(vram_gib(&w, 1) > 2661.0 / 1024.0 && vram_gib(&w, 1) < 1.2 * 2661.0 / 1024.0);
        near(native_gib(&w), 14.5, 0.1);
        let e5 = machine("e5-32c");
        assert_eq!(model.capacity(&e5, 2), 16);
        assert_eq!(model.capacity(&machine("h100"), 1), 32);
        // Sixteen storms of ours fit in 128 GiB, seven of native.
        let memory = model.memory(&e5);
        assert_eq!(memory["native_storms_max"], 8.0);
        assert_eq!(memory["native_ram_wall"], true);
        assert!(table(&w, &model.advise(&catalog())).contains("native HEC-RAS needs"));
        // A machine of unknown memory has no limit.
        let unknown = Hardware {
            host_gib: None,
            ..e5.clone()
        };
        assert_eq!(model.capacity(&unknown, 2), 16);
        assert_eq!(model.memory(&unknown)["native_ram_wall"], Value::Null);
        // And the report says so.
        let unknown = Hardware {
            name: "somewhere".into(),
            ..unknown
        };
        let advice = model.advise(&[unknown, e5]);
        let known = |k: usize| advice["hardware"][k]["host_memory_known"].clone();
        assert_eq!((known(0), known(1)), (json!(false), json!(true)));
        let text = table(&w, &advice);
        assert_eq!(text.matches("the memory of").count(), 2, "{text}");
        assert!(text.contains("the memory of somewhere is unknown"));
    }

    /// Without the factor a CPU row would show the time of everything but the factorization.
    #[test]
    fn an_unknown_factor_leaves_the_cpu_out() {
        let w = Workload {
            nnz_l: 0.0,
            flops: 0.0,
            factor_unknown: true,
            ..wet_534k()
        };
        let advice = model(&w).advise(&catalog());
        let rows = advice["configurations"].as_array().unwrap();
        assert!(!rows.is_empty() && rows.iter().all(|c| c["solver"] == "gpu-amg-vram"));
        for pick in ["lowest_cost", "lowest_latency"] {
            assert_eq!(advice[pick], Value::Null);
        }
        let text = table(&w, &advice);
        assert!(text.contains("factor unknown") && text.contains("this build has no faer"));
        // Between GPUs alone there is a pick, and SWE-ELM does without the factor.
        let gpus = [machine("a10"), machine("a100")];
        let between = model(&w).advise(&gpus);
        assert!(between["lowest_cost"].is_object() && between["no_cpu_rows"].is_null());
        let swe = Workload { swe_elm: true, ..w };
        let swe = model(&swe).advise(&catalog());
        assert!(swe["lowest_latency"].is_object() && swe["no_cpu_rows"].is_null());
    }

    /// A command says which build runs it, and has the opt-in without which it is refused.
    #[test]
    fn commands_name_their_opt_in_and_the_build_they_need() {
        let w = wet_534k();
        let swe = Workload {
            swe_elm: true,
            ..w.clone()
        };
        for (w, key) in [(&w, "solver.gpu_dw_vram"), (&swe, "solver.gpu_swe")] {
            for storms in [1, 4] {
                let choice = model(w).choice(&machine("a10"), storms, 1);
                let opt_in = format!("--allow-unqualified-feature {key}");
                assert!(choice.command.contains(&opt_in), "{}", choice.command);
                assert_eq!(choice.build_features, ["gpu-amg"]);
                assert_eq!(choice.in_this_build, cfg!(feature = "gpu-amg"));
            }
        }
        let cpu = model(&w).choice(&machine("e5-32c"), 1, 8);
        assert_eq!(cpu.build_features, ["faer", "faer-parallel"]);
        assert_eq!(cpu.in_this_build, cfg!(feature = "faer-parallel"));
        let text = table(&w, &model(&w).advise(&catalog()));
        let all = cfg!(all(feature = "faer-parallel", feature = "gpu-amg"));
        assert_eq!(text.contains("note: * takes a build with"), !all);
    }

    #[test]
    fn a_mesh_too_large_for_the_machines_has_no_configuration() {
        let huge = Workload {
            cells: 5e7,
            faces: 1e8,
            nnz_l: 4e9,
            ..dry_1512k()
        };
        let advice = model(&huge).advise(&catalog());
        assert_eq!(advice["lowest_cost"], Value::Null);
        assert_eq!(advice["configurations"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn the_picks_are_the_least_of_the_table() {
        let w = wet_534k();
        let mut rented = catalog();
        rented.retain(|h| h.usd_per_hour.is_some());
        let advice = model(&w).advise(&rented);
        let all = advice["configurations"].as_array().unwrap();
        for (goal, key) in [
            ("lowest_cost", "usd_per_100_storms"),
            ("lowest_latency", "seconds"),
        ] {
            let values = all.iter().map(|c| c[key].as_f64().unwrap());
            assert_eq!(advice[goal][key], values.fold(f64::MAX, f64::min));
        }
        // Measured: the RTX 6000 batch at $0.142 per 100, the solo A10 storm at 12.3 s.
        assert_eq!(advice["lowest_cost"]["hardware"], "rtx6000");
        assert_eq!(advice["lowest_latency"]["config"], "B1");
        let text = table(&w, &advice);
        assert!(!text.contains("mostly dry") && advice["mostly_dry_settings"].is_null());
        assert_eq!(
            text.lines().filter(|l| l.contains("<- cheapest")).count(),
            1
        );
        let dry = dry_1512k();
        assert!(table(&dry, &model(&dry).advise(&catalog())).contains(DRY_SETTINGS));
        // A machine without a price is ranked by time only.
        let free = Hardware {
            usd_per_hour: None,
            name: hardware::LOCAL_CPU.into(),
            ..machine("e5-32c")
        };
        let only = model(&w).advise(&[free]);
        assert_eq!(only["lowest_cost"], Value::Null);
        assert_eq!(only["lowest_latency"]["hardware"], hardware::LOCAL_CPU);
    }
}
