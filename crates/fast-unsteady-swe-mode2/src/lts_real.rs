//! Local time stepping over a real HEC-RAS mesh between saved rows of a native result.
//!
//! The native result drives the edges and the rain, as in [`crate::real`]. What a run is graded
//! against is the *global explicit* run of the same scheme on the same mesh: that difference is
//! what local steps cost in accuracy. How far either is from the native SWE-ELM stages is recorded
//! beside it and is not a parity grade.
//!
//! A batch marches one storm per rain factor over the one mesh.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use crate::config::State;
use crate::drive::MeshLink;
use crate::hecras::{Loaded, NativeRows};
use crate::kernels::face_area;
use crate::lts::{Exact, LEVELS_MAX, LtsBackend, LtsConfig, LtsDriver, exact_volume};
use crate::lts_cpu::LtsCpu;
use crate::mesh::Mesh;
use crate::native_drive::NativeDrive;
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

/// A way to put storms on a backend, so the same run goes to the CPU and to a GPU.
pub trait LtsLaunch {
    type B: LtsBackend;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: LtsConfig,
        states: &[State],
    ) -> Result<LtsDriver<Self::B>, Mode2Error>;
}

/// One storm on host threads.
pub struct LtsOnCpu;

impl LtsLaunch for LtsOnCpu {
    type B = LtsCpu;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: LtsConfig,
        states: &[State],
    ) -> Result<LtsDriver<Self::B>, Mode2Error> {
        match states {
            [st] => LtsCpu::driver(token, mesh, cfg, st),
            _ => Err(Mode2Error::Input("the CPU engine runs one storm".into())),
        }
    }
}

/// What to march.
#[derive(Debug, Clone, PartialEq)]
pub struct LtsSpec {
    pub row0: usize,
    pub row1: usize,
    /// End the last window early, this many seconds after the first row (0: do not). For timing.
    pub stop_after_s: f64,
    /// One storm per entry: the rain excess of the native result times this.
    pub rain: Vec<f64>,
    /// Even rain on every cell of a storm on top of that, in lengths of the mesh per second (none
    /// for the storms past its end). Tells storms apart on a mesh whose plan has no rain.
    pub extra: Vec<f64>,
    /// Give up at the first rebuild after this many wall seconds (0: do not). A run cut short says so.
    pub budget_s: f64,
    /// Periods to keep in the record.
    pub log: usize,
    /// Time every kernel on the device.
    pub profile: bool,
    /// Tell the parts of the run apart (waits for the device after each: slower).
    pub timed: bool,
    /// A driven run keeps the stages of every so many rows, and of the last (0: of the last only).
    pub keep_every: usize,
    /// Breaches of a driven run that begin at a given time and not at their trigger stage: node and
    /// seconds of the simulation.
    pub breach_at: Vec<(usize, f64)>,
}

/// Stages and volumes of one storm at the end of a window.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub time_s: f64,
    pub eta: Vec<f64>,
    pub vol: Vec<f64>,
}

/// A finished run.
pub struct LtsOutcome {
    pub report: Value,
    /// `[storm][window]`
    pub rows: Vec<Vec<Snapshot>>,
    pub states: Vec<State>,
}

/// Quantiles of the stage differences between two snapshots, over the updated cells that hold
/// more than `depth` in either.
pub fn stage_difference(m: &Mesh, a: &Snapshot, b: &Snapshot, depth: f64) -> Value {
    let mut worst = (0.0f64, 0usize);
    let mut bias = 0.0;
    let mut d: Vec<f64> = Vec::new();
    for c in 0..m.nc {
        if m.imp_index[c] >= 0 {
            continue;
        }
        let deep = |s: &Snapshot| s.vol[c] > 0.0 && s.eta[c] - m.bed[c] > depth;
        if deep(a) || deep(b) {
            let x = a.eta[c] - b.eta[c];
            bias += x;
            if x.abs() > worst.0 {
                worst = (x.abs(), c);
            }
            d.push(x.abs());
        }
    }
    d.sort_by(f64::total_cmp);
    let q = |p: f64| {
        d.get((p * d.len().saturating_sub(1) as f64).round() as usize)
            .copied()
            .unwrap_or(0.0)
    };
    json!({
        "cells": d.len(), "median": q(0.5), "p95": q(0.95), "p99": q(0.99), "p999": q(0.999),
        "max": q(1.0), "bias": bias / d.len().max(1) as f64, "worst_cell": worst.1,
        "over_0p05": d.iter().filter(|x| **x > 0.05).count(),
    })
}

/// The state of `loaded` at a saved row.
pub fn state_at(loaded: &Loaded, rows: &NativeRows, row: usize) -> Result<State, Mode2Error> {
    let m = &loaded.mesh;
    let eta = rows.stage(row, loaded);
    let u: Vec<f64> = rows
        .velocity(row, loaded)
        .iter()
        .map(|v| if v.is_finite() { *v } else { 0.0 })
        .collect();
    let areas: Vec<f64> = (0..m.nf).map(|f| face_area(m, false, &eta, f)).collect();
    State::from_stage(m, &eta, &u, Some(&areas))
}

/// Marches `loaded` between two saved rows.
pub fn lts_real_run<L: LtsLaunch>(
    on: &L,
    loaded: &Loaded,
    rows: &NativeRows,
    spec: &LtsSpec,
    cfg: LtsConfig,
) -> Result<LtsOutcome, Mode2Error> {
    if !(spec.row0 < spec.row1 && spec.row1 < rows.times.len()) || spec.rain.is_empty() {
        return Err(Mode2Error::Input(format!(
            "rows {} to {} of {} saved rows, {} storms",
            spec.row0,
            spec.row1,
            rows.times.len(),
            spec.rain.len()
        )));
    }
    let mesh = Arc::new(loaded.mesh.clone());
    let m = &*mesh;
    let storms = spec.rain.len();
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    let st0 = state_at(loaded, rows, spec.row0)?;
    let v0 = exact_volume(m, &st0.vol);
    let mut driver = on.launch(&token, mesh.clone(), cfg.clone(), &vec![st0; storms])?;
    driver.timed = spec.timed;
    driver.be.profile(spec.profile)?;
    driver.log_max = spec.log;
    if spec.budget_s > 0.0 {
        driver.deadline = Some(Instant::now() + std::time::Duration::from_secs_f64(spec.budget_s));
    }
    let mut cut = false;
    let mut wall = 0.0;
    let mut out: Vec<Vec<Snapshot>> = vec![Vec::new(); storms];
    let mut before = rows.stage(spec.row0, loaded);
    let mut windows = Vec::new();
    let mut gone = 0.0;
    for row in spec.row0..spec.row1 {
        if spec.stop_after_s > 0.0 && gone >= spec.stop_after_s {
            break;
        }
        let span = rows.times[row + 1] - rows.times[row];
        if !(span > 0.0) {
            return Err(Mode2Error::Input(format!(
                "no time between rows {row} and {}",
                row + 1
            )));
        }
        let run = if spec.stop_after_s > 0.0 {
            span.min(spec.stop_after_s - gone)
        } else {
            span
        };
        let native = rows.stage(row + 1, loaded);
        let part = |r: f64| -> Vec<f64> {
            m.imposed
                .iter()
                .map(|&c| {
                    let (a, b) = (before[c as usize], native[c as usize]);
                    if r >= 1.0 { b } else { a + r * (b - a) }
                })
                .collect()
        };
        let (e0, e1) = (part(0.0), part(run / span));
        let excess = rows.excess_rate(row, row + 1, loaded)?;
        let sources: Vec<Vec<f64>> = spec
            .rain
            .iter()
            .enumerate()
            .map(|(k, by)| {
                let more = spec.extra.get(k).copied().unwrap_or(0.0);
                let each = excess.iter().zip(&m.surf);
                each.map(|(s, area)| s * by + more * area).collect()
            })
            .collect();
        let clock = Instant::now();
        for (k, src) in sources.iter().enumerate() {
            driver.set_window(k, (run * 1.0e6).round() as u64, &e0, &e1, src)?;
        }
        driver.march()?;
        let seconds = clock.elapsed().as_secs_f64();
        wall += seconds;
        let done = (0..storms).fold(run, |a, k| a.min(driver.reached(k)));
        if done < run - 1.0e-6 {
            gone += done;
            cut = true;
            break;
        }
        gone += run;
        let mut record = json!({
            "row": row + 1, "time_s": rows.times[row] + run, "wall_s": seconds, "complete": run >= span,
        });
        for (k, saved) in out.iter_mut().enumerate() {
            let st = driver.state(k)?;
            saved.push(Snapshot {
                time_s: rows.times[row] + run,
                eta: st.eta,
                vol: st.vol,
            });
        }
        let as_planned = spec.rain[0] == 1.0 && spec.extra.first().is_none_or(|e| *e == 0.0);
        if run >= span && as_planned && !rows.made {
            let theirs = Snapshot {
                time_s: rows.times[row + 1],
                vol: vec![1.0; m.nc],
                eta: native.clone(),
            };
            record["storm0_minus_native"] =
                stage_difference(m, out[0].last().expect("a row"), &theirs, 0.01);
        }
        windows.push(record);
        before = native;
    }
    let (report, states) = end_report(
        &mut driver,
        Ended {
            area: &loaded.report.area,
            m,
            spec,
            cfg: &cfg,
            v0,
            gone,
            wall,
            cut,
            made: rows.made,
            windows,
        },
    )?;
    Ok(LtsOutcome {
        report,
        rows: out,
        states,
    })
}

/// A run that has ended, for its record.
struct Ended<'a> {
    area: &'a str,
    m: &'a Mesh,
    spec: &'a LtsSpec,
    cfg: &'a LtsConfig,
    v0: f64,
    gone: f64,
    wall: f64,
    cut: bool,
    made: bool,
    windows: Vec<Value>,
}

fn end_report<B: LtsBackend>(
    driver: &mut LtsDriver<B>,
    e: Ended,
) -> Result<(Value, Vec<State>), Mode2Error> {
    let Ended {
        area,
        m,
        spec,
        cfg,
        v0,
        gone,
        wall,
        cut,
        made,
        windows,
    } = e;
    let storms = spec.rain.len();
    let updated = (m.nc - m.imposed.len()) as f64;
    let mut each = Vec::new();
    let mut states = Vec::new();
    let mut updates = 0u64;
    for k in 0..storms {
        let t = driver.totals(k);
        let tally = driver.be.tallies(k)?;
        let st = driver.state(k)?;
        let v1 = exact_volume(m, &st.vol);
        let drift = Exact::of([v1, -v0, -t.source_in, -tally.boundary_in]);
        updates += t.cell_updates;
        // Steps the global scheme would take over the periods that stand.
        let whole = t.substeps as f64 * m.nc as f64;
        each.push(json!({
            "rain": spec.rain[k], "even_rain_per_s": spec.extra.get(k).copied().unwrap_or(0.0),
            "periods": t.periods, "base_steps": t.substeps,
            "base_step_min_s": t.base_min_us * 1.0e-6, "base_step_max_s": t.base_max_us * 1.0e-6,
            "base_step_mean_s": gone / t.substeps.max(1) as f64,
            "rollbacks": t.rollbacks, "rollbacks_ratio": t.rollbacks_ratio,
            "rollbacks_jump": t.rollbacks_jump, "rollbacks_bad": t.rollbacks_bad,
            "let_through": t.let_through, "thin_overruns": t.thin_overruns,
            "cell_updates": t.cell_updates, "face_updates": t.face_updates,
            "work": t.cell_updates as f64 / whole.max(1.0),
            "face_work": t.face_updates as f64 / (t.substeps as f64 * m.nf as f64).max(1.0),
            "limited_cell_steps": tally.limited, "drd_cells": t.drd_cells, "drd_cut": tally.drd_cut,
            "volume0": v0, "volume1": v1, "source_in": t.source_in, "boundary_in": tally.boundary_in,
            "mass_drift": drift, "mass_closure": drift.abs() / v0.max(v1).max(1.0e-300),
            "min_volume": st.vol.iter().fold(f64::INFINITY, |a, v| a.min(*v)),
            "finite": st.vol.iter().chain(&st.eta).chain(&st.u).all(|v| v.is_finite()),
            "last_levels_cells": driver.census[k].cells[..=cfg.l_max.min(LEVELS_MAX - 1)],
            "last_levels_faces": driver.census[k].faces[..=cfg.l_max.min(LEVELS_MAX - 1)],
        }));
        states.push(st);
    }
    let detail = driver.be.detail()?;
    let s = driver.seconds;
    let steps0 = driver.totals(0).substeps;
    let report = json!({
        "engine": driver.provenance().engine, "detail": detail, "profiled": spec.profile,
        "provenance": driver.provenance().receipt(),
        "area": area, "cells": m.nc, "faces": m.nf, "imposed_cells": m.imposed.len(),
        "stepping": cfg.stepping.name(), "l_max": cfg.l_max, "halo": cfg.halo, "rings": cfg.rings, "front": cfg.front, "f_cfl": cfg.f_cfl, "film": cfg.film,
        "reuse": cfg.reuse, "guard_ratio": cfg.guard_ratio, "guard_jump": cfg.guard_jump, "skip_idle": cfg.skip_idle,
        "drd_cells_max": cfg.drd.map(|d| d.cells),
        "eddy": cfg.eddy.map(|e| [e.longitudinal, e.transverse, e.smagorinsky]),
        "cut_short": cut, "forced_by_plan_rain": made,
        "log": driver.log.iter().map(|p| json!([p.storm, p.t_us, p.us, p.cells, p.updates,
            p.look.least, p.look.ratio, p.look.bad, p.stood])).collect::<Vec<_>>(),
        "storms": storms, "simulated_s": gone, "wall_s": wall, "timed": spec.timed,
        "computed_cell_updates_per_s": updates as f64 / wall.max(1.0e-12),
        "effective_cell_updates_per_s":
            steps0 as f64 * updated * storms as f64 / wall.max(1.0e-12),
        "seconds": {"steps": s.steps, "look": s.look, "assign": s.assign, "save": s.save, "drd": s.drd},
        "each": each, "windows": windows,
    });
    Ok((report, states))
}

/// Depth at which a front has arrived in a cell, in lengths of the mesh.
const ARRIVED: f64 = 0.5;

/// Highest stage of each cell and the time its depth first passed [`ARRIVED`].
struct Crests {
    peak: Vec<f64>,
    arrival: Vec<f64>,
}

impl Crests {
    fn new(m: &Mesh, eta: &[f64], t: f64) -> Self {
        let mut me = Self {
            peak: vec![f64::NEG_INFINITY; m.nc],
            arrival: vec![f64::INFINITY; m.nc],
        };
        me.take(m, eta, t);
        me
    }

    fn take(&mut self, m: &Mesh, eta: &[f64], t: f64) {
        for (c, &z) in eta.iter().enumerate() {
            self.peak[c] = self.peak[c].max(z);
            if self.arrival[c] == f64::INFINITY && z - m.bed[c] > ARRIVED {
                self.arrival[c] = t;
            }
        }
    }

    /// The differences to the native run in both, over the cells that were ever that deep.
    fn against(&self, other: &Self, m: &Mesh, t0: f64) -> Value {
        let (mut peak, mut late, mut lag) = (Vec::new(), Vec::new(), 0.0);
        let (mut only_here, mut only_there) = (0usize, 0usize);
        for c in 0..m.nc {
            if self.peak[c].max(other.peak[c]) - m.bed[c] > ARRIVED {
                peak.push((self.peak[c] - other.peak[c]).abs());
            }
            match (self.arrival[c].is_finite(), other.arrival[c].is_finite()) {
                (true, true) if self.arrival[c] > t0 || other.arrival[c] > t0 => {
                    let by = self.arrival[c] - other.arrival[c];
                    lag += by;
                    late.push(by.abs());
                }
                (true, false) => only_here += 1,
                (false, true) => only_there += 1,
                _ => {}
            }
        }
        let quantiles = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            let q = |p: f64| {
                let at = (p * v.len().saturating_sub(1) as f64).round() as usize;
                v.get(at).copied().unwrap_or(0.0)
            };
            json!({"cells": v.len(), "median": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": q(1.0)})
        };
        let mean = lag / late.len().max(1) as f64;
        json!({
            "depth": ARRIVED, "peak_stage": quantiles(&mut peak), "arrival_s": quantiles(&mut late),
            "arrival_mean_lag_s": mean, "arrived_here_only": only_here, "arrived_native_only": only_there,
        })
    }
}

/// Marches a plan with its own boundary lines, storage areas, connections and breaches from one saved
/// row on. The native result gives the first state and the rain, and is what the run is graded
/// against; nothing else of it enters. `also` is a second native result over the same mesh and rows.
pub fn driven_run<L: LtsLaunch>(
    on: &L,
    loaded: &Loaded,
    rows: &NativeRows,
    native: &NativeDrive,
    also: Option<&NativeRows>,
    spec: &LtsSpec,
    cfg: LtsConfig,
) -> Result<LtsOutcome, Mode2Error> {
    let count = rows
        .times
        .len()
        .min(also.map_or(usize::MAX, |r| r.times.len()));
    if !(spec.row0 < spec.row1 && spec.row1 < count) || spec.rain.len() != 1 || rows.made {
        return Err(Mode2Error::Input(format!(
            "a driven run is one storm between saved rows: {} to {} of {count}",
            spec.row0, spec.row1
        )));
    }
    let d = &native.driven;
    if !(d.drive.links.is_empty() && d.drive.mesh_links.is_empty()) {
        cfg.check_driven()?;
    }
    let m = &*d.mesh;
    let area = &loaded.mesh;
    let t0 = rows.times[spec.row0];
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    let first = rows.stage(spec.row0, loaded);
    let speeds: Vec<f64> = rows
        .velocity(spec.row0, loaded)
        .iter()
        .map(|v| if v.is_finite() { *v } else { 0.0 })
        .collect();
    let held: Vec<f64> = d.drive.pools.iter().map(|p| p.stage).collect();
    let st0 = d.state(t0, &first, &speeds, &held)?;
    let v0 = exact_volume(m, &st0.vol);
    let mut driver = on.launch(&token, d.mesh.clone(), cfg.clone(), &[st0])?;
    driver.timed = spec.timed;
    driver.be.profile(spec.profile)?;
    driver.log_max = spec.log;
    if spec.budget_s > 0.0 {
        driver.deadline = Some(Instant::now() + std::time::Duration::from_secs_f64(spec.budget_s));
    }
    if let Some(mut c) = d.control(native.step_s) {
        for (node, at) in &spec.breach_at {
            c.begin_at(*node, *at)?;
        }
        driver.attach(c)?;
    }
    let mut crests = Crests::new(area, &first, t0);
    let mut theirs = Crests::new(area, &first, t0);
    let mut out: Vec<Snapshot> = Vec::new();
    // Whether the last snapshot is there only for being the last.
    let mut passing = false;
    let mut windows = Vec::new();
    let (mut wall, mut gone, mut cut) = (0.0, 0.0, false);
    for row in spec.row0..spec.row1 {
        if spec.stop_after_s > 0.0 && gone >= spec.stop_after_s {
            break;
        }
        let from = rows.times[row];
        let span = rows.times[row + 1] - from;
        let run = if spec.stop_after_s > 0.0 {
            span.min(spec.stop_after_s - gone)
        } else {
            span
        };
        let rain: Vec<f64> = rows
            .excess_rate(row, row + 1, loaded)?
            .iter()
            .map(|s| s * spec.rain[0])
            .collect();
        let mut stops = d.drive.knots(from, from + run);
        stops.push(from + run);
        let clock = Instant::now();
        let mut t = from;
        for stop in stops {
            let us = ((stop - t) * 1.0e6).round() as u64;
            if us == 0 {
                continue;
            }
            let f = d.window(t, stop, &rain);
            driver.set_window(0, us, &f.e0, &f.e1, &f.src)?;
            driver.be.set_drive(0, &f.ends)?;
            if let Some(c) = driver.control() {
                c.start_s = t;
            }
            driver.march()?;
            let done = driver.reached(0);
            gone += done.min(stop - t);
            if done < stop - t - 1.0e-6 {
                cut = true;
                break;
            }
            t = stop;
        }
        let seconds = clock.elapsed().as_secs_f64();
        wall += seconds;
        if cut {
            break;
        }
        let st = driver.state(0)?;
        let mine = Snapshot {
            time_s: from + run,
            eta: st.eta[..d.cells].to_vec(),
            vol: st.vol[..d.cells].to_vec(),
        };
        let growth = driver.control().map(|c| {
            c.growth()
                .into_iter()
                .map(|(node, g)| json!({"node": node, "started_s": g.started, "shape": g.shape}))
                .collect::<Vec<_>>()
        });
        let sum = |r: &std::ops::Range<usize>| -> f64 {
            st.qlag[m.first_special()..][r.clone()].iter().sum()
        };
        // Flow over every face of a connection inside the area, toward its tail-water side.
        let over = |l: &MeshLink| -> Vec<f64> {
            l.faces
                .iter()
                .zip(&l.head_cells)
                .map(|(f, head)| {
                    let q = st.qlag[*f as usize];
                    if m.ca[*f as usize] == *head { q } else { -q }
                })
                .collect()
        };
        let whole = run >= span;
        let given = |v: &[Vec<f64>], k: usize| whole.then(|| v[k].get(row + 1).copied()).flatten();
        let mut record = json!({
            "row": row + 1, "time_s": from + run, "wall_s": seconds, "complete": whole,
            "breaches": growth,
            "lines": d.drive.lines.iter().zip(&d.line_faces).enumerate().map(|(k, (l, f))| json!({
                "name": l.name, "inflow": sum(f), "native": given(&native.line_flow, k),
            })).collect::<Vec<_>>(),
            "links": d.drive.links.iter().zip(&d.link_faces).enumerate().map(|(k, (l, f))| json!({
                "name": l.name, "flow": sum(f), "native": given(&native.link_flow, k),
            })).collect::<Vec<_>>(),
            "mesh_links": d.drive.mesh_links.iter().enumerate().map(|(k, l)| json!({
                "name": l.name, "native": given(&native.mesh_link_flow, k),
                "flow": over(l).iter().sum::<f64>(), "face_flow": over(l),
            })).collect::<Vec<_>>(),
            "pools": d.drive.pools.iter().enumerate().map(|(k, p)| json!({
                "name": p.name, "stage": st.eta[d.pool_cell(k)],
                "native": given(&native.pool_stage, k),
            })).collect::<Vec<_>>(),
        });
        crests.take(area, &mine.eta, from + run);
        if whole {
            let snap = |r: &NativeRows| Snapshot {
                time_s: r.times[row + 1],
                vol: vec![1.0; area.nc],
                eta: r.stage(row + 1, loaded),
            };
            let there = snap(rows);
            theirs.take(area, &there.eta, there.time_s);
            record["storm0_minus_native"] = stage_difference(area, &mine, &there, 0.01);
            if let Some(also) = also {
                record["storm0_minus_also"] = stage_difference(area, &mine, &snap(also), 0.01);
                record["native_minus_also"] = stage_difference(area, &there, &snap(also), 0.01);
            }
        }
        windows.push(record);
        if passing {
            out.pop();
        }
        out.push(mine);
        passing = spec.keep_every == 0 || !(row + 1 - spec.row0).is_multiple_of(spec.keep_every);
    }
    let (mut report, states) = end_report(
        &mut driver,
        Ended {
            area: &loaded.report.area,
            m,
            spec,
            cfg: &cfg,
            v0,
            gone,
            wall,
            cut,
            made: false,
            windows,
        },
    )?;
    report["driven"] = json!(true);
    report["breach_at"] = json!(spec.breach_at);
    report["area_cells"] = json!(d.cells);
    report["crests"] = crests.against(&theirs, area, t0);
    Ok(LtsOutcome {
        report,
        rows: vec![out],
        states,
    })
}
