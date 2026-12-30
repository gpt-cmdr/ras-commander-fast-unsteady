//! A Mode 2 march over a real HEC-RAS mesh between saved rows of a native result, for the
//! verification record: how far the stages end from the native ones, whether volume closes, and
//! how many cells the micro-islands took.
//!
//! The native result drives the run only at its edges: the cells on the external boundary lines
//! take the native stage (linear in time between two saved rows), and the rain excess of each
//! cell enters as a volume source. Everything else is the engine's.
//!
//! The comparison with the native stages is a measure of the scheme, not a parity grade: Mode 2
//! is never parity qualified.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use crate::backend::Backend;
use crate::config::{Config, State};
use crate::hecras::{Loaded, NativeRows};
use crate::kernels::{cell_forward, face_area};
use crate::problems::{Launch, Outcome};
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

/// What to march.
#[derive(Debug, Clone, PartialEq)]
pub struct RealSpec {
    pub mode: PhysicsMode,
    /// The saved row the run starts from and the one it ends at (every row between is compared).
    pub row0: usize,
    pub row1: usize,
    /// The time step; with `courant > 0` the largest one.
    pub dt: f64,
    /// Step at this share of the explicit wave limit (0: always `dt`).
    pub courant: f64,
    /// A cell deeper than this is wet in the comparison.
    pub wet_depth: f64,
    /// Stop after this many steps (0: run to the last row). A stopped run is marked truncated and
    /// its comparison is not at a saved row: it serves timing and bit comparisons only.
    pub max_steps: u64,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let at = (q * (sorted.len() - 1) as f64).round() as usize;
    sorted[at.min(sorted.len() - 1)]
}

fn spread(mut values: Vec<f64>) -> Value {
    values.sort_by(f64::total_cmp);
    let mean = if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    };
    json!({
        "cells": values.len(),
        "median": quantile(&values, 0.5),
        "mean": mean,
        "p90": quantile(&values, 0.90),
        "p99": quantile(&values, 0.99),
        "p999": quantile(&values, 0.999),
        "max": values.last().copied().unwrap_or(0.0),
    })
}

/// Stage differences from the native row over the cells the engine updates that are wet in the
/// run or in the native result.
fn compare(loaded: &Loaded, st: &State, native: &[f64], before: &[f64], wet_depth: f64) -> Value {
    let m = &loaded.mesh;
    let (mut diff, mut change) = (Vec::new(), Vec::new());
    let (mut wet_run, mut wet_native, mut wet_both, mut bias) = (0u64, 0u64, 0u64, 0.0);
    let (mut vol_run, mut vol_native) = (0.0, 0.0);
    let mut worst = (0.0f64, 0usize);
    for c in 0..m.nc {
        if m.imp_index[c] >= 0 {
            continue;
        }
        let (z, v) = m.cell_table(c);
        vol_run += st.vol[c];
        vol_native += cell_forward(z, v, m.surf[c], native[c]).0;
        let run = st.vol[c] > 0.0 && st.eta[c] - m.bed[c] > wet_depth;
        let nat = native[c] - m.bed[c] > wet_depth;
        wet_run += u64::from(run);
        wet_native += u64::from(nat);
        wet_both += u64::from(run && nat);
        if run || nat {
            let d = st.eta[c] - native[c];
            bias += d;
            if d.abs() > worst.0 {
                worst = (d.abs(), c);
            }
            diff.push(d.abs());
            change.push((native[c] - before[c]).abs());
        }
    }
    let n = diff.len().max(1) as f64;
    json!({
        "abs_stage_difference": spread(diff),
        "mean_signed_difference": bias / n,
        "native_change_over_the_window": spread(change),
        "wet_cells_run": wet_run, "wet_cells_native": wet_native, "wet_cells_both": wet_both,
        "volume_run": vol_run, "volume_native": vol_native,
        "volume_relative_difference": (vol_run - vol_native) / vol_native.max(1.0e-300),
        "worst_cell": worst.1, "worst_cell_depth_native": native[worst.1] - m.bed[worst.1],
    })
}

/// Marches `loaded` from `spec.row0` to `spec.row1` and reports.
pub fn real_run<L: Launch>(
    on: &L,
    loaded: &Loaded,
    rows: &NativeRows,
    spec: &RealSpec,
    tune: impl Fn(&mut Config),
) -> Result<Outcome, Mode2Error> {
    if !(spec.row0 < spec.row1 && spec.row1 < rows.times.len()) || !(spec.dt > 0.0) {
        return Err(Mode2Error::Input(format!(
            "rows {} to {} of {} saved rows, step {}",
            spec.row0,
            spec.row1,
            rows.times.len(),
            spec.dt
        )));
    }
    let mesh = Arc::new(loaded.mesh.clone());
    let m = &*mesh;
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(spec.mode);
    let mut cfg = Config::new(&token, m.gravity);
    tune(&mut cfg);
    let eta0 = rows.stage(spec.row0, loaded);
    let u0: Vec<f64> = rows
        .velocity(spec.row0, loaded)
        .iter()
        .map(|v| if v.is_finite() { *v } else { 0.0 })
        .collect();
    let areas: Vec<f64> = (0..m.nf)
        .map(|f| face_area(m, cfg.thrust, &eta0, f))
        .collect();
    let st0 = State::from_stage(m, &eta0, &u0, Some(&areas))?;
    drop(areas);
    let v0 = st0.volume(m);
    let threads = cfg.threads;
    let mut engine = on.launch(&token, mesh.clone(), cfg, st0)?;
    let updated = (m.nc - m.imposed.len()) as f64;
    let (mut wall, mut courant_peak, mut dt_min, mut dt_max) =
        (0.0f64, 0.0f64, f64::INFINITY, 0.0f64);
    let mut windows = Vec::new();
    let mut before = eta0;
    let mut island_series = Vec::new();
    let mut total_steps = 0u64;
    for row in spec.row0..spec.row1 {
        if spec.max_steps > 0 && total_steps >= spec.max_steps {
            // the step limit ended the run in an earlier window
            break;
        }
        let span = rows.times[row + 1] - rows.times[row];
        if !(span > 0.0) {
            return Err(Mode2Error::Input(format!(
                "saved rows {row} and {} are not apart in time",
                row + 1
            )));
        }
        engine.set_source(&rows.excess_rate(row, row + 1, loaded)?)?;
        let native = rows.stage(row + 1, loaded);
        let e0: Vec<f64> = m.imposed.iter().map(|&c| before[c as usize]).collect();
        let e1: Vec<f64> = m.imposed.iter().map(|&c| native[c as usize]).collect();
        let mut stage = vec![0.0; e0.len()];
        let fixed = (span / spec.dt).round().max(1.0);
        let (mut t, mut steps, started) = (0.0f64, 0u64, Instant::now());
        while t < span * (1.0 - 1.0e-12) && !(spec.max_steps > 0 && total_steps >= spec.max_steps) {
            let mut dt = if spec.courant > 0.0 {
                spec.dt.min(span - t)
            } else {
                span / fixed
            };
            let rate = engine.wave_rate();
            if spec.courant > 0.0 && rate > 0.0 && spec.courant / rate < dt {
                dt = spec.courant / rate;
            }
            let share = ((t + dt) / span).min(1.0);
            for (s, (a, b)) in stage.iter_mut().zip(e0.iter().zip(&e1)) {
                *s = a + share * (b - a);
            }
            engine.set_imposed(&stage)?;
            let rep = engine.step(dt)?;
            courant_peak = courant_peak.max(rep.finish.rate_max * dt);
            dt_min = dt_min.min(dt);
            dt_max = dt_max.max(dt);
            if rep.island.cells > 0 || rep.flagged > 0 {
                island_series.push((
                    rep.flagged,
                    rep.island.cells,
                    rep.island.largest,
                    rep.island.core_max,
                ));
            }
            t += dt;
            steps += 1;
            total_steps += 1;
        }
        engine.backend().sync()?;
        let seconds = started.elapsed().as_secs_f64();
        wall += seconds;
        let st = engine.state()?;
        let mut record = compare(loaded, &st, &native, &before, spec.wet_depth);
        record["row"] = json!(row + 1);
        record["time_s"] = json!(rows.times[row + 1]);
        // A run its step limit ended inside the window is compared with a native row it has
        // not reached: `complete` says whether the comparison means anything.
        record["reached_s"] = json!(rows.times[row] + t);
        record["complete"] = json!(t >= span * (1.0 - 1.0e-12));
        record["steps"] = json!(steps);
        record["wall_s"] = json!(seconds);
        windows.push(record);
        before = native;
    }
    let st = engine.state()?;
    let memory = engine.backend().device_memory()?;
    let t = engine.totals;
    let v1 = st.volume(m);
    let added = t.source_in + t.boundary_in;
    let finite = st
        .vol
        .iter()
        .chain(&st.u)
        .chain(&st.eta)
        .all(|v| v.is_finite());
    let min_volume = st.vol.iter().fold(f64::INFINITY, |a, v| a.min(*v));
    let speed = st.u.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let stepped = island_series.len();
    let mean_cells = island_series.iter().map(|s| s.1 as f64).sum::<f64>() / stepped.max(1) as f64;
    let report = json!({
        "problem": "real mesh",
        "truncated": spec.max_steps > 0 && total_steps >= spec.max_steps,
        "area": loaded.report.area,
        "physics": spec.mode.cli_name(),
        "engine": engine.provenance().engine,
        "provenance": engine.provenance().receipt(),
        "threads": threads,
        "cells": m.nc, "faces": m.nf, "imposed_cells": m.imposed.len(), "boundary_faces": m.bfaces.len(),
        "row0": spec.row0, "row1": spec.row1,
        "time0_s": rows.times[spec.row0], "time1_s": rows.times[spec.row1],
        "steps": t.steps, "dt_min_s": dt_min, "dt_max_s": dt_max,
        "courant_peak": courant_peak,
        "wall_s": wall,
        "cell_updates_per_s": t.steps as f64 * updated / wall.max(1.0e-12),
        "finite": finite,
        "min_volume": min_volume,
        "max_speed": speed,
        "volume0": v0, "volume1": v1,
        "source_in": t.source_in, "boundary_in": t.boundary_in,
        "mass_closure": (v1 - v0 - added).abs() / v0.max(v1).max(1.0e-300),
        "windows": windows,
    });
    let islands = json!({
        "limited_cell_steps": t.limited_cell_steps,
        "flagged_max": t.flagged_max,
        "steps_with_flagged_cells": stepped,
        "island_steps": t.island_steps,
        "islands": t.island.islands,
        "implicit_cells_max": t.implicit_cells_max,
        "implicit_cells_mean_over_flagged_steps": mean_cells,
        "implicit_faces_max": t.implicit_faces_max,
        "damped_faces_max": t.damped_faces_max,
        "island_largest": t.island.largest,
        "kron_core_max": t.island.core_max,
        "cored_islands": t.island.cored,
        "newton_steps": t.island.newton,
        "island_residual": t.island.residual,
        "seconds_begin": t.seconds[0], "seconds_islands": t.seconds[1], "seconds_finish": t.seconds[2],
        "mesh_bytes": m.bytes(),
        "engine_device_bytes": memory[0], "device_free_bytes": memory[1], "device_total_bytes": memory[2],
    });
    let mut report = report;
    for (key, value) in islands.as_object().into_iter().flatten() {
        report[key.as_str()] = value.clone();
    }
    Ok(Outcome { report, state: st })
}
