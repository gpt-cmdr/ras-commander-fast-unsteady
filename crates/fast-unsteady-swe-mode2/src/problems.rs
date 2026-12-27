//! The analytic verification problems as runs: each builds its mesh, marches an engine and
//! returns the measures the gate grades. The tests and the gate example share them.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::analytic::{GridSpec, grid, sheet, stoker};
use crate::backend::Backend;
use crate::config::{Config, State};
use crate::engine::Engine;
use crate::mesh::Mesh;
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

fn token(mode: PhysicsMode) -> UnqualifiedMode2Token {
    UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(mode)
}

/// A way to put an initial state on a backend, so the same problem runs on the CPU and on a GPU.
pub trait Launch {
    type B: Backend;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        st: State,
    ) -> Result<Engine<Self::B>, Mode2Error>;
}

/// Runs on the host engine.
pub struct OnCpu;

impl Launch for OnCpu {
    type B = crate::backend::CpuBackend;
    fn launch(
        &self,
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        st: State,
    ) -> Result<Engine<Self::B>, Mode2Error> {
        Engine::cpu(token, mesh, cfg, st)
    }
}

/// A finished run: its measures and its final state (for bit comparisons).
pub struct Outcome {
    pub report: Value,
    pub state: State,
}

/// Relative change of the total volume of a closed run.
fn closure(v0: f64, v1: f64, added: f64) -> f64 {
    (v1 - v0 - added).abs() / v0.max(v1).max(1.0e-300)
}

/// Stoker's wet dam break on `n` cells with `sub` steps per quarter second, optionally with some
/// base cells split into `parts` (stiff cells the bore has to cross).
pub fn stoker_run<L: Launch>(
    on: &L,
    mode: PhysicsMode,
    n: usize,
    sub: usize,
    refine: &[usize],
    parts: usize,
    tune: impl Fn(&mut Config),
) -> Result<Outcome, Mode2Error> {
    let g = stoker::GRAVITY;
    let dx = 2.0 * stoker::HALF_LENGTH / n as f64;
    let mut xs = vec![-stoker::HALF_LENGTH];
    // owner[i]: the base cell of mesh cell i
    let mut owner = Vec::new();
    for i in 0..n {
        let pieces = if refine.contains(&i) { parts } else { 1 };
        for p in 1..=pieces {
            xs.push(-stoker::HALF_LENGTH + (i as f64 + p as f64 / pieces as f64) * dx);
            owner.push(i);
        }
    }
    let cells = owner.len();
    let spec = GridSpec {
        xs,
        ys: vec![0.0, 40.0],
        node_z: None,
        cell_z: Some(vec![0.0; cells]),
        manning: 0.0,
        gravity: g,
        table_rows: 2,
    };
    let mesh = Arc::new(grid(&spec)?);
    let centres = stoker::centres(n);
    let eta0: Vec<f64> = owner
        .iter()
        .map(|&i| {
            if centres[i] < 0.0 {
                stoker::LEFT
            } else {
                stoker::RIGHT
            }
        })
        .collect();
    let tk = token(mode);
    let mut cfg = Config::new(&tk, g);
    tune(&mut cfg);
    let st = State::from_stage(&mesh, &eta0, &vec![0.0; mesh.nf], None)?;
    let v0 = st.volume(&mesh);
    let mut engine = on.launch(&tk, mesh.clone(), cfg, st)?;
    let dt = 0.25 / sub as f64;
    let depth_rows = |st: &State| -> Vec<f64> {
        // mean depth of each base cell
        let mut vol = vec![0.0; n];
        for (c, &i) in owner.iter().enumerate() {
            vol[i] += st.vol[c];
        }
        vol.iter().map(|v| v / (40.0 * dx)).collect()
    };
    let mut rows = vec![depth_rows(&engine.state()?)];
    let mut rate_max = 0.0f64;
    let mut min_volume = f64::INFINITY;
    for _ in 0..40 {
        for _ in 0..sub {
            let rep = engine.step(dt)?;
            rate_max = rate_max.max(rep.finish.rate_max);
        }
        let st = engine.state()?;
        min_volume = st.vol.iter().fold(min_volume, |m, v| m.min(*v));
        rows.push(depth_rows(&st));
    }
    let st = engine.state()?;
    let mass = closure(v0, st.volume(&mesh), 0.0);
    let finite = st.vol.iter().chain(&st.u).all(|v| v.is_finite());
    let grade = stoker::grade(&rows, g);
    let t = engine.totals;
    let report = json!({
        "problem": "stoker",
        "physics": mode.cli_name(),
        "engine": engine.provenance().engine,
        "n": n, "cells": cells, "dt_s": dt, "steps": t.steps,
        "courant_nominal": 25.0 * dt / dx,
        "courant_peak": rate_max * dt,
        "finite": finite,
        "mass_closure": mass,
        "min_volume": min_volume,
        "graded": grade.is_ok(),
        "grader_error": grade.as_ref().err(),
        "bore_speed_ft_s": grade.as_ref().ok().map(|g| g.speed_ft_s),
        "bore_truth_ft_s": stoker::root(g).3,
        "bore_error_pct": grade.as_ref().ok().map(|g| g.signed_pct),
        "front_width_cells": grade.as_ref().ok().map(|g| g.width_cells),
        "mean_abs_depth_error_ft": grade.as_ref().ok().map(|g| g.mean_abs_depth_error_ft),
        "islands": t.island.islands, "island_steps": t.island_steps,
        "implicit_cells_max": t.implicit_cells_max, "implicit_faces_max": t.implicit_faces_max,
        "damped_faces_max": t.damped_faces_max, "island_largest": t.island.largest,
        "kron_core_max": t.island.core_max, "cored_islands": t.island.cored,
        "newton_steps": t.island.newton, "island_residual": t.island.residual,
        "limited_cell_steps": t.limited_cell_steps,
    });
    Ok(Outcome { report, state: st })
}

/// Thin sheet flow down the 2 % frictionless slope: where the tip stands at 20 s and at 60 s.
pub fn sheet_run<L: Launch>(
    on: &L,
    mode: PhysicsMode,
    dx: f64,
    tune: impl Fn(&mut Config),
) -> Result<Outcome, Mode2Error> {
    let g = sheet::GRAVITY;
    let n = (sheet::LENGTH / dx).round() as usize;
    let xs: Vec<f64> = (0..=n).map(|i| i as f64 * dx).collect();
    let spec = GridSpec {
        node_z: Some(xs.iter().map(|&x| sheet::bed(x)).collect()),
        xs: xs.clone(),
        ys: vec![0.0, 1.0],
        cell_z: None,
        manning: 0.0,
        gravity: g,
        table_rows: 64,
    };
    let mesh = Arc::new(grid(&spec)?);
    let pool = sheet::bed(sheet::GATE) + sheet::DEPTH;
    let eta0: Vec<f64> = (0..n)
        .map(|i| {
            if xs[i] + 0.5 * dx < sheet::GATE {
                pool
            } else {
                mesh.bed[i]
            }
        })
        .collect();
    let tk = token(mode);
    let mut cfg = Config::new(&tk, g);
    tune(&mut cfg);
    let tilt = cfg.tilt;
    let st = State::from_stage(&mesh, &eta0, &vec![0.0; mesh.nf], None)?;
    let v0 = st.volume(&mesh);
    let mut engine = on.launch(&tk, mesh.clone(), cfg, st)?;
    let mut tips = Vec::new();
    let mut ok = true;
    let mut min_volume = f64::INFINITY;
    let mut st = engine.state()?;
    for t_out in [20.0, 60.0] {
        let cap = (60.0 * n as f64) as u64;
        let mut steps = 0;
        while engine.time() < t_out - 1.0e-9 && ok {
            let rate = engine.wave_rate();
            let mut dt = (5.0 * dx).min(t_out - engine.time());
            if rate > 0.0 && 0.3 / rate < dt {
                dt = 0.3 / rate;
            }
            engine.step(dt)?;
            steps += 1;
            ok = steps < cap;
        }
        st = engine.state()?;
        ok = ok && st.vol.iter().chain(&st.u).all(|v| v.is_finite());
        min_volume = st.vol.iter().fold(min_volume, |m, v| m.min(*v));
        let tip = (0..n)
            .filter(|&i| st.vol[i] / dx > 1.0e-3)
            .map(|i| xs[i + 1])
            .fold(0.0f64, f64::max);
        tips.push(json!({ "t_s": t_out, "tip_m": tip, "bound_m": sheet::bound(t_out), "inside": tip <= sheet::bound(t_out) }));
    }
    let report = json!({
        "problem": "sheet",
        "physics": mode.cli_name(),
        "engine": engine.provenance().engine,
        "dx_m": dx, "cells": n, "tilt": tilt, "steps": engine.totals.steps,
        "finite": ok,
        "mass_closure": closure(v0, st.volume(&mesh), 0.0),
        "min_volume": min_volume,
        "tips": tips,
        "inside_bound": tips.iter().all(|t| t["inside"] == true),
        "limited_cell_steps": engine.totals.limited_cell_steps,
    });
    Ok(Outcome { report, state: st })
}

/// Three ponds at rest behind dry sills on a piecewise-planar bed, marched for `steps` steps.
/// `scale` and `shift` move every elevation, `dx` is the cell length: awkward values test that
/// rest does not depend on round numbers.
pub fn ponds_run<L: Launch>(
    on: &L,
    mode: PhysicsMode,
    steps: usize,
    dx: f64,
    scale: f64,
    shift: f64,
) -> Result<Outcome, Mode2Error> {
    let g = 9.81;
    let z = |v: f64| v * scale + shift;
    let nodes: Vec<f64> = [10.0, 8.0, 6.0, 9.0, 5.0, 7.0, 1.0, 2.5]
        .iter()
        .map(|&v| z(v))
        .collect();
    let stages: Vec<f64> = [9.0, 9.0, 9.0, 5.5, 5.5, 2.0, 2.0]
        .iter()
        .map(|&v| z(v))
        .collect();
    let spec = GridSpec {
        xs: (0..=7).map(|i| i as f64 * dx).collect(),
        ys: vec![0.0, 1.0],
        node_z: Some(nodes),
        cell_z: None,
        manning: 0.0,
        gravity: g,
        table_rows: 24,
    };
    let mesh = Arc::new(grid(&spec)?);
    let tk = token(mode);
    let cfg = Config::new(&tk, g);
    let st0 = State::from_stage(&mesh, &stages, &vec![0.0; mesh.nf], None)?;
    let mut engine = on.launch(&tk, mesh.clone(), cfg, st0.clone())?;
    let dt = 0.3 / engine.wave_rate();
    let (mut worst_u, mut worst_q, mut worst_eta, mut worst_vol) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for _ in 0..steps {
        engine.step(dt)?;
        let st = engine.state()?;
        worst_u = st.u.iter().fold(worst_u, |m, v| m.max(v.abs()));
        worst_q = st.qlag.iter().fold(worst_q, |m, v| m.max(v.abs()));
        worst_eta = st
            .eta
            .iter()
            .zip(&st0.eta)
            .fold(worst_eta, |m, (a, b)| m.max((a - b).abs()));
        worst_vol = st
            .vol
            .iter()
            .zip(&st0.vol)
            .fold(worst_vol, |m, (a, b)| m.max((a - b).abs()));
    }
    let st = engine.state()?;
    let same = st
        .eta
        .iter()
        .zip(&st0.eta)
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && st
            .vol
            .iter()
            .zip(&st0.vol)
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && st.u.iter().all(|v| *v == 0.0);
    let report = json!({
        "problem": "ponds",
        "physics": mode.cli_name(),
        "engine": engine.provenance().engine,
        "steps": steps, "dt_s": dt, "dx": dx, "scale": scale, "shift": shift,
        "wet_cells": st.vol.iter().filter(|v| **v > 0.0).count(),
        "max_abs_velocity": worst_u,
        "max_abs_flux": worst_q,
        "max_stage_drift": worst_eta,
        "max_volume_drift": worst_vol,
        "bitwise_at_rest": same,
    });
    Ok(Outcome { report, state: st })
}

/// A dam break spreading in two dimensions over a flat square of `n` by `n` cells with friction:
/// it is symmetric about both axes and about the diagonal, and the engine must keep it so.
pub fn square_run<L: Launch>(
    on: &L,
    mode: PhysicsMode,
    n: usize,
    steps: usize,
    tune: impl Fn(&mut Config),
) -> Result<Outcome, Mode2Error> {
    let g = 9.81;
    let dx = 2.0;
    let nodes: Vec<f64> = (0..=n).map(|i| i as f64 * dx).collect();
    let spec = GridSpec {
        xs: nodes.clone(),
        ys: nodes,
        node_z: None,
        cell_z: Some(vec![0.0; n * n]),
        manning: 0.03,
        gravity: g,
        table_rows: 2,
    };
    let mesh = Arc::new(grid(&spec)?);
    let mid = 0.5 * n as f64 * dx;
    let eta0: Vec<f64> = (0..n * n)
        .map(|c| {
            let (x, y) = (mesh.cx[c] - mid, mesh.cy[c] - mid);
            if x * x + y * y < (0.2 * n as f64 * dx).powi(2) {
                2.0
            } else {
                0.5
            }
        })
        .collect();
    let tk = token(mode);
    let mut cfg = Config::new(&tk, g);
    tune(&mut cfg);
    let st = State::from_stage(&mesh, &eta0, &vec![0.0; mesh.nf], None)?;
    let v0 = st.volume(&mesh);
    let mut engine = on.launch(&tk, mesh.clone(), cfg, st)?;
    let dt = 0.25 / engine.wave_rate();
    for _ in 0..steps {
        engine.step(dt)?;
    }
    let st = engine.state()?;
    let at = |i: usize, j: usize| st.vol[j * n + i];
    let mut asym = 0.0f64;
    for j in 0..n {
        for i in 0..n {
            let v = at(i, j);
            for w in [at(n - 1 - i, j), at(i, n - 1 - j), at(j, i)] {
                asym = asym.max((v - w).abs() / v.max(1.0e-300));
            }
        }
    }
    let speed = st.u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let report = json!({
        "problem": "square",
        "physics": mode.cli_name(),
        "engine": engine.provenance().engine,
        "n": n, "steps": steps, "dt_s": dt,
        "mass_closure": closure(v0, st.volume(&mesh), 0.0),
        "max_relative_asymmetry": asym,
        "max_speed": speed,
        "min_volume": st.vol.iter().fold(f64::INFINITY, |m, v| m.min(*v)),
        "finite": st.vol.iter().chain(&st.u).all(|v| v.is_finite()),
        "islands": engine.totals.island.islands,
        "kron_core_max": engine.totals.island.core_max,
    });
    Ok(Outcome { report, state: st })
}
