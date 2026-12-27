//! Analytic verification of the local time steps: Stoker's dam break over base cells of which some
//! are split, so that the bore runs from coarse levels into fine ones and out again.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::analytic::{GridSpec, grid, stoker};
use crate::config::State;
use crate::lts::{LtsBackend, LtsConfig, exact_volume};
use crate::lts_real::LtsLaunch;
use crate::quarantine::{Mode2Error, PhysicsMode, UnqualifiedMode2Token};

/// The dam break to run.
#[derive(Debug, Clone, PartialEq)]
pub struct StokerSpec {
    /// Base cells along the flow, and rows of them across it.
    pub n: usize,
    pub rows: usize,
    /// Base cells split along the flow, into this many parts. In two dimensions only every other
    /// row would see the split if it could: the grid is a product grid, so all rows do.
    pub refine: Vec<usize>,
    pub parts: usize,
}

impl StokerSpec {
    /// Two cells in the path of the bore split in eight.
    pub fn split(n: usize) -> Self {
        Self {
            n,
            rows: 1,
            refine: vec![n / 2 + n / 10, n / 2 + n / 5],
            parts: 8,
        }
    }

    pub fn uniform(n: usize) -> Self {
        Self {
            refine: Vec::new(),
            ..Self::split(n)
        }
    }
}

/// Marches the dam break for 10 s in windows of a quarter second and grades the bore.
pub fn stoker_lts<L: LtsLaunch>(
    on: &L,
    spec: &StokerSpec,
    tune: impl Fn(&mut LtsConfig),
) -> Result<(Value, State), Mode2Error> {
    let (n, g) = (spec.n, stoker::GRAVITY);
    let dx = 2.0 * stoker::HALF_LENGTH / n as f64;
    let mut xs = vec![-stoker::HALF_LENGTH];
    let mut owner = Vec::new();
    for i in 0..n {
        let pieces = if spec.refine.contains(&i) {
            spec.parts
        } else {
            1
        };
        for p in 1..=pieces {
            xs.push(-stoker::HALF_LENGTH + (i as f64 + p as f64 / pieces as f64) * dx);
            owner.push(i);
        }
    }
    let columns = owner.len();
    let cells = columns * spec.rows;
    let mesh = Arc::new(grid(&GridSpec {
        xs,
        ys: (0..=spec.rows).map(|j| 40.0 * j as f64).collect(),
        node_z: None,
        cell_z: Some(vec![0.0; cells]),
        manning: 0.0,
        gravity: g,
        table_rows: 2,
    })?);
    let centres = stoker::centres(n);
    let eta: Vec<f64> = (0..cells)
        .map(|c| {
            if centres[owner[c % columns]] < 0.0 {
                stoker::LEFT
            } else {
                stoker::RIGHT
            }
        })
        .collect();
    let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None)?;
    let mut cfg = LtsConfig::new(g);
    // The bore is a jump of three feet and more, and it is meant to be there.
    cfg.guard_jump = 0.0;
    tune(&mut cfg);
    let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
    let mut d = on.launch(&token, mesh.clone(), cfg.clone(), std::slice::from_ref(&st))?;
    let depths = |vol: &[f64]| {
        let mut v = vec![0.0; n];
        for (c, x) in vol.iter().enumerate() {
            v[owner[c % columns]] += x;
        }
        v.iter()
            .map(|v| v / (40.0 * spec.rows as f64 * dx))
            .collect::<Vec<f64>>()
    };
    let still = vec![0.0; cells];
    let mut rows = vec![depths(&st.vol)];
    let mut now = st.clone();
    let mut least = f64::INFINITY;
    for _ in 0..40 {
        d.set_window(0, 250_000, &[], &[], &still)?;
        d.march()?;
        now = d.state(0)?;
        least = now.vol.iter().fold(least, |m, v| m.min(*v));
        rows.push(depths(&now.vol));
    }
    let v0 = exact_volume(&mesh, &st.vol);
    let drift = (exact_volume(&mesh, &now.vol) - v0).abs() / v0;
    let grade = stoker::grade(&rows, g);
    let t = d.totals(0);
    // The steps a base cell would take on its own.
    let per_cell = t.cell_updates as f64 / cells as f64;
    let ok = grade.as_ref().ok();
    let report = json!({
        "problem": "stoker", "engine": d.provenance().engine, "n": n, "rows": spec.rows, "cells": cells,
        "stepping": cfg.stepping.name(), "l_max": cfg.l_max, "halo": cfg.halo, "rings": cfg.rings, "front": cfg.front, "f_cfl": cfg.f_cfl,
        "guard_ratio": cfg.guard_ratio,
        "base_steps": t.substeps, "updates_per_cell": per_cell,
        "updates_per_cell_step": per_cell / t.substeps.max(1) as f64,
        "rollbacks": t.rollbacks, "limited_cell_steps": d.be.tallies(0)?.limited,
        "mass_drift": drift, "min_volume": least,
        "graded": ok.is_some(), "grader_error": grade.as_ref().err(),
        "bore_error_pct": ok.map(|g| g.signed_pct),
        "front_width_cells": ok.map(|g| g.width_cells),
        "mean_abs_depth_error_ft": ok.map(|g| g.mean_abs_depth_error_ft),
    });
    Ok((report, now))
}
