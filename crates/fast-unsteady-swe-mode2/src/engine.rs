//! A Mode 2 step.
//!
//! ```text
//!   begin   K1 velocity reconstruction      (each cell)
//!           K2 momentum the inflows carry   (each cell)
//!           K3 explicit face update         (each face)
//!           K4 weighted-edge selection      (each cell, swe-sx)
//!   host    micro-islands, only if K4 flagged a cell: gather, solve, write the island faces back
//!   finish  K5 K6 K7 proved volume limiter and update, stage   (each cell)
//!           K8 limited face velocity and flux                  (each face)
//! ```
//!
//! The kernels run on a [`Backend`]; everything in this file is host code shared by the CPU and
//! the CUDA engine.

use std::sync::Arc;
use std::time::Instant;

use crate::backend::{Backend, CpuBackend, FinishOut, imposed_from_stage};
use crate::config::{Config, State};
use crate::island::{self, IslandStats, IslandSystem};
use crate::kernels::{FLAG_BACKBONE, FLAG_BAND};
use crate::mesh::Mesh;
use crate::proved::donor;
use crate::quarantine::{Mode2Error, Mode2Provenance, UnqualifiedMode2Token};

/// What one step did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepReport {
    pub dt: f64,
    /// Cells the selection flagged.
    pub flagged: u64,
    pub implicit_faces: usize,
    pub damped_faces: usize,
    /// Island unknowns that hold water.
    pub implicit_wet_cells: usize,
    pub island: IslandStats,
    pub finish: FinishOut,
    /// Volume the sources added in this step.
    pub source_in: f64,
    /// Wall seconds of the three phases: `begin`, the islands, `finish`.
    pub seconds: [f64; 3],
}

/// Sums over a run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Totals {
    pub steps: u64,
    pub island: IslandStats,
    /// Steps that solved at least one island.
    pub island_steps: u64,
    pub implicit_cells_max: usize,
    pub implicit_faces_max: usize,
    pub damped_faces_max: usize,
    pub flagged_max: u64,
    pub limited_cell_steps: u64,
    pub source_in: f64,
    pub boundary_in: f64,
    /// Wall seconds of the three phases, summed.
    pub seconds: [f64; 3],
}

/// A Mode 2 engine on some backend.
pub struct Engine<B: Backend> {
    be: B,
    mesh: Arc<Mesh>,
    cfg: Config,
    provenance: Mode2Provenance,
    imposed_next: Vec<[f64; 3]>,
    src: Vec<f64>,
    src_step: Option<(f64, f64)>,
    step: u64,
    time: f64,
    rate: f64,
    flags: Vec<u8>,
    cmark: Vec<u32>,
    clocal: Vec<u32>,
    fmark: Vec<u32>,
    flocal: Vec<u32>,
    stamp: u32,
    pub totals: Totals,
}

impl Engine<CpuBackend> {
    /// The reference engine on host threads.
    pub fn cpu(
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        st: State,
    ) -> Result<Self, Mode2Error> {
        let be = CpuBackend::new(mesh.clone(), cfg.clone(), st)?;
        Self::with_backend(token, mesh, cfg, be)
    }
}

impl<B: Backend> Engine<B> {
    /// Wraps a backend that already holds the initial state.
    pub fn with_backend(
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: Config,
        mut be: B,
    ) -> Result<Self, Mode2Error> {
        cfg.check()?;
        if token.mode() == crate::quarantine::PhysicsMode::Ras2025Explicit {
            return Err(Mode2Error::Input(
                "ras2025-explicit has its own engine".into(),
            ));
        }
        if token.mode() != cfg.mode {
            return Err(Mode2Error::NotOptedIn { mode: cfg.mode });
        }
        if !mesh.specials.kind.is_empty() {
            return Err(Mode2Error::Input(
                "boundary lines and structures run on the engine with local steps only".into(),
            ));
        }
        let mut st = State::default();
        be.read_state(&mut st)?;
        let imposed_next = mesh
            .imposed
            .iter()
            .map(|&c| {
                [
                    st.eta[c as usize],
                    st.vol[c as usize],
                    st.s_area[c as usize],
                ]
            })
            .collect();
        let rate = be.probe_rate()?;
        let (nc, nf) = (mesh.nc, mesh.nf);
        Ok(Self {
            provenance: Mode2Provenance::new(token, be.name()),
            be,
            cfg,
            imposed_next,
            src: vec![0.0; nc],
            src_step: None,
            step: st.step,
            time: st.time,
            rate,
            flags: vec![0; nc],
            cmark: vec![0; nc],
            clocal: vec![0; nc],
            fmark: vec![0; nf],
            flocal: vec![0; nf],
            stamp: 0,
            totals: Totals::default(),
            mesh,
        })
    }

    pub fn mesh(&self) -> &Arc<Mesh> {
        &self.mesh
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn provenance(&self) -> &Mode2Provenance {
        &self.provenance
    }

    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn steps(&self) -> u64 {
        self.step
    }

    /// The largest `(|u| + c) / distance` of the state as it stands.
    pub fn wave_rate(&self) -> f64 {
        self.rate
    }

    /// The state, read back from the backend.
    pub fn state(&mut self) -> Result<State, Mode2Error> {
        let mut st = State::default();
        self.be.read_state(&mut st)?;
        st.step = self.step;
        st.time = self.time;
        Ok(st)
    }

    /// A volume source per cell (volume per time), until it is set again.
    pub fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error> {
        self.be.set_source(src)?;
        self.src.copy_from_slice(src);
        self.src_step = None;
        Ok(())
    }

    /// The stage each imposed cell takes at the end of the next step (in the order of
    /// `Mesh::imposed`).
    pub fn set_imposed(&mut self, eta: &[f64]) -> Result<(), Mode2Error> {
        let vals = imposed_from_stage(&self.mesh, eta)?;
        self.be.set_imposed(&vals)?;
        self.imposed_next = vals;
        Ok(())
    }

    /// What the sources add in a step of `dt`: the same products the volume update makes.
    fn source_in(&mut self, dt: f64) -> f64 {
        if let Some((at, sum)) = self.src_step
            && at == dt
        {
            return sum;
        }
        let mut sum = 0.0;
        for c in 0..self.mesh.nc {
            if self.mesh.imp_index[c] < 0 {
                sum += donor::exchange(self.src[c], 1.0, dt);
            }
        }
        self.src_step = Some((dt, sum));
        sum
    }

    /// One step of `dt`. A refusal leaves the state where it was.
    pub fn step(&mut self, dt: f64) -> Result<StepReport, Mode2Error> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Mode2Error::Input(format!("a time step of {dt}")));
        }
        let clock = Instant::now();
        let begun = self.be.begin(dt)?;
        let mut rep = StepReport {
            dt,
            flagged: begun.flagged,
            ..StepReport::default()
        };
        rep.seconds[0] = clock.elapsed().as_secs_f64();
        if begun.flagged > 0 {
            self.islands(dt, begun.wet as usize, &mut rep)?;
        }
        rep.seconds[1] = clock.elapsed().as_secs_f64() - rep.seconds[0];
        rep.finish = self.be.finish(dt)?;
        rep.source_in = self.source_in(dt);
        rep.seconds[2] = clock.elapsed().as_secs_f64() - rep.seconds[0] - rep.seconds[1];
        self.step += 1;
        self.time += dt;
        self.rate = rep.finish.rate_max;
        let t = &mut self.totals;
        t.steps += 1;
        t.island.merge(&rep.island);
        t.island_steps += u64::from(rep.island.islands > 0);
        t.implicit_cells_max = t.implicit_cells_max.max(rep.island.cells);
        t.implicit_faces_max = t.implicit_faces_max.max(rep.implicit_faces);
        t.damped_faces_max = t.damped_faces_max.max(rep.damped_faces);
        t.flagged_max = t.flagged_max.max(rep.flagged);
        t.limited_cell_steps += rep.finish.limited;
        t.source_in += rep.source_in;
        t.boundary_in += rep.finish.boundary_in;
        for k in 0..3 {
            t.seconds[k] += rep.seconds[k];
        }
        Ok(rep)
    }

    /// Steps to `t_end` with `dt = courant / wave rate`, never above `dt_max`.
    pub fn run_to(&mut self, t_end: f64, courant: f64, dt_max: f64) -> Result<u64, Mode2Error> {
        let mut steps = 0;
        while self.time < t_end - 1.0e-12 * t_end.abs().max(1.0) {
            let mut dt = dt_max.min(t_end - self.time);
            if self.rate > 0.0 && courant / self.rate < dt {
                dt = courant / self.rate;
            }
            self.step(dt)?;
            steps += 1;
        }
        Ok(steps)
    }

    /// The micro-islands of a step: every open face of a backbone cell is implicit, every other
    /// open face of a cell that just switched is damped; the cells on those faces are solved
    /// together and their faces take the solved flux.
    fn islands(&mut self, dt: f64, wet: usize, rep: &mut StepReport) -> Result<(), Mode2Error> {
        let mesh = self.mesh.clone();
        let m = &*mesh;
        self.be.read_flags(&mut self.flags)?;
        if self.stamp >= u32::MAX - 2 {
            self.cmark.iter_mut().for_each(|v| *v = 0);
            self.fmark.iter_mut().for_each(|v| *v = 0);
            self.stamp = 0;
        }
        self.stamp += 1;
        let stamp = self.stamp;
        let other = |e: u32| -> u32 {
            let f = (e >> 1) as usize;
            if e & 1 == 0 { m.cb[f] } else { m.ca[f] }
        };
        // Flagged cells and their neighbours, then every face of those.
        let mut cells: Vec<u32> = Vec::new();
        for c in 0..m.nc {
            if self.flags[c] == 0 {
                continue;
            }
            let mut add = |c: u32, cells: &mut Vec<u32>| {
                if self.cmark[c as usize] != stamp {
                    self.cmark[c as usize] = stamp;
                    self.clocal[c as usize] = cells.len() as u32;
                    cells.push(c);
                }
            };
            add(c as u32, &mut cells);
            for &e in m.cell_faces(c) {
                add(other(e), &mut cells);
            }
        }
        let mut faces: Vec<u32> = Vec::new();
        for &c in &cells {
            if m.imp_index[c as usize] >= 0 {
                continue;
            }
            for &e in m.cell_faces(c as usize) {
                let f = e >> 1;
                if self.fmark[f as usize] != stamp {
                    self.fmark[f as usize] = stamp;
                    faces.push(f);
                }
            }
        }
        // A face of a neighbour can lead to a cell not yet listed: it is only ever explicit, and
        // its far cell is not needed.
        let mut fv = vec![[0.0f64; 4]; faces.len()];
        let mut cv = vec![[0.0f64; 4]; cells.len()];
        self.be.gather_faces(&faces, &mut fv)?;
        self.be.gather_cells(&cells, &mut cv)?;
        let have_prev = self.step > 0;
        let listed = |c: u32| self.cmark[c as usize] == stamp;
        // 0 explicit, 1 implicit, 2 damped
        let kind: Vec<u8> = faces
            .iter()
            .zip(&fv)
            .map(|(&f, v)| {
                let (a, b) = (m.ca[f as usize], m.cb[f as usize]);
                if !(v[1] > 0.0) || !listed(a) || !listed(b) {
                    return 0;
                }
                let both = self.flags[a as usize] | self.flags[b as usize];
                if both & FLAG_BACKBONE != 0 {
                    1
                } else if both & FLAG_BAND != 0 && have_prev && self.cfg.c_scale > 0.0 {
                    2
                } else {
                    0
                }
            })
            .collect();
        rep.implicit_faces = kind.iter().filter(|&&k| k == 1).count();
        rep.damped_faces = kind.iter().filter(|&&k| k == 2).count();
        if rep.implicit_faces + rep.damped_faces == 0 {
            return Ok(());
        }
        // Unknowns: the cells on a solve face that the engine updates.
        const NONE: u32 = u32::MAX;
        let mut unknown = vec![NONE; cells.len()];
        let mut sys = IslandSystem::default();
        for (&f, &k) in faces.iter().zip(&kind) {
            if k == 0 {
                continue;
            }
            for c in [m.ca[f as usize], m.cb[f as usize]] {
                let l = self.clocal[c as usize] as usize;
                if m.imp_index[c as usize] < 0 && unknown[l] == NONE {
                    unknown[l] = sys.cells.len() as u32;
                    sys.cells.push(c);
                }
            }
        }
        let n = sys.cells.len();
        rep.implicit_wet_cells = sys
            .cells
            .iter()
            .filter(|&&c| cv[self.clocal[c as usize] as usize][0] > 0.0)
            .count();
        self.cfg
            .guard
            .check(rep.implicit_wet_cells, wet, self.step)?;
        // Known part of every equation: what the cell holds, its source, its explicit faces.
        sys.rhs = vec![0.0; n];
        sys.extra = vec![0.0; n];
        sys.x = vec![0.0; n];
        for (k, &f) in faces.iter().enumerate() {
            self.flocal[f as usize] = k as u32;
        }
        for (i, &c) in sys.cells.iter().enumerate() {
            let v = cv[self.clocal[c as usize] as usize];
            let mut rhs = v[0] + dt * v[3];
            for &e in m.cell_faces(c as usize) {
                let k = self.flocal[(e >> 1) as usize] as usize;
                if kind[k] == 0 {
                    let q = fv[k][3];
                    rhs -= dt * if e & 1 == 0 { q } else { -q };
                }
            }
            sys.rhs[i] = rhs;
            sys.x[i] = v[1];
        }
        // The solve faces: known part qk and weight of the new stage difference.
        let g = self.cfg.gravity;
        let mut solved: Vec<(usize, f64, f64)> = Vec::new();
        for (k, (&f, &kd)) in faces.iter().zip(&kind).enumerate() {
            if kd == 0 {
                continue;
            }
            let fi = f as usize;
            let (a, b) = (m.ca[fi], m.cb[fi]);
            let (va, vb) = (
                cv[self.clocal[a as usize] as usize],
                cv[self.clocal[b as usize] as usize],
            );
            let [ustar, area, gam, q] = fv[k];
            let w = g * dt * dt * gam * area * m.inv_dist[fi];
            let (qk, weight) = if kd == 1 {
                (area * gam * ustar, w)
            } else {
                let cd = self.cfg.c_scale * w;
                (q + cd / dt * (vb[2] - va[2]), cd)
            };
            let (ua, ub) = (
                unknown[self.clocal[a as usize] as usize],
                unknown[self.clocal[b as usize] as usize],
            );
            if ua != NONE {
                sys.rhs[ua as usize] -= dt * qk;
            }
            if ub != NONE {
                sys.rhs[ub as usize] += dt * qk;
            }
            match (ua != NONE, ub != NONE) {
                (true, true) => sys.edges.push((ua, ub, weight)),
                (true, false) => {
                    let known = self.imposed_next[m.imp_index[b as usize] as usize][0];
                    sys.extra[ua as usize] += weight;
                    sys.rhs[ua as usize] += weight * known;
                }
                (false, true) => {
                    let known = self.imposed_next[m.imp_index[a as usize] as usize][0];
                    sys.extra[ub as usize] += weight;
                    sys.rhs[ub as usize] += weight * known;
                }
                (false, false) => {}
            }
            solved.push((k, qk, weight));
        }
        rep.island = island::solve(
            m,
            &mut sys,
            self.cfg.core_max,
            self.cfg.newton_max,
            self.step,
        )?;
        let stage = |c: u32| -> f64 {
            let u = unknown[self.clocal[c as usize] as usize];
            if u != NONE {
                sys.x[u as usize]
            } else {
                self.imposed_next[m.imp_index[c as usize] as usize][0]
            }
        };
        let mut idx = Vec::with_capacity(solved.len());
        let mut val = Vec::with_capacity(solved.len());
        for &(k, qk, weight) in &solved {
            let f = faces[k];
            let (a, b) = (m.ca[f as usize], m.cb[f as usize]);
            if m.imp_index[a as usize] >= 0 && m.imp_index[b as usize] >= 0 {
                continue;
            }
            let q = qk - weight / dt * (stage(b) - stage(a));
            idx.push(f);
            val.push([q, q / fv[k][1]]);
        }
        self.be.scatter_faces(&idx, &val)
    }
}
