//! Local nonlinear subdomain pre-collapse (Front-ASPIN-Lite) for diffusion-wave inner Newton.
//!
//! When an inner Newton iteration fails volume balance only on a small subset of cells (typically
//! localized storage-curve bracket crossings with low-to-moderate local Fourier numbers), this
//! module extracts a small halo around the failing cells, splits the nonzero-conductance subgraph
//! into connected components, and solves each component's exact local nonlinear volume balance
//! with Dirichlet boundary values frozen at the current stage. Because the global step problem
//! with frozen conductances is strictly convex, exact local block solves monotonically reduce the
//! global nonlinear energy and collapse multi-bracket crossings in milliseconds instead of
//! repeating full-mesh factorizations.

use super::StorageCache;
#[cfg(feature = "faer")]
use super::{RESIDUAL_AREA_FRACTION, storage_hinted};
use crate::cell_beds::CellBeds;
use crate::geometry::FlowArea;
use fast_unsteady_linalg::CsrMatrix;
use rayon::ThreadPool;
use std::collections::VecDeque;

/// Environment controls for local nonlinear pre-collapse (`Front-ASPIN-Lite`).
///
/// Off by default: set `FAST_UNSTEADY_DW_ASPIN=1` to opt in. Full-length runs showed envelope
/// and wet/dry drift on some long simulations, so the pre-collapse is not a release default.
#[derive(Debug, Clone, Copy)]
pub(super) struct AspinConfig {
    pub enabled: bool,
    pub hops: usize,
    pub max_iters: usize,
    pub max_cells: usize,
    pub max_passes: usize,
    pub tol_factor: f64,
    /// Unmasked (wet + dry) max depth residual threshold (ft) required to skip the post-ASPIN
    /// global polish solve (`0.0` always runs a global polish solve).
    pub polish_tol: f64,
}

impl Default for AspinConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            hops: 3,
            max_iters: 8,
            max_cells: 60_000,
            max_passes: 1,
            tol_factor: 1e-4,
            polish_tol: 1e-5,
        }
    }
}

impl AspinConfig {
    pub(super) fn from_env() -> Self {
        let d = Self::default();
        let on = |name: &str, default: bool| match std::env::var(name) {
            Err(_) => default,
            Ok(v) => !(v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off")),
        };
        let parse_usize = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let parse_f64 = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        Self {
            enabled: on("FAST_UNSTEADY_DW_ASPIN", d.enabled),
            hops: parse_usize("FAST_UNSTEADY_DW_ASPIN_HOPS", d.hops),
            max_iters: parse_usize("FAST_UNSTEADY_DW_ASPIN_MAX_ITERS", d.max_iters).max(1),
            max_cells: parse_usize("FAST_UNSTEADY_DW_ASPIN_MAX_CELLS", d.max_cells),
            max_passes: parse_usize("FAST_UNSTEADY_DW_ASPIN_MAX_PASSES", d.max_passes),
            tol_factor: parse_f64("FAST_UNSTEADY_DW_ASPIN_TOL_FACTOR", d.tol_factor),
            polish_tol: parse_f64("FAST_UNSTEADY_DW_ASPIN_POLISH_TOL", d.polish_tol),
        }
    }
}

/// Reusable workspace for local nonlinear pre-collapse. Only the faer backend collapses, so
/// without it the scratch fields are never read.
#[cfg_attr(not(feature = "faer"), allow(dead_code))]
pub(super) struct AspinWorkspace {
    config: AspinConfig,
    mark: Vec<u32>,
    epoch: u32,
    comp_mark: Vec<u32>,
    comp_epoch: u32,
    omega: Vec<usize>,
    queue: VecDeque<(usize, usize)>,
    bfs: Vec<usize>,
}

impl AspinWorkspace {
    pub(super) fn new(n: usize) -> Self {
        Self {
            config: AspinConfig::from_env(),
            mark: vec![0; n],
            epoch: 0,
            comp_mark: vec![0; n],
            comp_epoch: 0,
            omega: Vec::new(),
            queue: VecDeque::new(),
            bfs: Vec::new(),
        }
    }

    pub(super) fn max_passes(&self) -> usize {
        if self.config.enabled {
            self.config.max_passes
        } else {
            0
        }
    }

    pub(super) fn polish_tol(&self) -> f64 {
        self.config.polish_tol
    }

    #[cfg(test)]
    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.config.enabled = enabled;
    }

    #[cfg(feature = "faer")]
    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }

    #[cfg(feature = "faer")]
    fn next_comp_epoch(&mut self) -> u32 {
        self.comp_epoch = self.comp_epoch.wrapping_add(1);
        if self.comp_epoch == 0 {
            self.comp_mark.fill(0);
            self.comp_epoch = 1;
        }
        self.comp_epoch
    }

    /// Attempt to collapse localized unconverged inner-Newton cells via exact local nonlinear
    /// subdomain solves. Returns `true` if `stage` and `storage` were updated.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    pub(super) fn try_collapse(
        &mut self,
        area: &FlowArea,
        beds: &CellBeds,
        face_slots: &[Option<usize>],
        matrix: &CsrMatrix,
        pressure_diag: &[f64],
        rhs: &[f64],
        residual_area: &[f64],
        storage: &mut StorageCache,
        stage: &mut [f64],
        volume_tolerance: f64,
        workers: Option<&ThreadPool>,
        backend: &str,
    ) -> bool {
        #[cfg(not(feature = "faer"))]
        {
            let _ = (
                area,
                beds,
                face_slots,
                matrix,
                pressure_diag,
                rhs,
                residual_area,
                storage,
                stage,
                volume_tolerance,
                workers,
                backend,
            );
            false
        }
        #[cfg(feature = "faer")]
        {
            if !self.config.enabled || backend != "faer-sparse-cholesky" {
                return false;
            }
            let _p = crate::prof::phase("dw.aspin");
            let mesh = &area.mesh;
            let n = mesh.physical_cell_count;
            let max_cells = self.config.max_cells.min(n / 2).max(16);

            let epoch = self.next_epoch();
            self.omega.clear();
            self.queue.clear();

            // Seed all failing wet cells (plus any below-invert cells with large residual).
            for i in 0..n {
                let z_min = beds.levels()[i];
                let z = stage[i];
                if z > z_min && rhs[i].abs() / residual_area[i] >= volume_tolerance {
                    self.mark[i] = epoch;
                    self.omega.push(i);
                    if self.config.hops > 0 {
                        self.queue.push_back((i, 0));
                    }
                    if self.omega.len() > max_cells {
                        crate::prof::count("dw.aspin.skip_too_large", 1);
                        return false;
                    }
                }
            }
            if self.omega.is_empty() {
                return false;
            }

            // Expand halo by `hops` across nonzero-conductance interior faces only.
            let hops = self.config.hops;
            while let Some((u, dist)) = self.queue.pop_front() {
                if dist >= hops {
                    continue;
                }
                for entry in mesh.cell_faces(u) {
                    let Some(slot) = face_slots[entry.face] else {
                        continue;
                    };
                    if matrix.values[slot] == 0.0 {
                        continue;
                    }
                    let [a, b] = mesh.faces[entry.face].cells;
                    let v = if a == u { b } else { a };
                    if v < n && self.mark[v] != epoch {
                        self.mark[v] = epoch;
                        self.omega.push(v);
                        if self.omega.len() > max_cells {
                            crate::prof::count("dw.aspin.skip_too_large", 1);
                            return false;
                        }
                        if dist + 1 < hops {
                            self.queue.push_back((v, dist + 1));
                        }
                    }
                }
            }

            // Partition `omega` into connected components along nonzero-conductance faces.
            let comp_epoch = self.next_comp_epoch();
            let mut components: Vec<Vec<usize>> = Vec::new();
            for idx in 0..self.omega.len() {
                let start = self.omega[idx];
                if self.comp_mark[start] == comp_epoch {
                    continue;
                }
                self.comp_mark[start] = comp_epoch;
                self.bfs.clear();
                self.bfs.push(start);
                let mut head = 0;
                while head < self.bfs.len() {
                    let u = self.bfs[head];
                    head += 1;
                    for entry in mesh.cell_faces(u) {
                        let Some(slot) = face_slots[entry.face] else {
                            continue;
                        };
                        if matrix.values[slot] == 0.0 {
                            continue;
                        }
                        let [a, b] = mesh.faces[entry.face].cells;
                        let v = if a == u { b } else { a };
                        if v < n && self.mark[v] == epoch && self.comp_mark[v] != comp_epoch {
                            self.comp_mark[v] = comp_epoch;
                            self.bfs.push(v);
                        }
                    }
                }
                let mut comp = self.bfs.clone();
                comp.sort_unstable();
                components.push(comp);
            }

            // Solve largest components first when running in parallel.
            components.sort_unstable_by_key(|c| std::cmp::Reverse(c.len()));
            let local_tol = (volume_tolerance * self.config.tol_factor).max(1e-12);
            let max_iters = self.config.max_iters;
            let storage_vals = &storage.values;
            let storage_brks = &storage.brackets;

            let solve_one = |comp: &[usize]| -> Option<Vec<f64>> {
                solve_component(
                    area,
                    beds,
                    matrix,
                    pressure_diag,
                    rhs,
                    stage,
                    storage_vals,
                    storage_brks,
                    comp,
                    local_tol,
                    max_iters,
                )
            };

            let solved: Vec<Option<Vec<f64>>> = if let Some(pool) = workers
                && components.len() > 1
                && self.omega.len() >= 128
            {
                use rayon::prelude::*;
                pool.install(|| components.par_iter().map(|c| solve_one(c)).collect())
            } else {
                components.iter().map(|c| solve_one(c)).collect()
            };

            let mut updated_any = false;
            for (comp, result) in components.iter().zip(solved) {
                let Some(z_new) = result else {
                    continue;
                };
                for (&cell, &z) in comp.iter().zip(&z_new) {
                    if z.is_finite() {
                        stage[cell] = z;
                        storage.refresh(area, beds, cell, z);
                        updated_any = true;
                    }
                }
            }
            if updated_any {
                crate::prof::count("dw.aspin.applied", 1);
                crate::prof::count("dw.aspin.cells", self.omega.len() as u64);
                crate::prof::count("dw.aspin.components", components.len() as u64);
            }
            updated_any
        }
    }
}

#[cfg(feature = "faer")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn solve_component(
    area: &FlowArea,
    beds: &CellBeds,
    matrix: &CsrMatrix,
    pressure_diag: &[f64],
    rhs: &[f64],
    stage: &[f64],
    storage_vals: &[(f64, f64)],
    storage_brks: &[u32],
    comp: &[usize],
    local_tol: f64,
    max_iters: usize,
) -> Option<Vec<f64>> {
    use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering, ReuseOptions};
    use fast_unsteady_linalg::{CsrPattern, LinearSolver};

    let mesh = &area.mesh;
    let m = comp.len();

    // Size-1 isolated cell: exact 1D scalar Newton.
    if m == 1 {
        let cell = comp[0];
        let p_diag = pressure_diag[cell];
        let surf = f64::from(mesh.cells[cell].surface_area);
        let z_min = beds.levels()[cell];
        let mut z = stage[cell];
        let mut brk = storage_brks[cell];
        let (mut vol, mut s_area) = storage_vals[cell];
        let b_loc = rhs[cell] + vol + p_diag * z;
        for iter in 0..max_iters {
            let res = b_loc - vol - p_diag * z;
            let res_area = s_area.max(RESIDUAL_AREA_FRACTION * surf);
            if iter > 0 && (z <= z_min || res.abs() / res_area < local_tol) {
                break;
            }
            let mut diag = s_area + p_diag;
            if diag == 0.0 {
                diag = surf;
            }
            let dz = res / diag;
            if !dz.is_finite() {
                return None;
            }
            z += dz;
            (vol, s_area) = storage_hinted(area, beds, cell, z, &mut brk);
        }
        return Some(vec![z]);
    }

    // Build compact upper-CSR submatrix P_CC (storing only nonzero off-diagonals).
    let mut row_ptr = Vec::with_capacity(m + 1);
    row_ptr.push(0);
    let mut col_idx = Vec::with_capacity(m * 4);
    let mut values = Vec::with_capacity(m * 4);
    let mut p_diag = Vec::with_capacity(m);
    let mut z_loc = Vec::with_capacity(m);
    let mut vol_loc = Vec::with_capacity(m);
    let mut area_loc = Vec::with_capacity(m);
    let mut brk_loc = Vec::with_capacity(m);

    for (p, &cell) in comp.iter().enumerate() {
        p_diag.push(pressure_diag[cell]);
        z_loc.push(stage[cell]);
        let (v, a) = storage_vals[cell];
        vol_loc.push(v);
        area_loc.push(a);
        brk_loc.push(storage_brks[cell]);
        col_idx.push(p);
        values.push(0.0); // diagonal placeholder
        let start = matrix.pattern.row_ptr[cell] + 1;
        let end = matrix.pattern.row_ptr[cell + 1];
        for k in start..end {
            let val = matrix.values[k];
            if val != 0.0
                && let Ok(q) = comp.binary_search(&matrix.pattern.col_idx[k])
            {
                col_idx.push(q);
                values.push(val);
            }
        }
        row_ptr.push(col_idx.len());
    }

    // Helper: compute y = P_CC * z_loc.
    let mut p_z = vec![0.0; m];
    let compute_pz = |z: &[f64], out: &mut [f64]| {
        for p in 0..m {
            out[p] = p_diag[p] * z[p];
        }
        for p in 0..m {
            let zp = z[p];
            for k in row_ptr[p] + 1..row_ptr[p + 1] {
                let q = col_idx[k];
                let v = values[k];
                out[p] += v * z[q];
                out[q] += v * zp;
            }
        }
    };

    // b_loc[p] = rhs[cell] + vol0[p] + (P_CC * z0)[p] (exact fixed external boundary terms).
    compute_pz(&z_loc, &mut p_z);
    let mut b_loc = vec![0.0; m];
    for p in 0..m {
        b_loc[p] = rhs[comp[p]] + vol_loc[p] + p_z[p];
    }

    // Size-2 component: direct 2x2 Cholesky Newton.
    if m == 2 {
        let a01 = if row_ptr[1] > row_ptr[0] + 1 {
            values[row_ptr[0] + 1]
        } else {
            0.0
        };
        let surf = [
            f64::from(mesh.cells[comp[0]].surface_area),
            f64::from(mesh.cells[comp[1]].surface_area),
        ];
        let z_min = [beds.levels()[comp[0]], beds.levels()[comp[1]]];
        for iter in 0..max_iters {
            if iter > 0 {
                compute_pz(&z_loc, &mut p_z);
            }
            let r0 = b_loc[0] - vol_loc[0] - p_z[0];
            let r1 = b_loc[1] - vol_loc[1] - p_z[1];
            let mut max_err = 0.0f64;
            for p in 0..2 {
                if z_loc[p] > z_min[p] {
                    let ra = area_loc[p].max(RESIDUAL_AREA_FRACTION * surf[p]);
                    let rp = if p == 0 { r0 } else { r1 };
                    max_err = max_err.max(rp.abs() / ra);
                }
            }
            if iter > 0 && max_err < local_tol {
                break;
            }
            let mut d0 = area_loc[0] + p_diag[0];
            if d0 == 0.0 {
                d0 = surf[0];
            }
            let mut d1 = area_loc[1] + p_diag[1];
            if d1 == 0.0 {
                d1 = surf[1];
            }
            let l00 = d0.sqrt();
            let l10 = a01 / l00;
            let rem = d1 - l10 * l10;
            if !(rem > 0.0 && rem.is_finite()) {
                return None;
            }
            let l11 = rem.sqrt();
            let y0 = r0 / l00;
            let y1 = (r1 - l10 * y0) / l11;
            let dz1 = y1 / l11;
            let dz0 = (y0 - l10 * dz1) / l00;
            if !(dz0.is_finite() && dz1.is_finite()) {
                return None;
            }
            z_loc[0] += dz0;
            z_loc[1] += dz1;
            for p in 0..2 {
                (vol_loc[p], area_loc[p]) =
                    storage_hinted(area, beds, comp[p], z_loc[p], &mut brk_loc[p]);
            }
        }
        return Some(z_loc);
    }

    // General component (m >= 3): analyze once with serial AMD, run up to `max_iters` local Newtons.
    let mut sub = CsrMatrix {
        pattern: CsrPattern {
            n: m,
            row_ptr,
            col_idx,
        },
        values,
    };
    let opts = FaerOptions {
        ordering: Ordering::Amd,
        threads: 1,
        par_min_rows: usize::MAX,
        subtree: false,
        top_parallel: false,
        reuse: ReuseOptions::off(),
        ..FaerOptions::default()
    };
    let mut solver = FaerSpdSolver::with_options(opts);
    solver.analyze(&sub.pattern).ok()?;

    let mut res = vec![0.0; m];
    let mut dz = vec![0.0; m];
    for iter in 0..max_iters {
        if iter > 0 {
            let row_ptr = &sub.pattern.row_ptr;
            let col_idx = &sub.pattern.col_idx;
            let vals = &sub.values;
            for p in 0..m {
                p_z[p] = p_diag[p] * z_loc[p];
            }
            for p in 0..m {
                let zp = z_loc[p];
                for k in row_ptr[p] + 1..row_ptr[p + 1] {
                    let q = col_idx[k];
                    let v = vals[k];
                    p_z[p] += v * z_loc[q];
                    p_z[q] += v * zp;
                }
            }
        }
        let mut max_err = 0.0f64;
        for p in 0..m {
            let cell = comp[p];
            let surf = f64::from(mesh.cells[cell].surface_area);
            let z_min = beds.levels()[cell];
            res[p] = b_loc[p] - vol_loc[p] - p_z[p];
            if z_loc[p] > z_min {
                let ra = area_loc[p].max(RESIDUAL_AREA_FRACTION * surf);
                max_err = max_err.max(res[p].abs() / ra);
            }
            let mut diag = area_loc[p] + p_diag[p];
            if diag == 0.0 {
                diag = surf;
            }
            sub.values[sub.pattern.row_ptr[p]] = diag;
        }
        if iter > 0 && max_err < local_tol {
            break;
        }
        solver.factor_solve_analyzed(&sub, &res, &mut dz).ok()?;
        for p in 0..m {
            if !dz[p].is_finite() {
                return None;
            }
            z_loc[p] += dz[p];
            (vol_loc[p], area_loc[p]) =
                storage_hinted(area, beds, comp[p], z_loc[p], &mut brk_loc[p]);
        }
    }
    Some(z_loc)
}
