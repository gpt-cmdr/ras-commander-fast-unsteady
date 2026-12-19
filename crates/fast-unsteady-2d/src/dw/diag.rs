//! Opt-in forensic diagnostics for the diffusion-wave nonlinear loop.
//!
//! Inert unless `FAST_UNSTEADY_DW_NEWTON_DIAG=1` is set in the environment.
//! When enabled, collects per-step iteration histograms, worst-residual cell
//! classifications, within-step and cross-step Jacobian drift statistics, and
//! partial-grid sizes, and prints a compact summary to stderr when the solver
//! is dropped.

use crate::mesh::Mesh;
use fast_unsteady_linalg::CsrMatrix;

pub(super) const NEWTON_DIAG_ENV: &str = "FAST_UNSTEADY_DW_NEWTON_DIAG";

#[derive(Default)]
struct KillerBucket {
    events: u64,
    wetting_1ring: u64,
    multi_ring_high_fo: u64,
    draining_drying: u64,
    htab_kink_jump: u64,
    smooth_interior: u64,
    smooth_boundary: u64,
    bracket_changed: u64,
    res_depth_sum: f64,
    res_depth_max: f64,
    fo_sum: f64,
    fo_max: f64,
    failing_cells_sum: u64,
    failing_cells_max: usize,
    /// Buckets: 1, 2..=5, 6..=20, 21..=100, 101..=1000, 1001..=10000, >10000
    failing_cells_hist: [u64; 7],
    failing_dry_start_sum: u64,
    failing_kink_sum: u64,
    failing_bracket_sum: u64,
    failing_high_fo_sum: u64,
    neg_stage_cells_sum: u64,
    /// Connected component count & max component size among failing cells (sampled when <= 20000).
    cluster_samples: u64,
    cluster_count_sum: u64,
    cluster_max_size_sum: u64,
    cluster_max_size_peak: usize,
}

#[derive(Default)]
struct DiagDrift {
    solves: u64,
    changed_sum: u64,
    changed_max: usize,
    /// 0, 1..=10, 11..=64, 65..=500, 501..=5000, 5001..=50000, >50000
    changed_hist: [u64; 7],
    gt_1p05_sum: u64,
    gt_1p5_sum: u64,
    gt_2_sum: u64,
    gt_10_sum: u64,
    gt_100_sum: u64,
    /// max ratio buckets: ==1, <=1.05, <=1.5, <=2, <=4, <=16, <=100, >100
    rmax_hist: [u64; 8],
    rmax_max: f64,
    /// Number of changed cells that have nonzero RHS residual / area >= 1e-4.
    active_changed_sum: u64,
}

/// Diagonal change at one within-step solve index (the 2nd, 3rd, 4th or a later solve of a
/// step). A coupled row has a nonzero off-diagonal entry in the solved matrix; an uncoupled
/// row is a scalar equation that never needs a low-rank update.
#[derive(Default)]
struct IndexDrift {
    solves: u64,
    prev_sum: u64,
    prev_coupled_sum: u64,
    prev_coupled_max: usize,
    prev_coupled_le64: u64,
    prev_coupled_le300: u64,
    step0_coupled_sum: u64,
    step0_coupled_max: usize,
    step0_coupled_le300: u64,
}

#[derive(Default)]
struct CrossStepDrift {
    pairs: u64,
    diag_rmax_hist: [u64; 8],
    off_gt_1pct_frac_sum: f64,
    off_gt_10pct_frac_sum: f64,
    rel_frob_sum: f64,
    rel_frob_hist: [u64; 6], // <=0.001, <=0.01, <=0.05, <=0.2, <=0.5, >0.5
}

pub(super) struct NewtonDiag {
    n: usize,
    steps: u64,
    total_global_solves: u64,
    active_domain_solves: u64,
    full_mesh_solves: u64,
    accepted_before_solves: u64,
    outer_ge2_solves: u64,
    outer_ge2_residual_ok_at_entry: u64,
    partial_calls: u64,
    partial_applied: u64,
    partial_select_none: u64,
    partial_try_none: u64,
    partial_solves_total: u64,
    partial_cells_sum: u64,
    partial_cells_max: usize,
    /// <=100, 101..=1000, 1001..=10000, 10001..=50000, >50000
    partial_cells_hist: [u64; 5],
    /// 1, 2, 3, 4+
    partial_solves_hist: [u64; 4],
    /// 0, 1, 2, 3, 4, 5, 6..=10, 11+
    global_solves_hist: [u64; 8],
    total_solves_hist: [u64; 8],
    /// 1, 2, 3, 4, 5, 6+
    outer_hist: [u64; 6],
    /// 0, 1, 2, 3, 4, 5, 6..=10, 11+
    inner_per_outer_hist: [u64; 8],
    /// Worst-residual killer anatomy for inner iter 1, 2, 3, 4+.
    killer: [KillerBucket; 4],
    /// Within-step diagonal drift vs solve 0 of the same step, and vs previous solve.
    vs_step0: DiagDrift,
    vs_prev: DiagDrift,
    /// Cross-step matrix drift between solve 0 of consecutive full steps.
    cross_step: CrossStepDrift,
    /// Diagonal change by within-step solve index: solve 2, 3, 4, 5+.
    by_index: [IndexDrift; 4],
    solve_in_step: usize,
    coupled: Vec<bool>,
    // Per-step / per-iteration scratch
    step_start_wet: Vec<bool>,
    step_start_has_wet_nbr: Vec<bool>,
    is_boundary_cell: Vec<bool>,
    iter_start_stage: Vec<f64>,
    iter_start_area: Vec<f64>,
    iter_start_bracket: Vec<u32>,
    step0_diag: Vec<f64>,
    prev_solve_diag: Vec<f64>,
    step_has_solve0: bool,
    prev_step_values: Vec<f64>,
    has_prev_step_values: bool,
    // BFS scratch for failing-cell connected components
    fail_mark: Vec<u32>,
    fail_epoch: u32,
    fail_list: Vec<usize>,
    bfs_queue: Vec<usize>,
}

fn bucket_solves(c: usize) -> usize {
    match c {
        0..=5 => c,
        6..=10 => 6,
        _ => 7,
    }
}

fn bucket_count7(c: usize) -> usize {
    match c {
        0 => 0,
        1..=10 => 1,
        11..=64 => 2,
        65..=500 => 3,
        501..=5000 => 4,
        5001..=50000 => 5,
        _ => 6,
    }
}

fn bucket_failing(c: usize) -> usize {
    match c {
        0 | 1 => 0,
        2..=5 => 1,
        6..=20 => 2,
        21..=100 => 3,
        101..=1000 => 4,
        1001..=10000 => 5,
        _ => 6,
    }
}

fn bucket_rmax(r: f64) -> usize {
    if r <= 1.0 {
        0
    } else if r <= 1.05 {
        1
    } else if r <= 1.5 {
        2
    } else if r <= 2.0 {
        3
    } else if r <= 4.0 {
        4
    } else if r <= 16.0 {
        5
    } else if r <= 100.0 {
        6
    } else {
        7
    }
}

fn bucket_frob(r: f64) -> usize {
    if r <= 0.001 {
        0
    } else if r <= 0.01 {
        1
    } else if r <= 0.05 {
        2
    } else if r <= 0.2 {
        3
    } else if r <= 0.5 {
        4
    } else {
        5
    }
}

impl NewtonDiag {
    pub(super) fn from_env(mesh: &Mesh) -> Result<Option<Self>, String> {
        if !crate::env_switch(NEWTON_DIAG_ENV)? {
            return Ok(None);
        }
        let n = mesh.physical_cell_count;
        let mut is_boundary_cell = vec![false; n];
        for (face_idx, _) in mesh.faces.iter().enumerate() {
            if let Some((cell, _)) = mesh.boundary_cell(face_idx) {
                is_boundary_cell[cell] = true;
            }
        }
        Ok(Some(Self {
            n,
            steps: 0,
            total_global_solves: 0,
            active_domain_solves: 0,
            full_mesh_solves: 0,
            accepted_before_solves: 0,
            outer_ge2_solves: 0,
            outer_ge2_residual_ok_at_entry: 0,
            partial_calls: 0,
            partial_applied: 0,
            partial_select_none: 0,
            partial_try_none: 0,
            partial_solves_total: 0,
            partial_cells_sum: 0,
            partial_cells_max: 0,
            partial_cells_hist: [0; 5],
            partial_solves_hist: [0; 4],
            global_solves_hist: [0; 8],
            total_solves_hist: [0; 8],
            outer_hist: [0; 6],
            inner_per_outer_hist: [0; 8],
            killer: Default::default(),
            vs_step0: Default::default(),
            vs_prev: Default::default(),
            cross_step: Default::default(),
            by_index: Default::default(),
            solve_in_step: 0,
            coupled: vec![false; n],
            step_start_wet: vec![false; n],
            step_start_has_wet_nbr: vec![false; n],
            is_boundary_cell,
            iter_start_stage: vec![0.0; n],
            iter_start_area: vec![0.0; n],
            iter_start_bracket: vec![0; n],
            step0_diag: vec![0.0; n],
            prev_solve_diag: vec![0.0; n],
            step_has_solve0: false,
            prev_step_values: Vec::new(),
            has_prev_step_values: false,
            fail_mark: vec![0; n],
            fail_epoch: 0,
            fail_list: Vec::new(),
            bfs_queue: Vec::new(),
        }))
    }

    pub(super) fn begin_step(&mut self, mesh: &Mesh, previous_stage: &[f64]) {
        self.steps += 1;
        self.step_has_solve0 = false;
        self.solve_in_step = 0;
        for (wet, (&stage, cell)) in self
            .step_start_wet
            .iter_mut()
            .zip(previous_stage.iter().zip(&mesh.cells))
        {
            *wet = stage > f64::from(cell.minimum_elevation);
        }
        self.step_start_has_wet_nbr.fill(false);
        for face in &mesh.faces {
            let [a, b] = face.cells;
            if a < self.n && b < self.n {
                if self.step_start_wet[a] {
                    self.step_start_has_wet_nbr[b] = true;
                }
                if self.step_start_wet[b] {
                    self.step_start_has_wet_nbr[a] = true;
                }
            }
        }
    }

    pub(super) fn note_outer_done(&mut self, inner_iterations: usize) {
        self.inner_per_outer_hist[bucket_solves(inner_iterations)] += 1;
    }

    pub(super) fn note_partial_attempt(&mut self) {
        self.partial_calls += 1;
    }

    pub(super) fn note_partial_select_none(&mut self) {
        self.partial_select_none += 1;
    }

    pub(super) fn note_partial_try_none(&mut self) {
        self.partial_try_none += 1;
    }

    pub(super) fn note_partial_applied(&mut self, cells: usize, solves: usize) {
        self.partial_applied += 1;
        self.partial_solves_total += solves as u64;
        self.partial_cells_sum += cells as u64;
        self.partial_cells_max = self.partial_cells_max.max(cells);
        let cb = if cells <= 100 {
            0
        } else if cells <= 1000 {
            1
        } else if cells <= 10_000 {
            2
        } else if cells <= 50_000 {
            3
        } else {
            4
        };
        self.partial_cells_hist[cb] += 1;
        self.partial_solves_hist[(solves.saturating_sub(1)).min(3)] += 1;
    }

    pub(super) fn end_step(
        &mut self,
        global_solves: usize,
        partial_solves: usize,
        outer_iterations: usize,
    ) {
        self.global_solves_hist[bucket_solves(global_solves)] += 1;
        self.total_solves_hist[bucket_solves(global_solves + partial_solves)] += 1;
        self.outer_hist[(outer_iterations.saturating_sub(1)).min(5)] += 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_unconverged_inner(
        &mut self,
        mesh: &Mesh,
        inner_iterations: usize,
        stage: &[f64],
        rhs: &[f64],
        residual_area: &[f64],
        pressure_diag: &[f64],
        storage_values: &[(f64, f64)],
        storage_brackets: &[u32],
        residual_depth: (f64, i32),
        volume_tolerance: f64,
    ) {
        if inner_iterations == 0 || residual_depth.1 < 0 {
            return;
        }
        let b_idx = (inner_iterations - 1).min(3);
        let cell = residual_depth.1 as usize;
        let z_min = f64::from(mesh.cells[cell].minimum_elevation);
        let z_prev = self.iter_start_stage[cell];
        let z_curr = stage[cell];
        let dz = z_curr - z_prev;
        let area_prev = self.iter_start_area[cell];
        let area_new = storage_values[cell].1;
        let bracket_changed = storage_brackets[cell] != self.iter_start_bracket[cell];
        let fo = pressure_diag[cell] / area_new.max(1e-12);

        let b = &mut self.killer[b_idx];
        b.events += 1;
        b.res_depth_sum += residual_depth.0;
        b.res_depth_max = b.res_depth_max.max(residual_depth.0);
        b.fo_sum += fo;
        b.fo_max = b.fo_max.max(fo);
        if bracket_changed {
            b.bracket_changed += 1;
        }

        let was_dry_step = !self.step_start_wet[cell];
        let was_dry_iter = z_prev <= z_min;
        let has_wet_nbr = self.step_start_has_wet_nbr[cell];
        if was_dry_step || was_dry_iter {
            if (!has_wet_nbr && was_dry_step) || fo > 10.0 {
                b.multi_ring_high_fo += 1;
            } else {
                b.wetting_1ring += 1;
            }
        } else if dz < 0.0 && (z_curr <= z_min + 1e-6 || area_new < area_prev * 0.67) {
            b.draining_drying += 1;
        } else if (area_prev > 0.0 && (area_new > area_prev * 1.5 || area_new < area_prev * 0.67))
            || (area_prev == 0.0 && area_new > 0.0)
            || bracket_changed
        {
            b.htab_kink_jump += 1;
        } else if self.is_boundary_cell[cell] {
            b.smooth_boundary += 1;
        } else {
            b.smooth_interior += 1;
        }

        // Scan all failing wet cells and negative-stage overshoots.
        self.fail_list.clear();
        let mut neg_stage = 0u64;
        let mut dry_start = 0u64;
        let mut kink = 0u64;
        let mut brk = 0u64;
        let mut high_fo = 0u64;
        for (i, &z) in stage.iter().enumerate() {
            let zmin_i = f64::from(mesh.cells[i].minimum_elevation);
            if z < zmin_i {
                neg_stage += 1;
                continue;
            }
            if z > zmin_i && rhs[i].abs() / residual_area[i] >= volume_tolerance {
                self.fail_list.push(i);
                if !self.step_start_wet[i] {
                    dry_start += 1;
                }
                let ap = self.iter_start_area[i];
                let an = storage_values[i].1;
                if (ap > 0.0 && (an > ap * 1.5 || an < ap * 0.67)) || (ap == 0.0 && an > 0.0) {
                    kink += 1;
                }
                if storage_brackets[i] != self.iter_start_bracket[i] {
                    brk += 1;
                }
                if pressure_diag[i] > 10.0 * an.max(1e-12) {
                    high_fo += 1;
                }
            }
        }
        let nf = self.fail_list.len();
        b.failing_cells_sum += nf as u64;
        b.failing_cells_max = b.failing_cells_max.max(nf);
        b.failing_cells_hist[bucket_failing(nf)] += 1;
        b.failing_dry_start_sum += dry_start;
        b.failing_kink_sum += kink;
        b.failing_bracket_sum += brk;
        b.failing_high_fo_sum += high_fo;
        b.neg_stage_cells_sum += neg_stage;

        // Connected components of failing cells (only when manageable).
        if nf > 0 && nf <= 25_000 {
            self.fail_epoch = self.fail_epoch.wrapping_add(1);
            if self.fail_epoch == 0 {
                self.fail_mark.fill(0);
                self.fail_epoch = 1;
            }
            let epoch = self.fail_epoch;
            for &c in &self.fail_list {
                self.fail_mark[c] = epoch;
            }
            let mut comps = 0u64;
            let mut max_comp = 0usize;
            for idx in 0..self.fail_list.len() {
                let start = self.fail_list[idx];
                if self.fail_mark[start] != epoch {
                    continue;
                }
                comps += 1;
                self.fail_mark[start] = 0;
                self.bfs_queue.clear();
                self.bfs_queue.push(start);
                let mut head = 0;
                while head < self.bfs_queue.len() {
                    let u = self.bfs_queue[head];
                    head += 1;
                    for entry in mesh.cell_faces(u) {
                        let [fa, fb] = mesh.faces[entry.face].cells;
                        let v = if fa == u { fb } else { fa };
                        if v < self.n && self.fail_mark[v] == epoch {
                            self.fail_mark[v] = 0;
                            self.bfs_queue.push(v);
                        }
                    }
                }
                max_comp = max_comp.max(self.bfs_queue.len());
            }
            b.cluster_samples += 1;
            b.cluster_count_sum += comps;
            b.cluster_max_size_sum += max_comp as u64;
            b.cluster_max_size_peak = b.cluster_max_size_peak.max(max_comp);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn before_solve(
        &mut self,
        matrix: &CsrMatrix,
        stage: &[f64],
        rhs: &[f64],
        residual_area: &[f64],
        storage_values: &[(f64, f64)],
        storage_brackets: &[u32],
        outer_iterations: usize,
        inner_iterations: usize,
        accepted_before: bool,
        solved_active: bool,
    ) {
        self.total_global_solves += 1;
        if solved_active {
            self.active_domain_solves += 1;
        } else {
            self.full_mesh_solves += 1;
        }
        if accepted_before {
            self.accepted_before_solves += 1;
        }
        if outer_iterations >= 2 {
            self.outer_ge2_solves += 1;
            if inner_iterations == 0 && accepted_before {
                self.outer_ge2_residual_ok_at_entry += 1;
            }
        }
        let diag_ptr = &matrix.pattern.row_ptr[..self.n];

        if !self.step_has_solve0 {
            for (i, &p) in diag_ptr.iter().enumerate() {
                self.step0_diag[i] = matrix.values[p];
            }
            // Cross-step drift vs previous step's solve 0 (full matrix).
            if self.has_prev_step_values && self.prev_step_values.len() == matrix.values.len() {
                self.record_cross_step(matrix);
            }
            if self.prev_step_values.len() != matrix.values.len() {
                self.prev_step_values = matrix.values.clone();
            } else {
                self.prev_step_values.copy_from_slice(&matrix.values);
            }
            self.has_prev_step_values = true;
            self.step_has_solve0 = true;
        } else {
            self.record_by_index(matrix);
            Self::record_drift(
                &mut self.vs_step0,
                &self.step0_diag,
                matrix,
                rhs,
                residual_area,
            );
            Self::record_drift(
                &mut self.vs_prev,
                &self.prev_solve_diag,
                matrix,
                rhs,
                residual_area,
            );
        }

        self.solve_in_step += 1;
        for (i, &p) in diag_ptr.iter().enumerate() {
            self.prev_solve_diag[i] = matrix.values[p];
        }
        self.iter_start_stage.copy_from_slice(stage);
        for (i, (&val, &brk)) in storage_values.iter().zip(storage_brackets).enumerate() {
            self.iter_start_area[i] = val.1;
            self.iter_start_bracket[i] = brk;
        }
    }

    /// Changed diagonal entries of this solve against the previous solve and solve 0 of the
    /// step, all rows and coupled rows, by the solve's index within the step.
    fn record_by_index(&mut self, matrix: &CsrMatrix) {
        let n = self.n;
        let row_ptr = &matrix.pattern.row_ptr;
        self.coupled.fill(false);
        for row in 0..n {
            for k in row_ptr[row] + 1..row_ptr[row + 1] {
                if matrix.values[k] != 0.0 {
                    self.coupled[row] = true;
                    let col = matrix.pattern.col_idx[k];
                    if col < n {
                        self.coupled[col] = true;
                    }
                }
            }
        }
        let (mut prev, mut prev_coupled, mut step0_coupled) = (0u64, 0usize, 0usize);
        for (i, &p) in row_ptr[..n].iter().enumerate() {
            let d = matrix.values[p].to_bits();
            if d != self.prev_solve_diag[i].to_bits() {
                prev += 1;
                if self.coupled[i] {
                    prev_coupled += 1;
                }
            }
            if self.coupled[i] && d != self.step0_diag[i].to_bits() {
                step0_coupled += 1;
            }
        }
        let b = &mut self.by_index[self.solve_in_step.saturating_sub(1).min(3)];
        b.solves += 1;
        b.prev_sum += prev;
        b.prev_coupled_sum += prev_coupled as u64;
        b.prev_coupled_max = b.prev_coupled_max.max(prev_coupled);
        b.prev_coupled_le64 += u64::from(prev_coupled <= 64);
        b.prev_coupled_le300 += u64::from(prev_coupled <= 300);
        b.step0_coupled_sum += step0_coupled as u64;
        b.step0_coupled_max = b.step0_coupled_max.max(step0_coupled);
        b.step0_coupled_le300 += u64::from(step0_coupled <= 300);
    }

    fn record_drift(
        drift: &mut DiagDrift,
        reference: &[f64],
        matrix: &CsrMatrix,
        rhs: &[f64],
        residual_area: &[f64],
    ) {
        let n = reference.len();
        let diag_ptr = &matrix.pattern.row_ptr[..n];
        let mut changed = 0usize;
        let mut gt_1p05 = 0u64;
        let mut gt_1p5 = 0u64;
        let mut gt_2 = 0u64;
        let mut gt_10 = 0u64;
        let mut gt_100 = 0u64;
        let mut rmax = 1.0_f64;
        let mut active_changed = 0u64;
        for (i, &p) in diag_ptr.iter().enumerate() {
            let d0 = reference[i];
            let d1 = matrix.values[p];
            if d0.to_bits() != d1.to_bits() {
                changed += 1;
                if rhs[i].abs() / residual_area[i] >= 1e-4 {
                    active_changed += 1;
                }
                let r = if d0 > 0.0 && d1 > 0.0 {
                    (d1 / d0).max(d0 / d1)
                } else {
                    f64::INFINITY
                };
                if r > rmax {
                    rmax = r;
                }
                if r > 1.05 {
                    gt_1p05 += 1;
                }
                if r > 1.5 {
                    gt_1p5 += 1;
                }
                if r > 2.0 {
                    gt_2 += 1;
                }
                if r > 10.0 {
                    gt_10 += 1;
                }
                if r > 100.0 {
                    gt_100 += 1;
                }
            }
        }
        drift.solves += 1;
        drift.changed_sum += changed as u64;
        drift.changed_max = drift.changed_max.max(changed);
        drift.changed_hist[bucket_count7(changed)] += 1;
        drift.gt_1p05_sum += gt_1p05;
        drift.gt_1p5_sum += gt_1p5;
        drift.gt_2_sum += gt_2;
        drift.gt_10_sum += gt_10;
        drift.gt_100_sum += gt_100;
        drift.rmax_hist[bucket_rmax(rmax)] += 1;
        if rmax.is_finite() {
            drift.rmax_max = drift.rmax_max.max(rmax);
        }
        drift.active_changed_sum += active_changed;
    }

    fn record_cross_step(&mut self, matrix: &CsrMatrix) {
        let mut rmax = 1.0_f64;
        let diag_ptr = &matrix.pattern.row_ptr[..self.n];
        for &p in diag_ptr {
            let d0 = self.prev_step_values[p];
            let d1 = matrix.values[p];
            if d0.to_bits() != d1.to_bits() && d0 > 0.0 && d1 > 0.0 {
                let r = (d1 / d0).max(d0 / d1);
                if r > rmax {
                    rmax = r;
                }
            }
        }
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let mut off_nz = 0u64;
        let mut off_gt_1pct = 0u64;
        let mut off_gt_10pct = 0u64;
        for row in 0..self.n {
            let start = matrix.pattern.row_ptr[row];
            let end = matrix.pattern.row_ptr[row + 1];
            let dd = matrix.values[start] - self.prev_step_values[start];
            diff_sq += dd * dd;
            ref_sq += self.prev_step_values[start] * self.prev_step_values[start];
            for idx in start + 1..end {
                let v0 = self.prev_step_values[idx];
                let v1 = matrix.values[idx];
                let dv = v1 - v0;
                diff_sq += 2.0 * dv * dv;
                ref_sq += 2.0 * v0 * v0;
                let mag = v0.abs().max(v1.abs());
                if mag > 0.0 {
                    off_nz += 1;
                    let rel = dv.abs() / mag;
                    if rel > 0.01 {
                        off_gt_1pct += 1;
                    }
                    if rel > 0.10 {
                        off_gt_10pct += 1;
                    }
                }
            }
        }
        let rel_frob = if ref_sq > 0.0 {
            (diff_sq / ref_sq).sqrt()
        } else {
            0.0
        };
        let cs = &mut self.cross_step;
        cs.pairs += 1;
        cs.diag_rmax_hist[bucket_rmax(rmax)] += 1;
        cs.rel_frob_sum += rel_frob;
        cs.rel_frob_hist[bucket_frob(rel_frob)] += 1;
        if off_nz > 0 {
            cs.off_gt_1pct_frac_sum += off_gt_1pct as f64 / off_nz as f64;
            cs.off_gt_10pct_frac_sum += off_gt_10pct as f64 / off_nz as f64;
        }
    }

    pub(super) fn print_summary(&self) {
        if self.steps == 0 {
            return;
        }
        let s = self.steps as f64;
        eprintln!(
            "NEWTON_DIAG_SUMMARY n={} steps={} global_solves={} ({:.3}/step) active_solves={} full_solves={} partial_applied={}/{} partial_solves={} ({:.3}/step) total_solves={} ({:.3}/step)",
            self.n,
            self.steps,
            self.total_global_solves,
            self.total_global_solves as f64 / s,
            self.active_domain_solves,
            self.full_mesh_solves,
            self.partial_applied,
            self.partial_calls,
            self.partial_solves_total,
            self.partial_solves_total as f64 / s,
            self.total_global_solves + self.partial_solves_total,
            (self.total_global_solves + self.partial_solves_total) as f64 / s,
        );
        eprintln!(
            "NEWTON_DIAG_HISTS global_per_step[0,1,2,3,4,5,6-10,11+]={:?} total_per_step={:?} outer_per_step[1..6+]={:?} inner_per_outer[0..11+]={:?}",
            self.global_solves_hist,
            self.total_solves_hist,
            self.outer_hist,
            self.inner_per_outer_hist,
        );
        eprintln!(
            "NEWTON_DIAG_OUTER accepted_before_solves={} outer_ge2_solves={} outer_ge2_res_ok_at_entry={} partial_select_none={} partial_try_none={}",
            self.accepted_before_solves,
            self.outer_ge2_solves,
            self.outer_ge2_residual_ok_at_entry,
            self.partial_select_none,
            self.partial_try_none,
        );
        if self.partial_applied > 0 {
            eprintln!(
                "NEWTON_DIAG_PARTIAL applied={} mean_cells={:.1} max_cells={} cells_hist[<=100,1k,10k,50k,>50k]={:?} solves_hist[1,2,3,4+]={:?}",
                self.partial_applied,
                self.partial_cells_sum as f64 / self.partial_applied as f64,
                self.partial_cells_max,
                self.partial_cells_hist,
                self.partial_solves_hist,
            );
        }
        let labels = ["iter1", "iter2", "iter3", "iter4+"];
        for (label, b) in labels.iter().zip(&self.killer) {
            if b.events == 0 {
                continue;
            }
            let e = b.events as f64;
            let cl_cnt = if b.cluster_samples > 0 {
                b.cluster_count_sum as f64 / b.cluster_samples as f64
            } else {
                0.0
            };
            let cl_max = if b.cluster_samples > 0 {
                b.cluster_max_size_sum as f64 / b.cluster_samples as f64
            } else {
                0.0
            };
            eprintln!(
                "NEWTON_DIAG_KILLER {label} events={} wet1r={} multi_hiFo={} drain={} kink={} smooth_int={} smooth_bc={} brk_chg={} mean_res={:.4} max_res={:.4} mean_Fo={:.2} max_Fo={:.2}",
                b.events,
                b.wetting_1ring,
                b.multi_ring_high_fo,
                b.draining_drying,
                b.htab_kink_jump,
                b.smooth_interior,
                b.smooth_boundary,
                b.bracket_changed,
                b.res_depth_sum / e,
                b.res_depth_max,
                b.fo_sum / e,
                b.fo_max,
            );
            eprintln!(
                "NEWTON_DIAG_FAILING {label} mean_cells={:.1} max_cells={} hist[1,2-5,6-20,21-100,101-1k,1k-10k,>10k]={:?} mean_dry0={:.1} mean_kink={:.1} mean_brk={:.1} mean_hiFo={:.1} mean_neg_z={:.1} clusters(n={},mean_cnt={:.1},mean_maxsz={:.1},peak_sz={})",
                b.failing_cells_sum as f64 / e,
                b.failing_cells_max,
                b.failing_cells_hist,
                b.failing_dry_start_sum as f64 / e,
                b.failing_kink_sum as f64 / e,
                b.failing_bracket_sum as f64 / e,
                b.failing_high_fo_sum as f64 / e,
                b.neg_stage_cells_sum as f64 / e,
                b.cluster_samples,
                cl_cnt,
                cl_max,
                b.cluster_max_size_peak,
            );
        }
        for (label, d) in [("vs_step0", &self.vs_step0), ("vs_prev", &self.vs_prev)] {
            if d.solves == 0 {
                continue;
            }
            let e = d.solves as f64;
            eprintln!(
                "NEWTON_DIAG_DRIFT {label} solves={} mean_chg={:.1} max_chg={} chg_hist[0,1-10,11-64,65-500,501-5k,5k-50k,>50k]={:?} mean_act_chg={:.1} mean_gt[1.05,1.5,2,10,100]=[{:.1},{:.1},{:.1},{:.1},{:.1}] rmax_hist[1,1.05,1.5,2,4,16,100,>100]={:?} rmax_max={:.2e}",
                d.solves,
                d.changed_sum as f64 / e,
                d.changed_max,
                d.changed_hist,
                d.active_changed_sum as f64 / e,
                d.gt_1p05_sum as f64 / e,
                d.gt_1p5_sum as f64 / e,
                d.gt_2_sum as f64 / e,
                d.gt_10_sum as f64 / e,
                d.gt_100_sum as f64 / e,
                d.rmax_hist,
                d.rmax_max,
            );
        }
        for (label, b) in ["solve2", "solve3", "solve4", "solve5+"]
            .iter()
            .zip(&self.by_index)
        {
            if b.solves == 0 {
                continue;
            }
            let e = b.solves as f64;
            eprintln!(
                "NEWTON_DIAG_BY_INDEX {label} solves={} prev_mean={:.1} prev_coupled_mean={:.1} prev_coupled_max={} prev_coupled_le64={} prev_coupled_le300={} step0_coupled_mean={:.1} step0_coupled_max={} step0_coupled_le300={}",
                b.solves,
                b.prev_sum as f64 / e,
                b.prev_coupled_sum as f64 / e,
                b.prev_coupled_max,
                b.prev_coupled_le64,
                b.prev_coupled_le300,
                b.step0_coupled_sum as f64 / e,
                b.step0_coupled_max,
                b.step0_coupled_le300,
            );
        }
        if self.cross_step.pairs > 0 {
            let p = self.cross_step.pairs as f64;
            eprintln!(
                "NEWTON_DIAG_CROSS_STEP pairs={} diag_rmax_hist[1,1.05,1.5,2,4,16,100,>100]={:?} mean_off_gt1pct={:.4} mean_off_gt10pct={:.4} mean_rel_frob={:.4} frob_hist[<=1e-3,1e-2,5e-2,0.2,0.5,>0.5]={:?}",
                self.cross_step.pairs,
                self.cross_step.diag_rmax_hist,
                self.cross_step.off_gt_1pct_frac_sum / p,
                self.cross_step.off_gt_10pct_frac_sum / p,
                self.cross_step.rel_frob_sum / p,
                self.cross_step.rel_frob_hist,
            );
        }
    }
}
