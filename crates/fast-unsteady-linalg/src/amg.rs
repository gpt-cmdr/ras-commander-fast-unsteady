//! Pure-Rust $O(N)$ Double-Pairwise Aggregation AMG-FCG solver for symmetric positive definite
//! (SPD) matrices stored as upper-triangular CSR.
//!
//! Designed for Casulli 2D Diffusion Wave and SWE-ELM pressure systems ($\mathbf{A} = \mathbf{D} + \mathbf{T}$),
//! following Notay (2010) double-pairwise aggregation with K-cycle (Notay & Vassilevski 2008)
//! and outer Flexible Conjugate Gradient (`FCG`, Notay 2000) in full FP64 precision.
//!
//! Key design safeguards (preserving strict L2 $\le 0.01\text{ ft}$ regulatory parity even at
//! $\kappa > 10^{10}$ with $10^{10}\times$ conductance contrast and isolated dry cells):
//! - **Full FP64 hierarchy and outer FCG**: avoids FP32 diagonal absorption on high-contrast river
//!   cells and never applies Jacobi equilibration before boolean aggregation (which would destroy
//!   the constant near-nullspace $\mathbf{1}$).
//! - **Exact $O(N)$ inner-sweep diagonal-only refresh**: detects when off-diagonal entries are
//!   bitwise unchanged from the prior factorization (the Casulli inner volume-balance loop) and
//!   updates all coarse diagonals via $D_c[I] \mathrel{+}= \sum_{i \in I} \Delta D_i$ plus
//!   coarsest-level dense Cholesky refactorization, skipping aggregation and Galerkin assembly.
//! - **Coarsening-rate K-cycle safeguard**: runs a 3rd pairwise pass if double-pairwise coarsening
//!   drops below $2.6\times$, and automatically drops to a V-cycle on any level with coarsening
//!   ratio $< 2.4$ so total cycle work remains strictly $O(N)$.
//! - **Deterministic by default (`threads = 1`)**: lexicographic forward/backward Gauss-Seidel
//!   exploiting the exact $(D+L)x = b \implies r = -Ux$ split. Opt-in multi-threading via
//!   `FAST_UNSTEADY_AMG_THREADS` uses `std::thread::scope` + deterministic graph coloring (zero
//!   external crate dependencies).
//!
//! Environment variables (read once on first default solver construction):
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_AMG_TOL` | `1e-10` | Relative residual stopping tolerance $\|r\|_2 / \|b\|_2 \le \text{tol}$. |
//! | `FAST_UNSTEADY_AMG_MAX_ITERS` | `100` | Maximum outer FCG iterations per solve. |
//! | `FAST_UNSTEADY_AMG_THREADS` | `1` | Thread count (`1` = sequential deterministic; `0` = all logical cores; `N > 1` = N threads). |
//! | `FAST_UNSTEADY_AMG_FREEZE_STEPS` | `20` | Timesteps to reuse frozen aggregation $\mathbf{P}$ via $O(\text{nnz})$ Galerkin refresh (`0` = disable). |

use crate::spd_reuse;
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use std::sync::{Barrier, OnceLock};

/// Sentinel aggregate ID for isolated (zero off-diagonal) rows solved directly by the fine smoother.
const UNAGGREGATED: u32 = u32::MAX;
/// Sentinel slot in `off_to_coarse` when a fine off-diagonal has an unaggregated endpoint.
const SLOT_SKIP: u32 = u32::MAX;
/// Sentinel slot in `off_to_coarse` when both endpoints share the same aggregate (adds to coarse diag).
const SLOT_DIAG: u32 = u32::MAX - 1;
/// Sentinel slot in `upper_to_off` for diagonal entries or omitted exact-zero off-diagonals.
const UNMAPPED_UPPER: u32 = u32::MAX;
/// Minimum level dimension before enabling multi-threaded SpMV and colored Gauss-Seidel.
/// Smaller levels fit in L2/L3 cache and execute faster sequentially without OS thread-spawn overhead.
const PAR_THRESHOLD: usize = 65_536;
/// Maximum bucket count for Notay's strong-dependent degree priority queue.
const MAX_BUCKET: usize = 32;
/// Coarsening factor threshold below which a level uses a V-cycle instead of a K-cycle.
const MIN_KCYCLE_COARSENING: f64 = 2.0;
/// Notay & Vassilevski (2008) K-cycle early-exit residual reduction threshold.
const KCYCLE_T: f64 = 0.25;
/// Maximum AMG hierarchy depth (guards against pathological graphs).
const MAX_LEVELS: usize = 24;

/// Configuration options for [`AmgSpdSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmgOptions {
    /// Relative residual stopping criterion `||b - A x||_2 / ||b||_2 <= tol`.
    pub tol: f64,
    /// Maximum outer Flexible CG iterations.
    pub max_iters: usize,
    /// Worker threads (`1` = deterministic sequential; `0` = available CPU parallelism).
    pub threads: usize,
    /// Strong negative coupling threshold $\beta \in (0, 1)$ for Notay pairwise aggregation.
    pub beta: f64,
    /// Truncation window $m_{\max}$ for outer Flexible CG (`FCG(m_max)`).
    pub fcg_window: usize,
    /// Direct dense Cholesky cutoff dimension for the coarsest level.
    pub coarsest_size: usize,
    /// Number of off-diagonal timesteps to reuse frozen aggregation $\mathbf{P}$ via $O(\text{nnz})$
    /// Galerkin value refresh (`0` disables cross-step $\mathbf{P}$ reuse).
    pub freeze_steps: usize,
}

impl Default for AmgOptions {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iters: 100,
            threads: 1,
            beta: 0.25,
            fcg_window: 4,
            coarsest_size: 256,
            freeze_steps: 20,
        }
    }
}

impl AmgOptions {
    /// Read options from environment variables, falling back to [`Self::default`].
    pub fn from_env() -> Self {
        let d = Self::default();
        let tol = std::env::var("FAST_UNSTEADY_AMG_TOL")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(d.tol);
        let max_iters = std::env::var("FAST_UNSTEADY_AMG_MAX_ITERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(d.max_iters);
        let threads = std::env::var("FAST_UNSTEADY_AMG_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.threads);
        let freeze_steps = std::env::var("FAST_UNSTEADY_AMG_FREEZE_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.freeze_steps);
        Self {
            tol,
            max_iters,
            threads,
            freeze_steps,
            ..d
        }
    }

    fn effective_threads(&self) -> usize {
        match self.threads {
            0 => std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
            n => n,
        }
    }
}

static OPTIONS: OnceLock<AmgOptions> = OnceLock::new();

/// Set process-wide default AMG options before the first default solver is constructed.
pub fn configure(options: AmgOptions) -> Result<(), AmgOptions> {
    OPTIONS.set(options).map_err(|_| *self::options())
}

/// Process-wide default AMG options.
pub fn options() -> &'static AmgOptions {
    OPTIONS.get_or_init(AmgOptions::from_env)
}

/// Full symmetric CSR matrix with diagonal separated from strictly off-diagonal entries.
///
/// Within each row `i`, off-diagonal column indices are strictly increasing, and `diag_split[i]`
/// partitions `row_ptr[i]..row_ptr[i+1]` into strictly lower (`j < i`) and strictly upper (`j > i`)
/// segments.
struct SymCsr {
    n: usize,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
    row_ptr: Vec<u32>,
    diag_split: Vec<u32>,
    col_idx: Vec<u32>,
    off_val: Vec<f64>,
}

impl SymCsr {
    fn nnz(&self) -> usize {
        self.n + self.off_val.len()
    }

    /// Build full symmetric CSR from upper-triangular `CsrMatrix`, omitting exact-zero
    /// off-diagonal entries so isolated dry cells have empty neighbor lists.
    ///
    /// Also returns `upper_to_off` (length `matrix.values.len()`), mapping each included
    /// upper-triangular off-diagonal slot `k` to its `(upper_slot, lower_slot)` pair in `off_val`.
    fn from_upper_mapped(matrix: &CsrMatrix) -> Result<(Self, Vec<(u32, u32)>), SolverError> {
        let p = &matrix.pattern;
        let n = p.n;
        let mut deg = vec![0u32; n];
        let mut diag = vec![0.0f64; n];
        let mut inv_diag = vec![0.0f64; n];
        for i in 0..n {
            let start = p.row_ptr[i];
            let end = p.row_ptr[i + 1];
            let d = matrix.values[start];
            if !d.is_finite() || d <= 0.0 {
                return Err(SolverError::ZeroPivot { row: i });
            }
            diag[i] = d;
            inv_diag[i] = 1.0 / d;
            for &j in &p.col_idx[start + 1..end] {
                deg[i] += 1;
                deg[j] += 1;
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut acc: usize = 0;
        row_ptr.push(0u32);
        for &d in &deg {
            acc = acc
                .checked_add(d as usize)
                .ok_or_else(|| SolverError::Pattern("AMG off-diagonal nnz overflow".into()))?;
            let ptr = u32::try_from(acc)
                .map_err(|_| SolverError::Pattern("AMG nnz exceeds u32::MAX".into()))?;
            row_ptr.push(ptr);
        }
        let mut col_idx = vec![0u32; acc];
        let mut off_val = vec![0.0f64; acc];
        let mut cursor = row_ptr[..n].to_vec();
        let mut diag_split = vec![0u32; n];
        let mut upper_to_off = vec![(UNMAPPED_UPPER, UNMAPPED_UPPER); matrix.values.len()];

        // Fill strictly lower entries first by scanning rows i in ascending order: when row i
        // appends i into row j > i, columns appended to row j arrive in strictly ascending order!
        // Keep all fixed-pattern entries (even if initially 0.0 on dry faces) so frozen-P
        // Galerkin value refresh handles advancing wetting fronts without rebuilding P, and
        // greedy graph coloring stays race-free if a dry face wets up on a later timestep.
        for i in 0..n {
            let start = p.row_ptr[i];
            let end = p.row_ptr[i + 1];
            for ((&v, &j), slot) in matrix.values[start + 1..end]
                .iter()
                .zip(&p.col_idx[start + 1..end])
                .zip(&mut upper_to_off[start + 1..end])
            {
                let pos_j = cursor[j] as usize;
                col_idx[pos_j] = i as u32;
                off_val[pos_j] = v;
                slot.1 = pos_j as u32;
                cursor[j] += 1;
            }
            // At this point, all lower entries (col < i) for row i have been written.
            diag_split[i] = cursor[i];
            // Now append upper entries (col > i) for row i (already sorted in upper CSR!).
            for ((&v, &j), slot) in matrix.values[start + 1..end]
                .iter()
                .zip(&p.col_idx[start + 1..end])
                .zip(&mut upper_to_off[start + 1..end])
            {
                let pos_i = cursor[i] as usize;
                col_idx[pos_i] = j as u32;
                off_val[pos_i] = v;
                slot.0 = pos_i as u32;
                cursor[i] += 1;
            }
        }
        Ok((
            Self {
                n,
                diag,
                inv_diag,
                row_ptr,
                diag_split,
                col_idx,
                off_val,
            },
            upper_to_off,
        ))
    }

    /// Permute rows and columns so `new_row = perm[old_row]` (`old_row = inv_perm[new_row]`),
    /// preserving strictly increasing off-diagonal column order and exact `diag_split`.
    fn permute(&self, perm: &[u32], inv_perm: &[u32]) -> Self {
        self.permute_with_map(perm, inv_perm).0
    }

    /// Like [`Self::permute`], also returning `old_off_to_new` mapping each old `off_val` index
    /// to its new index in the permuted matrix.
    fn permute_with_map(&self, perm: &[u32], inv_perm: &[u32]) -> (Self, Vec<u32>) {
        let n = self.n;
        let mut diag = vec![0.0; n];
        let mut inv_diag = vec![0.0; n];
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0u32);
        let mut acc = 0u32;
        for &old_i in inv_perm {
            let oi = old_i as usize;
            acc += self.row_ptr[oi + 1] - self.row_ptr[oi];
            row_ptr.push(acc);
        }
        let mut col_idx = vec![0u32; self.col_idx.len()];
        let mut off_val = vec![0.0; self.off_val.len()];
        let mut src_pos = vec![0u32; self.off_val.len()];
        let mut old_off_to_new = vec![0u32; self.off_val.len()];
        let mut diag_split = vec![0u32; n];
        for (new_i, &old_i) in inv_perm.iter().enumerate() {
            let oi = old_i as usize;
            diag[new_i] = self.diag[oi];
            inv_diag[new_i] = self.inv_diag[oi];
            let src_start = self.row_ptr[oi] as usize;
            let src_end = self.row_ptr[oi + 1] as usize;
            let dst_start = row_ptr[new_i] as usize;
            let dst_end = row_ptr[new_i + 1] as usize;
            for (d_k, s_k) in (dst_start..dst_end).zip(src_start..src_end) {
                col_idx[d_k] = perm[self.col_idx[s_k] as usize];
                off_val[d_k] = self.off_val[s_k];
                src_pos[d_k] = s_k as u32;
            }
            sort_row_slice_with_src(
                &mut col_idx[dst_start..dst_end],
                &mut off_val[dst_start..dst_end],
                &mut src_pos[dst_start..dst_end],
            );
            for (d_k, &s_k) in (dst_start..dst_end).zip(&src_pos[dst_start..dst_end]) {
                old_off_to_new[s_k as usize] = d_k as u32;
            }
            let split_rel = col_idx[dst_start..dst_end].partition_point(|&c| (c as usize) < new_i);
            diag_split[new_i] = (dst_start + split_rel) as u32;
        }
        (
            Self {
                n,
                diag,
                inv_diag,
                row_ptr,
                diag_split,
                col_idx,
                off_val,
            },
            old_off_to_new,
        )
    }

    /// `y = A * x` (sequential or parallel via `std::thread::scope`).
    fn spmv(&self, x: &[f64], y: &mut [f64], threads: usize) {
        if threads <= 1 || self.n < PAR_THRESHOLD {
            self.spmv_range(0, self.n, x, y);
            return;
        }
        let n = self.n;
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            let mut rest = y;
            let mut start = 0;
            while start < n {
                let len = chunk.min(n - start);
                let (slice, tail) = rest.split_at_mut(len);
                rest = tail;
                let row_start = start;
                let row_end = start + len;
                s.spawn(move || {
                    self.spmv_range(row_start, row_end, x, slice);
                });
                start = row_end;
            }
        });
    }

    #[inline]
    fn spmv_range(&self, row_start: usize, row_end: usize, x: &[f64], y_out: &mut [f64]) {
        let diag = &self.diag;
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for (local, i) in (row_start..row_end).enumerate() {
            let mut sum = diag[i] * x[i];
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for k in s..e {
                sum += off_val[k] * x[col_idx[k] as usize];
            }
            y_out[local] = sum;
        }
    }

    /// Forward Gauss-Seidel sweep starting from `x = 0`: solves `(D + L) x = b`.
    #[inline]
    fn forward_gs_zero_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let diag_split = &self.diag_split;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in 0..self.n {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let m = diag_split[i] as usize;
            for k in s..m {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }

    /// Forward Gauss-Seidel sweep from arbitrary initial `x`: `(D + L) x_new = b - U x_old`.
    #[inline]
    fn forward_gs_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in 0..self.n {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for k in s..e {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }

    /// Residual `r = b - A x` (sequential or parallel via `std::thread::scope`).
    fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64], threads: usize) {
        if threads <= 1 || self.n < PAR_THRESHOLD {
            let diag = &self.diag;
            let row_ptr = &self.row_ptr;
            let col_idx = &self.col_idx;
            let off_val = &self.off_val;
            for i in 0..self.n {
                let mut sum = diag[i] * x[i];
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                for k in s..e {
                    sum += off_val[k] * x[col_idx[k] as usize];
                }
                r[i] = b[i] - sum;
            }
            return;
        }
        let n = self.n;
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            let mut rest = r;
            let mut start = 0;
            while start < n {
                let len = chunk.min(n - start);
                let (slice, tail) = rest.split_at_mut(len);
                rest = tail;
                let row_start = start;
                let row_end = start + len;
                s.spawn(move || {
                    for (local, i) in (row_start..row_end).enumerate() {
                        let mut sum = self.diag[i] * x[i];
                        let s_idx = self.row_ptr[i] as usize;
                        let e_idx = self.row_ptr[i + 1] as usize;
                        for k in s_idx..e_idx {
                            sum += self.off_val[k] * x[self.col_idx[k] as usize];
                        }
                        slice[local] = b[i] - sum;
                    }
                });
                start = row_end;
            }
        });
    }

    /// Fused parallel SGS pre-smooth from `x = 0` (`forward_zero` + `backward`) followed by
    /// exact residual `r = b - A x` inside a single `std::thread::scope` (1 thread spawn instead of 3).
    fn pre_sgs_and_residual_colored(
        &self,
        b: &[f64],
        x: &mut [f64],
        r: &mut [f64],
        color_offsets: &[usize],
        threads: usize,
    ) {
        let num_colors = color_offsets.len().saturating_sub(1);
        if threads <= 1 || num_colors == 0 || self.n < PAR_THRESHOLD {
            self.forward_gs_zero_seq(b, x);
            self.backward_gs_seq(b, x);
            self.residual(b, x, r, 1);
            return;
        }
        let n = self.n;
        let barrier = Barrier::new(threads);
        let x_ptr = SyncMutPtr(x.as_mut_ptr());
        let r_ptr = SyncMutPtr(r.as_mut_ptr());
        let r_chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            for tid in 0..threads {
                let barrier = &barrier;
                s.spawn(move || {
                    // 1. Forward colored GS from x = 0 (lower triangle only).
                    for c in 0..num_colors {
                        let lo = color_offsets[c];
                        let hi = color_offsets[c + 1];
                        let chunk = (hi - lo).div_ceil(threads);
                        let t_lo = (lo + tid * chunk).min(hi);
                        let t_hi = (t_lo + chunk).min(hi);
                        if c == 0 {
                            for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                                // SAFETY: disjoint `t_lo..t_hi` inside color 0.
                                unsafe {
                                    x_ptr.write(i, bi * self.inv_diag[i]);
                                }
                            }
                        } else {
                            for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                                let mut sum = bi;
                                let s_idx = self.row_ptr[i] as usize;
                                let m_idx = self.diag_split[i] as usize;
                                for k in s_idx..m_idx {
                                    let j = self.col_idx[k] as usize;
                                    // SAFETY: `j < lo` finalized before preceding barrier.
                                    let xj = unsafe { x_ptr.read(j) };
                                    sum -= self.off_val[k] * xj;
                                }
                                // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                                unsafe {
                                    x_ptr.write(i, sum * self.inv_diag[i]);
                                }
                            }
                        }
                        barrier.wait();
                    }
                    // 2. Backward colored GS (colors C-1 down to 0).
                    for c in (0..num_colors).rev() {
                        let lo = color_offsets[c];
                        let hi = color_offsets[c + 1];
                        let chunk = (hi - lo).div_ceil(threads);
                        let t_lo = (lo + tid * chunk).min(hi);
                        let t_hi = (t_lo + chunk).min(hi);
                        for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                            let mut sum = bi;
                            let s_idx = self.row_ptr[i] as usize;
                            let e_idx = self.row_ptr[i + 1] as usize;
                            for k in s_idx..e_idx {
                                let j = self.col_idx[k] as usize;
                                // SAFETY: coloring guarantees `j < lo || j >= hi`.
                                let xj = unsafe { x_ptr.read(j) };
                                sum -= self.off_val[k] * xj;
                            }
                            // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                            unsafe {
                                x_ptr.write(i, sum * self.inv_diag[i]);
                            }
                        }
                        barrier.wait();
                    }
                    // 3. Exact residual r = b - A x (x is now fully read-only).
                    let r_lo = (tid * r_chunk).min(n);
                    let r_hi = (r_lo + r_chunk).min(n);
                    for (i, &bi) in b.iter().enumerate().take(r_hi).skip(r_lo) {
                        // SAFETY: all threads finished writing `x` before the preceding barrier.
                        let mut sum = self.diag[i] * unsafe { x_ptr.read(i) };
                        let s_idx = self.row_ptr[i] as usize;
                        let e_idx = self.row_ptr[i + 1] as usize;
                        for k in s_idx..e_idx {
                            let j = self.col_idx[k] as usize;
                            sum += self.off_val[k] * unsafe { x_ptr.read(j) };
                        }
                        // SAFETY: disjoint `r_lo..r_hi`.
                        unsafe {
                            r_ptr.write(i, bi - sum);
                        }
                    }
                });
            }
        });
    }

    /// Fused parallel SGS post-smooth (`forward` + `backward`) inside a single `std::thread::scope`.
    fn post_sgs_colored(&self, b: &[f64], x: &mut [f64], color_offsets: &[usize], threads: usize) {
        let num_colors = color_offsets.len().saturating_sub(1);
        if threads <= 1 || num_colors == 0 || self.n < PAR_THRESHOLD {
            self.forward_gs_seq(b, x);
            self.backward_gs_seq(b, x);
            return;
        }
        let barrier = Barrier::new(threads);
        let x_ptr = SyncMutPtr(x.as_mut_ptr());
        std::thread::scope(|s| {
            for tid in 0..threads {
                let barrier = &barrier;
                s.spawn(move || {
                    for c in 0..num_colors {
                        let lo = color_offsets[c];
                        let hi = color_offsets[c + 1];
                        let chunk = (hi - lo).div_ceil(threads);
                        let t_lo = (lo + tid * chunk).min(hi);
                        let t_hi = (t_lo + chunk).min(hi);
                        for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                            let mut sum = bi;
                            let s_idx = self.row_ptr[i] as usize;
                            let e_idx = self.row_ptr[i + 1] as usize;
                            for k in s_idx..e_idx {
                                let j = self.col_idx[k] as usize;
                                // SAFETY: coloring guarantees `j < lo || j >= hi`.
                                let xj = unsafe { x_ptr.read(j) };
                                sum -= self.off_val[k] * xj;
                            }
                            // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                            unsafe {
                                x_ptr.write(i, sum * self.inv_diag[i]);
                            }
                        }
                        barrier.wait();
                    }
                    for c in (0..num_colors).rev() {
                        let lo = color_offsets[c];
                        let hi = color_offsets[c + 1];
                        let chunk = (hi - lo).div_ceil(threads);
                        let t_lo = (lo + tid * chunk).min(hi);
                        let t_hi = (t_lo + chunk).min(hi);
                        for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                            let mut sum = bi;
                            let s_idx = self.row_ptr[i] as usize;
                            let e_idx = self.row_ptr[i + 1] as usize;
                            for k in s_idx..e_idx {
                                let j = self.col_idx[k] as usize;
                                // SAFETY: coloring guarantees `j < lo || j >= hi`.
                                let xj = unsafe { x_ptr.read(j) };
                                sum -= self.off_val[k] * xj;
                            }
                            // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                            unsafe {
                                x_ptr.write(i, sum * self.inv_diag[i]);
                            }
                        }
                        barrier.wait();
                    }
                });
            }
        });
    }

    /// Backward Gauss-Seidel sweep: `(D + U) x_new = b - L x_old`.
    #[inline]
    fn backward_gs_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in (0..self.n).rev() {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for k in s..e {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }
}

/// Wrapper for sharing a raw `*mut f64` across threads within `std::thread::scope` where color
/// blocks and `Barrier` synchronization enforce disjoint read/write regions.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);
impl SyncMutPtr {
    #[inline]
    unsafe fn read(self, index: usize) -> f64 {
        // SAFETY: caller upholds index bounds and non-overlapping concurrent writes.
        unsafe { *self.0.add(index) }
    }

    #[inline]
    unsafe fn write(self, index: usize, value: f64) {
        // SAFETY: caller upholds index bounds and exclusive write ownership of `index`.
        unsafe { *self.0.add(index) = value };
    }
}
// SAFETY: Used exclusively inside colored Gauss-Seidel sweeps where every active thread writes to
// disjoint indices inside the current independent-set color block and reads only outside it,
// separated by `std::sync::Barrier`.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

/// Insertion sort for small CSR row slices (typical degree 4–12).
#[inline]
fn sort_row_slice(cols: &mut [u32], vals: &mut [f64]) {
    let len = cols.len();
    for i in 1..len {
        let c = cols[i];
        let v = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > c {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = c;
        vals[j] = v;
    }
}

/// Insertion sort for small CSR row slices carrying source-slot indices alongside values.
#[inline]
fn sort_row_slice_with_src(cols: &mut [u32], vals: &mut [f64], srcs: &mut [u32]) {
    let len = cols.len();
    for i in 1..len {
        let c = cols[i];
        let v = vals[i];
        let s = srcs[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > c {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            srcs[j] = srcs[j - 1];
            j -= 1;
        }
        cols[j] = c;
        vals[j] = v;
        srcs[j] = s;
    }
}

/// Greedy distance-1 graph coloring for a symmetric CSR matrix.
///
/// Returns `(perm, inv_perm, color_offsets)` where `perm[old] = new`, `inv_perm[new] = old`,
/// and color `c` occupies contiguous rows `color_offsets[c]..color_offsets[c + 1]`.
fn greedy_color(a: &SymCsr) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
    let n = a.n;
    let mut color = vec![u32::MAX; n];
    let mut used = Vec::<u32>::new();
    let mut num_colors = 0usize;
    for i in 0..n {
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        let stamp = (i as u32) + 1;
        for k in s..e {
            let c = color[a.col_idx[k] as usize];
            if c != u32::MAX {
                let ci = c as usize;
                if ci >= used.len() {
                    used.resize(ci + 1, 0);
                }
                used[ci] = stamp;
            }
        }
        let mut chosen = 0usize;
        while chosen < used.len() && used[chosen] == stamp {
            chosen += 1;
        }
        if chosen >= used.len() {
            used.push(0);
        }
        color[i] = chosen as u32;
        if chosen + 1 > num_colors {
            num_colors = chosen + 1;
        }
    }
    let mut counts = vec![0usize; num_colors];
    for &c in &color {
        counts[c as usize] += 1;
    }
    let mut color_offsets = Vec::with_capacity(num_colors + 1);
    color_offsets.push(0);
    for &cnt in &counts {
        color_offsets.push(color_offsets.last().unwrap() + cnt);
    }
    let mut cursor = color_offsets[..num_colors].to_vec();
    let mut perm = vec![0u32; n];
    let mut inv_perm = vec![0u32; n];
    for (old_i, &c) in color.iter().enumerate() {
        let new_i = cursor[c as usize];
        cursor[c as usize] += 1;
        perm[old_i] = new_i as u32;
        inv_perm[new_i] = old_i as u32;
    }
    #[cfg(debug_assertions)]
    {
        for i in 0..n {
            let s = a.row_ptr[i] as usize;
            let e = a.row_ptr[i + 1] as usize;
            for k in s..e {
                debug_assert_ne!(
                    color[i], color[a.col_idx[k] as usize],
                    "adjacent nodes share a color"
                );
            }
        }
    }
    (perm, inv_perm, color_offsets)
}

/// Single pass of Notay (2010) pairwise aggregation with two-sided strong negative coupling.
///
/// - Truly isolated rows (zero off-diagonals, e.g. dry cells) receive `UNAGGREGATED` and are
///   solved exactly by the fine-level smoother without occupying coarse unknowns.
/// - Two-sided strong coupling `-a_ij >= beta * max(max_neg[i], max_neg[j])` keeps high-contrast
///   channel, sliver, floodplain, and fringe zones cleanly separated (preventing a weak floodplain
///   or fringe cell from stealing a strong channel/sliver cell across $10^5\times$ jumps).
fn pairwise_aggregate(a: &SymCsr, beta: f64) -> (Vec<u32>, usize) {
    let n = a.n;
    let mut agg = vec![u32::MAX; n];
    let mut max_neg = vec![0.0f64; n];
    let mut active = vec![false; n];

    for i in 0..n {
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        if s == e {
            continue;
        }
        let mut mx = 0.0f64;
        let mut has_nz = false;
        for &v in &a.off_val[s..e] {
            if v != 0.0 {
                has_nz = true;
                let neg = -v;
                if neg > mx {
                    mx = neg;
                }
            }
        }
        if !has_nz {
            continue;
        }
        active[i] = true;
        max_neg[i] = mx;
    }

    let mut dep_count = vec![0u32; n];
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        for k in s..e {
            let neg = -a.off_val[k];
            if neg > 0.0 {
                let j = a.col_idx[k] as usize;
                if active[j] && neg >= beta * max_neg[i].max(max_neg[j]) {
                    dep_count[j] = dep_count[j].saturating_add(1);
                }
            }
        }
    }

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); MAX_BUCKET + 1];
    for i in 0..n {
        if active[i] {
            let b = (dep_count[i] as usize).min(MAX_BUCKET);
            buckets[b].push(i as u32);
        }
    }

    let mut next_agg = 0u32;
    let mut min_b = 0usize;
    loop {
        while min_b <= MAX_BUCKET && buckets[min_b].is_empty() {
            min_b += 1;
        }
        if min_b > MAX_BUCKET {
            break;
        }
        let i = buckets[min_b].pop().unwrap() as usize;
        if agg[i] != u32::MAX {
            continue;
        }
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;

        let mut best: Option<(usize, f64)> = None;
        for k in s..e {
            let neg = -a.off_val[k];
            if neg <= 0.0 {
                continue;
            }
            let j = a.col_idx[k] as usize;
            if !active[j] || agg[j] != u32::MAX {
                continue;
            }
            if neg >= beta * max_neg[i].max(max_neg[j]) && best.is_none_or(|(_, bw)| neg > bw) {
                best = Some((j, neg));
            }
        }

        let partner = best.map(|(j, _)| j);
        let id = next_agg;
        next_agg += 1;
        agg[i] = id;
        if let Some(j) = partner {
            agg[j] = id;
        }

        let update_nbrs = |u: usize,
                           dep_count: &mut [u32],
                           buckets: &mut [Vec<u32>],
                           min_b: &mut usize,
                           agg: &[u32]| {
            let su = a.row_ptr[u] as usize;
            let eu = a.row_ptr[u + 1] as usize;
            for k in su..eu {
                let neg = -a.off_val[k];
                if neg > 0.0 {
                    let v = a.col_idx[k] as usize;
                    if active[v]
                        && agg[v] == u32::MAX
                        && dep_count[v] > 0
                        && neg >= beta * max_neg[u].max(max_neg[v])
                    {
                        dep_count[v] -= 1;
                        let b = (dep_count[v] as usize).min(MAX_BUCKET);
                        buckets[b].push(v as u32);
                        if b < *min_b {
                            *min_b = b;
                        }
                    }
                }
            }
        };
        update_nbrs(i, &mut dep_count, &mut buckets, &mut min_b, &agg);
        if let Some(j) = partner {
            update_nbrs(j, &mut dep_count, &mut buckets, &mut min_b, &agg);
        }
    }

    (agg, next_agg as usize)
}

/// Exact boolean Galerkin coarse matrix $A_c = P^T A P$ in $O(\text{nnz}(A))$ using Gustavson
/// marker accumulation (zero hash maps).
fn galerkin_coarsen(a: &SymCsr, agg: &[u32], n_c: usize) -> Result<SymCsr, SolverError> {
    let n_f = a.n;
    // Build CSR of aggregates -> fine nodes.
    let mut agg_count = vec![0u32; n_c];
    for &id in agg {
        if id != UNAGGREGATED {
            agg_count[id as usize] += 1;
        }
    }
    let mut agg_ptr = Vec::with_capacity(n_c + 1);
    let mut total_mapped = 0u32;
    agg_ptr.push(0u32);
    for &cnt in &agg_count {
        total_mapped += cnt;
        agg_ptr.push(total_mapped);
    }
    let mut agg_nodes = vec![0u32; total_mapped as usize];
    let mut cursor = agg_ptr[..n_c].to_vec();
    for (i, &id) in agg.iter().enumerate().take(n_f) {
        if id != UNAGGREGATED {
            let pos = cursor[id as usize] as usize;
            agg_nodes[pos] = i as u32;
            cursor[id as usize] += 1;
        }
    }

    let mut diag = Vec::with_capacity(n_c);
    let mut inv_diag = Vec::with_capacity(n_c);
    let mut row_ptr = Vec::with_capacity(n_c + 1);
    let mut diag_split = Vec::with_capacity(n_c);
    let mut col_idx = Vec::with_capacity(a.col_idx.len() / 2 + n_c);
    let mut off_val = Vec::with_capacity(a.off_val.len() / 2 + n_c);
    row_ptr.push(0u32);

    let mut marker = vec![u32::MAX; n_c];
    let mut slot = vec![0u32; n_c];

    for big_i in 0..n_c {
        let row_start = col_idx.len();
        let mut diag_sum = 0.0f64;
        let a_start = agg_ptr[big_i] as usize;
        let a_end = agg_ptr[big_i + 1] as usize;
        for &node_u32 in &agg_nodes[a_start..a_end] {
            let i = node_u32 as usize;
            diag_sum += a.diag[i];
            let s = a.row_ptr[i] as usize;
            let e = a.row_ptr[i + 1] as usize;
            for k in s..e {
                let j = a.col_idx[k] as usize;
                let big_j = agg[j];
                if big_j == UNAGGREGATED {
                    continue;
                }
                let val = a.off_val[k];
                let bj = big_j as usize;
                if bj == big_i {
                    // Internal edge: both (i, j) and (j, i) are summed cleanly into diagonal.
                    diag_sum += val;
                } else if marker[bj] != big_i as u32 {
                    marker[bj] = big_i as u32;
                    slot[bj] = col_idx.len() as u32;
                    col_idx.push(big_j);
                    off_val.push(val);
                } else {
                    off_val[slot[bj] as usize] += val;
                }
            }
        }
        // Keep all touched coarse off-diagonal slots (no zero compaction) so frozen-P Galerkin
        // value refresh across timesteps always has a guaranteed slot for every fine edge.
        let write = col_idx.len();
        sort_row_slice(
            &mut col_idx[row_start..write],
            &mut off_val[row_start..write],
        );
        let split_rel = col_idx[row_start..write].partition_point(|&c| (c as usize) < big_i);
        diag_split.push((row_start + split_rel) as u32);
        let ptr = u32::try_from(write)
            .map_err(|_| SolverError::Pattern("coarse AMG nnz exceeds u32::MAX".into()))?;
        row_ptr.push(ptr);

        if !diag_sum.is_finite() || diag_sum <= 0.0 {
            return Err(SolverError::Backend(format!(
                "non-positive coarse Galerkin diagonal {diag_sum} at aggregate {big_i}"
            )));
        }
        diag.push(diag_sum);
        inv_diag.push(1.0 / diag_sum);
    }

    Ok(SymCsr {
        n: n_c,
        diag,
        inv_diag,
        row_ptr,
        diag_split,
        col_idx,
        off_val,
    })
}

/// Build a compact fine-off-diagonal -> coarse-slot mapping so frozen-$\mathbf{P}$ Galerkin
/// value refresh updates $A_{l+1} = P_l^T A_l P_l$ in pure $O(\text{nnz})$ arithmetic with zero
/// hash maps or allocations.
fn build_off_to_coarse_map(fine: &SymCsr, coarse: &SymCsr, agg: &[u32]) -> Vec<u32> {
    let mut map = vec![SLOT_SKIP; fine.off_val.len()];
    for (i, &big_i) in agg.iter().enumerate().take(fine.n) {
        if big_i == UNAGGREGATED {
            continue;
        }
        let bi = big_i as usize;
        let c_start = coarse.row_ptr[bi] as usize;
        let c_end = coarse.row_ptr[bi + 1] as usize;
        let c_cols = &coarse.col_idx[c_start..c_end];
        let f_start = fine.row_ptr[i] as usize;
        let f_end = fine.row_ptr[i + 1] as usize;
        for (&col, slot) in fine.col_idx[f_start..f_end]
            .iter()
            .zip(&mut map[f_start..f_end])
        {
            let big_j = agg[col as usize];
            if big_j == UNAGGREGATED {
                continue;
            }
            if big_j == big_i {
                *slot = SLOT_DIAG;
            } else if let Ok(rel) = c_cols.binary_search(&big_j) {
                *slot = (c_start + rel) as u32;
            }
        }
    }
    map
}

/// Compose two boolean aggregation maps `agg_out[i] = agg2[agg1[i]]`.
fn compose_agg(agg1: &[u32], agg2: &[u32]) -> Vec<u32> {
    agg1.iter()
        .map(|&id| {
            if id == UNAGGREGATED {
                UNAGGREGATED
            } else {
                agg2[id as usize]
            }
        })
        .collect()
}

/// Dense lower-triangular Cholesky ($A = L L^T$) for the coarsest level ($n \le 256$).
struct DenseCholesky {
    n: usize,
    /// Full row-major dense copy of $A_L$ (kept so diagonal-only refresh updates in $O(n_L)$).
    a: Vec<f64>,
    /// Lower-triangular Cholesky factor $L$ (row-major `n * n`).
    l: Vec<f64>,
    /// Whether this coarsest solve is level 0 (strict SPD pivot error) vs a coarse Galerkin level.
    is_fine_level: bool,
}

impl DenseCholesky {
    fn from_sym_csr(mat: &SymCsr, is_fine_level: bool) -> Result<Self, SolverError> {
        let n = mat.n;
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            a[i * n + i] = mat.diag[i];
            let s = mat.row_ptr[i] as usize;
            let e = mat.row_ptr[i + 1] as usize;
            for k in s..e {
                let j = mat.col_idx[k] as usize;
                a[i * n + j] = mat.off_val[k];
            }
        }
        let mut chol = Self {
            n,
            a,
            l: vec![0.0; n * n],
            is_fine_level,
        };
        chol.factorize()?;
        Ok(chol)
    }

    fn update_diag_and_factorize(&mut self, delta: &[f64]) -> Result<(), SolverError> {
        let n = self.n;
        for (i, &dd) in delta.iter().enumerate().take(n) {
            self.a[i * n + i] += dd;
        }
        self.factorize()
    }

    fn update_from_sym_csr(&mut self, mat: &SymCsr) -> Result<(), SolverError> {
        let n = self.n;
        self.a.fill(0.0);
        for i in 0..n {
            self.a[i * n + i] = mat.diag[i];
            let s = mat.row_ptr[i] as usize;
            let e = mat.row_ptr[i + 1] as usize;
            for k in s..e {
                let j = mat.col_idx[k] as usize;
                self.a[i * n + j] = mat.off_val[k];
            }
        }
        self.factorize()
    }

    fn factorize(&mut self) -> Result<(), SolverError> {
        let n = self.n;
        self.l.fill(0.0);
        for j in 0..n {
            let mut s = self.a[j * n + j];
            let row_j = j * n;
            for k in 0..j {
                let ljk = self.l[row_j + k];
                s -= ljk * ljk;
            }
            if !s.is_finite() || s <= 0.0 {
                if self.is_fine_level {
                    return Err(SolverError::ZeroPivot { row: j });
                }
                // Guard against tiny floating-point roundoff on ultra-high-contrast coarse levels.
                s = (1e-15 * self.a[j * n + j].abs()).max(1e-30);
            }
            let ljj = s.sqrt();
            self.l[row_j + j] = ljj;
            let inv_ljj = 1.0 / ljj;
            for i in (j + 1)..n {
                let row_i = i * n;
                let mut sum = self.a[row_i + j];
                for k in 0..j {
                    sum -= self.l[row_i + k] * self.l[row_j + k];
                }
                self.l[row_i + j] = sum * inv_ljj;
            }
        }
        Ok(())
    }

    fn solve(&self, rhs: &[f64], x: &mut [f64]) {
        let n = self.n;
        // Forward substitution: L y = rhs
        for i in 0..n {
            let row_i = i * n;
            let mut sum = rhs[i];
            for (k, &xk) in x.iter().enumerate().take(i) {
                sum -= self.l[row_i + k] * xk;
            }
            x[i] = sum / self.l[row_i + i];
        }
        // Backward substitution: L^T x = y
        for i in (0..n).rev() {
            let mut sum = x[i];
            for (k, &xk) in x.iter().enumerate().take(n).skip(i + 1) {
                sum -= self.l[k * n + i] * xk;
            }
            x[i] = sum / self.l[i * n + i];
        }
    }
}

/// One level of the AMG hierarchy, along with pre-allocated cycle scratch vectors.
struct AmgLevel {
    a: SymCsr,
    /// Mapping from fine row `i` on this level to coarse row `I` on `level + 1` (`UNAGGREGATED`
    /// for isolated rows). Empty on the coarsest level.
    agg: Vec<u32>,
    /// Mapping from fine `a.off_val[k]` to coarse `off_val` slot (or `SLOT_DIAG` / `SLOT_SKIP`)
    /// for pure $O(\text{nnz})$ frozen-$\mathbf{P}$ Galerkin value refresh. Empty on coarsest level.
    off_to_coarse: Vec<u32>,
    /// Optional color block offsets when `threads > 1` and `a.n >= PAR_THRESHOLD`.
    color_offsets: Option<Vec<usize>>,
    /// Whether to apply a 2-step K-cycle when recursing into `level + 1` (false => V-cycle).
    use_kcycle: bool,
    // Pre-allocated cycle scratch vectors (length `a.n`).
    b: Vec<f64>,
    x: Vec<f64>,
    r: Vec<f64>,
    // K-cycle Krylov scratch vectors on this level (used by parent level `l - 1`).
    c1: Vec<f64>,
    v1: Vec<f64>,
    t_tilde: Vec<f64>,
    c2: Vec<f64>,
    v2: Vec<f64>,
    // Scratch vector for O(N) diagonal refresh.
    diag_delta: Vec<f64>,
}

impl AmgLevel {
    fn new(
        a: SymCsr,
        agg: Vec<u32>,
        off_to_coarse: Vec<u32>,
        color_offsets: Option<Vec<usize>>,
        use_kcycle: bool,
    ) -> Self {
        let n = a.n;
        Self {
            a,
            agg,
            off_to_coarse,
            color_offsets,
            use_kcycle,
            b: vec![0.0; n],
            x: vec![0.0; n],
            r: vec![0.0; n],
            c1: vec![0.0; n],
            v1: vec![0.0; n],
            t_tilde: vec![0.0; n],
            c2: vec![0.0; n],
            v2: vec![0.0; n],
            diag_delta: vec![0.0; n],
        }
    }
}

/// Outcome of attempting an in-place AMG hierarchy refresh (Tier-1 Galerkin or Tier-2 diagonal-only).
enum RefreshOutcome {
    Refreshed,
    NeedsRebuild,
}

/// Outer Flexible CG workspace (length `n`, zero allocations during `solve`).
struct FcgWorkspace {
    b_perm: Vec<f64>,
    x_perm: Vec<f64>,
    r: Vec<f64>,
    w: Vec<f64>,
    /// Cyclic window of recent search directions `d_j`, `q_j = A d_j`, and `delta_j = d_j^T q_j`.
    d_hist: Vec<Vec<f64>>,
    q_hist: Vec<Vec<f64>>,
    delta_hist: Vec<f64>,
}

impl FcgWorkspace {
    fn new(n: usize, window: usize) -> Self {
        let m = window.max(1);
        Self {
            b_perm: vec![0.0; n],
            x_perm: vec![0.0; n],
            r: vec![0.0; n],
            w: vec![0.0; n],
            d_hist: (0..m).map(|_| vec![0.0; n]).collect(),
            q_hist: (0..m).map(|_| vec![0.0; n]).collect(),
            delta_hist: vec![0.0; m],
        }
    }
}

struct Hierarchy {
    levels: Vec<AmgLevel>,
    coarsest: Option<DenseCholesky>,
    /// Optional fine-level permutation (`perm[old_row] = new_row`, `inv_perm[new_row] = old_row`)
    /// when level 0 is colored.
    fine_perm: Option<Vec<u32>>,
    fine_inv_perm: Option<Vec<u32>>,
    /// Mapping from input upper-triangular CSR off-diagonal slots to `(slot_a, slot_b)` in
    /// `levels[0].a.off_val` (or `(UNMAPPED_UPPER, UNMAPPED_UPPER)` for diagonals/omitted zeros).
    upper_to_off: Vec<(u32, u32)>,
    operator_complexity: f64,
    threads: usize,
    fcg: FcgWorkspace,
}

impl Hierarchy {
    fn build(matrix: &CsrMatrix, opts: AmgOptions) -> Result<Self, SolverError> {
        let threads = opts.effective_threads();
        let (fine_raw, mut upper_to_off) = SymCsr::from_upper_mapped(matrix)?;
        let fine_nnz = fine_raw.nnz().max(1);

        // Optionally color-reorder fine level 0 for lock-free parallel SGS when `threads > 1`.
        let (mut cur_a, fine_perm, fine_inv_perm, mut cur_colors) =
            if threads > 1 && fine_raw.n >= PAR_THRESHOLD {
                let (perm, inv_perm, offsets) = greedy_color(&fine_raw);
                let (permuted, old_off_to_new) = fine_raw.permute_with_map(&perm, &inv_perm);
                for slot in &mut upper_to_off {
                    if slot.0 != UNMAPPED_UPPER {
                        slot.0 = old_off_to_new[slot.0 as usize];
                        slot.1 = old_off_to_new[slot.1 as usize];
                    }
                }
                (permuted, Some(perm), Some(inv_perm), Some(offsets))
            } else {
                (fine_raw, None, None, None)
            };

        let mut levels: Vec<AmgLevel> = Vec::new();
        let mut total_nnz: usize = 0;

        loop {
            total_nnz += cur_a.nnz();
            // Stop coarsening if small enough for direct dense Cholesky or max depth reached.
            if cur_a.n <= opts.coarsest_size || levels.len() + 1 >= MAX_LEVELS {
                let is_fine = levels.is_empty();
                let chol = if cur_a.n <= 2048 {
                    Some(DenseCholesky::from_sym_csr(&cur_a, is_fine)?)
                } else {
                    None
                };
                levels.push(AmgLevel::new(
                    cur_a,
                    Vec::new(),
                    Vec::new(),
                    cur_colors,
                    false,
                ));
                let operator_complexity = total_nnz as f64 / fine_nnz as f64;
                let n0 = levels[0].a.n;
                return Ok(Self {
                    levels,
                    coarsest: chol,
                    fine_perm,
                    fine_inv_perm,
                    upper_to_off,
                    operator_complexity,
                    threads,
                    fcg: FcgWorkspace::new(n0, opts.fcg_window),
                });
            }

            // Pass 1 of pairwise aggregation.
            let (agg1, n1) = pairwise_aggregate(&cur_a, opts.beta);
            if n1 == 0 {
                // Every row on this level is isolated (dry): exact fine-level solve, no coarse grid.
                levels.push(AmgLevel::new(cur_a, agg1, Vec::new(), cur_colors, false));
                let operator_complexity = total_nnz as f64 / fine_nnz as f64;
                let n0 = levels[0].a.n;
                return Ok(Self {
                    levels,
                    coarsest: None,
                    fine_perm,
                    fine_inv_perm,
                    upper_to_off,
                    operator_complexity,
                    threads,
                    fcg: FcgWorkspace::new(n0, opts.fcg_window),
                });
            }

            let mut a_next = galerkin_coarsen(&cur_a, &agg1, n1)?;
            let mut agg_total = agg1;

            // Pass 2 (double-pairwise) if Pass 1 is still above the coarsest threshold.
            if a_next.n > opts.coarsest_size {
                let (agg2, n2) = pairwise_aggregate(&a_next, opts.beta);
                if n2 > 0 && n2 < a_next.n {
                    let a2 = galerkin_coarsen(&a_next, &agg2, n2)?;
                    agg_total = compose_agg(&agg_total, &agg2);
                    a_next = a2;
                }
            }

            // Guard against coarsening stagnation (e.g., dense hub or disconnected tiny components).
            if a_next.n >= cur_a.n || (cur_a.n as f64) / (a_next.n as f64) < 1.15 {
                let is_fine = levels.is_empty();
                let chol = if cur_a.n <= 2048 {
                    Some(DenseCholesky::from_sym_csr(&cur_a, is_fine)?)
                } else {
                    None
                };
                levels.push(AmgLevel::new(
                    cur_a,
                    Vec::new(),
                    Vec::new(),
                    cur_colors,
                    false,
                ));
                let operator_complexity = total_nnz as f64 / fine_nnz as f64;
                let n0 = levels[0].a.n;
                return Ok(Self {
                    levels,
                    coarsest: chol,
                    fine_perm,
                    fine_inv_perm,
                    upper_to_off,
                    operator_complexity,
                    threads,
                    fcg: FcgWorkspace::new(n0, opts.fcg_window),
                });
            }

            // Optionally color-reorder the next level and compose the permutation into `agg_total`
            // so prolongation, restriction, and O(N) refresh need no extra indirection!
            let next_colors = if threads > 1 && a_next.n >= PAR_THRESHOLD {
                let (perm_next, inv_perm_next, offsets_next) = greedy_color(&a_next);
                a_next = a_next.permute(&perm_next, &inv_perm_next);
                for id in &mut agg_total {
                    if *id != UNAGGREGATED {
                        *id = perm_next[*id as usize];
                    }
                }
                Some(offsets_next)
            } else {
                None
            };

            let off_to_coarse = build_off_to_coarse_map(&cur_a, &a_next, &agg_total);
            let ratio = cur_a.n as f64 / a_next.n as f64;
            let use_kcycle = ratio >= MIN_KCYCLE_COARSENING;
            levels.push(AmgLevel::new(
                cur_a,
                agg_total,
                off_to_coarse,
                cur_colors,
                use_kcycle,
            ));
            cur_a = a_next;
            cur_colors = next_colors;
        }
    }

    /// Pure $O(\text{nnz})$ frozen-$\mathbf{P}$ Galerkin value refresh across timesteps when
    /// off-diagonals changed on the same sparsity pattern (no graph matching, no hash maps,
    /// zero allocations).
    ///
    /// Returns [`RefreshOutcome::NeedsRebuild`] if a previously exact-zero (dry) face became
    /// nonzero or if any coarse Galerkin diagonal becomes non-positive (`<= 0.0`).
    fn refresh_galerkin(&mut self, matrix: &CsrMatrix) -> Result<RefreshOutcome, SolverError> {
        let p = &matrix.pattern;
        let n0 = self.levels[0].a.n;

        // Step 1: Validate fine diagonals and verify no previously omitted exact-zero off-diagonal
        // became nonzero before mutating level 0.
        for oi in 0..n0 {
            let start = p.row_ptr[oi];
            let end = p.row_ptr[oi + 1];
            let d = matrix.values[start];
            if !d.is_finite() || d <= 0.0 {
                return Err(SolverError::ZeroPivot { row: oi });
            }
            for k in (start + 1)..end {
                if self.upper_to_off[k].0 == UNMAPPED_UPPER && matrix.values[k] != 0.0 {
                    return Ok(RefreshOutcome::NeedsRebuild);
                }
            }
        }

        // Update level-0 diagonal and off-diagonal values in-place.
        {
            let lvl0 = &mut self.levels[0];
            if let Some(perm) = &self.fine_perm {
                for (oi, &new_row) in perm.iter().enumerate() {
                    let ni = new_row as usize;
                    let start = p.row_ptr[oi];
                    let end = p.row_ptr[oi + 1];
                    let d = matrix.values[start];
                    lvl0.a.diag[ni] = d;
                    lvl0.a.inv_diag[ni] = 1.0 / d;
                    for k in (start + 1)..end {
                        let (sa, sb) = self.upper_to_off[k];
                        if sa != UNMAPPED_UPPER {
                            let v = matrix.values[k];
                            lvl0.a.off_val[sa as usize] = v;
                            lvl0.a.off_val[sb as usize] = v;
                        }
                    }
                }
            } else {
                for oi in 0..n0 {
                    let start = p.row_ptr[oi];
                    let end = p.row_ptr[oi + 1];
                    let d = matrix.values[start];
                    lvl0.a.diag[oi] = d;
                    lvl0.a.inv_diag[oi] = 1.0 / d;
                    for k in (start + 1)..end {
                        let (sa, sb) = self.upper_to_off[k];
                        if sa != UNMAPPED_UPPER {
                            let v = matrix.values[k];
                            lvl0.a.off_val[sa as usize] = v;
                            lvl0.a.off_val[sb as usize] = v;
                        }
                    }
                }
            }
        }

        // Step 2: Propagate exact FP64 Galerkin values A_{l+1} = P_l^T A_l P_l up all levels.
        let num_levels = self.levels.len();
        for l in 0..(num_levels - 1) {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &left[l];
            let coarse = &mut right[0];
            coarse.a.diag.fill(0.0);
            coarse.a.off_val.fill(0.0);
            let f_diag = &fine.a.diag;
            let f_rp = &fine.a.row_ptr;
            let f_off = &fine.a.off_val;
            let f_map = &fine.off_to_coarse;
            let c_diag = &mut coarse.a.diag;
            let c_off = &mut coarse.a.off_val;
            for (i, &big_i) in fine.agg.iter().enumerate().take(fine.a.n) {
                if big_i == UNAGGREGATED {
                    continue;
                }
                let mut d_add = f_diag[i];
                let s = f_rp[i] as usize;
                let e = f_rp[i + 1] as usize;
                for k in s..e {
                    let dst = f_map[k];
                    if dst == SLOT_DIAG {
                        d_add += f_off[k];
                    } else if dst != SLOT_SKIP {
                        c_off[dst as usize] += f_off[k];
                    }
                }
                c_diag[big_i as usize] += d_add;
            }
            for (d, inv_d) in coarse.a.diag.iter().zip(&mut coarse.a.inv_diag) {
                if !d.is_finite() || *d <= 0.0 {
                    return Ok(RefreshOutcome::NeedsRebuild);
                }
                *inv_d = 1.0 / *d;
            }
        }

        // Step 3: Re-factor only the tiny coarsest dense Cholesky matrix.
        if let Some(chol) = self.coarsest.as_mut() {
            chol.update_from_sym_csr(&self.levels[num_levels - 1].a)?;
        }
        Ok(RefreshOutcome::Refreshed)
    }

    /// $O(N)$ diagonal-only refresh when off-diagonals are bitwise unchanged.
    ///
    /// Propagates $\Delta D_c[I] = \sum_{i \in I} \Delta D_f[i]$ up the hierarchy and
    /// re-factorizes only the small coarsest dense Cholesky factor.
    ///
    /// Returns [`RefreshOutcome::NeedsRebuild`] if any coarse diagonal becomes non-positive
    /// (`<= 0.0`) or non-finite (e.g., due to catastrophic cancellation from incremental deltas),
    /// matching Tier-1 [`Self::refresh_galerkin`].
    fn refresh_diagonals(&mut self, matrix: &CsrMatrix) -> Result<RefreshOutcome, SolverError> {
        let p = &matrix.pattern;
        let n0 = self.levels[0].a.n;
        // Step 1: Compute level-0 diagonal delta and update level-0 diag / inv_diag.
        {
            let lvl0 = &mut self.levels[0];
            if let Some(inv_perm) = &self.fine_inv_perm {
                for (new_i, &old_i) in inv_perm.iter().enumerate() {
                    let oi = old_i as usize;
                    let new_d = matrix.values[p.row_ptr[oi]];
                    if !new_d.is_finite() || new_d <= 0.0 {
                        return Err(SolverError::ZeroPivot { row: oi });
                    }
                    let delta = new_d - lvl0.a.diag[new_i];
                    lvl0.diag_delta[new_i] = delta;
                    lvl0.a.diag[new_i] = new_d;
                    lvl0.a.inv_diag[new_i] = 1.0 / new_d;
                }
            } else {
                for i in 0..n0 {
                    let new_d = matrix.values[p.row_ptr[i]];
                    if !new_d.is_finite() || new_d <= 0.0 {
                        return Err(SolverError::ZeroPivot { row: i });
                    }
                    let delta = new_d - lvl0.a.diag[i];
                    lvl0.diag_delta[i] = delta;
                    lvl0.a.diag[i] = new_d;
                    lvl0.a.inv_diag[i] = 1.0 / new_d;
                }
            }
        }
        // Step 2: Propagate diagonal deltas up all coarse levels.
        let num_levels = self.levels.len();
        for l in 0..(num_levels - 1) {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &left[l];
            let coarse = &mut right[0];
            coarse.diag_delta.fill(0.0);
            for (&id, &dd) in fine.agg.iter().zip(&fine.diag_delta) {
                if id != UNAGGREGATED {
                    coarse.diag_delta[id as usize] += dd;
                }
            }
            for i in 0..coarse.a.n {
                let new_d = coarse.a.diag[i] + coarse.diag_delta[i];
                if !new_d.is_finite() || new_d <= 0.0 {
                    return Ok(RefreshOutcome::NeedsRebuild);
                }
                coarse.a.diag[i] = new_d;
                coarse.a.inv_diag[i] = 1.0 / new_d;
            }
        }
        // Step 3: Update coarsest dense Cholesky diagonal and re-factorize.
        if let Some(chol) = self.coarsest.as_mut() {
            let last_delta = &self.levels[num_levels - 1].diag_delta;
            chol.update_diag_and_factorize(last_delta)?;
        }
        Ok(RefreshOutcome::Refreshed)
    }

    /// Recursive Notay–Vassilevski (2008) K-cycle preconditioner: computes `levels[lvl].x` from
    /// `levels[lvl].b`.
    fn kcycle(&mut self, lvl: usize) {
        let last = self.levels.len() - 1;
        let threads = self.threads;

        if lvl == last {
            let level = &mut self.levels[lvl];
            if let Some(chol) = &self.coarsest {
                chol.solve(&level.b, &mut level.x);
            } else {
                // Fallback when coarsest level has no dense factor (e.g., all-isolated or stalled > 2048).
                if let Some(ref offsets) = level.color_offsets {
                    level.a.pre_sgs_and_residual_colored(
                        &level.b,
                        &mut level.x,
                        &mut level.r,
                        offsets,
                        threads,
                    );
                } else {
                    level.a.forward_gs_zero_seq(&level.b, &mut level.x);
                    level.a.backward_gs_seq(&level.b, &mut level.x);
                }
            }
            return;
        }

        // 1. Pre-smooth from x = 0: 1 full Symmetric Gauss-Seidel (SGS) sweep (forward + backward).
        // 2. Compute exact residual r = b - A x.
        // 3. Restrict r into levels[lvl + 1].b.
        let use_kcycle = self.levels[lvl].use_kcycle;
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &mut left[lvl];
            let coarse = &mut right[0];
            if let Some(ref offsets) = fine.color_offsets {
                fine.a.pre_sgs_and_residual_colored(
                    &fine.b,
                    &mut fine.x,
                    &mut fine.r,
                    offsets,
                    threads,
                );
            } else {
                fine.a.forward_gs_zero_seq(&fine.b, &mut fine.x);
                fine.a.backward_gs_seq(&fine.b, &mut fine.x);
                fine.a.residual(&fine.b, &fine.x, &mut fine.r, 1);
            }
            coarse.b.fill(0.0);
            for (&id, &ri) in fine.agg.iter().zip(&fine.r) {
                if id != UNAGGREGATED {
                    coarse.b[id as usize] += ri;
                }
            }
        }

        // 4. Coarse-grid correction: direct solve at coarsest level, V-cycle if coarsening ratio
        //    is low, or 2-step Notay–Vassilevski K-cycle otherwise.
        if lvl + 1 == last || !use_kcycle {
            self.kcycle(lvl + 1);
        } else {
            // Step 1: c1 = B_{l+1}(b_c)
            self.kcycle(lvl + 1);
            let early_exit = {
                let c_lvl = &mut self.levels[lvl + 1];
                c_lvl.c1.copy_from_slice(&c_lvl.x);
                c_lvl.a.spmv(&c_lvl.c1, &mut c_lvl.v1, threads);
                let rho1 = dot(&c_lvl.c1, &c_lvl.v1);
                let alpha1 = dot(&c_lvl.c1, &c_lvl.b);
                if !rho1.is_finite() || rho1 <= 0.0 || !alpha1.is_finite() {
                    true
                } else {
                    // Use D^{-1}-weighted norm for early-exit check so 10^10x channel/fringe
                    // contrast cannot mask slow convergence in low-conductance regions!
                    let scale = alpha1 / rho1;
                    let mut norm_b_sq = 0.0;
                    let mut norm_t_sq = 0.0;
                    for i in 0..c_lvl.a.n {
                        let bi = c_lvl.b[i];
                        let ti = bi - scale * c_lvl.v1[i];
                        c_lvl.t_tilde[i] = ti;
                        let inv_d = c_lvl.a.inv_diag[i];
                        norm_b_sq += (bi * bi) * inv_d;
                        norm_t_sq += (ti * ti) * inv_d;
                    }
                    if norm_t_sq <= (KCYCLE_T * KCYCLE_T) * norm_b_sq {
                        for (xi, &c1i) in c_lvl.x.iter_mut().zip(&c_lvl.c1) {
                            *xi = scale * c1i;
                        }
                        true
                    } else {
                        std::mem::swap(&mut c_lvl.b, &mut c_lvl.t_tilde);
                        false
                    }
                }
            };

            if !early_exit {
                // Step 2: c2 = B_{l+1}(t_tilde)
                self.kcycle(lvl + 1);
                let c_lvl = &mut self.levels[lvl + 1];
                std::mem::swap(&mut c_lvl.b, &mut c_lvl.t_tilde);
                c_lvl.c2.copy_from_slice(&c_lvl.x);
                c_lvl.a.spmv(&c_lvl.c2, &mut c_lvl.v2, threads);

                let rho1 = dot(&c_lvl.c1, &c_lvl.v1);
                let alpha1 = dot(&c_lvl.c1, &c_lvl.b);
                let gamma = dot(&c_lvl.c2, &c_lvl.v1);
                let beta = dot(&c_lvl.c2, &c_lvl.v2);
                let alpha2 = dot(&c_lvl.c2, &c_lvl.t_tilde);
                let denom = beta - (gamma * gamma) / rho1;
                if denom > 1e-30 * beta.abs() && denom.is_finite() {
                    let tau2 = alpha2 / denom;
                    let tau1 = (alpha1 - gamma * tau2) / rho1;
                    for i in 0..c_lvl.a.n {
                        c_lvl.x[i] = tau1 * c_lvl.c1[i] + tau2 * c_lvl.c2[i];
                    }
                } else {
                    let scale = alpha1 / rho1;
                    for (xi, &c1i) in c_lvl.x.iter_mut().zip(&c_lvl.c1) {
                        *xi = scale * c1i;
                    }
                }
            }
        }

        // 5. Prolongate coarse correction: x_f += P x_c.
        // 6. Post-smooth: 1 full Symmetric Gauss-Seidel (SGS) sweep (forward + backward, exact
        //    transpose of pre-smooth).
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &mut left[lvl];
            let coarse = &right[0];
            for (xi, &id) in fine.x.iter_mut().zip(&fine.agg) {
                if id != UNAGGREGATED {
                    *xi += coarse.x[id as usize];
                }
            }
            if let Some(ref offsets) = fine.color_offsets {
                fine.a
                    .post_sgs_colored(&fine.b, &mut fine.x, offsets, threads);
            } else {
                fine.a.forward_gs_seq(&fine.b, &mut fine.x);
                fine.a.backward_gs_seq(&fine.b, &mut fine.x);
            }
        }
    }

    /// Solve `A x = rhs` via outer Flexible CG (`FCG(m_max)`) preconditioned by the K-cycle.
    /// Returns `(iterations, final_relative_residual)`.
    fn solve_fcg(
        &mut self,
        rhs: &[f64],
        x_out: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> Result<(usize, f64), SolverError> {
        let n = self.levels[0].a.n;

        // Direct solve fast path when level 0 itself is solved by dense Cholesky (`n <= coarsest_size`).
        if self.levels.len() == 1
            && let Some(chol) = &self.coarsest
        {
            if let Some(inv_perm) = &self.fine_inv_perm {
                for (p, &oi) in inv_perm.iter().enumerate() {
                    self.fcg.b_perm[p] = rhs[oi as usize];
                }
                chol.solve(&self.fcg.b_perm, &mut self.fcg.x_perm);
                for (p, &oi) in inv_perm.iter().enumerate() {
                    x_out[oi as usize] = self.fcg.x_perm[p];
                }
            } else {
                chol.solve(rhs, x_out);
            }
            return Ok((0, 0.0));
        }

        // Gather RHS into permuted order (if fine level 0 was color-permuted) and compute ||b||_2.
        let b_norm = if let Some(inv_perm) = &self.fine_inv_perm {
            let mut sum = 0.0;
            for (p, &oi) in inv_perm.iter().enumerate() {
                let v = rhs[oi as usize];
                self.fcg.b_perm[p] = v;
                self.fcg.r[p] = v;
                sum += v * v;
            }
            sum.sqrt()
        } else {
            let mut sum = 0.0;
            for (r_slot, &v) in self.fcg.r.iter_mut().zip(rhs.iter()).take(n) {
                *r_slot = v;
                sum += v * v;
            }
            sum.sqrt()
        };

        if !b_norm.is_finite() {
            return Err(SolverError::Backend(
                "AMG right-hand side contains a non-finite value".into(),
            ));
        }
        if b_norm == 0.0 {
            x_out.fill(0.0);
            return Ok((0, 0.0));
        }

        self.fcg.x_perm.fill(0.0);
        let target_norm = tol * b_norm;
        let window = self.fcg.d_hist.len();
        let threads = self.threads;

        let mut iters = 0usize;
        let mut hist_count = 0usize;
        let mut rel_res = 1.0f64;

        for k in 0..max_iters {
            iters = k + 1;
            // w = B_AGMG(r)
            self.levels[0].b.copy_from_slice(&self.fcg.r);
            self.kcycle(0);
            self.fcg.w.copy_from_slice(&self.levels[0].x);

            // Orthogonalize d_k against up to `window` previous search directions.
            let slot = k % window;
            let num_prev = hist_count.min(window);
            // First compute projections against existing slots before overwriting `slot`.
            let mut coeffs = [0.0f64; 8];
            let effective_prev = num_prev.min(coeffs.len());
            for (j, coeff) in coeffs.iter_mut().enumerate().take(effective_prev) {
                let prev_slot = (k + window - 1 - j) % window;
                let denom = self.fcg.delta_hist[prev_slot];
                if denom > 0.0 {
                    *coeff = dot(&self.fcg.w, &self.fcg.q_hist[prev_slot]) / denom;
                }
            }

            // Copy w into d_new (stored in `d_hist[slot]`, after computing coeffs against other slots).
            // Note: when `num_prev == window`, `prev_slot` for `j == window - 1` equals `slot`,
            // so we accumulate into `w` first and then swap/copy into `d_hist[slot]`!
            for (j, &c) in coeffs.iter().enumerate().take(effective_prev) {
                if c != 0.0 {
                    let prev_slot = (k + window - 1 - j) % window;
                    let d_prev = &self.fcg.d_hist[prev_slot];
                    for (wi, &di) in self.fcg.w.iter_mut().zip(d_prev) {
                        *wi -= c * di;
                    }
                }
            }
            self.fcg.d_hist[slot].copy_from_slice(&self.fcg.w);

            // q_k = A * d_k
            self.levels[0]
                .a
                .spmv(&self.fcg.d_hist[slot], &mut self.fcg.q_hist[slot], threads);
            let delta = dot(&self.fcg.d_hist[slot], &self.fcg.q_hist[slot]);
            let gamma = dot(&self.fcg.d_hist[slot], &self.fcg.r);

            if !delta.is_finite() || delta <= 0.0 || !gamma.is_finite() {
                break;
            }
            self.fcg.delta_hist[slot] = delta;
            hist_count += 1;

            let alpha = gamma / delta;
            let d_cur = &self.fcg.d_hist[slot];
            let q_cur = &self.fcg.q_hist[slot];
            let mut r_norm_sq = 0.0;
            for i in 0..n {
                self.fcg.x_perm[i] += alpha * d_cur[i];
                let ri = self.fcg.r[i] - alpha * q_cur[i];
                self.fcg.r[i] = ri;
                r_norm_sq += ri * ri;
            }
            let r_norm = r_norm_sq.sqrt();
            rel_res = r_norm / b_norm;

            if r_norm <= target_norm {
                // Verify true residual when many iterations elapsed (guards against drift at kappa > 1e10).
                if iters >= 12 {
                    self.levels[0]
                        .a
                        .spmv(&self.fcg.x_perm, &mut self.fcg.w, threads);
                    let mut true_sq = 0.0;
                    if self.fine_inv_perm.is_some() {
                        for i in 0..n {
                            let ri = self.fcg.b_perm[i] - self.fcg.w[i];
                            self.fcg.r[i] = ri;
                            true_sq += ri * ri;
                        }
                    } else {
                        for ((r_slot, &bi), &wi) in self
                            .fcg
                            .r
                            .iter_mut()
                            .zip(rhs.iter())
                            .zip(&self.fcg.w)
                            .take(n)
                        {
                            let ri = bi - wi;
                            *r_slot = ri;
                            true_sq += ri * ri;
                        }
                    }
                    let true_norm = true_sq.sqrt();
                    rel_res = true_norm / b_norm;
                    if true_norm <= target_norm {
                        break;
                    }
                    // Restart FCG orthogonalization window cleanly from the exact residual.
                    hist_count = 0;
                } else {
                    break;
                }
            }
        }

        // Scatter solution back to caller order.
        if let Some(inv_perm) = &self.fine_inv_perm {
            for (p, &oi) in inv_perm.iter().enumerate() {
                let v = self.fcg.x_perm[p];
                if !v.is_finite() {
                    return Err(SolverError::Backend(format!(
                        "AMG produced non-finite solution at row {oi}"
                    )));
                }
                x_out[oi as usize] = v;
            }
        } else {
            for (i, (&v, dst)) in self.fcg.x_perm.iter().zip(x_out.iter_mut()).enumerate() {
                if !v.is_finite() {
                    return Err(SolverError::Backend(format!(
                        "AMG produced non-finite solution at row {i}"
                    )));
                }
                *dst = v;
            }
        }
        Ok((iters, rel_res))
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let n = a.len();
    let chunks = n / 4 * 4;
    let mut i = 0;
    while i < chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tail = (s0 + s2) + (s1 + s3);
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    tail
}

/// Checks whether all off-diagonal entries of `values` are bitwise equal to `prev`.
fn off_diagonals_bitwise_equal(pattern: &CsrPattern, prev: &[f64], values: &[f64]) -> bool {
    if prev.len() != values.len() {
        return false;
    }
    for i in 0..pattern.n {
        let s = pattern.row_ptr[i] + 1;
        let e = pattern.row_ptr[i + 1];
        for k in s..e {
            if prev[k].to_bits() != values[k].to_bits() {
                return false;
            }
        }
    }
    true
}

/// Pure-Rust double-pairwise aggregation AMG-FCG solver for upper-triangular SPD CSR matrices.
#[derive(Default)]
pub struct AmgSpdSolver {
    custom_options: Option<AmgOptions>,
    pattern: Option<CsrPattern>,
    hierarchy: Option<Hierarchy>,
    last_values: Vec<f64>,
    factored: bool,
    last_factor_was_galerkin: bool,
    last_iterations: usize,
    last_relative_residual: f64,
    steps_since_rebuild: usize,
    base_iters: Option<usize>,
    full_builds: u64,
    galerkin_refreshes: u64,
    diag_refreshes: u64,
    skipped_factors: u64,
}

impl AmgSpdSolver {
    /// Construct a solver with explicit [`AmgOptions`].
    pub fn with_options(options: AmgOptions) -> Self {
        Self {
            custom_options: Some(options),
            ..Self::default()
        }
    }

    fn active_options(&self) -> AmgOptions {
        self.custom_options.unwrap_or_else(|| *options())
    }

    /// Operator complexity $C_{\text{op}} = \frac{\sum_\ell \text{nnz}(A_\ell)}{\text{nnz}(A_0)}$
    /// of the current AMG hierarchy (`0.0` before `factor`).
    pub fn operator_complexity(&self) -> f64 {
        self.hierarchy
            .as_ref()
            .map_or(0.0, |h| h.operator_complexity)
    }

    /// Number of levels in the current AMG hierarchy (`0` before `factor`).
    pub fn num_levels(&self) -> usize {
        self.hierarchy.as_ref().map_or(0, |h| h.levels.len())
    }

    /// Outer FCG iteration count of the most recent [`LinearSolver::solve`] call.
    pub fn last_iterations(&self) -> usize {
        self.last_iterations
    }

    /// Final relative residual $\|b - A x\|_2 / \|b\|_2$ of the most recent solve.
    pub fn last_relative_residual(&self) -> f64 {
        self.last_relative_residual
    }

    /// Number of full AMG hierarchy builds performed by this solver instance.
    pub fn full_builds(&self) -> u64 {
        self.full_builds
    }

    /// Alias for [`Self::full_builds`]: number of full aggregation rebuilds performed.
    pub fn full_rebuilds(&self) -> u64 {
        self.full_builds
    }

    /// Number of $O(\text{nnz})$ frozen-$\mathbf{P}$ Galerkin value refreshes performed.
    pub fn galerkin_refreshes(&self) -> u64 {
        self.galerkin_refreshes
    }

    /// Number of $O(N)$ diagonal-only hierarchy refreshes performed by this solver instance.
    pub fn diag_refreshes(&self) -> u64 {
        self.diag_refreshes
    }

    /// Number of bitwise-identical factor calls skipped by this solver instance.
    pub fn skipped_factors(&self) -> u64 {
        self.skipped_factors
    }
}

impl LinearSolver for AmgSpdSolver {
    fn name(&self) -> &'static str {
        "amg-spd"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        let _timer = spd_reuse::timer("amg.analyze");
        pattern.validate_spd_upper()?;
        if spd_reuse::STATS {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("amg", key);
        }
        self.pattern = Some(pattern.clone());
        self.hierarchy = None;
        self.last_values.clear();
        self.factored = false;
        self.last_factor_was_galerkin = false;
        self.steps_since_rebuild = 0;
        self.base_iters = None;
        self.last_iterations = 0;
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let opts = self.active_options();
        let pattern = self
            .pattern
            .as_ref()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if matrix.pattern != *pattern || matrix.values.len() != pattern.nnz() {
            self.factored = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }

        // Fast skip when all values are bitwise identical to the previous factorization.
        let reuse = spd_reuse::options();
        if self.factored && spd_reuse::bitwise_equal(&self.last_values, &matrix.values) {
            spd_reuse::count("amg.values_equal_last_factor");
            if reuse.skip_equal {
                spd_reuse::note_skipped_factorization();
                self.skipped_factors += 1;
                return Ok(());
            }
        }

        if matrix.values.iter().any(|v| !v.is_finite()) {
            self.factored = false;
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }

        // Fast O(N) diagonal-only refresh when off-diagonals are bitwise unchanged (Casulli inner loop).
        let mut diag_needs_rebuild = false;
        if self.factored
            && off_diagonals_bitwise_equal(pattern, &self.last_values, &matrix.values)
            && let Some(h) = self.hierarchy.as_mut()
        {
            let _timer = spd_reuse::timer("amg.diag_refresh");
            spd_reuse::count("amg.diag_refresh");
            match h.refresh_diagonals(matrix) {
                Ok(RefreshOutcome::Refreshed) => {
                    for i in 0..pattern.n {
                        let d_idx = pattern.row_ptr[i];
                        self.last_values[d_idx] = matrix.values[d_idx];
                    }
                    self.last_factor_was_galerkin = false;
                    self.diag_refreshes += 1;
                    return Ok(());
                }
                Ok(RefreshOutcome::NeedsRebuild) => {
                    spd_reuse::count("amg.diag_rebuild_trigger");
                    diag_needs_rebuild = true;
                }
                Err(e) => {
                    self.factored = false;
                    return Err(e);
                }
            }
        }

        // Fast O(nnz) frozen-P Galerkin value refresh when off-diagonals changed on the same
        // sparsity pattern, subject to adaptive re-aggregation guards.
        let iter_degraded = self
            .base_iters
            .is_some_and(|base| self.last_iterations > 12usize.max(2 * base));
        if self.factored
            && !diag_needs_rebuild
            && opts.freeze_steps > 0
            && self.steps_since_rebuild < opts.freeze_steps
            && !iter_degraded
            && let Some(h) = self.hierarchy.as_mut()
        {
            let _timer = spd_reuse::timer("amg.galerkin_refresh");
            match h.refresh_galerkin(matrix) {
                Ok(RefreshOutcome::Refreshed) => {
                    spd_reuse::count("amg.galerkin_refresh");
                    self.last_values.clear();
                    self.last_values.extend_from_slice(&matrix.values);
                    self.last_factor_was_galerkin = true;
                    self.steps_since_rebuild += 1;
                    self.galerkin_refreshes += 1;
                    return Ok(());
                }
                Ok(RefreshOutcome::NeedsRebuild) => {
                    spd_reuse::count("amg.galerkin_rebuild_trigger");
                }
                Err(e) => {
                    self.factored = false;
                    return Err(e);
                }
            }
        }

        // Full double-pairwise aggregation + Galerkin hierarchy build.
        self.factored = false;
        let _timer = spd_reuse::timer("amg.setup");
        spd_reuse::count("amg.full_setup");
        let h = Hierarchy::build(matrix, opts)?;
        self.hierarchy = Some(h);
        self.last_values.clear();
        self.last_values.extend_from_slice(&matrix.values);
        self.factored = true;
        self.last_factor_was_galerkin = false;
        self.steps_since_rebuild = 0;
        self.base_iters = None;
        self.last_iterations = 0;
        self.full_builds += 1;
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let opts = self.active_options();
        let n = self
            .pattern
            .as_ref()
            .filter(|_| self.factored)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?
            .n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let _timer = spd_reuse::timer("amg.solve");
        let iter_cap = if self.last_factor_was_galerkin {
            let guard = self
                .base_iters
                .map_or(opts.max_iters, |b| 24usize.max(3 * b));
            opts.max_iters.min(guard)
        } else {
            opts.max_iters
        };
        let (iters, rel_res) = {
            let h = self
                .hierarchy
                .as_mut()
                .ok_or(SolverError::OutOfOrder("solve before factor"))?;
            h.solve_fcg(rhs, x, opts.tol, iter_cap)?
        };
        if self.last_factor_was_galerkin && rel_res > opts.tol {
            // Sudden conductance/anisotropy shock broke frozen-P convergence: rebuild aggregation
            // immediately and re-solve to full tolerance on this same step.
            spd_reuse::count("amg.galerkin_mid_solve_rebuild");
            let pattern = self
                .pattern
                .as_ref()
                .ok_or(SolverError::OutOfOrder("solve before factor"))?
                .clone();
            let mat = CsrMatrix {
                pattern,
                values: self.last_values.clone(),
            };
            let mut h_new = Hierarchy::build(&mat, opts)?;
            let (iters2, rel_res2) = h_new.solve_fcg(rhs, x, opts.tol, opts.max_iters)?;
            self.hierarchy = Some(h_new);
            self.last_factor_was_galerkin = false;
            self.steps_since_rebuild = 0;
            self.full_builds += 1;
            self.base_iters = Some(iters2);
            self.last_iterations = iters2;
            self.last_relative_residual = rel_res2;
            return Ok(());
        }
        self.last_iterations = iters;
        self.last_relative_residual = rel_res;
        if self.base_iters.is_none() {
            self.base_iters = Some(iters);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn sym_upper_mul(a: &CsrMatrix, x: &[f64]) -> Vec<f64> {
        let p = &a.pattern;
        let mut y = vec![0.0; p.n];
        for i in 0..p.n {
            for k in p.row_ptr[i]..p.row_ptr[i + 1] {
                let j = p.col_idx[k];
                let v = a.values[k];
                y[i] += v * x[j];
                if j != i {
                    y[j] += v * x[i];
                }
            }
        }
        y
    }

    fn rel_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        let ax = sym_upper_mul(a, x);
        let r_norm = ax
            .iter()
            .zip(b)
            .map(|(ai, bi)| (ai - bi) * (ai - bi))
            .sum::<f64>()
            .sqrt();
        let b_norm = b.iter().map(|bi| bi * bi).sum::<f64>().sqrt();
        r_norm / b_norm.max(1e-30)
    }

    /// 2D Poisson + mass upper-triangular SPD matrix (size `side x side`).
    fn poisson_2d(side: usize, mass: f64) -> CsrMatrix {
        let n = side * side;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                let mut deg = 0.0;
                if r > 0 {
                    deg += 1.0;
                }
                if r + 1 < side {
                    deg += 1.0;
                }
                if c > 0 {
                    deg += 1.0;
                }
                if c + 1 < side {
                    deg += 1.0;
                }
                col_idx.push(i);
                values.push(deg + mass);
                if c + 1 < side {
                    col_idx.push(i + 1);
                    values.push(-1.0);
                }
                if r + 1 < side {
                    col_idx.push(i + side);
                    values.push(-1.0);
                }
                row_ptr.push(col_idx.len());
            }
        }
        CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        }
    }

    /// Synthetic high-contrast 2D DW matrix with 10^10x conductance contrast, 1000:1 sliver
    /// anisotropy, and 10% isolated dry cells (matching `kt0b-amgx-dw/gen_dw_matrix.py`).
    fn high_contrast_dw(nx: usize, ny: usize, seed: u64) -> (CsrMatrix, Vec<f64>, Vec<f64>) {
        let n = nx * ny;
        let mut rng = TestRng(seed);
        let mut is_channel = vec![false; n];
        let mut is_sliver_h = vec![false; n];
        let mut is_sliver_v = vec![false; n];
        let mut is_dry = vec![false; n];
        let mut is_fringe = vec![false; n];
        let mut cell_area = vec![2500.0f64; n];

        for y in 0..ny {
            let yn = y as f64 / ny as f64;
            for x in 0..nx {
                let xn = x as f64 / nx as f64;
                let idx = y * nx + x;
                let chan_c = 0.50 + 0.14 * (2.0 * std::f64::consts::PI * xn * 1.5).sin();
                let ch = (yn - chan_c).abs() < 0.025;
                let sh = (yn - 0.30).abs() < 0.015;
                let sv = (xn - 0.60).abs() < 0.015;
                let dry = !(0.05..=0.95).contains(&yn);
                let fringe = !dry && (!(0.12..=0.88).contains(&yn));
                is_channel[idx] = ch;
                is_sliver_h[idx] = sh;
                is_sliver_v[idx] = sv;
                is_dry[idx] = dry;
                is_fringe[idx] = fringe;

                let mut area = 2500.0 * (0.75 + 0.5 * rng.next_f64());
                if sh || sv {
                    area = 25.0 * rng.uniform(0.5, 2.0);
                }
                if ch {
                    area = 1200.0 * rng.uniform(0.8, 1.5);
                }
                if fringe {
                    area = 10.0f64.powf(rng.uniform(-3.0, 1.0));
                }
                if dry {
                    area = 2500.0;
                }
                cell_area[idx] = area;
            }
        }

        let mut diag = cell_area.clone();
        let mut upper_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for y in 0..ny {
            for x in 0..nx {
                let a = y * nx + x;
                // Horizontal edge (a, a+1)
                if x + 1 < nx {
                    let b = a + 1;
                    let w = if is_dry[a] || is_dry[b] {
                        0.0
                    } else if is_fringe[a] || is_fringe[b] {
                        10.0f64.powf(rng.uniform(-3.0, -1.0))
                    } else if is_sliver_v[a] || is_sliver_v[b] {
                        10.0f64.powf(rng.uniform(6.8, 7.8))
                    } else if is_channel[a] && is_channel[b] {
                        10.0f64.powf(rng.uniform(6.0, 7.2))
                    } else {
                        10.0f64.powf(rng.uniform(1.5, 3.5))
                    };
                    if w > 0.0 {
                        diag[a] += w;
                        diag[b] += w;
                        upper_edges[a].push((b, -w));
                    }
                }
                // Vertical edge (a, a+nx)
                if y + 1 < ny {
                    let b = a + nx;
                    let w = if is_dry[a] || is_dry[b] {
                        0.0
                    } else if is_fringe[a] || is_fringe[b] {
                        10.0f64.powf(rng.uniform(-3.0, -1.0))
                    } else if is_sliver_h[a] || is_sliver_h[b] {
                        10.0f64.powf(rng.uniform(6.8, 7.8))
                    } else if is_channel[a] && is_channel[b] {
                        10.0f64.powf(rng.uniform(6.0, 7.2))
                    } else {
                        10.0f64.powf(rng.uniform(1.5, 3.5))
                    };
                    if w > 0.0 {
                        diag[a] += w;
                        diag[b] += w;
                        upper_edges[a].push((b, -w));
                    }
                }
            }
        }

        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for i in 0..n {
            col_idx.push(i);
            values.push(diag[i]);
            upper_edges[i].sort_by_key(|e| e.0);
            for &(j, v) in &upper_edges[i] {
                col_idx.push(j);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        let mat = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        let mut x_true = vec![0.0; n];
        for y in 0..ny {
            let yn = y as f64 / ny as f64;
            for x in 0..nx {
                let xn = x as f64 / nx as f64;
                let idx = y * nx + x;
                if !is_dry[idx] {
                    x_true[idx] = 0.15
                        * (2.0 * std::f64::consts::PI * xn).sin()
                        * (std::f64::consts::PI * yn).cos()
                        + 0.05 * (rng.next_f64() - 0.5);
                }
            }
        }
        let rhs = sym_upper_mul(&mat, &x_true);
        (mat, rhs, x_true)
    }

    #[test]
    fn poisson_2d_convergence_complexity_and_diag_refresh() {
        let mut a = poisson_2d(64, 1e-3);
        let n = a.pattern.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin()).collect();
        let b = sym_upper_mul(&a, &x_true);
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        assert!(r < 1e-10, "Poisson relative residual {r:.3e} >= 1e-10");
        assert!(
            solver.operator_complexity() < 1.8,
            "operator complexity {:.3} >= 1.8",
            solver.operator_complexity()
        );
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!(solver.num_levels() >= 3);

        // Inner-sweep diagonal-only update: modify diagonals only, keep off-diagonals bitwise identical.
        for i in 0..n {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 0.25 + (i % 7) as f64 * 0.1;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        let r2 = rel_residual(&a, &x, &b2);
        assert!(r2 < 1e-10, "diag-refresh relative residual {r2:.3e}");
        assert_eq!(
            solver.full_builds(),
            1,
            "must reuse hierarchy on diag-only change"
        );
        assert_eq!(solver.diag_refreshes(), 1, "must record O(N) diag refresh");
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "diag-refresh max error {max_err:.3e}");
    }

    #[test]
    fn high_contrast_1e10_and_dry_cells_converges() {
        let (mut a, b, x_true) = high_contrast_dw(80, 64, 42);
        let n = a.pattern.n;
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-10,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(
            r < 1e-10,
            "1e10-contrast relative residual {r:.3e} (iters={})",
            solver.last_iterations()
        );
        assert!(
            solver.operator_complexity() < 1.8,
            "operator complexity {:.3} >= 1.8",
            solver.operator_complexity()
        );
        assert!(
            max_err < 1e-4,
            "1e10-contrast solution max error {max_err:.3e} ft"
        );

        // Verify diagonal-only refresh on the high-contrast matrix as well.
        for i in (0..n).step_by(20) {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 500.0;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 1);
        let r2 = rel_residual(&a, &x, &b2);
        assert!(r2 < 1e-10, "1e10-contrast diag-refresh residual {r2:.3e}");
    }

    #[test]
    fn multithreaded_colored_sgs_matches_exact_solution() {
        // Large enough to exceed PAR_THRESHOLD (65,536) and exercise fused colored parallel SGS + SpMV.
        let side = 260; // 67,600 cells
        let a = poisson_2d(side, 0.5);
        let n = a.pattern.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.007).cos()).collect();
        let b = sym_upper_mul(&a, &x_true);
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-10,
            max_iters: 100,
            threads: 4,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        assert!(r < 1e-10, "parallel AMG relative residual {r:.3e}");
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "parallel AMG max error {max_err:.3e}");

        // Exercise colored fine_perm + upper_to_off frozen-P Galerkin refresh on 4 threads.
        let a_next = perturb_off_diagonals(&a, 1, false);
        let b_next = sym_upper_mul(&a_next, &x_true);
        solver.factor_solve(&a_next, &b_next, &mut x).unwrap();
        assert_eq!(solver.full_rebuilds(), 1);
        assert_eq!(solver.galerkin_refreshes(), 1);
        let r_next = rel_residual(&a_next, &x, &b_next);
        assert!(
            r_next < 1e-10,
            "parallel Galerkin refresh rel_res={r_next:.3e}"
        );
        let max_err_next = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(
            max_err_next < 1e-8,
            "parallel Galerkin refresh max error {max_err_next:.3e}"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn agrees_with_faer_spd_to_1e_8() {
        // Scrambled perturbed 2D SPD grid + high-contrast DW matrix compared directly against FaerSpdSolver.
        let (a, b, _) = high_contrast_dw(48, 48, 77);
        let n = a.pattern.n;

        let mut x_faer = vec![0.0; n];
        let mut faer = crate::faer_spd::FaerSpdSolver::default();
        faer.analyze(&a.pattern).unwrap();
        faer.factor_solve(&a, &b, &mut x_faer).unwrap();

        let mut x_amg = vec![0.0; n];
        let mut amg = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-12,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        amg.analyze(&a.pattern).unwrap();
        amg.factor_solve(&a, &b, &mut x_amg).unwrap();

        let max_diff = x_amg
            .iter()
            .zip(&x_faer)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-8,
            "max|x_amg - x_faer| = {max_diff:.3e} >= 1e-8 (iters={}, rel_res={:.3e})",
            amg.last_iterations(),
            amg.last_relative_residual(),
        );
    }

    #[test]
    fn rejects_non_positive_diagonal_and_out_of_order_calls() {
        let mut solver = AmgSpdSolver::default();
        let mut x = vec![0.0; 2];
        assert!(matches!(
            solver.solve(&[1.0, 1.0], &mut x),
            Err(SolverError::OutOfOrder(_))
        ));
        let bad = CsrMatrix {
            pattern: CsrPattern {
                n: 2,
                row_ptr: vec![0, 1, 2],
                col_idx: vec![0, 1],
            },
            values: vec![2.0, -1.0],
        };
        solver.analyze(&bad.pattern).unwrap();
        assert_eq!(solver.factor(&bad), Err(SolverError::ZeroPivot { row: 1 }));
    }

    /// Perturb off-diagonals and update diagonals to preserve M-matrix SPD mass balance.
    fn perturb_off_diagonals(base: &CsrMatrix, step: usize, scale_jump: bool) -> CsrMatrix {
        let p = &base.pattern;
        let n = p.n;
        let mut mat = base.clone();
        // Extract base cell mass: diag_i + sum_{j != i} a_ij
        let mut mass = vec![0.0; n];
        for i in 0..n {
            let s = p.row_ptr[i];
            let e = p.row_ptr[i + 1];
            mass[i] += base.values[s];
            for k in (s + 1)..e {
                let j = p.col_idx[k];
                let v = base.values[k];
                mass[i] += v;
                mass[j] += v;
            }
        }
        let mut new_diag = mass;
        for i in 0..n {
            let s = p.row_ptr[i];
            let e = p.row_ptr[i + 1];
            for k in (s + 1)..e {
                let j = p.col_idx[k];
                let v0 = base.values[k];
                let mult = if scale_jump {
                    // Sudden strong orthogonal anisotropy jump (simulates wetting-front / breakline shock)
                    if j == i + 1 { 1e4 } else { 1e-2 }
                } else {
                    1.0 + 0.08 * (step as f64) * (((i + j) % 7) as f64 / 6.0 + 0.25)
                };
                let v = v0 * mult;
                mat.values[k] = v;
                new_diag[i] -= v;
                new_diag[j] -= v;
            }
        }
        for (&row_start, &d) in p.row_ptr[..n].iter().zip(&new_diag) {
            mat.values[row_start] = d;
        }
        mat
    }

    #[test]
    fn frozen_p_galerkin_refresh_multistep_and_adaptive_reaggregation() {
        let base = poisson_2d(48, 0.2);
        let n = base.pattern.n;
        let x_true: Vec<f64> = (0..n)
            .map(|i| 0.3 * ((i as f64) * 0.017).sin() + 0.1)
            .collect();
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            max_iters: 100,
            threads: 1,
            freeze_steps: 5,
            ..AmgOptions::default()
        });
        solver.analyze(&base.pattern).unwrap();

        // Step 0: initial full build
        let b0 = sym_upper_mul(&base, &x_true);
        solver.factor_solve(&base, &b0, &mut x).unwrap();
        assert_eq!(solver.full_rebuilds(), 1);
        assert_eq!(solver.galerkin_refreshes(), 0);
        assert!(rel_residual(&base, &x, &b0) < 1e-10);

        // Steps 1..=5: smoothly varying off-diagonals -> must use frozen-P Galerkin refresh!
        for step in 1..=5 {
            let m = perturb_off_diagonals(&base, step, false);
            let b = sym_upper_mul(&m, &x_true);
            solver.factor_solve(&m, &b, &mut x).unwrap();
            let r = rel_residual(&m, &x, &b);
            assert!(r < 1e-10, "step {step} rel_res={r:.3e}");
        }
        assert_eq!(solver.full_rebuilds(), 1);
        assert_eq!(solver.galerkin_refreshes(), 5);

        // Step 6: steps_since_rebuild == freeze_steps (5) -> must trigger full rebuild!
        let m6 = perturb_off_diagonals(&base, 6, false);
        let b6 = sym_upper_mul(&m6, &x_true);
        solver.factor_solve(&m6, &b6, &mut x).unwrap();
        assert_eq!(solver.full_rebuilds(), 2);
        assert_eq!(solver.galerkin_refreshes(), 5);
        assert!(rel_residual(&m6, &x, &b6) < 1e-10);

        // Step 7: sudden wetting-front anisotropy shock -> triggers adaptive re-aggregation
        // (either mid-solve if frozen-P stalls, or on the next step if iterations spike).
        let m_shock = perturb_off_diagonals(&base, 7, true);
        let b_shock = sym_upper_mul(&m_shock, &x_true);
        solver.factor_solve(&m_shock, &b_shock, &mut x).unwrap();
        assert!(
            rel_residual(&m_shock, &x, &b_shock) < 1e-10,
            "shock rel_res={:.3e}",
            rel_residual(&m_shock, &x, &b_shock)
        );
        let m_after = perturb_off_diagonals(&m_shock, 1, false);
        let b_after = sym_upper_mul(&m_after, &x_true);
        solver.factor_solve(&m_after, &b_after, &mut x).unwrap();
        assert!(rel_residual(&m_after, &x, &b_after) < 1e-10);
        assert!(
            solver.full_rebuilds() >= 3,
            "expected adaptive re-aggregation on/after conductance shock, full_rebuilds={}",
            solver.full_rebuilds()
        );

        // Verify newly-wetting exact-zero off-diagonal on the fixed sparsity pattern refreshes
        // cleanly via frozen-P Galerkin refresh (without wasting a full rebuild!).
        let mut dry_base = base.clone();
        let edge_k = dry_base.pattern.row_ptr[10] + 1;
        let orig_v = dry_base.values[edge_k];
        dry_base.values[edge_k] = 0.0;
        let mut s_wet = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            freeze_steps: 20,
            ..AmgOptions::default()
        });
        s_wet.analyze(&dry_base.pattern).unwrap();
        let b_dry = sym_upper_mul(&dry_base, &x_true);
        s_wet.factor_solve(&dry_base, &b_dry, &mut x).unwrap();
        assert_eq!(s_wet.full_rebuilds(), 1);
        dry_base.values[edge_k] = orig_v; // dry face wets!
        let b_wet = sym_upper_mul(&dry_base, &x_true);
        s_wet.factor_solve(&dry_base, &b_wet, &mut x).unwrap();
        assert_eq!(
            s_wet.full_rebuilds(),
            1,
            "newly wet face on fixed pattern must reuse frozen P"
        );
        assert_eq!(s_wet.galerkin_refreshes(), 1);
        assert!(rel_residual(&dry_base, &x, &b_wet) < 1e-10);

        // Verify freeze_steps = 0 disables Galerkin refresh completely.
        let mut s_off = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            freeze_steps: 0,
            ..AmgOptions::default()
        });
        s_off.analyze(&base.pattern).unwrap();
        s_off.factor_solve(&base, &b0, &mut x).unwrap();
        let m1 = perturb_off_diagonals(&base, 1, false);
        let b1 = sym_upper_mul(&m1, &x_true);
        s_off.factor_solve(&m1, &b1, &mut x).unwrap();
        assert_eq!(s_off.full_rebuilds(), 2);
        assert_eq!(s_off.galerkin_refreshes(), 0);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn frozen_p_galerkin_refresh_matches_faer_to_1e_8() {
        let (base, _, _) = high_contrast_dw(48, 48, 77);
        let n = base.pattern.n;
        let x_ref: Vec<f64> = (0..n).map(|i| 0.2 * ((i as f64) * 0.011).cos()).collect();

        let mut faer = crate::faer_spd::FaerSpdSolver::default();
        faer.analyze(&base.pattern).unwrap();
        let mut amg = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-12,
            max_iters: 100,
            threads: 1,
            freeze_steps: 20,
            ..AmgOptions::default()
        });
        amg.analyze(&base.pattern).unwrap();

        let mut x_faer = vec![0.0; n];
        let mut x_amg = vec![0.0; n];
        for step in 0..6 {
            let m = if step == 0 {
                base.clone()
            } else {
                perturb_off_diagonals(&base, step, step == 4)
            };
            let b = sym_upper_mul(&m, &x_ref);
            faer.factor_solve(&m, &b, &mut x_faer).unwrap();
            amg.factor_solve(&m, &b, &mut x_amg).unwrap();
            let r = rel_residual(&m, &x_amg, &b);
            let max_diff = x_amg
                .iter()
                .zip(&x_faer)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0, f64::max);
            assert!(r < 1e-10, "step {step}: rel_res={r:.3e}");
            assert!(
                max_diff < 1e-8,
                "step {step}: max|x_amg - x_faer|={max_diff:.3e} >= 1e-8"
            );
        }
        assert!(
            amg.galerkin_refreshes() >= 3,
            "expected Galerkin refreshes, got {}",
            amg.galerkin_refreshes()
        );
    }

    #[test]
    fn diag_refresh_bad_coarse_diag_triggers_full_rebuild_and_rejects_bad_fine_diag() {
        let base = poisson_2d(48, 0.2);
        let n = base.pattern.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.019).sin()).collect();
        let b_base = sym_upper_mul(&base, &x_true);
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            max_iters: 100,
            threads: 1,
            freeze_steps: 20,
            ..AmgOptions::default()
        });
        solver.analyze(&base.pattern).unwrap();

        // Step 0: initial full build on a valid multi-level SPD matrix.
        solver.factor_solve(&base, &b_base, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!(solver.num_levels() >= 3);
        assert!(rel_residual(&base, &x, &b_base) < 1e-10);

        // Step 1: large diagonal-only boost (off-diagonals bitwise identical) succeeds via Tier-2
        // and absorbs the O(1) coarse mass into f64 rounding.
        let mut boosted = base.clone();
        for i in 0..n {
            let d_slot = boosted.pattern.row_ptr[i];
            boosted.values[d_slot] += 1e18;
        }
        let b_boosted = sym_upper_mul(&boosted, &x_true);
        solver.factor_solve(&boosted, &b_boosted, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 1);

        // Step 2: restoring diagonals back to `base` (off-diagonals still bitwise identical)
        // makes incremental coarse `diag + diag_delta` cancel to 0.0 on level 1.
        // The Tier-2 bad_diag guard must trigger a clean full rebuild instead of failing or
        // propagating degenerate coarse diagonals.
        solver.factor_solve(&base, &b_base, &mut x).unwrap();
        assert_eq!(
            solver.full_builds(),
            2,
            "Tier-2 bad_diag guard must trigger full rebuild on non-positive coarse diagonal"
        );
        assert_eq!(solver.diag_refreshes(), 1);
        assert_eq!(solver.galerkin_refreshes(), 0);
        let r_recovered = rel_residual(&base, &x, &b_base);
        assert!(
            r_recovered < 1e-10,
            "post-guard rebuild relative residual {r_recovered:.3e}"
        );
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "post-guard rebuild max error {max_err:.3e}");

        // Step 3: a normal Tier-2 diagonal-only update works cleanly after recovery.
        let mut nudged = base.clone();
        for i in 0..n {
            let d_slot = nudged.pattern.row_ptr[i];
            nudged.values[d_slot] += 0.5;
        }
        let b_nudged = sym_upper_mul(&nudged, &x_true);
        solver.factor_solve(&nudged, &b_nudged, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 2);
        assert!(rel_residual(&nudged, &x, &b_nudged) < 1e-10);

        // Step 4: a non-positive fine diagonal on Tier-2 must still fail with ZeroPivot.
        let mut bad_fine = nudged.clone();
        bad_fine.values[bad_fine.pattern.row_ptr[5]] = 0.0;
        assert_eq!(
            solver.factor(&bad_fine),
            Err(SolverError::ZeroPivot { row: 5 })
        );
    }
}
