//! Path-Woodbury solve (`FAST_UNSTEADY_FAER_WOODBURY`): reuse the last factor for a matrix
//! that differs from the factored one only in a few diagonal entries.
//!
//! Inside a diffusion-wave step the off-diagonal entries are frozen, and a later Newton iterate
//! changes only the diagonal entries of cells whose storage-curve slope changed. With
//! `A₀ = Pᵀ L Lᵀ P` the factored matrix and `A = A₀ + E Δ Eᵀ`, where `E` selects the `k` rows
//! whose diagonal changed by `Δ`:
//!
//! - `W = L⁻¹ P E` is nonzero only on the elimination-tree paths from those rows to the root.
//!   One multi-right-hand-side sweep over the supernodes of the union of the paths builds it.
//! - `f = L⁻¹ P r` (the forward half of a solve), `(I + Δ Wᵀ W) μ = Δ Wᵀ f` (dense `k x k`),
//!   and `x = Pᵀ L⁻ᵀ (f − W μ)` (the backward half).
//!
//! This is `A⁻¹ r` in exact arithmetic (Sherman-Morrison-Woodbury); `I + Δ Wᵀ W` is
//! nonsingular because `det A = det A₀ · det(I + Δ Wᵀ W)` and both `A` and `A₀` are positive
//! definite. In floating point the solution differs from a fresh factorization's by rounding.
//!
//! The rows of the small matrix are scaled by `S_rr = 1 / (1 + |Δ_r| (Wᵀ W)_rr)` before its LU
//! factorization, and [`PathWoodbury::amplification`] estimates how much the small solve
//! magnifies rounding: a diagonal that shrinks by many orders of magnitude cancels digits. The
//! solver refactors above a limit, refines the solution on the residual of `A` itself, and
//! refactors when the componentwise backward error stays above its tolerance.

use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
use faer::{Accum, Conj, MatMut, MatRef, Par, linalg};

const NONE: u32 = u32::MAX;

/// Supernode blocks at least this wide (and with this many right-hand sides) use the threaded
/// dense kernels.
const PAR_MIN_COLS: usize = 256;
const PAR_MIN_RHS: usize = 4;

/// `t ← A⁻¹ t` with the row-major partial-pivoting factors `P A = L U`.
fn lu_solve(lu: &[f64], piv: &[usize], t: &mut [f64]) {
    let k = t.len();
    for (col, &p) in piv.iter().enumerate().take(k) {
        t.swap(col, p);
    }
    for r in 0..k {
        let mut acc = t[r];
        for c in 0..r {
            acc -= lu[r * k + c] * t[c];
        }
        t[r] = acc;
    }
    for r in (0..k).rev() {
        let mut acc = t[r];
        for c in r + 1..k {
            acc -= lu[r * k + c] * t[c];
        }
        t[r] = acc / lu[r * k + r];
    }
}

/// `t ← A⁻ᵀ t` with the same factors.
fn lu_solve_transposed(lu: &[f64], piv: &[usize], t: &mut [f64]) {
    let k = t.len();
    for r in 0..k {
        let v = t[r] / lu[r * k + r];
        t[r] = v;
        for c in r + 1..k {
            t[c] -= lu[r * k + c] * v;
        }
    }
    for r in (0..k).rev() {
        let v = t[r];
        for c in 0..r {
            t[c] -= lu[r * k + c] * v;
        }
    }
    for (col, &p) in piv.iter().enumerate().take(k).rev() {
        t.swap(col, p);
    }
}

/// The low-rank update of the last factor and the structure it is built on.
#[derive(Default)]
pub(super) struct PathWoodbury {
    /// Supernode of each permuted column, and the parent of each supernode (`NONE` at a root).
    sup_of: Vec<u32>,
    parent: Vec<u32>,
    /// Position of a supernode in `sups`, `NONE` outside the union of paths.
    slot: Vec<u32>,
    /// Permuted column and diagonal change of each update.
    cols: Vec<u32>,
    delta: Vec<f64>,
    /// Supernodes of the union of paths, in ascending (elimination) order.
    sups: Vec<u32>,
    /// Updates whose path passes each supernode of `sups` (CSR, ascending update ids).
    act_ptr: Vec<usize>,
    act: Vec<u32>,
    fill: Vec<usize>,
    /// The column-major `width x active` block of `W` of each supernode of `sups`.
    blk_ptr: Vec<usize>,
    w: Vec<f64>,
    /// Row-major LU factors (partial pivoting) of `S (I + Δ Wᵀ W)`, and the row scales `S`.
    lu: Vec<f64>,
    row_scale: Vec<f64>,
    piv: Vec<usize>,
    pos: Vec<u32>,
    scratch: Vec<f64>,
    gram: Vec<f64>,
    t: Vec<f64>,
    /// Columns of the union of paths in the last build.
    path_cols: usize,
}

impl PathWoodbury {
    pub(super) fn rank(&self) -> usize {
        self.cols.len()
    }

    pub(super) fn path_cols(&self) -> usize {
        self.path_cols
    }

    /// Estimated heap bytes held.
    pub(super) fn bytes(&self) -> usize {
        4 * (self.sup_of.capacity()
            + self.parent.capacity()
            + self.slot.capacity()
            + self.cols.capacity()
            + self.sups.capacity()
            + self.act.capacity()
            + self.pos.capacity())
            + 8 * (self.delta.capacity()
                + self.act_ptr.capacity()
                + self.fill.capacity()
                + self.blk_ptr.capacity()
                + self.w.capacity()
                + self.lu.capacity()
                + self.row_scale.capacity()
                + self.piv.capacity()
                + self.scratch.capacity()
                + self.gram.capacity()
                + self.t.capacity())
    }

    fn ensure_structure(&mut self, sym: &SymbolicSupernodalCholesky<u32>, n: usize) {
        let nsup = sym.n_supernodes();
        if self.sup_of.len() == n && self.parent.len() == nsup {
            return;
        }
        let begin = sym.supernode_begin();
        let end = sym.supernode_end();
        self.sup_of.clear();
        self.sup_of.resize(n, NONE);
        for s in 0..nsup {
            for c in begin[s]..end[s] {
                self.sup_of[c as usize] = s as u32;
            }
        }
        self.parent.clear();
        self.parent.extend((0..nsup).map(|s| {
            sym.supernode(s)
                .pattern()
                .iter()
                .map(|&r| self.sup_of[r as usize])
                .min()
                .unwrap_or(NONE)
        }));
        self.slot.clear();
        self.slot.resize(nsup, NONE);
        self.sups.clear();
    }

    /// Build `W = L⁻¹ P E` for the updates (permuted column, diagonal change) and factor
    /// `I + Δ Wᵀ W`. `false` when the update cannot be used (the caller refactors).
    pub(super) fn build(
        &mut self,
        sym: &SymbolicSupernodalCholesky<u32>,
        n: usize,
        l: &[f64],
        updates: &[(u32, f64)],
        par: Par,
    ) -> bool {
        self.ensure_structure(sym, n);
        let Self {
            sup_of,
            parent,
            slot,
            cols,
            delta,
            sups,
            act_ptr,
            act,
            fill,
            blk_ptr,
            w,
            lu,
            row_scale,
            piv,
            pos,
            scratch,
            gram,
            path_cols,
            ..
        } = self;
        let begin = sym.supernode_begin();
        let end = sym.supernode_end();
        let val_ptr = sym.col_ptr_for_val();
        let width = |s: usize| (end[s] - begin[s]) as usize;
        for &s in sups.iter() {
            slot[s as usize] = NONE;
        }
        sups.clear();
        cols.clear();
        delta.clear();
        for &(c, d) in updates {
            if c as usize >= n || sup_of[c as usize] == NONE || !d.is_finite() {
                return false;
            }
            cols.push(c);
            delta.push(d);
        }
        let k = cols.len();
        // The union of the paths to the root.
        for &c in cols.iter() {
            let mut s = sup_of[c as usize];
            while s != NONE && slot[s as usize] == NONE {
                slot[s as usize] = 0;
                sups.push(s);
                s = parent[s as usize];
            }
        }
        sups.sort_unstable();
        for (i, &s) in sups.iter().enumerate() {
            slot[s as usize] = i as u32;
        }
        let m = sups.len();
        act_ptr.clear();
        act_ptr.resize(m + 1, 0);
        for &c in cols.iter() {
            let mut s = sup_of[c as usize];
            while s != NONE {
                act_ptr[slot[s as usize] as usize + 1] += 1;
                s = parent[s as usize];
            }
        }
        for i in 0..m {
            act_ptr[i + 1] += act_ptr[i];
        }
        act.clear();
        act.resize(act_ptr[m], 0);
        fill.clear();
        fill.extend_from_slice(&act_ptr[..m]);
        for (u, &c) in cols.iter().enumerate() {
            let mut s = sup_of[c as usize];
            while s != NONE {
                let i = slot[s as usize] as usize;
                act[fill[i]] = u as u32;
                fill[i] += 1;
                s = parent[s as usize];
            }
        }
        blk_ptr.clear();
        blk_ptr.push(0);
        *path_cols = 0;
        for (i, &s) in sups.iter().enumerate() {
            let s = s as usize;
            *path_cols += width(s);
            blk_ptr.push(blk_ptr[i] + width(s) * (act_ptr[i + 1] - act_ptr[i]));
        }
        w.clear();
        w.resize(blk_ptr[m], 0.0);
        for (u, &c) in cols.iter().enumerate() {
            let s = sup_of[c as usize] as usize;
            let i = slot[s] as usize;
            let Some(q) = act[act_ptr[i]..act_ptr[i + 1]]
                .iter()
                .position(|&v| v as usize == u)
            else {
                return false;
            };
            w[blk_ptr[i] + q * width(s) + (c - begin[s]) as usize] = 1.0;
        }
        // Forward sweep: each supernode solves its block, then subtracts its update from the
        // blocks of its ancestors (later in `sups`).
        pos.clear();
        pos.resize(k, NONE);
        for i in 0..m {
            let s = sups[i] as usize;
            let c = width(s);
            let a = act_ptr[i + 1] - act_ptr[i];
            let pat = sym.supernode(s).pattern();
            let pl = pat.len();
            let ls = MatRef::from_column_major_slice(
                &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                c + pl,
                c,
            );
            let (ls_top, ls_bot) = ls.split_at_row(c);
            let p = if c >= PAR_MIN_COLS && a >= PAR_MIN_RHS {
                par
            } else {
                Par::Seq
            };
            let (head, tail) = w.split_at_mut(blk_ptr[i + 1]);
            let xs = &mut head[blk_ptr[i]..];
            linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
                ls_top,
                Conj::No,
                MatMut::from_column_major_slice_mut(&mut *xs, c, a),
                p,
            );
            if pl == 0 {
                continue;
            }
            if scratch.len() < pl * a {
                scratch.resize(pl * a, 0.0);
            }
            let u = &mut scratch[..pl * a];
            linalg::matmul::matmul_with_conj(
                MatMut::from_column_major_slice_mut(&mut *u, pl, a),
                Accum::Replace,
                ls_bot,
                Conj::No,
                MatRef::from_column_major_slice(xs, c, a),
                Conj::No,
                1.0,
                p,
            );
            let act_i = &act[act_ptr[i]..act_ptr[i + 1]];
            let mut owner = NONE;
            let (mut t_off, mut t_c, mut t_begin) = (0usize, 0usize, 0usize);
            for (ri, &r) in pat.iter().enumerate() {
                let t = sup_of[r as usize];
                if t != owner {
                    owner = t;
                    let ti = slot[t as usize];
                    // Every pattern row lies in an ancestor on the path.
                    if ti == NONE || ti as usize <= i {
                        return false;
                    }
                    let ti = ti as usize;
                    for (q, &v) in act[act_ptr[ti]..act_ptr[ti + 1]].iter().enumerate() {
                        pos[v as usize] = q as u32;
                    }
                    t_off = blk_ptr[ti] - blk_ptr[i + 1];
                    t_c = width(t as usize);
                    t_begin = begin[t as usize] as usize;
                }
                let row = r as usize - t_begin;
                for (q, &v) in act_i.iter().enumerate() {
                    let p = pos[v as usize];
                    if p == NONE {
                        return false;
                    }
                    tail[t_off + p as usize * t_c + row] -= u[q * pl + ri];
                }
            }
        }
        // G = Wᵀ W, accumulated block by block.
        gram.clear();
        gram.resize(k * k, 0.0);
        for (i, &s) in sups.iter().enumerate() {
            let c = width(s as usize);
            let a = act_ptr[i + 1] - act_ptr[i];
            let x = MatRef::from_column_major_slice(&w[blk_ptr[i]..blk_ptr[i + 1]], c, a);
            if scratch.len() < a * a {
                scratch.resize(a * a, 0.0);
            }
            let g = &mut scratch[..a * a];
            let p = if c >= PAR_MIN_COLS && a >= PAR_MIN_RHS {
                par
            } else {
                Par::Seq
            };
            linalg::matmul::matmul_with_conj(
                MatMut::from_column_major_slice_mut(&mut *g, a, a),
                Accum::Replace,
                x.transpose(),
                Conj::No,
                x,
                Conj::No,
                1.0,
                p,
            );
            let act_i = &act[act_ptr[i]..act_ptr[i + 1]];
            for (qb, &vb) in act_i.iter().enumerate() {
                for (qa, &va) in act_i.iter().enumerate() {
                    gram[va as usize * k + vb as usize] += g[qb * a + qa];
                }
            }
        }
        // S (I + Δ G), row-major, then LU with partial pivoting. `S_rr = 1 / (1 + |Δ_r| G_rr)`
        // is the reciprocal of the two terms' magnitude, so a scaled diagonal far below one is
        // digits cancelled by a diagonal that shrank.
        row_scale.clear();
        row_scale.extend((0..k).map(|r| 1.0 / (1.0 + delta[r].abs() * gram[r * k + r])));
        lu.clear();
        lu.resize(k * k, 0.0);
        for r in 0..k {
            let s = row_scale[r];
            for c in 0..k {
                lu[r * k + c] = s * (delta[r] * gram[r * k + c] + if r == c { 1.0 } else { 0.0 });
            }
        }
        piv.clear();
        piv.resize(k, 0);
        for col in 0..k {
            let (mut p, mut best) = (col, lu[col * k + col].abs());
            for r in col + 1..k {
                let v = lu[r * k + col].abs();
                if v > best {
                    best = v;
                    p = r;
                }
            }
            if !(best.is_finite() && best > 0.0) {
                return false;
            }
            piv[col] = p;
            if p != col {
                for c in 0..k {
                    lu.swap(col * k + c, p * k + c);
                }
            }
            let d = lu[col * k + col];
            for r in col + 1..k {
                let f = lu[r * k + col] / d;
                lu[r * k + col] = f;
                if f != 0.0 {
                    for c in col + 1..k {
                        lu[r * k + c] -= f * lu[col * k + c];
                    }
                }
            }
        }
        w.iter().all(|v| v.is_finite())
    }

    /// Estimate of `‖(S (I + Δ Wᵀ W))⁻¹‖_∞` (Hager's one-norm estimator on the transpose): the
    /// rounding amplification of the small solve. The rows of the scaled matrix are of order
    /// one, so `1e6` means about six digits are lost to cancellation.
    pub(super) fn amplification(&self) -> f64 {
        let k = self.cols.len();
        if k == 0 {
            return 1.0;
        }
        let mut x = vec![1.0 / k as f64; k];
        let mut estimate = 0.0_f64;
        for _ in 0..5 {
            lu_solve_transposed(&self.lu, &self.piv, &mut x);
            let norm = x.iter().map(|v| v.abs()).sum::<f64>();
            if !norm.is_finite() {
                return f64::INFINITY;
            }
            if norm <= estimate {
                break;
            }
            estimate = norm;
            for v in &mut x {
                *v = 1.0_f64.copysign(*v);
            }
            lu_solve(&self.lu, &self.piv, &mut x);
            let (mut best, mut at) = (0.0_f64, 0);
            for (i, v) in x.iter().enumerate() {
                if v.abs() > best {
                    best = v.abs();
                    at = i;
                }
            }
            x.fill(0.0);
            x[at] = 1.0;
        }
        estimate
    }

    /// Between the forward and backward halves of a solve: `f ← f − W μ` with
    /// `(I + Δ Wᵀ W) μ = Δ Wᵀ f`. `f` is in the factorization's ordering.
    pub(super) fn apply(&mut self, sym: &SymbolicSupernodalCholesky<u32>, f: &mut [f64]) -> bool {
        let Self {
            cols,
            delta,
            sups,
            act_ptr,
            act,
            blk_ptr,
            w,
            lu,
            row_scale,
            piv,
            t,
            ..
        } = self;
        let k = cols.len();
        let begin = sym.supernode_begin();
        let end = sym.supernode_end();
        t.clear();
        t.resize(k, 0.0);
        for (i, &s) in sups.iter().enumerate() {
            let s = s as usize;
            let (b0, c) = (begin[s] as usize, (end[s] - begin[s]) as usize);
            let fs = &f[b0..b0 + c];
            for (q, &v) in act[act_ptr[i]..act_ptr[i + 1]].iter().enumerate() {
                let col = &w[blk_ptr[i] + q * c..blk_ptr[i] + (q + 1) * c];
                t[v as usize] += col.iter().zip(fs).map(|(&a, &b)| a * b).sum::<f64>();
            }
        }
        for (ti, (&d, &s)) in t.iter_mut().zip(delta.iter().zip(row_scale.iter())) {
            *ti *= d * s;
        }
        // μ = (S (I + Δ G))⁻¹ S t.
        lu_solve(lu, piv, t);
        if !t.iter().all(|v| v.is_finite()) {
            return false;
        }
        for (i, &s) in sups.iter().enumerate() {
            let s = s as usize;
            let (b0, c) = (begin[s] as usize, (end[s] - begin[s]) as usize);
            let fs = &mut f[b0..b0 + c];
            for (q, &v) in act[act_ptr[i]..act_ptr[i + 1]].iter().enumerate() {
                let mu = t[v as usize];
                if mu == 0.0 {
                    continue;
                }
                let col = &w[blk_ptr[i] + q * c..blk_ptr[i] + (q + 1) * c];
                for (fi, &wi) in fs.iter_mut().zip(col) {
                    *fi -= wi * mu;
                }
            }
        }
        true
    }
}
