//! Parallel-friendly FP64 preconditioned conjugate gradients and O(nnz) spectral drift guard
//! for guarded `faer` Cholesky factor reuse.
//!
//! When reusing a prior factor `L L^T = A_ref` for a new SPD matrix `A_new`, optional symmetric
//! diagonal rescaling `S = diag(sqrt(d_ref / d_new))` forms the SPD preconditioner
//! `M^{-1} = S (L L^T)^{-1} S`. Every diagonal entry of `S A_new S` matches `A_ref` exactly,
//! eliminating isolated storage-slope outliers while preserving exact symmetry.

use crate::CsrPattern;

/// Column-transpose index of the strictly upper triangle of an upper-CSR pattern, enabling
/// lock-free row-parallel symmetric SpMV `y = A x`.
pub(super) struct SymTranspose {
    col_start: Vec<usize>,
    upper_row: Vec<u32>,
    upper_idx: Vec<u32>,
}

impl SymTranspose {
    #[allow(clippy::needless_range_loop)]
    pub(super) fn new(pattern: &CsrPattern) -> Option<Self> {
        let n = pattern.n;
        if n > u32::MAX as usize || pattern.nnz() > u32::MAX as usize {
            return None;
        }
        let mut col_start = vec![0usize; n + 1];
        for row in 0..n {
            for &col in &pattern.col_idx[pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1]] {
                col_start[col + 1] += 1;
            }
        }
        for col in 0..n {
            col_start[col + 1] += col_start[col];
        }
        let total = col_start[n];
        let mut next = col_start[..n].to_vec();
        let mut upper_row = vec![0u32; total];
        let mut upper_idx = vec![0u32; total];
        for row in 0..n {
            let start = pattern.row_ptr[row] + 1;
            let end = pattern.row_ptr[row + 1];
            for idx in start..end {
                let col = pattern.col_idx[idx];
                let slot = next[col];
                upper_row[slot] = row as u32;
                upper_idx[slot] = idx as u32;
                next[col] = slot + 1;
            }
        }
        Some(Self {
            col_start,
            upper_row,
            upper_idx,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        8 * self.col_start.capacity() + 4 * (self.upper_row.capacity() + self.upper_idx.capacity())
    }
}

/// Reusable PCG work vectors (allocated once on first reuse attempt).
#[derive(Default)]
pub(super) struct PcgScratch {
    pub scale: Vec<f64>,
    pub inv_diag: Vec<f64>,
    pub scaled_r: Vec<f64>,
    pub r: Vec<f64>,
    pub z: Vec<f64>,
    pub p: Vec<f64>,
    pub ap: Vec<f64>,
}

impl PcgScratch {
    pub(super) fn bytes(&self) -> usize {
        8 * (self.scale.capacity()
            + self.inv_diag.capacity()
            + self.scaled_r.capacity()
            + self.r.capacity()
            + self.z.capacity()
            + self.p.capacity()
            + self.ap.capacity())
    }
}

#[derive(Clone, Copy)]
pub(super) struct PcgSettings {
    pub tol: f64,
    pub max_iters: usize,
    pub abort_iter1: f64,
    pub abort_iter2: f64,
    pub diag_scale: bool,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DriftCheck {
    pub rel_frob: f64,
    pub diag_rmax: f64,
    pub diag_gt_2: usize,
    pub off_unchanged: bool,
    pub invalid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PcgOutcome {
    Converged { iters: usize },
    AbortIter1,
    AbortIter2,
    AbortMax { iters: usize },
    Breakdown { iters: usize },
}

/// Compute `scale[i] = sqrt(d_ref[i] / d_new[i])` (or `1.0`), `inv_diag[i] = 1.0 / d_new[i]`,
/// and the relative Frobenius drift `||S A_new S - A_ref||_F / ||A_ref||_F` in O(nnz).
///
/// Short-circuits before scanning off-diagonals whenever both `diag_rmax > max_diag_rmax` and
/// `diag_gt_2 > max_diag_gt2` (meaning neither cross-step nor within-step guards can pass).
#[allow(clippy::too_many_arguments)]
pub(super) fn check_drift(
    pattern: &CsrPattern,
    ref_values: &[f64],
    new_values: &[f64],
    diag_scale: bool,
    max_diag_rmax: f64,
    max_diag_gt2: usize,
    threads: usize,
    scale: &mut Vec<f64>,
    inv_diag: &mut Vec<f64>,
) -> DriftCheck {
    let n = pattern.n;
    scale.resize(n, 1.0);
    inv_diag.resize(n, 0.0);

    let mut invalid = false;
    let mut diag_gt_2 = 0usize;
    let mut diag_rmax = 1.0f64;
    let mut diag_diff_sq = 0.0f64;
    let mut diag_ref_sq = 0.0f64;

    let row_ptr = &pattern.row_ptr;
    let col_idx = &pattern.col_idx;

    for i in 0..n {
        let p = row_ptr[i];
        let d_ref = ref_values[p];
        let d_new = new_values[p];
        if !(d_new > 0.0 && d_new.is_finite() && d_ref > 0.0 && d_ref.is_finite()) {
            invalid = true;
            break;
        }
        inv_diag[i] = d_new.recip();
        if d_ref.to_bits() != d_new.to_bits() {
            let r = (d_new / d_ref).max(d_ref / d_new);
            if r > diag_rmax {
                diag_rmax = r;
            }
            if r > 2.0 {
                diag_gt_2 += 1;
            }
            if diag_rmax > max_diag_rmax && diag_gt_2 > max_diag_gt2 {
                return DriftCheck {
                    rel_frob: f64::INFINITY,
                    diag_rmax,
                    diag_gt_2,
                    off_unchanged: false,
                    invalid: false,
                };
            }
            scale[i] = if diag_scale {
                (d_ref / d_new).sqrt()
            } else {
                1.0
            };
        } else {
            scale[i] = 1.0;
        }
        diag_ref_sq += d_ref * d_ref;
        if !diag_scale {
            let dd = d_new - d_ref;
            diag_diff_sq += dd * dd;
        }
    }
    if invalid {
        return DriftCheck {
            rel_frob: f64::INFINITY,
            diag_rmax: f64::INFINITY,
            diag_gt_2,
            off_unchanged: false,
            invalid: true,
        };
    }

    let row_scan = |range: std::ops::Range<usize>| -> (f64, f64, bool, bool) {
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut off_unchanged = true;
        let mut bad = false;
        for row in range {
            let start = row_ptr[row] + 1;
            let end = row_ptr[row + 1];
            let si = scale[row];
            for k in start..end {
                let v_new = new_values[k];
                if !v_new.is_finite() {
                    bad = true;
                    break;
                }
                let v_ref = ref_values[k];
                if v_new.to_bits() != v_ref.to_bits() {
                    off_unchanged = false;
                }
                let scaled = if diag_scale {
                    si * scale[col_idx[k]] * v_new
                } else {
                    v_new
                };
                let dv = scaled - v_ref;
                diff_sq += 2.0 * dv * dv;
                ref_sq += 2.0 * v_ref * v_ref;
            }
            if bad {
                break;
            }
        }
        (diff_sq, ref_sq, off_unchanged, bad)
    };

    let (off_diff_sq, off_ref_sq, off_unchanged, bad) = {
        #[cfg(feature = "faer-parallel")]
        if threads > 1 && n >= 16_384 {
            use rayon::prelude::*;
            let chunks = (threads * 4).min(n);
            let chunk = n.div_ceil(chunks);
            (0..chunks)
                .into_par_iter()
                .map(|c| {
                    let lo = c * chunk;
                    let hi = (lo + chunk).min(n);
                    if lo < hi {
                        row_scan(lo..hi)
                    } else {
                        (0.0, 0.0, true, false)
                    }
                })
                .reduce(
                    || (0.0, 0.0, true, false),
                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 && b.2, a.3 || b.3),
                )
        } else {
            row_scan(0..n)
        }
        #[cfg(not(feature = "faer-parallel"))]
        {
            let _ = threads;
            row_scan(0..n)
        }
    };

    if bad {
        return DriftCheck {
            rel_frob: f64::INFINITY,
            diag_rmax,
            diag_gt_2,
            off_unchanged: false,
            invalid: true,
        };
    }

    let total_ref = diag_ref_sq + off_ref_sq;
    let total_diff = diag_diff_sq + off_diff_sq;
    let rel_frob = if total_ref > 0.0 {
        (total_diff / total_ref).sqrt()
    } else {
        0.0
    };
    DriftCheck {
        rel_frob,
        diag_rmax,
        diag_gt_2,
        off_unchanged,
        invalid: false,
    }
}

/// Symmetric SpMV `y = A x` using `SymTranspose` in parallel when available, else serial scatter.
pub(super) fn matvec(
    pattern: &CsrPattern,
    transpose: Option<&SymTranspose>,
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
    threads: usize,
) {
    let n = pattern.n;
    #[cfg(feature = "faer-parallel")]
    if threads > 1
        && n >= 16_384
        && let Some(tr) = transpose
    {
        use rayon::prelude::*;
        let row_ptr = &pattern.row_ptr;
        let col_idx = &pattern.col_idx;
        let col_start = &tr.col_start;
        let upper_row = &tr.upper_row;
        let upper_idx = &tr.upper_idx;
        let chunk = n.div_ceil(threads * 4).max(256);
        y.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(block, y_chunk)| {
                let first = block * chunk;
                for (off, dst) in y_chunk.iter_mut().enumerate() {
                    let i = first + off;
                    let start = row_ptr[i];
                    let end = row_ptr[i + 1];
                    let mut sum = values[start] * x[i];
                    for k in start + 1..end {
                        sum += values[k] * x[col_idx[k]];
                    }
                    let ts = col_start[i];
                    let te = col_start[i + 1];
                    for t in ts..te {
                        sum += values[upper_idx[t] as usize] * x[upper_row[t] as usize];
                    }
                    *dst = sum;
                }
            });
        return;
    }
    let _ = (transpose, threads);
    y.fill(0.0);
    let row_ptr = &pattern.row_ptr;
    let col_idx = &pattern.col_idx;
    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        let xi = x[i];
        let mut yi = y[i] + values[start] * xi;
        for k in start + 1..end {
            let aij = values[k];
            let j = col_idx[k];
            yi += aij * x[j];
            y[j] += aij * xi;
        }
        y[i] = yi;
    }
}

fn dot(a: &[f64], b: &[f64], threads: usize) -> f64 {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && a.len() >= 32_768 {
        use rayon::prelude::*;
        let chunk = a.len().div_ceil(threads * 4).max(1024);
        return a
            .par_chunks(chunk)
            .zip(b.par_chunks(chunk))
            .map(|(ac, bc)| ac.iter().zip(bc).map(|(x, y)| x * y).sum::<f64>())
            .sum();
    }
    let _ = threads;
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norms_sq(v: &[f64], inv_diag: &[f64], threads: usize) -> (f64, f64) {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && v.len() >= 32_768 {
        use rayon::prelude::*;
        let chunk = v.len().div_ceil(threads * 4).max(1024);
        return v
            .par_chunks(chunk)
            .zip(inv_diag.par_chunks(chunk))
            .map(|(vc, wc)| {
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                for (&x, &w) in vc.iter().zip(wc) {
                    let x2 = x * x;
                    s1 += x2;
                    s2 += x2 * w;
                }
                (s1, s2)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    }
    let _ = threads;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for (&x, &w) in v.iter().zip(inv_diag) {
        let x2 = x * x;
        s1 += x2;
        s2 += x2 * w;
    }
    (s1, s2)
}

fn scaled_norm(v: &[f64], inv_diag: Option<&[f64]>) -> f64 {
    let peak = match inv_diag {
        None => v.iter().map(|x| x.abs()).fold(0.0f64, f64::max),
        Some(w) => v
            .iter()
            .zip(w)
            .map(|(x, wi)| (x * wi.sqrt()).abs())
            .fold(0.0f64, f64::max),
    };
    if peak == 0.0 || !peak.is_finite() {
        return peak;
    }
    let sum: f64 = match inv_diag {
        None => v.iter().map(|x| (x / peak).powi(2)).sum(),
        Some(w) => v
            .iter()
            .zip(w)
            .map(|(x, wi)| (x * wi.sqrt() / peak).powi(2))
            .sum(),
    };
    peak * sum.sqrt()
}

fn safe_norms(v: &[f64], inv_diag: &[f64], threads: usize) -> (f64, f64) {
    let (s1, s2) = norms_sq(v, inv_diag, threads);
    let n1 = if s1.is_normal() || s1.is_nan() {
        s1.sqrt()
    } else {
        scaled_norm(v, None)
    };
    let n2 = if s2.is_normal() || s2.is_nan() {
        s2.sqrt()
    } else {
        scaled_norm(v, Some(inv_diag))
    };
    (n1, n2)
}

fn relative_from_sq(
    s1: f64,
    s2: f64,
    r: &[f64],
    inv_diag: &[f64],
    b_norm: f64,
    wb_norm: f64,
) -> f64 {
    let n1 = if s1.is_normal() || s1.is_nan() {
        s1.sqrt()
    } else {
        scaled_norm(r, None)
    };
    let n2 = if s2.is_normal() || s2.is_nan() {
        s2.sqrt()
    } else {
        scaled_norm(r, Some(inv_diag))
    };
    let plain = n1 / b_norm;
    let weighted = n2 / wb_norm;
    if plain.is_nan() || weighted.is_nan() {
        f64::INFINITY
    } else {
        plain.max(weighted)
    }
}

/// Solve `A_new * x = rhs` by FP64 PCG preconditioned by `S * (L L^T)^{-1} * S` with a hard
/// iteration cap and iter-1 / iter-2 abort fuses.
///
/// Assumes `scratch.scale` and `scratch.inv_diag` were already filled by [`check_drift`].
#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    pattern: &CsrPattern,
    transpose: Option<&SymTranspose>,
    values: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    settings: PcgSettings,
    scratch: &mut PcgScratch,
    mut apply_llt_inv: impl FnMut(&[f64], &mut [f64]),
) -> PcgOutcome {
    let n = pattern.n;
    let threads = settings.threads;
    x.fill(0.0);
    if rhs.iter().any(|v| !v.is_finite()) {
        return PcgOutcome::Breakdown { iters: 0 };
    }
    if rhs.iter().all(|&b| b == 0.0) {
        return PcgOutcome::Converged { iters: 0 };
    }
    let PcgScratch {
        scale,
        inv_diag,
        scaled_r,
        r,
        z,
        p,
        ap,
    } = scratch;

    let (b_norm, wb_norm) = safe_norms(rhs, inv_diag, threads);
    if !(b_norm > 0.0 && b_norm.is_finite() && wb_norm > 0.0 && wb_norm.is_finite()) {
        return PcgOutcome::Breakdown { iters: 0 };
    }

    r.clear();
    r.extend_from_slice(rhs);
    if settings.diag_scale {
        scaled_r.resize(n, 0.0);
    }
    z.resize(n, 0.0);
    p.resize(n, 0.0);
    ap.resize(n, 0.0);

    let mut last_rz = 1.0;
    for step in 0..settings.max_iters {
        // Apply preconditioner z = S * (L L^T)^{-1} * (S * r)
        if settings.diag_scale {
            for ((dst, &ri), &si) in scaled_r.iter_mut().zip(r.iter()).zip(scale.iter()) {
                *dst = ri * si;
            }
            apply_llt_inv(scaled_r, z);
            for (zi, &si) in z.iter_mut().zip(scale.iter()) {
                *zi *= si;
            }
        } else {
            apply_llt_inv(r, z);
        }

        let rz = dot(r, z, threads);
        if !(rz > 0.0 && rz.is_finite()) {
            return PcgOutcome::Breakdown { iters: step };
        }
        if step == 0 {
            p.copy_from_slice(z);
        } else {
            let beta = rz / last_rz;
            if !beta.is_finite() {
                return PcgOutcome::Breakdown { iters: step };
            }
            for (pi, &zi) in p.iter_mut().zip(z.iter()) {
                *pi = zi + beta * *pi;
            }
        }

        matvec(pattern, transpose, values, p, ap, threads);
        let p_ap = dot(p, ap, threads);
        let alpha = rz / p_ap;
        if !(alpha > 0.0 && alpha.is_finite()) {
            return PcgOutcome::Breakdown { iters: step };
        }

        // Fused update: x += alpha * p, r -= alpha * ap, and compute ||r||^2 and ||D^{-1/2} r||^2.
        let (s1, s2) = {
            #[cfg(feature = "faer-parallel")]
            if threads > 1 && n >= 32_768 {
                use rayon::prelude::*;
                let chunk = n.div_ceil(threads * 4).max(1024);
                x.par_chunks_mut(chunk)
                    .zip(r.par_chunks_mut(chunk))
                    .zip(p.par_chunks(chunk))
                    .zip(ap.par_chunks(chunk))
                    .zip(inv_diag.par_chunks(chunk))
                    .map(|((((xc, rc), pc), apc), wc)| {
                        let mut l1 = 0.0;
                        let mut l2 = 0.0;
                        for ((((xi, ri), &pi), &api), &wi) in
                            xc.iter_mut().zip(rc.iter_mut()).zip(pc).zip(apc).zip(wc)
                        {
                            *xi += alpha * pi;
                            let r_new = *ri - alpha * api;
                            *ri = r_new;
                            let r2 = r_new * r_new;
                            l1 += r2;
                            l2 += r2 * wi;
                        }
                        (l1, l2)
                    })
                    .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
            } else {
                let mut l1 = 0.0;
                let mut l2 = 0.0;
                for ((((xi, ri), &pi), &api), &wi) in x
                    .iter_mut()
                    .zip(r.iter_mut())
                    .zip(p.iter())
                    .zip(ap.iter())
                    .zip(inv_diag.iter())
                {
                    *xi += alpha * pi;
                    let r_new = *ri - alpha * api;
                    *ri = r_new;
                    let r2 = r_new * r_new;
                    l1 += r2;
                    l2 += r2 * wi;
                }
                (l1, l2)
            }
            #[cfg(not(feature = "faer-parallel"))]
            {
                let mut l1 = 0.0;
                let mut l2 = 0.0;
                for ((((xi, ri), &pi), &api), &wi) in x
                    .iter_mut()
                    .zip(r.iter_mut())
                    .zip(p.iter())
                    .zip(ap.iter())
                    .zip(inv_diag.iter())
                {
                    *xi += alpha * pi;
                    let r_new = *ri - alpha * api;
                    *ri = r_new;
                    let r2 = r_new * r_new;
                    l1 += r2;
                    l2 += r2 * wi;
                }
                (l1, l2)
            }
        };

        let done = step + 1;
        let now = relative_from_sq(s1, s2, r, inv_diag, b_norm, wb_norm);
        if now <= settings.tol {
            // Confirm on the true residual b - A x.
            matvec(pattern, transpose, values, x, ap, threads);
            for (api, &bi) in ap.iter_mut().zip(rhs) {
                *api = bi - *api;
            }
            let (ts1, ts2) = norms_sq(ap, inv_diag, threads);
            let true_rel = relative_from_sq(ts1, ts2, ap, inv_diag, b_norm, wb_norm);
            if true_rel <= settings.tol {
                return PcgOutcome::Converged { iters: done };
            }
            // Recurrence drifted slightly; if we have budget left, restart residual from true r.
            if done < settings.max_iters {
                r.copy_from_slice(ap);
            }
        }
        if done == 1 && now > settings.abort_iter1 {
            return PcgOutcome::AbortIter1;
        }
        if done == 2 && now > settings.abort_iter2 {
            return PcgOutcome::AbortIter2;
        }
        last_rz = rz;
    }
    PcgOutcome::AbortMax {
        iters: settings.max_iters,
    }
}
