//! Equilibration and PCG for faer's fixed-pattern sparse Cholesky backend.

use crate::CsrPattern;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::cholesky::{LltNumericPlan, LltRef, SymbolicCholesky};
use faer::{Conj, MatMut, Par};

const TOL: f64 = 1e-12;
const MAX_ITERS: usize = 6;

pub(super) struct MixedFactor {
    scale: Vec<f64>,
    scaled_input: Vec<f32>,
    values: Vec<f32>,
    scratch: MemBuffer,
    scratch_bytes: usize,
    scaled_rhs: Vec<f32>,
    r: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    z: Vec<f64>,
}

impl MixedFactor {
    pub(super) fn new(symbolic: &SymbolicCholesky<u32>, nnz: usize, par: Par) -> Self {
        let n = symbolic.nrows();
        let layout = symbolic
            .factorize_numeric_llt_with_plan_scratch::<f32>(par, Default::default())
            .or(symbolic.solve_in_place_scratch::<f32>(1, par));
        Self {
            scale: vec![0.0; n],
            scaled_input: vec![0.0; nnz],
            values: vec![0.0; symbolic.len_val()],
            scratch: MemBuffer::new(layout),
            scratch_bytes: layout.size_bytes(),
            scaled_rhs: vec![0.0; n],
            r: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
            z: vec![0.0; n],
        }
    }

    pub(super) fn bytes(&self) -> usize {
        8 * (5 * self.scale.len())
            + 4 * (self.scaled_input.len() + self.values.len() + self.scaled_rhs.len())
            + self.scratch_bytes
    }

    pub(super) fn factor(
        &mut self,
        symbolic: &SymbolicCholesky<u32>,
        plan: &LltNumericPlan<u32>,
        pattern: &CsrPattern,
        input: &[f64],
        par: Par,
    ) -> bool {
        // S = diag(A)^(-1/2). Store the unit diagonal of SAS exactly before rounding
        // the off-diagonals to f32. See SymmetricEquilibration (EQ.1-EQ.6).
        for (&slot, s) in pattern.row_ptr.iter().zip(&mut self.scale) {
            let diagonal = input[slot];
            if !diagonal.is_normal() || diagonal <= 0.0 {
                return false;
            }
            *s = diagonal.sqrt().recip();
        }
        for (i, row) in pattern.row_ptr.windows(2).enumerate() {
            let (start, end) = (row[0], row[1]);
            self.scaled_input[start] = 1.0;
            let off_diagonal = start + 1..end;
            let row_scale = self.scale[i];
            for ((out, &aij), &j) in self.scaled_input[off_diagonal.clone()]
                .iter_mut()
                .zip(&input[off_diagonal.clone()])
                .zip(&pattern.col_idx[off_diagonal])
            {
                let scaled = ((row_scale * aij) * self.scale[j]) as f32;
                if !scaled.is_finite() {
                    return false;
                }
                *out = scaled;
            }
        }
        symbolic
            .factorize_numeric_llt_with_plan(
                &mut self.values,
                &self.scaled_input,
                plan,
                Default::default(), // Unshifted, with no pivot regularization.
                par,
                MemStack::new(&mut self.scratch),
                Default::default(),
            )
            .is_ok()
            && self.values.iter().all(|v| v.is_finite())
    }

    fn precondition(&mut self, symbolic: &SymbolicCholesky<u32>, par: Par) -> bool {
        // Apply S L^(-T) L^(-1) S without casting the absolute magnitude of Sr to f32.
        let peak = self
            .r
            .iter()
            .zip(&self.scale)
            .map(|(r, s)| (r * s).abs())
            .fold(0.0, f64::max);
        if !peak.is_finite() || peak == 0.0 {
            return false;
        }
        for ((v, r), s) in self.scaled_rhs.iter_mut().zip(&self.r).zip(&self.scale) {
            *v = ((r * s) / peak) as f32;
        }
        LltRef::new(symbolic, &self.values).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut self.scaled_rhs, self.r.len(), 1),
            par,
            MemStack::new(&mut self.scratch),
        );
        for ((z, &v), s) in self.z.iter_mut().zip(&self.scaled_rhs).zip(&self.scale) {
            *z = (f64::from(v) * peak) * s;
        }
        true
    }

    pub(super) fn solve(
        &mut self,
        symbolic: &SymbolicCholesky<u32>,
        par: Par,
        matrix: (&CsrPattern, &[f64]),
        rhs: &[f64],
        x: &mut [f64],
        total_iters: &mut u64,
    ) -> bool {
        x.fill(0.0);
        if rhs.iter().all(|&b| b == 0.0) {
            return true;
        }
        let b_norm = norm(rhs.iter().copied());
        let sb_norm = norm(rhs.iter().zip(&self.scale).map(|(b, s)| b * s));
        if !b_norm.is_finite() || !sb_norm.is_finite() || b_norm == 0.0 || sb_norm == 0.0 {
            return false;
        }
        let converged = |r: &[f64], scale: &[f64]| {
            norm(r.iter().copied()) / b_norm <= TOL
                && norm(r.iter().zip(scale).map(|(r, s)| r * s)) / sb_norm <= TOL
        };

        self.r.copy_from_slice(rhs);
        let mut last_rz = 1.0;
        for step in 0..MAX_ITERS {
            if !self.precondition(symbolic, par) {
                return false;
            }
            let rz = dot(&self.r, &self.z);
            if !rz.is_finite() || rz <= 0.0 {
                return false;
            }
            if step == 0 {
                self.p.copy_from_slice(&self.z);
            } else {
                let beta = rz / last_rz;
                if !beta.is_finite() {
                    return false;
                }
                for (p, z) in self.p.iter_mut().zip(&self.z) {
                    *p = *z + beta * *p;
                }
            }

            let (pattern, values) = matrix;
            matvec(pattern, values, &self.p, &mut self.ap);
            let alpha = rz / dot(&self.p, &self.ap);
            if !alpha.is_finite() || alpha <= 0.0 {
                return false;
            }
            for (i, x) in x.iter_mut().enumerate() {
                *x += alpha * self.p[i];
                self.r[i] -= alpha * self.ap[i];
            }
            *total_iters += 1;

            if converged(&self.r, &self.scale) {
                // Verify the true residual in both units, independent of the PCG recurrence.
                matvec(pattern, values, x, &mut self.ap);
                for (r, b) in self.ap.iter_mut().zip(rhs) {
                    *r = b - *r;
                }
                return converged(&self.ap, &self.scale);
            }
            last_rz = rz;
        }
        false
    }
}

pub(super) fn matvec(pattern: &CsrPattern, values: &[f64], x: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for (i, row) in pattern.row_ptr.windows(2).enumerate() {
        let (start, end) = (row[0], row[1]);
        let xi = x[i];
        let mut yi = y[i] + values[start] * xi;
        let off_diagonal = start + 1..end;
        for (&aij, &j) in values[off_diagonal.clone()]
            .iter()
            .zip(&pattern.col_idx[off_diagonal])
        {
            yi += aij * x[j];
            y[j] += aij * xi;
        }
        y[i] = yi;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let square: f64 = values.clone().map(|v| v * v).sum();
    if square.is_normal() || square.is_nan() {
        return square.sqrt();
    }
    // Recompute with a magnitude scale if squaring underflows or overflows.
    let peak = values.clone().map(f64::abs).fold(0.0, f64::max);
    if peak == 0.0 || !peak.is_finite() {
        return peak;
    }
    peak * values.map(|v| (v / peak).powi(2)).sum::<f64>().sqrt()
}
