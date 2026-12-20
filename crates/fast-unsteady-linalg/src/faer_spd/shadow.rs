//! Accuracy diagnostic of the Path-Woodbury solve (`solver-stats` builds,
//! `FAST_UNSTEADY_FAER_WOODBURY_SHADOW=1`).
//!
//! The solver computes the update's solution and its refinements, then refactors and returns the
//! factored solution, so the run keeps the trajectory of a run without the update. Each
//! candidate and the factored solution are compared with a reference refined to convergence with
//! double-double residuals. One `WBSHADOW` line per solve goes to stderr.

use super::{FaerSpdSolver, SymCsr};
use crate::{LinearSolver, SolverError};

pub(super) struct Candidates {
    pub rank: usize,
    pub amplification: f64,
    /// The update's solution, then after each refinement step.
    pub x: Vec<Vec<f64>>,
}

/// `a * b = p + e` exactly (Dekker), barring overflow.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0;
    let p = a * b;
    let (ca, cb) = (SPLIT * a, SPLIT * b);
    let (ah, bh) = (ca - (ca - a), cb - (cb - b));
    let (al, bl) = (a - ah, b - bh);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// `rhs - A x` accumulated in double-double.
fn residual(csr: &SymCsr, values: &[f64], x: &[f64], rhs: &[f64], r: &mut [f64]) {
    for (i, ri) in r.iter_mut().enumerate() {
        let (mut hi, mut lo) = (rhs[i], 0.0);
        for k in csr.row_ptr[i]..csr.row_ptr[i + 1] {
            let (p, e) = two_product(-values[csr.val_idx[k] as usize], x[csr.col_idx[k] as usize]);
            let (s, f) = two_sum(hi, p);
            hi = s;
            lo += e + f;
        }
        *ri = hi + lo;
    }
}

impl FaerSpdSolver {
    /// Print the comparison for the last shadowed solve (`x` is the factored solution).
    pub(super) fn report_shadow(
        &mut self,
        values: &[f64],
        rhs: &[f64],
        x: &[f64],
    ) -> Result<(), SolverError> {
        let Some(candidates) = self.shadow.take() else {
            return Ok(());
        };
        let Some(csr) = self.analysis.as_mut().and_then(|a| a.sym_csr.take()) else {
            return Ok(());
        };
        let n = rhs.len();
        let (mut reference, mut r, mut d) = (x.to_vec(), vec![0.0; n], vec![0.0; n]);
        for _ in 0..3 {
            residual(&csr, values, &reference, rhs, &mut r);
            self.solve(&r, &mut d)?;
            for (a, b) in reference.iter_mut().zip(&d) {
                *a += b;
            }
        }
        let max = |v: &[f64]| v.iter().fold(0.0_f64, |m, a| m.max(a.abs()));
        let b_inf = max(rhs);
        let mut line = format!(
            "WBSHADOW rank={} amp={:.2e} b={b_inf:.2e} x={:.2e}",
            candidates.rank,
            candidates.amplification,
            max(&reference)
        );
        let names = ["wb0", "wb1", "wb2", "wb3"];
        let solutions = candidates
            .x
            .iter()
            .map(Vec::as_slice)
            .zip(names)
            .chain([(x, "chol"), (reference.as_slice(), "ref")]);
        for (v, name) in solutions {
            let (r_inf, backward) = csr.residual_backward_error(values, v, rhs, &mut r, 1);
            // Against the reference: largest and summed difference. Against the factored
            // solution: largest and summed difference, and rows that differ at all.
            let (mut em, mut es, mut cm, mut cs, mut rows) = (0.0_f64, 0.0, 0.0_f64, 0.0, 0usize);
            for ((&vi, &ti), &xi) in v.iter().zip(&reference).zip(x) {
                let (e, c) = ((vi - ti).abs(), (vi - xi).abs());
                em = em.max(e);
                es += e;
                cm = cm.max(c);
                cs += c;
                rows += usize::from(c != 0.0);
            }
            line += &format!(
                " | {name} r/b={:.1e} be={backward:.1e} err={em:.1e} errsum={es:.1e} dchol={cm:.1e} dcholsum={cs:.1e} rows={rows}",
                r_inf / b_inf.max(f64::MIN_POSITIVE)
            );
        }
        eprintln!("{line}");
        if let Some(a) = self.analysis.as_mut() {
            a.sym_csr = Some(csr);
        }
        Ok(())
    }
}
