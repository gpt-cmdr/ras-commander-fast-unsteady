//! Pure-Rust sparse LU through `faer` (feature `faer`).
//!
//! The candidate default backend once it meets the accuracy and speed bars on matrices captured
//! from native runs (ASSESSMENT §7a: within 1.5x of PARDISO at p95 size). Thread determinism is
//! not documented upstream, so parity runs keep it single-threaded until measured.

mod fd32;
pub use fd32::FaerFd32;

use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};

/// The high-level faer calls here take their thread count from faer's process-wide setting,
/// which faer's `rayon` feature (our `faer-parallel`) sets to every core. These solves are
/// single-threaded (module docs), so the setting is pinned before each.
fn pin_one_thread() {
    faer::set_global_parallelism(faer::Par::Seq);
}

#[derive(Default)]
pub struct FaerSolver {
    pattern: Option<CsrPattern>,
    lu: Option<faer::sparse::linalg::solvers::Lu<usize, f64>>,
}

impl FaerSolver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl LinearSolver for FaerSolver {
    fn name(&self) -> &'static str {
        "faer-sparse-lu"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        pattern.validate()?;
        self.pattern = Some(pattern.clone());
        self.lu = None;
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let p = self
            .pattern
            .as_ref()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if p != &matrix.pattern {
            return Err(SolverError::DimensionMismatch(
                "pattern differs from analysis".into(),
            ));
        }
        let mut triplets = Vec::with_capacity(p.nnz());
        for i in 0..p.n {
            for k in p.row_ptr[i]..p.row_ptr[i + 1] {
                triplets.push(Triplet::new(i, p.col_idx[k], matrix.values[k]));
            }
        }
        let a = SparseColMat::<usize, f64>::try_new_from_triplets(p.n, p.n, &triplets)
            .map_err(|e| SolverError::Backend(format!("faer assembly: {e:?}")))?;
        pin_one_thread();
        let lu = a
            .sp_lu()
            .map_err(|e| SolverError::Backend(format!("faer LU: {e:?}")))?;
        self.lu = Some(lu);
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let lu = self
            .lu
            .as_ref()
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let n = rhs.len();
        if x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let b = faer::Mat::<f64>::from_fn(n, 1, |i, _| rhs[i]);
        pin_one_thread();
        let sol = lu.solve(&b);
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = sol[(i, 0)];
        }
        // faer's simplicial LU returns Ok on an exact zero pivot (faer issue #339 on Codeberg).
        if let Some(row) = x.iter().position(|v| !v.is_finite()) {
            return Err(SolverError::ZeroPivot { row });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skyline::SkylineSolver;
    use crate::test_support::{banded, max_residual};

    #[test]
    fn agrees_with_skyline_reference() {
        let a = banded(60, 4);
        let b: Vec<f64> = (0..60).map(|i| (i as f64 * 0.3).cos()).collect();
        let mut f = FaerSolver::new();
        f.analyze(&a.pattern).unwrap();
        f.factor(&a).unwrap();
        let mut xf = vec![0.0; 60];
        f.solve(&b, &mut xf).unwrap();
        assert!(max_residual(&a, &xf, &b) < 1e-12);

        let mut s = SkylineSolver::new();
        s.analyze(&a.pattern).unwrap();
        s.factor(&a).unwrap();
        let mut xs = vec![0.0; 60];
        s.solve(&b, &mut xs).unwrap();
        let d = xf
            .iter()
            .zip(&xs)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        assert!(d < 1e-12, "max |x_faer - x_skyline| = {d}");
    }
}
