//! Pure-Rust sparse LU through `faer` (feature `faer`).
//!
//! The candidate default backend once it meets the accuracy and speed bars on matrices captured
//! from native runs (ASSESSMENT §7a: within 1.5x of PARDISO at p95 size). Thread determinism is
//! not documented upstream, so parity runs keep it single-threaded until measured.

mod fd32;
pub use fd32::FaerFd32;

use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::colamd;
use faer::sparse::linalg::lu::simplicial::{self, SimplicialLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};

/// Pure-Rust sparse LU using `faer`'s simplicial LU (`lu::simplicial`) directly, avoiding
/// `lu::supernodal` so zero FMA (`pulp::x86::V3`) instructions are emitted into the binary.
#[derive(Default)]
pub struct FaerSolver {
    pattern: Option<CsrPattern>,
    col_perm_fwd: Vec<usize>,
    col_perm_inv: Vec<usize>,
    row_perm_fwd: Vec<usize>,
    row_perm_inv: Vec<usize>,
    lu: Option<SimplicialLu<usize, f64>>,
    buffer: Option<MemBuffer>,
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
        let n = pattern.n;
        let sym =
            SymbolicSparseColMatRef::new_checked(n, n, &pattern.row_ptr, None, &pattern.col_idx);
        let mut col_perm_fwd = vec![0usize; n];
        let mut col_perm_inv = vec![0usize; n];
        let mut ord_buf = MemBuffer::new(colamd::order_scratch::<usize>(n, n, pattern.nnz()));
        colamd::order(
            &mut col_perm_fwd,
            &mut col_perm_inv,
            sym,
            Default::default(),
            MemStack::new(&mut ord_buf),
        )
        .map_err(|e| SolverError::Backend(format!("faer COLAMD: {e:?}")))?;
        let scratch = simplicial::factorize_simplicial_numeric_lu_scratch::<usize, f64>(n, n).or(
            simplicial::solve_transpose_in_place_scratch::<usize, f64>(n, 1, Par::Seq),
        );
        self.pattern = Some(pattern.clone());
        self.col_perm_fwd = col_perm_fwd;
        self.col_perm_inv = col_perm_inv;
        self.row_perm_fwd = vec![0usize; n];
        self.row_perm_inv = vec![0usize; n];
        self.lu = None;
        self.buffer = Some(MemBuffer::new(scratch));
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
        let n = p.n;
        // Compressed rows of A already have the compressed-column layout of A^T; factoring A^T and
        // solving A = (A^T)^T avoids a triplet/transpose copy on every factorization.
        let sym = SymbolicSparseColMatRef::new_checked(n, n, &p.row_ptr, None, &p.col_idx);
        let mat_t = SparseColMatRef::new(sym, &matrix.values);
        let col_perm = PermRef::new_checked(&self.col_perm_fwd, &self.col_perm_inv, n);
        let mut lu = self.lu.take().unwrap_or_default();
        let buf = self
            .buffer
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        simplicial::factorize_simplicial_numeric_lu(
            &mut self.row_perm_fwd,
            &mut self.row_perm_inv,
            &mut lu,
            mat_t,
            col_perm,
            MemStack::new(buf),
        )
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
        if x.len() != n || self.row_perm_fwd.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let buf = self
            .buffer
            .as_mut()
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let row_perm = PermRef::new_checked(&self.row_perm_fwd, &self.row_perm_inv, n);
        let col_perm = PermRef::new_checked(&self.col_perm_fwd, &self.col_perm_inv, n);
        x.copy_from_slice(rhs);
        lu.solve_transpose_in_place_with_conj(
            row_perm,
            col_perm,
            Conj::No,
            MatMut::from_column_major_slice_mut(x, n, 1),
            Par::Seq,
            MemStack::new(buf),
        );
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
