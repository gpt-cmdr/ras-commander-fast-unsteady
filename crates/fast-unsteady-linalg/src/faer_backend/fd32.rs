//! Single-precision sparse LU with double-precision residuals and two correction solves.
//!
//! Calls `faer::sparse::linalg::lu::simplicial` directly (avoiding `lu::supernodal`) so zero FMA
//! (`pulp::x86::V3`) instructions are emitted into the binary.

use crate::{CsrPattern, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::colamd;
use faer::sparse::linalg::lu::simplicial::{self, SimplicialLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};

pub struct FaerFd32 {
    pattern: CsrPattern,
    col_perm_fwd: Vec<usize>,
    col_perm_inv: Vec<usize>,
    row_perm_fwd: Vec<usize>,
    row_perm_inv: Vec<usize>,
    lu: SimplicialLu<usize, f32>,
    buffer: MemBuffer,
    correction: Vec<f32>,
    refined: Vec<f64>,
}

impl FaerFd32 {
    pub fn fd32(pattern: CsrPattern, _cores: i64) -> Result<Self, SolverError> {
        pattern.validate()?;
        let n = pattern.n;
        let sym = transposed(&pattern);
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
        .map_err(|e| SolverError::Backend(format!("faer analysis: {e:?}")))?;
        let scratch = simplicial::factorize_simplicial_numeric_lu_scratch::<usize, f32>(n, n).or(
            simplicial::solve_transpose_in_place_scratch::<usize, f32>(n, 1, Par::Seq),
        );
        Ok(Self {
            pattern,
            col_perm_fwd,
            col_perm_inv,
            row_perm_fwd: vec![0usize; n],
            row_perm_inv: vec![0usize; n],
            lu: SimplicialLu::new(),
            buffer: MemBuffer::new(scratch),
            correction: vec![0.0; n],
            refined: vec![0.0; n],
        })
    }

    pub fn factor_solve_fd32(
        &mut self,
        values: &[f32],
        rhs: &[f32],
        x: &mut [f32],
    ) -> Result<(), SolverError> {
        let n = self.pattern.n;
        if values.len() != self.pattern.nnz() || rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("faer FD system".into()));
        }
        let matrix = SparseColMatRef::new(transposed(&self.pattern), values);
        let col_perm = PermRef::new_checked(&self.col_perm_fwd, &self.col_perm_inv, n);
        simplicial::factorize_simplicial_numeric_lu(
            &mut self.row_perm_fwd,
            &mut self.row_perm_inv,
            &mut self.lu,
            matrix,
            col_perm,
            MemStack::new(&mut self.buffer),
        )
        .map_err(|e| SolverError::Backend(format!("faer factorization: {e:?}")))?;
        let row_perm = PermRef::new_checked(&self.row_perm_fwd, &self.row_perm_inv, n);
        let mut solve = |v: &mut [f32]| {
            self.lu.solve_transpose_in_place_with_conj(
                row_perm,
                col_perm,
                Conj::No,
                MatMut::from_column_major_slice_mut(v, n, 1),
                Par::Seq,
                MemStack::new(&mut self.buffer),
            );
        };
        x.copy_from_slice(rhs);
        solve(x);
        // faer's simplicial LU returns Ok on an exact zero pivot (faer issue #339 on Codeberg);
        // the solve then divides by zero. Report it instead of returning a non-finite result.
        if let Some(row) = x.iter().position(|v| !v.is_finite()) {
            return Err(SolverError::ZeroPivot { row });
        }
        for (dest, &value) in self.refined.iter_mut().zip(x.iter()) {
            *dest = f64::from(value);
        }
        for _ in 0..2 {
            for (row, (residual, &b)) in self.correction.iter_mut().zip(rhs).enumerate() {
                let slots = self.pattern.row_ptr[row]..self.pattern.row_ptr[row + 1];
                let ax = slots
                    .map(|k| f64::from(values[k]) * self.refined[self.pattern.col_idx[k]])
                    .sum::<f64>();
                *residual = (f64::from(b) - ax) as f32;
            }
            solve(&mut self.correction);
            for (value, &correction) in self.refined.iter_mut().zip(&self.correction) {
                *value += f64::from(correction);
            }
        }
        for (dest, value) in x.iter_mut().zip(&self.refined) {
            *dest = *value as f32;
        }
        Ok(())
    }
}

// Compressed rows of A already have the compressed-column layout of A transpose.
fn transposed(p: &CsrPattern) -> SymbolicSparseColMatRef<'_, usize> {
    SymbolicSparseColMatRef::new_checked(p.n, p.n, &p.row_ptr, None, &p.col_idx)
}
