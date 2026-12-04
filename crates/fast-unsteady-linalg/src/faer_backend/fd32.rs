//! Single-precision sparse LU with double-precision residuals and two correction solves.

use crate::{CsrPattern, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::lu::{NumericLu, SymbolicLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};

pub struct FaerFd32 {
    pattern: CsrPattern,
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f32>,
    buffer: MemBuffer,
    correction: Vec<f32>,
    refined: Vec<f64>,
}

impl FaerFd32 {
    pub fn fd32(pattern: CsrPattern, _cores: i64) -> Result<Self, SolverError> {
        pattern.validate()?;
        let symbolic = factorize_symbolic_lu(transposed(&pattern), Default::default())
            .map_err(|e| SolverError::Backend(format!("faer analysis: {e:?}")))?;
        let scratch = symbolic
            .factorize_numeric_lu_scratch::<f32>(Par::Seq, Default::default())
            .or(symbolic.solve_transpose_in_place_scratch::<f32>(1, Par::Seq));
        let n = pattern.n;
        Ok(Self {
            pattern,
            symbolic,
            numeric: NumericLu::new(),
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
        let lu = self
            .symbolic
            .factorize_numeric_lu(
                &mut self.numeric,
                matrix,
                Par::Seq,
                MemStack::new(&mut self.buffer),
                Default::default(),
            )
            .map_err(|e| SolverError::Backend(format!("faer factorization: {e:?}")))?;
        let mut solve = |v: &mut [f32]| {
            lu.solve_transpose_in_place_with_conj(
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
