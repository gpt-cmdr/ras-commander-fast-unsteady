//! FD1D's one-based, single-precision PARDISO path.

use super::{MatrixType, PardisoSolver, phase};
use crate::{CsrPattern, Precision, SolverError};

unsafe extern "C" {
    fn MKL_Set_Num_Threads_Local(threads: i32) -> i32;
}

// The saved setting belongs to this thread. Keep the guard !Send and !Sync.
struct LocalThreads(i32, std::marker::PhantomData<*mut ()>);

impl LocalThreads {
    fn set(threads: i32) -> Self {
        // SAFETY: callers supply a positive LP64 thread count. The
        // returned value is the previous setting of this calling thread.
        let previous = unsafe { MKL_Set_Num_Threads_Local(threads) };
        Self(previous, std::marker::PhantomData)
    }
}

impl Drop for LocalThreads {
    fn drop(&mut self) {
        // SAFETY: restore the previous setting returned by MKL on this same thread.
        unsafe { MKL_Set_Num_Threads_Local(self.0) };
    }
}

pub struct PardisoFd32 {
    solver: PardisoSolver,
    cores: i32,
}

impl PardisoFd32 {
    pub fn fd32(pattern: CsrPattern, cores: i64) -> Result<Self, SolverError> {
        pattern.validate()?;
        let to_int = |v: usize| {
            i32::try_from(v).map_err(|_| SolverError::Pattern("index exceeds MKL LP64".into()))
        };
        let with_origin = |indices: Vec<usize>| {
            indices
                .into_iter()
                .map(|v| to_int(v + 1))
                .collect::<Result<Vec<_>, _>>()
        };
        let cores = if cores > 0 {
            i32::try_from(cores).map_err(|_| SolverError::Pattern("invalid 1D Cores".into()))?
        } else {
            to_int(std::thread::available_parallelism().map_or(1, usize::from))?
        };
        let mut solver = PardisoSolver::new(MatrixType::RealNonsym, Precision::Single);
        solver.n = to_int(pattern.n)?;
        solver.ia = with_origin(pattern.row_ptr)?;
        solver.ja = with_origin(pattern.col_idx)?;
        solver.init();
        // The public defaults are for a general nonsymmetric matrix. Set the native FD1D
        // overrides and keep one-based CSR, matching the captured phase-13 and phase-23 calls.
        solver.iparm[2] = cores;
        solver.iparm[23] = 1;
        solver.iparm[super::iparm::ZERO_BASED] = 0;
        Ok(Self { solver, cores })
    }

    pub fn factor_solve_fd32(
        &mut self,
        values: &[f32],
        rhs: &mut [f32],
        x: &mut [f32],
    ) -> Result<(), SolverError> {
        let s = &mut self.solver;
        let n = s.n as usize;
        if values.len() != s.ja.len() || rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("PARDISO FD system".into()));
        }
        let phase = if s.analysed {
            phase::FACTOR_SOLVE
        } else {
            phase::ANALYSIS_FACTOR_SOLVE
        };
        let _threads = LocalThreads::set(self.cores);
        s.analysed = true; // release the handle even if MKL reports a partial failure
        s.call_with_values(
            phase,
            values.as_ptr().cast(),
            rhs.as_mut_ptr().cast(),
            x.as_mut_ptr().cast(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::LocalThreads;

    #[test]
    fn local_thread_count_is_restored_on_unwind() {
        // This test bypasses PardisoSolver::new and may be the first MKL call in the process.
        assert_eq!(
            crate::mkl_sequential_layer(),
            Some(crate::MKL_THREADING_SEQUENTIAL)
        );
        let _outer = LocalThreads::set(1);
        let panic = std::panic::catch_unwind(|| {
            let _inner = LocalThreads::set(2);
            panic!("interrupted synchronous call")
        });
        assert!(panic.is_err());
        let observed = LocalThreads::set(1);
        assert_eq!(observed.0, 1);
    }
}
