//! Reuses the skyline assembly and maps each stored coefficient into native CSR order.

use crate::Refusal;
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};

use std::sync::atomic::{AtomicU8, Ordering};

const MKL_NAME: &str = "oneMKL PARDISO f32";
const FAER_NAME: &str = "faer sparse LU f32 (two refinement steps)";

/// Sparse linear-solver backend for FD 1D plans that select the PARDISO solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseBackend {
    /// oneMKL PARDISO (the HEC-RAS solver; the parity backend).
    Mkl,
    /// faer sparse LU (pure Rust; not bitwise against native).
    Faer,
}

impl SparseBackend {
    /// Whether this build links the backend.
    pub fn available(self) -> bool {
        match self {
            Self::Mkl => cfg!(feature = "mkl-link"),
            Self::Faer => cfg!(feature = "faer"),
        }
    }

    /// The build's default: oneMKL when linked, else faer.
    pub fn default_available() -> Option<Self> {
        [Self::Mkl, Self::Faer].into_iter().find(|b| b.available())
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mkl => MKL_NAME,
            Self::Faer => FAER_NAME,
        }
    }
}

/// 0 = build default, 1 = oneMKL, 2 = faer.
static REQUESTED: AtomicU8 = AtomicU8::new(0);

/// Choose the FD 1D sparse backend for this process. Returns an error, and changes nothing,
/// when the build does not contain the backend.
pub fn set_sparse_backend(backend: SparseBackend) -> Result<(), String> {
    if !backend.available() {
        return Err(format!(
            "FD 1D sparse backend {} is unavailable in this build",
            backend.name()
        ));
    }
    let code = match backend {
        SparseBackend::Mkl => 1,
        SparseBackend::Faer => 2,
    };
    REQUESTED.store(code, Ordering::Relaxed);
    Ok(())
}

/// The backend FD 1D PARDISO plans use in this process.
pub fn sparse_backend() -> Option<SparseBackend> {
    match REQUESTED.load(Ordering::Relaxed) {
        1 => Some(SparseBackend::Mkl),
        2 => Some(SparseBackend::Faer),
        _ => SparseBackend::default_available(),
    }
}

pub(crate) fn backend_name() -> &'static str {
    sparse_backend().map_or("unavailable", SparseBackend::name)
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
enum Backend {
    // Boxed: built once per run, and the two backends differ greatly in size.
    #[cfg(feature = "mkl-link")]
    Mkl(Box<fast_unsteady_linalg::pardiso::PardisoFd32>),
    #[cfg(feature = "faer")]
    Faer(Box<fast_unsteady_linalg::faer_backend::FaerFd32>),
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
impl Backend {
    fn fd32(
        pattern: fast_unsteady_linalg::CsrPattern,
        cores: i64,
    ) -> Result<Self, fast_unsteady_linalg::SolverError> {
        match sparse_backend() {
            #[cfg(feature = "mkl-link")]
            Some(SparseBackend::Mkl) => {
                fast_unsteady_linalg::pardiso::PardisoFd32::fd32(pattern, cores)
                    .map(|b| Self::Mkl(Box::new(b)))
            }
            #[cfg(feature = "faer")]
            Some(SparseBackend::Faer) => {
                fast_unsteady_linalg::faer_backend::FaerFd32::fd32(pattern, cores)
                    .map(|b| Self::Faer(Box::new(b)))
            }
            _ => Err(fast_unsteady_linalg::SolverError::Unavailable(
                "no FD 1D sparse backend in this build".into(),
            )),
        }
    }

    fn factor_solve_fd32(
        &mut self,
        values: &[f32],
        rhs: &mut [f32],
        x: &mut [f32],
    ) -> Result<(), fast_unsteady_linalg::SolverError> {
        match self {
            #[cfg(feature = "mkl-link")]
            Self::Mkl(b) => b.factor_solve_fd32(values, rhs, x),
            #[cfg(feature = "faer")]
            Self::Faer(b) => b.factor_solve_fd32(values, rhs, x),
        }
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub(crate) struct SparseSolver {
    slots: Vec<usize>,
    values: Vec<f32>,
    backend: Backend,
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
impl SparseSolver {
    pub(crate) fn new(profile: &SkylineProfile, cores: i64) -> Result<Self, Refusal> {
        use fast_unsteady_linalg::CsrPattern;

        let n = profile.n();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut slots = Vec::new();
        for row in 1..=n {
            row_ptr.push(col_idx.len());
            let dense = row - profile.left(row)..=(row + profile.right(row)).min(n);
            for col in dense.chain(profile.far_columns(row).iter().copied()) {
                if let Some(slot) = profile.index(row, col) {
                    col_idx.push(col - 1);
                    slots.push(slot);
                }
            }
        }
        row_ptr.push(col_idx.len());
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        let backend = Backend::fd32(pattern, cores)
            .map_err(|e| Refusal::invalid(format!("{}: {e}", backend_name())))?;
        Ok(Self {
            values: vec![0.0; slots.len()],
            slots,
            backend,
        })
    }

    pub(crate) fn solve(
        &mut self,
        system: &mut SkylineSystem,
        x: &mut [f32],
    ) -> Result<(), Refusal> {
        for (value, &slot) in self.values.iter_mut().zip(&self.slots) {
            *value = system.a[slot];
        }
        let name = backend_name();
        self.backend
            .factor_solve_fd32(&self.values, &mut system.rhs, x)
            .map_err(|e| Refusal::invalid(format!("{name}: {e}")))
    }
}

#[cfg(not(any(feature = "faer", feature = "mkl-link")))]
pub(crate) enum SparseSolver {}

#[cfg(not(any(feature = "faer", feature = "mkl-link")))]
impl SparseSolver {
    pub(crate) fn new(_: &SkylineProfile, _: i64) -> Result<Self, Refusal> {
        Err(Refusal::unsupported(
            "plan.pardiso_solver",
            "sparse solver unavailable",
            "P2",
        ))
    }

    pub(crate) fn solve(&mut self, _: &mut SkylineSystem, _: &mut [f32]) -> Result<(), Refusal> {
        match *self {}
    }
}
