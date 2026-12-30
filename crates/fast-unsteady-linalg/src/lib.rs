//! Linear solvers for the fast-unsteady engines.
//!
//! Every engine assembles a sparse, square system each iteration and hands it to a
//! [`LinearSolver`]. The trait follows the analyse / factor / solve split of direct sparse
//! solvers, so that a backend can reuse its symbolic analysis while the sparsity pattern is
//! unchanged (the native solver reuses PARDISO's symbolic analysis the same way; ASSESSMENT §7a).
//!
//! Backends:
//!
//! | Backend | Feature | Status |
//! |---|---|---|
//! | [`hec_skyline::SkylineSystem`] | always | Single-precision skyline elimination in the order specified for the HEC-RAS 7.0.2 1D finite-difference solver (P1-03); the parity path. Profile read from the geometry preprocessor. |
//! | [`skyline::SkylineSolver`] | always | Textbook profile (skyline) LU without pivoting. Reference only: its operation order is **not** parity-qualified against the native in-house skyline elimination; that comes from P1 prose specs. |
//! | `pardiso::PardisoSolver` | `mkl` | Typed MKL PARDISO bindings. Returns [`SolverError::Unavailable`] unless `mkl-link` is enabled. The intended parity backend. |
//! | `faer_backend::FaerSolver` | `faer` | Pure-Rust sparse LU, candidate default after the capture-and-replay benchmark. |
//! | `faer_spd::FaerSpdSolver` | `faer` | Pure-Rust sparse Cholesky for upper-triangular SPD systems. Default for Q1D; also used by the 2D engines. |
//! | [`amg::AmgSpdSolver`] | always | Opt-in, experimental pure-Rust $O(N)$ double-pairwise aggregation AMG-FCG (Notay 2010, full FP64) for upper-triangular SPD systems (`--solver amg`). Never the default; capped at L2; refused on the 2D SWE-ELM route. |
//! | [`jacobi::JacobiPcgSolver`] | always | Opt-in, experimental diagonal-preconditioned conjugate gradients for the SWE-ELM pressure systems (`FAST_UNSTEADY_CPU_SWE_JACOBI=1`), with faer behind it for a solve that does not converge. Never the default. |
//!
//! The interchange format is zero-based CSR ([`CsrPattern`], [`CsrMatrix`]).

pub mod amg;
pub mod hec_skyline;
pub mod jacobi;
pub mod settings;
pub mod skyline;
pub mod spd_reuse;

#[cfg(feature = "mkl")]
pub mod pardiso;

#[cfg(feature = "faer")]
mod faer_0fma;
#[cfg(feature = "faer")]
pub mod faer_backend;
#[cfg(feature = "faer")]
pub mod faer_spd;
#[cfg(feature = "faer")]
mod faer_subtree;
#[cfg(any(feature = "faer", feature = "mkl-link"))]
mod fp_mode;
#[cfg(feature = "faer")]
mod nd_order;

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// oneMKL threads asked for by [`request_mkl_threads`]; one selects the sequential layer.
static MKL_THREADS_REQUESTED: AtomicUsize = AtomicUsize::new(1);
/// `MKL_THREADING_SEQUENTIAL` and `MKL_THREADING_GNU` (mkl_service.h).
const MKL_THREADING_SEQUENTIAL: i32 = 1;
const MKL_THREADING_GNU: i32 = 3;

/// Ask for `threads` oneMKL threads for the solves that opt into them.
///
/// Must be called before the process's first oneMKL call, which fixes the threading layer.
/// Above one thread the GNU OpenMP layer (`libmkl_gnu_thread`, `libgomp`) is selected, on
/// Linux only; other platforms keep the sequential layer, as the staged runtime has no other.
/// Every oneMKL call stays on one thread unless its caller raises the thread-local count.
///
/// The count is at most the CPUs this process may use. OpenMP threads that share a CPU spin
/// against each other at every barrier: the diffusion-wave run of BaldEagle p19 took 40 s on
/// 4 CPUs with 4 threads and 1,792 s with 8.
pub fn request_mkl_threads(threads: usize) {
    if cfg!(target_os = "linux") {
        let cpus = std::thread::available_parallelism().map_or(threads, usize::from);
        MKL_THREADS_REQUESTED.store(threads.min(cpus).max(1), Relaxed);
    }
}

/// Whether the 2D PARDISO calls run with x86 subnormals flushed to zero
/// (`FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS=1`; off by default, read once).
///
/// The calling thread switches for the call only (`fp_mode`). oneMKL's OpenMP worker threads
/// take the mode of the thread that starts them, which is the first scoped call when the switch
/// is on, and run only oneMKL work.
pub fn mkl_flush_subnormals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| settings::switch("FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS", false))
}

/// The threads a solve that opts in may use: the requested count if oneMKL took a threaded
/// layer, one otherwise (also without `mkl-link`).
pub fn mkl_threads() -> usize {
    match mkl_sequential_layer() {
        Some(MKL_THREADING_GNU) => MKL_THREADS_REQUESTED.load(Relaxed),
        _ => 1,
    }
}

/// Select oneMKL's threading layer for this process: sequential (`mkl_sequential`), unless
/// [`request_mkl_threads`] asked for more than one thread first.
///
/// Every oneMKL call site in the workspace calls this first. oneMKL fixes its threading layer
/// at the first call into `mkl_rt`, so the layer applies to the whole process, and by default
/// no OpenMP runtime is loaded. The solvers run oneMKL at one thread, where the sequential
/// layer gives the same results as the threaded layer. Without `mkl-link` this does nothing.
/// Returns the layer oneMKL reports (1 = sequential, 3 = GNU OpenMP), or `None` without oneMKL.
pub fn mkl_sequential_layer() -> Option<i32> {
    #[cfg(feature = "mkl-link")]
    {
        use std::sync::OnceLock;
        // oneMKL `MKL_INTERFACE_LP64` (mkl_service.h).
        const MKL_INTERFACE_LP64: i32 = 0;
        #[link(name = "mkl_rt")]
        unsafe extern "C" {
            fn MKL_Set_Interface_Layer(code: i32) -> i32;
            fn MKL_Set_Threading_Layer(code: i32) -> i32;
            fn MKL_Set_Num_Threads(threads: i32);
            fn MKL_Set_Dynamic(flag: i32);
        }
        static LAYER: OnceLock<i32> = OnceLock::new();
        // SAFETY: documented oneMKL service calls with integer arguments; OnceLock makes them run
        // once, before this process's first other oneMKL call. Setting both layers here means
        // MKL_INTERFACE_LAYER / MKL_THREADING_LAYER in the environment cannot change them.
        Some(*LAYER.get_or_init(|| unsafe {
            MKL_Set_Interface_Layer(MKL_INTERFACE_LP64);
            if MKL_THREADS_REQUESTED.load(Relaxed) <= 1 {
                return MKL_Set_Threading_Layer(MKL_THREADING_SEQUENTIAL);
            }
            let layer = MKL_Set_Threading_Layer(MKL_THREADING_GNU);
            // One thread everywhere by default, whatever MKL_NUM_THREADS says; a solve that
            // opts in raises its thread-local count. No dynamic reduction of that count.
            MKL_Set_Num_Threads(1);
            MKL_Set_Dynamic(0);
            layer
        }))
    }
    #[cfg(not(feature = "mkl-link"))]
    {
        let _ = MKL_THREADING_SEQUENTIAL;
        None
    }
}

/// The oneMKL runtime this process loaded, as (year, update) and its version string, for example
/// `(2026, 1)` or `(2021, 3)`. `None` without `mkl-link`, or when the string has no version.
///
/// Bitwise parity with a HEC-RAS release can depend on the PARDISO build it shipped (HEC-RAS 6.6
/// ships oneMKL 2021.3), so the rule-set qualification reads this.
pub fn mkl_version() -> Option<((u32, u32), String)> {
    #[cfg(feature = "mkl-link")]
    {
        use std::sync::OnceLock;
        #[link(name = "mkl_rt")]
        unsafe extern "C" {
            fn MKL_Get_Version_String(buffer: *mut std::ffi::c_char, len: i32);
        }
        static VERSION: OnceLock<Option<((u32, u32), String)>> = OnceLock::new();
        VERSION
            .get_or_init(|| {
                mkl_sequential_layer();
                let mut buffer = [0 as std::ffi::c_char; 256];
                // SAFETY: oneMKL writes at most `len` bytes, NUL-terminated, into the buffer.
                unsafe { MKL_Get_Version_String(buffer.as_mut_ptr(), buffer.len() as i32) };
                // SAFETY: the buffer is NUL-terminated by oneMKL and by its zero initialisation.
                let text = unsafe { std::ffi::CStr::from_ptr(buffer.as_ptr()) }
                    .to_string_lossy()
                    .trim()
                    .to_owned();
                parse_mkl_version(&text).map(|v| (v, text))
            })
            .clone()
    }
    #[cfg(not(feature = "mkl-link"))]
    {
        None
    }
}

/// The `YYYY.U` release in a oneMKL version string.
pub fn parse_mkl_version(text: &str) -> Option<(u32, u32)> {
    let start = text.find("Version ")? + "Version ".len();
    let mut parts = text[start..].split(|c: char| !c.is_ascii_digit());
    let year = parts.next()?.parse().ok()?;
    let update = parts.next()?.parse().ok()?;
    Some((year, update))
}

/// Arithmetic precision a backend factors in. The native 1D finite-difference PARDISO option is
/// single precision (ASSESSMENT §7a); everything else is double.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Single,
    Double,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SolverError {
    /// The matrix and the analysed pattern, or the vectors, do not agree in size.
    DimensionMismatch(String),
    /// `factor` or `solve` was called before the step it depends on.
    OutOfOrder(&'static str),
    /// A zero (or non-finite) pivot was met at this row.
    ZeroPivot { row: usize },
    /// The pattern is not representable by this backend (for example, a missing diagonal).
    Pattern(String),
    /// The backend is compiled without the library it needs.
    Unavailable(String),
    /// An error code reported by an external library.
    Backend(String),
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(m) => write!(f, "dimension mismatch: {m}"),
            Self::OutOfOrder(m) => write!(f, "called out of order: {m}"),
            Self::ZeroPivot { row } => write!(f, "zero pivot at row {row}"),
            Self::Pattern(m) => write!(f, "unsupported sparsity pattern: {m}"),
            Self::Unavailable(m) => write!(f, "backend unavailable: {m}"),
            Self::Backend(m) => write!(f, "backend error: {m}"),
        }
    }
}

impl std::error::Error for SolverError {}

/// The sparsity pattern of a square matrix in zero-based CSR form. Column indices within a row
/// are strictly increasing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrPattern {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
}

impl CsrPattern {
    /// Checks shape, bounds and ordering.
    pub fn validate(&self) -> Result<(), SolverError> {
        if self.row_ptr.len().checked_sub(1) != Some(self.n) || self.row_ptr.first() != Some(&0) {
            return Err(SolverError::DimensionMismatch(
                "row_ptr length or origin".into(),
            ));
        }
        if *self.row_ptr.last().unwrap() != self.col_idx.len() {
            return Err(SolverError::DimensionMismatch(
                "row_ptr end vs col_idx".into(),
            ));
        }
        for i in 0..self.n {
            let (a, b) = (self.row_ptr[i], self.row_ptr[i + 1]);
            if a > b || b > self.col_idx.len() {
                return Err(SolverError::Pattern(format!(
                    "row {i}: row_ptr is decreasing or out of bounds"
                )));
            }
            let row = &self.col_idx[a..b];
            if row.iter().any(|&j| j >= self.n) {
                return Err(SolverError::Pattern(format!(
                    "row {i}: column out of range"
                )));
            }
            if row.windows(2).any(|w| w[0] >= w[1]) {
                return Err(SolverError::Pattern(format!(
                    "row {i}: columns not strictly increasing"
                )));
            }
        }
        Ok(())
    }

    /// Validates the upper CSR triangle used to represent an SPD matrix.
    pub fn validate_spd_upper(&self) -> Result<(), SolverError> {
        self.validate()?;
        if self.n == 0 {
            return Err(SolverError::Pattern("empty SPD matrix".into()));
        }
        for row in 0..self.n {
            if self.col_idx[self.row_ptr[row]..self.row_ptr[row + 1]].first() != Some(&row) {
                return Err(SolverError::Pattern(format!(
                    "SPD row {row}: expected diagonal followed by upper-triangle entries"
                )));
            }
        }
        Ok(())
    }

    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }
}

/// A square sparse matrix: a pattern and one value per stored entry.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub pattern: CsrPattern,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Builds a CSR matrix from a dense row-major array, keeping non-zero entries and the
    /// diagonal.
    pub fn from_dense(n: usize, dense: &[f64]) -> Self {
        assert_eq!(dense.len(), n * n);
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let v = dense[i * n + j];
                if v != 0.0 || i == j {
                    col_idx.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        }
    }

    /// y = A x.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let p = &self.pattern;
        (0..p.n)
            .map(|i| {
                (p.row_ptr[i]..p.row_ptr[i + 1])
                    .map(|k| self.values[k] * x[p.col_idx[k]])
                    .sum()
            })
            .collect()
    }
}

/// A direct sparse solver for `A x = b`. For a symmetric positive definite backend, supply
/// the upper triangle in CSR. A nonsymmetric backend takes the full matrix.
///
/// Call order: [`analyze`](Self::analyze) once per sparsity pattern, then
/// [`factor`](Self::factor) whenever the values change, then [`solve`](Self::solve) for each
/// right-hand side.
pub trait LinearSolver {
    /// A stable backend name for reports.
    fn name(&self) -> &'static str;

    /// The precision the backend factors in.
    fn precision(&self) -> Precision {
        Precision::Double
    }

    /// Symbolic analysis of a pattern (ordering, fill-in, storage).
    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError>;

    /// Numerical factorisation of a matrix whose pattern was analysed.
    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError>;

    /// Solves with the current factorisation, writing the solution to `x`.
    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError>;

    /// Factors and solves one system, allowing a backend to fuse those operations.
    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.factor(matrix)?;
        self.solve(rhs, x)
    }

    /// Hints for the next factor/solve on the analysed pattern. `diag_only` promises that
    /// only the diagonal values changed since the last matrix this backend factored, so a
    /// backend may skip its O(nnz) off-diagonal comparison and refresh only the diagonals.
    /// `tol_scale >= 1` loosens this solve's stopping tolerance by that factor. Both are
    /// hints: the default ignores them and runs the full, exact-tolerance path, which is
    /// always correct whether or not the promise holds for a backend that ignores it. A
    /// backend that acts on `diag_only` relies on the promise.
    fn hint_next_solve(&mut self, _diag_only: bool, _tol_scale: f64) {}

    /// Scale a backend's retained warm-start guess by `scale` before the next solve
    /// (for example by the ratio of a changed step size to the previous one). A hint:
    /// the default ignores it, and a backend that acts on it recomputes the residual
    /// exactly, so any finite scale keeps the solve correct.
    fn hint_warm_scale(&mut self, _scale: f64) {}
    /// Factors and solves when the caller guarantees `matrix.pattern` is unchanged since the
    /// last [`analyze`](Self::analyze) call, allowing backends to skip O(nnz) pattern comparison.
    fn factor_solve_analyzed(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.factor_solve(matrix, rhs, x)
    }

    /// Analyses, factors and solves a one-shot system, allowing backends to bypass full-matrix
    /// symbolic analysis when the numerical values decompose into smaller independent subsystems.
    fn analyze_and_factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.analyze(&matrix.pattern)?;
        self.factor_solve_analyzed(matrix, rhs, x)
    }
}

/// Warm-start scale for a solve after a step-size change: `dt_new / dt_old` clamped to
/// `[0.25, 2.0]`, or 1 when either step size is not positive and finite.
pub fn dt_warm_scale(dt_new: f64, dt_old: f64) -> f64 {
    if dt_new.is_finite() && dt_old.is_finite() && dt_new > 0.0 && dt_old > 0.0 {
        (dt_new / dt_old).clamp(0.25, 2.0)
    } else {
        1.0
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::CsrMatrix;

    /// A deterministic, diagonally dominant, banded nonsymmetric test system (a stand-in for a
    /// network matrix; no hydraulics).
    pub fn banded(n: usize, half_band: usize) -> CsrMatrix {
        let mut dense = vec![0.0; n * n];
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        };
        for i in 0..n {
            let lo = i.saturating_sub(half_band);
            let hi = (i + half_band).min(n - 1);
            let mut sum = 0.0;
            for j in lo..=hi {
                if j != i {
                    let v = next();
                    dense[i * n + j] = v;
                    sum += v.abs();
                }
            }
            dense[i * n + i] = sum + 1.0;
        }
        CsrMatrix::from_dense(n, &dense)
    }

    pub fn max_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        a.mul_vec(x)
            .iter()
            .zip(b)
            .map(|(ax, bi)| (ax - bi).abs())
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod version_tests {
    use super::parse_mkl_version;

    #[test]
    fn mkl_version_strings_parse() {
        assert_eq!(
            parse_mkl_version(
                "Intel(R) oneAPI Math Kernel Library Version 2021.3-Product Build 20210609 for                  Intel(R) 64 architecture applications"
            ),
            Some((2021, 3))
        );
        assert_eq!(
            parse_mkl_version("Intel(R) oneAPI Math Kernel Library Version 2026.1-Product Build"),
            Some((2026, 1))
        );
        assert_eq!(parse_mkl_version("no version here"), None);
    }

    #[cfg(feature = "mkl-link")]
    #[test]
    fn linked_runtime_reports_a_version() {
        assert!(super::mkl_version().is_some());
    }
}
