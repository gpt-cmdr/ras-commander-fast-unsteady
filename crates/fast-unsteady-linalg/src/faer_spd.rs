//! Sparse Cholesky for SPD systems stored as upper-triangular CSR (Q1D and 2D engines).
//!
//! faer comes from `faer-fast` 0.24.401 on crates.io, a fork of faer 0.24.4 that adds the
//! pre-permuted numeric plan. The backend reads its process settings once from the environment.
//! Set precision per solver with [`FaerSpdSolver::with_precision_mode`].
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_FAER_DIRECT` | on | u32 indices and the fork's pre-permuted numeric plan (`llt_numeric_plan`): each refactorization gathers the values into the permuted structure built once at analysis, instead of permuting the matrix again. Bitwise identical factors. `0` restores the usize path that permutes on every factorization. |
//! | `FAST_UNSTEADY_FAER_SUPERNODAL` | `auto` | faer's simplicial/supernodal choice: `auto` (faer's flop-ratio threshold 1.0), `simplicial`, `supernodal`, a ratio multiplier such as `0.4`, or `rows:N` (supernodal from N rows). Changes the factorization, so it is a validated-level change, not a bitwise one. |
//! | `FAST_UNSTEADY_FAER_SMALL_RHS` | off | the fork's scalar one-RHS solve path for small supernodes (supernodal factors only; last bits may differ). |
//! | `FAST_UNSTEADY_FAER_ORDERING` | `auto` | symmetric fill-reducing ordering: `auto` (default: AMD up to [`AUTO_ND_ABOVE_ROWS`] = 30,000 rows, so every pattern of that size or smaller keeps the AMD bits; Nested Dissection above), `auto:N` (the same with the switch at N rows), `amd` (AMD at every size, the pre-`auto` default) or `nd` (pure-Rust Nested Dissection for $O(N \log N)$ fill-in on large 2D meshes). |
//! | `FAST_UNSTEADY_FAER_PRECISION` | `auto` | `f64` uses direct f64 Cholesky at every size. `auto` keeps the f64 bits below 400,000 rows and tries equilibrated f32 Cholesky with f64 PCG on fixed-pattern u32 direct solves at or above that cutoff. Mixed solutions agreed with f64 to about 1e-13 in large-grid benchmarks. Acceptance requires a recomputed relative residual of at most 1e-12 in both the original and equilibrated norms within six PCG iterations. Failures fall back to f64, and two consecutive failures keep f64 active until the next analysis. `auto:N` changes the cutoff and `f32-pcg` removes it. Unrecognized settings select `f64`. |
//! | `FAST_UNSTEADY_FAER_THREADS` | `1` | faer parallelism (requires `--features faer-rayon`): `1` uses `Par::Seq` (default, deterministic); `0` uses all rayon threads; `N > 1` uses `Par::rayon(N)`. Without `faer-rayon`, always uses `Par::Seq`. |

mod mixed;
#[cfg(test)]
mod mixed_tests;

use self::mixed::MixedFactor;
use crate::nd::{nested_dissection, nested_dissection_u32};
use crate::spd_reuse::{self, Lru};
use crate::{CsrMatrix, CsrPattern, LinearSolver, Precision, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::perm::PermRef;
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltNumericPlan, LltRef, SymbolicCholesky, SymbolicCholeskyRaw,
    SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
use std::cell::RefCell;
use std::sync::OnceLock;

/// Rows above which [`Ordering::Auto`] switches from AMD to Nested Dissection by default.
///
/// Every pattern with at most this many rows is ordered by AMD exactly as before `Auto`
/// existed, so its factors and solutions are bitwise unchanged. Measured on the synthetic
/// randomly numbered 2D DW systems (`examples/faer_sprint1_bench.rs`), single thread.
pub const AUTO_ND_ABOVE_ROWS: usize = 30_000;

/// Minimum row count for mixed precision in fixed-pattern solvers by default.
pub const AUTO_MIXED_MIN_ROWS: usize = 400_000;

const MIXED_FAILURE_LIMIT: u8 = 2;

/// Numeric precision for sparse Cholesky.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Factor and solve in f64 at every size.
    F64,
    /// Try mixed precision on fixed patterns at or above this cutoff.
    AutoMixed { min_rows: usize },
    /// Try mixed precision on fixed patterns at every size.
    MixedF32Pcg,
}

impl Default for PrecisionMode {
    fn default() -> Self {
        Self::AutoMixed {
            min_rows: AUTO_MIXED_MIN_ROWS,
        }
    }
}

impl PrecisionMode {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f64" => Some(Self::F64),
            "auto" => Some(Self::default()),
            "f32-pcg" => Some(Self::MixedF32Pcg),
            text => Some(Self::AutoMixed {
                min_rows: text.strip_prefix("auto:")?.trim().parse().ok()?,
            }),
        }
    }

    fn from_env() -> Self {
        static PRECISION: OnceLock<PrecisionMode> = OnceLock::new();
        *PRECISION
            .get_or_init(|| Self::from_env_value(std::env::var("FAST_UNSTEADY_FAER_PRECISION")))
    }

    fn from_env_value(value: Result<String, std::env::VarError>) -> Self {
        match value {
            Ok(value) => Self::parse(&value).unwrap_or(Self::F64),
            Err(std::env::VarError::NotPresent) => Self::default(),
            Err(std::env::VarError::NotUnicode(_)) => Self::F64,
        }
    }
}

/// Cumulative mixed-precision activity for one solver.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MixedStats {
    /// Solutions accepted in mixed precision, including zero right-hand sides.
    pub mixed_solves: u64,
    /// Failures that sent a numeric factorization or solve to the f64 path.
    pub mixed_fallbacks: u64,
    /// Completed PCG iterations, including those on attempts that fell back to f64.
    pub mixed_total_pcg_iters: u64,
}

/// Fill-reducing ordering for sparse Cholesky.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ordering {
    /// AMD for patterns of at most [`FaerOptions::auto_nd_above`] rows, Nested Dissection above.
    #[default]
    Auto,
    /// Approximate Minimum Degree (faer's default; strict small-mesh backward compatibility).
    Amd,
    /// Pure-Rust Nested Dissection (pseudo-peripheral BFS + FM vertex separators).
    NestedDissection,
}

impl Ordering {
    /// The concrete ordering (`Amd` or `NestedDissection`) for a pattern of `rows` rows.
    pub fn resolve(self, rows: usize, auto_nd_above: usize) -> Self {
        match self {
            Self::Auto if rows > auto_nd_above => Self::NestedDissection,
            Self::Auto => Self::Amd,
            other => other,
        }
    }
}

/// How faer chooses between the simplicial and supernodal factorizations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Supernodal {
    /// faer's default flop-ratio threshold.
    Auto,
    Simplicial,
    Supernodal,
    /// faer's flop-ratio threshold times this factor.
    Ratio(f64),
    /// Supernodal from this many rows, simplicial below.
    FromRows(usize),
}

/// The faer backend options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaerOptions {
    pub direct: bool,
    pub supernodal: Supernodal,
    pub small_rhs: bool,
    pub ordering: Ordering,
    /// [`Ordering::Auto`] uses Nested Dissection above this many rows, AMD at or below it.
    pub auto_nd_above: usize,
    /// Thread count for faer numeric factorization and solve (`1` = `Par::Seq`, `0` = all rayon threads).
    pub threads: usize,
}

impl Default for FaerOptions {
    fn default() -> Self {
        Self {
            direct: true,
            supernodal: Supernodal::Auto,
            small_rhs: false,
            ordering: Ordering::Auto,
            auto_nd_above: AUTO_ND_ABOVE_ROWS,
            threads: 1,
        }
    }
}

impl FaerOptions {
    pub fn from_env() -> Self {
        let d = Self::default();
        let on = |name: &str, default: bool| {
            std::env::var(name).map_or(default, |v| {
                !(v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off"))
            })
        };
        let supernodal = std::env::var("FAST_UNSTEADY_FAER_SUPERNODAL")
            .ok()
            .and_then(|v| match v.as_str() {
                "auto" => Some(Supernodal::Auto),
                "simplicial" => Some(Supernodal::Simplicial),
                "supernodal" => Some(Supernodal::Supernodal),
                text => match text.strip_prefix("rows:") {
                    Some(rows) => rows.parse().ok().map(Supernodal::FromRows),
                    None => text.parse().ok().map(Supernodal::Ratio),
                },
            })
            .unwrap_or(d.supernodal);
        let mut auto_nd_above = d.auto_nd_above;
        let ordering = std::env::var("FAST_UNSTEADY_FAER_ORDERING")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "auto" => Some(Ordering::Auto),
                "amd" => Some(Ordering::Amd),
                "nd" | "nested_dissection" | "nested-dissection" => {
                    Some(Ordering::NestedDissection)
                }
                text => {
                    let rows = text.strip_prefix("auto:")?.trim().parse().ok()?;
                    auto_nd_above = rows;
                    Some(Ordering::Auto)
                }
            })
            .unwrap_or(d.ordering);
        let threads = std::env::var("FAST_UNSTEADY_FAER_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.threads);
        Self {
            direct: on("FAST_UNSTEADY_FAER_DIRECT", d.direct),
            supernodal,
            small_rhs: on("FAST_UNSTEADY_FAER_SMALL_RHS", d.small_rhs),
            ordering,
            auto_nd_above,
            threads,
        }
    }

    fn par(&self) -> Par {
        #[cfg(feature = "faer-rayon")]
        {
            match self.threads {
                1 => Par::Seq,
                n => Par::rayon(n),
            }
        }
        #[cfg(not(feature = "faer-rayon"))]
        {
            let _ = self.threads;
            Par::Seq
        }
    }

    fn threshold(&self, rows: usize) -> SupernodalThreshold {
        match self.supernodal {
            Supernodal::Auto => SupernodalThreshold::AUTO,
            Supernodal::Simplicial => SupernodalThreshold::FORCE_SIMPLICIAL,
            Supernodal::Supernodal => SupernodalThreshold::FORCE_SUPERNODAL,
            Supernodal::Ratio(r) => SupernodalThreshold(r),
            Supernodal::FromRows(n) if rows >= n => SupernodalThreshold::FORCE_SUPERNODAL,
            Supernodal::FromRows(_) => SupernodalThreshold::FORCE_SIMPLICIAL,
        }
    }
}

static OPTIONS: OnceLock<FaerOptions> = OnceLock::new();

/// Set the faer options for the process (before the first faer solver is analysed).
pub fn configure(options: FaerOptions) -> Result<(), FaerOptions> {
    OPTIONS.set(options).map_err(|_| *self::options())
}

pub fn options() -> &'static FaerOptions {
    OPTIONS.get_or_init(|| {
        let options = FaerOptions::from_env();
        faer::sparse::linalg::cholesky::set_small_rhs_fast_path(options.small_rhs);
        options
    })
}

/// Which factorization faer chose for the last analysed pattern of this thread (diagnostics).
pub fn last_kind() -> Option<&'static str> {
    LAST_KIND.with(|k| k.get())
}

/// Number of stored factor nonzeros (`L.len_val()`) of the last analysed pattern of this thread.
pub fn last_len_val() -> Option<usize> {
    LAST_LEN_VAL.with(|v| v.get())
}

static SIMPLICIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUPERNODAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Symbolic analyses so far in this process, (simplicial, supernodal).
pub fn kind_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SIMPLICIAL.load(Relaxed), SUPERNODAL.load(Relaxed))
}

#[derive(Default)]
pub struct FaerSpdSolver {
    analysis: Option<Analysis>,
    custom_options: Option<FaerOptions>,
    precision_mode: Option<PrecisionMode>,
    mixed_stats: MixedStats,
    /// See [`FaerSpdSolver::for_variable_patterns`].
    variable_patterns: bool,
}

impl FaerSpdSolver {
    /// Construct a solver with explicit [`FaerOptions`] (bypassing the global pattern cache so
    /// differing orderings or thread counts do not collide).
    pub fn with_options(options: FaerOptions) -> Self {
        Self {
            analysis: None,
            custom_options: Some(options),
            ..Self::default()
        }
    }

    /// A solver for patterns that change often (re-analysed for each new wet set or local grid).
    ///
    /// [`Ordering::Auto`] keeps AMD at every size here: Nested Dissection's analysis costs about
    /// 4-7x AMD's on 2D meshes (`examples/faer_sprint1_bench.rs`), which a few factorizations
    /// per pattern do not repay. Explicit `amd` / `nd` orderings apply unchanged.
    /// These short-lived patterns always use f64.
    pub fn for_variable_patterns() -> Self {
        Self {
            analysis: None,
            variable_patterns: true,
            ..Self::default()
        }
    }

    /// Override the process precision setting for this solver before analysis.
    /// Changing the setting discards any current analysis.
    pub fn with_precision_mode(mut self, mode: PrecisionMode) -> Self {
        self.analysis = None;
        self.precision_mode = Some(mode);
        self
    }

    /// Return cumulative mixed-precision counters for this solver.
    pub fn mixed_stats(&self) -> MixedStats {
        self.mixed_stats
    }

    fn uses_mixed_precision(&self, rows: usize, direct: bool) -> bool {
        if self.variable_patterns || !direct || rows == 0 {
            return false;
        }
        match self.precision_mode.unwrap_or_else(PrecisionMode::from_env) {
            PrecisionMode::F64 => false,
            PrecisionMode::AutoMixed { min_rows } => rows >= min_rows,
            PrecisionMode::MixedF32Pcg => true,
        }
    }

    /// The concrete ordering this solver uses for a pattern of `rows` rows.
    pub fn ordering_for(&self, rows: usize) -> Ordering {
        let options = self.active_options();
        if self.variable_patterns && options.ordering == Ordering::Auto {
            Ordering::Amd
        } else {
            options.ordering.resolve(rows, options.auto_nd_above)
        }
    }
}

enum Symbolic {
    /// The faer 0.24 call path: usize indices, permuted on every factorization.
    Wide(SymbolicCholesky<usize>),
    /// u32 indices and the pre-permuted plan of the analysed pattern.
    Direct {
        symbolic: SymbolicCholesky<u32>,
        plan: LltNumericPlan<u32>,
    },
}

impl Symbolic {
    fn len_val(&self) -> usize {
        match self {
            Self::Wide(s) => s.len_val(),
            Self::Direct { symbolic, .. } => symbolic.len_val(),
        }
    }

    fn supernodal(&self) -> bool {
        match self {
            Self::Wide(s) => matches!(s.raw(), SymbolicCholeskyRaw::Supernodal(_)),
            Self::Direct { symbolic, .. } => {
                matches!(symbolic.raw(), SymbolicCholeskyRaw::Supernodal(_))
            }
        }
    }
}

struct Analysis {
    pattern: CsrPattern,
    /// The concrete ordering (`Amd` or `NestedDissection`) the symbolic analysis used.
    ordering: Ordering,
    symbolic: Symbolic,
    f64_layout: StackReq,
    f64_factor: Option<F64Factor>,
    mixed: Option<MixedFactor>,
    consecutive_mixed_failures: u8,
    active_factor: Option<FactorKind>,
    /// Original matrix values for mixed PCG, f64 fallback, and the factor skip.
    input: Vec<f64>,
    /// Buffer identity of the caller's pattern that last passed the full comparison with
    /// `pattern` (see [`PatternIdentity`]). Cleared by every `analyze`.
    verified: Option<PatternIdentity>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactorKind {
    F64,
    Mixed,
}

struct F64Factor {
    values: Vec<f64>,
    scratch: MemBuffer,
}

impl F64Factor {
    fn new(len_val: usize, layout: StackReq) -> Self {
        Self {
            values: vec![0.0; len_val],
            scratch: MemBuffer::new(layout),
        }
    }
}

/// Address and length of a caller pattern's `row_ptr` and `col_idx` buffers.
///
/// `factor` compares the caller's pattern with the analysed one in full (O(nnz)) only when
/// these differ from the buffers that last passed that comparison. A different pattern held in
/// any other allocation is therefore still always rejected. What the identity cannot see is the
/// same buffers being rewritten in place, or freed and reallocated at the same address with
/// new contents, between `factor` calls without a new `analyze`: that breaks the
/// [`LinearSolver`] contract (a new pattern needs `analyze`). Debug builds keep the full
/// comparison on every call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PatternIdentity {
    n: usize,
    row_ptr: (usize, usize),
    col_idx: (usize, usize),
}

impl PatternIdentity {
    fn of(pattern: &CsrPattern) -> Self {
        Self {
            n: pattern.n,
            row_ptr: (pattern.row_ptr.as_ptr() as usize, pattern.row_ptr.len()),
            col_idx: (pattern.col_idx.as_ptr() as usize, pattern.col_idx.len()),
        }
    }
}

impl Analysis {
    fn note_mixed_fallback(&mut self, stats: &mut MixedStats) {
        self.consecutive_mixed_failures += 1;
        stats.mixed_fallbacks += 1;
        spd_reuse::count("faer.mixed_fallback");
    }

    /// Estimated heap bytes held, for the pattern cache's byte budget.
    fn bytes(&self) -> usize {
        let words = self.pattern.row_ptr.len()
            + self.pattern.col_idx.len()
            + self.symbolic.len_val()
            + self.input.capacity()
            + 4 * self.pattern.n;
        let plan = match &self.symbolic {
            Symbolic::Wide(_) => 0,
            Symbolic::Direct { .. } => 4 * (self.pattern.n + 3 * self.pattern.col_idx.len()),
        };
        let f64_bytes = self
            .f64_factor
            .as_ref()
            .map_or(0, |f| 8 * f.values.len() + self.f64_layout.size_bytes());
        let mixed_bytes = self.mixed.as_ref().map_or(0, MixedFactor::bytes);
        8 * words + plan + f64_bytes + mixed_bytes
    }

    fn factor_f64(&mut self, par: Par, input: Option<&[f64]>) -> Result<(), SolverError> {
        self.active_factor = None;
        // A solve-time fallback uses the original values saved by factor().
        let values = input.unwrap_or(&self.input);
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }
        let factor = self
            .f64_factor
            .get_or_insert_with(|| F64Factor::new(self.symbolic.len_val(), self.f64_layout));
        let supernodal = self.symbolic.supernodal();
        let numeric_error = |e| non_positive_pivot(supernodal, e);
        match &self.symbolic {
            Symbolic::Wide(symbolic) => {
                let mat = SparseColMatRef::new(as_lower_csc(&self.pattern), values);
                symbolic
                    .factorize_numeric_llt(
                        &mut factor.values,
                        mat,
                        Side::Lower,
                        Default::default(),
                        par,
                        MemStack::new(&mut factor.scratch),
                        Default::default(),
                    )
                    .map_err(numeric_error)?;
            }
            Symbolic::Direct { symbolic, plan } => {
                symbolic
                    .factorize_numeric_llt_with_plan(
                        &mut factor.values,
                        values,
                        plan,
                        Default::default(),
                        par,
                        MemStack::new(&mut factor.scratch),
                        Default::default(),
                    )
                    .map_err(numeric_error)?;
            }
        }
        self.active_factor = Some(FactorKind::F64);
        Ok(())
    }

    fn solve_f64(&mut self, par: Par, rhs: &[f64], x: &mut [f64]) {
        let factor = self.f64_factor.as_mut().expect("active f64 factor");
        x.copy_from_slice(rhs);
        let x = MatMut::from_column_major_slice_mut(x, self.pattern.n, 1);
        let stack = MemStack::new(&mut factor.scratch);
        match &self.symbolic {
            Symbolic::Wide(symbolic) => LltRef::new(symbolic, &factor.values)
                .solve_in_place_with_conj(Conj::No, x, par, stack),
            Symbolic::Direct { symbolic, .. } => LltRef::new(symbolic, &factor.values)
                .solve_in_place_with_conj(Conj::No, x, par, stack),
        }
    }
}

thread_local! {
    /// Pattern cache (`spd_reuse`): analyses parked by pattern.
    static PARKED: RefCell<Lru<Analysis>> = RefCell::new(Lru::default());
    static LAST_KIND: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    static LAST_LEN_VAL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// faer reports a non-positive pivot one-based on its simplicial path and zero-based on its
/// supernodal path (faer issue #291 on Codeberg). Report the zero-based row either way.
/// The same holds on the fork's pre-permuted (direct) path, which runs the same numeric kernels.
fn non_positive_pivot(
    supernodal: bool,
    e: faer::linalg::cholesky::llt::factor::LltError,
) -> SolverError {
    let faer::linalg::cholesky::llt::factor::LltError::NonPositivePivot { index } = e;
    let row = if supernodal {
        index
    } else {
        index.saturating_sub(1)
    };
    SolverError::ZeroPivot { row }
}

fn as_lower_csc(pattern: &CsrPattern) -> SymbolicSparseColMatRef<'_, usize> {
    // Transposition turns upper CSR into lower CSC with the same index/value arrays.
    SymbolicSparseColMatRef::new_checked(
        pattern.n,
        pattern.n,
        &pattern.row_ptr,
        None,
        &pattern.col_idx,
    )
}

fn narrow(values: &[usize]) -> Result<Vec<u32>, SolverError> {
    values
        .iter()
        .map(|&v| u32::try_from(v).map_err(|_| SolverError::Pattern("index exceeds u32".into())))
        .collect()
}

impl FaerSpdSolver {
    fn active_options(&self) -> FaerOptions {
        self.custom_options.unwrap_or_else(|| *options())
    }

    fn park(&mut self) {
        if self.custom_options.is_some() || !spd_reuse::options().pattern_cache {
            return;
        }
        if let Some(analysis) = self.analysis.take() {
            let key = spd_reuse::csr_key(&analysis.pattern);
            let bytes = analysis.bytes();
            let options = spd_reuse::options();
            let evicted = PARKED.with(|p| p.borrow_mut().put(key, analysis, bytes, options));
            for _ in evicted {
                spd_reuse::count("faer.cache_evict");
            }
        }
    }

    fn symbolic(
        pattern: &CsrPattern,
        faer_options: FaerOptions,
    ) -> Result<(Symbolic, StackReq), SolverError> {
        let par = faer_options.par();
        let params = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: faer_options.threshold(pattern.n),
            ..Default::default()
        };
        let symbolic_error = |e| SolverError::Backend(format!("faer symbolic LLT: {e:?}"));
        let ordering = faer_options.ordering;
        if faer_options.direct {
            let (col_ptr, row_idx) = (narrow(&pattern.row_ptr)?, narrow(&pattern.col_idx)?);
            let lower = SymbolicSparseColMatRef::new_checked(
                pattern.n, pattern.n, &col_ptr, None, &row_idx,
            );
            let symbolic = match ordering {
                Ordering::Auto | Ordering::Amd => {
                    factorize_symbolic_cholesky(lower, Side::Lower, SymmetricOrdering::Amd, params)
                }
                Ordering::NestedDissection => {
                    let (fwd, inv) = nested_dissection_u32(pattern)
                        .ok_or_else(|| SolverError::Pattern("ND index exceeds i32::MAX".into()))?;
                    let perm = PermRef::new_checked(&fwd, &inv, pattern.n);
                    factorize_symbolic_cholesky(
                        lower,
                        Side::Lower,
                        SymmetricOrdering::Custom(perm),
                        params,
                    )
                }
            }
            .map_err(symbolic_error)?;
            let plan = symbolic.llt_numeric_plan(lower, Side::Lower);
            let layout = symbolic
                .factorize_numeric_llt_with_plan_scratch::<f64>(par, Default::default())
                .or(symbolic.solve_in_place_scratch::<f64>(1, par));
            Ok((Symbolic::Direct { symbolic, plan }, layout))
        } else {
            let lower = as_lower_csc(pattern);
            let symbolic = match ordering {
                Ordering::Auto | Ordering::Amd => {
                    factorize_symbolic_cholesky(lower, Side::Lower, SymmetricOrdering::Amd, params)
                }
                Ordering::NestedDissection => {
                    let (fwd, inv) = nested_dissection(pattern);
                    let perm = PermRef::new_checked(&fwd, &inv, pattern.n);
                    factorize_symbolic_cholesky(
                        lower,
                        Side::Lower,
                        SymmetricOrdering::Custom(perm),
                        params,
                    )
                }
            }
            .map_err(symbolic_error)?;
            let layout = symbolic
                .factorize_numeric_llt_scratch::<f64>(par, Default::default())
                .or(symbolic.solve_in_place_scratch::<f64>(1, par));
            Ok((Symbolic::Wide(symbolic), layout))
        }
    }
}

impl Drop for FaerSpdSolver {
    fn drop(&mut self) {
        self.park();
    }
}

impl LinearSolver for FaerSpdSolver {
    fn name(&self) -> &'static str {
        "faer-sparse-cholesky"
    }

    /// Reports the factor precision selected by analysis or used by the active factor.
    /// The mixed path factors in f32 and applies PCG in f64.
    fn precision(&self) -> Precision {
        if let Some(a) = &self.analysis {
            match a.active_factor {
                Some(FactorKind::Mixed) => return Precision::Single,
                None if a.mixed.is_some() && a.consecutive_mixed_failures < MIXED_FAILURE_LIMIT => {
                    return Precision::Single;
                }
                _ => {}
            }
        }
        Precision::Double
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        pattern.validate_spd_upper()?;
        let faer_options = FaerOptions {
            ordering: self.ordering_for(pattern.n),
            ..self.active_options()
        };
        let use_mixed = self.uses_mixed_precision(pattern.n, faer_options.direct);
        let use_cache = self.custom_options.is_none() && spd_reuse::options().pattern_cache;
        if spd_reuse::STATS || use_cache {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("faer", key);
            if use_cache {
                self.park();
                if let Some(mut found) = PARKED.with(|p| {
                    p.borrow_mut().take(key, |a| {
                        a.ordering == faer_options.ordering
                            && a.mixed.is_some() == use_mixed
                            && &a.pattern == pattern
                    })
                }) {
                    spd_reuse::count("faer.cache_hit");
                    spd_reuse::note_hit(true);
                    LAST_LEN_VAL.with(|v| v.set(Some(found.symbolic.len_val())));
                    if found.consecutive_mixed_failures > 0 {
                        // Retry mixed precision even if the next matrix has identical values.
                        found.active_factor = None;
                    }
                    found.consecutive_mixed_failures = 0;
                    found.verified = None;
                    self.analysis = Some(found);
                    return Ok(());
                }
                spd_reuse::count("faer.cache_miss");
                spd_reuse::note_hit(false);
            }
        }
        let _timer = spd_reuse::timer("faer.symbolic");
        let (symbolic, layout) = Self::symbolic(pattern, faer_options)?;
        let supernodal = symbolic.supernodal();
        let len_val = symbolic.len_val();
        if supernodal { &SUPERNODAL } else { &SIMPLICIAL }
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAST_KIND.with(|k| {
            k.set(Some(if supernodal {
                "supernodal"
            } else {
                "simplicial"
            }))
        });
        LAST_LEN_VAL.with(|v| v.set(Some(len_val)));
        let mixed = match &symbolic {
            Symbolic::Direct { symbolic, .. } if use_mixed => Some(MixedFactor::new(
                symbolic,
                pattern.nnz(),
                faer_options.par(),
            )),
            _ => None,
        };
        self.analysis = Some(Analysis {
            pattern: pattern.clone(),
            ordering: faer_options.ordering,
            f64_layout: layout,
            f64_factor: mixed.is_none().then(|| F64Factor::new(len_val, layout)),
            mixed,
            consecutive_mixed_failures: 0,
            symbolic,
            active_factor: None,
            input: Vec::new(),
            verified: None,
        });
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let par = self.active_options().par();
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        let identity = PatternIdentity::of(&matrix.pattern);
        let verified = a.verified == Some(identity) && !cfg!(debug_assertions);
        if (!verified && matrix.pattern != a.pattern) || matrix.values.len() != a.pattern.nnz() {
            a.active_factor = None;
            a.verified = None;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        a.verified = Some(identity);
        let options = spd_reuse::options();
        let track = options.skip_equal || spd_reuse::STATS;
        if track && a.active_factor.is_some() && spd_reuse::bitwise_equal(&a.input, &matrix.values)
        {
            spd_reuse::count("faer.values_equal_last_factor");
            if options.skip_equal {
                spd_reuse::note_skipped_factorization();
                return Ok(());
            }
        }
        a.active_factor = None;
        let _timer = spd_reuse::timer("faer.numeric");
        if a.consecutive_mixed_failures < MIXED_FAILURE_LIMIT
            && let (Some(mixed), Symbolic::Direct { symbolic, plan }) = (&mut a.mixed, &a.symbolic)
        {
            if mixed.factor(symbolic, plan, &a.pattern, &matrix.values, par) {
                a.active_factor = Some(FactorKind::Mixed);
            } else {
                a.note_mixed_fallback(&mut self.mixed_stats);
            }
        }
        if a.active_factor.is_none() {
            a.factor_f64(par, Some(&matrix.values))?;
        }
        if track || a.active_factor == Some(FactorKind::Mixed) {
            a.input.clear();
            a.input.extend_from_slice(&matrix.values);
        }
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let par = self.active_options().par();
        let a = self
            .analysis
            .as_mut()
            .filter(|a| a.active_factor.is_some())
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let n = a.pattern.n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let _timer = spd_reuse::timer("faer.solve");
        if a.active_factor == Some(FactorKind::Mixed) {
            if rhs.iter().any(|v| !v.is_finite()) {
                return Err(SolverError::Backend("non-finite right-hand side".into()));
            }
            let (Some(mixed), Symbolic::Direct { symbolic, .. }) = (&mut a.mixed, &a.symbolic)
            else {
                unreachable!("mixed factor requires the u32 numeric plan");
            };
            if mixed.solve(
                symbolic,
                par,
                (&a.pattern, &a.input),
                rhs,
                x,
                &mut self.mixed_stats.mixed_total_pcg_iters,
            ) {
                // A successful f32 factor alone does not clear a preceding PCG failure.
                a.consecutive_mixed_failures = 0;
                self.mixed_stats.mixed_solves += 1;
                spd_reuse::count("faer.mixed_solve");
                return Ok(());
            }
            a.note_mixed_fallback(&mut self.mixed_stats);
            // Keep the f64 factor for later right-hand sides of this same matrix.
            a.factor_f64(par, None)?;
        }
        a.solve_f64(par, rhs, x);
        if a.mixed.is_some() && x.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::Backend(
                "f64 fallback produced a non-finite solution".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A perturbed 5-point SPD grid matrix (upper CSR), numbered in a scrambled order.
    pub(crate) fn grid(side: usize, seed: u64) -> CsrMatrix {
        let n = side * side;
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let order: Vec<usize> = {
            let mut o: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = (next() * (i + 1) as f64) as usize % (i + 1);
                o.swap(i, j);
            }
            o
        };
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut diagonal = vec![0.0; n];
        for r in 0..side {
            for c in 0..side {
                let a = order[r * side + c];
                for (rr, cc) in [(r + 1, c), (r, c + 1)] {
                    if rr < side && cc < side {
                        let b = order[rr * side + cc];
                        let w = 1.0 + next();
                        let (i, j) = (a.min(b), a.max(b));
                        rows[i].push((j, -w));
                        diagonal[a] += w;
                        diagonal[b] += w;
                    }
                }
            }
        }
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        for (i, mut row) in rows.into_iter().enumerate() {
            row.sort_by_key(|e| e.0);
            col_idx.push(i);
            values.push(diagonal[i] + 0.01 + next());
            for (j, v) in row {
                col_idx.push(j);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        }
    }

    fn solve_with(matrix: &CsrMatrix, symbolic: Symbolic, layout: StackReq) -> Vec<f64> {
        let mut solver = FaerSpdSolver {
            analysis: Some(Analysis {
                pattern: matrix.pattern.clone(),
                ordering: Ordering::Amd,
                f64_layout: layout,
                f64_factor: Some(F64Factor::new(symbolic.len_val(), layout)),
                symbolic,
                mixed: None,
                consecutive_mixed_failures: 0,
                active_factor: None,
                input: Vec::new(),
                verified: None,
            }),
            ..FaerSpdSolver::default()
        };
        let rhs: Vec<f64> = (0..matrix.pattern.n)
            .map(|i| (i % 7) as f64 - 3.0)
            .collect();
        let mut x = vec![0.0; rhs.len()];
        solver.factor(matrix).unwrap();
        solver.solve(&rhs, &mut x).unwrap();
        // Keep the test independent of the process-wide pattern cache.
        solver.analysis = None;
        x
    }

    /// The reported row of a non-positive pivot for one matrix, analysis path and threshold,
    /// with whether faer chose the supernodal factorization.
    fn pivot_failure(
        matrix: &CsrMatrix,
        threshold: SupernodalThreshold,
        direct: bool,
    ) -> (bool, Result<(), SolverError>) {
        let params = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: threshold,
            ..Default::default()
        };
        let n = matrix.pattern.n;
        let (symbolic, layout) = if direct {
            let (cp, ri) = (
                narrow(&matrix.pattern.row_ptr).unwrap(),
                narrow(&matrix.pattern.col_idx).unwrap(),
            );
            let lower = SymbolicSparseColMatRef::new_checked(n, n, &cp, None, &ri);
            let symbolic =
                factorize_symbolic_cholesky(lower, Side::Lower, Default::default(), params)
                    .unwrap();
            let plan = symbolic.llt_numeric_plan(lower, Side::Lower);
            let layout = symbolic
                .factorize_numeric_llt_with_plan_scratch::<f64>(Par::Seq, Default::default());
            (Symbolic::Direct { symbolic, plan }, layout)
        } else {
            let wide = factorize_symbolic_cholesky(
                as_lower_csc(&matrix.pattern),
                Side::Lower,
                Default::default(),
                params,
            )
            .unwrap();
            let layout = wide.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default());
            (Symbolic::Wide(wide), layout)
        };
        let supernodal = symbolic.supernodal();
        let mut solver = FaerSpdSolver {
            analysis: Some(Analysis {
                pattern: matrix.pattern.clone(),
                ordering: Ordering::Amd,
                f64_layout: layout,
                f64_factor: Some(F64Factor::new(symbolic.len_val(), layout)),
                symbolic,
                mixed: None,
                consecutive_mixed_failures: 0,
                active_factor: None,
                input: Vec::new(),
                verified: None,
            }),
            ..FaerSpdSolver::default()
        };
        let result = solver.factor(matrix);
        solver.analysis = None;
        (supernodal, result)
    }

    /// A non-positive pivot is reported as the same zero-based row on the wide and the direct
    /// paths, with the simplicial and the supernodal factorizations (faer issue #291 on Codeberg).
    #[test]
    fn non_positive_pivot_row_agrees_on_every_path() {
        // A diagonal matrix: faer keeps it simplicial even when supernodal is forced.
        let diagonal = CsrMatrix {
            pattern: CsrPattern {
                n: 3,
                row_ptr: vec![0, 1, 2, 3],
                col_idx: vec![0, 1, 2],
            },
            values: vec![4.0, -1.0, 9.0],
        };
        for direct in [false, true] {
            let (_, result) =
                pivot_failure(&diagonal, SupernodalThreshold::FORCE_SIMPLICIAL, direct);
            assert_eq!(
                result,
                Err(SolverError::ZeroPivot { row: 1 }),
                "direct {direct}"
            );
        }
        // A grid matrix with one negative diagonal: eliminations before that column only see
        // positive pivots and cannot reach it, so the first failing pivot is the same column in
        // either factorization of the same ordering.
        let mut grid = grid(24, 11);
        let target = 300;
        let diagonal_entry = grid.pattern.row_ptr[target];
        assert_eq!(grid.pattern.col_idx[diagonal_entry], target);
        grid.values[diagonal_entry] = -1.0;
        let mut rows = Vec::new();
        for direct in [false, true] {
            for (threshold, want_supernodal) in [
                (SupernodalThreshold::FORCE_SIMPLICIAL, false),
                (SupernodalThreshold::FORCE_SUPERNODAL, true),
            ] {
                let (supernodal, result) = pivot_failure(&grid, threshold, direct);
                assert_eq!(supernodal, want_supernodal, "direct {direct}");
                match result {
                    Err(SolverError::ZeroPivot { row }) => rows.push(row),
                    other => panic!("direct {direct}, supernodal {supernodal}: {other:?}"),
                }
            }
        }
        assert!(
            rows.iter().all(|&r| r == rows[0] && r < grid.pattern.n),
            "{rows:?}"
        );
    }

    /// Tests that read or set faer's process-wide small-RHS switch hold this lock.
    pub(super) static FAST_PATH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The pre-permuted u32 path is bitwise the faer 0.24 usize path, simplicial and supernodal.
    #[test]
    fn direct_dispatch_is_bitwise() {
        let _guard = FAST_PATH.lock().unwrap();
        for (side, threshold) in [
            (12, SupernodalThreshold::FORCE_SIMPLICIAL),
            (12, SupernodalThreshold::FORCE_SUPERNODAL),
            (40, SupernodalThreshold::FORCE_SIMPLICIAL),
            (40, SupernodalThreshold::FORCE_SUPERNODAL),
        ] {
            let m = grid(side, side as u64);
            let params = CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: threshold,
                ..Default::default()
            };
            let wide = factorize_symbolic_cholesky(
                as_lower_csc(&m.pattern),
                Side::Lower,
                Default::default(),
                params,
            )
            .unwrap();
            let wide_layout = wide
                .factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default())
                .or(wide.solve_in_place_scratch::<f64>(1, Par::Seq));
            let (cp, ri) = (
                narrow(&m.pattern.row_ptr).unwrap(),
                narrow(&m.pattern.col_idx).unwrap(),
            );
            let lower =
                SymbolicSparseColMatRef::new_checked(m.pattern.n, m.pattern.n, &cp, None, &ri);
            let symbolic =
                factorize_symbolic_cholesky(lower, Side::Lower, Default::default(), params)
                    .unwrap();
            let plan = symbolic.llt_numeric_plan(lower, Side::Lower);
            let layout = symbolic
                .factorize_numeric_llt_with_plan_scratch::<f64>(Par::Seq, Default::default())
                .or(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
            let a = solve_with(&m, Symbolic::Wide(wide), wide_layout);
            let b = solve_with(&m, Symbolic::Direct { symbolic, plan }, layout);
            assert!(
                spd_reuse::bitwise_equal(&a, &b),
                "side {side} {threshold:?}"
            );
        }
    }

    /// The fork's one-RHS small-supernode solve agrees with the dense dispatch to rounding.
    /// Prints whether it is bitwise.
    #[test]
    fn small_rhs_solve_matches_dense_dispatch() {
        let _guard = FAST_PATH.lock().unwrap();
        for side in [20, 60, 140] {
            let m = grid(side, 3);
            let params = CholeskySymbolicParams {
                supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
                ..Default::default()
            };
            let solve = |fast: bool| {
                faer::sparse::linalg::cholesky::set_small_rhs_fast_path(fast);
                let (cp, ri) = (
                    narrow(&m.pattern.row_ptr).unwrap(),
                    narrow(&m.pattern.col_idx).unwrap(),
                );
                let lower =
                    SymbolicSparseColMatRef::new_checked(m.pattern.n, m.pattern.n, &cp, None, &ri);
                let symbolic =
                    factorize_symbolic_cholesky(lower, Side::Lower, Default::default(), params)
                        .unwrap();
                let plan = symbolic.llt_numeric_plan(lower, Side::Lower);
                let layout = symbolic
                    .factorize_numeric_llt_with_plan_scratch::<f64>(Par::Seq, Default::default())
                    .or(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
                solve_with(&m, Symbolic::Direct { symbolic, plan }, layout)
            };
            let dense = solve(false);
            let fast = solve(true);
            faer::sparse::linalg::cholesky::set_small_rhs_fast_path(false);
            let scale = dense.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let worst = dense
                .iter()
                .zip(&fast)
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            println!(
                "small-RHS path n={} bitwise={} max|dx|/max|x|={:.3e}",
                m.pattern.n,
                spd_reuse::bitwise_equal(&dense, &fast),
                worst / scale
            );
            assert!(worst <= 1e-12 * scale);
        }
    }

    #[test]
    fn nested_dissection_matches_amd_solution_and_reduces_fill() {
        // 160x160 = 25,600 cells (above the ~15k-25k AMD-vs-ND crossover on 2D grids).
        let m = grid(160, 17);
        let rhs: Vec<f64> = (0..m.pattern.n)
            .map(|i| ((i * 31) % 19) as f64 - 9.0)
            .collect();

        let mut amd = FaerSpdSolver::with_options(FaerOptions {
            ordering: Ordering::Amd,
            ..FaerOptions::default()
        });
        amd.analyze(&m.pattern).unwrap();
        let amd_fill = last_len_val().unwrap();
        let mut x_amd = vec![0.0; m.pattern.n];
        amd.factor_solve(&m, &rhs, &mut x_amd).unwrap();

        for (direct, threads) in [(true, 1), (false, 1), (true, 2)] {
            let mut nd = FaerSpdSolver::with_options(FaerOptions {
                direct,
                ordering: Ordering::NestedDissection,
                threads,
                ..FaerOptions::default()
            });
            nd.analyze(&m.pattern).unwrap();
            let nd_fill = last_len_val().unwrap();
            let mut x_nd = vec![0.0; m.pattern.n];
            nd.factor_solve(&m, &rhs, &mut x_nd).unwrap();

            let scale = x_amd.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let worst = x_amd
                .iter()
                .zip(&x_nd)
                .fold(0.0f64, |a, (u, v)| a.max((u - v).abs()));
            assert!(
                worst <= 1e-11 * scale,
                "direct={direct} threads={threads} rel_err={:.3e}",
                worst / scale
            );
            assert!(
                nd_fill < amd_fill,
                "expected ND fill ({nd_fill}) < AMD fill ({amd_fill}) on 160x160 grid"
            );
        }
    }

    fn solve_once(solver: &mut FaerSpdSolver, m: &CsrMatrix) -> Vec<f64> {
        let rhs: Vec<f64> = (0..m.pattern.n)
            .map(|i| ((i * 31) % 19) as f64 - 9.0)
            .collect();
        let mut x = vec![0.0; m.pattern.n];
        solver.analyze(&m.pattern).unwrap();
        solver.factor_solve(m, &rhs, &mut x).unwrap();
        x
    }

    /// `Auto` resolves to AMD at or below the threshold and to ND above it, and gives exactly
    /// the bits of the ordering it resolves to.
    #[test]
    fn auto_ordering_is_bitwise_amd_at_or_below_threshold_and_nd_above() {
        assert_eq!(FaerOptions::default().ordering, Ordering::Auto);
        assert_eq!(
            Ordering::Auto.resolve(AUTO_ND_ABOVE_ROWS, AUTO_ND_ABOVE_ROWS),
            Ordering::Amd
        );
        assert_eq!(
            Ordering::Auto.resolve(AUTO_ND_ABOVE_ROWS + 1, AUTO_ND_ABOVE_ROWS),
            Ordering::NestedDissection
        );
        assert_eq!(Ordering::Amd.resolve(usize::MAX, 0), Ordering::Amd);
        let with = |ordering, auto_nd_above| {
            FaerSpdSolver::with_options(FaerOptions {
                ordering,
                auto_nd_above,
                ..FaerOptions::default()
            })
        };
        let m = grid(60, 5);
        let n = m.pattern.n;
        let amd = solve_once(&mut with(Ordering::Amd, n), &m);
        let nd = solve_once(&mut with(Ordering::NestedDissection, n), &m);
        // At the threshold (n rows, switch above n): AMD bits.
        assert!(spd_reuse::bitwise_equal(
            &amd,
            &solve_once(&mut with(Ordering::Auto, n), &m)
        ));
        // Above the threshold: ND bits.
        assert!(spd_reuse::bitwise_equal(
            &nd,
            &solve_once(&mut with(Ordering::Auto, n - 1), &m)
        ));
        // A variable-pattern solver keeps AMD under `Auto` at any size,
        // while preserving explicit `NestedDissection` overrides.
        let mut variable = FaerSpdSolver::for_variable_patterns();
        variable.custom_options = Some(FaerOptions {
            ordering: Ordering::Auto,
            ..FaerOptions::default()
        });
        assert_eq!(variable.ordering_for(usize::MAX), Ordering::Amd);
        variable.custom_options = Some(FaerOptions {
            ordering: Ordering::NestedDissection,
            ..FaerOptions::default()
        });
        assert_eq!(
            variable.ordering_for(usize::MAX),
            Ordering::NestedDissection
        );
    }

    /// The buffer-identity fast path never accepts a different pattern held in another
    /// allocation, before or after the fast path has been taken.
    #[test]
    fn factor_rejects_a_different_pattern_after_identity_fast_path() {
        let m = grid(20, 1);
        let other = grid(20, 2);
        assert_eq!(m.pattern.n, other.pattern.n);
        assert_eq!(m.pattern.nnz(), other.pattern.nnz());
        assert_ne!(m.pattern, other.pattern);
        let mut solver = FaerSpdSolver::with_options(FaerOptions::default());
        solver.analyze(&m.pattern).unwrap();
        solver.factor(&m).unwrap();
        solver.factor(&m).unwrap(); // identity fast path in release builds
        let mismatch = CsrMatrix {
            pattern: other.pattern.clone(),
            values: m.values.clone(),
        };
        assert!(matches!(
            solver.factor(&mismatch),
            Err(SolverError::DimensionMismatch(_))
        ));
        // An equal pattern in a fresh allocation passes the full comparison.
        let copy = m.clone();
        solver.factor(&copy).unwrap();
        solver.factor(&m).unwrap();
    }
}
