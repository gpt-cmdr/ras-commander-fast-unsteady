//! Sparse Cholesky for SPD systems stored as upper-triangular CSR (Q1D and 2D engines).
//!
//! faer comes from `faer-fast` 0.24.401 on crates.io, a fork of faer 0.24.4 that adds the
//! pre-permuted numeric plan. Options, read once from the environment ([`FaerOptions`]):
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_FAER_DIRECT` | on | u32 indices and the fork's pre-permuted numeric plan (`llt_numeric_plan`): each refactorization gathers the values into the permuted structure built once at analysis, instead of permuting the matrix again. Bitwise identical factors. `0` restores the usize path that permutes on every factorization. |
//! | `FAST_UNSTEADY_FAER_SUPERNODAL` | `auto` | faer's simplicial/supernodal choice: `auto` (faer's flop-ratio threshold 1.0), `simplicial`, `supernodal`, a ratio multiplier such as `0.4`, or `rows:N` (supernodal from N rows). Changes the factorization, so it is a validated-level change, not a bitwise one. |
//! | `FAST_UNSTEADY_FAER_SMALL_RHS` | off | the fork's scalar one-RHS solve path for small supernodes (supernodal factors only; last bits may differ). |

use crate::nd_order::{self, NdParams};
use crate::spd_reuse::{self, Lru};
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::perm::PermRef;
use faer::prelude::{Reborrow, ReborrowMut};
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltNumericPlan, LltRef, SymbolicCholesky, SymbolicCholeskyRaw,
    SymmetricOrdering, factorize_symbolic_cholesky, simplicial, supernodal,
};
use faer::sparse::linalg::{SupernodalThreshold, SymbolicSupernodalParams};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Accum, Conj, MatMut, MatRef, Par, Side, linalg};
use std::cell::RefCell;
use std::sync::OnceLock;

/// Tuned supernode relaxation parameters for 2D planar/hydraulic meshes.
/// Merges small adjacent supernodes into wider BLAS-3 panels without bloating fill-in.
const SUPERNODAL_RELAX: &[(usize, f64)] = &[(16, 1.0), (64, 0.5), (128, 0.15), (usize::MAX, 0.08)];

/// Fill-reducing ordering strategy for sparse Cholesky.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ordering {
    /// Use Multilevel Nested Dissection for `n >= 20_000` and AMD below.
    Auto,
    /// Always use `faer`'s built-in AMD.
    Amd,
    /// Use Multilevel Nested Dissection from `min_rows` rows, AMD below.
    NestedDissection { min_rows: usize },
}

/// Default minimum matrix dimension for Multilevel Nested Dissection.
pub const DEFAULT_ND_MIN_ROWS: usize = 20_000;
/// Default minimum matrix dimension for multi-threaded numeric factorization.
pub const DEFAULT_PAR_MIN_ROWS: usize = 40_000;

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
    /// Fill-reducing ordering (`Auto` uses MLND for `n >= 20_000`, AMD below). Applies to the
    /// direct path only (`direct`, the default); the library path (`direct = false`,
    /// `FAST_UNSTEADY_FAER_DIRECT=0`) always uses faer's default ordering.
    pub ordering: Ordering,
    /// Use tuned supernodal relaxation thresholds (`SUPERNODAL_RELAX`) for supernodal factors.
    pub tuned_relax: bool,
    /// Use the direct zero-copy-permute single-RHS solve path (`true` by default).
    pub fast_1rhs_solve: bool,
    /// Explicit thread count for opt-in parallel factorization & ND ordering (`1` = `Par::Seq`).
    pub threads: usize,
    /// Minimum matrix rows to activate multi-threaded numeric factorization when `threads > 1`.
    pub par_min_rows: usize,
}

impl Default for FaerOptions {
    fn default() -> Self {
        Self {
            direct: true,
            supernodal: Supernodal::Auto,
            small_rhs: false,
            ordering: Ordering::Auto,
            tuned_relax: true,
            fast_1rhs_solve: true,
            threads: 1,
            par_min_rows: DEFAULT_PAR_MIN_ROWS,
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
        let ordering = std::env::var("FAST_UNSTEADY_FAER_ORDERING")
            .ok()
            .and_then(|v| match v.as_str() {
                "auto" => Some(Ordering::Auto),
                "amd" => Some(Ordering::Amd),
                "nd" => Some(Ordering::NestedDissection { min_rows: 0 }),
                text => text
                    .strip_prefix("nd:")
                    .and_then(|rows| rows.parse().ok())
                    .map(|min_rows| Ordering::NestedDissection { min_rows }),
            })
            .unwrap_or(d.ordering);
        let threads = std::env::var("FAST_UNSTEADY_FAER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(d.threads);
        let par_min_rows = std::env::var("FAST_UNSTEADY_FAER_PAR_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d.par_min_rows);
        Self {
            direct: on("FAST_UNSTEADY_FAER_DIRECT", d.direct),
            supernodal,
            small_rhs: on("FAST_UNSTEADY_FAER_SMALL_RHS", d.small_rhs),
            ordering,
            tuned_relax: on("FAST_UNSTEADY_FAER_TUNED_RELAX", d.tuned_relax),
            fast_1rhs_solve: on("FAST_UNSTEADY_FAER_FAST_1RHS", d.fast_1rhs_solve),
            threads,
            par_min_rows,
        }
    }

    fn use_nd(&self, rows: usize) -> bool {
        match self.ordering {
            Ordering::Auto => rows >= DEFAULT_ND_MIN_ROWS,
            Ordering::Amd => false,
            Ordering::NestedDissection { min_rows } => rows >= min_rows,
        }
    }

    fn factor_threads(&self, rows: usize) -> usize {
        if self.threads > 1 && rows >= self.par_min_rows {
            self.threads
        } else {
            1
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

fn make_par(threads: usize) -> Par {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 {
        return Par::rayon(threads);
    }
    let _ = threads;
    Par::Seq
}

static OPTIONS: OnceLock<FaerOptions> = OnceLock::new();

/// Set the faer options for the process (before the first faer solver is analysed).
pub fn configure(options: FaerOptions) -> Result<(), FaerOptions> {
    OPTIONS.set(options).map_err(|_| *self::options())?;
    // As the lazy initializer in `options` does: the library-level setting follows the options.
    faer::sparse::linalg::cholesky::set_small_rhs_fast_path(options.small_rhs);
    Ok(())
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
    symbolic: Symbolic,
    values: Vec<f64>,
    scratch: MemBuffer,
    factored: bool,
    /// The matrix values of the current factor (kept for the factor skip).
    input: Vec<f64>,
    scratch_bytes: usize,
    /// Reusable single-RHS solve buffers (zero per-solve allocation or redundant rhs copy).
    solve_x_perm: Vec<f64>,
    solve_tmp: Vec<f64>,
    /// Number of threads configured for numeric factorization of this analysis.
    factor_threads: usize,
    /// Whether to use the direct single-RHS solve path.
    fast_1rhs_solve: bool,
}

impl Analysis {
    /// Estimated heap bytes held, for the pattern cache's byte budget.
    fn bytes(&self) -> usize {
        let words = self.pattern.row_ptr.len()
            + self.pattern.col_idx.len()
            + 2 * self.values.len()
            + self.input.capacity()
            + self.solve_x_perm.capacity()
            + self.solve_tmp.capacity()
            + 4 * self.pattern.n;
        let plan = match &self.symbolic {
            Symbolic::Wide(_) => 0,
            Symbolic::Direct { .. } => 4 * (self.pattern.n + 3 * self.pattern.col_idx.len()),
        };
        8 * words + plan + self.scratch_bytes
    }
}

thread_local! {
    /// Pattern cache (`spd_reuse`): analyses parked by pattern.
    static PARKED: RefCell<Lru<Analysis>> = RefCell::new(Lru::default());
    static LAST_KIND: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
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
    fn park(&mut self) {
        if !spd_reuse::options().pattern_cache {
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

    fn symbolic(pattern: &CsrPattern) -> Result<(Symbolic, StackReq, usize), SolverError> {
        let faer_options = options();
        let mut params = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: faer_options.threshold(pattern.n),
            ..Default::default()
        };
        if faer_options.tuned_relax {
            params.supernodal_params = SymbolicSupernodalParams {
                relax: Some(SUPERNODAL_RELAX),
            };
        }
        let factor_threads = faer_options.factor_threads(pattern.n);
        let fac_par = make_par(factor_threads);
        let symbolic_error = |e| SolverError::Backend(format!("faer symbolic LLT: {e:?}"));
        if faer_options.direct {
            let (col_ptr, row_idx) = (narrow(&pattern.row_ptr)?, narrow(&pattern.col_idx)?);
            let lower = SymbolicSparseColMatRef::new_checked(
                pattern.n, pattern.n, &col_ptr, None, &row_idx,
            );
            let custom_perm = if faer_options.use_nd(pattern.n) {
                Some(nd_order::nested_dissection_order(
                    pattern.n,
                    &pattern.row_ptr,
                    &pattern.col_idx,
                    NdParams {
                        threads: faer_options.threads,
                        ..Default::default()
                    },
                ))
            } else {
                None
            };
            let ordering = match &custom_perm {
                None => SymmetricOrdering::Amd,
                Some((fwd, inv)) => {
                    SymmetricOrdering::Custom(PermRef::new_checked(fwd, inv, pattern.n))
                }
            };
            let symbolic = factorize_symbolic_cholesky(lower, Side::Lower, ordering, params)
                .map_err(symbolic_error)?;
            let plan = symbolic.llt_numeric_plan(lower, Side::Lower);
            let layout = symbolic
                .factorize_numeric_llt_with_plan_scratch::<f64>(fac_par, Default::default())
                .or(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
            Ok((Symbolic::Direct { symbolic, plan }, layout, factor_threads))
        } else {
            let symbolic = factorize_symbolic_cholesky(
                as_lower_csc(pattern),
                Side::Lower,
                Default::default(),
                params,
            )
            .map_err(symbolic_error)?;
            let layout = symbolic
                .factorize_numeric_llt_scratch::<f64>(fac_par, Default::default())
                .or(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
            Ok((Symbolic::Wide(symbolic), layout, factor_threads))
        }
    }

    fn factor_values(&mut self, values: &[f64]) -> Result<(), SolverError> {
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if values.len() != a.pattern.nnz() {
            a.factored = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        let options = spd_reuse::options();
        let track = options.skip_equal || spd_reuse::STATS;
        if track && a.factored && spd_reuse::bitwise_equal(&a.input, values) {
            spd_reuse::count("faer.values_equal_last_factor");
            if options.skip_equal {
                spd_reuse::note_skipped_factorization();
                return Ok(());
            }
        }
        a.factored = false;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }
        let _timer = spd_reuse::timer("faer.numeric");
        let supernodal = a.symbolic.supernodal();
        let numeric_error = |e| non_positive_pivot(supernodal, e);
        let par = make_par(a.factor_threads);
        match &a.symbolic {
            Symbolic::Wide(symbolic) => {
                let mat = SparseColMatRef::new(as_lower_csc(&a.pattern), values);
                let mut run = || {
                    symbolic
                        .factorize_numeric_llt(
                            &mut a.values,
                            mat,
                            Side::Lower,
                            Default::default(),
                            par,
                            MemStack::new(&mut a.scratch),
                            Default::default(),
                        )
                        .map(|_| ())
                };
                #[cfg(feature = "faer-parallel")]
                let res = if a.factor_threads > 1 && supernodal {
                    spindle::with_lock(a.factor_threads, run)
                } else {
                    run()
                };
                #[cfg(not(feature = "faer-parallel"))]
                let res = run();
                res.map_err(numeric_error)?;
            }
            Symbolic::Direct { symbolic, plan } => {
                let mut run = || {
                    symbolic
                        .factorize_numeric_llt_with_plan(
                            &mut a.values,
                            values,
                            plan,
                            Default::default(),
                            par,
                            MemStack::new(&mut a.scratch),
                            Default::default(),
                        )
                        .map(|_| ())
                };
                #[cfg(feature = "faer-parallel")]
                let res = if a.factor_threads > 1 && supernodal {
                    spindle::with_lock(a.factor_threads, run)
                } else {
                    run()
                };
                #[cfg(not(feature = "faer-parallel"))]
                let res = run();
                res.map_err(numeric_error)?;
            }
        }
        if track {
            if a.input.len() == values.len() {
                a.input.copy_from_slice(values);
            } else {
                a.input.clear();
                a.input.extend_from_slice(values);
            }
        }
        a.factored = true;
        Ok(())
    }
}

/// Direct single-RHS solve `L L^T x = rhs` for u32-indexed `SymbolicCholesky`.
///
/// Permutes `rhs` directly into `x_perm` (avoiding `LltRef`'s redundant `x.copy_from_slice(rhs)`).
/// For simplicial factors this is bitwise identical to `LltRef::solve_in_place_with_conj`.
/// For supernodal factors this avoids `faer`'s dense BLAS dispatch on small/medium supernodes
/// (fixing the bypass of `small_rhs_fast_path` in `SupernodalLltRef::solve_in_place_with_conj`).
fn solve_1rhs_direct(
    symbolic: &SymbolicCholesky<u32>,
    values: &[f64],
    rhs: &[f64],
    x_out: &mut [f64],
    x_perm: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    stack: &mut MemStack,
) {
    const DIRECT_SCATTER_MAX: usize = 8;
    const DENSE_THRESH: usize = 128;

    let n = symbolic.nrows();
    if x_perm.len() < n {
        x_perm.resize(n, 0.0);
    }

    let x_buf: &mut [f64] = if let Some(perm) = symbolic.perm() {
        let fwd = perm.arrays().0;
        let xp = &mut x_perm[..n];
        for (dst, &f) in xp.iter_mut().zip(fwd) {
            *dst = rhs[f as usize];
        }
        xp
    } else {
        x_out.copy_from_slice(rhs);
        x_out
    };

    match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(sym) => {
            let this = simplicial::SimplicialLltRef::new(sym, values);
            let mat = MatMut::from_column_major_slice_mut(x_buf, n, 1);
            this.solve_in_place_with_conj(Conj::No, mat, Par::Seq, stack);
        }
        SymbolicCholeskyRaw::Supernodal(sym) => {
            let llt = supernodal::SupernodalLltRef::new(sym, values);
            let nsup = sym.n_supernodes();
            if tmp.len() < n {
                tmp.resize(n, 0.0);
            }

            // Forward solve: L y = b
            for s in 0..nsup {
                let sup = llt.supernode(s);
                let ls = sup.val();
                let size = ls.ncols();
                let start = sup.start();
                let pat = sup.pattern();
                let pat_len = pat.len();

                if size >= DENSE_THRESH && pat_len >= DENSE_THRESH {
                    let (ls_top, ls_bot) = ls.split_at_row(size);
                    let mut x_top = MatMut::from_column_major_slice_mut(
                        &mut x_buf[start..start + size],
                        size,
                        1,
                    );
                    linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
                        ls_top,
                        Conj::No,
                        x_top.rb_mut(),
                        Par::Seq,
                    );
                    let mut tmat =
                        MatMut::from_column_major_slice_mut(&mut tmp[..pat_len], pat_len, 1);
                    linalg::matmul::matmul_with_conj(
                        tmat.rb_mut(),
                        Accum::Replace,
                        ls_bot,
                        Conj::No,
                        x_top.rb(),
                        Conj::No,
                        1.0,
                        Par::Seq,
                    );
                    for (&row, &ti) in pat.iter().zip(&tmp[..pat_len]) {
                        x_buf[row as usize] -= ti;
                    }
                    continue;
                }

                if size <= DIRECT_SCATTER_MAX || pat_len == 0 {
                    for j in 0..size {
                        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                        let xj = x_buf[start + j] / col[j];
                        x_buf[start + j] = xj;
                        let sub = &col[j + 1..size];
                        let x_sub = &mut x_buf[start + j + 1..start + size];
                        for (xi, &lij) in x_sub.iter_mut().zip(sub) {
                            *xi -= lij * xj;
                        }
                        let bot = &col[size..size + pat_len];
                        for (&row, &lij) in pat.iter().zip(bot) {
                            x_buf[row as usize] -= lij * xj;
                        }
                    }
                } else {
                    let t = &mut tmp[..pat_len];
                    {
                        let col = ls.col(0).try_as_col_major().unwrap().as_slice();
                        let x0 = x_buf[start] / col[0];
                        x_buf[start] = x0;
                        let sub = &col[1..size];
                        let x_sub = &mut x_buf[start + 1..start + size];
                        for (xi, &li0) in x_sub.iter_mut().zip(sub) {
                            *xi -= li0 * x0;
                        }
                        let bot = &col[size..size + pat_len];
                        for (ti, &li0) in t.iter_mut().zip(bot) {
                            *ti = li0 * x0;
                        }
                    }
                    for j in 1..size {
                        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                        let xj = x_buf[start + j] / col[j];
                        x_buf[start + j] = xj;
                        let sub = &col[j + 1..size];
                        let x_sub = &mut x_buf[start + j + 1..start + size];
                        for (xi, &lij) in x_sub.iter_mut().zip(sub) {
                            *xi -= lij * xj;
                        }
                        let bot = &col[size..size + pat_len];
                        for (ti, &lij) in t.iter_mut().zip(bot) {
                            *ti += lij * xj;
                        }
                    }
                    for (&row, &ti) in pat.iter().zip(t.iter()) {
                        x_buf[row as usize] -= ti;
                    }
                }
            }

            // Backward solve: L^T x = y
            for s in (0..nsup).rev() {
                let sup = llt.supernode(s);
                let ls = sup.val();
                let size = ls.ncols();
                let start = sup.start();
                let pat = sup.pattern();
                let pat_len = pat.len();

                if size >= DENSE_THRESH && pat_len >= DENSE_THRESH {
                    let (ls_top, ls_bot) = ls.split_at_row(size);
                    for (ti, &row) in tmp[..pat_len].iter_mut().zip(pat) {
                        *ti = x_buf[row as usize];
                    }
                    let tmat = MatRef::from_column_major_slice(&tmp[..pat_len], pat_len, 1);
                    let mut x_top = MatMut::from_column_major_slice_mut(
                        &mut x_buf[start..start + size],
                        size,
                        1,
                    );
                    linalg::matmul::matmul_with_conj(
                        x_top.rb_mut(),
                        Accum::Add,
                        ls_bot.transpose(),
                        Conj::No,
                        tmat,
                        Conj::No,
                        -1.0,
                        Par::Seq,
                    );
                    linalg::triangular_solve::solve_upper_triangular_in_place_with_conj(
                        ls_top.transpose(),
                        Conj::No,
                        x_top.rb_mut(),
                        Par::Seq,
                    );
                    continue;
                }

                if size <= DIRECT_SCATTER_MAX || pat_len == 0 {
                    for j in (0..size).rev() {
                        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                        let mut acc = x_buf[start + j];
                        let bot = &col[size..size + pat_len];
                        for (&row, &lij) in pat.iter().zip(bot) {
                            acc -= lij * x_buf[row as usize];
                        }
                        let sub = &col[j + 1..size];
                        let x_sub = &x_buf[start + j + 1..start + size];
                        for (&xi, &lij) in x_sub.iter().zip(sub) {
                            acc -= lij * xi;
                        }
                        x_buf[start + j] = acc / col[j];
                    }
                } else {
                    let t = &mut tmp[..pat_len];
                    for (ti, &row) in t.iter_mut().zip(pat) {
                        *ti = x_buf[row as usize];
                    }
                    for j in (0..size).rev() {
                        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                        let bot = &col[size..size + pat_len];
                        let mut s0 = 0.0;
                        let mut s1 = 0.0;
                        let mut s2 = 0.0;
                        let mut s3 = 0.0;
                        let chunks = pat_len / 4;
                        let base = chunks * 4;
                        for k in 0..chunks {
                            let i = k * 4;
                            s0 += bot[i] * t[i];
                            s1 += bot[i + 1] * t[i + 1];
                            s2 += bot[i + 2] * t[i + 2];
                            s3 += bot[i + 3] * t[i + 3];
                        }
                        let mut bot_sum = (s0 + s1) + (s2 + s3);
                        for i in base..pat_len {
                            bot_sum += bot[i] * t[i];
                        }
                        let sub = &col[j + 1..size];
                        let x_sub = &x_buf[start + j + 1..start + size];
                        let mut sub_sum = 0.0;
                        for (&xi, &lij) in x_sub.iter().zip(sub) {
                            sub_sum += lij * xi;
                        }
                        x_buf[start + j] = (x_buf[start + j] - bot_sum - sub_sum) / col[j];
                    }
                }
            }
        }
    }

    if let Some(perm) = symbolic.perm() {
        let inv = perm.arrays().1;
        let xp = &x_perm[..n];
        for (dst, &inv_i) in x_out.iter_mut().zip(inv) {
            *dst = xp[inv_i as usize];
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

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        // Fast path: if this solver already holds the exact same pattern, reuse it in place.
        if let Some(a) = &self.analysis
            && &a.pattern == pattern
        {
            if spd_reuse::STATS {
                let key = spd_reuse::csr_key(pattern);
                spd_reuse::pattern("faer", key);
                spd_reuse::count("faer.cache_hit");
                spd_reuse::note_hit(true);
            }
            return Ok(());
        }
        pattern.validate_spd_upper()?;
        let options = spd_reuse::options();
        if spd_reuse::STATS || options.pattern_cache {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("faer", key);
            if options.pattern_cache {
                self.park();
                if let Some(found) =
                    PARKED.with(|p| p.borrow_mut().take(key, |a| &a.pattern == pattern))
                {
                    spd_reuse::count("faer.cache_hit");
                    spd_reuse::note_hit(true);
                    self.analysis = Some(found);
                    return Ok(());
                }
                spd_reuse::count("faer.cache_miss");
                spd_reuse::note_hit(false);
            }
        }
        let _timer = spd_reuse::timer("faer.symbolic");
        let (symbolic, layout, factor_threads) = Self::symbolic(pattern)?;
        let supernodal = symbolic.supernodal();
        if supernodal { &SUPERNODAL } else { &SIMPLICIAL }
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAST_KIND.with(|k| {
            k.set(Some(if supernodal {
                "supernodal"
            } else {
                "simplicial"
            }))
        });
        let scratch_bytes = layout.size_bytes();
        let scratch = MemBuffer::new(layout);
        self.analysis = Some(Analysis {
            pattern: pattern.clone(),
            values: vec![0.0; symbolic.len_val()],
            symbolic,
            scratch,
            factored: false,
            input: Vec::new(),
            scratch_bytes,
            solve_x_perm: Vec::new(),
            solve_tmp: Vec::new(),
            factor_threads,
            fast_1rhs_solve: self::options().fast_1rhs_solve,
        });
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if matrix.pattern != a.pattern || matrix.values.len() != a.pattern.nnz() {
            a.factored = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        self.factor_values(&matrix.values)
    }

    fn factor_solve_analyzed(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.factor_values(&matrix.values)?;
        self.solve(rhs, x)
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let a = self
            .analysis
            .as_mut()
            .filter(|a| a.factored)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let n = a.pattern.n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let _timer = spd_reuse::timer("faer.solve");
        let stack = MemStack::new(&mut a.scratch);
        match &a.symbolic {
            Symbolic::Wide(symbolic) => {
                x.copy_from_slice(rhs);
                let x = MatMut::from_column_major_slice_mut(x, n, 1);
                LltRef::new(symbolic, &a.values).solve_in_place_with_conj(
                    Conj::No,
                    x,
                    Par::Seq,
                    stack,
                );
            }
            Symbolic::Direct { symbolic, .. } if a.fast_1rhs_solve => {
                solve_1rhs_direct(
                    symbolic,
                    &a.values,
                    rhs,
                    x,
                    &mut a.solve_x_perm,
                    &mut a.solve_tmp,
                    stack,
                );
            }
            Symbolic::Direct { symbolic, .. } => {
                x.copy_from_slice(rhs);
                let x = MatMut::from_column_major_slice_mut(x, n, 1);
                LltRef::new(symbolic, &a.values).solve_in_place_with_conj(
                    Conj::No,
                    x,
                    Par::Seq,
                    stack,
                );
            }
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

    fn solve_with(
        matrix: &CsrMatrix,
        symbolic: Symbolic,
        layout: StackReq,
        fast_1rhs_solve: bool,
    ) -> Vec<f64> {
        let mut solver = FaerSpdSolver {
            analysis: Some(Analysis {
                pattern: matrix.pattern.clone(),
                values: vec![0.0; symbolic.len_val()],
                symbolic,
                scratch_bytes: 0,
                scratch: MemBuffer::new(layout),
                factored: false,
                input: Vec::new(),
                solve_x_perm: Vec::new(),
                solve_tmp: Vec::new(),
                factor_threads: 1,
                fast_1rhs_solve,
            }),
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
                values: vec![0.0; symbolic.len_val()],
                symbolic,
                scratch_bytes: 0,
                scratch: MemBuffer::new(layout),
                factored: false,
                input: Vec::new(),
                solve_x_perm: Vec::new(),
                solve_tmp: Vec::new(),
                factor_threads: 1,
                fast_1rhs_solve: false,
            }),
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
    static FAST_PATH: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
            let a = solve_with(&m, Symbolic::Wide(wide), wide_layout, false);
            let b = solve_with(&m, Symbolic::Direct { symbolic, plan }, layout, false);
            assert!(
                spd_reuse::bitwise_equal(&a, &b),
                "side {side} {threshold:?}"
            );
        }
    }

    /// The fork's one-RHS small-supernode solve and direct single-RHS solve agree with the dense
    /// dispatch to rounding.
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
                solve_with(&m, Symbolic::Direct { symbolic, plan }, layout, fast)
            };
            let dense = solve(false);
            let fast = solve(true);
            // `f64::max` drops NaN, so a non-finite result would otherwise pass.
            assert!(dense.iter().chain(&fast).all(|v| v.is_finite()));
            let scale = dense.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let worst = dense
                .iter()
                .zip(&fast)
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            println!(
                "direct 1-RHS path n={} bitwise={} max|dx|/max|x|={:.3e}",
                m.pattern.n,
                spd_reuse::bitwise_equal(&dense, &fast),
                worst / scale
            );
            assert!(worst <= 1e-12 * scale);
        }
    }
}
