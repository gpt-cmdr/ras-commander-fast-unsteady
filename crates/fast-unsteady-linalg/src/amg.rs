//! Pure-Rust $O(N)$ Double-Pairwise Aggregation AMG-FCG solver for symmetric positive definite
//! (SPD) matrices stored as upper-triangular CSR.
//!
//! Designed for Casulli 2D Diffusion Wave and SWE-ELM pressure systems ($\mathbf{A} = \mathbf{D} + \mathbf{T}$),
//! following Notay (2010) double-pairwise aggregation with K-cycle (Notay & Vassilevski 2008)
//! and outer Flexible Conjugate Gradient (`FCG`, Notay 2000) in full FP64 precision.
//!
//! The post-fix parity records in `equivalence/cpu-amg.json` document L2 or better on all nine plans.
//! The synthetic high-contrast tests check algebraic accuracy.
//!
//! Key design safeguards:
//! - **Full FP64 hierarchy and outer FCG by default**: avoids FP32 diagonal absorption on
//!   high-contrast river cells and never applies Jacobi equilibration before boolean aggregation
//!   (which would destroy the constant near-nullspace $\mathbf{1}$). The opt-in FP32 cycle only
//!   replaces the preconditioner application; the FP64 residual still decides convergence.
//! - **Exact $O(N)$ inner-sweep diagonal-only refresh**: detects when off-diagonal entries are
//!   bitwise unchanged from the prior factorization (the Casulli inner volume-balance loop) and
//!   updates all coarse diagonals via $D_c[I] \mathrel{+}= \sum_{i \in I} \Delta D_i$ plus
//!   coarsest-level dense Cholesky refactorization, skipping aggregation and Galerkin assembly.
//! - **Coarsening-rate K-cycle safeguard**: performs at most two pairwise passes. The hierarchy
//!   enables a K-cycle at a coarsening ratio of at least 2.0, and uses a V-cycle below that ratio.
//! - **Deterministic by default (`threads = 1`)**: lexicographic forward/backward Gauss-Seidel
//!   exploiting the exact $(D+L)x = b \implies r = -Ux$ split. Opt-in multi-threading via
//!   `FAST_UNSTEADY_AMG_THREADS` uses deterministic graph coloring and a fixed row split, on
//!   scoped OS threads (no extra crate) or, with the `amg-parallel` feature, a persistent `rayon`
//!   pool.
//!
//! Environment variables (read by the first call to [`options`], which may occur during
//! a default solver's factor or solve):
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_AMG_TOL` | `1e-10` | Relative residual stopping tolerance $\|r\|_2 / \|b\|_2 \le \text{tol}$. |
//! | `FAST_UNSTEADY_AMG_MAX_ITERS` | `100` | Maximum outer FCG iterations per solve. |
//! | `FAST_UNSTEADY_AMG_THREADS` | `1` | Thread count (`1` = sequential deterministic; `0` = all logical cores; `N > 1` = N threads). |
//! | `FAST_UNSTEADY_AMG_PAR_MIN_N` | `8192` with `amg-parallel`, else `65536` | Smallest level dimension that uses the worker threads. |
//! | `FAST_UNSTEADY_AMG_SMOOTHER` | `sgs` | `sgs` (symmetric Gauss-Seidel) or `chebyshev` (data-parallel $\ell_1$-Jacobi Chebyshev polynomial). |
//! | `FAST_UNSTEADY_AMG_V_FP32` | `0` | `1` runs the cycle (preconditioner) in FP32 inside the exact FP64 FCG; implies `chebyshev`. |
//! | `FAST_UNSTEADY_AMG_CHEB_DEGREE` | `2` | Chebyshev polynomial degree, 1 to 16. |
//! | `FAST_UNSTEADY_AMG_CHEB_RATIO` | `4` | Ratio of the largest to the smallest eigenvalue the Chebyshev polynomial damps, above 1. |
//!
//! With the `amg-parallel` feature the worker threads form one persistent `rayon` pool per solver
//! driver instead of fresh OS threads for every kernel. The outer FCG residual, the cycle's
//! operator applications and the dot products stay in FP64 whatever the cycle precision; only the
//! preconditioner application runs in FP32, and the coarsest dense Cholesky factor stays FP64.

mod spmv;
use crate::spd_reuse;
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};
#[cfg(not(feature = "amg-parallel"))]
use std::sync::Condvar;
#[cfg(not(feature = "amg-parallel"))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Barrier, OnceLock};

/// Sentinel aggregate ID for isolated (zero off-diagonal) rows solved directly by the fine smoother.
const UNAGGREGATED: u32 = u32::MAX;
/// Default minimum level dimension before enabling multi-threaded kernels without a persistent
/// pool. Smaller levels fit in L2/L3 cache and execute faster sequentially without OS
/// thread-spawn overhead.
const LEGACY_PAR_THRESHOLD: usize = 65_536;
/// Default minimum level dimension with the persistent `amg-parallel` rayon pool, where a kernel
/// costs one pool wake-up instead of a thread spawn per worker.
const POOLED_PAR_THRESHOLD: usize = 8_192;
/// Default `par_min_n` of this build.
const DEFAULT_PAR_MIN_N: usize = if cfg!(feature = "amg-parallel") {
    POOLED_PAR_THRESHOLD
} else {
    LEGACY_PAR_THRESHOLD
};
/// Largest worker count; the persistent pools are indexed by thread count.
const MAX_AMG_THREADS: usize = 128;
/// Largest Chebyshev polynomial degree.
const MAX_CHEB_DEGREE: usize = 16;
/// Maximum bucket count for Notay's strong-dependent degree priority queue.
const MAX_BUCKET: usize = 32;
/// Coarsening factor threshold below which a level uses a V-cycle instead of a K-cycle.
const MIN_KCYCLE_COARSENING: f64 = 2.0;
/// Notay & Vassilevski (2008) K-cycle early-exit residual reduction threshold.
const KCYCLE_T: f64 = 0.25;
/// Maximum AMG hierarchy depth (guards against pathological graphs).
const MAX_LEVELS: usize = 24;
/// A pairwise pass that keeps more than this part of the rows absorbs the single ones.
const POOR_PAIRING: f64 = 0.6;

/// The relaxation applied before and after each coarse-grid correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmgSmoother {
    /// One symmetric Gauss-Seidel sweep (graph-colored when the level runs on several threads).
    #[default]
    SymmetricGaussSeidel,
    /// A Chebyshev polynomial in the $\ell_1$-Jacobi-preconditioned operator: every row update is
    /// independent, so it needs no coloring and no row permutation.
    Chebyshev,
}

impl AmgSmoother {
    /// Parse a `FAST_UNSTEADY_AMG_SMOOTHER` value (`sgs` or `chebyshev`).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "sgs" | "gauss-seidel" => Some(Self::SymmetricGaussSeidel),
            "chebyshev" | "cheb" => Some(Self::Chebyshev),
            _ => None,
        }
    }

    /// The name [`Self::parse`] accepts.
    pub fn name(self) -> &'static str {
        match self {
            Self::SymmetricGaussSeidel => "sgs",
            Self::Chebyshev => "chebyshev",
        }
    }
}

/// Parse a `FAST_UNSTEADY_AMG_V_FP32` value.
pub fn parse_flag(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Configuration options for [`AmgSpdSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmgOptions {
    /// Relative residual stopping criterion `||b - A x||_2 / ||b||_2 <= tol`.
    pub tol: f64,
    /// Maximum outer Flexible CG iterations.
    pub max_iters: usize,
    /// Worker threads (`1` = deterministic sequential; `0` = available CPU parallelism).
    pub threads: usize,
    /// Strong negative coupling threshold $\beta \in (0, 1)$ for Notay pairwise aggregation.
    pub beta: f64,
    /// Truncation window $m_{\max}$ for outer Flexible CG (`FCG(m_max)`), at least one.
    pub fcg_window: usize,
    /// Direct dense Cholesky cutoff dimension for the coarsest level.
    pub coarsest_size: usize,
    /// Smallest level dimension that runs on the worker threads when `threads > 1`.
    pub par_min_n: usize,
    /// Relaxation before and after each coarse-grid correction.
    pub smoother: AmgSmoother,
    /// Run the cycle (preconditioner) in FP32 inside the exact FP64 outer FCG. Implies the
    /// Chebyshev smoother; falls back to the FP64 cycle when the hierarchy has no dense coarsest
    /// factor.
    pub v_fp32: bool,
    /// Chebyshev polynomial degree (`1..=16`).
    pub cheb_degree: usize,
    /// Chebyshev interval ratio: the polynomial damps $[\lambda_{\max}/\text{ratio}, \lambda_{\max}]$
    /// of the $\ell_1$-Jacobi-scaled operator (finite, above one).
    pub cheb_ratio: f64,
}

impl Default for AmgOptions {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iters: 100,
            threads: 1,
            beta: 0.25,
            fcg_window: 4,
            coarsest_size: 256,
            par_min_n: DEFAULT_PAR_MIN_N,
            smoother: AmgSmoother::SymmetricGaussSeidel,
            v_fp32: false,
            cheb_degree: 2,
            cheb_ratio: 4.0,
        }
    }
}

impl AmgOptions {
    /// Read options from environment variables, falling back to [`Self::default`].
    pub fn from_env() -> Self {
        let d = Self::default();
        let tol = std::env::var("FAST_UNSTEADY_AMG_TOL")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(d.tol);
        let max_iters = std::env::var("FAST_UNSTEADY_AMG_MAX_ITERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(d.max_iters);
        let threads = std::env::var("FAST_UNSTEADY_AMG_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.threads);
        let par_min_n = std::env::var("FAST_UNSTEADY_AMG_PAR_MIN_N")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.par_min_n);
        let smoother = std::env::var("FAST_UNSTEADY_AMG_SMOOTHER")
            .ok()
            .and_then(|v| AmgSmoother::parse(&v))
            .unwrap_or(d.smoother);
        let v_fp32 = std::env::var("FAST_UNSTEADY_AMG_V_FP32")
            .ok()
            .and_then(|v| parse_flag(&v))
            .unwrap_or(d.v_fp32);
        let cheb_degree = std::env::var("FAST_UNSTEADY_AMG_CHEB_DEGREE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| (1..=MAX_CHEB_DEGREE).contains(v))
            .unwrap_or(d.cheb_degree);
        let cheb_ratio = std::env::var("FAST_UNSTEADY_AMG_CHEB_RATIO")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or(d.cheb_ratio);
        Self {
            tol,
            max_iters,
            threads,
            par_min_n,
            smoother,
            v_fp32,
            cheb_degree,
            cheb_ratio,
            ..d
        }
    }

    fn effective_threads(&self) -> usize {
        let requested = match self.threads {
            0 => std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
            n => n,
        };
        requested.clamp(1, MAX_AMG_THREADS)
    }

    /// The smoother the cycle uses: the FP32 cycle is Chebyshev-only.
    pub fn effective_smoother(&self) -> AmgSmoother {
        if self.v_fp32 {
            AmgSmoother::Chebyshev
        } else {
            self.smoother
        }
    }
}

static OPTIONS: OnceLock<AmgOptions> = OnceLock::new();

/// Set process-wide default AMG options before the first call to [`options`], which may occur
/// during a default solver's factor or solve.
pub fn configure(options: AmgOptions) -> Result<(), AmgOptions> {
    OPTIONS.set(options).map_err(|_| *self::options())
}

/// Process-wide default AMG options, initialized and frozen by the first call.
pub fn options() -> &'static AmgOptions {
    OPTIONS.get_or_init(AmgOptions::from_env)
}

/// Process-wide counters of everything the AMG solvers did in this process.
///
/// Always on, unlike the `solver-stats` counters of [`spd_reuse`], which are a development
/// feature. The CLI reports a snapshot in `engine_report.amg`, so a run records how many systems
/// the iterative solver solved, how many were small enough for the dense direct path, and
/// whether any fail-closed guard fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AmgRunStats {
    /// Completed linear solves (iterative and dense direct).
    pub solves: u64,
    /// Solves answered by the dense direct path (a single level at or below `coarsest_size`).
    pub dense_direct_solves: u64,
    /// Outer FCG iterations summed over all solves.
    pub iterations: u64,
    /// Most outer FCG iterations any one solve needed.
    pub max_iterations: u64,
    /// Complete hierarchy builds (aggregation, Galerkin products, coarsest factor).
    pub full_setups: u64,
    /// Diagonal-only refreshes that kept the hierarchy.
    pub diag_refreshes: u64,
    /// Factor calls skipped because the values were bitwise unchanged.
    pub skipped_factors: u64,
    /// `amg.dense_pivot_rejected`: a dense pivot was rejected.
    pub dense_pivot_rejected: u64,
    /// `amg.refresh_pivot_rebuild`: a refresh hit a rejected coarse pivot and the hierarchy was rebuilt.
    pub refresh_pivot_rebuild: u64,
    /// `amg.diag_refresh_rebuild`: a refresh failed and the hierarchy was rebuilt.
    pub diag_refresh_rebuild: u64,
    /// `amg.diag_refresh_cancellation`: a refresh saw diagonal cancellation and the hierarchy was rebuilt.
    pub diag_refresh_cancellation: u64,
    /// `amg.kcycle_breakdown`: a K-cycle step broke down.
    pub kcycle_breakdown: u64,
    /// `amg.kcycle_finite_first_fallback`.
    pub kcycle_finite_first_fallback: u64,
    /// `amg.kcycle_finite_second_fallback`.
    pub kcycle_finite_second_fallback: u64,
    /// `amg.fp32_cycle_fallback`: an FP32 cycle failed or was not finite and the FP64 cycle
    /// served that preconditioner application instead.
    pub fp32_cycle_fallback: u64,
    /// Preconditioner applications served by the FP32 cycle.
    pub fp32_cycles: u64,
}

impl AmgRunStats {
    /// Events that mean a fail-closed guard fired (all of them are handled; none returns a wrong
    /// result, but each is worth a line in the run record).
    pub fn guard_events(&self) -> u64 {
        self.dense_pivot_rejected
            + self.refresh_pivot_rebuild
            + self.diag_refresh_rebuild
            + self.diag_refresh_cancellation
            + self.kcycle_breakdown
            + self.kcycle_finite_first_fallback
            + self.kcycle_finite_second_fallback
            + self.fp32_cycle_fallback
    }
}

struct RunCounters {
    solves: AtomicU64,
    dense_direct_solves: AtomicU64,
    iterations: AtomicU64,
    max_iterations: AtomicU64,
    full_setups: AtomicU64,
    diag_refreshes: AtomicU64,
    skipped_factors: AtomicU64,
    dense_pivot_rejected: AtomicU64,
    refresh_pivot_rebuild: AtomicU64,
    diag_refresh_rebuild: AtomicU64,
    diag_refresh_cancellation: AtomicU64,
    kcycle_breakdown: AtomicU64,
    kcycle_finite_first_fallback: AtomicU64,
    kcycle_finite_second_fallback: AtomicU64,
    fp32_cycle_fallback: AtomicU64,
    fp32_cycles: AtomicU64,
}

static RUN: RunCounters = RunCounters {
    solves: AtomicU64::new(0),
    dense_direct_solves: AtomicU64::new(0),
    iterations: AtomicU64::new(0),
    max_iterations: AtomicU64::new(0),
    full_setups: AtomicU64::new(0),
    diag_refreshes: AtomicU64::new(0),
    skipped_factors: AtomicU64::new(0),
    dense_pivot_rejected: AtomicU64::new(0),
    refresh_pivot_rebuild: AtomicU64::new(0),
    diag_refresh_rebuild: AtomicU64::new(0),
    diag_refresh_cancellation: AtomicU64::new(0),
    kcycle_breakdown: AtomicU64::new(0),
    kcycle_finite_first_fallback: AtomicU64::new(0),
    kcycle_finite_second_fallback: AtomicU64::new(0),
    fp32_cycle_fallback: AtomicU64::new(0),
    fp32_cycles: AtomicU64::new(0),
};

/// A snapshot of the process-wide AMG counters.
pub fn run_stats() -> AmgRunStats {
    let get = |counter: &AtomicU64| counter.load(AtomicOrdering::Relaxed);
    AmgRunStats {
        solves: get(&RUN.solves),
        dense_direct_solves: get(&RUN.dense_direct_solves),
        iterations: get(&RUN.iterations),
        max_iterations: get(&RUN.max_iterations),
        full_setups: get(&RUN.full_setups),
        diag_refreshes: get(&RUN.diag_refreshes),
        skipped_factors: get(&RUN.skipped_factors),
        dense_pivot_rejected: get(&RUN.dense_pivot_rejected),
        refresh_pivot_rebuild: get(&RUN.refresh_pivot_rebuild),
        diag_refresh_rebuild: get(&RUN.diag_refresh_rebuild),
        diag_refresh_cancellation: get(&RUN.diag_refresh_cancellation),
        kcycle_breakdown: get(&RUN.kcycle_breakdown),
        kcycle_finite_first_fallback: get(&RUN.kcycle_finite_first_fallback),
        kcycle_finite_second_fallback: get(&RUN.kcycle_finite_second_fallback),
        fp32_cycle_fallback: get(&RUN.fp32_cycle_fallback),
        fp32_cycles: get(&RUN.fp32_cycles),
    }
}

/// Records a named fail-closed event in the always-on counters and in the `solver-stats` counters.
fn event(name: &'static str) {
    let counter = match name {
        "amg.dense_pivot_rejected" => Some(&RUN.dense_pivot_rejected),
        "amg.refresh_pivot_rebuild" => Some(&RUN.refresh_pivot_rebuild),
        "amg.diag_refresh_rebuild" => Some(&RUN.diag_refresh_rebuild),
        "amg.diag_refresh_cancellation" => Some(&RUN.diag_refresh_cancellation),
        "amg.kcycle_breakdown" => Some(&RUN.kcycle_breakdown),
        "amg.kcycle_finite_first_fallback" => Some(&RUN.kcycle_finite_first_fallback),
        "amg.kcycle_finite_second_fallback" => Some(&RUN.kcycle_finite_second_fallback),
        "amg.fp32_cycle_fallback" => Some(&RUN.fp32_cycle_fallback),
        _ => None,
    };
    if let Some(counter) = counter {
        counter.fetch_add(1, AtomicOrdering::Relaxed);
    }
    spd_reuse::count(name);
}

/// How a kernel splits its rows over the worker threads.
#[derive(Debug, Clone, Copy)]
struct Par {
    threads: usize,
    /// Smallest dimension that uses the workers.
    min_n: usize,
}

impl Par {
    /// Everything sequential.
    const SEQ: Par = Par {
        threads: 1,
        min_n: usize::MAX,
    };

    /// Whether a kernel over `n` rows runs on the workers.
    #[inline]
    fn active(self, n: usize) -> bool {
        self.threads > 1 && n >= self.min_n
    }
}

/// The persistent worker pool for `threads` workers (`None` if it could not be created).
#[cfg(feature = "amg-parallel")]
fn par_pool(threads: usize) -> Option<std::sync::Arc<rayon::ThreadPool>> {
    // Dedicated to the calling driver. A process-wide pool would inherit the
    // first storm's affinity and serialize unrelated barrier sweeps.
    thread_local! {
        static LOCAL: std::cell::RefCell<Option<std::sync::Arc<rayon::ThreadPool>>> = const {std::cell::RefCell::new(None)};
    }
    let threads = threads.clamp(1, MAX_AMG_THREADS);
    LOCAL.with_borrow_mut(|slot| {
        if slot
            .as_ref()
            .is_none_or(|pool| pool.current_num_threads() != threads)
        {
            *slot = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("amg-worker-{index}"))
                .build()
                .ok()
                .map(std::sync::Arc::new);
        }
        slot.clone()
    })
}

/// Rows per chunk when `n` rows are split over `threads` workers.
#[inline]
fn chunk_len(threads: usize, n: usize) -> usize {
    n.div_ceil(threads.max(1)).max(1)
}

/// Partition outputs with `chunks_mut` on the driver. Each task owns its
/// slices, including when several arrays are updated in one pass.
fn for_chunks<T: Send, I: IntoIterator<Item = T>>(
    par: Par,
    n: usize,
    parts: impl FnOnce(usize) -> I,
    f: impl Fn(T, usize, usize) + Sync,
) {
    if n == 0 {
        return;
    }
    let threads = if par.active(n) { par.threads } else { 1 };
    let chunk = chunk_len(threads, n);
    let mut parts = parts(chunk).into_iter().enumerate();
    let run = |(c, part)| {
        let lo = c * chunk;
        f(part, lo, (lo + chunk).min(n));
    };
    if chunk >= n {
        run(parts.next().expect("one output chunk"));
        return;
    }
    let run = &run;
    #[cfg(feature = "amg-parallel")]
    if let Some(pool) = par_pool(threads) {
        pool.in_place_scope(|scope| {
            for part in parts {
                scope.spawn(move |_| run(part));
            }
        });
        return;
    }
    std::thread::scope(|scope| {
        for part in parts {
            scope.spawn(move || run(part));
        }
    });
}

/// Sum partial results in chunk order. Keep the serial reduction unchanged.
fn par_sum<T: Send, I: IntoIterator<Item = T>>(
    par: Par,
    n: usize,
    parts: impl FnOnce(usize) -> I,
    f: impl Fn(T, usize, usize) -> f64 + Sync,
) -> f64 {
    if !par.active(n) {
        return f(
            parts(n.max(1))
                .into_iter()
                .next()
                .expect("one output chunk"),
            0,
            n,
        );
    }
    let chunks = n.div_ceil(chunk_len(par.threads, n));
    let mut sums = vec![0.0; chunks];
    for_chunks(
        par,
        n,
        |width| parts(width).into_iter().zip(&mut sums),
        |(part, dst), lo, hi| {
            *dst = f(part, lo, hi);
        },
    );
    sums.iter().sum()
}

/// `a . b`, split over the workers when `par` is active.
fn par_dot(par: Par, a: &[f64], b: &[f64]) -> f64 {
    par_sum(
        par,
        a.len(),
        |_| std::iter::repeat(()),
        |(), lo, hi| dot(&a[lo..hi], &b[lo..hi]),
    )
}

/// Start a barrier-based sweep on this driver's private persistent pool.
#[cfg(feature = "amg-parallel")]
fn run_sweep_workers(
    threads: usize,
    allow_spawn: impl Fn(usize) -> bool,
    worker: impl Fn(usize, &Barrier) + Sync,
) -> bool {
    if !(0..threads).all(allow_spawn) {
        return false;
    }
    let Some(pool) = par_pool(threads) else {
        return false;
    };
    if pool.current_num_threads() != threads {
        return false;
    }
    let barrier = Barrier::new(threads);
    pool.broadcast(|context| worker(context.index(), &barrier));
    true
}

/// Start a barrier-based sweep only after every worker has been created.
#[cfg(not(feature = "amg-parallel"))]
fn run_sweep_workers(
    threads: usize,
    allow_spawn: impl Fn(usize) -> bool,
    worker: impl Fn(usize, &Barrier) + Sync,
) -> bool {
    let barrier = Barrier::new(threads);
    let decision = Mutex::new(None);
    let ready = Condvar::new();
    std::thread::scope(|scope| {
        let mut all_started = true;
        for tid in 0..threads {
            let (decision, ready, worker, barrier) = (&decision, &ready, &worker, &barrier);
            if !allow_spawn(tid)
                || std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let start = ready
                            .wait_while(decision.lock().unwrap(), |value| value.is_none())
                            .unwrap();
                        let run = *start == Some(true);
                        drop(start);
                        if run {
                            worker(tid, barrier);
                        }
                    })
                    .is_err()
            {
                all_started = false;
                break;
            }
        }
        *decision.lock().unwrap() = Some(all_started);
        ready.notify_all();
        all_started
    })
}

/// Full symmetric CSR matrix with diagonal separated from strictly off-diagonal entries.
///
/// Within each row `i`, off-diagonal column indices are strictly increasing, and `diag_split[i]`
/// partitions `row_ptr[i]..row_ptr[i+1]` into strictly lower (`j < i`) and strictly upper (`j > i`)
/// segments.
struct SymCsr {
    n: usize,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
    row_ptr: Vec<u32>,
    diag_split: Vec<u32>,
    col_idx: Vec<u32>,
    off_val: Vec<f64>,
}

impl SymCsr {
    fn nnz(&self) -> usize {
        self.n + self.off_val.len()
    }

    /// Build full symmetric CSR from upper-triangular `CsrMatrix`, omitting exact-zero
    /// off-diagonal entries so isolated dry cells have empty neighbor lists.
    fn from_upper(matrix: &CsrMatrix) -> Result<Self, SolverError> {
        let p = &matrix.pattern;
        let n = p.n;
        let mut deg = vec![0u32; n];
        let mut diag = vec![0.0f64; n];
        let mut inv_diag = vec![0.0f64; n];
        for i in 0..n {
            let start = p.row_ptr[i];
            let end = p.row_ptr[i + 1];
            let d = matrix.values[start];
            if !d.is_finite() || d <= 0.0 {
                return Err(SolverError::ZeroPivot { row: i });
            }
            diag[i] = d;
            inv_diag[i] = 1.0 / d;
            for k in (start + 1)..end {
                let v = matrix.values[k];
                if v != 0.0 {
                    let j = p.col_idx[k];
                    deg[i] += 1;
                    deg[j] += 1;
                }
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut acc: usize = 0;
        row_ptr.push(0u32);
        for &d in &deg {
            acc = acc
                .checked_add(d as usize)
                .ok_or_else(|| SolverError::Pattern("AMG off-diagonal nnz overflow".into()))?;
            let ptr = u32::try_from(acc)
                .map_err(|_| SolverError::Pattern("AMG nnz exceeds u32::MAX".into()))?;
            row_ptr.push(ptr);
        }
        let mut col_idx = vec![0u32; acc];
        let mut off_val = vec![0.0f64; acc];
        let mut cursor = row_ptr[..n].to_vec();
        let mut diag_split = vec![0u32; n];

        // Fill strictly lower entries first by scanning rows i in ascending order: when row i
        // appends i into row j > i, columns appended to row j arrive in strictly ascending order!
        for i in 0..n {
            let start = p.row_ptr[i];
            let end = p.row_ptr[i + 1];
            for k in (start + 1)..end {
                let v = matrix.values[k];
                if v != 0.0 {
                    let j = p.col_idx[k];
                    let pos_j = cursor[j] as usize;
                    col_idx[pos_j] = i as u32;
                    off_val[pos_j] = v;
                    cursor[j] += 1;
                }
            }
            // At this point, all lower entries (col < i) for row i have been written.
            diag_split[i] = cursor[i];
            // Now append upper entries (col > i) for row i (already sorted in upper CSR!).
            for k in (start + 1)..end {
                let v = matrix.values[k];
                if v != 0.0 {
                    let j = p.col_idx[k];
                    let pos_i = cursor[i] as usize;
                    col_idx[pos_i] = j as u32;
                    off_val[pos_i] = v;
                    cursor[i] += 1;
                }
            }
        }
        Ok(Self {
            n,
            diag,
            inv_diag,
            row_ptr,
            diag_split,
            col_idx,
            off_val,
        })
    }

    /// Permute rows and columns so `new_row = perm[old_row]` (`old_row = inv_perm[new_row]`),
    /// preserving strictly increasing off-diagonal column order and exact `diag_split`.
    fn permute(&self, perm: &[u32], inv_perm: &[u32]) -> Self {
        let n = self.n;
        let mut diag = vec![0.0; n];
        let mut inv_diag = vec![0.0; n];
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0u32);
        let mut acc = 0u32;
        for &old_i in inv_perm {
            let oi = old_i as usize;
            acc += self.row_ptr[oi + 1] - self.row_ptr[oi];
            row_ptr.push(acc);
        }
        let mut col_idx = vec![0u32; self.col_idx.len()];
        let mut off_val = vec![0.0; self.off_val.len()];
        let mut diag_split = vec![0u32; n];
        for (new_i, &old_i) in inv_perm.iter().enumerate() {
            let oi = old_i as usize;
            diag[new_i] = self.diag[oi];
            inv_diag[new_i] = self.inv_diag[oi];
            let src_start = self.row_ptr[oi] as usize;
            let src_end = self.row_ptr[oi + 1] as usize;
            let dst_start = row_ptr[new_i] as usize;
            let dst_end = row_ptr[new_i + 1] as usize;
            for (d_k, s_k) in (dst_start..dst_end).zip(src_start..src_end) {
                col_idx[d_k] = perm[self.col_idx[s_k] as usize];
                off_val[d_k] = self.off_val[s_k];
            }
            sort_row_slice(
                &mut col_idx[dst_start..dst_end],
                &mut off_val[dst_start..dst_end],
            );
            let split_rel = col_idx[dst_start..dst_end].partition_point(|&c| (c as usize) < new_i);
            diag_split[new_i] = (dst_start + split_rel) as u32;
        }
        Self {
            n,
            diag,
            inv_diag,
            row_ptr,
            diag_split,
            col_idx,
            off_val,
        }
    }

    /// `y = A * x` (sequential, or row chunks on the worker threads).
    fn spmv(&self, x: &[f64], y: &mut [f64], par: Par) {
        if !par.active(self.n) {
            self.spmv_range(0, self.n, x, y);
            return;
        }
        for_chunks(
            par,
            self.n,
            |width| y[..self.n].chunks_mut(width),
            |rows, lo, hi| {
                self.spmv_range(lo, hi, x, rows);
            },
        );
    }

    #[inline]
    fn spmv_range(&self, row_start: usize, row_end: usize, x: &[f64], y_out: &mut [f64]) {
        debug_assert_eq!(y_out.len(), row_end - row_start);
        self.product(row_start, x, None, y_out);
    }

    /// Forward Gauss-Seidel sweep starting from `x = 0`: solves `(D + L) x = b`.
    #[inline]
    fn forward_gs_zero_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let diag_split = &self.diag_split;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in 0..self.n {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let m = diag_split[i] as usize;
            for k in s..m {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }

    /// Forward Gauss-Seidel sweep from arbitrary initial `x`: `(D + L) x_new = b - U x_old`.
    #[inline]
    fn forward_gs_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in 0..self.n {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for k in s..e {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }

    /// Residual rows `lo..hi` of `r = b - A x`, written to `r_out[0..hi - lo]`.
    #[inline]
    fn residual_range(&self, lo: usize, hi: usize, b: &[f64], x: &[f64], r_out: &mut [f64]) {
        debug_assert_eq!(r_out.len(), hi - lo);
        self.product(lo, x, Some(b), r_out);
    }

    /// Residual `r = b - A x` (sequential, or row chunks on the worker threads).
    fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64], par: Par) {
        if !par.active(self.n) {
            self.residual_range(0, self.n, b, x, r);
            return;
        }
        for_chunks(
            par,
            self.n,
            |width| r[..self.n].chunks_mut(width),
            |rows, lo, hi| {
                self.residual_range(lo, hi, b, x, rows);
            },
        );
    }

    /// Fused parallel SGS pre-smooth from `x = 0` (`forward_zero` + `backward`) followed by
    /// exact residual `r = b - A x` inside a single `std::thread::scope` (1 thread spawn instead of 3).
    fn pre_sgs_and_residual_colored(
        &self,
        b: &[f64],
        x: &mut [f64],
        r: &mut [f64],
        color_offsets: &[usize],
        par: Par,
    ) {
        let num_colors = color_offsets.len().saturating_sub(1);
        if num_colors == 0 || !par.active(self.n) {
            self.forward_gs_zero_seq(b, x);
            self.backward_gs_seq(b, x);
            self.residual(b, x, r, Par::SEQ);
            return;
        }
        let threads = par.threads;
        let n = self.n;
        let x_ptr = SyncMutPtr(x.as_mut_ptr());
        let r_ptr = SyncMutPtr(r.as_mut_ptr());
        let r_chunk = n.div_ceil(threads);
        if !run_sweep_workers(
            threads,
            |_| true,
            |tid, barrier| {
                // 1. Forward colored GS from x = 0 (lower triangle only).
                for c in 0..num_colors {
                    let lo = color_offsets[c];
                    let hi = color_offsets[c + 1];
                    let chunk = (hi - lo).div_ceil(threads);
                    let t_lo = (lo + tid * chunk).min(hi);
                    let t_hi = (t_lo + chunk).min(hi);
                    if c == 0 {
                        for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                            // SAFETY: disjoint `t_lo..t_hi` inside color 0.
                            unsafe {
                                x_ptr.write(i, bi * self.inv_diag[i]);
                            }
                        }
                    } else {
                        for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                            let mut sum = bi;
                            let s_idx = self.row_ptr[i] as usize;
                            let m_idx = self.diag_split[i] as usize;
                            for k in s_idx..m_idx {
                                let j = self.col_idx[k] as usize;
                                // SAFETY: `j < lo` finalized before preceding barrier.
                                let xj = unsafe { x_ptr.read(j) };
                                sum -= self.off_val[k] * xj;
                            }
                            // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                            unsafe {
                                x_ptr.write(i, sum * self.inv_diag[i]);
                            }
                        }
                    }
                    barrier.wait();
                }
                // 2. Backward colored GS (colors C-1 down to 0).
                for c in (0..num_colors).rev() {
                    let lo = color_offsets[c];
                    let hi = color_offsets[c + 1];
                    let chunk = (hi - lo).div_ceil(threads);
                    let t_lo = (lo + tid * chunk).min(hi);
                    let t_hi = (t_lo + chunk).min(hi);
                    for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                        let mut sum = bi;
                        let s_idx = self.row_ptr[i] as usize;
                        let e_idx = self.row_ptr[i + 1] as usize;
                        for k in s_idx..e_idx {
                            let j = self.col_idx[k] as usize;
                            // SAFETY: coloring guarantees `j < lo || j >= hi`.
                            let xj = unsafe { x_ptr.read(j) };
                            sum -= self.off_val[k] * xj;
                        }
                        // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                        unsafe {
                            x_ptr.write(i, sum * self.inv_diag[i]);
                        }
                    }
                    barrier.wait();
                }
                // 3. Exact residual r = b - A x (x is now fully read-only).
                let r_lo = (tid * r_chunk).min(n);
                let r_hi = (r_lo + r_chunk).min(n);
                for (i, &bi) in b.iter().enumerate().take(r_hi).skip(r_lo) {
                    // SAFETY: all threads finished writing `x` before the preceding barrier.
                    let mut sum = self.diag[i] * unsafe { x_ptr.read(i) };
                    let s_idx = self.row_ptr[i] as usize;
                    let e_idx = self.row_ptr[i + 1] as usize;
                    for k in s_idx..e_idx {
                        let j = self.col_idx[k] as usize;
                        sum += self.off_val[k] * unsafe { x_ptr.read(j) };
                    }
                    // SAFETY: disjoint `r_lo..r_hi`.
                    unsafe {
                        r_ptr.write(i, bi - sum);
                    }
                }
            },
        ) {
            self.forward_gs_zero_seq(b, x);
            self.backward_gs_seq(b, x);
            self.residual(b, x, r, Par::SEQ);
        }
    }

    /// Fused parallel SGS post-smooth (`forward` + `backward`) in a single worker sweep.
    fn post_sgs_colored(&self, b: &[f64], x: &mut [f64], color_offsets: &[usize], par: Par) {
        let num_colors = color_offsets.len().saturating_sub(1);
        if num_colors == 0 || !par.active(self.n) {
            self.forward_gs_seq(b, x);
            self.backward_gs_seq(b, x);
            return;
        }
        let threads = par.threads;
        let x_ptr = SyncMutPtr(x.as_mut_ptr());
        if !run_sweep_workers(
            threads,
            |_| true,
            |tid, barrier| {
                for c in 0..num_colors {
                    let lo = color_offsets[c];
                    let hi = color_offsets[c + 1];
                    let chunk = (hi - lo).div_ceil(threads);
                    let t_lo = (lo + tid * chunk).min(hi);
                    let t_hi = (t_lo + chunk).min(hi);
                    for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                        let mut sum = bi;
                        let s_idx = self.row_ptr[i] as usize;
                        let e_idx = self.row_ptr[i + 1] as usize;
                        for k in s_idx..e_idx {
                            let j = self.col_idx[k] as usize;
                            // SAFETY: coloring guarantees `j < lo || j >= hi`.
                            let xj = unsafe { x_ptr.read(j) };
                            sum -= self.off_val[k] * xj;
                        }
                        // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                        unsafe {
                            x_ptr.write(i, sum * self.inv_diag[i]);
                        }
                    }
                    barrier.wait();
                }
                for c in (0..num_colors).rev() {
                    let lo = color_offsets[c];
                    let hi = color_offsets[c + 1];
                    let chunk = (hi - lo).div_ceil(threads);
                    let t_lo = (lo + tid * chunk).min(hi);
                    let t_hi = (t_lo + chunk).min(hi);
                    for (i, &bi) in b.iter().enumerate().take(t_hi).skip(t_lo) {
                        let mut sum = bi;
                        let s_idx = self.row_ptr[i] as usize;
                        let e_idx = self.row_ptr[i + 1] as usize;
                        for k in s_idx..e_idx {
                            let j = self.col_idx[k] as usize;
                            // SAFETY: coloring guarantees `j < lo || j >= hi`.
                            let xj = unsafe { x_ptr.read(j) };
                            sum -= self.off_val[k] * xj;
                        }
                        // SAFETY: disjoint `t_lo..t_hi` inside color `c`.
                        unsafe {
                            x_ptr.write(i, sum * self.inv_diag[i]);
                        }
                    }
                    barrier.wait();
                }
            },
        ) {
            self.forward_gs_seq(b, x);
            self.backward_gs_seq(b, x);
        }
    }

    /// Backward Gauss-Seidel sweep: `(D + U) x_new = b - L x_old`.
    #[inline]
    fn backward_gs_seq(&self, b: &[f64], x: &mut [f64]) {
        let inv_diag = &self.inv_diag;
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let off_val = &self.off_val;
        for i in (0..self.n).rev() {
            let mut sum = b[i];
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for k in s..e {
                sum -= off_val[k] * x[col_idx[k] as usize];
            }
            x[i] = sum * inv_diag[i];
        }
    }
}

/// Wrapper for sharing a raw `*mut f64` across threads within `std::thread::scope` where color
/// blocks and `Barrier` synchronization enforce disjoint read/write regions.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);
impl SyncMutPtr {
    /// # Safety
    /// The initialized element must be in bounds and no worker may
    /// write it until the current color's read phase completes.
    #[inline]
    unsafe fn read(self, index: usize) -> f64 {
        // SAFETY: caller upholds index bounds and non-overlapping concurrent writes.
        unsafe { *self.0.add(index) }
    }

    /// # Safety
    /// The worker owns this in-bounds element exclusively until the barrier.
    #[inline]
    unsafe fn write(self, index: usize, value: f64) {
        // SAFETY: caller upholds index bounds and exclusive write ownership of `index`.
        unsafe { *self.0.add(index) = value };
    }
}
// SAFETY: Used exclusively inside colored Gauss-Seidel sweeps where every active thread writes to
// disjoint indices inside the current independent-set color block and reads only outside it,
// separated by `std::sync::Barrier`.
unsafe impl Send for SyncMutPtr {}
// SAFETY: the same color partition and barriers govern shared references.
unsafe impl Sync for SyncMutPtr {}

/// Insertion sort for small CSR row slices (typical degree 4–12).
#[inline]
fn sort_row_slice(cols: &mut [u32], vals: &mut [f64]) {
    let len = cols.len();
    for i in 1..len {
        let c = cols[i];
        let v = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > c {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = c;
        vals[j] = v;
    }
}

/// Greedy distance-1 graph coloring for a symmetric CSR matrix.
///
/// Returns `(perm, inv_perm, color_offsets)` where `perm[old] = new`, `inv_perm[new] = old`,
/// and color `c` occupies contiguous rows `color_offsets[c]..color_offsets[c + 1]`.
fn greedy_color(a: &SymCsr) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
    let n = a.n;
    let mut color = vec![u32::MAX; n];
    let mut used = Vec::<u32>::new();
    let mut num_colors = 0usize;
    for i in 0..n {
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        let stamp = (i as u32) + 1;
        for k in s..e {
            let c = color[a.col_idx[k] as usize];
            if c != u32::MAX {
                let ci = c as usize;
                if ci >= used.len() {
                    used.resize(ci + 1, 0);
                }
                used[ci] = stamp;
            }
        }
        let mut chosen = 0usize;
        while chosen < used.len() && used[chosen] == stamp {
            chosen += 1;
        }
        if chosen >= used.len() {
            used.push(0);
        }
        color[i] = chosen as u32;
        if chosen + 1 > num_colors {
            num_colors = chosen + 1;
        }
    }
    let mut counts = vec![0usize; num_colors];
    for &c in &color {
        counts[c as usize] += 1;
    }
    let mut color_offsets = Vec::with_capacity(num_colors + 1);
    color_offsets.push(0);
    for &cnt in &counts {
        color_offsets.push(color_offsets.last().unwrap() + cnt);
    }
    let mut cursor = color_offsets[..num_colors].to_vec();
    let mut perm = vec![0u32; n];
    let mut inv_perm = vec![0u32; n];
    for (old_i, &c) in color.iter().enumerate() {
        let new_i = cursor[c as usize];
        cursor[c as usize] += 1;
        perm[old_i] = new_i as u32;
        inv_perm[new_i] = old_i as u32;
    }
    #[cfg(debug_assertions)]
    {
        for i in 0..n {
            let s = a.row_ptr[i] as usize;
            let e = a.row_ptr[i + 1] as usize;
            for k in s..e {
                debug_assert_ne!(
                    color[i], color[a.col_idx[k] as usize],
                    "adjacent nodes share a color"
                );
            }
        }
    }
    (perm, inv_perm, color_offsets)
}

/// Single pass of Notay (2010) pairwise aggregation with two-sided strong negative coupling.
///
/// - Truly isolated rows (zero off-diagonals, e.g. dry cells) receive `UNAGGREGATED` and are
///   solved exactly by the fine-level smoother without occupying coarse unknowns.
/// - Two-sided strong coupling `-a_ij >= beta * max(max_neg[i], max_neg[j])` keeps high-contrast
///   channel, sliver, floodplain, and fringe zones cleanly separated (preventing a weak floodplain
///   or fringe cell from stealing a strong channel/sliver cell across $10^5\times$ jumps).
#[allow(clippy::needless_range_loop)]
fn pairwise_aggregate(a: &SymCsr, beta: f64) -> (Vec<u32>, usize) {
    let n = a.n;
    let mut agg = vec![u32::MAX; n];
    let mut max_neg = vec![0.0f64; n];
    let mut active = vec![false; n];

    for i in 0..n {
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        if s == e {
            continue;
        }
        active[i] = true;
        let mut mx = 0.0f64;
        for k in s..e {
            let neg = -a.off_val[k];
            if neg > mx {
                mx = neg;
            }
        }
        max_neg[i] = mx;
    }

    let mut dep_count = vec![0u32; n];
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;
        for k in s..e {
            let neg = -a.off_val[k];
            if neg > 0.0 {
                let j = a.col_idx[k] as usize;
                if active[j] && neg >= beta * max_neg[i].max(max_neg[j]) {
                    dep_count[j] = dep_count[j].saturating_add(1);
                }
            }
        }
    }

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); MAX_BUCKET + 1];
    for i in 0..n {
        if active[i] {
            let b = (dep_count[i] as usize).min(MAX_BUCKET);
            buckets[b].push(i as u32);
        }
    }

    let mut next_agg = 0u32;
    let mut min_b = 0usize;
    loop {
        while min_b <= MAX_BUCKET && buckets[min_b].is_empty() {
            min_b += 1;
        }
        if min_b > MAX_BUCKET {
            break;
        }
        let i = buckets[min_b].pop().unwrap() as usize;
        if agg[i] != u32::MAX {
            continue;
        }
        let s = a.row_ptr[i] as usize;
        let e = a.row_ptr[i + 1] as usize;

        let mut best: Option<(usize, f64)> = None;
        for k in s..e {
            let neg = -a.off_val[k];
            if neg <= 0.0 {
                continue;
            }
            let j = a.col_idx[k] as usize;
            if !active[j] || agg[j] != u32::MAX {
                continue;
            }
            if neg >= beta * max_neg[i].max(max_neg[j]) && best.is_none_or(|(_, bw)| neg > bw) {
                best = Some((j, neg));
            }
        }

        let partner = best.map(|(j, _)| j);
        let id = next_agg;
        next_agg += 1;
        agg[i] = id;
        if let Some(j) = partner {
            agg[j] = id;
        }

        let update_nbrs = |u: usize,
                           dep_count: &mut [u32],
                           buckets: &mut [Vec<u32>],
                           min_b: &mut usize,
                           agg: &[u32]| {
            let su = a.row_ptr[u] as usize;
            let eu = a.row_ptr[u + 1] as usize;
            for k in su..eu {
                let neg = -a.off_val[k];
                if neg > 0.0 {
                    let v = a.col_idx[k] as usize;
                    if active[v]
                        && agg[v] == u32::MAX
                        && dep_count[v] > 0
                        && neg >= beta * max_neg[u].max(max_neg[v])
                    {
                        dep_count[v] -= 1;
                        let b = (dep_count[v] as usize).min(MAX_BUCKET);
                        buckets[b].push(v as u32);
                        if b < *min_b {
                            *min_b = b;
                        }
                    }
                }
            }
        };
        update_nbrs(i, &mut dep_count, &mut buckets, &mut min_b, &agg);
        if let Some(j) = partner {
            update_nbrs(j, &mut dep_count, &mut buckets, &mut min_b, &agg);
        }
    }

    (agg, next_agg as usize)
}

/// Exact boolean Galerkin coarse matrix $A_c = P^T A P$ in $O(\text{nnz}(A))$ using Gustavson
/// marker accumulation (zero hash maps).
fn galerkin_coarsen(a: &SymCsr, agg: &[u32], n_c: usize) -> Result<SymCsr, SolverError> {
    let n_f = a.n;
    // Build CSR of aggregates -> fine nodes.
    let mut agg_count = vec![0u32; n_c];
    for &id in agg {
        if id != UNAGGREGATED {
            agg_count[id as usize] += 1;
        }
    }
    let mut agg_ptr = Vec::with_capacity(n_c + 1);
    let mut total_mapped = 0u32;
    agg_ptr.push(0u32);
    for &cnt in &agg_count {
        total_mapped += cnt;
        agg_ptr.push(total_mapped);
    }
    let mut agg_nodes = vec![0u32; total_mapped as usize];
    let mut cursor = agg_ptr[..n_c].to_vec();
    for (i, &id) in agg.iter().enumerate().take(n_f) {
        if id != UNAGGREGATED {
            let pos = cursor[id as usize] as usize;
            agg_nodes[pos] = i as u32;
            cursor[id as usize] += 1;
        }
    }

    // Accumulate the upper triangle once. Mirroring those entries after accumulation
    // makes the value and exact-zero decision identical in both directions.
    let mut row_ptr = Vec::with_capacity(n_c + 1);
    let mut col_idx = Vec::with_capacity(a.col_idx.len() / 2 + n_c);
    let mut values = Vec::with_capacity(a.off_val.len() / 2 + n_c);
    let mut marker = vec![u32::MAX; n_c];
    let mut slot = vec![0usize; n_c];
    row_ptr.push(0);

    for big_i in 0..n_c {
        let diagonal_slot = col_idx.len();
        col_idx.push(big_i as u32);
        values.push(0.0);
        let row_start = col_idx.len();
        let mut diag_sum = 0.0f64;
        let a_start = agg_ptr[big_i] as usize;
        let a_end = agg_ptr[big_i + 1] as usize;
        for &node_u32 in &agg_nodes[a_start..a_end] {
            let i = node_u32 as usize;
            diag_sum += a.diag[i];
            let start = a.row_ptr[i] as usize;
            let end = a.row_ptr[i + 1] as usize;
            for k in start..end {
                let big_j = agg[a.col_idx[k] as usize];
                if big_j == UNAGGREGATED {
                    continue;
                }
                let bj = big_j as usize;
                if bj == big_i {
                    // Both directions of an internal fine edge enter the Galerkin diagonal.
                    diag_sum += a.off_val[k];
                } else if bj > big_i {
                    if marker[bj] == big_i as u32 {
                        values[slot[bj]] += a.off_val[k];
                    } else {
                        marker[bj] = big_i as u32;
                        slot[bj] = col_idx.len();
                        col_idx.push(big_j);
                        values.push(a.off_val[k]);
                    }
                }
            }
        }
        if !diag_sum.is_finite() || diag_sum <= 0.0 {
            return Err(SolverError::Backend(format!(
                "non-positive coarse Galerkin diagonal {diag_sum} at aggregate {big_i}"
            )));
        }
        values[diagonal_slot] = diag_sum;
        sort_row_slice(&mut col_idx[row_start..], &mut values[row_start..]);
        row_ptr.push(col_idx.len());
    }

    SymCsr::from_upper(&CsrMatrix {
        pattern: CsrPattern {
            n: n_c,
            row_ptr,
            col_idx: col_idx.into_iter().map(|i| i as usize).collect(),
        },
        values,
    })
}

/// Give every pass-1 aggregate the second pass left out its own coarse row; returns the new count.
///
/// A pair of cells joined only to each other becomes a row without neighbours after the first
/// pass. Left out of the coarse grid, its common mode has only the fine smoother, which damps it by
/// storage over conductance a sweep: 3e-7 for two cells of 400 ft^2 joined at 1.5e9 ft^2.
fn keep_isolated_aggregates(agg2: &mut [u32], mut count: usize) -> usize {
    for id in agg2.iter_mut().filter(|id| **id == UNAGGREGATED) {
        *id = count as u32;
        count += 1;
    }
    count
}

/// Put the rows [`pairwise_aggregate`] left alone into the aggregate of their strongest neighbour;
/// returns the new count.
///
/// The pairwise pass joins two rows only where the link is strong for both. A row tied to one
/// neighbour that has far stronger links of its own (a shallow cell beside a deep channel) then
/// stays alone on every level, and so do all its like: the levels stop shrinking above the size
/// the dense factor takes, and the coarsest grid is only smoothed. For such a row the link is
/// strong seen from its own side, which is the side its error follows, however many such rows one
/// neighbour has.
fn absorb_single_rows(a: &SymCsr, agg: &mut [u32], count: usize) -> usize {
    let mut size = vec![0u32; count];
    for &id in agg.iter().filter(|&&id| id != UNAGGREGATED) {
        size[id as usize] += 1;
    }
    for i in 0..a.n {
        let own = agg[i];
        // An aggregate that has taken a row is no single any more.
        if own == UNAGGREGATED || size[own as usize] != 1 {
            continue;
        }
        let row = a.row_ptr[i] as usize..a.row_ptr[i + 1] as usize;
        let strongest = row
            .filter(|&k| a.off_val[k] < 0.0)
            .filter(|&k| agg[a.col_idx[k] as usize] != UNAGGREGATED)
            .min_by(|&p, &q| a.off_val[p].total_cmp(&a.off_val[q]));
        let Some(target) = strongest.map(|k| agg[a.col_idx[k] as usize]) else {
            continue;
        };
        agg[i] = target;
        size[target as usize] += 1;
        size[own as usize] = 0;
    }
    let mut next = 0;
    let renumbered: Vec<u32> = size
        .iter()
        .map(|&rows| {
            let id = next;
            next += u32::from(rows > 0);
            id
        })
        .collect();
    for id in agg.iter_mut().filter(|id| **id != UNAGGREGATED) {
        *id = renumbered[*id as usize];
    }
    next as usize
}

/// Compose two boolean aggregation maps `agg_out[i] = agg2[agg1[i]]`.
fn compose_agg(agg1: &[u32], agg2: &[u32]) -> Vec<u32> {
    agg1.iter()
        .map(|&id| {
            if id == UNAGGREGATED {
                UNAGGREGATED
            } else {
                agg2[id as usize]
            }
        })
        .collect()
}

/// Scalar type of a cycle: `f64` for the exact cycle, `f32` for the mixed-precision cycle.
trait Real:
    Copy
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + AddAssign
    + SubAssign
    + 'static
{
    const ZERO: Self;
    fn from_f64(value: f64) -> Self;
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

/// Borrowed matrix values of one level in scalar type `T`, over the level's index arrays.
struct CsrView<'a, T> {
    n: usize,
    row_ptr: &'a [u32],
    col_idx: &'a [u32],
    off_val: &'a [T],
    diag: &'a [T],
    /// `1 / (a_ii + sum_j |a_ij|)`: the $\ell_1$-Jacobi inverse scaling.
    l1_inv: &'a [T],
}

impl<'a, T: Real> CsrView<'a, T> {
    fn new(a: &'a SymCsr, off_val: &'a [T], diag: &'a [T], l1_inv: &'a [T]) -> Self {
        Self {
            n: a.n,
            row_ptr: &a.row_ptr,
            col_idx: &a.col_idx,
            off_val,
            diag,
            l1_inv,
        }
    }

    /// Row `i` of `A x`.
    #[inline]
    fn row_times(&self, i: usize, x: &[T]) -> T {
        let mut sum = self.diag[i] * x[i];
        let s = self.row_ptr[i] as usize;
        let e = self.row_ptr[i + 1] as usize;
        for k in s..e {
            sum += self.off_val[k] * x[self.col_idx[k] as usize];
        }
        sum
    }

    /// `y = A x`, row chunks on the worker threads when `par` is active.
    fn spmv(&self, par: Par, x: &[T], y: &mut [T]) {
        for_chunks(
            par,
            self.n,
            |width| y[..self.n].chunks_mut(width),
            |rows, lo, hi| {
                for (local, i) in (lo..hi).enumerate() {
                    rows[local] = self.row_times(i, x);
                }
            },
        );
    }
}

/// Chebyshev recurrence constants for the $\ell_1$-Jacobi-preconditioned operator, whose
/// eigenvalues lie in $(0, 1]$ by Gershgorin: the polynomial damps $[1/\text{ratio}, 1]$.
#[derive(Debug, Clone)]
struct ChebCoefs {
    degree: usize,
    inv_theta: f64,
    /// `(c1, c2)` of `d_{k+1} = c1 d_k + c2 D^{-1} r_{k+1}` for `k = 0..degree - 1`.
    steps: Vec<(f64, f64)>,
}

impl ChebCoefs {
    fn new(degree: usize, ratio: f64) -> Self {
        let degree = degree.clamp(1, MAX_CHEB_DEGREE);
        let ratio = if ratio.is_finite() && ratio > 1.0 {
            ratio
        } else {
            4.0
        };
        let hi = 1.0;
        let lo = hi / ratio;
        let theta = 0.5 * (hi + lo);
        let delta = 0.5 * (hi - lo);
        let sigma1 = theta / delta;
        let mut rho = 1.0 / sigma1;
        let mut steps = Vec::with_capacity(degree - 1);
        for _ in 1..degree {
            let next = 1.0 / (2.0 * sigma1 - rho);
            steps.push((next * rho, 2.0 * next / delta));
            rho = next;
        }
        Self {
            degree,
            inv_theta: 1.0 / theta,
            steps,
        }
    }
}

/// `x = 0`, `r = b`, `d = D^{-1} b / theta`.
fn cheb_init_zero<T: Real>(
    view: &CsrView<'_, T>,
    par: Par,
    inv_theta: T,
    b: &[T],
    x: &mut [T],
    r: &mut [T],
    d: &mut [T],
) {
    for_chunks(
        par,
        view.n,
        |width| {
            x[..view.n]
                .chunks_mut(width)
                .zip(r[..view.n].chunks_mut(width))
                .zip(d[..view.n].chunks_mut(width))
        },
        |((x, r), d), lo, hi| {
            for (local, i) in (lo..hi).enumerate() {
                x[local] = T::ZERO;
                r[local] = b[i];
                d[local] = view.l1_inv[i] * b[i] * inv_theta;
            }
        },
    );
}

/// `r = b - A x`, `d = D^{-1} r / theta`.
fn cheb_init_resid<T: Real>(
    view: &CsrView<'_, T>,
    par: Par,
    inv_theta: T,
    b: &[T],
    x: &[T],
    r: &mut [T],
    d: &mut [T],
) {
    for_chunks(
        par,
        view.n,
        |width| {
            r[..view.n]
                .chunks_mut(width)
                .zip(d[..view.n].chunks_mut(width))
        },
        |(r, d), lo, hi| {
            for (local, i) in (lo..hi).enumerate() {
                let ri = b[i] - view.row_times(i, x);
                r[local] = ri;
                d[local] = view.l1_inv[i] * ri * inv_theta;
            }
        },
    );
}

/// One Chebyshev step: `r -= A d_old`, `x += d_old`, and, unless this is the last step,
/// `d_new = c1 d_old + c2 D^{-1} r`. A row reads `d_old` of its neighbors and writes only its own
/// row of `x`, `r` and `d_new`, so the rows are independent.
fn cheb_iter<T: Real>(
    view: &CsrView<'_, T>,
    par: Par,
    d_old: &[T],
    d_new: Option<&mut [T]>,
    coef: (T, T),
    x: &mut [T],
    r: &mut [T],
) {
    for_chunks(
        par,
        view.n,
        |width| {
            let mut next = d_new.map(|d| d[..view.n].chunks_mut(width));
            x[..view.n]
                .chunks_mut(width)
                .zip(r[..view.n].chunks_mut(width))
                .map(move |(x, r)| {
                    (
                        x,
                        r,
                        next.as_mut()
                            .map(|it| it.next().expect("matching direction chunk")),
                    )
                })
        },
        |(x, r, d_new), lo, hi| {
            if let Some(d_new) = d_new {
                for (local, i) in (lo..hi).enumerate() {
                    let ri = r[local] - view.row_times(i, d_old);
                    r[local] = ri;
                    x[local] += d_old[i];
                    d_new[local] = coef.0 * d_old[i] + coef.1 * view.l1_inv[i] * ri;
                }
            } else {
                for (local, i) in (lo..hi).enumerate() {
                    r[local] -= view.row_times(i, d_old);
                    x[local] += d_old[i];
                }
            }
        },
    );
}

/// Chebyshev smoothing of `A x = b`: from `x = 0` when `zero_init`, else from the current `x`.
/// Leaves the smoothed `x` and its exact residual `r = b - A x` (the recurrence maintains it).
#[allow(clippy::too_many_arguments)]
fn cheb_smooth<T: Real>(
    view: &CsrView<'_, T>,
    par: Par,
    cheb: &ChebCoefs,
    zero_init: bool,
    b: &[T],
    x: &mut [T],
    r: &mut [T],
    d0: &mut [T],
    d1: &mut [T],
) {
    let inv_theta = T::from_f64(cheb.inv_theta);
    if zero_init {
        cheb_init_zero(view, par, inv_theta, b, x, r, d0);
    } else {
        cheb_init_resid(view, par, inv_theta, b, x, r, d0);
    }
    let (mut cur, mut next) = (d0, d1);
    for k in 0..cheb.degree {
        if k + 1 == cheb.degree {
            cheb_iter(view, par, cur, None, (T::ZERO, T::ZERO), x, r);
        } else {
            let (c1, c2) = cheb.steps[k];
            let coef = (T::from_f64(c1), T::from_f64(c2));
            cheb_iter(view, par, cur, Some(&mut *next), coef, x, r);
            std::mem::swap(&mut cur, &mut next);
        }
    }
}

/// FP32 copy of the cycle's per-level values and scratch (the index arrays are shared with the
/// FP64 level).
struct Mp32Level {
    off_val: Vec<f32>,
    diag: Vec<f32>,
    l1_inv: Vec<f32>,
    b: Vec<f32>,
    x: Vec<f32>,
    r: Vec<f32>,
    c1: Vec<f32>,
    v1: Vec<f32>,
    t_tilde: Vec<f32>,
    c2: Vec<f32>,
    v2: Vec<f32>,
    d0: Vec<f32>,
    d1: Vec<f32>,
}

impl Mp32Level {
    fn from_level(level: &AmgLevel) -> Self {
        let n = level.a.n;
        Self {
            off_val: level.a.off_val.iter().map(|&v| v as f32).collect(),
            diag: level.a.diag.iter().map(|&v| v as f32).collect(),
            l1_inv: level.l1_inv.iter().map(|&v| v as f32).collect(),
            b: vec![0.0; n],
            x: vec![0.0; n],
            r: vec![0.0; n],
            c1: vec![0.0; n],
            v1: vec![0.0; n],
            t_tilde: vec![0.0; n],
            c2: vec![0.0; n],
            v2: vec![0.0; n],
            d0: vec![0.0; n],
            d1: vec![0.0; n],
        }
    }

    /// Re-read the diagonal and the $\ell_1$ scaling after a diagonal-only refresh.
    fn refresh_diag(&mut self, level: &AmgLevel) {
        for (dst, &src) in self.diag.iter_mut().zip(&level.a.diag) {
            *dst = src as f32;
        }
        for (dst, &src) in self.l1_inv.iter_mut().zip(&level.l1_inv) {
            *dst = src as f32;
        }
    }

    fn cheb_smooth(&mut self, a: &SymCsr, cheb: &ChebCoefs, par: Par, zero_init: bool) {
        let view = CsrView::new(a, &self.off_val, &self.diag, &self.l1_inv);
        cheb_smooth(
            &view,
            par,
            cheb,
            zero_init,
            &self.b,
            &mut self.x,
            &mut self.r,
            &mut self.d0,
            &mut self.d1,
        );
    }
}

/// The FP32 cycle's levels and the FP64 staging for the coarsest dense solve.
struct Mp32 {
    levels: Vec<Mp32Level>,
    coarse_b: Vec<f64>,
    coarse_x: Vec<f64>,
}

impl Mp32 {
    fn new(levels: &[AmgLevel]) -> Self {
        let coarsest_n = levels.last().map_or(0, |level| level.a.n);
        Self {
            levels: levels.iter().map(Mp32Level::from_level).collect(),
            coarse_b: vec![0.0; coarsest_n],
            coarse_x: vec![0.0; coarsest_n],
        }
    }

    fn refresh_diag(&mut self, levels: &[AmgLevel]) {
        for (mp, level) in self.levels.iter_mut().zip(levels) {
            mp.refresh_diag(level);
        }
    }
}

/// `a . b` of FP32 vectors, accumulated in FP64.
#[inline]
fn dot32(a: &[f32], b: &[f32]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (blocks_a, rest_a) = a.as_chunks::<4>();
    let (blocks_b, rest_b) = b.as_chunks::<4>();
    for (x, y) in blocks_a.iter().zip(blocks_b) {
        s0 += f64::from(x[0]) * f64::from(y[0]);
        s1 += f64::from(x[1]) * f64::from(y[1]);
        s2 += f64::from(x[2]) * f64::from(y[2]);
        s3 += f64::from(x[3]) * f64::from(y[3]);
    }
    let mut tail = (s0 + s2) + (s1 + s3);
    for (&x, &y) in rest_a.iter().zip(rest_b) {
        tail += f64::from(x) * f64::from(y);
    }
    tail
}

/// The Notay-Vassilevski K-cycle of [`Hierarchy::kcycle`] in FP32 (Chebyshev smoothing, dense FP64
/// coarsest solve). The scalars of the K-cycle recurrences stay FP64.
fn kcycle32(
    levels: &[AmgLevel],
    mp: &mut Mp32,
    chol: &DenseCholesky,
    par: Par,
    cheb: &ChebCoefs,
    lvl: usize,
) -> Result<(), SolverError> {
    let last = levels.len() - 1;
    if lvl == last {
        let level = &mut mp.levels[lvl];
        for (dst, &src) in mp.coarse_b.iter_mut().zip(&level.b) {
            *dst = f64::from(src);
        }
        chol.solve(&mp.coarse_b, &mut mp.coarse_x);
        for (dst, &src) in level.x.iter_mut().zip(&mp.coarse_x) {
            *dst = src as f32;
        }
        return Ok(());
    }

    let use_kcycle = levels[lvl].use_kcycle;
    {
        let (left, right) = mp.levels.split_at_mut(lvl + 1);
        let fine = &mut left[lvl];
        let coarse = &mut right[0];
        fine.cheb_smooth(&levels[lvl].a, cheb, par, true);
        coarse.b.fill(0.0);
        for (&id, &ri) in levels[lvl].agg.iter().zip(&fine.r) {
            if id != UNAGGREGATED {
                coarse.b[id as usize] += ri;
            }
        }
    }

    if lvl + 1 == last || !use_kcycle {
        kcycle32(levels, mp, chol, par, cheb, lvl + 1)?;
    } else {
        kcycle32(levels, mp, chol, par, cheb, lvl + 1)?;
        let early_exit = {
            let c = &mut mp.levels[lvl + 1];
            let ca = &levels[lvl + 1].a;
            c.c1.copy_from_slice(&c.x);
            CsrView::new(ca, &c.off_val, &c.diag, &c.l1_inv).spmv(par, &c.c1, &mut c.v1);
            let rho1 = dot32(&c.c1, &c.v1);
            let alpha1 = dot32(&c.c1, &c.b);
            if let Some(scale) = kcycle_first_scale(lvl + 1, rho1, alpha1)? {
                let mut norm_b_sq = 0.0;
                let mut norm_t_sq = 0.0;
                for i in 0..ca.n {
                    let bi = f64::from(c.b[i]);
                    let ti = bi - scale * f64::from(c.v1[i]);
                    c.t_tilde[i] = ti as f32;
                    let inv_d = ca.inv_diag[i];
                    norm_b_sq += (bi * bi) * inv_d;
                    norm_t_sq += (ti * ti) * inv_d;
                }
                kcycle_require_finite(lvl + 1, "weighted norm", &[norm_b_sq, norm_t_sq])?;
                if norm_t_sq <= (KCYCLE_T * KCYCLE_T) * norm_b_sq {
                    let scale = scale as f32;
                    for (xi, &c1i) in c.x.iter_mut().zip(&c.c1) {
                        *xi = scale * c1i;
                    }
                    true
                } else {
                    std::mem::swap(&mut c.b, &mut c.t_tilde);
                    false
                }
            } else {
                true
            }
        };

        if !early_exit {
            let second = kcycle32(levels, mp, chol, par, cheb, lvl + 1);
            let c = &mut mp.levels[lvl + 1];
            std::mem::swap(&mut c.b, &mut c.t_tilde);
            second?;
            let ca = &levels[lvl + 1].a;
            c.c2.copy_from_slice(&c.x);
            CsrView::new(ca, &c.off_val, &c.diag, &c.l1_inv).spmv(par, &c.c2, &mut c.v2);

            let rho1 = dot32(&c.c1, &c.v1);
            let alpha1 = dot32(&c.c1, &c.b);
            let gamma = dot32(&c.c2, &c.v1);
            let beta = dot32(&c.c2, &c.v2);
            let alpha2 = dot32(&c.c2, &c.t_tilde);
            match kcycle_correction(lvl + 1, rho1, alpha1, gamma, beta, alpha2)? {
                KCycleCorrection::Pair { first, second } => {
                    let (first, second) = (first as f32, second as f32);
                    for i in 0..ca.n {
                        c.x[i] = first * c.c1[i] + second * c.c2[i];
                    }
                }
                KCycleCorrection::FiniteFallback(scale) => {
                    let scale = scale as f32;
                    for (xi, &c1i) in c.x.iter_mut().zip(&c.c1) {
                        *xi = scale * c1i;
                    }
                }
            }
        }
    }

    {
        let (left, right) = mp.levels.split_at_mut(lvl + 1);
        let fine = &mut left[lvl];
        let coarse = &right[0];
        for (xi, &id) in fine.x.iter_mut().zip(&levels[lvl].agg) {
            if id != UNAGGREGATED {
                *xi += coarse.x[id as usize];
            }
        }
        fine.cheb_smooth(&levels[lvl].a, cheb, par, false);
    }
    Ok(())
}

/// Dense lower-triangular Cholesky ($A = L L^T$) for the coarsest level ($n \le 256$).
struct DenseCholesky {
    n: usize,
    /// Full row-major dense copy of $A_L$ (kept so diagonal-only refresh updates in $O(n_L)$).
    a: Vec<f64>,
    /// Lower-triangular Cholesky factor $L$ (row-major `n * n`).
    l: Vec<f64>,
    /// First stored column of each row of the lower triangle. $L$ is zero left of it, so the
    /// factorization and the forward sweep start there: the same bits, without the products with
    /// zero that dominate a level whose coarsening stalled (up to 2,048 rows).
    first: Vec<usize>,
}

impl DenseCholesky {
    fn from_sym_csr(mat: &SymCsr) -> Result<Self, SolverError> {
        let n = mat.n;
        let mut a = vec![0.0f64; n * n];
        let mut first: Vec<usize> = (0..n).collect();
        for i in 0..n {
            a[i * n + i] = mat.diag[i];
            let s = mat.row_ptr[i] as usize;
            let e = mat.row_ptr[i + 1] as usize;
            for k in s..e {
                let j = mat.col_idx[k] as usize;
                a[i * n + j] = mat.off_val[k];
                first[i] = first[i].min(j);
            }
        }
        let mut chol = Self {
            n,
            a,
            l: vec![0.0; n * n],
            first,
        };
        chol.factorize()?;
        Ok(chol)
    }

    fn set_diagonal_and_factorize(&mut self, diagonal: &[f64]) -> Result<(), SolverError> {
        let n = self.n;
        for (i, &value) in diagonal.iter().enumerate() {
            self.a[i * n + i] = value;
        }
        self.factorize()
    }

    fn factorize(&mut self) -> Result<(), SolverError> {
        let n = self.n;
        self.l.fill(0.0);
        for j in 0..n {
            let mut s = self.a[j * n + j];
            let row_j = j * n;
            for &ljk in &self.l[row_j + self.first[j]..row_j + j] {
                s -= ljk * ljk;
            }
            if !s.is_finite() || s <= 0.0 {
                event("amg.dense_pivot_rejected");
                return Err(SolverError::ZeroPivot { row: j });
            }
            let ljj = s.sqrt();
            self.l[row_j + j] = ljj;
            let inv_ljj = 1.0 / ljj;
            for i in (j + 1)..n {
                if self.first[i] > j {
                    continue;
                }
                let row_i = i * n;
                let mut sum = self.a[row_i + j];
                let from = self.first[i].max(self.first[j]);
                let (above, below) = self.l.split_at(row_i);
                for (lik, ljk) in below[from..j].iter().zip(&above[row_j + from..row_j + j]) {
                    sum -= lik * ljk;
                }
                self.l[row_i + j] = sum * inv_ljj;
            }
        }
        Ok(())
    }

    fn solve(&self, rhs: &[f64], x: &mut [f64]) {
        let n = self.n;
        // Forward substitution: L y = rhs
        for i in 0..n {
            let row_i = i * n;
            let mut sum = rhs[i];
            for (k, &xk) in x.iter().enumerate().take(i).skip(self.first[i]) {
                sum -= self.l[row_i + k] * xk;
            }
            x[i] = sum / self.l[row_i + i];
        }
        // Backward substitution: L^T x = y
        for i in (0..n).rev() {
            let mut sum = x[i];
            for (k, &xk) in x.iter().enumerate().take(n).skip(i + 1) {
                sum -= self.l[k * n + i] * xk;
            }
            x[i] = sum / self.l[i * n + i];
        }
    }
}

/// One level of the AMG hierarchy, along with pre-allocated cycle scratch vectors.
struct AmgLevel {
    a: SymCsr,
    /// Mapping from fine row `i` on this level to coarse row `I` on `level + 1` (`UNAGGREGATED`
    /// for isolated rows). Empty on the coarsest level.
    agg: Vec<u32>,
    /// Optional color block offsets (Gauss-Seidel smoother, `threads > 1` and `a.n >= par_min_n`).
    color_offsets: Option<Vec<usize>>,
    /// Whether to apply a 2-step K-cycle when recursing into `level + 1` (false => V-cycle).
    use_kcycle: bool,
    // Pre-allocated cycle scratch vectors (length `a.n`).
    b: Vec<f64>,
    x: Vec<f64>,
    r: Vec<f64>,
    // K-cycle Krylov scratch vectors on this level (used by parent level `l - 1`).
    c1: Vec<f64>,
    v1: Vec<f64>,
    t_tilde: Vec<f64>,
    c2: Vec<f64>,
    v2: Vec<f64>,
    // Scratch for O(N) diagonal refresh and its cancellation check.
    diag_delta: Vec<f64>,
    diag_delta_magnitude: Vec<f64>,
    // Absolute diagonal changes since the last hierarchy build.
    diag_refresh_magnitude: Vec<f64>,
    // Chebyshev smoother data (empty unless the smoother is Chebyshev): the sum of the absolute
    // off-diagonals per row, the $\ell_1$-Jacobi inverse scaling `1 / (a_ii + off_abs)`, and the
    // two direction vectors of the polynomial recurrence.
    off_abs: Vec<f64>,
    l1_inv: Vec<f64>,
    cheb_d0: Vec<f64>,
    cheb_d1: Vec<f64>,
}

impl AmgLevel {
    fn new(
        a: SymCsr,
        agg: Vec<u32>,
        color_offsets: Option<Vec<usize>>,
        use_kcycle: bool,
        chebyshev: bool,
    ) -> Self {
        let n = a.n;
        let (off_abs, l1_inv, cheb_d0, cheb_d1) = if chebyshev {
            let off_abs: Vec<f64> = (0..n)
                .map(|i| {
                    a.off_val[a.row_ptr[i] as usize..a.row_ptr[i + 1] as usize]
                        .iter()
                        .map(|v| v.abs())
                        .sum()
                })
                .collect();
            let l1_inv = (0..n).map(|i| 1.0 / (a.diag[i] + off_abs[i])).collect();
            (off_abs, l1_inv, vec![0.0; n], vec![0.0; n])
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        Self {
            off_abs,
            l1_inv,
            cheb_d0,
            cheb_d1,
            a,
            agg,
            color_offsets,
            use_kcycle,
            b: vec![0.0; n],
            x: vec![0.0; n],
            r: vec![0.0; n],
            c1: vec![0.0; n],
            v1: vec![0.0; n],
            t_tilde: vec![0.0; n],
            c2: vec![0.0; n],
            v2: vec![0.0; n],
            diag_delta: vec![0.0; n],
            diag_delta_magnitude: vec![0.0; n],
            diag_refresh_magnitude: vec![0.0; n],
        }
    }

    /// Recompute the $\ell_1$-Jacobi scaling after the diagonal changed (off-diagonals are fixed).
    fn refresh_l1(&mut self) {
        for (i, scale) in self.l1_inv.iter_mut().enumerate() {
            *scale = 1.0 / (self.a.diag[i] + self.off_abs[i]);
        }
    }

    /// Chebyshev smoothing of `self.x` toward `A x = self.b`; leaves the residual in `self.r`.
    fn cheb_smooth(&mut self, cheb: &ChebCoefs, par: Par, zero_init: bool) {
        let view = CsrView::new(&self.a, &self.a.off_val, &self.a.diag, &self.l1_inv);
        cheb_smooth(
            &view,
            par,
            cheb,
            zero_init,
            &self.b,
            &mut self.x,
            &mut self.r,
            &mut self.cheb_d0,
            &mut self.cheb_d1,
        );
    }
}

/// Outer Flexible CG workspace (length `n`, zero allocations during `solve`).
struct FcgWorkspace {
    b_perm: Vec<f64>,
    x_perm: Vec<f64>,
    r: Vec<f64>,
    w: Vec<f64>,
    /// Cyclic window of recent search directions `d_j`, `q_j = A d_j`, and `delta_j = d_j^T q_j`.
    d_hist: Vec<Vec<f64>>,
    q_hist: Vec<Vec<f64>>,
    delta_hist: Vec<f64>,
    coeffs: Vec<f64>,
}

impl FcgWorkspace {
    fn new(n: usize, window: usize) -> Self {
        let m = window.max(1);
        Self {
            b_perm: vec![0.0; n],
            x_perm: vec![0.0; n],
            r: vec![0.0; n],
            w: vec![0.0; n],
            d_hist: (0..m).map(|_| vec![0.0; n]).collect(),
            q_hist: (0..m).map(|_| vec![0.0; n]).collect(),
            delta_hist: vec![0.0; m],
            coeffs: vec![0.0; m],
        }
    }

    /// Apply each projection before the cyclic history slot is overwritten.
    #[cfg(test)]
    #[inline]
    fn project_history(&mut self, k: usize, num_prev: usize) {
        self.project_history_par(k, num_prev, Par::SEQ);
    }

    /// `project_history` with the dot products and updates split over the workers.
    fn project_history_par(&mut self, k: usize, num_prev: usize, par: Par) {
        let window = self.d_hist.len();
        let coeffs = &mut self.coeffs[..num_prev];
        for (j, coeff) in coeffs.iter_mut().enumerate() {
            let prev_slot = (k + window - 1 - j) % window;
            let denom = self.delta_hist[prev_slot];
            *coeff = if denom > 0.0 {
                par_dot(par, &self.w, &self.q_hist[prev_slot]) / denom
            } else {
                0.0
            };
        }
        let n = self.w.len();
        for (j, &c) in coeffs.iter().enumerate() {
            if c != 0.0 {
                let prev_slot = (k + window - 1 - j) % window;
                let d_prev = &self.d_hist[prev_slot];
                for_chunks(
                    par,
                    n,
                    |width| self.w.chunks_mut(width),
                    |w, lo, hi| {
                        for (wi, &di) in w.iter_mut().zip(&d_prev[lo..hi]) {
                            *wi -= c * di;
                        }
                    },
                );
            }
        }
    }
}

enum KCycleCorrection {
    FiniteFallback(f64),
    Pair { first: f64, second: f64 },
}

fn kcycle_require_finite(
    level: usize,
    stage: &'static str,
    values: &[f64],
) -> Result<(), SolverError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        event("amg.kcycle_breakdown");
        Err(SolverError::Backend(format!(
            "AMG K-cycle arithmetic breakdown at level {level}: non-finite {stage}"
        )))
    }
}

/// A finite nonpositive curvature leaves the first direction unscaled.
fn kcycle_first_scale(level: usize, rho1: f64, alpha1: f64) -> Result<Option<f64>, SolverError> {
    kcycle_require_finite(level, "first direction dot product", &[rho1, alpha1])?;
    if rho1 <= 0.0 {
        event("amg.kcycle_finite_first_fallback");
        return Ok(None);
    }
    let scale = alpha1 / rho1;
    kcycle_require_finite(level, "first direction scale", &[scale])?;
    Ok(Some(scale))
}

/// A finite, nearly dependent second direction leaves the first correction in use.
fn kcycle_correction(
    level: usize,
    rho1: f64,
    alpha1: f64,
    gamma: f64,
    beta: f64,
    alpha2: f64,
) -> Result<KCycleCorrection, SolverError> {
    kcycle_require_finite(
        level,
        "second direction dot product",
        &[rho1, alpha1, gamma, beta, alpha2],
    )?;
    let denominator = beta - (gamma * gamma) / rho1;
    kcycle_require_finite(level, "second direction denominator", &[denominator])?;
    if denominator > 1e-30 * beta.abs() {
        let second = alpha2 / denominator;
        let first = (alpha1 - gamma * second) / rho1;
        kcycle_require_finite(level, "two-direction scale", &[first, second])?;
        Ok(KCycleCorrection::Pair { first, second })
    } else {
        let scale = alpha1 / rho1;
        kcycle_require_finite(level, "first direction fallback scale", &[scale])?;
        event("amg.kcycle_finite_second_fallback");
        Ok(KCycleCorrection::FiniteFallback(scale))
    }
}

enum DiagRefreshError {
    CoarsePivot,
    Other(SolverError),
}

impl From<SolverError> for DiagRefreshError {
    fn from(error: SolverError) -> Self {
        Self::Other(error)
    }
}

struct Hierarchy {
    levels: Vec<AmgLevel>,
    coarsest: Option<DenseCholesky>,
    /// Optional fine-level permutation (`inv_perm[new_row] = old_row`) when level 0 is colored.
    fine_inv_perm: Option<Vec<u32>>,
    operator_complexity: f64,
    par: Par,
    smoother: AmgSmoother,
    cheb: ChebCoefs,
    /// FP32 copy of the cycle (`v_fp32` with a dense coarsest factor).
    mp: Option<Mp32>,
    fcg: FcgWorkspace,
}

impl Hierarchy {
    /// Wrap the finished levels with the cycle settings and the outer FCG workspace.
    fn assemble(
        levels: Vec<AmgLevel>,
        coarsest: Option<DenseCholesky>,
        fine_inv_perm: Option<Vec<u32>>,
        total_nnz: usize,
        fine_nnz: usize,
        par: Par,
        opts: &AmgOptions,
    ) -> Self {
        let operator_complexity = total_nnz as f64 / fine_nnz as f64;
        let n0 = levels[0].a.n;
        let mp =
            (opts.v_fp32 && levels.len() > 1 && coarsest.is_some()).then(|| Mp32::new(&levels));
        Self {
            levels,
            coarsest,
            fine_inv_perm,
            operator_complexity,
            par,
            smoother: opts.effective_smoother(),
            cheb: ChebCoefs::new(opts.cheb_degree, opts.cheb_ratio),
            mp,
            fcg: FcgWorkspace::new(n0, opts.fcg_window),
        }
    }

    fn build(matrix: &CsrMatrix, opts: AmgOptions) -> Result<Self, SolverError> {
        let par = Par {
            threads: opts.effective_threads(),
            min_n: opts.par_min_n,
        };
        let chebyshev = opts.effective_smoother() == AmgSmoother::Chebyshev;
        // Coloring (a row permutation) only serves the Gauss-Seidel sweeps; the Chebyshev rows
        // are independent and keep the caller's row order.
        let colored = !chebyshev;
        let fine_raw = SymCsr::from_upper(matrix)?;
        let fine_nnz = fine_raw.nnz().max(1);

        // Optionally color-reorder fine level 0 for lock-free parallel SGS when `threads > 1`.
        let (mut cur_a, fine_inv_perm, mut cur_colors) = if colored && par.active(fine_raw.n) {
            let (perm, inv_perm, offsets) = greedy_color(&fine_raw);
            let permuted = fine_raw.permute(&perm, &inv_perm);
            (permuted, Some(inv_perm), Some(offsets))
        } else {
            (fine_raw, None, None)
        };

        let mut levels: Vec<AmgLevel> = Vec::new();
        let mut total_nnz: usize = 0;

        loop {
            total_nnz += cur_a.nnz();
            // Stop coarsening if small enough for direct dense Cholesky or max depth reached.
            if cur_a.n <= opts.coarsest_size || levels.len() + 1 >= MAX_LEVELS {
                let chol = if cur_a.n <= 2048 {
                    Some(DenseCholesky::from_sym_csr(&cur_a)?)
                } else {
                    None
                };
                levels.push(AmgLevel::new(
                    cur_a,
                    Vec::new(),
                    cur_colors,
                    false,
                    chebyshev,
                ));
                return Ok(Self::assemble(
                    levels,
                    chol,
                    fine_inv_perm,
                    total_nnz,
                    fine_nnz,
                    par,
                    &opts,
                ));
            }

            // Pass 1 of pairwise aggregation.
            let (mut agg1, mut n1) = pairwise_aggregate(&cur_a, opts.beta);
            if n1 as f64 > POOR_PAIRING * cur_a.n as f64 {
                n1 = absorb_single_rows(&cur_a, &mut agg1, n1);
            }
            if n1 == 0 {
                // Every row on this level is isolated (dry): exact fine-level solve, no coarse grid.
                levels.push(AmgLevel::new(cur_a, agg1, cur_colors, false, chebyshev));
                return Ok(Self::assemble(
                    levels,
                    None,
                    fine_inv_perm,
                    total_nnz,
                    fine_nnz,
                    par,
                    &opts,
                ));
            }

            let mut a_next = galerkin_coarsen(&cur_a, &agg1, n1)?;
            let mut agg_total = agg1;

            // Pass 2 (double-pairwise) if Pass 1 is still above the coarsest threshold.
            if a_next.n > opts.coarsest_size {
                let (mut agg2, mut n2) = pairwise_aggregate(&a_next, opts.beta);
                if n2 as f64 > POOR_PAIRING * a_next.n as f64 {
                    n2 = absorb_single_rows(&a_next, &mut agg2, n2);
                }
                let n2 = keep_isolated_aggregates(&mut agg2, n2);
                if n2 < a_next.n {
                    let a2 = galerkin_coarsen(&a_next, &agg2, n2)?;
                    agg_total = compose_agg(&agg_total, &agg2);
                    a_next = a2;
                }
            }

            // Guard against coarsening stagnation (e.g., dense hub or disconnected tiny components).
            if a_next.n >= cur_a.n || (cur_a.n as f64) / (a_next.n as f64) < 1.15 {
                let chol = if cur_a.n <= 2048 {
                    Some(DenseCholesky::from_sym_csr(&cur_a)?)
                } else {
                    None
                };
                levels.push(AmgLevel::new(
                    cur_a,
                    Vec::new(),
                    cur_colors,
                    false,
                    chebyshev,
                ));
                return Ok(Self::assemble(
                    levels,
                    chol,
                    fine_inv_perm,
                    total_nnz,
                    fine_nnz,
                    par,
                    &opts,
                ));
            }

            // Optionally color-reorder the next level and compose the permutation into `agg_total`
            // so prolongation, restriction, and O(N) diagonal refresh need no extra indirection!
            let next_colors = if colored && par.active(a_next.n) {
                let (perm_next, inv_perm_next, offsets_next) = greedy_color(&a_next);
                a_next = a_next.permute(&perm_next, &inv_perm_next);
                for id in &mut agg_total {
                    if *id != UNAGGREGATED {
                        *id = perm_next[*id as usize];
                    }
                }
                Some(offsets_next)
            } else {
                None
            };

            let ratio = cur_a.n as f64 / a_next.n as f64;
            let use_kcycle = ratio >= MIN_KCYCLE_COARSENING;
            levels.push(AmgLevel::new(
                cur_a, agg_total, cur_colors, use_kcycle, chebyshev,
            ));
            cur_a = a_next;
            cur_colors = next_colors;
        }
    }

    /// $O(N)$ diagonal-only refresh when off-diagonals are bitwise unchanged.
    ///
    /// Propagates $\Delta D_c[I] = \sum_{i \in I} \Delta D_f[i]$ up the hierarchy and
    /// re-factorizes only the small coarsest dense Cholesky factor.
    fn refresh_diagonals(&mut self, matrix: &CsrMatrix) -> Result<(), DiagRefreshError> {
        let p = &matrix.pattern;
        let n0 = self.levels[0].a.n;
        // Step 1: Compute level-0 diagonal delta and update level-0 diag / inv_diag.
        {
            let lvl0 = &mut self.levels[0];
            if let Some(inv_perm) = &self.fine_inv_perm {
                for (new_i, &old_i) in inv_perm.iter().enumerate() {
                    let oi = old_i as usize;
                    let new_d = matrix.values[p.row_ptr[oi]];
                    if !new_d.is_finite() || new_d <= 0.0 {
                        return Err(SolverError::ZeroPivot { row: oi }.into());
                    }
                    let delta = new_d - lvl0.a.diag[new_i];
                    lvl0.diag_delta[new_i] = delta;
                    lvl0.diag_delta_magnitude[new_i] = delta.abs();
                    lvl0.a.diag[new_i] = new_d;
                    lvl0.a.inv_diag[new_i] = 1.0 / new_d;
                }
            } else {
                for i in 0..n0 {
                    let new_d = matrix.values[p.row_ptr[i]];
                    if !new_d.is_finite() || new_d <= 0.0 {
                        return Err(SolverError::ZeroPivot { row: i }.into());
                    }
                    let delta = new_d - lvl0.a.diag[i];
                    lvl0.diag_delta[i] = delta;
                    lvl0.diag_delta_magnitude[i] = delta.abs();
                    lvl0.a.diag[i] = new_d;
                    lvl0.a.inv_diag[i] = 1.0 / new_d;
                }
            }
        }
        // Step 2: Propagate diagonal deltas up all coarse levels.
        let num_levels = self.levels.len();
        for l in 0..(num_levels - 1) {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &left[l];
            let coarse = &mut right[0];
            coarse.diag_delta.fill(0.0);
            coarse.diag_delta_magnitude.fill(0.0);
            for ((&id, &delta), &magnitude) in fine
                .agg
                .iter()
                .zip(&fine.diag_delta)
                .zip(&fine.diag_delta_magnitude)
            {
                if id != UNAGGREGATED {
                    coarse.diag_delta[id as usize] += delta;
                    coarse.diag_delta_magnitude[id as usize] += magnitude;
                }
            }
            for i in 0..coarse.a.n {
                let old_d = coarse.a.diag[i];
                let new_d = old_d + coarse.diag_delta[i];
                if !new_d.is_finite() || new_d <= 0.0 {
                    return Err(SolverError::Backend(format!(
                        "non-positive coarse diagonal {new_d} at level {} row {i}",
                        l + 1
                    ))
                    .into());
                }
                // Rebuild if cancellation can amplify roundoff by more than
                // about 1/sqrt(epsilon). Sum absolute fine changes across
                // refreshes so a later small diagonal cannot hide earlier
                // cancellation. A full rebuild starts a new history.
                let history = coarse.diag_refresh_magnitude[i] + coarse.diag_delta_magnitude[i];
                let scale = old_d.abs() + history;
                if new_d <= scale * f64::EPSILON.sqrt() {
                    event("amg.diag_refresh_cancellation");
                    return Err(SolverError::Backend(format!(
                        "AMG diagonal refresh cancelled at level {} row {i}",
                        l + 1
                    ))
                    .into());
                }
                coarse.diag_refresh_magnitude[i] = history;
                coarse.a.diag[i] = new_d;
                coarse.a.inv_diag[i] = 1.0 / new_d;
            }
        }
        // Step 3: Update coarsest dense Cholesky diagonal and re-factorize.
        if let Some(chol) = self.coarsest.as_mut() {
            let current = &self.levels[num_levels - 1].a.diag;
            chol.set_diagonal_and_factorize(current)
                .map_err(|error| match error {
                    SolverError::ZeroPivot { .. } if num_levels > 1 => {
                        DiagRefreshError::CoarsePivot
                    }
                    other => DiagRefreshError::Other(other),
                })?;
        }
        // Step 4: The Chebyshev scaling and the FP32 copy follow the new diagonals.
        if self.smoother == AmgSmoother::Chebyshev {
            for level in &mut self.levels {
                level.refresh_l1();
            }
        }
        if let Some(mp) = self.mp.as_mut() {
            mp.refresh_diag(&self.levels);
        }
        Ok(())
    }

    /// One application of the preconditioner: `fcg.w = B(fcg.r)`. Runs the FP32 cycle when it is
    /// enabled, and the FP64 cycle if that cycle fails or returns a non-finite correction.
    fn apply_precond(&mut self) -> Result<(), SolverError> {
        if let (Some(mp), Some(chol)) = (self.mp.as_mut(), self.coarsest.as_ref()) {
            // The cycle is linear, so scale the residual into the FP32 range and scale back.
            let scale = self.fcg.r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if scale > 0.0 && scale.is_finite() {
                let inv_scale = 1.0 / scale;
                for (dst, &src) in mp.levels[0].b.iter_mut().zip(&self.fcg.r) {
                    *dst = (src * inv_scale) as f32;
                }
                let cycle = kcycle32(&self.levels, mp, chol, self.par, &self.cheb, 0);
                if cycle.is_ok() && mp.levels[0].x.iter().all(|v| v.is_finite()) {
                    for (dst, &src) in self.fcg.w.iter_mut().zip(&mp.levels[0].x) {
                        *dst = f64::from(src) * scale;
                    }
                    RUN.fp32_cycles.fetch_add(1, AtomicOrdering::Relaxed);
                    return Ok(());
                }
                event("amg.fp32_cycle_fallback");
            }
        }
        self.levels[0].b.copy_from_slice(&self.fcg.r);
        self.kcycle(0)?;
        self.fcg.w.copy_from_slice(&self.levels[0].x);
        Ok(())
    }

    /// Recursive Notay–Vassilevski (2008) K-cycle preconditioner: computes `levels[lvl].x` from
    /// `levels[lvl].b`.
    fn kcycle(&mut self, lvl: usize) -> Result<(), SolverError> {
        let last = self.levels.len() - 1;
        let par = self.par;
        let chebyshev = self.smoother == AmgSmoother::Chebyshev;

        if lvl == last {
            let level = &mut self.levels[lvl];
            if let Some(chol) = &self.coarsest {
                chol.solve(&level.b, &mut level.x);
            } else {
                // Fallback when coarsest level has no dense factor (e.g., all-isolated or stalled > 2048).
                if let Some(ref offsets) = level.color_offsets {
                    level.a.pre_sgs_and_residual_colored(
                        &level.b,
                        &mut level.x,
                        &mut level.r,
                        offsets,
                        par,
                    );
                } else {
                    level.a.forward_gs_zero_seq(&level.b, &mut level.x);
                    level.a.backward_gs_seq(&level.b, &mut level.x);
                }
            }
            return Ok(());
        }

        // 1. Pre-smooth from x = 0: 1 full Symmetric Gauss-Seidel (SGS) sweep (forward + backward).
        // 2. Compute exact residual r = b - A x.
        // 3. Restrict r into levels[lvl + 1].b.
        let use_kcycle = self.levels[lvl].use_kcycle;
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &mut left[lvl];
            let coarse = &mut right[0];
            if chebyshev {
                fine.cheb_smooth(&self.cheb, par, true);
            } else if let Some(ref offsets) = fine.color_offsets {
                fine.a.pre_sgs_and_residual_colored(
                    &fine.b,
                    &mut fine.x,
                    &mut fine.r,
                    offsets,
                    par,
                );
            } else {
                fine.a.forward_gs_zero_seq(&fine.b, &mut fine.x);
                fine.a.backward_gs_seq(&fine.b, &mut fine.x);
                fine.a.residual(&fine.b, &fine.x, &mut fine.r, Par::SEQ);
            }
            coarse.b.fill(0.0);
            for (&id, &ri) in fine.agg.iter().zip(&fine.r) {
                if id != UNAGGREGATED {
                    coarse.b[id as usize] += ri;
                }
            }
        }

        // 4. Coarse-grid correction: direct solve at coarsest level, V-cycle if coarsening ratio
        //    is low, or 2-step Notay–Vassilevski K-cycle otherwise.
        if lvl + 1 == last || !use_kcycle {
            self.kcycle(lvl + 1)?;
        } else {
            // Step 1: c1 = B_{l+1}(b_c)
            self.kcycle(lvl + 1)?;
            let early_exit = {
                let c_lvl = &mut self.levels[lvl + 1];
                c_lvl.c1.copy_from_slice(&c_lvl.x);
                c_lvl.a.spmv(&c_lvl.c1, &mut c_lvl.v1, par);
                let rho1 = dot(&c_lvl.c1, &c_lvl.v1);
                let alpha1 = dot(&c_lvl.c1, &c_lvl.b);
                if let Some(scale) = kcycle_first_scale(lvl + 1, rho1, alpha1)? {
                    // Use D^{-1}-weighted norm for early-exit check so 10^10x channel/fringe
                    // contrast cannot mask slow convergence in low-conductance regions!
                    let mut norm_b_sq = 0.0;
                    let mut norm_t_sq = 0.0;
                    for i in 0..c_lvl.a.n {
                        let bi = c_lvl.b[i];
                        let ti = bi - scale * c_lvl.v1[i];
                        c_lvl.t_tilde[i] = ti;
                        let inv_d = c_lvl.a.inv_diag[i];
                        norm_b_sq += (bi * bi) * inv_d;
                        norm_t_sq += (ti * ti) * inv_d;
                    }
                    kcycle_require_finite(lvl + 1, "weighted norm", &[norm_b_sq, norm_t_sq])?;
                    if norm_t_sq <= (KCYCLE_T * KCYCLE_T) * norm_b_sq {
                        for (xi, &c1i) in c_lvl.x.iter_mut().zip(&c_lvl.c1) {
                            *xi = scale * c1i;
                        }
                        true
                    } else {
                        std::mem::swap(&mut c_lvl.b, &mut c_lvl.t_tilde);
                        false
                    }
                } else {
                    true
                }
            };

            if !early_exit {
                // Step 2: c2 = B_{l+1}(t_tilde)
                let second = self.kcycle(lvl + 1);
                let c_lvl = &mut self.levels[lvl + 1];
                std::mem::swap(&mut c_lvl.b, &mut c_lvl.t_tilde);
                second?;
                c_lvl.c2.copy_from_slice(&c_lvl.x);
                c_lvl.a.spmv(&c_lvl.c2, &mut c_lvl.v2, par);

                let rho1 = dot(&c_lvl.c1, &c_lvl.v1);
                let alpha1 = dot(&c_lvl.c1, &c_lvl.b);
                let gamma = dot(&c_lvl.c2, &c_lvl.v1);
                let beta = dot(&c_lvl.c2, &c_lvl.v2);
                let alpha2 = dot(&c_lvl.c2, &c_lvl.t_tilde);
                match kcycle_correction(lvl + 1, rho1, alpha1, gamma, beta, alpha2)? {
                    KCycleCorrection::Pair { first, second } => {
                        for i in 0..c_lvl.a.n {
                            c_lvl.x[i] = first * c_lvl.c1[i] + second * c_lvl.c2[i];
                        }
                    }
                    KCycleCorrection::FiniteFallback(scale) => {
                        for (xi, &c1i) in c_lvl.x.iter_mut().zip(&c_lvl.c1) {
                            *xi = scale * c1i;
                        }
                    }
                }
            }
        }

        // 5. Prolongate coarse correction: x_f += P x_c.
        // 6. Post-smooth: 1 full Symmetric Gauss-Seidel (SGS) sweep (forward + backward, exact
        //    transpose of pre-smooth).
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &mut left[lvl];
            let coarse = &right[0];
            for (xi, &id) in fine.x.iter_mut().zip(&fine.agg) {
                if id != UNAGGREGATED {
                    *xi += coarse.x[id as usize];
                }
            }
            if chebyshev {
                fine.cheb_smooth(&self.cheb, par, false);
            } else if let Some(ref offsets) = fine.color_offsets {
                fine.a.post_sgs_colored(&fine.b, &mut fine.x, offsets, par);
            } else {
                fine.a.forward_gs_seq(&fine.b, &mut fine.x);
                fine.a.backward_gs_seq(&fine.b, &mut fine.x);
            }
        }
        Ok(())
    }

    /// Recompute the residual from the current iterate in the solver's row order.
    fn true_residual_norm(&mut self, rhs: &[f64]) -> f64 {
        self.levels[0]
            .a
            .spmv(&self.fcg.x_perm, &mut self.fcg.w, self.par);
        let b = if self.fine_inv_perm.is_some() {
            self.fcg.b_perm.as_slice()
        } else {
            rhs
        };
        let mut sum = 0.0;
        for ((residual, &b_row), &ax_row) in self.fcg.r.iter_mut().zip(b).zip(&self.fcg.w) {
            *residual = b_row - ax_row;
            sum += *residual * *residual;
        }
        norm_from_sum_of_squares(sum, &self.fcg.r)
    }

    /// Whether every row's residual is at most `stop.limit` times its weight.
    fn rows_converged(&self, stop: &RowStop) -> bool {
        let r = &self.fcg.r;
        let within = |residual: f64, weight: f64| residual.abs() <= stop.limit * weight;
        match &self.fine_inv_perm {
            Some(inv_perm) => {
                (r.iter().zip(inv_perm)).all(|(&r, &i)| within(r, stop.weights[i as usize]))
            }
            None => r.iter().zip(&stop.weights).all(|(&r, &w)| within(r, w)),
        }
    }

    /// Whether the residual in `fcg.r`, of norm `norm`, ends a solve: it is finite and within
    /// `target_norm`, or every row passes `stop`.
    fn accepts(&self, norm: f64, target_norm: f64, stop: Option<&RowStop>) -> bool {
        norm.is_finite()
            && (norm <= target_norm || stop.is_some_and(|stop| self.rows_converged(stop)))
    }

    /// Whether every row of the current iterate is within `limit` ft of the exact correction, from
    /// the exact residual in `fcg.r`.
    ///
    /// A diffusion-wave matrix is strictly diagonally dominant, so the row with the largest error
    /// `e` has `|residual| >= (diagonal - sum |off-diagonal|) e`: the largest residual over
    /// dominance bounds the error of every row. The bound includes the rounding of the residual
    /// itself, which at high conductance can exceed the requested tolerance. A row without
    /// dominance refuses the certificate.
    fn dw_depth_certified(&self, limit: f64) -> bool {
        let a = &self.levels[0].a;
        let x = &self.fcg.x_perm;
        (0..a.n).all(|i| {
            let row = a.row_ptr[i] as usize..a.row_ptr[i + 1] as usize;
            let gamma = (row.len() + 3) as f64 * f64::EPSILON;
            let mut margin = a.diag[i];
            let mut scale = (a.diag[i] * x[i]).abs();
            for j in row {
                let v = a.off_val[j].abs();
                margin -= v;
                scale += v * x[a.col_idx[j] as usize].abs();
            }
            let margin = margin - gamma * a.diag[i];
            margin > 0.0 && self.fcg.r[i].abs() + gamma * scale <= limit * margin
        })
    }

    /// Solve `A x = rhs` via outer Flexible CG (`FCG(m_max)`) preconditioned by the K-cycle.
    /// With `stop`, a solve also ends where every row passes it. Either test counts only on the
    /// residual recomputed from the iterate, never on the one the recurrence carries.
    /// Returns `(iterations, final_relative_residual)`.
    fn solve_fcg(
        &mut self,
        rhs: &[f64],
        x_out: &mut [f64],
        tol: f64,
        max_iters: usize,
        stop: Option<&RowStop>,
        dw_depth_limit: Option<f64>,
    ) -> Result<(usize, f64), SolverError> {
        let n = self.levels[0].a.n;

        // Fine-level dense matrices are smaller than the coloring threshold, so
        // the matrix, RHS and correction all use caller row order here.
        if self.levels.len() == 1
            && let Some(chol) = &self.coarsest
        {
            if self.fine_inv_perm.is_some() {
                return Err(SolverError::Backend(
                    "AMG fine-level dense solve cannot use a permutation".into(),
                ));
            }
            chol.solve(rhs, &mut self.fcg.x_perm);
            if let Some(row) = self.fcg.x_perm.iter().position(|value| !value.is_finite()) {
                return Err(SolverError::Backend(format!(
                    "AMG direct solve produced a non-finite solution at row {row}"
                )));
            }

            self.levels[0]
                .a
                .spmv(&self.fcg.x_perm, &mut self.fcg.w, Par::SEQ);
            let b_norm = rhs.iter().copied().fold(0.0_f64, f64::hypot);
            let true_norm = rhs
                .iter()
                .zip(&self.fcg.w)
                .fold(0.0_f64, |norm, (&b, &ax)| norm.hypot(b - ax));
            let rel_res = if true_norm == 0.0 {
                0.0
            } else {
                true_norm / b_norm
            };
            if !b_norm.is_finite() || !true_norm.is_finite() || true_norm > tol * b_norm {
                return Err(SolverError::Backend(format!(
                    "AMG direct solve did not converge after 0 iterations: true relative residual {rel_res:.6e} (tolerance {tol:.6e})"
                )));
            }
            x_out.copy_from_slice(&self.fcg.x_perm);
            return Ok((0, rel_res));
        }

        // Gather RHS into permuted order (if fine level 0 was color-permuted) and compute ||b||_2.
        let b_norm = if let Some(inv_perm) = &self.fine_inv_perm {
            let mut sum = 0.0;
            for (p, &oi) in inv_perm.iter().enumerate() {
                let v = rhs[oi as usize];
                self.fcg.b_perm[p] = v;
                self.fcg.r[p] = v;
                sum += v * v;
            }
            norm_from_sum_of_squares(sum, &self.fcg.r)
        } else {
            let mut sum = 0.0;
            for (r_slot, &v) in self.fcg.r.iter_mut().zip(rhs.iter()).take(n) {
                *r_slot = v;
                sum += v * v;
            }
            norm_from_sum_of_squares(sum, &self.fcg.r)
        };

        if !b_norm.is_finite() {
            return Err(SolverError::Backend(
                "AMG right-hand side contains a non-finite value".into(),
            ));
        }
        // The scaled fallback preserves every representable nonzero RHS norm.
        if b_norm == 0.0 {
            x_out.fill(0.0);
            return Ok((0, 0.0));
        }

        self.fcg.x_perm.fill(0.0);
        let target_norm = tol * b_norm;
        let window = self.fcg.d_hist.len();
        let par = self.par;

        let mut iters = 0usize;
        let mut hist_count = 0usize;
        let mut verified_norm = None;
        let mut breakdown = false;
        let mut restarted = false;
        let mut certified = false;

        for k in 0..max_iters {
            iters = k + 1;
            // w = B_AGMG(r)
            self.apply_precond()?;

            // Orthogonalize d_k against up to `window` previous search directions.
            let slot = k % window;
            let num_prev = hist_count.min(window);
            // First compute projections against existing slots before overwriting `slot`.
            // The oldest history slot can be the next write slot. Apply all its projections
            // before copying the new direction over it.
            self.fcg.project_history_par(k, num_prev, par);
            self.fcg.d_hist[slot].copy_from_slice(&self.fcg.w);

            // q_k = A * d_k
            self.levels[0]
                .a
                .spmv(&self.fcg.d_hist[slot], &mut self.fcg.q_hist[slot], par);
            let delta = par_dot(par, &self.fcg.d_hist[slot], &self.fcg.q_hist[slot]);
            let gamma = par_dot(par, &self.fcg.d_hist[slot], &self.fcg.r);

            let alpha = gamma / delta;
            if !delta.is_finite() || delta <= 0.0 || !gamma.is_finite() || !alpha.is_finite() {
                breakdown = true;
                break;
            }
            self.fcg.delta_hist[slot] = delta;
            hist_count += 1;

            let d_cur = &self.fcg.d_hist[slot];
            let q_cur = &self.fcg.q_hist[slot];
            let r_norm_sq = par_sum(
                par,
                n,
                |width| {
                    self.fcg.x_perm[..n]
                        .chunks_mut(width)
                        .zip(self.fcg.r[..n].chunks_mut(width))
                },
                |(x, r), lo, hi| {
                    let mut sum = 0.0;
                    for (local, i) in (lo..hi).enumerate() {
                        x[local] += alpha * d_cur[i];
                        let ri = r[local] - alpha * q_cur[i];
                        r[local] = ri;
                        sum += ri * ri;
                    }
                    sum
                },
            );
            let r_norm = norm_from_sum_of_squares(r_norm_sq, &self.fcg.r);
            if !r_norm.is_finite() {
                breakdown = true;
                break;
            }
            if self.accepts(r_norm, target_norm, stop) {
                let true_norm = self.true_residual_norm(rhs);
                if self.accepts(true_norm, target_norm, stop) {
                    verified_norm = Some(true_norm);
                    break;
                }
                if restarted
                    && true_norm.is_finite()
                    && let Some(limit) = dw_depth_limit
                    && self.dw_depth_certified(limit)
                {
                    certified = true;
                    verified_norm = Some(true_norm);
                    break;
                }
                restarted = true;
                // Restart FCG from the exact residual if the recurrence lost accuracy.
                hist_count = 0;
            }
        }

        // Without an accepted residual, `fcg.r` takes that of the last iterate here.
        let true_norm = verified_norm.unwrap_or_else(|| self.true_residual_norm(rhs));
        // At the iteration limit the residual can sit on its rounding floor above `tol` although
        // every correction is exact far below the depths the model resolves.
        certified |= !breakdown
            && verified_norm.is_none()
            && true_norm.is_finite()
            && dw_depth_limit.is_some_and(|limit| self.dw_depth_certified(limit));
        let rel_res = true_norm / b_norm;
        if breakdown || !(certified || self.accepts(true_norm, target_norm, stop)) {
            let reason = if breakdown {
                "breakdown"
            } else {
                "did not converge"
            };
            return Err(SolverError::Backend(format!(
                "AMG FCG {reason} after {iters} iterations: true relative residual {rel_res:.6e} (tolerance {tol:.6e})"
            )));
        }

        // Scatter solution back to caller order.
        if let Some(inv_perm) = &self.fine_inv_perm {
            for (p, &oi) in inv_perm.iter().enumerate() {
                let v = self.fcg.x_perm[p];
                if !v.is_finite() {
                    return Err(SolverError::Backend(format!(
                        "AMG produced non-finite solution at row {oi}"
                    )));
                }
                x_out[oi as usize] = v;
            }
        } else {
            for (i, (&v, dst)) in self.fcg.x_perm.iter().zip(x_out.iter_mut()).enumerate() {
                if !v.is_finite() {
                    return Err(SolverError::Backend(format!(
                        "AMG produced non-finite solution at row {i}"
                    )));
                }
                *dst = v;
            }
        }
        Ok((iters, rel_res))
    }
}

/// Keep the original accumulation in its normal range. Recompute only
/// when squaring may have lost a nonzero residual or overflowed.
#[inline]
fn norm_from_sum_of_squares(sum: f64, values: &[f64]) -> f64 {
    if sum.is_normal() || sum.is_nan() {
        return sum.sqrt();
    }
    let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let scaled_sum: f64 = values
        .iter()
        .map(|value| {
            let scaled = value / scale;
            scaled * scaled
        })
        .sum();
    scale * scaled_sum.sqrt()
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let n = a.len();
    let chunks = n / 4 * 4;
    let mut i = 0;
    while i < chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tail = (s0 + s2) + (s1 + s3);
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    tail
}

/// Checks whether all off-diagonal entries of `values` are bitwise equal to `prev`.
fn off_diagonals_bitwise_equal(pattern: &CsrPattern, prev: &[f64], values: &[f64]) -> bool {
    if prev.len() != values.len() {
        return false;
    }
    for i in 0..pattern.n {
        let s = pattern.row_ptr[i] + 1;
        let e = pattern.row_ptr[i + 1];
        for k in s..e {
            if prev[k].to_bits() != values[k].to_bits() {
                return false;
            }
        }
    }
    true
}

/// A second stop of a solve: every row's residual at most `limit` times its weight.
struct RowStop {
    weights: Vec<f64>,
    limit: f64,
}

/// Pure-Rust double-pairwise aggregation AMG-FCG solver for upper-triangular SPD CSR matrices.
#[derive(Default)]
pub struct AmgSpdSolver {
    custom_options: Option<AmgOptions>,
    row_stop: Option<RowStop>,
    dw_depth_limit: Option<f64>,
    pending_tol_scale: Option<f64>,
    pattern: Option<CsrPattern>,
    hierarchy: Option<Hierarchy>,
    last_values: Vec<f64>,
    factored: bool,
    last_iterations: usize,
    last_relative_residual: f64,
    full_builds: u64,
    #[cfg(test)]
    full_build_attempts: u64,
    #[cfg(test)]
    refresh_pivot_rebuilds: u64,
    diag_refreshes: u64,
    skipped_factors: u64,
    /// The reuse counters of the solve this solver belongs to.
    counters: spd_reuse::HandleCounters,
}

impl AmgSpdSolver {
    /// A solver for diffusion-wave Newton corrections. A solve that cannot reach its relative
    /// tolerance also passes when every correction is proven within 1e-6 ft of the exact one.
    /// An explicit `FAST_UNSTEADY_AMG_TOL` removes that second test.
    pub fn for_diffusion_wave() -> Self {
        Self {
            dw_depth_limit: std::env::var_os("FAST_UNSTEADY_AMG_TOL")
                .is_none()
                .then_some(1e-6),
            ..Self::default()
        }
    }

    /// Construct a solver with explicit [`AmgOptions`].
    pub fn with_options(options: AmgOptions) -> Self {
        Self {
            custom_options: Some(options),
            ..Self::default()
        }
    }

    /// Also end the next solves once `|r_i| <= limit * weights[i]` in every row, as the device
    /// solver's stage-error test does with the wet areas of the cells. A dense coarse level or
    /// weights of another length leave the tolerance alone in charge.
    pub fn stop_at_row_residuals(&mut self, weights: impl Iterator<Item = f64>, limit: f64) {
        let mut stored = self.row_stop.take().map_or(Vec::new(), |stop| stop.weights);
        stored.clear();
        stored.extend(weights);
        self.row_stop = Some(RowStop {
            weights: stored,
            limit,
        });
    }

    fn active_options(&self) -> AmgOptions {
        self.custom_options.unwrap_or_else(|| *options())
    }

    /// Operator complexity $C_{\text{op}} = \frac{\sum_\ell \text{nnz}(A_\ell)}{\text{nnz}(A_0)}$
    /// of the current AMG hierarchy (`0.0` before `factor`).
    pub fn operator_complexity(&self) -> f64 {
        self.hierarchy
            .as_ref()
            .map_or(0.0, |h| h.operator_complexity)
    }

    /// Number of levels in the current AMG hierarchy (`0` before `factor`).
    pub fn num_levels(&self) -> usize {
        self.hierarchy.as_ref().map_or(0, |h| h.levels.len())
    }

    /// Outer FCG iteration count of the most recent [`LinearSolver::solve`] call.
    pub fn last_iterations(&self) -> usize {
        self.last_iterations
    }

    /// Final relative residual $\|b - A x\|_2 / \|b\|_2$ of the most recent solve.
    pub fn last_relative_residual(&self) -> f64 {
        self.last_relative_residual
    }

    /// Number of full AMG hierarchy builds performed by this solver instance.
    pub fn full_builds(&self) -> u64 {
        self.full_builds
    }

    /// Number of $O(N)$ diagonal-only hierarchy refreshes performed by this solver instance.
    pub fn diag_refreshes(&self) -> u64 {
        self.diag_refreshes
    }

    /// Number of bitwise-identical factor calls skipped by this solver instance.
    pub fn skipped_factors(&self) -> u64 {
        self.skipped_factors
    }
}

impl LinearSolver for AmgSpdSolver {
    fn name(&self) -> &'static str {
        "amg-spd"
    }

    fn hint_next_solve(&mut self, _diag_only: bool, tol_scale: f64) {
        self.pending_tol_scale = (self.dw_depth_limit.is_some() && tol_scale.is_finite())
            .then(|| tol_scale.clamp(1.0, 1000.0));
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        let _timer = spd_reuse::timer("amg.analyze");
        pattern.validate_spd_upper()?;
        if spd_reuse::STATS {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("amg", key);
        }
        self.pattern = Some(pattern.clone());
        self.hierarchy = None;
        self.last_values.clear();
        self.factored = false;
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let opts = self.active_options();
        let pattern = self
            .pattern
            .as_ref()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if matrix.pattern != *pattern || matrix.values.len() != pattern.nnz() {
            self.factored = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }

        if !(opts.tol > 0.0 && opts.tol < 1.0) {
            self.factored = false;
            return Err(SolverError::Backend(
                "AMG tol must be finite and strictly between zero and one".into(),
            ));
        }
        if opts.max_iters == 0 {
            self.factored = false;
            return Err(SolverError::Backend(
                "AMG max_iters must be greater than zero".into(),
            ));
        }
        if !(1..=MAX_CHEB_DEGREE).contains(&opts.cheb_degree)
            || !(opts.cheb_ratio.is_finite() && opts.cheb_ratio > 1.0)
        {
            self.factored = false;
            return Err(SolverError::Backend(format!(
                "AMG Chebyshev degree must be 1 to {MAX_CHEB_DEGREE} and its ratio finite and above one"
            )));
        }

        // Fast skip when all values are bitwise identical to the previous factorization.
        let reuse = spd_reuse::options();
        if self.factored && spd_reuse::bitwise_equal(&self.last_values, &matrix.values) {
            spd_reuse::count("amg.values_equal_last_factor");
            if reuse.skip_equal {
                self.counters.note_skipped_factorization();
                self.skipped_factors += 1;
                RUN.skipped_factors.fetch_add(1, AtomicOrdering::Relaxed);
                return Ok(());
            }
        }

        if matrix.values.iter().any(|v| !v.is_finite()) {
            self.factored = false;
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }

        // Fast O(N) diagonal-only refresh when off-diagonals are bitwise unchanged (Casulli inner loop).
        if self.factored
            && off_diagonals_bitwise_equal(pattern, &self.last_values, &matrix.values)
            && let Some(h) = self.hierarchy.as_mut()
        {
            let _timer = spd_reuse::timer("amg.diag_refresh");
            spd_reuse::count("amg.diag_refresh");
            match h.refresh_diagonals(matrix) {
                Ok(()) => {
                    for i in 0..pattern.n {
                        let d_idx = pattern.row_ptr[i];
                        self.last_values[d_idx] = matrix.values[d_idx];
                    }
                    self.diag_refreshes += 1;
                    RUN.diag_refreshes.fetch_add(1, AtomicOrdering::Relaxed);
                    return Ok(());
                }
                Err(DiagRefreshError::CoarsePivot) => {
                    event("amg.refresh_pivot_rebuild");
                    #[cfg(test)]
                    {
                        self.refresh_pivot_rebuilds += 1;
                    }
                }
                Err(DiagRefreshError::Other(err @ SolverError::ZeroPivot { .. })) => {
                    self.factored = false;
                    self.hierarchy = None;
                    self.last_values.clear();
                    return Err(err);
                }
                Err(_) => event("amg.diag_refresh_rebuild"),
            }
        }

        // A refresh can fail after mutating some levels. Discard all stale state
        // before trying one full build and publish the new factor only on success.
        self.factored = false;
        self.hierarchy = None;
        self.last_values.clear();
        let _timer = spd_reuse::timer("amg.setup");
        spd_reuse::count("amg.full_setup");
        #[cfg(test)]
        {
            self.full_build_attempts += 1;
        }
        let h = Hierarchy::build(matrix, opts)?;
        self.hierarchy = Some(h);
        self.last_values.extend_from_slice(&matrix.values);
        self.factored = true;
        self.full_builds += 1;
        RUN.full_setups.fetch_add(1, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let scale = self.pending_tol_scale.take().unwrap_or(1.0);
        let opts = self.active_options();
        let n = self
            .pattern
            .as_ref()
            .filter(|_| self.factored)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?
            .n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let _timer = spd_reuse::timer("amg.solve");
        let h = self
            .hierarchy
            .as_mut()
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let dense_direct = h.levels.len() == 1 && h.coarsest.is_some();
        let (iters, rel_res) = h.solve_fcg(
            rhs,
            x,
            opts.tol * scale,
            opts.max_iters,
            self.row_stop
                .as_ref()
                .filter(|stop| stop.weights.len() == n),
            self.dw_depth_limit,
        )?;
        self.last_iterations = iters;
        self.last_relative_residual = rel_res;
        RUN.solves.fetch_add(1, AtomicOrdering::Relaxed);
        if dense_direct {
            RUN.dense_direct_solves
                .fetch_add(1, AtomicOrdering::Relaxed);
        }
        RUN.iterations
            .fetch_add(iters as u64, AtomicOrdering::Relaxed);
        RUN.max_iterations
            .fetch_max(iters as u64, AtomicOrdering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disconnected_two_row_blocks(blocks: usize, diagonal: f64) -> CsrMatrix {
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        for block in 0..blocks {
            let first = 2 * block;
            col_idx.extend([first, first + 1]);
            values.extend([diagonal, -1.0]);
            row_ptr.push(col_idx.len());
            col_idx.push(first + 1);
            values.push(diagonal);
            row_ptr.push(col_idx.len());
        }
        CsrMatrix {
            pattern: CsrPattern {
                n: 2 * blocks,
                row_ptr,
                col_idx,
            },
            values,
        }
    }

    #[test]
    fn run_stats_count_the_solves_of_this_process() {
        // The counters are process-wide and other tests solve too, so only growth is asserted.
        let before = run_stats();
        let a = disconnected_two_row_blocks(129, 2.0);
        let mut rhs = vec![0.0; a.pattern.n];
        rhs[0] = 1.0;
        let mut x = vec![0.0; a.pattern.n];
        let mut solver = AmgSpdSolver::default();
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &rhs, &mut x).unwrap();
        let after = run_stats();
        assert!(after.solves > before.solves);
        assert!(after.full_setups > before.full_setups);
        assert!(after.iterations >= before.iterations);
        assert!(after.max_iterations >= before.max_iterations);
        assert_eq!(
            AmgRunStats {
                dense_pivot_rejected: 1,
                kcycle_breakdown: 2,
                ..AmgRunStats::default()
            }
            .guard_events(),
            3
        );
    }

    /// The row stop ends a solve early, at an answer whose every row passes it, and weights of
    /// another length leave the tolerance in charge.
    #[test]
    fn a_solve_ends_where_every_row_passes_its_limit() {
        let a = poisson_2d(64, 1e-3);
        let n = a.pattern.n;
        let rhs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let iterations = |weights: usize| {
            let mut solver = AmgSpdSolver::default();
            solver.stop_at_row_residuals(std::iter::repeat_n(2.0, weights), 1e-3);
            solver.analyze(&a.pattern).unwrap();
            let mut x = vec![0.0; n];
            solver.factor_solve(&a, &rhs, &mut x).unwrap();
            let product = sym_upper_mul(&a, &x);
            let mut residual = rhs.iter().zip(&product).map(|(b, ax)| b - ax);
            assert!(residual.all(|r: f64| r.abs() <= 2.0e-3));
            solver.last_iterations
        };
        let (stopped, full) = (iterations(n), iterations(n - 1));
        assert!(stopped > 0 && stopped < full, "{stopped} of {full}");
    }

    #[test]
    fn fcg_iteration_limit_rejects_unverified_correction() {
        let a = disconnected_two_row_blocks(129, 2.0);
        let mut rhs = vec![0.0; a.pattern.n];
        rhs[0] = 1.0;
        let mut x = vec![7.0; a.pattern.n];
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            max_iters: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        let error = solver
            .factor_solve(&a, &rhs, &mut x)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("did not converge after 1 iterations"),
            "{error}"
        );
        assert!(error.contains("true relative residual"), "{error}");
        assert!(x.iter().all(|&value| value == 7.0));
    }

    /// A `side` x `side` grid of unit conductances with a small storage term.
    fn grid_system(side: usize) -> (CsrMatrix, Vec<f64>) {
        let n = side * side;
        let (mut row_ptr, mut col_idx, mut values) = (vec![0], Vec::new(), Vec::new());
        for row in 0..n {
            let (x, y) = (row % side, row / side);
            let sides = [x > 0, x + 1 < side, y > 0, y + 1 < side];
            let neighbours = sides.iter().filter(|&&there| there).count();
            col_idx.push(row);
            values.push(neighbours as f64 + 1e-6);
            for (there, col) in [(sides[1], row + 1), (sides[3], row + side)] {
                if there {
                    col_idx.push(col);
                    values.push(-1.0);
                }
            }
            row_ptr.push(col_idx.len());
        }
        let rhs = (0..n)
            .map(|row| ((row * 7919) % 101) as f64 - 50.0)
            .collect();
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        (CsrMatrix { pattern, values }, rhs)
    }

    /// `|b - A x| / |b|` from the caller's matrix, apart from anything the solver keeps.
    fn relative_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        let mut residual = b.to_vec();
        for row in 0..a.pattern.n {
            for k in a.pattern.row_ptr[row]..a.pattern.row_ptr[row + 1] {
                let (col, value) = (a.pattern.col_idx[k], a.values[k]);
                residual[row] -= value * x[col];
                if col != row {
                    residual[col] -= value * x[row];
                }
            }
        }
        let norm = |v: &[f64]| v.iter().map(|value| value * value).sum::<f64>().sqrt();
        norm(&residual) / norm(b)
    }

    #[test]
    fn the_coarse_factor_skips_only_exact_zeros() {
        let (matrix, rhs) = grid_system(12);
        let a = SymCsr::from_upper(&matrix).unwrap();
        let chol = DenseCholesky::from_sym_csr(&a).unwrap();
        let n = a.n;
        assert!((0..n).any(|i| chol.first[i] > 0 && chol.first[i] < i));
        // The plain algorithm over every column.
        let mut l = vec![0.0f64; n * n];
        for j in 0..n {
            for i in j..n {
                let mut sum = chol.a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                l[i * n + j] = if i == j {
                    sum.sqrt()
                } else {
                    sum * (1.0 / l[j * n + j])
                };
            }
        }
        assert!(
            chol.l
                .iter()
                .zip(&l)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut x = vec![0.0; n];
        chol.solve(&rhs, &mut x);
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let sum = (0..i).fold(rhs[i], |sum, k| sum - l[i * n + k] * y[k]);
            y[i] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let sum = (i + 1..n).fold(y[i], |sum, k| sum - l[k * n + i] * y[k]);
            y[i] = sum / l[i * n + i];
        }
        assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// A row stop below round-off: the recurrence residual falls under it while that of the iterate
    /// cannot. Such a solve must run on and end as not converged, and one that succeeds must meet
    /// the tolerance or the row limits in the residual it reports.
    #[test]
    fn a_row_stop_is_never_met_by_the_recurrence_alone() {
        const TOL: f64 = 1e-15;
        let (mut met, mut missed) = (0, 0);
        for side in [24, 32, 64] {
            let (mut a, rhs) = grid_system(side);
            for row in 0..a.pattern.n {
                a.values[a.pattern.row_ptr[row]] += -1e-6 + 1e-10;
            }
            let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
            for limit in [1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10] {
                let mut solver = AmgSpdSolver::with_options(AmgOptions {
                    tol: TOL,
                    max_iters: 150,
                    ..AmgOptions::default()
                });
                solver.stop_at_row_residuals(std::iter::repeat_n(1.0, rhs.len()), limit);
                solver.analyze(&a.pattern).unwrap();
                let mut x = vec![7.0; rhs.len()];
                match solver.factor_solve(&a, &rhs, &mut x) {
                    Ok(()) => {
                        met += 1;
                        // Rows within the limit leave a norm of at most `side * limit`.
                        let norm = solver.last_relative_residual() * b_norm;
                        let most = (side as f64 * limit).max(TOL * b_norm) * (1.0 + 1e-12);
                        assert!(norm <= most, "{side}, {limit}: {norm:e} above {most:e}");
                    }
                    Err(error) => {
                        missed += 1;
                        assert!(error.to_string().contains("did not converge"), "{error}");
                        assert!(x.iter().all(|&value| value == 7.0), "{side}, {limit}");
                    }
                }
            }
        }
        assert!(met > 0 && missed > 0, "{met} met, {missed} missed");
    }

    /// The solver's contract: `Ok` means the solution meets the tolerance in the caller's own
    /// system, and anything else is an error that leaves `x` alone. Below round-off the
    /// recurrence residual of FCG still falls under the tolerance while the true one does not,
    /// which must not pass for convergence.
    #[test]
    fn non_convergence_is_never_reported_as_success() {
        // A dense direct solve, one below the colouring size and one above it.
        for side in [6, 40, 90] {
            let (a, rhs) = grid_system(side);
            let mut failures = 0;
            for (tol, max_iters) in [(1e-6, 200), (1e-10, 200), (1e-10, 2), (1e-18, 200)] {
                let mut solver = AmgSpdSolver::with_options(AmgOptions {
                    tol,
                    max_iters,
                    ..AmgOptions::default()
                });
                solver.analyze(&a.pattern).unwrap();
                let mut x = vec![7.0; a.pattern.n];
                match solver.factor_solve(&a, &rhs, &mut x) {
                    Ok(()) => {
                        let residual = relative_residual(&a, &x, &rhs);
                        // Two sums of the same residual differ by round-off.
                        assert!(residual <= tol + 1e-14, "{side}, {tol}: {residual}");
                    }
                    Err(error) => {
                        failures += 1;
                        assert!(error.to_string().contains("did not converge"), "{error}");
                        assert!(x.iter().all(|&value| value == 7.0), "{side}, {tol}");
                    }
                }
            }
            // Two iterations are too few for the iterative solver, and nothing reaches 1e-18.
            assert_eq!(failures, if side == 6 { 1 } else { 2 }, "{side}");
        }
    }

    #[test]
    fn fcg_breakdown_rejects_unverified_correction() {
        let a = disconnected_two_row_blocks(129, 2.0);
        let mut rhs = vec![0.0; a.pattern.n];
        rhs[0] = 1.0;
        let mut x = vec![7.0; a.pattern.n];
        let mut hierarchy = Hierarchy::build(&a, AmgOptions::default()).unwrap();
        // Force zero curvature after construction while keeping the residual finite.
        hierarchy.levels[0].a.diag.fill(0.0);
        hierarchy.levels[0].a.off_val.fill(0.0);
        let error = hierarchy
            .solve_fcg(&rhs, &mut x, 1e-10, 100, None, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("breakdown after 1 iterations"), "{error}");
        assert!(
            error.contains("true relative residual 1.000000e0"),
            "{error}"
        );
        assert!(x.iter().all(|&value| value == 7.0));
    }

    #[test]
    fn galerkin_edges_use_one_sum_and_prune_for_both_directions() {
        // The canonical traversal adds large, -large, then 1. The reverse traversal
        // would add large, 1, then -large and lose the unit contribution.
        let large = (1u64 << 54) as f64;
        let d = 4.0 * large;
        let matrix = CsrMatrix {
            pattern: CsrPattern {
                n: 6,
                row_ptr: vec![0, 2, 4, 6, 7, 8, 9],
                col_idx: vec![0, 3, 1, 5, 2, 4, 3, 4, 5],
            },
            values: vec![d, large, d, -large, d, 1.0, d, d, d],
        };
        let fine = SymCsr::from_upper(&matrix).unwrap();
        let coarse = galerkin_coarsen(&fine, &[0, 0, 0, 1, 1, 1], 2).unwrap();
        assert_eq!(coarse.row_ptr, [0, 1, 2]);
        assert_eq!(coarse.col_idx, [1, 0]);
        assert_eq!(coarse.off_val, [1.0, 1.0]);
        let (_, _, colors) = greedy_color(&coarse);
        assert_eq!(colors, [0, 1, 2]);

        let pruned = galerkin_coarsen(&fine, &[1, 1, 1, 0, 0, 0], 2).unwrap();
        assert_eq!(pruned.row_ptr, [0, 0, 0]);
        assert!(pruned.col_idx.is_empty());
        assert!(pruned.off_val.is_empty());
    }

    #[test]
    fn sweep_workers_abort_before_the_barrier_on_partial_startup() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entered = AtomicUsize::new(0);
        let started = run_sweep_workers(
            3,
            |tid| tid != 1,
            |_, barrier| {
                entered.fetch_add(1, Ordering::Relaxed);
                barrier.wait();
            },
        );
        assert!(!started);
        assert_eq!(entered.load(Ordering::Relaxed), 0);

        assert!(run_sweep_workers(
            3,
            |_| true,
            |_, barrier| {
                entered.fetch_add(1, Ordering::Relaxed);
                barrier.wait();
            }
        ));
        assert_eq!(entered.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn fine_dense_refresh_copies_the_requested_diagonal() {
        let mut a = CsrMatrix {
            pattern: CsrPattern {
                n: 1,
                row_ptr: vec![0, 1],
                col_idx: vec![0],
            },
            values: vec![(1u64 << 54) as f64],
        };
        let mut solver = AmgSpdSolver::default();
        let mut x = [0.0];
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        a.values[0] = 3.0;
        solver.factor_solve(&a, &[1.0], &mut x).unwrap();
        let dense = solver
            .hierarchy
            .as_ref()
            .unwrap()
            .coarsest
            .as_ref()
            .unwrap();
        assert_eq!(dense.a[0], 3.0);
        assert!((x[0] - 1.0 / 3.0).abs() < f64::EPSILON);
        assert_eq!(solver.diag_refreshes(), 1);
    }

    #[test]
    fn dense_cholesky_refuses_indefinite_coarse_matrix_on_setup_and_refresh() {
        let valid = SymCsr::from_upper(&disconnected_two_row_blocks(1, 2.0)).unwrap();
        let indefinite = SymCsr::from_upper(&disconnected_two_row_blocks(1, 0.5)).unwrap();

        // Both diagonal entries are positive, but the second Schur pivot is negative.
        assert!(matches!(
            DenseCholesky::from_sym_csr(&indefinite),
            Err(SolverError::ZeroPivot { row: 1 })
        ));

        let mut factor = DenseCholesky::from_sym_csr(&valid).unwrap();
        assert!(matches!(
            factor.set_diagonal_and_factorize(&indefinite.diag),
            Err(SolverError::ZeroPivot { row: 1 })
        ));
    }

    #[test]
    fn kcycle_distinguishes_finite_fallback_from_arithmetic_breakdown() {
        assert!(matches!(kcycle_first_scale(1, 0.0, 0.0), Ok(None)));
        assert!(matches!(
            kcycle_first_scale(1, f64::NAN, 0.0),
            Err(SolverError::Backend(message)) if message.contains("first direction dot product")
        ));
        assert!(matches!(
            kcycle_first_scale(1, 0.5, f64::MAX),
            Err(SolverError::Backend(message)) if message.contains("first direction scale")
        ));
        assert!(matches!(
            kcycle_correction(1, 2.0, 1.0, 2.0, 2.0, 1.0),
            Ok(KCycleCorrection::FiniteFallback(scale)) if scale == 0.5
        ));
        assert!(matches!(
            kcycle_correction(1, 4.0, 2.0, 0.0, 2.0, 1.0),
            Ok(KCycleCorrection::Pair { first, second }) if first == 0.5 && second == 0.5
        ));
        assert!(matches!(
            kcycle_correction(1, 2.0, 1.0, f64::MAX, 2.0, 1.0),
            Err(SolverError::Backend(message)) if message.contains("second direction denominator")
        ));
    }

    #[test]
    fn rejected_diagonal_refresh_rebuilds_a_valid_matrix() {
        let mut a = disconnected_two_row_blocks(1, (1u64 << 56) as f64);
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            coarsest_size: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        assert!(solver.num_levels() > 1);
        a.values[0] = 2.0;
        a.values[2] = 2.0;
        let mut x = [0.0; 2];
        solver.factor_solve(&a, &[1.0, 0.0], &mut x).unwrap();
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!((x[0] - 2.0 / 3.0).abs() < 1e-10);
        assert!((x[1] - 1.0 / 3.0).abs() < 1e-10);
    }

    fn shifted_four_row_chain(diagonal_shift: f64) -> CsrMatrix {
        CsrMatrix {
            pattern: CsrPattern {
                n: 4,
                row_ptr: vec![0, 2, 4, 6, 7],
                col_idx: vec![0, 1, 1, 2, 2, 3, 3],
            },
            values: vec![
                2.0 + diagonal_shift,
                -2.0,
                3.0 + diagonal_shift,
                -1.0,
                3.0 + diagonal_shift,
                -2.0,
                2.0 + diagonal_shift,
            ],
        }
    }

    #[test]
    fn coarse_refresh_pivot_rebuilds_positive_definite_input_once() {
        // The fine Laplacian gains a small positive diagonal shift. Computing deltas
        // from the old large shift rounds this small term away, so the cached two-row
        // Galerkin matrix has a zero pivot. Fresh Galerkin assembly preserves it.
        let old = shifted_four_row_chain((1_u64 << 20) as f64);
        let updated = shifted_four_row_chain(2_f64.powi(-40));
        let options = AmgOptions {
            coarsest_size: 2,
            ..AmgOptions::default()
        };
        let mut probe = Hierarchy::build(&old, options).unwrap();
        assert!(matches!(
            probe.refresh_diagonals(&updated),
            Err(DiagRefreshError::CoarsePivot)
        ));

        let mut solver = AmgSpdSolver::with_options(options);
        solver.analyze(&old.pattern).unwrap();
        solver.factor(&old).unwrap();
        let mut x = [0.0; 4];
        solver
            .factor_solve(&updated, &[1.0, -1.0, 1.0, -1.0], &mut x)
            .unwrap();
        assert_eq!(solver.full_build_attempts, 2);
        assert_eq!(solver.refresh_pivot_rebuilds, 1);
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!(solver.last_relative_residual() <= options.tol);
    }

    #[test]
    fn coarse_refresh_pivot_rejects_indefinite_input_after_one_rebuild() {
        // The negative shift makes the fine matrix indefinite along the constant
        // vector. The refresh loses that shift and the fresh Galerkin pivot is negative.
        let old = shifted_four_row_chain((1_u64 << 20) as f64);
        let updated = shifted_four_row_chain(-2_f64.powi(-40));
        let options = AmgOptions {
            coarsest_size: 2,
            ..AmgOptions::default()
        };
        let mut probe = Hierarchy::build(&old, options).unwrap();
        assert!(matches!(
            probe.refresh_diagonals(&updated),
            Err(DiagRefreshError::CoarsePivot)
        ));

        let mut solver = AmgSpdSolver::with_options(options);
        solver.analyze(&old.pattern).unwrap();
        solver.factor(&old).unwrap();
        let mut x = [7.0; 4];
        assert_eq!(
            solver.factor_solve(&updated, &[1.0, -1.0, 1.0, -1.0], &mut x),
            Err(SolverError::ZeroPivot { row: 1 })
        );
        assert_eq!(solver.full_build_attempts, 2);
        assert_eq!(solver.refresh_pivot_rebuilds, 1);
        assert_eq!(x, [7.0; 4]);
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!(!solver.factored);
        assert!(solver.hierarchy.is_none());
        assert!(solver.last_values.is_empty());
    }

    #[test]
    fn failed_refresh_and_rebuild_leave_solver_unfactored() {
        let mut a = disconnected_two_row_blocks(1, 2.0);
        let mut solver = AmgSpdSolver::default();
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        a.values[2] = 0.0;
        assert!(matches!(
            solver.factor(&a),
            Err(SolverError::ZeroPivot { row: 1 })
        ));
        assert!(!solver.factored);
        assert!(solver.hierarchy.is_none());
        assert!(solver.last_values.is_empty());
        assert!(matches!(
            solver.solve(&[1.0, 0.0], &mut [0.0; 2]),
            Err(SolverError::OutOfOrder(_))
        ));
    }

    #[test]
    fn dense_direct_solve_rejects_inaccurate_finite_correction() {
        let mut a = disconnected_two_row_blocks(1, 1e10 + 1.0);
        a.values[1] = -1e10;
        let mut solver = AmgSpdSolver::default();
        let mut x = [7.0, 9.0];
        solver.analyze(&a.pattern).unwrap();
        let error = solver
            .factor_solve(&a, &[1.0, 0.0], &mut x)
            .unwrap_err()
            .to_string();
        assert!(error.contains("true relative residual"), "{error}");
        assert_eq!(x, [7.0, 9.0]);
    }

    #[test]
    fn dense_direct_solve_reports_measured_relative_residual() {
        let a = disconnected_two_row_blocks(1, 5.0);
        let rhs = [1.0, 0.0];
        let mut solver = AmgSpdSolver::default();
        let mut x = [0.0; 2];
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &rhs, &mut x).unwrap();
        let residual = rel_residual(&a, &x, &rhs);
        assert!(residual > 0.0);
        assert_eq!(solver.last_relative_residual(), residual);
    }

    #[test]
    fn positive_coarse_diagonal_cancellation_rebuilds() {
        let mut a = disconnected_two_row_blocks(1, (1u64 << 56) as f64);
        let options = AmgOptions {
            coarsest_size: 1,
            ..AmgOptions::default()
        };
        let mut solver = AmgSpdSolver::with_options(options);
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        assert!(solver.num_levels() > 1);
        a.values[0] = 5.0;
        a.values[2] = 5.0;
        let rhs = [1.0, 0.0];
        let mut x = [0.0; 2];
        solver.factor_solve(&a, &rhs, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 0);

        let mut fresh = AmgSpdSolver::with_options(options);
        fresh.analyze(&a.pattern).unwrap();
        let mut expected = [0.0; 2];
        fresh.factor_solve(&a, &rhs, &mut expected).unwrap();
        assert_eq!(x.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(solver.last_iterations(), fresh.last_iterations());

        let mut ordinary = AmgSpdSolver::with_options(options);
        a.values[0] = 4.0;
        a.values[2] = 4.0;
        ordinary.analyze(&a.pattern).unwrap();
        ordinary.factor(&a).unwrap();
        a.values[0] = 5.0;
        a.values[2] = 5.0;
        ordinary.factor_solve(&a, &rhs, &mut x).unwrap();
        assert_eq!(ordinary.full_builds(), 1);
        assert_eq!(ordinary.diag_refreshes(), 1);
        assert_eq!(x.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn invalid_convergence_options_fail_before_factor_or_solve() {
        let a = disconnected_two_row_blocks(1, 5.0);
        for coarsest_size in [1, 256] {
            for (tol, max_iters, field) in [
                (f64::NAN, 100, "tol"),
                (f64::INFINITY, 100, "tol"),
                (0.0, 100, "tol"),
                (-1e-10, 100, "tol"),
                (1e-10, 0, "max_iters"),
            ] {
                let mut solver = AmgSpdSolver::with_options(AmgOptions {
                    tol,
                    max_iters,
                    coarsest_size,
                    ..AmgOptions::default()
                });
                solver.analyze(&a.pattern).unwrap();
                let mut x = [7.0, 9.0];
                let error = solver
                    .factor_solve(&a, &[1.0, 0.0], &mut x)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(field), "{error}");
                assert_eq!(x, [7.0, 9.0]);
                assert!(!solver.factored);
                assert_eq!(solver.full_builds(), 0);
            }
        }
    }

    #[test]
    fn round3_fcg_extreme_norms_verify_before_returning_a_correction() {
        let a = disconnected_two_row_blocks(1, 5.0);
        let options = AmgOptions {
            coarsest_size: 1,
            ..AmgOptions::default()
        };
        let mut solver = AmgSpdSolver::with_options(options);
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        assert!(solver.num_levels() > 1);

        for magnitude in [1e-170, 1e-150, 1e200] {
            let rhs = [magnitude, 0.0];
            let hierarchy = solver.hierarchy.as_mut().unwrap();
            hierarchy.fcg.x_perm.fill(0.0);
            assert_eq!(hierarchy.true_residual_norm(&rhs), magnitude);

            let mut x = [7.0, 9.0];
            match solver.solve(&rhs, &mut x) {
                Ok(()) => {
                    let ax = sym_upper_mul(&a, &x);
                    let measured = (rhs[0] - ax[0]).hypot(rhs[1] - ax[1]) / magnitude;
                    assert!(solver.last_iterations() > 0);
                    assert!(measured <= options.tol);
                    assert!((solver.last_relative_residual() - measured).abs() <= measured * 1e-15);
                }
                Err(error) => {
                    assert!(
                        error.to_string().contains("true relative residual"),
                        "{error}"
                    );
                    assert_eq!(x, [7.0, 9.0]);
                }
            }
        }

        // A tiny nonzero residual after using a normal-range RHS must not
        // become zero just because squaring the difference underflows.
        let hierarchy = solver.hierarchy.as_mut().unwrap();
        hierarchy.fcg.x_perm.copy_from_slice(&[1e-150, 0.0]);
        let ax = sym_upper_mul(&a, &[1e-150, 0.0]);
        let rhs = [ax[0].next_up(), ax[1]];
        assert_eq!(hierarchy.true_residual_norm(&rhs), rhs[0] - ax[0]);
    }

    #[test]
    fn round3_amg_rejects_tolerance_at_or_above_one() {
        let a = disconnected_two_row_blocks(1, 5.0);
        for tol in [1.0, 2.0] {
            for coarsest_size in [1, 256] {
                let mut solver = AmgSpdSolver::with_options(AmgOptions {
                    tol,
                    coarsest_size,
                    ..AmgOptions::default()
                });
                solver.analyze(&a.pattern).unwrap();
                let mut x = [7.0, 9.0];
                let error = solver.factor_solve(&a, &[1.0, 0.0], &mut x).unwrap_err();
                assert!(error.to_string().contains("tol"), "{error}");
                assert_eq!(x, [7.0, 9.0]);
                assert!(!solver.factored);
            }
        }
    }

    #[test]
    fn round3_coarse_cancellation_remembers_earlier_refreshes() {
        let mut a = disconnected_two_row_blocks(1, (1u64 << 56) as f64);
        let options = AmgOptions {
            coarsest_size: 1,
            ..AmgOptions::default()
        };
        let mut solver = AmgSpdSolver::with_options(options);
        solver.analyze(&a.pattern).unwrap();
        solver.factor(&a).unwrap();
        assert!(solver.num_levels() > 1);
        for diagonal in [2.2e9, 80.0, 3.0] {
            a.values[0] = diagonal;
            a.values[2] = diagonal;
            solver.factor(&a).unwrap();
        }
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 2);

        let rhs = [1.0, 0.0];
        let mut x = [0.0; 2];
        solver.solve(&rhs, &mut x).unwrap();
        let mut fresh = AmgSpdSolver::with_options(options);
        fresh.analyze(&a.pattern).unwrap();
        let mut expected = [0.0; 2];
        fresh.factor_solve(&a, &rhs, &mut expected).unwrap();
        assert_eq!(x.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(solver.last_iterations(), fresh.last_iterations());

        // Repeated small diagonal changes should reuse the same hierarchy.
        for diagonal in [4.0, 5.0].into_iter().cycle().take(64) {
            a.values[0] = diagonal;
            a.values[2] = diagonal;
            solver.factor(&a).unwrap();
        }
        assert_eq!(solver.full_builds(), 2);
        assert_eq!(solver.diag_refreshes(), 66);
    }

    #[test]
    fn round3_dense_solve_refuses_a_permuted_fine_level() {
        let a = disconnected_two_row_blocks(1, 5.0);
        let mut hierarchy = Hierarchy::build(&a, AmgOptions::default()).unwrap();
        assert!(hierarchy.coarsest.is_some());
        hierarchy.fine_inv_perm = Some(vec![1, 0]);
        let mut x = [7.0, 9.0];
        let error = hierarchy
            .solve_fcg(&[1.0, 0.0], &mut x, 1e-10, 100, None, None)
            .unwrap_err();
        assert!(error.to_string().contains("permutation"), "{error}");
        assert_eq!(x, [7.0, 9.0]);
    }

    #[test]
    fn direct_solve_refuses_non_finite_result_without_a_correction() {
        let a = CsrMatrix {
            pattern: CsrPattern {
                n: 1,
                row_ptr: vec![0, 1],
                col_idx: vec![0],
            },
            values: vec![0.25],
        };
        let mut solver = AmgSpdSolver::default();
        let mut x = [7.0];
        solver.analyze(&a.pattern).unwrap();
        let error = solver
            .factor_solve(&a, &[1e308], &mut x)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-finite solution"), "{error}");
        assert_eq!(x, [7.0]);
    }

    #[test]
    fn fcg_workspace_projects_against_all_sixteen_directions() {
        let options = AmgOptions {
            fcg_window: 16,
            ..AmgOptions::default()
        };
        let mut workspace = FcgWorkspace::new(16, options.fcg_window);
        for (i, value) in workspace.w.iter_mut().enumerate() {
            *value = (i + 1) as f64;
            workspace.d_hist[i][i] = 1.0;
            workspace.q_hist[i][i] = 1.0;
            workspace.delta_hist[i] = 1.0;
        }
        workspace.project_history(16, 16);
        // Limiting either the coefficient calculation or application to eight
        // directions would leave eight components nonzero.
        assert_eq!(workspace.w, [0.0; 16]);
    }

    struct TestRng(u64);
    impl TestRng {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn sym_upper_mul(a: &CsrMatrix, x: &[f64]) -> Vec<f64> {
        let p = &a.pattern;
        let mut y = vec![0.0; p.n];
        for i in 0..p.n {
            for k in p.row_ptr[i]..p.row_ptr[i + 1] {
                let j = p.col_idx[k];
                let v = a.values[k];
                y[i] += v * x[j];
                if j != i {
                    y[j] += v * x[i];
                }
            }
        }
        y
    }

    fn rel_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
        let ax = sym_upper_mul(a, x);
        let r_norm = ax
            .iter()
            .zip(b)
            .map(|(ai, bi)| (ai - bi) * (ai - bi))
            .sum::<f64>()
            .sqrt();
        let b_norm = b.iter().map(|bi| bi * bi).sum::<f64>().sqrt();
        r_norm / b_norm.max(1e-30)
    }

    /// 2D Poisson + mass upper-triangular SPD matrix (size `side x side`).
    pub(super) fn poisson_2d(side: usize, mass: f64) -> CsrMatrix {
        let n = side * side;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                let mut deg = 0.0;
                if r > 0 {
                    deg += 1.0;
                }
                if r + 1 < side {
                    deg += 1.0;
                }
                if c > 0 {
                    deg += 1.0;
                }
                if c + 1 < side {
                    deg += 1.0;
                }
                col_idx.push(i);
                values.push(deg + mass);
                if c + 1 < side {
                    col_idx.push(i + 1);
                    values.push(-1.0);
                }
                if r + 1 < side {
                    col_idx.push(i + side);
                    values.push(-1.0);
                }
                row_ptr.push(col_idx.len());
            }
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

    /// Synthetic high-contrast 2D DW matrix with 10^10x conductance contrast, 1000:1 sliver
    /// anisotropy, and 10% isolated dry cells.
    fn high_contrast_dw(nx: usize, ny: usize, seed: u64) -> (CsrMatrix, Vec<f64>, Vec<f64>) {
        let n = nx * ny;
        let mut rng = TestRng(seed);
        let mut is_channel = vec![false; n];
        let mut is_sliver_h = vec![false; n];
        let mut is_sliver_v = vec![false; n];
        let mut is_dry = vec![false; n];
        let mut is_fringe = vec![false; n];
        let mut cell_area = vec![2500.0f64; n];

        for y in 0..ny {
            let yn = y as f64 / ny as f64;
            for x in 0..nx {
                let xn = x as f64 / nx as f64;
                let idx = y * nx + x;
                let chan_c = 0.50 + 0.14 * (2.0 * std::f64::consts::PI * xn * 1.5).sin();
                let ch = (yn - chan_c).abs() < 0.025;
                let sh = (yn - 0.30).abs() < 0.015;
                let sv = (xn - 0.60).abs() < 0.015;
                let dry = !(0.05..=0.95).contains(&yn);
                let fringe = !dry && (!(0.12..=0.88).contains(&yn));
                is_channel[idx] = ch;
                is_sliver_h[idx] = sh;
                is_sliver_v[idx] = sv;
                is_dry[idx] = dry;
                is_fringe[idx] = fringe;

                let mut area = 2500.0 * (0.75 + 0.5 * rng.next_f64());
                if sh || sv {
                    area = 25.0 * rng.uniform(0.5, 2.0);
                }
                if ch {
                    area = 1200.0 * rng.uniform(0.8, 1.5);
                }
                if fringe {
                    area = 10.0f64.powf(rng.uniform(-3.0, 1.0));
                }
                if dry {
                    area = 2500.0;
                }
                cell_area[idx] = area;
            }
        }

        let mut diag = cell_area.clone();
        let mut upper_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for y in 0..ny {
            for x in 0..nx {
                let a = y * nx + x;
                // Horizontal edge (a, a+1)
                if x + 1 < nx {
                    let b = a + 1;
                    let w = if is_dry[a] || is_dry[b] {
                        0.0
                    } else if is_fringe[a] || is_fringe[b] {
                        10.0f64.powf(rng.uniform(-3.0, -1.0))
                    } else if is_sliver_v[a] || is_sliver_v[b] {
                        10.0f64.powf(rng.uniform(6.8, 7.8))
                    } else if is_channel[a] && is_channel[b] {
                        10.0f64.powf(rng.uniform(6.0, 7.2))
                    } else {
                        10.0f64.powf(rng.uniform(1.5, 3.5))
                    };
                    if w > 0.0 {
                        diag[a] += w;
                        diag[b] += w;
                        upper_edges[a].push((b, -w));
                    }
                }
                // Vertical edge (a, a+nx)
                if y + 1 < ny {
                    let b = a + nx;
                    let w = if is_dry[a] || is_dry[b] {
                        0.0
                    } else if is_fringe[a] || is_fringe[b] {
                        10.0f64.powf(rng.uniform(-3.0, -1.0))
                    } else if is_sliver_h[a] || is_sliver_h[b] {
                        10.0f64.powf(rng.uniform(6.8, 7.8))
                    } else if is_channel[a] && is_channel[b] {
                        10.0f64.powf(rng.uniform(6.0, 7.2))
                    } else {
                        10.0f64.powf(rng.uniform(1.5, 3.5))
                    };
                    if w > 0.0 {
                        diag[a] += w;
                        diag[b] += w;
                        upper_edges[a].push((b, -w));
                    }
                }
            }
        }

        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for i in 0..n {
            col_idx.push(i);
            values.push(diag[i]);
            upper_edges[i].sort_by_key(|e| e.0);
            for &(j, v) in &upper_edges[i] {
                col_idx.push(j);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        let mat = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        let mut x_true = vec![0.0; n];
        for y in 0..ny {
            let yn = y as f64 / ny as f64;
            for x in 0..nx {
                let xn = x as f64 / nx as f64;
                let idx = y * nx + x;
                if !is_dry[idx] {
                    x_true[idx] = 0.15
                        * (2.0 * std::f64::consts::PI * xn).sin()
                        * (std::f64::consts::PI * yn).cos()
                        + 0.05 * (rng.next_f64() - 0.5);
                }
            }
        }
        let rhs = sym_upper_mul(&mat, &x_true);
        (mat, rhs, x_true)
    }

    #[test]
    fn poisson_2d_convergence_complexity_and_diag_refresh() {
        let mut a = poisson_2d(64, 1e-3);
        let n = a.pattern.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin()).collect();
        let b = sym_upper_mul(&a, &x_true);
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        assert!(r < 1e-10, "Poisson relative residual {r:.3e} >= 1e-10");
        assert!(
            solver.operator_complexity() < 1.8,
            "operator complexity {:.3} >= 1.8",
            solver.operator_complexity()
        );
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 0);
        assert!(solver.num_levels() >= 3);

        // Inner-sweep diagonal-only update: modify diagonals only, keep off-diagonals bitwise identical.
        for i in 0..n {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 0.25 + (i % 7) as f64 * 0.1;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        let r2 = rel_residual(&a, &x, &b2);
        assert!(r2 < 1e-10, "diag-refresh relative residual {r2:.3e}");
        assert_eq!(
            solver.full_builds(),
            1,
            "must reuse hierarchy on diag-only change"
        );
        assert_eq!(solver.diag_refreshes(), 1, "must record O(N) diag refresh");
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "diag-refresh max error {max_err:.3e}");
    }

    /// Pairs of cells joined only to each other at a conductance far above their storage, beside a
    /// mesh large enough for a second pairwise pass (cells 83310 and 83311 of the 300,219-cell
    /// rain plan at 2,880 s). A chain of stiff links with little storage: its residual cannot
    /// reach 1e-10 in FP64.
    #[test]
    fn diffusion_wave_solves_accept_a_proven_correction_at_the_rounding_floor() {
        let n = 400;
        let (link, storage) = (1e12, 100.0);
        let mut row_ptr = vec![0];
        let (mut col_idx, mut values) = (Vec::new(), Vec::new());
        for i in 0..n {
            let links = f64::from(u8::from(i > 0) + u8::from(i + 1 < n));
            col_idx.push(i);
            values.push(links * link + storage);
            if i + 1 < n {
                col_idx.push(i + 1);
                values.push(-link);
            }
            row_ptr.push(col_idx.len());
        }
        let matrix = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        // The links level the surface: every correction is the mean inflow over the storage.
        let rhs: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
        let level = rhs.iter().sum::<f64>() / n as f64 / storage;
        let solve = |solver: &mut AmgSpdSolver| {
            solver.analyze(&matrix.pattern).unwrap();
            solver.factor(&matrix).unwrap();
            let mut x = vec![0.0; n];
            solver.solve(&rhs, &mut x).map(|()| x)
        };
        assert!(solve(&mut AmgSpdSolver::default()).is_err());
        let limited = |limit| {
            solve(&mut AmgSpdSolver {
                dw_depth_limit: Some(limit),
                ..AmgSpdSolver::default()
            })
        };
        let x = limited(1e-4).unwrap();
        assert!(x.iter().all(|v| (v - level).abs() <= 1e-4));
        // The certificate refuses what it cannot prove.
        assert!(limited(1e-12).is_err());
    }

    #[test]
    fn only_diffusion_wave_solves_take_the_tolerance_hint() {
        let (a, b, _) = poisson_problem(60, 1e-3);
        let residual = |mut solver: AmgSpdSolver, scales: &[f64]| {
            let mut x = vec![0.0; b.len()];
            solver.analyze(&a.pattern).unwrap();
            solver.factor(&a).unwrap();
            for &scale in scales {
                solver.hint_next_solve(false, scale);
            }
            solver.solve(&b, &mut x).unwrap();
            let hinted = solver.last_relative_residual();
            solver.solve(&b, &mut x).unwrap();
            // The hint applies to one solve.
            assert!(solver.last_relative_residual() <= 1e-10);
            hinted
        };
        let dw = || AmgSpdSolver {
            dw_depth_limit: Some(1e-6),
            ..AmgSpdSolver::default()
        };
        let loose = residual(dw(), &[1e6]);
        assert!(loose > 1e-10 && loose <= 1e-7, "{loose:.3e}");
        assert!(residual(dw(), &[1e6, f64::NAN]) <= 1e-10);
        assert!(residual(AmgSpdSolver::default(), &[1e6]) <= 1e-10);
    }

    /// Deep channel rows, each with a comb of shallow rows tied to it alone by weak links of
    /// very different size (the flooded valley of derived BaldEagle p03 from 44 h, where the
    /// coarsest grid kept 2,250 of 18,066 rows and a solve took 135 iterations). The pairwise
    /// pass alone keeps every shallow row on every level.
    #[test]
    fn rows_tied_to_a_stronger_neighbour_do_not_stop_the_coarsening() {
        let (channel, teeth) = (300, 12);
        let n = channel * (teeth + 1);
        let mut upper = vec![Vec::new(); n];
        let mut diagonal = vec![400.0 / 30.0; n];
        let mut join = |i: usize, j: usize, link: f64| {
            upper[i].push((j, -link));
            diagonal[i] += link;
            diagonal[j] += link;
        };
        for i in 0..channel {
            if i + 1 < channel {
                join(i, i + 1, 1e8);
            }
            for tooth in 0..teeth {
                join(
                    i,
                    channel + i * teeth + tooth,
                    10f64.powi(2 + (tooth % 4) as i32),
                );
            }
        }
        let mut pattern = CsrPattern {
            n,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let mut values = Vec::new();
        for (i, row) in upper.into_iter().enumerate() {
            pattern.col_idx.push(i);
            values.push(diagonal[i]);
            for (j, value) in row {
                pattern.col_idx.push(j);
                values.push(value);
            }
            pattern.row_ptr.push(values.len());
        }
        let matrix = CsrMatrix { pattern, values };
        let hierarchy = Hierarchy::build(&matrix, AmgOptions::default()).unwrap();
        assert!(hierarchy.coarsest.is_some());
        let rows: Vec<usize> = hierarchy.levels.iter().map(|level| level.a.n).collect();
        assert!(
            rows.windows(2).all(|pair| 2 * pair[1] < pair[0]),
            "{rows:?}"
        );
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin()).collect();
        let b = sym_upper_mul(&matrix, &x_true);
        let mut solver = AmgSpdSolver::default();
        solver.analyze(&matrix.pattern).unwrap();
        let mut x = vec![0.0; n];
        solver.factor_solve(&matrix, &b, &mut x).unwrap();
        assert!(
            solver.last_iterations() <= 30,
            "{}",
            solver.last_iterations()
        );
        let worst = x.iter().zip(&x_true).map(|(x, t)| (x - t).abs());
        assert!(worst.fold(0.0, f64::max) < 1e-6);
    }

    #[test]
    fn isolated_strong_pairs_keep_their_coarse_row() {
        let mut a = poisson_2d(48, 1e-2);
        let mesh = a.pattern.n;
        for pair in 0..12 {
            let i = a.pattern.n;
            let conductance = 10.0f64.powi(3 + pair % 5);
            a.pattern.col_idx.extend([i, i + 1, i + 1]);
            a.values
                .extend([conductance + 400.0, -conductance, conductance + 370.0]);
            a.pattern
                .row_ptr
                .extend([a.values.len() - 1, a.values.len()]);
            a.pattern.n += 2;
        }
        let n = a.pattern.n;
        let x_true: Vec<f64> = (0..n)
            .map(|i| {
                if i < mesh {
                    ((i as f64) * 0.013).sin()
                } else {
                    0.42
                }
            })
            .collect();
        let b = sym_upper_mul(&a, &x_true);
        let mut x = vec![0.0; n];
        for smoother in [AmgSmoother::SymmetricGaussSeidel, AmgSmoother::Chebyshev] {
            let mut solver = AmgSpdSolver::with_options(AmgOptions {
                max_iters: 60,
                smoother,
                ..AmgOptions::default()
            });
            solver.analyze(&a.pattern).unwrap();
            solver.factor_solve(&a, &b, &mut x).unwrap();
            let error = x
                .iter()
                .zip(&x_true)
                .map(|(x, t)| (x - t).abs())
                .fold(0.0, f64::max);
            assert!(error < 1e-6, "{smoother:?}: {error:.3e}");
        }
    }

    #[test]
    fn high_contrast_1e10_and_dry_cells_converges() {
        let (mut a, b, x_true) = high_contrast_dw(80, 64, 42);
        let n = a.pattern.n;
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-10,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(
            r < 1e-10,
            "1e10-contrast relative residual {r:.3e} (iters={})",
            solver.last_iterations()
        );
        assert!(
            solver.operator_complexity() < 1.8,
            "operator complexity {:.3} >= 1.8",
            solver.operator_complexity()
        );
        assert!(
            max_err < 1e-4,
            "1e10-contrast solution max error {max_err:.3e} ft"
        );

        // Verify diagonal-only refresh on the high-contrast matrix as well.
        for i in (0..n).step_by(20) {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 500.0;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 1);
        let r2 = rel_residual(&a, &x, &b2);
        assert!(r2 < 1e-10, "1e10-contrast diag-refresh residual {r2:.3e}");
    }

    #[test]
    fn multithreaded_colored_sgs_matches_exact_solution() {
        // Large enough to exceed the default parallel threshold of either build (65,536 rows
        // without `amg-parallel`) and exercise fused colored parallel SGS + SpMV.
        let side = 260; // 67,600 cells
        let a = poisson_2d(side, 0.5);
        let n = a.pattern.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.007).cos()).collect();
        let b = sym_upper_mul(&a, &x_true);
        let mut x = vec![0.0; n];

        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-10,
            max_iters: 100,
            threads: 4,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();

        let r = rel_residual(&a, &x, &b);
        assert!(r < 1e-10, "parallel AMG relative residual {r:.3e}");
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(xi, ti)| (xi - ti).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "parallel AMG max error {max_err:.3e}");
    }

    fn poisson_problem(side: usize, mass: f64) -> (CsrMatrix, Vec<f64>, Vec<f64>) {
        let a = poisson_2d(side, mass);
        let x_true: Vec<f64> = (0..a.pattern.n)
            .map(|i| ((i as f64) * 0.011).cos() + 0.3 * ((i as f64) * 0.0031).sin())
            .collect();
        let b = sym_upper_mul(&a, &x_true);
        (a, b, x_true)
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn smoother_and_flag_values_parse() {
        assert_eq!(
            AmgSmoother::parse("sgs"),
            Some(AmgSmoother::SymmetricGaussSeidel)
        );
        assert_eq!(
            AmgSmoother::parse(" Chebyshev "),
            Some(AmgSmoother::Chebyshev)
        );
        assert_eq!(AmgSmoother::parse("jacobi"), None);
        assert_eq!(AmgSmoother::Chebyshev.name(), "chebyshev");
        assert_eq!(parse_flag("1"), Some(true));
        assert_eq!(parse_flag("off"), Some(false));
        assert_eq!(parse_flag("2"), None);
        let defaults = AmgOptions::default();
        assert_eq!(defaults.smoother, AmgSmoother::SymmetricGaussSeidel);
        assert!(!defaults.v_fp32);
        assert_eq!(defaults.par_min_n, DEFAULT_PAR_MIN_N);
        let fp32 = AmgOptions {
            v_fp32: true,
            ..defaults
        };
        assert_eq!(fp32.effective_smoother(), AmgSmoother::Chebyshev);
    }

    #[test]
    fn chunks_cover_every_row_once_and_sums_are_stable() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for (threads, n) in [(1, 7), (4, 3), (4, 1000), (8, 8), (3, 10_001)] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for_chunks(
                Par { threads, min_n: 0 },
                n,
                |width| (0..n).step_by(width),
                |start, lo, hi| {
                    assert_eq!(start, lo);
                    for hit in &hits[lo..hi] {
                        hit.fetch_add(1, Ordering::Relaxed);
                    }
                },
            );
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "{threads} {n}"
            );
        }
        for_chunks(
            Par {
                threads: 4,
                min_n: 0,
            },
            0,
            |_| std::iter::empty::<()>(),
            |_, _, _| panic!("no rows"),
        );

        let a: Vec<f64> = (0..50_000).map(|i| 1.0 + (i % 17) as f64 * 0.125).collect();
        let b: Vec<f64> = (0..50_000).map(|i| 2.0 - (i % 5) as f64 * 0.25).collect();
        let seq = par_dot(Par::SEQ, &a, &b);
        let par = Par {
            threads: 4,
            min_n: 0,
        };
        let first = par_dot(par, &a, &b);
        assert!((first - seq).abs() <= 1e-12 * seq.abs());
        assert_eq!(first.to_bits(), par_dot(par, &a, &b).to_bits());
    }

    #[test]
    fn parallel_spmv_and_residual_match_sequential_bitwise() {
        let (a, b, x_true) = poisson_problem(48, 0.2);
        let fine = SymCsr::from_upper(&a).unwrap();
        let n = fine.n;
        let (mut y_seq, mut y_par) = (vec![0.0; n], vec![0.0; n]);
        let par = Par {
            threads: 5,
            min_n: 0,
        };
        fine.spmv(&x_true, &mut y_seq, Par::SEQ);
        fine.spmv(&x_true, &mut y_par, par);
        assert_eq!(y_seq.map_bits(), y_par.map_bits());
        let (mut r_seq, mut r_par) = (vec![0.0; n], vec![0.0; n]);
        fine.residual(&b, &x_true, &mut r_seq, Par::SEQ);
        fine.residual(&b, &x_true, &mut r_par, par);
        assert_eq!(r_seq.map_bits(), r_par.map_bits());
    }

    trait MapBits {
        fn map_bits(&self) -> Vec<u64>;
    }
    impl MapBits for Vec<f64> {
        fn map_bits(&self) -> Vec<u64> {
            self.iter().map(|v| v.to_bits()).collect()
        }
    }

    #[test]
    fn chebyshev_smoother_converges_and_refreshes_its_scaling() {
        let (mut a, b, x_true) = poisson_problem(64, 1e-3);
        let n = a.pattern.n;
        let mut x = vec![0.0; n];
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            smoother: AmgSmoother::Chebyshev,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();
        assert!(rel_residual(&a, &x, &b) < 1e-10);
        assert!(max_abs_diff(&x, &x_true) < 1e-7);
        assert!(solver.num_levels() >= 3);
        assert!(
            solver.last_iterations() <= 60,
            "Chebyshev needed {} iterations",
            solver.last_iterations()
        );

        for i in 0..n {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 0.25 + (i % 7) as f64 * 0.1;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        assert_eq!(solver.full_builds(), 1);
        assert_eq!(solver.diag_refreshes(), 1);
        assert!(rel_residual(&a, &x, &b2) < 1e-10);
        // The refreshed hierarchy must scale rows by the new diagonals.
        let h = solver.hierarchy.as_ref().unwrap();
        for level in &h.levels {
            for ((&scale, &diag), &off) in
                level.l1_inv.iter().zip(&level.a.diag).zip(&level.off_abs)
            {
                let expected = 1.0 / (diag + off);
                assert_eq!(scale.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn parallel_chebyshev_and_low_threshold_sgs_converge() {
        let (a, b, x_true) = poisson_problem(72, 1e-2);
        let n = a.pattern.n;
        for smoother in [AmgSmoother::Chebyshev, AmgSmoother::SymmetricGaussSeidel] {
            let mut x = vec![0.0; n];
            let mut solver = AmgSpdSolver::with_options(AmgOptions {
                tol: 1e-11,
                threads: 4,
                par_min_n: 512,
                smoother,
                ..AmgOptions::default()
            });
            solver.analyze(&a.pattern).unwrap();
            solver.factor_solve(&a, &b, &mut x).unwrap();
            assert!(rel_residual(&a, &x, &b) < 1e-10, "{smoother:?}");
            assert!(max_abs_diff(&x, &x_true) < 1e-7, "{smoother:?}");
        }
    }

    #[test]
    fn fp32_cycle_inside_fp64_fcg_reaches_the_fp64_tolerance() {
        let (mut a, b, x_true) = poisson_problem(64, 1e-3);
        let n = a.pattern.n;
        let before = run_stats();
        let mut x = vec![0.0; n];
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            v_fp32: true,
            ..AmgOptions::default()
        });
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(&a, &b, &mut x).unwrap();
        assert!(solver.hierarchy.as_ref().unwrap().mp.is_some());
        assert!(rel_residual(&a, &x, &b) < 1e-10);
        assert!(max_abs_diff(&x, &x_true) < 1e-7);
        assert!(run_stats().fp32_cycles > before.fp32_cycles);
        assert!(
            solver.last_iterations() <= 80,
            "{}",
            solver.last_iterations()
        );

        // A diagonal-only refresh must update the FP32 copy.
        for i in 0..n {
            let d_slot = a.pattern.row_ptr[i];
            a.values[d_slot] += 0.5 + (i % 5) as f64 * 0.2;
        }
        let b2 = sym_upper_mul(&a, &x_true);
        solver.factor_solve(&a, &b2, &mut x).unwrap();
        assert_eq!(solver.diag_refreshes(), 1);
        assert!(rel_residual(&a, &x, &b2) < 1e-10);
        let h = solver.hierarchy.as_ref().unwrap();
        let mp = h.mp.as_ref().unwrap();
        for (mp_level, level) in mp.levels.iter().zip(&h.levels) {
            for (&d32, &d64) in mp_level.diag.iter().zip(&level.a.diag) {
                assert_eq!(d32, d64 as f32);
            }
        }

        let mut x_par = vec![0.0; n];
        let mut parallel = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-11,
            v_fp32: true,
            threads: 4,
            par_min_n: 256,
            ..AmgOptions::default()
        });
        parallel.analyze(&a.pattern).unwrap();
        parallel.factor_solve(&a, &b2, &mut x_par).unwrap();
        assert!(rel_residual(&a, &x_par, &b2) < 1e-10);
    }

    #[test]
    fn chebyshev_and_fp32_converge_on_the_high_contrast_dry_cell_matrix() {
        let (a, b, x_true) = high_contrast_dw(80, 64, 42);
        let n = a.pattern.n;
        for (smoother, v_fp32) in [
            (AmgSmoother::Chebyshev, false),
            (AmgSmoother::Chebyshev, true),
        ] {
            let mut x = vec![0.0; n];
            let mut solver = AmgSpdSolver::with_options(AmgOptions {
                tol: 1e-11,
                max_iters: 400,
                smoother,
                v_fp32,
                ..AmgOptions::default()
            });
            solver.analyze(&a.pattern).unwrap();
            solver.factor_solve(&a, &b, &mut x).unwrap();
            let r = rel_residual(&a, &x, &b);
            assert!(
                r < 1e-10,
                "v_fp32={v_fp32}: residual {r:.3e} after {} iterations",
                solver.last_iterations()
            );
            assert!(max_abs_diff(&x, &x_true) < 1e-3, "v_fp32={v_fp32}");
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    fn agrees_with_faer_spd_to_1e_8() {
        // Scrambled perturbed 2D SPD grid + high-contrast DW matrix compared directly against FaerSpdSolver.
        let (a, b, _) = high_contrast_dw(48, 48, 77);
        let n = a.pattern.n;

        let mut x_faer = vec![0.0; n];
        let mut faer = crate::faer_spd::FaerSpdSolver::default();
        faer.analyze(&a.pattern).unwrap();
        faer.factor_solve(&a, &b, &mut x_faer).unwrap();

        let mut x_amg = vec![0.0; n];
        let mut amg = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-12,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        amg.analyze(&a.pattern).unwrap();
        amg.factor_solve(&a, &b, &mut x_amg).unwrap();

        let max_diff = x_amg
            .iter()
            .zip(&x_faer)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-8,
            "max|x_amg - x_faer| = {max_diff:.3e} >= 1e-8 (iters={}, rel_res={:.3e})",
            amg.last_iterations(),
            amg.last_relative_residual(),
        );
    }

    #[test]
    fn rejects_non_positive_diagonal_and_out_of_order_calls() {
        let mut solver = AmgSpdSolver::default();
        let mut x = vec![0.0; 2];
        assert!(matches!(
            solver.solve(&[1.0, 1.0], &mut x),
            Err(SolverError::OutOfOrder(_))
        ));
        let bad = CsrMatrix {
            pattern: CsrPattern {
                n: 2,
                row_ptr: vec![0, 1, 2],
                col_idx: vec![0, 1],
            },
            values: vec![2.0, -1.0],
        };
        solver.analyze(&bad.pattern).unwrap();
        assert_eq!(solver.factor(&bad), Err(SolverError::ZeroPivot { row: 1 }));
    }
}
