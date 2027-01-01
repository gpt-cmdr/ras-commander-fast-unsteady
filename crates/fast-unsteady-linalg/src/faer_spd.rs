//! Sparse Cholesky for SPD systems stored as upper-triangular CSR (Q1D and 2D engines).
//!
//! faer comes from `faer-fast` 0.24.401 on crates.io, a fork of faer 0.24.4 that adds the
//! pre-permuted numeric plan. Options, read once from the environment ([`FaerOptions`]):
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_FAER_DIRECT` | on | u32 indices and the fork's pre-permuted numeric plan (`llt_numeric_plan`): each refactorization gathers the values into the permuted structure built once at analysis, instead of permuting the matrix again. Bitwise identical factors. `0` restores the usize path that permutes on every factorization. |
//! | `FAST_UNSTEADY_FAER_SUPERNODAL` | `auto` | faer's simplicial/supernodal choice: `auto` (faer's flop-ratio threshold 1.0), `simplicial`, `supernodal`, a ratio multiplier such as `0.4`, or `rows:N` (supernodal from N rows). Changes the factorization, so it is a validated-level change, not a bitwise one. |
//! | `FAST_UNSTEADY_FAER_ORDERING` | `auto` | fill-reducing ordering of the direct path: `auto` (multilevel nested dissection, `nd_order`, from 20,000 rows; faer's AMD below), `amd`, `nd` / `nd:ROWS` (nested dissection from ROWS rows), and `nd1` / `nd1:ROWS` or `nd2` / `nd2:ROWS` for nested dissection with the legacy (`NdParams::legacy`) or current (`NdParams::default`) parameters. A different ordering is a different factorization: a validated-level change, not a bitwise one. The ordering never depends on the thread count. |
//! | `FAST_UNSTEADY_FAER_ND` | unset | comma-separated overrides of the nested dissection parameters (`NdParams::with_overrides`), e.g. `v1` or `seps=3,passes=6`. |
//! | `FAST_UNSTEADY_FAER_SMALL_RHS` | off | solve through faer-fast with `set_small_rhs_fast_path(true)`, its scalar one-RHS path for supernodes of at most 16 columns, instead of this module's own one-RHS loops (supernodal factors only; last bits may differ). |
//! | `FAST_UNSTEADY_FAER_SUBTREE` | on | with more than one thread, factor and solve disjoint elimination-tree subtrees of a supernodal factor in parallel (`faer_subtree`; bitwise the serial factor and solve). `0` leaves only faer's threading of the dense kernels. |
//! | `FAST_UNSTEADY_FAER_FLUSH_SUBNORMALS` | on | run each factorization and solve with x86 subnormals flushed to zero on the threads involved (`fp_mode`). A mesh with nearly dry cells puts a few tenths of a percent subnormal entries in the factor, and the factorization then takes over twice as long. The solutions matched bit for bit in the runs checked; `0` keeps subnormal arithmetic. |
//! | `FAST_UNSTEADY_FAER_TOP_PARALLEL` | on | with subtree parallelism, also thread the dense kernels of the supernodes above the subtree cut (bitwise the serial factor; those supernodes carry most of the work of a large mesh). `0` runs them on one thread. |
//! | `FAST_UNSTEADY_FAER_ZERO_PRUNE` | on | skip the supernodes, zero 32x32 tiles, panels and update columns of a supernodal factor whose inputs are exactly zero (`faer_subtree`; no re-analysis). The factor is bitwise the unpruned one, and the solution is the same at every thread count, but the pruned solve can differ from the serial solve in the last bits (up to 3e-13 relative on the subtree test grids). `0` disables pruning. |
//! | `FAST_UNSTEADY_FAER_PAR_TOP_SOLVE` | on | thread the dense matrix-vector products of the supernodes above the subtree cut in the solve, with 32x32 tile masks, and run the elimination-tree top backsolve by parallel level sets. The partial sums are added in a different order, so the solution is not bitwise the serial solve's (the factor is unchanged). `0` keeps the serial top solve. |
//! | `FAST_UNSTEADY_FAER_COMP_SPLIT` | `oneshot` | exact connected-component splitting (`off`, `oneshot` for one-shot local-grid solves, `1`/`all` for all solves with `components >= 2` and `largest < 0.85 * coupled`). |
//! | `FAST_UNSTEADY_FAER_STRIP_DIAG` | off | strip zero-coupling (diagonal-only) rows before sparse factorization and solve them directly via `x_i = b_i / d_i` (exact algebraic reduction; optional `FAST_UNSTEADY_FAER_STRIP_HALO=N`). |
//! | `FAST_UNSTEADY_FAER_BLOCK_SPARSE` | off | column-tile block-sparse Schur GEMMs skipping exact-zero 32x32 tiles during exact Cholesky (always enabled when `FAST_UNSTEADY_FAER_TILE_IC_DELTA > 0`). |
//! | `FAST_UNSTEADY_FAER_TILE_IC_DELTA` | `0` | opt-in storage-scaled 32x32 supernodal Tile-IC drop budget (e.g. `1e-10`, `1e-6`, `0.05`, `0.10`), polished by FP64 PCG (`FAST_UNSTEADY_FAER_TILE_IC_TOL`, default `1e-10`) with automatic exact Cholesky fallback after `FAST_UNSTEADY_FAER_TILE_IC_MAX_ITERS` (default `8`). |
//! | `FAST_UNSTEADY_FAER_TOP_CHUNKED` | off | with top parallelism, apply all descendant updates of a top supernode of at least 64 columns in one parallel region split by target-column ranges, each range running serial GEMMs, instead of one threaded GEMM per descendant (one fork-join per supernode instead of per update). Same updates in the same order per entry; last bits may differ. |
//! | `FAST_UNSTEADY_FAER_SMALL_UPDATE` | `0` | with subtree parallelism, apply serial descendant updates of at most this many multiply-adds (`rows x cols x k`; `1024` measured best on the 980k-row DW system) with a direct scatter loop instead of the GEMM kernel, whose fixed call cost dominates the hundreds of thousands of tiny updates of a 2D mesh. `0` keeps the GEMM kernel; last bits may differ. |
//! | `FAST_UNSTEADY_FAER_WOODBURY` | off | Path-Woodbury Newton solves (`woodbury`): when a solve the caller marks as a later Newton iterate of the same step differs from the last factored matrix only in at most this many diagonal entries (`on` or `1` = 128), keep the factor and apply the exact low-rank update along the elimination-tree paths of those rows instead of refactoring. Exact up to rounding: the solution is refined in FP64 for at most `FAST_UNSTEADY_FAER_WOODBURY_REFINE` steps (default `2`) while its componentwise backward error exceeds `FAST_UNSTEADY_FAER_WOODBURY_REFINE_TOL` (`1e-15`). The solver refactors when the error stays above `FAST_UNSTEADY_FAER_WOODBURY_TOL` (`1e-14`; `0` = no check and no refinement) or the small solve magnifies rounding by more than `FAST_UNSTEADY_FAER_WOODBURY_AMP` (`1e8`). |
//! | `FAST_UNSTEADY_FAER_PATH_REFACTOR` | on | when a solve the caller marks as a later Newton iterate of the same step changes some entries of the last factored matrix, refactor only the supernodes that hold a changed entry and their elimination-tree ancestors, and keep the other blocks of the factor. Bitwise the full factorization, at any number of changed entries. Supernodal factors from 16,000 rows. `0` refactors the whole matrix. |
//! | `FAST_UNSTEADY_FAER_MESH_PARALLEL` | on | factor the mesh matrices of the diffusion-wave engine with the supernodal factorization over a nested dissection ordering, where faer's flop ratio picks its one-thread simplicial one: from 16,000 rows with at least 4 threads, and from 40,000 with at least 2. Below 60,000 rows at most 4 threads factor. Another factorization, so a validated-level change; the result is the same on 4 threads and on more. Setting `FAST_UNSTEADY_FAER_SUPERNODAL`, `_ORDERING` or `_PAR_MIN_ROWS` to something else also leaves the choice to those. |
//!
//! A numeric factorization never re-analyses: the symbolic analysis and numeric plan belong to
//! the sparsity pattern, so new values (a new time step `dt`, new conductances) reuse them.

pub mod oneshot;
mod pcg;
#[cfg(feature = "solver-stats")]
mod shadow;
mod woodbury;

use crate::faer_0fma;
use crate::faer_subtree::{self, FactorConfig, SubtreePlan};
use crate::fp_mode;
use crate::nd_order;
pub use crate::nd_order::NdParams;
use crate::settings;
use crate::spd_reuse::{self, Lru};
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky, simplicial, supernodal,
};
use faer::sparse::linalg::{SupernodalThreshold, SymbolicSupernodalParams};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
use std::cell::RefCell;
use std::collections::HashMap;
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
/// Smallest matrix of a diffusion-wave mesh that [`FaerOptions::for_mesh`] factors in parallel.
/// On BaldEagle p06 (18,066 rows) that saved a sixth of the run time on four threads, and one
/// thread took a third longer than with the simplicial factorization.
pub const MESH_PAR_MIN_ROWS: usize = 16_000;
/// Threads [`FaerOptions::for_mesh`] gives a factorization below [`MESH_PAR_ALL_ROWS`] rows, and
/// the fewest it needs below [`DEFAULT_PAR_MIN_ROWS`]. Eight were slower than four on BaldEagle
/// p06 and on Kalamazoo (48,124 rows).
pub const MESH_PAR_THREADS: usize = 4;
/// Smallest diffusion-wave mesh matrix factored on every thread asked for.
pub const MESH_PAR_ALL_ROWS: usize = 60_000;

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

/// Mode for exact wet connected-component splitting (`FAST_UNSTEADY_FAER_COMP_SPLIT`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompSplitMode {
    /// Disabled.
    #[default]
    Off,
    /// Only bypass full-matrix symbolic analysis in one-shot [`LinearSolver::analyze_and_factor_solve`]
    /// calls (such as local-grid corrections).
    OneShot,
    /// Split both one-shot calls and full-mesh factorizations when `components >= 2` and
    /// `largest < 0.85 * coupled`.
    All,
}

/// Guarded cross-step and within-step factor reuse via FP64 PCG with a hard iteration cap and
/// early abort fuses. Opt-in by default (`FAST_UNSTEADY_FAER_REUSE=1`): on adaptive-dt 2D
/// wetting/draining domains, localized storage-slope jumps make `L_prev` PCG net-negative vs
/// direct factorization + local nonlinear pre-collapse, while smooth/quasi-steady regimes can
/// enable it explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReuseOptions {
    /// Enable guarded factor reuse inside `factor_solve` / `factor_solve_analyzed` (default off).
    pub enabled: bool,
    /// Minimum matrix dimension for guarded reuse (smaller systems factor in ~1 ms).
    pub min_rows: usize,
    /// Maximum relative Frobenius drift `||A_new - A_ref||_F / ||A_ref||_F` for cross-step reuse.
    pub tau: f64,
    /// Maximum diagonal ratio `max(d_new/d_ref, d_ref/d_new)` for cross-step reuse.
    pub cross_rmax: f64,
    /// Maximum relative Frobenius drift when off-diagonals are unchanged (within-step Newton).
    pub within_step_tau: f64,
    /// Maximum diagonal ratio for within-step reuse when many diagonals changed.
    pub within_rmax: f64,
    /// Maximum count of cells with diagonal ratio > 2.0 for low-rank within-step reuse.
    pub within_max_gt2: usize,
    /// Apply symmetric diagonal rescaling `S = diag(sqrt(d_ref / d_new))` to the preconditioner.
    pub diag_scale: bool,
    /// Hard maximum PCG iterations before falling back to exact numeric factorization.
    pub max_iters: usize,
    /// Abort immediately after iter 1 if relative residual exceeds this threshold.
    pub abort_iter1: f64,
    /// Abort immediately after iter 2 if relative residual exceeds this threshold.
    pub abort_iter2: f64,
    /// Relative residual convergence tolerance (plain 2-norm and `D^{-1/2}`-weighted norm).
    pub tol: f64,
    /// Optional cap on consecutive reused solves per factor (`0` = unlimited).
    pub max_chain: usize,
}

impl Default for ReuseOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            min_rows: 20_000,
            tau: 0.05,
            cross_rmax: 2.0,
            within_step_tau: 0.50,
            within_rmax: 4.0,
            within_max_gt2: 64,
            diag_scale: false,
            max_iters: 4,
            abort_iter1: 0.15,
            abort_iter2: 1e-3,
            tol: 1e-10,
            max_chain: 0,
        }
    }
}

impl ReuseOptions {
    pub fn off() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    pub fn from_env() -> Self {
        let d = Self::default();
        let parse_usize = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let parse_f64 = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        Self {
            enabled: settings::switch("FAST_UNSTEADY_FAER_REUSE", d.enabled),
            min_rows: parse_usize("FAST_UNSTEADY_FAER_REUSE_MIN_ROWS", d.min_rows),
            tau: parse_f64("FAST_UNSTEADY_FAER_REUSE_TAU", d.tau),
            cross_rmax: parse_f64("FAST_UNSTEADY_FAER_REUSE_CROSS_RMAX", d.cross_rmax),
            within_step_tau: parse_f64("FAST_UNSTEADY_FAER_REUSE_WITHIN_TAU", d.within_step_tau),
            within_rmax: parse_f64("FAST_UNSTEADY_FAER_REUSE_WITHIN_RMAX", d.within_rmax),
            within_max_gt2: parse_usize("FAST_UNSTEADY_FAER_REUSE_WITHIN_GT2", d.within_max_gt2),
            diag_scale: settings::switch("FAST_UNSTEADY_FAER_REUSE_DIAG_SCALE", d.diag_scale),
            max_iters: parse_usize("FAST_UNSTEADY_FAER_REUSE_MAX_ITERS", d.max_iters).max(1),
            abort_iter1: parse_f64("FAST_UNSTEADY_FAER_REUSE_ABORT1", d.abort_iter1),
            abort_iter2: parse_f64("FAST_UNSTEADY_FAER_REUSE_ABORT2", d.abort_iter2),
            tol: parse_f64("FAST_UNSTEADY_FAER_REUSE_TOL", d.tol),
            max_chain: parse_usize("FAST_UNSTEADY_FAER_REUSE_MAX_CHAIN", d.max_chain),
        }
    }
}

/// Path-Woodbury Newton solves (`FAST_UNSTEADY_FAER_WOODBURY`; see the module table).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WoodburyOptions {
    /// Largest number of changed diagonal entries solved by the update (`0` = off).
    pub max_rank: usize,
    /// Minimum matrix dimension (smaller systems refactor in a few milliseconds).
    pub min_rows: usize,
    /// Refactor when the componentwise backward error `max_i |b - A x|_i / (|A| |x| + |b|)_i`
    /// stays above this after refinement (`0` = no check and no refinement).
    pub guard_tol: f64,
    /// Largest number of iterative-refinement steps.
    pub refine_steps: usize,
    /// Refine while the backward error is above this.
    pub refine_tol: f64,
    /// Refactor when the small solve amplifies rounding by more than this
    /// (`woodbury::PathWoodbury::amplification`).
    pub max_amplification: f64,
    /// Diagnostic (`solver-stats` builds): solve with the update, refine, then refactor anyway
    /// and print how far each solution is from a double-double reference.
    pub shadow: bool,
}

/// Rank of `FAST_UNSTEADY_FAER_WOODBURY=on`.
pub const DEFAULT_WOODBURY_RANK: usize = 128;

impl Default for WoodburyOptions {
    fn default() -> Self {
        Self {
            max_rank: 0,
            min_rows: 20_000,
            guard_tol: 1e-14,
            refine_steps: 2,
            refine_tol: 1e-15,
            max_amplification: 1e8,
            shadow: false,
        }
    }
}

/// `FAST_UNSTEADY_FAER_WOODBURY`: a switch, or the largest rank as a number.
pub(crate) fn woodbury_rank(get: settings::Env) -> Result<Option<usize>, settings::InvalidSetting> {
    settings::read(
        get,
        "FAST_UNSTEADY_FAER_WOODBURY",
        "a switch (on is a rank of 128) or the largest rank, an integer",
        |s| match settings::flag(s) {
            Some(true) => Some(DEFAULT_WOODBURY_RANK),
            Some(false) => Some(0),
            None => s.parse().ok(),
        },
    )
}

/// `FAST_UNSTEADY_FAER_COMP_SPLIT`: a switch, `oneshot` or `all`.
pub(crate) fn comp_split(
    get: settings::Env,
) -> Result<Option<CompSplitMode>, settings::InvalidSetting> {
    settings::read(
        get,
        "FAST_UNSTEADY_FAER_COMP_SPLIT",
        "off, oneshot (or partial), or all (or on)",
        |s| match s.to_ascii_lowercase().as_str() {
            "oneshot" | "partial" => Some(CompSplitMode::OneShot),
            "all" => Some(CompSplitMode::All),
            other => settings::flag(other).map(|on| {
                if on {
                    CompSplitMode::All
                } else {
                    CompSplitMode::Off
                }
            }),
        },
    )
}

impl WoodburyOptions {
    pub fn from_env() -> Self {
        let d = Self::default();
        let max_rank = settings::or_default(woodbury_rank(&settings::process_env), d.max_rank);
        let number = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        Self {
            max_rank,
            guard_tol: number("FAST_UNSTEADY_FAER_WOODBURY_TOL", d.guard_tol),
            refine_steps: std::env::var("FAST_UNSTEADY_FAER_WOODBURY_REFINE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(d.refine_steps),
            refine_tol: number("FAST_UNSTEADY_FAER_WOODBURY_REFINE_TOL", d.refine_tol),
            max_amplification: number("FAST_UNSTEADY_FAER_WOODBURY_AMP", d.max_amplification),
            shadow: spd_reuse::STATS
                && settings::switch("FAST_UNSTEADY_FAER_WOODBURY_SHADOW", d.shadow),
            ..d
        }
    }

    fn applies(&self, rows: usize) -> bool {
        self.max_rank > 0 && rows >= self.min_rows
    }
}

/// The faer backend options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaerOptions {
    pub direct: bool,
    pub supernodal: Supernodal,
    pub small_rhs: bool,
    /// Fill-reducing ordering (`Auto` uses MLND with [`Self::nd`] for `n >= 20_000`, AMD
    /// below). Applies to the
    /// direct path only (`direct`, the default); the library path (`direct = false`,
    /// `FAST_UNSTEADY_FAER_DIRECT=0`) always uses faer's default ordering.
    pub ordering: Ordering,
    /// Multilevel nested dissection parameters (`threads` is taken from [`Self::threads`]).
    pub nd: NdParams,
    /// Use tuned supernodal relaxation thresholds (`SUPERNODAL_RELAX`) for supernodal factors.
    pub tuned_relax: bool,
    /// Use the direct zero-copy-permute single-RHS solve path (`true` by default).
    pub fast_1rhs_solve: bool,
    /// Explicit thread count for opt-in parallel factorization & ND ordering (`1` = `Par::Seq`).
    pub threads: usize,
    /// Minimum matrix rows to activate multi-threaded numeric factorization when `threads > 1`.
    pub par_min_rows: usize,
    /// Elimination-tree subtree parallelism for supernodal factors when `threads > 1`.
    pub subtree: bool,
    /// With `subtree`, also thread the dense kernels of the supernodes above the cut.
    pub top_parallel: bool,
    /// With `top_parallel`, run all descendant updates of a top supernode with at least 64
    /// columns as one parallel region split by target-column ranges (serial GEMMs per
    /// range) instead of one threaded GEMM per descendant. Exact factorization: every entry
    /// receives the same updates in the same order; GEMM blocking may change the last bits.
    pub top_chunked: bool,
    /// With subtree parallelism, apply serial supernodal descendant updates of at most this
    /// many multiply-adds (`rows x cols x k`, e.g. `1024`) with a direct scatter loop instead
    /// of the GEMM kernel, whose call overhead dominates tiny updates (`0` = off; exact up
    /// to summation rounding).
    pub small_update: usize,
    /// Flush subnormal numbers to zero during each factorization and solve (`fp_mode`).
    pub flush_subnormals: bool,
    /// Strip zero-coupling (diagonal-only) rows before sparse factorization and solve them
    /// directly via `x_i = b_i / d_i` (exact algebraic reduction).
    pub strip_diag: bool,
    /// Minimum matrix dimension to activate diagonal-row stripping or component splitting.
    pub strip_min_rows: usize,
    /// Maximum coupled-row fraction `m / n` for which diagonal-row stripping activates.
    pub strip_max_frac: f64,
    /// Optional mesh-hop halo dilation around coupled rows to amortize symbolic re-analysis.
    pub strip_halo: usize,
    /// Keep all induced structural edges inside the stripped subset even when `strip_halo == 0`.
    pub strip_induced: bool,
    /// Exact zero-supernode, zero-panel, and active-column/row supernodal pruning in
    /// `faer_subtree` (zero symbolic re-analysis, exact arithmetic).
    pub zero_prune: bool,
    /// Column-tile block-sparse Schur complement GEMMs (`C -= sum_ct A[:,ct] B[:,ct]^T`) skipping
    /// exact-zero 32x32 tiles in `faer_subtree` (zero symbolic re-analysis, exact Cholesky).
    pub block_sparse: bool,
    /// Thread dense top-supernode matvecs in `SubtreePlan::solve` using 32x32 tile masks.
    pub par_top_solve: bool,
    /// Split disconnected coupled islands into independent parallel solves when
    /// `components >= 2` and `largest < 0.85 * coupled`.
    pub comp_split: CompSplitMode,
    /// Opt-in storage-scaled 32x32 supernodal Tile-IC drop budget (`0.0` = disabled; e.g.
    /// `0.05` or `0.10`), polished by FP64 PCG with automatic exact Cholesky fallback.
    pub tile_ic_delta: f64,
    /// Relative infinity-norm residual tolerance for Tile-IC FP64 PCG (default `1e-10`).
    pub tile_ic_tol: f64,
    /// Maximum FP64 PCG iterations before falling back to exact Cholesky (default `8`).
    pub tile_ic_max_iters: usize,
    /// Emit sampled component and supernodal zero-panel diagnostics (`FAST_UNSTEADY_FAER_DIAG=1`).
    pub diag: bool,
    /// Guarded cross-step and within-step factor reuse options.
    pub reuse: ReuseOptions,
    /// Path-Woodbury Newton solves.
    pub woodbury: WoodburyOptions,
    /// On a solve the caller marks as a later Newton iterate of the same step, refactor only the
    /// supernodes on the elimination-tree paths of the changed entries (bitwise the full
    /// factorization). On by default; `FAST_UNSTEADY_FAER_PATH_REFACTOR=0` turns it off.
    pub path_refactor: bool,
    /// Factor the larger diffusion-wave mesh matrices in parallel ([`Self::for_mesh`]). On by
    /// default; `FAST_UNSTEADY_FAER_MESH_PARALLEL=0` turns it off.
    pub mesh_parallel: bool,
}

/// Minimum matrix dimension of [`FaerOptions::path_refactor`].
const PATH_REFACTOR_MIN_ROWS: usize = MESH_PAR_MIN_ROWS;

impl Default for FaerOptions {
    fn default() -> Self {
        Self {
            direct: true,
            supernodal: Supernodal::Auto,
            small_rhs: false,
            ordering: Ordering::Auto,
            nd: NdParams::default(),
            tuned_relax: true,
            fast_1rhs_solve: true,
            threads: 1,
            par_min_rows: DEFAULT_PAR_MIN_ROWS,
            subtree: true,
            top_parallel: true,
            top_chunked: false,
            small_update: 0,
            flush_subnormals: true,
            strip_diag: false,
            strip_min_rows: 10_000,
            strip_max_frac: 0.85,
            strip_halo: 0,
            strip_induced: false,
            zero_prune: true,
            block_sparse: false,
            par_top_solve: true,
            comp_split: CompSplitMode::OneShot,
            tile_ic_delta: 0.0,
            tile_ic_tol: 1e-10,
            tile_ic_max_iters: 8,
            diag: false,
            reuse: ReuseOptions::default(),
            woodbury: WoodburyOptions::default(),
            path_refactor: true,
            mesh_parallel: true,
        }
    }
}

impl FaerOptions {
    pub fn from_env() -> Self {
        let d = Self::default();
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
        // `nd1[:ROWS]` / `nd2[:ROWS]`: MLND with the legacy / current parameters
        // (`NdParams::legacy` / `NdParams::default`), as `auto` / `nd:ROWS`.
        let ordering_env = std::env::var("FAST_UNSTEADY_FAER_ORDERING").ok();
        let versioned = ordering_env.as_deref().and_then(|text| {
            text.strip_prefix("nd1")
                .map(|rest| (NdParams::legacy(), rest))
                .or_else(|| {
                    text.strip_prefix("nd2")
                        .map(|rest| (NdParams::default(), rest))
                })
        });
        let (ordering_text, nd_base) = match (versioned, ordering_env.as_deref()) {
            (Some((base, rest)), _) => {
                let ordering = match rest.strip_prefix(':') {
                    Some(rows) => rows
                        .parse()
                        .ok()
                        .map(|min_rows| Ordering::NestedDissection { min_rows }),
                    None if rest.is_empty() => Some(Ordering::Auto),
                    None => None,
                };
                (ordering, base)
            }
            (None, Some(text)) => (
                match text {
                    "auto" => Some(Ordering::Auto),
                    "amd" => Some(Ordering::Amd),
                    "nd" => Some(Ordering::NestedDissection { min_rows: 0 }),
                    text => text
                        .strip_prefix("nd:")
                        .and_then(|rows| rows.parse().ok())
                        .map(|min_rows| Ordering::NestedDissection { min_rows }),
                },
                d.nd,
            ),
            (None, None) => (None, d.nd),
        };
        let ordering = ordering_text.unwrap_or(d.ordering);
        let nd = match std::env::var("FAST_UNSTEADY_FAER_ND") {
            Ok(text) => nd_base.with_overrides(&text).unwrap_or_else(|| {
                eprintln!("FAST_UNSTEADY_FAER_ND: ignoring unrecognized value {text:?}");
                nd_base
            }),
            Err(_) => nd_base,
        };
        let threads = std::env::var("FAST_UNSTEADY_FAER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(d.threads);
        let par_min_rows = std::env::var("FAST_UNSTEADY_FAER_PAR_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d.par_min_rows);
        let strip_min_rows = std::env::var("FAST_UNSTEADY_FAER_STRIP_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d.strip_min_rows);
        let strip_max_frac = std::env::var("FAST_UNSTEADY_FAER_STRIP_MAX_FRAC")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or(d.strip_max_frac);
        let strip_halo = std::env::var("FAST_UNSTEADY_FAER_STRIP_HALO")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(d.strip_halo);
        let tile_ic_delta = std::env::var("FAST_UNSTEADY_FAER_TILE_IC_DELTA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v < 1.0)
            .unwrap_or(d.tile_ic_delta);
        let tile_ic_tol = std::env::var("FAST_UNSTEADY_FAER_TILE_IC_TOL")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(d.tile_ic_tol);
        let tile_ic_max_iters = std::env::var("FAST_UNSTEADY_FAER_TILE_IC_MAX_ITERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(d.tile_ic_max_iters);
        let small_update = std::env::var("FAST_UNSTEADY_FAER_SMALL_UPDATE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.small_update);
        let comp_split = settings::or_default(comp_split(&settings::process_env), d.comp_split);
        Self {
            direct: settings::switch("FAST_UNSTEADY_FAER_DIRECT", d.direct),
            supernodal,
            small_rhs: settings::switch("FAST_UNSTEADY_FAER_SMALL_RHS", d.small_rhs),
            ordering,
            nd,
            tuned_relax: settings::switch("FAST_UNSTEADY_FAER_TUNED_RELAX", d.tuned_relax),
            fast_1rhs_solve: settings::switch("FAST_UNSTEADY_FAER_FAST_1RHS", d.fast_1rhs_solve),
            threads,
            par_min_rows,
            subtree: settings::switch("FAST_UNSTEADY_FAER_SUBTREE", d.subtree),
            top_parallel: settings::switch("FAST_UNSTEADY_FAER_TOP_PARALLEL", d.top_parallel),
            top_chunked: settings::switch("FAST_UNSTEADY_FAER_TOP_CHUNKED", d.top_chunked),
            small_update,
            flush_subnormals: settings::switch(
                "FAST_UNSTEADY_FAER_FLUSH_SUBNORMALS",
                d.flush_subnormals,
            ),
            strip_diag: settings::switch("FAST_UNSTEADY_FAER_STRIP_DIAG", d.strip_diag),
            strip_min_rows,
            strip_max_frac,
            strip_halo,
            strip_induced: settings::switch("FAST_UNSTEADY_FAER_STRIP_INDUCED", d.strip_induced),
            zero_prune: settings::switch("FAST_UNSTEADY_FAER_ZERO_PRUNE", d.zero_prune),
            block_sparse: settings::switch("FAST_UNSTEADY_FAER_BLOCK_SPARSE", d.block_sparse),
            par_top_solve: settings::switch("FAST_UNSTEADY_FAER_PAR_TOP_SOLVE", d.par_top_solve),
            comp_split,
            tile_ic_delta,
            tile_ic_tol,
            tile_ic_max_iters,
            diag: settings::switch("FAST_UNSTEADY_FAER_DIAG", d.diag),
            reuse: ReuseOptions::from_env(),
            woodbury: WoodburyOptions::from_env(),
            path_refactor: settings::switch("FAST_UNSTEADY_FAER_PATH_REFACTOR", d.path_refactor),
            mesh_parallel: settings::switch("FAST_UNSTEADY_FAER_MESH_PARALLEL", d.mesh_parallel),
        }
    }

    /// These options for a mesh matrix of `rows` rows of the diffusion-wave engine. faer's flop
    /// ratio picks its simplicial factorization, which runs on one thread, for such a mesh of tens
    /// of thousands of cells. A run on enough threads takes the supernodal one from
    /// [`MESH_PAR_MIN_ROWS`] rows instead, over a nested dissection ordering. That changes last
    /// bits against a run on fewer threads; from [`MESH_PAR_THREADS`] threads on, the count does
    /// not matter. An ordering, a supernodal choice or a row limit from the environment stays in
    /// force, and `mesh_parallel` off leaves the options alone.
    pub fn for_mesh(self, rows: usize) -> Self {
        let chosen = self.supernodal != Supernodal::Auto
            || self.ordering != Ordering::Auto
            || self.par_min_rows != DEFAULT_PAR_MIN_ROWS;
        let enough = if rows < DEFAULT_PAR_MIN_ROWS {
            MESH_PAR_THREADS
        } else {
            2
        };
        if !self.mesh_parallel
            || chosen
            || !self.direct
            || !cfg!(feature = "faer-parallel")
            || self.threads < enough
            || rows < MESH_PAR_MIN_ROWS
        {
            return self;
        }
        Self {
            supernodal: Supernodal::Supernodal,
            ordering: Ordering::NestedDissection {
                min_rows: MESH_PAR_MIN_ROWS,
            },
            threads: if rows < MESH_PAR_ALL_ROWS {
                self.threads.min(MESH_PAR_THREADS)
            } else {
                self.threads
            },
            par_min_rows: MESH_PAR_MIN_ROWS,
            ..self
        }
    }

    fn use_nd(&self, rows: usize) -> bool {
        match self.ordering {
            Ordering::Auto => rows >= DEFAULT_ND_MIN_ROWS,
            Ordering::Amd => false,
            Ordering::NestedDissection { min_rows } => rows >= min_rows,
        }
    }

    /// Threads this configuration uses when factoring a matrix of `rows` rows.
    pub fn factor_threads(&self, rows: usize) -> usize {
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

static OPTIONS: OnceLock<FaerOptions> = OnceLock::new();

/// Set the faer options for the process (before the first faer solver is analysed).
#[allow(clippy::result_large_err)]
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

/// Result of [`FaerSpdSolver::ss_cblr_audit`].
#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub struct SsCblrAudit {
    /// Per-supernode rank histograms and flop model, one line each.
    pub report: String,
    /// Dense flops of the audited supernodes.
    pub dense_flops: f64,
    /// Modelled compensated-BLR flops at each requested tolerance.
    pub blr_flops: Vec<f64>,
    /// Supernodes audited.
    pub supernodes: usize,
}

/// Per-factorization stage profile of subtree-plan factorizations (diagnostic).
#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub struct FactorProfile {
    pub report: String,
    pub calls: u64,
    /// Seconds of the parallel subtree phase per factorization.
    pub subtree_wall: f64,
    /// Seconds of the serial top-supernode phase per factorization.
    pub top_wall: f64,
    /// Seconds per factorization of the top supernodes at each elimination-tree depth.
    pub level_time: Vec<f64>,
}

/// Turn the stage profile of subtree-plan factorizations on or off (clears collected data).
#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub fn set_factor_profile(on: bool) {
    faer_subtree::set_profile(on);
}

/// Take the stage profile collected since [`set_factor_profile`].
#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub fn take_factor_profile() -> Option<FactorProfile> {
    faer_subtree::take_profile().map(|p| FactorProfile {
        report: p.report,
        calls: p.calls,
        subtree_wall: p.subtree_wall,
        top_wall: p.top_wall,
        level_time: p.level_time,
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
    /// One-shot connected-component factorization built directly by [`LinearSolver::analyze_and_factor_solve`]
    /// without paying for a full-matrix symbolic analysis.
    one_shot_comp: Option<OneShotComp>,
    /// Options of this solver instead of the process's (benchmarks and tests). Such a solver
    /// does not use the pattern cache, whose entries are built with the process options.
    own_options: Option<FaerOptions>,
    /// Whether the process's options go through [`FaerOptions::for_mesh`].
    mesh: bool,
    /// The caller's [`LinearSolver::hint_next_solve`] for the next solve: the matrix is the
    /// last one with new diagonal entries only (a later Newton iterate of the same step).
    diag_only_hint: bool,
    /// The reuse counters of the solve this solver belongs to.
    counters: spd_reuse::HandleCounters,
    #[cfg(feature = "solver-stats")]
    shadow: Option<shadow::Candidates>,
}

enum OneShotComp {
    DiagonalOnly(Vec<f64>),
    CompSplit {
        n: usize,
        threads: usize,
        state: CompSplitState,
    },
}

/// Shape of the analysed factor (diagnostics).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorShape {
    pub rows: usize,
    pub supernodal: bool,
    /// Stored values of the factor.
    pub len_val: usize,
    pub supernodes: usize,
    /// Factorization flops of the supernode blocks.
    pub flops: f64,
    /// (subtree tasks, supernodes above the cut, their share of the work) when subtrees are
    /// factored in parallel.
    pub subtree: Option<(usize, usize, f64)>,
}

/// Pre-permuted upper-triangular CSC gather plan for simplicial Cholesky (`0-FMA`).
struct SimplicialUpperPlan<I> {
    n: usize,
    col_ptr: Vec<I>,
    row_idx: Vec<I>,
    gather: Vec<usize>,
}

impl<I: faer::traits::Index> SimplicialUpperPlan<I> {
    #[allow(clippy::needless_range_loop)]
    fn build(pattern: &CsrPattern, perm_inv: Option<&[I]>) -> Self {
        let n = pattern.n;
        let nnz = pattern.col_idx.len();
        let mut counts = vec![0usize; n + 1];
        for i in 0..n {
            for &j in &pattern.col_idx[pattern.row_ptr[i]..pattern.row_ptr[i + 1]] {
                let (pi, pj) = match perm_inv {
                    Some(inv) => (inv[i].zx(), inv[j].zx()),
                    None => (i, j),
                };
                let col = pi.max(pj);
                counts[col + 1] += 1;
            }
        }
        for c in 0..n {
            counts[c + 1] += counts[c];
        }
        let col_ptr: Vec<I> = counts.iter().map(|&v| I::truncate(v)).collect();
        let mut row_idx = vec![I::truncate(0); nnz];
        let mut gather = vec![0usize; nnz];
        for i in 0..n {
            for k in pattern.row_ptr[i]..pattern.row_ptr[i + 1] {
                let j = pattern.col_idx[k];
                let (pi, pj) = match perm_inv {
                    Some(inv) => (inv[i].zx(), inv[j].zx()),
                    None => (i, j),
                };
                let (row, col) = (pi.min(pj), pi.max(pj));
                let pos = counts[col];
                row_idx[pos] = I::truncate(row);
                gather[pos] = k;
                counts[col] += 1;
            }
        }
        Self {
            n,
            col_ptr,
            row_idx,
            gather,
        }
    }

    fn factor(
        &self,
        sym: &simplicial::SymbolicSimplicialCholesky<I>,
        values: &[f64],
        l_values: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolverError> {
        let permuted_vals: Vec<f64> = self.gather.iter().map(|&k| values[k]).collect();
        let sym_upper = SymbolicSparseColMatRef::new_unsorted_checked(
            self.n,
            self.n,
            &self.col_ptr,
            None,
            &self.row_idx,
        );
        let mat = SparseColMatRef::new(sym_upper, &permuted_vals);
        simplicial::factorize_simplicial_numeric_llt(l_values, mat, Default::default(), sym, stack)
            .map(|_| ())
            .map_err(|e| non_positive_pivot(false, e))
    }
}

enum Symbolic {
    /// usize-indexed symbolic structure (`FAST_UNSTEADY_FAER_DIRECT=0`).
    Wide {
        symbolic: SymbolicCholesky<usize>,
        simplicial_plan: Option<SimplicialUpperPlan<usize>>,
    },
    /// u32-indexed symbolic structure (default).
    Direct {
        symbolic: SymbolicCholesky<u32>,
        simplicial_plan: Option<SimplicialUpperPlan<u32>>,
    },
}

impl Symbolic {
    fn len_val(&self) -> usize {
        match self {
            Self::Wide { symbolic, .. } => symbolic.len_val(),
            Self::Direct { symbolic, .. } => symbolic.len_val(),
        }
    }

    fn supernodal(&self) -> bool {
        match self {
            Self::Wide { symbolic, .. } => {
                matches!(symbolic.raw(), SymbolicCholeskyRaw::Supernodal(_))
            }
            Self::Direct { symbolic, .. } => {
                matches!(symbolic.raw(), SymbolicCholeskyRaw::Supernodal(_))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StripMode {
    Full,
    DiagonalOnly,
    Subsolver,
    CompSplit,
}

struct StrippedState {
    sub_cells: Vec<usize>,
    in_sub: Vec<u32>,
    in_sub_edge: Vec<bool>,
    entry_map: Vec<u32>,
    induced: bool,
    sub_matrix: CsrMatrix,
    sub_rhs: Vec<f64>,
    sub_x: Vec<f64>,
    sub_solver: Box<FaerSpdSolver>,
}

/// Closed-form 2x2 symmetric SPD component (`l00`, `l10`, `l11`).
#[derive(Clone, Copy)]
struct Pair2x2 {
    a: u32,
    b: u32,
    l00: f64,
    l10: f64,
    l11: f64,
}

/// One independent component (or batched group of small components) factored and solved in
/// parallel during Rung 2B connected-component splitting.
struct CompBlock {
    key: u64,
    cells: Vec<usize>,
    entry_map: Vec<u32>,
    matrix: CsrMatrix,
    rhs: Vec<f64>,
    x: Vec<f64>,
    solver: Box<FaerSpdSolver>,
}

/// Full symmetric CSR adjacency of the upper-triangular pattern, built lazily once for parallel
/// FP64 PCG SpMV (`y = A * v`).
struct SymCsr {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    val_idx: Vec<u32>,
}

/// Reusable scratch vectors for Tile-IC FP64 PCG (`r`, `z`, `p`, `ap`).
#[derive(Default)]
struct PcgScratch {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    inv_sqrt_d: Vec<f64>,
    d_orig: Vec<f64>,
}

struct CompSplitState {
    /// Edge-pattern hash of the currently built component decomposition (fast intra-step reuse).
    edge_hash: u64,
    /// Non-coupled (1x1) rows solved directly via `x[i] = rhs[i] / diag[i]`.
    diag_cells: Vec<u32>,
    diag_vals: Vec<f64>,
    /// Closed-form 2x2 islands.
    pairs: Vec<Pair2x2>,
    /// 2x2 CSR index triples `(diag_a, off_ab, diag_b)` for fast value refresh on reuse.
    pair_slots: Vec<(u32, u32, u32)>,
    /// Active independent component blocks (large islands + batched small-island chunks).
    blocks: Vec<CompBlock>,
    /// Per-island cached solvers for unchanged large islands across consecutive steps.
    cache: HashMap<u64, Box<FaerSpdSolver>>,
}

struct Analysis {
    pattern: CsrPattern,
    symbolic: Symbolic,
    values: Vec<f64>,
    scratch: MemBuffer,
    factored: bool,
    /// The matrix values of the current factor (kept for factor skip and Tile-IC PCG/fallback).
    input: Vec<f64>,
    scratch_bytes: usize,
    /// Reusable single-RHS solve buffers (zero per-solve allocation or redundant rhs copy).
    solve_x_perm: Vec<f64>,
    solve_tmp: Vec<f64>,
    /// Number of threads configured for numeric factorization of this analysis.
    factor_threads: usize,
    /// Whether to use the direct single-RHS solve path.
    fast_1rhs_solve: bool,
    /// Subtree-parallel factorization and solve of a supernodal factor.
    subtree: Option<SubtreePlan>,
    /// Threads for the dense kernels above the subtree cut.
    top_threads: usize,
    /// Flush subnormals to zero during factorization and solve.
    flush: bool,
    /// Options snapshot for spawning sub-solvers without touching global cache.
    base_options: FaerOptions,
    /// Active strip/split mode for the most recent factorization.
    strip_mode: StripMode,
    /// Scratch mask of coupled rows (length `pattern.n`).
    strip_coupled: Vec<u8>,
    /// Diagonal entries for stripped diagonal-only rows (length `pattern.n`).
    strip_diag_vals: Vec<f64>,
    /// Cached stripped sub-solver for the coupled subgraph (Rung 2A).
    stripped: Option<StrippedState>,
    /// Cached connected-component splitter state (Rung 2B).
    comp_split: Option<CompSplitState>,
    /// Number of 32x32 tiles dropped by Tile-IC on the most recent factorization (`0` = exact).
    tile_ic_dropped: usize,
    /// Lazily constructed symmetric CSR for parallel Tile-IC PCG SpMV.
    sym_csr: Option<SymCsr>,
    /// Reusable Tile-IC FP64 PCG scratch vectors.
    pcg: PcgScratch,
    /// Diagnostic call counter and previous off-diagonal nonzero mask hash.
    diag_calls: usize,
    diag_prev_edge_hash: u64,
    /// Guarded factor reuse settings and reusable state.
    reuse: ReuseOptions,
    transpose: Option<pcg::SymTranspose>,
    pcg_scratch: pcg::PcgScratch,
    reuse_chain: usize,
    reuse_active: bool,
    current_values: Vec<f64>,
    /// Path-Woodbury update of the factor for the matrix of the last solve, when
    /// `woodbury_active` (then `input` still holds the factored matrix).
    woodbury: woodbury::PathWoodbury,
    woodbury_active: bool,
    woodbury_changes: Vec<(u32, f64)>,
    woodbury_residual: Vec<f64>,
    woodbury_step: Vec<f64>,
    /// Factorization plan of a one-thread supernodal factor with `path_refactor` (its solves
    /// keep the serial loops), and the supernodes to refactor.
    serial_plan: Option<SubtreePlan>,
    path_changed: Vec<u8>,
}

impl Analysis {
    /// Make the solvers kept inside this analysis count for the solve that now holds it.
    fn count_in(&mut self, counters: &spd_reuse::HandleCounters) {
        if let Some(stripped) = &mut self.stripped {
            stripped.sub_solver.counters = counters.clone();
        }
        if let Some(split) = &mut self.comp_split {
            let blocks = split.blocks.iter_mut().map(|block| &mut block.solver);
            for solver in blocks.chain(split.cache.values_mut()) {
                solver.counters = counters.clone();
            }
        }
    }

    fn path_refactor(&self) -> bool {
        self.base_options.path_refactor
            && self.pattern.n >= PATH_REFACTOR_MIN_ROWS
            && (self.subtree.is_some() || self.serial_plan.is_some())
    }

    /// Estimated heap bytes held, for the pattern cache's byte budget.
    fn bytes(&self) -> usize {
        let words = self.pattern.row_ptr.len()
            + self.pattern.col_idx.len()
            + 2 * self.values.len()
            + self.input.capacity()
            + self.current_values.capacity()
            + self.solve_x_perm.capacity()
            + self.solve_tmp.capacity()
            + 4 * self.pattern.n;
        let plan = match &self.symbolic {
            Symbolic::Wide { .. } => 0,
            Symbolic::Direct { .. } => 4 * (self.pattern.n + 3 * self.pattern.col_idx.len()),
        };
        8 * words
            + plan
            + self.scratch_bytes
            + self.subtree.as_ref().map_or(0, SubtreePlan::bytes)
            + self.transpose.as_ref().map_or(0, pcg::SymTranspose::bytes)
            + self.pcg_scratch.bytes()
            + self.woodbury.bytes()
            + 16 * self.woodbury_changes.capacity()
            + 8 * (self.woodbury_residual.capacity() + self.woodbury_step.capacity())
            + self.serial_plan.as_ref().map_or(0, SubtreePlan::bytes)
            + self.path_changed.capacity()
    }
}

thread_local! {
    /// Pattern cache (`spd_reuse`): analyses parked by pattern.
    static PARKED: RefCell<Lru<Analysis>> = RefCell::new(Lru::default());
    /// Analyses of local-grid blocks ([`FaerSpdSolver::for_block`]), apart from the mesh patterns
    /// so that neither store evicts the other's entries.
    static PARKED_BLOCKS: RefCell<Lru<Analysis>> = RefCell::new(Lru::default());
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

/// One immutable nested-dissection ordering per CPU ensemble. Every storm
/// retains its own symbolic and numeric factors, caches and solver workspace.
#[derive(Default)]
pub struct SharedOrdering(OnceLock<Ordered>);

struct Ordered {
    pattern: CsrPattern,
    params: NdParams,
    permutation: (Vec<u32>, Vec<u32>),
}

thread_local! {
    static SHARED_ORDER: RefCell<Option<std::sync::Arc<SharedOrdering>>> = const { RefCell::new(None) };
}

impl SharedOrdering {
    /// Make this ensemble's first ordering available to this solve only.
    pub fn install<T>(self: &std::sync::Arc<Self>, f: impl FnOnce() -> T) -> T {
        struct Restore(Option<std::sync::Arc<SharedOrdering>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SHARED_ORDER.set(self.0.take());
            }
        }
        let _restore = Restore(SHARED_ORDER.replace(Some(self.clone())));
        f()
    }

    fn get(
        &self,
        pattern: &CsrPattern,
        params: NdParams,
        build: impl Fn() -> (Vec<u32>, Vec<u32>),
    ) -> (Vec<u32>, Vec<u32>) {
        let cached = self.0.get_or_init(|| Ordered {
            pattern: pattern.clone(),
            params,
            permutation: build(),
        });
        // The active topology can differ even on one mesh. Never key on size
        // alone, and never retain every transient pattern.
        if cached.params == params && cached.pattern == *pattern {
            cached.permutation.clone()
        } else {
            build()
        }
    }
}

/// The nested dissection permutation (forward, inverse) or None for faer's AMD.
fn fill_ordering(pattern: &CsrPattern, faer_options: &FaerOptions) -> Option<(Vec<u32>, Vec<u32>)> {
    if !faer_options.use_nd(pattern.n) {
        return None;
    }
    let params = NdParams {
        threads: faer_options.threads,
        ..faer_options.nd
    };
    let build = || {
        let _timer = spd_reuse::timer("faer.ordering");
        nd_order::nested_dissection_order(pattern.n, &pattern.row_ptr, &pattern.col_idx, params)
    };
    Some(match SHARED_ORDER.with_borrow(Clone::clone) {
        Some(cache) => cache.get(pattern, params, build),
        None => build(),
    })
}

#[test]
fn shared_ordering_requires_the_same_graph_and_settings() {
    let cache = SharedOrdering::default();
    let mut p = CsrPattern {
        n: 3,
        row_ptr: vec![0, 2, 3, 4],
        col_idx: vec![0, 1, 1, 2],
    };
    let params = NdParams::default();
    let first = || (vec![0, 1, 2], vec![0, 1, 2]);
    let second = || (vec![1, 0, 2], vec![1, 0, 2]);
    assert_eq!(cache.get(&p, params, first), first());
    assert_eq!(cache.get(&p, params, || panic!("rebuilt")), first());
    assert_eq!(cache.get(&p, NdParams::legacy(), second), second());
    p.col_idx[1] = 2;
    assert_eq!(cache.get(&p, params, second), second());
}

/// Symbolic statistics of one fill-reducing ordering (diagnostics, see [`ordering_stats`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderingStats {
    /// Seconds computing the permutation (`0` for a supplied one; faer's AMD runs inside the
    /// symbolic analysis).
    pub ordering_s: f64,
    /// Seconds of faer's symbolic Cholesky analysis.
    pub symbolic_s: f64,
    /// Stored values of the factor (relaxed supernodes included).
    pub nnz_l: usize,
    pub supernodal: bool,
    pub supernodes: usize,
    /// Dense factorization flops of the supernode blocks (`k^3/3 + k^2 m + k m^2`).
    pub flops: f64,
    /// Columns of the last (root) supernode: the top separator plus relaxed merges.
    pub root_cols: usize,
    /// Largest supernode column count.
    pub max_cols: usize,
    /// Exact structural nonzeros of `L` (no supernode relaxation).
    pub nnz_l_exact: usize,
    /// Exact Cholesky flops `sum_j c_j^2` over the column counts `c_j` of `L`.
    pub flops_exact: f64,
}

/// The elimination-tree postorder of a permutation (`fwd[new] = old`) of `pattern`, so that
/// supernodes are contiguous: returns `(fwd, inv)` (diagnostics for supplied orderings).
pub fn postordered(pattern: &CsrPattern, fwd: &[u32]) -> (Vec<u32>, Vec<u32>) {
    nd_order::postordered(pattern.n, &pattern.row_ptr, &pattern.col_idx, fwd)
}

/// Order and symbolically analyse `pattern` with `options` (or with the supplied permutation
/// `custom = (fwd, inv)`, `fwd[new] = old`) without any numeric work.
pub fn ordering_stats(
    pattern: &CsrPattern,
    options: &FaerOptions,
    custom: Option<(&[u32], &[u32])>,
) -> Result<OrderingStats, SolverError> {
    let mut params = CholeskySymbolicParams {
        supernodal_flop_ratio_threshold: options.threshold(pattern.n),
        ..Default::default()
    };
    if options.tuned_relax {
        params.supernodal_params = SymbolicSupernodalParams {
            relax: Some(SUPERNODAL_RELAX),
        };
    }
    let (col_ptr, row_idx) = (narrow(&pattern.row_ptr)?, narrow(&pattern.col_idx)?);
    let lower =
        SymbolicSparseColMatRef::new_checked(pattern.n, pattern.n, &col_ptr, None, &row_idx);
    let t = std::time::Instant::now();
    let own = match custom {
        Some(_) => None,
        None => fill_ordering(pattern, options),
    };
    let ordering_s = t.elapsed().as_secs_f64();
    let perm = custom.or(own.as_ref().map(|(f, i)| (f.as_slice(), i.as_slice())));
    if perm.is_some_and(|(f, i)| f.len() != pattern.n || i.len() != pattern.n) {
        return Err(SolverError::DimensionMismatch("permutation length".into()));
    }
    let ordering = || match perm {
        None => SymmetricOrdering::Amd,
        Some((fwd, inv)) => SymmetricOrdering::Custom(PermRef::new_checked(fwd, inv, pattern.n)),
    };
    let symbolic_error = |e| SolverError::Backend(format!("faer symbolic LLT: {e:?}"));
    let t = std::time::Instant::now();
    let symbolic = factorize_symbolic_cholesky(lower, Side::Lower, ordering(), params)
        .map_err(symbolic_error)?;
    let symbolic_s = t.elapsed().as_secs_f64();
    // The exact fill of the ordering: a simplicial analysis has no relaxed supernodes.
    let exact = factorize_symbolic_cholesky(
        lower,
        Side::Lower,
        ordering(),
        CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SIMPLICIAL,
            ..Default::default()
        },
    )
    .map_err(symbolic_error)?;
    let (nnz_l_exact, flops_exact) = match exact.raw() {
        SymbolicCholeskyRaw::Simplicial(s) => {
            let cp = s.col_ptr();
            let flops = cp
                .windows(2)
                .map(|w| {
                    let c = (w[1] - w[0]) as f64;
                    c * c
                })
                .sum();
            (exact.len_val(), flops)
        }
        SymbolicCholeskyRaw::Supernodal(_) => (exact.len_val(), 0.0),
    };
    let (supernodal, supernodes, flops, root_cols, max_cols) = match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(_) => (false, 0, 0.0, 0, 0),
        SymbolicCholeskyRaw::Supernodal(s) => {
            let ns = s.n_supernodes();
            let cols = |i: usize| (s.supernode_end()[i] - s.supernode_begin()[i]) as usize;
            let flops = (0..ns)
                .map(|i| {
                    let k = cols(i) as f64;
                    let m = s.supernode(i).pattern().len() as f64;
                    k * k * k / 3.0 + k * k * m + k * m * m
                })
                .sum();
            let root = if ns == 0 { 0 } else { cols(ns - 1) };
            let max_cols = (0..ns).map(cols).max().unwrap_or(0);
            (true, ns, flops, root, max_cols)
        }
    };
    Ok(OrderingStats {
        ordering_s,
        symbolic_s,
        nnz_l: symbolic.len_val(),
        supernodal,
        supernodes,
        flops,
        root_cols,
        max_cols,
        nnz_l_exact,
        flops_exact,
    })
}

fn narrow(values: &[usize]) -> Result<Vec<u32>, SolverError> {
    values
        .iter()
        .map(|&v| u32::try_from(v).map_err(|_| SolverError::Pattern("index exceeds u32".into())))
        .collect()
}

impl FaerSpdSolver {
    /// A solver with its own options (see the `own_options` field).
    pub fn with_options(options: FaerOptions) -> Self {
        Self {
            analysis: None,
            one_shot_comp: None,
            own_options: Some(options),
            mesh: false,
            diag_only_hint: false,
            counters: spd_reuse::HandleCounters::default(),
            #[cfg(feature = "solver-stats")]
            shadow: None,
        }
    }

    /// A solver for the mesh matrices of the diffusion-wave engine ([`FaerOptions::for_mesh`]).
    pub fn for_mesh() -> Self {
        let mut solver = Self::default();
        solver.mesh = true;
        solver
    }

    /// The options this solver analyses a matrix of `rows` rows with.
    fn options_for(&self, rows: usize) -> FaerOptions {
        let options = self.own_options.unwrap_or_else(|| *self::options());
        if self.mesh {
            options.for_mesh(rows)
        } else {
            options
        }
    }

    /// A solver with its own options for one block of a local grid, holding the analysis this
    /// thread parked for the block's pattern under the same options, if there is one.
    /// A local grid that comes back step after step then keeps its orderings and symbolic
    /// factors; the numeric factorization, and so the solution, is the same either way.
    fn for_block(
        pattern: &CsrPattern,
        options: FaerOptions,
        counters: &spd_reuse::HandleCounters,
    ) -> Self {
        let mut solver = Self::with_options(options);
        solver.counters = counters.clone();
        if spd_reuse::options().pattern_cache {
            let key = spd_reuse::csr_key(pattern);
            let found = PARKED_BLOCKS.with(|p| {
                p.borrow_mut()
                    .take(key, |a| a.base_options == options && &a.pattern == pattern)
            });
            counters.note_hit(found.is_some());
            if let Some(mut found) = found {
                spd_reuse::count("faer.block_cache_hit");
                found.count_in(counters);
                solver.analysis = Some(found);
            }
        }
        solver
    }

    /// Park the analysis of a solver from [`Self::for_block`] for the next block of its pattern.
    fn park_block(&mut self) {
        let options = spd_reuse::options();
        if !options.pattern_cache {
            return;
        }
        if let Some(analysis) = self.analysis.take() {
            let key = spd_reuse::csr_key(&analysis.pattern);
            let bytes = analysis.bytes();
            let options = spd_reuse::Options {
                budget_bytes: options.budget_bytes / 4,
                ..*options
            };
            PARKED_BLOCKS.with(|p| {
                p.borrow_mut()
                    .put(key, analysis, bytes, &options, &self.counters)
            });
        }
    }

    /// The reuse counters this solver adds to: its own, or those of the
    /// [`spd_reuse::Counters::install`] scope it was built in.
    pub fn reuse_stats(&self) -> spd_reuse::CacheStats {
        self.counters.stats()
    }

    /// The factor values of the last factorization.
    pub fn factor_values_slice(&self) -> Option<&[f64]> {
        self.analysis
            .as_ref()
            .filter(|a| a.factored)
            .map(|a| a.values.as_slice())
    }

    /// Shape of the analysed factor.
    pub fn factor_shape(&self) -> Option<FactorShape> {
        let a = self.analysis.as_ref()?;
        let raw = match &a.symbolic {
            Symbolic::Wide { symbolic, .. } => {
                return Some(FactorShape {
                    rows: a.pattern.n,
                    supernodal: a.symbolic.supernodal(),
                    len_val: symbolic.len_val(),
                    supernodes: 0,
                    flops: 0.0,
                    subtree: None,
                });
            }
            Symbolic::Direct { symbolic, .. } => symbolic.raw(),
        };
        let (supernodes, flops) = match raw {
            SymbolicCholeskyRaw::Simplicial(_) => (0, 0.0),
            SymbolicCholeskyRaw::Supernodal(s) => {
                let flops = (0..s.n_supernodes())
                    .map(|i| {
                        let k = f64::from(s.supernode_end()[i] - s.supernode_begin()[i]);
                        let m = s.supernode(i).pattern().len() as f64;
                        k * k * k / 3.0 + k * k * m + k * m * m
                    })
                    .sum();
                (s.n_supernodes(), flops)
            }
        };
        Some(FactorShape {
            rows: a.pattern.n,
            supernodal: a.symbolic.supernodal(),
            len_val: a.symbolic.len_val(),
            supernodes,
            flops,
            subtree: a.subtree.as_ref().map(SubtreePlan::shape),
        })
    }

    /// Storage-scaled compensated BLR (`SS-CBLR`) kill-test audit of the top supernodes of the
    /// current exact subtree-plan factor at elimination-tree depth `<= max_level` (diagnostic;
    /// see `faer_subtree::SubtreePlan::blr_audit`). `None` without a subtree plan, without the
    /// remembered input values, or for a non-M-matrix input.
    #[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
    pub fn ss_cblr_audit(
        &self,
        deltas: &[f64],
        tile: usize,
        max_level: u32,
    ) -> Option<SsCblrAudit> {
        let a = self.analysis.as_ref().filter(|a| a.factored)?;
        let plan = a.subtree.as_ref()?;
        let Symbolic::Direct { symbolic, .. } = &a.symbolic else {
            return None;
        };
        let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw() else {
            return None;
        };
        if a.input.len() != a.pattern.nnz() {
            return None;
        }
        let (mut d, mut isd) = (Vec::new(), Vec::new());
        if !build_storage_inv_sqrt_d(
            &a.pattern,
            &a.input,
            symbolic.perm().map(|p| p.arrays().0),
            &mut d,
            &mut isd,
        ) {
            return None;
        }
        let r = plan.blr_audit(sym, &a.values, &isd, deltas, tile.max(8), max_level);
        Some(SsCblrAudit {
            report: r.report,
            dense_flops: r.dense_flops,
            blr_flops: r.blr_flops,
            supernodes: r.supernodes,
        })
    }

    fn park(&mut self) {
        if !spd_reuse::options().pattern_cache || self.own_options.is_some() {
            return;
        }
        if let Some(analysis) = self.analysis.take() {
            let key = spd_reuse::csr_key(&analysis.pattern);
            let bytes = analysis.bytes();
            let options = spd_reuse::options();
            let evicted = PARKED.with(|p| {
                p.borrow_mut()
                    .put(key, analysis, bytes, options, &self.counters)
            });
            for _ in evicted {
                spd_reuse::count("faer.cache_evict");
            }
        }
    }

    fn symbolic(
        pattern: &CsrPattern,
        faer_options: &FaerOptions,
    ) -> Result<(Symbolic, StackReq, usize), SolverError> {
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
        let symbolic_error = |e| SolverError::Backend(format!("faer symbolic LLT: {e:?}"));
        if faer_options.direct {
            let (col_ptr, row_idx) = (narrow(&pattern.row_ptr)?, narrow(&pattern.col_idx)?);
            let lower = SymbolicSparseColMatRef::new_checked(
                pattern.n, pattern.n, &col_ptr, None, &row_idx,
            );
            let custom_perm = fill_ordering(pattern, faer_options);
            let ordering = match &custom_perm {
                None => SymmetricOrdering::Amd,
                Some((fwd, inv)) => {
                    SymmetricOrdering::Custom(PermRef::new_checked(fwd, inv, pattern.n))
                }
            };
            let symbolic = factorize_symbolic_cholesky(lower, Side::Lower, ordering, params)
                .map_err(symbolic_error)?;
            let (simplicial_plan, layout) = match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        pattern,
                        symbolic.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<u32, f64>(pattern.n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            Ok((
                Symbolic::Direct {
                    symbolic,
                    simplicial_plan,
                },
                layout,
                factor_threads,
            ))
        } else {
            let symbolic = factorize_symbolic_cholesky(
                as_lower_csc(pattern),
                Side::Lower,
                Default::default(),
                params,
            )
            .map_err(symbolic_error)?;
            let (simplicial_plan, layout) = match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        pattern,
                        symbolic.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(pattern.n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            Ok((
                Symbolic::Wide {
                    symbolic,
                    simplicial_plan,
                },
                layout,
                factor_threads,
            ))
        }
    }

    fn factor_values(&mut self, values: &[f64]) -> Result<(), SolverError> {
        self.factor_values_hinted(values, false)
    }

    /// [`Self::factor_values`]; `same_step` is the caller's hint that most entries keep the
    /// values of the last factored matrix.
    fn factor_values_hinted(&mut self, values: &[f64], same_step: bool) -> Result<(), SolverError> {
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
        // The new factor replaces any low-rank update of the old one.
        a.woodbury_active = false;
        let options = spd_reuse::options();
        let need_input_for_tile_ic = a.base_options.tile_ic_delta > 0.0;
        let track = options.skip_equal
            || spd_reuse::STATS
            || need_input_for_tile_ic
            || (a.reuse.enabled && a.pattern.n >= a.reuse.min_rows)
            || a.base_options.woodbury.applies(a.pattern.n)
            || a.path_refactor();
        // `values` of the analysis hold the exact factor of `input`.
        let anchored = same_step
            && a.path_refactor()
            && a.factored
            && !a.reuse_active
            && a.strip_mode == StripMode::Full
            && a.tile_ic_dropped == 0
            && a.input.len() == values.len();
        if !a.reuse_active && track && a.factored && spd_reuse::bitwise_equal(&a.input, values) {
            spd_reuse::count("faer.values_equal_last_factor");
            if options.skip_equal {
                self.counters.note_skipped_factorization();
                return Ok(());
            }
        }
        a.factored = false;
        a.strip_mode = StripMode::Full;
        a.tile_ic_dropped = 0;
        a.reuse_active = false;
        a.reuse_chain = 0;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }
        let diag_call = if a.base_options.diag && a.pattern.n >= 100_000 {
            a.diag_calls += 1;
            let c = a.diag_calls;
            let sample = c == 1 || c == 5 || c == 10 || c == 20 || c == 50 || c % 100 == 0;
            report_components(&a.pattern, values, c, &mut a.diag_prev_edge_hash, sample);
            sample.then_some(c)
        } else {
            None
        };
        if a.base_options.comp_split == CompSplitMode::All
            && a.pattern.n >= a.base_options.strip_min_rows
        {
            let _comp_timer = spd_reuse::timer("faer.comp_split");
            if try_factor_comp_split(a, values)? {
                remember(&mut a.input, values, track);
                a.factored = true;
                return Ok(());
            }
        }
        if a.base_options.strip_diag && a.pattern.n >= a.base_options.strip_min_rows {
            let _strip_timer = spd_reuse::timer("faer.strip");
            if try_factor_stripped(a, values)? {
                remember(&mut a.input, values, track);
                a.factored = true;
                return Ok(());
            }
        }
        self.counters.note_work(0, 1, 0);
        let _timer = spd_reuse::timer("faer.numeric");
        let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
        if let (Some(plan), Symbolic::Direct { symbolic, .. }) =
            (a.subtree.as_ref().or(a.serial_plan.as_ref()), &a.symbolic)
            && let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw()
        {
            let mut delta = if a.subtree.is_some() {
                a.base_options.tile_ic_delta
            } else {
                0.0
            };
            if delta > 0.0 {
                if build_storage_inv_sqrt_d(
                    &a.pattern,
                    values,
                    symbolic.perm().map(|p| p.arrays().0),
                    &mut a.pcg.d_orig,
                    &mut a.pcg.inv_sqrt_d,
                ) {
                    spd_reuse::count("faer.tile_ic.calls");
                } else {
                    // Non-M-matrix input: disable Tile-IC and run exact Cholesky.
                    delta = 0.0;
                }
            }
            // The one-thread plan stands in for faer's serial factorization and runs its exact
            // operations: pruning and the direct small updates may change the last bits.
            let serial = a.subtree.is_none();
            let cfg = FactorConfig {
                serial,
                top_threads: if serial { 1 } else { a.top_threads },
                top_chunked: !serial && a.base_options.top_chunked,
                small_update: if serial {
                    0
                } else {
                    a.base_options.small_update
                },
                zero_prune: !serial
                    && (a.base_options.zero_prune || a.base_options.block_sparse || delta > 0.0),
                block_sparse: !serial && a.base_options.block_sparse,
                tile_ic_delta: delta,
                inv_sqrt_d: if delta > 0.0 { &a.pcg.inv_sqrt_d } else { &[] },
            };
            let changed = if anchored && delta == 0.0 {
                let _timer = spd_reuse::timer("faer.path.scan");
                let share =
                    plan.changed_paths(&a.input, values, &mut a.path_changed, a.factor_threads);
                spd_reuse::count("faer.path.calls");
                spd_reuse::count_by("faer.path.work_permille", (1000.0 * share).round() as u64);
                Some(a.path_changed.as_slice())
            } else {
                None
            };
            let dropped = plan
                .factor(sym, values, &mut a.values, cfg, changed)
                .map_err(|row| SolverError::ZeroPivot { row })?;
            a.tile_ic_dropped = dropped;
            if dropped > 0 {
                spd_reuse::count("faer.tile_ic.factored_approx");
            }
            if let Some(c) = diag_call {
                plan.diag_report(sym, &a.values, c);
            }
            remember(&mut a.input, values, track);
            a.factored = true;
            return Ok(());
        }
        match &a.symbolic {
            Symbolic::Wide {
                symbolic,
                simplicial_plan,
            } => match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(sym) => {
                    simplicial_plan.as_ref().expect("simplicial plan").factor(
                        sym,
                        values,
                        &mut a.values,
                        MemStack::new(&mut a.scratch),
                    )?;
                }
                SymbolicCholeskyRaw::Supernodal(sym) => {
                    faer_0fma::factor_supernodal_serial_0fma(
                        sym,
                        symbolic.perm().map(|p| p.arrays().1),
                        &a.pattern.row_ptr,
                        &a.pattern.col_idx,
                        values,
                        &mut a.values,
                    )
                    .map_err(|row| SolverError::ZeroPivot { row })?;
                }
            },
            Symbolic::Direct {
                symbolic,
                simplicial_plan,
            } => match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(sym) => {
                    simplicial_plan.as_ref().expect("simplicial plan").factor(
                        sym,
                        values,
                        &mut a.values,
                        MemStack::new(&mut a.scratch),
                    )?;
                }
                SymbolicCholeskyRaw::Supernodal(sym) => {
                    faer_0fma::factor_supernodal_serial_0fma(
                        sym,
                        symbolic.perm().map(|p| p.arrays().1),
                        &a.pattern.row_ptr,
                        &a.pattern.col_idx,
                        values,
                        &mut a.values,
                    )
                    .map_err(|row| SolverError::ZeroPivot { row })?;
                }
            },
        }
        remember(&mut a.input, values, track);
        a.factored = true;
        Ok(())
    }

    /// Try to solve `A_new * x = rhs` by reusing the existing factor `L` via diagonally rescaled
    /// FP64 PCG with an O(nnz) drift gate and hard iter-1/iter-2/max-iter abort fuses.
    /// Returns `Ok(true)` if solved to tolerance, `Ok(false)` to fall back to exact factorization.
    fn try_reused_solve(
        &mut self,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<bool, SolverError> {
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if !a.factored
            || !a.reuse.enabled
            || a.pattern.n < a.reuse.min_rows
            || a.input.len() != a.pattern.nnz()
            || values.len() != a.pattern.nnz()
            // Reuse solves through the full factor only: a stripped, split or Tile-IC
            // factorization takes the exact path.
            || a.strip_mode != StripMode::Full
            || a.tile_ic_dropped > 0
        {
            return Ok(false);
        }
        let par_top_solve = if a.base_options.par_top_solve {
            a.top_threads
        } else {
            1
        };
        let n = a.pattern.n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        if a.reuse.max_chain > 0 && a.reuse_chain >= a.reuse.max_chain {
            spd_reuse::count("faer.reuse.skip_chain");
            return Ok(false);
        }
        // Fast bitwise-equal shortcut against the factored matrix.
        if spd_reuse::options().skip_equal && spd_reuse::bitwise_equal(&a.input, values) {
            spd_reuse::count("faer.values_equal_last_factor");
            self.counters.note_skipped_factorization();
            a.reuse_active = false;
            let _timer = spd_reuse::timer("faer.solve");
            let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
            solve_factor_raw(
                &a.symbolic,
                &a.values,
                rhs,
                x,
                &mut a.solve_x_perm,
                &mut a.solve_tmp,
                &mut a.scratch,
                a.subtree.as_mut(),
                a.fast_1rhs_solve,
                par_top_solve,
            );
            return Ok(true);
        }

        let drift = {
            let _timer = spd_reuse::timer("faer.reuse_drift");
            pcg::check_drift(
                &a.pattern,
                &a.input,
                values,
                a.reuse.diag_scale,
                a.reuse.cross_rmax.max(a.reuse.within_rmax),
                a.reuse.within_max_gt2,
                a.factor_threads,
                &mut a.pcg_scratch.scale,
                &mut a.pcg_scratch.inv_diag,
            )
        };
        if drift.invalid {
            return Ok(false);
        }
        let allow = if drift.off_unchanged {
            drift.diag_rmax <= a.reuse.within_rmax
                || (drift.diag_gt_2 <= a.reuse.within_max_gt2
                    && drift.rel_frob <= a.reuse.within_step_tau)
        } else {
            drift.diag_rmax <= a.reuse.cross_rmax && drift.rel_frob <= a.reuse.tau
        };
        if !allow {
            spd_reuse::count("faer.reuse.skip_drift");
            return Ok(false);
        }

        let outcome = {
            let _timer = spd_reuse::timer("faer.reuse_pcg");
            let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
            let settings = pcg::PcgSettings {
                tol: a.reuse.tol,
                max_iters: a.reuse.max_iters,
                abort_iter1: a.reuse.abort_iter1,
                abort_iter2: a.reuse.abort_iter2,
                diag_scale: a.reuse.diag_scale,
                threads: a.factor_threads,
            };
            let Analysis {
                pattern,
                symbolic,
                values: factor_values,
                scratch,
                solve_x_perm,
                solve_tmp,
                subtree,
                fast_1rhs_solve,
                transpose,
                pcg_scratch,
                ..
            } = a;
            pcg::solve(
                pattern,
                transpose.as_ref(),
                values,
                rhs,
                x,
                settings,
                pcg_scratch,
                |b_in, z_out| {
                    solve_factor_raw(
                        symbolic,
                        factor_values,
                        b_in,
                        z_out,
                        solve_x_perm,
                        solve_tmp,
                        scratch,
                        subtree.as_mut(),
                        *fast_1rhs_solve,
                        par_top_solve,
                    );
                },
            )
        };

        match outcome {
            pcg::PcgOutcome::Converged { iters } => {
                spd_reuse::count("faer.reuse.hit");
                spd_reuse::count(if drift.off_unchanged {
                    "faer.reuse.hit_within"
                } else {
                    "faer.reuse.hit_cross"
                });
                spd_reuse::count_by("faer.reuse.pcg_iters", iters as u64);
                spd_reuse::count_by("faer.reuse.pcg_hit_iters", iters as u64);
                self.counters.note_skipped_factorization();
                a.reuse_chain += 1;
                a.reuse_active = true;
                remember(&mut a.current_values, values, true);
                Ok(true)
            }
            pcg::PcgOutcome::AbortIter1 => {
                spd_reuse::count("faer.reuse.abort1");
                spd_reuse::count_by("faer.reuse.pcg_iters", 1);
                Ok(false)
            }
            pcg::PcgOutcome::AbortIter2 => {
                spd_reuse::count("faer.reuse.abort2");
                spd_reuse::count_by("faer.reuse.pcg_iters", 2);
                Ok(false)
            }
            pcg::PcgOutcome::AbortMax { iters } => {
                spd_reuse::count("faer.reuse.abort_max");
                spd_reuse::count_by("faer.reuse.pcg_iters", iters as u64);
                Ok(false)
            }
            pcg::PcgOutcome::Breakdown { iters } => {
                spd_reuse::count("faer.reuse.breakdown");
                spd_reuse::count_by("faer.reuse.pcg_iters", iters as u64);
                Ok(false)
            }
        }
    }

    /// Path-Woodbury solve of `A x = rhs` with the factor of the last factored matrix `A₀`,
    /// when the caller hinted a diagonal-only change and `A` differs from `A₀` in at most
    /// `max_rank` diagonal entries (`woodbury`), with iterative refinement on `A` itself.
    /// `Ok(false)` to refactor.
    fn try_woodbury_solve(
        &mut self,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<bool, SolverError> {
        let Some(a) = self.analysis.as_mut() else {
            return Ok(false);
        };
        let options = a.base_options.woodbury;
        let n = a.pattern.n;
        if !options.applies(n)
            || !a.factored
            || a.reuse_active
            || a.strip_mode != StripMode::Full
            || a.tile_ic_dropped > 0
            || a.input.len() != a.pattern.nnz()
            || values.len() != a.pattern.nnz()
            || rhs.len() != n
            || x.len() != n
        {
            return Ok(false);
        }
        let Symbolic::Direct { symbolic, .. } = &a.symbolic else {
            return Ok(false);
        };
        let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw() else {
            return Ok(false);
        };
        let threads = a.factor_threads;
        let scan = {
            let _timer = spd_reuse::timer("faer.woodbury.scan");
            diagonal_changes(
                &a.pattern,
                &a.input,
                values,
                options.max_rank,
                threads,
                &mut a.woodbury_changes,
            )
        };
        match scan {
            DiagScan::OffDiagonal => {
                spd_reuse::count("faer.woodbury.skip_offdiag");
                return Ok(false);
            }
            DiagScan::TooMany => {
                spd_reuse::count("faer.woodbury.skip_rank");
                return Ok(false);
            }
            DiagScan::Changes => {}
        }
        let _timer = spd_reuse::timer("faer.woodbury");
        let _flush = fp_mode::Scope::new(a.flush, threads > 1);
        if let Some(perm) = symbolic.perm() {
            let inv = perm.arrays().1;
            for change in a.woodbury_changes.iter_mut() {
                change.0 = inv[change.0 as usize];
            }
        }
        let built = {
            let _timer = spd_reuse::timer("faer.woodbury.paths");
            let (wb, changes, l) = (&mut a.woodbury, &a.woodbury_changes, &a.values);
            with_par(threads, |par| wb.build(sym, n, l, changes, par))
        };
        if !built {
            spd_reuse::count("faer.woodbury.build_fail");
            return Ok(false);
        }
        let amplification = a.woodbury.amplification();
        if amplification > options.max_amplification {
            spd_reuse::count("faer.woodbury.skip_amplification");
            return Ok(false);
        }
        let par_top_solve = if a.base_options.par_top_solve {
            a.top_threads
        } else {
            1
        };
        let mut apply = |b: &[f64], out: &mut [f64]| {
            let _timer = spd_reuse::timer("faer.woodbury.solve");
            let wb = &mut a.woodbury;
            solve_supernodal_split(
                symbolic,
                sym,
                &a.values,
                b,
                out,
                &mut a.solve_x_perm,
                &mut a.solve_tmp,
                a.subtree.as_mut(),
                par_top_solve,
                |f| wb.apply(sym, f),
            )
        };
        if !apply(rhs, x) {
            spd_reuse::count("faer.woodbury.apply_fail");
            return Ok(false);
        }
        #[cfg(feature = "solver-stats")]
        if options.shadow {
            self.shadow = Some(shadow::Candidates {
                rank: a.woodbury_changes.len(),
                amplification,
                x: vec![x.to_vec()],
            });
        }
        if options.guard_tol > 0.0 {
            let sym_csr = a
                .sym_csr
                .get_or_insert_with(|| SymCsr::from_upper(&a.pattern));
            let (r, d) = (&mut a.woodbury_residual, &mut a.woodbury_step);
            r.resize(n, 0.0);
            d.resize(n, 0.0);
            let mut error = f64::INFINITY;
            for step in 0.. {
                let (_, e) = {
                    let _timer = spd_reuse::timer("faer.woodbury.guard");
                    sym_csr.residual_backward_error(values, x, rhs, r, threads)
                };
                // Stop at the target, at the step limit, or when a step no longer halves the
                // error.
                let stalled = e >= 0.5 * error;
                error = e;
                let shadow = spd_reuse::STATS && options.shadow;
                if step >= options.refine_steps || (!shadow && (e <= options.refine_tol || stalled))
                {
                    break;
                }
                if !apply(r, d) {
                    spd_reuse::count("faer.woodbury.apply_fail");
                    return Ok(false);
                }
                for (xi, &di) in x.iter_mut().zip(d.iter()) {
                    *xi += di;
                }
                spd_reuse::count("faer.woodbury.refine");
                #[cfg(feature = "solver-stats")]
                if let Some(s) = self.shadow.as_mut() {
                    s.x.push(x.to_vec());
                }
            }
            let within = error <= options.guard_tol;
            if !within {
                spd_reuse::count("faer.woodbury.guard_fail");
                return Ok(false);
            }
        }
        if spd_reuse::STATS && options.shadow {
            return Ok(false);
        }
        a.woodbury_active = true;
        let rank = a.woodbury.rank();
        spd_reuse::count("faer.woodbury.hit");
        spd_reuse::count(match rank {
            0 => "faer.woodbury.rank_0",
            1..=8 => "faer.woodbury.rank_1_8",
            9..=32 => "faer.woodbury.rank_9_32",
            33..=128 => "faer.woodbury.rank_33_128",
            _ => "faer.woodbury.rank_gt128",
        });
        spd_reuse::count_by("faer.woodbury.rank_sum", rank as u64);
        spd_reuse::count_by("faer.woodbury.path_cols", a.woodbury.path_cols() as u64);
        self.counters.note_skipped_factorization();
        Ok(true)
    }

    /// [`LinearSolver::solve`] while the last solve used the Path-Woodbury update: the same
    /// matrix, a new right-hand side.
    fn woodbury_resolve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let a = self
            .analysis
            .as_mut()
            .filter(|a| a.factored && a.woodbury_active)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let n = a.pattern.n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        let Symbolic::Direct { symbolic, .. } = &a.symbolic else {
            return Err(SolverError::OutOfOrder(
                "Path-Woodbury without a direct factor",
            ));
        };
        let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw() else {
            return Err(SolverError::OutOfOrder(
                "Path-Woodbury without a supernodal factor",
            ));
        };
        let _timer = spd_reuse::timer("faer.woodbury.solve");
        let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
        let par_top_solve = if a.base_options.par_top_solve {
            a.top_threads
        } else {
            1
        };
        let wb = &mut a.woodbury;
        if solve_supernodal_split(
            symbolic,
            sym,
            &a.values,
            rhs,
            x,
            &mut a.solve_x_perm,
            &mut a.solve_tmp,
            a.subtree.as_mut(),
            par_top_solve,
            |f| wb.apply(sym, f),
        ) {
            Ok(())
        } else {
            Err(SolverError::Backend(
                "Path-Woodbury solve produced a non-finite update".into(),
            ))
        }
    }
}

/// Outcome of [`diagonal_changes`].
enum DiagScan {
    /// An off-diagonal entry differs (or a row does not start with its diagonal).
    OffDiagonal,
    /// More diagonal entries differ than the update takes.
    TooMany,
    /// Only the listed diagonal entries differ.
    Changes,
}

/// The rows whose diagonal entry of `values` differs bitwise from `anchor`, with the change,
/// when every off-diagonal entry is bitwise equal and at most `max_rank` diagonals differ.
fn diagonal_changes(
    pattern: &CsrPattern,
    anchor: &[f64],
    values: &[f64],
    max_rank: usize,
    threads: usize,
    out: &mut Vec<(u32, f64)>,
) -> DiagScan {
    out.clear();
    let n = pattern.n;
    let scan = |rows: std::ops::Range<usize>, out: &mut Vec<(u32, f64)>| -> Option<DiagScan> {
        for i in rows {
            let d = pattern.row_ptr[i];
            if pattern.col_idx[d] != i {
                return Some(DiagScan::OffDiagonal);
            }
            for k in d + 1..pattern.row_ptr[i + 1] {
                if values[k].to_bits() != anchor[k].to_bits() {
                    return Some(DiagScan::OffDiagonal);
                }
            }
            if values[d].to_bits() != anchor[d].to_bits() {
                if out.len() >= max_rank {
                    return Some(DiagScan::TooMany);
                }
                out.push((i as u32, values[d] - anchor[d]));
            }
        }
        None
    };
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && n >= 100_000 {
        use rayon::prelude::*;
        const CHUNK: usize = 16_384;
        let parts: Vec<Result<Vec<(u32, f64)>, DiagScan>> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let mut v = Vec::new();
                match scan(c * CHUNK..((c + 1) * CHUNK).min(n), &mut v) {
                    Some(e) => Err(e),
                    None => Ok(v),
                }
            })
            .collect();
        for part in parts {
            match part {
                Err(e) => return e,
                Ok(v) => {
                    if out.len() + v.len() > max_rank {
                        return DiagScan::TooMany;
                    }
                    out.extend(v);
                }
            }
        }
        return DiagScan::Changes;
    }
    let _ = threads;
    scan(0..n, out).unwrap_or(DiagScan::Changes)
}

/// Run `run` with faer's sequential parameter (`Par::Seq`, 0-FMA build without `faer/rayon`).
fn with_par<R: Send>(_threads: usize, run: impl Send + FnOnce(Par) -> R) -> R {
    run(Par::Seq)
}

/// One-right-hand-side solve of a supernodal factor with `between` applied between its
/// halves: `x = Pᵀ L⁻ᵀ between(L⁻¹ P rhs)`. Each half runs the same kernels as the full
/// solve. `false` (with `x` unspecified) when `between` refuses.
#[allow(clippy::too_many_arguments)]
fn solve_supernodal_split(
    symbolic: &SymbolicCholesky<u32>,
    sym: &supernodal::SymbolicSupernodalCholesky<u32>,
    values: &[f64],
    rhs: &[f64],
    x_out: &mut [f64],
    x_perm: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    mut subtree: Option<&mut SubtreePlan>,
    par_top_threads: usize,
    between: impl FnOnce(&mut [f64]) -> bool,
) -> bool {
    let n = rhs.len();
    if x_perm.len() < n {
        x_perm.resize(n, 0.0);
    }
    if tmp.len() < n {
        tmp.resize(n, 0.0);
    }
    let xp = &mut x_perm[..n];
    match symbolic.perm() {
        Some(perm) => {
            for (dst, &f) in xp.iter_mut().zip(perm.arrays().0) {
                *dst = rhs[f as usize];
            }
        }
        None => xp.copy_from_slice(rhs),
    }
    let llt = supernodal::SupernodalLltRef::new(sym, values);
    let nsup = sym.n_supernodes();
    if let Some(plan) = subtree.as_deref_mut() {
        plan.solve_forward(sym, values, xp, tmp, par_top_threads);
    } else {
        let x = xp.as_mut_ptr();
        for s in 0..nsup {
            let sup = llt.supernode(s);
            let pat = sup.pattern();
            // SAFETY: exclusive access to `x`, which holds every row of the pattern.
            unsafe {
                faer_subtree::forward_supernode(
                    sup.val(),
                    sup.start(),
                    pat,
                    pat.len(),
                    x,
                    std::ptr::null_mut(),
                    tmp,
                );
            }
        }
    }
    if !between(xp) {
        return false;
    }
    if let Some(plan) = subtree {
        plan.solve_backward(sym, values, xp, tmp, par_top_threads);
    } else {
        let x = xp.as_mut_ptr();
        for s in (0..nsup).rev() {
            let sup = llt.supernode(s);
            // SAFETY: as above.
            unsafe {
                faer_subtree::backward_supernode(sup.val(), sup.start(), sup.pattern(), x, tmp);
            }
        }
    }
    match symbolic.perm() {
        Some(perm) => {
            for (dst, &i) in x_out.iter_mut().zip(perm.arrays().1) {
                *dst = xp[i as usize];
            }
        }
        None => x_out.copy_from_slice(xp),
    }
    true
}

/// Keep the factored values for the factor skip.
fn remember(input: &mut Vec<f64>, values: &[f64], track: bool) {
    if track {
        if input.len() == values.len() {
            input.copy_from_slice(values);
        } else {
            input.clear();
            input.extend_from_slice(values);
        }
    }
}

/// Rung 2A: strip zero-coupling (diagonal-only) rows before sparse factorization.
///
/// Any row `i` with zero nonzero off-diagonal couplings in both row `i` and column `i` satisfies
/// `A[i,i] * x[i] = b[i]` independently of the rest of the system. When the coupled row count
/// `m` is `0` or at most `strip_max_frac * n`, factor only the coupled subgraph and store the
/// isolated diagonals for direct O(N) division during `solve`.
#[allow(clippy::needless_range_loop)]
fn try_factor_stripped(a: &mut Analysis, values: &[f64]) -> Result<bool, SolverError> {
    let n = a.pattern.n;
    let row_ptr = &a.pattern.row_ptr;
    let col_idx = &a.pattern.col_idx;
    a.strip_coupled.resize(n, 0);
    a.strip_coupled.fill(0);
    let max_rows = (n as f64 * a.base_options.strip_max_frac) as usize;
    let mut m = 0usize;
    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        for k in start + 1..end {
            if values[k] != 0.0 {
                if a.strip_coupled[i] == 0 {
                    a.strip_coupled[i] = 1;
                    m += 1;
                }
                let j = col_idx[k];
                if a.strip_coupled[j] == 0 {
                    a.strip_coupled[j] = 1;
                    m += 1;
                }
            }
        }
        if m > max_rows {
            return Ok(false);
        }
    }
    if m == 0 {
        a.strip_diag_vals.resize(n, 0.0);
        for i in 0..n {
            let d = values[row_ptr[i]];
            if d <= 0.0 || !d.is_finite() {
                return Err(SolverError::ZeroPivot { row: i });
            }
            a.strip_diag_vals[i] = d;
        }
        a.strip_mode = StripMode::DiagonalOnly;
        spd_reuse::count("faer.strip.diag_only");
        return Ok(true);
    }

    let can_reuse = match &a.stripped {
        Some(st) if st.sub_cells.len() <= (m as f64 * 1.5 + 1024.0) as usize => {
            if st.induced {
                a.strip_coupled
                    .iter()
                    .enumerate()
                    .all(|(i, &c)| c == 0 || st.in_sub[i] != u32::MAX)
            } else {
                let mut ok = true;
                'edges: for i in 0..n {
                    for k in row_ptr[i] + 1..row_ptr[i + 1] {
                        if values[k] != 0.0 && !st.in_sub_edge[k] {
                            ok = false;
                            break 'edges;
                        }
                    }
                }
                ok
            }
        }
        _ => false,
    };

    if !can_reuse {
        let _t_rebuild = spd_reuse::timer("faer.strip.analyze");
        let mut included = a.strip_coupled.clone();
        let mut used_halo = false;
        let halo = a.base_options.strip_halo;
        if halo > 0 {
            let cap = max_rows.min((m as f64 * 1.45 + 1024.0) as usize);
            let mut cur_count = m;
            let mut valid = true;
            for step in 1..=halo {
                let target = step as u8;
                let next = (step + 1) as u8;
                for i in 0..n {
                    let ci = included[i];
                    for &j in &col_idx[row_ptr[i] + 1..row_ptr[i + 1]] {
                        let cj = included[j];
                        if ci == target && cj == 0 {
                            included[j] = next;
                            cur_count += 1;
                        } else if cj == target && ci == 0 {
                            included[i] = next;
                            cur_count += 1;
                        }
                    }
                }
                if cur_count > cap {
                    valid = false;
                    break;
                }
            }
            if valid {
                used_halo = true;
            } else {
                included.copy_from_slice(&a.strip_coupled);
            }
        }

        let induced = a.base_options.strip_induced || used_halo;
        let mut sub_cells = Vec::with_capacity(m);
        let mut in_sub = vec![u32::MAX; n];
        for (i, &flag) in included.iter().enumerate() {
            if flag != 0 {
                in_sub[i] = sub_cells.len() as u32;
                sub_cells.push(i);
            }
        }
        let sub_n = sub_cells.len();
        let mut sub_row_ptr = Vec::with_capacity(sub_n + 1);
        sub_row_ptr.push(0);
        let mut sub_col_idx = Vec::with_capacity(sub_n * 4);
        let mut entry_map = Vec::with_capacity(sub_n * 4);
        let mut in_sub_edge = if induced {
            Vec::new()
        } else {
            vec![false; col_idx.len()]
        };
        for (local_i, &i) in sub_cells.iter().enumerate() {
            let diag_k = row_ptr[i];
            sub_col_idx.push(local_i);
            entry_map.push(diag_k as u32);
            for k in diag_k + 1..row_ptr[i + 1] {
                let j = col_idx[k];
                let local_j = in_sub[j];
                if local_j != u32::MAX && (induced || values[k] != 0.0) {
                    sub_col_idx.push(local_j as usize);
                    entry_map.push(k as u32);
                    if !induced {
                        in_sub_edge[k] = true;
                    }
                }
            }
            sub_row_ptr.push(sub_col_idx.len());
        }
        let sub_pattern = CsrPattern {
            n: sub_n,
            row_ptr: sub_row_ptr,
            col_idx: sub_col_idx,
        };
        let sub_opts = FaerOptions {
            strip_diag: false,
            comp_split: CompSplitMode::Off,
            tile_ic_delta: 0.0,
            diag: false,
            ..a.base_options
        };
        let mut sub_solver = Box::new(FaerSpdSolver::with_options(sub_opts));
        sub_solver.analyze(&sub_pattern)?;
        let nnz = sub_pattern.nnz();
        a.stripped = Some(StrippedState {
            sub_cells,
            in_sub,
            in_sub_edge,
            entry_map,
            induced,
            sub_matrix: CsrMatrix {
                pattern: sub_pattern,
                values: vec![0.0; nnz],
            },
            sub_rhs: vec![0.0; sub_n],
            sub_x: vec![0.0; sub_n],
            sub_solver,
        });
        spd_reuse::count("faer.strip.rebuild");
    } else {
        spd_reuse::count("faer.strip.reuse");
    }

    let st = a.stripped.as_mut().unwrap();
    a.strip_diag_vals.resize(n, 0.0);
    for i in 0..n {
        if st.in_sub[i] == u32::MAX {
            let d = values[row_ptr[i]];
            if d <= 0.0 || !d.is_finite() {
                return Err(SolverError::ZeroPivot { row: i });
            }
            a.strip_diag_vals[i] = d;
        }
    }
    for (dst, &src) in st.sub_matrix.values.iter_mut().zip(&st.entry_map) {
        *dst = values[src as usize];
    }
    st.sub_solver
        .factor_values(&st.sub_matrix.values)
        .map_err(|e| match e {
            SolverError::ZeroPivot { row } => SolverError::ZeroPivot {
                row: st.sub_cells[row],
            },
            other => other,
        })?;
    a.strip_mode = StripMode::Subsolver;
    Ok(true)
}

/// Diagnostic connected-component & diagonal-row report (`FAST_UNSTEADY_FAER_DIAG=1`).
#[allow(clippy::needless_range_loop)]
fn report_components(
    pattern: &CsrPattern,
    values: &[f64],
    call: usize,
    prev_hash: &mut u64,
    sample: bool,
) {
    let n = pattern.n;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut nz_edges = 0usize;
    for i in 0..n {
        for k in pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1] {
            if values[k] != 0.0 {
                hash ^= k as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                nz_edges += 1;
            }
        }
    }
    let changed = hash != *prev_hash;
    *prev_hash = hash;
    if !sample {
        return;
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut size: Vec<u32> = vec![1; n];
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    };
    for i in 0..n {
        for k in pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1] {
            if values[k] != 0.0 {
                let ra = find(&mut parent, i as u32);
                let rb = find(&mut parent, pattern.col_idx[k] as u32);
                if ra != rb {
                    if size[ra as usize] < size[rb as usize] {
                        parent[ra as usize] = rb;
                        size[rb as usize] += size[ra as usize];
                    } else {
                        parent[rb as usize] = ra;
                        size[ra as usize] += size[rb as usize];
                    }
                }
            }
        }
    }
    let mut diag_only = 0usize;
    let mut comps: Vec<u32> = Vec::new();
    for i in 0..n {
        if parent[i] == i as u32 {
            if size[i] == 1 {
                diag_only += 1;
            } else {
                comps.push(size[i]);
            }
        }
    }
    comps.sort_unstable_by(|a, b| b.cmp(a));
    let coupled = n - diag_only;
    let largest = comps.first().copied().unwrap_or(0) as usize;
    let top5: Vec<u32> = comps.iter().take(5).copied().collect();
    let pct = |a: usize, b: usize| {
        if b > 0 {
            100.0 * a as f64 / b as f64
        } else {
            0.0
        }
    };
    eprintln!(
        "[comp-diag] call={call} n={n} diag_only={diag_only}({:.1}%) coupled={coupled} nz_edges={nz_edges} changed={changed} comps={} largest={largest}({:.1}%_coupled,{:.1}%_n) top5={top5:?}",
        pct(diag_only, n),
        comps.len(),
        pct(largest, coupled),
        pct(largest, n),
    );
}

/// Rung 2B: exact wet connected-component splitting (`components >= 2` and
/// `largest < 0.85 * coupled`). Isolated 1x1 rows solve via `b / d`, 2x2 islands solve in
/// closed form, small islands (`3..512`) batch into parallel chunks, and large islands
/// (`>= 512`) reuse per-island cached symbolic analyses and factor/solve in parallel.
#[allow(clippy::needless_range_loop)]
fn try_factor_comp_split(a: &mut Analysis, values: &[f64]) -> Result<bool, SolverError> {
    let n = a.pattern.n;
    let row_ptr = &a.pattern.row_ptr;
    let mut edge_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut nz_edges = 0usize;
    for i in 0..n {
        for k in row_ptr[i] + 1..row_ptr[i + 1] {
            if values[k] != 0.0 {
                edge_hash ^= k as u64;
                edge_hash = edge_hash.wrapping_mul(0x0000_0100_0000_01b3);
                nz_edges += 1;
            }
        }
    }
    if nz_edges == 0 {
        a.strip_diag_vals.resize(n, 0.0);
        for i in 0..n {
            let d = values[row_ptr[i]];
            if d <= 0.0 || !d.is_finite() {
                return Err(SolverError::ZeroPivot { row: i });
            }
            a.strip_diag_vals[i] = d;
        }
        a.strip_mode = StripMode::DiagonalOnly;
        spd_reuse::count("faer.comp.diag_only");
        return Ok(true);
    }

    // Fast path: exact same nonzero edge mask as previous solve (all inner Newton iterations!).
    if let Some(cs) = a.comp_split.as_mut()
        && cs.edge_hash == edge_hash
    {
        factor_comp_blocks(cs, row_ptr, values, a.factor_threads)?;
        a.strip_mode = StripMode::CompSplit;
        spd_reuse::count("faer.comp.reuse_step");
        return Ok(true);
    }

    let prev = a.comp_split.take();
    let Some(cs) = build_comp_split(
        &a.pattern,
        values,
        edge_hash,
        a.base_options,
        a.factor_threads,
        prev,
    )?
    else {
        return Ok(false);
    };
    a.comp_split = Some(cs);
    a.strip_mode = StripMode::CompSplit;
    spd_reuse::count("faer.comp.rebuild");
    Ok(true)
}

#[allow(clippy::needless_range_loop)]
fn build_comp_split(
    pattern: &CsrPattern,
    values: &[f64],
    edge_hash: u64,
    base_options: FaerOptions,
    factor_threads: usize,
    prev_state: Option<CompSplitState>,
) -> Result<Option<CompSplitState>, SolverError> {
    let n = pattern.n;
    let row_ptr = &pattern.row_ptr;
    let col_idx = &pattern.col_idx;

    // Union-Find over nonzero off-diagonal couplings.
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut size: Vec<u32> = vec![1; n];
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    };
    for i in 0..n {
        for k in row_ptr[i] + 1..row_ptr[i + 1] {
            if values[k] != 0.0 {
                let ra = find(&mut parent, i as u32);
                let rb = find(&mut parent, col_idx[k] as u32);
                if ra != rb {
                    if size[ra as usize] < size[rb as usize] {
                        parent[ra as usize] = rb;
                        size[rb as usize] += size[ra as usize];
                    } else {
                        parent[rb as usize] = ra;
                        size[ra as usize] += size[rb as usize];
                    }
                }
            }
        }
    }
    let mut coupled = 0usize;
    let mut num_comps = 0usize;
    let mut largest = 0usize;
    for i in 0..n {
        if parent[i] == i as u32 && size[i] >= 2 {
            let sz = size[i] as usize;
            coupled += sz;
            num_comps += 1;
            if sz > largest {
                largest = sz;
            }
        }
    }
    if num_comps < 2 || largest * 100 >= coupled * 85 {
        return Ok(None);
    }

    let _t_build = spd_reuse::timer("faer.comp.build");
    let mut comp_id = vec![u32::MAX; n];
    let mut large_roots: Vec<(usize, u32)> = Vec::new();
    let mut small_roots: Vec<(usize, u32)> = Vec::new();
    let mut pair_roots: Vec<u32> = Vec::new();
    const LARGE_THRESH: usize = 512;
    for i in 0..n {
        if parent[i] == i as u32 {
            let sz = size[i] as usize;
            if sz == 2 {
                comp_id[i] = pair_roots.len() as u32;
                pair_roots.push(i as u32);
            } else if sz >= LARGE_THRESH {
                large_roots.push((sz, i as u32));
            } else if sz >= 3 {
                small_roots.push((sz, i as u32));
            }
        }
    }
    large_roots.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    small_roots.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    // Group small components (3..512) into at most `threads` balanced chunks.
    let n_chunks = if small_roots.is_empty() {
        0
    } else {
        factor_threads.clamp(1, small_roots.len())
    };
    let n_blocks = large_roots.len() + n_chunks;
    let mut block_cells: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    let mut block_is_large = vec![false; n_blocks];
    for (bi, &(_, root)) in large_roots.iter().enumerate() {
        comp_id[root as usize] = bi as u32;
        block_is_large[bi] = true;
    }
    if n_chunks > 0 {
        let mut chunk_loads = vec![0usize; n_chunks];
        for &(sz, root) in &small_roots {
            let best = chunk_loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &w)| w)
                .map(|(idx, _)| idx)
                .unwrap();
            chunk_loads[best] += sz;
            comp_id[root as usize] = (large_roots.len() + best) as u32;
        }
    }

    let mut diag_cells = Vec::new();
    let mut pair_members = vec![[u32::MAX; 2]; pair_roots.len()];
    let mut local_pos = vec![u32::MAX; n];
    for i in 0..n {
        let r = find(&mut parent, i as u32) as usize;
        let sz = size[r];
        if sz == 1 {
            diag_cells.push(i as u32);
        } else if sz == 2 {
            let pid = comp_id[r] as usize;
            if pair_members[pid][0] == u32::MAX {
                pair_members[pid][0] = i as u32;
            } else {
                pair_members[pid][1] = i as u32;
            }
        } else {
            let bi = comp_id[r] as usize;
            local_pos[i] = block_cells[bi].len() as u32;
            block_cells[bi].push(i);
        }
    }

    // Build closed-form 2x2 slot triples.
    let mut pairs = Vec::with_capacity(pair_members.len());
    let mut pair_slots = Vec::with_capacity(pair_members.len());
    for [pa, pb] in pair_members {
        let (a_idx, b_idx) = (pa as usize, pb as usize);
        let da = row_ptr[a_idx] as u32;
        let db = row_ptr[b_idx] as u32;
        let mut off = u32::MAX;
        for k in row_ptr[a_idx] + 1..row_ptr[a_idx + 1] {
            if col_idx[k] == b_idx {
                off = k as u32;
                break;
            }
        }
        debug_assert_ne!(off, u32::MAX);
        pairs.push(Pair2x2 {
            a: pa,
            b: pb,
            l00: 0.0,
            l10: 0.0,
            l11: 0.0,
        });
        pair_slots.push((da, off, db));
    }

    // Park previous cached solvers for large islands into `cache` (bounded to avoid bloat).
    let mut cache = match prev_state {
        Some(mut prev) => {
            for blk in prev.blocks.drain(..) {
                if blk.key != 0 && prev.cache.len() < 8 {
                    prev.cache.insert(blk.key, blk.solver);
                }
            }
            prev.cache
        }
        None => HashMap::new(),
    };

    // Build CSR sub-patterns for each block.
    let mut blocks = Vec::with_capacity(n_blocks);
    let inner_threads = if n_blocks >= factor_threads {
        1
    } else {
        (factor_threads / n_blocks.max(1)).max(1)
    };
    let child_opts = FaerOptions {
        threads: inner_threads,
        ordering: Ordering::NestedDissection { min_rows: 32_768 },
        strip_diag: false,
        comp_split: CompSplitMode::Off,
        tile_ic_delta: 0.0,
        diag: false,
        ..base_options
    };
    for (bi, cells) in block_cells.into_iter().enumerate() {
        let bn = cells.len();
        let mut b_row_ptr = Vec::with_capacity(bn + 1);
        b_row_ptr.push(0);
        let mut b_col_idx = Vec::with_capacity(bn * 4);
        let mut entry_map = Vec::with_capacity(bn * 4);
        let mut key: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            key ^= v;
            key = key.wrapping_mul(0x0000_0100_0000_01b3);
        };
        if block_is_large[bi] {
            mix(bn as u64);
        }
        for (li, &gi) in cells.iter().enumerate() {
            let dk = row_ptr[gi];
            b_col_idx.push(li);
            entry_map.push(dk as u32);
            if block_is_large[bi] {
                mix(gi as u64);
            }
            for k in dk + 1..row_ptr[gi + 1] {
                if values[k] != 0.0 {
                    let gj = col_idx[k];
                    b_col_idx.push(local_pos[gj] as usize);
                    entry_map.push(k as u32);
                    if block_is_large[bi] {
                        mix(k as u64);
                    }
                }
            }
            b_row_ptr.push(b_col_idx.len());
        }
        let pattern = CsrPattern {
            n: bn,
            row_ptr: b_row_ptr,
            col_idx: b_col_idx,
        };
        let nnz = pattern.nnz();
        let block_key = if block_is_large[bi] { key } else { 0 };
        let solver = if block_key != 0
            && let Some(cached) = cache.remove(&block_key)
        {
            spd_reuse::count("faer.comp.island_hit");
            cached
        } else {
            spd_reuse::count("faer.comp.island_miss");
            Box::new(FaerSpdSolver::with_options(child_opts))
        };
        blocks.push(CompBlock {
            key: block_key,
            cells,
            entry_map,
            matrix: CsrMatrix {
                pattern,
                values: vec![0.0; nnz],
            },
            rhs: vec![0.0; bn],
            x: vec![0.0; bn],
            solver,
        });
    }

    // Analyze any newly created blocks (in parallel when `faer-parallel` is enabled).
    #[cfg(feature = "faer-parallel")]
    {
        use rayon::prelude::*;
        let res: Result<(), SolverError> = if factor_threads > 1 && blocks.len() > 1 {
            blocks.par_iter_mut().try_for_each(|blk| {
                if blk.solver.analysis.is_none() {
                    blk.solver.analyze(&blk.matrix.pattern)?;
                }
                Ok(())
            })
        } else {
            blocks.iter_mut().try_for_each(|blk| {
                if blk.solver.analysis.is_none() {
                    blk.solver.analyze(&blk.matrix.pattern)?;
                }
                Ok(())
            })
        };
        res?;
    }
    #[cfg(not(feature = "faer-parallel"))]
    for blk in &mut blocks {
        if blk.solver.analysis.is_none() {
            blk.solver.analyze(&blk.matrix.pattern)?;
        }
    }

    let mut cs = CompSplitState {
        edge_hash,
        diag_vals: vec![0.0; diag_cells.len()],
        diag_cells,
        pairs,
        pair_slots,
        blocks,
        cache,
    };
    factor_comp_blocks(&mut cs, row_ptr, values, factor_threads)?;
    Ok(Some(cs))
}

fn factor_comp_blocks(
    cs: &mut CompSplitState,
    row_ptr: &[usize],
    values: &[f64],
    threads: usize,
) -> Result<(), SolverError> {
    for (dst, &cell) in cs.diag_vals.iter_mut().zip(&cs.diag_cells) {
        let d = values[row_ptr[cell as usize]];
        if d <= 0.0 || !d.is_finite() {
            return Err(SolverError::ZeroPivot { row: cell as usize });
        }
        *dst = d;
    }
    for (p, &(da, off, db)) in cs.pairs.iter_mut().zip(&cs.pair_slots) {
        let a00 = values[da as usize];
        if a00 <= 0.0 || !a00.is_finite() {
            return Err(SolverError::ZeroPivot { row: p.a as usize });
        }
        let l00 = a00.sqrt();
        let l10 = values[off as usize] / l00;
        let schur = values[db as usize] - l10 * l10;
        if schur <= 0.0 || !schur.is_finite() {
            return Err(SolverError::ZeroPivot { row: p.b as usize });
        }
        p.l00 = l00;
        p.l10 = l10;
        p.l11 = schur.sqrt();
    }
    let factor_one = |blk: &mut CompBlock| -> Result<(), SolverError> {
        for (dst, &src) in blk.matrix.values.iter_mut().zip(&blk.entry_map) {
            *dst = values[src as usize];
        }
        blk.solver
            .factor_values(&blk.matrix.values)
            .map_err(|e| match e {
                SolverError::ZeroPivot { row } => SolverError::ZeroPivot {
                    row: blk.cells[row],
                },
                other => other,
            })
    };
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && cs.blocks.len() > 1 {
        use rayon::prelude::*;
        return cs.blocks.par_iter_mut().try_for_each(factor_one);
    }
    let _ = threads;
    cs.blocks.iter_mut().try_for_each(factor_one)
}

fn solve_comp_split(
    cs: &mut CompSplitState,
    rhs: &[f64],
    x: &mut [f64],
    threads: usize,
) -> Result<(), SolverError> {
    for (&cell, &d) in cs.diag_cells.iter().zip(&cs.diag_vals) {
        let idx = cell as usize;
        x[idx] = rhs[idx] / d;
    }
    for p in &cs.pairs {
        let (ia, ib) = (p.a as usize, p.b as usize);
        let y0 = rhs[ia] / p.l00;
        let y1 = (rhs[ib] - p.l10 * y0) / p.l11;
        let x1 = y1 / p.l11;
        let x0 = (y0 - p.l10 * x1) / p.l00;
        x[ia] = x0;
        x[ib] = x1;
    }
    let solve_one = |blk: &mut CompBlock| -> Result<(), SolverError> {
        for (dst, &cell) in blk.rhs.iter_mut().zip(&blk.cells) {
            *dst = rhs[cell];
        }
        blk.solver.solve(&blk.rhs, &mut blk.x)
    };
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && cs.blocks.len() > 1 {
        use rayon::prelude::*;
        cs.blocks.par_iter_mut().try_for_each(solve_one)?;
    } else {
        cs.blocks.iter_mut().try_for_each(solve_one)?;
    }
    #[cfg(not(feature = "faer-parallel"))]
    {
        let _ = threads;
        cs.blocks.iter_mut().try_for_each(solve_one)?;
    }
    for blk in &cs.blocks {
        for (&cell, &val) in blk.cells.iter().zip(&blk.x) {
            x[cell] = val;
        }
    }
    Ok(())
}

/// Extract exact storage diagonal `D_i = A_ii + sum_{j != i} A_ij` for an M-matrix `A = D + T`
/// and populate `inv_sqrt_d` in the factorization's permuted order (`+inf` for `D_i <= 0.0`).
/// Returns `false` if any off-diagonal entry is positive (non-M-matrix).
#[allow(clippy::needless_range_loop)]
fn build_storage_inv_sqrt_d(
    pattern: &CsrPattern,
    values: &[f64],
    perm_fwd: Option<&[u32]>,
    d_orig: &mut Vec<f64>,
    inv_sqrt_d: &mut Vec<f64>,
) -> bool {
    let n = pattern.n;
    d_orig.resize(n, 0.0);
    d_orig.fill(0.0);
    for i in 0..n {
        let start = pattern.row_ptr[i];
        d_orig[i] += values[start];
        for k in start + 1..pattern.row_ptr[i + 1] {
            let v = values[k];
            if v > 0.0 {
                return false;
            }
            d_orig[i] += v;
            d_orig[pattern.col_idx[k]] += v;
        }
    }
    inv_sqrt_d.resize(n, 0.0);
    match perm_fwd {
        Some(fwd) => {
            for (dst, &orig) in inv_sqrt_d.iter_mut().zip(fwd) {
                let d = d_orig[orig as usize];
                *dst = if d > 0.0 {
                    1.0 / d.sqrt()
                } else {
                    f64::INFINITY
                };
            }
        }
        None => {
            for (dst, &d) in inv_sqrt_d.iter_mut().zip(d_orig.iter()) {
                *dst = if d > 0.0 {
                    1.0 / d.sqrt()
                } else {
                    f64::INFINITY
                };
            }
        }
    }
    true
}

impl SymCsr {
    #[allow(clippy::needless_range_loop)]
    fn from_upper(pattern: &CsrPattern) -> Self {
        let n = pattern.n;
        let mut counts = vec![0usize; n + 1];
        for i in 0..n {
            let start = pattern.row_ptr[i];
            counts[i + 1] += 1;
            for k in start + 1..pattern.row_ptr[i + 1] {
                counts[i + 1] += 1;
                counts[pattern.col_idx[k] + 1] += 1;
            }
        }
        for i in 0..n {
            counts[i + 1] += counts[i];
        }
        let row_ptr = counts.clone();
        let total = row_ptr[n];
        let mut col_idx = vec![0u32; total];
        let mut val_idx = vec![0u32; total];
        for i in 0..n {
            let start = pattern.row_ptr[i];
            let pos = counts[i];
            col_idx[pos] = i as u32;
            val_idx[pos] = start as u32;
            counts[i] += 1;
            for k in start + 1..pattern.row_ptr[i + 1] {
                let j = pattern.col_idx[k];
                let pi = counts[i];
                col_idx[pi] = j as u32;
                val_idx[pi] = k as u32;
                counts[i] += 1;
                let pj = counts[j];
                col_idx[pj] = i as u32;
                val_idx[pj] = k as u32;
                counts[j] += 1;
            }
        }
        Self {
            row_ptr,
            col_idx,
            val_idx,
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn spmv_residual(
        &self,
        values: &[f64],
        x: &[f64],
        rhs: &[f64],
        r: &mut [f64],
        threads: usize,
    ) -> f64 {
        let n = self.row_ptr.len() - 1;
        #[cfg(feature = "faer-parallel")]
        if threads > 1 && n >= 40_000 {
            use rayon::prelude::*;
            const CHUNK: usize = 4096;
            return r
                .par_chunks_mut(CHUNK)
                .enumerate()
                .map(|(ci, r_chunk)| {
                    let r0 = ci * CHUNK;
                    let mut local_max = 0.0_f64;
                    for (off, ri) in r_chunk.iter_mut().enumerate() {
                        let i = r0 + off;
                        let mut acc = 0.0_f64;
                        for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                            acc += values[self.val_idx[k] as usize] * x[self.col_idx[k] as usize];
                        }
                        let val = rhs[i] - acc;
                        *ri = val;
                        local_max = local_max.max(val.abs());
                    }
                    local_max
                })
                .reduce(|| 0.0_f64, f64::max);
        }
        let _ = threads;
        let mut r_inf = 0.0_f64;
        for i in 0..n {
            let mut acc = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                acc += values[self.val_idx[k] as usize] * x[self.col_idx[k] as usize];
            }
            let val = rhs[i] - acc;
            r[i] = val;
            r_inf = r_inf.max(val.abs());
        }
        r_inf
    }

    /// `r = rhs - A x`; returns `|r|_inf` and the componentwise backward error
    /// `max_i |r_i| / (|A| |x| + |rhs|)_i`.
    fn residual_backward_error(
        &self,
        values: &[f64],
        x: &[f64],
        rhs: &[f64],
        r: &mut [f64],
        threads: usize,
    ) -> (f64, f64) {
        const CHUNK: usize = 4096;
        let run = |(c, r_chunk): (usize, &mut [f64])| {
            let (mut r_inf, mut error) = (0.0_f64, 0.0_f64);
            for (off, ri) in r_chunk.iter_mut().enumerate() {
                let i = c * CHUNK + off;
                let (mut acc, mut size) = (rhs[i], rhs[i].abs());
                for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let term = values[self.val_idx[k] as usize] * x[self.col_idx[k] as usize];
                    acc -= term;
                    size += term.abs();
                }
                *ri = acc;
                if acc != 0.0 {
                    r_inf = r_inf.max(acc.abs());
                    let e = acc.abs() / size;
                    // `max` would drop an error that is not a number.
                    error = if e.is_nan() {
                        f64::INFINITY
                    } else {
                        error.max(e)
                    };
                }
            }
            (r_inf, error)
        };
        let max = |a: (f64, f64), b: (f64, f64)| (a.0.max(b.0), a.1.max(b.1));
        #[cfg(feature = "faer-parallel")]
        if threads > 1 && r.len() >= 40_000 {
            use rayon::prelude::*;
            return r
                .par_chunks_mut(CHUNK)
                .enumerate()
                .map(run)
                .reduce(|| (0.0, 0.0), max);
        }
        let _ = threads;
        r.chunks_mut(CHUNK)
            .enumerate()
            .map(run)
            .fold((0.0, 0.0), max)
    }

    #[allow(clippy::needless_range_loop)]
    fn spmv_dot(&self, values: &[f64], p: &[f64], ap: &mut [f64], threads: usize) -> f64 {
        let n = self.row_ptr.len() - 1;
        #[cfg(feature = "faer-parallel")]
        if threads > 1 && n >= 40_000 {
            use rayon::prelude::*;
            const CHUNK: usize = 4096;
            return ap
                .par_chunks_mut(CHUNK)
                .enumerate()
                .map(|(ci, ap_chunk)| {
                    let r0 = ci * CHUNK;
                    let mut local_dot = 0.0_f64;
                    for (off, api) in ap_chunk.iter_mut().enumerate() {
                        let i = r0 + off;
                        let mut acc = 0.0_f64;
                        for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                            acc += values[self.val_idx[k] as usize] * p[self.col_idx[k] as usize];
                        }
                        *api = acc;
                        local_dot += p[i] * acc;
                    }
                    local_dot
                })
                .sum();
        }
        let _ = threads;
        let mut dot = 0.0_f64;
        for i in 0..n {
            let mut acc = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                acc += values[self.val_idx[k] as usize] * p[self.col_idx[k] as usize];
            }
            ap[i] = acc;
            dot += p[i] * acc;
        }
        dot
    }
}

fn par_dot(a: &[f64], b: &[f64], threads: usize) -> f64 {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && a.len() >= 64_000 {
        use rayon::prelude::*;
        const CHUNK: usize = 8192;
        return a
            .par_chunks(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .map(|(ac, bc)| ac.iter().zip(bc).map(|(&x, &y)| x * y).sum::<f64>())
            .sum();
    }
    let _ = threads;
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn par_axpy_p(p: &mut [f64], z: &[f64], beta: f64, threads: usize) {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && p.len() >= 64_000 {
        use rayon::prelude::*;
        const CHUNK: usize = 8192;
        p.par_chunks_mut(CHUNK)
            .zip(z.par_chunks(CHUNK))
            .for_each(|(pc, zc)| {
                for (pi, &zi) in pc.iter_mut().zip(zc) {
                    *pi = zi + beta * *pi;
                }
            });
        return;
    }
    let _ = threads;
    for (pi, &zi) in p.iter_mut().zip(z) {
        *pi = zi + beta * *pi;
    }
}

#[allow(clippy::needless_range_loop)]
fn par_update_xr(
    x: &mut [f64],
    r: &mut [f64],
    p: &[f64],
    ap: &[f64],
    alpha: f64,
    threads: usize,
) -> f64 {
    #[cfg(feature = "faer-parallel")]
    if threads > 1 && x.len() >= 64_000 {
        use rayon::prelude::*;
        const CHUNK: usize = 8192;
        return x
            .par_chunks_mut(CHUNK)
            .zip(r.par_chunks_mut(CHUNK))
            .zip(p.par_chunks(CHUNK))
            .zip(ap.par_chunks(CHUNK))
            .map(|(((xc, rc), pc), apc)| {
                let mut local_max = 0.0_f64;
                for i in 0..xc.len() {
                    xc[i] += alpha * pc[i];
                    let ri = rc[i] - alpha * apc[i];
                    rc[i] = ri;
                    local_max = local_max.max(ri.abs());
                }
                local_max
            })
            .reduce(|| 0.0_f64, f64::max);
    }
    let _ = threads;
    let mut r_inf = 0.0_f64;
    for i in 0..x.len() {
        x[i] += alpha * p[i];
        let ri = r[i] - alpha * ap[i];
        r[i] = ri;
        r_inf = r_inf.max(ri.abs());
    }
    r_inf
}

/// Rung 3: FP64 Preconditioned Conjugate Gradient with Tile-IC factor `M = L_tilde L_tilde^T`,
/// exact infinity-norm residual check (`<= tol * ||b||_inf`), and automatic fallback to full
/// exact Cholesky if convergence is not reached within `max_iters` (default `8`).
#[allow(clippy::needless_range_loop)]
fn solve_tile_ic_pcg(
    a: &mut Analysis,
    rhs: &[f64],
    x: &mut [f64],
    par_top_solve: usize,
) -> Result<(), SolverError> {
    let n = a.pattern.n;
    let tol = a.base_options.tile_ic_tol;
    let max_iters = a.base_options.tile_ic_max_iters;
    let threads = a.factor_threads;

    let sym_csr = a
        .sym_csr
        .get_or_insert_with(|| SymCsr::from_upper(&a.pattern));
    let Symbolic::Direct { symbolic, .. } = &a.symbolic else {
        return Err(SolverError::OutOfOrder("Tile-IC requires direct symbolic"));
    };

    // Initial guess: x_0 = M^{-1} b.
    {
        let stack = MemStack::new(&mut a.scratch);
        solve_1rhs_direct(
            symbolic,
            &a.values,
            rhs,
            x,
            &mut a.solve_x_perm,
            &mut a.solve_tmp,
            stack,
            a.subtree.as_mut(),
            par_top_solve,
        );
    }

    let b_inf = rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if b_inf == 0.0 {
        return Ok(());
    }

    a.pcg.r.resize(n, 0.0);
    a.pcg.z.resize(n, 0.0);
    a.pcg.p.resize(n, 0.0);
    a.pcg.ap.resize(n, 0.0);

    // r_0 = b - A x_0 (fused parallel SpMV + residual + infinity norm).
    let mut r_inf = sym_csr.spmv_residual(&a.input, x, rhs, &mut a.pcg.r, threads);
    if r_inf <= tol * b_inf {
        spd_reuse::count("faer.tile_ic.pcg_0iter");
        return Ok(());
    }

    let mut rz_old = 0.0_f64;
    let mut converged = false;
    for iter in 0..max_iters {
        spd_reuse::count("faer.tile_ic.pcg_iter");
        {
            let stack = MemStack::new(&mut a.scratch);
            solve_1rhs_direct(
                symbolic,
                &a.values,
                &a.pcg.r,
                &mut a.pcg.z,
                &mut a.solve_x_perm,
                &mut a.solve_tmp,
                stack,
                a.subtree.as_mut(),
                par_top_solve,
            );
        }
        let rz = par_dot(&a.pcg.r, &a.pcg.z, threads);
        if !rz.is_finite() || rz <= 0.0 {
            break;
        }
        if iter == 0 {
            a.pcg.p.copy_from_slice(&a.pcg.z);
        } else {
            let beta = rz / rz_old;
            par_axpy_p(&mut a.pcg.p, &a.pcg.z, beta, threads);
        }
        rz_old = rz;
        let pap = sym_csr.spmv_dot(&a.input, &a.pcg.p, &mut a.pcg.ap, threads);
        if !pap.is_finite() || pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        r_inf = par_update_xr(x, &mut a.pcg.r, &a.pcg.p, &a.pcg.ap, alpha, threads);
        if r_inf <= tol * b_inf {
            converged = true;
            break;
        }
    }
    if converged {
        return Ok(());
    }

    // Automatic fallback to full exact Cholesky factorization + solve.
    spd_reuse::count("faer.tile_ic.fallback");
    if let (Some(plan), Symbolic::Direct { symbolic, .. }) = (&mut a.subtree, &a.symbolic)
        && let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw()
    {
        let cfg = FactorConfig {
            serial: a.factor_threads <= 1,
            top_threads: a.top_threads,
            top_chunked: a.base_options.top_chunked,
            small_update: a.base_options.small_update,
            zero_prune: a.base_options.zero_prune || a.base_options.block_sparse,
            block_sparse: a.base_options.block_sparse,
            tile_ic_delta: 0.0,
            inv_sqrt_d: &[],
        };
        plan.factor(sym, &a.input, &mut a.values, cfg, None)
            .map_err(|row| SolverError::ZeroPivot { row })?;
        a.tile_ic_dropped = 0;
        let stack = MemStack::new(&mut a.scratch);
        solve_1rhs_direct(
            symbolic,
            &a.values,
            rhs,
            x,
            &mut a.solve_x_perm,
            &mut a.solve_tmp,
            stack,
            Some(plan),
            par_top_solve,
        );
        return Ok(());
    }
    Err(SolverError::Backend("Tile-IC fallback unavailable".into()))
}

/// Phase-profile builds: with `FAST_UNSTEADY_SPD_DUMP=<file>`, write one large system (the
/// matrix, its right-hand side) for offline solver benchmarks. `FAST_UNSTEADY_SPD_DUMP_CALL`
/// picks the solve (default 40), counting only matrices with at least
/// `FAST_UNSTEADY_SPD_DUMP_MIN_ROWS` rows (default 100,000).
///
/// Layout, little-endian: n and nnz as u64; row_ptr (n+1) and col_idx (nnz) as u64; values
/// (nnz) and rhs (n) as f64.
fn dump_system(pattern: &CsrPattern, values: &[f64], rhs: &[f64]) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let Some(path) = std::env::var_os("FAST_UNSTEADY_SPD_DUMP") else {
        return;
    };
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    if pattern.n < number("FAST_UNSTEADY_SPD_DUMP_MIN_ROWS", 100_000)
        || values.len() != pattern.nnz()
    {
        return;
    }
    if CALLS.fetch_add(1, Relaxed) + 1 != number("FAST_UNSTEADY_SPD_DUMP_CALL", 40) {
        return;
    }
    let mut out = Vec::new();
    for v in [pattern.n, pattern.nnz()]
        .iter()
        .chain(&pattern.row_ptr)
        .chain(&pattern.col_idx)
    {
        out.extend_from_slice(&(*v as u64).to_le_bytes());
    }
    for v in values.iter().chain(rhs) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Err(e) = std::fs::write(&path, out) {
        eprintln!("FAST_UNSTEADY_SPD_DUMP: {e}");
    }
}

/// Direct single-RHS solve `L L^T x = rhs` for u32-indexed `SymbolicCholesky`.
///
/// Permutes `rhs` directly into `x_perm` (avoiding `LltRef`'s redundant `x.copy_from_slice(rhs)`).
/// For simplicial factors this is bitwise identical to `LltRef::solve_in_place_with_conj`.
/// For supernodal factors this avoids `faer`'s dense BLAS dispatch on small/medium supernodes
/// (the loops are in `faer_subtree`; with a [`SubtreePlan`] they run subtree-parallel).
#[allow(clippy::too_many_arguments)]
fn solve_1rhs_direct(
    symbolic: &SymbolicCholesky<u32>,
    values: &[f64],
    rhs: &[f64],
    x_out: &mut [f64],
    x_perm: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    stack: &mut MemStack,
    subtree: Option<&mut SubtreePlan>,
    par_top_threads: usize,
) {
    let n = symbolic.nrows();
    if x_perm.len() < n {
        x_perm.resize(n, 0.0);
    }

    let x_buf: &mut [f64] = if let Some(perm) = symbolic.perm() {
        let fwd = perm.arrays().0;
        let xp = &mut x_perm[..n];
        #[cfg(feature = "faer-parallel")]
        if par_top_threads > 1 && n >= 100_000 {
            use rayon::prelude::*;
            const CHUNK: usize = 16_384;
            xp.par_chunks_mut(CHUNK)
                .zip(fwd.par_chunks(CHUNK))
                .for_each(|(xc, fc)| {
                    for (dst, &f) in xc.iter_mut().zip(fc) {
                        *dst = rhs[f as usize];
                    }
                });
        } else {
            for (dst, &f) in xp.iter_mut().zip(fwd) {
                *dst = rhs[f as usize];
            }
        }
        #[cfg(not(feature = "faer-parallel"))]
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
            if tmp.len() < n {
                tmp.resize(n, 0.0);
            }
            if let Some(plan) = subtree {
                plan.solve(sym, values, x_buf, tmp, par_top_threads);
            } else {
                let llt = supernodal::SupernodalLltRef::new(sym, values);
                let nsup = sym.n_supernodes();
                let x = x_buf.as_mut_ptr();
                // Forward solve: L y = b
                for s in 0..nsup {
                    let sup = llt.supernode(s);
                    let pat = sup.pattern();
                    // SAFETY: exclusive access to `x`, which holds every row of the pattern.
                    unsafe {
                        faer_subtree::forward_supernode(
                            sup.val(),
                            sup.start(),
                            pat,
                            pat.len(),
                            x,
                            std::ptr::null_mut(),
                            tmp,
                        );
                    }
                }
                // Backward solve: L^T x = y
                for s in (0..nsup).rev() {
                    let sup = llt.supernode(s);
                    // SAFETY: as above.
                    unsafe {
                        faer_subtree::backward_supernode(
                            sup.val(),
                            sup.start(),
                            sup.pattern(),
                            x,
                            tmp,
                        );
                    }
                }
            }
        }
    }

    if let Some(perm) = symbolic.perm() {
        let inv = perm.arrays().1;
        let xp = &x_perm[..n];
        #[cfg(feature = "faer-parallel")]
        if par_top_threads > 1 && n >= 100_000 {
            use rayon::prelude::*;
            const CHUNK: usize = 16_384;
            x_out
                .par_chunks_mut(CHUNK)
                .zip(inv.par_chunks(CHUNK))
                .for_each(|(xc, ic)| {
                    for (dst, &inv_i) in xc.iter_mut().zip(ic) {
                        *dst = xp[inv_i as usize];
                    }
                });
        } else {
            for (dst, &inv_i) in x_out.iter_mut().zip(inv) {
                *dst = xp[inv_i as usize];
            }
        }
        #[cfg(not(feature = "faer-parallel"))]
        for (dst, &inv_i) in x_out.iter_mut().zip(inv) {
            *dst = xp[inv_i as usize];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_factor_raw(
    symbolic: &Symbolic,
    factor_values: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    solve_x_perm: &mut Vec<f64>,
    solve_tmp: &mut Vec<f64>,
    scratch: &mut MemBuffer,
    subtree: Option<&mut SubtreePlan>,
    fast_1rhs_solve: bool,
    par_top_threads: usize,
) {
    let n = rhs.len();
    let _ = fast_1rhs_solve;
    let stack = MemStack::new(scratch);
    match symbolic {
        Symbolic::Wide { symbolic, .. } => {
            if solve_x_perm.len() < n {
                solve_x_perm.resize(n, 0.0);
            }
            let x_buf: &mut [f64] = if let Some(perm) = symbolic.perm() {
                let xp = &mut solve_x_perm[..n];
                for (dst, &f) in xp.iter_mut().zip(perm.arrays().0) {
                    *dst = rhs[f];
                }
                xp
            } else {
                x.copy_from_slice(rhs);
                x
            };
            match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(sym) => {
                    let this = simplicial::SimplicialLltRef::new(sym, factor_values);
                    let mat = MatMut::from_column_major_slice_mut(x_buf, n, 1);
                    this.solve_in_place_with_conj(Conj::No, mat, Par::Seq, stack);
                }
                SymbolicCholeskyRaw::Supernodal(sym) => {
                    faer_0fma::solve_supernodal_1rhs_generic(sym, factor_values, x_buf, solve_tmp);
                }
            }
            if let Some(perm) = symbolic.perm() {
                let xp = &solve_x_perm[..n];
                for (dst, &inv_i) in x.iter_mut().zip(perm.arrays().1) {
                    *dst = xp[inv_i];
                }
            }
        }
        Symbolic::Direct { symbolic, .. } => {
            solve_1rhs_direct(
                symbolic,
                factor_values,
                rhs,
                x,
                solve_x_perm,
                solve_tmp,
                stack,
                subtree,
                par_top_threads,
            );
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
        self.one_shot_comp = None;
        // Fast path: if this solver already holds the exact same pattern, reuse it in place.
        if let Some(a) = &self.analysis
            && &a.pattern == pattern
        {
            if spd_reuse::STATS {
                let key = spd_reuse::csr_key(pattern);
                spd_reuse::pattern("faer", key);
                spd_reuse::count("faer.cache_hit");
                self.counters.note_hit(true);
            }
            return Ok(());
        }
        pattern.validate_spd_upper()?;
        let faer_options = self.options_for(pattern.n);
        let options = spd_reuse::options();
        let cached = options.pattern_cache && self.own_options.is_none();
        if spd_reuse::STATS || cached {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("faer", key);
            if cached {
                self.park();
                let same = |a: &Analysis| a.base_options == faer_options && &a.pattern == pattern;
                if let Some(mut found) = PARKED.with(|p| p.borrow_mut().take(key, same)) {
                    spd_reuse::count("faer.cache_hit");
                    self.counters.note_hit(true);
                    // The solve that parked it may be another one.
                    found.count_in(&self.counters);
                    self.analysis = Some(found);
                    return Ok(());
                }
                spd_reuse::count("faer.cache_miss");
                self.counters.note_hit(false);
            }
        }
        self.counters.note_work(1, 0, 0);
        let _timer = spd_reuse::timer("faer.symbolic");
        let (symbolic, layout, factor_threads) = Self::symbolic(pattern, &faer_options)?;
        let supernodal = symbolic.supernodal();
        // Build the supernodal plan for 1-thread direct supernodal solves too so `serial_plan`
        // uses our 0-FMA SSE2/AVX2/AVX-512F blocked kernels (`faer_0fma`) instead of `faer`'s
        // `no_std` scalar `gemm` fallback, keeping `threads = 1` and `threads > 1` bitwise equal.
        let plan = match &symbolic {
            Symbolic::Direct { symbolic, .. } if faer_options.subtree => match symbolic.raw() {
                SymbolicCholeskyRaw::Supernodal(sym) => SubtreePlan::new(
                    sym,
                    symbolic.perm().map(|p| p.arrays().1),
                    &pattern.row_ptr,
                    &pattern.col_idx,
                    factor_threads,
                ),
                SymbolicCholeskyRaw::Simplicial(_) => None,
            },
            _ => None,
        };
        // One thread keeps the serial solve loops, so its solutions do not change.
        let (subtree, serial_plan) = if factor_threads > 1 {
            (plan, None)
        } else {
            (None, plan)
        };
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
        let reuse = faer_options.reuse;
        let transpose = if reuse.enabled && pattern.n >= reuse.min_rows && factor_threads > 1 {
            pcg::SymTranspose::new(pattern)
        } else {
            None
        };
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
            // The fork's small-supernode path lives in faer's own solve.
            fast_1rhs_solve: faer_options.fast_1rhs_solve && !faer_options.small_rhs,
            subtree,
            top_threads: if faer_options.top_parallel {
                factor_threads
            } else {
                1
            },
            flush: faer_options.flush_subnormals,
            base_options: faer_options,
            strip_mode: StripMode::Full,
            strip_coupled: Vec::new(),
            strip_diag_vals: Vec::new(),
            stripped: None,
            comp_split: None,
            tile_ic_dropped: 0,
            sym_csr: None,
            pcg: PcgScratch::default(),
            diag_calls: 0,
            diag_prev_edge_hash: 0,
            reuse,
            transpose,
            pcg_scratch: pcg::PcgScratch::default(),
            reuse_chain: 0,
            reuse_active: false,
            current_values: Vec::new(),
            woodbury: woodbury::PathWoodbury::default(),
            woodbury_active: false,
            woodbury_changes: Vec::new(),
            woodbury_residual: Vec::new(),
            woodbury_step: Vec::new(),
            serial_plan,
            path_changed: Vec::new(),
        });
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        self.one_shot_comp = None;
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if matrix.pattern != a.pattern || matrix.values.len() != a.pattern.nnz() {
            a.factored = false;
            a.reuse_active = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        self.factor_values(&matrix.values)
    }

    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        let a = self
            .analysis
            .as_mut()
            .ok_or(SolverError::OutOfOrder("factor before analyze"))?;
        if matrix.pattern != a.pattern || matrix.values.len() != a.pattern.nnz() {
            a.factored = false;
            a.reuse_active = false;
            return Err(SolverError::DimensionMismatch(
                "values or pattern differ from analysis".into(),
            ));
        }
        self.factor_solve_analyzed(matrix, rhs, x)
    }

    fn factor_solve_analyzed(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.one_shot_comp = None;
        let same_step = std::mem::take(&mut self.diag_only_hint);
        if (same_step && self.try_woodbury_solve(&matrix.values, rhs, x)?)
            || self.try_reused_solve(&matrix.values, rhs, x)?
        {
            self.counters.note_work(0, 0, 1);
            return Ok(());
        }
        self.factor_values_hinted(&matrix.values, same_step)?;
        self.solve(rhs, x)?;
        #[cfg(feature = "solver-stats")]
        self.report_shadow(&matrix.values, rhs, x)?;
        Ok(())
    }

    fn hint_next_solve(&mut self, diag_only: bool, _tol_scale: f64) {
        self.diag_only_hint = diag_only;
    }

    #[allow(clippy::needless_range_loop)]
    fn analyze_and_factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        let faer_options = self.own_options.unwrap_or_else(|| *self::options());
        let min_rows = faer_options.strip_min_rows.min(2_000);
        if faer_options.comp_split != CompSplitMode::Off && matrix.pattern.n >= min_rows {
            matrix.pattern.validate_spd_upper()?;
            if matrix.values.len() != matrix.pattern.nnz() {
                return Err(SolverError::DimensionMismatch(
                    "values or pattern differ from analysis".into(),
                ));
            }
            if matrix.values.iter().any(|v| !v.is_finite()) {
                return Err(SolverError::Backend(
                    "SPD matrix contains a non-finite value".into(),
                ));
            }
            let _comp_timer = spd_reuse::timer("faer.comp_split.oneshot");
            let n = matrix.pattern.n;
            let row_ptr = &matrix.pattern.row_ptr;
            let mut nz_edges = 0usize;
            for i in 0..n {
                for k in row_ptr[i] + 1..row_ptr[i + 1] {
                    if matrix.values[k] != 0.0 {
                        nz_edges += 1;
                    }
                }
            }
            if nz_edges == 0 {
                let mut diag_vals = Vec::with_capacity(n);
                for (i, &start) in row_ptr.iter().enumerate().take(n) {
                    let d = matrix.values[start];
                    if d <= 0.0 || !d.is_finite() {
                        return Err(SolverError::ZeroPivot { row: i });
                    }
                    diag_vals.push(d);
                }
                self.park();
                self.one_shot_comp = Some(OneShotComp::DiagonalOnly(diag_vals));
                spd_reuse::count("faer.comp.oneshot_diag");
                return self.solve(rhs, x);
            }
            let threads = faer_options.factor_threads(n);
            if let Some(cs) = build_comp_split(
                &matrix.pattern,
                &matrix.values,
                0,
                faer_options,
                threads,
                None,
            )? {
                self.park();
                self.one_shot_comp = Some(OneShotComp::CompSplit {
                    n,
                    threads,
                    state: cs,
                });
                spd_reuse::count("faer.comp.oneshot_hit");
                return self.solve(rhs, x);
            }
        }
        self.analyze(&matrix.pattern)?;
        self.factor_solve_analyzed(matrix, rhs, x)
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        self.counters.note_work(0, 0, 1);
        if let Some(one_shot) = self.one_shot_comp.as_mut() {
            let _timer = spd_reuse::timer("faer.solve");
            match one_shot {
                OneShotComp::DiagonalOnly(diag) => {
                    if rhs.len() != diag.len() || x.len() != diag.len() {
                        return Err(SolverError::DimensionMismatch("vector length".into()));
                    }
                    for (xi, (&bi, &di)) in x.iter_mut().zip(rhs.iter().zip(diag.iter())) {
                        *xi = bi / di;
                    }
                }
                OneShotComp::CompSplit { n, threads, state } => {
                    if rhs.len() != *n || x.len() != *n {
                        return Err(SolverError::DimensionMismatch("vector length".into()));
                    }
                    solve_comp_split(state, rhs, x, *threads)?;
                }
            }
            return Ok(());
        }
        if self
            .analysis
            .as_ref()
            .is_some_and(|a| a.factored && a.woodbury_active)
        {
            return self.woodbury_resolve(rhs, x);
        }
        let reuse_active = self
            .analysis
            .as_ref()
            .filter(|a| a.factored)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?
            .reuse_active;
        if reuse_active {
            // A previous factor_solve reused L for `current_values`; solve the same system via
            // PCG, falling back to exact factorization of `current_values` if needed.
            let a = self.analysis.as_mut().unwrap();
            let n = a.pattern.n;
            if rhs.len() != n || x.len() != n {
                return Err(SolverError::DimensionMismatch("vector length".into()));
            }
            let par_top_solve = if a.base_options.par_top_solve {
                a.top_threads
            } else {
                1
            };
            let converged = {
                let _timer = spd_reuse::timer("faer.reuse_pcg");
                let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
                let settings = pcg::PcgSettings {
                    tol: a.reuse.tol,
                    max_iters: a.reuse.max_iters,
                    abort_iter1: a.reuse.abort_iter1,
                    abort_iter2: a.reuse.abort_iter2,
                    diag_scale: a.reuse.diag_scale,
                    threads: a.factor_threads,
                };
                let Analysis {
                    pattern,
                    symbolic,
                    values: factor_values,
                    scratch,
                    solve_x_perm,
                    solve_tmp,
                    subtree,
                    fast_1rhs_solve,
                    transpose,
                    pcg_scratch,
                    current_values,
                    ..
                } = a;
                matches!(
                    pcg::solve(
                        pattern,
                        transpose.as_ref(),
                        current_values,
                        rhs,
                        x,
                        settings,
                        pcg_scratch,
                        |b_in, z_out| {
                            solve_factor_raw(
                                symbolic,
                                factor_values,
                                b_in,
                                z_out,
                                solve_x_perm,
                                solve_tmp,
                                scratch,
                                subtree.as_mut(),
                                *fast_1rhs_solve,
                                par_top_solve,
                            );
                        },
                    ),
                    pcg::PcgOutcome::Converged { .. }
                )
            };
            if converged {
                return Ok(());
            }
            let values = std::mem::take(&mut self.analysis.as_mut().unwrap().current_values);
            self.factor_values(&values)?;
        }
        let a = self
            .analysis
            .as_mut()
            .filter(|a| a.factored)
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let n = a.pattern.n;
        if rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        if spd_reuse::STATS && a.input.len() == a.pattern.nnz() {
            dump_system(&a.pattern, &a.input, rhs);
        }
        let _timer = spd_reuse::timer("faer.solve");
        match a.strip_mode {
            StripMode::DiagonalOnly => {
                for (xi, (&bi, &di)) in x.iter_mut().zip(rhs.iter().zip(&a.strip_diag_vals)) {
                    *xi = bi / di;
                }
                return Ok(());
            }
            StripMode::Subsolver => {
                let st = a
                    .stripped
                    .as_mut()
                    .ok_or(SolverError::OutOfOrder("missing stripped subsolver"))?;
                for (dst, &cell) in st.sub_rhs.iter_mut().zip(&st.sub_cells) {
                    *dst = rhs[cell];
                }
                st.sub_solver.solve(&st.sub_rhs, &mut st.sub_x)?;
                for ((xi, &pos), (&bi, &di)) in x
                    .iter_mut()
                    .zip(&st.in_sub)
                    .zip(rhs.iter().zip(&a.strip_diag_vals))
                {
                    *xi = if pos == u32::MAX {
                        bi / di
                    } else {
                        st.sub_x[pos as usize]
                    };
                }
                return Ok(());
            }
            StripMode::CompSplit => {
                let cs = a
                    .comp_split
                    .as_mut()
                    .ok_or(SolverError::OutOfOrder("missing comp_split state"))?;
                solve_comp_split(cs, rhs, x, a.factor_threads)?;
                return Ok(());
            }
            StripMode::Full => {}
        }
        let _flush = fp_mode::Scope::new(a.flush, a.factor_threads > 1);
        let par_top_solve = if a.base_options.par_top_solve {
            a.top_threads
        } else {
            1
        };
        if a.tile_ic_dropped > 0 {
            return solve_tile_ic_pcg(a, rhs, x, par_top_solve);
        }
        solve_factor_raw(
            &a.symbolic,
            &a.values,
            rhs,
            x,
            &mut a.solve_x_perm,
            &mut a.solve_tmp,
            &mut a.scratch,
            a.subtree.as_mut(),
            a.fast_1rhs_solve,
            par_top_solve,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "faer-parallel")]
    #[test]
    fn a_mesh_takes_the_parallel_factorization_from_its_size_and_threads() {
        let of = |threads, rows| {
            let options = FaerOptions {
                threads,
                ..FaerOptions::default()
            };
            (options, options.for_mesh(rows))
        };
        for (threads, rows) in [
            (8, MESH_PAR_MIN_ROWS - 1),
            (MESH_PAR_THREADS - 1, MESH_PAR_MIN_ROWS),
            (1, 1_000_000),
        ] {
            let (own, mesh) = of(threads, rows);
            assert_eq!(own, mesh, "{threads} threads, {rows} rows");
        }
        for (threads, rows, used) in [
            (MESH_PAR_THREADS, MESH_PAR_MIN_ROWS, MESH_PAR_THREADS),
            (8, MESH_PAR_MIN_ROWS, MESH_PAR_THREADS),
            (2, DEFAULT_PAR_MIN_ROWS, 2),
            (8, MESH_PAR_ALL_ROWS, 8),
        ] {
            let (_, mesh) = of(threads, rows);
            assert_eq!(mesh.supernodal, Supernodal::Supernodal);
            assert!(mesh.use_nd(rows));
            assert_eq!(
                mesh.factor_threads(rows),
                used,
                "{threads} threads, {rows} rows"
            );
        }
        // A choice from the environment stays.
        let amd = FaerOptions {
            threads: 8,
            ordering: Ordering::Amd,
            ..FaerOptions::default()
        };
        assert_eq!(amd.for_mesh(50_000), amd);
        let off = FaerOptions {
            threads: 8,
            mesh_parallel: false,
            ..FaerOptions::default()
        };
        assert_eq!(off.for_mesh(50_000), off);
    }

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
                subtree: None,
                top_threads: 1,
                flush: false,
                base_options: FaerOptions::default(),
                strip_mode: StripMode::Full,
                strip_coupled: Vec::new(),
                strip_diag_vals: Vec::new(),
                stripped: None,
                comp_split: None,
                tile_ic_dropped: 0,
                sym_csr: None,
                pcg: PcgScratch::default(),
                diag_calls: 0,
                diag_prev_edge_hash: 0,
                reuse: ReuseOptions::off(),
                transpose: None,
                pcg_scratch: pcg::PcgScratch::default(),
                reuse_chain: 0,
                reuse_active: false,
                current_values: Vec::new(),
                woodbury: woodbury::PathWoodbury::default(),
                woodbury_active: false,
                woodbury_changes: Vec::new(),
                woodbury_residual: Vec::new(),
                woodbury_step: Vec::new(),
                serial_plan: None,
                path_changed: Vec::new(),
            }),
            one_shot_comp: None,
            own_options: None,
            mesh: false,
            diag_only_hint: false,
            counters: Default::default(),
            #[cfg(feature = "solver-stats")]
            shadow: None,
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
            let (simplicial_plan, layout) = match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        &matrix.pattern,
                        symbolic.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<u32, f64>(n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            (
                Symbolic::Direct {
                    symbolic,
                    simplicial_plan,
                },
                layout,
            )
        } else {
            let wide = factorize_symbolic_cholesky(
                as_lower_csc(&matrix.pattern),
                Side::Lower,
                Default::default(),
                params,
            )
            .unwrap();
            let (simplicial_plan, layout) = match wide.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        &matrix.pattern,
                        wide.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            (
                Symbolic::Wide {
                    symbolic: wide,
                    simplicial_plan,
                },
                layout,
            )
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
                subtree: None,
                top_threads: 1,
                flush: false,
                base_options: FaerOptions::default(),
                strip_mode: StripMode::Full,
                strip_coupled: Vec::new(),
                strip_diag_vals: Vec::new(),
                stripped: None,
                comp_split: None,
                tile_ic_dropped: 0,
                sym_csr: None,
                pcg: PcgScratch::default(),
                diag_calls: 0,
                diag_prev_edge_hash: 0,
                reuse: ReuseOptions::off(),
                transpose: None,
                pcg_scratch: pcg::PcgScratch::default(),
                reuse_chain: 0,
                reuse_active: false,
                current_values: Vec::new(),
                woodbury: woodbury::PathWoodbury::default(),
                woodbury_active: false,
                woodbury_changes: Vec::new(),
                woodbury_residual: Vec::new(),
                woodbury_step: Vec::new(),
                serial_plan: None,
                path_changed: Vec::new(),
            }),
            one_shot_comp: None,
            own_options: None,
            mesh: false,
            diag_only_hint: false,
            counters: Default::default(),
            #[cfg(feature = "solver-stats")]
            shadow: None,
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

    fn run(solver: &mut FaerSpdSolver, matrix: &CsrMatrix) -> (Vec<f64>, Vec<f64>) {
        let rhs: Vec<f64> = (0..matrix.pattern.n)
            .map(|i| (i % 11) as f64 - 5.0)
            .collect();
        let mut x = vec![0.0; rhs.len()];
        solver.factor(matrix).unwrap();
        solver.solve(&rhs, &mut x).unwrap();
        (solver.factor_values_slice().unwrap().to_vec(), x)
    }

    /// Two solves that run at once, step for step, each report their own counts alone; a later
    /// solve on one of the threads reuses its parked analysis and starts from zero.
    #[test]
    fn solves_at_once_do_not_count_into_each_other() {
        let step = std::sync::Barrier::new(2);
        let solve = |side: usize, repeats: u64| {
            let counters = std::sync::Arc::new(spd_reuse::Counters::default());
            counters.install(|| {
                let (a, b) = (grid(side, 1), grid(side + 1, 2));
                let mut solver = FaerSpdSolver::default();
                for round in 0..40 {
                    step.wait();
                    // Two new patterns, then the parked one of each in turn.
                    let matrix = if round % 2 == 0 { &a } else { &b };
                    solver.analyze(&matrix.pattern).unwrap();
                    for _ in 0..=repeats {
                        run(&mut solver, matrix);
                    }
                }
                assert_eq!(solver.reuse_stats(), counters.stats());
            });
            counters.stats()
        };
        let expected = |repeats: u64, stats: spd_reuse::CacheStats| spd_reuse::CacheStats {
            hits: 38,
            misses: 2,
            // A parked factor keeps its values, so only the first factor of each pattern is new.
            skipped_factorizations: 40 * (repeats + 1) - 2,
            peak_bytes: stats.peak_bytes,
            ..Default::default()
        };
        std::thread::scope(|scope| {
            let one = scope.spawn(|| solve(6, 0));
            let other = scope.spawn(|| solve(20, 3));
            let (one, other) = (one.join().unwrap(), other.join().unwrap());
            assert_eq!(one, expected(0, one));
            assert_eq!(other, expected(3, other));
            assert!(0 < one.peak_bytes && one.peak_bytes < other.peak_bytes);
        });

        let matrix = grid(9, 5);
        let count = || {
            let counters = std::sync::Arc::new(spd_reuse::Counters::default());
            counters.install(|| run(&mut analysed(&matrix), &matrix));
            counters.stats()
        };
        let (first, second) = (count(), count());
        assert_eq!((first.hits, first.misses), (0, 1));
        assert_eq!((second.hits, second.misses), (1, 0));
        assert_eq!(second.skipped_factorizations, 1);
    }

    fn analysed(matrix: &CsrMatrix) -> FaerSpdSolver {
        let mut solver = FaerSpdSolver::default();
        solver.analyze(&matrix.pattern).unwrap();
        solver
    }

    fn supernodal_options(threads: usize, subtree: bool) -> FaerOptions {
        FaerOptions {
            supernodal: Supernodal::Supernodal,
            threads,
            par_min_rows: 0,
            subtree,
            zero_prune: false,
            par_top_solve: false,
            comp_split: CompSplitMode::Off,
            ..FaerOptions::default()
        }
    }

    /// A later Newton iterate that changes a few diagonal entries is solved by the Path-Woodbury
    /// update of the kept factor to rounding of a fresh factorization's solution, on the serial
    /// and the subtree-parallel solve, with or without nested dissection; `solve` keeps the
    /// updated matrix, and an update over the rank limit refactors.
    #[test]
    fn path_woodbury_matches_a_fresh_factorization() {
        let _guard = FAST_PATH.lock().unwrap();
        for (side, ordering, threads, subtree) in [
            (60, Ordering::Amd, 1, false),
            (150, Ordering::NestedDissection { min_rows: 0 }, 1, false),
            (150, Ordering::NestedDissection { min_rows: 0 }, 4, true),
        ] {
            let base = grid(side, 23);
            let n = base.pattern.n;
            let options = FaerOptions {
                ordering,
                woodbury: WoodburyOptions {
                    max_rank: 24,
                    min_rows: 0,
                    ..WoodburyOptions::default()
                },
                ..supernodal_options(threads, subtree)
            };
            let mut held = FaerSpdSolver::with_options(options);
            held.analyze(&base.pattern).unwrap();
            let rhs: Vec<f64> = (0..n).map(|i| (i % 13) as f64 - 6.0).collect();
            let mut x = vec![0.0; n];
            held.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
            // The storage part of a diagonal entry grows (up to a thousandfold), shrinks and
            // comes back to the factored value, across iterates.
            let mut matrix = base.clone();
            for (iterate, rows) in [
                vec![3, n / 2, n - 1],
                vec![7, n / 3, n / 2 + side, n - side],
                vec![n / 2, 11, 2 * n / 3],
            ]
            .into_iter()
            .enumerate()
            {
                for (j, &row) in rows.iter().enumerate() {
                    let entry = matrix.pattern.row_ptr[row];
                    let storage = [25.0, 0.0, 3.5, 0.2][(iterate + j) % 4];
                    matrix.values[entry] = base.values[entry] + storage;
                }
                held.hint_next_solve(true, 1.0);
                held.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
                assert!(
                    held.analysis.as_ref().unwrap().woodbury_active,
                    "update {side} {threads} {iterate}"
                );
                let mut fresh = FaerSpdSolver::with_options(FaerOptions {
                    woodbury: WoodburyOptions::default(),
                    ..options
                });
                fresh.analyze(&matrix.pattern).unwrap();
                let mut x_ref = vec![0.0; n];
                fresh
                    .factor_solve_analyzed(&matrix, &rhs, &mut x_ref)
                    .unwrap();
                let scale = x_ref.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let err = x
                    .iter()
                    .zip(&x_ref)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    err <= 1e-11 * scale,
                    "x {side} {threads} {iterate}: {err:e}"
                );
                // The same matrix with a new right-hand side.
                let rhs2: Vec<f64> = rhs.iter().map(|v| 0.5 * v + 1.0).collect();
                let (mut y, mut y_ref) = (vec![0.0; n], vec![0.0; n]);
                held.solve(&rhs2, &mut y).unwrap();
                fresh.solve(&rhs2, &mut y_ref).unwrap();
                let err = y
                    .iter()
                    .zip(&y_ref)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    err <= 1e-11 * scale.max(1.0),
                    "y {side} {threads} {iterate}"
                );
                fresh.analysis = None;
            }
            // Over the rank limit: a fresh factorization, bitwise.
            for row in (0..n).step_by(n / 40) {
                let entry = matrix.pattern.row_ptr[row];
                matrix.values[entry] *= 1.25;
            }
            held.hint_next_solve(true, 1.0);
            held.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
            assert!(!held.analysis.as_ref().unwrap().woodbury_active);
            let mut fresh = FaerSpdSolver::with_options(options);
            fresh.analyze(&matrix.pattern).unwrap();
            let mut x_ref = vec![0.0; n];
            fresh
                .factor_solve_analyzed(&matrix, &rhs, &mut x_ref)
                .unwrap();
            assert!(spd_reuse::bitwise_equal(&x, &x_ref), "refactor {side}");
            // Without the hint (a new time step) the solver refactors.
            let entry = matrix.pattern.row_ptr[5];
            matrix.values[entry] *= 2.0;
            held.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
            assert!(!held.analysis.as_ref().unwrap().woodbury_active);
            held.analysis = None;
            fresh.analysis = None;
        }
    }

    /// A diagonal entry that shrinks by many orders of magnitude cancels digits in the small
    /// solve. Refinement brings the solution to a componentwise backward error of a few units
    /// in the last place; with a low amplification limit the solver refactors instead.
    #[test]
    fn path_woodbury_refines_a_cancelled_update() {
        let _guard = FAST_PATH.lock().unwrap();
        let mut base = grid(150, 5);
        let n = base.pattern.n;
        let rows = [17, n / 3, n / 2, n - 9];
        let small: Vec<f64> = rows
            .iter()
            .map(|&r| base.values[base.pattern.row_ptr[r]])
            .collect();
        for &r in &rows {
            base.values[base.pattern.row_ptr[r]] = 3e6;
        }
        let mut matrix = base.clone();
        for (&r, &v) in rows.iter().zip(&small) {
            matrix.values[matrix.pattern.row_ptr[r]] = v;
        }
        let rhs: Vec<f64> = (0..n).map(|i| (i % 13) as f64 - 6.0).collect();
        let run = |refine_steps: usize, max_amplification: f64| {
            let mut solver = FaerSpdSolver::with_options(FaerOptions {
                ordering: Ordering::NestedDissection { min_rows: 0 },
                woodbury: WoodburyOptions {
                    max_rank: 24,
                    min_rows: 0,
                    guard_tol: 1.0,
                    refine_steps,
                    max_amplification,
                    ..WoodburyOptions::default()
                },
                ..supernodal_options(1, false)
            });
            solver.analyze(&base.pattern).unwrap();
            let mut x = vec![0.0; n];
            solver.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
            solver.hint_next_solve(true, 1.0);
            solver.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
            let active = solver.analysis.as_ref().unwrap().woodbury_active;
            solver.analysis = None;
            let mut r = vec![0.0; n];
            let (_, error) = SymCsr::from_upper(&matrix.pattern).residual_backward_error(
                &matrix.values,
                &x,
                &rhs,
                &mut r,
                1,
            );
            (active, error)
        };
        let (active, plain) = run(0, f64::INFINITY);
        assert!(active && plain > 1e-13, "plain {plain:e}");
        let (active, refined) = run(2, f64::INFINITY);
        assert!(active && refined < 1e-14, "refined {refined:e}");
        assert!(!run(2, 1e3).0);
    }

    /// Refactoring only the paths of the changed entries gives bitwise the factor and the
    /// solution of a full factorization, at one thread and several, with and without zero
    /// pruning, over a chain of iterates; it keeps some supernodes; and it reports the same
    /// non-positive pivot.
    #[test]
    fn path_refactorization_is_bitwise() {
        let _guard = FAST_PATH.lock().unwrap();
        let side = 150;
        for (threads, zero_prune) in [(1, false), (1, true), (4, false), (4, true)] {
            let mut base = grid(side, 31);
            let n = base.pattern.n;
            // A dry block: rows without coupling.
            for i in n / 4..n / 3 {
                for k in base.pattern.row_ptr[i] + 1..base.pattern.row_ptr[i + 1] {
                    base.values[k] = 0.0;
                }
            }
            let options = |path_refactor| FaerOptions {
                ordering: Ordering::NestedDissection { min_rows: 0 },
                zero_prune,
                path_refactor,
                ..supernodal_options(threads, true)
            };
            let mut held = FaerSpdSolver::with_options(options(true));
            held.analyze(&base.pattern).unwrap();
            let rhs: Vec<f64> = (0..n).map(|i| (i % 13) as f64 - 6.0).collect();
            let (mut x, mut x_ref) = (vec![0.0; n], vec![0.0; n]);
            held.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
            let mut matrix = base.clone();
            for (iterate, rows) in [
                vec![3],
                vec![7, n / 3 - 2, n / 2 + side, n - side],
                (n / 2..n / 2 + 400).collect(),
                vec![11, 2 * n / 3],
                Vec::new(),
            ]
            .into_iter()
            .enumerate()
            {
                for (j, &row) in rows.iter().enumerate() {
                    let entry = matrix.pattern.row_ptr[row];
                    matrix.values[entry] =
                        base.values[entry] + [25.0, 1e-3, 3.5, 4e5][(iterate + j) % 4];
                }
                if iterate == 3 {
                    // The marking does not rely on the changes being diagonal.
                    let entry = matrix.pattern.row_ptr[11] + 1;
                    matrix.values[entry] *= 0.5;
                }
                held.hint_next_solve(true, 1.0);
                held.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
                let mut fresh = FaerSpdSolver::with_options(options(false));
                fresh.analyze(&matrix.pattern).unwrap();
                fresh
                    .factor_solve_analyzed(&matrix, &rhs, &mut x_ref)
                    .unwrap();
                let what = format!("threads {threads} prune {zero_prune} iterate {iterate}");
                assert!(
                    spd_reuse::bitwise_equal(
                        held.factor_values_slice().unwrap(),
                        fresh.factor_values_slice().unwrap()
                    ),
                    "factor {what}"
                );
                assert!(spd_reuse::bitwise_equal(&x, &x_ref), "solution {what}");
                let a = held.analysis.as_ref().unwrap();
                if a.path_refactor() {
                    assert!(
                        a.path_changed.contains(&0) && a.path_changed.contains(&1),
                        "marks {what}"
                    );
                }
                fresh.analysis = None;
            }
            // A pivot failure inside a path, then a full factorization again.
            let entry = matrix.pattern.row_ptr[n / 2];
            let kept = std::mem::replace(&mut matrix.values[entry], -1.0);
            held.hint_next_solve(true, 1.0);
            let error = held.factor_solve_analyzed(&matrix, &rhs, &mut x);
            let mut fresh = FaerSpdSolver::with_options(options(false));
            fresh.analyze(&matrix.pattern).unwrap();
            assert!(error.is_err());
            assert_eq!(
                error,
                fresh.factor_solve_analyzed(&matrix, &rhs, &mut x_ref)
            );
            matrix.values[entry] = kept;
            held.hint_next_solve(true, 1.0);
            held.factor_solve_analyzed(&matrix, &rhs, &mut x).unwrap();
            fresh
                .factor_solve_analyzed(&matrix, &rhs, &mut x_ref)
                .unwrap();
            assert!(spd_reuse::bitwise_equal(&x, &x_ref), "after the failure");
            held.analysis = None;
            fresh.analysis = None;
        }
    }

    /// The subtree-parallel factor and solve are bitwise the serial 0-FMA ones, with AMD and
    /// nested dissection, agree with faer's scalar fallback to rounding, and report the serial
    /// loop's non-positive pivot.
    #[test]
    fn subtree_factor_and_solve_are_bitwise() {
        let _guard = FAST_PATH.lock().unwrap();
        for (side, ordering) in [
            (60, Ordering::Amd),
            (150, Ordering::Auto),
            (160, Ordering::NestedDissection { min_rows: 0 }),
        ] {
            let matrix = grid(side, 17);
            let solver = |threads, subtree| {
                let mut s = FaerSpdSolver::with_options(FaerOptions {
                    ordering,
                    ..supernodal_options(threads, subtree)
                });
                s.analyze(&matrix.pattern).unwrap();
                s
            };
            let mut serial = solver(1, true);
            let (l, x) = run(&mut serial, &matrix);
            // Cross-check the 0-FMA serial supernodal plan against faer's unblocked reference path
            // on every defined entry (lower triangle + below-diagonal of each supernode; faer's
            // fallback leaves the strict upper triangle of `top` unspecified) and on the solution.
            let mut faer_ref = solver(1, false);
            let (l_ref, x_ref) = run(&mut faer_ref, &matrix);
            let mut l_scale = 1.0_f64;
            let mut l_err = 0.0_f64;
            if let Symbolic::Direct { symbolic, .. } = &serial.analysis.as_ref().unwrap().symbolic
                && let SymbolicCholeskyRaw::Supernodal(sym) = symbolic.raw()
            {
                let begin = sym.supernode_begin();
                let end = sym.supernode_end();
                let vp = sym.col_ptr_for_val();
                for s in 0..sym.n_supernodes() {
                    let ncols = (end[s] - begin[s]) as usize;
                    let nrows = ncols + sym.supernode(s).pattern().len();
                    let base = vp[s] as usize;
                    for j in 0..ncols {
                        for i in j..nrows {
                            let idx = base + j * nrows + i;
                            l_scale = l_scale.max(l_ref[idx].abs());
                            l_err = l_err.max((l[idx] - l_ref[idx]).abs());
                        }
                    }
                }
            }
            assert!(l_err <= 1e-12 * l_scale, "L vs faer_ref {side}: {l_err:e}");
            let x_scale = x_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            let x_err = x
                .iter()
                .zip(&x_ref)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(x_err <= 1e-12 * x_scale, "x vs faer_ref {side}: {x_err:e}");

            for threads in [2, 3, 8] {
                let mut parallel = solver(threads, true);
                let shape = parallel.factor_shape().unwrap();
                assert!(shape.supernodal);
                #[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
                assert!(shape.subtree.is_some_and(|(tasks, _, _)| tasks > 1));
                // Twice: the second run reuses the plan and its work arrays.
                for _ in 0..2 {
                    let (l_par, x_par) = run(&mut parallel, &matrix);
                    assert!(spd_reuse::bitwise_equal(&l, &l_par), "L {side} {threads}");
                    assert!(spd_reuse::bitwise_equal(&x, &x_par), "x {side} {threads}");
                }
                for target in [0, side * side / 2, side * side - 1] {
                    let mut bad = matrix.clone();
                    let entry = bad.pattern.row_ptr[target];
                    bad.values[entry] = -1.0;
                    assert_eq!(
                        parallel.factor(&bad),
                        serial.factor(&bad),
                        "pivot {side} {threads} {target}"
                    );
                }
            }
        }
    }

    /// A new time step changes only values (the diagonal storage term and the conductances):
    /// one analysis serves every `dt`, with the bits of a fresh analysis.
    #[test]
    fn a_new_time_step_reuses_the_analysis() {
        let _guard = FAST_PATH.lock().unwrap();
        let base = grid(90, 5);
        for (threads, subtree) in [(1, false), (4, true)] {
            let options = supernodal_options(threads, subtree);
            let mut held = FaerSpdSolver::with_options(options);
            held.analyze(&base.pattern).unwrap();
            let shape = held.factor_shape().unwrap();
            for dt in [1.0, 0.5, 0.25, 0.5, 2.0] {
                let mut matrix = base.clone();
                for &start in &matrix.pattern.row_ptr[..matrix.pattern.n] {
                    matrix.values[start] += 3.0 / dt;
                }
                let mut fresh = FaerSpdSolver::with_options(options);
                fresh.analyze(&matrix.pattern).unwrap();
                let (l, x) = run(&mut fresh, &matrix);
                let (l_held, x_held) = run(&mut held, &matrix);
                assert!(spd_reuse::bitwise_equal(&l, &l_held), "dt {dt}");
                assert!(spd_reuse::bitwise_equal(&x, &x_held), "dt {dt}");
                assert_eq!(held.factor_shape(), Some(shape));
            }
        }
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
            let (wide_plan, wide_layout) = match wide.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        &m.pattern,
                        wide.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<usize, f64>(m.pattern.n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            let (cp, ri) = (
                narrow(&m.pattern.row_ptr).unwrap(),
                narrow(&m.pattern.col_idx).unwrap(),
            );
            let lower =
                SymbolicSparseColMatRef::new_checked(m.pattern.n, m.pattern.n, &cp, None, &ri);
            let symbolic =
                factorize_symbolic_cholesky(lower, Side::Lower, Default::default(), params)
                    .unwrap();
            let (dir_plan, layout) = match symbolic.raw() {
                SymbolicCholeskyRaw::Simplicial(_) => (
                    Some(SimplicialUpperPlan::build(
                        &m.pattern,
                        symbolic.perm().map(|p| p.arrays().1),
                    )),
                    simplicial::factorize_simplicial_numeric_llt_scratch::<u32, f64>(m.pattern.n),
                ),
                SymbolicCholeskyRaw::Supernodal(_) => (None, StackReq::EMPTY),
            };
            let a = solve_with(
                &m,
                Symbolic::Wide {
                    symbolic: wide,
                    simplicial_plan: wide_plan,
                },
                wide_layout,
                false,
            );
            let b = solve_with(
                &m,
                Symbolic::Direct {
                    symbolic,
                    simplicial_plan: dir_plan,
                },
                layout,
                false,
            );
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
                solve_with(
                    &m,
                    Symbolic::Direct {
                        symbolic,
                        simplicial_plan: None,
                    },
                    StackReq::EMPTY,
                    fast,
                )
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

    /// Zero-coupling diagonal-row stripping solves purely diagonal and partially coupled systems
    /// identically to full Cholesky, reuses cached sub-patterns, and preserves global ZeroPivot
    /// row indices.
    #[test]
    fn strip_diag_matches_full_cholesky_and_preserves_pivots() {
        let _guard = FAST_PATH.lock().unwrap();
        let full = grid(20, 42);
        let n = full.pattern.n;
        // Zero out all off-diagonals touching rows >= 80 (80% diagonal-only, 20% coupled).
        let mut sparse = full.clone();
        for i in 0..n {
            for k in sparse.pattern.row_ptr[i] + 1..sparse.pattern.row_ptr[i + 1] {
                let j = sparse.pattern.col_idx[k];
                if i >= 80 || j >= 80 {
                    sparse.values[k] = 0.0;
                }
            }
        }
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 13) % 19) as f64 - 9.0).collect();

        let mut ref_solver = FaerSpdSolver::with_options(FaerOptions {
            strip_diag: false,
            ..FaerOptions::default()
        });
        ref_solver.analyze(&sparse.pattern).unwrap();
        let mut x_ref = vec![0.0; n];
        ref_solver.factor(&sparse).unwrap();
        ref_solver.solve(&rhs, &mut x_ref).unwrap();

        for (halo, induced) in [(0, false), (0, true), (2, false)] {
            let mut stripped = FaerSpdSolver::with_options(FaerOptions {
                strip_diag: true,
                strip_min_rows: 64,
                strip_halo: halo,
                strip_induced: induced,
                ..FaerOptions::default()
            });
            stripped.analyze(&sparse.pattern).unwrap();
            let mut x_strip = vec![0.0; n];
            // Run twice to exercise both rebuild and cached reuse.
            for pass in 0..2 {
                let mut mat = sparse.clone();
                for i in 0..n {
                    mat.values[mat.pattern.row_ptr[i]] += 0.5 * f64::from(pass);
                }
                ref_solver.factor(&mat).unwrap();
                ref_solver.solve(&rhs, &mut x_ref).unwrap();
                stripped.factor(&mat).unwrap();
                stripped.solve(&rhs, &mut x_strip).unwrap();
                let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                let worst = x_ref
                    .iter()
                    .zip(&x_strip)
                    .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
                assert!(
                    worst <= 1e-13 * scale,
                    "halo={halo} induced={induced} pass={pass} worst={worst:.3e}"
                );
            }

            // Purely diagonal matrix (m == 0).
            let mut diag_only = sparse.clone();
            for i in 0..n {
                for k in diag_only.pattern.row_ptr[i] + 1..diag_only.pattern.row_ptr[i + 1] {
                    diag_only.values[k] = 0.0;
                }
            }
            stripped.factor(&diag_only).unwrap();
            stripped.solve(&rhs, &mut x_strip).unwrap();
            for ((&xs, &bi), &diag_k) in x_strip
                .iter()
                .zip(&rhs)
                .zip(&diag_only.pattern.row_ptr[..n])
            {
                let want = bi / diag_only.values[diag_k];
                assert_eq!(xs.to_bits(), want.to_bits());
            }

            // Negative pivot on an isolated diagonal-only row reports its global row index.
            let mut bad_diag = sparse.clone();
            bad_diag.values[bad_diag.pattern.row_ptr[350]] = -1.0;
            assert_eq!(
                stripped.factor(&bad_diag),
                Err(SolverError::ZeroPivot { row: 350 })
            );
        }
    }

    /// Rung 2B exact zero-panel pruning + tile-skipping parallel solve matches full Cholesky to
    /// rounding on both dense and partially coupled supernodal grids.
    #[test]
    fn zero_prune_and_par_top_solve_match_full_cholesky() {
        let _guard = FAST_PATH.lock().unwrap();
        let base = grid(60, 77);
        let n = base.pattern.n;
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();

        // Create a partially wet matrix: ~60% diagonal-only rows + multiple disconnected wet patches.
        let mut partial = base.clone();
        for i in 0..n {
            for k in partial.pattern.row_ptr[i] + 1..partial.pattern.row_ptr[i + 1] {
                let j = partial.pattern.col_idx[k];
                if (i % 5 >= 2) || (j % 5 >= 2) {
                    partial.values[k] = 0.0;
                }
            }
        }

        for block_sparse in [false, true] {
            for mat in [&base, &partial] {
                let mut ref_s = FaerSpdSolver::with_options(FaerOptions {
                    supernodal: Supernodal::Supernodal,
                    threads: 4,
                    par_min_rows: 0,
                    zero_prune: false,
                    block_sparse: false,
                    par_top_solve: false,
                    ..FaerOptions::default()
                });
                let mut pruned_s = FaerSpdSolver::with_options(FaerOptions {
                    supernodal: Supernodal::Supernodal,
                    threads: 4,
                    par_min_rows: 0,
                    zero_prune: true,
                    block_sparse,
                    par_top_solve: true,
                    ..FaerOptions::default()
                });
                ref_s.analyze(&mat.pattern).unwrap();
                pruned_s.analyze(&mat.pattern).unwrap();
                let mut x_ref = vec![0.0; n];
                let mut x_pruned = vec![0.0; n];
                for pass in 0..2 {
                    let mut m = mat.clone();
                    for i in 0..n {
                        m.values[m.pattern.row_ptr[i]] += 0.25 * f64::from(pass);
                    }
                    ref_s.factor(&m).unwrap();
                    ref_s.solve(&rhs, &mut x_ref).unwrap();
                    pruned_s.factor(&m).unwrap();
                    pruned_s.solve(&rhs, &mut x_pruned).unwrap();
                    let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                    let worst = x_ref
                        .iter()
                        .zip(&x_pruned)
                        .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
                    assert!(
                        worst <= 1e-12 * scale,
                        "block_sparse={block_sparse} pass={pass} worst={worst:.3e}"
                    );
                }
            }
        }
    }

    /// Column-chunked top-supernode descendant updates (`top_chunked`) and direct small
    /// updates (`small_update`) give the same factorization as one GEMM per descendant, exact
    /// and zero-pruned, on a dense and a partially coupled nested-dissection grid whose
    /// separators exceed 64 columns.
    #[test]
    fn top_chunked_and_small_update_match_gemm_path() {
        let _guard = FAST_PATH.lock().unwrap();
        let base = grid(160, 5);
        let n = base.pattern.n;
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 11) % 17) as f64 - 8.0).collect();
        let mut partial = base.clone();
        for i in 0..n {
            for k in partial.pattern.row_ptr[i] + 1..partial.pattern.row_ptr[i + 1] {
                let j = partial.pattern.col_idx[k];
                if (i % 7 >= 4) || (j % 7 >= 4) {
                    partial.values[k] = 0.0;
                }
            }
        }
        let opts = |zero_prune: bool, top_chunked: bool, small_update: usize| FaerOptions {
            supernodal: Supernodal::Supernodal,
            ordering: Ordering::NestedDissection { min_rows: 0 },
            threads: 4,
            par_min_rows: 0,
            zero_prune,
            top_chunked,
            small_update,
            ..FaerOptions::default()
        };
        for mat in [&base, &partial] {
            for (zero_prune, top_chunked, small_update) in [
                (false, true, 0),
                (true, true, 0),
                (false, false, 1024),
                (true, true, 4096),
            ] {
                let mut ref_s = FaerSpdSolver::with_options(opts(zero_prune, false, 0));
                let mut chunk_s =
                    FaerSpdSolver::with_options(opts(zero_prune, top_chunked, small_update));
                ref_s.analyze(&mat.pattern).unwrap();
                chunk_s.analyze(&mat.pattern).unwrap();
                let mut x_ref = vec![0.0; n];
                let mut x_chunk = vec![0.0; n];
                for pass in 0..2 {
                    let mut m = mat.clone();
                    for i in 0..n {
                        m.values[m.pattern.row_ptr[i]] += 0.5 * f64::from(pass);
                    }
                    ref_s.factor(&m).unwrap();
                    ref_s.solve(&rhs, &mut x_ref).unwrap();
                    chunk_s.factor(&m).unwrap();
                    chunk_s.solve(&rhs, &mut x_chunk).unwrap();
                    let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                    let worst = x_ref
                        .iter()
                        .zip(&x_chunk)
                        .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
                    assert!(
                        worst <= 1e-12 * scale,
                        "zero_prune={zero_prune} top_chunked={top_chunked} \
                         small_update={small_update} pass={pass} worst={worst:.3e}"
                    );
                }
            }
        }
    }

    /// Rung 2B exact connected-component splitting splits disconnected wet islands (including
    /// 1x1 singletons, 2x2 closed-form pairs, small batches, and large cached islands) and
    /// matches full Cholesky to machine precision.
    #[test]
    fn comp_split_matches_full_cholesky_across_islands() {
        let _guard = FAST_PATH.lock().unwrap();
        let side = 40;
        let mut mat = grid(side, 91);
        let n = mat.pattern.n;
        // Partition into 4 disconnected quadrants by zeroing cross-quadrant couplings, plus
        // isolate rows >= 1400 as diagonal-only singletons.
        for i in 0..n {
            let qi = i / 350;
            for k in mat.pattern.row_ptr[i] + 1..mat.pattern.row_ptr[i + 1] {
                let j = mat.pattern.col_idx[k];
                if i >= 1400 || j >= 1400 || qi != j / 350 {
                    mat.values[k] = 0.0;
                }
            }
        }
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 5) % 17) as f64 - 8.0).collect();

        let mut ref_s = FaerSpdSolver::with_options(FaerOptions {
            comp_split: CompSplitMode::Off,
            ..FaerOptions::default()
        });
        let mut split_s = FaerSpdSolver::with_options(FaerOptions {
            comp_split: CompSplitMode::All,
            strip_min_rows: 64,
            threads: 4,
            ..FaerOptions::default()
        });
        ref_s.analyze(&mat.pattern).unwrap();
        split_s.analyze(&mat.pattern).unwrap();

        let mut x_ref = vec![0.0; n];
        let mut x_split = vec![0.0; n];
        for pass in 0..2 {
            let mut m = mat.clone();
            for i in 0..n {
                m.values[m.pattern.row_ptr[i]] += 0.3 * f64::from(pass);
            }
            ref_s.factor(&m).unwrap();
            ref_s.solve(&rhs, &mut x_ref).unwrap();
            split_s.factor(&m).unwrap();
            split_s.solve(&rhs, &mut x_split).unwrap();
            let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let worst = x_ref
                .iter()
                .zip(&x_split)
                .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
            assert!(worst <= 1e-12 * scale, "pass={pass} worst={worst:.3e}");
        }

        // Also verify one-shot `analyze_and_factor_solve` bypass + follow-up `solve` (used by
        // local-grid correction) matches full Cholesky without running full-matrix `analyze`.
        let mut oneshot = FaerSpdSolver::with_options(FaerOptions {
            comp_split: CompSplitMode::OneShot,
            strip_min_rows: 64,
            threads: 4,
            ..FaerOptions::default()
        });
        let mut x_one = vec![0.0; n];
        oneshot
            .analyze_and_factor_solve(&mat, &rhs, &mut x_one)
            .unwrap();
        assert!(oneshot.analysis.is_none());
        ref_s.factor(&mat).unwrap();
        ref_s.solve(&rhs, &mut x_ref).unwrap();
        let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let worst = x_ref
            .iter()
            .zip(&x_one)
            .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
        assert!(worst <= 1e-12 * scale, "oneshot worst={worst:.3e}");
        let rhs2: Vec<f64> = rhs.iter().map(|v| -0.5 * v + 1.0).collect();
        oneshot.solve(&rhs2, &mut x_one).unwrap();
        ref_s.solve(&rhs2, &mut x_ref).unwrap();
        let worst2 = x_ref
            .iter()
            .zip(&x_one)
            .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
        assert!(worst2 <= 1e-12 * scale, "oneshot solve2 worst={worst2:.3e}");
    }

    /// Rung 3 storage-scaled supernodal Tile-IC + FP64 PCG remains breakdown-free even with
    /// extreme 1e-6 breakline-sliver storage cells and achieves <= 1e-10 relative residual.
    #[test]
    fn tile_ic_storage_scaled_pcg_converges_with_slivers() {
        let _guard = FAST_PATH.lock().unwrap();
        let mut mat = grid(60, 123);
        let n = mat.pattern.n;
        // Build a true SDD M-matrix with realistic diffusion-wave scaling and 1e-6 sliver cells.
        let mut off_sum = vec![0.0_f64; n];
        for i in 0..n {
            for k in mat.pattern.row_ptr[i] + 1..mat.pattern.row_ptr[i + 1] {
                let v = mat.values[k];
                off_sum[i] -= v;
                off_sum[mat.pattern.col_idx[k]] -= v;
            }
        }
        for (i, &os) in off_sum.iter().enumerate() {
            let storage = if i % 97 == 0 {
                1e-6 // extreme breakline sliver!
            } else {
                25.0 + (i % 11) as f64
            };
            mat.values[mat.pattern.row_ptr[i]] = os + storage;
        }
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 11) % 23) as f64 - 11.0).collect();

        let mut ref_s = FaerSpdSolver::with_options(FaerOptions {
            supernodal: Supernodal::Supernodal,
            threads: 4,
            par_min_rows: 0,
            ..FaerOptions::default()
        });
        ref_s.analyze(&mat.pattern).unwrap();
        let mut x_ref = vec![0.0; n];
        ref_s.factor(&mat).unwrap();
        ref_s.solve(&rhs, &mut x_ref).unwrap();

        for delta in [0.05, 0.10] {
            let mut ic_s = FaerSpdSolver::with_options(FaerOptions {
                supernodal: Supernodal::Supernodal,
                threads: 4,
                par_min_rows: 0,
                zero_prune: true,
                par_top_solve: true,
                tile_ic_delta: delta,
                tile_ic_tol: 1e-10,
                tile_ic_max_iters: 8,
                ..FaerOptions::default()
            });
            ic_s.analyze(&mat.pattern).unwrap();
            let mut x_ic = vec![0.0; n];
            ic_s.factor(&mat).unwrap();
            ic_s.solve(&rhs, &mut x_ic).unwrap();
            let scale = x_ref.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let worst = x_ref
                .iter()
                .zip(&x_ic)
                .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
            assert!(
                worst <= 1e-8 * scale,
                "delta={delta} worst={worst:.3e} scale={scale:.3e}"
            );
        }
    }

    #[test]
    fn guarded_reuse_cross_step_within_step_and_fallback() {
        let base = grid(40, 29);
        let n = base.pattern.n;
        let rhs: Vec<f64> = (0..n).map(|i| ((i % 13) as f64 - 6.0) * 0.4).collect();
        let rhs2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 0.9).collect();

        let exact_solve = |m: &CsrMatrix, b: &[f64]| {
            let mut s = FaerSpdSolver::with_options(FaerOptions {
                reuse: ReuseOptions::off(),
                ..FaerOptions::default()
            });
            s.analyze(&m.pattern).unwrap();
            let mut x = vec![0.0; n];
            s.factor_solve_analyzed(m, b, &mut x).unwrap();
            x
        };
        let rel_err = |a: &[f64], b: &[f64]| {
            let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            a.iter()
                .zip(b)
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
                / scale
        };

        // 1. Small cross-step perturbation (both diagonals and off-diagonals shifted ~0.1%).
        let mut cross = base.clone();
        for row in 0..n {
            let start = cross.pattern.row_ptr[row];
            let end = cross.pattern.row_ptr[row + 1];
            let factor = 1.0 + 0.001 * ((row % 5) as f64 - 2.0) * 0.5;
            let mut off_delta = 0.0;
            for k in start + 1..end {
                let old = cross.values[k];
                let new = old * factor;
                cross.values[k] = new;
                let col = cross.pattern.col_idx[k];
                let d = old - new;
                off_delta += d;
                cross.values[cross.pattern.row_ptr[col]] += d;
            }
            cross.values[start] += off_delta + 0.0005;
        }
        let want_cross = exact_solve(&cross, &rhs);
        let want_cross2 = exact_solve(&cross, &rhs2);

        for diag_scale in [false, true] {
            let mut s = FaerSpdSolver::with_options(FaerOptions {
                reuse: ReuseOptions {
                    enabled: true,
                    min_rows: 1,
                    diag_scale,
                    max_iters: 6,
                    ..ReuseOptions::default()
                },
                ..FaerOptions::default()
            });
            s.analyze(&base.pattern).unwrap();
            let mut x = vec![0.0; n];
            s.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
            s.factor_solve_analyzed(&cross, &rhs, &mut x).unwrap();
            assert!(
                s.analysis.as_ref().unwrap().reuse_active,
                "diag_scale={diag_scale}: expected cross-step reuse hit"
            );
            assert!(rel_err(&x, &want_cross) < 1e-10);
            // Follow-up solve() on the same reused system matches exact Cholesky.
            let mut x2 = vec![0.0; n];
            s.solve(&rhs2, &mut x2).unwrap();
            assert!(rel_err(&x2, &want_cross2) < 1e-10);
        }

        // 2. Within-step localized diagonal jump (5 cells jump 50x, off-diagonals unchanged).
        let mut within = base.clone();
        for row in [5, 100, 500, 900, 1200] {
            let p = within.pattern.row_ptr[row];
            within.values[p] *= 50.0;
        }
        let want_within = exact_solve(&within, &rhs);
        let mut s = FaerSpdSolver::with_options(FaerOptions {
            reuse: ReuseOptions {
                enabled: true,
                min_rows: 1,
                diag_scale: true,
                max_iters: 6,
                ..ReuseOptions::default()
            },
            ..FaerOptions::default()
        });
        s.analyze(&base.pattern).unwrap();
        let mut x = vec![0.0; n];
        s.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
        s.factor_solve_analyzed(&within, &rhs, &mut x).unwrap();
        assert!(rel_err(&x, &want_within) < 1e-10);

        // 3. Hard abort fuse (max_iters = 1) falls back cleanly to exact bitwise Cholesky.
        let mut s_abort = FaerSpdSolver::with_options(FaerOptions {
            reuse: ReuseOptions {
                enabled: true,
                min_rows: 1,
                max_iters: 1,
                ..ReuseOptions::default()
            },
            ..FaerOptions::default()
        });
        s_abort.analyze(&base.pattern).unwrap();
        s_abort.factor_solve_analyzed(&base, &rhs, &mut x).unwrap();
        s_abort.factor_solve_analyzed(&cross, &rhs, &mut x).unwrap();
        assert!(!s_abort.analysis.as_ref().unwrap().reuse_active);
        assert!(spd_reuse::bitwise_equal(&x, &want_cross));

        // 4. Indefinite matrix still reports ZeroPivot.
        let mut bad = base.clone();
        bad.values[bad.pattern.row_ptr[77]] = -1.0;
        assert!(matches!(
            s.factor_solve_analyzed(&bad, &rhs, &mut x),
            Err(SolverError::ZeroPivot { .. })
        ));
    }
}
