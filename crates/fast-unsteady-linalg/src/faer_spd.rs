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
//! | `FAST_UNSTEADY_FAER_ORDERING` | `amd` | symmetric fill-reducing ordering: `amd` (default, bitwise backward-compatible) or `nd` (pure-Rust Nested Dissection for $O(N \log N)$ fill-in on large 2D meshes). |
//! | `FAST_UNSTEADY_FAER_THREADS` | `1` | faer parallelism (requires `--features faer-rayon`): `1` uses `Par::Seq` (default, deterministic); `0` uses all rayon threads; `N > 1` uses `Par::rayon(N)`. Without `faer-rayon`, always uses `Par::Seq`. |

use crate::nd::{nested_dissection, nested_dissection_u32};
use crate::spd_reuse::{self, Lru};
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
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

/// Fill-reducing ordering for sparse Cholesky.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ordering {
    /// Approximate Minimum Degree (faer's default; strict small-mesh backward compatibility).
    #[default]
    Amd,
    /// Pure-Rust Nested Dissection (pseudo-peripheral BFS + FM vertex separators).
    NestedDissection,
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
    /// Thread count for faer numeric factorization and solve (`1` = `Par::Seq`, `0` = all rayon threads).
    pub threads: usize,
}

impl Default for FaerOptions {
    fn default() -> Self {
        Self {
            direct: true,
            supernodal: Supernodal::Auto,
            small_rhs: false,
            ordering: Ordering::Amd,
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
        let ordering = std::env::var("FAST_UNSTEADY_FAER_ORDERING")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "amd" => Some(Ordering::Amd),
                "nd" | "nested_dissection" | "nested-dissection" => {
                    Some(Ordering::NestedDissection)
                }
                _ => None,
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
}

impl FaerSpdSolver {
    /// Construct a solver with explicit [`FaerOptions`] (bypassing the global pattern cache so
    /// differing orderings or thread counts do not collide).
    pub fn with_options(options: FaerOptions) -> Self {
        Self {
            analysis: None,
            custom_options: Some(options),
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
    symbolic: Symbolic,
    values: Vec<f64>,
    scratch: MemBuffer,
    factored: bool,
    /// The matrix values of the current factor (kept for the factor skip).
    input: Vec<f64>,
    scratch_bytes: usize,
}

impl Analysis {
    /// Estimated heap bytes held, for the pattern cache's byte budget.
    fn bytes(&self) -> usize {
        let words = self.pattern.row_ptr.len()
            + self.pattern.col_idx.len()
            + 2 * self.values.len()
            + self.input.capacity()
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
        if faer_options.direct {
            let (col_ptr, row_idx) = (narrow(&pattern.row_ptr)?, narrow(&pattern.col_idx)?);
            let lower = SymbolicSparseColMatRef::new_checked(
                pattern.n, pattern.n, &col_ptr, None, &row_idx,
            );
            let symbolic = match faer_options.ordering {
                Ordering::Amd => factorize_symbolic_cholesky(
                    lower,
                    Side::Lower,
                    SymmetricOrdering::Amd,
                    params,
                ),
                Ordering::NestedDissection => {
                    let (fwd, inv) = nested_dissection_u32(pattern).ok_or_else(|| {
                        SolverError::Pattern("ND index exceeds i32::MAX".into())
                    })?;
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
            let symbolic = match faer_options.ordering {
                Ordering::Amd => factorize_symbolic_cholesky(
                    lower,
                    Side::Lower,
                    SymmetricOrdering::Amd,
                    params,
                ),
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

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        pattern.validate_spd_upper()?;
        let faer_options = self.active_options();
        let use_cache = self.custom_options.is_none() && spd_reuse::options().pattern_cache;
        if spd_reuse::STATS || use_cache {
            let key = spd_reuse::csr_key(pattern);
            spd_reuse::pattern("faer", key);
            if use_cache {
                self.park();
                if let Some(found) =
                    PARKED.with(|p| p.borrow_mut().take(key, |a| &a.pattern == pattern))
                {
                    spd_reuse::count("faer.cache_hit");
                    spd_reuse::note_hit(true);
                    LAST_LEN_VAL.with(|v| v.set(Some(found.symbolic.len_val())));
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
        let scratch_bytes = layout.size_bytes();
        let scratch = MemBuffer::new(layout);
        self.analysis = Some(Analysis {
            pattern: pattern.clone(),
            values: vec![0.0; len_val],
            symbolic,
            scratch,
            factored: false,
            input: Vec::new(),
            scratch_bytes,
        });
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let par = self.active_options().par();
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
        let options = spd_reuse::options();
        let track = options.skip_equal || spd_reuse::STATS;
        if track && a.factored && spd_reuse::bitwise_equal(&a.input, &matrix.values) {
            spd_reuse::count("faer.values_equal_last_factor");
            if options.skip_equal {
                spd_reuse::note_skipped_factorization();
                return Ok(());
            }
        }
        a.factored = false;
        if matrix.values.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::Backend(
                "SPD matrix contains a non-finite value".into(),
            ));
        }
        let _timer = spd_reuse::timer("faer.numeric");
        let supernodal = a.symbolic.supernodal();
        let numeric_error = |e| non_positive_pivot(supernodal, e);
        match &a.symbolic {
            Symbolic::Wide(symbolic) => {
                let mat = SparseColMatRef::new(as_lower_csc(&a.pattern), &matrix.values);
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
                    .map_err(numeric_error)?;
            }
            Symbolic::Direct { symbolic, plan } => {
                symbolic
                    .factorize_numeric_llt_with_plan(
                        &mut a.values,
                        &matrix.values,
                        plan,
                        Default::default(),
                        par,
                        MemStack::new(&mut a.scratch),
                        Default::default(),
                    )
                    .map_err(numeric_error)?;
            }
        }
        if track {
            a.input.clear();
            a.input.extend_from_slice(&matrix.values);
        }
        a.factored = true;
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let par = self.active_options().par();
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
        x.copy_from_slice(rhs);
        let x = MatMut::from_column_major_slice_mut(x, n, 1);
        let stack = MemStack::new(&mut a.scratch);
        match &a.symbolic {
            Symbolic::Wide(symbolic) => LltRef::new(symbolic, &a.values).solve_in_place_with_conj(
                Conj::No,
                x,
                par,
                stack,
            ),
            Symbolic::Direct { symbolic, .. } => LltRef::new(symbolic, &a.values)
                .solve_in_place_with_conj(Conj::No, x, par, stack),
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
                values: vec![0.0; symbolic.len_val()],
                symbolic,
                scratch_bytes: 0,
                scratch: MemBuffer::new(layout),
                factored: false,
                input: Vec::new(),
            }),
            custom_options: None,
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
            }),
            custom_options: None,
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
}
