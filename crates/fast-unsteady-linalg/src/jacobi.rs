//! Opt-in conjugate gradients with a diagonal (Jacobi) preconditioner for upper-triangular SPD
//! systems, with a direct solver behind it.
//!
//! The SWE-ELM pressure systems are strongly diagonally dominant: the storage term of a cell is
//! of the size of its face weights at the usual time steps, and a few iterations reach the
//! tolerance. The solver has no factor and no symbolic analysis. Its storage is a few vectors
//! and an index of the off-diagonal entries. The direct solver is made only when a solve does
//! not converge within [`JacobiOptions::max_iters`] iterations or breaks down; that solve, and
//! only that one, is then done by it.
//!
//! Not a parity backend: the solution differs from a direct solve by the tolerance. Nothing
//! selects it unless [`SWE_JACOBI_ENV`] is set.
//!
//! **Determinism.** Every sum is formed over fixed blocks of [`BLOCK`] rows in a fixed order,
//! and the block sums are added in block order. The result is the same bit for bit at any
//! thread count.

use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// `1` solves the pressure systems of the CPU SWE-ELM / SWE-LIA engines with this solver. `dw`
/// takes those of the standalone diffusion-wave engine as well, for regime studies: they are far
/// less diagonally dominant, and many of them end in the direct solver.
pub const SWE_JACOBI_ENV: &str = "FAST_UNSTEADY_CPU_SWE_JACOBI";
/// Stage budget relative to `|D^-1 rhs|_inf`.
pub const TOL_ENV: &str = "FAST_UNSTEADY_CPU_JACOBI_TOL";
/// Absolute stage budget, in the unit of the solution (feet of stage).
pub const ABS_TOL_ENV: &str = "FAST_UNSTEADY_CPU_JACOBI_ABS_TOL";
/// Iterations before a solve goes to the direct solver.
pub const MAX_ITERS_ENV: &str = "FAST_UNSTEADY_CPU_JACOBI_MAX_ITERS";
/// Extra iterations after the tolerance is met.
pub const POLISH_ENV: &str = "FAST_UNSTEADY_CPU_JACOBI_POLISH";
/// `csr`, `gather` or `upper` ([`Kernel`]).
pub const KERNEL_ENV: &str = "FAST_UNSTEADY_CPU_JACOBI_KERNEL";

/// Rows per reduction block and per parallel task.
const BLOCK: usize = 4096;
/// Smallest system the worker threads take.
#[cfg(feature = "amg-parallel")]
const PAR_MIN_ROWS: usize = 4 * BLOCK;

/// How `y = A x` reads the matrix. `Csr` and `Gather` give the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// A full symmetric CSR with its own copy of the off-diagonal values, refreshed per solve.
    Csr,
    /// No copy of the values: each row reads the weights of its faces where the assembly wrote
    /// them (`y_i = D_i x_i - sum_f w_f x_j`), through an index of 8 bytes per entry.
    Gather,
    /// No value copy (the certificate still uses the index): one pass over the faces, each weight used for both of its rows.
    /// The product is serial at any thread count.
    Upper,
}

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Csr => "csr",
            Self::Gather => "gather",
            Self::Upper => "upper",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        [Self::Csr, Self::Gather, Self::Upper]
            .into_iter()
            .find(|k| k.name() == text)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacobiOptions {
    pub tol: f64,
    pub abs_tol: f64,
    pub max_iters: usize,
    pub polish: usize,
    pub audit: bool,
    pub kernel: Kernel,
    pub threads: usize,
}

/// The budget is a bound on a single linear correction, in stage units.
/// It does not bound error propagated through subsequent nonlinear sweeps.
impl Default for JacobiOptions {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            abs_tol: 1e-13,
            max_iters: 96,
            polish: 0,
            audit: false,
            kernel: Kernel::Csr,
            threads: 1,
        }
    }
}

/// The engines [`SWE_JACOBI_ENV`] turns this solver on for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Swe,
    SweAndDiffusionWave,
}

/// The run's request, or `None` when [`SWE_JACOBI_ENV`] is unset or `0`. A value that cannot be
/// used is an error, never a default.
pub fn request(
    get: impl Fn(&str) -> Option<String>,
    threads: usize,
) -> Result<Option<(Scope, JacobiOptions)>, String> {
    fn bad<T>(name: &str, value: &str, expected: &str) -> Result<T, String> {
        Err(format!(
            "{name}={value:?} cannot be used: expected {expected}"
        ))
    }
    let scope = match get(SWE_JACOBI_ENV).as_deref().map(str::trim) {
        None | Some("" | "0") => return Ok(None),
        Some("1") => Scope::Swe,
        Some("dw") => Scope::SweAndDiffusionWave,
        Some(v) => return bad(SWE_JACOBI_ENV, v, "0, 1 or dw"),
    };
    let mut options = JacobiOptions {
        threads: threads.max(1),
        ..JacobiOptions::default()
    };
    for (name, slot) in [
        (TOL_ENV, &mut options.tol),
        (ABS_TOL_ENV, &mut options.abs_tol),
    ] {
        if let Some(v) = get(name) {
            match v.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x > 0.0 => *slot = x,
                _ => return bad(name, &v, "a finite number above 0"),
            }
        }
    }
    if let Some(v) = get(MAX_ITERS_ENV) {
        match v.trim().parse() {
            Ok(n) if n > 0 => options.max_iters = n,
            _ => return bad(MAX_ITERS_ENV, &v, "an integer of at least 1"),
        }
    }
    if let Some(v) = get(POLISH_ENV) {
        match v.trim().parse() {
            Ok(n) => options.polish = n,
            Err(_) => return bad(POLISH_ENV, &v, "an integer"),
        }
    }
    const AUDIT: &str = "FAST_UNSTEADY_CPU_JACOBI_AUDIT";
    options.audit = match get(AUDIT).as_deref().map(str::trim) {
        None | Some("0") => false,
        Some("1") => true,
        Some(v) => return bad(AUDIT, v, "0 or 1"),
    };
    if let Some(v) = get(KERNEL_ENV) {
        match Kernel::parse(v.trim()) {
            Some(k) => options.kernel = k,
            None => return bad(KERNEL_ENV, &v, "csr, gather or upper"),
        }
    }
    Ok(Some((scope, options)))
}

/// What the solvers of this process did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub solves: u64,
    /// Iterations of all solves, those of the solves that fell back included.
    pub iterations: u64,
    pub max_iterations: u64,
    /// Sum over the solves of the rows, and of the rows times the iterations.
    pub rows: u64,
    pub row_iterations: u64,
    /// Solves done by the direct solver, and the direct solvers made for them.
    pub fallbacks: u64,
    pub direct_solvers: u64,
    /// Time in the solves, the direct solver's included.
    pub solve_ns: u64,
    /// Largest storage of one solver, bytes, without the direct solver's.
    pub peak_bytes: u64,
}

static SOLVES: AtomicU64 = AtomicU64::new(0);
static ITERATIONS: AtomicU64 = AtomicU64::new(0);
static MAX_ITERATIONS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static ROW_ITERATIONS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DIRECT_SOLVERS: AtomicU64 = AtomicU64::new(0);
static SOLVE_NS: AtomicU64 = AtomicU64::new(0);
static PEAK_BYTES: AtomicU64 = AtomicU64::new(0);

pub fn run_stats() -> Stats {
    Stats {
        solves: SOLVES.load(Relaxed),
        iterations: ITERATIONS.load(Relaxed),
        max_iterations: MAX_ITERATIONS.load(Relaxed),
        rows: ROWS.load(Relaxed),
        row_iterations: ROW_ITERATIONS.load(Relaxed),
        fallbacks: FALLBACKS.load(Relaxed),
        direct_solvers: DIRECT_SOLVERS.load(Relaxed),
        solve_ns: SOLVE_NS.load(Relaxed),
        peak_bytes: PEAK_BYTES.load(Relaxed),
    }
}

/// Off-diagonal entries of the full symmetric matrix by row, columns ascending.
#[derive(Default)]
struct Adjacency {
    ptr: Vec<u32>,
    col: Vec<u32>,
    /// Position of each entry in the caller's upper-triangular values.
    src: Vec<u32>,
}

impl Adjacency {
    /// Refill from an upper pattern (diagonal first in every row).
    #[allow(clippy::needless_range_loop)]
    fn rebuild(&mut self, pattern: &CsrPattern) {
        let n = pattern.n;
        self.ptr.clear();
        self.ptr.resize(n + 1, 0);
        for i in 0..n {
            let upper = &pattern.col_idx[pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1]];
            self.ptr[i + 1] += upper.len() as u32;
            for &j in upper {
                self.ptr[j + 1] += 1;
            }
        }
        for i in 0..n {
            self.ptr[i + 1] += self.ptr[i];
        }
        let total = self.ptr[n] as usize;
        for v in [&mut self.col, &mut self.src] {
            v.clear();
            v.resize(total, 0);
        }
        // Row i's lower entries arrive from the rows before it, in order, before its own upper
        // entries are written, so the columns of every row come out ascending. `ptr[i]` is the
        // next free slot of row i during the pass and is shifted back after it.
        for i in 0..n {
            for k in pattern.row_ptr[i] + 1..pattern.row_ptr[i + 1] {
                let j = pattern.col_idx[k];
                for (row, column) in [(i, j), (j, i)] {
                    let slot = self.ptr[row] as usize;
                    self.col[slot] = column as u32;
                    self.src[slot] = k as u32;
                    self.ptr[row] += 1;
                }
            }
        }
        self.ptr.copy_within(0..n, 1);
        self.ptr[0] = 0;
    }

    fn row(&self, i: usize) -> std::ops::Range<usize> {
        self.ptr[i] as usize..self.ptr[i + 1] as usize
    }
}

/// The serial and Rayon branches partition the same mutable slices. Each task owns
/// exactly one reduction slot. No collection or thread-pool entry in the CG loop.
macro_rules! blocks {
    ($parallel:expr, $done:expr, ($($v:ident),+), $body:expr) => {{
        let body = $body;
        #[cfg(not(feature = "amg-parallel"))]
        debug_assert!(!$parallel);
        #[cfg(feature="amg-parallel")]
        if $parallel {
            use rayon::prelude::*;
            ($done.par_iter_mut(), $($v.par_chunks_mut(BLOCK)),+).into_par_iter()
                .enumerate().for_each(|(b,(slot,$($v),+))| *slot=body(b,($($v,)+)));
        } else {
            serial_blocks!($done, ($($v),+), body);
        }
        #[cfg(not(feature="amg-parallel"))]
        serial_blocks!($done, ($($v),+), body);
        $done.iter().fold([0.0;2],|a,v| [a[0]+v[0],larger(v[1],a[1])])
    }};
}
macro_rules! serial_blocks {
    ($done:expr, ($($v:ident),+), $body:ident) => {{
        $(let mut $v=$v.chunks_mut(BLOCK);)+
        for (b,slot) in $done.iter_mut().enumerate(){
            *slot=$body(b,($($v.next().expect("one chunk per block"),)+));
        }
    }};
}

/// Fixed-order dot product: four interleaved sums, then the tail.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_tail) = a.as_chunks::<4>();
    let (b4, b_tail) = b.as_chunks::<4>();
    let mut s = [0.0; 4];
    for (x, y) in a4.iter().zip(b4) {
        for l in 0..4 {
            s[l] += x[l] * y[l];
        }
    }
    let tail: f64 = a_tail.iter().zip(b_tail).fold(0.0, |t, (x, y)| t + x * y);
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

#[inline(always)]
fn larger(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `x += alpha p`, `r -= alpha ap`; returns `r . D^-1 r` and `|D^-1 r|_inf`.
fn advance(x: &mut [f64], r: &mut [f64], [p, ap, inverse]: [&[f64]; 3], alpha: f64) -> [f64; 2] {
    let one = |x: &mut f64, r: &mut f64, p: f64, ap: f64, d: f64| {
        *x += alpha * p;
        let residual = *r - alpha * ap;
        *r = residual;
        let z = d * residual;
        (residual * z, z.abs())
    };
    let (x4, xt) = x.as_chunks_mut::<4>();
    let (r4, rt) = r.as_chunks_mut::<4>();
    let (p4, pt) = p.as_chunks::<4>();
    let (a4, at) = ap.as_chunks::<4>();
    let (d4, dt) = inverse.as_chunks::<4>();
    let (mut s, mut m) = ([0.0; 4], [0.0; 4]);
    for ((((x, r), p), a), d) in x4.iter_mut().zip(r4).zip(p4).zip(a4).zip(d4) {
        for l in 0..4 {
            let (rz, z) = one(&mut x[l], &mut r[l], p[l], a[l], d[l]);
            s[l] += rz;
            m[l] = larger(z, m[l]);
        }
    }
    let (mut sum, mut max) = (
        (s[0] + s[1]) + (s[2] + s[3]),
        larger(larger(m[0], m[1]), larger(m[2], m[3])),
    );
    for ((((x, r), &p), &a), &d) in xt.iter_mut().zip(rt).zip(pt).zip(at).zip(dt) {
        let (rz, z) = one(x, r, p, a, d);
        sum += rz;
        max = larger(z, max);
    }
    [sum, max]
}

#[cfg(feature = "amg-parallel")]
type Pool = std::sync::Arc<rayon::ThreadPool>;

/// The vectors of the iteration, kept between solves.
#[derive(Default)]
struct Work {
    /// Off-diagonal values in adjacency order ([`Kernel::Csr`] only).
    values: Vec<f64>,
    diagonal: Vec<f64>,
    inverse: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    done: Vec<[f64; 2]>,
    bounds: Vec<RowBound>,
    lift: Vec<f64>,
}

impl Work {
    fn resize(&mut self, n: usize, entries: usize) {
        self.values.resize(entries, 0.0);
        self.done.resize(n.div_ceil(BLOCK), [0.0; 2]);
        self.bounds.resize(n, RowBound::default());
        self.lift.resize(n, 0.0);
        for v in [
            &mut self.diagonal,
            &mut self.inverse,
            &mut self.r,
            &mut self.p,
            &mut self.ap,
        ] {
            v.resize(n, 0.0);
        }
    }

    fn capacity(&self) -> usize {
        self.values.capacity()
            + self.diagonal.capacity()
            + self.inverse.capacity()
            + self.r.capacity()
            + self.p.capacity()
            + self.ap.capacity()
            + self.done.capacity() * 2
            + self.bounds.capacity() * 2
            + self.lift.capacity()
    }
}

/// `y = A p` for the rows of block `b`, off-diagonal values from `value`; returns `p . y`.
fn row_products(
    adjacency: &Adjacency,
    b: usize,
    (diagonal, p): (&[f64], &[f64]),
    y: &mut [f64],
    value: impl Fn(usize) -> f64,
) -> f64 {
    let first = b * BLOCK;
    let ptr = &adjacency.ptr[first..=first + y.len()];
    let mut sum = 0.0;
    for (i, y) in y.iter_mut().enumerate() {
        let own = p[first + i];
        let mut acc = diagonal[i] * own;
        let entries = ptr[i] as usize..ptr[i + 1] as usize;
        for (k, &j) in entries.clone().zip(&adjacency.col[entries]) {
            acc += value(k) * p[j as usize];
        }
        *y = acc;
        sum += own * acc;
    }
    sum
}

/// Makes the direct solver of a [`JacobiPcgSolver`] when a solve needs it.
pub type MakeDirect = Box<dyn Fn() -> Box<dyn LinearSolver>>;

pub struct JacobiPcgSolver {
    options: JacobiOptions,
    make_direct: MakeDirect,
    direct: Option<Box<dyn LinearSolver>>,
    /// The direct solver holds the analysis of the current pattern.
    direct_analyzed: bool,
    /// Rows and entries of the analysed pattern.
    shape: Option<(usize, usize)>,
    adjacency: Adjacency,
    work: Work,
    /// The matrix of a separate [`LinearSolver::factor`] call.
    held: Option<CsrMatrix>,
    last_iterations: usize,
    #[cfg(feature = "amg-parallel")]
    pool: Option<Pool>,
}

/// How the iteration ended.
#[derive(PartialEq)]
enum Stop {
    Converged,
    /// The iteration limit, a non-positive curvature or a value that is not finite.
    Failed,
}

impl JacobiPcgSolver {
    pub fn new(options: JacobiOptions, make_direct: MakeDirect) -> Self {
        Self {
            options,
            make_direct,
            direct: None,
            direct_analyzed: false,
            shape: None,
            adjacency: Adjacency::default(),
            work: Work::default(),
            held: None,
            last_iterations: 0,
            #[cfg(feature = "amg-parallel")]
            pool: None,
        }
    }

    #[cfg(feature = "amg-parallel")]
    pub fn with_pool(
        options: JacobiOptions,
        make_direct: MakeDirect,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) -> Self {
        Self {
            pool,
            ..Self::new(options, make_direct)
        }
    }

    /// Iterations of the last solve.
    pub fn last_iterations(&self) -> usize {
        self.last_iterations
    }

    /// Whether a solve has needed the direct solver.
    pub fn made_direct(&self) -> bool {
        self.direct.is_some()
    }

    fn check(&self, matrix: &CsrMatrix, rhs: usize, x: usize) -> Result<(), SolverError> {
        let shape = self
            .shape
            .ok_or(SolverError::OutOfOrder("solve before analyze"))?;
        if (matrix.pattern.n, matrix.values.len()) != shape
            || matrix.pattern.nnz() != shape.1
            || rhs != shape.0
            || x != shape.0
        {
            return Err(SolverError::DimensionMismatch(
                "matrix or vectors differ from analysis".into(),
            ));
        }
        Ok(())
    }

    fn iterate(&mut self, matrix: &CsrMatrix, rhs: &[f64], x: &mut [f64]) -> Stop {
        let (work, adjacency, options, iterations) = (
            &mut self.work,
            &self.adjacency,
            self.options,
            &mut self.last_iterations,
        );
        #[cfg(feature = "amg-parallel")]
        if let Some(pool) = self.pool.as_ref().filter(|_| rhs.len() >= PAR_MIN_ROWS) {
            return pool.install(|| work.cg(adjacency, matrix, rhs, x, options, iterations, true));
        }
        work.cg(adjacency, matrix, rhs, x, options, iterations, false)
    }
}

type InitialBlock<'a> = (
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
);

impl Work {
    #[allow(clippy::too_many_arguments)]
    fn cg(
        &mut self,
        adjacency: &Adjacency,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
        options: JacobiOptions,
        iterations: &mut usize,
        parallel: bool,
    ) -> Stop {
        let JacobiOptions {
            tol,
            abs_tol,
            max_iters,
            polish,
            kernel,
            ..
        } = options;
        let Work {
            values,
            diagonal,
            inverse,
            r,
            p,
            ap,
            done,
            bounds,
            lift,
        } = self;
        let (row_ptr, upper) = (&matrix.pattern.row_ptr, &matrix.values);
        *iterations = 0;
        let [mut rz, start] = blocks!(
            parallel,
            done,
            (x, r, p, diagonal, inverse),
            |b: usize, (x, r, p, d, inv): InitialBlock<'_>| {
                let first = b * BLOCK;
                let mut largest = 0.0;
                for i in 0..x.len() {
                    d[i] = upper[row_ptr[first + i]];
                    inv[i] = 1.0 / d[i];
                    r[i] = rhs[first + i];
                    p[i] = inv[i] * r[i];
                    x[i] = 0.0;
                    largest = larger(p[i].abs(), largest);
                }
                [dot(r, p), largest]
            }
        );
        if kernel == Kernel::Csr {
            let copy = |(v, k): (&mut f64, &u32)| *v = upper[*k as usize];
            #[cfg(feature = "amg-parallel")]
            if parallel {
                use rayon::prelude::*;
                values
                    .par_iter_mut()
                    .zip(&adjacency.src)
                    .with_min_len(BLOCK)
                    .for_each(copy);
            } else {
                values.iter_mut().zip(&adjacency.src).for_each(copy);
            }
            #[cfg(not(feature = "amg-parallel"))]
            values.iter_mut().zip(&adjacency.src).for_each(copy);
        }
        let target = larger(abs_tol, tol * start);
        let system = System {
            adjacency,
            upper,
            values,
            diagonal,
            rhs,
            parallel,
        };
        let mut left = None;
        let mut certified = |x: &[f64], done: &mut [[f64; 2]]| {
            if options.audit {
                lift.fill(0.0);
            }
            system.certified(x, target, bounds, lift, done)
                && (!options.audit || system.audit(x, target, lift))
        };
        if rz == 0.0 {
            return if certified(x, done) {
                Stop::Converged
            } else {
                Stop::Failed
            };
        }
        for iteration in 1..=max_iters.saturating_add(polish) {
            if kernel == Kernel::Upper {
                symmetric_product(matrix, p, ap);
            }
            let [curvature, _] = blocks!(parallel, done, (ap), |b: usize, (y,): (&mut [f64],)| {
                let d = &diagonal[b * BLOCK..];
                let sum = match kernel {
                    Kernel::Csr => row_products(adjacency, b, (d, p), y, |k| values[k]),
                    Kernel::Gather => row_products(adjacency, b, (d, p), y, |k| {
                        upper[adjacency.src[k] as usize]
                    }),
                    Kernel::Upper => dot(y, &p[b * BLOCK..b * BLOCK + y.len()]),
                };
                [sum, 0.0]
            });
            if !(rz.is_finite() && rz > 0.0 && curvature.is_finite() && curvature > 0.0) {
                return Stop::Failed;
            }
            *iterations = iteration;
            let alpha = rz / curvature;
            let [next, size] = blocks!(parallel, done, (x, r), |b: usize,
                                                                (x, r): (
                &mut [f64],
                &mut [f64]
            )| {
                let i = b * BLOCK..b * BLOCK + x.len();
                advance(x, r, [&p[i.clone()], &ap[i.clone()], &inverse[i]], alpha)
            });
            if !next.is_finite() {
                return Stop::Failed;
            }
            // The recursive residual is only a cheap screen. Recheck the actual
            // candidate, including after any user-requested extra iterations.
            if size <= target && certified(x, done) {
                let remaining = left.get_or_insert(polish);
                if *remaining == 0 || next == 0.0 {
                    return Stop::Converged;
                }
                *remaining -= 1;
            } else if iteration >= max_iters && left.is_none() {
                return Stop::Failed;
            }
            let beta = next / rz;
            rz = next;
            blocks!(parallel, done, (p), |b: usize, (p,): (&mut [f64],)| {
                for ((p, r), d) in p.iter_mut().zip(&r[b * BLOCK..]).zip(&inverse[b * BLOCK..]) {
                    *p = d * r + beta * *p;
                }
                [0.0; 2]
            });
        }
        Stop::Failed
    }
}

include!("jacobi_certificate.rs");

/// `y = A p` in one pass over the upper triangle.
fn symmetric_product(matrix: &CsrMatrix, p: &[f64], y: &mut [f64]) {
    let (row_ptr, col) = (&matrix.pattern.row_ptr, &matrix.pattern.col_idx);
    y.fill(0.0);
    for (i, &own) in p.iter().enumerate() {
        let entries = row_ptr[i]..row_ptr[i + 1];
        let mut acc = y[i] + matrix.values[entries.start] * own;
        let off_diagonal = entries.start + 1..entries.end;
        for (&j, &w) in col[off_diagonal.clone()]
            .iter()
            .zip(&matrix.values[off_diagonal])
        {
            acc += w * p[j];
            y[j] += w * own;
        }
        y[i] = acc;
    }
}

impl LinearSolver for JacobiPcgSolver {
    fn name(&self) -> &'static str {
        "jacobi-pcg"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        pattern.validate_spd_upper()?;
        if pattern.n.max(2 * pattern.nnz()) > u32::MAX as usize {
            return Err(SolverError::Pattern("too many entries".into()));
        }
        self.direct_analyzed = false;
        self.held = None;
        self.shape = Some((pattern.n, pattern.nnz()));
        self.adjacency.rebuild(pattern);
        let copied = match self.options.kernel {
            Kernel::Csr => self.adjacency.col.len(),
            _ => 0,
        };
        self.work.resize(pattern.n, copied);
        #[cfg(feature = "amg-parallel")]
        if self.options.threads > 1 && self.pool.is_none() && pattern.n >= PAR_MIN_ROWS {
            self.pool = Some(std::sync::Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(self.options.threads - 1)
                    .build()
                    .map_err(|e| SolverError::Backend(format!("Jacobi worker threads: {e}")))?,
            ));
        }
        let index = &self.adjacency;
        let bytes = 8 * self.work.capacity()
            + 4 * (index.ptr.capacity() + index.col.capacity() + index.src.capacity());
        PEAK_BYTES.fetch_max(bytes as u64, Relaxed);
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let n = matrix.pattern.n;
        self.check(matrix, n, n)?;
        self.held = Some(matrix.clone());
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let matrix = self
            .held
            .take()
            .ok_or(SolverError::OutOfOrder("solve before factor"))?;
        let result = self.factor_solve(&matrix, rhs, x);
        self.held = Some(matrix);
        result
    }

    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        self.check(matrix, rhs.len(), x.len())?;
        let started = Instant::now();
        let stop = self.iterate(matrix, rhs, x);
        let (rows, iterations) = (rhs.len() as u64, self.last_iterations as u64);
        SOLVES.fetch_add(1, Relaxed);
        ITERATIONS.fetch_add(iterations, Relaxed);
        MAX_ITERATIONS.fetch_max(iterations, Relaxed);
        ROWS.fetch_add(rows, Relaxed);
        ROW_ITERATIONS.fetch_add(rows * iterations, Relaxed);
        let result = if stop == Stop::Converged {
            Ok(())
        } else {
            FALLBACKS.fetch_add(1, Relaxed);
            let direct = self.direct.get_or_insert_with(|| {
                DIRECT_SOLVERS.fetch_add(1, Relaxed);
                (self.make_direct)()
            });
            let analyzed = if self.direct_analyzed {
                Ok(())
            } else {
                direct.analyze(&matrix.pattern)
            };
            self.direct_analyzed = analyzed.is_ok();
            analyzed.and_then(|()| direct.factor_solve(matrix, rhs, x))
        };
        SOLVE_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skyline::SkylineSolver;
    use std::cell::Cell;
    use std::rc::Rc;

    /// A direct solver that expands the upper triangle for the skyline reference and counts how
    /// often one is made.
    struct Direct(SkylineSolver);

    fn full(upper: &CsrMatrix) -> CsrMatrix {
        let n = upper.pattern.n;
        let mut dense = vec![0.0; n * n];
        for i in 0..n {
            for k in upper.pattern.row_ptr[i]..upper.pattern.row_ptr[i + 1] {
                let j = upper.pattern.col_idx[k];
                dense[i * n + j] = upper.values[k];
                dense[j * n + i] = upper.values[k];
            }
        }
        CsrMatrix::from_dense(n, &dense)
    }

    impl LinearSolver for Direct {
        fn name(&self) -> &'static str {
            "test-direct"
        }
        fn analyze(&mut self, _: &CsrPattern) -> Result<(), SolverError> {
            Ok(())
        }
        fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
            let full = full(matrix);
            self.0.analyze(&full.pattern)?;
            self.0.factor(&full)
        }
        fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
            self.0.solve(rhs, x)
        }
    }

    fn counted() -> (Rc<Cell<usize>>, MakeDirect) {
        let made = Rc::new(Cell::new(0));
        let count = made.clone();
        let make = Box::new(move || {
            count.set(count.get() + 1);
            Box::new(Direct(SkylineSolver::new())) as Box<dyn LinearSolver>
        });
        (made, make)
    }

    /// The five-point pressure system of a `w` by `h` grid with uneven face weights. `storage`
    /// is the storage term relative to the weights: large is the SWE regime, small the
    /// diffusion-wave one.
    fn grid(w: usize, h: usize, storage: f64) -> (CsrMatrix, Vec<f64>) {
        let n = w * h;
        let mut seed = 7_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1_u64 << 31) as f64
        };
        let (mut row_ptr, mut col_idx, mut values) = (vec![0], Vec::new(), Vec::new());
        let mut diagonal = vec![0.0; n];
        for i in 0..n {
            col_idx.push(i);
            values.push(0.0);
            let right = (i % w + 1 < w).then_some(i + 1);
            let below = (i + w < n).then_some(i + w);
            for j in right.into_iter().chain(below) {
                let weight = 0.1 + next();
                col_idx.push(j);
                values.push(-weight);
                diagonal[i] += weight;
                diagonal[j] += weight;
            }
            row_ptr.push(col_idx.len());
        }
        for i in 0..n {
            values[row_ptr[i]] = diagonal[i] + storage * (0.5 + next());
        }
        let rhs = (0..n).map(|_| next() - 0.5).collect();
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        (CsrMatrix { pattern, values }, rhs)
    }

    fn run(
        options: JacobiOptions,
        make: MakeDirect,
        a: &CsrMatrix,
        b: &[f64],
    ) -> (JacobiPcgSolver, Vec<f64>) {
        let mut solver = JacobiPcgSolver::new(options, make);
        let mut x = vec![f64::NAN; b.len()];
        solver.analyze(&a.pattern).unwrap();
        solver.factor_solve(a, b, &mut x).unwrap();
        (solver, x)
    }

    fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_dominant_system_converges_without_making_a_direct_solver() {
        let (a, b) = grid(23, 17, 4.0);
        let mut direct = Direct(SkylineSolver::new());
        let mut exact = vec![0.0; b.len()];
        direct.factor_solve(&a, &b, &mut exact).unwrap();
        for kernel in [Kernel::Csr, Kernel::Gather, Kernel::Upper] {
            let (made, make) = counted();
            let options = JacobiOptions {
                kernel,
                ..JacobiOptions::default()
            };
            let (mut solver, x) = run(options, make, &a, &b);
            assert!(largest_difference(&x, &exact) < 1e-8, "{kernel:?}");
            assert!((2..30).contains(&solver.last_iterations()), "{kernel:?}");
            assert_eq!(solver.work.values.is_empty(), kernel != Kernel::Csr);
            assert!(!solver.adjacency.col.is_empty());
            // New values on the same pattern, a smaller pattern, and a zero right-hand side.
            let (small, rhs) = grid(5, 4, 2.0);
            for (a, b) in [(&grid(23, 17, 9.0).0, &b), (&small, &rhs)] {
                let (mut y, mut exact) = (vec![0.0; b.len()], vec![0.0; b.len()]);
                solver.analyze(&a.pattern).unwrap();
                solver.factor_solve(a, b, &mut y).unwrap();
                direct.factor_solve(a, b, &mut exact).unwrap();
                assert!(largest_difference(&y, &exact) < 1e-8);
            }
            let mut zero = vec![1.0; 20];
            solver.factor_solve(&small, &[0.0; 20], &mut zero).unwrap();
            assert_eq!(zero, [0.0; 20]);
            assert_eq!(made.get(), 0);
            assert!(!solver.made_direct());
        }
    }

    #[test]
    fn a_stiff_system_falls_back_once_per_solve_and_makes_one_direct_solver() {
        let (a, b) = grid(40, 30, 1e-6);
        let (made, make) = counted();
        let options = JacobiOptions {
            max_iters: 10,
            ..JacobiOptions::default()
        };
        let (mut solver, x) = run(options, make, &a, &b);
        let mut exact = vec![0.0; b.len()];
        Direct(SkylineSolver::new())
            .factor_solve(&a, &b, &mut exact)
            .unwrap();
        assert_eq!(solver.last_iterations(), 10);
        assert_eq!(x, exact);
        let mut again = vec![0.0; b.len()];
        solver.factor(&a).unwrap();
        solver.solve(&b, &mut again).unwrap();
        assert_eq!(again, exact);
        assert_eq!(made.get(), 1);
    }

    /// Not positive definite: the iteration breaks down and the direct solver answers.
    #[test]
    fn a_breakdown_goes_to_the_direct_solver() {
        let dense = [1.0, 3.0, 0.0, 1.0];
        let a = CsrMatrix::from_dense(2, &dense);
        let (made, make) = counted();
        let (_, x) = run(JacobiOptions::default(), make, &a, &[1.0, -1.0]);
        assert_eq!(made.get(), 1);
        assert!(largest_difference(&x, &[-0.5, 0.5]) < 1e-15, "{x:?}");
    }

    #[test]
    fn polishing_adds_iterations_and_accuracy() {
        let (a, b) = grid(60, 50, 3.0);
        let mut exact = vec![0.0; b.len()];
        Direct(SkylineSolver::new())
            .factor_solve(&a, &b, &mut exact)
            .unwrap();
        let loose = JacobiOptions {
            tol: 1e-3,
            polish: 0,
            ..JacobiOptions::default()
        };
        let (plain, x) = run(loose, counted().1, &a, &b);
        let (polished, y) = run(JacobiOptions { polish: 2, ..loose }, counted().1, &a, &b);
        assert_eq!(polished.last_iterations(), plain.last_iterations() + 2);
        assert!(largest_difference(&y, &exact) < 0.5 * largest_difference(&x, &exact));
        // One row: the first iteration is exact, and polishing past it is not a breakdown.
        let one = CsrMatrix::from_dense(1, &[4.0]);
        let (_, x) = run(
            JacobiOptions { polish: 3, ..loose },
            counted().1,
            &one,
            &[2.0],
        );
        assert_eq!(x, [0.5]);
    }

    #[cfg(feature = "amg-parallel")]
    #[test]
    fn the_solution_does_not_depend_on_threads_or_on_the_value_copy() {
        // 5 blocks and a partial one.
        let (a, b) = grid(211, 101, 1.0);
        assert!(b.len() > PAR_MIN_ROWS && b.len() % BLOCK != 0);
        let solve = |kernel, threads| {
            let options = JacobiOptions {
                kernel,
                threads,
                ..JacobiOptions::default()
            };
            let (solver, x) = run(options, counted().1, &a, &b);
            assert_eq!(solver.pool.is_some(), threads > 1);
            assert!(!solver.made_direct());
            x.into_iter().map(f64::to_bits).collect::<Vec<_>>()
        };
        let one = solve(Kernel::Csr, 1);
        for threads in [2, 3, 8] {
            assert!(solve(Kernel::Csr, threads) == one, "{threads} threads");
        }
        assert!(solve(Kernel::Gather, 1) == one);
        assert!(solve(Kernel::Gather, 4) == one);
        assert!(solve(Kernel::Upper, 1) == solve(Kernel::Upper, 4));
    }

    #[test]
    fn strict_certificate_rejects_adjacent_uncovered_rows_even_at_zero_residual() {
        // A 3-cell chain with only the last cell anchored. Eliminating one
        // sliver leaves a second zero margin. Never accept via r == 0.
        let a = CsrMatrix::from_dense(3, &[1., -1., 0., 0., 2., -1., 0., 0., 2.]);
        let (made, make) = counted();
        let (_, x) = run(JacobiOptions::default(), make, &a, &[0.; 3]);
        assert_eq!(made.get(), 1);
        assert_eq!(x, [0.; 3]);
    }

    #[test]
    fn independent_sliver_passes_both_schur_and_directed_enclosure() {
        let a = CsrMatrix::from_dense(2, &[1., -1., 0., 2.]);
        let (made, make) = counted();
        let (_, x) = run(
            JacobiOptions {
                audit: true,
                abs_tol: 1e-7,
                ..Default::default()
            },
            make,
            &a,
            &[0., 1.],
        );
        assert_eq!(made.get(), 0);
        assert!(largest_difference(&x, &[1., 1.]) < 1e-7);
    }

    #[test]
    fn certification_uses_the_stored_equations_and_rejects_positive_off_diagonals() {
        let mut adjacency = Adjacency::default();
        let a = CsrMatrix::from_dense(2, &[1., -0.999, 0., 1.]);
        adjacency.rebuild(&a.pattern);
        let sys = System {
            adjacency: &adjacency,
            upper: &a.values,
            values: &[],
            diagonal: &[1., 1.],
            rhs: &[1e-8; 2],
            parallel: false,
        };
        let mut bounds = [RowBound::default(); 2];
        let mut lift = [0.; 2];
        let mut done = [[0.; 2]];
        // D^-1 r is below 1e-6, but the actual stage error is 1e-5.
        assert!(!sys.certified(&[0.; 2], 1e-6, &mut bounds, &mut lift, &mut done));
        assert!(!sys.audit(&[0.; 2], 1e-6, &lift));
        assert!(!sys.certified(&[f64::NAN, 0.], 1e-6, &mut bounds, &mut lift, &mut done));
        let positive = System {
            upper: &[1., 0.1, 1.],
            rhs: &[0.; 2],
            ..sys
        };
        assert!(!positive.certified(&[0.; 2], 1e-6, &mut bounds, &mut lift, &mut done));
        assert!(!positive.audit(&[0.; 2], 1e-6, &lift));
    }

    #[test]
    fn a_matrix_of_another_shape_is_refused() {
        let (a, b) = grid(6, 5, 1.0);
        let mut solver = JacobiPcgSolver::new(JacobiOptions::default(), counted().1);
        let mut x = vec![0.0; b.len()];
        assert!(matches!(
            solver.factor_solve(&a, &b, &mut x),
            Err(SolverError::OutOfOrder(_))
        ));
        solver.analyze(&a.pattern).unwrap();
        assert!(solver.factor_solve(&grid(5, 5, 1.0).0, &b, &mut x).is_err());
        assert!(solver.factor_solve(&a, &b[1..], &mut x).is_err());
    }

    #[test]
    fn the_request_is_off_by_default_and_refuses_unusable_values() {
        let ask = |pairs: &[(&str, &str)]| {
            request(
                |name| (pairs.iter().find(|p| p.0 == name)).map(|p| p.1.to_owned()),
                2,
            )
        };
        assert_eq!(ask(&[]), Ok(None));
        assert_eq!(ask(&[(SWE_JACOBI_ENV, "0"), (TOL_ENV, "x")]), Ok(None));
        let (scope, options) = ask(&[(SWE_JACOBI_ENV, "1")]).unwrap().unwrap();
        assert_eq!(scope, Scope::Swe);
        assert_eq!(
            options,
            JacobiOptions {
                threads: 2,
                ..JacobiOptions::default()
            }
        );
        let set = [
            (SWE_JACOBI_ENV, "dw"),
            (TOL_ENV, "1e-6"),
            (ABS_TOL_ENV, "1e-7"),
            (MAX_ITERS_ENV, "40"),
            (POLISH_ENV, "5"),
            (KERNEL_ENV, "gather"),
        ];
        assert_eq!(
            ask(&set),
            Ok(Some((
                Scope::SweAndDiffusionWave,
                JacobiOptions {
                    tol: 1e-6,
                    abs_tol: 1e-7,
                    max_iters: 40,
                    polish: 5,
                    audit: false,
                    kernel: Kernel::Gather,
                    threads: 2,
                }
            )))
        );
        assert!(ask(&[(SWE_JACOBI_ENV, "yes")]).is_err());
        for (name, value) in [
            (TOL_ENV, "0"),
            (ABS_TOL_ENV, "nan"),
            (MAX_ITERS_ENV, "0"),
            (POLISH_ENV, "-1"),
            (KERNEL_ENV, "amg"),
        ] {
            let error = ask(&[(SWE_JACOBI_ENV, "1"), (name, value)]).unwrap_err();
            assert!(error.contains(name), "{error}");
        }
    }
}
