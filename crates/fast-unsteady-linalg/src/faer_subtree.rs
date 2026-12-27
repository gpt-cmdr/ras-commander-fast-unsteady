//! Supernodal `L Lᵀ` kernels on faer's symbolic structure: the one-right-hand-side supernode
//! solves, and (with `faer-parallel` on x86-64) elimination-tree subtree parallelism.
//!
//! faer factors supernodes one after another and only threads the dense kernels inside each one.
//! On 2D meshes most supernodes are small, so that leaves the other cores idle. A supernode reads
//! only its descendants in the elimination tree and writes only its own columns, so disjoint
//! subtrees can be factored at the same time with the same arithmetic: each supernode runs the
//! same kernel calls, on the same operands, in the same order as faer's serial
//! `factorize_supernodal_numeric_llt`. The supernodes above the cut run afterwards in index
//! order. With serial kernels there the factor is bitwise faer's; `top_threads > 1` also threads
//! the dense kernels of those supernodes.
//!
//! The solves follow the same split. The backward solve of a subtree only reads already-solved
//! ancestors. The forward solve of a subtree records its updates to ancestor rows and they are
//! applied in supernode order, so every entry sees the serial sequence of subtractions.

use faer::prelude::{Reborrow, ReborrowMut};
use faer::{Accum, Conj, MatMut, MatRef, Par, linalg};

/// Supernodes this narrow scatter each column's update directly.
const DIRECT_SCATTER_MAX: usize = 8;
/// Supernodes this wide (and with this many rows below) use faer's dense kernels.
const DENSE_THRESH: usize = 128;

#[inline]
fn per_column(size: usize, pat_len: usize) -> bool {
    size <= DIRECT_SCATTER_MAX || pat_len == 0
}

#[inline]
fn dense(size: usize, pat_len: usize) -> bool {
    size >= DENSE_THRESH && pat_len >= DENSE_THRESH
}

/// Run-time SIMD width of the hand-written supernode solve loops in this module (faer and
/// `private-gemm-x86` dispatch their own kernels).
///
/// The loops are compiled three times: for the x86-64 baseline (SSE2), and inside
/// `#[target_feature]` wrappers for AVX2 and AVX-512F. No wrapper enables or calls a fused
/// multiply-add, and Rust never contracts `a * b - c`, so every value is the same separately
/// rounded product and difference as in the baseline loop. Only element-wise loops (and the
/// fixed four-accumulator dot product, whose lanes are those of the scalar code) widen, so the
/// solves are bitwise the baseline ones at every width. `FAST_UNSTEADY_SUPERNODE_SIMD` (`base`,
/// `avx2`, `avx512`) caps the width, for comparisons.
#[cfg(target_arch = "x86_64")]
mod simd_width {
    use std::sync::atomic::{AtomicU8, Ordering};

    pub(super) const BASE: u8 = 1;
    pub(super) const AVX2: u8 = 2;
    pub(super) const AVX512: u8 = 3;

    static WIDTH: AtomicU8 = AtomicU8::new(0);

    /// The width for this host (detected once).
    #[inline]
    pub(super) fn get() -> u8 {
        match WIDTH.load(Ordering::Relaxed) {
            0 => detect(),
            width => width,
        }
    }

    #[cold]
    fn detect() -> u8 {
        let host = if std::arch::is_x86_feature_detected!("avx512f") {
            AVX512
        } else if std::arch::is_x86_feature_detected!("avx2") {
            AVX2
        } else {
            BASE
        };
        let cap = match std::env::var("FAST_UNSTEADY_SUPERNODE_SIMD").as_deref() {
            Ok("base" | "off" | "0") => BASE,
            Ok("avx2") => AVX2,
            _ => AVX512,
        };
        let width = host.min(cap);
        WIDTH.store(width, Ordering::Relaxed);
        width
    }
}

/// Supernodes with less work than this skip the width dispatch (no loop is long enough).
#[cfg(target_arch = "x86_64")]
const SIMD_MIN_ROWS: usize = 16;

/// Forward solve of one supernode. `ls` is the `(size + pat.len()) x size` supernode block.
/// Updates of the rows `pat[..inside]` are applied to `x`; those of `pat[inside..]` are written
/// to `out` (one value per row, or `size` rows of values when the supernode scatters column by
/// column) for [`forward_replay`].
///
/// # Safety
/// `x` must be valid for the supernode's columns and pattern rows, nothing else may access the
/// supernode's columns or `pat[..inside]` during the call, and `out` must hold
/// [`deferred_len`] values when `inside < pat.len()`.
#[inline]
pub(crate) unsafe fn forward_supernode(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    inside: usize,
    x: *mut f64,
    out: *mut f64,
    tmp: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if ls.ncols().max(pat.len()) >= SIMD_MIN_ROWS {
        match simd_width::get() {
            // SAFETY: the width was detected on this host; the contract is the caller's.
            simd_width::AVX512 => {
                return unsafe { forward_supernode_avx512(ls, start, pat, inside, x, out, tmp) };
            }
            simd_width::AVX2 => {
                return unsafe { forward_supernode_avx2(ls, start, pat, inside, x, out, tmp) };
            }
            _ => {}
        }
    }
    // SAFETY: as above.
    unsafe { forward_supernode_body(ls, start, pat, inside, x, out, tmp) }
}

/// [`forward_supernode`] compiled for AVX2 (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_supernode_avx2(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    inside: usize,
    x: *mut f64,
    out: *mut f64,
    tmp: &mut [f64],
) {
    // SAFETY: as [`forward_supernode`].
    unsafe { forward_supernode_body(ls, start, pat, inside, x, out, tmp) }
}

/// [`forward_supernode`] compiled for AVX-512F (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_supernode_avx512(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    inside: usize,
    x: *mut f64,
    out: *mut f64,
    tmp: &mut [f64],
) {
    // SAFETY: as [`forward_supernode`].
    unsafe { forward_supernode_body(ls, start, pat, inside, x, out, tmp) }
}

/// The loops of [`forward_supernode`], inlined into each width's wrapper.
///
/// # Safety
/// As [`forward_supernode`].
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn forward_supernode_body(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    inside: usize,
    x: *mut f64,
    out: *mut f64,
    tmp: &mut [f64],
) {
    let size = ls.ncols();
    let pat_len = pat.len();
    let outside = pat_len - inside;
    // SAFETY: the caller owns these columns; pattern rows lie after them.
    let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };

    let apply = |t: &[f64]| {
        for (&row, &ti) in pat[..inside].iter().zip(t) {
            // SAFETY: the caller owns the inside rows.
            unsafe { *x.add(row as usize) -= ti };
        }
        if outside != 0 {
            // SAFETY: `out` holds the deferred rows of this supernode.
            unsafe { std::ptr::copy_nonoverlapping(t[inside..].as_ptr(), out, outside) };
        }
    };

    if dense(size, pat_len) {
        let (ls_top, ls_bot) = ls.split_at_row(size);
        let mut top = MatMut::from_column_major_slice_mut(x_top, size, 1);
        linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
            ls_top,
            Conj::No,
            top.rb_mut(),
            Par::Seq,
        );
        let t = &mut tmp[..pat_len];
        let mut tmat = MatMut::from_column_major_slice_mut(&mut *t, pat_len, 1);
        linalg::matmul::matmul_with_conj(
            tmat.rb_mut(),
            Accum::Replace,
            ls_bot,
            Conj::No,
            top.rb(),
            Conj::No,
            1.0,
            Par::Seq,
        );
        apply(t);
        return;
    }

    if per_column(size, pat_len) {
        for j in 0..size {
            let col = ls.col(j).try_as_col_major().unwrap().as_slice();
            let xj = x_top[j] / col[j];
            x_top[j] = xj;
            for (xi, &lij) in x_top[j + 1..].iter_mut().zip(&col[j + 1..size]) {
                *xi -= lij * xj;
            }
            let bot = &col[size..size + pat_len];
            for (&row, &lij) in pat[..inside].iter().zip(bot) {
                // SAFETY: the caller owns the inside rows.
                unsafe { *x.add(row as usize) -= lij * xj };
            }
            for (i, &lij) in bot[inside..].iter().enumerate() {
                // SAFETY: `out` holds `size * outside` values.
                unsafe { *out.add(j * outside + i) = lij * xj };
            }
        }
        return;
    }

    let t = &mut tmp[..pat_len];
    for j in 0..size {
        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
        let xj = x_top[j] / col[j];
        x_top[j] = xj;
        for (xi, &lij) in x_top[j + 1..].iter_mut().zip(&col[j + 1..size]) {
            *xi -= lij * xj;
        }
        let bot = &col[size..size + pat_len];
        if j == 0 {
            for (ti, &lij) in t.iter_mut().zip(bot) {
                *ti = lij * xj;
            }
        } else {
            for (ti, &lij) in t.iter_mut().zip(bot) {
                *ti += lij * xj;
            }
        }
    }
    apply(t);
}

/// Number of deferred values [`forward_supernode`] writes for a supernode.
#[inline]
#[cfg_attr(
    not(all(feature = "faer-parallel", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(crate) fn deferred_len(size: usize, pat_len: usize, inside: usize) -> usize {
    let outside = pat_len - inside;
    if per_column(size, pat_len) && !dense(size, pat_len) {
        size * outside
    } else {
        outside
    }
}

/// Apply the deferred updates of one supernode, in the order [`forward_supernode`] would have.
///
/// # Safety
/// `x` must be valid and exclusively owned at the rows `pat[inside..]`; `out` must hold what
/// `forward_supernode` wrote for the same supernode.
#[inline]
#[cfg_attr(
    not(all(feature = "faer-parallel", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(crate) unsafe fn forward_replay(
    size: usize,
    pat: &[u32],
    inside: usize,
    x: *mut f64,
    out: *const f64,
) {
    let outside = pat.len() - inside;
    if outside == 0 {
        return;
    }
    let columns = deferred_len(size, pat.len(), inside) / outside;
    for j in 0..columns {
        for (i, &row) in pat[inside..].iter().enumerate() {
            // SAFETY: per the contract.
            unsafe { *x.add(row as usize) -= *out.add(j * outside + i) };
        }
    }
}

/// Backward (`Lᵀ`) solve of one supernode: reads `x` at the pattern rows, writes the
/// supernode's columns.
///
/// # Safety
/// `x` must be valid for the supernode's columns and pattern rows; nothing may write the
/// pattern rows or access the columns during the call.
#[inline]
pub(crate) unsafe fn backward_supernode(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    x: *mut f64,
    tmp: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if ls.ncols().max(pat.len()) >= SIMD_MIN_ROWS {
        match simd_width::get() {
            // SAFETY: the width was detected on this host; the contract is the caller's.
            simd_width::AVX512 => {
                return unsafe { backward_supernode_avx512(ls, start, pat, x, tmp) };
            }
            simd_width::AVX2 => return unsafe { backward_supernode_avx2(ls, start, pat, x, tmp) },
            _ => {}
        }
    }
    // SAFETY: as above.
    unsafe { backward_supernode_body(ls, start, pat, x, tmp) }
}

/// [`backward_supernode`] compiled for AVX2 (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn backward_supernode_avx2(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    x: *mut f64,
    tmp: &mut [f64],
) {
    // SAFETY: as [`backward_supernode`].
    unsafe { backward_supernode_body(ls, start, pat, x, tmp) }
}

/// [`backward_supernode`] compiled for AVX-512F (no FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn backward_supernode_avx512(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    x: *mut f64,
    tmp: &mut [f64],
) {
    // SAFETY: as [`backward_supernode`].
    unsafe { backward_impl::<true>(ls, start, pat, x, tmp) }
}

/// Two independent four-accumulator dots in one FP64 vector. The triangle
/// still consumes the two results in descending column order. Duplicating
/// the four RHS entries keeps the original reduction tree in each half.
///
/// # Safety
/// The calling CPU must support AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pair_dot(a: &[f64], b: &[f64], rhs: &[f64]) -> [f64; 2] {
    use std::arch::x86_64::*;
    assert_eq!(a.len(), rhs.len());
    assert_eq!(b.len(), rhs.len());
    let mut acc = _mm512_setzero_pd();
    let mut i = 0;
    // SAFETY: each input has at least four elements left. None of the
    // loads or stores require alignment. No reduction crosses columns.
    let mut lanes = [0.0; 8];
    unsafe {
        while rhs.len() - i >= 4 {
            let left = _mm256_loadu_pd(a.as_ptr().add(i));
            let right = _mm256_loadu_pd(b.as_ptr().add(i));
            let both = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(left), right);
            let v = _mm512_broadcast_f64x4(_mm256_loadu_pd(rhs.as_ptr().add(i)));
            acc = _mm512_add_pd(acc, _mm512_mul_pd(both, v));
            i += 4;
        }
        _mm512_storeu_pd(lanes.as_mut_ptr(), acc);
    }
    let mut x = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    let mut y = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    for k in i..rhs.len() {
        x += a[k] * rhs[k];
        y += b[k] * rhs[k];
    }
    [x, y]
}

/// The loops of [`backward_supernode`], inlined into each width's wrapper.
///
/// # Safety
/// As [`backward_supernode`].
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn backward_supernode_body(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    x: *mut f64,
    tmp: &mut [f64],
) {
    // SAFETY: as above, without the paired kernel.
    unsafe { backward_impl::<false>(ls, start, pat, x, tmp) }
}

/// # Safety
/// As for backward_supernode. PAIRED additionally requires AVX-512F on x86-64.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn backward_impl<const PAIRED: bool>(
    ls: MatRef<'_, f64>,
    start: usize,
    pat: &[u32],
    x: *mut f64,
    tmp: &mut [f64],
) {
    let size = ls.ncols();
    let pat_len = pat.len();
    // SAFETY: the caller owns these columns; pattern rows lie after them.
    let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };
    // SAFETY: pattern rows are solved already and nobody writes them.
    let at = |row: u32| unsafe { *x.add(row as usize) };

    if dense(size, pat_len) {
        let (ls_top, ls_bot) = ls.split_at_row(size);
        for (ti, &row) in tmp[..pat_len].iter_mut().zip(pat) {
            *ti = at(row);
        }
        let tmat = MatRef::from_column_major_slice(&tmp[..pat_len], pat_len, 1);
        let mut top = MatMut::from_column_major_slice_mut(x_top, size, 1);
        linalg::matmul::matmul_with_conj(
            top.rb_mut(),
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
            top.rb_mut(),
            Par::Seq,
        );
        return;
    }

    if per_column(size, pat_len) {
        for j in (0..size).rev() {
            let col = ls.col(j).try_as_col_major().unwrap().as_slice();
            let mut acc = x_top[j];
            for (&row, &lij) in pat.iter().zip(&col[size..size + pat_len]) {
                acc -= lij * at(row);
            }
            for (&xi, &lij) in x_top[j + 1..].iter().zip(&col[j + 1..size]) {
                acc -= lij * xi;
            }
            x_top[j] = acc / col[j];
        }
        return;
    }

    let t = &mut tmp[..pat_len];
    for (ti, &row) in t.iter_mut().zip(pat) {
        *ti = at(row);
    }
    let mut finish = |j: usize, col: &[f64], bot_sum: f64| {
        let mut sub_sum = 0.0;
        for (&xi, &lij) in x_top[j + 1..].iter().zip(&col[j + 1..size]) {
            sub_sum += lij * xi;
        }
        x_top[j] = (x_top[j] - bot_sum - sub_sum) / col[j];
    };
    let mut remaining = size;
    #[cfg(target_arch = "x86_64")]
    if PAIRED && pat_len >= 16 {
        let column = |j: usize| ls.col(j).try_as_col_major().unwrap().as_slice();
        while remaining >= 2 {
            let j = remaining - 1;
            let (a, b) = (column(j), column(j - 1));
            // SAFETY: only the runtime-checked 512-bit wrapper requests pairing.
            let [u, v] = unsafe { pair_dot(&a[size..size + pat_len], &b[size..size + pat_len], t) };
            finish(j, a, u);
            finish(j - 1, b, v);
            remaining -= 2;
        }
    }
    while remaining > 0 {
        remaining -= 1;
        let j = remaining;
        let col = ls.col(j).try_as_col_major().unwrap().as_slice();
        let bot = &col[size..size + pat_len];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let chunks = pat_len / 4;
        for k in 0..chunks {
            let i = k * 4;
            s0 += bot[i] * t[i];
            s1 += bot[i + 1] * t[i + 1];
            s2 += bot[i + 2] * t[i + 2];
            s3 += bot[i + 3] * t[i + 3];
        }
        let mut bot_sum = (s0 + s1) + (s2 + s3);
        for i in chunks * 4..pat_len {
            bot_sum += bot[i] * t[i];
        }
        finish(j, col, bot_sum);
    }
}

/// Factorization controls for [`SubtreePlan::factor`]. Only the threaded x86-64 factor reads
/// them; other builds construct the value and keep the serial path.
#[derive(Clone, Copy)]
#[cfg_attr(
    not(all(feature = "faer-parallel", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(crate) struct FactorConfig<'a> {
    /// Run the subtree tasks in turn on the calling thread instead of on the rayon pool.
    pub serial: bool,
    pub top_threads: usize,
    pub zero_prune: bool,
    /// Enable column-tile block-sparse Schur complement GEMMs (`C -= sum_ct A[:,ct] B[:,ct]^T`)
    /// skipping exact-zero 32x32 tiles even when `tile_ic_delta == 0.0`.
    pub block_sparse: bool,
    /// Storage-scaled supernodal 32x32 Tile-IC drop budget (`0.0` = exact Cholesky).
    pub tile_ic_delta: f64,
    /// `1.0 / sqrt(D[fwd[p]])` in permuted order (`+inf` when `D <= 0.0`), length `n` when
    /// `tile_ic_delta > 0.0`, else empty.
    pub inv_sqrt_d: &'a [f64],
    /// Run the descendant-update loop of each threaded top supernode as `top_threads`
    /// target-column chunks in parallel (one fork-join per supernode, serial GEMMs inside),
    /// instead of one threaded GEMM per descendant. Every target entry receives the same
    /// updates in the same descendant order.
    pub top_chunked: bool,
    /// Apply serial descendant updates of at most this many multiply-adds
    /// (`rows x cols x k`) with a direct scatter loop instead of the GEMM kernel (`0` = off).
    pub small_update: usize,
}

#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub(crate) use plan::SubtreePlan;
#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
pub(crate) use plan::{set_profile, take_profile};

/// Builds without `faer-parallel` (or not x86-64) never have a plan.
#[cfg(not(all(feature = "faer-parallel", target_arch = "x86_64")))]
pub(crate) enum SubtreePlan {}

#[cfg(not(all(feature = "faer-parallel", target_arch = "x86_64")))]
impl SubtreePlan {
    pub(crate) fn new(
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: Option<&[u32]>,
        _: &[usize],
        _: &[usize],
        _: usize,
    ) -> Option<Self> {
        None
    }

    pub(crate) fn bytes(&self) -> usize {
        match *self {}
    }

    pub(crate) fn shape(&self) -> (usize, usize, f64) {
        match *self {}
    }

    pub(crate) fn factor(
        &self,
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: &[f64],
        _: &mut [f64],
        _: FactorConfig<'_>,
        _: Option<&[u8]>,
    ) -> Result<usize, usize> {
        match *self {}
    }

    pub(crate) fn changed_paths(&self, _: &[f64], _: &[f64], _: &mut Vec<u8>, _: usize) -> f64 {
        match *self {}
    }

    pub(crate) fn solve(
        &mut self,
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: &[f64],
        _: &mut [f64],
        _: &mut Vec<f64>,
        _: usize,
    ) {
        match *self {}
    }

    pub(crate) fn solve_forward(
        &mut self,
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: &[f64],
        _: &mut [f64],
        _: &mut Vec<f64>,
        _: usize,
    ) {
        match *self {}
    }

    pub(crate) fn solve_backward(
        &mut self,
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: &[f64],
        _: &mut [f64],
        _: &mut Vec<f64>,
        _: usize,
    ) {
        match *self {}
    }

    pub(crate) fn diag_report(
        &self,
        _: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<u32>,
        _: &[f64],
        _: usize,
    ) {
        match *self {}
    }
}

#[cfg(all(feature = "faer-parallel", target_arch = "x86_64"))]
mod plan {
    use super::{
        FactorConfig, backward_supernode, deferred_len, dense, forward_replay, forward_supernode,
    };
    use crate::spd_reuse;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::prelude::{Reborrow, ReborrowMut};
    use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
    use faer::{Conj, MatMut, MatRef, Par, linalg};
    use private_gemm_x86::{Accum, DType, DstKind, IType, InstrSet};
    use rayon::prelude::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    /// Opt-in factorization stage profile (diagnostic only; see [`set_profile`]).
    static PROFILE_ON: AtomicBool = AtomicBool::new(false);
    static PROFILE: Mutex<Option<Profile>> = Mutex::new(None);

    /// Turn the stage profile of [`SubtreePlan::factor`] on or off (clears what was collected).
    pub(crate) fn set_profile(on: bool) {
        *PROFILE.lock().unwrap() = None;
        PROFILE_ON.store(on, Ordering::Relaxed);
    }

    /// Wall-clock seconds of the stages of one or more supernode factorizations.
    #[derive(Default, Clone, Copy)]
    pub(crate) struct StageTimes {
        /// Zeroing the block and scattering the input values.
        pub asm: f64,
        /// The whole descendant-update loop (index maps, packing and GEMMs).
        pub upd: f64,
        /// Descendant GEMMs below the threading threshold (`<= 32^3`), and their count.
        pub upd_small: f64,
        pub n_small: u64,
        /// Descendant GEMMs above it, and their count.
        pub upd_big: f64,
        pub n_big: u64,
        /// Dense Cholesky of the diagonal block.
        pub potrf: f64,
        /// Triangular solve of the below-diagonal block.
        pub trsm: f64,
        /// Tile masks / Tile-IC dropping.
        pub post: f64,
    }

    impl StageTimes {
        fn add(&mut self, o: &StageTimes) {
            self.asm += o.asm;
            self.upd += o.upd;
            self.upd_small += o.upd_small;
            self.n_small += o.n_small;
            self.upd_big += o.upd_big;
            self.n_big += o.n_big;
            self.potrf += o.potrf;
            self.trsm += o.trsm;
            self.post += o.post;
        }

        fn total(&self) -> f64 {
            self.asm + self.upd + self.potrf + self.trsm + self.post
        }
    }

    #[derive(Clone, Copy)]
    enum Stage {
        Asm,
        Upd,
        Potrf,
        Trsm,
        Post,
    }

    /// Stage stopwatch writing into a `StageTimes` (a null record disables it).
    struct Lap {
        rec: *mut StageTimes,
        t: Option<Instant>,
    }

    impl Lap {
        #[inline]
        fn new(rec: *mut StageTimes) -> Self {
            Self {
                rec,
                t: (!rec.is_null()).then(Instant::now),
            }
        }

        #[inline]
        fn mark(&mut self, stage: Stage) {
            if let Some(t) = self.t {
                let now = Instant::now();
                let e = (now - t).as_secs_f64();
                // SAFETY: a non-null record is owned by the calling task for the call.
                let r = unsafe { &mut *self.rec };
                match stage {
                    Stage::Asm => r.asm += e,
                    Stage::Upd => r.upd += e,
                    Stage::Potrf => r.potrf += e,
                    Stage::Trsm => r.trsm += e,
                    Stage::Post => r.post += e,
                }
                self.t = Some(now);
            }
        }
    }

    /// Times one descendant update into the small or big GEMM bucket.
    struct UpdGuard {
        rec: *mut StageTimes,
        t: Option<Instant>,
        big: bool,
    }

    impl UpdGuard {
        #[inline]
        fn new(rec: *mut StageTimes, big: bool) -> Self {
            Self {
                rec,
                t: (!rec.is_null()).then(Instant::now),
                big,
            }
        }
    }

    impl Drop for UpdGuard {
        #[inline]
        fn drop(&mut self) {
            if let Some(t) = self.t {
                let e = t.elapsed().as_secs_f64();
                // SAFETY: as in `Lap::mark`.
                let r = unsafe { &mut *self.rec };
                if self.big {
                    r.upd_big += e;
                    r.n_big += 1;
                } else {
                    r.upd_small += e;
                    r.n_small += 1;
                }
            }
        }
    }

    /// One top supernode in the profile.
    #[derive(Clone, Copy)]
    struct TopRec {
        s: u32,
        level: u32,
        ncols: u32,
        pat: u32,
        times: StageTimes,
    }

    /// Accumulated factorization profile.
    #[derive(Default)]
    struct Profile {
        calls: u64,
        threads: usize,
        subtree_wall: f64,
        task_sum: f64,
        task_max: f64,
        n_tasks: usize,
        subtree_stages: StageTimes,
        top_wall: f64,
        top: Vec<TopRec>,
    }

    /// Summary of the collected profile, per factorization (averaged over the calls).
    pub(crate) struct ProfileSummary {
        pub report: String,
        pub calls: u64,
        pub subtree_wall: f64,
        pub top_wall: f64,
        /// Seconds of the top supernodes at each elimination-tree level from the root.
        pub level_time: Vec<f64>,
    }

    /// Take the collected profile (`None` when nothing was collected).
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn take_profile() -> Option<ProfileSummary> {
        use std::fmt::Write;
        let p = PROFILE.lock().unwrap().take()?;
        let c = p.calls.max(1) as f64;
        let ms = |v: f64| 1e3 * v / c;
        let mut out = String::new();
        let st = &p.subtree_stages;
        let _ = writeln!(
            out,
            "[prof] calls {} threads {} | subtree wall {:.2} ms  task cpu-sum {:.2} ms  task max {:.2} ms  tasks {}  balance(sum/(wall*thr)) {:.2}",
            p.calls,
            p.threads,
            ms(p.subtree_wall),
            ms(p.task_sum),
            ms(p.task_max),
            p.n_tasks,
            p.task_sum / (p.subtree_wall * p.threads.max(1) as f64).max(1e-30),
        );
        let _ = writeln!(
            out,
            "[prof] subtree cpu stages: asm {:.2} upd {:.2} (small {:.2} n={} big {:.2} n={}) potrf {:.2} trsm {:.2} post {:.2} ms",
            ms(st.asm),
            ms(st.upd),
            ms(st.upd_small),
            st.n_small / p.calls.max(1),
            ms(st.upd_big),
            st.n_big / p.calls.max(1),
            ms(st.potrf),
            ms(st.trsm),
            ms(st.post),
        );
        let max_level = p.top.iter().map(|r| r.level).max().unwrap_or(0) as usize;
        let mut level_time = vec![0.0; max_level + 1];
        let mut level_st = vec![StageTimes::default(); max_level + 1];
        let mut level_n = vec![0usize; max_level + 1];
        let mut level_cols = vec![(u32::MAX, 0u32); max_level + 1];
        for r in &p.top {
            let l = r.level as usize;
            level_time[l] += r.times.total() / c;
            level_st[l].add(&r.times);
            level_n[l] += 1;
            level_cols[l].0 = level_cols[l].0.min(r.ncols);
            level_cols[l].1 = level_cols[l].1.max(r.ncols);
        }
        let top_sum: f64 = p.top.iter().map(|r| r.times.total()).sum();
        let _ = writeln!(
            out,
            "[prof] top wall {:.2} ms  (stage sum {:.2} ms, {} supernodes)",
            ms(p.top_wall),
            ms(top_sum),
            p.top.len()
        );
        for l in 0..=max_level {
            let s = &level_st[l];
            let _ = writeln!(
                out,
                "[prof] top level {l}: n {} ncols {}..{} total {:.2} ms | asm {:.2} upd {:.2} (small {:.2} n={} big {:.2} n={}) potrf {:.2} trsm {:.2} post {:.2}",
                level_n[l],
                level_cols[l].0,
                level_cols[l].1,
                ms(s.total()),
                ms(s.asm),
                ms(s.upd),
                ms(s.upd_small),
                s.n_small / p.calls.max(1),
                ms(s.upd_big),
                s.n_big / p.calls.max(1),
                ms(s.potrf),
                ms(s.trsm),
                ms(s.post),
            );
        }
        for r in &p.top {
            let (k, m) = (f64::from(r.ncols), f64::from(r.pat));
            let fl = k * k * k / 3.0 + k * k * m + k * m * m;
            let t = &r.times;
            let _ = writeln!(
                out,
                "[prof]   sn {:>7} lvl {} ncols {:>5} pat {:>5} dense {:>6.3} GF | total {:>7.2} asm {:>6.2} upd {:>7.2} (s {:>6.2}/{} b {:>6.2}/{}) potrf {:>6.2} trsm {:>6.2} post {:>5.2} ms",
                r.s,
                r.level,
                r.ncols,
                r.pat,
                fl / 1e9,
                ms(t.total()),
                ms(t.asm),
                ms(t.upd),
                ms(t.upd_small),
                t.n_small / p.calls.max(1),
                ms(t.upd_big),
                t.n_big / p.calls.max(1),
                ms(t.potrf),
                ms(t.trsm),
                ms(t.post),
            );
        }
        Some(ProfileSummary {
            report: out,
            calls: p.calls,
            subtree_wall: p.subtree_wall / c,
            top_wall: p.top_wall / c,
            level_time,
        })
    }

    const ZONE_MASK: u32 = 0x3FFF_FFFF;
    const ZONE_TOP_OFF: u32 = 1 << 30;
    const ZONE_BOT: u32 = 2 << 30;

    const BOT_NONZERO: u8 = 0;
    const BOT_ZERO: u8 = 1;
    const DIAG_ONLY: u8 = 2;
    const BOT_SPARSE: u8 = 3;

    #[inline]
    fn is_bot_active(st: u8) -> bool {
        st == BOT_NONZERO || st == BOT_SPARSE
    }

    /// Controls of the descendant updates of one supernode: (prune, smallest panel work worth
    /// an active-column scan, Tile-IC on, direct scatter-loop cutoff, column-tile block-sparse
    /// Schur GEMMs).
    type UpdControls = (bool, usize, bool, usize, bool);

    const TILE: usize = 32;

    /// Shared mutable pointer handed to tasks that touch disjoint parts of one array.
    #[derive(Clone, Copy)]
    struct Shared(*mut f64);
    // SAFETY: every use documents which elements the task owns.
    unsafe impl Send for Shared {}
    // SAFETY: as above.
    unsafe impl Sync for Shared {}
    impl Shared {
        #[inline]
        fn get(self) -> *mut f64 {
            self.0
        }
    }

    /// Compact forward-replay schedule: only top supernodes and subtree supernodes with
    /// `outside > 0` appear here.
    #[derive(Clone, Copy)]
    enum ReplayOp {
        Top(u32),
        Deferred(u32),
    }

    /// Per-thread work arrays, allocated once per analysis.
    struct Worker {
        global_to_local: Vec<u32>,
        row_idx: Vec<u32>,
        col_idx: Vec<u32>,
        tmp: Vec<f64>,
        active_cols: Vec<u32>,
        active_rows: Vec<u32>,
        row_nz: Vec<u8>,
        pack_a: Vec<f64>,
        w_col: Vec<f64>,
        w_col_max: Vec<f64>,
        s_col_drop: Vec<f64>,
        mem: MemBuffer,
    }

    /// The task split and scatter map of one supernodal analysis.
    pub(crate) struct SubtreePlan {
        /// Updating descendants of each supernode, ascending (CSR).
        desc_ptr: Vec<usize>,
        desc: Vec<u32>,
        /// Input values of each supernode: `(offset in block, zone_tag | csr_index)`.
        scatter_ptr: Vec<usize>,
        scatter: Vec<(u32, u32)>,
        /// Disjoint subtree tasks, heaviest first; supernodes ascending within a task.
        tasks: Vec<Vec<u32>>,
        /// Supernodes above the cut, ascending.
        top: Vec<u32>,
        /// Elimination-tree depth (0 = a root) of each `top` supernode.
        top_level: Vec<u32>,
        /// Elimination-tree level sets of `top` (leaf-most level first, heaviest-first within
        /// each level): supernodes in the same level are independent for both factorization and
        /// backward solve.
        top_levels: Vec<Vec<u32>>,
        /// Pattern rows of each task supernode that stay inside its subtree.
        inside: Vec<u32>,
        /// Start of each task supernode's deferred forward-solve updates.
        deferred_ptr: Vec<usize>,
        deferred: Vec<f64>,
        /// Compact forward-replay operations (top supernodes + outside > 0 subtree supernodes).
        replay_ops: Vec<ReplayOp>,
        /// Per-supernode sparsity state from the latest zero-pruned / Tile-IC factorization.
        bot_state: Vec<AtomicU8>,
        /// Whether `bot_state` and `tile_nz` reflect the currently factored `l` buffer.
        bot_state_valid: AtomicBool,
        /// Start offset in `tile_nz` for each supernode (`tile_ptr[s] == tile_ptr[s+1]` for
        /// non-dense supernodes).
        tile_ptr: Vec<usize>,
        /// 32x32 tile nonzero flags for dense supernodes' `bot` blocks.
        tile_nz: Vec<AtomicU8>,
        /// Per-row storage-scaled Tile-IC defect accumulator (`f64::to_bits()`), length `n`.
        defect: Vec<AtomicU64>,
        workers: Mutex<Vec<Worker>>,
        n: usize,
        max_ncols: usize,
        max_pat: usize,
        top_share: f64,
        input_len: usize,
        /// Supernode whose block each input value enters.
        entry_sup: Vec<u32>,
        /// Elimination-tree parent of each supernode (`u32::MAX` at a root), and its estimated
        /// factorization work.
        parent: Vec<u32>,
        own: Vec<f64>,
    }

    fn instr_set() -> Option<InstrSet> {
        if std::arch::is_x86_feature_detected!("avx512f") {
            Some(InstrSet::Avx512)
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            Some(InstrSet::Avx256)
        } else {
            None
        }
    }

    impl SubtreePlan {
        /// Build the plan of `symbolic` for the upper CSR pattern (`row_ptr`, `col_idx`) that
        /// was analysed with the permutation whose inverse is `perm_inv`. `None` when the host
        /// has no AVX2/FMA (faer's serial factorization is used instead).
        #[allow(clippy::needless_range_loop)]
        pub(crate) fn new(
            symbolic: &SymbolicSupernodalCholesky<u32>,
            perm_inv: Option<&[u32]>,
            row_ptr: &[usize],
            col_idx: &[usize],
            threads: usize,
        ) -> Option<Self> {
            instr_set()?;
            let n = symbolic.nrows();
            let n_sup = symbolic.n_supernodes();
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let val_ptr = symbolic.col_ptr_for_val();
            let pattern = |s: usize| symbolic.supernode(s).pattern();
            let ncols = |s: usize| (end[s] - begin[s]) as usize;

            let mut super_of = vec![0u32; n];
            for s in 0..n_sup {
                super_of[begin[s] as usize..end[s] as usize].fill(s as u32);
            }

            // Descendant lists: supernode d updates every supernode its pattern touches.
            let mut counts = vec![0usize; n_sup + 1];
            let touched = |d: usize, f: &mut dyn FnMut(usize)| {
                let mut last = usize::MAX;
                for &row in pattern(d) {
                    let s = super_of[row as usize] as usize;
                    if s != last {
                        f(s);
                        last = s;
                    }
                }
            };
            for d in 0..n_sup {
                touched(d, &mut |s| counts[s + 1] += 1);
            }
            for s in 0..n_sup {
                counts[s + 1] += counts[s];
            }
            let desc_ptr = counts.clone();
            let mut desc = vec![0u32; desc_ptr[n_sup]];
            for d in 0..n_sup {
                touched(d, &mut |s| {
                    desc[counts[s]] = d as u32;
                    counts[s] += 1;
                });
            }

            // Scatter map of the permuted lower triangle into the supernode blocks.
            let place = |i: usize, j: usize| {
                let (pi, pj) = match perm_inv {
                    Some(inv) => (inv[i] as usize, inv[j] as usize),
                    None => (i, j),
                };
                let (col, row) = (pi.min(pj), pi.max(pj));
                let s = super_of[col] as usize;
                (s, col, row)
            };
            let mut scatter_ptr = vec![0usize; n_sup + 1];
            for i in 0..n {
                for &j in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
                    scatter_ptr[place(i, j).0 + 1] += 1;
                }
            }
            for s in 0..n_sup {
                scatter_ptr[s + 1] += scatter_ptr[s];
            }
            if col_idx.len() > ZONE_MASK as usize {
                return None;
            }
            let mut cursor = scatter_ptr.clone();
            let mut scatter = vec![(0u32, 0u32); col_idx.len()];
            let mut entry_sup = vec![0u32; col_idx.len()];
            for i in 0..n {
                for k in row_ptr[i]..row_ptr[i + 1] {
                    let (s, col, row) = place(i, col_idx[k]);
                    entry_sup[k] = s as u32;
                    let (start, stop) = (begin[s] as usize, end[s] as usize);
                    let pat = pattern(s);
                    let s_ncols = ncols(s);
                    let nrows = s_ncols + pat.len();
                    let local_col = col - start;
                    let local_row = if row < stop {
                        row - start
                    } else {
                        s_ncols + pat.binary_search(&(row as u32)).ok()?
                    };
                    let offset = local_col * nrows + local_row;
                    let zone = if local_row >= s_ncols {
                        ZONE_BOT
                    } else if local_row != local_col {
                        ZONE_TOP_OFF
                    } else {
                        0
                    };
                    scatter[cursor[s]] = (u32::try_from(offset).ok()?, zone | (k as u32));
                    cursor[s] += 1;
                }
            }

            // Cut the supernodal elimination tree by factorization work.
            const NONE: usize = usize::MAX;
            let parent: Vec<usize> = (0..n_sup)
                .map(|s| {
                    pattern(s)
                        .first()
                        .map_or(NONE, |&row| super_of[row as usize] as usize)
                })
                .collect();
            // Parents have larger indices (postorder), so one descending pass gives depths.
            let mut depth = vec![0u32; n_sup];
            for s in (0..n_sup).rev() {
                if parent[s] != NONE {
                    depth[s] = depth[parent[s]] + 1;
                }
            }
            let own: Vec<f64> = (0..n_sup)
                .map(|s| {
                    let (k, m) = (ncols(s) as f64, pattern(s).len() as f64);
                    k * k * k / 3.0 + k * k * m + k * m * m + 64.0 * (k + m)
                })
                .collect();
            let mut subtree = own.clone();
            for s in 0..n_sup {
                if parent[s] != NONE {
                    subtree[parent[s]] += subtree[s];
                }
            }
            let total: f64 = own.iter().sum();
            let cut = total / (threads.max(2) * 8) as f64;
            let is_top: Vec<bool> = (0..n_sup).map(|s| subtree[s] > cut).collect();

            let mut task_of = vec![NONE; n_sup];
            let mut root_end = vec![0u32; n_sup];
            let mut roots: Vec<usize> = Vec::new();
            for s in (0..n_sup).rev() {
                if is_top[s] {
                    continue;
                }
                let p = parent[s];
                if p == NONE || is_top[p] {
                    task_of[s] = roots.len();
                    root_end[s] = end[s];
                    roots.push(s);
                } else {
                    task_of[s] = task_of[p];
                    root_end[s] = root_end[p];
                }
            }
            // Batch light subtrees together.
            let light = total / (threads.max(2) * 32) as f64;
            let mut group_of_task = vec![0usize; roots.len()];
            let mut group_weight: Vec<f64> = Vec::new();
            let mut open: Option<usize> = None;
            for (t, &root) in roots.iter().enumerate() {
                let w = subtree[root];
                let g = match open {
                    Some(g) if w < light => g,
                    _ => {
                        group_weight.push(0.0);
                        group_weight.len() - 1
                    }
                };
                group_of_task[t] = g;
                group_weight[g] += w;
                if w < light {
                    open = (group_weight[g] < light).then_some(g);
                }
            }
            let mut tasks = vec![Vec::new(); group_weight.len()];
            let mut top = Vec::new();
            let mut top_level = Vec::new();
            let mut inside = vec![0u32; n_sup];
            let mut deferred_ptr = vec![0usize; n_sup];
            let mut deferred_total = 0usize;
            let mut replay_ops = Vec::new();
            let mut tile_ptr = Vec::with_capacity(n_sup + 1);
            tile_ptr.push(0);
            for s in 0..n_sup {
                let s_ncols = ncols(s);
                let pat = pattern(s);
                let n_tiles = if s_ncols >= TILE && pat.len() >= TILE {
                    pat.len().div_ceil(TILE) * s_ncols.div_ceil(TILE)
                } else {
                    0
                };
                tile_ptr.push(tile_ptr[s] + n_tiles);
                if is_top[s] {
                    top.push(s as u32);
                    top_level.push(depth[s]);
                    replay_ops.push(ReplayOp::Top(s as u32));
                    continue;
                }
                tasks[group_of_task[task_of[s]]].push(s as u32);
                let k = pat.partition_point(|&row| row < root_end[s]);
                inside[s] = k as u32;
                deferred_ptr[s] = deferred_total;
                let dlen = deferred_len(s_ncols, pat.len(), k);
                deferred_total += dlen;
                if k < pat.len() {
                    replay_ops.push(ReplayOp::Deferred(s as u32));
                }
            }
            let total_tiles = *tile_ptr.last().unwrap_or(&0);
            let mut order: Vec<usize> = (0..tasks.len()).collect();
            order.sort_by(|&a, &b| group_weight[b].total_cmp(&group_weight[a]).then(a.cmp(&b)));
            let tasks: Vec<Vec<u32>> = order
                .into_iter()
                .map(|t| std::mem::take(&mut tasks[t]))
                .collect();
            // Partition `top` into elimination-tree level sets so independent top branches factor
            // and backsolve in parallel without spin-lock barriers.
            let mut top_depth = vec![0usize; n_sup];
            let mut max_depth = 0usize;
            for &s in &top {
                let s = s as usize;
                let d = top_depth[s];
                if d > max_depth {
                    max_depth = d;
                }
                let p = parent[s];
                if p != NONE && is_top[p] && top_depth[p] <= d {
                    top_depth[p] = d + 1;
                }
            }
            let mut top_levels = vec![Vec::new(); if top.is_empty() { 0 } else { max_depth + 1 }];
            for &s in &top {
                top_levels[top_depth[s as usize]].push(s);
            }
            for level in &mut top_levels {
                level.sort_by(|&a, &b| own[b as usize].total_cmp(&own[a as usize]).then(a.cmp(&b)));
            }
            let top_share = top.iter().map(|&s| own[s as usize]).sum::<f64>() / total.max(1.0);
            let max_ncols = (0..n_sup).map(ncols).max().unwrap_or(0);
            let max_pat = (0..n_sup).map(|s| pattern(s).len()).max().unwrap_or(0);
            debug_assert!((0..n_sup).all(|s| (val_ptr[s + 1] - val_ptr[s]) as usize
                == ncols(s) * (ncols(s) + pattern(s).len())));
            Some(Self {
                desc_ptr,
                desc,
                scatter_ptr,
                scatter,
                tasks,
                top,
                top_level,
                top_levels,
                inside,
                deferred_ptr,
                deferred: vec![0.0; deferred_total],
                replay_ops,
                bot_state: (0..n_sup).map(|_| AtomicU8::new(BOT_NONZERO)).collect(),
                bot_state_valid: AtomicBool::new(false),
                tile_ptr,
                tile_nz: (0..total_tiles).map(|_| AtomicU8::new(1)).collect(),
                defect: (0..n).map(|_| AtomicU64::new(0)).collect(),
                workers: Mutex::new(Vec::new()),
                n,
                max_ncols,
                max_pat,
                top_share,
                input_len: col_idx.len(),
                entry_sup,
                parent: parent
                    .iter()
                    .map(|&p| if p == NONE { u32::MAX } else { p as u32 })
                    .collect(),
                own,
            })
        }

        /// Estimated heap bytes of the plan.
        pub(crate) fn bytes(&self) -> usize {
            8 * (self.desc_ptr.len()
                + self.scatter_ptr.len()
                + self.scatter.len()
                + self.deferred_ptr.len()
                + self.deferred.len()
                + self.tile_ptr.len()
                + self.own.len()
                + self.defect.len())
                + 4 * (self.desc.len()
                    + self.entry_sup.len()
                    + self.parent.len()
                    + 2 * self.inside.len()
                    + 2 * self.top_level.len()
                    + self.replay_ops.len())
                + self.bot_state.len()
                + self.tile_nz.len()
        }

        /// (subtree tasks, supernodes above the cut, their share of the estimated work).
        pub(crate) fn shape(&self) -> (usize, usize, f64) {
            (self.tasks.len(), self.top.len(), self.top_share)
        }

        fn worker(&self) -> Worker {
            if let Some(w) = self.workers.lock().unwrap().pop() {
                return w;
            }
            Worker {
                global_to_local: vec![0; self.n],
                row_idx: vec![0; self.max_pat + self.max_ncols],
                col_idx: vec![0; self.max_pat + self.max_ncols],
                tmp: vec![0.0; self.max_pat],
                active_cols: Vec::with_capacity(self.max_ncols),
                active_rows: Vec::with_capacity(self.max_pat),
                row_nz: vec![0; self.max_pat],
                pack_a: Vec::new(),
                w_col: vec![0.0; self.max_ncols],
                w_col_max: vec![0.0; self.max_ncols],
                s_col_drop: vec![0.0; self.max_ncols],
                mem: MemBuffer::new(linalg::cholesky::llt::factor::cholesky_in_place_scratch::<
                    f64,
                >(
                    self.max_ncols, Par::Seq, Default::default()
                )),
            }
        }

        fn release(&self, w: Worker) {
            self.workers.lock().unwrap().push(w);
        }

        #[inline]
        fn atomic_try_add_defect(&self, row: usize, add: f64, limit: f64) -> bool {
            if add == 0.0 {
                return true;
            }
            let atom = &self.defect[row];
            let mut cur = atom.load(Ordering::Relaxed);
            loop {
                let val = f64::from_bits(cur);
                let next = val + add;
                if next > limit {
                    return false;
                }
                match atom.compare_exchange_weak(
                    cur,
                    next.to_bits(),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }

        #[inline]
        fn atomic_sub_defect(&self, row: usize, sub: f64) {
            if sub == 0.0 {
                return;
            }
            let atom = &self.defect[row];
            let mut cur = atom.load(Ordering::Relaxed);
            loop {
                let next = (f64::from_bits(cur) - sub).max(0.0);
                match atom.compare_exchange_weak(
                    cur,
                    next.to_bits(),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                }
            }
        }

        /// Populate `32x32` tile nonzero flags for a tiled supernode `s` without dropping entries.
        #[allow(clippy::needless_range_loop)]
        fn record_tile_mask(
            &self,
            s: usize,
            s_ncols: usize,
            s_nrows: usize,
            s_pat_len: usize,
            block: &[f64],
        ) -> u8 {
            let t0 = self.tile_ptr[s];
            let t1 = self.tile_ptr[s + 1];
            if t0 == t1 {
                return BOT_NONZERO;
            }
            let n_rt = s_pat_len.div_ceil(TILE);
            let n_ct = s_ncols.div_ceil(TILE);
            let mut nz_tiles = 0usize;
            for rt in 0..n_rt {
                let r0 = rt * TILE;
                let r1 = (r0 + TILE).min(s_pat_len);
                for ct in 0..n_ct {
                    let c0 = ct * TILE;
                    let c1 = (c0 + TILE).min(s_ncols);
                    let mut nz = false;
                    'tile: for j in c0..c1 {
                        let col = &block[j * s_nrows + s_ncols..j * s_nrows + s_nrows];
                        for &v in &col[r0..r1] {
                            if v != 0.0 {
                                nz = true;
                                break 'tile;
                            }
                        }
                    }
                    self.tile_nz[t0 + rt * n_ct + ct].store(u8::from(nz), Ordering::Relaxed);
                    if nz {
                        nz_tiles += 1;
                    }
                }
            }
            if nz_tiles == 0 {
                BOT_ZERO
            } else if nz_tiles * 2 <= n_rt * n_ct {
                BOT_SPARSE
            } else {
                BOT_NONZERO
            }
        }

        /// Storage-scaled 32x32 supernodal Tile-IC dropping on `bot` of supernode `s`: drops any
        /// 32x32 tile (or individual weak row within a kept tile) whose exact symmetric error
        /// contribution `|L_bot[r,j] * L_top[m,j]| / sqrt(D_i D_c)` keeps per-row storage-scaled
        /// M-matrix defect `<= delta`, protecting zero-storage and narrow breakline cells
        /// automatically.
        #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
        fn drop_bot_tiles(
            &self,
            s: usize,
            s_start: usize,
            s_ncols: usize,
            s_nrows: usize,
            s_pattern: &[u32],
            block: &mut [f64],
            delta: f64,
            inv_sqrt_d: &[f64],
            w: &mut Worker,
        ) -> (usize, u8) {
            let s_pat_len = s_pattern.len();
            // w_col[j] = sum_{m=j..s_ncols} |L_top[m, j]| * inv_sqrt_d[s_start + m]
            // w_col_max[j] = max_{m=j..s_ncols} (|L_top[m, j]| * inv_sqrt_d[s_start + m])
            for j in 0..s_ncols {
                let col = &block[j * s_nrows..j * s_nrows + s_ncols];
                let mut acc = 0.0_f64;
                let mut cmax = 0.0_f64;
                for m in j..s_ncols {
                    let v = col[m];
                    if v != 0.0 {
                        let isd = inv_sqrt_d[s_start + m];
                        if !isd.is_finite() {
                            acc = f64::INFINITY;
                            cmax = f64::INFINITY;
                            break;
                        }
                        let term = v.abs() * isd;
                        acc += term;
                        if term > cmax {
                            cmax = term;
                        }
                    }
                }
                w.w_col[j] = acc;
                w.w_col_max[j] = cmax;
            }
            w.s_col_drop[..s_ncols].fill(0.0);
            let mut max_top_defect = 0.0_f64;
            for m in 0..s_ncols {
                let d = f64::from_bits(self.defect[s_start + m].load(Ordering::Relaxed));
                if d > max_top_defect {
                    max_top_defect = d;
                }
            }
            let mut top_defect_dirty = false;

            let flush_top_defects = |blk: &[f64], s_col_drop: &mut [f64], max_td: &mut f64| {
                for j in 0..s_ncols {
                    let sj = s_col_drop[j];
                    if sj <= 0.0 {
                        continue;
                    }
                    s_col_drop[j] = 0.0;
                    let col = &blk[j * s_nrows..j * s_nrows + s_ncols];
                    for m in j..s_ncols {
                        let ltmj = col[m];
                        if ltmj != 0.0 {
                            let add = inv_sqrt_d[s_start + m] * ltmj.abs() * sj;
                            let atom = &self.defect[s_start + m];
                            let next = f64::from_bits(atom.load(Ordering::Relaxed)) + add;
                            atom.store(next.to_bits(), Ordering::Relaxed);
                        }
                    }
                }
                let mut exact_max = 0.0_f64;
                for m in 0..s_ncols {
                    let d = f64::from_bits(self.defect[s_start + m].load(Ordering::Relaxed));
                    if d > exact_max {
                        exact_max = d;
                    }
                }
                *max_td = exact_max;
            };

            let t0 = self.tile_ptr[s];
            let tiled = self.tile_ptr[s + 1] > t0;
            let n_rt = s_pat_len.div_ceil(TILE);
            let n_ct = s_ncols.div_ceil(TILE);
            let mut dropped = 0usize;
            let mut nz_tiles = 0usize;

            for rt in 0..n_rt {
                let r0 = rt * TILE;
                let r1 = (r0 + TILE).min(s_pat_len);
                let rlen = r1 - r0;
                for ct in 0..n_ct {
                    let c0 = ct * TILE;
                    let c1 = (c0 + TILE).min(s_ncols);
                    let clen = c1 - c0;

                    let mut r_add = [0.0_f64; TILE];
                    let mut s_col = [0.0_f64; TILE];
                    let mut tile_has_nz = false;
                    let mut protected = false;

                    'scan: for lj in 0..clen {
                        let j = c0 + lj;
                        let wc = w.w_col[j];
                        let col = &block[j * s_nrows + s_ncols..j * s_nrows + s_nrows];
                        let mut sj = 0.0_f64;
                        for lr in 0..rlen {
                            let v = col[r0 + lr];
                            if v != 0.0 {
                                tile_has_nz = true;
                                let isd_r = inv_sqrt_d[s_pattern[r0 + lr] as usize];
                                if !isd_r.is_finite() || !wc.is_finite() {
                                    protected = true;
                                    break 'scan;
                                }
                                let av = v.abs();
                                let scaled_r = av * isd_r;
                                r_add[lr] += scaled_r * wc;
                                sj += scaled_r;
                            }
                        }
                        s_col[lj] = sj;
                    }

                    if !tile_has_nz {
                        if tiled {
                            self.tile_nz[t0 + rt * n_ct + ct].store(0, Ordering::Relaxed);
                        }
                        continue;
                    }
                    if protected {
                        if tiled {
                            self.tile_nz[t0 + rt * n_ct + ct].store(1, Ordering::Relaxed);
                        }
                        nz_tiles += 1;
                        continue;
                    }

                    // Pre-check row defects.
                    let mut fits = true;
                    for lr in 0..rlen {
                        let add = r_add[lr];
                        if add > 0.0 {
                            let row = s_pattern[r0 + lr] as usize;
                            if f64::from_bits(self.defect[row].load(Ordering::Relaxed)) + add
                                > delta
                            {
                                fits = false;
                                break;
                            }
                        }
                    }

                    // Fast O(32) upper bound on column-side defects before exact O(s_ncols) scan.
                    let mut col_bound = 0.0_f64;
                    if fits {
                        for lj in 0..clen {
                            col_bound += s_col[lj] * w.w_col_max[c0 + lj];
                        }
                    }
                    let fast_col_ok = fits && max_top_defect + col_bound <= delta;

                    if fits && !fast_col_ok {
                        if top_defect_dirty {
                            flush_top_defects(
                                block,
                                &mut w.s_col_drop[..s_ncols],
                                &mut max_top_defect,
                            );
                            top_defect_dirty = false;
                        }
                        for m in c0..s_ncols {
                            let isd_m = inv_sqrt_d[s_start + m];
                            let mut sum = 0.0_f64;
                            let j_end = c1.min(m + 1);
                            for j in c0..j_end {
                                let sj = s_col[j - c0];
                                if sj > 0.0 {
                                    let ltmj = block[j * s_nrows + m];
                                    if ltmj != 0.0 {
                                        sum += ltmj.abs() * sj;
                                    }
                                }
                            }
                            if sum > 0.0
                                && (!isd_m.is_finite()
                                    || f64::from_bits(
                                        self.defect[s_start + m].load(Ordering::Relaxed),
                                    ) + isd_m * sum
                                        > delta)
                            {
                                fits = false;
                                break;
                            }
                        }
                    }

                    // Atomically reserve row-side defects (safe across parallel subtrees).
                    if fits {
                        let mut reserved = 0usize;
                        for lr in 0..rlen {
                            let row = s_pattern[r0 + lr] as usize;
                            if !self.atomic_try_add_defect(row, r_add[lr], delta) {
                                fits = false;
                                break;
                            }
                            reserved += 1;
                        }
                        if !fits {
                            for lr in 0..reserved {
                                let row = s_pattern[r0 + lr] as usize;
                                self.atomic_sub_defect(row, r_add[lr]);
                            }
                        }
                    }

                    if fits {
                        // Defer column-side defect flush into O(1) accumulator when fast-bounded.
                        if fast_col_ok {
                            for lj in 0..clen {
                                w.s_col_drop[c0 + lj] += s_col[lj];
                            }
                            max_top_defect += col_bound;
                            top_defect_dirty = true;
                        } else {
                            for m in c0..s_ncols {
                                let mut sum = 0.0_f64;
                                let j_end = c1.min(m + 1);
                                for j in c0..j_end {
                                    let sj = s_col[j - c0];
                                    if sj > 0.0 {
                                        let ltmj = block[j * s_nrows + m];
                                        if ltmj != 0.0 {
                                            sum += ltmj.abs() * sj;
                                        }
                                    }
                                }
                                if sum > 0.0 {
                                    let add = inv_sqrt_d[s_start + m] * sum;
                                    let atom = &self.defect[s_start + m];
                                    let next = f64::from_bits(atom.load(Ordering::Relaxed)) + add;
                                    atom.store(next.to_bits(), Ordering::Relaxed);
                                    if next > max_top_defect {
                                        max_top_defect = next;
                                    }
                                }
                            }
                        }
                        // Zero out the dropped 32x32 tile.
                        for j in c0..c1 {
                            let col = &mut block[j * s_nrows + s_ncols..j * s_nrows + s_nrows];
                            col[r0..r1].fill(0.0);
                        }
                        if tiled {
                            self.tile_nz[t0 + rt * n_ct + ct].store(0, Ordering::Relaxed);
                        }
                        dropped += 1;
                    } else {
                        // Row-level fallback inside a kept 32x32 tile: drop weak far-field rows
                        // while preserving strong coupling rows in the same tile.
                        let mut tile_still_nz = false;
                        for lr in 0..rlen {
                            let add = r_add[lr];
                            if add == 0.0 {
                                continue;
                            }
                            let row = s_pattern[r0 + lr] as usize;
                            let isd_r = inv_sqrt_d[row];
                            if !isd_r.is_finite()
                                || f64::from_bits(self.defect[row].load(Ordering::Relaxed)) + add
                                    > delta
                            {
                                tile_still_nz = true;
                                continue;
                            }
                            let mut row_cb = 0.0_f64;
                            let mut row_prot = false;
                            let mut r_scol = [0.0_f64; TILE];
                            for lj in 0..clen {
                                let j = c0 + lj;
                                let v = block[j * s_nrows + s_ncols + r0 + lr];
                                if v != 0.0 {
                                    let wm = w.w_col_max[j];
                                    if !wm.is_finite() {
                                        row_prot = true;
                                        break;
                                    }
                                    let sr = v.abs() * isd_r;
                                    r_scol[lj] = sr;
                                    row_cb += sr * wm;
                                }
                            }
                            if row_prot {
                                tile_still_nz = true;
                                continue;
                            }
                            let mut row_fast = max_top_defect + row_cb <= delta;
                            if !row_fast && top_defect_dirty {
                                flush_top_defects(
                                    block,
                                    &mut w.s_col_drop[..s_ncols],
                                    &mut max_top_defect,
                                );
                                top_defect_dirty = false;
                                row_fast = max_top_defect + row_cb <= delta;
                            }
                            if row_fast && self.atomic_try_add_defect(row, add, delta) {
                                for lj in 0..clen {
                                    let j = c0 + lj;
                                    block[j * s_nrows + s_ncols + r0 + lr] = 0.0;
                                    w.s_col_drop[j] += r_scol[lj];
                                }
                                max_top_defect += row_cb;
                                top_defect_dirty = true;
                                dropped += 1;
                            } else {
                                tile_still_nz = true;
                            }
                        }
                        if tiled {
                            self.tile_nz[t0 + rt * n_ct + ct]
                                .store(u8::from(tile_still_nz), Ordering::Relaxed);
                        }
                        if tile_still_nz {
                            nz_tiles += 1;
                        }
                    }
                }
            }
            if top_defect_dirty {
                flush_top_defects(block, &mut w.s_col_drop[..s_ncols], &mut max_top_defect);
            }
            let state = if nz_tiles == 0 {
                BOT_ZERO
            } else if tiled && nz_tiles * 2 <= n_rt * n_ct {
                BOT_SPARSE
            } else {
                BOT_NONZERO
            };
            (dropped, state)
        }

        /// Subtract descendant `d`'s outer product from the block of supernode `s` (at `c_ptr`,
        /// `s_nrows` rows): rows `d_pattern[off..off + nrows]` times columns
        /// `d_pattern[off..off + mid]`. Rows below `s_end` map to `row - s_start`, the others
        /// through `g2l`. With `prune`, a descendant whose 32x32 tile mask shows no nonzero tile
        /// in the target columns is skipped, and (with `tile_schur`) a tile-sparse panel is
        /// applied one column tile at a time over its nonzero tiles only; otherwise large
        /// panels of a tile-sparse (or `BOT_SPARSE`) descendant pack their nonzero columns and
        /// rows first. Returns whether the update touched off-diagonal entries of the top block,
        /// rows below it, and rows below it through the dense unpacked path.
        ///
        /// # Safety
        /// `d` must be a finished descendant of `s`, and nothing else may access the target
        /// entries during the call.
        #[allow(
            clippy::too_many_arguments,
            clippy::needless_range_loop,
            clippy::too_many_lines
        )]
        unsafe fn desc_update(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            d: usize,
            (off, nrows, mid): (usize, usize, usize),
            (s_start, s_end, s_nrows): (usize, usize, usize),
            c_ptr: *mut f64,
            l: Shared,
            g2l: &[u32],
            w: &mut Worker,
            par: Par,
            (prune, min_scan_work, tile_ic, small_update, tile_schur): UpdControls,
            rec: *mut StageTimes,
        ) -> (bool, bool, bool) {
            let feat = match instr_set().expect("checked when the plan was built") {
                InstrSet::Avx512 => InstrSet::Avx512,
                _ => InstrSet::Avx256,
            };
            let val_ptr = symbolic.col_ptr_for_val();
            let d_pattern = symbolic.supernode(d).pattern();
            let d_ncols = (symbolic.supernode_end()[d] - symbolic.supernode_begin()[d]) as usize;
            let d_pat_len = d_pattern.len();
            let d_nrows = d_pat_len + d_ncols;
            let d_base = val_ptr[d] as usize + d_ncols + off;
            let raw_work = nrows.saturating_mul(mid).saturating_mul(d_ncols);
            let _upd = UpdGuard::new(rec, raw_work > 32 * 32 * 32);
            let rows = &d_pattern[off..off + nrows];
            let map = |row: u32| {
                if (row as usize) < s_end {
                    row - s_start as u32
                } else {
                    g2l[row as usize]
                }
            };
            let inside = rows.partition_point(|&row| (row as usize) < s_end);
            let alpha = -1.0f64;

            // O(tiles) zero-B skip (bitwise exact) and column-tile block-sparse Schur GEMMs
            // (`C -= sum_ct A[:,ct] B[:,ct]^T`) over the 32x32 tile mask recorded when `d` was
            // factored: 2D separator bands often have 50%-98% zero tiles although whole-column
            // and whole-row packing sees every row and column active.
            let d_t0 = self.tile_ptr[d];
            let d_t1 = self.tile_ptr[d + 1];
            let tiled = prune && d_t1 > d_t0;
            let mut tile_known_dense = false;
            if tiled {
                let d_n_ct = d_ncols.div_ceil(TILE);
                let rt_start = off / TILE;
                let rt_mid_end = (off + mid).div_ceil(TILE);
                let rt_end = d_pat_len.div_ceil(TILE);
                let d_tiles = &self.tile_nz[d_t0..d_t1];
                let mut tile_work = 0usize;
                for ct in 0..d_n_ct {
                    let clen = ((ct + 1) * TILE).min(d_ncols) - ct * TILE;
                    let mut b_rows = 0usize;
                    for rt in rt_start..rt_mid_end {
                        if d_tiles[rt * d_n_ct + ct].load(Ordering::Relaxed) != 0 {
                            let p0 = (rt * TILE).max(off);
                            let p1 = ((rt + 1) * TILE).min(off + mid);
                            b_rows += p1 - p0;
                        }
                    }
                    if b_rows == 0 {
                        continue;
                    }
                    let mut a_rows = b_rows;
                    let rt_mid_last = rt_mid_end - 1;
                    if d_tiles[rt_mid_last * d_n_ct + ct].load(Ordering::Relaxed) != 0 {
                        let p_end = ((rt_mid_last + 1) * TILE).min(d_pat_len);
                        if p_end > off + mid {
                            a_rows += p_end - (off + mid);
                        }
                    }
                    for rt in rt_mid_end..rt_end {
                        if d_tiles[rt * d_n_ct + ct].load(Ordering::Relaxed) != 0 {
                            let p0 = rt * TILE;
                            let p1 = ((rt + 1) * TILE).min(d_pat_len);
                            a_rows += p1 - p0;
                        }
                    }
                    tile_work = tile_work
                        .saturating_add(a_rows.saturating_mul(b_rows).saturating_mul(clen));
                }
                if tile_work == 0 {
                    return (false, false, false);
                }
                tile_known_dense = tile_work * 3 > raw_work * 2;
                if tile_schur && raw_work >= 1024 && !tile_known_dense {
                    let mut flags = (false, false);
                    for ct in 0..d_n_ct {
                        let has_b_tile = (rt_start..rt_mid_end)
                            .any(|rt| d_tiles[rt * d_n_ct + ct].load(Ordering::Relaxed) != 0);
                        if !has_b_tile {
                            continue;
                        }
                        let c0 = ct * TILE;
                        let c1 = (c0 + TILE).min(d_ncols);
                        w.active_cols.clear();
                        for j in c0..c1 {
                            // SAFETY: `d` is finished and the slice lies within column `j`.
                            let col = unsafe {
                                std::slice::from_raw_parts(l.get().add(d_base + j * d_nrows), mid)
                            };
                            let mut col_nz = false;
                            for rt in rt_start..rt_mid_end {
                                if d_tiles[rt * d_n_ct + ct].load(Ordering::Relaxed) != 0 {
                                    let r0 = (rt * TILE).saturating_sub(off);
                                    let r1 = ((rt + 1) * TILE - off).min(mid);
                                    if col[r0..r1].iter().any(|&v| v != 0.0) {
                                        col_nz = true;
                                        break;
                                    }
                                }
                            }
                            if col_nz {
                                w.active_cols.push(j as u32);
                            }
                        }
                        let k_ct = w.active_cols.len();
                        if k_ct == 0 {
                            continue;
                        }
                        w.active_rows.clear();
                        let mut mid_ct = 0usize;
                        let mut inside_ct = 0usize;
                        for rt in rt_start..rt_end {
                            if d_tiles[rt * d_n_ct + ct].load(Ordering::Relaxed) == 0 {
                                continue;
                            }
                            let r0 = (rt * TILE).saturating_sub(off);
                            let r1 = ((rt + 1) * TILE - off).min(nrows);
                            let rlen = r1 - r0;
                            w.row_nz[..rlen].fill(0);
                            for &j in &w.active_cols {
                                // SAFETY: within the finished block of `d`.
                                let acol = unsafe {
                                    std::slice::from_raw_parts(
                                        l.get().add(d_base + j as usize * d_nrows + r0),
                                        rlen,
                                    )
                                };
                                for lr in 0..rlen {
                                    if acol[lr] != 0.0 {
                                        w.row_nz[lr] = 1;
                                    }
                                }
                            }
                            for lr in 0..rlen {
                                if w.row_nz[lr] != 0 {
                                    let r = r0 + lr;
                                    if r < mid {
                                        mid_ct += 1;
                                    }
                                    if r < inside {
                                        inside_ct += 1;
                                    }
                                    w.active_rows.push(r as u32);
                                }
                            }
                        }
                        let nrows_ct = w.active_rows.len();
                        if mid_ct == 0 {
                            continue;
                        }
                        let need = nrows_ct * k_ct;
                        if w.pack_a.len() < need {
                            w.pack_a.resize(need, 0.0);
                        }
                        for (pj, &j) in w.active_cols.iter().enumerate() {
                            // SAFETY: within the finished block of `d`.
                            let acol = unsafe {
                                std::slice::from_raw_parts(
                                    l.get().add(d_base + j as usize * d_nrows),
                                    nrows,
                                )
                            };
                            let dst = &mut w.pack_a[pj * nrows_ct..(pj + 1) * nrows_ct];
                            for (pr, &r) in w.active_rows.iter().enumerate() {
                                dst[pr] = acol[r as usize];
                            }
                        }
                        for (pr, &r) in w.active_rows.iter().enumerate() {
                            w.row_idx[pr] = map(rows[r as usize]);
                        }
                        w.col_idx[..mid_ct].copy_from_slice(&w.row_idx[..mid_ct]);
                        let ct_work = nrows_ct.saturating_mul(mid_ct).saturating_mul(k_ct);
                        let gpar = if ct_work > 32 * 32 * 32 {
                            par
                        } else {
                            Par::Seq
                        };
                        // SAFETY: `pack_a` holds column-major `nrows_ct x k_ct` with
                        // `B = pack_a[0..mid_ct, :]^T`.
                        unsafe {
                            let a = w.pack_a.as_ptr();
                            private_gemm_x86::gemm(
                                DType::F64,
                                IType::U32,
                                feat,
                                nrows_ct,
                                mid_ct,
                                k_ct,
                                c_ptr as _,
                                1,
                                s_nrows as isize,
                                w.row_idx.as_ptr() as _,
                                w.col_idx.as_ptr() as _,
                                DstKind::Lower,
                                Accum::Add,
                                a as _,
                                1,
                                nrows_ct as isize,
                                false,
                                core::ptr::null(),
                                0,
                                a as _,
                                nrows_ct as isize,
                                1,
                                false,
                                &raw const alpha as _,
                                gpar.degree(),
                            );
                        }
                        flags.0 |= inside_ct > 1;
                        flags.1 |= nrows_ct > inside_ct;
                    }
                    return (flags.0, flags.1, false);
                }
            }

            // Active-column + active-row packing only when the descendant is known to be sparse
            // (a tile mask that is not mostly full, or `BOT_SPARSE`): a scan of a dense panel on
            // a wet mesh costs more than it saves.
            let worth_col_scan = prune
                && raw_work >= min_scan_work
                && if tiled {
                    !tile_known_dense
                } else {
                    self.bot_state[d].load(Ordering::Relaxed) == BOT_SPARSE
                };
            if worth_col_scan {
                w.active_cols.clear();
                for j in 0..d_ncols {
                    // SAFETY: `d` is finished and `d_base + j * d_nrows + mid <= val_ptr[d+1]`.
                    let bcol = unsafe {
                        std::slice::from_raw_parts(l.get().add(d_base + j * d_nrows), mid)
                    };
                    if bcol.iter().any(|&v| v != 0.0) {
                        w.active_cols.push(j as u32);
                    }
                }
                if w.active_cols.is_empty() {
                    return (false, false, false);
                }
                let k_nz = w.active_cols.len();
                let worth_row_scan = tile_ic || k_nz * 2 <= d_ncols;
                if worth_row_scan {
                    w.row_nz[..nrows].fill(0);
                    for &j in &w.active_cols {
                        // SAFETY: `d` is finished and slice lies within column `j` of `d`.
                        let acol = unsafe {
                            std::slice::from_raw_parts(
                                l.get().add(d_base + j as usize * d_nrows),
                                nrows,
                            )
                        };
                        for r in 0..nrows {
                            if acol[r] != 0.0 {
                                w.row_nz[r] = 1;
                            }
                        }
                    }
                    w.active_rows.clear();
                    let mut mid_nz = 0usize;
                    let mut inside_nz = 0usize;
                    for r in 0..nrows {
                        if w.row_nz[r] != 0 {
                            if r < mid {
                                mid_nz += 1;
                            }
                            if r < inside {
                                inside_nz += 1;
                            }
                            w.active_rows.push(r as u32);
                        }
                    }
                    let nrows_nz = w.active_rows.len();
                    if mid_nz == 0 {
                        return (false, false, false);
                    }
                    let packed_work = nrows_nz.saturating_mul(mid_nz).saturating_mul(k_nz);
                    if packed_work * 2 <= raw_work {
                        let need = nrows_nz * k_nz;
                        if w.pack_a.len() < need {
                            w.pack_a.resize(need, 0.0);
                        }
                        for (pj, &j) in w.active_cols.iter().enumerate() {
                            // SAFETY: within finished block of `d`.
                            let acol = unsafe {
                                std::slice::from_raw_parts(
                                    l.get().add(d_base + j as usize * d_nrows),
                                    nrows,
                                )
                            };
                            let dst = &mut w.pack_a[pj * nrows_nz..(pj + 1) * nrows_nz];
                            for (pr, &r) in w.active_rows.iter().enumerate() {
                                dst[pr] = acol[r as usize];
                            }
                        }
                        for (pr, &r) in w.active_rows.iter().enumerate() {
                            w.row_idx[pr] = map(rows[r as usize]);
                        }
                        w.col_idx[..mid_nz].copy_from_slice(&w.row_idx[..mid_nz]);
                        let gpar = if packed_work > 32 * 32 * 32 {
                            par
                        } else {
                            Par::Seq
                        };
                        // SAFETY: `pack_a` holds column-major `nrows_nz x k_nz` with
                        // `B = pack_a[0..mid_nz, :]^T`.
                        unsafe {
                            let a = w.pack_a.as_ptr();
                            private_gemm_x86::gemm(
                                DType::F64,
                                IType::U32,
                                feat,
                                nrows_nz,
                                mid_nz,
                                k_nz,
                                c_ptr as _,
                                1,
                                s_nrows as isize,
                                w.row_idx.as_ptr() as _,
                                w.col_idx.as_ptr() as _,
                                DstKind::Lower,
                                Accum::Add,
                                a as _,
                                1,
                                nrows_nz as isize,
                                false,
                                core::ptr::null(),
                                0,
                                a as _,
                                nrows_nz as isize,
                                1,
                                false,
                                &raw const alpha as _,
                                gpar.degree(),
                            );
                        }
                        return (inside_nz > 1, nrows_nz > inside_nz, false);
                    }
                }
            }

            // Dense unpacked GEMM path.
            for (i, &row) in rows.iter().enumerate() {
                w.row_idx[i] = map(row);
            }
            w.col_idx[..mid].copy_from_slice(&w.row_idx[..mid]);
            let gpar = if raw_work > 32 * 32 * 32 {
                par
            } else {
                Par::Seq
            };
            if gpar.degree() == 1 && raw_work <= small_update {
                // SAFETY: as the GEMM below: rows `0..nrows` of the first `d_ncols` columns
                // of `d` from `d_base`, and target entries of the lower part of `s`.
                unsafe {
                    let a = l.get().add(d_base);
                    for j in 0..mid {
                        let cj = c_ptr.add(w.col_idx[j] as usize * s_nrows);
                        for i in j..nrows {
                            let mut acc = 0.0;
                            for k in 0..d_ncols {
                                let col = a.add(k * d_nrows);
                                acc += *col.add(i) * *col.add(j);
                            }
                            *cj.add(w.row_idx[i] as usize) -= acc;
                        }
                    }
                }
                return (inside > 1, nrows > inside, nrows > inside);
            }
            // SAFETY: `d` is a finished descendant.
            unsafe {
                let a = l.get().add(d_base);
                private_gemm_x86::gemm(
                    DType::F64,
                    IType::U32,
                    feat,
                    nrows,
                    mid,
                    d_ncols,
                    c_ptr as _,
                    1,
                    s_nrows as isize,
                    w.row_idx.as_ptr() as _,
                    w.col_idx.as_ptr() as _,
                    DstKind::Lower,
                    Accum::Add,
                    a as _,
                    1,
                    d_nrows as isize,
                    false,
                    core::ptr::null(),
                    0,
                    a as _,
                    d_nrows as isize,
                    1,
                    false,
                    &raw const alpha as _,
                    gpar.degree(),
                );
            }
            (inside > 1, nrows > inside, nrows > inside)
        }

        /// Run every descendant update of supernode `s` (columns `s_start..s_end`) either as
        /// one loop in descendant order, or (`chunks > 1`) as `chunks` target-column ranges in
        /// parallel on the current spindle team, each range applying the descendants in the
        /// same order with serial GEMMs. Returns the `desc_update` flags or-ed together.
        ///
        /// # Safety
        /// As [`Self::desc_update`] for every descendant of `s`; `w.global_to_local` must map
        /// the pattern rows of `s`.
        #[allow(clippy::too_many_arguments)]
        unsafe fn desc_updates(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            desc_slice: &[u32],
            (s_start, s_end, s_nrows): (usize, usize, usize),
            c_ptr: *mut f64,
            l: Shared,
            w: &mut Worker,
            par: Par,
            pr: UpdControls,
            chunks: usize,
            rec: *mut StageTimes,
        ) -> (bool, bool, bool) {
            let prune = pr.0;
            let ranges = |d: usize| {
                let d_pattern = symbolic.supernode(d).pattern();
                let start = d_pattern.partition_point(|&row| (row as usize) < s_start);
                let mid = d_pattern[start..].partition_point(|&row| (row as usize) < s_end);
                (start, mid, d_pattern.len() - start)
            };
            let skip =
                |d: usize| prune && !is_bot_active(self.bot_state[d].load(Ordering::Relaxed));
            let g2l = std::mem::take(&mut w.global_to_local);
            let mut flags = (false, false, false);
            if chunks <= 1 {
                for &d in desc_slice {
                    let d = d as usize;
                    if skip(d) {
                        continue;
                    }
                    let (start, mid, nrows) = ranges(d);
                    if nrows == 0 || mid == 0 {
                        continue;
                    }
                    // SAFETY: per the contract.
                    let f = unsafe {
                        self.desc_update(
                            symbolic,
                            d,
                            (start, nrows, mid),
                            (s_start, s_end, s_nrows),
                            c_ptr,
                            l,
                            &g2l,
                            w,
                            par,
                            pr,
                            rec,
                        )
                    };
                    flags.0 |= f.0;
                    flags.1 |= f.1;
                    flags.2 |= f.2;
                }
            } else {
                // Column boundaries balancing the lower-trapezoid area `sum_c (s_nrows - c)`.
                let s_ncols = s_end - s_start;
                let total: f64 = (0..s_ncols).map(|c| (s_nrows - c) as f64).sum();
                let mut bounds = vec![0usize];
                let mut acc = 0.0;
                for c in 0..s_ncols {
                    acc += (s_nrows - c) as f64;
                    if acc >= total * bounds.len() as f64 / chunks as f64
                        && bounds.len() < chunks
                        && c + 1 < s_ncols
                    {
                        bounds.push(c + 1);
                    }
                }
                bounds.push(s_ncols);
                let n_jobs = bounds.len() - 1;
                let top_off = AtomicBool::new(false);
                let bot_nz = AtomicBool::new(false);
                let bot_dense = AtomicBool::new(false);
                let c_shared = Shared(c_ptr);
                let g2l_ref: &[u32] = &g2l;
                spindle::for_each_raw(n_jobs, |job| {
                    let (c0, c1) = (bounds[job], bounds[job + 1]);
                    let mut cw = self.worker();
                    let mut f = (false, false, false);
                    for &d in desc_slice {
                        let d = d as usize;
                        if skip(d) {
                            continue;
                        }
                        let (start, mid, nrows) = ranges(d);
                        if nrows == 0 || mid == 0 {
                            continue;
                        }
                        let cols = &symbolic.supernode(d).pattern()[start..start + mid];
                        let m0 = cols.partition_point(|&row| (row as usize) < s_start + c0);
                        let m1 = cols.partition_point(|&row| (row as usize) < s_start + c1);
                        if m1 == m0 {
                            continue;
                        }
                        // SAFETY: this job writes only target columns `c0..c1`.
                        let r = unsafe {
                            self.desc_update(
                                symbolic,
                                d,
                                (start + m0, nrows - m0, m1 - m0),
                                (s_start, s_end, s_nrows),
                                c_shared.get(),
                                l,
                                g2l_ref,
                                &mut cw,
                                Par::Seq,
                                pr,
                                std::ptr::null_mut(),
                            )
                        };
                        f.0 |= r.0;
                        f.1 |= r.1;
                        f.2 |= r.2;
                    }
                    self.release(cw);
                    if f.0 {
                        top_off.store(true, Ordering::Relaxed);
                    }
                    if f.1 {
                        bot_nz.store(true, Ordering::Relaxed);
                    }
                    if f.2 {
                        bot_dense.store(true, Ordering::Relaxed);
                    }
                });
                flags = (
                    top_off.into_inner(),
                    bot_nz.into_inner(),
                    bot_dense.into_inner(),
                );
            }
            w.global_to_local = g2l;
            flags
        }

        /// Factor one supernode. When `cfg.zero_prune` or `cfg.tile_ic_delta > 0.0` is active,
        /// skips diagonal-only supernodes, exact-zero descendant panels, packs sparse GEMMs and
        /// TRSMs, and optionally drops storage-scaled 32x32 tiles in `bot`.
        ///
        /// # Safety
        /// `l` must point to the `len_val` values of `symbolic`; the descendants of `s` must be
        /// complete and nothing else may access the block of `s`.
        #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
        unsafe fn factor_supernode(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            s: usize,
            values: &[f64],
            l: Shared,
            w: &mut Worker,
            par: Par,
            cfg: FactorConfig<'_>,
            prev_valid: bool,
            rec: *mut StageTimes,
        ) -> Result<usize, usize> {
            let mut lap = Lap::new(rec);
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let val_ptr = symbolic.col_ptr_for_val();
            let (s_start, s_end) = (begin[s] as usize, end[s] as usize);
            let s_pattern = symbolic.supernode(s).pattern();
            let s_ncols = s_end - s_start;
            let s_pat_len = s_pattern.len();
            let s_nrows = s_pat_len + s_ncols;
            let len = (val_ptr[s + 1] - val_ptr[s]) as usize;
            // SAFETY: the block of `s` belongs to this call.
            let block =
                unsafe { std::slice::from_raw_parts_mut(l.get().add(val_ptr[s] as usize), len) };
            let scatter_slice = &self.scatter[self.scatter_ptr[s]..self.scatter_ptr[s + 1]];
            let desc_slice = &self.desc[self.desc_ptr[s]..self.desc_ptr[s + 1]];
            let prune = cfg.zero_prune || cfg.tile_ic_delta > 0.0;
            let chunks = if cfg.top_chunked && par.degree() > 1 && s_ncols >= 64 {
                par.degree()
            } else {
                1
            };

            if !prune {
                block.fill(0.0);
                for &(offset, tagged_k) in scatter_slice {
                    block[offset as usize] += values[(tagged_k & ZONE_MASK) as usize];
                }
                lap.mark(Stage::Asm);
                for (i, &row) in s_pattern.iter().enumerate() {
                    w.global_to_local[row as usize] = (i + s_ncols) as u32;
                }
                let c_ptr = block.as_mut_ptr();
                // SAFETY: descendants are finished; this call owns the block of `s`.
                unsafe {
                    self.desc_updates(
                        symbolic,
                        desc_slice,
                        (s_start, s_end, s_nrows),
                        c_ptr,
                        l,
                        w,
                        par,
                        (false, usize::MAX, false, cfg.small_update, false),
                        chunks,
                        rec,
                    );
                }
                lap.mark(Stage::Upd);
                let ls = MatMut::from_column_major_slice_mut(block, s_nrows, s_ncols);
                let (mut top, mut bot) = ls.split_at_row_mut(s_ncols);
                if let Err(linalg::cholesky::llt::factor::LltError::NonPositivePivot { index }) =
                    linalg::cholesky::llt::factor::cholesky_in_place(
                        top.rb_mut(),
                        Default::default(),
                        par,
                        MemStack::new(&mut w.mem),
                        Default::default(),
                    )
                {
                    return Err(index + s_start);
                }
                lap.mark(Stage::Potrf);
                linalg::triangular_solve::solve_lower_triangular_in_place(
                    top.rb(),
                    bot.rb_mut().transpose_mut(),
                    par,
                );
                lap.mark(Stage::Trsm);
                return Ok(0);
            }

            // Rung 2B / Rung 3 zero-pruned fast path.
            let has_active_desc = desc_slice
                .iter()
                .any(|&d| is_bot_active(self.bot_state[d as usize].load(Ordering::Relaxed)));
            let mut has_top_off = false;
            let mut has_bot_nz = false;
            if !has_active_desc {
                for &(_, tagged_k) in scatter_slice {
                    let zone = tagged_k & !ZONE_MASK;
                    if zone != 0 && values[(tagged_k & ZONE_MASK) as usize] != 0.0 {
                        if zone == ZONE_TOP_OFF {
                            has_top_off = true;
                        } else {
                            has_bot_nz = true;
                        }
                    }
                }
                // Fast diagonal-only supernode path (skips zeroing off-diagonals when already DIAG_ONLY).
                if !has_top_off && !has_bot_nz {
                    let prev_state = self.bot_state[s].load(Ordering::Relaxed);
                    if !(prev_valid && prev_state == DIAG_ONLY) {
                        block.fill(0.0);
                    } else {
                        for j in 0..s_ncols {
                            block[j * s_nrows + j] = 0.0;
                        }
                    }
                    for &(offset, tagged_k) in scatter_slice {
                        if (tagged_k & !ZONE_MASK) == 0 {
                            block[offset as usize] += values[(tagged_k & ZONE_MASK) as usize];
                        }
                    }
                    for j in 0..s_ncols {
                        let diag = block[j * s_nrows + j];
                        if diag <= 0.0 || !diag.is_finite() {
                            return Err(s_start + j);
                        }
                        block[j * s_nrows + j] = diag.sqrt();
                    }
                    self.bot_state[s].store(DIAG_ONLY, Ordering::Relaxed);
                    lap.mark(Stage::Asm);
                    return Ok(0);
                }
            }

            block.fill(0.0);
            for &(offset, tagged_k) in scatter_slice {
                let v = values[(tagged_k & ZONE_MASK) as usize];
                if v != 0.0 {
                    block[offset as usize] += v;
                    let zone = tagged_k & !ZONE_MASK;
                    if zone == ZONE_TOP_OFF {
                        has_top_off = true;
                    } else if zone == ZONE_BOT {
                        has_bot_nz = true;
                    }
                }
            }
            lap.mark(Stage::Asm);

            let mut bot_touched_dense = false;
            if has_active_desc {
                for (i, &row) in s_pattern.iter().enumerate() {
                    w.global_to_local[row as usize] = (i + s_ncols) as u32;
                }
                let c_ptr = block.as_mut_ptr();
                let min_scan_work = if cfg.tile_ic_delta > 0.0 { 512 } else { 4096 };
                // SAFETY: descendants are finished; this call owns the block of `s`.
                let (a, b, dense_bot) = unsafe {
                    self.desc_updates(
                        symbolic,
                        desc_slice,
                        (s_start, s_end, s_nrows),
                        c_ptr,
                        l,
                        w,
                        par,
                        (
                            true,
                            min_scan_work,
                            cfg.tile_ic_delta > 0.0,
                            cfg.small_update,
                            cfg.tile_ic_delta > 0.0 || cfg.block_sparse,
                        ),
                        chunks,
                        rec,
                    )
                };
                has_top_off |= a;
                has_bot_nz |= b;
                bot_touched_dense |= dense_bot;
            }
            lap.mark(Stage::Upd);

            if !has_top_off && !has_bot_nz {
                for j in 0..s_ncols {
                    let diag = block[j * s_nrows + j];
                    if diag <= 0.0 || !diag.is_finite() {
                        return Err(s_start + j);
                    }
                    block[j * s_nrows + j] = diag.sqrt();
                }
                self.bot_state[s].store(DIAG_ONLY, Ordering::Relaxed);
                return Ok(0);
            }

            {
                let ls = MatMut::from_column_major_slice_mut(block, s_nrows, s_ncols);
                let (mut top, mut bot) = ls.split_at_row_mut(s_ncols);
                if let Err(linalg::cholesky::llt::factor::LltError::NonPositivePivot { index }) =
                    linalg::cholesky::llt::factor::cholesky_in_place(
                        top.rb_mut(),
                        Default::default(),
                        par,
                        MemStack::new(&mut w.mem),
                        Default::default(),
                    )
                {
                    return Err(index + s_start);
                }
                lap.mark(Stage::Potrf);
                if !has_bot_nz {
                    self.bot_state[s].store(BOT_ZERO, Ordering::Relaxed);
                    return Ok(0);
                }
                // Active-row packing for TRSM on large sparse supernode panels (skip scan when a
                // dense descendant already populated `bot` in exact-Cholesky mode).
                let mut trsm_done = false;
                if s_ncols >= 32
                    && s_pat_len >= 64
                    && (!bot_touched_dense || cfg.tile_ic_delta > 0.0)
                {
                    w.row_nz[..s_pat_len].fill(0);
                    for j in 0..s_ncols {
                        let col = bot.rb().col(j).try_as_col_major().unwrap().as_slice();
                        for r in 0..s_pat_len {
                            if col[r] != 0.0 {
                                w.row_nz[r] = 1;
                            }
                        }
                    }
                    w.active_rows.clear();
                    for r in 0..s_pat_len {
                        if w.row_nz[r] != 0 {
                            w.active_rows.push(r as u32);
                        }
                    }
                    let act = w.active_rows.len();
                    if act == 0 {
                        self.bot_state[s].store(BOT_ZERO, Ordering::Relaxed);
                        return Ok(0);
                    }
                    if act * 2 <= s_pat_len {
                        let need = act * s_ncols;
                        if w.pack_a.len() < need {
                            w.pack_a.resize(need, 0.0);
                        }
                        for j in 0..s_ncols {
                            let col = bot.rb().col(j).try_as_col_major().unwrap().as_slice();
                            let dst = &mut w.pack_a[j * act..(j + 1) * act];
                            for (pr, &r) in w.active_rows.iter().enumerate() {
                                dst[pr] = col[r as usize];
                            }
                        }
                        let mut packed = MatMut::from_column_major_slice_mut(
                            &mut w.pack_a[..need],
                            act,
                            s_ncols,
                        );
                        linalg::triangular_solve::solve_lower_triangular_in_place(
                            top.rb(),
                            packed.rb_mut().transpose_mut(),
                            par,
                        );
                        for j in 0..s_ncols {
                            let col = bot
                                .rb_mut()
                                .col_mut(j)
                                .try_as_col_major_mut()
                                .unwrap()
                                .as_slice_mut();
                            let src = &w.pack_a[j * act..(j + 1) * act];
                            for (pr, &r) in w.active_rows.iter().enumerate() {
                                col[r as usize] = src[pr];
                            }
                        }
                        trsm_done = true;
                    }
                }
                if !trsm_done {
                    linalg::triangular_solve::solve_lower_triangular_in_place(
                        top.rb(),
                        bot.rb_mut().transpose_mut(),
                        par,
                    );
                }
            }
            lap.mark(Stage::Trsm);

            // Only apply Tile-IC dropping on tiled supernodes (`s_ncols >= 32 && s_pat_len >= 32`)
            // where far-field separator fill-in dominates; avoids atomic defect overhead on tiny
            // leaf supernodes whose entries are local strong couplings.
            if cfg.tile_ic_delta > 0.0 && s_ncols >= TILE && s_pat_len >= TILE {
                let (dropped, state) = self.drop_bot_tiles(
                    s,
                    s_start,
                    s_ncols,
                    s_nrows,
                    s_pattern,
                    block,
                    cfg.tile_ic_delta,
                    cfg.inv_sqrt_d,
                    w,
                );
                self.bot_state[s].store(state, Ordering::Relaxed);
                lap.mark(Stage::Post);
                return Ok(dropped);
            }

            let state = self.record_tile_mask(s, s_ncols, s_nrows, s_pat_len, block);
            self.bot_state[s].store(state, Ordering::Relaxed);
            lap.mark(Stage::Post);
            Ok(0)
        }

        /// Mark in `changed` the supernodes whose factor block can differ between the input
        /// values `anchor` and `values`: those that hold an entry that differs bitwise, and
        /// their ancestors. Returns their share of the estimated factorization work.
        ///
        /// The block of a supernode is a function of its own input entries and of the blocks of
        /// its descendants, so every other supernode has the same block for both inputs.
        pub(crate) fn changed_paths(
            &self,
            anchor: &[f64],
            values: &[f64],
            changed: &mut Vec<u8>,
            threads: usize,
        ) -> f64 {
            assert!(anchor.len() == self.input_len && values.len() == self.input_len);
            const CHUNK: usize = 1 << 16;
            let n_sup = self.parent.len();
            changed.clear();
            changed.resize(n_sup, 0);
            let scan = |c: usize| {
                let r = c * CHUNK..((c + 1) * CHUNK).min(self.input_len);
                let mut hits: Vec<u32> = Vec::new();
                for ((a, v), &s) in anchor[r.clone()]
                    .iter()
                    .zip(&values[r.clone()])
                    .zip(&self.entry_sup[r])
                {
                    if a.to_bits() != v.to_bits() && hits.last() != Some(&s) {
                        hits.push(s);
                    }
                }
                hits
            };
            let chunks = self.input_len.div_ceil(CHUNK);
            let parts: Vec<Vec<u32>> = if threads > 1 {
                (0..chunks).into_par_iter().map(scan).collect()
            } else {
                (0..chunks).map(scan).collect()
            };
            for s in parts.into_iter().flatten() {
                changed[s as usize] = 1;
            }
            // Parents have larger indices, so one ascending pass marks every ancestor.
            let (mut work, mut total) = (0.0, 0.0);
            for s in 0..n_sup {
                total += self.own[s];
                if changed[s] != 0 {
                    work += self.own[s];
                    if self.parent[s] != u32::MAX {
                        changed[self.parent[s] as usize] = 1;
                    }
                }
            }
            work / total.max(1.0)
        }

        /// Factor the matrix with CSR values `values` into `l`. Returns `Ok(dropped_tiles)`
        /// (`0` for exact factorization), or `Err(column)` on a non-positive pivot.
        ///
        /// With `changed` (from [`Self::changed_paths`]), `l` must hold this plan's last
        /// factorization, of the anchor values with the same `cfg`: the unmarked supernodes keep
        /// their blocks, which are bitwise those of a full factorization.
        pub(crate) fn factor(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            values: &[f64],
            l: &mut [f64],
            cfg: FactorConfig<'_>,
            changed: Option<&[u8]>,
        ) -> Result<usize, usize> {
            assert_eq!(l.len(), symbolic.len_val());
            assert_eq!(values.len(), self.input_len);
            let prune = cfg.zero_prune || cfg.tile_ic_delta > 0.0;
            let prev_valid = self.bot_state_valid.swap(false, Ordering::Relaxed);
            // The kept blocks' sparsity states must be those of their factorization.
            let changed = changed
                .filter(|c| c.len() == self.parent.len() && cfg.tile_ic_delta == 0.0)
                .filter(|_| prev_valid || !prune);
            let keep = |s: u32| changed.is_some_and(|c| c[s as usize] == 0);
            if cfg.tile_ic_delta > 0.0 {
                assert_eq!(cfg.inv_sqrt_d.len(), self.n);
                for d in &self.defect {
                    d.store(0, Ordering::Relaxed);
                }
            }
            let l = Shared(l.as_mut_ptr());
            let dropped_total = AtomicUsize::new(0);
            let prof_on = PROFILE_ON.load(Ordering::Relaxed);
            let task_prof: Mutex<(f64, f64, StageTimes)> =
                Mutex::new((0.0, 0.0, StageTimes::default()));
            let leaf_t0 = Instant::now();
            let leaf_timer = spd_reuse::timer("faer.numeric.subtrees");
            let run_task = |task: &Vec<u32>| {
                if task.iter().all(|&s| keep(s)) {
                    return usize::MAX;
                }
                let t0 = prof_on.then(Instant::now);
                let mut st = StageTimes::default();
                let rec: *mut StageTimes = if prof_on {
                    &raw mut st
                } else {
                    std::ptr::null_mut()
                };
                let mut w = self.worker();
                let mut failed = usize::MAX;
                let mut local_dropped = 0usize;
                for &s in task {
                    if keep(s) {
                        continue;
                    }
                    // SAFETY: the task owns its subtree and runs its children first.
                    let r = unsafe {
                        self.factor_supernode(
                            symbolic,
                            s as usize,
                            values,
                            l,
                            &mut w,
                            Par::Seq,
                            cfg,
                            prev_valid,
                            rec,
                        )
                    };
                    match r {
                        Ok(d) => local_dropped += d,
                        Err(column) => {
                            failed = column;
                            break;
                        }
                    }
                }
                if local_dropped > 0 {
                    dropped_total.fetch_add(local_dropped, Ordering::Relaxed);
                }
                self.release(w);
                if let Some(t0) = t0 {
                    let e = t0.elapsed().as_secs_f64();
                    let mut g = task_prof.lock().unwrap();
                    g.0 += e;
                    g.1 = g.1.max(e);
                    g.2.add(&st);
                }
                failed
            };
            let leaf_failure = if cfg.serial {
                self.tasks.iter().map(run_task).min()
            } else {
                self.tasks.par_iter().with_max_len(1).map(run_task).min()
            }
            .unwrap_or(usize::MAX);
            drop(leaf_timer);
            let leaf_wall = leaf_t0.elapsed().as_secs_f64();
            let top_t0 = Instant::now();
            let _timer = spd_reuse::timer("faer.numeric.top");
            let begin = symbolic.supernode_begin();
            let mut top_recs =
                vec![StageTimes::default(); if prof_on { self.top.len() } else { 0 }];
            // The profile record of top supernode `s` (null without the profile). `top` is
            // ascending, so its position is a binary search; each supernode is factored once, so
            // no two calls share a record. The address crosses into the parallel levels as an
            // integer.
            let recs_addr = top_recs.as_mut_ptr() as usize;
            let top = &self.top;
            let rec_of = move |s: u32| -> *mut StageTimes {
                if prof_on {
                    let i = top.binary_search(&s).expect("a top supernode");
                    // SAFETY: `i < top.len() == top_recs.len()`.
                    unsafe { (recs_addr as *mut StageTimes).add(i) }
                } else {
                    std::ptr::null_mut()
                }
            };
            // Elimination-tree level sets, leaf-most first: a level with at least `top_threads`
            // supernodes factors them in parallel, one thread each; a narrower level factors its
            // supernodes in turn with threaded dense kernels. A supernode that starts past a
            // failed column is skipped (it is never reached serially).
            let mut top_failure = leaf_failure;
            let mut top_dropped = 0usize;
            let mut level = Vec::new();
            for full_level in &self.top_levels {
                level.clear();
                level.extend(full_level.iter().copied().filter(|&s| !keep(s)));
                if level.is_empty() {
                    continue;
                }
                let level = &level;
                if cfg.top_threads > 1 && level.len() >= cfg.top_threads {
                    let level_dropped = AtomicUsize::new(0);
                    let level_fail = level
                        .par_iter()
                        .with_max_len(1)
                        .map(|&s| {
                            let s = s as usize;
                            if begin[s] as usize > top_failure {
                                return usize::MAX;
                            }
                            let mut w = self.worker();
                            // SAFETY: every descendant is in `tasks` or an earlier level.
                            let r = unsafe {
                                self.factor_supernode(
                                    symbolic,
                                    s,
                                    values,
                                    l,
                                    &mut w,
                                    Par::Seq,
                                    cfg,
                                    prev_valid,
                                    rec_of(s as u32),
                                )
                            };
                            self.release(w);
                            match r {
                                Ok(d) => {
                                    if d > 0 {
                                        level_dropped.fetch_add(d, Ordering::Relaxed);
                                    }
                                    usize::MAX
                                }
                                Err(column) => column,
                            }
                        })
                        .min()
                        .unwrap_or(usize::MAX);
                    top_dropped += level_dropped.into_inner();
                    top_failure = top_failure.min(level_fail);
                } else {
                    let mut w = self.worker();
                    let par = if cfg.top_threads > 1 {
                        Par::rayon(cfg.top_threads)
                    } else {
                        Par::Seq
                    };
                    let mut run = || -> Result<usize, usize> {
                        let mut local_dropped = 0usize;
                        for &s in level {
                            if begin[s as usize] as usize > top_failure {
                                continue;
                            }
                            // SAFETY: every descendant is a finished task or an earlier level.
                            local_dropped += unsafe {
                                self.factor_supernode(
                                    symbolic,
                                    s as usize,
                                    values,
                                    l,
                                    &mut w,
                                    par,
                                    cfg,
                                    prev_valid,
                                    rec_of(s),
                                )
                            }?;
                        }
                        Ok(local_dropped)
                    };
                    let res = if cfg.top_threads > 1 {
                        spindle::with_lock(cfg.top_threads, run)
                    } else {
                        run()
                    };
                    self.release(w);
                    match res {
                        Ok(d) => top_dropped += d,
                        Err(column) => top_failure = top_failure.min(column),
                    }
                }
            }
            if prof_on {
                let top_wall = top_t0.elapsed().as_secs_f64();
                let (task_sum, task_max, sub_st) = *task_prof.lock().unwrap();
                let mut guard = PROFILE.lock().unwrap();
                let p = guard.get_or_insert_with(Profile::default);
                p.calls += 1;
                p.threads = rayon::current_num_threads();
                p.subtree_wall += leaf_wall;
                p.task_sum += task_sum;
                p.task_max += task_max;
                p.n_tasks = self.tasks.len();
                p.subtree_stages.add(&sub_st);
                p.top_wall += top_wall;
                if p.top.is_empty() {
                    p.top = self
                        .top
                        .iter()
                        .zip(&self.top_level)
                        .map(|(&s, &level)| TopRec {
                            s,
                            level,
                            ncols: symbolic.supernode_end()[s as usize]
                                - symbolic.supernode_begin()[s as usize],
                            pat: symbolic.supernode(s as usize).pattern().len() as u32,
                            times: StageTimes::default(),
                        })
                        .collect();
                }
                for (r, t) in p.top.iter_mut().zip(&top_recs) {
                    r.times.add(t);
                }
            }
            if top_failure != usize::MAX {
                Err(top_failure)
            } else {
                if prune {
                    self.bot_state_valid.store(true, Ordering::Relaxed);
                }
                Ok(dropped_total.into_inner() + top_dropped)
            }
        }

        /// Solve `L Lᵀ x = x` in place (in the factorization's ordering).
        pub(crate) fn solve(
            &mut self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            l: &[f64],
            x: &mut [f64],
            tmp: &mut Vec<f64>,
            par_top_threads: usize,
        ) {
            self.solve_forward(symbolic, l, x, tmp, par_top_threads);
            self.solve_backward(symbolic, l, x, tmp, par_top_threads);
        }

        /// The forward half of [`Self::solve`]: `L y = x` in place.
        #[allow(clippy::needless_range_loop)]
        pub(crate) fn solve_forward(
            &mut self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            l: &[f64],
            x: &mut [f64],
            tmp: &mut Vec<f64>,
            par_top_threads: usize,
        ) {
            assert_eq!(l.len(), symbolic.len_val());
            assert_eq!(x.len(), self.n);
            if tmp.len() < self.max_pat {
                tmp.resize(self.max_pat, 0.0);
            }
            let val_ptr = symbolic.col_ptr_for_val();
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let block = |s: usize| {
                let pat = symbolic.supernode(s).pattern();
                let ncols = (end[s] - begin[s]) as usize;
                let ls = MatRef::from_column_major_slice(
                    &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                    ncols + pat.len(),
                    ncols,
                );
                (ls, begin[s] as usize, pat)
            };
            let x = Shared(x.as_mut_ptr());
            let deferred = Shared(self.deferred.as_mut_ptr());
            let this = &*self;
            let use_sparse = this.bot_state_valid.load(Ordering::Relaxed);

            // Forward: subtrees in parallel, their ancestor updates deferred.
            let t_fwd_sub = spd_reuse::timer("faer.solve.fwd_sub");
            this.tasks.par_iter().with_max_len(1).for_each(|task| {
                let mut w = this.worker();
                for &s in task {
                    let s = s as usize;
                    let (ls, start, pat) = block(s);
                    if use_sparse {
                        let st = this.bot_state[s].load(Ordering::Relaxed);
                        if st == DIAG_ONLY {
                            // SAFETY: task owns its columns.
                            unsafe { solve_diag_only(ls, start, x.get()) };
                            continue;
                        } else if st == BOT_ZERO {
                            // SAFETY: task owns its columns; bot is identically zero.
                            unsafe { forward_top_only(ls, start, x.get()) };
                            continue;
                        } else if st == BOT_SPARSE {
                            let t0 = this.tile_ptr[s];
                            let t1 = this.tile_ptr[s + 1];
                            if t1 > t0 {
                                // SAFETY: task owns its subtree's columns and deferred range.
                                unsafe {
                                    forward_supernode_tiled(
                                        &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                                        ls,
                                        start,
                                        pat,
                                        this.inside[s] as usize,
                                        &this.tile_nz[t0..t1],
                                        x.get(),
                                        deferred.get().add(this.deferred_ptr[s]),
                                        &mut w.tmp,
                                        1,
                                    );
                                }
                                continue;
                            }
                        }
                    }
                    // SAFETY: the task owns its subtree's columns and its own deferred range.
                    unsafe {
                        forward_supernode(
                            ls,
                            start,
                            pat,
                            this.inside[s] as usize,
                            x.get(),
                            deferred.get().add(this.deferred_ptr[s]),
                            &mut w.tmp,
                        );
                    }
                }
                this.release(w);
            });
            drop(t_fwd_sub);
            // Compact replay order: only top supernodes and outside > 0 subtree supernodes.
            let t_fwd_top = spd_reuse::timer("faer.solve.fwd_top");
            for &op in &this.replay_ops {
                match op {
                    ReplayOp::Top(s) => {
                        let s = s as usize;
                        let (ls, start, pat) = block(s);
                        if use_sparse {
                            let st = this.bot_state[s].load(Ordering::Relaxed);
                            if st == DIAG_ONLY {
                                // SAFETY: exclusive, serial.
                                unsafe { solve_diag_only(ls, start, x.get()) };
                                continue;
                            } else if st == BOT_ZERO {
                                // SAFETY: exclusive, serial.
                                unsafe { forward_top_only(ls, start, x.get()) };
                                continue;
                            }
                            let t0 = this.tile_ptr[s];
                            let t1 = this.tile_ptr[s + 1];
                            let is_dense = dense(ls.ncols(), pat.len());
                            if t1 > t0 && (st == BOT_SPARSE || is_dense) {
                                // SAFETY: exclusive, serial.
                                unsafe {
                                    forward_supernode_tiled(
                                        &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                                        ls,
                                        start,
                                        pat,
                                        pat.len(),
                                        &this.tile_nz[t0..t1],
                                        x.get(),
                                        std::ptr::null_mut(),
                                        tmp,
                                        if is_dense { par_top_threads } else { 1 },
                                    );
                                }
                                continue;
                            }
                        }
                        // SAFETY: exclusive, serial.
                        unsafe {
                            forward_supernode(
                                ls,
                                start,
                                pat,
                                pat.len(),
                                x.get(),
                                std::ptr::null_mut(),
                                tmp,
                            );
                        }
                    }
                    ReplayOp::Deferred(s) => {
                        let s = s as usize;
                        if use_sparse && !is_bot_active(this.bot_state[s].load(Ordering::Relaxed)) {
                            continue;
                        }
                        let pat = symbolic.supernode(s).pattern();
                        let ncols = (end[s] - begin[s]) as usize;
                        // SAFETY: exclusive, serial; the range was written above.
                        unsafe {
                            forward_replay(
                                ncols,
                                pat,
                                this.inside[s] as usize,
                                x.get(),
                                deferred.get().add(this.deferred_ptr[s]),
                            );
                        }
                    }
                }
            }
            drop(t_fwd_top);
        }

        /// The backward half of [`Self::solve`]: `Lᵀ x = y` in place.
        #[allow(clippy::needless_range_loop)]
        pub(crate) fn solve_backward(
            &mut self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            l: &[f64],
            x: &mut [f64],
            tmp: &mut Vec<f64>,
            par_top_threads: usize,
        ) {
            assert_eq!(l.len(), symbolic.len_val());
            assert_eq!(x.len(), self.n);
            if tmp.len() < self.max_pat {
                tmp.resize(self.max_pat, 0.0);
            }
            let val_ptr = symbolic.col_ptr_for_val();
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let block = |s: usize| {
                let pat = symbolic.supernode(s).pattern();
                let ncols = (end[s] - begin[s]) as usize;
                let ls = MatRef::from_column_major_slice(
                    &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                    ncols + pat.len(),
                    ncols,
                );
                (ls, begin[s] as usize, pat)
            };
            let x = Shared(x.as_mut_ptr());
            let this = &*self;
            let use_sparse = this.bot_state_valid.load(Ordering::Relaxed);
            // Backward: top elimination-tree level sets in reverse (independent branches at each
            // level solve in parallel), then subtrees in parallel.
            let t_bwd_top = spd_reuse::timer("faer.solve.bwd_top");
            for level in this.top_levels.iter().rev() {
                if par_top_threads > 1 && level.len() >= 2 {
                    level.par_iter().with_max_len(1).for_each(|&s| {
                        let s = s as usize;
                        let mut w = this.worker();
                        let (ls, start, pat) = block(s);
                        if use_sparse {
                            let st = this.bot_state[s].load(Ordering::Relaxed);
                            if st == DIAG_ONLY {
                                // SAFETY: supernodes within a level own disjoint columns.
                                unsafe { solve_diag_only(ls, start, x.get()) };
                                this.release(w);
                                return;
                            } else if st == BOT_ZERO {
                                // SAFETY: supernodes within a level own disjoint columns.
                                unsafe { backward_top_only(ls, start, x.get()) };
                                this.release(w);
                                return;
                            }
                            let t0 = this.tile_ptr[s];
                            let t1 = this.tile_ptr[s + 1];
                            let is_dense = dense(ls.ncols(), pat.len());
                            if t1 > t0 && (st == BOT_SPARSE || is_dense) {
                                // SAFETY: reads solved higher-level ancestors; writes own columns.
                                unsafe {
                                    backward_supernode_tiled(
                                        &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                                        ls,
                                        start,
                                        pat,
                                        &this.tile_nz[t0..t1],
                                        x.get(),
                                        &mut w.tmp,
                                        1,
                                    );
                                }
                                this.release(w);
                                return;
                            }
                        }
                        // SAFETY: reads solved higher-level ancestors; writes own columns.
                        unsafe { backward_supernode(ls, start, pat, x.get(), &mut w.tmp) };
                        this.release(w);
                    });
                } else {
                    for &s in level {
                        let s = s as usize;
                        let (ls, start, pat) = block(s);
                        if use_sparse {
                            let st = this.bot_state[s].load(Ordering::Relaxed);
                            if st == DIAG_ONLY {
                                // SAFETY: exclusive, serial.
                                unsafe { solve_diag_only(ls, start, x.get()) };
                                continue;
                            } else if st == BOT_ZERO {
                                // SAFETY: exclusive, serial.
                                unsafe { backward_top_only(ls, start, x.get()) };
                                continue;
                            }
                            let t0 = this.tile_ptr[s];
                            let t1 = this.tile_ptr[s + 1];
                            let is_dense = dense(ls.ncols(), pat.len());
                            if t1 > t0 && (st == BOT_SPARSE || is_dense) {
                                // SAFETY: exclusive, serial.
                                unsafe {
                                    backward_supernode_tiled(
                                        &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                                        ls,
                                        start,
                                        pat,
                                        &this.tile_nz[t0..t1],
                                        x.get(),
                                        tmp,
                                        if is_dense { par_top_threads } else { 1 },
                                    );
                                }
                                continue;
                            }
                        }
                        // SAFETY: exclusive, serial.
                        unsafe { backward_supernode(ls, start, pat, x.get(), tmp) };
                    }
                }
            }
            drop(t_bwd_top);
            let t_bwd_sub = spd_reuse::timer("faer.solve.bwd_sub");
            this.tasks.par_iter().with_max_len(1).for_each(|task| {
                let mut w = this.worker();
                for &s in task.iter().rev() {
                    let s = s as usize;
                    let (ls, start, pat) = block(s);
                    if use_sparse {
                        let st = this.bot_state[s].load(Ordering::Relaxed);
                        if st == DIAG_ONLY {
                            // SAFETY: task owns its columns.
                            unsafe { solve_diag_only(ls, start, x.get()) };
                            continue;
                        } else if st == BOT_ZERO {
                            // SAFETY: task owns its columns; bot is identically zero.
                            unsafe { backward_top_only(ls, start, x.get()) };
                            continue;
                        } else if st == BOT_SPARSE {
                            let t0 = this.tile_ptr[s];
                            let t1 = this.tile_ptr[s + 1];
                            if t1 > t0 {
                                // SAFETY: reads solved ancestors, writes only this subtree's columns.
                                unsafe {
                                    backward_supernode_tiled(
                                        &l[val_ptr[s] as usize..val_ptr[s + 1] as usize],
                                        ls,
                                        start,
                                        pat,
                                        &this.tile_nz[t0..t1],
                                        x.get(),
                                        &mut w.tmp,
                                        1,
                                    );
                                }
                                continue;
                            }
                        }
                    }
                    // SAFETY: reads solved ancestors, writes only this subtree's columns.
                    unsafe { backward_supernode(ls, start, pat, x.get(), &mut w.tmp) };
                }
                this.release(w);
            });
            drop(t_bwd_sub);
        }
    }

    /// # Safety
    /// `x` must cover the initialized solution vector. The caller owns the
    /// exclusive range `start..start + ls.ncols()` for this call.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn solve_diag_only(ls: MatRef<'_, f64>, start: usize, x: *mut f64) {
        let size = ls.ncols();
        // SAFETY: caller owns these columns.
        let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };
        for j in 0..size {
            let col = ls.col(j).try_as_col_major().unwrap().as_slice();
            x_top[j] /= col[j];
        }
    }

    /// # Safety
    /// `x` must cover the initialized solution vector. The caller owns the
    /// exclusive range `start..start + ls.ncols()` for this call.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn forward_top_only(ls: MatRef<'_, f64>, start: usize, x: *mut f64) {
        let size = ls.ncols();
        // SAFETY: caller owns these columns.
        let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };
        if size >= 64 {
            let (ls_top, _) = ls.split_at_row(size);
            let mut top = MatMut::from_column_major_slice_mut(x_top, size, 1);
            linalg::triangular_solve::solve_lower_triangular_in_place_with_conj(
                ls_top,
                Conj::No,
                top.rb_mut(),
                Par::Seq,
            );
        } else {
            for j in 0..size {
                let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                let xj = x_top[j] / col[j];
                x_top[j] = xj;
                for (xi, &lij) in x_top[j + 1..].iter_mut().zip(&col[j + 1..size]) {
                    *xi -= lij * xj;
                }
            }
        }
    }

    /// # Safety
    /// `x` must cover the initialized solution vector. The caller owns the
    /// exclusive range `start..start + ls.ncols()` for this call.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn backward_top_only(ls: MatRef<'_, f64>, start: usize, x: *mut f64) {
        let size = ls.ncols();
        // SAFETY: caller owns these columns.
        let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };
        if size >= 64 {
            let (ls_top, _) = ls.split_at_row(size);
            let mut top = MatMut::from_column_major_slice_mut(x_top, size, 1);
            linalg::triangular_solve::solve_upper_triangular_in_place_with_conj(
                ls_top.transpose(),
                Conj::No,
                top.rb_mut(),
                Par::Seq,
            );
        } else {
            for j in (0..size).rev() {
                let col = ls.col(j).try_as_col_major().unwrap().as_slice();
                let mut acc = x_top[j];
                for (&xi, &lij) in x_top[j + 1..].iter().zip(&col[j + 1..size]) {
                    acc -= lij * xi;
                }
                x_top[j] = acc / col[j];
            }
        }
    }

    /// 32x32 tile-skipping (and Rayon-parallel when `par_threads > 1`) forward solve for a
    /// tiled supernode (`size >= 32, pat_len >= 32`): skips every zero/dropped 32x32 tile
    /// without reading it from DRAM.
    /// # Safety
    /// `x` must cover the initialized solution vector. The caller owns the
    /// exclusive range `start..start + ls.ncols()` for this call.
    /// The first `inside` pattern rows must also be exclusively writable,
    /// disjoint from the columns. `out` must hold the remaining contributions
    /// without aliasing the solution, scratch or factor storage.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn forward_supernode_tiled(
        raw_block: &[f64],
        ls: MatRef<'_, f64>,
        start: usize,
        pat: &[u32],
        inside: usize,
        tile_nz: &[AtomicU8],
        x: *mut f64,
        out: *mut f64,
        tmp: &mut [f64],
        par_threads: usize,
    ) {
        let size = ls.ncols();
        let pat_len = pat.len();
        let nrows = size + pat_len;
        // SAFETY: caller owns these columns.
        unsafe { forward_top_only(ls, start, x) };
        // SAFETY: caller owns these columns.
        let x_ro = unsafe { std::slice::from_raw_parts(x.add(start), size) };
        let n_rt = pat_len.div_ceil(TILE);
        let n_ct = size.div_ceil(TILE);
        let t = &mut tmp[..pat_len];
        let run_row_tile = |rt: usize, t_chunk: &mut [f64]| {
            t_chunk.fill(0.0);
            let r0 = rt * TILE;
            let r1 = r0 + t_chunk.len();
            for ct in 0..n_ct {
                if tile_nz[rt * n_ct + ct].load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let c0 = ct * TILE;
                let c1 = (c0 + TILE).min(size);
                for j in c0..c1 {
                    let xj = x_ro[j];
                    if xj == 0.0 {
                        continue;
                    }
                    let col = &raw_block[j * nrows + size + r0..j * nrows + size + r1];
                    for (ti, &lij) in t_chunk.iter_mut().zip(col) {
                        *ti += lij * xj;
                    }
                }
            }
        };
        if par_threads > 1 && n_rt >= 4 {
            t.par_chunks_mut(TILE)
                .enumerate()
                .for_each(|(rt, t_chunk)| run_row_tile(rt, t_chunk));
        } else {
            for (rt, t_chunk) in t.chunks_mut(TILE).enumerate() {
                run_row_tile(rt, t_chunk);
            }
        }
        for (&row, &ti) in pat[..inside].iter().zip(&t[..inside]) {
            if ti != 0.0 {
                // SAFETY: caller owns the inside rows.
                unsafe { *x.add(row as usize) -= ti };
            }
        }
        if inside < pat_len {
            // SAFETY: `size >= TILE > DIRECT_SCATTER_MAX`, so `deferred_len == pat_len - inside`.
            unsafe { std::ptr::copy_nonoverlapping(t[inside..].as_ptr(), out, pat_len - inside) };
        }
    }

    /// 32x32 tile-skipping (and Rayon-parallel when `par_threads > 1`) backward solve for a
    /// tiled supernode (`size >= 32, pat_len >= 32`): skips every zero/dropped 32x32 tile
    /// without reading it from DRAM.
    /// # Safety
    /// `x` must cover the initialized solution vector. The caller owns the
    /// exclusive range `start..start + ls.ncols()` for this call.
    /// Pattern rows are in bounds, already solved, disjoint from these
    /// columns and read-only until the parallel work has joined.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn backward_supernode_tiled(
        raw_block: &[f64],
        ls: MatRef<'_, f64>,
        start: usize,
        pat: &[u32],
        tile_nz: &[AtomicU8],
        x: *mut f64,
        tmp: &mut [f64],
        par_threads: usize,
    ) {
        let size = ls.ncols();
        let pat_len = pat.len();
        let nrows = size + pat_len;
        // SAFETY: caller owns these columns.
        let x_top = unsafe { std::slice::from_raw_parts_mut(x.add(start), size) };
        let t = &mut tmp[..pat_len];
        for (ti, &row) in t.iter_mut().zip(pat) {
            // SAFETY: pattern rows are already solved.
            *ti = unsafe { *x.add(row as usize) };
        }
        let n_rt = pat_len.div_ceil(TILE);
        let n_ct = size.div_ceil(TILE);
        let t_ro: &[f64] = t;
        let run_col_tile = |ct: usize, x_chunk: &mut [f64]| {
            let c0 = ct * TILE;
            for rt in 0..n_rt {
                if tile_nz[rt * n_ct + ct].load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let r0 = rt * TILE;
                let r1 = (r0 + TILE).min(pat_len);
                let t_slice = &t_ro[r0..r1];
                let (rhs, rhs_tail) = t_slice.as_chunks::<4>();
                for (lj, xj) in x_chunk.iter_mut().enumerate() {
                    let j = c0 + lj;
                    let col = &raw_block[j * nrows + size + r0..j * nrows + size + r1];
                    let (blocks, tail) = col.as_chunks::<4>();
                    let mut lanes = [0.0; 4];
                    for (a, b) in blocks.iter().zip(rhs) {
                        for lane in 0..4 {
                            lanes[lane] += a[lane] * b[lane];
                        }
                    }
                    let [s0, s1, s2, s3] = lanes;
                    let mut acc = (s0 + s1) + (s2 + s3);
                    for (&a, &b) in tail.iter().zip(rhs_tail) {
                        acc += a * b;
                    }
                    *xj -= acc;
                }
            }
        };
        if par_threads > 1 && n_ct >= 4 {
            x_top
                .par_chunks_mut(TILE)
                .enumerate()
                .for_each(|(ct, x_chunk)| run_col_tile(ct, x_chunk));
        } else {
            for (ct, x_chunk) in x_top.chunks_mut(TILE).enumerate() {
                run_col_tile(ct, x_chunk);
            }
        }
        // SAFETY: caller owns these columns.
        unsafe { backward_top_only(ls, start, x) };
    }

    #[test]
    fn tiled_backward_keeps_four_accumulators_and_scalar_tail() {
        let size = TILE;
        for len in TILE..=2 * TILE {
            let stride = size + len;
            let mut block = vec![0.0; size * stride];
            let mut x: Vec<_> = (0..stride).map(|i| (i as f64 + 0.25) / 9.0).collect();
            let pat: Vec<_> = (size..stride).map(|i| i as u32).collect();
            let mask = [AtomicU8::new(1), AtomicU8::new(1)];
            let mut expected = x.clone();
            for (j, col) in block.chunks_exact_mut(stride).enumerate() {
                col[j] = 1.0;
                for (i, value) in col[size..].iter_mut().enumerate() {
                    *value = ((i * 17 + j) % 29) as f64 / 7.0 - 2.0;
                }
                for start in (size..stride).step_by(TILE) {
                    let end = (start + TILE).min(stride);
                    let tail = start + (end - start) / 4 * 4;
                    let mut lanes = [0.0; 4];
                    for i in start..tail {
                        lanes[(i - start) % 4] += col[i] * x[i];
                    }
                    let [a, b, c, d] = lanes;
                    let mut sum = (a + b) + (c + d);
                    for i in tail..end {
                        sum += col[i] * x[i];
                    }
                    expected[j] -= sum;
                }
            }
            let ls = MatRef::from_column_major_slice(&block, stride, size);
            // SAFETY: the identity top is exclusive, pat covers only the
            // initialized tail of x, and no other thread accesses x.
            unsafe {
                backward_supernode_tiled(
                    &block,
                    ls,
                    0,
                    &pat,
                    &mask,
                    x.as_mut_ptr(),
                    &mut vec![0.0; len],
                    1,
                )
            };
            for (got, want) in x.iter().zip(expected) {
                assert_eq!(got.to_bits(), want.to_bits(), "len {len}");
            }
        }
    }

    impl SubtreePlan {
        /// Print zero-panel, zero-column, zero-supernode, and 32x32 tile statistics for the
        /// completed factor `l` (`FAST_UNSTEADY_FAER_DIAG=1`).
        #[allow(clippy::needless_range_loop)]
        pub(crate) fn diag_report(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            l: &[f64],
            call: usize,
        ) {
            let n_sup = symbolic.n_supernodes();
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let val_ptr = symbolic.col_ptr_for_val();

            let mut is_top = vec![false; n_sup];
            for &s in &self.top {
                is_top[s as usize] = true;
            }

            let mut zero_l = 0usize;
            let mut tiny_l = 0usize;
            for &v in l {
                if v == 0.0 {
                    zero_l += 1;
                }
                if v.abs() < 1e-15 {
                    tiny_l += 1;
                }
            }

            let mut zero_bot_sups = 0usize;
            let mut tiny_bot_sups = 0usize;
            let mut diag_only_sups = 0usize;
            let mut top_tiles_total = 0usize;
            let mut top_tiles_zero = 0usize;
            let mut top_tiles_tiny = 0usize;

            for s in 0..n_sup {
                let ncols = (end[s] - begin[s]) as usize;
                let pat_len = symbolic.supernode(s).pattern().len();
                let nrows = ncols + pat_len;
                let base = val_ptr[s] as usize;
                let mut bot_max = 0.0_f64;
                let mut top_off_max = 0.0_f64;
                for j in 0..ncols {
                    let col = &l[base + j * nrows..base + (j + 1) * nrows];
                    for &v in &col[j + 1..ncols] {
                        top_off_max = top_off_max.max(v.abs());
                    }
                    for &v in &col[ncols..nrows] {
                        bot_max = bot_max.max(v.abs());
                    }
                }
                if bot_max == 0.0 {
                    zero_bot_sups += 1;
                    if top_off_max == 0.0 {
                        diag_only_sups += 1;
                    }
                }
                if bot_max < 1e-15 {
                    tiny_bot_sups += 1;
                }
                if is_top[s] && pat_len > 0 {
                    const TILE: usize = 32;
                    for r0 in (0..pat_len).step_by(TILE) {
                        let r1 = (r0 + TILE).min(pat_len);
                        for c0 in (0..ncols).step_by(TILE) {
                            let c1 = (c0 + TILE).min(ncols);
                            let mut tmax = 0.0_f64;
                            for j in c0..c1 {
                                let col = &l[base + j * nrows + ncols..base + (j + 1) * nrows];
                                for &v in &col[r0..r1] {
                                    tmax = tmax.max(v.abs());
                                }
                            }
                            top_tiles_total += 1;
                            if tmax == 0.0 {
                                top_tiles_zero += 1;
                            }
                            if tmax < 1e-15 {
                                top_tiles_tiny += 1;
                            }
                        }
                    }
                }
            }

            let mut desc_calls = 0u64;
            let mut desc_zero_b = 0u64;
            let mut desc_tiny_b = 0u64;
            let mut all_flops = 0.0_f64;
            let mut zero_b_flops = 0.0_f64;
            let mut tiny_b_flops = 0.0_f64;
            let mut zero_col_flops = 0.0_f64;
            let mut top_flops = 0.0_f64;
            let mut top_zero_b_flops = 0.0_f64;
            let mut top_tiny_b_flops = 0.0_f64;
            let mut top_zero_col_flops = 0.0_f64;

            for s in 0..n_sup {
                let (s_start, s_end) = (begin[s] as usize, end[s] as usize);
                let top_s = is_top[s];
                for &d in &self.desc[self.desc_ptr[s]..self.desc_ptr[s + 1]] {
                    let d = d as usize;
                    let d_pat = symbolic.supernode(d).pattern();
                    let d_ncols = (end[d] - begin[d]) as usize;
                    let d_nrows = d_pat.len() + d_ncols;
                    let start = d_pat.partition_point(|&row| (row as usize) < s_start);
                    let mid = d_pat[start..].partition_point(|&row| (row as usize) < s_end);
                    let nrows = d_pat.len() - start;
                    if nrows == 0 || mid == 0 {
                        continue;
                    }
                    let base = val_ptr[d] as usize;
                    let mut b_max = 0.0_f64;
                    let mut zero_cols = 0usize;
                    for j in 0..d_ncols {
                        let bcol = &l[base + j * d_nrows + d_ncols + start
                            ..base + j * d_nrows + d_ncols + start + mid];
                        let mut cmax = 0.0_f64;
                        for &v in bcol {
                            cmax = cmax.max(v.abs());
                        }
                        if cmax == 0.0 {
                            zero_cols += 1;
                        }
                        b_max = b_max.max(cmax);
                    }
                    let fl = (nrows as f64) * (mid as f64) * (d_ncols as f64);
                    let zc_fl = (nrows as f64) * (mid as f64) * (zero_cols as f64);
                    desc_calls += 1;
                    all_flops += fl;
                    zero_col_flops += zc_fl;
                    if top_s {
                        top_flops += fl;
                        top_zero_col_flops += zc_fl;
                    }
                    if b_max == 0.0 {
                        desc_zero_b += 1;
                        zero_b_flops += fl;
                        if top_s {
                            top_zero_b_flops += fl;
                        }
                    }
                    if b_max < 1e-15 {
                        desc_tiny_b += 1;
                        tiny_b_flops += fl;
                        if top_s {
                            top_tiny_b_flops += fl;
                        }
                    }
                }
            }
            let pct = |num: f64, den: f64| if den > 0.0 { 100.0 * num / den } else { 0.0 };
            eprintln!(
                "[faer-diag] call={call} n={} nsup={n_sup} diag_sup={diag_only_sups}({:.1}%) zbot_sup={zero_bot_sups}({:.1}%) tbot_sup={tiny_bot_sups} | L_zero={:.1}% L_tiny={:.1}% | desc={desc_calls} zB={desc_zero_b} tB={desc_tiny_b} zB_fl={:.1}% tB_fl={:.1}% zCol_fl={:.1}% | top_zB_fl={:.1}% top_tB_fl={:.1}% top_zCol_fl={:.1}% | top32_tiles={top_tiles_total} z={:.1}% t={:.1}%",
                self.n,
                pct(diag_only_sups as f64, n_sup as f64),
                pct(zero_bot_sups as f64, n_sup as f64),
                pct(zero_l as f64, l.len() as f64),
                pct(tiny_l as f64, l.len() as f64),
                pct(zero_b_flops, all_flops),
                pct(tiny_b_flops, all_flops),
                pct(zero_col_flops, all_flops),
                pct(top_zero_b_flops, top_flops),
                pct(top_tiny_b_flops, top_flops),
                pct(top_zero_col_flops, top_flops),
                pct(top_tiles_zero as f64, top_tiles_total as f64),
                pct(top_tiles_tiny as f64, top_tiles_total as f64),
            );
        }
    }

    /// Result of [`SubtreePlan::blr_audit`].
    pub(crate) struct BlrAudit {
        pub report: String,
        /// Dense flops of the audited supernodes (`k^3/3 + k^2 m + k m^2`).
        pub dense_flops: f64,
        /// Modelled storage-scaled compensated BLR flops at each tolerance.
        pub blr_flops: Vec<f64>,
        /// Supernodes audited.
        pub supernodes: usize,
    }

    /// Rank-histogram buckets: 0, 1-2, 3-4, 5-8, 9-16, 17-32, 33..b/2, dense (> b/2 or band).
    const HIST: [&str; 8] = ["0", "1-2", "3-4", "5-8", "9-16", "17-32", "33-h", "dense"];

    fn bucket(k: usize, dense: bool) -> usize {
        match k {
            _ if dense => 7,
            0 => 0,
            1..=2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            9..=16 => 4,
            17..=32 => 5,
            _ => 6,
        }
    }

    impl SubtreePlan {
        /// Storage-scaled compensated BLR (`SS-CBLR`) kill-test audit of the top supernodes at
        /// elimination-tree depth `<= max_level`, on the finished exact factor `l`.
        ///
        /// For each such supernode the frontal columns before its elimination are rebuilt as
        /// `G = [L11; L21] L11ᵀ` (the Schur complement of every descendant, restricted to the
        /// supernode's columns), cut into `b x b` tiles (separator rows, then ancestor rows),
        /// and every off-diagonal tile `B_IJ` gets the smallest rank `k` whose SVD tail
        /// satisfies `||B_IJ - B_k||_F <= eps_IJ = delta sqrt(dmin_I dmin_J) / (p - 1)`, the
        /// per-pair budget of the compensated shift that keeps `kappa <= 1 + 2 delta`. `dmin`
        /// is the smallest storage diagonal (`1 / inv_sqrt_d^2`) of a tile's rows; a tile row
        /// without finite storage scale is protected (exact). Tiles adjacent to the diagonal and
        /// tiles with `k > b/2` stay dense. The flop model is right-looking tile Cholesky over
        /// the supernode's columns, with low-rank TRSM and outer-product updates.
        #[allow(
            clippy::too_many_lines,
            clippy::cast_precision_loss,
            clippy::needless_range_loop,
            clippy::too_many_arguments
        )]
        pub(crate) fn blr_audit(
            &self,
            symbolic: &SymbolicSupernodalCholesky<u32>,
            l: &[f64],
            inv_sqrt_d: &[f64],
            deltas: &[f64],
            b: usize,
            max_level: u32,
        ) -> BlrAudit {
            use std::fmt::Write;
            let begin = symbolic.supernode_begin();
            let end = symbolic.supernode_end();
            let val_ptr = symbolic.col_ptr_for_val();
            let nd = deltas.len();
            let mut out = String::new();
            let mut dense_total = 0.0;
            let mut blr_total = vec![0.0; nd];
            let mut hist_total = vec![[0u64; 8]; nd];
            let mut tiles_total = 0u64;
            let mut audited = 0usize;
            let threads = rayon::current_num_threads();
            let old_par = faer::get_global_parallelism();
            faer::set_global_parallelism(Par::Seq);
            for (i, &s) in self.top.iter().enumerate() {
                let level = self.top_level[i];
                if level > max_level {
                    continue;
                }
                let s = s as usize;
                let s_start = begin[s] as usize;
                let ncols = (end[s] - begin[s]) as usize;
                let pat = symbolic.supernode(s).pattern();
                let m = pat.len();
                let nrows = ncols + m;
                let blk = &l[val_ptr[s] as usize..val_ptr[s + 1] as usize];
                let mut lp = vec![0.0f64; nrows * ncols];
                for j in 0..ncols {
                    lp[j * nrows + j..(j + 1) * nrows]
                        .copy_from_slice(&blk[j * nrows + j..(j + 1) * nrows]);
                }
                let lpm = MatRef::from_column_major_slice(&lp, nrows, ncols);
                let mut g = vec![0.0f64; nrows * ncols];
                linalg::matmul::matmul(
                    MatMut::from_column_major_slice_mut(&mut g, nrows, ncols),
                    faer::Accum::Replace,
                    lpm,
                    lpm.subrows(0, ncols).transpose(),
                    1.0,
                    if threads > 1 {
                        Par::rayon(threads)
                    } else {
                        Par::Seq
                    },
                );
                drop(lp);
                // Row tiles: separator rows, then ancestor (pattern) rows. Column tiles are the
                // first `n_ct` row tiles.
                let mut rtiles: Vec<(usize, usize)> = Vec::new();
                let mut r0 = 0;
                while r0 < ncols {
                    rtiles.push((r0, (r0 + b).min(ncols)));
                    r0 += b;
                }
                let n_ct = rtiles.len();
                while r0 < nrows {
                    rtiles.push((r0, (r0 + b).min(nrows)));
                    r0 += b;
                }
                let n_rt = rtiles.len();
                let isd_row = |r: usize| {
                    if r < ncols {
                        inv_sqrt_d[s_start + r]
                    } else {
                        inv_sqrt_d[pat[r - ncols] as usize]
                    }
                };
                let dmin: Vec<f64> = rtiles
                    .iter()
                    .map(|&(a, z)| {
                        let mut mx = 0.0f64;
                        for r in a..z {
                            let v = isd_row(r);
                            if !v.is_finite() {
                                return 0.0;
                            }
                            mx = mx.max(v);
                        }
                        if mx > 0.0 { 1.0 / (mx * mx) } else { 0.0 }
                    })
                    .collect();
                let pairs: Vec<(usize, usize)> = (0..n_ct)
                    .flat_map(|ct| (ct + 1..n_rt).map(move |rt| (rt, ct)))
                    .collect();
                // (Frobenius norm, suffix sums of squared singular values).
                let sv: Vec<(f64, Vec<f64>)> = pairs
                    .par_iter()
                    .map(|&(rt, ct)| {
                        let (ra, rz) = rtiles[rt];
                        let (ca, cz) = rtiles[ct];
                        let (rr, cc) = (rz - ra, cz - ca);
                        let mut t = vec![0.0; rr * cc];
                        let mut fro = 0.0;
                        for j in 0..cc {
                            for r in 0..rr {
                                let v = g[(ca + j) * nrows + ra + r];
                                t[j * rr + r] = v;
                                fro += v * v;
                            }
                        }
                        if fro == 0.0 {
                            return (0.0, Vec::new());
                        }
                        let sig = MatRef::from_column_major_slice(&t, rr, cc)
                            .singular_values()
                            .unwrap_or_default();
                        let mut tail = vec![0.0; sig.len() + 1];
                        for k in (0..sig.len()).rev() {
                            tail[k] = tail[k + 1] + sig[k] * sig[k];
                        }
                        (fro.sqrt(), tail)
                    })
                    .collect();
                drop(g);
                let zero_exact = sv.iter().filter(|t| t.0 == 0.0).count();
                // Storage-scaled tile magnitude ||B_IJ||_F / sqrt(dmin_I dmin_J).
                let mut scaled: Vec<f64> = pairs
                    .iter()
                    .zip(&sv)
                    .filter(|(_, t)| t.0 > 0.0)
                    .map(|(&(rt, ct), t)| {
                        let den = (dmin[rt] * dmin[ct]).sqrt();
                        if den > 0.0 { t.0 / den } else { f64::INFINITY }
                    })
                    .collect();
                scaled.sort_by(f64::total_cmp);
                let quant = |q: f64| {
                    if scaled.is_empty() {
                        0.0
                    } else {
                        scaled[((scaled.len() - 1) as f64 * q) as usize]
                    }
                };
                let p = n_rt.max(2) as f64 - 1.0;
                let bsz = |t: usize| (rtiles[t].1 - rtiles[t].0) as f64;
                let (k, mm) = (ncols as f64, m as f64);
                let dense_fl = k * k * k / 3.0 + k * k * mm + k * mm * mm;
                dense_total += dense_fl;
                audited += 1;
                tiles_total += pairs.len() as u64;
                let _ = writeln!(
                    out,
                    "[audit] sn {s} lvl {level} ncols {ncols} pat {m} tiles {}x{} offdiag {} exact-zero {} ({:.1}%) | scaled ||B||/sqrt(dIdJ) p10 {:.2e} p50 {:.2e} p90 {:.2e} max {:.2e} | dense {:.3} GF",
                    n_rt,
                    n_ct,
                    pairs.len(),
                    zero_exact,
                    100.0 * zero_exact as f64 / pairs.len().max(1) as f64,
                    quant(0.1),
                    quant(0.5),
                    quant(0.9),
                    quant(1.0),
                    dense_fl / 1e9,
                );
                for (di, &delta) in deltas.iter().enumerate() {
                    // ranks[rt][ct] for rt > ct; usize::MAX marks dense.
                    let mut rank = vec![vec![0usize; n_ct]; n_rt];
                    let mut hist = [0u64; 8];
                    let mut lr_sum = 0usize;
                    let mut lr_n = 0usize;
                    for (&(rt, ct), (fro, tail)) in pairs.iter().zip(&sv) {
                        let full = (rtiles[rt].1 - rtiles[rt].0).min(rtiles[ct].1 - rtiles[ct].0);
                        let eps = delta * (dmin[rt] * dmin[ct]).sqrt() / p;
                        let kk = if *fro == 0.0 || *fro <= eps {
                            0
                        } else if tail.is_empty() {
                            full
                        } else {
                            let e2 = eps * eps;
                            (0..tail.len()).find(|&k| tail[k] <= e2).unwrap_or(full)
                        };
                        let band = rt < n_ct && rt == ct + 1;
                        let dense = kk > 0 && (band || kk > b / 2);
                        hist[bucket(kk, dense)] += 1;
                        if !dense && kk > 0 {
                            lr_sum += kk;
                            lr_n += 1;
                        }
                        rank[rt][ct] = if dense { usize::MAX } else { kk };
                    }
                    // Right-looking tile Cholesky flop model over the supernode's columns.
                    let mut fl = 0.0f64;
                    for kc in 0..n_ct {
                        let bk = bsz(kc);
                        fl += bk * bk * bk / 3.0;
                        for i in kc + 1..n_rt {
                            fl += match rank[i][kc] {
                                0 => 0.0,
                                usize::MAX => bsz(i) * bk * bk,
                                r => bk * bk * r as f64,
                            };
                        }
                        for i in kc + 1..n_rt {
                            let ri = rank[i][kc];
                            if ri == 0 {
                                continue;
                            }
                            for j in kc + 1..=i {
                                let rj = rank[j][kc];
                                if rj == 0 {
                                    continue;
                                }
                                let (bi, bj) = (bsz(i), bsz(j));
                                let half = if i == j { 0.5 } else { 1.0 };
                                fl += half
                                    * match (ri, rj) {
                                        (usize::MAX, usize::MAX) => 2.0 * bi * bj * bk,
                                        (usize::MAX, r) | (r, usize::MAX) => {
                                            2.0 * r as f64 * (bi * bj + bk * bi.max(bj))
                                        }
                                        (a, c) => {
                                            2.0 * bk * a as f64 * c as f64
                                                + 2.0 * bi * bj * a.min(c) as f64
                                        }
                                    };
                            }
                        }
                    }
                    blr_total[di] += fl;
                    for (h, t) in hist.iter().zip(hist_total[di].iter_mut()) {
                        *t += h;
                    }
                    let n = pairs.len().max(1) as f64;
                    let _ = writeln!(
                        out,
                        "[audit]   delta {delta:<5} hist[{}] = {:?} | tier0 {:.1}% LR {:.1}% dense {:.1}% avgk(LR) {:.1} | model flops {:.3} GF ratio {:.3}",
                        HIST.join(","),
                        hist,
                        100.0 * hist[0] as f64 / n,
                        100.0 * hist[1..7].iter().sum::<u64>() as f64 / n,
                        100.0 * hist[7] as f64 / n,
                        if lr_n > 0 {
                            lr_sum as f64 / lr_n as f64
                        } else {
                            0.0
                        },
                        fl / 1e9,
                        fl / dense_fl.max(1.0),
                    );
                }
            }
            faer::set_global_parallelism(old_par);
            for (di, &delta) in deltas.iter().enumerate() {
                let n = tiles_total.max(1) as f64;
                let h = &hist_total[di];
                let _ = writeln!(
                    out,
                    "[audit] TOTAL top<={max_level} ({audited} sn, {tiles_total} offdiag tiles, b={b}) delta {delta:<5} hist {:?} | tier0 {:.1}% LR {:.1}% dense {:.1}% | flops dense {:.3} GF blr {:.3} GF ratio {:.3}",
                    h,
                    100.0 * h[0] as f64 / n,
                    100.0 * h[1..7].iter().sum::<u64>() as f64 / n,
                    100.0 * h[7] as f64 / n,
                    dense_total / 1e9,
                    blr_total[di] / 1e9,
                    blr_total[di] / dense_total.max(1.0),
                );
            }
            BlrAudit {
                report: out,
                dense_flops: dense_total,
                blr_flops: blr_total,
                supernodes: audited,
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod simd_tests {
    use super::*;

    /// Deterministic values in `[-1, 1)`.
    fn values(seed: u64, count: usize) -> Vec<f64> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    /// One supernode block (`(size + pat_len) x size`, column-major, dominant diagonal), its
    /// pattern rows after the supernode's columns, and a right-hand side.
    fn supernode(size: usize, pat_len: usize, seed: u64) -> (Vec<f64>, Vec<u32>, Vec<f64>) {
        let nrows = size + pat_len;
        let mut block = values(seed, nrows * size);
        for j in 0..size {
            block[j * nrows + j] = 2.0 + block[j * nrows + j].abs();
        }
        let pat = (size..nrows).map(|row| row as u32).collect();
        (block, pat, values(seed ^ 0x5eed, nrows))
    }

    type Forward = unsafe fn(MatRef<'_, f64>, usize, &[u32], usize, *mut f64, *mut f64, &mut [f64]);
    type Backward = unsafe fn(MatRef<'_, f64>, usize, &[u32], *mut f64, &mut [f64]);

    fn forward(run: Forward, size: usize, pat_len: usize, inside: usize) -> (Vec<u64>, Vec<u64>) {
        let (block, pat, mut x) = supernode(size, pat_len, (size * 1000 + pat_len) as u64);
        let ls = MatRef::from_column_major_slice(&block, size + pat_len, size);
        let mut out = vec![0.0; deferred_len(size, pat_len, inside)];
        let mut tmp = vec![0.0; pat_len];
        // SAFETY: `x` holds every column and pattern row; `out` holds the deferred values.
        unsafe {
            run(
                ls,
                0,
                &pat,
                inside,
                x.as_mut_ptr(),
                out.as_mut_ptr(),
                &mut tmp,
            )
        };
        (
            x.iter().map(|v| v.to_bits()).collect(),
            out.iter().map(|v| v.to_bits()).collect(),
        )
    }

    fn backward(run: Backward, size: usize, pat_len: usize) -> Vec<u64> {
        let (block, pat, mut x) = supernode(size, pat_len, (size * 1000 + pat_len) as u64 + 7);
        let ls = MatRef::from_column_major_slice(&block, size + pat_len, size);
        let mut tmp = vec![0.0; pat_len];
        // SAFETY: `x` holds every column and pattern row.
        unsafe { run(ls, 0, &pat, x.as_mut_ptr(), &mut tmp) };
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// Per-column scatter, the general loop (with and without pattern rows), and faer's dense
    /// kernels.
    const SHAPES: [(usize, usize, usize); 10] = [
        (9, 16, 1),
        (10, 17, 0),
        (11, 18, 4),
        (12, 19, 2),
        (6, 40, 25),
        (8, 17, 17),
        (20, 50, 30),
        (40, 0, 0),
        (97, 61, 3),
        (130, 140, 100),
    ];

    #[test]
    fn supernode_solves_are_bitwise_equal_at_every_simd_width() {
        let mut widths: Vec<(&str, Forward, Backward)> = Vec::new();
        if std::arch::is_x86_feature_detected!("avx2") {
            widths.push(("avx2", forward_supernode_avx2, backward_supernode_avx2));
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            widths.push((
                "avx512",
                forward_supernode_avx512,
                backward_supernode_avx512,
            ));
        }
        for (size, pat_len, inside) in SHAPES {
            let base_forward = forward(forward_supernode_body, size, pat_len, inside);
            let base_backward = backward(backward_supernode_body, size, pat_len);
            assert_eq!(
                base_forward,
                forward(forward_supernode, size, pat_len, inside),
                "dispatch forward {size}x{pat_len}"
            );
            assert_eq!(
                base_backward,
                backward(backward_supernode, size, pat_len),
                "dispatch backward {size}x{pat_len}"
            );
            for &(name, wide_forward, wide_backward) in &widths {
                assert_eq!(
                    base_forward,
                    forward(wide_forward, size, pat_len, inside),
                    "{name} forward {size}x{pat_len}"
                );
                assert_eq!(
                    base_backward,
                    backward(wide_backward, size, pat_len),
                    "{name} backward {size}x{pat_len}"
                );
            }
        }
    }
}
