//! Pure-Rust, zero-FMA (`0-FMA`) dense supernodal Cholesky kernels (`SYRK`, `GEMM`, `POTRF`,
//! `TRSM`) with runtime SSE2 / AVX2 / AVX-512F dispatch.
//!
//! # Parity and determinism invariants
//!
//! 1. **Zero FMA instructions**: No function enables the `"fma"` target feature, and no code calls
//!    `mul_add` or FMA intrinsics. Every multiply-add is a separately rounded IEEE-754 multiply
//!    followed by a separately rounded IEEE-754 add (`vmulpd` + `vaddpd` on AVX2/AVX-512F).
//! 2. **Bitwise host independence (SSE2 == AVX2 == AVX-512F)**: All SIMD widths use the exact same
//!    `k`-blocking (`KC = 64`) and panel blocking (`NB = 32`), and vectorize strictly across
//!    independent output rows (`i`) with zero cross-lane horizontal reductions. Consequently every
//!    output element executes the exact same sequence of IEEE-754 operations on SSE2, AVX2, and
//!    AVX-512F hosts, and at `par_threads == 1` vs `par_threads > 1`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Shared `k`-dimension cache block size across SSE2, AVX2, and AVX-512F (preserves bitwise
/// equality across SIMD widths and thread counts).
const KC: usize = 64;

/// Row cache block size for L1-resident `A` packing (`MC * KC * 8 = 16 KiB`).
const MC: usize = 32;

/// Panel block size for blocked Cholesky (`potrf`) and right lower-transpose triangular solve
/// (`trsm`), shared across all SIMD widths.
const NB: usize = 32;

/// Minimum multiply-add work (`m * n * k`) before parallelizing over column/row strips via
/// `spindle::for_each_raw`.
#[cfg(feature = "faer-parallel")]
const PAR_MIN_WORK: usize = 32 * 32 * 32;

// The packers initialize every lane read by a microkernel, including the
// zero-padded fringe. Avoid clearing 20 KiB for every short descendant update.
#[repr(C, align(64))]
struct PackA([MaybeUninit<f64>; MC * KC]);

#[repr(C, align(64))]
struct PackB([MaybeUninit<f64>; 8 * KC]);

/// Wrapper for sharing raw pointers across `spindle::for_each_raw` worker closures when each job
/// writes disjoint columns or rows.
#[cfg(feature = "faer-parallel")]
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
#[cfg(feature = "faer-parallel")]
unsafe impl<T> Send for SendPtr<T> {}
#[cfg(feature = "faer-parallel")]
unsafe impl<T> Sync for SendPtr<T> {}
#[cfg(feature = "faer-parallel")]
impl<T> SendPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

#[cfg(feature = "faer-parallel")]
#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
#[cfg(feature = "faer-parallel")]
unsafe impl<T> Send for SendConstPtr<T> {}
#[cfg(feature = "faer-parallel")]
unsafe impl<T> Sync for SendConstPtr<T> {}
#[cfg(feature = "faer-parallel")]
impl<T> SendConstPtr<T> {
    #[inline]
    fn get(self) -> *const T {
        self.0
    }
}

/// Runtime SIMD tier (reusing the same `FAST_UNSTEADY_SUPERNODE_SIMD` cap as `faer_subtree`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_tier() -> u8 {
    super::faer_subtree::simd_tier()
}

/// Pack `mb x kb` (`mb <= MC`, `kb <= KC`) column-major submatrix `src[0..mb, 0..kb]` (stride
/// `src_ld`) into `MR`-wide row-contiguous micro-panels in `dst`.
///
/// For each micro-panel `mr_idx = 0..ceil(mb / MR)`, entries for column `p in 0..kb` sit at
/// `dst[panel_base + p * MR .. panel_base + (p + 1) * MR]`, padded with `0.0` beyond `mb`.
#[inline(always)]
unsafe fn pack_a_panels<const MR: usize>(
    src: *const f64,
    src_ld: usize,
    mb: usize,
    kb: usize,
    dst: *mut f64,
) {
    let mut r0 = 0;
    let mut panel_off = 0;
    while r0 < mb {
        let rem = (mb - r0).min(MR);
        if rem == MR {
            for p in 0..kb {
                // SAFETY: caller guarantees `src` covers `mb` rows and `kb` columns with stride `src_ld`.
                unsafe {
                    let s = src.add(p * src_ld + r0);
                    let d = dst.add(panel_off + p * MR);
                    std::ptr::copy_nonoverlapping(s, d, MR);
                }
            }
        } else {
            for p in 0..kb {
                // SAFETY: as above; tail lanes are zero-padded.
                unsafe {
                    let s = src.add(p * src_ld + r0);
                    let d = dst.add(panel_off + p * MR);
                    std::ptr::copy_nonoverlapping(s, d, rem);
                    for t in rem..MR {
                        *d.add(t) = 0.0;
                    }
                }
            }
        }
        r0 += MR;
        panel_off += kb * MR;
    }
}

/// Pack `nb x kb` (`nb <= NR`, `kb <= KC`) column-major submatrix `b_src[0..nb, 0..kb]` (stride
/// `b_ld`) into `dst[p * NR + jj]` for `p in 0..kb`, `jj in 0..nb` (zero-padded for `nb..NR`).
#[inline(always)]
unsafe fn pack_b_panel<const NR: usize>(
    b_src: *const f64,
    b_ld: usize,
    nb: usize,
    kb: usize,
    dst: *mut f64,
) {
    if nb == NR {
        for p in 0..kb {
            // SAFETY: a full micro-panel is contiguous within each source
            // column, and the destination is separate packing scratch.
            unsafe {
                std::ptr::copy_nonoverlapping(b_src.add(p * b_ld), dst.add(p * NR), NR);
            }
        }
        return;
    }
    for p in 0..kb {
        // SAFETY: caller guarantees `b_src` covers `nb` rows and `kb` columns with stride `b_ld`.
        unsafe {
            let s = b_src.add(p * b_ld);
            let d = dst.add(p * NR);
            for jj in 0..nb {
                *d.add(jj) = *s.add(jj);
            }
            for jj in nb..NR {
                *d.add(jj) = 0.0;
            }
        }
    }
}

/// Destination scatter mode for the shared `gemm_nt` microkernel:
/// - `Indexed`: `C[col_idx[j] * c_ld + row_idx[i]] -= acc`, lower triangle `i >= j`.
/// - `DenseLower`: `C[j * c_ld + i] -= acc`, lower triangle `i >= j`.
/// - `DenseRect`: `C[j * c_ld + i] -= acc`, all `(i, j)`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StoreMode {
    Indexed,
    DenseLower,
    DenseRect,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_panel<const MR: usize, const NR: usize>(
    mode: StoreMode,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    r0: usize,
    rm: usize,
    j0: usize,
    nb: usize,
    acc: &[[f64; MR]; NR],
) {
    match mode {
        StoreMode::Indexed => {
            for (jj, col_acc) in acc.iter().enumerate().take(nb) {
                let j = j0 + jj;
                // SAFETY: caller guarantees `col_idx[j]` and `row_idx[r]` are in bounds of `C`.
                unsafe {
                    let cj = c_ptr.add(*col_idx.add(j) as usize * c_ld);
                    let r_start = j.saturating_sub(r0);
                    for (rr, &val) in col_acc.iter().enumerate().take(rm).skip(r_start) {
                        *cj.add(*row_idx.add(r0 + rr) as usize) -= val;
                    }
                }
            }
        }
        StoreMode::DenseLower => {
            for (jj, col_acc) in acc.iter().enumerate().take(nb) {
                let j = j0 + jj;
                // SAFETY: caller guarantees `C` covers `nrows x ncols` with stride `c_ld`.
                unsafe {
                    let cj = c_ptr.add(j * c_ld);
                    let r_start = j.saturating_sub(r0);
                    for (rr, &val) in col_acc.iter().enumerate().take(rm).skip(r_start) {
                        *cj.add(r0 + rr) -= val;
                    }
                }
            }
        }
        StoreMode::DenseRect => {
            for (jj, col_acc) in acc.iter().enumerate().take(nb) {
                let j = j0 + jj;
                // SAFETY: caller guarantees `C` covers `nrows x ncols` with stride `c_ld`.
                unsafe {
                    let cj = c_ptr.add(j * c_ld + r0);
                    for (rr, &val) in col_acc.iter().enumerate().take(rm) {
                        *cj.add(rr) -= val;
                    }
                }
            }
        }
    }
}

/// Scalar/SSE2 4x4 0-FMA microkernel (exact reference operation order).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn micro_4x4_scalar(
    a_panel: *const f64,
    b_panel: *const f64,
    kb: usize,
    acc: &mut [[f64; 4]; 4],
) {
    for p in 0..kb {
        // SAFETY: `a_panel` has `4 * kb` elements, `b_panel` has `4 * kb` elements.
        unsafe {
            let ap = a_panel.add(p * 4);
            let bp = b_panel.add(p * 4);
            let a0 = *ap;
            let a1 = *ap.add(1);
            let a2 = *ap.add(2);
            let a3 = *ap.add(3);
            for jj in 0..4 {
                let bj = *bp.add(jj);
                acc[jj][0] += a0 * bj;
                acc[jj][1] += a1 * bj;
                acc[jj][2] += a2 * bj;
                acc[jj][3] += a3 * bj;
            }
        }
    }
}

/// AVX2 8x4 0-FMA microkernel (`vmulpd` + `vaddpd`, ZERO FMA instructions).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn micro_8x4_avx2(
    a_panel: *const f64,
    b_panel: *const f64,
    kb: usize,
    acc: &mut [[f64; 8]; 4],
) {
    let mut c00 = _mm256_setzero_pd();
    let mut c10 = _mm256_setzero_pd();
    let mut c01 = _mm256_setzero_pd();
    let mut c11 = _mm256_setzero_pd();
    let mut c02 = _mm256_setzero_pd();
    let mut c12 = _mm256_setzero_pd();
    let mut c03 = _mm256_setzero_pd();
    let mut c13 = _mm256_setzero_pd();

    // SAFETY: `a_panel` has `8 * kb` elements (64-byte aligned), `b_panel` has `4 * kb` elements.
    unsafe {
        let mut ap = a_panel;
        let mut bp = b_panel;
        for _ in 0..kb {
            let a0 = _mm256_load_pd(ap);
            let a1 = _mm256_load_pd(ap.add(4));

            let b0 = _mm256_broadcast_sd(&*bp);
            c00 = _mm256_add_pd(c00, _mm256_mul_pd(a0, b0));
            c10 = _mm256_add_pd(c10, _mm256_mul_pd(a1, b0));

            let b1 = _mm256_broadcast_sd(&*bp.add(1));
            c01 = _mm256_add_pd(c01, _mm256_mul_pd(a0, b1));
            c11 = _mm256_add_pd(c11, _mm256_mul_pd(a1, b1));

            let b2 = _mm256_broadcast_sd(&*bp.add(2));
            c02 = _mm256_add_pd(c02, _mm256_mul_pd(a0, b2));
            c12 = _mm256_add_pd(c12, _mm256_mul_pd(a1, b2));

            let b3 = _mm256_broadcast_sd(&*bp.add(3));
            c03 = _mm256_add_pd(c03, _mm256_mul_pd(a0, b3));
            c13 = _mm256_add_pd(c13, _mm256_mul_pd(a1, b3));

            ap = ap.add(8);
            bp = bp.add(4);
        }
        _mm256_storeu_pd(acc[0].as_mut_ptr(), c00);
        _mm256_storeu_pd(acc[0].as_mut_ptr().add(4), c10);
        _mm256_storeu_pd(acc[1].as_mut_ptr(), c01);
        _mm256_storeu_pd(acc[1].as_mut_ptr().add(4), c11);
        _mm256_storeu_pd(acc[2].as_mut_ptr(), c02);
        _mm256_storeu_pd(acc[2].as_mut_ptr().add(4), c12);
        _mm256_storeu_pd(acc[3].as_mut_ptr(), c03);
        _mm256_storeu_pd(acc[3].as_mut_ptr().add(4), c13);
    }
}

/// AVX-512F 16x8 0-FMA microkernel (`vmulpd` + `vaddpd`, ZERO FMA instructions).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn micro_16x8_avx512(
    a_panel: *const f64,
    b_panel: *const f64,
    kb: usize,
    acc: &mut [[f64; 16]; 8],
) {
    let mut c00 = _mm512_setzero_pd();
    let mut c10 = _mm512_setzero_pd();
    let mut c01 = _mm512_setzero_pd();
    let mut c11 = _mm512_setzero_pd();
    let mut c02 = _mm512_setzero_pd();
    let mut c12 = _mm512_setzero_pd();
    let mut c03 = _mm512_setzero_pd();
    let mut c13 = _mm512_setzero_pd();
    let mut c04 = _mm512_setzero_pd();
    let mut c14 = _mm512_setzero_pd();
    let mut c05 = _mm512_setzero_pd();
    let mut c15 = _mm512_setzero_pd();
    let mut c06 = _mm512_setzero_pd();
    let mut c16 = _mm512_setzero_pd();
    let mut c07 = _mm512_setzero_pd();
    let mut c17 = _mm512_setzero_pd();

    // SAFETY: `a_panel` has `16 * kb` elements (64-byte aligned), `b_panel` has `8 * kb` elements.
    unsafe {
        let mut ap = a_panel;
        let mut bp = b_panel;
        for _ in 0..kb {
            let a0 = _mm512_load_pd(ap);
            let a1 = _mm512_load_pd(ap.add(8));

            let b0 = _mm512_set1_pd(*bp);
            c00 = _mm512_add_pd(c00, _mm512_mul_pd(a0, b0));
            c10 = _mm512_add_pd(c10, _mm512_mul_pd(a1, b0));

            let b1 = _mm512_set1_pd(*bp.add(1));
            c01 = _mm512_add_pd(c01, _mm512_mul_pd(a0, b1));
            c11 = _mm512_add_pd(c11, _mm512_mul_pd(a1, b1));

            let b2 = _mm512_set1_pd(*bp.add(2));
            c02 = _mm512_add_pd(c02, _mm512_mul_pd(a0, b2));
            c12 = _mm512_add_pd(c12, _mm512_mul_pd(a1, b2));

            let b3 = _mm512_set1_pd(*bp.add(3));
            c03 = _mm512_add_pd(c03, _mm512_mul_pd(a0, b3));
            c13 = _mm512_add_pd(c13, _mm512_mul_pd(a1, b3));

            let b4 = _mm512_set1_pd(*bp.add(4));
            c04 = _mm512_add_pd(c04, _mm512_mul_pd(a0, b4));
            c14 = _mm512_add_pd(c14, _mm512_mul_pd(a1, b4));

            let b5 = _mm512_set1_pd(*bp.add(5));
            c05 = _mm512_add_pd(c05, _mm512_mul_pd(a0, b5));
            c15 = _mm512_add_pd(c15, _mm512_mul_pd(a1, b5));

            let b6 = _mm512_set1_pd(*bp.add(6));
            c06 = _mm512_add_pd(c06, _mm512_mul_pd(a0, b6));
            c16 = _mm512_add_pd(c16, _mm512_mul_pd(a1, b6));

            let b7 = _mm512_set1_pd(*bp.add(7));
            c07 = _mm512_add_pd(c07, _mm512_mul_pd(a0, b7));
            c17 = _mm512_add_pd(c17, _mm512_mul_pd(a1, b7));

            ap = ap.add(16);
            bp = bp.add(8);
        }
        _mm512_storeu_pd(acc[0].as_mut_ptr(), c00);
        _mm512_storeu_pd(acc[0].as_mut_ptr().add(8), c10);
        _mm512_storeu_pd(acc[1].as_mut_ptr(), c01);
        _mm512_storeu_pd(acc[1].as_mut_ptr().add(8), c11);
        _mm512_storeu_pd(acc[2].as_mut_ptr(), c02);
        _mm512_storeu_pd(acc[2].as_mut_ptr().add(8), c12);
        _mm512_storeu_pd(acc[3].as_mut_ptr(), c03);
        _mm512_storeu_pd(acc[3].as_mut_ptr().add(8), c13);
        _mm512_storeu_pd(acc[4].as_mut_ptr(), c04);
        _mm512_storeu_pd(acc[4].as_mut_ptr().add(8), c14);
        _mm512_storeu_pd(acc[5].as_mut_ptr(), c05);
        _mm512_storeu_pd(acc[5].as_mut_ptr().add(8), c15);
        _mm512_storeu_pd(acc[6].as_mut_ptr(), c06);
        _mm512_storeu_pd(acc[6].as_mut_ptr().add(8), c16);
        _mm512_storeu_pd(acc[7].as_mut_ptr(), c07);
        _mm512_storeu_pd(acc[7].as_mut_ptr().add(8), c17);
    }
}

/// Core L1-blocked `C -= A * B^T` driver over target columns `j_begin..j_end`.
///
/// For `StoreMode::Indexed` and `StoreMode::DenseLower`, only lower-triangular entries `i >= j`
/// are computed and written. For `StoreMode::DenseRect`, all `(i, j)` in `0..nrows x j_begin..j_end`
/// are computed and written.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_range_scalar(
    mode: StoreMode,
    nrows: usize,
    j_begin: usize,
    j_end: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    const MR: usize = 4;
    const NR: usize = 4;
    let lower = mode != StoreMode::DenseRect;
    let i_start = if lower { j_begin } else { 0 };
    if i_start >= nrows || j_begin >= j_end || k_len == 0 {
        return;
    }
    let mut pa = PackA([MaybeUninit::uninit(); MC * KC]);
    let mut pb = PackB([MaybeUninit::uninit(); 8 * KC]);

    let mut k0 = 0;
    while k0 < k_len {
        let kb = (k_len - k0).min(KC);
        let mut i0 = i_start;
        while i0 < nrows {
            let mb = (nrows - i0).min(MC);
            let j_limit = if lower { j_end.min(i0 + mb) } else { j_end };
            if j_limit > j_begin {
                // SAFETY: `i0 + mb <= nrows`, `k0 + kb <= k_len`.
                unsafe {
                    pack_a_panels::<MR>(
                        a_ptr.add(k0 * a_ld + i0),
                        a_ld,
                        mb,
                        kb,
                        pa.0.as_mut_ptr().cast::<f64>(),
                    );
                }
                let mut j0 = j_begin;
                while j0 < j_limit {
                    let nb = (j_limit - j0).min(NR);
                    // SAFETY: `j0 + nb <= j_end`, `k0 + kb <= k_len`.
                    unsafe {
                        pack_b_panel::<NR>(
                            b_ptr.add(k0 * b_ld + j0),
                            b_ld,
                            nb,
                            kb,
                            pb.0.as_mut_ptr().cast::<f64>(),
                        );
                    }
                    let mut r_off = 0;
                    let mut panel_off = 0;
                    while r_off < mb {
                        let r0 = i0 + r_off;
                        let rm = (mb - r_off).min(MR);
                        if !lower || r0 + rm > j0 {
                            let mut acc = [[0.0f64; MR]; NR];
                            // SAFETY: `pa` and `pb` hold the packed `MR x kb` and `NR x kb` strips.
                            unsafe {
                                micro_4x4_scalar(
                                    pa.0.as_ptr().cast::<f64>().add(panel_off),
                                    pb.0.as_ptr().cast::<f64>(),
                                    kb,
                                    &mut acc,
                                );
                                store_panel::<MR, NR>(
                                    mode, c_ptr, c_ld, row_idx, col_idx, r0, rm, j0, nb, &acc,
                                );
                            }
                        }
                        r_off += MR;
                        panel_off += kb * MR;
                    }
                    j0 += NR;
                }
            }
            i0 += MC;
        }
        k0 += KC;
    }
}

/// AVX2 version of [`gemm_nt_range_scalar`] (`MR = 8, NR = 4`, zero FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_range_avx2(
    mode: StoreMode,
    nrows: usize,
    j_begin: usize,
    j_end: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    const MR: usize = 8;
    const NR: usize = 4;
    let lower = mode != StoreMode::DenseRect;
    let i_start = if lower { j_begin } else { 0 };
    if i_start >= nrows || j_begin >= j_end || k_len == 0 {
        return;
    }
    let mut pa = PackA([MaybeUninit::uninit(); MC * KC]);
    let mut pb = PackB([MaybeUninit::uninit(); 8 * KC]);

    let mut k0 = 0;
    while k0 < k_len {
        let kb = (k_len - k0).min(KC);
        let mut i0 = i_start;
        while i0 < nrows {
            let mb = (nrows - i0).min(MC);
            let j_limit = if lower { j_end.min(i0 + mb) } else { j_end };
            if j_limit > j_begin {
                // SAFETY: `i0 + mb <= nrows`, `k0 + kb <= k_len`.
                unsafe {
                    pack_a_panels::<MR>(
                        a_ptr.add(k0 * a_ld + i0),
                        a_ld,
                        mb,
                        kb,
                        pa.0.as_mut_ptr().cast::<f64>(),
                    );
                }
                let mut j0 = j_begin;
                while j0 < j_limit {
                    let nb = (j_limit - j0).min(NR);
                    // SAFETY: `j0 + nb <= j_end`, `k0 + kb <= k_len`.
                    unsafe {
                        pack_b_panel::<NR>(
                            b_ptr.add(k0 * b_ld + j0),
                            b_ld,
                            nb,
                            kb,
                            pb.0.as_mut_ptr().cast::<f64>(),
                        );
                    }
                    let mut r_off = 0;
                    let mut panel_off = 0;
                    while r_off < mb {
                        let r0 = i0 + r_off;
                        let rm = (mb - r_off).min(MR);
                        if !lower || r0 + rm > j0 {
                            let mut acc = [[0.0f64; MR]; NR];
                            // SAFETY: `pa` and `pb` hold the packed `MR x kb` and `NR x kb` strips.
                            unsafe {
                                micro_8x4_avx2(
                                    pa.0.as_ptr().cast::<f64>().add(panel_off),
                                    pb.0.as_ptr().cast::<f64>(),
                                    kb,
                                    &mut acc,
                                );
                                store_panel::<MR, NR>(
                                    mode, c_ptr, c_ld, row_idx, col_idx, r0, rm, j0, nb, &acc,
                                );
                            }
                        }
                        r_off += MR;
                        panel_off += kb * MR;
                    }
                    j0 += NR;
                }
            }
            i0 += MC;
        }
        k0 += KC;
    }
}

/// AVX-512F version of [`gemm_nt_range_scalar`] (`MR = 16, NR = 8`, zero FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_range_avx512(
    mode: StoreMode,
    nrows: usize,
    j_begin: usize,
    j_end: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    const MR: usize = 16;
    const NR: usize = 8;
    let lower = mode != StoreMode::DenseRect;
    let i_start = if lower { j_begin } else { 0 };
    if i_start >= nrows || j_begin >= j_end || k_len == 0 {
        return;
    }
    let mut pa = PackA([MaybeUninit::uninit(); MC * KC]);
    let mut pb = PackB([MaybeUninit::uninit(); 8 * KC]);

    let mut k0 = 0;
    while k0 < k_len {
        let kb = (k_len - k0).min(KC);
        let mut i0 = i_start;
        while i0 < nrows {
            let mb = (nrows - i0).min(MC);
            let j_limit = if lower { j_end.min(i0 + mb) } else { j_end };
            if j_limit > j_begin {
                // SAFETY: `i0 + mb <= nrows`, `k0 + kb <= k_len`.
                unsafe {
                    pack_a_panels::<MR>(
                        a_ptr.add(k0 * a_ld + i0),
                        a_ld,
                        mb,
                        kb,
                        pa.0.as_mut_ptr().cast::<f64>(),
                    );
                }
                let mut j0 = j_begin;
                while j0 < j_limit {
                    let nb = (j_limit - j0).min(NR);
                    // SAFETY: `j0 + nb <= j_end`, `k0 + kb <= k_len`.
                    unsafe {
                        pack_b_panel::<NR>(
                            b_ptr.add(k0 * b_ld + j0),
                            b_ld,
                            nb,
                            kb,
                            pb.0.as_mut_ptr().cast::<f64>(),
                        );
                    }
                    let mut r_off = 0;
                    let mut panel_off = 0;
                    while r_off < mb {
                        let r0 = i0 + r_off;
                        let rm = (mb - r_off).min(MR);
                        if !lower || r0 + rm > j0 {
                            let mut acc = [[0.0f64; MR]; NR];
                            // SAFETY: `pa` and `pb` hold the packed `MR x kb` and `NR x kb` strips.
                            unsafe {
                                micro_16x8_avx512(
                                    pa.0.as_ptr().cast::<f64>().add(panel_off),
                                    pb.0.as_ptr().cast::<f64>(),
                                    kb,
                                    &mut acc,
                                );
                                store_panel::<MR, NR>(
                                    mode, c_ptr, c_ld, row_idx, col_idx, r0, rm, j0, nb, &acc,
                                );
                            }
                        }
                        r_off += MR;
                        panel_off += kb * MR;
                    }
                    j0 += NR;
                }
            }
            i0 += MC;
        }
        k0 += KC;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn gemm_nt_range_dispatch(
    mode: StoreMode,
    nrows: usize,
    j_begin: usize,
    j_end: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match simd_tier() {
            3 => {
                // SAFETY: `simd_tier() == 3` confirmed AVX-512F on this host.
                return unsafe {
                    gemm_nt_range_avx512(
                        mode, nrows, j_begin, j_end, k_len, c_ptr, c_ld, row_idx, col_idx, a_ptr,
                        a_ld, b_ptr, b_ld,
                    )
                };
            }
            2 => {
                // SAFETY: `simd_tier() == 2` confirmed AVX2 on this host.
                return unsafe {
                    gemm_nt_range_avx2(
                        mode, nrows, j_begin, j_end, k_len, c_ptr, c_ld, row_idx, col_idx, a_ptr,
                        a_ld, b_ptr, b_ld,
                    )
                };
            }
            _ => {}
        }
    }
    // SAFETY: per caller contract.
    unsafe {
        gemm_nt_range_scalar(
            mode, nrows, j_begin, j_end, k_len, c_ptr, c_ld, row_idx, col_idx, a_ptr, a_ld, b_ptr,
            b_ld,
        )
    }
}

/// Balance `0..ncols` into at most `n_chunks` column ranges weighted by lower-trapezoid height
/// `nrows - j` (or uniform when `lower == false`).
#[cfg(feature = "faer-parallel")]
fn balanced_col_bounds(nrows: usize, ncols: usize, chunks: usize, lower: bool) -> Vec<usize> {
    if chunks <= 1 || ncols <= 1 {
        return vec![0, ncols];
    }
    if !lower {
        let mut bounds = Vec::with_capacity(chunks + 1);
        bounds.push(0);
        for c in 1..chunks {
            let pos = (ncols * c) / chunks;
            if pos > *bounds.last().unwrap() && pos < ncols {
                bounds.push(pos);
            }
        }
        bounds.push(ncols);
        return bounds;
    }
    let total: f64 = (0..ncols).map(|j| nrows.saturating_sub(j) as f64).sum();
    let mut bounds = Vec::with_capacity(chunks + 1);
    bounds.push(0);
    let mut acc = 0.0;
    for j in 0..ncols {
        acc += nrows.saturating_sub(j) as f64;
        if acc >= total * bounds.len() as f64 / chunks as f64
            && bounds.len() < chunks
            && j + 1 < ncols
        {
            bounds.push(j + 1);
        }
    }
    bounds.push(ncols);
    bounds
}

/// Indexed lower-triangular SYRK update (`0-FMA`, bitwise identical across SSE2/AVX2/AVX-512F and
/// thread counts):
///
/// For `0 <= j < mid`, `j <= i < nrows`:
/// `C[col_idx[j] * c_ld + row_idx[i]] -= sum_{k=0..k_len} A[k * a_ld + i] * A[k * a_ld + j]`.
///
/// When `par_threads > 1` (must be called inside an active `spindle::with_lock` team), work is
/// partitioned across disjoint target columns via `spindle::for_each_raw`.
///
/// # Safety
/// - `a_ptr` must be valid for column-major `nrows x k_len` with stride `a_ld >= nrows`.
/// - `row_idx` must have length `>= nrows`; `col_idx` must have length `>= mid` with distinct
///   values so parallel column strips write disjoint target columns.
/// - Every `col_idx[j] * c_ld + row_idx[i]` (`0 <= j < mid`, `j <= i < nrows`) must be valid and
///   exclusively writable in `c_ptr`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn syrk_lower_indexed(
    nrows: usize,
    mid: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    row_idx: *const u32,
    col_idx: *const u32,
    a_ptr: *const f64,
    a_ld: usize,
    par_threads: usize,
) {
    if nrows == 0 || mid == 0 || k_len == 0 {
        return;
    }
    // Small descendant updates fit a single k block. Work directly on four
    // adjacent rows at a time instead of packing two mostly empty panels.
    // Each lane still sums in ascending k and subtracts from C exactly once.
    if k_len <= KC && nrows.saturating_mul(mid).saturating_mul(k_len) <= 2_048 {
        // SAFETY: the caller supplies the indexed triangle and the source
        // rectangle. Only full four-row groups use the unrolled path.
        unsafe {
            for j in 0..mid {
                let cj = c_ptr.add(*col_idx.add(j) as usize * c_ld);
                let mut i = j;
                while i + 4 <= nrows {
                    let mut sums = [0.0; 4];
                    for k in 0..k_len {
                        let column = a_ptr.add(k * a_ld);
                        let b = *column.add(j);
                        for (lane, sum) in sums.iter_mut().enumerate() {
                            *sum += *column.add(i + lane) * b;
                        }
                    }
                    for (lane, sum) in sums.into_iter().enumerate() {
                        *cj.add(*row_idx.add(i + lane) as usize) -= sum;
                    }
                    i += 4;
                }
                for r in i..nrows {
                    let mut sum = 0.0;
                    for k in 0..k_len {
                        let column = a_ptr.add(k * a_ld);
                        sum += *column.add(r) * *column.add(j);
                    }
                    *cj.add(*row_idx.add(r) as usize) -= sum;
                }
            }
        }
        return;
    }
    #[cfg(feature = "faer-parallel")]
    if par_threads > 1 && mid >= 8 && nrows.saturating_mul(mid).saturating_mul(k_len) > PAR_MIN_WORK
    {
        let bounds = balanced_col_bounds(nrows, mid, par_threads, true);
        let n_jobs = bounds.len() - 1;
        if n_jobs > 1 {
            let cs = SendPtr(c_ptr);
            let rs = SendConstPtr(row_idx);
            let ks = SendConstPtr(col_idx);
            let as_ = SendConstPtr(a_ptr);
            spindle::for_each_raw(n_jobs, |job| {
                let (j0, j1) = (bounds[job], bounds[job + 1]);
                // SAFETY: `col_idx` values are distinct, so column strips `j0..j1` write disjoint
                // columns of `C`.
                unsafe {
                    gemm_nt_range_dispatch(
                        StoreMode::Indexed,
                        nrows,
                        j0,
                        j1,
                        k_len,
                        cs.get(),
                        c_ld,
                        rs.get(),
                        ks.get(),
                        as_.get(),
                        a_ld,
                        as_.get(),
                        a_ld,
                    );
                }
            });
            return;
        }
    }
    let _ = par_threads;
    // SAFETY: per caller contract.
    unsafe {
        gemm_nt_range_dispatch(
            StoreMode::Indexed,
            nrows,
            0,
            mid,
            k_len,
            c_ptr,
            c_ld,
            row_idx,
            col_idx,
            a_ptr,
            a_ld,
            a_ptr,
            a_ld,
        );
    }
}

/// Dense lower-triangular SYRK update (`0-FMA`): `C -= A * A^T` on the lower triangle of `n x n`
/// `C` (column-major, stride `c_ld`), where `A` is `n x k_len` (column-major, stride `a_ld`).
#[allow(clippy::too_many_arguments)]
unsafe fn syrk_lower_dense(
    n: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    a_ptr: *const f64,
    a_ld: usize,
    par_threads: usize,
) {
    if n == 0 || k_len == 0 {
        return;
    }
    #[cfg(feature = "faer-parallel")]
    if par_threads > 1 && n >= 16 && n.saturating_mul(n).saturating_mul(k_len) > PAR_MIN_WORK {
        let bounds = balanced_col_bounds(n, n, par_threads, true);
        let n_jobs = bounds.len() - 1;
        if n_jobs > 1 {
            let cs = SendPtr(c_ptr);
            let as_ = SendConstPtr(a_ptr);
            spindle::for_each_raw(n_jobs, |job| {
                let (j0, j1) = (bounds[job], bounds[job + 1]);
                // SAFETY: disjoint columns `j0..j1` of `C`.
                unsafe {
                    gemm_nt_range_dispatch(
                        StoreMode::DenseLower,
                        n,
                        j0,
                        j1,
                        k_len,
                        cs.get(),
                        c_ld,
                        std::ptr::null(),
                        std::ptr::null(),
                        as_.get(),
                        a_ld,
                        as_.get(),
                        a_ld,
                    );
                }
            });
            return;
        }
    }
    let _ = par_threads;
    // SAFETY: per caller contract.
    unsafe {
        gemm_nt_range_dispatch(
            StoreMode::DenseLower,
            n,
            0,
            n,
            k_len,
            c_ptr,
            c_ld,
            std::ptr::null(),
            std::ptr::null(),
            a_ptr,
            a_ld,
            a_ptr,
            a_ld,
        );
    }
}

/// Dense rectangular GEMM update (`0-FMA`): `C -= A * B^T`, where `C` is `m x n` (`c_ld`),
/// `A` is `m x k_len` (`a_ld`), and `B` is `n x k_len` (`b_ld`), all column-major.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_sub_serial(
    m: usize,
    n: usize,
    k_len: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    if m == 0 || n == 0 || k_len == 0 {
        return;
    }
    // SAFETY: per caller contract.
    unsafe {
        gemm_nt_range_dispatch(
            StoreMode::DenseRect,
            m,
            0,
            n,
            k_len,
            c_ptr,
            c_ld,
            std::ptr::null(),
            std::ptr::null(),
            a_ptr,
            a_ld,
            b_ptr,
            b_ld,
        );
    }
}

/// Vectorized `y[0..len] *= alpha` and `y[0..len] -= alpha * x[0..len]` (`0-FMA`, bitwise
/// identical across SSE2, AVX2, and AVX-512F).
#[inline(always)]
unsafe fn scale_slice_body(y: *mut f64, len: usize, alpha: f64) {
    for i in 0..len {
        // SAFETY: caller guarantees `y[0..len]` is valid and exclusively writable.
        unsafe { *y.add(i) *= alpha };
    }
}

#[inline(always)]
unsafe fn axpy_sub_body(y: *mut f64, x: *const f64, len: usize, alpha: f64) {
    for i in 0..len {
        // SAFETY: caller guarantees `y[0..len]` and `x[0..len]` are valid and non-aliasing.
        unsafe { *y.add(i) -= alpha * *x.add(i) };
    }
}

/// Unblocked lower-triangular Cholesky `A = L L^T` in place on `n x n` column-major `a_ptr`
/// (stride `a_ld`). Returns `Err(j)` on the first non-positive or non-finite pivot.
#[inline(always)]
unsafe fn potrf_unblocked_body(a_ptr: *mut f64, a_ld: usize, n: usize) -> Result<(), usize> {
    for j in 0..n {
        // SAFETY: caller guarantees `a_ptr` holds column-major `n x n` with stride `a_ld`.
        unsafe {
            let col_j = a_ptr.add(j * a_ld);
            let diag = *col_j.add(j);
            if diag <= 0.0 || !diag.is_finite() {
                return Err(j);
            }
            let ljj = diag.sqrt();
            *col_j.add(j) = ljj;
            let rem = n - j - 1;
            if rem == 0 {
                continue;
            }
            let inv = 1.0 / ljj;
            let lj_sub = col_j.add(j + 1);
            scale_slice_body(lj_sub, rem, inv);
            for col in j + 1..n {
                let alpha = *col_j.add(col);
                let dst = a_ptr.add(col * a_ld + col);
                let src = col_j.add(col);
                axpy_sub_body(dst, src, n - col, alpha);
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn potrf_unblocked_avx2(a_ptr: *mut f64, a_ld: usize, n: usize) -> Result<(), usize> {
    // SAFETY: per caller contract.
    unsafe { potrf_unblocked_body(a_ptr, a_ld, n) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn potrf_unblocked_avx512(a_ptr: *mut f64, a_ld: usize, n: usize) -> Result<(), usize> {
    // SAFETY: per caller contract.
    unsafe { potrf_unblocked_body(a_ptr, a_ld, n) }
}

#[inline]
unsafe fn potrf_unblocked(a_ptr: *mut f64, a_ld: usize, n: usize) -> Result<(), usize> {
    #[cfg(target_arch = "x86_64")]
    if n >= 8 {
        match simd_tier() {
            3 => return unsafe { potrf_unblocked_avx512(a_ptr, a_ld, n) },
            2 => return unsafe { potrf_unblocked_avx2(a_ptr, a_ld, n) },
            _ => {}
        }
    }
    // SAFETY: per caller contract.
    unsafe { potrf_unblocked_body(a_ptr, a_ld, n) }
}

/// Unblocked right lower-transpose triangular solve `B = B * L^{-T}` in place on `m x n`
/// column-major `b_ptr` (`b_ld`), where `L` is `n x n` lower triangular (`l_ld`).
#[inline(always)]
unsafe fn trsm_unblocked_body(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
) {
    for k in 0..n {
        // SAFETY: caller guarantees `b_ptr` covers `m x n` (`b_ld`) and `l_ptr` covers `n x n` (`l_ld`).
        unsafe {
            let l_col = l_ptr.add(k * l_ld);
            let inv = 1.0 / *l_col.add(k);
            let bk = b_ptr.add(k * b_ld);
            scale_slice_body(bk, m, inv);
            for j in k + 1..n {
                let ljk = *l_col.add(j);
                if ljk != 0.0 {
                    let bj = b_ptr.add(j * b_ld);
                    axpy_sub_body(bj, bk, m, ljk);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn trsm_unblocked_avx2(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
) {
    // SAFETY: per caller contract.
    unsafe { trsm_unblocked_body(b_ptr, b_ld, m, n, l_ptr, l_ld) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn trsm_unblocked_avx512(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
) {
    // SAFETY: per caller contract.
    unsafe { trsm_unblocked_body(b_ptr, b_ld, m, n, l_ptr, l_ld) }
}

#[inline]
unsafe fn trsm_unblocked(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if m >= 8 {
        match simd_tier() {
            3 => return unsafe { trsm_unblocked_avx512(b_ptr, b_ld, m, n, l_ptr, l_ld) },
            2 => return unsafe { trsm_unblocked_avx2(b_ptr, b_ld, m, n, l_ptr, l_ld) },
            _ => {}
        }
    }
    // SAFETY: per caller contract.
    unsafe { trsm_unblocked_body(b_ptr, b_ld, m, n, l_ptr, l_ld) }
}

/// Serial blocked right lower-transpose triangular solve `B = B * L^{-T}` in place (`0-FMA`).
unsafe fn trsm_right_lower_trans_serial(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let mut j0 = 0;
    while j0 < n {
        let jb = (n - j0).min(NB);
        let j1 = j0 + jb;
        // SAFETY: all submatrices stay inside `m x n` (`b_ld`) and `n x n` (`l_ld`).
        unsafe {
            trsm_unblocked(
                b_ptr.add(j0 * b_ld),
                b_ld,
                m,
                jb,
                l_ptr.add(j0 * l_ld + j0),
                l_ld,
            );
            if j1 < n {
                gemm_nt_sub_serial(
                    m,
                    n - j1,
                    jb,
                    b_ptr.add(j1 * b_ld),
                    b_ld,
                    b_ptr.add(j0 * b_ld),
                    b_ld,
                    l_ptr.add(j0 * l_ld + j1),
                    l_ld,
                );
            }
        }
        j0 = j1;
    }
}

/// Blocked right lower-transpose triangular solve `B = B * L^{-T}` in place (`0-FMA`, bitwise
/// identical across SSE2/AVX2/AVX-512F and thread counts).
///
/// Equivalent to `solve_lower_triangular_in_place(L, B^T)` when `B` is stored column-major `m x n`
/// with stride `b_ld` and `L` is column-major `n x n` lower triangular with stride `l_ld`.
///
/// When `par_threads > 1` (called inside an active `spindle::with_lock` team), rows `0..m` are
/// partitioned into independent row strips via `spindle::for_each_raw`.
///
/// # Safety
/// - `b_ptr` must be valid and exclusively writable for column-major `m x n` (`b_ld >= m`).
/// - `l_ptr` must be valid and readable for column-major `n x n` (`l_ld >= n`), non-aliasing `b_ptr`.
pub(crate) unsafe fn trsm_right_lower_trans(
    b_ptr: *mut f64,
    b_ld: usize,
    m: usize,
    n: usize,
    l_ptr: *const f64,
    l_ld: usize,
    par_threads: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(feature = "faer-parallel")]
    if par_threads > 1 && m >= 32 && m.saturating_mul(n).saturating_mul(n) > PAR_MIN_WORK {
        let n_jobs = par_threads.min(m.div_ceil(16));
        if n_jobs > 1 {
            let bs = SendPtr(b_ptr);
            let ls = SendConstPtr(l_ptr);
            spindle::for_each_raw(n_jobs, |job| {
                let r0 = (m * job) / n_jobs;
                let r1 = (m * (job + 1)) / n_jobs;
                if r1 > r0 {
                    // SAFETY: each job writes disjoint rows `r0..r1` across all columns of `B`.
                    unsafe {
                        trsm_right_lower_trans_serial(
                            bs.get().add(r0),
                            b_ld,
                            r1 - r0,
                            n,
                            ls.get(),
                            l_ld,
                        );
                    }
                }
            });
            return;
        }
    }
    let _ = par_threads;
    // SAFETY: per caller contract.
    unsafe { trsm_right_lower_trans_serial(b_ptr, b_ld, m, n, l_ptr, l_ld) }
}

/// Blocked right-looking lower-triangular Cholesky `A = L L^T` in place (`0-FMA`, bitwise
/// identical across SSE2/AVX2/AVX-512F and thread counts).
///
/// `a_ptr` holds column-major `n x n` with stride `a_ld >= n` (only the lower triangle is read and
/// overwritten). Returns `Err(j)` on the first non-positive or non-finite pivot `0 <= j < n`.
///
/// # Safety
/// `a_ptr` must be valid and exclusively writable for column-major `n x n` with stride `a_ld >= n`.
pub(crate) unsafe fn potrf_lower(
    a_ptr: *mut f64,
    a_ld: usize,
    n: usize,
    par_threads: usize,
) -> Result<(), usize> {
    if n == 0 {
        return Ok(());
    }
    let mut j0 = 0;
    while j0 < n {
        let jb = (n - j0).min(NB);
        let j1 = j0 + jb;
        let rem = n - j1;
        // SAFETY: diagonal `jb x jb`, panel `rem x jb`, and trailing `rem x rem` blocks are
        // mutually disjoint and inside `n x n` (`a_ld`).
        unsafe {
            let a11 = a_ptr.add(j0 * a_ld + j0);
            potrf_unblocked(a11, a_ld, jb).map_err(|idx| j0 + idx)?;
            if rem > 0 {
                let a21 = a_ptr.add(j0 * a_ld + j1);
                trsm_right_lower_trans(a21, a_ld, rem, jb, a11, a_ld, par_threads);
                let a22 = a_ptr.add(j1 * a_ld + j1);
                syrk_lower_dense(rem, jb, a22, a_ld, a21, a_ld, par_threads);
            }
        }
        j0 = j1;
    }
    Ok(())
}

/// Left lower-triangular solve `L * X = X` in place (`0-FMA`), where `L` is `n x n` lower
/// triangular column-major (`l_ld`) and `X` is `n x nrhs` column-major (`x_ld`).
///
/// # Safety
/// `l_ptr` must cover `n x n` (`l_ld >= n`), `x_ptr` must cover `n x nrhs` (`x_ld >= n`) and not
/// alias `l_ptr`.
pub(crate) unsafe fn trsm_left_lower_in_place(
    l_ptr: *const f64,
    l_ld: usize,
    n: usize,
    x_ptr: *mut f64,
    x_ld: usize,
    nrhs: usize,
) {
    for r in 0..nrhs {
        // SAFETY: per caller contract.
        unsafe {
            let xr = x_ptr.add(r * x_ld);
            for j in 0..n {
                let col_l = l_ptr.add(j * l_ld);
                let xj = *xr.add(j) / *col_l.add(j);
                *xr.add(j) = xj;
                for i in j + 1..n {
                    *xr.add(i) -= *col_l.add(i) * xj;
                }
            }
        }
    }
}

/// Dense `C = A * B` (`0-FMA`), all column-major: `C` is `m x n` (`c_ld`), `A` is `m x k` (`a_ld`),
/// `B` is `k x n` (`b_ld`).
///
/// # Safety
/// `c_ptr`, `a_ptr`, `b_ptr` must cover their respective dimensions without `c_ptr` aliasing `a_ptr`
/// or `b_ptr`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_nn_replace(
    m: usize,
    n: usize,
    k: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    for j in 0..n {
        // SAFETY: per caller contract.
        unsafe {
            let cj = c_ptr.add(j * c_ld);
            for i in 0..m {
                *cj.add(i) = 0.0;
            }
            let bj = b_ptr.add(j * b_ld);
            for p in 0..k {
                let bpj = *bj.add(p);
                let ap = a_ptr.add(p * a_ld);
                for i in 0..m {
                    *cj.add(i) += *ap.add(i) * bpj;
                }
            }
        }
    }
}

/// Dense `C = A^T * B` (`0-FMA`), all column-major: `C` is `m x n` (`c_ld`), `A` is `k x m` (`a_ld`),
/// `B` is `k x n` (`b_ld`).
///
/// # Safety
/// `c_ptr`, `a_ptr`, `b_ptr` must cover their respective dimensions without `c_ptr` aliasing `a_ptr`
/// or `b_ptr`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_tn_replace(
    m: usize,
    n: usize,
    k: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    for j in 0..n {
        // SAFETY: per caller contract.
        unsafe {
            let cj = c_ptr.add(j * c_ld);
            let bj = b_ptr.add(j * b_ld);
            for i in 0..m {
                let ai = a_ptr.add(i * a_ld);
                let mut acc = 0.0;
                for p in 0..k {
                    acc += *ai.add(p) * *bj.add(p);
                }
                *cj.add(i) = acc;
            }
        }
    }
}

/// Dense `C = A * B^T` (`0-FMA`), all column-major: `C` is `m x n` (`c_ld`), `A` is `m x k` (`a_ld`),
/// `B` is `n x k` (`b_ld`).
///
/// # Safety
/// `c_ptr`, `a_ptr`, `b_ptr` must cover their respective dimensions without `c_ptr` aliasing `a_ptr`
/// or `b_ptr`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "faer-parallel", target_arch = "x86_64")),
    allow(dead_code)
)]
pub(crate) unsafe fn matmul_nt_replace(
    m: usize,
    n: usize,
    k: usize,
    c_ptr: *mut f64,
    c_ld: usize,
    a_ptr: *const f64,
    a_ld: usize,
    b_ptr: *const f64,
    b_ld: usize,
) {
    for j in 0..n {
        // SAFETY: per caller contract.
        unsafe {
            let cj = c_ptr.add(j * c_ld);
            for i in 0..m {
                *cj.add(i) = 0.0;
            }
        }
    }
    for p in 0..k {
        // SAFETY: per caller contract.
        unsafe {
            let ap = a_ptr.add(p * a_ld);
            let bp = b_ptr.add(p * b_ld);
            for j in 0..n {
                let bjp = *bp.add(j);
                let cj = c_ptr.add(j * c_ld);
                for i in 0..m {
                    *cj.add(i) += *ap.add(i) * bjp;
                }
            }
        }
    }
}

/// Serial 0-FMA supernodal Cholesky factorization using [`syrk_lower_indexed`], [`potrf_lower`],
/// and [`trsm_right_lower_trans`]. Works for both `u32` and `usize` symbolic factors, without
/// invoking `faer`'s `pulp::x86::V3` FMA paths.
#[allow(clippy::needless_range_loop)]
pub(crate) fn factor_supernodal_serial_0fma<I: faer::traits::Index>(
    symbolic: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<I>,
    perm_inv: Option<&[I]>,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
    l_out: &mut [f64],
) -> Result<(), usize> {
    let n = symbolic.nrows();
    let n_sup = symbolic.n_supernodes();
    let begin = symbolic.supernode_begin();
    let end = symbolic.supernode_end();
    let val_ptr = symbolic.col_ptr_for_val();
    assert_eq!(l_out.len(), symbolic.len_val());

    let mut super_of = vec![0usize; n];
    for s in 0..n_sup {
        super_of[begin[s].zx()..end[s].zx()].fill(s);
    }

    // Build descendant CSR lists per supernode.
    let mut desc_ptr = vec![0usize; n_sup + 1];
    for d in 0..n_sup {
        let mut last = usize::MAX;
        for &row in symbolic.supernode(d).pattern() {
            let s = super_of[row.zx()];
            if s != last {
                desc_ptr[s + 1] += 1;
                last = s;
            }
        }
    }
    for s in 0..n_sup {
        desc_ptr[s + 1] += desc_ptr[s];
    }
    let mut cursor = desc_ptr.clone();
    let mut desc = vec![0usize; desc_ptr[n_sup]];
    for d in 0..n_sup {
        let mut last = usize::MAX;
        for &row in symbolic.supernode(d).pattern() {
            let s = super_of[row.zx()];
            if s != last {
                desc[cursor[s]] = d;
                cursor[s] += 1;
                last = s;
            }
        }
    }

    // Scatter permuted lower-triangle entries into supernode blocks.
    l_out.fill(0.0);
    let mut g2l = vec![0u32; n];
    let mut row_map: Vec<u32> = Vec::new();
    let mut col_map: Vec<u32> = Vec::new();
    for i in 0..n {
        for k in row_ptr[i]..row_ptr[i + 1] {
            let j = col_idx[k];
            let (pi, pj) = match perm_inv {
                Some(inv) => (inv[i].zx(), inv[j].zx()),
                None => (i, j),
            };
            let (col, row) = (pi.min(pj), pi.max(pj));
            let s = super_of[col];
            let s_start = begin[s].zx();
            let s_end = end[s].zx();
            let s_ncols = s_end - s_start;
            let pat = symbolic.supernode(s).pattern();
            let s_nrows = s_ncols + pat.len();
            let local_col = col - s_start;
            let local_row = if row < s_end {
                row - s_start
            } else {
                let target = I::truncate(row);
                s_ncols + pat.binary_search(&target).expect("entry in pattern")
            };
            l_out[val_ptr[s].zx() + local_col * s_nrows + local_row] += values[k];
        }
    }

    let l_ptr = l_out.as_mut_ptr();
    for s in 0..n_sup {
        let s_start = begin[s].zx();
        let s_end = end[s].zx();
        let s_ncols = s_end - s_start;
        let s_pat = symbolic.supernode(s).pattern();
        let s_pat_len = s_pat.len();
        let s_nrows = s_ncols + s_pat_len;
        for (idx, &row) in s_pat.iter().enumerate() {
            g2l[row.zx()] = (idx + s_ncols) as u32;
        }
        // SAFETY: supernode `s` owns `[val_ptr[s]..val_ptr[s+1]]`, disjoint from finished descendants.
        let c_ptr = unsafe { l_ptr.add(val_ptr[s].zx()) };
        for &d in &desc[desc_ptr[s]..desc_ptr[s + 1]] {
            let d_pat = symbolic.supernode(d).pattern();
            let d_ncols = end[d].zx() - begin[d].zx();
            let d_nrows = d_ncols + d_pat.len();
            let off = d_pat.partition_point(|&row| row.zx() < s_start);
            let mid = d_pat[off..].partition_point(|&row| row.zx() < s_end);
            let nrows = d_pat.len() - off;
            if nrows == 0 || mid == 0 {
                continue;
            }
            row_map.clear();
            for &row in &d_pat[off..] {
                let r = row.zx();
                row_map.push(if r < s_end {
                    (r - s_start) as u32
                } else {
                    g2l[r]
                });
            }
            col_map.clear();
            col_map.extend_from_slice(&row_map[..mid]);
            // SAFETY: descendant `d < s` is finished and disjoint from `c_ptr`.
            unsafe {
                let a_ptr = l_ptr.add(val_ptr[d].zx() + d_ncols + off);
                syrk_lower_indexed(
                    nrows,
                    mid,
                    d_ncols,
                    c_ptr,
                    s_nrows,
                    row_map.as_ptr(),
                    col_map.as_ptr(),
                    a_ptr,
                    d_nrows,
                    1,
                );
            }
        }
        // SAFETY: `c_ptr` holds column-major `s_nrows x s_ncols`.
        unsafe {
            potrf_lower(c_ptr, s_nrows, s_ncols, 1).map_err(|idx| idx + s_start)?;
            if s_pat_len > 0 {
                trsm_right_lower_trans(
                    c_ptr.add(s_ncols),
                    s_nrows,
                    s_pat_len,
                    s_ncols,
                    c_ptr,
                    s_nrows,
                    1,
                );
            }
        }
    }
    Ok(())
}

/// Generic 1-RHS supernodal solve `L L^T x = x` in place (`0-FMA`), matching `faer_subtree`'s
/// `forward_supernode` / `backward_supernode` operation order bitwise for `usize`-indexed
/// `Symbolic::Wide` supernodal factors without invoking `faer::linalg`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn solve_supernodal_1rhs_generic<I: faer::traits::Index>(
    symbolic: &faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky<I>,
    values: &[f64],
    x: &mut [f64],
    tmp: &mut Vec<f64>,
) {
    const DIRECT_SCATTER_MAX: usize = 8;
    let nsup = symbolic.n_supernodes();
    let begin = symbolic.supernode_begin();
    let end = symbolic.supernode_end();
    let val_ptr = symbolic.col_ptr_for_val();
    for s in 0..nsup {
        let start = begin[s].zx();
        let size = end[s].zx() - start;
        let pat = symbolic.supernode(s).pattern();
        let pat_len = pat.len();
        let nrows = size + pat_len;
        let blk = &values[val_ptr[s].zx()..val_ptr[s + 1].zx()];
        if size <= DIRECT_SCATTER_MAX || pat_len == 0 {
            for j in 0..size {
                let col = &blk[j * nrows..(j + 1) * nrows];
                let xj = x[start + j] / col[j];
                x[start + j] = xj;
                for i in j + 1..size {
                    x[start + i] -= col[i] * xj;
                }
                for (&row, &lij) in pat.iter().zip(&col[size..nrows]) {
                    x[row.zx()] -= lij * xj;
                }
            }
            continue;
        }
        if tmp.len() < pat_len {
            tmp.resize(pat_len, 0.0);
        }
        let t = &mut tmp[..pat_len];
        for j in 0..size {
            let col = &blk[j * nrows..(j + 1) * nrows];
            let xj = x[start + j] / col[j];
            x[start + j] = xj;
            for i in j + 1..size {
                x[start + i] -= col[i] * xj;
            }
            let bot = &col[size..nrows];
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
        for (&row, &ti) in pat.iter().zip(t.iter()) {
            x[row.zx()] -= ti;
        }
    }
    for s in (0..nsup).rev() {
        let start = begin[s].zx();
        let size = end[s].zx() - start;
        let pat = symbolic.supernode(s).pattern();
        let pat_len = pat.len();
        let nrows = size + pat_len;
        let blk = &values[val_ptr[s].zx()..val_ptr[s + 1].zx()];
        if size <= DIRECT_SCATTER_MAX || pat_len == 0 {
            for j in (0..size).rev() {
                let col = &blk[j * nrows..(j + 1) * nrows];
                let mut acc = x[start + j];
                for (&row, &lij) in pat.iter().zip(&col[size..nrows]) {
                    acc -= lij * x[row.zx()];
                }
                for i in j + 1..size {
                    acc -= col[i] * x[start + i];
                }
                x[start + j] = acc / col[j];
            }
            continue;
        }
        if tmp.len() < pat_len {
            tmp.resize(pat_len, 0.0);
        }
        let t = &mut tmp[..pat_len];
        for (ti, &row) in t.iter_mut().zip(pat) {
            *ti = x[row.zx()];
        }
        for j in (0..size).rev() {
            let col = &blk[j * nrows..(j + 1) * nrows];
            let bot = &col[size..nrows];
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
            let mut sub_sum = 0.0;
            for i in j + 1..size {
                sub_sum += col[i] * x[start + i];
            }
            x[start + j] = (x[start + j] - bot_sum - sub_sum) / col[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_values(seed: u64, count: usize) -> Vec<f64> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn spd_lower(n: usize, seed: u64) -> Vec<f64> {
        let raw = det_values(seed, n * n);
        let mut a = vec![0.0; n * n];
        for j in 0..n {
            let mut off = 0.0;
            for i in j + 1..n {
                let v = raw[j * n + i] * 0.25;
                a[j * n + i] = v;
                a[i * n + j] = v;
                off += v.abs();
            }
            a[j * n + j] = off + (n as f64) * 0.5 + 2.0;
        }
        a
    }

    #[test]
    fn syrk_indexed_matches_scalar_reference_and_is_bitwise_across_simd_and_threads() {
        for &(nrows, mid, k_len) in &[
            (1, 1, 1),
            (4, 1, 64),
            (5, 1, 65),
            (16, 8, 16),
            (16, 8, 17),
            (7, 5, 13),
            (19, 11, 64),
            (37, 23, 71),
            (85, 49, 135),
        ] {
            let a_ld = nrows + 5;
            let a = det_values(101 + (nrows * 31 + mid * 7 + k_len) as u64, a_ld * k_len);
            let c_nrows = nrows + 13;
            let c_ncols = mid + 9;
            let c_init = det_values(777 + nrows as u64, c_nrows * c_ncols);
            // Non-contiguous strictly increasing scatter maps.
            let row_idx: Vec<u32> = (0..nrows).map(|i| (i + 3 + (i / 5)) as u32).collect();
            let col_idx: Vec<u32> = (0..mid).map(|j| (j + 1 + (j / 7)) as u32).collect();

            // Textbook scalar reference (no k-blocking).
            let mut c_ref = c_init.clone();
            for j in 0..mid {
                let cj = col_idx[j] as usize * c_nrows;
                for i in j..nrows {
                    let mut acc = 0.0;
                    for k in 0..k_len {
                        acc += a[k * a_ld + i] * a[k * a_ld + j];
                    }
                    c_ref[cj + row_idx[i] as usize] -= acc;
                }
            }

            // Scalar blocked kernel (KC = 64).
            let mut c_scalar = c_init.clone();
            unsafe {
                gemm_nt_range_scalar(
                    StoreMode::Indexed,
                    nrows,
                    0,
                    mid,
                    k_len,
                    c_scalar.as_mut_ptr(),
                    c_nrows,
                    row_idx.as_ptr(),
                    col_idx.as_ptr(),
                    a.as_ptr(),
                    a_ld,
                    a.as_ptr(),
                    a_ld,
                );
            }
            let scale = c_ref.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            let diff = c_ref
                .iter()
                .zip(&c_scalar)
                .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
            assert!(
                diff <= 1e-12 * scale,
                "syrk ({nrows},{mid},{k_len}) diff={diff:e}"
            );

            // Runtime dispatch must be bitwise identical to scalar KC=64.
            let mut c_disp = c_init.clone();
            unsafe {
                syrk_lower_indexed(
                    nrows,
                    mid,
                    k_len,
                    c_disp.as_mut_ptr(),
                    c_nrows,
                    row_idx.as_ptr(),
                    col_idx.as_ptr(),
                    a.as_ptr(),
                    a_ld,
                    1,
                );
            }
            assert_eq!(
                c_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                c_disp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "dispatch vs scalar ({nrows},{mid},{k_len})"
            );

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut c_avx2 = c_init.clone();
                unsafe {
                    gemm_nt_range_avx2(
                        StoreMode::Indexed,
                        nrows,
                        0,
                        mid,
                        k_len,
                        c_avx2.as_mut_ptr(),
                        c_nrows,
                        row_idx.as_ptr(),
                        col_idx.as_ptr(),
                        a.as_ptr(),
                        a_ld,
                        a.as_ptr(),
                        a_ld,
                    );
                }
                assert_eq!(
                    c_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    c_avx2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "avx2 vs scalar ({nrows},{mid},{k_len})"
                );
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut c_avx512 = c_init.clone();
                unsafe {
                    gemm_nt_range_avx512(
                        StoreMode::Indexed,
                        nrows,
                        0,
                        mid,
                        k_len,
                        c_avx512.as_mut_ptr(),
                        c_nrows,
                        row_idx.as_ptr(),
                        col_idx.as_ptr(),
                        a.as_ptr(),
                        a_ld,
                        a.as_ptr(),
                        a_ld,
                    );
                }
                assert_eq!(
                    c_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    c_avx512.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "avx512 vs scalar ({nrows},{mid},{k_len})"
                );
            }

            #[cfg(feature = "faer-parallel")]
            {
                let mut c_par = c_init.clone();
                spindle::with_lock(4, || unsafe {
                    syrk_lower_indexed(
                        nrows,
                        mid,
                        k_len,
                        c_par.as_mut_ptr(),
                        c_nrows,
                        row_idx.as_ptr(),
                        col_idx.as_ptr(),
                        a.as_ptr(),
                        a_ld,
                        4,
                    );
                });
                assert_eq!(
                    c_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    c_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "parallel vs scalar ({nrows},{mid},{k_len})"
                );
            }
        }
    }

    #[test]
    fn potrf_and_trsm_match_reference_and_are_bitwise_across_threads() {
        for &(n, m) in &[(1, 1), (7, 11), (32, 33), (75, 97)] {
            let a_orig = spd_lower(n, 42 + n as u64);
            let mut l = a_orig.clone();
            unsafe { potrf_lower(l.as_mut_ptr(), n, n, 1) }.unwrap();

            // Verify L * L^T == A in the lower triangle.
            let scale = a_orig.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
            let mut max_err = 0.0_f64;
            for j in 0..n {
                for i in j..n {
                    let mut sum = 0.0;
                    for k in 0..=j {
                        sum += l[k * n + i] * l[k * n + j];
                    }
                    max_err = max_err.max((sum - a_orig[j * n + i]).abs());
                }
            }
            assert!(max_err <= 1e-12 * scale, "potrf n={n} err={max_err:e}");

            // Verify non-positive pivot returns the exact failing column index.
            if n >= 5 {
                let mut bad = a_orig.clone();
                let fail_col = n - 2;
                bad[fail_col * n + fail_col] = -1.0;
                assert_eq!(
                    unsafe { potrf_lower(bad.as_mut_ptr(), n, n, 1) },
                    Err(fail_col)
                );
            }

            // Verify TRSM: X = B * L^{-T} => X * L^T == B.
            let b_orig = det_values(999 + (n * 17 + m) as u64, m * n);
            let mut x = b_orig.clone();
            unsafe { trsm_right_lower_trans(x.as_mut_ptr(), m, m, n, l.as_ptr(), n, 1) };
            let b_scale = b_orig.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
            let mut trsm_err = 0.0_f64;
            for j in 0..n {
                for i in 0..m {
                    let mut sum = 0.0;
                    for k in 0..=j {
                        sum += x[k * m + i] * l[k * n + j];
                    }
                    trsm_err = trsm_err.max((sum - b_orig[j * m + i]).abs());
                }
            }
            assert!(
                trsm_err <= 1e-11 * b_scale,
                "trsm ({m},{n}) err={trsm_err:e}"
            );

            #[cfg(feature = "faer-parallel")]
            {
                let mut l_par = a_orig.clone();
                let mut x_par = b_orig.clone();
                spindle::with_lock(4, || {
                    unsafe { potrf_lower(l_par.as_mut_ptr(), n, n, 4) }.unwrap();
                    unsafe {
                        trsm_right_lower_trans(x_par.as_mut_ptr(), m, m, n, l_par.as_ptr(), n, 4)
                    };
                });
                assert_eq!(
                    l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    l_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "potrf parallel vs serial ({n})"
                );
                assert_eq!(
                    x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "trsm parallel vs serial ({m},{n})"
                );
            }
        }
    }
}
