// MIT License — Full VRAM-Resident Semi-Implicit 2D Diffusion Wave Engine (HEC-RAS 7.0.2 FP64)
//
// Moves the entire 2D Diffusion Wave timestep into GPU VRAM alongside `agmg_plugin.cu`:
//   1. CSR subgrid HTABs (`cell_volume` & `face_area/perimeter/manning_n`)
//      with per-entity `u8` segment hints (`seg_hint`).
//   2. Exact 7.0.2 face hydraulics (`bed_limited_face_stage`, `cbrt(R)^2`, exact `dw_gradient`
//      CSR tangential stencil, native slope/radius floors).
//   3. Atomic-free cell-row matrix & target assembly (`d_upper_values`, `d_conductance_sum`, `d_target`).
//   4. Zero-H2D in-VRAM Frozen-P Galerkin refresh (with adaptive re-aggregation fallback).
//   5. 100% VRAM-resident Casulli inner volume-balance Newton loop:
//      - Fused atomic-free `dw_rows_spmv_reduce_kernel` (cell storage HTAB + diag update + full
//        symmetric `P*z` + deterministic block/device reduction downloading only 48 bytes/iter).
//      - O(N) in-VRAM diagonal-only refresh on inner iters > 0 (~0.46 ms at 500k cells).
//      - In-VRAM AGMG Krylov solve sharing `d_upper_values` / `d_rhs` / `d_delta` (zero PCIe copy).
//   6. Exact unclamped face discharge evaluation followed by bed-invert stage clamping.

#ifndef FU_GPU_AGMG_EXPORTS
#define FU_GPU_AGMG_EXPORTS
#endif
#include "agmg_plugin.h"
#include "agmg_internal.h"
#include "env_settings.h"
#include "krylov_check.h"
#include "step_audit.cuh"
#include "pg_host_cholesky.h"
#include "session_scheduler.h"

#include <cuda_runtime.h>
#include "cuda_device_scope.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

namespace {

thread_local std::string g_dw_last_error;

// Admission and placement of sessions (shared buffers on, or a device list set). A session
// reserves the estimate of the hierarchy it has not uploaded yet.
fu_sched::SessionScheduler g_sessions;

// The devices sessions are placed on, each with its VRAM cap (0 = the session's own). Empty: every
// session runs on the device its configuration names.
struct SessionDevice {
    int id;
    uint64_t max_vram_bytes;
};
std::mutex g_session_devices_mutex;
std::vector<SessionDevice> g_session_devices;

static void set_dw_error(std::string* slot, const std::string& msg) {
    g_dw_last_error = msg;
    if (slot) *slot = msg;
}

static int32_t dw_cuda_fail(std::string* slot, cudaError_t err, const char* expr, int line) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error at dw_vram_engine.cu:%d (%s): %s",
                  line, expr, cudaGetErrorString(err));
    set_dw_error(slot, buf);
    return FU_GPU_AGMG_ERR_CUDA;
}

#define DW_CUDA_TRY(slot_ptr, call)                                  \
    do {                                                             \
        cudaError_t err__ = (call);                                  \
        if (err__ != cudaSuccess) {                                  \
            return dw_cuda_fail((slot_ptr), err__, #call, __LINE__); \
        }                                                            \
    } while (0)

static constexpr double DEFAULT_MANNING_ENGLISH_SCALE = 0.6729843849755062; // 0.3048^(1/3)
static constexpr double DEFAULT_GRADIENT_ROOT_FLOOR = 1e-6;
static constexpr double DEFAULT_MIN_FACE_RADIUS_FT = 1e-6;
static constexpr double DEFAULT_RESIDUAL_AREA_FRACTION = 0.1;
static constexpr double MINIMUM_NORMAL_SLOPE = 1e-10;

// Deterministic reduction summary (56 bytes total, copied D2H once per Newton iteration).
// `max_res_depth` covers wet cells only (the native volume test); `max_res_depth_unmasked`
// covers every physical cell, wet or dry, with the same residual area.
struct DwReduceSummary {
    double max_vol_res;
    double max_res_depth;
    double max_correction;
    int32_t max_res_cell;
    int32_t max_corr_cell;
    int32_t nonfinite_flag;
    int32_t _pad0;
    double max_res_depth_unmasked;
};

// ============================================================================
// Per-step report summary: largest face Courant number and the theta-weighted boundary
// inflow / outflow volumes of the stage and normal-depth faces (copied D2H once per step).
struct DwReportSummary {
    double max_courant;
    int32_t max_courant_face;
    int32_t _pad0;
    double vol_in;
    double vol_out;
};

// Device Helpers: CSR HTAB Lookup & 7.0.2 Hydraulics
// ============================================================================

// The table and face-stage helpers below follow the Rust functions they name term by term. This
// file is compiled with `-fmad=false` and host FP contraction off, matching the CPU binary64
// arithmetic without multiply-add contraction. `test_dw_vram` holds the host form of the rules
// to vectors of the Rust engine.

// 0-FMA IEEE-754 binary64 cube root for positive hydraulic radius `x`.
// CUDA's inlined `cbrt(double)` emits `fma.rn.f64` even under `-fmad=false`; this helper uses
// Sun/fdlibm's bit-level seed (~5 bits), two Halley iterations (~45 bits), and a final exact-square
// Halley step (truncating `t` to 26 significand bits so `t * t` is exact in binary64, giving
// <= 0.67 ulp accuracy with strictly non-fused IEEE-754 RN operations).
__device__ __forceinline__ double cbrt_no_fma(double x) {
    if (!(x > 0.0) || isinf(x)) return x;
    double scale = 1.0;
    if (x < 0x1p-900) {
        x = __dmul_rn(x, 0x1p162);
        scale = 0x1p-54;
    } else if (x > 0x1p900) {
        x = __dmul_rn(x, 0x1p-162);
        scale = 0x1p54;
    }
    unsigned int hx = static_cast<unsigned int>(__double2hiint(x));
    hx = hx / 3u + 715094163u;  // 0x2a9f7893u
    double t = __hiloint2double(static_cast<int>(hx), 0);
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const double t3 = __dmul_rn(__dmul_rn(t, t), t);
        const double num = __dadd_rn(t3, __dadd_rn(x, x));
        const double den = __dadd_rn(__dadd_rn(t3, t3), x);
        t = __dmul_rn(t, __ddiv_rn(num, den));
    }
    // Truncate `t` to 26 significand bits (top 38 bits of IEEE-754 double) so `s = t * t` is exact.
    unsigned long long tbits = static_cast<unsigned long long>(__double_as_longlong(t));
    tbits = (tbits + 0x04000000ULL) & 0xfffffffff8000000ULL;
    t = __longlong_as_double(static_cast<long long>(tbits));
    const double s = __dmul_rn(t, t);
    const double r0 = __ddiv_rn(x, s);
    const double w = __dadd_rn(t, t);
    const double frac = __ddiv_rn(__dsub_rn(r0, t), __dadd_rn(w, r0));
    t = __dadd_rn(t, __dmul_rn(t, frac));
    return __dmul_rn(t, scale);
}

// Algebraic equivalent of `elev_lookup_hinted` (`crates/fast-unsteady-2d/src/htab.rs:262-303`)
// operating over CSR elevation knots.
__device__ __forceinline__ int csr_elev_lookup_hinted(const float* __restrict__ z_arr,
                                                       uint32_t base,
                                                       int len,
                                                       double elevation,
                                                       uint8_t* __restrict__ hint_ptr) {
    if (len == 0 || isnan(elevation)) {
        return 0;
    }
    int h = static_cast<int>(*hint_ptr);
    if (h == 0) {
        if (elevation <= static_cast<double>(z_arr[base])) {
            return 0;
        }
        if (len == 1 ||
            elevation <= static_cast<double>(z_arr[base + 1])) {
            *hint_ptr = 1u;
            return 1;
        }
    } else if (h < len) {
        double lo = static_cast<double>(z_arr[base + (h - 1)]);
        double hi = static_cast<double>(z_arr[base + h]);
        if (lo < elevation) {
            if (elevation <= hi) {
                return h;
            }
            if (h + 1 == len ||
                elevation <= static_cast<double>(z_arr[base + (h + 1)])) {
                int next = h + 1;
                if (next <= 255) *hint_ptr = static_cast<uint8_t>(next);
                return next;
            }
        } else {
            int prev = h - 1;
            if (prev == 0 ||
                static_cast<double>(z_arr[base + (prev - 1)]) < elevation) {
                *hint_ptr = static_cast<uint8_t>(prev);
                return prev;
            }
        }
    } else if (h == len &&
               static_cast<double>(z_arr[base + (len - 1)]) < elevation) {
        return len;
    }

    int lo = 0;
    int hi = len;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (static_cast<double>(z_arr[base + mid]) < elevation) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    *hint_ptr = static_cast<uint8_t>(lo < 255 ? lo : 255);
    return lo;
}

// Algebraic equivalent of `cell_storage_hinted` (`htab.rs:308-329`) with an explicit hint pointer.
__device__ __forceinline__ void eval_cell_storage_csr_hint(
    int cell,
    double surface_area,
    double elevation,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ z_arr,
    const float* __restrict__ v_arr,
    uint8_t* __restrict__ hint_ptr,
    double& out_volume,
    double& out_surface) {
    int len = static_cast<int>(offsets[cell + 1] - offsets[cell]);
    if (len == 0 || isnan(elevation)) {
        out_volume = 0.0;
        out_surface = 0.0;
        return;
    }
    const uint32_t gbase = offsets[cell];
    int upper = csr_elev_lookup_hinted(z_arr, gbase, len, elevation, hint_ptr);
    if (upper < 1) upper = 1;
    double low_z = static_cast<double>(z_arr[gbase + (upper - 1)]);
    double low_v = static_cast<double>(v_arr[gbase + (upper - 1)]);
    double slope;
    if (upper < len) {
        double high_z = static_cast<double>(z_arr[gbase + upper]);
        double high_v = static_cast<double>(v_arr[gbase + upper]);
        slope = (high_v - low_v) / (high_z - low_z);
    } else {
        slope = surface_area;
    }
    double z0 = static_cast<double>(z_arr[gbase]);
    double volume = (elevation <= z0) ? 0.0 : (low_v + (elevation - low_z) * slope);
    out_volume = volume;
    out_surface = slope;
}

// Algebraic equivalent of `cell_storage_hinted` (`htab.rs:308-329`).
__device__ __forceinline__ void eval_cell_storage_csr(
    int cell,
    double surface_area,
    double elevation,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ z_arr,
    const float* __restrict__ v_arr,
    uint8_t* __restrict__ hints,
    double& out_volume,
    double& out_surface) {
    eval_cell_storage_csr_hint(
        cell, surface_area, elevation, offsets, z_arr, v_arr,
        &hints[cell], out_volume, out_surface);
}

// The elevation at which a cell's own volume table gives its storage at `stage`
// (`CellBeds::table_stage`); `drop` is null until a breach has lowered a cell's bed.
__device__ __forceinline__ double dw_table_stage(const double* drop, int cell, double stage) {
    return drop ? stage + drop[cell] : stage;
}

__device__ __forceinline__ double hydraulic_radius_f32(float area, float perim) {
    return (perim > 0.0f) ? static_cast<double>(area / perim) : 0.0;
}

__device__ __forceinline__ double scaled_roughness(double raw_n, double manning_scale) {
    return static_cast<double>(static_cast<float>(raw_n * manning_scale));
}

// Algebraic equivalent of `face_section` (`htab.rs:366-427`) using CSR + u8 seg_hint, with an
// explicit hint pointer.
__device__ __forceinline__ void eval_face_section_csr_hint(
    int face,
    double length,
    double elevation,
    double manning_scale,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ z_arr,
    const float* __restrict__ a_arr,
    const float* __restrict__ p_arr,
    const float* __restrict__ n_arr,
    uint8_t* __restrict__ hint_ptr,
    double& out_area,
    double& out_manning_n,
    double& out_radius) {
    int len = static_cast<int>(offsets[face + 1] - offsets[face]);
    if (len == 0 || isnan(elevation)) {
        out_area = 0.0;
        out_manning_n = 0.0;
        out_radius = 0.0;
        return;
    }
    const uint32_t gbase = offsets[face];
    float z0 = z_arr[gbase];
    if (elevation <= static_cast<double>(z0)) {
        float a0 = a_arr[gbase];
        float p0 = p_arr[gbase];
        float n0 = n_arr[gbase];
        out_area = static_cast<double>(a0);
        out_manning_n = scaled_roughness(static_cast<double>(n0), manning_scale);
        out_radius = hydraulic_radius_f32(a0, p0);
        return;
    }
    int upper = csr_elev_lookup_hinted(z_arr, gbase, len, elevation, hint_ptr);
    int lo_idx = (upper > 0) ? (upper - 1) : 0;
    float lz = z_arr[gbase + lo_idx];
    float la = a_arr[gbase + lo_idx];
    float lp = p_arr[gbase + lo_idx];
    float ln = n_arr[gbase + lo_idx];
    double low_z = static_cast<double>(lz);
    double low_a = static_cast<double>(la);
    double low_r = hydraulic_radius_f32(la, lp);
    if (upper < len) {
        float hz = z_arr[gbase + upper];
        float ha = a_arr[gbase + upper];
        float hp = p_arr[gbase + upper];
        float hn = n_arr[gbase + upper];
        double high_z = static_cast<double>(hz);
        double high_a = static_cast<double>(ha);
        double frac = (high_z - elevation) / (low_z - high_z);
        double high_r = hydraulic_radius_f32(ha, hp);
        double lower_n = scaled_roughness(static_cast<double>(ln), manning_scale);
        double upper_n = scaled_roughness(static_cast<double>(hn), manning_scale);
        out_area = high_a + (high_a - low_a) * frac;
        out_manning_n = upper_n + (upper_n - lower_n) * frac;
        out_radius = high_r + (high_r - low_r) * frac;
        return;
    }
    double depth_above = elevation - low_z;
    double area = low_a + depth_above * length;
    double radius = (low_r > 0.0) ? (low_r * area / low_a) : depth_above;
    out_area = area;
    out_manning_n = scaled_roughness(static_cast<double>(ln), manning_scale);
    out_radius = radius;
}

// Algebraic equivalent of `face_section` (`htab.rs:366-427`) using CSR + u8 seg_hint.
__device__ __forceinline__ void eval_face_section_csr(
    int face,
    double length,
    double elevation,
    double manning_scale,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ z_arr,
    const float* __restrict__ a_arr,
    const float* __restrict__ p_arr,
    const float* __restrict__ n_arr,
    uint8_t* __restrict__ hints,
    double& out_area,
    double& out_manning_n,
    double& out_radius) {
    eval_face_section_csr_hint(
        face, length, elevation, manning_scale, offsets, z_arr, a_arr, p_arr,
        n_arr, &hints[face], out_area, out_manning_n, out_radius);
}

// `forcing::face_stage_over_step`: the bed-limited water surface of a face from the higher and the
// lower water beside it, the bed under the higher water and the step down to the other bed.
__device__ __forceinline__ double face_stage_over_step(double upper,
                                                       double lower,
                                                       double inv_hi,
                                                       double bed_diff,
                                                       double face_inv) {
    double depth = upper - inv_hi;
    double transition = bed_diff + bed_diff;
    if (bed_diff <= 0.0 || upper <= face_inv || depth >= transition) {
        return upper;
    }
    double base = fmax(face_inv, lower);
    double base_depth = base - inv_hi;
    double limited = base + (depth * depth - base_depth * base_depth) / transition;
    double interp = (depth > bed_diff)
        ? (((transition - depth) * limited + (depth - bed_diff) * upper) / bed_diff)
        : limited;
    return fmin(upper, interp);
}

// Exact equivalent of `CellBeds::interior_face_stage` (`cell_beds.rs`): the depth counts from the
// bed as it stands (`inv`), the step to the other cell between the cells' own beds (`own`).
__device__ __forceinline__ double interior_face_stage_702(double sa,
                                                          double sb,
                                                          double inv_a,
                                                          double inv_b,
                                                          double own_a,
                                                          double own_b,
                                                          double face_inv) {
    if (sa == sb) {
        return sa;
    }
    double upper, lower, inv_hi, bed_diff;
    if (sa >= sb) {
        upper = sa; lower = sb; inv_hi = inv_a; bed_diff = own_a - own_b;
    } else {
        upper = sb; lower = sa; inv_hi = inv_b; bed_diff = own_b - own_a;
    }
    return face_stage_over_step(upper, lower, inv_hi, bed_diff, face_inv);
}

// Deterministic (val, cell) max merge matching `dw.rs:188-196`.
__device__ __forceinline__ void merge_max_cell_dev(double& val_a, int32_t& cell_a,
                                                   double val_b, int32_t cell_b) {
    if (cell_b < 0) return;
    if (cell_a < 0 || val_b > val_a || (val_b == val_a && cell_b < cell_a)) {
        val_a = val_b;
        cell_a = cell_b;
    }
}

// ============================================================================
// CUDA Physics Kernels
// ============================================================================

__global__ void dw_forcing_stage1_kernel(
    int num_faces,
    double manning_scale,
    double min_face_radius_ft,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const float* __restrict__ face_length,
    const float* __restrict__ face_min_elev,
    const double* __restrict__ face_inv_dist,
    const uint8_t* __restrict__ face_is_boundary,
    const float* cell_min_elev,
    const float* cell_own_bed,
    const double* __restrict__ stage,
    const uint32_t* __restrict__ fhtab_offsets,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    uint8_t* __restrict__ face_seg_hints,
    double* __restrict__ face_normal_grad,
    double* __restrict__ face_conveyance,
    double* __restrict__ face_corr_conv,
    double* __restrict__ face_bc_val,
    double* __restrict__ face_override_k,
    uint8_t* __restrict__ face_type_step,
    double* __restrict__ face_flow_area,
    uint8_t* __restrict__ face_is_nd) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;

    face_normal_grad[f] = 0.0;
    face_conveyance[f] = 0.0;
    face_corr_conv[f] = 0.0;
    face_bc_val[f] = 0.0;
    face_override_k[f] = -1.0;
    face_flow_area[f] = 0.0;
    face_is_nd[f] = 0u;

    if (face_is_boundary[f] != 0u) {
        face_type_step[f] = FU_GPU_DW_FACE_CLOSED;
        return;
    }

    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    double sa = __ldg(&stage[a]);
    double sb = __ldg(&stage[b]);
    double inv_a = static_cast<double>(__ldg(&cell_min_elev[a]));
    double inv_b = static_cast<double>(__ldg(&cell_min_elev[b]));
    double finv = static_cast<double>(face_min_elev[f]);
    double own_a = static_cast<double>(__ldg(&cell_own_bed[a]));
    double own_b = static_cast<double>(__ldg(&cell_own_bed[b]));
    double fstage = interior_face_stage_702(sa, sb, inv_a, inv_b, own_a, own_b, finv);

    double area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_csr(
        f, static_cast<double>(face_length[f]), fstage, manning_scale,
        fhtab_offsets, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);

    face_flow_area[f] = area;
    if (radius > min_face_radius_ft) {
        double c = cbrt_no_fma(radius);
        double r23 = c * c;
        double conv = (area <= 0.0 || manning_n <= 0.0) ? 0.0 : ((r23 / manning_n) * area);
        face_normal_grad[f] = (sb - sa) * face_inv_dist[f];
        face_conveyance[f] = conv;
        face_type_step[f] = FU_GPU_DW_FACE_INTERIOR;
    } else {
        face_type_step[f] = FU_GPU_DW_FACE_CLOSED;
    }
}

// ============================================================================
// Same-mesh structures: a crest a breach has cut, the beds it has lowered, and the flows of gates,
// culverts, piping breaches and weir equations. The laws themselves run on the host
// (`same_mesh_link.rs`); the device takes sections, beds and held flows. None of these kernels
// runs in a session without a structure.
// ============================================================================

// Stage 1 forcing again for the faces a structure changes: beside a lowered bed (own table), cut by
// a breach (the table given with the face), or prescribed by a weir equation (closed until its
// flow is set). `forcing.rs::update_with_ramp`, the loop after the face blocks.
__global__ void dw_section_faces_kernel(int count,
                                        const int32_t* __restrict__ section_face,
                                        const uint8_t* __restrict__ section_kind,
                                        const uint32_t* __restrict__ cut_offsets,
                                        const float* __restrict__ cut_z,
                                        const float* __restrict__ cut_a,
                                        const float* __restrict__ cut_p,
                                        const float* __restrict__ cut_n,
                                        double manning_scale,
                                        double min_face_radius_ft,
                                        const int32_t* __restrict__ face_cell_a,
                                        const int32_t* __restrict__ face_cell_b,
                                        const float* __restrict__ face_length,
                                        const float* __restrict__ face_min_elev,
                                        const double* __restrict__ face_inv_dist,
                                        const float* bed,
                                        const double* cell_drop,
                                        const float* start_bed,
                                        const float* own_bed,
                                        const double* __restrict__ stage,
                                        const uint32_t* __restrict__ fhtab_offsets,
                                        const float* __restrict__ fhtab_z,
                                        const float* __restrict__ fhtab_a,
                                        const float* __restrict__ fhtab_p,
                                        const float* __restrict__ fhtab_n,
                                        double* __restrict__ face_normal_grad,
                                        double* __restrict__ face_conveyance,
                                        uint8_t* __restrict__ face_type_step,
                                        double* __restrict__ face_flow_area) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const int32_t f = section_face[k];
    face_normal_grad[f] = 0.0;
    face_conveyance[f] = 0.0;
    face_type_step[f] = FU_GPU_DW_FACE_CLOSED;
    if (section_kind[k] == FU_GPU_DW_SECTION_PRESCRIBED) {
        face_flow_area[f] = 0.0;
        return;
    }
    const bool cut = section_kind[k] == FU_GPU_DW_SECTION_CUT;
    const int32_t a = face_cell_a[f];
    const int32_t b = face_cell_b[f];
    const double sa = stage[a];
    const double sb = stage[b];
    const double invert = static_cast<double>(cut ? cut_z[cut_offsets[k]] : face_min_elev[f]);
    double face_stage = sa;
    if (sa != sb) {
        // The depth counts from the bed as it stands, the step to the other cell between the
        // cells' own beds (`CellBeds::interior_face_stage`).
        const int32_t high = sa > sb ? a : b;
        const int32_t low = sa > sb ? b : a;
        const double bed_high = static_cast<double>(bed[high]);
        const double bed_low = static_cast<double>(bed[low]);
        // A breach lowers a bed by `cell_drop`; a crest did so before the start, from `own_bed`
        // to `start_bed` (`own_bed` is null where none did).
        const auto own = [&](int32_t cell, double level) {
            if (cell_drop) level += cell_drop[cell];
            if (own_bed) {
                level += static_cast<double>(own_bed[cell]) - static_cast<double>(start_bed[cell]);
            }
            return level;
        };
        const double own_high = own(high, bed_high);
        const double own_low = own(low, bed_low);
        face_stage = face_stage_over_step(stage[high], stage[low], bed_high, own_high - own_low,
                                          invert);
    }
    double area = 0.0, manning_n = 0.0, radius = 0.0;
    uint8_t hint = 0u;
    const double length = static_cast<double>(face_length[f]);
    if (cut) {
        eval_face_section_csr_hint(k, length, face_stage, manning_scale, cut_offsets, cut_z, cut_a,
                                   cut_p, cut_n, &hint, area, manning_n, radius);
    } else {
        eval_face_section_csr_hint(f, length, face_stage, manning_scale, fhtab_offsets, fhtab_z,
                                   fhtab_a, fhtab_p, fhtab_n, &hint, area, manning_n, radius);
    }
    face_flow_area[f] = area;
    if (radius > min_face_radius_ft) {
        const double c = cbrt_no_fma(radius);
        const double r23 = c * c;
        face_normal_grad[f] = (sb - sa) * face_inv_dist[f];
        face_conveyance[f] =
            (area <= 0.0 || manning_n <= 0.0) ? 0.0 : ((r23 / manning_n) * area);
        face_type_step[f] = FU_GPU_DW_FACE_INTERIOR;
    }
}

__global__ void dw_lower_beds_kernel(int count,
                                     const int32_t* __restrict__ cells,
                                     const float* __restrict__ levels,
                                     const double* __restrict__ drops,
                                     float* __restrict__ bed,
                                     double* __restrict__ cell_drop) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        bed[cells[k]] = levels[k];
        cell_drop[cells[k]] = drops[k];
    }
}

__global__ void dw_face_areas_kernel(int count,
                                     const int32_t* __restrict__ faces,
                                     const double* __restrict__ areas,
                                     double* __restrict__ face_flow_area) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) face_flow_area[faces[k]] = areas[k];
}

// The transfers held in the outer iteration in progress, and the cells they touch. Each cell sums
// its transfers in opening order, so the result does not depend on thread timing.
struct DwLinkView {
    int count;
    int cells;
    // `_pad` is 1 on the first transfer of each replaced face, and `next` chains the others.
    const FuGpuDwTransfer* xfer;
    const int32_t* next;
    const int32_t* cell;
    const int32_t* offsets;
    // Twice the transfer index, plus one where the cell is the transfer's cell_b.
    const int32_t* entries;
    double* added;  // flow the full-mesh target carries
    double* held;   // flow the local grid carries
    double* delta;  // volume change in progress, ft^3
};

__device__ __forceinline__ double dw_link_flow(const FuGpuDwTransfer& t, const double* stage) {
    return t.flow + t.slope_a * (stage[t.cell_a] - t.entry_a) +
           t.slope_b * (stage[t.cell_b] - t.entry_b);
}

__device__ __forceinline__ double dw_link_cell_sum(const DwLinkView& v, int k) {
    double sum = 0.0;
    for (int e = v.offsets[k]; e < v.offsets[k + 1]; ++e) {
        const double d = v.delta[v.entries[e] >> 1];
        sum += (v.entries[e] & 1) ? d : -d;
    }
    return sum;
}

// Step start: a replaced face carries its prescribed flow, which the assembly takes as a flux.
__global__ void dw_link_start_kernel(DwLinkView v, uint8_t* __restrict__ face_type_step,
                                     double* __restrict__ face_bc_val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.count) return;
    v.added[i] = 0.0;
    if (v.xfer[i].face < 0 || v.xfer[i]._pad == 0) return;
    double total = 0.0;
    for (int t = i; t >= 0; t = v.next[t]) total += v.xfer[t].flow;
    v.added[i] = total;
    face_type_step[v.xfer[i].face] = FU_GPU_DW_FACE_FLUX;
    face_bc_val[v.xfer[i].face] = total;
}

// `dw.rs::apply_transfers`: the held flow taken to `stage` with its tangent.
__global__ void dw_link_flow_kernel(DwLinkView v, double dt, const double* __restrict__ stage,
                                    double* __restrict__ face_bc_val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.count) return;
    const FuGpuDwTransfer& x = v.xfer[i];
    double flow = 0.0;
    if (x.face < 0) {
        flow = dw_link_flow(x, stage);
    } else if (x._pad != 0) {
        for (int t = i; t >= 0; t = v.next[t]) flow += dw_link_flow(v.xfer[t], stage);
        face_bc_val[x.face] = flow;
    }
    v.delta[i] = dt * (flow - v.added[i]);
    v.added[i] = flow;
}

__global__ void dw_link_target_kernel(DwLinkView v, double* __restrict__ target) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < v.cells) target[v.cell[k]] += dw_link_cell_sum(v, k);
}

// The transfer slopes join the diagonal after the row pass; the pressure product does not read them.
__global__ void dw_link_diagonal_kernel(DwLinkView v, double dt,
                                        const int32_t* __restrict__ upper_row_ptr,
                                        double* __restrict__ upper_values) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= v.cells) return;
    double& diagonal = upper_values[upper_row_ptr[v.cell[k]]];
    for (int e = v.offsets[k]; e < v.offsets[k + 1]; ++e) {
        const FuGpuDwTransfer& x = v.xfer[v.entries[e] >> 1];
        diagonal += (v.entries[e] & 1) ? -(dt * x.slope_b) : dt * x.slope_a;
    }
}

// The local grid takes the held flows without a tangent (`dw_partial.rs`): the flux of a replaced
// face, and for the others their volume on top of each cell's balance.
__global__ void dw_link_hold_kernel(DwLinkView v, double dt, double* __restrict__ face_bc_val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v.count) return;
    const FuGpuDwTransfer& x = v.xfer[i];
    v.delta[i] = dt * (x.flow - v.held[i]);
    v.held[i] = x.flow;
    if (x.face >= 0 && x._pad != 0) {
        double flow = 0.0;
        for (int t = i; t >= 0; t = v.next[t]) flow += v.xfer[t].flow;
        face_bc_val[x.face] = flow;
    }
}

__global__ void dw_link_volume_kernel(DwLinkView v, double dt, double* __restrict__ volume) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= v.cells) return;
    double sum = 0.0;
    for (int e = v.offsets[k]; e < v.offsets[k + 1]; ++e) {
        const FuGpuDwTransfer& x = v.xfer[v.entries[e] >> 1];
        if (x.face >= 0) continue;
        const double moved = dt * x.flow;
        sum += (v.entries[e] & 1) ? moved : -moved;
    }
    volume[v.cell[k]] = sum;
}

// The change of the held flows, on the rows of the local grid in use.
__global__ void dw_link_local_kernel(DwLinkView v, const uint8_t* __restrict__ levels,
                                     const int32_t* __restrict__ pos,
                                     double* __restrict__ pg_target,
                                     double* __restrict__ pg_rhs) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= v.cells || levels[v.cell[k]] == 0xFFu) return;
    const double change = dw_link_cell_sum(v, k);
    pg_target[pos[v.cell[k]]] += change;
    pg_rhs[pos[v.cell[k]]] += change;
}

__global__ void dw_link_gather_kernel(int cells, const int32_t* __restrict__ cell_idx,
                                      const double* __restrict__ stage,
                                      double* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) out[i] = stage[cell_idx[i]];
}

__global__ void dw_apply_stage_bc_kernel(
    int count,
    int num_cells,
    double manning_scale,
    double min_face_radius_ft,
    const FuGpuDwStageBc* __restrict__ bcs,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int8_t* __restrict__ face_boundary_sign,
    const float* __restrict__ face_length,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ stage,
    const uint32_t* __restrict__ fhtab_offsets,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    uint8_t* __restrict__ face_seg_hints,
    double* __restrict__ face_normal_grad,
    double* __restrict__ face_conveyance,
    double* __restrict__ face_corr_conv,
    double* __restrict__ face_bc_val,
    double* __restrict__ face_override_k,
    uint8_t* __restrict__ face_type_step,
    double* __restrict__ face_flow_area) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    FuGpuDwStageBc bc = bcs[idx];
    int f = bc.face;
    face_type_step[f] = FU_GPU_DW_FACE_STAGE;
    face_bc_val[f] = bc.elevation;
    face_override_k[f] = bc.override_conductance;

    if (bc.override_conductance >= 0.0) {
        face_conveyance[f] = bc.override_conductance;
        face_corr_conv[f] = bc.override_conductance;
        return;
    }

    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    int32_t cell = (a < num_cells) ? a : b;
    double sign = static_cast<double>(face_boundary_sign[f]);

    double area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_csr(
        f, static_cast<double>(face_length[f]), bc.elevation, manning_scale,
        fhtab_offsets, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);
    face_flow_area[f] = area;

    if (radius > min_face_radius_ft) {
        double c = cbrt_no_fma(radius);
        double r23 = c * c;
        double conv = (area <= 0.0 || manning_n <= 0.0) ? 0.0 : ((r23 / manning_n) * area);
        double corr = (conv > 0.0) ? ((r23 * area) / manning_n) : 0.0;
        face_normal_grad[f] = sign * ((bc.elevation - stage[cell]) * face_inv_dist[f]);
        face_conveyance[f] = conv;
        face_corr_conv[f] = corr;
    } else {
        face_conveyance[f] = 0.0;
        face_corr_conv[f] = 0.0;
    }
}

__global__ void dw_apply_flux_bc_kernel(
    int count,
    int num_cells,
    const FuGpuDwFluxBc* __restrict__ bcs,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const float* __restrict__ face_min_elev,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ stage,
    double* __restrict__ face_normal_grad,
    double* __restrict__ face_bc_val,
    uint8_t* __restrict__ face_type_step,
    double* __restrict__ face_flow_area) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    FuGpuDwFluxBc bc = bcs[idx];
    int f = bc.face;
    face_type_step[f] = FU_GPU_DW_FACE_FLUX;
    face_bc_val[f] = bc.discharge;
    face_flow_area[f] = bc.face_area;

    double invert = static_cast<double>(face_min_elev[f]);
    if (isfinite(bc.face_stage) && bc.face_stage > invert) {
        int32_t a = face_cell_a[f];
        int32_t b = face_cell_b[f];
        bool a_phys = (a < num_cells);
        double cell_stage = stage[a_phys ? a : b];
        double ghost = fmax(cell_stage, invert);
        double za = a_phys ? cell_stage : ghost;
        double zb = a_phys ? ghost : cell_stage;
        face_normal_grad[f] = (zb - za) * face_inv_dist[f];
    }
}

__global__ void dw_apply_nd_bc_kernel(
    int count,
    int num_cells,
    double manning_scale,
    const FuGpuDwNormalDepthBc* __restrict__ bcs,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int8_t* __restrict__ face_boundary_sign,
    const float* __restrict__ face_length,
    const double* __restrict__ stage,
    const uint32_t* __restrict__ fhtab_offsets,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    uint8_t* __restrict__ face_seg_hints,
    double* __restrict__ face_bc_val,
    uint8_t* __restrict__ face_type_step,
    double* __restrict__ face_flow_area,
    uint8_t* __restrict__ face_is_nd,
    double min_face_radius_ft,
    double* __restrict__ face_nd_report) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    FuGpuDwNormalDepthBc bc = bcs[idx];
    int f = bc.face;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    int32_t cell = (a < num_cells) ? a : b;
    double sign = static_cast<double>(face_boundary_sign[f]);

    double area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_csr(
        f, static_cast<double>(face_length[f]), stage[cell], manning_scale,
        fhtab_offsets, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);

    double conv = 0.0;
    if (area > 0.0 && radius > 0.0 && manning_n > 0.0) {
        double c = cbrt_no_fma(radius);
        conv = ((c * c) / manning_n) * area;
    }
    double discharge = (bc.energy_slope > MINIMUM_NORMAL_SLOPE)
        ? (sign * (conv * bc.energy_slope / sqrt(bc.energy_slope)))
        : 0.0;
    face_type_step[f] = FU_GPU_DW_FACE_FLUX;
    face_bc_val[f] = discharge;
    face_flow_area[f] = area;
    face_is_nd[f] = 1u;
    if (face_nd_report) {
        // The flow the host output reports on a normal-depth face (its velocity numerator): the
        // slope over its root taken first, and zero below the face radius or slope floors.
        face_nd_report[f] = (radius > min_face_radius_ft && bc.energy_slope >= MINIMUM_NORMAL_SLOPE)
            ? (sign * (conv * (bc.energy_slope / sqrt(bc.energy_slope))))
            : 0.0;
    }
}

// Apply the host bridge controller at the same point as FaceForcing::update_with_ramp,
// before either the pressure factor or the implicit face weight is formed.
__global__ void dw_bridge_drag(int32_t count, const FuGpuDwBridge* drag,
                               const uint8_t* kind, double* conveyance) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int f = drag[i].face;
    if (kind[f] == FU_GPU_DW_FACE_INTERIOR) conveyance[f] /= drag[i].factor;
}

__global__ void dw_forcing_stage2_kernel(
    int num_faces,
    double implicit_dt,
    double gradient_root_floor,
    const double* __restrict__ face_inv_dist,
    const int32_t* __restrict__ grad_row_ptr,
    const int32_t* __restrict__ grad_nbr_face,
    const double* __restrict__ grad_weight,
    const double* __restrict__ face_normal_grad,
    const double* __restrict__ face_conveyance,
    const double* __restrict__ face_corr_conv,
    const double* __restrict__ face_override_k,
    const uint8_t* __restrict__ face_type_step,
    double* __restrict__ face_conductance,
    double* __restrict__ face_weight,
    double* __restrict__ face_outer_stage_weight,
    double* __restrict__ face_pressure_factor) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;

    uint8_t ftype = face_type_step[f];
    double conv = face_conveyance[f];
    if ((ftype != FU_GPU_DW_FACE_INTERIOR && ftype != FU_GPU_DW_FACE_STAGE) || conv <= 0.0) {
        face_conductance[f] = 0.0;
        face_weight[f] = 0.0;
        face_outer_stage_weight[f] = 0.0;
        face_pressure_factor[f] = 0.0;
        return;
    }

    if (ftype == FU_GPU_DW_FACE_STAGE && face_override_k[f] >= 0.0) {
        double k = face_override_k[f];
        face_conductance[f] = k;
        face_weight[f] = implicit_dt * k;
        face_outer_stage_weight[f] = implicit_dt * k;
        double inv_d = face_inv_dist[f];
        face_pressure_factor[f] = (inv_d != 0.0) ? (k / inv_d) : 0.0;
        return;
    }

    // Exact 4-unrolled + reversed tail summation order matching `dw_gradient.rs:76-91`.
    int gs = grad_row_ptr[f];
    int ge = grad_row_ptr[f + 1];
    int len = ge - gs;
    int tail = gs + (len / 4) * 4;
    double parallel = 0.0;
    for (int k = gs; k < tail; k += 4) {
        double p0 = grad_weight[k]     * __ldg(&face_normal_grad[grad_nbr_face[k]]);
        double p1 = grad_weight[k + 1] * __ldg(&face_normal_grad[grad_nbr_face[k + 1]]);
        double p2 = grad_weight[k + 2] * __ldg(&face_normal_grad[grad_nbr_face[k + 2]]);
        double p3 = grad_weight[k + 3] * __ldg(&face_normal_grad[grad_nbr_face[k + 3]]);
        parallel += (p0 + p2) + (p1 + p3);
    }
    for (int k = ge - 1; k >= tail; --k) {
        parallel += grad_weight[k] * __ldg(&face_normal_grad[grad_nbr_face[k]]);
    }
    double perp = face_normal_grad[f];
    double root = fmax(sqrt(sqrt(perp * perp + parallel * parallel)), gradient_root_floor);
    double grad_factor = 1.0 / root;
    double inv_d = face_inv_dist[f];

    face_weight[f] = (conv * implicit_dt) * grad_factor * inv_d;
    face_outer_stage_weight[f] = (face_corr_conv[f] * implicit_dt) * grad_factor * inv_d;
    face_conductance[f] = (conv * grad_factor) * inv_d;
    face_pressure_factor[f] = conv * grad_factor;
}

// 32-cell active-tile mask for assembly: a tile is inactive only when every face
// of its cells carries exactly zero weight and conductance (and no flux or
// source term), which is exactly when the assembly face loop would add only
// zeros for those cells. One word per tile; must be zeroed first.
__global__ void dw_tile_mask_kernel(
    int num_cells,
    const uint32_t* __restrict__ cell_face_offsets,
    const uint32_t* __restrict__ cell_face_entries,
    const uint8_t* __restrict__ face_type_step,
    const double* __restrict__ face_weight,
    const double* __restrict__ face_outer_stage_weight,
    const double* __restrict__ face_conductance,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ source_rates,
    uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cells) return;
    bool active = (source_rates != nullptr && source_rates[i] != 0.0);
    uint32_t fs = cell_face_offsets[i];
    uint32_t fe = cell_face_offsets[i + 1];
    for (uint32_t k = fs; k < fe && !active; ++k) {
        int f = static_cast<int>(cell_face_entries[k] & 0x7FFFFFFFu);
        uint8_t ftype = face_type_step[f];
        if (ftype == FU_GPU_DW_FACE_INTERIOR || ftype == FU_GPU_DW_FACE_STAGE) {
            active = face_weight[f] != 0.0 || face_outer_stage_weight[f] != 0.0 ||
                     face_conductance[f] != 0.0;
        } else if (ftype == FU_GPU_DW_FACE_FLUX) {
            active = face_bc_val[f] != 0.0;
        }
    }
    if (active) atomicOr(&tile_active[i >> 5], 1u);
}

// Atomic-free per-cell assembly of upper CSR off-diagonals, conductance_sum, target,
// stage-BC diagonal/target accumulators, and outer_stage snapshot.
__global__ void dw_assemble_kernel(
    int num_cells,
    double dt,
    double explicit_dt,
    const float* __restrict__ cell_surface_area,
    const int32_t* __restrict__ upper_row_ptr,
    const uint32_t* __restrict__ cell_face_offsets,
    const uint32_t* __restrict__ cell_face_entries,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int32_t* __restrict__ face_upper_slot,
    const uint8_t* __restrict__ face_type_step,
    const double* __restrict__ face_weight,
    const double* __restrict__ face_outer_stage_weight,
    const double* __restrict__ face_conductance,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ stage,
    const double* __restrict__ source_rates,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    double* __restrict__ upper_values,
    double* __restrict__ conductance_sum,
    double* __restrict__ target,
    double* __restrict__ stage_pdiag_iter1,
    double* __restrict__ stage_pdiag_outer,
    double* __restrict__ stage_tgt_iter1,
    double* __restrict__ stage_tgt_outer,
    double* __restrict__ outer_stage,
    const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cells) return;

    double zi = stage[i];
    outer_stage[i] = zi;

    double v_prev = 0.0, a_prev = 0.0;
    eval_cell_storage_csr(
        i, static_cast<double>(cell_surface_area[i]), dw_table_stage(cell_drop, i, zi),
        chtab_offsets, chtab_z, chtab_v, cell_seg_hints,
        v_prev, a_prev);

    double tgt = v_prev + ((source_rates != nullptr) ? (dt * source_rates[i]) : 0.0);

    // Zero this cell's upper-triangle CSR row (disjoint across threads).
    int us = upper_row_ptr[i];
    int ue = upper_row_ptr[i + 1];
    for (int k = us; k < ue; ++k) {
        upper_values[k] = 0.0;
    }

    double csum = 0.0;
    double sp1 = 0.0, spo = 0.0;
    double st1 = 0.0, sto = 0.0;

    uint32_t fs = cell_face_offsets[i];
    uint32_t fe = cell_face_offsets[i + 1];
    // Inactive tile: the mask guarantees every face term below is exactly zero,
    // so skipping the loop writes the same outputs (storage target included).
    if (tile_active && tile_active[i >> 5] == 0u) fe = fs;
    for (uint32_t k = fs; k < fe; ++k) {
        uint32_t packed = cell_face_entries[k];
        int f = static_cast<int>(packed & 0x7FFFFFFFu);
        double sign = ((packed & 0x80000000u) != 0u) ? -1.0 : 1.0;
        uint8_t ftype = face_type_step[f];
        if (ftype == FU_GPU_DW_FACE_INTERIOR) {
            double fw = face_weight[f];
            csum += fw;
            int32_t a = face_cell_a[f];
            int32_t b = face_cell_b[f];
            int32_t other = (a == i) ? b : a;
            if (other > i && other < num_cells) {
                int32_t slot = face_upper_slot[f];
                upper_values[slot] -= fw;
            }
            if (explicit_dt != 0.0) {
                double vol = explicit_dt * face_conductance[f] * (__ldg(&stage[a]) - __ldg(&stage[b]));
                tgt += (a == i) ? (-vol) : vol;
            }
        } else if (ftype == FU_GPU_DW_FACE_STAGE) {
            double fw = face_weight[f];
            double ow = face_outer_stage_weight[f];
            double elev = face_bc_val[f];
            if (explicit_dt != 0.0) {
                tgt -= explicit_dt * face_conductance[f] * (zi - elev);
            }
            sp1 += fw;
            spo += ow;
            st1 += fw * elev;
            sto += ow * elev;
        } else if (ftype == FU_GPU_DW_FACE_FLUX) {
            tgt -= dt * sign * face_bc_val[f];
        }
    }

    conductance_sum[i] = csum;
    target[i] = tgt;
    stage_pdiag_iter1[i] = sp1;
    stage_pdiag_outer[i] = spo;
    stage_tgt_iter1[i] = st1;
    stage_tgt_outer[i] = sto;
}

// Fused atomic-free kernel:
//   1. Cell storage (V_i, A_i) via CSR HTAB
//   2. Update diagonal upper_values[upper_row_ptr[i]] = A_i + pressure_diag[i] (with dry floor)
//   3. Exact symmetric pressure product (P * z)_i via upper + lower off-diagonal CSR
//   4. rhs[i] = target_with_stage[i] - V_i - (P * z)_i
//   5. Deterministic block reduction of (max_vol_res, max_res_depth+cell, max_correction+cell, nonfinite)
__global__ void dw_rows_spmv_reduce_kernel(
    int num_cells,
    int use_outer_stage_weights,
    double residual_area_fraction,
    const float* __restrict__ cell_min_elev,
    const float* __restrict__ cell_surface_area,
    const int32_t* __restrict__ upper_row_ptr,
    const int32_t* __restrict__ upper_col_idx,
    const int32_t* __restrict__ lower_row_ptr,
    const int32_t* __restrict__ lower_col_idx,
    const int32_t* __restrict__ lower_val_slot,
    const double* __restrict__ conductance_sum,
    const double* __restrict__ target,
    const double* __restrict__ stage_pdiag_iter1,
    const double* __restrict__ stage_pdiag_outer,
    const double* __restrict__ stage_tgt_iter1,
    const double* __restrict__ stage_tgt_outer,
    const double* __restrict__ stage,
    const double* __restrict__ outer_stage,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    double* __restrict__ upper_values,
    double* __restrict__ rhs,
    double* __restrict__ inv_res_area_out,
    int cert_mode,
    uint8_t* __restrict__ cert_cand_out,
    DwReduceSummary* __restrict__ block_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    double co_val = 0.0;
    int32_t co_cell = -1;
    int32_t nf = 0;
    double ru_val = 0.0;

    if (i < num_cells) {
        double zi = stage[i];
        double cell_area = static_cast<double>(cell_surface_area[i]);
        double vol = 0.0, surf = 0.0;
        eval_cell_storage_csr(
            i, cell_area, dw_table_stage(cell_drop, i, zi),
            chtab_offsets, chtab_z, chtab_v, cell_seg_hints,
            vol, surf);

        double pdiag = conductance_sum[i] +
                       (use_outer_stage_weights ? stage_pdiag_outer[i] : stage_pdiag_iter1[i]);
        double tgt = target[i] +
                     (use_outer_stage_weights ? stage_tgt_outer[i] : stage_tgt_iter1[i]);

        int us = upper_row_ptr[i];
        int ue = upper_row_ptr[i + 1];
        double d = surf + pdiag;
        if (d == 0.0) d = cell_area;
        upper_values[us] = d;

        // Exact symmetric pressure product matching `dw.rs:1106-1131` (4-unrolled + reverse tail + lower).
        auto upper_prod = [&](int idx) -> double {
            double coeff = (idx == us) ? pdiag : upper_values[idx];
            return coeff * __ldg(&stage[upper_col_idx[idx]]);
        };
        int utail = us + ((ue - us) / 4) * 4;
        double psum = 0.0;
        for (int k = us; k < utail; k += 4) {
            psum += (upper_prod(k) + upper_prod(k + 2)) + (upper_prod(k + 1) + upper_prod(k + 3));
        }
        for (int k = ue - 1; k >= utail; --k) {
            psum += upper_prod(k);
        }
        int ls = lower_row_ptr[i];
        int le = lower_row_ptr[i + 1];
        for (int k = ls; k < le; ++k) {
            psum += upper_values[lower_val_slot[k]] * __ldg(&stage[lower_col_idx[k]]);
        }

        double ri = (tgt - vol) - psum;
        rhs[i] = ri;
        double res_area = fmax(surf, residual_area_fraction * cell_area);
        if (inv_res_area_out) {
            if (cert_mode == 0) {
                // Legacy floor: weight 1 / max(surf, 0.1 |Omega_i|). Not a sound bound on
                // sliver and dry rows (kept only as a diagnostic A/B).
                inv_res_area_out[i] = (res_area > 0.0) ? (1.0 / res_area) : 0.0;
            } else {
                // Row sum of this row of A: the off-diagonals are -conductance and their sum is
                // `conductance_sum`, so s_i = surf + stage diagonal (cell_area on an empty row,
                // matching the dry floor of `d`). The margin covers the rounding of the stored
                // diagonal and of the conductance sum (a few ulps per entry), and __drcp_ru keeps
                // 1 / inv <= s_safe, so the certificate never divides by more than the true row
                // sum. A row without margin gets -1 (no bound unless it is in S).
                double stage_pd = use_outer_stage_weights ? stage_pdiag_outer[i] : stage_pdiag_iter1[i];
                double row_sum = (surf + pdiag == 0.0) ? cell_area : (surf + stage_pd);
                int row_nnz = (ue - us) + (le - ls);
                double margin = (2.0 * static_cast<double>(row_nnz) + 32.0) * DBL_EPSILON * fabs(d);
                double s_safe = row_sum - margin;
                inv_res_area_out[i] = (s_safe > 0.0 && isfinite(s_safe)) ? __drcp_ru(s_safe) : -1.0;
                if (cert_cand_out) {
                    cert_cand_out[i] = (row_sum < residual_area_fraction * cell_area && d > 0.0) ? 1u : 0u;
                }
            }
        }

        if (!isfinite(zi) || !isfinite(ri)) {
            nf = 1;
        } else {
            mv = fabs(ri);
            if (res_area > 0.0) ru_val = mv / res_area;
            if (zi > static_cast<double>(cell_min_elev[i])) {
                rd_val = mv / res_area;
                rd_cell = i;
                co_val = fabs(zi - outer_stage[i]);
                co_cell = i;
            }
        }
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    __shared__ int32_t s_nf[256];
    __shared__ double s_ru[256];

    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    s_ru[tid] = ru_val;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
            if (s_ru[tid + stride] > s_ru[tid]) s_ru[tid] = s_ru[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        DwReduceSummary out{};
        out.max_vol_res = s_mv[0];
        out.max_res_depth = s_rdv[0];
        out.max_correction = s_cov[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = s_coc[0];
        out.nonfinite_flag = s_nf[0];
        out.max_res_depth_unmasked = s_ru[0];
        block_out[blockIdx.x] = out;
    }
}

__global__ void dw_reduce_finalize_kernel(int num_blocks,
                                          const DwReduceSummary* __restrict__ block_in,
                                          DwReduceSummary* __restrict__ final_out) {
    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    double co_val = 0.0;
    int32_t co_cell = -1;
    int32_t nf = 0;
    int32_t extra = 0;
    double ru = 0.0;

    for (int idx = threadIdx.x; idx < num_blocks; idx += blockDim.x) {
        DwReduceSummary b = block_in[idx];
        if (b.max_vol_res > mv) mv = b.max_vol_res;
        merge_max_cell_dev(rd_val, rd_cell, b.max_res_depth, b.max_res_cell);
        merge_max_cell_dev(co_val, co_cell, b.max_correction, b.max_corr_cell);
        nf |= b.nonfinite_flag;
        extra |= b._pad0;
        if (b.max_res_depth_unmasked > ru) ru = b.max_res_depth_unmasked;
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    __shared__ int32_t s_nf[256];
    __shared__ int32_t s_ex[256];
    __shared__ double s_ru[256];

    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    s_ex[tid] = extra;
    s_ru[tid] = ru;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
            s_ex[tid] |= s_ex[tid + stride];
            if (s_ru[tid + stride] > s_ru[tid]) s_ru[tid] = s_ru[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        DwReduceSummary out{};
        out.max_vol_res = s_mv[0];
        out.max_res_depth = s_rdv[0];
        out.max_correction = s_cov[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = s_coc[0];
        out.nonfinite_flag = s_nf[0];
        out._pad0 = s_ex[0];
        out.max_res_depth_unmasked = s_ru[0];
        *final_out = out;
    }
}

// ============================================================================
// In-VRAM Local Partial-Grid Selection, Assembly & Compact Solvers
// Matches `crates/fast-unsteady-2d/src/dw_partial.rs` (5-hop BFS, 0.3 limit,
// cut-face balances). Two local iteration rules: `solve`, a fixed local matrix with each local
// solve one outer iteration, and `outer`, the host's outer iterations with refreshed storage
// slopes and smaller grids inside the one in use (`try_partial_correction_outer`).
// ============================================================================

static constexpr uint8_t PG_FRINGE = 5u;
static constexpr uint8_t PG_OUTSIDE = 255u;
static constexpr double PG_FRACTION = 0.3;
// The local re-solve rule a session takes when FAST_UNSTEADY_GPU_DW_LOCAL_RULE is unset:
// 0 `solve` (each local solve one outer iteration, the earlier device rule), 1 `outer` (the
// host rule). It follows the host `dw_partial.rs` rule it ships beside, so the CPU
// and GPU paths take the same rule; `solve` stays available as an opt-out.
static constexpr int32_t DW_LOCAL_RULE_DEFAULT = 1;

__device__ __forceinline__ bool pg_keeps(uint8_t la, uint8_t lb) {
    return la != PG_OUTSIDE && lb != PG_OUTSIDE && (la < PG_FRINGE || lb < PG_FRINGE);
}

// `cur` (null for the full mesh) holds the levels of the local grid in use when a smaller grid
// inside it is chosen (`dw_partial.rs`, `grow` with `inside`): only its cells seed, the new grid
// grows only through the faces it solves for, and only its ghosts join the fringe.
__global__ void dw_pg_seed_cells_kernel(int n,
                                        double stage_tol,
                                        const double* __restrict__ stage,
                                        const double* __restrict__ outer_stage,
                                        const uint8_t* __restrict__ cur,
                                        uint8_t* __restrict__ pg_levels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (cur == nullptr || cur[i] != PG_OUTSIDE) &&
        fabs(stage[i] - outer_stage[i]) > stage_tol) {
        pg_levels[i] = 0u;
    }
}

__global__ void dw_pg_seed_ghosts_kernel(int nf,
                                         int n,
                                         int first_outer,
                                         double stage_tol,
                                         const int32_t* __restrict__ face_cell_a,
                                         const int32_t* __restrict__ face_cell_b,
                                         const float* __restrict__ face_min_elev,
                                         const double* __restrict__ stage,
                                         const double* __restrict__ outer_stage,
                                         const double* __restrict__ prev_stage,
                                         const uint8_t* __restrict__ cur,
                                         uint8_t* __restrict__ pg_levels) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nf) return;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    bool a_phys = (a < n);
    bool b_phys = (b < n);
    if (a_phys == b_phys) return;
    int32_t cell = a_phys ? a : b;
    int32_t ghost = a_phys ? b : a;
    if (cur != nullptr && cur[ghost] == PG_OUTSIDE) return;
    double ref = first_outer
        ? fmax(prev_stage[cell], static_cast<double>(face_min_elev[f]))
        : outer_stage[cell];
    if (fabs(stage[cell] - ref) > stage_tol) {
        pg_levels[ghost] = 0u;
    }
}

__global__ void dw_pg_expand_hop_kernel(int nf,
                                        uint8_t hop,
                                        const int32_t* __restrict__ face_cell_a,
                                        const int32_t* __restrict__ face_cell_b,
                                        const uint8_t* __restrict__ cur,
                                        uint8_t* __restrict__ pg_levels) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nf) return;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    if (cur != nullptr && !pg_keeps(cur[a], cur[b])) return;
    uint8_t la = pg_levels[a];
    uint8_t lb = pg_levels[b];
    if (la == hop && lb == PG_OUTSIDE) {
        pg_levels[b] = static_cast<uint8_t>(hop + 1u);
    }
    if (lb == hop && la == PG_OUTSIDE) {
        pg_levels[a] = static_cast<uint8_t>(hop + 1u);
    }
}

// Seeds of the step-start active grid (`dw_active.rs`, `select`): wet cells and structure cells at
// level 0, then the boundary-condition cells that are neither at level 1.
__global__ void dw_active_seed_wet_kernel(int n,
                                          const float* __restrict__ cell_min_elev,
                                          const double* __restrict__ stage,
                                          uint8_t* __restrict__ levels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && stage[i] > static_cast<double>(cell_min_elev[i])) levels[i] = 0u;
}

__global__ void dw_active_seed_list_kernel(int count,
                                           uint8_t level,
                                           const int32_t* __restrict__ cells,
                                           uint8_t* __restrict__ levels) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count && levels[cells[k]] > level) levels[cells[k]] = level;
}

__global__ void dw_pg_mark_fringe_ghosts_kernel(int nf,
                                                int n,
                                                const int32_t* __restrict__ face_cell_a,
                                                const int32_t* __restrict__ face_cell_b,
                                                const uint8_t* __restrict__ cur,
                                                uint8_t* __restrict__ pg_levels) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nf) return;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    if (a < n && b >= n && pg_levels[a] == PG_FRINGE && pg_levels[b] == PG_OUTSIDE &&
        (cur == nullptr || cur[b] != PG_OUTSIDE)) {
        pg_levels[b] = PG_FRINGE;
    }
    if (b < n && a >= n && pg_levels[b] == PG_FRINGE && pg_levels[a] == PG_OUTSIDE &&
        (cur == nullptr || cur[a] != PG_OUTSIDE)) {
        pg_levels[a] = PG_FRINGE;
    }
}

__global__ void dw_pg_count_marked_kernel(int num_total,
                                          int n,
                                          int phys_blocks,
                                          const uint8_t* __restrict__ pg_levels,
                                          int32_t* __restrict__ block_phys_counts,
                                          int32_t* __restrict__ counts_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t in_tot = (i < num_total && pg_levels[i] != PG_OUTSIDE) ? 1 : 0;
    int32_t in_phys = (i < n && pg_levels[i] != PG_OUTSIDE) ? 1 : 0;
    __shared__ int32_t s_tot[256];
    __shared__ int32_t s_phys[256];
    int tid = threadIdx.x;
    s_tot[tid] = in_tot;
    s_phys[tid] = in_phys;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_tot[tid] += s_tot[tid + stride];
            s_phys[tid] += s_phys[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (s_tot[0] > 0) atomicAdd(&counts_out[0], s_tot[0]);
        if (blockIdx.x < phys_blocks) {
            block_phys_counts[blockIdx.x] = s_phys[0];
        }
        if (s_phys[0] > 0) atomicAdd(&counts_out[1], s_phys[0]);
    }
}

__global__ void dw_pg_prefix_sum_single_block_kernel(int num_items,
                                                     const int32_t* __restrict__ in_counts,
                                                     int32_t* __restrict__ out_offsets,
                                                     int32_t* __restrict__ total_out) {
    __shared__ int32_t sh[256];
    __shared__ int32_t running_base;
    if (threadIdx.x == 0) running_base = 0;
    __syncthreads();
    for (int base = 0; base < num_items; base += 256) {
        int idx = base + static_cast<int>(threadIdx.x);
        int32_t v = (idx < num_items) ? in_counts[idx] : 0;
        sh[threadIdx.x] = v;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            int32_t add = (static_cast<int>(threadIdx.x) >= off) ? sh[threadIdx.x - off] : 0;
            __syncthreads();
            sh[threadIdx.x] += add;
            __syncthreads();
        }
        if (idx < num_items) {
            out_offsets[idx] = running_base + sh[threadIdx.x] - v;
        }
        __syncthreads();
        if (threadIdx.x == 0) running_base += sh[255];
        __syncthreads();
    }
    if (threadIdx.x == 0 && total_out) {
        *total_out = running_base;
    }
}

__global__ void dw_pg_compact_cells_kernel(int n,
                                           const uint8_t* __restrict__ pg_levels,
                                           const int32_t* __restrict__ block_offsets,
                                           int32_t* __restrict__ pg_cells,
                                           int32_t* __restrict__ pg_pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t is_in = (i < n && pg_levels[i] != PG_OUTSIDE) ? 1 : 0;
    __shared__ int32_t sh[256];
    sh[threadIdx.x] = is_in;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        int32_t add = (static_cast<int>(threadIdx.x) >= off) ? sh[threadIdx.x - off] : 0;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (i < n) {
        if (is_in) {
            int32_t pos = block_offsets[blockIdx.x] + sh[threadIdx.x] - 1;
            pg_cells[pos] = i;
            pg_pos[i] = pos;
        } else {
            pg_pos[i] = -1;
        }
    }
}

__global__ void dw_pg_count_nnz_kernel(int len,
                                       const int32_t* __restrict__ pg_cells,
                                       const uint8_t* __restrict__ pg_levels,
                                       const int32_t* __restrict__ upper_row_ptr,
                                       const int32_t* __restrict__ upper_col_idx,
                                       const int32_t* __restrict__ lower_row_ptr,
                                       const int32_t* __restrict__ lower_col_idx,
                                       int32_t* __restrict__ row_nnz) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= len) return;
    int32_t cell = pg_cells[r];
    uint8_t lc = pg_levels[cell];
    int32_t cnt = 1; // diagonal
    for (int k = lower_row_ptr[cell]; k < lower_row_ptr[cell + 1]; ++k) {
        int32_t col = lower_col_idx[k];
        if (pg_keeps(lc, pg_levels[col])) cnt++;
    }
    for (int k = upper_row_ptr[cell] + 1; k < upper_row_ptr[cell + 1]; ++k) {
        int32_t col = upper_col_idx[k];
        if (pg_keeps(lc, pg_levels[col])) cnt++;
    }
    row_nnz[r] = cnt;
}

__global__ void dw_pg_assemble_kernel(
    int len,
    double dt,
    double theta,
    double residual_area_fraction,
    const int32_t* __restrict__ pg_cells,
    const uint8_t* __restrict__ pg_levels,
    const int32_t* __restrict__ pg_pos,
    const int32_t* __restrict__ pg_row_ptr,
    const float* __restrict__ cell_min_elev,
    const float* __restrict__ cell_surface_area,
    const uint32_t* __restrict__ cell_face_offsets,
    const uint32_t* __restrict__ cell_face_entries,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int32_t* __restrict__ face_upper_slot,
    const uint8_t* __restrict__ face_type_step,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ face_pressure_factor,
    const double* __restrict__ face_conductance,
    // Flow each face cut by the grid before this one keeps (NaN elsewhere; null for none),
    // and the flow through each face this grid cuts (null to skip the record).
    const double* __restrict__ held_flow,
    double* __restrict__ edge_flow,
    const int32_t* __restrict__ upper_row_ptr,
    const int32_t* __restrict__ upper_col_idx,
    const double* __restrict__ upper_values,
    const int32_t* __restrict__ lower_row_ptr,
    const int32_t* __restrict__ lower_col_idx,
    const int32_t* __restrict__ lower_val_slot,
    const double* __restrict__ stage_pdiag_outer,
    const double* __restrict__ stage_tgt_outer,
    const double* __restrict__ stage,
    const double* __restrict__ prev_stage,
    const double* __restrict__ source_rates,
    // Volume the held structure flows add to each cell (null without one).
    const double* link_volume,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    int32_t* __restrict__ pg_col_idx,
    double* __restrict__ pg_val,
    double* __restrict__ pg_diag,
    double* __restrict__ pg_inv_diag,
    double* __restrict__ pg_pdiag,
    double* __restrict__ pg_target,
    double* __restrict__ pg_stage,
    double* __restrict__ pg_rhs,
    DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    int32_t nf = 0;

    if (r < len) {
        int32_t cell = pg_cells[r];
        uint8_t lc = pg_levels[cell];
        double z_cur = stage[cell];
        double z_prev = prev_stage[cell];
        double cell_area = static_cast<double>(cell_surface_area[cell]);

        double vol_cur = 0.0, area_cur = 0.0;
        eval_cell_storage_csr(
            cell, cell_area, dw_table_stage(cell_drop, cell, z_cur),
            chtab_offsets, chtab_z, chtab_v, cell_seg_hints,
            vol_cur, area_cur);

        uint8_t tmp_hint = cell_seg_hints[cell];
        double vol_prev = 0.0, area_prev = 0.0;
        eval_cell_storage_csr_hint(
            cell, cell_area, dw_table_stage(cell_drop, cell, z_prev),
            chtab_offsets, chtab_z, chtab_v, &tmp_hint,
            vol_prev, area_prev);

        double balance = vol_prev + ((source_rates != nullptr) ? (dt * source_rates[cell]) : 0.0);
        if (link_volume != nullptr) balance += link_volume[cell];
        double weights = 0.0;
        const double explicit_dt = (1.0 - theta) * dt;

        uint32_t fs = cell_face_offsets[cell];
        uint32_t fe = cell_face_offsets[cell + 1];
        for (uint32_t k = fs; k < fe; ++k) {
            uint32_t packed = cell_face_entries[k];
            int f = static_cast<int>(packed & 0x7FFFFFFFu);
            double orient = ((packed & 0x80000000u) != 0u) ? -1.0 : 1.0;
            uint8_t ftype = face_type_step[f];
            if (ftype == FU_GPU_DW_FACE_FLUX) {
                double q = face_bc_val[f];
                if (isfinite(q)) {
                    balance -= dt * orient * q;
                }
                continue;
            }
            // The explicit share of the flow through a stage boundary (theta below 1).
            if (ftype == FU_GPU_DW_FACE_STAGE && theta != 1.0) {
                balance -= explicit_dt * face_conductance[f] * (z_prev - face_bc_val[f]);
            }
            int32_t slot = face_upper_slot[f];
            if (slot < 0) continue;
            int32_t a = face_cell_a[f];
            int32_t b = face_cell_b[f];
            double slot_val = upper_values[slot];
            if (pg_keeps(pg_levels[a], pg_levels[b])) {
                // Faces that join the same two cells share one matrix entry, which already
                // holds the sum of their weights. The first of them takes it once.
                bool taken = false;
                for (uint32_t j = fs; j < k && !taken; ++j) {
                    int g = static_cast<int>(cell_face_entries[j] & 0x7FFFFFFFu);
                    taken = face_upper_slot[g] == slot && face_type_step[g] != FU_GPU_DW_FACE_FLUX;
                }
                if (!taken) weights -= slot_val;
                if (theta != 1.0 && ftype == FU_GPU_DW_FACE_INTERIOR) {
                    balance -= explicit_dt * face_conductance[f] *
                               (__ldg(&prev_stage[a]) - __ldg(&prev_stage[b])) * orient;
                }
            } else if (slot_val != 0.0) {
                double cut_q;
                if (held_flow != nullptr && isfinite(held_flow[f])) {
                    cut_q = held_flow[f];
                } else {
                    double inv_d = face_inv_dist[f];
                    cut_q = face_pressure_factor[f] *
                            (__ldg(&stage[a]) * inv_d - __ldg(&stage[b]) * inv_d);
                    if (theta != 1.0) {
                        double start_q = face_pressure_factor[f] *
                                         (__ldg(&prev_stage[a]) * inv_d -
                                          __ldg(&prev_stage[b]) * inv_d);
                        cut_q = theta * cut_q + (1.0 - theta) * start_q;
                    }
                }
                if (edge_flow != nullptr) edge_flow[f] = cut_q;
                balance -= (cut_q * dt) * orient;
            }
        }
        weights += stage_pdiag_outer[cell];
        balance += stage_tgt_outer[cell];

        double diag = weights + area_cur;
        if (diag == 0.0) diag = cell_area;
        pg_diag[r] = diag;
        pg_inv_diag[r] = (diag > 1e-300) ? (1.0 / diag) : 0.0;
        pg_pdiag[r] = weights;
        pg_target[r] = balance;
        pg_stage[r] = z_cur;

        int pos = pg_row_ptr[r];
        pg_col_idx[pos] = r;
        pg_val[pos] = diag;
        pos++;

        double psum = weights * z_cur;
        for (int k = lower_row_ptr[cell]; k < lower_row_ptr[cell + 1]; ++k) {
            int32_t col = lower_col_idx[k];
            if (pg_keeps(lc, pg_levels[col])) {
                double v = upper_values[lower_val_slot[k]];
                pg_col_idx[pos] = pg_pos[col];
                pg_val[pos] = v;
                pos++;
                psum += v * __ldg(&stage[col]);
            }
        }
        for (int k = upper_row_ptr[cell] + 1; k < upper_row_ptr[cell + 1]; ++k) {
            int32_t col = upper_col_idx[k];
            if (pg_keeps(lc, pg_levels[col])) {
                double v = upper_values[k];
                pg_col_idx[pos] = pg_pos[col];
                pg_val[pos] = v;
                pos++;
                psum += v * __ldg(&stage[col]);
            }
        }

        double ri = (balance - vol_cur) - psum;
        pg_rhs[r] = ri;
        if (!isfinite(z_cur) || !isfinite(ri)) {
            nf = 1;
        } else {
            mv = fabs(ri);
            if (z_cur > static_cast<double>(cell_min_elev[cell])) {
                double res_area = fmax(area_cur, residual_area_fraction * cell_area);
                rd_val = mv / res_area;
                rd_cell = cell;
            }
        }
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ int32_t s_nf[256];
    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_nf[tid] = nf;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_vol_res = s_mv[0];
        out.max_res_depth = s_rdv[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = -1;
        out.nonfinite_flag = s_nf[0];
        out._pad0 = 0;
        block_out[blockIdx.x] = out;
    }
}

__global__ void dw_pg_apply_delta_kernel(int len,
                                         const double* __restrict__ pg_delta,
                                         double* __restrict__ pg_stage,
                                         double* __restrict__ pg_stage_before) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < len) {
        double z = pg_stage[r];
        if (pg_stage_before != nullptr) pg_stage_before[r] = z;
        pg_stage[r] = z + pg_delta[r];
    }
}

__global__ void dw_pg_eval_res_reduce_kernel(
    int len,
    double residual_area_fraction,
    double stage_tol,
    double vol_tol,
    const int32_t* __restrict__ pg_cells,
    const int32_t* __restrict__ pg_row_ptr,
    const int32_t* __restrict__ pg_col_idx,
    const double* __restrict__ pg_val,
    const double* __restrict__ pg_pdiag,
    const double* __restrict__ pg_target,
    const double* __restrict__ pg_stage,
    const double* __restrict__ pg_stage_before,
    const float* __restrict__ cell_min_elev,
    const float* __restrict__ cell_surface_area,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    double* __restrict__ pg_rhs,
    DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    double co_val = 0.0;
    int32_t co_cell = -1;
    int32_t nf = 0;
    int32_t unsettled = 0;

    if (r < len) {
        int32_t cell = pg_cells[r];
        double elev = pg_stage[r];
        double cell_area = static_cast<double>(cell_surface_area[cell]);
        double vol = 0.0, area = 0.0;
        eval_cell_storage_csr(
            cell, cell_area, dw_table_stage(cell_drop, cell, elev),
            chtab_offsets, chtab_z, chtab_v, cell_seg_hints,
            vol, area);
        int rs = pg_row_ptr[r];
        int re = pg_row_ptr[r + 1];
        double psum = pg_pdiag[r] * elev;
        for (int k = rs + 1; k < re; ++k) {
            psum += pg_val[k] * __ldg(&pg_stage[pg_col_idx[k]]);
        }
        double ri = (pg_target[r] - vol) - psum;
        pg_rhs[r] = ri;
        if (!isfinite(elev) || !isfinite(ri)) {
            nf = 1;
        } else {
            mv = fabs(ri);
            if (elev > static_cast<double>(cell_min_elev[cell])) {
                double res_area = fmax(area, residual_area_fraction * cell_area);
                double rd = mv / res_area;
                double inc = fabs(elev - pg_stage_before[r]);
                rd_val = rd;
                rd_cell = cell;
                co_val = inc;
                co_cell = cell;
                if (inc >= stage_tol || rd >= vol_tol) {
                    unsettled = 1;
                }
            }
        }
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    __shared__ int32_t s_nf[256];
    __shared__ int32_t s_un[256];

    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    s_un[tid] = unsettled;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
            s_un[tid] |= s_un[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_vol_res = s_mv[0];
        out.max_res_depth = s_rdv[0];
        out.max_correction = s_cov[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = s_coc[0];
        out.nonfinite_flag = s_nf[0];
        out._pad0 = s_un[0];
        block_out[blockIdx.x] = out;
    }
}

__global__ void dw_pg_scatter_kernel(int len,
                                     const int32_t* __restrict__ pg_cells,
                                     const double* __restrict__ pg_src,
                                     double* __restrict__ full_dst) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < len) {
        full_dst[pg_cells[r]] = pg_src[r];
    }
}

// One solve of a local outer iteration under the outer rule (`dw_partial.rs`, `solve_grid`):
// the residual at the stage reached, its largest volume and wet depth values, and the storage
// diagonal set to the slope at that stage. `_pad0` reports a diagonal that changed, which
// needs a fresh factorisation.
__global__ void dw_pg_eval_refresh_kernel(
    int len,
    double residual_area_fraction,
    const int32_t* __restrict__ pg_cells,
    const int32_t* __restrict__ pg_row_ptr,
    const int32_t* __restrict__ pg_col_idx,
    double* __restrict__ pg_val,
    double* __restrict__ pg_diag,
    double* __restrict__ pg_inv_diag,
    const double* __restrict__ pg_pdiag,
    const double* __restrict__ pg_target,
    const double* __restrict__ pg_stage,
    const float* __restrict__ cell_min_elev,
    const float* __restrict__ cell_surface_area,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    double* __restrict__ pg_rhs,
    DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    int32_t nf = 0;
    int32_t refreshed = 0;

    if (r < len) {
        int32_t cell = pg_cells[r];
        double elev = pg_stage[r];
        double cell_area = static_cast<double>(cell_surface_area[cell]);
        double vol = 0.0, area = 0.0;
        eval_cell_storage_csr(
            cell, cell_area, dw_table_stage(cell_drop, cell, elev),
            chtab_offsets, chtab_z, chtab_v, cell_seg_hints,
            vol, area);
        int rs = pg_row_ptr[r];
        int re = pg_row_ptr[r + 1];
        double psum = pg_pdiag[r] * elev;
        for (int k = rs + 1; k < re; ++k) {
            psum += pg_val[k] * __ldg(&pg_stage[pg_col_idx[k]]);
        }
        double ri = (pg_target[r] - vol) - psum;
        pg_rhs[r] = ri;
        if (!isfinite(elev) || !isfinite(ri)) {
            nf = 1;
        } else {
            mv = fabs(ri);
            if (elev > static_cast<double>(cell_min_elev[cell])) {
                rd_val = mv / fmax(area, residual_area_fraction * cell_area);
                rd_cell = cell;
            }
        }
        double diag = pg_pdiag[r] + area;
        if (diag == 0.0) diag = cell_area;
        if (pg_val[rs] != diag) {
            pg_val[rs] = diag;
            pg_diag[r] = diag;
            pg_inv_diag[r] = (diag > 1e-300) ? (1.0 / diag) : 0.0;
            refreshed = 1;
        }
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ int32_t s_nf[256];
    __shared__ int32_t s_rf[256];
    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_nf[tid] = nf;
    s_rf[tid] = refreshed;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
            s_rf[tid] |= s_rf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_vol_res = s_mv[0];
        out.max_res_depth = s_rdv[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = -1;
        out.nonfinite_flag = s_nf[0];
        out._pad0 = s_rf[0];
        block_out[blockIdx.x] = out;
    }
}

// The correction of a local outer iteration: the largest change of a wet cell from the stage
// at its start.
__global__ void dw_pg_outer_correction_kernel(int len,
                                              const int32_t* __restrict__ pg_cells,
                                              const double* __restrict__ pg_stage,
                                              const double* __restrict__ pg_outer_before,
                                              const float* __restrict__ cell_min_elev,
                                              DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double co_val = 0.0;
    int32_t co_cell = -1;
    if (r < len) {
        int32_t cell = pg_cells[r];
        double elev = pg_stage[r];
        if (elev > static_cast<double>(cell_min_elev[cell])) {
            co_val = fabs(elev - pg_outer_before[r]);
            co_cell = cell;
        }
    }
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    int tid = threadIdx.x;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_res_cell = -1;
        out.max_correction = s_cov[0];
        out.max_corr_cell = s_coc[0];
        block_out[blockIdx.x] = out;
    }
}

// ============================================================================
// Front-local nonlinear pre-collapse (opt-in, FAST_UNSTEADY_GPU_DW_ASPIN). After an inner
// solve that leaves wet cells outside the volume tolerance, those cells plus a halo across
// nonzero conductances solve their exact nonlinear volume balance with every other stage
// frozen (Dirichlet). The local Jacobian is the global one restricted to the subset: fixed
// conductances, with the storage area re-evaluated at each local iterate. The local residual
// is r(z) = r0 - (V(z) - V(z0)) - P_loc (z - z0), exact for a frozen exterior. Reuses the
// compact partial-grid buffers (`d_pg_*`) and solvers; selection levels run 0..hops.
// ============================================================================
__global__ void dw_aspin_seed_kernel(int n,
                                     double vol_tol,
                                     double residual_area_fraction,
                                     const float* __restrict__ cell_min_elev,
                                     const float* __restrict__ cell_surface_area,
                                     const double* __restrict__ stage,
                                     const double* __restrict__ rhs,
                                     const double* cell_drop,
                                     const uint32_t* __restrict__ chtab_offsets,
                                     const float* __restrict__ chtab_z,
                                     const float* __restrict__ chtab_v,
                                     uint8_t* __restrict__ cell_seg_hints,
                                     uint8_t* __restrict__ levels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = stage[i];
    if (!(z > static_cast<double>(cell_min_elev[i]))) return;
    double cell_area = static_cast<double>(cell_surface_area[i]);
    double vol = 0.0, surf = 0.0;
    eval_cell_storage_csr(i, cell_area, dw_table_stage(cell_drop, i, z),
                              chtab_offsets, chtab_z, chtab_v,
                              cell_seg_hints, vol, surf);
    double res_area = fmax(surf, residual_area_fraction * cell_area);
    if (res_area > 0.0 && fabs(rhs[i]) / res_area >= vol_tol) {
        levels[i] = 0u;
    }
}

__global__ void dw_aspin_expand_hop_kernel(int nf,
                                           int n,
                                           uint8_t hop,
                                           const int32_t* __restrict__ face_cell_a,
                                           const int32_t* __restrict__ face_cell_b,
                                           const int32_t* __restrict__ face_upper_slot,
                                           const double* __restrict__ upper_values,
                                           uint8_t* __restrict__ levels) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nf) return;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    if (a >= n || b >= n) return;
    int32_t slot = face_upper_slot[f];
    if (slot < 0 || upper_values[slot] == 0.0) return;
    uint8_t la = levels[a];
    uint8_t lb = levels[b];
    if (la == hop && lb == PG_OUTSIDE) levels[b] = static_cast<uint8_t>(hop + 1u);
    if (lb == hop && la == PG_OUTSIDE) levels[a] = static_cast<uint8_t>(hop + 1u);
}

__global__ void dw_aspin_assemble_kernel(
    int len,
    int use_outer_stage_weights,
    double residual_area_fraction,
    const int32_t* __restrict__ pg_cells,
    const uint8_t* __restrict__ levels,
    const int32_t* __restrict__ pg_pos,
    const int32_t* __restrict__ pg_row_ptr,
    const float* __restrict__ cell_min_elev,
    const float* __restrict__ cell_surface_area,
    const int32_t* __restrict__ upper_row_ptr,
    const int32_t* __restrict__ upper_col_idx,
    const double* __restrict__ upper_values,
    const int32_t* __restrict__ lower_row_ptr,
    const int32_t* __restrict__ lower_col_idx,
    const int32_t* __restrict__ lower_val_slot,
    const double* __restrict__ conductance_sum,
    const double* __restrict__ stage_pdiag_iter1,
    const double* __restrict__ stage_pdiag_outer,
    const double* __restrict__ stage,
    const double* __restrict__ rhs,
    const double* cell_drop,
    const uint32_t* __restrict__ chtab_offsets,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    int32_t* __restrict__ pg_col_idx,
    double* __restrict__ pg_val,
    double* __restrict__ pg_diag,
    double* __restrict__ pg_inv_diag,
    double* __restrict__ pg_pdiag,
    double* __restrict__ pg_target,
    double* __restrict__ pg_stage,
    double* __restrict__ pg_stage0,
    double* __restrict__ pg_rhs,
    DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    int32_t nf = 0;
    if (r < len) {
        int32_t cell = pg_cells[r];
        uint8_t lc = levels[cell];
        double z0 = stage[cell];
        double cell_area = static_cast<double>(cell_surface_area[cell]);
        double vol0 = 0.0, surf0 = 0.0;
        eval_cell_storage_csr(cell, cell_area, dw_table_stage(cell_drop, cell, z0),
                                  chtab_offsets, chtab_z,
                                  chtab_v, cell_seg_hints, vol0, surf0);
        double pdiag = conductance_sum[cell] +
                       (use_outer_stage_weights ? stage_pdiag_outer[cell] : stage_pdiag_iter1[cell]);
        double diag = surf0 + pdiag;
        if (diag == 0.0) diag = cell_area;
        double r0 = rhs[cell];
        pg_diag[r] = diag;
        pg_inv_diag[r] = (diag > 1e-300) ? (1.0 / diag) : 0.0;
        pg_pdiag[r] = pdiag;
        pg_target[r] = r0 + vol0;
        pg_stage[r] = z0;
        pg_stage0[r] = z0;
        pg_rhs[r] = r0;

        int pos = pg_row_ptr[r];
        pg_col_idx[pos] = r;
        pg_val[pos] = diag;
        pos++;
        for (int k = lower_row_ptr[cell]; k < lower_row_ptr[cell + 1]; ++k) {
            int32_t col = lower_col_idx[k];
            if (pg_keeps(lc, levels[col])) {
                pg_col_idx[pos] = pg_pos[col];
                pg_val[pos] = upper_values[lower_val_slot[k]];
                pos++;
            }
        }
        for (int k = upper_row_ptr[cell] + 1; k < upper_row_ptr[cell + 1]; ++k) {
            int32_t col = upper_col_idx[k];
            if (pg_keeps(lc, levels[col])) {
                pg_col_idx[pos] = pg_pos[col];
                pg_val[pos] = upper_values[k];
                pos++;
            }
        }
        if (!isfinite(z0) || !isfinite(r0) || !isfinite(diag)) {
            nf = 1;
        } else if (z0 > static_cast<double>(cell_min_elev[cell])) {
            rd_val = fabs(r0) / fmax(surf0, residual_area_fraction * cell_area);
            rd_cell = cell;
        }
    }
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ int32_t s_nf[256];
    int tid = threadIdx.x;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_nf[tid] = nf;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_res_depth = s_rdv[0];
        out.max_res_cell = s_rdc[0];
        out.max_corr_cell = -1;
        out.nonfinite_flag = s_nf[0];
        block_out[blockIdx.x] = out;
    }
}

// z += delta; storage and Jacobian diagonal at the new local iterate.
__global__ void dw_aspin_update_kernel(int len,
                                       const int32_t* __restrict__ pg_cells,
                                       const float* __restrict__ cell_surface_area,
                                       const int32_t* __restrict__ pg_row_ptr,
                                       const double* __restrict__ pg_delta,
                                       const double* __restrict__ pg_pdiag,
                                       const double* cell_drop,
                                       const uint32_t* __restrict__ chtab_offsets,
                                       const float* __restrict__ chtab_z,
                                       const float* __restrict__ chtab_v,
                                       uint8_t* __restrict__ cell_seg_hints,
                                       double* __restrict__ pg_stage,
                                       double* __restrict__ pg_val,
                                       double* __restrict__ pg_diag,
                                       double* __restrict__ pg_inv_diag,
                                       double* __restrict__ vol_out,
                                       double* __restrict__ surf_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= len) return;
    int32_t cell = pg_cells[r];
    double cell_area = static_cast<double>(cell_surface_area[cell]);
    double z = pg_stage[r] + pg_delta[r];
    double vol = 0.0, surf = 0.0;
    eval_cell_storage_csr(cell, cell_area, dw_table_stage(cell_drop, cell, z),
                              chtab_offsets, chtab_z, chtab_v,
                              cell_seg_hints, vol, surf);
    double diag = surf + pg_pdiag[r];
    if (diag == 0.0) diag = cell_area;
    pg_stage[r] = z;
    pg_val[pg_row_ptr[r]] = diag;
    pg_diag[r] = diag;
    pg_inv_diag[r] = (diag > 1e-300) ? (1.0 / diag) : 0.0;
    vol_out[r] = vol;
    surf_out[r] = surf;
}

// Local residual r(z) = target - V(z) - pdiag (z - z0) - sum_q a_rq (z_q - z0_q) and its
// masked (wet) maximum residual depth; `max_correction` carries max |delta|.
__global__ void dw_aspin_residual_kernel(int len,
                                         double residual_area_fraction,
                                         const int32_t* __restrict__ pg_cells,
                                         const float* __restrict__ cell_min_elev,
                                         const float* __restrict__ cell_surface_area,
                                         const int32_t* __restrict__ pg_row_ptr,
                                         const int32_t* __restrict__ pg_col_idx,
                                         const double* __restrict__ pg_val,
                                         const double* __restrict__ pg_pdiag,
                                         const double* __restrict__ pg_target,
                                         const double* __restrict__ pg_stage,
                                         const double* __restrict__ pg_stage0,
                                         const double* __restrict__ vol_in,
                                         const double* __restrict__ surf_in,
                                         const double* __restrict__ pg_delta,
                                         double* __restrict__ pg_rhs,
                                         DwReduceSummary* __restrict__ block_out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    double co_val = 0.0;
    int32_t co_cell = -1;
    int32_t nf = 0;
    if (r < len) {
        int32_t cell = pg_cells[r];
        double z = pg_stage[r];
        double psum = pg_pdiag[r] * (z - pg_stage0[r]);
        for (int k = pg_row_ptr[r] + 1; k < pg_row_ptr[r + 1]; ++k) {
            int32_t q = pg_col_idx[k];
            psum += pg_val[k] * (pg_stage[q] - pg_stage0[q]);
        }
        double ri = (pg_target[r] - vol_in[r]) - psum;
        pg_rhs[r] = ri;
        double dz = fabs(pg_delta[r]);
        if (!isfinite(z) || !isfinite(ri)) {
            nf = 1;
        } else {
            co_val = dz;
            co_cell = cell;
            if (z > static_cast<double>(cell_min_elev[cell])) {
                double cell_area = static_cast<double>(cell_surface_area[cell]);
                rd_val = fabs(ri) / fmax(surf_in[r], residual_area_fraction * cell_area);
                rd_cell = cell;
            }
        }
    }
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    __shared__ int32_t s_nf[256];
    int tid = threadIdx.x;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        DwReduceSummary out{};
        out.max_res_depth = s_rdv[0];
        out.max_res_cell = s_rdc[0];
        out.max_correction = s_cov[0];
        out.max_corr_cell = s_coc[0];
        out.nonfinite_flag = s_nf[0];
        block_out[blockIdx.x] = out;
    }
}

// Tier-1 PartialGrid direct solver (len <= 256): single-block FP64 dense Cholesky.
__global__ void dw_pg_cholesky_factor_kernel(int n,
                                             const int32_t* __restrict__ row_ptr,
                                             const int32_t* __restrict__ col_idx,
                                             const double* __restrict__ val,
                                             const double* __restrict__ orig_diag,
                                             double* L_row,
                                             double* L_col,
                                             double* inv_diag) {
    __shared__ double s_inv_k;
    int total = n * n;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) L_row[idx] = 0.0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            int j = col_idx[k];
            if (j <= i) L_row[i * n + j] = val[k];
        }
    }
    __syncthreads();
    for (int k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            double d = L_row[k * n + k];
            double orig_d = fabs(orig_diag[k]);
            if (!isfinite(d) || d <= 0.0) d = fmax(1e-15 * orig_d, 1e-30);
            double s = sqrt(d);
            L_row[k * n + k] = s;
            double inv_v = 1.0 / s;
            inv_diag[k] = inv_v;
            s_inv_k = inv_v;
        }
        __syncthreads();
        double inv_k = s_inv_k;
        for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
            L_row[i * n + k] *= inv_k;
        }
        __syncthreads();
        int m = n - (k + 1);
        int sq = m * m;
        for (int idx = threadIdx.x; idx < sq; idx += blockDim.x) {
            int r_off = idx / m;
            int c_off = idx - r_off * m;
            if (c_off <= r_off) {
                int i = k + 1 + r_off;
                int j = k + 1 + c_off;
                L_row[i * n + j] -= L_row[i * n + k] * L_row[j * n + k];
            }
        }
        __syncthreads();
    }
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int i = idx / n;
        int j = idx % n;
        L_col[j * n + i] = (j <= i) ? L_row[i * n + j] : 0.0;
    }
}

__global__ void dw_pg_cholesky_solve_kernel(int n,
                                            const double* __restrict__ L_row,
                                            const double* __restrict__ L_col,
                                            const double* __restrict__ inv_diag,
                                            const double* __restrict__ rhs,
                                            double* __restrict__ x_out) {
    __shared__ double s_vec[256];
    for (int i = threadIdx.x; i < n; i += blockDim.x) s_vec[i] = rhs[i];
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) s_vec[j] *= inv_diag[j];
        __syncthreads();
        double yj = s_vec[j];
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
            s_vec[i] -= L_col[j * n + i] * yj;
        }
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (threadIdx.x == 0) s_vec[j] *= inv_diag[j];
        __syncthreads();
        double xj = s_vec[j];
        for (int i = threadIdx.x; i < j; i += blockDim.x) {
            s_vec[i] -= L_row[j * n + i] * xj;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = s_vec[i];
}

// Tier-2 PartialGrid fast in-VRAM FP64 Jacobi-PCG kernels.
__global__ void dw_pg_pcg_init_kernel(int n,
                                      const double* __restrict__ inv_diag,
                                      const double* __restrict__ rhs,
                                      double* __restrict__ x,
                                      double* __restrict__ r,
                                      double* __restrict__ p,
                                      double* __restrict__ partials) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double rr = 0.0, rz = 0.0;
    if (i < n) {
        double bi = rhs[i];
        double zi = inv_diag[i] * bi;
        x[i] = 0.0;
        r[i] = bi;
        p[i] = zi;
        rr = bi * bi;
        rz = bi * zi;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = threadIdx.x;
    s_rr[tid] = rr;
    s_rz[tid] = rz;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rr[tid] += s_rr[tid + stride];
            s_rz[tid] += s_rz[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partials[blockIdx.x] = s_rr[0];
        partials[gridDim.x + blockIdx.x] = s_rz[0];
    }
}

__global__ void dw_pg_pcg_spmv_dot_kernel(int n,
                                          const int32_t* __restrict__ row_ptr,
                                          const int32_t* __restrict__ col_idx,
                                          const double* __restrict__ val,
                                          const double* __restrict__ p,
                                          double* __restrict__ q,
                                          double* __restrict__ partials) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double pq = 0.0;
    if (i < n) {
        int rs = row_ptr[i], re = row_ptr[i + 1];
        double sum = 0.0;
        for (int k = rs; k < re; ++k) sum += val[k] * __ldg(&p[col_idx[k]]);
        q[i] = sum;
        pq = p[i] * sum;
    }
    __shared__ double s_pq[256];
    int tid = threadIdx.x;
    s_pq[tid] = pq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_pq[tid] += s_pq[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = s_pq[0];
}

__global__ void dw_pg_pcg_update_xr_kernel(int n,
                                           const double* __restrict__ scalars,
                                           const double* __restrict__ inv_diag,
                                           const double* __restrict__ p,
                                           const double* __restrict__ q,
                                           double* __restrict__ x,
                                           double* __restrict__ r,
                                           double* __restrict__ z,
                                           double* __restrict__ partials) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double rz_old = scalars[1];
    double pq = scalars[2];
    double alpha = (isfinite(pq) && pq > 1e-300 && isfinite(rz_old)) ? (rz_old / pq) : 0.0;
    bool apply = isfinite(alpha) && alpha != 0.0;
    double rr = 0.0, rz = 0.0;
    if (i < n) {
        double rn = r[i];
        if (apply) {
            x[i] += alpha * p[i];
            rn -= alpha * q[i];
            r[i] = rn;
        }
        double zn = inv_diag[i] * rn;
        z[i] = zn;
        rr = rn * rn;
        rz = rn * zn;
    }
    __shared__ double s_rr[256];
    __shared__ double s_rz[256];
    int tid = threadIdx.x;
    s_rr[tid] = rr;
    s_rz[tid] = rz;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_rr[tid] += s_rr[tid + stride];
            s_rz[tid] += s_rz[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partials[blockIdx.x] = s_rr[0];
        partials[gridDim.x + blockIdx.x] = s_rz[0];
    }
}

__global__ void dw_pg_pcg_sum_partials_kernel(int num_blocks,
                                              int num_values,
                                              const double* __restrict__ partials,
                                              double* __restrict__ out) {
    __shared__ double sh[256];
    for (int v = 0; v < num_values; ++v) {
        const double* p = partials + static_cast<size_t>(v) * num_blocks;
        double s = 0.0;
        for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) s += p[b];
        sh[threadIdx.x] = s;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[v] = sh[0];
        __syncthreads();
    }
}

__global__ void dw_pg_pcg_p_update_kernel(int n,
                                          const double* __restrict__ rz_new_ptr,
                                          const double* __restrict__ rz_old_ptr,
                                          const double* __restrict__ z,
                                          double* __restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rz_new = *rz_new_ptr;
    double rz_old = *rz_old_ptr;
    double beta = (isfinite(rz_old) && rz_old > 1e-300 && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0;
    p[i] = (isfinite(beta) && beta != 0.0) ? (z[i] + beta * p[i]) : z[i];
}

__global__ void dw_apply_delta_kernel(int num_cells,
                                      const double* __restrict__ delta,
                                      double* __restrict__ stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_cells) {
        stage[i] += delta[i];
    }
}

// The prescribed ordinate is fixed during the solve. Both gradients use the
// current face coefficient, including the explicit part of the step.
__device__ __forceinline__ double dw_stage_gradient(double theta, double start,
                                                     double end, double boundary) {
    const double last = __dsub_rn(end, boundary);
    if (theta == 1.0) return last;
    return __dadd_rn(__dmul_rn(theta, last),
                     __dmul_rn(1.0 - theta, __dsub_rn(start, boundary)));
}

__global__ void dw_finish_discharge_kernel(int num_faces,
                                           int num_cells,
                                           const int32_t* __restrict__ face_cell_a,
                                           const int32_t* __restrict__ face_cell_b,
                                           const int8_t* __restrict__ face_boundary_sign,
                                           const uint8_t* __restrict__ face_type_step,
                                           const double* __restrict__ face_conductance,
                                           const double* __restrict__ face_bc_val,
                                           const double* __restrict__ stage,
                                           const double* __restrict__ prev_stage,
                                           double theta,
                                           double* __restrict__ discharge) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;

    uint8_t ftype = face_type_step[f];
    if (ftype == FU_GPU_DW_FACE_INTERIOR) {
        int32_t a = face_cell_a[f];
        int32_t b = face_cell_b[f];
        discharge[f] = face_conductance[f] * (__ldg(&stage[a]) - __ldg(&stage[b]));
    } else if (ftype == FU_GPU_DW_FACE_STAGE) {
        int32_t a = face_cell_a[f];
        int32_t b = face_cell_b[f];
        int32_t cell = (a < num_cells) ? a : b;
        double sign = static_cast<double>(face_boundary_sign[f]);
        discharge[f] = face_conductance[f] *
                       dw_stage_gradient(theta, prev_stage[cell], stage[cell], face_bc_val[f]) * sign;
    } else if (ftype == FU_GPU_DW_FACE_FLUX) {
        discharge[f] = face_bc_val[f];
    } else {
        discharge[f] = 0.0;
    }
}

__global__ void dw_clamp_stage_kernel(int num_cells,
                                      const float* __restrict__ cell_min_elev,
                                      double* __restrict__ stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_cells) {
        double zmin = static_cast<double>(cell_min_elev[i]);
        double z = stage[i];
        if (z < zmin) stage[i] = zmin;
    }
}

// Per-step water-surface envelope. The summary records the binary32 stage, so the comparison
// is made on the rounded value; strict comparisons keep the earliest day on ties, as the host
// per-step summary does.
__global__ void dw_envelope_start_kernel(int num_cells,
                                         float days,
                                         const double* __restrict__ stage,
                                         double* __restrict__ maximum,
                                         float* __restrict__ maximum_days,
                                         double* __restrict__ minimum,
                                         float* __restrict__ minimum_days) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_cells) {
        maximum[i] = static_cast<double>(static_cast<float>(stage[i]));
        maximum_days[i] = days;
        minimum[i] = DBL_MAX;
        minimum_days[i] = days;
    }
}

__global__ void dw_envelope_update_kernel(int num_cells,
                                          float days,
                                          const double* __restrict__ stage,
                                          double* __restrict__ maximum,
                                          float* __restrict__ maximum_days,
                                          double* __restrict__ minimum,
                                          float* __restrict__ minimum_days) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_cells) {
        double value = static_cast<double>(static_cast<float>(stage[i]));
        if (value > maximum[i]) {
            maximum[i] = value;
            maximum_days[i] = days;
        }
        if (value < minimum[i]) {
            minimum[i] = value;
            minimum_days[i] = days;
        }
    }
}

// Gather the watched cells' accepted and step-start stages and the watched faces' discharges
// into `out`, laid out [stage (cells) | start stage (cells) | discharge (faces)].
__global__ void dw_watch_gather_kernel(int cells,
                                       int faces,
                                       const int32_t* __restrict__ cell_idx,
                                       const int32_t* __restrict__ face_idx,
                                       const double* __restrict__ stage,
                                       const double* __restrict__ start_stage,
                                       const double* __restrict__ discharge,
                                       double* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        const int32_t c = cell_idx[i];
        out[i] = stage[c];
        out[cells + i] = start_stage[c];
    }
    if (i < faces) {
        out[2 * cells + i] = discharge[face_idx[i]];
    }
}

// ============================================================================
// Per-step face-velocity envelope. The velocity of the step just accepted is formed as the
// host output forms it from that step's forcing (`FaceForcing::output_velocity`), with every
// multiply and add rounded separately (no contraction), so a face's binary32 value is the
// host's for the same step state.
// ============================================================================

__device__ __forceinline__ float dw_output_face_velocity(
    int f,
    int num_cells,
    double theta,
    double manning_scale,
    double min_face_radius_ft,
    double gradient_root_floor,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int8_t* __restrict__ face_boundary_sign,
    const uint8_t* __restrict__ face_is_boundary,
    const float* __restrict__ face_length,
    const float* __restrict__ face_min_elev,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ face_output_inv_dist,
    const int32_t* __restrict__ grad_row_ptr,
    const int32_t* __restrict__ grad_nbr_face,
    const double* __restrict__ grad_weight,
    const uint32_t* __restrict__ fhtab_offsets,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    const uint8_t* __restrict__ face_seg_hints,
    const uint8_t* __restrict__ face_type_step,
    const uint8_t* __restrict__ face_is_nd,
    const double* __restrict__ face_flow_area,
    const double* __restrict__ face_conductance,
    const double* __restrict__ face_pressure_factor,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ face_normal_grad,
    const double* __restrict__ face_nd_report,
    const double* __restrict__ stage,
    const double* __restrict__ prev_stage,
    const double* __restrict__ discharge) {
    const uint8_t ftype = face_type_step[f];
    const double area = face_flow_area[f];
    const double q = discharge[f];
    // `FaceForcing::velocity`: the discharge over the flow area, zero without an area.
    const float plain = static_cast<float>((area > 0.0) ? __ddiv_rn(q, area) : 0.0);
    if (ftype == FU_GPU_DW_FACE_INTERIOR) {
        // A negative weir section reverses only the reported velocity.
        if (area < 0.0) return static_cast<float>(__ddiv_rn(q, area));
        if (face_conductance[f] > 0.0 && q == 0.0) return -0.0f;
        return plain;
    }
    const int32_t a = face_cell_a[f];
    const int32_t b = face_cell_b[f];
    const int32_t cell = (a < num_cells) ? a : b;
    const double sign = static_cast<double>(face_boundary_sign[f]);
    if (ftype == FU_GPU_DW_FACE_STAGE) {
        if (!(area > 0.0)) return plain;
        // Binary32 stage-line flow over the binary32 area.
        const double inv_out = face_output_inv_dist[f];
        const double line = __dmul_rn(
            face_pressure_factor[f],
            dw_stage_gradient(theta, __dmul_rn(prev_stage[cell], inv_out),
                              __dmul_rn(stage[cell], inv_out), __dmul_rn(face_bc_val[f], inv_out)));
        return __fdiv_rn(static_cast<float>(__dmul_rn(sign, line)), static_cast<float>(area));
    }
    if (ftype == FU_GPU_DW_FACE_FLUX) {
        if (face_is_nd[f] != 0u && face_nd_report) {
            return __fdiv_rn(static_cast<float>(face_nd_report[f]),
                             static_cast<float>(fmax(area, 1e-10)));
        }
        if (q == 0.0) return static_cast<float>(q);
        return plain;
    }
    // A closed face: an interior face below the radius floor reports zero; a closed perimeter
    // face reports the velocity of the step its cell drains below the face invert.
    if (face_is_boundary[f] == 0u) return 0.0f;
    const double invert = static_cast<double>(face_min_elev[f]);
    const double previous = prev_stage[cell];
    if (previous <= invert) return 0.0f;
    uint8_t hint = face_seg_hints[f];
    double sec_area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_csr_hint(
        f, static_cast<double>(face_length[f]), previous, manning_scale,
        fhtab_offsets, fhtab_z, fhtab_a, fhtab_p, fhtab_n, &hint,
        sec_area, manning_n, radius);
    if (sec_area <= 0.0 || radius <= min_face_radius_ft) return 0.0f;
    double conveyance = 0.0;
    if (manning_n > 0.0) {
        const double c = cbrt_no_fma(radius);
        conveyance = __dmul_rn(__ddiv_rn(__dmul_rn(c, c), manning_n), sec_area);
    }
    const double current = stage[cell];
    const double ghost = fmax(current, invert);
    const double difference = (sign > 0.0) ? __dsub_rn(ghost, current) : __dsub_rn(current, ghost);
    const int gs = grad_row_ptr[f];
    const int ge = grad_row_ptr[f + 1];
    const int tail = gs + ((ge - gs) / 4) * 4;
    double parallel = 0.0;
    for (int k = gs; k < tail; k += 4) {
        const double p0 = __dmul_rn(grad_weight[k], face_normal_grad[grad_nbr_face[k]]);
        const double p1 = __dmul_rn(grad_weight[k + 1], face_normal_grad[grad_nbr_face[k + 1]]);
        const double p2 = __dmul_rn(grad_weight[k + 2], face_normal_grad[grad_nbr_face[k + 2]]);
        const double p3 = __dmul_rn(grad_weight[k + 3], face_normal_grad[grad_nbr_face[k + 3]]);
        parallel = __dadd_rn(parallel, __dadd_rn(__dadd_rn(p0, p2), __dadd_rn(p1, p3)));
    }
    for (int k = ge - 1; k >= tail; --k) {
        parallel = __dadd_rn(parallel, __dmul_rn(grad_weight[k], face_normal_grad[grad_nbr_face[k]]));
    }
    const double perp = face_normal_grad[f];
    const double root = fmax(
        sqrt(sqrt(__dadd_rn(__dmul_rn(perp, perp), __dmul_rn(parallel, parallel)))),
        gradient_root_floor);
    const double flow =
        __dmul_rn(__dmul_rn(-__ddiv_rn(conveyance, root), face_inv_dist[f]), difference);
    return static_cast<float>(__ddiv_rn(flow, sec_area));
}

__global__ void dw_velocity_envelope_start_kernel(int num_faces,
                                                  float days,
                                                  float* __restrict__ maximum,
                                                  float* __restrict__ maximum_days,
                                                  float* __restrict__ minimum,
                                                  float* __restrict__ minimum_days,
                                                  uint8_t* __restrict__ started) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < num_faces) {
        maximum[f] = 0.0f;
        maximum_days[f] = days;
        minimum[f] = 3.4e38f;
        minimum_days[f] = days;
        started[f] = 0u;
    }
}

__global__ void dw_velocity_envelope_update_kernel(
    int num_faces,
    int num_cells,
    float days,
    int solved,
    double theta,
    double manning_scale,
    double min_face_radius_ft,
    double gradient_root_floor,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int8_t* __restrict__ face_boundary_sign,
    const uint8_t* __restrict__ face_is_boundary,
    const float* __restrict__ face_length,
    const float* __restrict__ face_min_elev,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ face_output_inv_dist,
    const int32_t* __restrict__ grad_row_ptr,
    const int32_t* __restrict__ grad_nbr_face,
    const double* __restrict__ grad_weight,
    const uint32_t* __restrict__ fhtab_offsets,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    const uint8_t* __restrict__ face_seg_hints,
    const uint8_t* __restrict__ face_type_step,
    const uint8_t* __restrict__ face_is_nd,
    const double* __restrict__ face_flow_area,
    const double* __restrict__ face_conductance,
    const double* __restrict__ face_pressure_factor,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ face_normal_grad,
    const double* __restrict__ face_nd_report,
    const double* __restrict__ stage,
    const double* __restrict__ prev_stage,
    const double* __restrict__ discharge,
    float* __restrict__ maximum,
    float* __restrict__ maximum_days,
    float* __restrict__ minimum,
    float* __restrict__ minimum_days,
    uint8_t* __restrict__ started) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;
    const float v = dw_output_face_velocity(
        f, num_cells, theta, manning_scale, min_face_radius_ft, gradient_root_floor,
        face_cell_a, face_cell_b, face_boundary_sign, face_is_boundary, face_length,
        face_min_elev, face_inv_dist, face_output_inv_dist, grad_row_ptr, grad_nbr_face,
        grad_weight, fhtab_offsets, fhtab_z, fhtab_a, fhtab_p, fhtab_n,
        face_seg_hints, face_type_step, face_is_nd, face_flow_area, face_conductance,
        face_pressure_factor, face_bc_val, face_normal_grad, face_nd_report, stage,
        prev_stage, discharge);
    if (v != 0.0f) {
        // The first nonzero velocity only starts the record (the native maximum starts at zero).
        if (started[f] != 0u) {
            if (fabsf(v) > fabsf(maximum[f])) {
                maximum[f] = v;
                maximum_days[f] = days;
            }
        } else {
            started[f] = 1u;
        }
    }
    if (solved != 0 && fabsf(v) < fabsf(minimum[f])) {
        minimum[f] = v;
        minimum_days[f] = days;
    }
}

// ============================================================================
// Dry-step rule: a step that starts with every cell at or below its minimum elevation, with no
// cell source, no prescribed flow into a cell and no conducting stage face above its cell, is
// not solved (`dw.rs::dry_and_unfed`). Any violation writes 1 to `wet` (cleared beforehand).
// ============================================================================
__global__ void dw_dry_check_kernel(int num_cells,
                                    int num_faces,
                                    const float* __restrict__ cell_min_elev,
                                    const double* __restrict__ stage,
                                    const double* __restrict__ source_rates,
                                    const int32_t* __restrict__ face_cell_a,
                                    const int32_t* __restrict__ face_cell_b,
                                    const int8_t* __restrict__ face_boundary_sign,
                                    const uint8_t* __restrict__ face_type_step,
                                    const double* __restrict__ face_conductance,
                                    const double* __restrict__ face_bc_val,
                                    int32_t* __restrict__ wet) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool fed = false;
    if (i < num_cells) {
        fed = !(stage[i] <= static_cast<double>(cell_min_elev[i])) ||
              (source_rates && source_rates[i] != 0.0);
    }
    if (!fed && i < num_faces) {
        const uint8_t ftype = face_type_step[i];
        if (ftype == FU_GPU_DW_FACE_FLUX || ftype == FU_GPU_DW_FACE_STAGE) {
            const int32_t a = face_cell_a[i];
            const int32_t b = face_cell_b[i];
            const bool boundary = (a >= num_cells) || (b >= num_cells);
            const int32_t cell = (a < num_cells) ? a : b;
            if (ftype == FU_GPU_DW_FACE_FLUX) {
                const double q = face_bc_val[i];
                fed = boundary ? (static_cast<double>(face_boundary_sign[i]) * q < 0.0) : (q != 0.0);
            } else {
                fed = boundary && face_conductance[i] > 0.0 && face_bc_val[i] > stage[cell];
            }
        }
    }
    if (fed) *wet = 1;
}

// The discharge of a dry step that is not solved: the prescribed flows, zero elsewhere.
__global__ void dw_dry_discharge_kernel(int num_faces,
                                        const uint8_t* __restrict__ face_type_step,
                                        const double* __restrict__ face_bc_val,
                                        double* __restrict__ discharge) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < num_faces) {
        discharge[f] = (face_type_step[f] == FU_GPU_DW_FACE_FLUX) ? face_bc_val[f] : 0.0;
    }
}

// ============================================================================
// Per-step report: largest face Courant number over every face and the theta-weighted
// boundary volumes of the stage and normal-depth faces, matching the host forcing
// formulas (face velocity from the step-start flow area; stage-line flow from the
// pressure factor and the output inverse distance at the accepted stage).
__global__ void dw_report_kernel(
    int num_faces,
    int num_cells,
    double dt,
    double theta,
    const int32_t* __restrict__ face_cell_a,
    const int32_t* __restrict__ face_cell_b,
    const int8_t* __restrict__ face_boundary_sign,
    const double* __restrict__ face_inv_dist,
    const double* __restrict__ face_output_inv_dist,
    const uint8_t* __restrict__ face_type_step,
    const uint8_t* __restrict__ face_is_nd,
    const double* __restrict__ face_flow_area,
    const double* __restrict__ face_pressure_factor,
    const double* __restrict__ face_bc_val,
    const double* __restrict__ stage,
    const double* __restrict__ discharge,
    const double* __restrict__ prev_discharge,
    const double* __restrict__ prev_stage,
    DwReportSummary* __restrict__ block_out) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;

    double courant = 0.0;
    int32_t courant_face = -1;
    double vol_in = 0.0;
    double vol_out = 0.0;

    if (f < num_faces) {
        double area = fabs(face_flow_area[f]);
        double velocity = (area > 0.0) ? (discharge[f] / area) : 0.0;
        double c = fabs(velocity) * dt * face_inv_dist[f];
        if (c > 0.0) {
            courant = c;
            courant_face = f;
        }
        uint8_t ftype = face_type_step[f];
        if (ftype == FU_GPU_DW_FACE_STAGE ||
            (ftype == FU_GPU_DW_FACE_FLUX && face_is_nd[f] != 0u)) {
            double sign = static_cast<double>(face_boundary_sign[f]);
            double weighted;
            if (ftype == FU_GPU_DW_FACE_STAGE) {
                int32_t a = face_cell_a[f];
                int32_t b = face_cell_b[f];
                int32_t cell = (a < num_cells) ? a : b;
                double inv_out = face_output_inv_dist[f];
                weighted = face_pressure_factor[f] *
                           dw_stage_gradient(theta, prev_stage[cell] * inv_out,
                                             stage[cell] * inv_out, face_bc_val[f] * inv_out);
            } else {
                weighted = theta * (sign * discharge[f]) + (1.0 - theta) * sign * prev_discharge[f];
            }
            double volume = weighted * dt;
            if (volume > 0.0) {
                vol_out = volume;
            } else {
                vol_in = -volume;
            }
        }
    }

    __shared__ double s_c[256];
    __shared__ int32_t s_f[256];
    __shared__ double s_in[256];
    __shared__ double s_out[256];

    int tid = threadIdx.x;
    s_c[tid] = courant;
    s_f[tid] = courant_face;
    s_in[tid] = vol_in;
    s_out[tid] = vol_out;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_max_cell_dev(s_c[tid], s_f[tid], s_c[tid + stride], s_f[tid + stride]);
            s_in[tid] += s_in[tid + stride];
            s_out[tid] += s_out[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        DwReportSummary out{};
        out.max_courant = s_c[0];
        out.max_courant_face = s_f[0];
        out.vol_in = s_in[0];
        out.vol_out = s_out[0];
        block_out[blockIdx.x] = out;
    }
}

__global__ void dw_report_finalize_kernel(int num_blocks,
                                          const DwReportSummary* __restrict__ block_in,
                                          DwReportSummary* __restrict__ final_out) {
    double courant = 0.0;
    int32_t courant_face = -1;
    double vol_in = 0.0;
    double vol_out = 0.0;

    for (int idx = threadIdx.x; idx < num_blocks; idx += blockDim.x) {
        DwReportSummary b = block_in[idx];
        merge_max_cell_dev(courant, courant_face, b.max_courant, b.max_courant_face);
        vol_in += b.vol_in;
        vol_out += b.vol_out;
    }

    __shared__ double s_c[256];
    __shared__ int32_t s_f[256];
    __shared__ double s_in[256];
    __shared__ double s_out[256];

    int tid = threadIdx.x;
    s_c[tid] = courant;
    s_f[tid] = courant_face;
    s_in[tid] = vol_in;
    s_out[tid] = vol_out;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_max_cell_dev(s_c[tid], s_f[tid], s_c[tid + stride], s_f[tid + stride]);
            s_in[tid] += s_in[tid + stride];
            s_out[tid] += s_out[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        DwReportSummary out{};
        out.max_courant = s_c[0];
        out.max_courant_face = s_f[0];
        out.vol_in = s_in[0];
        out.vol_out = s_out[0];
        *final_out = out;
    }
}

// Host Helpers: CSR Packing & Strictly-Lower Off-Diagonal CSR
// ============================================================================

// The ABI already supplies exact CSR columns. Own them until every pooled
// upload has finished. Keep the existing range check, including empty rows.
struct PackedCellHtab {
    std::vector<uint32_t> offsets;
    std::vector<float> elev, vol;
};
struct PackedFaceHtab {
    std::vector<uint32_t> offsets;
    std::vector<float> elev, area, perim, manning_n;
};

static bool copy_offsets(int32_t n, const uint32_t* src, std::vector<uint32_t>& dst) {
    if (src[0] != 0) return false;
    for (int32_t i = 0; i < n; ++i) {
        if (src[i + 1] < src[i] || src[i + 1] - src[i] > UINT16_MAX) return false;
    }
    dst.assign(src, src + static_cast<size_t>(n) + 1);
    return true;
}

static void build_lower_off_diag(int32_t n,
                                 const int32_t* u_row_ptr,
                                 const int32_t* u_col_idx,
                                 std::vector<int32_t>& l_row_ptr,
                                 std::vector<int32_t>& l_col_idx,
                                 std::vector<int32_t>& l_val_slot) {
    std::vector<int32_t> deg(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = u_row_ptr[i] + 1; k < u_row_ptr[i + 1]; ++k) {
            deg[static_cast<size_t>(u_col_idx[k])]++;
        }
    }
    l_row_ptr.resize(static_cast<size_t>(n) + 1);
    l_row_ptr[0] = 0;
    for (int32_t i = 0; i < n; ++i) {
        l_row_ptr[static_cast<size_t>(i + 1)] = l_row_ptr[static_cast<size_t>(i)] + deg[static_cast<size_t>(i)];
    }
    int32_t l_nnz = l_row_ptr[static_cast<size_t>(n)];
    l_col_idx.resize(static_cast<size_t>(l_nnz));
    l_val_slot.resize(static_cast<size_t>(l_nnz));
    std::vector<int32_t> cursor(l_row_ptr.begin(), l_row_ptr.begin() + n);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = u_row_ptr[i] + 1; k < u_row_ptr[i + 1]; ++k) {
            int32_t j = u_col_idx[k];
            int32_t pos = cursor[static_cast<size_t>(j)]++;
            l_col_idx[static_cast<size_t>(pos)] = i;
            l_val_slot[static_cast<size_t>(pos)] = k;
        }
    }
}

// What a session's creation derives from the static mesh arrays.
struct HostStatics {
    PackedCellHtab cell;
    PackedFaceHtab face;
    // Strictly-lower off-diagonal CSR for the atomic-free symmetric P*z.
    std::vector<int32_t> l_row_ptr, l_col_idx, l_val_slot;
    // The large static arrays as the shared pools know them (shared buffers on).
    std::vector<fu_agmg_internal::SharedDigest> digests;
    std::map<const void*, size_t> digest_index;

    bool build(const FuGpuDwMeshDesc& mesh, bool pooled) {
        const int32_t n = mesh.num_cells, nf = mesh.num_faces;
        if (!copy_offsets(n, mesh.cell_htab_offsets, cell.offsets) ||
            !copy_offsets(nf, mesh.face_htab_offsets, face.offsets)) return false;
        if (const auto count = cell.offsets.back()) {
            if (!mesh.cell_htab_elev || !mesh.cell_htab_vol) return false;
            cell.elev.assign(mesh.cell_htab_elev, mesh.cell_htab_elev + count);
            cell.vol.assign(mesh.cell_htab_vol, mesh.cell_htab_vol + count);
        }
        if (const auto count = face.offsets.back()) {
            if (!mesh.face_htab_elev || !mesh.face_htab_area || !mesh.face_htab_perim ||
                !mesh.face_htab_manning_n) return false;
            face.elev.assign(mesh.face_htab_elev, mesh.face_htab_elev + count);
            face.area.assign(mesh.face_htab_area, mesh.face_htab_area + count);
            face.perim.assign(mesh.face_htab_perim, mesh.face_htab_perim + count);
            face.manning_n.assign(mesh.face_htab_manning_n, mesh.face_htab_manning_n + count);
        }
        build_lower_off_diag(n, mesh.upper_row_ptr, mesh.upper_col_idx,
                             l_row_ptr, l_col_idx, l_val_slot);
        if (!pooled) return true;
        const size_t sn = static_cast<size_t>(n), sf = static_cast<size_t>(nf);
        const size_t u_nnz = static_cast<size_t>(mesh.upper_nnz);
        const size_t grad_nnz = static_cast<size_t>(mesh.grad_row_ptr[nf]);
        const std::pair<const void*, size_t> arrays[] = {
            {mesh.cell_own_bed ? mesh.cell_own_bed : mesh.cell_min_elev, sn * 4},
            {mesh.cell_min_elev, sn * 4}, {mesh.cell_surface_area, sn * 4},
            {mesh.upper_row_ptr, (sn + 1) * 4}, {mesh.upper_col_idx, u_nnz * 4},
            {l_row_ptr.data(), (sn + 1) * 4}, {l_col_idx.data(), l_col_idx.size() * 4},
            {l_val_slot.data(), l_val_slot.size() * 4},
            {mesh.face_cell_a, sf * 4}, {mesh.face_cell_b, sf * 4}, {mesh.face_length, sf * 4},
            {mesh.face_min_elev, sf * 4}, {mesh.face_inv_dist, sf * 8},
            {mesh.face_output_inv_dist, sf * 8}, {mesh.face_upper_slot, sf * 4},
            {mesh.cell_face_offsets, (sn + 1) * 4},
            {mesh.cell_face_entries, static_cast<size_t>(mesh.cell_face_offsets[n]) * 4},
            {mesh.grad_row_ptr, (sf + 1) * 4}, {mesh.grad_nbr_face, grad_nnz * 4},
            {mesh.grad_weight, grad_nnz * 8},
            {cell.elev.data(), cell.elev.size() * 4}, {cell.vol.data(), cell.vol.size() * 4},
            {face.elev.data(), face.elev.size() * 4}, {face.area.data(), face.area.size() * 4},
            {face.perim.data(), face.perim.size() * 4},
            {face.manning_n.data(), face.manning_n.size() * 4},
        };
        digests.clear();
        for (const auto& a : arrays) {
            digest_index[a.first] = digests.size();
            digests.push_back(fu_agmg_internal::shared_digest(a.first, a.second));
        }
        return true;
    }
};

// The host statics of a mesh; null (with the error set) for a malformed table. Sessions being
// created at the same time from the same arrays hold one copy. The key is the arrays' addresses:
// an entry lives only while a creation uses it, and that creation's caller keeps the arrays alive
// and unchanged, so equal addresses are equal arrays.
static std::shared_ptr<const HostStatics> host_statics(const FuGpuDwMeshDesc& mesh, bool pooled) {
    struct Slot {
        std::mutex mutex;
        bool built = false;
        HostStatics value;
    };
    if (!pooled) {
        auto own = std::make_shared<HostStatics>();
        return own->build(mesh, false) ? own : nullptr;
    }
    static std::mutex slots_mutex;
    static std::map<std::vector<uintptr_t>, std::weak_ptr<Slot>> slots;
    std::vector<uintptr_t> key{static_cast<uintptr_t>(mesh.num_cells),
                               static_cast<uintptr_t>(mesh.num_faces),
                               static_cast<uintptr_t>(mesh.upper_nnz)};
    for (const void* p : std::initializer_list<const void*>{
             mesh.cell_min_elev, mesh.cell_own_bed, mesh.cell_surface_area, mesh.upper_row_ptr,
             mesh.upper_col_idx,
             mesh.face_cell_a, mesh.face_cell_b, mesh.face_length, mesh.face_min_elev,
             mesh.face_inv_dist, mesh.face_output_inv_dist, mesh.face_upper_slot,
             mesh.cell_face_offsets, mesh.cell_face_entries, mesh.grad_row_ptr,
             mesh.grad_nbr_face, mesh.grad_weight, mesh.cell_htab_offsets, mesh.cell_htab_elev,
             mesh.cell_htab_vol, mesh.face_htab_offsets, mesh.face_htab_elev,
             mesh.face_htab_area, mesh.face_htab_perim, mesh.face_htab_manning_n}) {
        key.push_back(reinterpret_cast<uintptr_t>(p));
    }
    std::shared_ptr<Slot> slot;
    {
        std::lock_guard<std::mutex> lock(slots_mutex);
        for (auto it = slots.begin(); it != slots.end();) {
            it = it->second.expired() ? slots.erase(it) : std::next(it);
        }
        slot = slots[key].lock();
        if (!slot) {
            slot = std::make_shared<Slot>();
            slots[key] = slot;
        }
    }
    std::lock_guard<std::mutex> lock(slot->mutex);
    if (!slot->built && !slot->value.build(mesh, true)) return nullptr;
    slot->built = true;
    return std::shared_ptr<const HostStatics>(slot, &slot->value);
}

} // namespace

// Device uniform rainfall with optional SCS curve-number loss. Arithmetic mirrors the host
// loss step in binary64 with round-to-nearest intrinsics (no FMA contraction). Writes the
// per-cell volumetric source (excess rate x surface area, ft^3/s) and one partial sum of it
// per block; `dw_rain_sum_kernel` adds the partials in block order.
__device__ __forceinline__ double dw_block_sum(double v) {
    __shared__ double sh[256];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] = __dadd_rn(sh[threadIdx.x], sh[threadIdx.x + stride]);
        __syncthreads();
    }
    return sh[0];
}

__global__ void dw_rain_cn_kernel(int num_cells, double uniform_rate, bool gridded, double dt,
                                       int has_cn, double cn_reset_seconds, int cn_native_rounding,
                                       const double* __restrict__ cn_retention,
                                       const double* __restrict__ cn_abstraction,
                                       const double* __restrict__ cn_minimum_rate,
                                       const double* __restrict__ cn_pervious,
                                       const float* __restrict__ cell_surface_area,
                                       double* __restrict__ st_rainfall,
                                       double* __restrict__ st_infiltrated,
                                       double* __restrict__ st_excess,
                                       double* __restrict__ st_dry_seconds,
                                       double* __restrict__ st_excess_total,
                                       double* __restrict__ st_rate,
                                       double* __restrict__ st_excess_rate,
                                       double* __restrict__ source_rates,
                                       double* __restrict__ block_sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double source = 0.0;
    if (i < num_cells) {
        // Each thread consumes its own gross value before replacing it with ft^3/s.
        const double gross_rate = gridded ? source_rates[i] : uniform_rate;
        double excess_rate = gross_rate;
        if (has_cn) {
            const double pervious = cn_pervious[i];
            double infiltration = 0.0;
            if (pervious <= 0.0) {
                double e = __dsub_rn(gross_rate, __dmul_rn(pervious, 0.0));
                e = (e > 0.0) ? e : 0.0;
                st_excess_total[i] = __dadd_rn(st_excess_total[i], __dmul_rn(e, dt));
            } else {
                const double retention = cn_retention[i];
                const double abstraction = cn_abstraction[i];
                const double minimum_rate = cn_minimum_rate[i];
                double rainfall = st_rainfall[i];
                double infiltrated = st_infiltrated[i];
                double excess = st_excess[i];
                double dry_seconds = st_dry_seconds[i];
                const double rain = __dmul_rn(gross_rate, dt);
                const double per_second = __ddiv_rn(1.0, dt);
                const double rainfall_new = __dadd_rn(rainfall, rain);
                if (rainfall_new > abstraction) {
                    const double available = __dsub_rn(rainfall_new, abstraction);
                    const double denom = cn_native_rounding
                        ? __dadd_rn(available, retention)
                        : __dsub_rn(__dadd_rn(retention, rainfall_new), abstraction);
                    const double scs = __ddiv_rn(__dmul_rn(available, available), denom);
                    double rate = __dmul_rn(__dsub_rn(__dadd_rn(excess, rain), scs), per_second);
                    rate = fmin(fmax(rate, minimum_rate), __dmul_rn(rain, per_second));
                    infiltrated = __dadd_rn(infiltrated, __dmul_rn(rate, dt));
                    excess = __dsub_rn(rainfall_new, infiltrated);
                    infiltration = rate;
                } else {
                    infiltrated = __dadd_rn(infiltrated, rain);
                    excess = 0.0;
                    infiltration = __dmul_rn(rain, per_second);
                }
                rainfall = rainfall_new;
                double e = __dsub_rn(gross_rate, __dmul_rn(pervious, infiltration));
                e = (e > 0.0) ? e : 0.0;
                st_excess_total[i] = __dadd_rn(st_excess_total[i], __dmul_rn(e, dt));
                if (rain < 1e-30) {
                    if (__dadd_rn(dry_seconds, dt) > cn_reset_seconds) {
                        rainfall = 0.0;
                        infiltrated = 0.0;
                        excess = 0.0;
                        dry_seconds = 0.0;
                    } else {
                        dry_seconds = __dadd_rn(dry_seconds, dt);
                    }
                } else {
                    dry_seconds = 0.0;
                }
                st_rainfall[i] = rainfall;
                st_infiltrated[i] = infiltrated;
                st_excess[i] = excess;
                st_dry_seconds[i] = dry_seconds;
            }
            double e = __dsub_rn(gross_rate, __dmul_rn(pervious, infiltration));
            excess_rate = (e > 0.0) ? e : 0.0;
            st_rate[i] = infiltration;
            st_excess_rate[i] = excess_rate;
        }
        source = __dmul_rn(excess_rate, static_cast<double>(cell_surface_area[i]));
        source_rates[i] = source;
    }
    if (gridded) return;
    double total = dw_block_sum(source);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = total;
}

// Gridded sources previously used Rust iterator::sum in original cell order.
// Coalesce the reads, but keep one FP64 add chain (including its initial -0).
__global__ void dw_ordered_sum(int n, const double* rates, double* result) {
    __shared__ double tile[256];
    double sum = -0.0;
    for (int base = 0; base < n; base += 256) {
        if (base + threadIdx.x < n) tile[threadIdx.x] = rates[base + threadIdx.x];
        __syncthreads();
        if (threadIdx.x == 0) {
            const int count = min(n - base, 256);
            #pragma unroll 16
            for (int j = 0; j < count; ++j) sum = __dadd_rn(sum, tile[j]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = sum;
}

__global__ void dw_rain_sum_kernel(int num_blocks, const double* __restrict__ block_sums,
                                   double* __restrict__ out) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int base = 0; base < num_blocks; base += 256) {
        int idx = base + static_cast<int>(threadIdx.x);
        sh[threadIdx.x] = (idx < num_blocks) ? block_sums[idx] : 0.0;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) sh[threadIdx.x] = __dadd_rn(sh[threadIdx.x], sh[threadIdx.x + stride]);
            __syncthreads();
        }
        if (threadIdx.x == 0) s = __dadd_rn(s, sh[0]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s;
}

// Calibration-region perimeter values of one step: the final face factor at the accepted
// (clamped) stage for an interior face, else the face discharge. Operation order matches the
// host region tally (difference, inverse distance, then factor).
__global__ void dw_region_flow_kernel(int count,
                                      const int32_t* __restrict__ region_faces,
                                      const int32_t* __restrict__ face_cell_a,
                                      const int32_t* __restrict__ face_cell_b,
                                      const uint8_t* __restrict__ face_type_step,
                                      const double* __restrict__ face_pressure_factor,
                                      const double* __restrict__ face_inv_dist,
                                      const double* __restrict__ stage,
                                      const double* __restrict__ discharge,
                                      double* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int f = region_faces[i];
    if (face_type_step[f] == FU_GPU_DW_FACE_INTERIOR) {
        double gradient = __dmul_rn(__dsub_rn(stage[face_cell_a[f]], stage[face_cell_b[f]]),
                                    face_inv_dist[f]);
        out[i] = __dmul_rn(face_pressure_factor[f], gradient);
    } else {
        out[i] = discharge[f];
    }
}

// The exact host factor behind a Tier 3 partial-grid solve that misses its tolerance
// (`pg_host_cholesky.h`).
using fu_pg::PG_HOST_CHOLESKY_MAX_ENTRIES;
using fu_pg::PgHostCholesky;

// A small device array that is replaced as a whole; it grows and never shrinks.
template <typename T>
struct DwUpload {
    T* data = nullptr;
    size_t cap = 0;
    // Waits for the copy, so `src` may change afterwards.
    cudaError_t set(const T* src, size_t count, size_t& bytes, cudaStream_t stream) {
        if (count > cap) {
            release();
            const size_t want = count + count / 2;
            const cudaError_t rc = cudaMalloc(&data, want * sizeof(T));
            if (rc != cudaSuccess) return rc;
            cap = want;
            bytes += want * sizeof(T);
        }
        if (count == 0) return cudaSuccess;
        const cudaError_t rc =
            cudaMemcpyAsync(data, src, count * sizeof(T), cudaMemcpyHostToDevice, stream);
        return rc == cudaSuccess ? cudaStreamSynchronize(stream) : rc;
    }
    void release() {
        if (data) cudaFree(data);
        data = nullptr;
        cap = 0;
    }
};

struct FuGpuDwHandle {
    FuGpuDwConfig cfg{};
    std::string last_error;

    int32_t num_cells = 0;
    int32_t num_total_cells = 0;
    int32_t num_faces = 0;
    int32_t upper_nnz = 0;
    int32_t num_reduce_blocks = 0;
    int32_t num_face_blocks = 0;
    uint64_t dw_vram_bytes = 0;
    // Where `g_sessions` counts this session, and the hierarchy estimate still reserved there.
    enum class Booking { None, Creating, Live };
    Booking booking = Booking::None;
    uint64_t admit_reserved = 0;
    // 32-cell active-tile mask & buffer dedup (default on; FAST_UNSTEADY_GPU_VRAM_ACTIVE=0 disables).
    bool vram_active = true;
    bool enable_partial_grid = true;
    // Local re-solve rule (FAST_UNSTEADY_GPU_DW_LOCAL_RULE). `solve` (0): each local solve is
    // one outer iteration and keeps the matrix of the first. `outer` (1): the rule of
    // the host's `dw_partial.rs`, see `try_partial_correction_outer`; the default.
    int32_t local_rule = DW_LOCAL_RULE_DEFAULT;
    uint32_t* d_tile_active = nullptr;

    // Unmasked outer-2 skip (FAST_UNSTEADY_GPU_DW_OUTER2_SKIP, default off): 0 off, 1 the step's
    // volume tolerance, 2 the explicit residual-depth threshold `outer2_skip_tol` (ft). Opt-in:
    // the skipped outer 2 still moved WSE beyond the parity tolerances on the test meshes.
    int32_t outer2_skip_mode = 0;
    double outer2_skip_tol = 0.0;
    // Certified-inexact Krylov stop (FAST_UNSTEADY_GPU_DW_CERT_TOL, ft; default 1e-6, 0/off
    // disables): the embedded solver also stops once an estimate of max_i |e_i| (ft) of the linear
    // solve is at most min(cert_tol, 1e-3 x the step's volume tolerance). The estimate is
    // `legacy-floor` (default: max_i |r_i| / max(surf_i, 0.1 |Omega_i|), fast, but not a bound on
    // sliver and dry rows), `schur-collatz` (1-ring Schur-Collatz barrier, sound there too) or
    // `row-sum` (Collatz row-sum bound). FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1 selects
    // `schur-collatz`; FAST_UNSTEADY_GPU_DW_CERT_MODE names one directly. The last row evaluation
    // writes the per-row weights to `d_cert_inv_area` and, for `schur-collatz`, the sliver
    // candidates to `d_cert_cand`.
    double cert_tol = 1e-6;
    double cert_tol_active = -1.0; // tolerance last handed to the embedded solver
    bool selective = false;
    double* d_cert_inv_area = nullptr;
    int32_t cert_mode = fu_agmg_internal::default_cert_mode();
    bool cert_enclosure = false; // `enclosure`: `cert_mode` is schur-collatz and each solution is checked
    uint8_t* d_cert_cand = nullptr;
    // Front-local nonlinear pre-collapse (FAST_UNSTEADY_GPU_DW_ASPIN, default off): one pass
    // per outer iteration after an inner solve; the step may then end without another full
    // solve only when the unmasked residual depth is below `aspin_polish_tol` (ft). On the 980k
    // mesh it cut outer-1 full solves from 3.68 to 2.04 per step but settled on iterates whose
    // window envelope sat further from native 1c than the default path, so it stays opt-in.
    bool aspin_enabled = false;
    int32_t aspin_hops = 3;
    int32_t aspin_max_iters = 8;
    int32_t aspin_max_cells = 60000;
    int32_t aspin_max_passes = 1;
    double aspin_tol_factor = 1e-4;
    double aspin_polish_tol = 1e-5;

    // Opt-in outer-loop diagnostics (FAST_UNSTEADY_DW_DIAG=1), printed once at destroy.
    struct Diag {
        bool enabled = false;
        uint64_t steps = 0;
        uint64_t solves_o1 = 0;        // full-mesh solves in outer iteration 1
        uint64_t solves_o2 = 0;        // full-mesh solves in later outer iterations
        uint64_t krylov_o1 = 0;
        uint64_t krylov_o2 = 0;
        double solve_ms_o1 = 0.0;
        double solve_ms_o2 = 0.0;
        uint64_t o1_newton_hist[5] = {0, 0, 0, 0, 0}; // outer-1 solves: 0,1,2,3,>=4
        uint64_t o1_stage_converged = 0; // step ended in outer 1 on the stage test
        uint64_t o1_accept = 0;          // outer 1 passed the volume test, stage not converged
        uint64_t o1_unmasked_lt_1e6 = 0;
        uint64_t o1_unmasked_lt_1e5 = 0;
        uint64_t o1_unmasked_lt_vol = 0;
        uint64_t o1_unmasked_ge_vol = 0;
        uint64_t outer2_skipped = 0;
        uint64_t stage_face_reevals = 0;
        uint64_t pg_calls = 0;
        uint64_t pg_accepted = 0;
        uint64_t pg_solves = 0;
        uint64_t pg_outers = 0;        // local outer iterations (outer rule)
        uint64_t pg_nested = 0;        // smaller grids that took over (outer rule)
        uint64_t pg_host_factors = 0;  // Tier 3 grids solved by the exact host factor
        uint64_t pg_host_solves = 0;   // solves with that factor
        uint64_t pg_agmg_misses = 0;   // Tier 3 AGMG solves that missed the tolerance
        uint64_t pg_agmg_builds = 0;   // Tier 3 hierarchies built on the host
        uint64_t pg_pcg_iters = 0;     // Tier 2 iterations
        uint64_t pg_pcg_long = 0;      // Tier 2 solves that converged past PG_PCG_CAP_BASE
        uint64_t pg_pcg_quit = 0;      // Tier 2 solves stopped by their own rate
        double pg_host_ms = 0.0;       // host factor and solve time (inside pg_ms)
        double pg_ms = 0.0;
        uint64_t outer2_full = 0;      // steps that ran a full-mesh outer 2
        uint64_t outer_ge3 = 0;        // steps that reached outer 3 or later
        double step_ms = 0.0;          // host wall time inside fu_gpu_dw_step
        double rows_ms = 0.0;
        double refresh_ms = 0.0;
        double front_ms = 0.0;         // forcing + assembly
        double finish_ms = 0.0;
        uint64_t aspin_calls = 0;      // collapse attempts
        uint64_t aspin_applied = 0;    // attempts that moved the local stages
        uint64_t aspin_too_large = 0;  // selections over the cell cap
        uint64_t aspin_cells = 0;      // summed local subset sizes
        uint64_t aspin_local_solves = 0;
        uint64_t aspin_polish = 0;     // applied, then a full solve still ran (polish/unsettled)
        uint64_t aspin_exit = 0;       // applied, and the next residual test passed directly
        double aspin_ms = 0.0;
    } diag;

    FuGpuAgmgHandle* agmg = nullptr;
    // The exact host factor of the partial grid whose Tier 3 solve fell back to it.
    PgHostCholesky pg_host;
    // Set once a Tier 3 AGMG solve of this run has missed its tolerance: later Tier 3 grids are
    // factored on the host first (AGMG still takes any grid the factor refuses). A run whose
    // Tier 3 solves all converge never sets it.
    bool pg_host_first = false;
    // Tier 2 iteration cap of a local grid above 4,096 cells (FAST_UNSTEADY_GPU_PG_PCG_CAP). A
    // higher cap saves the hierarchy Tier 3 builds on the host for one grid, if the PCG converges:
    // on a 292k-cell plan nearly all grids did, on a 981k-cell one hardly any, so it is opt-in.
    // A run that has gone to the host factor keeps PG_PCG_CAP_BASE.
    static constexpr int PG_PCG_CAP_BASE = 32;
    int pg_pcg_cap = PG_PCG_CAP_BASE;
    KrylovCheck pg_check; // convergence checks of the local-grid PCG
    // Buffers the local solves' handles pass on to each other.
    fu_agmg_internal::SolverParts* local_parts = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_forcing_start = nullptr;
    cudaEvent_t ev_assemble_start = nullptr;
    cudaEvent_t ev_assemble_end = nullptr;
    cudaEvent_t ev_rows_start = nullptr;
    cudaEvent_t ev_rows_end = nullptr;
    cudaEvent_t ev_finish_start = nullptr;
    cudaEvent_t ev_finish_end = nullptr;

    // Static mesh, stencil and table arrays. They go through the shared-buffer pool, so
    // concurrent storm sessions on one mesh hold one device copy between them; every field is
    // pointer-to-const, so a kernel that could write one does not compile. The u8 segment
    // hints are search state, written by the lookups, and stay private to the session.

    // Static cell geometry
    const float* d_cell_min_elev = nullptr;
    const float* d_cell_own_bed = nullptr;  // null: no bed was lowered
    const float* d_cell_surface_area = nullptr;

    // Static upper + lower CSR patterns
    const int32_t* d_upper_row_ptr = nullptr;
    const int32_t* d_upper_col_idx = nullptr;
    const int32_t* d_lower_row_ptr = nullptr;
    const int32_t* d_lower_col_idx = nullptr;
    const int32_t* d_lower_val_slot = nullptr;

    // Static face geometry
    const int32_t* d_face_cell_a = nullptr;
    const int32_t* d_face_cell_b = nullptr;
    const float* d_face_length = nullptr;
    const float* d_face_min_elev = nullptr;
    const double* d_face_inv_dist = nullptr;
    const double* d_face_output_inv_dist = nullptr;
    const int32_t* d_face_upper_slot = nullptr;
    const uint8_t* d_face_is_boundary = nullptr;
    const int8_t* d_face_boundary_sign = nullptr;

    // Static cell-face CSR adjacency
    const uint32_t* d_cell_face_offsets = nullptr;
    const uint32_t* d_cell_face_entries = nullptr;

    // Static dw_gradient CSR stencil
    const int32_t* d_grad_row_ptr = nullptr;
    const int32_t* d_grad_nbr_face = nullptr;
    const double* d_grad_weight = nullptr;

    // CSR cell volume HTAB + u8 hints
    const uint32_t* d_chtab_offsets = nullptr;
    const float* d_chtab_z = nullptr;
    const float* d_chtab_v = nullptr;
    uint8_t* d_cell_seg_hints = nullptr;

    // CSR face hydraulics HTAB + u8 hints
    const uint32_t* d_fhtab_offsets = nullptr;
    const float* d_fhtab_z = nullptr;
    const float* d_fhtab_a = nullptr;
    const float* d_fhtab_p = nullptr;
    const float* d_fhtab_n = nullptr;
    uint8_t* d_face_seg_hints = nullptr;

    // Persistent state & per-step working buffers (100% VRAM resident)
    double* d_stage = nullptr;
    double* d_outer_stage = nullptr;
    double* d_discharge = nullptr;
    double* d_prev_stage = nullptr;
    double* d_prev_discharge = nullptr;
    double* d_upper_values = nullptr;
    double* d_rhs = nullptr;
    double* d_conductance_sum = nullptr;
    double* d_target = nullptr;
    double* d_stage_pdiag_iter1 = nullptr;
    double* d_stage_pdiag_outer = nullptr;
    double* d_stage_tgt_iter1 = nullptr;
    double* d_stage_tgt_outer = nullptr;

    // Per-face step scratch
    double* d_face_normal_grad = nullptr;
    double* d_face_conveyance = nullptr;
    double* d_face_corr_conv = nullptr;
    FuGpuDwBridge* d_bridges = nullptr;
    int32_t bridge_count = 0;
    int32_t bridge_capacity = 0;
    double* d_face_conductance = nullptr;
    double* d_face_weight = nullptr;
    double* d_face_outer_stage_weight = nullptr;
    double* d_face_bc_val = nullptr;
    double* d_face_override_k = nullptr;
    uint8_t* d_face_type_step = nullptr;
    double* d_face_flow_area = nullptr;
    double* d_face_pressure_factor = nullptr;
    uint8_t* d_face_is_nd = nullptr;

    // Reduction buffers + tiny pinned host summary (48 B)
    DwReduceSummary* d_block_reduce = nullptr;
    DwReduceSummary* d_final_reduce = nullptr;
    DwReduceSummary* h_summary_pinned = nullptr;
    DwReportSummary* d_block_report = nullptr;
    DwReportSummary* d_final_report = nullptr;
    DwReportSummary* h_report_pinned = nullptr;

    // Dynamic compact per-step BC upload buffers (grow on demand)
    int32_t cap_stage_bc = 0;
    FuGpuDwStageBc* d_stage_bc = nullptr;
    FuGpuDwStageBc* h_stage_bc_pinned = nullptr;

    int32_t cap_flux_bc = 0;
    FuGpuDwFluxBc* d_flux_bc = nullptr;
    FuGpuDwFluxBc* h_flux_bc_pinned = nullptr;

    int32_t cap_nd_bc = 0;
    FuGpuDwNormalDepthBc* d_nd_bc = nullptr;
    FuGpuDwNormalDepthBc* h_nd_bc_pinned = nullptr;

    // Optional rainfall/source buffer (lazily allocated only if source_rates != NULL)
    double* d_source_rates = nullptr;
    double* h_source_rates_pinned = nullptr;

    // Device uniform-rain / curve-number state (allocated at create when CN arrays are
    // present; rain reduction buffers are lazy, like the source buffer).
    double prev_dt = 0.0;
    double step_theta = 1.0;
    int has_cn = 0;
    double cn_reset_seconds = 0.0;
    int32_t cn_native_rounding = 0;
    const double* d_cn_retention = nullptr;
    const double* d_cn_abstraction = nullptr;
    const double* d_cn_minimum_rate = nullptr;
    const double* d_cn_pervious = nullptr;
    double* d_cn_rainfall = nullptr;
    double* d_cn_infiltrated = nullptr;
    double* d_cn_excess = nullptr;
    double* d_cn_dry_seconds = nullptr;
    double* d_cn_excess_total = nullptr;
    double* d_cn_rate = nullptr;
    double* d_cn_excess_rate = nullptr;
    double* d_rain_partials = nullptr;
    double* d_rain_sum = nullptr;
    double* h_rain_sum_pinned = nullptr;

    // Calibration-region perimeter values and the stage of the last cell-volume evaluation
    // (allocated by fu_gpu_dw_set_region_faces).
    int32_t region_count = 0;
    int32_t* d_region_faces = nullptr;
    double* d_region_flow = nullptr;
    double* h_region_flow_pinned = nullptr;
    double* d_volume_stage = nullptr;

    // What a step changes besides the stages and discharges, as it was before the last one
    // (fu_gpu_dw_keep_start): the curve-number state and the stage of the volume evaluation.
    bool keep_start = false;
    double* d_cn_start = nullptr;
    double* d_volume_start = nullptr;
    fu_step::Balance* d_audit_start = nullptr;
    int32_t copy_start(bool undo);

    // The per-step envelopes share one allocation, so one transfer brings them all to the host:
    // `h_env` (page-locked) holds them once `env_read` is set, until the next update.
    char* d_env = nullptr;
    char* h_env = nullptr;
    size_t env_bytes = 0;
    bool env_read = false;

    // Per-step water-surface envelope (part of `d_env`).
    double* d_env_maximum = nullptr;
    float* d_env_maximum_days = nullptr;
    double* d_env_minimum = nullptr;
    float* d_env_minimum_days = nullptr;

    // Per-step face-velocity envelope (part of `d_env`), and the
    // reported normal-depth flow of each normal-depth face, which the step writes once the
    // envelope runs.
    float* d_venv_maximum = nullptr;
    float* d_venv_maximum_days = nullptr;
    float* d_venv_minimum = nullptr;
    float* d_venv_minimum_days = nullptr;
    uint8_t* d_venv_started = nullptr;
    double* d_face_nd_report = nullptr;

    // Dry-step rule (fu_gpu_dw_set_dry_step_skip) and its 4-byte flag.
    bool dry_step_skip = false;
    int32_t* d_dry_flag = nullptr;
    int32_t* h_dry_flag_pinned = nullptr;

    // Water balance of every step (fu_gpu_dw_set_volume_audit); no buffers and no work until set.
    bool volume_audit = false;
    fu_step::Terms* d_audit_terms = nullptr;
    fu_step::Balance* d_audit = nullptr;

    // Native iteration cap (fu_gpu_dw_set_iteration_cap): an outer iteration also ends after
    // max_iterations + 1 solves, and the step ends once all of its solves reach that count.
    bool iteration_cap = false;

    // HEC-RAS 6.6 rule (fu_gpu_dw_set_empty_grid_rule): an empty local grid ends a linked step.
    bool empty_grid_ends = false;

    // Step-start active grid (fu_gpu_dw_set_active_seeds): the levels of this step's grid, its
    // physical and ghost cells and its physical ones (both 0 = the whole mesh), and the physical
    // cells of the local grid chosen first in this step.
    uint8_t* d_active_levels = nullptr;
    int32_t* d_active_seeds = nullptr;  // structure cells, then boundary-condition cells
    int32_t active_structures = 0;
    int32_t active_boundary = 0;
    int32_t active_total = 0;
    int32_t active_cells = 0;
    int32_t pg_first_cells = 0;

    // Watched cells and faces (fu_gpu_dw_set_watch): after every step the accepted stage and
    // the step-start stage of each watched cell and the discharge of each watched face are
    // gathered into one small pinned buffer, laid out [stage | start stage | discharge].
    int32_t watch_cells = 0;
    int32_t watch_faces = 0;
    int32_t* d_watch_cell_idx = nullptr;
    int32_t* d_watch_face_idx = nullptr;
    double* d_watch_values = nullptr;
    double* h_watch_pinned = nullptr;

    // Beds a breach has lowered: this session's own copy of the beds, and how far each has gone
    // down. Null until then, so every kernel reads the shared beds and the tables as they are.
    float* d_bed_lowered = nullptr;
    double* d_cell_drop = nullptr;
    const float* beds() const { return d_bed_lowered ? d_bed_lowered : d_cell_min_elev; }

    // Faces a structure makes read another section (fu_gpu_dw_set_sections).
    int32_t section_faces = 0;
    std::vector<uint8_t> section_boundary;  // the host's copy of d_face_is_boundary
    DwUpload<int32_t> section_face, lowered_cell, area_face;
    DwUpload<uint8_t> section_kind;
    DwUpload<uint32_t> cut_offsets;
    DwUpload<float> cut_z, cut_a, cut_p, cut_n, lowered_level;
    DwUpload<double> lowered_drop, area_value;

    // The structure flows of the step in progress (fu_gpu_dw_step_linked).
    struct Link {
        const FuGpuDwLinks* host = nullptr;
        int32_t count = 0;
        // The host says the structures still move: the outer iteration cannot end the step.
        bool moving = false;
        // A local grid has relaxed the flows since the last full-mesh evaluation.
        bool relaxed_locally = false;
        std::vector<FuGpuDwTransfer> transfers;
        std::vector<int32_t> next, cell, offsets, entries;
        DwUpload<FuGpuDwTransfer> d_xfer;
        DwUpload<int32_t> d_next, d_cell, d_offsets, d_entries;
        int32_t cap = 0;
        double* d_added = nullptr;
        double* d_held = nullptr;
        double* d_delta = nullptr;
        double* d_volume = nullptr;  // per cell, zero away from the link cells
        double* d_stage = nullptr;   // the watched cells
        double* h_stage = nullptr;
        DwLinkView view() const {
            return {count, static_cast<int>(cell.size()), d_xfer.data, d_next.data, d_cell.data,
                    d_offsets.data, d_entries.data, d_added, d_held, d_delta};
        }
    } link;

    int32_t link_call(int32_t phase, int32_t iteration, const double* stage);
    int32_t link_take(int32_t returned);
    int32_t link_apply(double dt, const double* stage);
    int32_t link_hold(double dt);

    // In-VRAM PartialGrid buffers (fixed selection arrays + lazily grown compact work arrays).
    uint8_t* d_pg_levels = nullptr;
    int32_t* d_pg_pos = nullptr;
    int32_t* d_pg_block_counts = nullptr;
    int32_t* d_pg_block_offsets = nullptr;
    int32_t* d_pg_counts = nullptr;
    int32_t* h_pg_counts_pinned = nullptr;
    int32_t cap_pg_cells = 0;
    int32_t cap_pg_nnz = 0;
    int32_t* d_pg_cells = nullptr;
    int32_t* d_pg_row_nnz = nullptr;
    int32_t* d_pg_row_ptr = nullptr;
    int32_t* d_pg_col_idx = nullptr;
    double* d_pg_val = nullptr;
    double* d_pg_diag = nullptr;
    double* d_pg_inv_diag = nullptr;
    double* d_pg_pdiag = nullptr;
    double* d_pg_target = nullptr;
    double* d_pg_stage = nullptr;
    double* d_pg_stage_before = nullptr;
    double* d_pg_rhs = nullptr;
    double* d_pg_delta = nullptr;
    double* d_pg_pcg_r = nullptr;
    double* d_pg_pcg_p = nullptr;
    double* d_pg_pcg_q = nullptr;
    double* d_pg_pcg_z = nullptr;
    double* d_pg_partials = nullptr;
    double* d_pg_scalars = nullptr;
    double* h_pg_scalars_pinned = nullptr;
    // A small partial grid's system on its way to and from the host (pinned).
    struct PgSmallSystem {
        static constexpr int32_t ROWS = 256;
        static constexpr int32_t ENTRIES = 4096;
        int32_t row_ptr[ROWS + 1];
        int32_t col_idx[ENTRIES];
        double val[ENTRIES];
        double rhs[ROWS];
        double sol[ROWS];
    };
    PgSmallSystem* h_pg_small = nullptr;
    double* d_pg_L_row = nullptr;
    double* d_pg_L_col = nullptr;
    double* d_pg_L_inv = nullptr;
    // Outer rule only, allocated at its first local grid: the levels of the next grid, the
    // whole-mesh stages the local iteration has reached and those at the start of each cell's
    // last local outer iteration, the cut-face flows of the grid before and of the grid in use,
    // and the local stages at the start of the outer iteration in progress.
    uint8_t* d_pg_levels_alt = nullptr;
    double* d_pg_state = nullptr;
    double* d_pg_before = nullptr;
    double* d_pg_edge_a = nullptr;
    double* d_pg_edge_b = nullptr;
    double* d_pg_outer_before = nullptr;

    void free_all() {
        if (agmg) {
            fu_gpu_agmg_destroy(agmg);
            agmg = nullptr;
        }
        fu_agmg_internal::destroy_parts(local_parts);
        local_parts = nullptr;
        auto cf= [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        // A static array: drops this session's reference to the shared buffer.
        auto cfs = [](auto*& p) {
            fu_agmg_internal::release_buffer(const_cast<void*>(static_cast<const void*>(p)));
            p = nullptr;
        };
        cf(d_tile_active);
        cfs(d_cell_min_elev);
        cfs(d_cell_own_bed);
        cfs(d_cell_surface_area);
        cfs(d_upper_row_ptr);
        cfs(d_upper_col_idx);
        cfs(d_lower_row_ptr);
        cfs(d_lower_col_idx);
        cfs(d_lower_val_slot);
        cfs(d_face_cell_a);
        cfs(d_face_cell_b);
        cfs(d_face_length);
        cfs(d_face_min_elev);
        cfs(d_face_inv_dist);
        cfs(d_face_output_inv_dist);
        cfs(d_face_upper_slot);
        cfs(d_face_is_boundary);
        cfs(d_face_boundary_sign);
        cfs(d_cell_face_offsets);
        cfs(d_cell_face_entries);
        cfs(d_grad_row_ptr);
        cfs(d_grad_nbr_face);
        cfs(d_grad_weight);
        cfs(d_chtab_offsets);
        cfs(d_chtab_z);
        cfs(d_chtab_v);
        cf(d_cell_seg_hints);
        cfs(d_fhtab_offsets);
        cfs(d_fhtab_z);
        cfs(d_fhtab_a);
        cfs(d_fhtab_p);
        cfs(d_fhtab_n);
        cf(d_face_seg_hints);
        cf(d_stage);
        cf(d_outer_stage);
        cf(d_discharge);
        cf(d_audit_terms);
        cf(d_audit);
        cf(d_prev_stage);
        cf(d_prev_discharge);
        cf(d_upper_values);
        cf(d_rhs);
        cf(d_conductance_sum);
        cf(d_target);
        cf(d_stage_pdiag_iter1);
        cf(d_stage_pdiag_outer);
        cf(d_stage_tgt_iter1);
        cf(d_stage_tgt_outer);
        cf(d_face_normal_grad);
        cf(d_face_conveyance);
        cf(d_face_corr_conv);
        cf(d_bridges);
        cf(d_face_conductance);
        cf(d_face_weight);
        cf(d_face_outer_stage_weight);
        cf(d_face_bc_val);
        cf(d_face_override_k);
        cf(d_face_type_step);
        cf(d_face_flow_area);
        cf(d_face_pressure_factor);
        cf(d_face_is_nd);
        cf(d_block_reduce);
        cf(d_final_reduce);
        cfh(h_summary_pinned);
        cf(d_block_report);
        cf(d_final_report);
        cfh(h_report_pinned);
        cf(d_stage_bc);
        cfh(h_stage_bc_pinned);
        cf(d_flux_bc);
        cfh(h_flux_bc_pinned);
        cf(d_nd_bc);
        cfh(h_nd_bc_pinned);
        cf(d_source_rates);
        cfs(d_cn_retention);
        cfs(d_cn_abstraction);
        cfs(d_cn_minimum_rate);
        cfs(d_cn_pervious);
        cf(d_cn_rainfall);
        cf(d_cn_infiltrated);
        cf(d_cn_excess);
        cf(d_cn_dry_seconds);
        cf(d_cn_excess_total);
        cf(d_cn_rate);
        cf(d_cn_excess_rate);
        cf(d_rain_partials);
        cf(d_rain_sum);
        cfh(h_rain_sum_pinned);
        cfh(h_source_rates_pinned);
        cf(d_region_faces);
        cf(d_region_flow);
        cfh(h_region_flow_pinned);
        cf(d_volume_stage);
        cf(d_cn_start);
        cf(d_volume_start);
        cf(d_audit_start);
        cf(d_env);
        if (h_env) cudaFreeHost(h_env);
        cf(d_face_nd_report);
        cf(d_dry_flag);
        cfh(h_dry_flag_pinned);
        cf(d_active_levels);
        cf(d_active_seeds);
        cf(d_watch_cell_idx);
        cf(d_watch_face_idx);
        cf(d_watch_values);
        cfh(h_watch_pinned);
        cf(d_bed_lowered);
        cf(d_cell_drop);
        for (auto* u : {&section_face, &lowered_cell, &area_face, &link.d_next, &link.d_cell,
                        &link.d_offsets, &link.d_entries}) {
            u->release();
        }
        for (auto* u : {&cut_z, &cut_a, &cut_p, &cut_n, &lowered_level}) u->release();
        for (auto* u : {&lowered_drop, &area_value}) u->release();
        section_kind.release();
        cut_offsets.release();
        link.d_xfer.release();
        cf(link.d_added);
        cf(link.d_held);
        cf(link.d_delta);
        cf(link.d_volume);
        cf(link.d_stage);
        cfh(link.h_stage);
        cf(d_pg_levels);
        cf(d_pg_pos);
        cf(d_pg_block_counts);
        cf(d_pg_block_offsets);
        cf(d_pg_counts);
        cfh(h_pg_counts_pinned);
        cf(d_pg_cells);
        cf(d_pg_row_nnz);
        cf(d_pg_row_ptr);
        cf(d_pg_col_idx);
        cf(d_pg_val);
        cf(d_pg_diag);
        cf(d_pg_inv_diag);
        cf(d_pg_pdiag);
        cf(d_pg_target);
        cf(d_pg_stage);
        cf(d_pg_stage_before);
        cf(d_pg_rhs);
        cf(d_pg_delta);
        cf(d_pg_pcg_r);
        cf(d_pg_pcg_p);
        cf(d_pg_pcg_q);
        cf(d_pg_pcg_z);
        cf(d_pg_partials);
        cf(d_pg_scalars);
        cfh(h_pg_scalars_pinned);
        cfh(h_pg_small);
        cf(d_pg_L_row);
        cf(d_pg_L_col);
        cf(d_pg_L_inv);
        cf(d_pg_levels_alt);
        cf(d_pg_state);
        cf(d_pg_before);
        cf(d_pg_edge_a);
        cf(d_pg_edge_b);
        cf(d_pg_outer_before);
        cf(d_cert_inv_area);
        cf(d_cert_cand);

        auto de =[](cudaEvent_t& e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
        de(ev_forcing_start);
        de(ev_assemble_start);
        de(ev_assemble_end);
        de(ev_rows_start);
        de(ev_rows_end);
        de(ev_finish_start);
        de(ev_finish_end);
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    // Give back the hierarchy reservation and let a waiting session look again.
    void release_reservation() {
        g_sessions.release(cfg.agmg.device_id, admit_reserved);
        admit_reserved = 0;
    }

    ~FuGpuDwHandle() {
        const DeviceScope selected_device(cfg.agmg.device_id);
        if (stream) cudaStreamSynchronize(stream);
        free_all();
        if (booking == Booking::Live) g_sessions.finished(cfg.agmg.device_id, admit_reserved);
        if (booking == Booking::Creating) g_sessions.abandon(cfg.agmg.device_id, admit_reserved);
    }

    int32_t ensure_stage_bc_cap(int32_t need) {
        if (need <= cap_stage_bc) return FU_GPU_AGMG_OK;
        int32_t next = std::max(need, std::max(cap_stage_bc * 2, 256));
        if (d_stage_bc) { cudaFree(d_stage_bc); d_stage_bc = nullptr; }
        if (h_stage_bc_pinned) { cudaFreeHost(h_stage_bc_pinned); h_stage_bc_pinned = nullptr; }
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_stage_bc, static_cast<size_t>(next) * sizeof(FuGpuDwStageBc)));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_stage_bc_pinned, static_cast<size_t>(next) * sizeof(FuGpuDwStageBc)));
        cap_stage_bc = next;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_flux_bc_cap(int32_t need) {
        if (need <= cap_flux_bc) return FU_GPU_AGMG_OK;
        int32_t next = std::max(need, std::max(cap_flux_bc * 2, 256));
        if (d_flux_bc) { cudaFree(d_flux_bc); d_flux_bc = nullptr; }
        if (h_flux_bc_pinned) { cudaFreeHost(h_flux_bc_pinned); h_flux_bc_pinned = nullptr; }
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_flux_bc, static_cast<size_t>(next) * sizeof(FuGpuDwFluxBc)));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_flux_bc_pinned, static_cast<size_t>(next) * sizeof(FuGpuDwFluxBc)));
        cap_flux_bc = next;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_nd_bc_cap(int32_t need) {
        if (need <= cap_nd_bc) return FU_GPU_AGMG_OK;
        int32_t next = std::max(need, std::max(cap_nd_bc * 2, 256));
        if (d_nd_bc) { cudaFree(d_nd_bc); d_nd_bc = nullptr; }
        if (h_nd_bc_pinned) { cudaFreeHost(h_nd_bc_pinned); h_nd_bc_pinned = nullptr; }
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_nd_bc, static_cast<size_t>(next) * sizeof(FuGpuDwNormalDepthBc)));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_nd_bc_pinned, static_cast<size_t>(next) * sizeof(FuGpuDwNormalDepthBc)));
        cap_nd_bc = next;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_rain_buf() {
        if (int32_t rc = ensure_source_buf(); rc != FU_GPU_AGMG_OK) return rc;
        if (d_rain_partials) return FU_GPU_AGMG_OK;
        size_t blocks = static_cast<size_t>((num_cells + 255) / 256);
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_rain_partials, blocks * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_rain_sum, sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_rain_sum_pinned, sizeof(double)));
        dw_vram_bytes += (blocks + 1) * sizeof(double);
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_source_buf() {
        if (d_source_rates) return FU_GPU_AGMG_OK;
        size_t bytes = static_cast<size_t>(num_cells) * sizeof(double);
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_source_rates, bytes));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_source_rates_pinned, bytes));
        dw_vram_bytes += bytes;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_pg_cell_cap(int32_t need) {
        if (need <= cap_pg_cells) return FU_GPU_AGMG_OK;
        int32_t next = std::max(need, std::max(cap_pg_cells * 3 / 2, 1024));
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pg_cells);
        cf(d_pg_row_nnz);
        cf(d_pg_row_ptr);
        cf(d_pg_diag);
        cf(d_pg_inv_diag);
        cf(d_pg_pdiag);
        cf(d_pg_target);
        cf(d_pg_stage);
        cf(d_pg_stage_before);
        cf(d_pg_rhs);
        cf(d_pg_delta);
        cf(d_pg_pcg_r);
        cf(d_pg_pcg_p);
        cf(d_pg_pcg_q);
        cf(d_pg_pcg_z);
        cf(d_pg_partials);
        cf(d_pg_outer_before);
        size_t n_s = static_cast<size_t>(next);
        size_t blk_s = static_cast<size_t>((next + 255) / 256);
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_cells, n_s * sizeof(int32_t)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_row_nnz, n_s * sizeof(int32_t)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_row_ptr, (n_s + 1) * sizeof(int32_t)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_diag, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_inv_diag, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_pdiag, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_target, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_stage, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_stage_before, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_rhs, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_delta, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_pcg_r, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_pcg_p, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_pcg_q, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_pcg_z, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_partials, blk_s * 2 * sizeof(double)));
        if (local_rule == 1) {
            DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_outer_before, n_s * sizeof(double)));
        }
        if (!d_pg_scalars) {
            DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_scalars, 4 * sizeof(double)));
            DW_CUDA_TRY(&last_error, cudaMallocHost(&h_pg_scalars_pinned, 4 * sizeof(double)));
        }
        cap_pg_cells = next;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_pg_nnz_cap(int32_t need) {
        if (need <= cap_pg_nnz) return FU_GPU_AGMG_OK;
        int32_t next = std::max(need, std::max(cap_pg_nnz * 3 / 2, 4096));
        if (d_pg_col_idx) { cudaFree(d_pg_col_idx); d_pg_col_idx = nullptr; }
        if (d_pg_val) { cudaFree(d_pg_val); d_pg_val = nullptr; }
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_col_idx, static_cast<size_t>(next) * sizeof(int32_t)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_val, static_cast<size_t>(next) * sizeof(double)));
        cap_pg_nnz = next;
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_pg_outer_bufs() {
        if (d_pg_state) return FU_GPU_AGMG_OK;
        const size_t n_s = static_cast<size_t>(num_cells);
        const size_t f_s = static_cast<size_t>(num_faces);
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_levels_alt, static_cast<size_t>(num_total_cells)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_state, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_before, n_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_edge_a, f_s * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_edge_b, f_s * sizeof(double)));
        dw_vram_bytes += static_cast<uint64_t>(num_total_cells) +
                         static_cast<uint64_t>(2 * n_s + 2 * f_s) * sizeof(double);
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_pg_cholesky_buf() {
        if (d_pg_L_row) return FU_GPU_AGMG_OK;
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_L_row, 256ULL * 256ULL * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_L_col, 256ULL * 256ULL * sizeof(double)));
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_pg_L_inv, 256ULL * sizeof(double)));
        return FU_GPU_AGMG_OK;
    }

    int32_t ensure_pg_small_buf() {
        if (h_pg_small) return FU_GPU_AGMG_OK;
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_pg_small, sizeof(PgSmallSystem)));
        return FU_GPU_AGMG_OK;
    }

    // The upper triangle, diagonal first, of a compact full CSR system whose rows start with their
    // diagonal and hold their other columns ascending.
    static void pg_upper(int32_t len, const int32_t* rp, const int32_t* ci, const double* val,
                         std::vector<int32_t>& u_rp, std::vector<int32_t>& u_ci,
                         std::vector<double>& u_val) {
        const size_t most = static_cast<size_t>(rp[len] / 2 + len);
        u_rp.clear();
        u_rp.reserve(static_cast<size_t>(len) + 1);
        u_ci.clear();
        u_ci.reserve(most);
        u_val.clear();
        u_val.reserve(most);
        u_rp.push_back(0);
        for (int32_t r = 0; r < len; ++r) {
            u_ci.push_back(r);
            u_val.push_back(val[rp[r]]);
            for (int32_t k = rp[r] + 1; k < rp[r + 1]; ++k) {
                if (ci[k] > r) {
                    u_ci.push_back(ci[k]);
                    u_val.push_back(val[k]);
                }
            }
            u_rp.push_back(static_cast<int32_t>(u_ci.size()));
        }
    }

    // Solve compact `len x len` SPD system `A_pg * d_pg_delta = d_pg_rhs` using 3-tier solver:
    //   Tier 1 (len <= 256): exact envelope Cholesky on the host (`PgHostCholesky`), factored once
    //                        per partial grid. A system this small takes the host some tens of
    //                        microseconds, and one block of a GPU a few milliseconds. The dense
    //                        Cholesky on the device takes a matrix the host finds indefinite.
    //   Tier 2 (len > 256):  fast in-VRAM FP64 Jacobi-PCG (up to 128 iters <=4k, `pg_pcg_cap` >4k,
    //                        where it gives up at 32 iters or later once its rate cannot reach the cap)
    //   Tier 3 (fallback):   secondary FuGpuAgmgHandle on compact upper CSR (reused across inner iters)
    int32_t solve_pg_linear(int32_t len,
                            int32_t pg_nnz,
                            bool& chol_factored,
                            FuGpuAgmgHandle*& pg_agmg,
                            std::vector<int32_t>& h_pg_u_rp,
                            std::vector<int32_t>& h_pg_u_ci,
                            std::vector<double>& h_pg_u_val,
                            std::vector<double>& h_pg_rhs_buf,
                            std::vector<double>& h_pg_sol_buf,
                            int32_t& krylov_iters_acc,
                            double& refresh_ms_acc,
                            double& solve_ms_acc) {
        const int blk = 256;
        const int grd = (len + blk - 1) / blk;
        auto t0 = std::chrono::steady_clock::now();

        if (len <= PgSmallSystem::ROWS) {
            if (!chol_factored) pg_host.n = 0;
            bool on_host = chol_factored && pg_host.n == len;
            if (on_host || (!chol_factored && pg_nnz <= PgSmallSystem::ENTRIES)) {
                int32_t rc = ensure_pg_small_buf();
                if (rc != FU_GPU_AGMG_OK) return rc;
                PgSmallSystem& s = *h_pg_small;
                const size_t rows = static_cast<size_t>(len);
                if (!on_host) {
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(s.row_ptr, d_pg_row_ptr, (rows + 1) * sizeof(int32_t),
                                                             cudaMemcpyDeviceToHost, stream));
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(s.col_idx, d_pg_col_idx,
                                                             static_cast<size_t>(pg_nnz) * sizeof(int32_t),
                                                             cudaMemcpyDeviceToHost, stream));
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(s.val, d_pg_val,
                                                             static_cast<size_t>(pg_nnz) * sizeof(double),
                                                             cudaMemcpyDeviceToHost, stream));
                }
                DW_CUDA_TRY(&last_error, cudaMemcpyAsync(s.rhs, d_pg_rhs, rows * sizeof(double),
                                                         cudaMemcpyDeviceToHost, stream));
                DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                if (!on_host) {
                    pg_upper(len, s.row_ptr, s.col_idx, s.val, h_pg_u_rp, h_pg_u_ci, h_pg_u_val);
                    std::string why;
                    on_host = pg_host.factor(len, h_pg_u_rp, h_pg_u_ci, h_pg_u_val,
                                             PG_HOST_CHOLESKY_MAX_ENTRIES, why);
                    if (on_host) ++diag.pg_host_factors;
                }
                if (on_host) {
                    // `s.sol` is written after a synchronize, so no upload still reads it.
                    pg_host.solve(s.rhs, s.sol);
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_delta, s.sol, rows * sizeof(double),
                                                             cudaMemcpyHostToDevice, stream));
                    chol_factored = true;
                    ++diag.pg_host_solves;
                    auto t1 = std::chrono::steady_clock::now();
                    solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    return FU_GPU_AGMG_OK;
                }
            }
            int32_t rc = ensure_pg_cholesky_buf();
            if (rc != FU_GPU_AGMG_OK) return rc;
            if (!chol_factored) {
                dw_pg_cholesky_factor_kernel<<<1, blk, 0, stream>>>(
                    len, d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_diag,
                    d_pg_L_row, d_pg_L_col, d_pg_L_inv);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                chol_factored = true;
            }
            dw_pg_cholesky_solve_kernel<<<1, blk, 0, stream>>>(
                len, d_pg_L_row, d_pg_L_col, d_pg_L_inv, d_pg_rhs, d_pg_delta);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            auto t1 = std::chrono::steady_clock::now();
            solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
            return FU_GPU_AGMG_OK;
        }

        // A grid whose Tier 3 solve fell back to the exact host factor keeps using that factor
        // while its matrix stands (`chol_factored` is cleared whenever the matrix changes).
        if (chol_factored && pg_host.n == len) {
            h_pg_rhs_buf.resize(static_cast<size_t>(len));
            h_pg_sol_buf.resize(static_cast<size_t>(len));
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_rhs_buf.data(), d_pg_rhs,
                                                     static_cast<size_t>(len) * sizeof(double),
                                                     cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            pg_host.solve(h_pg_rhs_buf.data(), h_pg_sol_buf.data());
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_delta, h_pg_sol_buf.data(),
                                                     static_cast<size_t>(len) * sizeof(double),
                                                     cudaMemcpyHostToDevice, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            ++diag.pg_host_solves;
            auto t1 = std::chrono::steady_clock::now();
            solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
            return FU_GPU_AGMG_OK;
        }

        // If Tier 3 AGMG was already built on local inner iter 1, reuse it directly
        // (bitwise identical matrix -> refresh_kind=2 skip, zero setup!).
        if (pg_agmg == nullptr) {
            double* p_init = (grd > 1) ? d_pg_partials : d_pg_scalars;
            dw_pg_pcg_init_kernel<<<grd, blk, 0, stream>>>(
                len, d_pg_inv_diag, d_pg_rhs, d_pg_delta, d_pg_pcg_r, d_pg_pcg_p, p_init);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            if (grd > 1) {
                dw_pg_pcg_sum_partials_kernel<<<1, blk, 0, stream>>>(grd, 2, d_pg_partials, d_pg_scalars);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_scalars_pinned, d_pg_scalars,
                                                     2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            double b_norm2 = h_pg_scalars_pinned[0];
            if (!std::isfinite(b_norm2)) {
                set_dw_error(&last_error, "partial grid rhs contains non-finite values");
                return FU_GPU_AGMG_ERR_NOT_CONVERGED;
            }
            if (b_norm2 == 0.0) {
                auto t1 = std::chrono::steady_clock::now();
                solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                return FU_GPU_AGMG_OK;
            }
            double tol = (std::isfinite(cfg.agmg.tol) && cfg.agmg.tol > 0.0) ? cfg.agmg.tol : 1e-9;
            double target2 = tol * tol * b_norm2;
            const int max_pcg = (len <= 4096) ? 128 : (pg_host_first ? PG_PCG_CAP_BASE : pg_pcg_cap);
            bool pcg_conv = false;
            int pcg_it = 0;
            int pcg_failed_at = 0;
            int pcg_check_at = pg_check.batch(0);
            for (int it = 1; it <= max_pcg; ++it) {
                double* pq_dst = (grd > 1) ? d_pg_partials : &d_pg_scalars[2];
                dw_pg_pcg_spmv_dot_kernel<<<grd, blk, 0, stream>>>(
                    len, d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_pcg_p, d_pg_pcg_q, pq_dst);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                if (grd > 1) {
                    dw_pg_pcg_sum_partials_kernel<<<1, blk, 0, stream>>>(grd, 1, d_pg_partials, &d_pg_scalars[2]);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                double* upd_dst = (grd > 1) ? d_pg_partials : &d_pg_scalars[0];
                // Save old rz to scalars[3] before overwriting scalars[0..1]
                DW_CUDA_TRY(&last_error, cudaMemcpyAsync(&d_pg_scalars[3], &d_pg_scalars[1],
                                                         sizeof(double), cudaMemcpyDeviceToDevice, stream));
                dw_pg_pcg_update_xr_kernel<<<grd, blk, 0, stream>>>(
                    len, d_pg_scalars, d_pg_inv_diag, d_pg_pcg_p, d_pg_pcg_q,
                    d_pg_delta, d_pg_pcg_r, d_pg_pcg_z, upd_dst);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                if (grd > 1) {
                    dw_pg_pcg_sum_partials_kernel<<<1, blk, 0, stream>>>(grd, 2, d_pg_partials, d_pg_scalars);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                dw_pg_pcg_p_update_kernel<<<grd, blk, 0, stream>>>(
                    len, &d_pg_scalars[1], &d_pg_scalars[3], d_pg_pcg_z, d_pg_pcg_p);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                pcg_it = it;
                if (it == pcg_check_at || it == max_pcg) {
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_scalars_pinned, d_pg_scalars,
                                                             3 * sizeof(double), cudaMemcpyDeviceToHost, stream));
                    DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                    double rr = h_pg_scalars_pinned[0];
                    double pq = h_pg_scalars_pinned[2];
                    if (std::isfinite(rr) && rr <= target2) {
                        pcg_conv = true;
                        break;
                    }
                    if (!std::isfinite(rr) || !std::isfinite(pq) || pq <= 0.0) {
                        break;
                    }
                    pcg_failed_at = it;
                    pcg_check_at = it + pg_check.batch(it);
                    // Past the earlier cap, go on only while the mean rate so far reaches the
                    // tolerance within the cap: rr / b^2 = q^it, so it takes
                    // it * log(target2 / b^2) / log(rr / b^2) iterations.
                    if (len > 4096 && it >= PG_PCG_CAP_BASE && it < max_pcg) {
                        const double gained = std::log(rr / b_norm2);
                        const double needed = std::log(target2 / b_norm2);
                        if (!(gained < 0.0) || needed / gained * it > static_cast<double>(max_pcg)) {
                            ++diag.pg_pcg_quit;
                            break;
                        }
                    }
                }
            }
            krylov_iters_acc += pcg_it;
            diag.pg_pcg_iters += static_cast<uint64_t>(pcg_it);
            if (pcg_conv && len > 4096 && pcg_it > PG_PCG_CAP_BASE) ++diag.pg_pcg_long;
            if (pcg_conv) {
                pg_check.stopped(pcg_it, pcg_failed_at);
                auto t1 = std::chrono::steady_clock::now();
                solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                return FU_GPU_AGMG_OK;
            }

            // Escalate to Tier 3: build compact upper CSR and create temporary AGMG handle.
            std::vector<int32_t> h_rp(static_cast<size_t>(len) + 1);
            std::vector<int32_t> h_ci(static_cast<size_t>(pg_nnz));
            std::vector<double> h_val(static_cast<size_t>(pg_nnz));
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_rp.data(), d_pg_row_ptr,
                                                     (static_cast<size_t>(len) + 1) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_ci.data(), d_pg_col_idx,
                                                     static_cast<size_t>(pg_nnz) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_val.data(), d_pg_val,
                                                     static_cast<size_t>(pg_nnz) * sizeof(double),
                                                     cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));

            pg_upper(len, h_rp.data(), h_ci.data(), h_val.data(), h_pg_u_rp, h_pg_u_ci, h_pg_u_val);

            if (pg_host_first) {
                auto th = std::chrono::steady_clock::now();
                std::string why;
                if (pg_host.factor(len, h_pg_u_rp, h_pg_u_ci, h_pg_u_val, PG_HOST_CHOLESKY_MAX_ENTRIES, why)) {
                    h_pg_rhs_buf.resize(static_cast<size_t>(len));
                    h_pg_sol_buf.resize(static_cast<size_t>(len));
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_rhs_buf.data(), d_pg_rhs,
                                                             static_cast<size_t>(len) * sizeof(double),
                                                             cudaMemcpyDeviceToHost, stream));
                    DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                    pg_host.solve(h_pg_rhs_buf.data(), h_pg_sol_buf.data());
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_delta, h_pg_sol_buf.data(),
                                                             static_cast<size_t>(len) * sizeof(double),
                                                             cudaMemcpyHostToDevice, stream));
                    DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                    chol_factored = true;
                    ++diag.pg_host_factors;
                    ++diag.pg_host_solves;
                    auto t1 = std::chrono::steady_clock::now();
                    diag.pg_host_ms += std::chrono::duration<double, std::milli>(t1 - th).count();
                    solve_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    return FU_GPU_AGMG_OK;
                }
            }

            FuGpuAgmgConfig pg_cfg = cfg.agmg;
            pg_cfg.use_cuda_graph = 0;
            pg_cfg.max_vram_bytes = 0;
            if (pg_cfg.max_iters < 500) pg_cfg.max_iters = 500;
            int32_t rc = fu_gpu_agmg_create(&pg_cfg, &pg_agmg);
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&last_error, fu_gpu_agmg_last_error(nullptr));
                return rc;
            }
            ++diag.pg_agmg_builds;
            if (!local_parts) local_parts = fu_agmg_internal::create_parts();
            fu_agmg_internal::lend_parts(pg_agmg, local_parts);
            rc = fu_gpu_agmg_analyze(pg_agmg, len, h_pg_u_rp.data(), h_pg_u_ci.data());
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&last_error, fu_gpu_agmg_last_error(pg_agmg));
                fu_gpu_agmg_destroy(pg_agmg);
                pg_agmg = nullptr;
                return rc;
            }
        }

        h_pg_rhs_buf.resize(static_cast<size_t>(len));
        h_pg_sol_buf.assign(static_cast<size_t>(len), 0.0);
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_rhs_buf.data(), d_pg_rhs,
                                                 static_cast<size_t>(len) * sizeof(double),
                                                 cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        FuGpuAgmgSolveInfo pg_info{};
        int32_t rc = fu_gpu_agmg_factor_solve(pg_agmg, h_pg_u_val.data(), h_pg_rhs_buf.data(),
                                              h_pg_sol_buf.data(), &pg_info);
        if (rc == FU_GPU_AGMG_ERR_NOT_CONVERGED) {
            // The Krylov solve missed its relative tolerance: solve this grid exactly on the host
            // instead (`PgHostCholesky`), and keep that factor for the grid's later solves. A
            // solve that converges never comes here, so its result does not change. Later Tier 3
            // grids of this run go to the host factor first (`pg_host_first`).
            ++diag.pg_agmg_misses;
            auto th = std::chrono::steady_clock::now();
            std::string why;
            if (pg_host.factor(len, h_pg_u_rp, h_pg_u_ci, h_pg_u_val, PG_HOST_CHOLESKY_MAX_ENTRIES, why)) {
                pg_host.solve(h_pg_rhs_buf.data(), h_pg_sol_buf.data());
                chol_factored = true;
                pg_host_first = true;
                fu_gpu_agmg_destroy(pg_agmg);
                pg_agmg = nullptr;
                ++diag.pg_host_factors;
                ++diag.pg_host_solves;
                diag.pg_host_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
                rc = FU_GPU_AGMG_OK;
            } else {
                set_dw_error(&last_error, std::string(fu_gpu_agmg_last_error(pg_agmg)) + "; " + why);
                return rc;
            }
        }
        if (rc != FU_GPU_AGMG_OK) {
            set_dw_error(&last_error, fu_gpu_agmg_last_error(pg_agmg));
            return rc;
        }
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_delta, h_pg_sol_buf.data(),
                                                 static_cast<size_t>(len) * sizeof(double),
                                                 cudaMemcpyHostToDevice, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        krylov_iters_acc += pg_info.iters;
        refresh_ms_acc += pg_info.setup_ms;
        solve_ms_acc += pg_info.solve_ms;
        return FU_GPU_AGMG_OK;
    }

    // Choose the step-start active grid from the stages the step starts from (`dw_active.rs`,
    // `select`): seeds, five hops, the ghosts of its cells, and the size limit.
    int32_t select_active_grid() {
        active_total = 0;
        active_cells = 0;
        if (!d_active_levels) return FU_GPU_AGMG_OK;
        const int32_t n = num_cells;
        const int32_t n_tot = num_total_cells;
        const int32_t nf = num_faces;
        const int blk = 256;
        const int grd_cells = (n + blk - 1) / blk;
        const int grd_faces = (nf + blk - 1) / blk;
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(d_active_levels, 0xFF, static_cast<size_t>(n_tot), stream));
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(d_pg_counts, 0, 2 * sizeof(int32_t), stream));
        dw_active_seed_wet_kernel<<<grd_cells, blk, 0, stream>>>(
            n, beds(), d_prev_stage, d_active_levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        if (active_structures > 0) {
            dw_active_seed_list_kernel<<<(active_structures + blk - 1) / blk, blk, 0, stream>>>(
                active_structures, static_cast<uint8_t>(0), d_active_seeds, d_active_levels);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        if (active_boundary > 0) {
            dw_active_seed_list_kernel<<<(active_boundary + blk - 1) / blk, blk, 0, stream>>>(
                active_boundary, static_cast<uint8_t>(1), d_active_seeds + active_structures,
                d_active_levels);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        for (uint8_t hop = 0; hop < PG_FRINGE; ++hop) {
            dw_pg_expand_hop_kernel<<<grd_faces, blk, 0, stream>>>(
                nf, hop, d_face_cell_a, d_face_cell_b, nullptr, d_active_levels);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        dw_pg_mark_fringe_ghosts_kernel<<<grd_faces, blk, 0, stream>>>(
            nf, n, d_face_cell_a, d_face_cell_b, nullptr, d_active_levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_count_marked_kernel<<<(n_tot + blk - 1) / blk, blk, 0, stream>>>(
            n_tot, n, grd_cells, d_active_levels, d_pg_block_counts, d_pg_counts);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_counts_pinned, d_pg_counts,
                                                 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        const int32_t limit = static_cast<int32_t>(static_cast<double>(n_tot) * PG_FRACTION);
        if (h_pg_counts_pinned[0] <= limit) {
            active_total = h_pg_counts_pinned[0];
            active_cells = h_pg_counts_pinned[1];
        }
        return FU_GPU_AGMG_OK;
    }

    // Mark a local grid into `levels` (`dw_partial.rs`, `grow`): the cells whose stage moved
    // from `outer_stage` by more than the tolerance and the ghosts of such cells seed it, and it
    // grows five hops. With `within` (the levels of the grid in use) only that grid's cells seed;
    // with `cur` it also grows only through the faces that grid solves for. Returns the marked
    // physical and ghost cells and the physical ones; it also leaves the per-block physical counts
    // that `pg_build` compacts.
    int32_t pg_select(double stage_tol,
                      bool first_outer,
                      const double* stage,
                      const double* outer_stage,
                      const uint8_t* within,
                      const uint8_t* cur,
                      uint8_t* levels,
                      int32_t& total_out,
                      int32_t& len_out) {
        const int32_t n = num_cells;
        const int32_t n_tot = num_total_cells;
        const int32_t nf = num_faces;
        const int blk = 256;
        const int grd_cells = (n + blk - 1) / blk;
        const int grd_total = (n_tot + blk - 1) / blk;
        const int grd_faces = (nf + blk - 1) / blk;
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(levels, 0xFF, static_cast<size_t>(n_tot), stream));
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(d_pg_counts, 0, 2 * sizeof(int32_t), stream));
        dw_pg_seed_cells_kernel<<<grd_cells, blk, 0, stream>>>(
            n, stage_tol, stage, outer_stage, within, levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_seed_ghosts_kernel<<<grd_faces, blk, 0, stream>>>(
            nf, n, first_outer ? 1 : 0, stage_tol,
            d_face_cell_a, d_face_cell_b, d_face_min_elev,
            stage, outer_stage, d_prev_stage, within, levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        for (uint8_t hop = 0; hop < PG_FRINGE; ++hop) {
            dw_pg_expand_hop_kernel<<<grd_faces, blk, 0, stream>>>(
                nf, hop, d_face_cell_a, d_face_cell_b, cur, levels);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        dw_pg_mark_fringe_ghosts_kernel<<<grd_faces, blk, 0, stream>>>(
            nf, n, d_face_cell_a, d_face_cell_b, cur, levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_count_marked_kernel<<<grd_total, blk, 0, stream>>>(
            n_tot, n, grd_cells, levels, d_pg_block_counts, d_pg_counts);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_counts_pinned, d_pg_counts,
                                                 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        total_out = h_pg_counts_pinned[0];
        len_out = h_pg_counts_pinned[1];
        return FU_GPU_AGMG_OK;
    }

    // Compact the grid the last `pg_select` marked into `levels` (sorted physical cells), then
    // assemble its matrix, targets and residual at `stage` (`held` / `edges`: see
    // `dw_pg_assemble_kernel`). `first_sum` holds the residual of the assembled stage.
    int32_t pg_build(const FuGpuDwStepInput* in,
                     const double* d_src_ptr,
                     const uint8_t* levels,
                     int32_t len,
                     const double* stage,
                     const double* held,
                     double* edges,
                     int32_t& pg_nnz_out,
                     DwReduceSummary& first_sum) {
        const int32_t n = num_cells;
        const int blk = 256;
        const int grd_cells = (n + blk - 1) / blk;
        int32_t rc = ensure_pg_cell_cap(len);
        if (rc != FU_GPU_AGMG_OK) return rc;
        dw_pg_prefix_sum_single_block_kernel<<<1, blk, 0, stream>>>(
            grd_cells, d_pg_block_counts, d_pg_block_offsets, nullptr);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_compact_cells_kernel<<<grd_cells, blk, 0, stream>>>(
            n, levels, d_pg_block_offsets, d_pg_cells, d_pg_pos);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());

        const int grd_pg = (len + blk - 1) / blk;
        dw_pg_count_nnz_kernel<<<grd_pg, blk, 0, stream>>>(
            len, d_pg_cells, levels, d_upper_row_ptr, d_upper_col_idx,
            d_lower_row_ptr, d_lower_col_idx, d_pg_row_nnz);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_prefix_sum_single_block_kernel<<<1, blk, 0, stream>>>(
            len, d_pg_row_nnz, d_pg_row_ptr, &d_pg_row_ptr[len]);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_counts_pinned, &d_pg_row_ptr[len],
                                                 sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        const int32_t pg_nnz = h_pg_counts_pinned[0];
        rc = ensure_pg_nnz_cap(pg_nnz);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (edges) {
            DW_CUDA_TRY(&last_error, cudaMemsetAsync(edges, 0xFF,
                                                     static_cast<size_t>(num_faces) * sizeof(double),
                                                     stream));
        }

        dw_pg_assemble_kernel<<<grd_pg, blk, 0, stream>>>(
            len, in->dt, in->theta, cfg.residual_area_fraction,
            d_pg_cells, levels, d_pg_pos, d_pg_row_ptr,
            beds(), d_cell_surface_area,
            d_cell_face_offsets, d_cell_face_entries,
            d_face_cell_a, d_face_cell_b, d_face_upper_slot,
            d_face_type_step, d_face_bc_val, d_face_inv_dist, d_face_pressure_factor,
            d_face_conductance, held, edges,
            d_upper_row_ptr, d_upper_col_idx, d_upper_values,
            d_lower_row_ptr, d_lower_col_idx, d_lower_val_slot,
            d_stage_pdiag_outer, d_stage_tgt_outer,
            stage, d_prev_stage, d_src_ptr, link.count > 0 ? link.d_volume : nullptr,
            d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
            d_pg_col_idx, d_pg_val, d_pg_diag, d_pg_inv_diag, d_pg_pdiag, d_pg_target,
            d_pg_stage, d_pg_rhs, d_block_reduce);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_pg, d_block_reduce, d_final_reduce);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                 sizeof(DwReduceSummary), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        first_sum = *h_summary_pinned;
        if (first_sum.nonfinite_flag != 0) {
            set_dw_error(&last_error, "partial grid assembly produced non-finite values");
            return FU_GPU_AGMG_ERR_NOT_CONVERGED;
        }
        pg_nnz_out = pg_nnz;
        return FU_GPU_AGMG_OK;
    }

    // The local re-solve under the outer rule, ported from the host's `dw_partial.rs` (
    // `try_correction` / `solve_grid` / `select_next`) without its limited withdrawals, which the
    // resident engine does not take:
    //
    // - Each local outer iteration solves, with the storage slope of the stage reached on the
    //   diagonal, until its volume residual is in tolerance. Its first solve is unconditional and
    //   ends it when the residual was in tolerance before. A local outer iteration that reaches
    //   `max_iterations` solves without the native iteration cap gives the step back to the full
    //   mesh; under the cap it ends at `max_iterations + 1` solves.
    // - The grid settles when the correction of the outer iteration is in tolerance at every wet
    //   cell; `after_local_solve` counts outer iterations against the limit.
    // - After an outer iteration that does not settle, the cells of the grid in use that moved
    //   by more than the stage tolerance choose a smaller grid by the rule of the first one, with
    //   the grid in use as the current grid (0.3 of its cells, growing only through the faces it
    //   solves for). The faces the grid in use cut keep their flow on the next one.
    //
    // - Structure flows are relaxed once per local outer iteration, at the stages it reached, and
    //   act without a tangent; while they move, the grid does not settle.
    //
    // - Under the HEC-RAS 6.6 rule (`empty_grid_ends`) a linked step ends where no cell seeds the
    //   next grid, from the third outer iteration on, while a structure flow still moves (the
    //   host's `empty_grid_ends_step`). `empty_out` is set then, and the empty grid counts as one
    //   more outer iteration of one solve.
    //
    // Outputs as `try_partial_correction`, plus `pg_outers_out`, the local outer iterations.
    int32_t try_partial_correction_outer(
        const FuGpuDwStepInput* in,
        const double* d_src_ptr,
        int32_t outer_iterations,
        int32_t solves_before,
        bool& accepted_out,
        bool& capped_out,
        bool& empty_out,
        int32_t& pg_solves_out,
        int32_t& pg_outers_out,
        double& max_vol_res_out,
        double& reported_res_depth_out,
        int32_t& reported_res_cell_out,
        double& max_corr_out,
        int32_t& max_corr_cell_out,
        int32_t& total_krylov_iters_io,
        double& refresh_ms_io,
        double& solve_ms_io) {
        accepted_out = false;
        capped_out = false;
        empty_out = false;
        pg_solves_out = 0;
        pg_outers_out = 0;
        const int32_t n = num_cells;
        const int32_t n_tot = num_total_cells;
        const int blk = 256;
        const size_t stage_bytes = static_cast<size_t>(n) * sizeof(double);
        const int32_t pg_limit = static_cast<int32_t>(
            static_cast<double>(active_total > 0 ? active_total : n_tot) * PG_FRACTION);
        if (pg_limit <= 0) return FU_GPU_AGMG_OK;

        int32_t grid_total = 0, len = 0;
        int32_t rc = pg_select(in->stage_tolerance, outer_iterations == 1, d_stage, d_outer_stage,
                               active_total > 0 ? d_active_levels : nullptr, nullptr, d_pg_levels,
                               grid_total, len);
        if (rc != FU_GPU_AGMG_OK) return rc;
        const bool empty_ends = empty_grid_ends && link.count > 0;
        if (empty_ends && grid_total <= 0 && outer_iterations > 1) {
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_outer_stage, d_stage, stage_bytes,
                                                     cudaMemcpyDeviceToDevice, stream));
            accepted_out = true;
            empty_out = true;
            pg_solves_out = 1;
            pg_outers_out = 1;
            return FU_GPU_AGMG_OK;
        }
        if (grid_total <= 0 || grid_total > pg_limit || len <= 0) {
            return FU_GPU_AGMG_OK;
        }
        pg_first_cells = len;
        rc = ensure_pg_outer_bufs();
        if (rc != FU_GPU_AGMG_OK) return rc;
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_state, d_stage, stage_bytes,
                                                 cudaMemcpyDeviceToDevice, stream));

        uint8_t* levels = d_pg_levels;
        uint8_t* spare = d_pg_levels_alt;
        const double* held = nullptr;
        double* edges = d_pg_edge_a;
        bool have_before = false;
        int32_t solves = 0;
        int32_t outers = 0;
        const int32_t inner_limit = in->max_iterations + (iteration_cap ? 1 : 0);

        FuGpuAgmgHandle* pg_agmg = nullptr;
        std::vector<int32_t> h_pg_u_rp, h_pg_u_ci;
        std::vector<double> h_pg_u_val, h_pg_rhs_buf, h_pg_sol_buf;
        auto cleanup_pg = [&]() {
            if (pg_agmg) {
                fu_gpu_agmg_destroy(pg_agmg);
                pg_agmg = nullptr;
            }
        };
        auto fail = [&](int32_t code) {
            cleanup_pg();
            return code;
        };

        while (true) {
            // One local grid: compact and assemble it at the stages reached.
            const int grd_pg = (len + blk - 1) / blk;
            int32_t pg_nnz = 0;
            DwReduceSummary first_sum{};
            // `ensure_pg_cell_cap` (in `pg_build`) sizes `d_pg_outer_before` under this rule.
            rc = pg_build(in, d_src_ptr, levels, len, d_pg_state, held, edges, pg_nnz, first_sum);
            if (rc != FU_GPU_AGMG_OK) return fail(rc);
            cleanup_pg();
            bool chol_factored = false;
            double entry_depth = first_sum.max_res_depth;
            int32_t entry_cell = first_sum.max_res_cell;
            bool next_grid = false;

            while (!next_grid) {
                // One local outer iteration.
                DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_outer_before, d_pg_stage,
                                                         static_cast<size_t>(len) * sizeof(double),
                                                         cudaMemcpyDeviceToDevice, stream));
                int32_t inner = 0;
                DwReduceSummary last{};
                double res_depth = 0.0;
                int32_t res_cell = -1;
                while (true) {
                    rc = solve_pg_linear(len, pg_nnz, chol_factored, pg_agmg,
                                         h_pg_u_rp, h_pg_u_ci, h_pg_u_val, h_pg_rhs_buf, h_pg_sol_buf,
                                         total_krylov_iters_io, refresh_ms_io, solve_ms_io);
                    if (rc != FU_GPU_AGMG_OK) return fail(rc);
                    inner += 1;
                    solves += 1;
                    dw_pg_apply_delta_kernel<<<grd_pg, blk, 0, stream>>>(
                        len, d_pg_delta, d_pg_stage, nullptr);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    dw_pg_eval_refresh_kernel<<<grd_pg, blk, 0, stream>>>(
                        len, cfg.residual_area_fraction,
                        d_pg_cells, d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_diag, d_pg_inv_diag,
                        d_pg_pdiag, d_pg_target, d_pg_stage, beds(), d_cell_surface_area,
                        d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
                        d_pg_rhs, d_block_reduce);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_pg, d_block_reduce, d_final_reduce);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                             sizeof(DwReduceSummary),
                                                             cudaMemcpyDeviceToHost, stream));
                    DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                    last = *h_summary_pinned;
                    if (last.nonfinite_flag != 0) {
                        set_dw_error(&last_error, "non-finite partial DW stage correction");
                        return fail(FU_GPU_AGMG_ERR_NOT_CONVERGED);
                    }
                    if (last._pad0 != 0) {
                        // The storage diagonal moved: the next solve factors afresh.
                        chol_factored = false;
                        cleanup_pg();
                    }
                    if (inner == 1 && entry_depth < in->volume_tolerance) {
                        res_depth = entry_depth;
                        res_cell = entry_cell;
                        break;
                    }
                    if (last.max_res_depth < in->volume_tolerance) {
                        res_depth = last.max_res_depth;
                        res_cell = last.max_res_cell;
                        break;
                    }
                    if (inner >= inner_limit) {
                        if (!iteration_cap) return fail(FU_GPU_AGMG_OK);
                        res_depth = last.max_res_depth;
                        res_cell = last.max_res_cell;
                        break;
                    }
                }
                outers += 1;

                dw_pg_outer_correction_kernel<<<grd_pg, blk, 0, stream>>>(
                    len, d_pg_cells, d_pg_stage, d_pg_outer_before, beds(), d_block_reduce);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_pg, d_block_reduce, d_final_reduce);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                         sizeof(DwReduceSummary),
                                                         cudaMemcpyDeviceToHost, stream));
                DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                const DwReduceSummary corr = *h_summary_pinned;
                // Structure flows that still move hold the step open, up to its outer-iteration
                // limit.
                const bool held_open = link.count > 0 && link.moving &&
                                       outer_iterations + outers < in->max_iterations;
                const bool settled = corr.max_correction < in->stage_tolerance && !held_open;
                const bool at_limit = iteration_cap ? (solves_before + solves > in->max_iterations)
                                                    : (outers == in->max_iterations);
                if (settled || (at_limit && iteration_cap)) {
                    // Accept: the stages reached, and as reference those at the start of each
                    // cell's last local outer iteration.
                    if (d_volume_stage) {
                        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_volume_stage,
                                                                 have_before ? d_pg_before : d_pg_state,
                                                                 stage_bytes, cudaMemcpyDeviceToDevice,
                                                                 stream));
                        dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                            len, d_pg_cells, d_pg_outer_before, d_volume_stage);
                        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    }
                    // Keep `d_outer_stage` aligned with the final outer reference (matching CPU
                    // `dw.rs`: outside the final local grid, `have_before ? d_pg_before : d_pg_state`;
                    // inside it, `d_pg_outer_before`).
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_outer_stage,
                                                             have_before ? d_pg_before : d_pg_state,
                                                             stage_bytes, cudaMemcpyDeviceToDevice,
                                                             stream));
                    dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                        len, d_pg_cells, d_pg_outer_before, d_outer_stage);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    if (have_before) {
                        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_stage, d_pg_state, stage_bytes,
                                                                 cudaMemcpyDeviceToDevice, stream));
                    }
                    dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                        len, d_pg_cells, d_pg_stage, d_stage);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                    accepted_out = true;
                    capped_out = iteration_cap && solves_before + solves > in->max_iterations &&
                                 corr.max_correction != 0.0;
                    pg_solves_out = solves;
                    pg_outers_out = outers;
                    max_vol_res_out = last.max_vol_res;
                    reported_res_depth_out = res_depth;
                    reported_res_cell_out = res_cell;
                    max_corr_out = corr.max_correction;
                    max_corr_cell_out = corr.max_corr_cell;
                    if (diag.enabled) diag.pg_outers += static_cast<uint64_t>(outers);
                    return fail(FU_GPU_AGMG_OK);
                }
                if (at_limit) return fail(FU_GPU_AGMG_OK); // the full mesh continues

                // Solve again: the whole-mesh stages take this outer iteration's local ones.
                if (!have_before) {
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_pg_before, d_pg_state, stage_bytes,
                                                             cudaMemcpyDeviceToDevice, stream));
                    have_before = true;
                }
                dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                    len, d_pg_cells, d_pg_outer_before, d_pg_before);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                    len, d_pg_cells, d_pg_stage, d_pg_state);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                if (link.count > 0) {
                    link.relaxed_locally = true;
                    rc = link_call(FU_GPU_DW_LINK_LOCAL, outer_iterations + outers, d_pg_state);
                    if (rc == FU_GPU_AGMG_OK) rc = link_hold(in->dt);
                    if (rc != FU_GPU_AGMG_OK) return fail(rc);
                }

                // A smaller grid around the cells that still move (`select_next`).
                int32_t next_total = 0, next_len = 0;
                rc = pg_select(in->stage_tolerance, false, d_pg_state, d_pg_before, levels, levels,
                               spare, next_total, next_len);
                if (rc != FU_GPU_AGMG_OK) return fail(rc);
                if (empty_ends && next_total <= 0) {
                    // The stages reached are the accepted ones and their own reference.
                    for (double* d_into : {d_stage, d_outer_stage, d_volume_stage}) {
                        if (!d_into) continue;
                        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_into, d_pg_state, stage_bytes,
                                                                 cudaMemcpyDeviceToDevice, stream));
                    }
                    accepted_out = true;
                    empty_out = true;
                    pg_solves_out = solves + 1;
                    pg_outers_out = outers + 1;
                    max_vol_res_out = last.max_vol_res;
                    if (diag.enabled) diag.pg_outers += static_cast<uint64_t>(outers);
                    return fail(FU_GPU_AGMG_OK);
                }
                const int32_t next_limit =
                    static_cast<int32_t>(static_cast<double>(grid_total) * PG_FRACTION);
                if (next_total > 0 && next_total <= next_limit && next_len > 0) {
                    std::swap(levels, spare);
                    grid_total = next_total;
                    len = next_len;
                    held = edges;
                    edges = (edges == d_pg_edge_a) ? d_pg_edge_b : d_pg_edge_a;
                    if (diag.enabled) diag.pg_nested += 1;
                    next_grid = true;
                } else {
                    if (link.count > 0) {
                        // The next outer iteration starts under the new flows.
                        const DwLinkView v = link.view();
                        dw_link_local_kernel<<<(v.cells + blk - 1) / blk, blk, 0, stream>>>(
                            v, levels, d_pg_pos, d_pg_target, d_pg_rhs);
                        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                        dw_pg_eval_refresh_kernel<<<grd_pg, blk, 0, stream>>>(
                            len, cfg.residual_area_fraction,
                            d_pg_cells, d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_diag,
                            d_pg_inv_diag, d_pg_pdiag, d_pg_target, d_pg_stage, beds(),
                            d_cell_surface_area, d_cell_drop, d_chtab_offsets, d_chtab_z,
                            d_chtab_v, d_cell_seg_hints, d_pg_rhs, d_block_reduce);
                        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                        dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_pg, d_block_reduce,
                                                                         d_final_reduce);
                        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                                 sizeof(DwReduceSummary),
                                                                 cudaMemcpyDeviceToHost, stream));
                        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
                        last = *h_summary_pinned;
                        if (last.nonfinite_flag != 0) {
                            set_dw_error(&last_error, "non-finite structure flow on a local grid");
                            return fail(FU_GPU_AGMG_ERR_NOT_CONVERGED);
                        }
                    }
                    entry_depth = last.max_res_depth;
                    entry_cell = last.max_res_cell;
                }
            }
        }
    }

    // Attempt exact PartialGrid selection + local correction loop in VRAM.
    // Sets `accepted_out = true` and updates `d_stage` / `d_volume_stage` / metrics if settled;
    // leaves `d_stage` untouched and sets `accepted_out = false` to fall back to full mesh.
    // Under the native iteration cap the local solves count toward the step's limit
    // (`solves_before` full solves already taken) and the local grid keeps its state there,
    // reported capped when its correction is nonzero (`dw_partial.rs`, `after_local_solve`).
    int32_t try_partial_correction(
        const FuGpuDwStepInput* in,
        const double* d_src_ptr,
        int32_t outer_iterations,
        int32_t solves_before,
        bool& accepted_out,
        bool& capped_out,
        int32_t& pg_solves_out,
        double& max_vol_res_out,
        double& reported_res_depth_out,
        int32_t& reported_res_cell_out,
        double& max_corr_out,
        int32_t& max_corr_cell_out,
        int32_t& total_krylov_iters_io,
        double& refresh_ms_io,
        double& solve_ms_io) {
        accepted_out = false;
        capped_out = false;
        pg_solves_out = 0;
        const int32_t n = num_cells;
        const int32_t n_tot = num_total_cells;
        const int blk = 256;
        const int32_t pg_limit = static_cast<int32_t>(
            static_cast<double>(active_total > 0 ? active_total : n_tot) * PG_FRACTION);
        if (pg_limit <= 0) return FU_GPU_AGMG_OK;

        // 1. 5-hop BFS selection over physical + ghost cells.
        int32_t total_marked = 0, len = 0;
        int32_t rc = pg_select(in->stage_tolerance, outer_iterations == 1, d_stage, d_outer_stage,
                               active_total > 0 ? d_active_levels : nullptr, nullptr, d_pg_levels,
                               total_marked, len);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (total_marked <= 0 || total_marked > pg_limit || len <= 0) {
            return FU_GPU_AGMG_OK;
        }
        pg_first_cells = len;

        // 2-3. Sorted compaction, local assembly and initial residual.
        const int grd_pg = (len + blk - 1) / blk;
        int32_t pg_nnz = 0;
        DwReduceSummary first_sum{};
        rc = pg_build(in, d_src_ptr, d_pg_levels, len, d_stage, nullptr, nullptr, pg_nnz, first_sum);
        if (rc != FU_GPU_AGMG_OK) return rc;

        // 4. Local inner Newton loop with FIXED local matrix (`dw_partial.rs:381-447`).
        bool chol_factored = false;
        FuGpuAgmgHandle* pg_agmg = nullptr;
        std::vector<int32_t> h_pg_u_rp, h_pg_u_ci;
        std::vector<double> h_pg_u_val, h_pg_rhs_buf, h_pg_sol_buf;

        auto cleanup_pg = [&]() {
            if (pg_agmg) {
                fu_gpu_agmg_destroy(pg_agmg);
                pg_agmg = nullptr;
            }
        };

        double before_last_depth = first_sum.max_res_depth;
        int32_t before_last_cell = first_sum.max_res_cell;
        int32_t pg_inner = 1;
        while (true) {
            rc = solve_pg_linear(len, pg_nnz, chol_factored, pg_agmg,
                                 h_pg_u_rp, h_pg_u_ci, h_pg_u_val, h_pg_rhs_buf, h_pg_sol_buf,
                                 total_krylov_iters_io, refresh_ms_io, solve_ms_io);
            if (rc != FU_GPU_AGMG_OK) {
                cleanup_pg();
                return rc;
            }
            dw_pg_apply_delta_kernel<<<grd_pg, blk, 0, stream>>>(
                len, d_pg_delta, d_pg_stage, d_pg_stage_before);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            dw_pg_eval_res_reduce_kernel<<<grd_pg, blk, 0, stream>>>(
                len, cfg.residual_area_fraction, in->stage_tolerance, in->volume_tolerance,
                d_pg_cells, d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_pdiag, d_pg_target,
                d_pg_stage, d_pg_stage_before, beds(), d_cell_surface_area,
                d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
                d_pg_rhs, d_block_reduce);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_pg, d_block_reduce, d_final_reduce);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                     sizeof(DwReduceSummary), cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            DwReduceSummary pg_sum = *h_summary_pinned;
            if (pg_sum.nonfinite_flag != 0) {
                cleanup_pg();
                set_dw_error(&last_error, "non-finite partial DW stage correction");
                return FU_GPU_AGMG_ERR_NOT_CONVERGED;
            }
            bool settled = (pg_sum._pad0 == 0);
            const bool step_at_limit =
                iteration_cap && solves_before + pg_inner > in->max_iterations;
            if (settled || step_at_limit) {
                capped_out = !settled && iteration_cap && pg_sum.max_correction != 0.0;
                if (d_volume_stage) {
                    DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_volume_stage, d_stage,
                                                             static_cast<size_t>(n) * sizeof(double),
                                                             cudaMemcpyDeviceToDevice, stream));
                    dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                        len, d_pg_cells, d_pg_stage_before, d_volume_stage);
                    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                DW_CUDA_TRY(&last_error, cudaMemcpyAsync(d_outer_stage, d_stage,
                                                         static_cast<size_t>(n) * sizeof(double),
                                                         cudaMemcpyDeviceToDevice, stream));
                dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                    len, d_pg_cells, d_pg_stage_before, d_outer_stage);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                dw_pg_scatter_kernel<<<grd_pg, blk, 0, stream>>>(
                    len, d_pg_cells, d_pg_stage, d_stage);
                DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
                accepted_out = true;
                pg_solves_out = pg_inner;
                max_vol_res_out = pg_sum.max_vol_res;
                if (pg_inner > 1) {
                    reported_res_depth_out = before_last_depth;
                    reported_res_cell_out = before_last_cell;
                } else if (first_sum.max_res_depth < in->volume_tolerance) {
                    reported_res_depth_out = first_sum.max_res_depth;
                    reported_res_cell_out = first_sum.max_res_cell;
                } else {
                    reported_res_depth_out = pg_sum.max_res_depth;
                    reported_res_cell_out = pg_sum.max_res_cell;
                }
                max_corr_out = pg_sum.max_correction;
                max_corr_cell_out = pg_sum.max_corr_cell;
                cleanup_pg();
                return FU_GPU_AGMG_OK;
            }
            if (!iteration_cap && pg_inner >= in->max_iterations) {
                cleanup_pg();
                return FU_GPU_AGMG_OK; // accepted_out stays false -> full mesh continues from prior stage
            }
            before_last_depth = pg_sum.max_res_depth;
            before_last_cell = pg_sum.max_res_cell;
            pg_inner += 1;
        }
    }

    // Front-local nonlinear pre-collapse on the residual `d_rhs` of the current `d_stage`
    // (evaluated with the outer-1 or later stage weights, `use_outer`). Sets `applied_out`
    // when the local stages were written back to `d_stage`; leaves `d_stage` untouched
    // otherwise (empty or oversized selection, non-finite local iterate).
    int32_t try_aspin_collapse(const FuGpuDwStepInput* in,
                               int use_outer,
                               bool& applied_out,
                               int32_t& cells_out,
                               int32_t& local_solves_out,
                               int32_t& total_krylov_iters_io,
                               double& refresh_ms_io,
                               double& solve_ms_io) {
        applied_out = false;
        cells_out = 0;
        local_solves_out = 0;
        const int32_t n = num_cells;
        const int32_t nf = num_faces;
        const int blk = 256;
        const int grd_cells = (n + blk - 1) / blk;
        const int grd_faces = (nf + blk - 1) / blk;
        const int32_t max_cells = std::max<int32_t>(16, std::min<int32_t>(aspin_max_cells, n / 2));

        // 1. Seed the failing wet cells and grow `aspin_hops` hops across nonzero conductances.
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(d_pg_levels, 0xFF, static_cast<size_t>(num_total_cells), stream));
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(d_pg_counts, 0, 2 * sizeof(int32_t), stream));
        dw_aspin_seed_kernel<<<grd_cells, blk, 0, stream>>>(
            n, in->volume_tolerance, cfg.residual_area_fraction, beds(), d_cell_surface_area,
            d_stage, d_rhs, d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
            d_pg_levels);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        for (int32_t hop = 0; hop < aspin_hops; ++hop) {
            dw_aspin_expand_hop_kernel<<<grd_faces, blk, 0, stream>>>(
                nf, n, static_cast<uint8_t>(hop), d_face_cell_a, d_face_cell_b, d_face_upper_slot,
                d_upper_values, d_pg_levels);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        dw_pg_count_marked_kernel<<<grd_cells, blk, 0, stream>>>(
            n, n, grd_cells, d_pg_levels, d_pg_block_counts, d_pg_counts);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_counts_pinned, d_pg_counts,
                                                 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        const int32_t len = h_pg_counts_pinned[1];
        cells_out = len;
        if (len <= 0) return FU_GPU_AGMG_OK;
        if (len > max_cells) {
            diag.aspin_too_large += 1;
            return FU_GPU_AGMG_OK;
        }

        // 2. Sorted compaction, compact CSR pattern of the subset, local assembly.
        int32_t rc = ensure_pg_cell_cap(len);
        if (rc != FU_GPU_AGMG_OK) return rc;
        dw_pg_prefix_sum_single_block_kernel<<<1, blk, 0, stream>>>(
            grd_cells, d_pg_block_counts, d_pg_block_offsets, nullptr);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_compact_cells_kernel<<<grd_cells, blk, 0, stream>>>(
            n, d_pg_levels, d_pg_block_offsets, d_pg_cells, d_pg_pos);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        const int grd_loc = (len + blk - 1) / blk;
        dw_pg_count_nnz_kernel<<<grd_loc, blk, 0, stream>>>(
            len, d_pg_cells, d_pg_levels, d_upper_row_ptr, d_upper_col_idx,
            d_lower_row_ptr, d_lower_col_idx, d_pg_row_nnz);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_pg_prefix_sum_single_block_kernel<<<1, blk, 0, stream>>>(
            len, d_pg_row_nnz, d_pg_row_ptr, &d_pg_row_ptr[len]);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_pg_counts_pinned, &d_pg_row_ptr[len],
                                                 sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        const int32_t loc_nnz = h_pg_counts_pinned[0];
        rc = ensure_pg_nnz_cap(loc_nnz);
        if (rc != FU_GPU_AGMG_OK) return rc;
        dw_aspin_assemble_kernel<<<grd_loc, blk, 0, stream>>>(
            len, use_outer, cfg.residual_area_fraction,
            d_pg_cells, d_pg_levels, d_pg_pos, d_pg_row_ptr,
            beds(), d_cell_surface_area,
            d_upper_row_ptr, d_upper_col_idx, d_upper_values,
            d_lower_row_ptr, d_lower_col_idx, d_lower_val_slot,
            d_conductance_sum, d_stage_pdiag_iter1, d_stage_pdiag_outer,
            d_stage, d_rhs,
            d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
            d_pg_col_idx, d_pg_val, d_pg_diag, d_pg_inv_diag, d_pg_pdiag, d_pg_target,
            d_pg_stage, d_pg_stage_before, d_pg_rhs, d_block_reduce);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_loc, d_block_reduce, d_final_reduce);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                 sizeof(DwReduceSummary), cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        DwReduceSummary sum = *h_summary_pinned;
        if (sum.nonfinite_flag != 0) return FU_GPU_AGMG_OK;

        // 3. Local Newton: the Jacobian diagonal follows the storage area of each iterate.
        // `d_pg_pcg_q` / `d_pg_pcg_z` carry V(z) / storage area between the update and the
        // residual kernels (the compact PCG overwrites them only inside the next solve).
        const double local_tol = std::max(in->volume_tolerance * aspin_tol_factor, 1e-12);
        bool chol_factored = false;
        FuGpuAgmgHandle* loc_agmg = nullptr;
        std::vector<int32_t> h_u_rp, h_u_ci;
        std::vector<double> h_u_val, h_rhs_buf, h_sol_buf;
        auto drop_agmg = [&]() {
            if (loc_agmg) {
                fu_gpu_agmg_destroy(loc_agmg);
                loc_agmg = nullptr;
            }
        };
        for (int32_t it = 0; it < aspin_max_iters; ++it) {
            if (it > 0 && sum.max_res_depth < local_tol) break;
            chol_factored = false;
            drop_agmg(); // the diagonal changed: no reuse of a compact hierarchy
            rc = solve_pg_linear(len, loc_nnz, chol_factored, loc_agmg,
                                 h_u_rp, h_u_ci, h_u_val, h_rhs_buf, h_sol_buf,
                                 total_krylov_iters_io, refresh_ms_io, solve_ms_io);
            if (rc != FU_GPU_AGMG_OK) {
                drop_agmg();
                return rc;
            }
            local_solves_out += 1;
            dw_aspin_update_kernel<<<grd_loc, blk, 0, stream>>>(
                len, d_pg_cells, d_cell_surface_area, d_pg_row_ptr, d_pg_delta, d_pg_pdiag,
                d_cell_drop, d_chtab_offsets, d_chtab_z, d_chtab_v, d_cell_seg_hints,
                d_pg_stage, d_pg_val, d_pg_diag, d_pg_inv_diag, d_pg_pcg_q, d_pg_pcg_z);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            dw_aspin_residual_kernel<<<grd_loc, blk, 0, stream>>>(
                len, cfg.residual_area_fraction, d_pg_cells, beds(), d_cell_surface_area,
                d_pg_row_ptr, d_pg_col_idx, d_pg_val, d_pg_pdiag, d_pg_target,
                d_pg_stage, d_pg_stage_before, d_pg_pcg_q, d_pg_pcg_z, d_pg_delta,
                d_pg_rhs, d_block_reduce);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            dw_reduce_finalize_kernel<<<1, blk, 0, stream>>>(grd_loc, d_block_reduce, d_final_reduce);
            DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
            DW_CUDA_TRY(&last_error, cudaMemcpyAsync(h_summary_pinned, d_final_reduce,
                                                     sizeof(DwReduceSummary), cudaMemcpyDeviceToHost, stream));
            DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            sum = *h_summary_pinned;
            if (sum.nonfinite_flag != 0) {
                drop_agmg();
                return FU_GPU_AGMG_OK; // d_stage untouched
            }
        }
        drop_agmg();

        // 4. Write the local stages back.
        dw_pg_scatter_kernel<<<grd_loc, blk, 0, stream>>>(len, d_pg_cells, d_pg_stage, d_stage);
        DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
        applied_out = true;
        return FU_GPU_AGMG_OK;
    }
};

// ============================================================================
// C ABI Exports (`fu_gpu_dw_*`)
// ============================================================================

// Overrides the defaults of `h` with the environment. False, with the message, when a set variable
// cannot be used. The pressure solver reads its own settings when it is created.
static bool read_env_settings(FuGpuDwHandle* h, bool& capture_graph, std::string& invalid) {
    using fu_env::Low;
    fu_env::Reader env;
    std::string word;
    env.flag("FAST_UNSTEADY_GPU_VRAM_ACTIVE", h->vram_active);
    env.flag("FAST_UNSTEADY_GPU_VRAM_PARTIAL", h->enable_partial_grid);
    // Local re-solve rule: `outer`, or `solve`, the earlier device rule.
    if (env.text("FAST_UNSTEADY_GPU_DW_LOCAL_RULE", word)) {
        if (word == "solve" || word == "outer") {
            h->local_rule = word == "outer" ? 1 : 0;
        } else {
            env.refuse("FAST_UNSTEADY_GPU_DW_LOCAL_RULE", "outer (default) or solve");
        }
    }
    // Unmasked outer-2 skip: off (default); on or vol = the step's volume tolerance; another
    // positive number = that residual-depth threshold in feet.
    if (env.text("FAST_UNSTEADY_GPU_DW_OUTER2_SKIP", word)) {
        double feet = 0.0;
        if (fu_env::is_off(word)) {
            h->outer2_skip_mode = 0;
        } else if (fu_env::is_on(word) || word == "vol") {
            h->outer2_skip_mode = 1;
        } else if (fu_env::parse_real(word, feet) && feet > 0.0) {
            h->outer2_skip_mode = 2;
            h->outer2_skip_tol = feet;
        } else {
            env.refuse("FAST_UNSTEADY_GPU_DW_OUTER2_SKIP", "0, 1, off, on, vol or a number of feet above 0");
        }
    }
    // Certified-inexact Krylov stop tolerance in feet (default 1e-6).
    if (env.text("FAST_UNSTEADY_GPU_DW_CERT_TOL", word)) {
        double feet = 0.0;
        if (fu_env::is_off(word)) {
            h->cert_tol = 0.0;
        } else if (fu_env::parse_real(word, feet) && feet > 0.0) {
            h->cert_tol = feet;
        } else {
            env.refuse("FAST_UNSTEADY_GPU_DW_CERT_TOL", "0, off or a number of feet above 0");
        }
    }
    // Certified-stop bound (default: the form FAST_UNSTEADY_GPU_AMG_CERT_STRICT selects).
    env.flag("FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH", h->selective);
    if (h->selective) h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
    fu_agmg_internal::read_cert_mode(env, "FAST_UNSTEADY_GPU_DW_CERT_MODE", h->cert_mode);
    if (h->cfg.breach_cert) h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
    h->cert_enclosure = h->cert_mode == fu_agmg_internal::FU_CERT_ENCLOSURE;
    if (h->cert_enclosure) h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
    if (h->selective && (!(h->cert_tol > 0.0) || h->cert_mode != fu_agmg_internal::FU_CERT_SCHUR_COLLATZ))
        env.refuse("FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH", "a positive tolerance and Schur-Collatz or enclosure");
    // Tier 2 cap of a large local grid.
    if (env.text("FAST_UNSTEADY_GPU_PG_PCG_CAP", word)) {
        long long cap = 0;
        if (fu_env::is_off(word)) {
            h->pg_pcg_cap = FuGpuDwHandle::PG_PCG_CAP_BASE;
        } else if (fu_env::parse_integer(word, cap) && cap >= FuGpuDwHandle::PG_PCG_CAP_BASE && cap <= 4096) {
            h->pg_pcg_cap = static_cast<int>(cap);
        } else {
            env.refuse("FAST_UNSTEADY_GPU_PG_PCG_CAP", "0, off or an integer from 32 to 4096");
        }
    }
    env.flag("FAST_UNSTEADY_DW_DIAG", h->diag.enabled);
    // Front-local nonlinear pre-collapse (default off) and its controls.
    env.flag("FAST_UNSTEADY_GPU_DW_ASPIN", h->aspin_enabled);
    // Hops stay below the partial-grid fringe level (5) so every subset edge is kept.
    env.integer("FAST_UNSTEADY_GPU_DW_ASPIN_HOPS", 0, 4, h->aspin_hops);
    env.integer("FAST_UNSTEADY_GPU_DW_ASPIN_MAX_ITERS", 1, 64, h->aspin_max_iters);
    env.integer("FAST_UNSTEADY_GPU_DW_ASPIN_MAX_CELLS", 16, 100000000, h->aspin_max_cells);
    env.real("FAST_UNSTEADY_GPU_DW_ASPIN_POLISH_TOL", Low::Included, 0.0, 1.0, h->aspin_polish_tol);
    env.real("FAST_UNSTEADY_GPU_DW_ASPIN_TOL_FACTOR", Low::Included, 0.0, 1.0, h->aspin_tol_factor);
    // Preconditioner CUDA-graph capture: off replays the cycle as individual launches; on keeps
    // the configured capture.
    bool keep = true;
    env.flag("FAST_UNSTEADY_GPU_DW_GRAPH", keep);
    capture_graph = capture_graph && keep;
    invalid = env.error();
    return env.ok();
}

namespace {

// The one allocation of the water-surface and face-velocity envelopes: per cell two binary64 values
// and two days, then per face four binary32 values and a flag.
int32_t alloc_envelopes(FuGpuDwHandle* h) {
    if (h->d_env) return FU_GPU_AGMG_OK;
    const size_t bytes = static_cast<size_t>(h->num_cells) * 24 + static_cast<size_t>(h->num_faces) * 17;
    DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_env, bytes));
    DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_env, 0, bytes, h->stream));
    h->env_bytes = bytes;
    h->dw_vram_bytes += bytes;
    return FU_GPU_AGMG_OK;
}

// Bring every envelope to page-locked memory in one transfer, unless it is there already.
int32_t fetch_envelopes(FuGpuDwHandle* h) {
    if (h->env_read) return FU_GPU_AGMG_OK;
    if (!h->h_env) {
        void* host = nullptr;
        const int32_t rc = gpu_pinned_alloc(h->env_bytes, &host);
        if (rc != GPU_IO_OK) {
            set_dw_error(&h->last_error, gpu_io_last_error());
            return rc;
        }
        h->h_env = static_cast<char*>(host);
    }
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_env, h->d_env, h->env_bytes, cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->env_read = true;
    return FU_GPU_AGMG_OK;
}

// Copy an array of the fetched envelopes; `device` is its device address.
template <typename T>
void copy_fetched(const FuGpuDwHandle* h, T* out, const T* device, size_t count) {
    std::memcpy(out, h->h_env + (reinterpret_cast<const char*>(device) - h->d_env), count * sizeof(T));
}

std::array<GpuIoField, 3> snapshot_fields(const FuGpuDwHandle* h) {
    const auto cells = static_cast<uint64_t>(h->num_cells), faces = static_cast<uint64_t>(h->num_faces);
    return {{{h->d_stage, cells, GPU_IO_COPY_F64, 0},
             {h->d_prev_stage, cells, GPU_IO_COPY_F64, 0},
             {h->d_discharge, faces, GPU_IO_COPY_F64, 0}}};
}

}  // namespace

extern "C" {

FU_GPU_AGMG_API int32_t fu_gpu_dw_create(const FuGpuDwMeshDesc* mesh,
                                         const FuGpuDwConfig* cfg,
                                         FuGpuDwHandle** out) {
    if (!mesh || !cfg || !out) {
        set_dw_error(nullptr, "fu_gpu_dw_create: null mesh, config, or output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (mesh->abi_version != FU_GPU_DW_ABI_VERSION || cfg->abi_version != FU_GPU_DW_ABI_VERSION) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "DW ABI version mismatch: expected %u, got mesh=%u cfg=%u",
                      FU_GPU_DW_ABI_VERSION, mesh->abi_version, cfg->abi_version);
        set_dw_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_ABI_MISMATCH;
    }
    if (mesh->num_cells <= 0 || mesh->num_faces <= 0 || mesh->upper_nnz < mesh->num_cells) {
        set_dw_error(nullptr, "fu_gpu_dw_create: invalid mesh dimensions");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!mesh->cell_min_elev || !mesh->cell_surface_area || !mesh->initial_stage ||
        !mesh->upper_row_ptr || !mesh->upper_col_idx ||
        !mesh->face_cell_a || !mesh->face_cell_b || !mesh->face_length ||
        !mesh->face_min_elev || !mesh->face_inv_dist || !mesh->face_output_inv_dist || !mesh->face_upper_slot ||
        !mesh->face_is_boundary || !mesh->face_boundary_sign ||
        !mesh->cell_face_offsets || !mesh->cell_face_entries ||
        !mesh->grad_row_ptr || !mesh->cell_htab_offsets || !mesh->face_htab_offsets) {
        set_dw_error(nullptr, "fu_gpu_dw_create: required mesh pointer is null");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }

    {
        const int cn_ptrs = (mesh->cn_retention ? 1 : 0) + (mesh->cn_abstraction ? 1 : 0) +
                            (mesh->cn_minimum_rate ? 1 : 0) + (mesh->cn_pervious ? 1 : 0);
        if (cn_ptrs != 0 && cn_ptrs != 4) {
            set_dw_error(nullptr, "fu_gpu_dw_create: curve-number arrays must be all set or all null");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
        if (cn_ptrs == 4 && !(mesh->cn_reset_seconds > 0.0)) {
            set_dw_error(nullptr, "fu_gpu_dw_create: curve-number reset time must be positive");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_dw_error(nullptr, err == cudaSuccess ? "no CUDA-capable GPU detected"
                                                 : std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    std::vector<SessionDevice> candidates;
    {
        std::lock_guard<std::mutex> lock(g_session_devices_mutex);
        candidates = g_session_devices;
    }
    const bool pooled = fu_agmg_internal::shared_buffers();
    const bool scheduled = pooled || !candidates.empty();
    if (candidates.empty()) candidates.push_back({cfg->agmg.device_id, 0});
    for (SessionDevice& c : candidates) {
        if (c.id < 0 || c.id >= count) {
            set_dw_error(nullptr, "fu_gpu_dw_create: invalid CUDA device_id");
            return FU_GPU_AGMG_ERR_NO_DEVICE;
        }
        if (c.max_vram_bytes == 0) c.max_vram_bytes = cfg->agmg.max_vram_bytes;
    }

    const int32_t n = mesh->num_cells;
    const int32_t nf = mesh->num_faces;
    const int32_t u_nnz = mesh->upper_nnz;
    const uint32_t cf_nnz = mesh->cell_face_offsets[n];
    const int32_t grad_nnz = mesh->grad_row_ptr[nf];
    int32_t num_total_cells = n;
    for (int32_t f = 0; f < nf; ++f) {
        if (mesh->face_cell_a[f] + 1 > num_total_cells) num_total_cells = mesh->face_cell_a[f] + 1;
        if (mesh->face_cell_b[f] + 1 > num_total_cells) num_total_cells = mesh->face_cell_b[f] + 1;
    }

    // 1-2. Cell & face HTABs packed into CSR, and the strictly-lower CSR.
    const std::shared_ptr<const HostStatics> statics = host_statics(*mesh, pooled);
    if (!statics) return FU_GPU_AGMG_ERR_INVALID_ARG;
    const PackedCellHtab& packed_cell = statics->cell;
    const PackedFaceHtab& packed_face = statics->face;
    const std::vector<int32_t>& l_row_ptr = statics->l_row_ptr;
    const std::vector<int32_t>& l_col_idx = statics->l_col_idx;
    const std::vector<int32_t>& l_val_slot = statics->l_val_slot;
    const int32_t l_nnz = l_row_ptr[static_cast<size_t>(n)];
    const int32_t reduce_blocks = (n + 255) / 256;
    const int32_t face_blocks = (nf + 255) / 256;

    // 3. Pre-allocation MemoryBudget VRAM accounting (DW engine + embedded AGMG estimate).
    uint64_t dw_bytes = 0;
    dw_bytes += static_cast<uint64_t>(n) * (4 + 4 + 1 + 8 * 10); // cell geom + hints + state/work vectors
    dw_bytes += (static_cast<uint64_t>(n) + 1) * (4 + 4 + 4);   // upper/lower/cell_face row_ptr
    dw_bytes += static_cast<uint64_t>(u_nnz) * (4 + 8);         // upper col_idx + values
    dw_bytes += static_cast<uint64_t>(l_nnz) * (4 + 4);         // lower col_idx + val_slot
    dw_bytes += static_cast<uint64_t>(cf_nnz) * 4;              // cell_face_entries
    dw_bytes += static_cast<uint64_t>(nf) * (4 + 4 + 4 + 4 + 8 + 4 + 1 + 1 + 1 + 1 + 1 + 8 * 13); // face geom + work
    dw_bytes += (static_cast<uint64_t>(nf) + 1) * 4 + static_cast<uint64_t>(grad_nnz) * (4 + 8);
    dw_bytes += static_cast<uint64_t>(packed_cell.offsets.size()) * 4 +
                static_cast<uint64_t>(packed_cell.elev.size()) * 4 * 2;
    dw_bytes += static_cast<uint64_t>(packed_face.offsets.size()) * 4 +
                static_cast<uint64_t>(packed_face.elev.size()) * 4 * 4;
    if (mesh->cn_retention) dw_bytes += static_cast<uint64_t>(n) * 8 * 11; // CN params + state + rates
    dw_bytes += static_cast<uint64_t>(reduce_blocks + 1) * sizeof(DwReduceSummary);
    dw_bytes += static_cast<uint64_t>(face_blocks + 1) * sizeof(DwReportSummary);
    dw_bytes += static_cast<uint64_t>(num_total_cells) + static_cast<uint64_t>(n) * 4 +
                static_cast<uint64_t>(reduce_blocks) * 8 + 8;

    uint64_t agmg_est = fu_agmg_internal::estimate_vram_bytes(n, u_nnz);
    uint64_t total_est = dw_bytes + agmg_est;
    // Devices whose cap the session exceeds are out; the widest cap tells when none is left.
    uint64_t widest_cap = 0;
    std::vector<int> devices;
    for (const SessionDevice& c : candidates) {
        widest_cap = std::max(widest_cap, c.max_vram_bytes);
        if (c.max_vram_bytes == 0 || total_est <= c.max_vram_bytes) devices.push_back(c.id);
    }
    if (devices.empty()) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "VRAM memory budget exceeded for DW engine: estimated %.1f MiB "
                      "(DW %.1f + AGMG %.1f) > configured cap %.1f MiB",
                      static_cast<double>(total_est) / (1024.0 * 1024.0),
                      static_cast<double>(dw_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(agmg_est) / (1024.0 * 1024.0),
                      static_cast<double>(widest_cap) / (1024.0 * 1024.0));
        set_dw_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }
    // What a device has free, and what the session adds to it: static arrays a live session there
    // already holds are shared.
    cudaError_t probe_error = cudaSuccess;
    const auto probe = [&](int device, fu_sched::Offer& offer) {
        size_t free_vram = 0, total_vram = 0;
        std::lock_guard<std::mutex> vram(fu_agmg_internal::vram_mutex(device));
        const DeviceScope selected_device(device);
        cudaError_t e = selected_device.status();
        if (e == cudaSuccess) e = cudaMemGetInfo(&free_vram, &total_vram);
        if (e != cudaSuccess) {
            probe_error = e;
            return false;
        }
        const uint64_t resident = fu_agmg_internal::shared_resident_bytes(device, statics->digests);
        offer.free_bytes = free_vram;
        offer.need_bytes = total_est - std::min(resident, total_est);
        return true;
    };
    fu_sched::Placement place;
    if (scheduled) {
        place = g_sessions.place(devices, agmg_est, probe);
    } else if (probe(devices[0], place.offer)) {
        place.device = devices[0];
        place.fits = place.offer.need_bytes <= place.offer.free_bytes;
    }
    if (place.device < 0) {
        return dw_cuda_fail(nullptr, probe_error, "cudaMemGetInfo", __LINE__);
    }
    if (!place.fits) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "insufficient free VRAM for DW engine: estimated %.1f MiB > free %.1f MiB",
                      static_cast<double>(place.offer.need_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(place.offer.free_bytes) / (1024.0 * 1024.0));
        set_dw_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }

    // 4. Create handle and embedded AGMG handle sharing the exact same CUDA stream. From here the
    // handle owns the booking: deleting it gives the place back.
    FuGpuDwHandle* h = new FuGpuDwHandle();
    h->cfg = *cfg;
    h->cfg.agmg.device_id = place.device;
    for (const SessionDevice& c : candidates) {
        if (c.id == place.device) h->cfg.agmg.max_vram_bytes = c.max_vram_bytes;
    }
    if (scheduled) {
        h->booking = FuGpuDwHandle::Booking::Creating;
        h->admit_reserved = agmg_est;
    }
    const DeviceScope selected_device(place.device);
    if (const cudaError_t e = selected_device.status(); e != cudaSuccess) {
        delete h;
        return dw_cuda_fail(nullptr, e, "cudaSetDevice", __LINE__);
    }
    if (!std::isfinite(h->cfg.manning_scale) || h->cfg.manning_scale <= 0.0) {
        h->cfg.manning_scale = DEFAULT_MANNING_ENGLISH_SCALE;
    }
    if (!std::isfinite(h->cfg.gradient_root_floor) || h->cfg.gradient_root_floor <= 0.0) {
        h->cfg.gradient_root_floor = DEFAULT_GRADIENT_ROOT_FLOOR;
    }
    if (!std::isfinite(h->cfg.min_face_radius_ft) || h->cfg.min_face_radius_ft <= 0.0) {
        h->cfg.min_face_radius_ft = DEFAULT_MIN_FACE_RADIUS_FT;
    }
    if (!std::isfinite(h->cfg.residual_area_fraction) || h->cfg.residual_area_fraction <= 0.0) {
        h->cfg.residual_area_fraction = DEFAULT_RESIDUAL_AREA_FRACTION;
    }
    h->num_cells = n;
    h->num_total_cells = num_total_cells;
    h->num_faces = nf;
    h->upper_nnz = u_nnz;
    h->num_reduce_blocks = reduce_blocks;
    h->num_face_blocks = face_blocks;
    h->dw_vram_bytes = dw_bytes;
    bool capture_graph = h->cfg.agmg.use_cuda_graph != 0;
    {
        std::string invalid;
        if (!read_env_settings(h, capture_graph, invalid)) {
            set_dw_error(nullptr, invalid);
            delete h;
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }

    FuGpuAgmgConfig agmg_cfg = h->cfg.agmg;
    if (!capture_graph) agmg_cfg.use_cuda_graph = 0;
    if (agmg_cfg.max_vram_bytes > dw_bytes) {
        agmg_cfg.max_vram_bytes -= dw_bytes;
    }
    int32_t rc = fu_gpu_agmg_create(&agmg_cfg, &h->agmg);
    if (rc != FU_GPU_AGMG_OK) {
        set_dw_error(nullptr, fu_gpu_agmg_last_error(nullptr));
        delete h;
        return rc;
    }
    fu_agmg_internal::set_vram_active(h->agmg, h->vram_active);
    fu_agmg_internal::set_selective_refresh(h->agmg, h->selective);
    rc = fu_gpu_agmg_analyze(h->agmg, n, mesh->upper_row_ptr, mesh->upper_col_idx);
    if (rc != FU_GPU_AGMG_OK) {
        set_dw_error(nullptr, fu_gpu_agmg_last_error(h->agmg));
        delete h;
        return rc;
    }

    // A static array, through the shared-buffer pool.
    auto alloc_upload = [&](const auto** d_ptr, const auto* src, size_t count_elems) -> int32_t {
        const size_t elem_size = sizeof(**d_ptr);
        static const unsigned char kEmpty[16] = {0};
        const bool have = count_elems > 0 && src != nullptr;
        void* raw = nullptr;
        const size_t bytes = have ? count_elems * elem_size : elem_size;
        const auto found = statics->digest_index.find(src);
        const auto* digest = found == statics->digest_index.end() ? nullptr :
                             &statics->digests[found->second];
        DW_CUDA_TRY(&h->last_error, fu_agmg_internal::shared_upload(
            &raw, have ? static_cast<const void*>(src) : kEmpty, bytes, digest ? statics : nullptr,
            digest && digest->bytes == bytes ? digest : nullptr));
        *d_ptr = static_cast<std::remove_pointer_t<decltype(d_ptr)>>(raw);
        return FU_GPU_AGMG_OK;
    };
    // Session state seeded from host values.
    auto alloc_state = [&](auto** d_ptr, const auto* src, size_t count_elems) -> int32_t {
        size_t elem_size = sizeof(**d_ptr);
        size_t alloc_n = std::max<size_t>(count_elems, 1);
        DW_CUDA_TRY(&h->last_error, cudaMalloc(d_ptr, alloc_n * elem_size));
        if (count_elems > 0 && src != nullptr) {
            DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(*d_ptr, src, count_elems * elem_size, cudaMemcpyHostToDevice, h->stream));
        } else {
            DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(*d_ptr, 0, alloc_n * elem_size, h->stream));
        }
        return FU_GPU_AGMG_OK;
    };
    auto alloc_zero = [&](auto** d_ptr, size_t count_elems) -> int32_t {
        size_t elem_size = sizeof(**d_ptr);
        size_t alloc_n = std::max<size_t>(count_elems, 1);
        DW_CUDA_TRY(&h->last_error, cudaMalloc(d_ptr, alloc_n * elem_size));
        DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(*d_ptr, 0, alloc_n * elem_size, h->stream));
        return FU_GPU_AGMG_OK;
    };

    auto fail_cleanup = [&](int32_t code) -> int32_t {
        set_dw_error(nullptr, h->last_error);
        delete h;
        return code;
    };

    if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaStreamCreate", __LINE__));
    }
    fu_agmg_internal::bind_external_stream(h->agmg, h->stream);

    if (cudaEventCreate(&h->ev_forcing_start) != cudaSuccess ||
        cudaEventCreate(&h->ev_assemble_start) != cudaSuccess ||
        cudaEventCreate(&h->ev_assemble_end) != cudaSuccess ||
        cudaEventCreate(&h->ev_rows_start) != cudaSuccess ||
        cudaEventCreate(&h->ev_rows_end) != cudaSuccess ||
        cudaEventCreate(&h->ev_finish_start) != cudaSuccess ||
        cudaEventCreate(&h->ev_finish_end) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaEventCreate", __LINE__));
    }

    // Hierarchy rebuilds on this device wait until the session holds its buffers.
    std::unique_lock<std::mutex> admit(fu_agmg_internal::vram_mutex(place.device), std::defer_lock);
    if (pooled) admit.lock();
    // Upload static mesh, CSRs, gradients, CSR HTABs, and initial stage ONCE.
    if ((rc = alloc_upload(&h->d_cell_min_elev, mesh->cell_min_elev, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (mesh->cell_own_bed &&
         (rc = alloc_upload(&h->d_cell_own_bed, mesh->cell_own_bed, static_cast<size_t>(n))) != FU_GPU_AGMG_OK) ||
        (rc = alloc_upload(&h->d_cell_surface_area, mesh->cell_surface_area, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_state(&h->d_stage, mesh->initial_stage, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_upper_row_ptr, mesh->upper_row_ptr, static_cast<size_t>(n) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_upper_col_idx, mesh->upper_col_idx, static_cast<size_t>(u_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_lower_row_ptr, l_row_ptr.data(), static_cast<size_t>(n) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_lower_col_idx, l_col_idx.data(), static_cast<size_t>(l_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_lower_val_slot, l_val_slot.data(), static_cast<size_t>(l_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_cell_a, mesh->face_cell_a, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_cell_b, mesh->face_cell_b, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_length, mesh->face_length, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_min_elev, mesh->face_min_elev, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_inv_dist, mesh->face_inv_dist, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_output_inv_dist, mesh->face_output_inv_dist, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_upper_slot, mesh->face_upper_slot, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_is_boundary, mesh->face_is_boundary, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_boundary_sign, mesh->face_boundary_sign, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_cell_face_offsets, mesh->cell_face_offsets, static_cast<size_t>(n) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_cell_face_entries, mesh->cell_face_entries, static_cast<size_t>(cf_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_row_ptr, mesh->grad_row_ptr, static_cast<size_t>(nf) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_nbr_face, mesh->grad_nbr_face, static_cast<size_t>(grad_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_weight, mesh->grad_weight, static_cast<size_t>(grad_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_offsets, packed_cell.offsets.data(), packed_cell.offsets.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_z, packed_cell.elev.data(), packed_cell.elev.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_v, packed_cell.vol.data(), packed_cell.vol.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_cell_seg_hints, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_offsets, packed_face.offsets.data(), packed_face.offsets.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_z, packed_face.elev.data(), packed_face.elev.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_a, packed_face.area.data(), packed_face.area.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_p, packed_face.perim.data(), packed_face.perim.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_n, packed_face.manning_n.data(), packed_face.manning_n.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_seg_hints, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_outer_stage, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_discharge, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_state(&h->d_prev_stage, mesh->initial_stage, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_prev_discharge, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_upper_values, static_cast<size_t>(u_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_rhs, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_conductance_sum, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_target, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_stage_pdiag_iter1, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_stage_pdiag_outer, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_stage_tgt_iter1, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_stage_tgt_outer, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_normal_grad, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_conveyance, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_corr_conv, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_conductance, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_weight, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_outer_stage_weight, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_bc_val, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_override_k, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_type_step, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_flow_area, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_pressure_factor, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_is_nd, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_block_reduce, static_cast<size_t>(reduce_blocks))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_final_reduce, 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_block_report, static_cast<size_t>(face_blocks))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_final_report, 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_pg_levels, static_cast<size_t>(num_total_cells))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_pg_pos, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_pg_block_counts, static_cast<size_t>(reduce_blocks))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_pg_block_offsets, static_cast<size_t>(reduce_blocks))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_pg_counts, 2)) != FU_GPU_AGMG_OK) {
        return fail_cleanup(rc);
    }
    if (h->vram_active) {
        if ((rc = alloc_zero(&h->d_tile_active, static_cast<size_t>((n + 31) / 32))) != FU_GPU_AGMG_OK) {
            return fail_cleanup(rc);
        }
        h->dw_vram_bytes += static_cast<uint64_t>((n + 31) / 32) * sizeof(uint32_t);
    }
    if (h->cert_tol > 0.0) {
        if ((rc = alloc_zero(&h->d_cert_inv_area, static_cast<size_t>(n))) != FU_GPU_AGMG_OK) {
            return fail_cleanup(rc);
        }
        h->dw_vram_bytes += static_cast<uint64_t>(n) * sizeof(double);
        rc = fu_agmg_internal::set_certified_stop(h->agmg, h->d_cert_inv_area, h->cert_tol);
        if (rc != FU_GPU_AGMG_OK) {
            h->last_error = fu_gpu_agmg_last_error(h->agmg);
            return fail_cleanup(rc);
        }
        h->cert_tol_active = h->cert_tol;
        if (h->cert_mode == FU_GPU_DW_CERT_SCHUR_COLLATZ) {
            if ((rc = alloc_zero(&h->d_cert_cand, static_cast<size_t>(n))) != FU_GPU_AGMG_OK) {
                return fail_cleanup(rc);
            }
            // Candidate flags plus the solver's sliver mask of the same length.
            h->dw_vram_bytes += static_cast<uint64_t>(n) * 2ULL;
        }
        rc = fu_agmg_internal::set_certified_stop_mode(
            h->agmg, h->cert_enclosure ? FU_GPU_DW_CERT_ENCLOSURE : h->cert_mode, h->d_cert_cand, n);
        if (rc != FU_GPU_AGMG_OK) {
            h->last_error = fu_gpu_agmg_last_error(h->agmg);
            return fail_cleanup(rc);
        }
    }

    if (mesh->cn_retention) {
        if ((rc = alloc_upload(&h->d_cn_retention, mesh->cn_retention, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_upload(&h->d_cn_abstraction, mesh->cn_abstraction, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_upload(&h->d_cn_minimum_rate, mesh->cn_minimum_rate, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_upload(&h->d_cn_pervious, mesh->cn_pervious, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_rainfall, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_infiltrated, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_excess, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_dry_seconds, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_excess_total, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_rate, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
            (rc = alloc_zero(&h->d_cn_excess_rate, static_cast<size_t>(n))) != FU_GPU_AGMG_OK) {
            return fail_cleanup(rc);
        }
        h->has_cn = 1;
        h->cn_reset_seconds = mesh->cn_reset_seconds;
        h->cn_native_rounding = mesh->cn_native_rounding;
    }

    if (cudaMallocHost(&h->h_report_pinned, sizeof(DwReportSummary)) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost(report)", __LINE__));
    }
    if (cudaMallocHost(&h->h_summary_pinned, sizeof(DwReduceSummary)) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost(summary)", __LINE__));
    }
    if (cudaMallocHost(&h->h_pg_counts_pinned, 2 * sizeof(int32_t)) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost(pg_counts)", __LINE__));
    }

    if (const auto err = cudaStreamSynchronize(h->stream); err != cudaSuccess)
        return fail_cleanup(dw_cuda_fail(&h->last_error, err, "initial state upload", __LINE__));
    if (admit.owns_lock()) admit.unlock();
    if (scheduled) {
        h->booking = FuGpuDwHandle::Booking::Live;
        g_sessions.created(place.device);
    }
    *out = h;
    return FU_GPU_AGMG_OK;
}

// Ask the host for the structure flows (`phase`, `iteration`: see FuGpuDwLinkFn) at the stages of
// the watched cells in `stage`, or at the last ones the host has seen when it is null, and take
// them to the device.
int32_t FuGpuDwHandle::link_call(int32_t phase, int32_t iteration, const double* stage) {
    const double* seen = nullptr;
    if (phase == FU_GPU_DW_LINK_START) {
        seen = h_watch_pinned;  // the stages the last step (or the registration) left
    } else if (stage) {
        const int blk = 256;
        dw_link_gather_kernel<<<(watch_cells + blk - 1) / blk, blk, 0, stream>>>(
            watch_cells, d_watch_cell_idx, stage, link.d_stage);
        DW_CUDA_TRY(&last_error, cudaGetLastError());
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(link.h_stage, link.d_stage,
                                                 static_cast<size_t>(watch_cells) * sizeof(double),
                                                 cudaMemcpyDeviceToHost, stream));
        DW_CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        seen = link.h_stage;
    }
    int32_t moving = 0;
    const int32_t count = link.host->evaluate(link.host->user, phase, iteration, seen,
                                              link.transfers.data(), &moving);
    link.moving = moving != 0;
    return link_take(count);
}

// Check the transfers the host wrote, index their faces and cells, and upload them.
int32_t FuGpuDwHandle::link_take(int32_t returned) {
    if (returned < 0 || returned > link.host->capacity) {
        set_dw_error(&last_error, "fu_gpu_dw_step_linked: the host gave no structure flows");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    link.count = returned;
    if (returned == 0) return FU_GPU_AGMG_OK;
    const size_t count = static_cast<size_t>(returned);
    std::map<int32_t, int32_t> last_on_face;
    std::map<int32_t, std::vector<int32_t>> touching;
    std::vector<int32_t> next(count, -1);
    for (int32_t i = 0; i < returned; ++i) {
        FuGpuDwTransfer& t = link.transfers[static_cast<size_t>(i)];
        const bool cells_ok = t.cell_a >= 0 && t.cell_a < num_cells && t.cell_b >= 0 &&
                              t.cell_b < num_cells && t.cell_a != t.cell_b;
        const bool values_ok = std::isfinite(t.flow) && std::isfinite(t.slope_a) &&
                               std::isfinite(t.slope_b) && std::isfinite(t.entry_a) &&
                               std::isfinite(t.entry_b);
        if (!cells_ok || !values_ok || t.face >= num_faces) {
            set_dw_error(&last_error, "fu_gpu_dw_step_linked: invalid structure flow");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
        t._pad = 0;
        if (t.face >= 0) {
            auto at = last_on_face.find(t.face);
            if (at == last_on_face.end()) {
                t._pad = 1;
                last_on_face.emplace(t.face, i);
            } else {
                next[static_cast<size_t>(at->second)] = i;
                at->second = i;
            }
        }
        touching[t.cell_a].push_back(2 * i);
        touching[t.cell_b].push_back(2 * i + 1);
    }
    std::vector<int32_t> cell, offsets{0}, entries;
    for (const auto& entry : touching) {
        cell.push_back(entry.first);
        entries.insert(entries.end(), entry.second.begin(), entry.second.end());
        offsets.push_back(static_cast<int32_t>(entries.size()));
    }
    const size_t volume_bytes = static_cast<size_t>(num_cells) * sizeof(double);
    if (!link.d_volume) {
        DW_CUDA_TRY(&last_error, cudaMalloc(&link.d_volume, volume_bytes));
        dw_vram_bytes += volume_bytes;
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(link.d_volume, 0, volume_bytes, stream));
    } else if (cell != link.cell) {
        // A cell that carries no transfer any more keeps no volume.
        DW_CUDA_TRY(&last_error, cudaMemsetAsync(link.d_volume, 0, volume_bytes, stream));
    }
    if (returned > link.cap) {
        link.cap = 0;
        for (double** p : {&link.d_added, &link.d_held, &link.d_delta}) {
            if (*p) DW_CUDA_TRY(&last_error, cudaFree(*p));
            *p = nullptr;
            DW_CUDA_TRY(&last_error, cudaMalloc(p, count * sizeof(double)));
            dw_vram_bytes += count * sizeof(double);
        }
        link.cap = returned;
    }
    // The lists change only when an opening starts or stops, so most calls upload the flows alone.
    auto refresh = [&](std::vector<int32_t>& kept, std::vector<int32_t>& now,
                       DwUpload<int32_t>& device) -> cudaError_t {
        if (kept == now && device.data) return cudaSuccess;
        kept = std::move(now);
        return device.set(kept.data(), kept.size(), dw_vram_bytes, stream);
    };
    DW_CUDA_TRY(&last_error, refresh(link.next, next, link.d_next));
    DW_CUDA_TRY(&last_error, refresh(link.cell, cell, link.d_cell));
    DW_CUDA_TRY(&last_error, refresh(link.offsets, offsets, link.d_offsets));
    DW_CUDA_TRY(&last_error, refresh(link.entries, entries, link.d_entries));
    DW_CUDA_TRY(&last_error, link.d_xfer.set(link.transfers.data(), count, dw_vram_bytes, stream));
    return FU_GPU_AGMG_OK;
}

// Take the held flows to `stage` in the full-mesh target.
int32_t FuGpuDwHandle::link_apply(double dt, const double* stage) {
    const int blk = 256;
    const DwLinkView v = link.view();
    dw_link_flow_kernel<<<(v.count + blk - 1) / blk, blk, 0, stream>>>(v, dt, stage, d_face_bc_val);
    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
    dw_link_target_kernel<<<(v.cells + blk - 1) / blk, blk, 0, stream>>>(v, d_target);
    DW_CUDA_TRY(&last_error, cudaGetLastError());
    return FU_GPU_AGMG_OK;
}

// Hand the held flows to the local grid.
int32_t FuGpuDwHandle::link_hold(double dt) {
    const int blk = 256;
    const DwLinkView v = link.view();
    dw_link_hold_kernel<<<(v.count + blk - 1) / blk, blk, 0, stream>>>(v, dt, d_face_bc_val);
    DW_CUDA_TRY(&last_error, cudaPeekAtLastError());
    dw_link_volume_kernel<<<(v.cells + blk - 1) / blk, blk, 0, stream>>>(v, dt, link.d_volume);
    DW_CUDA_TRY(&last_error, cudaGetLastError());
    return FU_GPU_AGMG_OK;
}

namespace {
// The storage and the boundary terms of one step, for the all-cell balance (step_audit.cuh).
struct DwBalance {
    int count, n, stages, fluxes;
    double dt;
    const FuGpuDwStageBc* stage;
    const FuGpuDwFluxBc* flux;
    const FuGpuDwNormalDepthBc* normal;
    const int* a;
    const int* b;
    const int8_t* sign;
    const double* q;
    const double* rates;
    const float* area;
    const double* drop;
    const uint32_t* offsets;
    const float* z;
    const float* v;
    const uint8_t* hints;
    __device__ double volume(int i, double elevation) const {
        double vol, slope;
        uint8_t hint = hints[i];
        eval_cell_storage_csr_hint(i, area[i], dw_table_stage(drop, i, elevation), offsets, z, v,
                                   &hint, vol, slope);
        return vol;
    }
    __device__ double source(int i) const { return rates ? dt * rates[i] : 0.0; }
    __device__ double outflow(int j) const {
        const int f = j < stages ? stage[j].face : j < stages + fluxes ?
            flux[j - stages].face : normal[j - stages - fluxes].face;
        // Internal transfers cancel in the global balance. Stage discharges
        // already include theta and use the solve's projected distance.
        return a[f] < n && b[f] < n ? 0.0 : dt * sign[f] * q[f];
    }
};

int32_t audit_dw(FuGpuDwHandle* h, const FuGpuDwStepInput* in, const double* rates) {
    if (!h->volume_audit) return FU_GPU_AGMG_OK;
    const int n = h->num_cells;
    DwBalance model{in->num_stage_faces + in->num_flux_faces + in->num_normal_depth_faces,
        n, in->num_stage_faces, in->num_flux_faces, in->dt, h->d_stage_bc, h->d_flux_bc,
        h->d_nd_bc, h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
        h->d_discharge, rates, h->d_cell_surface_area, h->d_cell_drop, h->d_chtab_offsets, h->d_chtab_z,
        h->d_chtab_v, h->d_cell_seg_hints};
    fu_step::audit<<<fu_step::blocks(n), 256, 0, h->stream>>>(
        model, n, h->d_prev_stage, h->d_stage, h->d_audit_terms, h->d_audit);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    return FU_GPU_AGMG_OK;
}
} // namespace

// Finish a step the dry-step rule leaves unsolved: the stages stay, only the prescribed flows
// carry a discharge, and the per-step report (Courant number, boundary volumes, region flows)
// is formed as for a solved step. Records no iteration and no residual or correction cell.
static int32_t dw_finish_dry_step(FuGpuDwHandle* h,
                                  const FuGpuDwStepInput* in,
                                  FuGpuDwStepOutput* out,
                                  bool device_rain) {
    const int32_t n = h->num_cells;
    const int32_t nf = h->num_faces;
    const int blk = 256;
    const int grd_faces = (nf + blk - 1) / blk;
    const double dt = in->dt;
    dw_dry_discharge_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, h->d_face_type_step, h->d_face_bc_val, h->d_discharge);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    if (const int32_t audit = audit_dw(h, in, nullptr); audit != FU_GPU_AGMG_OK) return audit; // dry check proved every source is zero
    dw_report_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, n, dt, in->theta,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
        h->d_face_inv_dist, h->d_face_output_inv_dist,
        h->d_face_type_step, h->d_face_is_nd,
        h->d_face_flow_area, h->d_face_pressure_factor, h->d_face_bc_val,
        h->d_stage, h->d_discharge, h->d_prev_discharge, h->d_prev_stage, h->d_block_report);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    dw_report_finalize_kernel<<<1, blk, 0, h->stream>>>(
        h->num_face_blocks, h->d_block_report, h->d_final_report);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    if (h->region_count > 0) {
        dw_region_flow_kernel<<<(h->region_count + blk - 1) / blk, blk, 0, h->stream>>>(
            h->region_count, h->d_region_faces, h->d_face_cell_a, h->d_face_cell_b,
            h->d_face_type_step, h->d_face_pressure_factor, h->d_face_inv_dist,
            h->d_stage, h->d_discharge, h->d_region_flow);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(
                        h->h_region_flow_pinned, h->d_region_flow,
                        static_cast<size_t>(h->region_count) * sizeof(double),
                        cudaMemcpyDeviceToHost, h->stream));
    }
    // The watched connection entries of the unsolved step, as a solved step gathers them (the
    // step-start stage was copied before the dry check, so it equals the kept stage).
    if (h->watch_cells > 0 || h->watch_faces > 0) {
        const int32_t count = std::max(h->watch_cells, h->watch_faces);
        dw_watch_gather_kernel<<<(count + blk - 1) / blk, blk, 0, h->stream>>>(
            h->watch_cells, h->watch_faces, h->d_watch_cell_idx, h->d_watch_face_idx,
            h->d_stage, h->d_prev_stage, h->d_discharge, h->d_watch_values);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(
                        h->h_watch_pinned, h->d_watch_values,
                        static_cast<size_t>(2 * h->watch_cells + h->watch_faces) * sizeof(double),
                        cudaMemcpyDeviceToHost, h->stream));
    }
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_report_pinned, h->d_final_report,
                                                sizeof(DwReportSummary),
                                                cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    const DwReportSummary report = *h->h_report_pinned;
    if (out) {
        std::memset(out, 0, sizeof(*out));
        out->converged = 1;
        out->iterations = 0;
        out->outer_iterations = 1;
        out->inner_iterations = 0;
        out->max_res_cell = -1;
        out->max_corr_cell = -1;
        out->total_krylov_iters = 0;
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_outer_stage, h->d_stage,
                                                    static_cast<size_t>(n) * sizeof(double),
                                                    cudaMemcpyDeviceToDevice, h->stream));
        out->refresh_kind = -1;  // a dry step, not solved
        out->vram_used_bytes = h->dw_vram_bytes + fu_agmg_internal::vram_used_bytes(h->agmg);
        out->max_courant = report.max_courant;
        out->max_courant_face = report.max_courant_face;
        out->boundary_vol_in = report.vol_in;
        out->boundary_vol_out = report.vol_out;
        out->source_vol = device_rain ? (*h->h_rain_sum_pinned * dt) : 0.0;
    }
    return FU_GPU_AGMG_OK;
}

// Keep what the next step changes besides the stages and discharges, or put it back.
int32_t FuGpuDwHandle::copy_start(bool undo) {
    const size_t bytes = static_cast<size_t>(num_cells) * sizeof(double);
    auto copy = [&](double* live, double* kept) {
        return cudaMemcpyAsync(undo ? live : kept, undo ? kept : live, bytes,
                               cudaMemcpyDeviceToDevice, stream);
    };
    if (has_cn) {
        double* const live[] = {d_cn_rainfall,     d_cn_infiltrated, d_cn_excess,     d_cn_dry_seconds,
                                d_cn_excess_total, d_cn_rate,        d_cn_excess_rate};
        const size_t arrays = sizeof(live) / sizeof(live[0]);
        if (!d_cn_start) {
            DW_CUDA_TRY(&last_error, cudaMalloc(&d_cn_start, arrays * bytes));
            dw_vram_bytes += arrays * bytes;
        }
        for (size_t k = 0; k < arrays; ++k) {
            DW_CUDA_TRY(&last_error, copy(live[k], d_cn_start + k * num_cells));
        }
    }
    if (d_volume_stage) {
        if (!d_volume_start) {
            DW_CUDA_TRY(&last_error, cudaMalloc(&d_volume_start, bytes));
            dw_vram_bytes += bytes;
        }
        DW_CUDA_TRY(&last_error, copy(d_volume_stage, d_volume_start));
    }
    if (volume_audit) {
        if (!d_audit_start) DW_CUDA_TRY(&last_error, cudaMalloc(&d_audit_start, sizeof(fu_step::Balance)));
        DW_CUDA_TRY(&last_error, cudaMemcpyAsync(undo ? d_audit : d_audit_start, undo ? d_audit_start : d_audit,
                                                 sizeof(fu_step::Balance), cudaMemcpyDeviceToDevice, stream));
    }
    return FU_GPU_AGMG_OK;
}

static int32_t step_impl(FuGpuDwHandle* h, const FuGpuDwStepInput* in,
                         FuGpuDwStepOutput* out, bool gridded,
                         const FuGpuDwLinks* links = nullptr) {
    if (!h || !in) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_step: null handle or input");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!std::isfinite(in->dt) || in->dt <= 0.0 ||
        !std::isfinite(in->theta) || in->theta < 0.5 || in->theta > 1.0 ||
        !std::isfinite(in->stage_tolerance) || in->stage_tolerance <= 0.0 ||
        !std::isfinite(in->volume_tolerance) || in->volume_tolerance <= 0.0 ||
        in->max_iterations <= 0) {
        set_dw_error(&h->last_error, "fu_gpu_dw_step: invalid time-step or tolerance controls");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (in->num_stage_faces < 0 || in->num_flux_faces < 0 || in->num_normal_depth_faces < 0 ||
        (in->num_stage_faces > 0 && !in->stage_faces) ||
        (in->num_flux_faces > 0 && !in->flux_faces) ||
        (in->num_normal_depth_faces > 0 && !in->normal_depth_faces)) {
        set_dw_error(&h->last_error, "fu_gpu_dw_step: invalid boundary face count or null pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }

    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const auto step_t0 = std::chrono::steady_clock::now();
    // Time-step drift guard of the embedded hierarchy (REBUILD_DT_RATIO).
    fu_agmg_internal::note_step_dt(h->agmg, in->dt);
    if (h->cert_tol > 0.0 && h->d_cert_inv_area) {
        // Keep the certified stop well inside this step's volume test, so a tight volume
        // tolerance is never held up by the linear stop.
        const double eff = std::min(h->cert_tol, 1e-3 * in->volume_tolerance);
        if (eff != h->cert_tol_active) {
            int32_t rc = fu_agmg_internal::set_certified_stop(h->agmg, h->d_cert_inv_area, eff);
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            h->cert_tol_active = eff;
        }
    }

    const int32_t n = h->num_cells;
    const int32_t nf = h->num_faces;
    const int blk = 256;
    const int grd_cells = (n + blk - 1) / blk;
    const int grd_faces = (nf + blk - 1) / blk;
    if (gridded && (!in->source_rates || !(in->uniform_rain_rate < 0.0))) {
        set_dw_error(&h->last_error, "gridded rain requires gross rates only");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const bool device_rain = gridded || in->uniform_rain_rate >= 0.0;
    if (!gridded && device_rain && (!std::isfinite(in->uniform_rain_rate) || in->source_rates != nullptr)) {
        set_dw_error(&h->last_error, "fu_gpu_dw_step: uniform rain needs a finite rate and no source_rates");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (h->prev_dt > 0.0) {
        fu_agmg_internal::set_warm_scale(h->agmg, in->dt / h->prev_dt);
    }
    h->prev_dt = in->dt;
    h->step_theta = in->theta;
    const double dt = in->dt;
    const double implicit_dt = in->theta * dt;
    const double explicit_dt = (1.0 - in->theta) * dt;

    // Upload compact per-step BCs & optional source rates (tiny H2D, 0 bytes when absent).
    if (in->num_stage_faces > 0) {
        int32_t rc = h->ensure_stage_bc_cap(in->num_stage_faces);
        if (rc != FU_GPU_AGMG_OK) return rc;
        size_t bytes = static_cast<size_t>(in->num_stage_faces) * sizeof(FuGpuDwStageBc);
        std::memcpy(h->h_stage_bc_pinned, in->stage_faces, bytes);
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_stage_bc, h->h_stage_bc_pinned, bytes,
                                                    cudaMemcpyHostToDevice, h->stream));
    }
    if (in->num_flux_faces > 0) {
        int32_t rc = h->ensure_flux_bc_cap(in->num_flux_faces);
        if (rc != FU_GPU_AGMG_OK) return rc;
        size_t bytes = static_cast<size_t>(in->num_flux_faces) * sizeof(FuGpuDwFluxBc);
        std::memcpy(h->h_flux_bc_pinned, in->flux_faces, bytes);
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_flux_bc, h->h_flux_bc_pinned, bytes,
                                                    cudaMemcpyHostToDevice, h->stream));
    }
    if (in->num_normal_depth_faces > 0) {
        int32_t rc = h->ensure_nd_bc_cap(in->num_normal_depth_faces);
        if (rc != FU_GPU_AGMG_OK) return rc;
        size_t bytes = static_cast<size_t>(in->num_normal_depth_faces) * sizeof(FuGpuDwNormalDepthBc);
        std::memcpy(h->h_nd_bc_pinned, in->normal_depth_faces, bytes);
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_nd_bc, h->h_nd_bc_pinned, bytes,
                                                    cudaMemcpyHostToDevice, h->stream));
    }
    const double* d_src_ptr = nullptr;
    if (in->source_rates != nullptr) {
        int32_t rc = h->ensure_source_buf();
        if (rc != FU_GPU_AGMG_OK) return rc;
        size_t bytes = static_cast<size_t>(n) * sizeof(double);
        std::memcpy(h->h_source_rates_pinned, in->source_rates, bytes);
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_source_rates, h->h_source_rates_pinned, bytes,
                                                    cudaMemcpyHostToDevice, h->stream));
        d_src_ptr = h->d_source_rates;
    }

    if (h->keep_start) {
        const int32_t rc = h->copy_start(false);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    if (device_rain) {
        int32_t rc = h->ensure_rain_buf();
        if (rc != FU_GPU_AGMG_OK) return rc;
        dw_rain_cn_kernel<<<grd_cells, blk, 0, h->stream>>>(
            n, in->uniform_rain_rate, gridded, dt, h->has_cn, h->cn_reset_seconds,
            h->cn_native_rounding, h->d_cn_retention, h->d_cn_abstraction,
            h->d_cn_minimum_rate, h->d_cn_pervious, h->d_cell_surface_area,
            h->d_cn_rainfall, h->d_cn_infiltrated, h->d_cn_excess,
            h->d_cn_dry_seconds, h->d_cn_excess_total, h->d_cn_rate, h->d_cn_excess_rate,
            h->d_source_rates, h->d_rain_partials);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        if (gridded) {
            dw_ordered_sum<<<1, 256, 0, h->stream>>>(n, h->d_source_rates, h->d_rain_sum);
            DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        } else {
            dw_rain_sum_kernel<<<1, blk, 0, h->stream>>>(grd_cells, h->d_rain_partials, h->d_rain_sum);
            DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        }
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_rain_sum_pinned, h->d_rain_sum,
                                                    sizeof(double), cudaMemcpyDeviceToHost, h->stream));
        d_src_ptr = h->d_source_rates;
    }

    // Snapshot the step-start state for the theta-weighted boundary volumes and for
    // host output rows, which rebuild this step's forcing from these stages.
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_prev_stage, h->d_stage,
                                                static_cast<size_t>(n) * sizeof(double),
                                                cudaMemcpyDeviceToDevice, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_prev_discharge, h->d_discharge,
                                                static_cast<size_t>(nf) * sizeof(double),
                                                cudaMemcpyDeviceToDevice, h->stream));

    // ------------------------------------------------------------------------
    // Phase 1: Exact 7.0.2 Face Forcing in VRAM
    // ------------------------------------------------------------------------
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_forcing_start, h->stream));
    dw_forcing_stage1_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, h->cfg.manning_scale, h->cfg.min_face_radius_ft,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_length, h->d_face_min_elev,
        h->d_face_inv_dist, h->d_face_is_boundary, h->beds(),
        h->d_cell_own_bed ? h->d_cell_own_bed : h->beds(), h->d_stage,
        h->d_fhtab_offsets, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
        h->d_face_seg_hints, h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv,
        h->d_face_bc_val, h->d_face_override_k, h->d_face_type_step,
        h->d_face_flow_area, h->d_face_is_nd);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    if (h->section_faces > 0) {
        dw_section_faces_kernel<<<(h->section_faces + blk - 1) / blk, blk, 0, h->stream>>>(
            h->section_faces, h->section_face.data, h->section_kind.data, h->cut_offsets.data,
            h->cut_z.data, h->cut_a.data, h->cut_p.data, h->cut_n.data,
            h->cfg.manning_scale, h->cfg.min_face_radius_ft,
            h->d_face_cell_a, h->d_face_cell_b, h->d_face_length, h->d_face_min_elev,
            h->d_face_inv_dist, h->beds(), h->d_cell_drop, h->d_cell_min_elev, h->d_cell_own_bed,
            h->d_stage,
            h->d_fhtab_offsets, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
            h->d_face_normal_grad, h->d_face_conveyance, h->d_face_type_step, h->d_face_flow_area);
        DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    }
    // The structure flows at the stages the step starts from.
    h->link.host = links;
    h->link.count = 0;
    if (links) {
        int32_t rc = h->link_call(FU_GPU_DW_LINK_START, 0, nullptr);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (h->link.count > 0) {
            dw_link_start_kernel<<<(h->link.count + blk - 1) / blk, blk, 0, h->stream>>>(
                h->link.view(), h->d_face_type_step, h->d_face_bc_val);
            DW_CUDA_TRY(&h->last_error, cudaGetLastError());
        }
    }
    // No relaxation has tested the flows of this step yet.
    h->link.moving = false;
    const bool linked = h->link.count > 0;

    if (in->num_stage_faces > 0) {
        int g = (in->num_stage_faces + blk - 1) / blk;
        dw_apply_stage_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_stage_faces, n, h->cfg.manning_scale, h->cfg.min_face_radius_ft,
            h->d_stage_bc, h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
            h->d_face_length, h->d_face_inv_dist, h->d_stage,
            h->d_fhtab_offsets, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
            h->d_face_seg_hints, h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv,
            h->d_face_bc_val, h->d_face_override_k, h->d_face_type_step, h->d_face_flow_area);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    }
    if (in->num_flux_faces > 0) {
        int g = (in->num_flux_faces + blk - 1) / blk;
        dw_apply_flux_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_flux_faces, n, h->d_flux_bc,
            h->d_face_cell_a, h->d_face_cell_b, h->d_face_min_elev, h->d_face_inv_dist, h->d_stage,
            h->d_face_normal_grad, h->d_face_bc_val, h->d_face_type_step, h->d_face_flow_area);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    }
    if (in->num_normal_depth_faces > 0) {
        int g = (in->num_normal_depth_faces + blk - 1) / blk;
        dw_apply_nd_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_normal_depth_faces, n, h->cfg.manning_scale, h->d_nd_bc,
            h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign, h->d_face_length, h->d_stage,
            h->d_fhtab_offsets, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
            h->d_face_seg_hints, h->d_face_bc_val, h->d_face_type_step,
            h->d_face_flow_area, h->d_face_is_nd, h->cfg.min_face_radius_ft, h->d_face_nd_report);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    }

    if (h->bridge_count) {
        dw_bridge_drag<<<1 + (h->bridge_count - 1) / blk, blk, 0, h->stream>>>(
            h->bridge_count, h->d_bridges, h->d_face_type_step, h->d_face_conveyance);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    }
    dw_forcing_stage2_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, implicit_dt, h->cfg.gradient_root_floor,
        h->d_face_inv_dist, h->d_grad_row_ptr, h->d_grad_nbr_face, h->d_grad_weight,
        h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv, h->d_face_override_k,
        h->d_face_type_step, h->d_face_conductance, h->d_face_weight, h->d_face_outer_stage_weight,
        h->d_face_pressure_factor);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());

    // Dry-step rule: a dry, unfed step keeps its stages and is not solved. The 4-byte flag is
    // the only extra transfer, made only while the rule is on.
    if (h->dry_step_skip && h->d_dry_flag) {
        DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_dry_flag, 0, sizeof(int32_t), h->stream));
        const int span = std::max(n, nf);
        dw_dry_check_kernel<<<(span + blk - 1) / blk, blk, 0, h->stream>>>(
            n, nf, h->beds(), h->d_stage, d_src_ptr, h->d_face_cell_a, h->d_face_cell_b,
            h->d_face_boundary_sign, h->d_face_type_step, h->d_face_conductance, h->d_face_bc_val,
            h->d_dry_flag);
        DW_CUDA_TRY(&h->last_error, cudaGetLastError());
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_dry_flag_pinned, h->d_dry_flag,
                                                    sizeof(int32_t), cudaMemcpyDeviceToHost,
                                                    h->stream));
        DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        const bool structure_flows =
            linked && std::any_of(h->link.transfers.begin(),
                                  h->link.transfers.begin() + h->link.count,
                                  [](const FuGpuDwTransfer& t) { return t.flow != 0.0; });
        if (*h->h_dry_flag_pinned == 0 && !structure_flows) {
            return dw_finish_dry_step(h, in, out, device_rain);
        }
    }

    // ------------------------------------------------------------------------
    // Phase 2: Atomic-Free Cell-Row Matrix & Target Assembly in VRAM
    // ------------------------------------------------------------------------
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_assemble_start, h->stream));
    if (h->d_tile_active) {
        DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_tile_active, 0,
                                                    static_cast<size_t>((n + 31) / 32) * sizeof(uint32_t),
                                                    h->stream));
        dw_tile_mask_kernel<<<grd_cells, blk, 0, h->stream>>>(
            n, h->d_cell_face_offsets, h->d_cell_face_entries, h->d_face_type_step,
            h->d_face_weight, h->d_face_outer_stage_weight, h->d_face_conductance,
            h->d_face_bc_val, d_src_ptr, h->d_tile_active);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    }
    dw_assemble_kernel<<<grd_cells, blk, 0, h->stream>>>(
        n, dt, explicit_dt, h->d_cell_surface_area, h->d_upper_row_ptr,
        h->d_cell_face_offsets, h->d_cell_face_entries,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_upper_slot,
        h->d_face_type_step, h->d_face_weight, h->d_face_outer_stage_weight,
        h->d_face_conductance, h->d_face_bc_val, h->d_stage, d_src_ptr,
        h->d_cell_drop, h->d_chtab_offsets, h->d_chtab_z, h->d_chtab_v,
        h->d_cell_seg_hints,
        h->d_upper_values, h->d_conductance_sum, h->d_target,
        h->d_stage_pdiag_iter1, h->d_stage_pdiag_outer,
        h->d_stage_tgt_iter1, h->d_stage_tgt_outer, h->d_outer_stage, h->d_tile_active);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_assemble_end, h->stream));

    // ------------------------------------------------------------------------
    // Phase 3 & 4: Casulli Inner Volume-Balance Newton Loop (100% in VRAM)
    // ------------------------------------------------------------------------
    int32_t outer_iterations = 1;
    int32_t inner_iterations = 0;
    int32_t iterations = 0;
    const bool cap = h->iteration_cap;
    const int32_t solve_limit = in->max_iterations + 1;
    int32_t total_krylov_iters = 0;
    int32_t step_refresh_kind = 1;
    bool step_matrix_refreshed = false;

    bool has_accepted_before = false;
    double accepted_before_depth = 0.0;
    int32_t accepted_before_cell = -1;

    double forcing_ms = 0.0;
    double assemble_ms = 0.0;
    double refresh_ms = 0.0;
    double rows_spmv_ms = 0.0;
    double solve_ms = 0.0;
    double finish_ms = 0.0;
    bool measured_front = false;

    DwReduceSummary summary{};
    double reported_res_depth = 0.0;
    int32_t reported_res_cell = -1;
    bool step_converged = false;
    int32_t aspin_passes = 0;
    bool need_aspin_polish = false;
    if (const int32_t rc = h->select_active_grid(); rc != FU_GPU_AGMG_OK) return rc;
    int32_t solved_cells = h->active_cells;

    while (true) {
        // The host evaluates cell volumes with each residual, except the one repeated after an
        // accepted unconditional correction.
        if (h->d_volume_stage && !has_accepted_before) {
            DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_volume_stage, h->d_stage,
                                                        static_cast<size_t>(n) * sizeof(double),
                                                        cudaMemcpyDeviceToDevice, h->stream));
        }
        DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_rows_start, h->stream));
        if (linked) {
            int32_t rc = h->link_apply(dt, h->d_stage);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        dw_rows_spmv_reduce_kernel<<<grd_cells, blk, 0, h->stream>>>(
            n, (outer_iterations > 1) ? 1 : 0, h->cfg.residual_area_fraction,
            h->beds(), h->d_cell_surface_area,
            h->d_upper_row_ptr, h->d_upper_col_idx,
            h->d_lower_row_ptr, h->d_lower_col_idx, h->d_lower_val_slot,
            h->d_conductance_sum, h->d_target,
            h->d_stage_pdiag_iter1, h->d_stage_pdiag_outer,
            h->d_stage_tgt_iter1, h->d_stage_tgt_outer,
            h->d_stage, h->d_outer_stage,
            h->d_cell_drop, h->d_chtab_offsets, h->d_chtab_z, h->d_chtab_v,
            h->d_cell_seg_hints,
            h->d_upper_values, h->d_rhs, h->d_cert_inv_area, h->cert_mode, h->d_cert_cand,
            h->d_block_reduce);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        dw_reduce_finalize_kernel<<<1, blk, 0, h->stream>>>(
            h->num_reduce_blocks, h->d_block_reduce, h->d_final_reduce);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        if (linked) {
            const DwLinkView v = h->link.view();
            dw_link_diagonal_kernel<<<(v.cells + blk - 1) / blk, blk, 0, h->stream>>>(
                v, dt, h->d_upper_row_ptr, h->d_upper_values);
            DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        }
        DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_rows_end, h->stream));
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_summary_pinned, h->d_final_reduce,
                                                    sizeof(DwReduceSummary),
                                                    cudaMemcpyDeviceToHost, h->stream));
        DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        summary = *h->h_summary_pinned;

        float ms_tmp = 0.0f;
        if (!measured_front) {
            DW_CUDA_TRY(&h->last_error, cudaEventElapsedTime(&ms_tmp, h->ev_forcing_start, h->ev_assemble_start));
            forcing_ms = static_cast<double>(ms_tmp);
            DW_CUDA_TRY(&h->last_error, cudaEventElapsedTime(&ms_tmp, h->ev_assemble_start, h->ev_assemble_end));
            assemble_ms = static_cast<double>(ms_tmp);
            measured_front = true;
        }
        DW_CUDA_TRY(&h->last_error, cudaEventElapsedTime(&ms_tmp, h->ev_rows_start, h->ev_rows_end));
        rows_spmv_ms += static_cast<double>(ms_tmp);

        if (summary.nonfinite_flag != 0) {
            set_dw_error(&h->last_error, "fu_gpu_dw_step: non-finite stage or volume residual");
            return FU_GPU_AGMG_ERR_NOT_CONVERGED;
        }

        // Exact convergence test matching `dw.rs:837-931`.
        bool accepted_before = has_accepted_before;
        has_accepted_before = false;
        reported_res_depth = accepted_before ? accepted_before_depth : summary.max_res_depth;
        reported_res_cell = accepted_before ? accepted_before_cell : summary.max_res_cell;

        // Under the native iteration cap an outer iteration also ends when its own solve count
        // reaches the limit, and the step ends when all of its solves reach it. The total is
        // tested only here, at the end of an outer iteration (`dw.rs`, `native_iteration_cap`).
        const bool inner_at_limit = cap && inner_iterations >= solve_limit;
        const bool step_at_limit = cap && iterations >= solve_limit;
        const bool volume_ok =
            accepted_before || inner_at_limit ||
            ((inner_iterations > 0 || summary.max_vol_res == 0.0) &&
             summary.max_res_depth < in->volume_tolerance);
        // After a local collapse the outer iteration may end without another full solve only
        // when every cell, wet or dry, balances within `aspin_polish_tol` (0 = always polish).
        bool aspin_blocks_exit = false;
        if (need_aspin_polish) {
            need_aspin_polish = false;
            aspin_blocks_exit = !(h->aspin_polish_tol > 0.0 &&
                                  summary.max_res_depth_unmasked < h->aspin_polish_tol);
            if (volume_ok && !aspin_blocks_exit) {
                h->diag.aspin_exit += 1;
            } else {
                h->diag.aspin_polish += 1;
            }
        }
        if (volume_ok && !aspin_blocks_exit) {
            if (h->diag.enabled && outer_iterations == 1) {
                h->diag.o1_newton_hist[std::min(inner_iterations, 4)] += 1;
            }
            if ((summary.max_correction < in->stage_tolerance && !h->link.moving) || step_at_limit ||
                (!cap && outer_iterations == in->max_iterations)) {
                // A zero correction is reported first, then the limit, then a correction
                // within tolerance.
                step_converged = (summary.max_correction < in->stage_tolerance && !step_at_limit) ||
                                 summary.max_correction == 0.0;
                if (h->diag.enabled && outer_iterations == 1 && step_converged) {
                    h->diag.o1_stage_converged += 1;
                }
                break;
            }
            if (h->diag.enabled && outer_iterations == 1 && inner_iterations > 0) {
                const double unmasked = summary.max_res_depth_unmasked;
                h->diag.o1_accept += 1;
                if (unmasked < 1e-6) h->diag.o1_unmasked_lt_1e6 += 1;
                if (unmasked < 1e-5) h->diag.o1_unmasked_lt_1e5 += 1;
                if (unmasked < in->volume_tolerance) {
                    h->diag.o1_unmasked_lt_vol += 1;
                } else {
                    h->diag.o1_unmasked_ge_vol += 1;
                }
            }
            // The next outer iteration enters at this stage: the structure flows are evaluated
            // there and relaxed once, so the local grid below takes the new ones.
            if (linked) {
                int32_t rc = h->link_call(FU_GPU_DW_LINK_FULL, outer_iterations, h->d_stage);
                if (rc == FU_GPU_AGMG_OK) rc = h->link_apply(dt, h->d_stage);
                if (rc == FU_GPU_AGMG_OK) rc = h->link_hold(dt);
                if (rc != FU_GPU_AGMG_OK) return rc;
                h->link.relaxed_locally = false;
            }
            const bool links_moving = h->link.moving;
            if (h->enable_partial_grid && in->theta == 1.0) {
                bool pg_accepted = false;
                bool pg_capped = false;
                bool pg_empty = false;
                int32_t pg_solves = 0;
                // Local outer iterations: one per solve under the solve rule.
                int32_t pg_outers = 0;
                double pg_max_vol = summary.max_vol_res, pg_res_depth = 0.0, pg_max_corr = 0.0;
                int32_t pg_res_cell = -1, pg_corr_cell = -1;
                const auto pg_t0 = std::chrono::steady_clock::now();
                int32_t pg_rc = FU_GPU_AGMG_OK;
                // Only the outer rule carries structure flows.
                if (h->local_rule == 1 || linked) {
                    pg_rc = h->try_partial_correction_outer(
                        in, d_src_ptr, outer_iterations, iterations, pg_accepted, pg_capped,
                        pg_empty, pg_solves, pg_outers, pg_max_vol, pg_res_depth, pg_res_cell,
                        pg_max_corr, pg_corr_cell, total_krylov_iters, refresh_ms, solve_ms);
                } else {
                    pg_rc = h->try_partial_correction(
                        in, d_src_ptr, outer_iterations, iterations, pg_accepted, pg_capped,
                        pg_solves, pg_max_vol, pg_res_depth, pg_res_cell, pg_max_corr, pg_corr_cell,
                        total_krylov_iters, refresh_ms, solve_ms);
                    pg_outers = pg_solves;
                }
                if (pg_rc != FU_GPU_AGMG_OK) return pg_rc;
                if (h->diag.enabled) {
                    h->diag.pg_calls += 1;
                    h->diag.pg_ms += std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - pg_t0)
                                         .count();
                    if (pg_accepted) {
                        h->diag.pg_accepted += 1;
                        h->diag.pg_solves += static_cast<uint64_t>(pg_solves);
                    }
                }
                if (pg_accepted) {
                    iterations += pg_solves;
                    outer_iterations += pg_outers;
                    inner_iterations = pg_solves;
                    summary.max_vol_res = pg_max_vol;
                    reported_res_depth = pg_res_depth;
                    reported_res_cell = pg_res_cell;
                    summary.max_correction = pg_max_corr;
                    summary.max_corr_cell = pg_corr_cell;
                    step_converged = !pg_capped;
                    if (h->d_active_levels) solved_cells = h->pg_first_cells;
                    if (pg_empty) solved_cells = -1;
                    break;
                }
                // The full mesh goes on from this stage with the flows held here.
                if (linked && h->link.relaxed_locally) {
                    int32_t rc = h->link_call(FU_GPU_DW_LINK_RESUME, outer_iterations, nullptr);
                    if (rc == FU_GPU_AGMG_OK) rc = h->link_hold(dt);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    h->link.moving = links_moving;
                }
            }
            // Unmasked full-mesh outer-2 skip (after the local partial grid declined, which
            // leaves `d_stage` untouched): outer iteration 1 already balances every cell, wet or
            // dry, of the outer-2 system (which differs from outer 1 only in its stage-face
            // weights) within the threshold, so a full outer 2 would end after one unconditional
            // correction of that size. The step ends here instead.
            if (h->outer2_skip_mode != 0 && outer_iterations == 1 && inner_iterations > 0 &&
                !inner_at_limit) {
                double unmasked = summary.max_res_depth_unmasked;
                if (in->num_stage_faces > 0) {
                    // Re-evaluate the residual with the outer-2 stage weights at this stage.
                    dw_rows_spmv_reduce_kernel<<<grd_cells, blk, 0, h->stream>>>(
                        n, 1, h->cfg.residual_area_fraction,
                        h->beds(), h->d_cell_surface_area,
                        h->d_upper_row_ptr, h->d_upper_col_idx,
                        h->d_lower_row_ptr, h->d_lower_col_idx, h->d_lower_val_slot,
                        h->d_conductance_sum, h->d_target,
                        h->d_stage_pdiag_iter1, h->d_stage_pdiag_outer,
                        h->d_stage_tgt_iter1, h->d_stage_tgt_outer,
                        h->d_stage, h->d_outer_stage,
                        h->d_cell_drop, h->d_chtab_offsets, h->d_chtab_z, h->d_chtab_v,
                        h->d_cell_seg_hints,
                        h->d_upper_values, h->d_rhs, h->d_cert_inv_area, h->cert_mode,
                        h->d_cert_cand, h->d_block_reduce);
                    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
                    dw_reduce_finalize_kernel<<<1, blk, 0, h->stream>>>(
                        h->num_reduce_blocks, h->d_block_reduce, h->d_final_reduce);
                    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
                    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_summary_pinned, h->d_final_reduce,
                                                                sizeof(DwReduceSummary),
                                                                cudaMemcpyDeviceToHost, h->stream));
                    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
                    const DwReduceSummary outer2 = *h->h_summary_pinned;
                    if (outer2.nonfinite_flag != 0) {
                        set_dw_error(&h->last_error, "fu_gpu_dw_step: non-finite outer-2 residual");
                        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
                    }
                    unmasked = outer2.max_res_depth_unmasked;
                    h->diag.stage_face_reevals += 1;
                }
                const double skip_tol = (h->outer2_skip_mode == 1) ? in->volume_tolerance
                                                                    : h->outer2_skip_tol;
                if (unmasked < skip_tol) {
                    step_converged = true;
                    h->diag.outer2_skipped += 1;
                    break;
                }
            }
            DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_outer_stage, h->d_stage,
                                                        static_cast<size_t>(n) * sizeof(double),
                                                        cudaMemcpyDeviceToDevice, h->stream));
            outer_iterations += 1;
            inner_iterations = 0;
            aspin_passes = 0;
            need_aspin_polish = false;
            if (outer_iterations == 2) h->diag.outer2_full += 1;
            if (outer_iterations == 3) h->diag.outer_ge3 += 1;
            continue;
        }

        // Without the cap, an outer iteration that runs out of solves stops the run.
        if (!cap && inner_iterations == in->max_iterations) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "VRAM DW volume balance did not converge: max_vol_res=%.3e ft^3, "
                          "res_depth=%.3e ft (cell %d), max_corr=%.3e ft",
                          summary.max_vol_res, summary.max_res_depth, summary.max_res_cell,
                          summary.max_correction);
            set_dw_error(&h->last_error, buf);
            return FU_GPU_AGMG_ERR_NOT_CONVERGED;
        }

        // Front-local nonlinear pre-collapse: one pass per outer iteration, after a full solve.
        if (h->aspin_enabled && !linked && inner_iterations >= 1 && aspin_passes < h->aspin_max_passes) {
            aspin_passes += 1;
            bool applied = false;
            int32_t cells = 0, local_solves = 0;
            const auto as_t0 = std::chrono::steady_clock::now();
            int32_t as_rc = h->try_aspin_collapse(in, (outer_iterations > 1) ? 1 : 0, applied, cells,
                                                  local_solves, total_krylov_iters, refresh_ms, solve_ms);
            if (as_rc != FU_GPU_AGMG_OK) return as_rc;
            h->diag.aspin_calls += 1;
            h->diag.aspin_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - as_t0)
                                    .count();
            if (applied) {
                h->diag.aspin_applied += 1;
                h->diag.aspin_cells += static_cast<uint64_t>(cells);
                h->diag.aspin_local_solves += static_cast<uint64_t>(local_solves);
                need_aspin_polish = true;
                continue;
            }
        }

        if (inner_iterations == 0 && summary.max_res_depth < in->volume_tolerance) {
            has_accepted_before = true;
            accepted_before_depth = summary.max_res_depth;
            accepted_before_cell = summary.max_res_cell;
        }

        // Refresh AGMG matrix directly from device-resident `d_upper_values` (ZERO H2D!).
        double this_ref_ms = 0.0;
        int32_t iter_ref_kind = 1;
        if (!step_matrix_refreshed) {
            int32_t rc = fu_agmg_internal::refresh_galerkin_device(
                h->agmg, h->d_upper_values, false, iter_ref_kind, this_ref_ms);
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            if (h->admit_reserved > 0) h->release_reservation();  // the hierarchy is on the device
            step_refresh_kind = iter_ref_kind;
            step_matrix_refreshed = true;
        } else {
            int32_t rc = fu_agmg_internal::refresh_diag_from_upper_device(
                h->agmg, h->d_upper_values, h->d_upper_row_ptr, this_ref_ms);
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            iter_ref_kind = 1;
        }
        refresh_ms += this_ref_ms;

        // Solve A * delta = rhs 100% in VRAM via embedded AGMG. Inexact Newton:
        // scale the Krylov tolerance with how far the volume residual sits above
        // its tolerance (full tolerance at or below it, and on the unconditional
        // first inner solve of an already converged residual); the nonlinear
        // convergence test above re-checks the true residual every iteration.
        double tol_scale = 1.0;
        if (!(inner_iterations == 0 && summary.max_res_depth < in->volume_tolerance) &&
            in->volume_tolerance > 0.0) {
            double ratio = summary.max_res_depth / in->volume_tolerance;
            if (std::isfinite(ratio) && ratio > 1.0) {
                tol_scale = std::min(ratio, 1000.0);
            }
        }
        int32_t krylov_it = 0, used_k = 0;
        bool lin_conv = false;
        double this_solve_ms = 0.0, extra_rebuild_ms = 0.0;
        int32_t rc = fu_agmg_internal::solve_device(
            h->agmg, h->d_rhs, h->d_upper_values, nullptr, tol_scale,
            iter_ref_kind, krylov_it, used_k, lin_conv, this_solve_ms, extra_rebuild_ms);
        if (rc != FU_GPU_AGMG_OK) {
            set_dw_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
            return rc;
        }
        if (extra_rebuild_ms > 0.0) {
            refresh_ms += extra_rebuild_ms;
            step_refresh_kind = 0;
        }
        solve_ms += this_solve_ms;
        total_krylov_iters += krylov_it;
        if (outer_iterations == 1) {
            h->diag.solves_o1 += 1;
            h->diag.krylov_o1 += static_cast<uint64_t>(krylov_it);
            h->diag.solve_ms_o1 += this_solve_ms;
        } else {
            h->diag.solves_o2 += 1;
            h->diag.krylov_o2 += static_cast<uint64_t>(krylov_it);
            h->diag.solve_ms_o2 += this_solve_ms;
        }

        // Apply delta in VRAM: stage[i] += agmg->d_x[i].
        const double* d_delta = fu_agmg_internal::get_solution_device_ptr(h->agmg);
        dw_apply_delta_kernel<<<grd_cells, blk, 0, h->stream>>>(n, d_delta, h->d_stage);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());

        inner_iterations += 1;
        iterations += 1;
    }

    // ------------------------------------------------------------------------
    // Phase 5: Finish Step — Unclamped Face Discharges, Then Bed-Invert Clamp
    // ------------------------------------------------------------------------
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_finish_start, h->stream));
    dw_finish_discharge_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, n, h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
        h->d_face_type_step, h->d_face_conductance, h->d_face_bc_val,
        h->d_stage, h->d_prev_stage, in->theta, h->d_discharge);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    dw_clamp_stage_kernel<<<grd_cells, blk, 0, h->stream>>>(
        n, h->beds(), h->d_stage);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_finish_end, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaEventSynchronize(h->ev_finish_end));
    float finish_ms_f = 0.0f;
    DW_CUDA_TRY(&h->last_error, cudaEventElapsedTime(&finish_ms_f, h->ev_finish_start, h->ev_finish_end));
    finish_ms = static_cast<double>(finish_ms_f);

    if (const int32_t audit = audit_dw(h, in, d_src_ptr); audit != FU_GPU_AGMG_OK) return audit;
    // Per-step report at the accepted (clamped) stage: max face Courant + boundary volumes.
    dw_report_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, n, dt, in->theta,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
        h->d_face_inv_dist, h->d_face_output_inv_dist,
        h->d_face_type_step, h->d_face_is_nd,
        h->d_face_flow_area, h->d_face_pressure_factor, h->d_face_bc_val,
        h->d_stage, h->d_discharge, h->d_prev_discharge, h->d_prev_stage, h->d_block_report);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    dw_report_finalize_kernel<<<1, blk, 0, h->stream>>>(
        h->num_face_blocks, h->d_block_report, h->d_final_report);
    DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    if (h->region_count > 0) {
        dw_region_flow_kernel<<<(h->region_count + blk - 1) / blk, blk, 0, h->stream>>>(
            h->region_count, h->d_region_faces, h->d_face_cell_a, h->d_face_cell_b,
            h->d_face_type_step, h->d_face_pressure_factor, h->d_face_inv_dist,
            h->d_stage, h->d_discharge, h->d_region_flow);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(
                        h->h_region_flow_pinned, h->d_region_flow,
                        static_cast<size_t>(h->region_count) * sizeof(double),
                        cudaMemcpyDeviceToHost, h->stream));
    }
    if (h->watch_cells > 0 || h->watch_faces > 0) {
        const int32_t count = std::max(h->watch_cells, h->watch_faces);
        dw_watch_gather_kernel<<<(count + blk - 1) / blk, blk, 0, h->stream>>>(
            h->watch_cells, h->watch_faces, h->d_watch_cell_idx, h->d_watch_face_idx,
            h->d_stage, h->d_prev_stage, h->d_discharge, h->d_watch_values);
        DW_CUDA_TRY(&h->last_error, cudaPeekAtLastError());
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(
                        h->h_watch_pinned, h->d_watch_values,
                        static_cast<size_t>(2 * h->watch_cells + h->watch_faces) * sizeof(double),
                        cudaMemcpyDeviceToHost, h->stream));
    }
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_report_pinned, h->d_final_report,
                                                sizeof(DwReportSummary),
                                                cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    DwReportSummary report = *h->h_report_pinned;

    if (h->diag.enabled) {
        h->diag.steps += 1;
        h->diag.rows_ms += rows_spmv_ms;
        h->diag.refresh_ms += refresh_ms;
        h->diag.front_ms += forcing_ms + assemble_ms;
        h->diag.finish_ms += finish_ms;
        h->diag.step_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - step_t0)
                               .count();
    }

    if (out) {
        std::memset(out, 0, sizeof(*out));
        out->converged = step_converged ? 1 : 0;
        out->iterations = iterations;
        out->outer_iterations = outer_iterations;
        out->inner_iterations = inner_iterations;
        out->max_res_cell = reported_res_cell;
        out->max_corr_cell = summary.max_corr_cell;
        out->total_krylov_iters = total_krylov_iters;
        out->refresh_kind = step_refresh_kind;
        out->vram_used_bytes = h->dw_vram_bytes + fu_agmg_internal::vram_used_bytes(h->agmg);
        out->max_vol_res = summary.max_vol_res;
        out->max_res_depth = reported_res_depth;
        out->max_correction = summary.max_correction;
        out->forcing_ms = forcing_ms;
        out->assemble_ms = assemble_ms;
        out->refresh_ms = refresh_ms;
        out->rows_spmv_ms = rows_spmv_ms;
        out->solve_ms = solve_ms;
        out->finish_ms = finish_ms;
        out->max_courant = report.max_courant;
        out->max_courant_face = report.max_courant_face;
        out->active_cells = solved_cells;
        out->boundary_vol_in = report.vol_in;
        out->boundary_vol_out = report.vol_out;
        out->source_vol = device_rain ? (*h->h_rain_sum_pinned * dt) : 0.0;
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_step(FuGpuDwHandle* h, const FuGpuDwStepInput* in,
                                       FuGpuDwStepOutput* out) {
    return step_impl(h, in, out, false);
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_step_gridded(FuGpuDwHandle* h, const FuGpuDwStepInput* in,
                                               FuGpuDwStepOutput* out) {
    return step_impl(h, in, out, true);
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_step_linked(FuGpuDwHandle* h, const FuGpuDwStepInput* in,
                                              FuGpuDwStepOutput* out, const FuGpuDwLinks* links) {
    if (!h || !links || !links->evaluate || links->capacity < 0 || !h->d_watch_values ||
        h->watch_cells <= 0) {
        set_dw_error(h ? &h->last_error : nullptr,
                     "fu_gpu_dw_step_linked: needs a host evaluation and watched cells");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->link.transfers.resize(std::max(h->link.transfers.size(),
                                      static_cast<size_t>(links->capacity)));
    if (!h->link.h_stage) {
        const size_t bytes = static_cast<size_t>(h->watch_cells) * sizeof(double);
        const DeviceScope selected_device(h->cfg.agmg.device_id);
        DW_CUDA_TRY(&h->last_error, selected_device.status());
        if (!h->link.d_stage) {
            DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->link.d_stage, bytes));
            h->dw_vram_bytes += bytes;
        }
        DW_CUDA_TRY(&h->last_error, cudaMallocHost(&h->link.h_stage, bytes));
    }
    const int32_t rc = step_impl(h, in, out, links->gridded != 0, links);
    h->link.host = nullptr;
    h->link.count = 0;
    h->link.moving = false;
    return rc;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_sections(FuGpuDwHandle* h, const FuGpuDwSections* s) {
    if (!h || !s || s->num_faces < 0 || s->num_rows < 0 || s->num_cells < 0 ||
        (s->num_faces > 0 && (!s->faces || !s->kinds || !s->row_offsets)) ||
        (s->num_rows > 0 && (!s->elevation || !s->area || !s->perimeter || !s->manning_n)) ||
        (s->num_cells > 0 && (!s->cells || !s->beds || !s->drops))) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_set_sections: null or negative input");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    if (s->num_faces > 0 && h->section_boundary.empty()) {
        std::vector<uint8_t> boundary(static_cast<size_t>(h->num_faces));
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(boundary.data(), h->d_face_is_boundary,
                                               boundary.size(), cudaMemcpyDeviceToHost, h->stream));
        DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        h->section_boundary = std::move(boundary);
    }
    bool ok = s->num_faces == 0 || (s->row_offsets[0] == 0u &&
              s->row_offsets[s->num_faces] == static_cast<uint32_t>(s->num_rows));
    std::set<int32_t> seen;
    for (int32_t k = 0; ok && k < s->num_faces; ++k) {
        const int32_t f = s->faces[k];
        ok = f >= 0 && f < h->num_faces && h->section_boundary[static_cast<size_t>(f)] == 0u &&
             seen.insert(f).second && s->kinds[k] <= FU_GPU_DW_SECTION_PRESCRIBED &&
             s->row_offsets[k] <= s->row_offsets[k + 1] &&
             (s->kinds[k] != FU_GPU_DW_SECTION_CUT || s->row_offsets[k] < s->row_offsets[k + 1]);
    }
    for (int32_t k = 0; ok && k < s->num_cells; ++k) {
        ok = s->cells[k] >= 0 && s->cells[k] < h->num_cells && std::isfinite(s->beds[k]) &&
             std::isfinite(s->drops[k]) && s->drops[k] >= 0.0;
    }
    if (!ok) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_set_sections: needs interior faces listed once and lowered beds");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const size_t faces = static_cast<size_t>(s->num_faces);
    const size_t rows = static_cast<size_t>(s->num_rows);
    const size_t cells = static_cast<size_t>(s->num_cells);
    size_t& bytes = h->dw_vram_bytes;
    h->section_faces = 0;
    if (faces > 0) {
        DW_CUDA_TRY(&h->last_error, h->section_face.set(s->faces, faces, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->section_kind.set(s->kinds, faces, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->cut_offsets.set(s->row_offsets, faces + 1, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->cut_z.set(s->elevation, rows, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->cut_a.set(s->area, rows, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->cut_p.set(s->perimeter, rows, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->cut_n.set(s->manning_n, rows, bytes, h->stream));
    }
    h->section_faces = s->num_faces;
    if (cells > 0) {
        const size_t n = static_cast<size_t>(h->num_cells);
        if (!h->d_bed_lowered) {
            // The shared beds stay as they are: other sessions on this mesh read them.
            float* bed = nullptr;
            DW_CUDA_TRY(&h->last_error, cudaMalloc(&bed, n * sizeof(float)));
            const cudaError_t rc = cudaMalloc(&h->d_cell_drop, n * sizeof(double));
            if (rc != cudaSuccess) cudaFree(bed);
            DW_CUDA_TRY(&h->last_error, rc);
            h->d_bed_lowered = bed;
            bytes += n * (sizeof(float) + sizeof(double));
            DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(bed, h->d_cell_min_elev, n * sizeof(float),
                                                        cudaMemcpyDeviceToDevice, h->stream));
            DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_cell_drop, 0, n * sizeof(double),
                                                        h->stream));
        }
        DW_CUDA_TRY(&h->last_error, h->lowered_cell.set(s->cells, cells, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->lowered_level.set(s->beds, cells, bytes, h->stream));
        DW_CUDA_TRY(&h->last_error, h->lowered_drop.set(s->drops, cells, bytes, h->stream));
        const int blk = 256;
        dw_lower_beds_kernel<<<(s->num_cells + blk - 1) / blk, blk, 0, h->stream>>>(
            s->num_cells, h->lowered_cell.data, h->lowered_level.data, h->lowered_drop.data,
            h->d_bed_lowered, h->d_cell_drop);
        DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_face_areas(FuGpuDwHandle* h, int32_t count,
                                                 const int32_t* faces, const double* areas) {
    if (!h || count < 0 || (count > 0 && (!faces || !areas))) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_set_face_areas: null input");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    for (int32_t k = 0; k < count; ++k) {
        if (faces[k] < 0 || faces[k] >= h->num_faces || !std::isfinite(areas[k])) {
            set_dw_error(&h->last_error, "fu_gpu_dw_set_face_areas: invalid face or area");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    if (count == 0) return FU_GPU_AGMG_OK;
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t n = static_cast<size_t>(count);
    DW_CUDA_TRY(&h->last_error, h->area_face.set(faces, n, h->dw_vram_bytes, h->stream));
    DW_CUDA_TRY(&h->last_error, h->area_value.set(areas, n, h->dw_vram_bytes, h->stream));
    const int blk = 256;
    dw_face_areas_kernel<<<(count + blk - 1) / blk, blk, 0, h->stream>>>(
        count, h->area_face.data, h->area_value.data, h->d_face_flow_area);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_state(FuGpuDwHandle* h,
                                             double* out_stage,
                                             double* out_discharge) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_state: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    if (out_stage) {
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(out_stage, h->d_stage,
                                                    static_cast<size_t>(h->num_cells) * sizeof(double),
                                                    cudaMemcpyDeviceToHost, h->stream));
    }
    if (out_discharge) {
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(out_discharge, h->d_discharge,
                                                    static_cast<size_t>(h->num_faces) * sizeof(double),
                                                    cudaMemcpyDeviceToHost, h->stream));
    }
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_prev_stage(FuGpuDwHandle* h,
                                                  double* out_stage) {
    if (!h || !out_stage) {
        set_dw_error(h ? &h->last_error : nullptr,
                     "fu_gpu_dw_read_prev_stage: null handle or output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(out_stage, h->d_prev_stage,
                                                static_cast<size_t>(h->num_cells) * sizeof(double),
                                                cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_keep_start(FuGpuDwHandle* h, int32_t on) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_keep_start: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->keep_start = on != 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_undo_step(FuGpuDwHandle* h) {
    if (!h || !h->keep_start) {
        set_dw_error(h ? &h->last_error : nullptr,
                     "fu_gpu_dw_undo_step: needs a session that keeps the start of its steps");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_stage, h->d_prev_stage,
                                                static_cast<size_t>(h->num_cells) * sizeof(double),
                                                cudaMemcpyDeviceToDevice, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_discharge, h->d_prev_discharge,
                                                static_cast<size_t>(h->num_faces) * sizeof(double),
                                                cudaMemcpyDeviceToDevice, h->stream));
    return h->copy_start(true);
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_outer_stage(FuGpuDwHandle* h,
                                                   double* out_stage) {
    if (!h || !out_stage) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_read_outer_stage: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(out_stage, h->d_outer_stage,
                                                static_cast<size_t>(h->num_cells) * sizeof(double),
                                                cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_cn_state(FuGpuDwHandle* h,
                                                double* out_rainfall,
                                                double* out_infiltrated,
                                                double* out_excess,
                                                double* out_dry_seconds,
                                                double* out_excess_total) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_cn_state: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->has_cn) {
        set_dw_error(&h->last_error, "fu_gpu_dw_read_cn_state: no device curve-number state");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t bytes = static_cast<size_t>(h->num_cells) * sizeof(double);
    auto copy_one = [&](double* dst, const double* src) -> int32_t {
        if (!dst) return FU_GPU_AGMG_OK;
        return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, h->stream) == cudaSuccess)
                   ? FU_GPU_AGMG_OK
                   : dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMemcpyAsync(cn)", __LINE__);
    };
    int32_t rc = FU_GPU_AGMG_OK;
    if ((rc = copy_one(out_rainfall, h->d_cn_rainfall)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(out_infiltrated, h->d_cn_infiltrated)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(out_excess, h->d_cn_excess)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(out_dry_seconds, h->d_cn_dry_seconds)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(out_excess_total, h->d_cn_excess_total)) != FU_GPU_AGMG_OK) return rc;
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_cn_state(FuGpuDwHandle* h,
                                               const double* rainfall,
                                               const double* infiltrated,
                                               const double* excess,
                                               const double* dry_seconds,
                                               const double* excess_total,
                                               const double* rate,
                                               const double* excess_rate) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_cn_state: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->has_cn) {
        set_dw_error(&h->last_error, "fu_gpu_dw_set_cn_state: no device curve-number state");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t bytes = static_cast<size_t>(h->num_cells) * sizeof(double);
    auto copy_one = [&](double* dst, const double* src) -> int32_t {
        if (!src) return FU_GPU_AGMG_OK;
        return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, h->stream) == cudaSuccess)
                   ? FU_GPU_AGMG_OK
                   : dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMemcpyAsync(set_cn)", __LINE__);
    };
    int32_t rc = FU_GPU_AGMG_OK;
    if ((rc = copy_one(h->d_cn_rainfall, rainfall)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_infiltrated, infiltrated)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_excess, excess)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_dry_seconds, dry_seconds)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_excess_total, excess_total)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_rate, rate)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(h->d_cn_excess_rate, excess_rate)) != FU_GPU_AGMG_OK) return rc;
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_cn_rates(FuGpuDwHandle* h,
                                                double* out_rate,
                                                double* out_excess_rate) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_cn_rates: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->has_cn) {
        set_dw_error(&h->last_error, "fu_gpu_dw_read_cn_rates: no device curve-number state");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t bytes = static_cast<size_t>(h->num_cells) * sizeof(double);
    auto copy_one = [&](double* dst, const double* src) -> int32_t {
        if (!dst) return FU_GPU_AGMG_OK;
        return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, h->stream) == cudaSuccess)
                   ? FU_GPU_AGMG_OK
                   : dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMemcpyAsync(cn_rates)", __LINE__);
    };
    int32_t rc = FU_GPU_AGMG_OK;
    if ((rc = copy_one(out_rate, h->d_cn_rate)) != FU_GPU_AGMG_OK) return rc;
    if ((rc = copy_one(out_excess_rate, h->d_cn_excess_rate)) != FU_GPU_AGMG_OK) return rc;
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_region_faces(FuGpuDwHandle* h,
                                                   int32_t count,
                                                   const int32_t* faces) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_region_faces: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (count < 0 || (count > 0 && !faces) || h->d_volume_stage) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_set_region_faces: needs a face list, registered once");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (faces[i] < 0 || faces[i] >= h->num_faces) {
            set_dw_error(&h->last_error, "fu_gpu_dw_set_region_faces: face index out of range");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t nc = static_cast<size_t>(count);
    const size_t stage_bytes = static_cast<size_t>(h->num_cells) * sizeof(double);
    if (nc > 0) {
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_region_faces, nc * sizeof(int32_t)));
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_region_flow, nc * sizeof(double)));
        DW_CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_region_flow_pinned, nc * sizeof(double)));
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_region_faces, faces, nc * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, h->stream));
        std::memset(h->h_region_flow_pinned, 0, nc * sizeof(double));
    }
    DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_volume_stage, stage_bytes));
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_volume_stage, h->d_stage, stage_bytes,
                                                cudaMemcpyDeviceToDevice, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->dw_vram_bytes += nc * (sizeof(int32_t) + sizeof(double)) + stage_bytes;
    h->region_count = count;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_region_flows(FuGpuDwHandle* h,
                                                    double* out_flow,
                                                    int32_t count) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_region_flows: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (count != h->region_count || (count > 0 && !out_flow)) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_read_region_flows: count disagrees with the registered faces");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (count == 0) return FU_GPU_AGMG_OK;
    // The step that wrote the pinned values synchronized the stream before returning.
    std::memcpy(out_flow, h->h_region_flow_pinned, static_cast<size_t>(count) * sizeof(double));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_volume_stage(FuGpuDwHandle* h,
                                                    double* out_stage) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_volume_stage: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!out_stage || !h->d_volume_stage) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_read_volume_stage: no region faces registered or null output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(out_stage, h->d_volume_stage,
                                                static_cast<size_t>(h->num_cells) * sizeof(double),
                                                cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_io_ring(FuGpuDwHandle* h, GpuIoRing** out) {
    if (!h || !out) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_io_ring: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto fields = snapshot_fields(h);
    const int32_t rc = gpu_io_ring_create(h->cfg.agmg.device_id,
                                          gpu_io_snapshot_bytes(fields.data(), 3), out);
    if (rc != GPU_IO_OK) {
        set_dw_error(&h->last_error, gpu_io_last_error());
        return rc;
    }
    GpuIoRingStats held{};
    gpu_io_ring_stats(*out, &held);
    h->dw_vram_bytes += held.device_bytes;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_snapshot(FuGpuDwHandle* h, GpuIoRing* ring, uint64_t* ticket) {
    if (!h || !ring || !ticket) {
        set_dw_error(h ? &h->last_error : nullptr, "fu_gpu_dw_snapshot: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (gpu_io_ring_device(ring) != h->cfg.agmg.device_id) {
        set_dw_error(&h->last_error, "snapshot: output ring belongs to another device");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto fields = snapshot_fields(h);
    const int32_t rc = gpu_stream_snapshot_async(ring, h->stream, fields.data(), 3, ticket);
    if (rc != GPU_IO_OK) set_dw_error(&h->last_error, gpu_io_last_error());
    return rc;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_envelope_start(FuGpuDwHandle* h, float days) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_envelope_start: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!std::isfinite(days)) {
        set_dw_error(&h->last_error, "fu_gpu_dw_envelope_start: non-finite day");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const int32_t n = h->num_cells;
    const size_t nc = static_cast<size_t>(n);
    const int32_t rc = alloc_envelopes(h);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (!h->d_env_maximum) {
        h->d_env_maximum = reinterpret_cast<double*>(h->d_env);
        h->d_env_minimum = h->d_env_maximum + nc;
        h->d_env_maximum_days = reinterpret_cast<float*>(h->d_env_minimum + nc);
        h->d_env_minimum_days = h->d_env_maximum_days + nc;
    }
    h->env_read = false;
    const int blk = 256;
    dw_envelope_start_kernel<<<(n + blk - 1) / blk, blk, 0, h->stream>>>(
        n, days, h->d_stage, h->d_env_maximum, h->d_env_maximum_days,
        h->d_env_minimum, h->d_env_minimum_days);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_envelope_update(FuGpuDwHandle* h, float days) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_envelope_update: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->d_env_maximum || !std::isfinite(days)) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_envelope_update: envelope not started or non-finite day");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const int32_t n = h->num_cells;
    const int blk = 256;
    h->env_read = false;
    // Stream-ordered after the step that produced the stage; the next step or readback
    // synchronizes the stream, so no host wait is needed here.
    dw_envelope_update_kernel<<<(n + blk - 1) / blk, blk, 0, h->stream>>>(
        n, days, h->d_stage, h->d_env_maximum, h->d_env_maximum_days,
        h->d_env_minimum, h->d_env_minimum_days);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_envelope(FuGpuDwHandle* h,
                                                double* out_maximum,
                                                float* out_maximum_days,
                                                double* out_minimum,
                                                float* out_minimum_days) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_envelope: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->d_env_maximum || !out_maximum || !out_maximum_days || !out_minimum ||
        !out_minimum_days) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_read_envelope: envelope not started or null output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t nc = static_cast<size_t>(h->num_cells);
    const int32_t rc = fetch_envelopes(h);
    if (rc != FU_GPU_AGMG_OK) return rc;
    copy_fetched(h, out_maximum, h->d_env_maximum, nc);
    copy_fetched(h, out_maximum_days, h->d_env_maximum_days, nc);
    copy_fetched(h, out_minimum, h->d_env_minimum, nc);
    copy_fetched(h, out_minimum_days, h->d_env_minimum_days, nc);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_velocity_envelope_start(FuGpuDwHandle* h, float days) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_velocity_envelope_start: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!std::isfinite(days)) {
        set_dw_error(&h->last_error, "fu_gpu_dw_velocity_envelope_start: non-finite day");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const int32_t nf = h->num_faces;
    const size_t nfs = static_cast<size_t>(nf);
    const int32_t rc = alloc_envelopes(h);
    if (rc != FU_GPU_AGMG_OK) return rc;
    h->env_read = false;
    if (!h->d_venv_maximum) {
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_face_nd_report, nfs * sizeof(double)));
        h->d_venv_maximum = reinterpret_cast<float*>(h->d_env + static_cast<size_t>(h->num_cells) * 24);
        h->d_venv_maximum_days = h->d_venv_maximum + nfs;
        h->d_venv_minimum = h->d_venv_maximum_days + nfs;
        h->d_venv_minimum_days = h->d_venv_minimum + nfs;
        h->d_venv_started = reinterpret_cast<uint8_t*>(h->d_venv_minimum_days + nfs);
        DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_face_nd_report, 0, nfs * sizeof(double),
                                                    h->stream));
        h->dw_vram_bytes += nfs * sizeof(double);
    }
    const int blk = 256;
    dw_velocity_envelope_start_kernel<<<(nf + blk - 1) / blk, blk, 0, h->stream>>>(
        nf, days, h->d_venv_maximum, h->d_venv_maximum_days, h->d_venv_minimum,
        h->d_venv_minimum_days, h->d_venv_started);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_volume_audit(FuGpuDwHandle* h, int32_t on) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_volume_audit: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    if (on != 0) {
        const size_t partials = static_cast<size_t>(fu_step::blocks(h->num_cells)) * sizeof(fu_step::Terms);
        if (!h->d_audit_terms) {
            DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_audit_terms, partials));
            h->dw_vram_bytes += partials;
        }
        if (!h->d_audit) {
            DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_audit, sizeof(fu_step::Balance)));
            h->dw_vram_bytes += sizeof(fu_step::Balance);
        }
        DW_CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_audit, 0, sizeof(fu_step::Balance), h->stream));
    }
    h->volume_audit = on != 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_volume_audit(FuGpuDwHandle* h, FuGpuDwVolumeAudit* out) {
    if (!h || !out || !h->volume_audit) {
        set_dw_error(h ? &h->last_error : nullptr,
                     "fu_gpu_dw_read_volume_audit: null argument or the audit is off");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    fu_step::Balance s{};
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(&s, h->d_audit, sizeof(s), cudaMemcpyDeviceToHost, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    *out = {s.steps, s.storage, s.last, s.cumulative, s.worst};
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_bridges(FuGpuDwHandle* h, int32_t count, const FuGpuDwBridge* drag) {
    if (!h || count < 0 || count > h->num_faces || (count && !drag)) {
        set_dw_error(h ? &h->last_error : nullptr, "invalid DW bridge list");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    for (int i = 0; i < count; ++i) {
        const auto& b = drag[i];
        if (b.face < 0 || b.face >= h->num_faces || (i && drag[i-1].face >= b.face)
            || !std::isfinite(b.factor) || b.factor < 1.0) {
            set_dw_error(&h->last_error, "expected ordered bridge faces and finite drag factors >= 1");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    h->bridge_count = 0;
    if (!count) return FU_GPU_AGMG_OK;
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t bytes = sizeof(FuGpuDwBridge) * count;
    if (h->bridge_capacity < count) {
        if (h->d_bridges) DW_CUDA_TRY(&h->last_error, cudaFree(h->d_bridges));
        h->d_bridges = nullptr;
        h->bridge_capacity = 0;
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_bridges, bytes));
        h->bridge_capacity = count;
    }
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_bridges, drag, bytes, cudaMemcpyHostToDevice, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->bridge_count = count;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_iteration_cap(FuGpuDwHandle* h, int32_t on) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_iteration_cap: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->iteration_cap = on != 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_empty_grid_rule(FuGpuDwHandle* h, int32_t on) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_empty_grid_rule: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->empty_grid_ends = on != 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_active_seeds(FuGpuDwHandle* h,
                                                   int32_t structure_cells,
                                                   const int32_t* structure_idx,
                                                   int32_t boundary_cells,
                                                   const int32_t* boundary_idx) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_active_seeds: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (structure_cells < 0 || (structure_cells > 0 && !structure_idx) || boundary_cells < 0 ||
        (boundary_cells > 0 && !boundary_idx) || h->d_active_levels) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_set_active_seeds: needs two cell lists, registered once");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    std::vector<int32_t> seeds(structure_idx, structure_idx + structure_cells);
    seeds.insert(seeds.end(), boundary_idx, boundary_idx + boundary_cells);
    if (std::any_of(seeds.begin(), seeds.end(),
                    [h](int32_t cell) { return cell < 0 || cell >= h->num_cells; })) {
        set_dw_error(&h->last_error, "fu_gpu_dw_set_active_seeds: cell index out of range");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    DW_CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.agmg.device_id));
    const size_t list = seeds.size() * sizeof(int32_t);
    if (!seeds.empty()) {
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_active_seeds, list));
        DW_CUDA_TRY(&h->last_error,
                    cudaMemcpy(h->d_active_seeds, seeds.data(), list, cudaMemcpyHostToDevice));
    }
    h->active_structures = structure_cells;
    h->active_boundary = boundary_cells;
    DW_CUDA_TRY(&h->last_error,
                cudaMalloc(&h->d_active_levels, static_cast<size_t>(h->num_total_cells)));
    h->dw_vram_bytes += list + static_cast<size_t>(h->num_total_cells);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_watch(FuGpuDwHandle* h,
                                            int32_t cells,
                                            const int32_t* cell_idx,
                                            int32_t faces,
                                            const int32_t* face_idx) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_watch: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (cells < 0 || faces < 0 || (cells > 0 && !cell_idx) || (faces > 0 && !face_idx) ||
        h->d_watch_values) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_set_watch: needs cell and face lists, registered once");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    for (int32_t i = 0; i < cells; ++i) {
        if (cell_idx[i] < 0 || cell_idx[i] >= h->num_cells) {
            set_dw_error(&h->last_error, "fu_gpu_dw_set_watch: cell index out of range");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    for (int32_t i = 0; i < faces; ++i) {
        if (face_idx[i] < 0 || face_idx[i] >= h->num_faces) {
            set_dw_error(&h->last_error, "fu_gpu_dw_set_watch: face index out of range");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    // A run with internal connections takes every outer iteration: the host DW step never
    // applies the unmasked outer-2 skip when the area has interior structures (`dw.rs`).
    h->outer2_skip_mode = 0;
    if (cells == 0 && faces == 0) return FU_GPU_AGMG_OK;
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t values = static_cast<size_t>(2 * cells + faces);
    DW_CUDA_TRY(&h->last_error,
                cudaMalloc(&h->d_watch_cell_idx, std::max<size_t>(1, cells) * sizeof(int32_t)));
    DW_CUDA_TRY(&h->last_error,
                cudaMalloc(&h->d_watch_face_idx, std::max<size_t>(1, faces) * sizeof(int32_t)));
    DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_watch_values, values * sizeof(double)));
    DW_CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_watch_pinned, values * sizeof(double)));
    if (cells > 0) {
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_watch_cell_idx, cell_idx,
                                               static_cast<size_t>(cells) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, h->stream));
    }
    if (faces > 0) {
        DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_watch_face_idx, face_idx,
                                               static_cast<size_t>(faces) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, h->stream));
    }
    h->dw_vram_bytes += static_cast<size_t>(cells + faces) * sizeof(int32_t) + values * sizeof(double);
    h->watch_cells = cells;
    h->watch_faces = faces;
    // Seed the buffer from the current state; before any step the start stage is the stage.
    const int blk = 256;
    const int32_t count = std::max(cells, faces);
    dw_watch_gather_kernel<<<(count + blk - 1) / blk, blk, 0, h->stream>>>(
        cells, faces, h->d_watch_cell_idx, h->d_watch_face_idx, h->d_stage, h->d_stage,
        h->d_discharge, h->d_watch_values);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_watch_pinned, h->d_watch_values,
                                                values * sizeof(double), cudaMemcpyDeviceToHost,
                                                h->stream));
    DW_CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_velocity_envelope_update(FuGpuDwHandle* h,
                                                           float days,
                                                           int32_t solved) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_velocity_envelope_update: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->d_venv_maximum || !std::isfinite(days)) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_velocity_envelope_update: envelope not started or non-finite day");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const int32_t nf = h->num_faces;
    const int blk = 256;
    h->env_read = false;
    // Stream-ordered after the step whose forcing and state it reads; the next step or readback
    // synchronizes the stream, so no host wait is needed here.
    dw_velocity_envelope_update_kernel<<<(nf + blk - 1) / blk, blk, 0, h->stream>>>(
        nf, h->num_cells, days, solved != 0 ? 1 : 0, h->step_theta, h->cfg.manning_scale,
        h->cfg.min_face_radius_ft, h->cfg.gradient_root_floor,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign, h->d_face_is_boundary,
        h->d_face_length, h->d_face_min_elev, h->d_face_inv_dist, h->d_face_output_inv_dist,
        h->d_grad_row_ptr, h->d_grad_nbr_face, h->d_grad_weight,
        h->d_fhtab_offsets, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p,
        h->d_fhtab_n, h->d_face_seg_hints, h->d_face_type_step, h->d_face_is_nd,
        h->d_face_flow_area, h->d_face_conductance, h->d_face_pressure_factor, h->d_face_bc_val,
        h->d_face_normal_grad, h->d_face_nd_report, h->d_stage, h->d_prev_stage, h->d_discharge,
        h->d_venv_maximum, h->d_venv_maximum_days, h->d_venv_minimum, h->d_venv_minimum_days,
        h->d_venv_started);
    DW_CUDA_TRY(&h->last_error, cudaGetLastError());
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_velocity_envelope(FuGpuDwHandle* h,
                                                         float* out_maximum,
                                                         float* out_maximum_days,
                                                         float* out_minimum,
                                                         float* out_minimum_days,
                                                         uint8_t* out_started) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_velocity_envelope: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->d_venv_maximum || !out_maximum || !out_maximum_days || !out_minimum ||
        !out_minimum_days || !out_started) {
        set_dw_error(&h->last_error,
                     "fu_gpu_dw_read_velocity_envelope: envelope not started or null output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.agmg.device_id);
    DW_CUDA_TRY(&h->last_error, selected_device.status());
    const size_t nfs = static_cast<size_t>(h->num_faces);
    const int32_t rc = fetch_envelopes(h);
    if (rc != FU_GPU_AGMG_OK) return rc;
    copy_fetched(h, out_maximum, h->d_venv_maximum, nfs);
    copy_fetched(h, out_maximum_days, h->d_venv_maximum_days, nfs);
    copy_fetched(h, out_minimum, h->d_venv_minimum, nfs);
    copy_fetched(h, out_minimum_days, h->d_venv_minimum_days, nfs);
    copy_fetched(h, out_started, h->d_venv_started, nfs);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_dry_step_skip(FuGpuDwHandle* h, int32_t on) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_set_dry_step_skip: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (on != 0 && !h->d_dry_flag) {
        const DeviceScope selected_device(h->cfg.agmg.device_id);
        DW_CUDA_TRY(&h->last_error, selected_device.status());
        DW_CUDA_TRY(&h->last_error, cudaMalloc(&h->d_dry_flag, sizeof(int32_t)));
        DW_CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_dry_flag_pinned, sizeof(int32_t)));
        h->dw_vram_bytes += sizeof(int32_t);
    }
    h->dry_step_skip = on != 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_watch(FuGpuDwHandle* h,
                                             double* out_stage,
                                             double* out_start_stage,
                                             double* out_discharge) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_watch: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const size_t cells = static_cast<size_t>(h->watch_cells);
    const size_t faces = static_cast<size_t>(h->watch_faces);
    if ((cells > 0 && (!out_stage || !out_start_stage)) || (faces > 0 && !out_discharge)) {
        set_dw_error(&h->last_error, "fu_gpu_dw_read_watch: null output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (cells == 0 && faces == 0) return FU_GPU_AGMG_OK;
    // The step (or the registration) that wrote the pinned values synchronized the stream.
    std::memcpy(out_stage, h->h_watch_pinned, cells * sizeof(double));
    std::memcpy(out_start_stage, h->h_watch_pinned + cells, cells * sizeof(double));
    std::memcpy(out_discharge, h->h_watch_pinned + 2 * cells, faces * sizeof(double));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_hierarchy_stats(const FuGpuDwHandle* h,
                                                  FuGpuAgmgHierarchyStats* out) {
    if (!h || !out) {
        set_dw_error(nullptr, "fu_gpu_dw_hierarchy_stats: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    return fu_agmg_internal::hierarchy_stats(h->agmg, out);
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_shared_sessions(int32_t on) {
    fu_agmg_internal::set_shared_buffers(on != 0);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_shared_stats(uint64_t* resident_bytes, uint64_t* saved_bytes) {
    const fu_agmg_internal::SharedPoolStats s = fu_agmg_internal::shared_pool_stats(-1);
    if (resident_bytes) *resident_bytes = s.resident;
    if (saved_bytes) *saved_bytes = s.saved;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_shared_peak(uint64_t* resident_bytes, uint64_t* saved_bytes) {
    const fu_agmg_internal::SharedPoolStats s = fu_agmg_internal::shared_pool_stats(-1);
    if (resident_bytes) *resident_bytes = s.resident_peak;
    if (saved_bytes) *saved_bytes = s.saved_peak;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_solver_stats(const FuGpuDwHandle* h, FuGpuDwSolverStats* out) {
    if (!h || !out) {
        set_dw_error(nullptr, "fu_gpu_dw_solver_stats: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    fu_agmg_internal::policy_stats(h->agmg, out);
    if (!(h->cert_tol > 0.0)) out->cert_mode = -1;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_refresh_stats(const FuGpuDwHandle* h, uint64_t* full,
                                                 uint64_t* skipped, uint64_t* retries) {
    if (!h || !h->agmg) return FU_GPU_AGMG_ERR_INVALID_ARG;
    const auto counts = fu_agmg_internal::refresh_counts(h->agmg);
    if (full) *full = counts.full;
    if (skipped) *skipped = counts.skipped;
    if (retries) *retries = counts.retries;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_enclosure_stats(const FuGpuDwHandle* h, uint64_t* shown,
                                                  uint64_t* not_shown, uint64_t* extra_iters) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_enclosure_stats: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto s = fu_agmg_internal::enclosure_stats(h->agmg);
    if (shown) *shown = s.shown;
    if (not_shown) *not_shown = s.not_shown;
    if (extra_iters) *extra_iters = s.extra_iters;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_device_count(int32_t* count) {
    if (!count) {
        set_dw_error(nullptr, "fu_gpu_dw_device_count: null output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    int visible = 0;
    DW_CUDA_TRY(nullptr, cudaGetDeviceCount(&visible));
    *count = visible;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_devices(const int32_t* device_ids,
                                              const uint64_t* max_vram_bytes,
                                              int32_t count) {
    if (count < 0 || (count > 0 && !device_ids)) {
        set_dw_error(nullptr, "fu_gpu_dw_set_devices: invalid device list");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    int visible = 0;
    if (count > 0) DW_CUDA_TRY(nullptr, cudaGetDeviceCount(&visible));
    std::vector<SessionDevice> list;
    for (int32_t k = 0; k < count; ++k) {
        const int id = device_ids[k];
        const bool repeated = std::any_of(list.begin(), list.end(),
                                          [&](const SessionDevice& d) { return d.id == id; });
        if (id < 0 || id >= visible || repeated) {
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                          repeated ? "fu_gpu_dw_set_devices: device %d is listed twice"
                                   : "fu_gpu_dw_set_devices: no CUDA device %d (%d visible)",
                          id, visible);
            set_dw_error(nullptr, buf);
            return repeated ? FU_GPU_AGMG_ERR_INVALID_ARG : FU_GPU_AGMG_ERR_NO_DEVICE;
        }
        list.push_back({id, max_vram_bytes ? max_vram_bytes[k] : 0});
    }
    std::lock_guard<std::mutex> lock(g_session_devices_mutex);
    g_session_devices = std::move(list);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_session_device(const FuGpuDwHandle* h) {
    return h ? h->cfg.agmg.device_id : -1;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_device_stats(int32_t device_id, FuGpuDwDeviceStats* out) {
    if (!out || device_id < 0) {
        set_dw_error(nullptr, "fu_gpu_dw_device_stats: null output or negative device_id");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const fu_sched::DeviceCounters c = g_sessions.counters(device_id);
    const fu_agmg_internal::SharedPoolStats s = fu_agmg_internal::shared_pool_stats(device_id);
    *out = FuGpuDwDeviceStats{c.admitted, c.live, c.live_peak, c.reserved,
                              s.resident, s.saved, s.resident_peak, s.saved_peak};
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API void fu_gpu_dw_destroy(FuGpuDwHandle* h) {
    if (h && h->diag.enabled && h->diag.steps > 0) {
        const auto& d = h->diag;
        const double steps = static_cast<double>(d.steps);
        std::fprintf(stderr,
                     "[gpu-dw-diag] steps=%llu solves_o1=%llu solves_o2=%llu solves_per_step=%.3f "
                     "krylov_o1=%llu krylov_o2=%llu solve_ms_o1=%.1f solve_ms_o2=%.1f "
                     "o1_solves_hist=[%llu,%llu,%llu,%llu,%llu] o1_stage_conv=%llu o1_accept=%llu "
                     "o1_unmasked[<1e-6=%llu <1e-5=%llu <vol=%llu >=vol=%llu] outer2_skipped=%llu "
                     "stage_face_reevals=%llu pg_calls=%llu pg_accepted=%llu pg_solves=%llu "
                     "pg_outers=%llu pg_nested=%llu pg_host_factors=%llu pg_host_solves=%llu "
                     "pg_agmg_misses=%llu pg_host_ms=%.1f local_rule=%d pg_ms=%.1f "
                     "outer2_full=%llu outer_ge3=%llu cert_stops=%llu step_ms=%.1f front_ms=%.1f "
                     "rows_ms=%.1f refresh_ms=%.1f finish_ms=%.1f\n",
                     static_cast<unsigned long long>(d.steps),
                     static_cast<unsigned long long>(d.solves_o1),
                     static_cast<unsigned long long>(d.solves_o2),
                     static_cast<double>(d.solves_o1 + d.solves_o2 + d.pg_solves) / steps,
                     static_cast<unsigned long long>(d.krylov_o1),
                     static_cast<unsigned long long>(d.krylov_o2),
                     d.solve_ms_o1, d.solve_ms_o2,
                     static_cast<unsigned long long>(d.o1_newton_hist[0]),
                     static_cast<unsigned long long>(d.o1_newton_hist[1]),
                     static_cast<unsigned long long>(d.o1_newton_hist[2]),
                     static_cast<unsigned long long>(d.o1_newton_hist[3]),
                     static_cast<unsigned long long>(d.o1_newton_hist[4]),
                     static_cast<unsigned long long>(d.o1_stage_converged),
                     static_cast<unsigned long long>(d.o1_accept),
                     static_cast<unsigned long long>(d.o1_unmasked_lt_1e6),
                     static_cast<unsigned long long>(d.o1_unmasked_lt_1e5),
                     static_cast<unsigned long long>(d.o1_unmasked_lt_vol),
                     static_cast<unsigned long long>(d.o1_unmasked_ge_vol),
                     static_cast<unsigned long long>(d.outer2_skipped),
                     static_cast<unsigned long long>(d.stage_face_reevals),
                     static_cast<unsigned long long>(d.pg_calls),
                     static_cast<unsigned long long>(d.pg_accepted),
                     static_cast<unsigned long long>(d.pg_solves),
                     static_cast<unsigned long long>(d.pg_outers),
                     static_cast<unsigned long long>(d.pg_nested),
                     static_cast<unsigned long long>(d.pg_host_factors),
                     static_cast<unsigned long long>(d.pg_host_solves),
                     static_cast<unsigned long long>(d.pg_agmg_misses), d.pg_host_ms, h->local_rule, d.pg_ms,
                     static_cast<unsigned long long>(d.outer2_full),
                     static_cast<unsigned long long>(d.outer_ge3),
                     static_cast<unsigned long long>(fu_agmg_internal::certified_stops(h->agmg)),
                     d.step_ms, d.front_ms, d.rows_ms, d.refresh_ms, d.finish_ms);
        {
            FuGpuDwSolverStats ps;
            fu_agmg_internal::policy_stats(h->agmg, &ps);
            static const char* const kModes[] = {"legacy-floor", "row-sum", "schur-collatz", "enclosure"};
            const char* mode = (h->cert_tol > 0.0 && ps.cert_mode >= 0 && ps.cert_mode <= 3)
                                   ? kModes[ps.cert_mode] : "off";
            std::fprintf(stderr,
                         "[gpu-dw-diag] cert_mode=%s a12 norm_only=%llu cert_only=%llu both=%llu "
                         "none=%llu sliver_arms=%llu sliver_cells=%llu switch_iters=%d "
                         "galerkin_refreshes=%llu rebuilds wet=%llu dt=%llu iters=%llu\n",
                         mode,
                         static_cast<unsigned long long>(ps.accept_norm_only),
                         static_cast<unsigned long long>(ps.accept_cert_only),
                         static_cast<unsigned long long>(ps.accept_both),
                         static_cast<unsigned long long>(ps.accept_none),
                         static_cast<unsigned long long>(ps.sliver_selections),
                         static_cast<unsigned long long>(ps.sliver_cells),
                         ps.adaptive_switch_iters,
                         static_cast<unsigned long long>(ps.galerkin_refreshes),
                         static_cast<unsigned long long>(ps.rebuilds_wet),
                         static_cast<unsigned long long>(ps.rebuilds_dt),
                         static_cast<unsigned long long>(ps.rebuilds_iters));
            if (h->cert_enclosure) {
                const auto e = fu_agmg_internal::enclosure_stats(h->agmg);
                std::fprintf(stderr, "[gpu-dw-diag] enclosure shown=%llu not_shown=%llu extra_iters=%llu\n",
                             static_cast<unsigned long long>(e.shown),
                             static_cast<unsigned long long>(e.not_shown),
                             static_cast<unsigned long long>(e.extra_iters));
            }
            std::fprintf(stderr,
                         "[gpu-dw-diag] local grids: pcg_cap=%d pcg_iters=%llu pcg_past_32=%llu "
                         "pcg_quit=%llu host_hierarchies=%llu\n",
                         h->pg_pcg_cap, static_cast<unsigned long long>(d.pg_pcg_iters),
                         static_cast<unsigned long long>(d.pg_pcg_long),
                         static_cast<unsigned long long>(d.pg_pcg_quit),
                         static_cast<unsigned long long>(d.pg_agmg_builds));
        }
        if (h->aspin_enabled) {
            std::fprintf(stderr,
                         "[gpu-dw-diag] aspin calls=%llu applied=%llu too_large=%llu cells=%llu "
                         "local_solves=%llu exit=%llu polish=%llu ms=%.1f\n",
                         static_cast<unsigned long long>(d.aspin_calls),
                         static_cast<unsigned long long>(d.aspin_applied),
                         static_cast<unsigned long long>(d.aspin_too_large),
                         static_cast<unsigned long long>(d.aspin_cells),
                         static_cast<unsigned long long>(d.aspin_local_solves),
                         static_cast<unsigned long long>(d.aspin_exit),
                         static_cast<unsigned long long>(d.aspin_polish), d.aspin_ms);
        }
    }
    delete h;
}

FU_GPU_AGMG_API const char* fu_gpu_dw_last_error(const FuGpuDwHandle* h) {
    if (h && !h->last_error.empty()) {
        return h->last_error.c_str();
    }
    return g_dw_last_error.c_str();
}

} // extern "C"
