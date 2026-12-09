// MIT License — Full VRAM-Resident Semi-Implicit 2D Diffusion Wave Engine (HEC-RAS 7.0.2 FP64)
//
// Moves the entire 2D Diffusion Wave timestep into GPU VRAM alongside `agmg_plugin.cu`:
//   1. Warp-coalesced `AoSoA-32` subgrid HTABs (`cell_volume` & `face_area/perimeter/manning_n`)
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

#define FU_GPU_AGMG_EXPORTS
#include "agmg_plugin.h"
#include "agmg_internal.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

thread_local std::string g_dw_last_error;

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

// Deterministic reduction summary (48 bytes total, copied D2H once per Newton iteration).
struct DwReduceSummary {
    double max_vol_res;
    double max_res_depth;
    double max_correction;
    int32_t max_res_cell;
    int32_t max_corr_cell;
    int32_t nonfinite_flag;
    int32_t _pad0;
};

// ============================================================================
// Device Helpers: Warp-Coalesced AoSoA-32 HTAB Lookup & 7.0.2 Hydraulics
// ============================================================================

__device__ __forceinline__ float aosoa32_load(const float* __restrict__ arr,
                                              uint32_t group_base,
                                              int k,
                                              int lane) {
    return arr[(static_cast<size_t>(group_base) + static_cast<size_t>(k)) * 32ULL +
               static_cast<size_t>(lane)];
}

// Exact equivalent of `elev_lookup_hinted` (`crates/fast-unsteady-2d/src/htab.rs:262-303`)
// operating over warp-coalesced AoSoA-32 elevation knots.
__device__ __forceinline__ int aosoa32_elev_lookup_hinted(const float* __restrict__ z_arr,
                                                          uint32_t group_base,
                                                          int len,
                                                          int lane,
                                                          double elevation,
                                                          uint8_t* __restrict__ hint_ptr) {
    if (len == 0 || isnan(elevation)) {
        return 0;
    }
    int h = static_cast<int>(*hint_ptr);
    if (h == 0) {
        if (elevation <= static_cast<double>(aosoa32_load(z_arr, group_base, 0, lane))) {
            return 0;
        }
        if (len == 1 ||
            elevation <= static_cast<double>(aosoa32_load(z_arr, group_base, 1, lane))) {
            *hint_ptr = 1u;
            return 1;
        }
    } else if (h < len) {
        double lo = static_cast<double>(aosoa32_load(z_arr, group_base, h - 1, lane));
        double hi = static_cast<double>(aosoa32_load(z_arr, group_base, h, lane));
        if (lo < elevation) {
            if (elevation <= hi) {
                return h;
            }
            if (h + 1 == len ||
                elevation <= static_cast<double>(aosoa32_load(z_arr, group_base, h + 1, lane))) {
                int next = h + 1;
                if (next <= 255) *hint_ptr = static_cast<uint8_t>(next);
                return next;
            }
        } else {
            int prev = h - 1;
            if (prev == 0 ||
                static_cast<double>(aosoa32_load(z_arr, group_base, prev - 1, lane)) < elevation) {
                *hint_ptr = static_cast<uint8_t>(prev);
                return prev;
            }
        }
    } else if (h == len &&
               static_cast<double>(aosoa32_load(z_arr, group_base, len - 1, lane)) < elevation) {
        return len;
    }

    int lo = 0;
    int hi = len;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (static_cast<double>(aosoa32_load(z_arr, group_base, mid, lane)) < elevation) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    *hint_ptr = static_cast<uint8_t>(lo < 255 ? lo : 255);
    return lo;
}

// Exact equivalent of `cell_storage_hinted` (`htab.rs:308-329`).
__device__ __forceinline__ void eval_cell_storage_aosoa32(
    int cell,
    double surface_area,
    double elevation,
    const uint32_t* __restrict__ group_base_arr,
    const uint16_t* __restrict__ len_arr,
    const float* __restrict__ z_arr,
    const float* __restrict__ v_arr,
    uint8_t* __restrict__ hints,
    double& out_volume,
    double& out_surface) {
    int len = static_cast<int>(len_arr[cell]);
    if (len == 0 || isnan(elevation)) {
        out_volume = 0.0;
        out_surface = 0.0;
        return;
    }
    uint32_t gbase = group_base_arr[cell >> 5];
    int lane = cell & 31;
    int upper = aosoa32_elev_lookup_hinted(z_arr, gbase, len, lane, elevation, &hints[cell]);
    if (upper < 1) upper = 1;
    double low_z = static_cast<double>(aosoa32_load(z_arr, gbase, upper - 1, lane));
    double low_v = static_cast<double>(aosoa32_load(v_arr, gbase, upper - 1, lane));
    double slope;
    if (upper < len) {
        double high_z = static_cast<double>(aosoa32_load(z_arr, gbase, upper, lane));
        double high_v = static_cast<double>(aosoa32_load(v_arr, gbase, upper, lane));
        slope = (high_v - low_v) / (high_z - low_z);
    } else {
        slope = surface_area;
    }
    double z0 = static_cast<double>(aosoa32_load(z_arr, gbase, 0, lane));
    double volume = (elevation <= z0) ? 0.0 : (low_v + (elevation - low_z) * slope);
    out_volume = volume;
    out_surface = slope;
}

__device__ __forceinline__ double hydraulic_radius_f32(float area, float perim) {
    return (perim > 0.0f) ? static_cast<double>(area / perim) : 0.0;
}

__device__ __forceinline__ double scaled_roughness(double raw_n, double manning_scale) {
    return static_cast<double>(static_cast<float>(raw_n * manning_scale));
}

// Exact equivalent of `face_section` (`htab.rs:366-427`) using AoSoA-32 + u8 seg_hint.
__device__ __forceinline__ void eval_face_section_aosoa32(
    int face,
    double length,
    double elevation,
    double manning_scale,
    const uint32_t* __restrict__ group_base_arr,
    const uint16_t* __restrict__ len_arr,
    const float* __restrict__ z_arr,
    const float* __restrict__ a_arr,
    const float* __restrict__ p_arr,
    const float* __restrict__ n_arr,
    uint8_t* __restrict__ hints,
    double& out_area,
    double& out_manning_n,
    double& out_radius) {
    int len = static_cast<int>(len_arr[face]);
    if (len == 0 || isnan(elevation)) {
        out_area = 0.0;
        out_manning_n = 0.0;
        out_radius = 0.0;
        return;
    }
    uint32_t gbase = group_base_arr[face >> 5];
    int lane = face & 31;
    float z0 = aosoa32_load(z_arr, gbase, 0, lane);
    if (elevation <= static_cast<double>(z0)) {
        float a0 = aosoa32_load(a_arr, gbase, 0, lane);
        float p0 = aosoa32_load(p_arr, gbase, 0, lane);
        float n0 = aosoa32_load(n_arr, gbase, 0, lane);
        out_area = static_cast<double>(a0);
        out_manning_n = scaled_roughness(static_cast<double>(n0), manning_scale);
        out_radius = hydraulic_radius_f32(a0, p0);
        return;
    }
    int upper = aosoa32_elev_lookup_hinted(z_arr, gbase, len, lane, elevation, &hints[face]);
    int lo_idx = (upper > 0) ? (upper - 1) : 0;
    float lz = aosoa32_load(z_arr, gbase, lo_idx, lane);
    float la = aosoa32_load(a_arr, gbase, lo_idx, lane);
    float lp = aosoa32_load(p_arr, gbase, lo_idx, lane);
    float ln = aosoa32_load(n_arr, gbase, lo_idx, lane);
    double low_z = static_cast<double>(lz);
    double low_a = static_cast<double>(la);
    double low_r = hydraulic_radius_f32(la, lp);
    if (upper < len) {
        float hz = aosoa32_load(z_arr, gbase, upper, lane);
        float ha = aosoa32_load(a_arr, gbase, upper, lane);
        float hp = aosoa32_load(p_arr, gbase, upper, lane);
        float hn = aosoa32_load(n_arr, gbase, upper, lane);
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

// Exact equivalent of `interior_face_stage` / `bed_limited_face_stage` (`forcing.rs:910-941`).
__device__ __forceinline__ double interior_face_stage_702(double sa,
                                                          double sb,
                                                          double inv_a,
                                                          double inv_b,
                                                          double face_inv) {
    if (sa == sb) {
        return sa;
    }
    double upper, lower, inv_hi, inv_lo;
    if (sa >= sb) {
        upper = sa; lower = sb; inv_hi = inv_a; inv_lo = inv_b;
    } else {
        upper = sb; lower = sa; inv_hi = inv_b; inv_lo = inv_a;
    }
    double bed_diff = inv_hi - inv_lo;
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
    const float* __restrict__ cell_min_elev,
    const double* __restrict__ stage,
    const uint32_t* __restrict__ fhtab_group_base,
    const uint16_t* __restrict__ fhtab_len,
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
    uint8_t* __restrict__ face_type_step) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;

    face_normal_grad[f] = 0.0;
    face_conveyance[f] = 0.0;
    face_corr_conv[f] = 0.0;
    face_bc_val[f] = 0.0;
    face_override_k[f] = -1.0;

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
    double fstage = interior_face_stage_702(sa, sb, inv_a, inv_b, finv);

    double area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_aosoa32(
        f, static_cast<double>(face_length[f]), fstage, manning_scale,
        fhtab_group_base, fhtab_len, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);

    if (radius > min_face_radius_ft) {
        double c = cbrt(radius);
        double r23 = c * c;
        double conv = (area <= 0.0 || manning_n <= 0.0) ? 0.0 : ((r23 / manning_n) * area);
        face_normal_grad[f] = (sb - sa) * face_inv_dist[f];
        face_conveyance[f] = conv;
        face_type_step[f] = FU_GPU_DW_FACE_INTERIOR;
    } else {
        face_type_step[f] = FU_GPU_DW_FACE_CLOSED;
    }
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
    const uint32_t* __restrict__ fhtab_group_base,
    const uint16_t* __restrict__ fhtab_len,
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
    uint8_t* __restrict__ face_type_step) {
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
    eval_face_section_aosoa32(
        f, static_cast<double>(face_length[f]), bc.elevation, manning_scale,
        fhtab_group_base, fhtab_len, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);

    if (radius > min_face_radius_ft) {
        double c = cbrt(radius);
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
    uint8_t* __restrict__ face_type_step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    FuGpuDwFluxBc bc = bcs[idx];
    int f = bc.face;
    face_type_step[f] = FU_GPU_DW_FACE_FLUX;
    face_bc_val[f] = bc.discharge;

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
    const uint32_t* __restrict__ fhtab_group_base,
    const uint16_t* __restrict__ fhtab_len,
    const float* __restrict__ fhtab_z,
    const float* __restrict__ fhtab_a,
    const float* __restrict__ fhtab_p,
    const float* __restrict__ fhtab_n,
    uint8_t* __restrict__ face_seg_hints,
    double* __restrict__ face_bc_val,
    uint8_t* __restrict__ face_type_step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    FuGpuDwNormalDepthBc bc = bcs[idx];
    int f = bc.face;
    int32_t a = face_cell_a[f];
    int32_t b = face_cell_b[f];
    int32_t cell = (a < num_cells) ? a : b;
    double sign = static_cast<double>(face_boundary_sign[f]);

    double area = 0.0, manning_n = 0.0, radius = 0.0;
    eval_face_section_aosoa32(
        f, static_cast<double>(face_length[f]), stage[cell], manning_scale,
        fhtab_group_base, fhtab_len, fhtab_z, fhtab_a, fhtab_p, fhtab_n, face_seg_hints,
        area, manning_n, radius);

    double conv = 0.0;
    if (area > 0.0 && radius > 0.0 && manning_n > 0.0) {
        double c = cbrt(radius);
        conv = ((c * c) / manning_n) * area;
    }
    double discharge = (bc.energy_slope > MINIMUM_NORMAL_SLOPE)
        ? (sign * (conv * bc.energy_slope / sqrt(bc.energy_slope)))
        : 0.0;
    face_type_step[f] = FU_GPU_DW_FACE_FLUX;
    face_bc_val[f] = discharge;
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
    double* __restrict__ face_outer_stage_weight) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num_faces) return;

    uint8_t ftype = face_type_step[f];
    double conv = face_conveyance[f];
    if ((ftype != FU_GPU_DW_FACE_INTERIOR && ftype != FU_GPU_DW_FACE_STAGE) || conv <= 0.0) {
        face_conductance[f] = 0.0;
        face_weight[f] = 0.0;
        face_outer_stage_weight[f] = 0.0;
        return;
    }

    if (ftype == FU_GPU_DW_FACE_STAGE && face_override_k[f] >= 0.0) {
        double k = face_override_k[f];
        face_conductance[f] = k;
        face_weight[f] = implicit_dt * k;
        face_outer_stage_weight[f] = implicit_dt * k;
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
    const uint32_t* __restrict__ chtab_group_base,
    const uint16_t* __restrict__ chtab_len,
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
    double* __restrict__ outer_stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_cells) return;

    double zi = stage[i];
    outer_stage[i] = zi;

    double v_prev = 0.0, a_prev = 0.0;
    eval_cell_storage_aosoa32(
        i, static_cast<double>(cell_surface_area[i]), zi,
        chtab_group_base, chtab_len, chtab_z, chtab_v, cell_seg_hints,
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
//   1. Cell storage (V_i, A_i) via AoSoA-32 HTAB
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
    const uint32_t* __restrict__ chtab_group_base,
    const uint16_t* __restrict__ chtab_len,
    const float* __restrict__ chtab_z,
    const float* __restrict__ chtab_v,
    uint8_t* __restrict__ cell_seg_hints,
    double* __restrict__ upper_values,
    double* __restrict__ rhs,
    DwReduceSummary* __restrict__ block_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double mv = 0.0;
    double rd_val = 0.0;
    int32_t rd_cell = -1;
    double co_val = 0.0;
    int32_t co_cell = -1;
    int32_t nf = 0;

    if (i < num_cells) {
        double zi = stage[i];
        double cell_area = static_cast<double>(cell_surface_area[i]);
        double vol = 0.0, surf = 0.0;
        eval_cell_storage_aosoa32(
            i, cell_area, zi,
            chtab_group_base, chtab_len, chtab_z, chtab_v, cell_seg_hints,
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

        if (!isfinite(zi) || !isfinite(ri)) {
            nf = 1;
        } else {
            mv = fabs(ri);
            if (zi > static_cast<double>(cell_min_elev[i])) {
                double res_area = fmax(surf, residual_area_fraction * cell_area);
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

    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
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

    for (int idx = threadIdx.x; idx < num_blocks; idx += blockDim.x) {
        DwReduceSummary b = block_in[idx];
        if (b.max_vol_res > mv) mv = b.max_vol_res;
        merge_max_cell_dev(rd_val, rd_cell, b.max_res_depth, b.max_res_cell);
        merge_max_cell_dev(co_val, co_cell, b.max_correction, b.max_corr_cell);
        nf |= b.nonfinite_flag;
    }

    __shared__ double s_mv[256];
    __shared__ double s_rdv[256];
    __shared__ int32_t s_rdc[256];
    __shared__ double s_cov[256];
    __shared__ int32_t s_coc[256];
    __shared__ int32_t s_nf[256];

    int tid = threadIdx.x;
    s_mv[tid] = mv;
    s_rdv[tid] = rd_val;
    s_rdc[tid] = rd_cell;
    s_cov[tid] = co_val;
    s_coc[tid] = co_cell;
    s_nf[tid] = nf;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_mv[tid + stride] > s_mv[tid]) s_mv[tid] = s_mv[tid + stride];
            merge_max_cell_dev(s_rdv[tid], s_rdc[tid], s_rdv[tid + stride], s_rdc[tid + stride]);
            merge_max_cell_dev(s_cov[tid], s_coc[tid], s_cov[tid + stride], s_coc[tid + stride]);
            s_nf[tid] |= s_nf[tid + stride];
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
        *final_out = out;
    }
}

__global__ void dw_apply_delta_kernel(int num_cells,
                                      const double* __restrict__ delta,
                                      double* __restrict__ stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_cells) {
        stage[i] += delta[i];
    }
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
        discharge[f] = face_conductance[f] * (__ldg(&stage[cell]) - face_bc_val[f]) * sign;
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

// ============================================================================
// Host Helpers: AoSoA-32 Packing & Strictly-Lower Off-Diagonal CSR
// ============================================================================

struct PackedCellHtab {
    std::vector<uint32_t> group_base;
    std::vector<uint16_t> lengths;
    std::vector<float> elev;
    std::vector<float> vol;
};

static bool pack_cell_htab_aosoa32(int32_t n,
                                   const uint32_t* offsets,
                                   const float* elev,
                                   const float* vol,
                                   PackedCellHtab& out,
                                   std::string* err) {
    int32_t num_groups = (n + 31) / 32;
    out.group_base.resize(static_cast<size_t>(num_groups));
    out.lengths.resize(static_cast<size_t>(n));
    uint64_t total_slices = 0;
    for (int32_t g = 0; g < num_groups; ++g) {
        if (total_slices > UINT32_MAX) {
            set_dw_error(err, "cell HTAB AoSoA-32 slice offset overflow");
            return false;
        }
        out.group_base[static_cast<size_t>(g)] = static_cast<uint32_t>(total_slices);
        uint32_t max_k = 0;
        for (int32_t lane = 0; lane < 32; ++lane) {
            int32_t id = g * 32 + lane;
            if (id >= n) break;
            uint32_t s = offsets[id];
            uint32_t e = offsets[id + 1];
            if (e < s || (e - s) > UINT16_MAX) {
                set_dw_error(err, "invalid cell HTAB curve range");
                return false;
            }
            uint32_t len = e - s;
            out.lengths[static_cast<size_t>(id)] = static_cast<uint16_t>(len);
            if (len > max_k) max_k = len;
        }
        total_slices += max_k;
    }
    size_t total_elems = static_cast<size_t>(total_slices) * 32ULL;
    out.elev.assign(total_elems, 0.0f);
    out.vol.assign(total_elems, 0.0f);
    for (int32_t g = 0; g < num_groups; ++g) {
        size_t base = static_cast<size_t>(out.group_base[static_cast<size_t>(g)]);
        for (int32_t lane = 0; lane < 32; ++lane) {
            int32_t id = g * 32 + lane;
            if (id >= n) break;
            uint32_t s = offsets[id];
            uint32_t e = offsets[id + 1];
            for (uint32_t k = 0; k < e - s; ++k) {
                size_t dst = (base + static_cast<size_t>(k)) * 32ULL + static_cast<size_t>(lane);
                out.elev[dst] = elev[s + k];
                out.vol[dst] = vol[s + k];
            }
        }
    }
    return true;
}

struct PackedFaceHtab {
    std::vector<uint32_t> group_base;
    std::vector<uint16_t> lengths;
    std::vector<float> elev;
    std::vector<float> area;
    std::vector<float> perim;
    std::vector<float> manning_n;
};

static bool pack_face_htab_aosoa32(int32_t nf,
                                   const uint32_t* offsets,
                                   const float* elev,
                                   const float* area,
                                   const float* perim,
                                   const float* manning_n,
                                   PackedFaceHtab& out,
                                   std::string* err) {
    int32_t num_groups = (nf + 31) / 32;
    out.group_base.resize(static_cast<size_t>(num_groups));
    out.lengths.resize(static_cast<size_t>(nf));
    uint64_t total_slices = 0;
    for (int32_t g = 0; g < num_groups; ++g) {
        if (total_slices > UINT32_MAX) {
            set_dw_error(err, "face HTAB AoSoA-32 slice offset overflow");
            return false;
        }
        out.group_base[static_cast<size_t>(g)] = static_cast<uint32_t>(total_slices);
        uint32_t max_k = 0;
        for (int32_t lane = 0; lane < 32; ++lane) {
            int32_t id = g * 32 + lane;
            if (id >= nf) break;
            uint32_t s = offsets[id];
            uint32_t e = offsets[id + 1];
            if (e < s || (e - s) > UINT16_MAX) {
                set_dw_error(err, "invalid face HTAB curve range");
                return false;
            }
            uint32_t len = e - s;
            out.lengths[static_cast<size_t>(id)] = static_cast<uint16_t>(len);
            if (len > max_k) max_k = len;
        }
        total_slices += max_k;
    }
    size_t total_elems = static_cast<size_t>(total_slices) * 32ULL;
    out.elev.assign(total_elems, 0.0f);
    out.area.assign(total_elems, 0.0f);
    out.perim.assign(total_elems, 0.0f);
    out.manning_n.assign(total_elems, 0.0f);
    for (int32_t g = 0; g < num_groups; ++g) {
        size_t base = static_cast<size_t>(out.group_base[static_cast<size_t>(g)]);
        for (int32_t lane = 0; lane < 32; ++lane) {
            int32_t id = g * 32 + lane;
            if (id >= nf) break;
            uint32_t s = offsets[id];
            uint32_t e = offsets[id + 1];
            for (uint32_t k = 0; k < e - s; ++k) {
                size_t dst = (base + static_cast<size_t>(k)) * 32ULL + static_cast<size_t>(lane);
                out.elev[dst] = elev[s + k];
                out.area[dst] = area[s + k];
                out.perim[dst] = perim[s + k];
                out.manning_n[dst] = manning_n[s + k];
            }
        }
    }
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

} // namespace

struct FuGpuDwHandle {
    FuGpuDwConfig cfg{};
    std::string last_error;

    int32_t num_cells = 0;
    int32_t num_faces = 0;
    int32_t upper_nnz = 0;
    int32_t num_reduce_blocks = 0;
    uint64_t dw_vram_bytes = 0;

    FuGpuAgmgHandle* agmg = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_forcing_start = nullptr;
    cudaEvent_t ev_assemble_start = nullptr;
    cudaEvent_t ev_assemble_end = nullptr;
    cudaEvent_t ev_rows_start = nullptr;
    cudaEvent_t ev_rows_end = nullptr;
    cudaEvent_t ev_finish_start = nullptr;
    cudaEvent_t ev_finish_end = nullptr;

    // Static cell geometry
    float* d_cell_min_elev = nullptr;
    float* d_cell_surface_area = nullptr;

    // Static upper + lower CSR patterns
    int32_t* d_upper_row_ptr = nullptr;
    int32_t* d_upper_col_idx = nullptr;
    int32_t* d_lower_row_ptr = nullptr;
    int32_t* d_lower_col_idx = nullptr;
    int32_t* d_lower_val_slot = nullptr;

    // Static face geometry
    int32_t* d_face_cell_a = nullptr;
    int32_t* d_face_cell_b = nullptr;
    float* d_face_length = nullptr;
    float* d_face_min_elev = nullptr;
    double* d_face_inv_dist = nullptr;
    int32_t* d_face_upper_slot = nullptr;
    uint8_t* d_face_is_boundary = nullptr;
    int8_t* d_face_boundary_sign = nullptr;

    // Static cell-face CSR adjacency
    uint32_t* d_cell_face_offsets = nullptr;
    uint32_t* d_cell_face_entries = nullptr;

    // Static dw_gradient CSR stencil
    int32_t* d_grad_row_ptr = nullptr;
    int32_t* d_grad_nbr_face = nullptr;
    double* d_grad_weight = nullptr;

    // Warp-coalesced AoSoA-32 cell volume HTAB + u8 hints
    uint32_t* d_chtab_group_base = nullptr;
    uint16_t* d_chtab_len = nullptr;
    float* d_chtab_z = nullptr;
    float* d_chtab_v = nullptr;
    uint8_t* d_cell_seg_hints = nullptr;

    // Warp-coalesced AoSoA-32 face hydraulics HTAB + u8 hints
    uint32_t* d_fhtab_group_base = nullptr;
    uint16_t* d_fhtab_len = nullptr;
    float* d_fhtab_z = nullptr;
    float* d_fhtab_a = nullptr;
    float* d_fhtab_p = nullptr;
    float* d_fhtab_n = nullptr;
    uint8_t* d_face_seg_hints = nullptr;

    // Persistent state & per-step working buffers (100% VRAM resident)
    double* d_stage = nullptr;
    double* d_outer_stage = nullptr;
    double* d_discharge = nullptr;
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
    double* d_face_conductance = nullptr;
    double* d_face_weight = nullptr;
    double* d_face_outer_stage_weight = nullptr;
    double* d_face_bc_val = nullptr;
    double* d_face_override_k = nullptr;
    uint8_t* d_face_type_step = nullptr;

    // Reduction buffers + tiny pinned host summary (48 B)
    DwReduceSummary* d_block_reduce = nullptr;
    DwReduceSummary* d_final_reduce = nullptr;
    DwReduceSummary* h_summary_pinned = nullptr;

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

    void free_all() {
        if (agmg) {
            fu_gpu_agmg_destroy(agmg);
            agmg = nullptr;
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(d_cell_min_elev);
        cf(d_cell_surface_area);
        cf(d_upper_row_ptr);
        cf(d_upper_col_idx);
        cf(d_lower_row_ptr);
        cf(d_lower_col_idx);
        cf(d_lower_val_slot);
        cf(d_face_cell_a);
        cf(d_face_cell_b);
        cf(d_face_length);
        cf(d_face_min_elev);
        cf(d_face_inv_dist);
        cf(d_face_upper_slot);
        cf(d_face_is_boundary);
        cf(d_face_boundary_sign);
        cf(d_cell_face_offsets);
        cf(d_cell_face_entries);
        cf(d_grad_row_ptr);
        cf(d_grad_nbr_face);
        cf(d_grad_weight);
        cf(d_chtab_group_base);
        cf(d_chtab_len);
        cf(d_chtab_z);
        cf(d_chtab_v);
        cf(d_cell_seg_hints);
        cf(d_fhtab_group_base);
        cf(d_fhtab_len);
        cf(d_fhtab_z);
        cf(d_fhtab_a);
        cf(d_fhtab_p);
        cf(d_fhtab_n);
        cf(d_face_seg_hints);
        cf(d_stage);
        cf(d_outer_stage);
        cf(d_discharge);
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
        cf(d_face_conductance);
        cf(d_face_weight);
        cf(d_face_outer_stage_weight);
        cf(d_face_bc_val);
        cf(d_face_override_k);
        cf(d_face_type_step);
        cf(d_block_reduce);
        cf(d_final_reduce);
        cfh(h_summary_pinned);
        cf(d_stage_bc);
        cfh(h_stage_bc_pinned);
        cf(d_flux_bc);
        cfh(h_flux_bc_pinned);
        cf(d_nd_bc);
        cfh(h_nd_bc_pinned);
        cf(d_source_rates);
        cfh(h_source_rates_pinned);

        auto de = [](cudaEvent_t& e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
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

    ~FuGpuDwHandle() { free_all(); }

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

    int32_t ensure_source_buf() {
        if (d_source_rates) return FU_GPU_AGMG_OK;
        size_t bytes = static_cast<size_t>(num_cells) * sizeof(double);
        DW_CUDA_TRY(&last_error, cudaMalloc(&d_source_rates, bytes));
        DW_CUDA_TRY(&last_error, cudaMallocHost(&h_source_rates_pinned, bytes));
        dw_vram_bytes += bytes;
        return FU_GPU_AGMG_OK;
    }
};

// ============================================================================
// C ABI Exports (`fu_gpu_dw_*`)
// ============================================================================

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
        !mesh->face_min_elev || !mesh->face_inv_dist || !mesh->face_upper_slot ||
        !mesh->face_is_boundary || !mesh->face_boundary_sign ||
        !mesh->cell_face_offsets || !mesh->cell_face_entries ||
        !mesh->grad_row_ptr || !mesh->cell_htab_offsets || !mesh->face_htab_offsets) {
        set_dw_error(nullptr, "fu_gpu_dw_create: required mesh pointer is null");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_dw_error(nullptr, err == cudaSuccess ? "no CUDA-capable GPU detected"
                                                 : std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    int dev_id = cfg->agmg.device_id;
    if (dev_id < 0 || dev_id >= count) {
        set_dw_error(nullptr, "fu_gpu_dw_create: invalid CUDA device_id");
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    DW_CUDA_TRY(nullptr, cudaSetDevice(dev_id));

    const int32_t n = mesh->num_cells;
    const int32_t nf = mesh->num_faces;
    const int32_t u_nnz = mesh->upper_nnz;
    const uint32_t cf_nnz = mesh->cell_face_offsets[n];
    const int32_t grad_nnz = mesh->grad_row_ptr[nf];

    // 1. Pack cell & face HTABs into warp-coalesced AoSoA-32 on host.
    PackedCellHtab packed_cell;
    if (!pack_cell_htab_aosoa32(n, mesh->cell_htab_offsets, mesh->cell_htab_elev,
                                mesh->cell_htab_vol, packed_cell, nullptr)) {
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    PackedFaceHtab packed_face;
    if (!pack_face_htab_aosoa32(nf, mesh->face_htab_offsets, mesh->face_htab_elev,
                                mesh->face_htab_area, mesh->face_htab_perim,
                                mesh->face_htab_manning_n, packed_face, nullptr)) {
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }

    // 2. Build strictly-lower off-diagonal CSR for atomic-free symmetric P*z on GPU.
    std::vector<int32_t> l_row_ptr, l_col_idx, l_val_slot;
    build_lower_off_diag(n, mesh->upper_row_ptr, mesh->upper_col_idx,
                         l_row_ptr, l_col_idx, l_val_slot);
    const int32_t l_nnz = l_row_ptr[static_cast<size_t>(n)];
    const int32_t reduce_blocks = (n + 255) / 256;

    // 3. Pre-allocation MemoryBudget VRAM accounting (DW engine + embedded AGMG estimate).
    uint64_t dw_bytes = 0;
    dw_bytes += static_cast<uint64_t>(n) * (4 + 4 + 1 + 8 * 9); // cell geom + hints + state/work vectors
    dw_bytes += (static_cast<uint64_t>(n) + 1) * (4 + 4 + 4);   // upper/lower/cell_face row_ptr
    dw_bytes += static_cast<uint64_t>(u_nnz) * (4 + 8);         // upper col_idx + values
    dw_bytes += static_cast<uint64_t>(l_nnz) * (4 + 4);         // lower col_idx + val_slot
    dw_bytes += static_cast<uint64_t>(cf_nnz) * 4;              // cell_face_entries
    dw_bytes += static_cast<uint64_t>(nf) * (4 + 4 + 4 + 4 + 8 + 4 + 1 + 1 + 1 + 1 + 8 * 9); // face geom + work
    dw_bytes += (static_cast<uint64_t>(nf) + 1) * 4 + static_cast<uint64_t>(grad_nnz) * (4 + 8);
    dw_bytes += static_cast<uint64_t>(packed_cell.group_base.size()) * 4 +
                static_cast<uint64_t>(n) * 2 +
                static_cast<uint64_t>(packed_cell.elev.size()) * 4 * 2;
    dw_bytes += static_cast<uint64_t>(packed_face.group_base.size()) * 4 +
                static_cast<uint64_t>(nf) * 2 +
                static_cast<uint64_t>(packed_face.elev.size()) * 4 * 4;
    dw_bytes += static_cast<uint64_t>(reduce_blocks + 1) * sizeof(DwReduceSummary);

    uint64_t agmg_est = fu_agmg_internal::estimate_vram_bytes(n, u_nnz);
    uint64_t total_est = dw_bytes + agmg_est;
    if (cfg->agmg.max_vram_bytes > 0 && total_est > cfg->agmg.max_vram_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "VRAM memory budget exceeded for DW engine: estimated %.1f MiB "
                      "(DW %.1f + AGMG %.1f) > configured cap %.1f MiB",
                      static_cast<double>(total_est) / (1024.0 * 1024.0),
                      static_cast<double>(dw_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(agmg_est) / (1024.0 * 1024.0),
                      static_cast<double>(cfg->agmg.max_vram_bytes) / (1024.0 * 1024.0));
        set_dw_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }
    size_t free_vram = 0, total_vram = 0;
    DW_CUDA_TRY(nullptr, cudaMemGetInfo(&free_vram, &total_vram));
    if (total_est > free_vram) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "insufficient free VRAM for DW engine: estimated %.1f MiB > free %.1f MiB",
                      static_cast<double>(total_est) / (1024.0 * 1024.0),
                      static_cast<double>(free_vram) / (1024.0 * 1024.0));
        set_dw_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }

    // 4. Create handle and embedded AGMG handle sharing the exact same CUDA stream.
    FuGpuDwHandle* h = new FuGpuDwHandle();
    h->cfg = *cfg;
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
    h->num_faces = nf;
    h->upper_nnz = u_nnz;
    h->num_reduce_blocks = reduce_blocks;
    h->dw_vram_bytes = dw_bytes;

    FuGpuAgmgConfig agmg_cfg = cfg->agmg;
    if (agmg_cfg.max_vram_bytes > dw_bytes) {
        agmg_cfg.max_vram_bytes -= dw_bytes;
    }
    int32_t rc = fu_gpu_agmg_create(&agmg_cfg, &h->agmg);
    if (rc != FU_GPU_AGMG_OK) {
        set_dw_error(nullptr, fu_gpu_agmg_last_error(nullptr));
        delete h;
        return rc;
    }
    rc = fu_gpu_agmg_analyze(h->agmg, n, mesh->upper_row_ptr, mesh->upper_col_idx);
    if (rc != FU_GPU_AGMG_OK) {
        set_dw_error(nullptr, fu_gpu_agmg_last_error(h->agmg));
        delete h;
        return rc;
    }

    auto alloc_upload = [&](auto** d_ptr, const auto* src, size_t count_elems) -> int32_t {
        size_t elem_size = sizeof(**d_ptr);
        size_t alloc_n = std::max<size_t>(count_elems, 1);
        DW_CUDA_TRY(&h->last_error, cudaMalloc(d_ptr, alloc_n * elem_size));
        if (count_elems > 0 && src != nullptr) {
            DW_CUDA_TRY(&h->last_error, cudaMemcpy(*d_ptr, src, count_elems * elem_size, cudaMemcpyHostToDevice));
        } else {
            DW_CUDA_TRY(&h->last_error, cudaMemset(*d_ptr, 0, alloc_n * elem_size));
        }
        return FU_GPU_AGMG_OK;
    };
    auto alloc_zero = [&](auto** d_ptr, size_t count_elems) -> int32_t {
        size_t elem_size = sizeof(**d_ptr);
        size_t alloc_n = std::max<size_t>(count_elems, 1);
        DW_CUDA_TRY(&h->last_error, cudaMalloc(d_ptr, alloc_n * elem_size));
        DW_CUDA_TRY(&h->last_error, cudaMemset(*d_ptr, 0, alloc_n * elem_size));
        return FU_GPU_AGMG_OK;
    };

    auto fail_cleanup = [&](int32_t code) -> int32_t {
        set_dw_error(nullptr, h->last_error);
        delete h;
        return code;
    };

    if (cudaStreamCreate(&h->stream) != cudaSuccess) {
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

    // Upload static mesh, CSRs, gradients, AoSoA-32 HTABs, and initial stage ONCE.
    if ((rc = alloc_upload(&h->d_cell_min_elev, mesh->cell_min_elev, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_cell_surface_area, mesh->cell_surface_area, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_stage, mesh->initial_stage, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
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
        (rc = alloc_upload(&h->d_face_upper_slot, mesh->face_upper_slot, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_is_boundary, mesh->face_is_boundary, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_face_boundary_sign, mesh->face_boundary_sign, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_cell_face_offsets, mesh->cell_face_offsets, static_cast<size_t>(n) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_cell_face_entries, mesh->cell_face_entries, static_cast<size_t>(cf_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_row_ptr, mesh->grad_row_ptr, static_cast<size_t>(nf) + 1)) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_nbr_face, mesh->grad_nbr_face, static_cast<size_t>(grad_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_grad_weight, mesh->grad_weight, static_cast<size_t>(grad_nnz))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_group_base, packed_cell.group_base.data(), packed_cell.group_base.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_len, packed_cell.lengths.data(), packed_cell.lengths.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_z, packed_cell.elev.data(), packed_cell.elev.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_chtab_v, packed_cell.vol.data(), packed_cell.vol.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_cell_seg_hints, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_group_base, packed_face.group_base.data(), packed_face.group_base.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_len, packed_face.lengths.data(), packed_face.lengths.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_z, packed_face.elev.data(), packed_face.elev.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_a, packed_face.area.data(), packed_face.area.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_p, packed_face.perim.data(), packed_face.perim.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_upload(&h->d_fhtab_n, packed_face.manning_n.data(), packed_face.manning_n.size())) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_face_seg_hints, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_outer_stage, static_cast<size_t>(n))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_discharge, static_cast<size_t>(nf))) != FU_GPU_AGMG_OK ||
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
        (rc = alloc_zero(&h->d_block_reduce, static_cast<size_t>(reduce_blocks))) != FU_GPU_AGMG_OK ||
        (rc = alloc_zero(&h->d_final_reduce, 1)) != FU_GPU_AGMG_OK) {
        return fail_cleanup(rc);
    }

    if (cudaMallocHost(&h->h_summary_pinned, sizeof(DwReduceSummary)) != cudaSuccess) {
        return fail_cleanup(dw_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost(summary)", __LINE__));
    }

    *out = h;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_step(FuGpuDwHandle* h,
                                       const FuGpuDwStepInput* in,
                                       FuGpuDwStepOutput* out) {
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

    DW_CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.agmg.device_id));

    const int32_t n = h->num_cells;
    const int32_t nf = h->num_faces;
    const int blk = 256;
    const int grd_cells = (n + blk - 1) / blk;
    const int grd_faces = (nf + blk - 1) / blk;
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

    // ------------------------------------------------------------------------
    // Phase 1: Exact 7.0.2 Face Forcing in VRAM
    // ------------------------------------------------------------------------
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_forcing_start, h->stream));
    dw_forcing_stage1_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, h->cfg.manning_scale, h->cfg.min_face_radius_ft,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_length, h->d_face_min_elev,
        h->d_face_inv_dist, h->d_face_is_boundary, h->d_cell_min_elev, h->d_stage,
        h->d_fhtab_group_base, h->d_fhtab_len, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
        h->d_face_seg_hints, h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv,
        h->d_face_bc_val, h->d_face_override_k, h->d_face_type_step);

    if (in->num_stage_faces > 0) {
        int g = (in->num_stage_faces + blk - 1) / blk;
        dw_apply_stage_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_stage_faces, n, h->cfg.manning_scale, h->cfg.min_face_radius_ft,
            h->d_stage_bc, h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign,
            h->d_face_length, h->d_face_inv_dist, h->d_stage,
            h->d_fhtab_group_base, h->d_fhtab_len, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
            h->d_face_seg_hints, h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv,
            h->d_face_bc_val, h->d_face_override_k, h->d_face_type_step);
    }
    if (in->num_flux_faces > 0) {
        int g = (in->num_flux_faces + blk - 1) / blk;
        dw_apply_flux_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_flux_faces, n, h->d_flux_bc,
            h->d_face_cell_a, h->d_face_cell_b, h->d_face_min_elev, h->d_face_inv_dist, h->d_stage,
            h->d_face_normal_grad, h->d_face_bc_val, h->d_face_type_step);
    }
    if (in->num_normal_depth_faces > 0) {
        int g = (in->num_normal_depth_faces + blk - 1) / blk;
        dw_apply_nd_bc_kernel<<<g, blk, 0, h->stream>>>(
            in->num_normal_depth_faces, n, h->cfg.manning_scale, h->d_nd_bc,
            h->d_face_cell_a, h->d_face_cell_b, h->d_face_boundary_sign, h->d_face_length, h->d_stage,
            h->d_fhtab_group_base, h->d_fhtab_len, h->d_fhtab_z, h->d_fhtab_a, h->d_fhtab_p, h->d_fhtab_n,
            h->d_face_seg_hints, h->d_face_bc_val, h->d_face_type_step);
    }

    dw_forcing_stage2_kernel<<<grd_faces, blk, 0, h->stream>>>(
        nf, implicit_dt, h->cfg.gradient_root_floor,
        h->d_face_inv_dist, h->d_grad_row_ptr, h->d_grad_nbr_face, h->d_grad_weight,
        h->d_face_normal_grad, h->d_face_conveyance, h->d_face_corr_conv, h->d_face_override_k,
        h->d_face_type_step, h->d_face_conductance, h->d_face_weight, h->d_face_outer_stage_weight);

    // ------------------------------------------------------------------------
    // Phase 2: Atomic-Free Cell-Row Matrix & Target Assembly in VRAM
    // ------------------------------------------------------------------------
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_assemble_start, h->stream));
    dw_assemble_kernel<<<grd_cells, blk, 0, h->stream>>>(
        n, dt, explicit_dt, h->d_cell_surface_area, h->d_upper_row_ptr,
        h->d_cell_face_offsets, h->d_cell_face_entries,
        h->d_face_cell_a, h->d_face_cell_b, h->d_face_upper_slot,
        h->d_face_type_step, h->d_face_weight, h->d_face_outer_stage_weight,
        h->d_face_conductance, h->d_face_bc_val, h->d_stage, d_src_ptr,
        h->d_chtab_group_base, h->d_chtab_len, h->d_chtab_z, h->d_chtab_v, h->d_cell_seg_hints,
        h->d_upper_values, h->d_conductance_sum, h->d_target,
        h->d_stage_pdiag_iter1, h->d_stage_pdiag_outer,
        h->d_stage_tgt_iter1, h->d_stage_tgt_outer, h->d_outer_stage);
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_assemble_end, h->stream));

    // ------------------------------------------------------------------------
    // Phase 3 & 4: Casulli Inner Volume-Balance Newton Loop (100% in VRAM)
    // ------------------------------------------------------------------------
    int32_t outer_iterations = 1;
    int32_t inner_iterations = 0;
    int32_t iterations = 0;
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

    while (true) {
        DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_rows_start, h->stream));
        dw_rows_spmv_reduce_kernel<<<grd_cells, blk, 0, h->stream>>>(
            n, (outer_iterations > 1) ? 1 : 0, h->cfg.residual_area_fraction,
            h->d_cell_min_elev, h->d_cell_surface_area,
            h->d_upper_row_ptr, h->d_upper_col_idx,
            h->d_lower_row_ptr, h->d_lower_col_idx, h->d_lower_val_slot,
            h->d_conductance_sum, h->d_target,
            h->d_stage_pdiag_iter1, h->d_stage_pdiag_outer,
            h->d_stage_tgt_iter1, h->d_stage_tgt_outer,
            h->d_stage, h->d_outer_stage,
            h->d_chtab_group_base, h->d_chtab_len, h->d_chtab_z, h->d_chtab_v, h->d_cell_seg_hints,
            h->d_upper_values, h->d_rhs, h->d_block_reduce);
        dw_reduce_finalize_kernel<<<1, blk, 0, h->stream>>>(
            h->num_reduce_blocks, h->d_block_reduce, h->d_final_reduce);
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

        if (accepted_before ||
            ((inner_iterations > 0 || summary.max_vol_res == 0.0) &&
             summary.max_res_depth < in->volume_tolerance)) {
            if (summary.max_correction < in->stage_tolerance ||
                outer_iterations == in->max_iterations) {
                step_converged = (summary.max_correction < in->stage_tolerance);
                break;
            }
            DW_CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_outer_stage, h->d_stage,
                                                        static_cast<size_t>(n) * sizeof(double),
                                                        cudaMemcpyDeviceToDevice, h->stream));
            outer_iterations += 1;
            inner_iterations = 0;
            continue;
        }

        if (inner_iterations == in->max_iterations) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "VRAM DW volume balance did not converge: max_vol_res=%.3e ft^3, "
                          "res_depth=%.3e ft (cell %d), max_corr=%.3e ft",
                          summary.max_vol_res, summary.max_res_depth, summary.max_res_cell,
                          summary.max_correction);
            set_dw_error(&h->last_error, buf);
            return FU_GPU_AGMG_ERR_NOT_CONVERGED;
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
            step_refresh_kind = iter_ref_kind;
            step_matrix_refreshed = true;
        } else {
            int32_t rc = fu_agmg_internal::refresh_diag_from_upper_device(
                h->agmg, h->d_upper_values, h->d_upper_row_ptr, iter_ref_kind, this_ref_ms);
            if (rc != FU_GPU_AGMG_OK) {
                set_dw_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            if (iter_ref_kind == 0) {
                step_refresh_kind = 0;
            }
        }
        refresh_ms += this_ref_ms;

        // Solve A * delta = rhs 100% in VRAM via embedded AGMG.
        int32_t krylov_it = 0, used_k = 0;
        bool lin_conv = false;
        double this_solve_ms = 0.0, extra_rebuild_ms = 0.0;
        int32_t rc = fu_agmg_internal::solve_device(
            h->agmg, h->d_rhs, h->d_upper_values, nullptr,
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

        // Apply delta in VRAM: stage[i] += agmg->d_x[i].
        const double* d_delta = fu_agmg_internal::get_solution_device_ptr(h->agmg);
        dw_apply_delta_kernel<<<grd_cells, blk, 0, h->stream>>>(n, d_delta, h->d_stage);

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
        h->d_stage, h->d_discharge);
    dw_clamp_stage_kernel<<<grd_cells, blk, 0, h->stream>>>(
        n, h->d_cell_min_elev, h->d_stage);
    DW_CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_finish_end, h->stream));
    DW_CUDA_TRY(&h->last_error, cudaEventSynchronize(h->ev_finish_end));
    float finish_ms_f = 0.0f;
    DW_CUDA_TRY(&h->last_error, cudaEventElapsedTime(&finish_ms_f, h->ev_finish_start, h->ev_finish_end));
    finish_ms = static_cast<double>(finish_ms_f);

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
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_dw_read_state(FuGpuDwHandle* h,
                                             double* out_stage,
                                             double* out_discharge) {
    if (!h) {
        set_dw_error(nullptr, "fu_gpu_dw_read_state: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    DW_CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.agmg.device_id));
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

FU_GPU_AGMG_API void fu_gpu_dw_destroy(FuGpuDwHandle* h) {
    delete h;
}

FU_GPU_AGMG_API const char* fu_gpu_dw_last_error(const FuGpuDwHandle* h) {
    if (h && !h->last_error.empty()) {
        return h->last_error.c_str();
    }
    return g_dw_last_error.c_str();
}

} // extern "C"
