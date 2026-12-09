/*
 * MIT License — Fast-Unsteady Zero-Dependency CUDA Multi-Level AGMG-FCG C ABI
 *
 * Versioned C ABI for dynamically loaded CUDA 12.x SPD linear solver plugin
 * (`libfast_unsteady_gpu_agmg.so` / `fast_unsteady_gpu_agmg.dll`).
 *
 * Accepts 0-based upper-triangle CSR directly from `fast_unsteady_linalg::CsrPattern`
 * (diagonal stored first in every row, followed by strictly increasing upper column indices).
 */

#ifndef FAST_UNSTEADY_GPU_AGMG_PLUGIN_H
#define FAST_UNSTEADY_GPU_AGMG_PLUGIN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(FU_GPU_AGMG_EXPORTS)
#    define FU_GPU_AGMG_API __declspec(dllexport)
#  else
#    define FU_GPU_AGMG_API __declspec(dllimport)
#  endif
#else
#  define FU_GPU_AGMG_API __attribute__((visibility("default")))
#endif

#define FU_GPU_AGMG_ABI_VERSION 1u

/* Status codes returned by C ABI functions */
#define FU_GPU_AGMG_OK                  0
#define FU_GPU_AGMG_ERR_INVALID_ARG    -1
#define FU_GPU_AGMG_ERR_ABI_MISMATCH   -2
#define FU_GPU_AGMG_ERR_NO_DEVICE      -3
#define FU_GPU_AGMG_ERR_BUDGET_EXCEEDED -4
#define FU_GPU_AGMG_ERR_CUDA           -5
#define FU_GPU_AGMG_ERR_PATTERN        -6
#define FU_GPU_AGMG_ERR_NOT_CONVERGED  -7
#define FU_GPU_AGMG_ERR_OUT_OF_ORDER   -8
#define FU_GPU_AGMG_ERR_ZERO_PIVOT     -9

/* Cycle modes */
#define FU_GPU_AGMG_CYCLE_ADAPTIVE     0 /* V-cycle PCG -> K-top2 + cheb4k3 FCG(1) fallback */
#define FU_GPU_AGMG_CYCLE_V_PCG        1 /* Always V-cycle + cheb2 + PCG */
#define FU_GPU_AGMG_CYCLE_KTOP2_FCG1   2 /* Always K-top2 (0x6) + cheb4k3 + FCG(1) */

/* Precision modes */
#define FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL 0 /* Row-normalized FP32 smoothers, FP64 residuals/Krylov */
#define FU_GPU_AGMG_PREC_FP64            1 /* Pure FP64 everywhere */
/* Opt-in: BF16 edge weights and row masses in the outer smoothers, FP32 smoother vectors,
 * FP64 residuals/Krylov. Also selected when a handle is created with
 * FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL and the environment has FAST_UNSTEADY_GPU_AMG_BF16=1. */
#define FU_GPU_AGMG_PREC_MP_T6_BF16      2

typedef struct FuGpuAgmgHandle FuGpuAgmgHandle;

typedef struct FuGpuAgmgDeviceInfo {
    uint32_t abi_version;
    int32_t device_id;
    int32_t sm_major;
    int32_t sm_minor;
    int32_t multiprocessor_count;
    int32_t unified_memory;
    int32_t native_f64;
    int32_t _pad0;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    double peak_bandwidth_gb_s;
    char name[256];
} FuGpuAgmgDeviceInfo;

typedef struct FuGpuAgmgConfig {
    uint32_t abi_version;
    int32_t device_id;
    uint64_t max_vram_bytes;        /* 0 = no explicit cap beyond device free memory */
    double tol;                     /* Relative residual tolerance ||r||_2 / ||b||_2 (default 1e-9) */
    int32_t max_iters;              /* Maximum outer Krylov iterations (default 100) */
    int32_t cycle_mode;             /* FU_GPU_AGMG_CYCLE_* */
    int32_t precision_mode;         /* FU_GPU_AGMG_PREC_* */
    int32_t adaptive_switch_iters;  /* V-cycle iters before switching to K-top2 (default 16) */
    int32_t use_cuda_graph;         /* 1 = capture CUDA graphs for preconditioner cycles */
    int32_t coarsest_max;           /* Direct dense Cholesky cutoff dimension (default 64) */
    int32_t fuse_threshold;         /* Single-block coarse sub-cycle cutoff (default 512) */
    int32_t freeze_steps;           /* Timesteps to reuse frozen P via GPU Galerkin refresh (0 = disable, <0 = default 20) */
    double beta;                    /* Notay strong negative coupling threshold (default 0.25) */
    double mu_max;                  /* Napov-Notay 2x2 quality bound (default 4.0) */
} FuGpuAgmgConfig;

typedef struct FuGpuAgmgSolveInfo {
    int32_t converged;              /* 1 if converged to tol, 0 otherwise */
    int32_t iters;                  /* Total Krylov iterations executed */
    int32_t num_levels;             /* Multi-level AGMG hierarchy depth */
    int32_t used_diag_refresh;      /* 0 = full rebuild, 1 = O(N) GPU diag refresh, 2 = bitwise skip, 3 = O(N) GPU Galerkin refresh */
    int32_t used_k_cycle;           /* 0 = V-cycle PCG, 1 = K-top2 + cheb4k3 FCG(1) */
    int32_t galerkin_refreshes;     /* Cumulative O(N) in-VRAM GPU Galerkin refreshes on this handle */
    uint64_t vram_used_bytes;       /* GPU VRAM allocated by this handle */
    double rel_residual;            /* True ||b - A x||_2 / ||b||_2 */
    double setup_ms;                /* Host setup+upload or GPU diag-refresh wall time (ms) */
    double solve_ms;                /* GPU Krylov solve time (ms) */
    double operator_complexity;     /* C_op = sum(nnz_l) / nnz_0 */
} FuGpuAgmgSolveInfo;

/* Probe CUDA device 0 (or out->device_id if pre-populated >= 0) and report capabilities. */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_probe(FuGpuAgmgDeviceInfo *out);

/* Create a new solver handle with the given configuration. */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_create(const FuGpuAgmgConfig *cfg, FuGpuAgmgHandle **out);

/* Register and validate a 0-based upper-triangle CSR sparsity pattern (diagonal first per row). */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_analyze(FuGpuAgmgHandle *h,
                                            int32_t n,
                                            const int32_t *row_ptr,
                                            const int32_t *col_idx);

/*
 * Factor (or refresh) and solve A x = rhs using upper-triangle values matching the analyzed pattern.
 * Automatically detects bitwise-identical off-diagonals for O(N) in-VRAM coarse-diagonal refresh
 * (or full skip when all values are bitwise equal).
 */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_factor_solve(FuGpuAgmgHandle *h,
                                                 const double *upper_values,
                                                 const double *rhs,
                                                 double *sol,
                                                 FuGpuAgmgSolveInfo *info);

/* Release all GPU and host resources held by the handle. Safe to call with NULL. */
FU_GPU_AGMG_API void fu_gpu_agmg_destroy(FuGpuAgmgHandle *h);

/* Return a NUL-terminated error message for the last failed operation on `h` (or global if NULL). */
FU_GPU_AGMG_API const char *fu_gpu_agmg_last_error(const FuGpuAgmgHandle *h);

/* ============================================================================
 * Full VRAM-Resident 2D Diffusion Wave Engine C ABI (`fu_gpu_dw_*`)
 * ============================================================================ */

#define FU_GPU_DW_ABI_VERSION 1u

/* Face step term kinds */
#define FU_GPU_DW_FACE_CLOSED   0u
#define FU_GPU_DW_FACE_INTERIOR 1u
#define FU_GPU_DW_FACE_STAGE    2u
#define FU_GPU_DW_FACE_FLUX     3u

typedef struct FuGpuDwHandle FuGpuDwHandle;

typedef struct FuGpuDwStageBc {
    int32_t face;
    int32_t _pad0;
    double elevation;
    /* < 0.0: compute conductance from face HTAB + dw_gradient (exact 7.0.2).
     * >= 0.0: use prescribed conductance directly (unit/synthetic tests). */
    double override_conductance;
} FuGpuDwStageBc;

typedef struct FuGpuDwFluxBc {
    int32_t face;
    int32_t _pad0;
    double discharge;
    /* Flow-line distributed stage (for normal_gradient ghost cell when > face_invert).
     * Pass NaN or <= -1e300 when absent. */
    double face_stage;
} FuGpuDwFluxBc;

typedef struct FuGpuDwNormalDepthBc {
    int32_t face;
    int32_t _pad0;
    double energy_slope;
} FuGpuDwNormalDepthBc;

typedef struct FuGpuDwMeshDesc {
    uint32_t abi_version;
    int32_t num_cells;              /* Physical cell count N */
    int32_t num_faces;              /* Total face count F */
    int32_t upper_nnz;              /* Upper-triangle CSR nnz (diagonal first per row) */

    /* Cell geometry (length num_cells) */
    const float *cell_min_elev;
    const float *cell_surface_area;
    const double *initial_stage;

    /* Upper-triangle SPD CSR pattern (length num_cells+1, upper_nnz) */
    const int32_t *upper_row_ptr;
    const int32_t *upper_col_idx;

    /* Face geometry (length num_faces) */
    const int32_t *face_cell_a;      /* [0..num_cells) or ghost >= num_cells */
    const int32_t *face_cell_b;
    const float *face_length;
    const float *face_min_elev;
    const double *face_inv_dist;
    const int32_t *face_upper_slot;  /* Upper CSR slot for interior faces, -1 for boundary */
    const uint8_t *face_is_boundary; /* 0 = interior, 1 = boundary */
    const int8_t *face_boundary_sign;/* +1 if cell_a is physical, -1 if cell_b is physical, 0 if interior */
    const uint8_t *face_type;        /* Static face classification (0 = interior, 1 = boundary) */

    /* Cell-face CSR adjacency (length num_cells+1, cell_face_offsets[num_cells]) */
    const uint32_t *cell_face_offsets;
    /* Packed u32: low 31 bits = face index, bit 31 = 1 if orientation == -1 else 0 */
    const uint32_t *cell_face_entries;

    /* Flat CSR dw_gradient tangential stencil per face (length num_faces+1, grad_row_ptr[num_faces]) */
    const int32_t *grad_row_ptr;
    const int32_t *grad_nbr_face;
    const double *grad_weight;

    /* Cell volume HTAB CSR (length num_cells+1, cell_htab_offsets[num_cells])
     * Converted internally into warp-coalesced AoSoA-32 in VRAM. */
    const uint32_t *cell_htab_offsets;
    const float *cell_htab_elev;
    const float *cell_htab_vol;

    /* Face hydraulics HTAB CSR (length num_faces+1, face_htab_offsets[num_faces])
     * Converted internally into warp-coalesced AoSoA-32 in VRAM. */
    const uint32_t *face_htab_offsets;
    const float *face_htab_elev;
    const float *face_htab_area;
    const float *face_htab_perim;
    const float *face_htab_manning_n;
} FuGpuDwMeshDesc;

typedef struct FuGpuDwConfig {
    uint32_t abi_version;
    int32_t _pad0;
    FuGpuAgmgConfig agmg;           /* Embedded AGMG config + MemoryBudget VRAM cap */
    double manning_scale;           /* Default 0.6729843849755062 (0.3048^(1/3)); <=0 uses default */
    double gradient_root_floor;     /* Default 1e-6; <=0 uses default */
    double min_face_radius_ft;      /* Default 1e-6; <=0 uses default */
    double residual_area_fraction;  /* Default 0.1; <=0 uses default */
} FuGpuDwConfig;

typedef struct FuGpuDwStepInput {
    double dt;                      /* Time step in seconds (> 0) */
    double theta;                   /* Implicit weighting in [0.5, 1.0] */
    double stage_tolerance;         /* Outer stage correction tolerance (ft) */
    double volume_tolerance;        /* Inner volume residual depth tolerance (ft) */
    int32_t max_iterations;         /* Max inner/outer iterations */
    int32_t num_stage_faces;
    int32_t num_flux_faces;
    int32_t num_normal_depth_faces;
    const FuGpuDwStageBc *stage_faces;              /* NULL if num_stage_faces == 0 */
    const FuGpuDwFluxBc *flux_faces;                /* NULL if num_flux_faces == 0 */
    const FuGpuDwNormalDepthBc *normal_depth_faces; /* NULL if num_normal_depth_faces == 0 */
    const double *source_rates;     /* Optional per-cell volumetric source rate (ft^3/s), NULL = zero */
} FuGpuDwStepInput;

typedef struct FuGpuDwStepOutput {
    int32_t converged;              /* 1 if stage_tol reached, 0 if stopped at max_iterations */
    int32_t iterations;             /* Total linear solves executed in this step */
    int32_t outer_iterations;       /* Outer iterations completed (1-based) */
    int32_t inner_iterations;       /* Inner iterations in last outer loop */
    int32_t max_res_cell;           /* Cell index of max_res_depth (-1 if all dry) */
    int32_t max_corr_cell;          /* Cell index of max_correction (-1 if all dry) */
    int32_t total_krylov_iters;     /* Total AGMG Krylov iterations across all Newton solves */
    int32_t refresh_kind;           /* 0=full rebuild, 1=diag refresh, 3=in-VRAM Galerkin refresh */
    uint64_t vram_used_bytes;       /* Total VRAM used by DW engine + embedded AGMG */
    double max_vol_res;             /* Max |rhs[i]| (ft^3) */
    double max_res_depth;           /* Max residual depth (ft), reported for diagnostics */
    double max_correction;          /* Max outer stage correction (ft) */
    double forcing_ms;              /* GPU face forcing kernels (ms) */
    double assemble_ms;             /* GPU matrix + target assembly kernel (ms) */
    double refresh_ms;              /* GPU Galerkin + inner diag refresh (ms) */
    double rows_spmv_ms;            /* GPU rows + SpMV + residual reduction (ms) */
    double solve_ms;                /* GPU AGMG Krylov solves (ms) */
    double finish_ms;               /* GPU discharge + stage clamp (ms) */
} FuGpuDwStepOutput;

/* Create a VRAM-resident 2D DW engine handle, uploading static mesh & AoSoA-32 HTABs once. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_create(const FuGpuDwMeshDesc *mesh,
                                         const FuGpuDwConfig *cfg,
                                         FuGpuDwHandle **out);

/* Execute one full 7.0.2 semi-implicit 2D DW timestep 100% in VRAM in FP64. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_step(FuGpuDwHandle *h,
                                       const FuGpuDwStepInput *in,
                                       FuGpuDwStepOutput *out);

/* Read back current cell stages (length num_cells) and/or face discharges (length num_faces).
 * Either output pointer may be NULL to skip that D2H copy. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_state(FuGpuDwHandle *h,
                                             double *out_stage,
                                             double *out_discharge);

/* Release all GPU and host resources held by the DW engine handle. Safe to call with NULL. */
FU_GPU_AGMG_API void fu_gpu_dw_destroy(FuGpuDwHandle *h);

/* Return a NUL-terminated error message for the last failed DW engine operation. */
FU_GPU_AGMG_API const char *fu_gpu_dw_last_error(const FuGpuDwHandle *h);

#ifdef __cplusplus
}
#endif

#endif /* FAST_UNSTEADY_GPU_AGMG_PLUGIN_H */
