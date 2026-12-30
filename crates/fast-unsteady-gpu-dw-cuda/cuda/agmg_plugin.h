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

#include "gpu_io_stream.h"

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
#define FU_GPU_AGMG_CYCLE_ADAPTIVE     0 /* V-cycle PCG -> K-top2 + cheb4k3 FCG(4) fallback */
#define FU_GPU_AGMG_CYCLE_V_PCG        1 /* Always V-cycle + cheb2 + PCG */
#define FU_GPU_AGMG_CYCLE_KTOP2_FCG1   2 /* Always K-top2 (0x6) + cheb4k3 + FCG(4) */
#define FU_GPU_AGMG_CYCLE_RELAXED_W    3 /* Dot-product-free relaxed W-cycle (two coarse visits, fixed relaxation) + cheb2 + FCG(4) */

/* Precision modes */
#define FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL 0 /* Row-normalized FP32 smoothers, FP64 residuals/Krylov */
#define FU_GPU_AGMG_PREC_FP64            1 /* Pure FP64 everywhere */
#define FU_GPU_AGMG_PREC_V_FP32          2 /* FP32 V-cycle (smooth, residual SpMV, restrict, prolong) inside exact FP64 outer Krylov + FP64 coarsest Cholesky */
#define FU_GPU_AGMG_PREC_RTZ_Q16         3 /* RTZ unsigned Q0.16 row-normalized smoother values (+ sign bits) inside exact FP64 outer Krylov + FP64 coarsest Cholesky */
#define FU_GPU_AGMG_PREC_RTZ_Q16_V32     4 /* RTZ unsigned Q0.16 smoothers + scaled Q0.16/FP32 V-cycle residual & restriction inside exact FP64 outer Krylov + FP64 coarsest Cholesky */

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
    int32_t max_iters;              /* Maximum outer Krylov iterations (default 1000). A cap only:
                                       solves that never reach it do not depend on it. */
    int32_t cycle_mode;             /* FU_GPU_AGMG_CYCLE_* */
    int32_t precision_mode;         /* FU_GPU_AGMG_PREC_* */
    int32_t adaptive_switch_iters;  /* V-cycle iters before switching to K-top2 (<= 0: 160) */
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
    int32_t used_k_cycle;           /* 0 = V-cycle PCG, 1 = K-top2 + cheb4k3 FCG(4) */
    int32_t galerkin_refreshes;     /* Cumulative O(N) in-VRAM GPU Galerkin refreshes on this handle */
    uint64_t vram_used_bytes;       /* GPU VRAM allocated by this handle */
    double rel_residual;            /* True ||b - A x||_2 / ||b||_2 */
    double setup_ms;                /* Host setup+upload or GPU diag-refresh wall time (ms) */
    double solve_ms;                /* GPU Krylov solve time (ms) */
    double operator_complexity;     /* C_op = sum(nnz_l) / nnz_0 */
} FuGpuAgmgSolveInfo;

/* Cumulative hierarchy / Krylov telemetry for one solver handle (all solves since create). */
typedef struct FuGpuAgmgHierarchyStats {
    int32_t num_levels;             /* Multi-level AGMG hierarchy depth (0 before first build) */
    int32_t coarsest_n;             /* Dimension of the coarsest level */
    int32_t solves;                 /* Krylov solves recorded on this handle */
    int32_t iters_median;           /* Median Krylov iterations per solve */
    int32_t iters_p95;              /* 95th-percentile Krylov iterations per solve */
    int32_t iters_max;              /* Maximum Krylov iterations in one solve */
    int32_t _pad0;
    int32_t _pad1;
    double operator_complexity;     /* C_op = sum(nnz_l) / nnz_0 */
    double setup_ms_total;          /* Sum of per-solve setup/refresh times */
    double solve_ms_total;          /* Sum of per-solve Krylov times */
} FuGpuAgmgHierarchyStats;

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

/*
 * As `fu_gpu_agmg_factor_solve`, with caller hints the caller must guarantee:
 * `diag_only_hint != 0` promises every off-diagonal value is bitwise identical to the last
 * values this handle factored, so the O(nnz) host rescan is skipped and only the diagonals
 * are compared. `tol_scale >= 1` loosens this solve's relative tolerance to
 * `cfg.tol * tol_scale` (clamped to [1, 1000]; values below 1 mean 1). Optional export:
 * loaders without it use `fu_gpu_agmg_factor_solve`.
 */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_factor_solve_hinted(FuGpuAgmgHandle *h,
                                                        const double *upper_values,
                                                        const double *rhs,
                                                        double *sol,
                                                        FuGpuAgmgSolveInfo *info,
                                                        int32_t diag_only_hint,
                                                        double tol_scale);

/* Scale the retained warm-start solution by `scale` (clamped to [0.25, 2.0]) before the next
 * solve on `h`; consumed by that solve. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_set_warm_scale(FuGpuAgmgHandle *h, double scale);

/* Fill cumulative hierarchy / Krylov telemetry for `h`. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_agmg_hierarchy_stats(const FuGpuAgmgHandle *h,
                                                    FuGpuAgmgHierarchyStats *out);

/* Release all GPU and host resources held by the handle. Safe to call with NULL. */
FU_GPU_AGMG_API void fu_gpu_agmg_destroy(FuGpuAgmgHandle *h);

/* Return a NUL-terminated error message for the last failed operation on `h` (or global if NULL). */
FU_GPU_AGMG_API const char *fu_gpu_agmg_last_error(const FuGpuAgmgHandle *h);

/* ============================================================================
 * Full VRAM-Resident 2D Diffusion Wave Engine C ABI (`fu_gpu_dw_*`)
 * ============================================================================ */

#define FU_GPU_DW_ABI_VERSION 5u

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
    /* Flow area (ft^2) of the distributed face at its evaluation elevation, for the
     * per-step face velocity / Courant report. Zero where the split sets no velocity. */
    double face_area;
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
     * Stored unpadded as CSR in VRAM. */
    const uint32_t *cell_htab_offsets;
    const float *cell_htab_elev;
    const float *cell_htab_vol;

    /* Face hydraulics HTAB CSR (length num_faces+1, face_htab_offsets[num_faces])
     * Stored unpadded as CSR in VRAM. */
    const uint32_t *face_htab_offsets;
    const float *face_htab_elev;
    const float *face_htab_area;
    const float *face_htab_perim;
    const float *face_htab_manning_n;
    /* Inverse projected centroid distance for boundary result gradients (length num_faces).
     * The reported stage-line flow uses this distance; the solve uses face_inv_dist. */
    const double *face_output_inv_dist;
    /* Optional device SCS curve-number parameters (length num_cells, all NULL = no device CN). */
    const double *cn_retention;
    const double *cn_abstraction;
    const double *cn_minimum_rate;
    const double *cn_pervious;
    double cn_reset_seconds;        /* > 0 when CN arrays are present */
    int32_t cn_native_rounding;     /* SCS denominator form selector */
    int32_t _pad_cn;
    /* Bed each cell had before a connection crest lowered it to cell_min_elev (length num_cells).
     * The bed step of an interior face runs between these. NULL = cell_min_elev. */
    const float *cell_own_bed;
} FuGpuDwMeshDesc;

typedef struct FuGpuDwConfig {
    uint32_t abi_version;
    int32_t breach_cert;            /* 1 selects Schur-Collatz for this session, 0 uses settings */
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
    double uniform_rain_rate;       /* >= 0: device uniform gross rain (ft/s); < 0: disabled. Mutually exclusive with source_rates. */
} FuGpuDwStepInput;

typedef struct FuGpuDwStepOutput {
    int32_t converged;              /* 1 if stage_tol reached, 0 if stopped at max_iterations */
    int32_t iterations;             /* Total linear solves executed in this step */
    int32_t outer_iterations;       /* Outer iterations completed (1-based) */
    int32_t inner_iterations;       /* Inner iterations in last outer loop */
    int32_t max_res_cell;           /* Cell index of max_res_depth (-1 if all dry) */
    int32_t max_corr_cell;          /* Cell index of max_correction (-1 if all dry) */
    int32_t total_krylov_iters;     /* Total AGMG Krylov iterations across all Newton solves */
    int32_t refresh_kind;           /* 0=full rebuild, 1=diag refresh, 3=in-VRAM Galerkin refresh,
                                       -1=dry step left unsolved (fu_gpu_dw_set_dry_step_skip) */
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
    /* Largest face Courant number of the accepted step (|velocity| * dt * inverse
     * spacing over every face) and its face (-1 when every face is dry). */
    double max_courant;
    int32_t max_courant_face;
    /* Physical cells of the grid the step solved last: its accepted local grid, else its
     * step-start active grid. 0 = the whole mesh, or fu_gpu_dw_set_active_seeds not called.
     * -1 = an empty local grid ended the step (fu_gpu_dw_set_empty_grid_rule). */
    int32_t active_cells;
    /* This step's boundary inflow / outflow volumes (ft^3, both >= 0) over the stage and
     * normal-depth boundary faces, theta-weighted between the previous and current face
     * discharges exactly as the host volume tally books them. Imposed-flow lines are not
     * included: the host books those from the prescribed ordinate. */
    double boundary_vol_in;
    double boundary_vol_out;
    /* This step's device-rain source volume (ft^3): sum of excess rate x area x dt over cells
     * when uniform_rain_rate >= 0, else 0. */
    double source_vol;
} FuGpuDwStepOutput;

/* Create a VRAM-resident 2D DW engine handle, uploading static mesh & CSR HTABs once. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_create(const FuGpuDwMeshDesc *mesh,
                                         const FuGpuDwConfig *cfg,
                                         FuGpuDwHandle **out);

/* Execute one full 7.0.2 semi-implicit 2D DW timestep 100% in VRAM in FP64. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_step(FuGpuDwHandle *h,
                                       const FuGpuDwStepInput *in,
                                       FuGpuDwStepOutput *out);

/* As fu_gpu_dw_step, but source_rates contains num_cells gross rates (ft/s)
 * in original mesh order, not volumetric sources. The uniform rate must be disabled. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_step_gridded(FuGpuDwHandle *h,
                                               const FuGpuDwStepInput *in,
                                               FuGpuDwStepOutput *out);

/* Read back current cell stages (length num_cells) and/or face discharges (length num_faces).
 * Either output pointer may be NULL to skip that D2H copy. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_state(FuGpuDwHandle *h,
                                             double *out_stage,
                                             double *out_discharge);

/* Read back the cell stages the last accepted step started from (length num_cells).
 * Output rows rebuild that step's boundary forcing from these stages on the host. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_prev_stage(FuGpuDwHandle *h,
                                                  double *out_stage);

/* `on` != 0: every later step first keeps what it changes, so that fu_gpu_dw_undo_step can take the
 * session back to the start of its last step. Off by default. Optional exports. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_keep_start(FuGpuDwHandle *h, int32_t on);
/* Take the session back to the start of its last step. One step can be undone, before the envelope
 * update that follows it. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_undo_step(FuGpuDwHandle *h);

/* Read back the cell stages at the start of the last accepted outer iteration (length num_cells).
 * Used at base output rows when `Cell Water Surface Error` is requested. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_outer_stage(FuGpuDwHandle *h,
                                                   double *out_stage);

/* Read back device curve-number state (each length num_cells, any may be NULL). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_cn_state(FuGpuDwHandle *h,
                                                double *out_rainfall,
                                                double *out_infiltrated,
                                                double *out_excess,
                                                double *out_dry_seconds,
                                                double *out_excess_total);

/* Seed device curve-number state from a restart file (each length num_cells; `rate` and
 * `excess_rate` may be NULL). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_cn_state(FuGpuDwHandle *h,
                                               const double *rainfall,
                                               const double *infiltrated,
                                               const double *excess,
                                               const double *dry_seconds,
                                               const double *excess_total,
                                               const double *rate,
                                               const double *excess_rate);

/* Read back last-step device curve-number infiltration and excess rates (ft/s, length num_cells,
 * either may be NULL) for restart checkpoint writing. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_cn_rates(FuGpuDwHandle *h,
                                                double *out_rate,
                                                double *out_excess_rate);

/* Register calibration-region perimeter faces (flattened region order) and start tracking the
 * stage of the last cell-volume evaluation from the current stage. Every later step records one
 * value per face. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_region_faces(FuGpuDwHandle *h,
                                                   int32_t count,
                                                   const int32_t *faces);

/* The last step's value of each registered face, in the face's stored direction: the final face
 * factor at the accepted (clamped) stage for an interior face, else the face discharge.
 * `count` must equal the registered count. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_region_flows(FuGpuDwHandle *h,
                                                    double *out_flow,
                                                    int32_t count);

/* Read back the stage of the last cell-volume evaluation (length num_cells). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_volume_stage(FuGpuDwHandle *h,
                                                    double *out_stage);

/* Per-step water-surface envelope, kept in VRAM so the summary maxima and minima see every
 * accepted step rather than only the steps the host reads back. Values are the binary32-rounded
 * stage (widened to binary64) and the binary32 elapsed day each was first reached.
 * fu_gpu_dw_envelope_start seeds the maximum from the current stage at `days` and empties the
 * minimum (DBL_MAX); it may be called again to restart. Optional exports (all or none). */
FU_GPU_AGMG_API int32_t fu_gpu_dw_envelope_start(FuGpuDwHandle *h, float days);

/* Fold the current stage into the envelope at `days`: a strictly larger stage replaces the
 * maximum and a strictly smaller one the minimum, so ties keep the earliest day. Enqueued on the
 * engine stream with no host synchronization. Call once after each accepted fu_gpu_dw_step. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_envelope_update(FuGpuDwHandle *h, float days);

/* Read back the envelope (each length num_cells; none may be NULL). */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_envelope(FuGpuDwHandle *h,
                                                double *out_maximum,
                                                float *out_maximum_days,
                                                double *out_minimum,
                                                float *out_minimum_days);

/* Per-step face-velocity envelope, kept in VRAM so the summary Maximum and Minimum Face Velocity
 * see every accepted step. Each step's face velocity is formed on the device as the host output
 * forms it from the step's own forcing: discharge over the step-start flow area (an interior
 * face, a prescribed flow), the binary32 stage-line flow over the binary32 area (a stage face),
 * the reported normal-depth flow over the area (a normal-depth face), and the drying velocity of
 * a closed perimeter face. Values are binary32. The maximum follows the host summary rule: the
 * first nonzero velocity of a face only starts its record, and a later velocity of strictly larger
 * magnitude replaces it, so ties keep the earliest day. The minimum takes a strictly smaller
 * magnitude, only on steps whose solve had a correction cell (`solved` != 0).
 * fu_gpu_dw_velocity_envelope_start clears the record (maximum 0, not started; minimum 3.4e38)
 * at `days`; it may be called again to restart. Optional exports (all or none). */
FU_GPU_AGMG_API int32_t fu_gpu_dw_velocity_envelope_start(FuGpuDwHandle *h, float days);

/* Fold the velocity of the step just accepted into the envelope at `days`. Enqueued on the engine
 * stream with no host synchronization. Call once after each accepted fu_gpu_dw_step, before the
 * next step. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_velocity_envelope_update(FuGpuDwHandle *h,
                                                           float days,
                                                           int32_t solved);

/* Read back the face-velocity envelope (each length num_faces; none may be NULL): the signed
 * maximum and its day, the signed minimum and its day, and whether the face's maximum started. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_velocity_envelope(FuGpuDwHandle *h,
                                                         float *out_maximum,
                                                         float *out_maximum_days,
                                                         float *out_minimum,
                                                         float *out_minimum_days,
                                                         uint8_t *out_started);

/* Dry-step rule (off until set). When on, a step that starts with every cell at or below its
 * minimum elevation, with no cell source, no prescribed flow into a cell and no conducting stage
 * face whose elevation is above its cell's stage, keeps its stages and solves nothing: discharge only on the
 * prescribed-flow faces, no iteration, no residual or correction cell, converged. The host
 * diffusion-wave step applies the same rule. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_dry_step_skip(FuGpuDwHandle *h, int32_t on);

/* Water balance of the steps since the audit was switched on, ft^3. An error is the change in the
 * storage of every physical cell, dry ones included, less the net water that crossed the boundary
 * faces or fell on the cells, taken from the step's own face discharges. */
typedef struct FuGpuDwVolumeAudit {
    uint64_t steps;
    double storage;          /* after the last step */
    double last_error;       /* of the last step, signed */
    double cumulative_error; /* sum of the step errors, signed */
    double worst_error;      /* largest magnitude of a step error */
} FuGpuDwVolumeAudit;

/* Sum that balance on the device after every accepted step from now on (`on` nonzero; off by
 * default, and then no work is done). Switching it on starts new totals. Reading them back copies
 * one small record. The solution does not depend on either. Optional exports (both or none). */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_volume_audit(FuGpuDwHandle *h, int32_t on);
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_volume_audit(FuGpuDwHandle *h, FuGpuDwVolumeAudit *out);

/* Optional sparse DW bridge update. Face IDs must be strictly increasing.
 * The new list replaces the previous one. An empty list clears drag. */
typedef struct FuGpuDwBridge {
    int32_t face;
    int32_t reserved;
    double factor;
} FuGpuDwBridge;
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_bridges(FuGpuDwHandle *h, int32_t count, const FuGpuDwBridge *drag);

/* Native iteration cap (`on` nonzero; off by default): an outer iteration of a step also ends
 * after max_iterations + 1 solves of its own, and the step ends at the end of an outer iteration
 * once all of its solves (local-grid solves included) reach that count, accepted there instead of
 * failing. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_iteration_cap(FuGpuDwHandle *h, int32_t on);

/* HEC-RAS 6.6 rule (`on` nonzero; off by default, the 7.0 rule): from the third outer iteration of
 * a linked step on, a local grid that no cell seeds ends the step at the stage and the structure
 * flows reached, although a flow still moves. Such a step reports active_cells = -1, no residual or
 * correction cell, and counts the empty grid as one more outer iteration of one solve. Optional
 * export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_empty_grid_rule(FuGpuDwHandle *h, int32_t on);

/* Choose a step-start active grid in every later step, as the host does: the wet cells, the
 * registered structure cells and everything within five hops of them, with the registered
 * boundary-condition cells one hop out.
 * A grid above 0.3 of the mesh (ghosts included) is dropped for the whole mesh. The grid bounds
 * the local re-solve: only its cells seed a local grid, which may hold 0.3 of its cells. Optional
 * export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_active_seeds(FuGpuDwHandle *h,
                                                   int32_t structure_cells,
                                                   const int32_t *structure_idx,
                                                   int32_t boundary_cells,
                                                   const int32_t *boundary_idx);

/* Register watched cells and faces (once). After every fu_gpu_dw_step the accepted stage and the
 * step-start stage of each watched cell and the discharge of each watched face are gathered into
 * a small pinned buffer with no extra synchronization; registration seeds it from the current
 * state. Optional export (with fu_gpu_dw_read_watch). */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_watch(FuGpuDwHandle *h,
                                            int32_t cells,
                                            const int32_t *cell_idx,
                                            int32_t faces,
                                            const int32_t *face_idx);

/* Copy the last gathered watch values: `out_stage` and `out_start_stage` hold one value per
 * watched cell and `out_discharge` one per watched face, in registration order. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_read_watch(FuGpuDwHandle *h,
                                             double *out_stage,
                                             double *out_start_stage,
                                             double *out_discharge);

/* Same-mesh structures. Optional exports, present together: fu_gpu_dw_set_sections,
 * fu_gpu_dw_step_linked and fu_gpu_dw_set_face_areas. */

/* How a listed face reads its section */
#define FU_GPU_DW_SECTION_OWN        0 /* its own table, at the beds given with the list */
#define FU_GPU_DW_SECTION_CUT        1 /* the table given with the face: a breach has cut its crest */
#define FU_GPU_DW_SECTION_PRESCRIBED 2 /* none: a weir equation prescribes its flow */

/* The interior faces the steps from here on read another way, and every cell whose bed a breach
 * has lowered. The faces replace the last list; beds only go down. The table of face k holds the
 * rows row_offsets[k] .. row_offsets[k + 1] and its invert is the elevation of the first one.
 * `beds` is a cell's bed as it stands and `drops` how far that is below its own bed. */
typedef struct FuGpuDwSections {
    int32_t num_faces;
    int32_t num_rows;
    int32_t num_cells;
    int32_t _pad;
    const int32_t *faces;
    const uint8_t *kinds;
    const uint32_t *row_offsets;
    const float *elevation;
    const float *area;
    const float *perimeter;
    const float *manning_n;
    const int32_t *cells;
    const float *beds;
    const double *drops;
} FuGpuDwSections;

FU_GPU_AGMG_API int32_t fu_gpu_dw_set_sections(FuGpuDwHandle *h, const FuGpuDwSections *sections);

/* One structure flow, held through an outer iteration. Inside it the flow follows its tangent:
 * flow + slope_a (z_a - entry_a) + slope_b (z_b - entry_b), and dt * slope_a and -dt * slope_b join
 * the diagonals of the two cells. `face` is the interior face whose flux the flow replaces (listed
 * as FU_GPU_DW_SECTION_PRESCRIBED), or -1 for a flow added between the cells. */
typedef struct FuGpuDwTransfer {
    int32_t cell_a;
    int32_t cell_b;
    int32_t face;
    int32_t _pad; /* written by the plugin */
    double flow;  /* from cell_a to cell_b */
    double slope_a;
    double slope_b;
    double entry_a;
    double entry_b;
} FuGpuDwTransfer;

/* When the host is asked for the structure flows */
#define FU_GPU_DW_LINK_START  0 /* at the stages the step starts from */
#define FU_GPU_DW_LINK_FULL   1 /* entering outer iteration `iteration` of the full mesh: relaxed */
#define FU_GPU_DW_LINK_LOCAL  2 /* entering outer iteration `iteration` on a local grid: relaxed */
#define FU_GPU_DW_LINK_RESUME 3 /* the full mesh goes on: the flows of the last FULL again */

/* Writes the flows to `out` (room for `capacity`) and returns their count, the same through a step,
 * or a negative value to stop the step. `stage` holds one value per watched cell in registration
 * order (null for RESUME). `*moving` is set while the flows still move too far to end the step. */
typedef int32_t (*FuGpuDwLinkFn)(void *user,
                                 int32_t phase,
                                 int32_t iteration,
                                 const double *stage,
                                 FuGpuDwTransfer *out,
                                 int32_t *moving);

typedef struct FuGpuDwLinks {
    FuGpuDwLinkFn evaluate;
    void *user;
    int32_t capacity;
    int32_t gridded; /* nonzero: as fu_gpu_dw_step_gridded */
} FuGpuDwLinks;

/* fu_gpu_dw_step with structure flows. Needs fu_gpu_dw_set_watch with every cell the host reads. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_step_linked(FuGpuDwHandle *h,
                                              const FuGpuDwStepInput *in,
                                              FuGpuDwStepOutput *out,
                                              const FuGpuDwLinks *links);

/* The flow areas the face velocities of the step just accepted are reported over (weir-equation
 * faces, which have none of their own). Call it before fu_gpu_dw_velocity_envelope_update. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_face_areas(FuGpuDwHandle *h,
                                                 int32_t count,
                                                 const int32_t *faces,
                                                 const double *areas);

/* Fill cumulative hierarchy / Krylov telemetry of the embedded AGMG solver. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_hierarchy_stats(const FuGpuDwHandle *h,
                                                  FuGpuAgmgHierarchyStats *out);

/* Declare that several DW sessions run at once in this process (`on` nonzero; off by default; set
 * before the first fu_gpu_dw_create). Sessions created afterwards hold one copy per device of
 * every static mesh, stencil and table array whose bytes are equal, and a session that does not
 * fit in free device memory waits for a live one to end instead of failing. A session's results
 * do not depend on the setting. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_shared_sessions(int32_t on);

/* Bytes of shared static buffers resident on the device, and the bytes sharing them avoided
 * (either may be NULL). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_shared_stats(uint64_t *resident_bytes, uint64_t *saved_bytes);

/* The highest values of both counters since the plugin was loaded, added up over the devices.
 * Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_shared_peak(uint64_t *resident_bytes, uint64_t *saved_bytes);

/* Certified-stop bound forms (FAST_UNSTEADY_GPU_DW_CERT_MODE = legacy-floor | row-sum |
 * schur-collatz | enclosure). Unset: schur-collatz with FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1, else
 * legacy-floor. */
#define FU_GPU_DW_CERT_LEGACY_FLOOR  0 /* max |r_i| / max(A_i, 0.1 |Omega_i|): not a proven bound */
#define FU_GPU_DW_CERT_ROW_SUM       1 /* max |r_i| / s_i, s_i = (A 1)_i (Fix 1) */
#define FU_GPU_DW_CERT_SCHUR_COLLATZ 2 /* 1-ring Schur-Collatz sliver/dry barrier (Fix 2) */
#define FU_GPU_DW_CERT_ENCLOSURE     3 /* as 2, then the enclosure check of the returned solution */

/* Cumulative solver-policy telemetry of the embedded AGMG solver (all solves since create). */
typedef struct FuGpuDwSolverStats {
    int32_t cert_mode;              /* FU_GPU_DW_CERT_*, or -1 when the certified stop is off */
    int32_t adaptive_switch_iters;  /* V-PCG iterations before K-top2 escalation */
    /* A12: final acceptance of certified solves by the 2-norm test only, the certificate
     * only, both, or neither (not converged). */
    uint64_t accept_norm_only;
    uint64_t accept_cert_only;
    uint64_t accept_both;
    uint64_t accept_none;
    uint64_t sliver_selections;     /* Independent sliver sets picked (one per certified solve) */
    uint64_t sliver_cells;          /* Cells in those sets, summed */
    /* Frozen-P rebuilds forced by the wetting, time-step and iteration guards. */
    uint64_t rebuilds_wet;
    uint64_t rebuilds_dt;
    uint64_t rebuilds_iters;
    uint64_t galerkin_refreshes;
} FuGpuDwSolverStats;

/* Fill the solver-policy telemetry (synchronizes the engine stream). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_solver_stats(const FuGpuDwHandle *h, FuGpuDwSolverStats *out);

/* With FU_GPU_DW_CERT_ENCLOSURE, over all solves since create: solutions that passed the enclosure
 * check, solutions accepted without it, and the iterations spent after a first failed check (each
 * pointer may be NULL). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_enclosure_stats(const FuGpuDwHandle *h, uint64_t *shown,
                                                  uint64_t *not_shown, uint64_t *extra_iters);

/* Number of CUDA devices the process sees (CUDA_VISIBLE_DEVICES applies). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_device_count(int32_t *count);

/* The devices sessions created from now on may run on (`count` 0 clears the list: a session then
 * runs on its configuration's device). Each session goes to the listed device with the fewest live
 * sessions that has room for it, between equals to the one with the most free memory, then to the
 * one listed first. `max_vram_bytes` holds a cap per device (NULL, or 0 for a device: the
 * configuration's). Equal devices give equal results. Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_set_devices(const int32_t *device_ids,
                                              const uint64_t *max_vram_bytes,
                                              int32_t count);

/* The device a session runs on (-1 for NULL). Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_session_device(const FuGpuDwHandle *h);

/* Sessions and shared static buffers of one device. Sessions are counted while a device list is
 * set or shared sessions are on. */
typedef struct FuGpuDwDeviceStats {
    uint64_t sessions;            /* created so far */
    int32_t live;                 /* alive now */
    int32_t live_peak;            /* most alive at once */
    uint64_t reserved_bytes;      /* held back for what live sessions have yet to allocate */
    uint64_t shared_bytes;        /* shared static buffers on the device now */
    uint64_t saved_bytes;         /* what sharing them avoids allocating now */
    uint64_t shared_peak_bytes;
    uint64_t saved_peak_bytes;
} FuGpuDwDeviceStats;

/* Optional export. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_device_stats(int32_t device_id, FuGpuDwDeviceStats *out);

/* A ring for the engine's snapshots (the caller destroys it), and one snapshot of the last accepted
 * step: its stage, its starting stage (num_cells binary64 each) and its discharge (num_faces
 * binary64), what fu_gpu_dw_read_state and fu_gpu_dw_read_prev_stage return. Optional exports. */
FU_GPU_AGMG_API int32_t fu_gpu_dw_io_ring(FuGpuDwHandle *h, GpuIoRing **out);
FU_GPU_AGMG_API int32_t fu_gpu_dw_snapshot(FuGpuDwHandle *h, GpuIoRing *ring, uint64_t *ticket);

/* Release all GPU and host resources held by the DW engine handle. Safe to call with NULL. */
FU_GPU_AGMG_API void fu_gpu_dw_destroy(FuGpuDwHandle *h);

/* Return a NUL-terminated error message for the last failed DW engine operation. */
FU_GPU_AGMG_API const char *fu_gpu_dw_last_error(const FuGpuDwHandle *h);

/* ============================================================================
 * VRAM-resident SWE-ELM / SWE-LIA step engine C ABI (`fu_gpu_swe_*`, optional exports)
 *
 * One 2D area (theta in [0.5, 1] for SWE-ELM; unit theta for SWE-LIA and coupled runs). The host
 * prescribes the boundary faces of each step (flow, normal depth, stage, structure connection)
 * and optional per-cell rain volumes; the outer sweeps (face sections, momentum, friction,
 * continuity targets, inner Newton pressure solves on the embedded AGMG, face velocities,
 * terminal velocity fit, partial-grid reselection) and the acceptance run on the device.
 * ============================================================================ */

#define FU_GPU_SWE_ABI_VERSION 1u

/* Boundary face kinds */
#define FU_GPU_SWE_BC_FLOW   0
#define FU_GPU_SWE_BC_NORMAL 1
#define FU_GPU_SWE_BC_STAGE  2
/* Structure connection face: prescribed discharge with the higher time-averaged side's section */
#define FU_GPU_SWE_BC_CONNECTION 3

/* Device error codes reported in the last error message */
#define FU_GPU_SWE_ERR_TRACE_SECTOR  1
#define FU_GPU_SWE_ERR_TRACE_TIME    2
#define FU_GPU_SWE_ERR_TRACE_LIMIT   3
#define FU_GPU_SWE_ERR_WEIGHT        4
#define FU_GPU_SWE_ERR_ROW           5

typedef struct FuGpuSweHandle FuGpuSweHandle;
typedef struct FuGpuSweState FuGpuSweState;

/* Immutable accepted-state snapshot, owned by the caller. Import into a fresh
 * Jacobi session on the same mesh with the same controls. A history-dependent
 * AMG session cannot be forked. Host storage outlives the exporting session. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_export_state(FuGpuSweHandle *h, FuGpuSweState **out);
FU_GPU_AGMG_API int32_t fu_gpu_swe_import_state(FuGpuSweHandle *h, const FuGpuSweState *state);
FU_GPU_AGMG_API void fu_gpu_swe_destroy_state(FuGpuSweState *state);

typedef struct FuGpuSweMeshDesc {
    uint32_t abi_version;
    int32_t num_cells;              /* All cells C, ghosts included */
    int32_t num_physical;           /* Physical cells P (indices 0..P) */
    int32_t num_faces;              /* F */
    int32_t num_nodes;              /* Face points N */
    int32_t local_inertia;          /* 1 = SWE-LIA, 0 = SWE-ELM */
    int32_t upper_nnz;              /* Upper-triangle CSR nnz over the physical cells */
    int32_t _pad0;
    double gravity;                 /* ft/s^2 */
    /* Cells (C) */
    const float *cell_min_elev;
    const float *cell_surface_area;
    const int32_t *cell_vol_ptr;    /* C + 1 */
    const float *cell_vol;          /* 2 per row: elevation, volume */
    const int32_t *ring_ptr;        /* C + 1: oriented face ring of each cell */
    const int32_t *ring_face;
    const int32_t *ring_orient;     /* +1 when the face normal points out of the cell */
    const double *ring_edge;        /* 2 per entry: oriented edge vector (SWE-ELM trace) */
    /* Faces (F) */
    const int32_t *face_cells;      /* 2 per face: negative and positive side */
    const int32_t *face_points;     /* 2 per face */
    const double *face_normal;      /* 2 per face: solver normal */
    const float *face_length;
    const float *face_min_elev;
    const double *face_inv_dist;    /* Inverse projected centroid distance */
    const int32_t *face_tab_ptr;    /* F + 1 */
    const float *face_tab;          /* 4 per row: elevation, area, wetted perimeter, Manning n */
    const int32_t *tangent_face;    /* 6 per face: three terms of side 0, then of side 1 */
    const double *tangent_coef;     /* 6 per face */
    const int32_t *boundary_side;   /* Physical side of a perimeter face (0/1), -1 interior */
    /* Upper-triangle CSR pattern over the physical cells (diagonal first in each row) */
    const int32_t *upper_row_ptr;   /* P + 1 */
    const int32_t *upper_col_idx;   /* upper_nnz */
    const int32_t *face_upper_slot; /* Off-diagonal slot of an interior face, -1 otherwise */
    /* SWE-ELM only (NULL for SWE-LIA) */
    const int32_t *nfit_ptr;        /* N + 1: node velocity fit rows */
    const int32_t *nfit_face;
    const double *nfit_weight;      /* 2 per term */
    const int32_t *fan_ptr;         /* N + 1: node fan sectors */
    const int32_t *fan_face;
    const int32_t *fan_next_side;
    const int32_t *fan_cell_ptr;    /* N + 1: node fan cells */
    const int32_t *fan_cell;
    const uint8_t *fan_perimeter;   /* N */
    /* Starting state */
    const double *initial_stage;    /* C, ghosts set */
    const double *initial_velocity; /* F */
} FuGpuSweMeshDesc;

typedef struct FuGpuSweConfig {
    uint32_t abi_version;
    int32_t _pad0;
    FuGpuAgmgConfig agmg;           /* Embedded AGMG config + VRAM cap */
    double manning_scale;           /* <= 0: 0.3048^(1/3) */
} FuGpuSweConfig;

typedef struct FuGpuSweBoundaryFace {
    int32_t face;
    int32_t cell;                   /* Physical cell */
    int32_t outward_sign;           /* +1 when the physical cell is face side 0 */
    int32_t kind;                   /* FU_GPU_SWE_BC_* */
    double elevation;               /* Section stage (ft) */
    double area;                    /* Section flow area (ft^2) */
    double manning_n;               /* Section roughness in the solver's working units */
    double radius;                  /* Section hydraulic radius (ft) */
    double discharge;               /* Flow and normal-depth discharge (cfs, face side 0 to 1) */
    double energy_slope;            /* Normal depth only */
} FuGpuSweBoundaryFace;

typedef struct FuGpuSweStepInput {
    double seconds;
    double stage_tolerance;
    double volume_tolerance;
    int32_t maximum_sweeps;         /* Pressure-solve limit (2D maximum iterations + 1) */
    int32_t warmup;                 /* 1 inside the ramped initial-condition warm-up */
    int32_t num_boundary;
    int32_t _pad0;
    const FuGpuSweBoundaryFace *boundary; /* Boundary-line order */
    const double *rain_volume;      /* P cell rain volumes (ft^3), or NULL */
    /* Coupled step (1): the perimeter faces of a structure connection are wet walls that keep
     * momentum and friction, and the step opens on the selection of the previous wet cells and
     * the ghosts of the prescribed and structure faces. A standalone step whose opening selection
     * is partial is passed as coupled with no structure faces. */
    int32_t coupled;
    int32_t num_structure_faces;
    const int32_t *structure_faces;
} FuGpuSweStepInput;

typedef struct FuGpuSweStepOutput {
    int32_t sweeps;
    int32_t pressure_solves;
    int32_t converged;
    int32_t reached_limit;
    double residual;                /* Largest wet-row residual depth of the last assembly (ft) */
    double correction;              /* Largest wet-cell stage change of the accepted sweep (ft) */
    int32_t residual_cell;          /* -1 when every row is dry */
    int32_t correction_cell;
    int32_t active_cells;           /* Physical rows of the accepted sweep */
    int32_t krylov_iters;
    double solve_ms;
    double refresh_ms;
    double step_ms;
    uint64_t vram_used_bytes;
} FuGpuSweStepOutput;

/* Optional. Set the SWE-ELM implicit weight in [0.5, 1] (a new session defaults to 1).
 * May be called on a fresh session or between accepted timesteps (for example when
 * transitioning from warm-up steps at theta = 1 to the main run at theta < 1).
 * Non-unit theta requires SWE-ELM (`local_inertia == 0`). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_theta(FuGpuSweHandle *h, double theta);

/* Optional. Keep what every later step changes, so that fu_gpu_swe_undo_step can take the session
 * back to the start of its last step. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_keep_start(FuGpuSweHandle *h);
/* Take the session back to the start of its last step, before the envelope update that follows it.
 * One step can be undone; the reference stage of the undone step stays. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_undo_step(FuGpuSweHandle *h);

/* Create the engine: uploads the mesh, tables, stencils and starting state once. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_create(const FuGpuSweMeshDesc *mesh,
                                          const FuGpuSweConfig *cfg,
                                          FuGpuSweHandle **out);

/* Optional session counters for mixed precision and selective refresh. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_ir_stats(const FuGpuSweHandle *h, uint64_t *attempts,
                                            uint64_t *certified, uint64_t *fallbacks);
FU_GPU_AGMG_API int32_t fu_gpu_dw_refresh_stats(const FuGpuDwHandle *h, uint64_t *full,
                                                uint64_t *skipped, uint64_t *retries);

/* Optional split upload. mesh->face_tab supplies tab_geom (elevation, area, wetted
 * perimeter, 3 floats per knot), tab_n supplies one Manning n per knot. The original
 * creation entry point continues to accept four interleaved floats per knot. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_create_split(const FuGpuSweMeshDesc *mesh,
                                                const FuGpuSweConfig *cfg, const float *tab_n,
                                                FuGpuSweHandle **out);

/* Advance one timestep. `out_normal_stage` (num_boundary, may be NULL) receives the stage each
 * normal-depth face took in the accepted sweep (NaN for the other kinds). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_step(FuGpuSweHandle *h,
                                        const FuGpuSweStepInput *in,
                                        FuGpuSweStepOutput *out,
                                        double *out_normal_stage);

/* Read the accepted state: stage (C), normal velocity (F), carried velocity (F) and the
 * stage the accepted sweep started from (C). Any pointer may be NULL. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_read_state(FuGpuSweHandle *h,
                                              double *out_stage,
                                              double *out_normal_velocity,
                                              double *out_carry_velocity,
                                              double *out_reference_stage);

/* Optional per-session momentum inputs. Rotation weights use theta=1.
 * The wind components are kinematic stress (ft^2/s^2). Pass zero face
 * factors to clear bridge drag or one multiplier per face. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_cut_faces(FuGpuSweHandle* h, int32_t count, const int32_t* faces,
                                                 const int32_t* row_ends, const float* rows);

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_momentum(FuGpuSweHandle *h, double normal, double tangent,
                                                double wind_x, double wind_y, int32_t floor_flow,
                                                int32_t count, const double *factors, int32_t track_friction);

/* Optional extension. Read the last accepted sweep's face areas (F doubles).
 * out_friction, if non-null, takes F triples of radius, effective n and speed. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_read_sections(FuGpuSweHandle *h, int32_t count, double *out_area, double *out_friction);
/* Name what the host needs of every accepted step: the stage of some cells and the normal velocity
 * of some faces. Each step gathers them on the device and copies them with its own last wait, so
 * the host reads them without touching the full state. Optional exports, all or none
 * (`fu_gpu_swe_set_watch` to `fu_gpu_swe_snapshot`). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_watch(FuGpuSweHandle *h,
                                             int32_t num_cells,
                                             const int32_t *cells,
                                             int32_t num_faces,
                                             const int32_t *faces);

/* Optional. Stop gathering and release the watch if asynchronous output falls back. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_clear_watch(FuGpuSweHandle *h);
/* Optional pair. Register instead of set_watch. read_watch still supplies its
 * ordinary values. read_reference_watch also returns one sweep-start stage per
 * cell and the carried velocity and accepted section area per face. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_reference_watch(FuGpuSweHandle *h, int32_t nc, const int32_t *cells,
                                                       int32_t nf, const int32_t *faces);
FU_GPU_AGMG_API int32_t fu_gpu_swe_read_reference_watch(FuGpuSweHandle *h, double *reference,
                                                        double *carry, double *area);

/* The watched values of the last step, in the order they were named, and the accepted and the
 * reference stage of the step's correction cell (`out_correction`, 2; NaN without one). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_read_watch(FuGpuSweHandle *h,
                                              double *out_stage,
                                              double *out_velocity,
                                              double *out_correction);

/* Optional pair. Register instead of set_watch to also gather the start-of-sweep
 * cell stages and accepted face areas. read_watch still supplies the usual values.
 * read_line_watch requires the same counts and returns values in registration order. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_line_watch(FuGpuSweHandle *h, int32_t nc, const int32_t *cells,
                                                  int32_t nf, const int32_t *faces);
FU_GPU_AGMG_API int32_t fu_gpu_swe_read_line_watch(FuGpuSweHandle *h, int32_t nc, double *reference,
                                                   int32_t nf, double *area);

/* Keep a run's extremes on the device. `seed` holds host arrays (num_physical cells, num_faces
 * faces) with the extremes so far; its NULL records are not kept. The arrays share one device
 * allocation. An update folds the accepted state (stage, carried velocity and, for `max_error`,
 * the stage the accepted sweep started from) without a wait; a read copies the allocation to
 * page-locked memory in one transfer and fills the host arrays of `out`, which names the records
 * the seed named. */
FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_start(FuGpuSweHandle *h, const GpuEnvelopeF32 *seed);
FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_update(FuGpuSweHandle *h, float days);
FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_read(FuGpuSweHandle *h, const GpuEnvelopeF32 *out);

/* A ring for the engine's snapshots (the caller destroys it), and one snapshot of the accepted
 * state: the stage (num_cells binary64), then the carried velocity (num_faces binary32). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_io_ring(FuGpuSweHandle *h, GpuIoRing **out);
FU_GPU_AGMG_API int32_t fu_gpu_swe_snapshot(FuGpuSweHandle *h, GpuIoRing *ring, uint64_t *ticket);

/* Overwrite the carried velocity of `count` faces (connection velocities set by the host). */
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_carry(FuGpuSweHandle *h,
                                             int32_t count,
                                             const int32_t *faces,
                                             const double *velocity);

FU_GPU_AGMG_API void fu_gpu_swe_destroy(FuGpuSweHandle *h);

FU_GPU_AGMG_API const char *fu_gpu_swe_last_error(const FuGpuSweHandle *h);

/* ============================================================================
 * Opt-in batched multi-storm solver `Ensemble-AGMG-B` C ABI (`fu_gpu_ens_*`, optional exports)
 *
 * B storms on one mesh share one upper-triangle CSR pattern with different SPD M-matrix values.
 * One unscaled boolean double-pairwise hierarchy is built on the entrywise envelope of the
 * storms (largest diagonal, most negative off-diagonal); each storm gets its own exact Galerkin
 * operators on the shared coarse patterns and all storms run V-cycle PCG together with a
 * per-storm active mask. A storm's iterates are bitwise the same for every batch size and
 * layout. Host arrays are storm-major: storm s occupies [s * len, (s + 1) * len).
 * ============================================================================ */

#define FU_GPU_ENS_ABI_VERSION 1u
#define FU_GPU_ENS_MAX_BATCH 16

/* Device value / vector layouts */
#define FU_GPU_ENS_LAYOUT_INTERLEAVED 0 /* values [nnz][B], vectors [n][B] (storm fastest) */
#define FU_GPU_ENS_LAYOUT_BLOCKED     1 /* values [B][nnz], vectors [B][n] (storm slowest) */

typedef struct FuGpuEnsHandle FuGpuEnsHandle;

typedef struct FuGpuEnsConfig {
    uint32_t abi_version;           /* FU_GPU_ENS_ABI_VERSION */
    int32_t device_id;
    int32_t batch;                  /* Storms solved together, 1..FU_GPU_ENS_MAX_BATCH */
    int32_t layout;                 /* FU_GPU_ENS_LAYOUT_* */
    double tol;                     /* True relative residual per storm (<= 0: 1e-12) */
    int32_t max_iters;              /* PCG iterations per storm over all rounds (<= 0: 500) */
    int32_t coarsest_max;           /* Dense coarsest-level cutoff (<= 0: 128; at most 1024) */
    double beta;                    /* Strong-coupling threshold (<= 0: 0.25) */
    double mu_max;                  /* Pair quality bound (<= 1: 4.0) */
    double omega_c;                 /* Coarse-correction scale (<= 0: 1.0) */
    int32_t use_cuda_graph;         /* 1 = replay the iteration body as two CUDA graphs */
    int32_t polish_rounds;          /* Restarts from the true residual (< 0: 3) */
} FuGpuEnsConfig;

typedef struct FuGpuEnsHierarchyInfo {
    int32_t num_levels;             /* Levels including the dense coarsest level */
    int32_t coarsest_n;
    int32_t n;                      /* Fine rows */
    int32_t full_nnz;               /* Fine symmetric (both-triangle) nnz */
    double operator_complexity;     /* sum(nnz_l) / nnz_0 over the shared patterns */
    double setup_ms;                /* Host envelope + aggregation + pattern upload */
    uint64_t vram_bytes;            /* Device bytes allocated by the handle */
} FuGpuEnsHierarchyInfo;

typedef struct FuGpuEnsSolveInfo {
    int32_t batch;
    int32_t all_converged;          /* 1 if every storm met tol on the true residual */
    int32_t iters[FU_GPU_ENS_MAX_BATCH];       /* PCG iterations per storm */
    int32_t converged[FU_GPU_ENS_MAX_BATCH];
    double rel_residual[FU_GPU_ENS_MAX_BATCH]; /* True ||b - A x||_2 / ||b||_2 per storm */
    double solve_ms;                /* Host wall from rhs upload to solution download */
    double gpu_ms;                  /* cudaEvent time of the device work of the solve */
    int64_t kernels;                /* Kernels executed (graph nodes included) */
    int64_t launches;               /* Host launch calls (a graph launch counts once) */
    int32_t polish_rounds_used;
    int32_t loop_iters;             /* Batched PCG loop iterations */
    uint64_t vram_bytes;            /* Device bytes allocated by the handle */
    uint64_t device_used_bytes;     /* Device total - free at the end of the solve */
} FuGpuEnsSolveInfo;

/* Create a batched ensemble solver handle. */
FU_GPU_AGMG_API int32_t fu_gpu_ens_create(const FuGpuEnsConfig *cfg, FuGpuEnsHandle **out);

/* Analyze the upper-triangle CSR pattern (diagonal present in every row, columns >= row), build
 * the shared hierarchy on the envelope of `num_env` storm value sets (`num_env * upper_nnz`
 * values, storm-major) and upload the patterns. `info` may be NULL. */
FU_GPU_AGMG_API int32_t fu_gpu_ens_setup(FuGpuEnsHandle *h,
                                         int32_t n,
                                         const int32_t *row_ptr,
                                         const int32_t *col_idx,
                                         int32_t num_env,
                                         const double *env_values,
                                         FuGpuEnsHierarchyInfo *info);

/* Upload the batch's values (`batch * upper_nnz`, storm-major) and rebuild every storm's
 * Galerkin operators and dense coarsest inverse on the frozen hierarchy. `out_ms` may be NULL. */
FU_GPU_AGMG_API int32_t fu_gpu_ens_update(FuGpuEnsHandle *h,
                                          const double *values,
                                          double *out_ms);

/* Solve every storm's system from a zero start (`batch * n` right-hand sides and solutions,
 * storm-major). Returns FU_GPU_AGMG_ERR_NOT_CONVERGED (with `sol` and `info` filled) when a
 * storm misses tol. */
FU_GPU_AGMG_API int32_t fu_gpu_ens_solve(FuGpuEnsHandle *h,
                                         const double *rhs,
                                         double *sol,
                                         FuGpuEnsSolveInfo *info);

/* Release all resources of the handle. Safe to call with NULL. */
FU_GPU_AGMG_API void fu_gpu_ens_destroy(FuGpuEnsHandle *h);

/* Last error of `h` (or of the calling thread when NULL). */
FU_GPU_AGMG_API const char *fu_gpu_ens_last_error(const FuGpuEnsHandle *h);

#ifdef __cplusplus
}
#endif

#endif /* FAST_UNSTEADY_GPU_AGMG_PLUGIN_H */
