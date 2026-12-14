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

#ifdef __cplusplus
}
#endif

#endif /* FAST_UNSTEADY_GPU_AGMG_PLUGIN_H */
