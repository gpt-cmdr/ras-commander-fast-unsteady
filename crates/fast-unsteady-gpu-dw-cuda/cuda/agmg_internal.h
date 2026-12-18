/*
 * MIT License — Internal C++ Device-Resident Bridge between `agmg_plugin.cu` and `dw_vram_engine.cu`
 *
 * Allows `FuGpuDwHandle` to run AGMG Galerkin refreshes, O(N) diagonal refreshes, and Krylov
 * solves directly against device-resident `d_upper_values`, `d_rhs`, and `d_delta` buffers on
 * the shared CUDA stream with ZERO per-step H2D/D2H matrix or RHS copies.
 */

#ifndef FAST_UNSTEADY_GPU_AGMG_INTERNAL_H
#define FAST_UNSTEADY_GPU_AGMG_INTERNAL_H

#include "agmg_plugin.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace fu_agmg_internal {

/* Bind an externally owned CUDA stream to `h` (preserved across internal rebuilds). */
void bind_external_stream(FuGpuAgmgHandle* h, cudaStream_t stream);

/* Enable or disable VRAM-active buffer deduplication and 32-row active-tile masks on `h`. */
void set_vram_active(FuGpuAgmgHandle* h, bool active);

/* Return VRAM bytes currently allocated by `h`. */
uint64_t vram_used_bytes(const FuGpuAgmgHandle* h);

/* Return conservative VRAM estimate (bytes) for an AGMG hierarchy on (n, upper_nnz). */
uint64_t estimate_vram_bytes(int32_t n, int32_t upper_nnz);

/* Scale the retained warm-start solution by `scale` (clamped to [0.25, 2.0]) before the next
 * solve on `h`; consumed by that solve. */
void set_warm_scale(FuGpuAgmgHandle* h, double scale);

/* Return pointer to AGMG's device solution vector `d_x` (valid after first build/refresh). */
const double* get_solution_device_ptr(const FuGpuAgmgHandle* h);

/*
 * Ensure AGMG hierarchy is built and refreshed from device-resident `d_upper_values` (length upper_nnz).
 * - When `h` is uninitialized, `force_rebuild` is true, `freeze_steps` reached, iteration count
 *   degraded, or previous build was purely diagonal: downloads `d_upper_values` once, runs FP64
 *   Notay double-pairwise aggregation, uploads hierarchy (`refresh_kind_out = 0`).
 * - Otherwise: runs 100% in-VRAM zero-H2D Galerkin refresh directly from `d_upper_values`
 *   (`refresh_kind_out = 3`), automatically falling back to full rebuild if any coarse pivot is bad.
 */
int32_t refresh_galerkin_device(FuGpuAgmgHandle* h,
                                const double* d_upper_values,
                                bool force_rebuild,
                                int32_t& refresh_kind_out,
                                double& refresh_ms_out);

/*
 * O(N) in-VRAM diagonal-only refresh for Casulli inner Newton iterations (zero H2D copy).
 * Reads new fine diagonals directly from `d_upper_values[d_upper_row_ptr[i]]`.
 */
int32_t refresh_diag_from_upper_device(FuGpuAgmgHandle* h,
                                       const double* d_upper_values,
                                       const int32_t* d_upper_row_ptr,
                                       double& refresh_ms_out);

/*
 * Solve `A * delta = rhs` 100% in VRAM where `d_rhs` is device-resident (length n) and the
 * solution is left in `h->d_x` (accessible via `get_solution_device_ptr(h)` — or copied to
 * `d_sol_out` if non-null and distinct from `h->d_x`).
 *
 * If `refresh_kind_io == 3` and the solve fails to converge (e.g., sudden wetting-front shock),
 * automatically rebuilds the hierarchy from `d_upper_values`, sets `refresh_kind_io = 0`, adds
 * rebuild time into `extra_rebuild_ms_out`, and re-solves once.
 */
int32_t solve_device(FuGpuAgmgHandle* h,
                     const double* d_rhs,
                     const double* d_upper_values,
                     double* d_sol_out,
                     double tol_scale,
                     int32_t& refresh_kind_io,
                     int32_t& iters_out,
                     int32_t& used_k_out,
                     bool& converged_out,
                     double& solve_ms_out,
                     double& extra_rebuild_ms_out);

/* Fill cumulative hierarchy / Krylov telemetry for `h` (levels, coarsest size, operator
 * complexity, iterations-per-solve percentiles, setup/solve time sums). */
int32_t hierarchy_stats(const FuGpuAgmgHandle* h, FuGpuAgmgHierarchyStats* out);

/*
 * Certified-inexact stop for later `solve_device` calls on `h`. With `d_inv_weight` non-null
 * (length n, device-resident, valid while enabled) and `tol > 0`, a solve also ends once
 * max_i |r_i| * d_inv_weight[i] <= tol, where r = rhs - A x. The test runs at the batched
 * host checks of the Krylov loop and again on the true residual before the solve is accepted;
 * the 2-norm tolerance still ends a solve on its own. Pass nullptr (or tol <= 0) to disable.
 *
 * With d_inv_weight[i] = 1 / s_i, where s_i = a_ii - sum_j |a_ij| > 0, the error of the
 * accepted correction obeys |e|_inf <= max_i |r_i| / s_i <= tol (row k of A e = r at the
 * cell of the largest |e_k|).
 */
int32_t set_certified_stop(FuGpuAgmgHandle* h, const double* d_inv_weight, double tol);

/* Number of `solve_device` calls on `h` accepted by the certified test while the 2-norm test
 * alone would have continued. */
uint64_t certified_stops(const FuGpuAgmgHandle* h);

} // namespace fu_agmg_internal

#endif /* FAST_UNSTEADY_GPU_AGMG_INTERNAL_H */
