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

/* Return VRAM bytes currently allocated by `h`. */
uint64_t vram_used_bytes(const FuGpuAgmgHandle* h);

/* Return conservative VRAM estimate (bytes) for an AGMG hierarchy on (n, upper_nnz). */
uint64_t estimate_vram_bytes(int32_t n, int32_t upper_nnz);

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
 * Reads new fine diagonals directly from `d_upper_values[d_upper_row_ptr[i]]` (`refresh_kind_out = 1`),
 * automatically falling back to full rebuild (`refresh_kind_out = 0`) if any fine or coarse
 * diagonal becomes non-positive or non-finite.
 */
int32_t refresh_diag_from_upper_device(FuGpuAgmgHandle* h,
                                       const double* d_upper_values,
                                       const int32_t* d_upper_row_ptr,
                                       int32_t& refresh_kind_out,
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
                     int32_t& refresh_kind_io,
                     int32_t& iters_out,
                     int32_t& used_k_out,
                     bool& converged_out,
                     double& solve_ms_out,
                     double& extra_rebuild_ms_out);

} // namespace fu_agmg_internal

#endif /* FAST_UNSTEADY_GPU_AGMG_INTERNAL_H */
