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
#include "env_settings.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <memory>
#include <vector>

namespace fu_agmg_internal {

/* Serializes the free-memory check on `device` and the allocations that rely on it: the creation
 * of a session, and the buffers a hierarchy rebuild adds (its host work and copies run unlocked).
 * Taken by those two only while shared buffers are on. The session scheduler asks for a device's
 * free memory under it, so the holder must not call the scheduler. */
std::mutex& vram_mutex(int device);

/*
 * Shared read-only device buffers (concurrent storm sessions), one pool per device.
 *
 * A pool is keyed by content: two sessions that upload the same bytes to one device get the same
 * buffer, with a reference count. Only arrays no kernel writes may go through it. A matching key
 * (length and a 128-bit digest) is confirmed byte for byte against the immutable upload image before it is
 * shared, so a session can never read another mesh's data. Off by default: `shared_upload` is
 * then a plain allocate-and-copy and no digest is formed.
 */
void set_shared_buffers(bool on);
bool shared_buffers();

/* Allocate (or share) a device copy of `bytes` host bytes on the current device. */
struct SharedDigest;
// Only pass an owner when its lifetime guarantees *src cannot change or be recycled.
// Entries keep a weak reference, never extending the caller's raw-array lifetime.
cudaError_t shared_upload(void** d_ptr, const void* src, size_t bytes,
                          const std::shared_ptr<const void>& owner = {},
                          const SharedDigest* known = nullptr);

/* What a pool knows an array by. */
struct SharedDigest {
    size_t bytes;
    uint64_t lo, hi;
};
SharedDigest shared_digest(const void* src, size_t bytes);

/* Bytes of these host arrays that the pool of `device` already holds (digest match). */
uint64_t shared_resident_bytes(int device, const std::vector<SharedDigest>& arrays);

/* Release a device buffer: drop one reference of a pool buffer, or free any other. */
void release_buffer(void* d_ptr);

/* Pool telemetry: bytes resident on the device and bytes sharing avoided allocating, now and at
 * their highest since the plugin was loaded. A negative `device` adds up every device's. */
struct SharedPoolStats {
    uint64_t resident, saved, resident_peak, saved_peak;
};
SharedPoolStats shared_pool_stats(int device);

/* Bind an externally owned CUDA stream to `h` (preserved across internal rebuilds). */
void bind_external_stream(FuGpuAgmgHandle* h, cudaStream_t stream);

/*
 * Device buffers, pinned host buffers, stream and events that short-lived handles pass on, one
 * after the other. A step's local solves each need a handle of their own; creating and freeing all
 * of it every time costs more than the solve, and the frees wait for the other storms' work.
 *
 * Only memory moves between handles, never solver state, so a handle with lent parts computes
 * exactly what a fresh one computes. Lend right after `fu_gpu_agmg_create`, to one live handle at
 * a time, and destroy the parts after the last handle.
 */
struct SolverParts;
SolverParts* create_parts();
void destroy_parts(SolverParts* parts);
void lend_parts(FuGpuAgmgHandle* h, SolverParts* parts);

/* Enable or disable VRAM-active buffer deduplication and 32-row active-tile masks on `h`. */
void set_vram_active(FuGpuAgmgHandle* h, bool active);
struct RefreshCounts { uint64_t full = 0, skipped = 0, retries = 0; };
void set_selective_refresh(FuGpuAgmgHandle* h, bool on);
RefreshCounts refresh_counts(const FuGpuAgmgHandle* h);
cudaError_t upper_drift(int n, const double* saved, const double* current, double* result, cudaStream_t stream);

/*
 * Point-Jacobi PCG on `h` in place of the multigrid cycle: z = r / diag(A), the same fine matrix, the
 * same stopping tests. No coarse level is built or allocated and a refresh only copies the matrix
 * values. Call right after `fu_gpu_agmg_create`.
 *
 * Jacobi-PCG ends close to its tolerance, where a multigrid cycle overshoots it by a digit or
 * more, so its tolerances (2-norm and certified) are multiplied by `tighten` (0 < tighten <= 1).
 *
 * A solve that has not converged after `max_iters` iterations builds the multigrid hierarchy and
 * is solved again with it at the untightened tolerance. The handle keeps the hierarchy for the next
 * `JACOBI_HOLD` matrix refreshes (twice as many after each further fallback), then returns to
 * Jacobi. If the hierarchy cannot be built (device memory), Jacobi carries on to the handle's own
 * iteration cap.
 */
struct JacobiOptions {
    int32_t max_iters = 64;
    double tighten = 1.0;
};
void set_jacobi(FuGpuAgmgHandle* h, const JacobiOptions& opts);

/* Solves run with Jacobi on `h`, their iterations, the most one took, and the fallbacks. */
struct JacobiStats {
    uint64_t solves, iters, max_iters, fallbacks, no_memory;
};
JacobiStats jacobi_stats(const FuGpuAgmgHandle* h);

// A fine-level Jacobi solve retains the previous correction as a guarded initial
// guess. Its iteration count also determines the next convergence-check batch.
// Import holds these on the host until the first level upload has allocated d_x.
struct JacobiSeed {
    std::vector<double> x;
    int32_t last = 0, last_full = 0, base = 0, failures = 0, sticky_solves = 0, next_check = 0;
    bool has_base = false, has_full_base = false, sticky = false;
    double scale = 1.0;
};
int32_t export_jacobi_seed(FuGpuAgmgHandle* h, JacobiSeed& out);
int32_t import_jacobi_seed(FuGpuAgmgHandle* h, const JacobiSeed& in);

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

/* Bound forms of the certified stop (`FU_GPU_DW_CERT_*` in the public header). */
constexpr int32_t FU_CERT_LEGACY_FLOOR = FU_GPU_DW_CERT_LEGACY_FLOOR;
constexpr int32_t FU_CERT_ROW_SUM = FU_GPU_DW_CERT_ROW_SUM;
constexpr int32_t FU_CERT_SCHUR_COLLATZ = FU_GPU_DW_CERT_SCHUR_COLLATZ;
constexpr int32_t FU_CERT_ENCLOSURE = FU_GPU_DW_CERT_ENCLOSURE;

/*
 * Select the bound the certified stop evaluates (default FU_CERT_LEGACY_FLOOR):
 *  - FU_CERT_LEGACY_FLOOR: max_i |r_i| * d_inv_weight[i] (any weights; the engine's
 *    1 / max(A_i, 0.1 |Omega_i|) floor is not a proven bound on sliver and dry cells);
 *  - FU_CERT_ROW_SUM (Fix 1): d_inv_weight[i] = 1 / s_i with s_i = (A 1)_i, or -1 where s_i has
 *    no margin (then there is no bound, also at r_i == 0); bound max_i |r_i| / s_i;
 *  - FU_CERT_SCHUR_COLLATZ (Fix 2): as Fix 1 plus `d_cand` (length n, 1 = sliver or dry cell);
 *    each solve picks an independent set S of candidates on the level-0 operator and bounds
 *    |e|_inf by rho + max_{j in S} |r_j| / A_jj with
 *    rho = max_{k not in S} (|r_k| + sum_{j in S} (-A_kj) |r_j| / A_jj) / s_k,
 *    finite on coupled dry cells (s_j = 0). See `cert_schur_collatz_partial_kernel`;
 *  - FU_CERT_ENCLOSURE: the solve stops as with FU_CERT_SCHUR_COLLATZ, and the solution it is about
 *    to return then has to pass the check of `cert_enclosure.h` on the level-0 operator, the right
 *    side and the solution themselves. It relies on none of the weights and margins above. Where it
 *    fails, the solve iterates on for a few rounds; `enclosure_stats` counts both outcomes.
 */
int32_t set_certified_stop_mode(FuGpuAgmgHandle* h, int32_t mode, const uint8_t* d_cand, int32_t n);

/*
 * FAST_UNSTEADY_GPU_AMG_CERT_STRICT (read at handle creation; default off). On, the solver forms
 * its Q0.16 smoother weights with a round-down division, and a DW session's certified stop uses
 * the Schur-Collatz bound. Off, weights use the stored reciprocal and the stop uses the legacy
 * floor, which is a fast heuristic and not a bound on sliver and dry cells.
 * FAST_UNSTEADY_GPU_DW_CERT_MODE, when set, chooses the stop's bound by itself.
 */
bool cert_strict();

/* Reads a FU_CERT_* form by name (`name` is the variable); unset leaves `mode`. */
void read_cert_mode(fu_env::Reader& env, const char* name, int32_t& mode);

/* The certified-stop form `cert_strict()` selects (FU_CERT_*). */
inline int32_t default_cert_mode() {
    return cert_strict() ? FU_CERT_SCHUR_COLLATZ : FU_CERT_LEGACY_FLOOR;
}

/* Record the time step of the coming refresh and solves (frozen-P dt-ratio guard). */
void note_step_dt(FuGpuAgmgHandle* h, double dt);

/* Escalation / certificate / rebuild-guard telemetry of `h` (host counters only; no sync). */
void policy_stats(const FuGpuAgmgHandle* h, FuGpuDwSolverStats* out);

/* Solves whose returned solution passed the enclosure check, those accepted without it, and the
 * iterations spent after a first failed check (all solves since create; host counters only). */
struct EnclosureStats {
    uint64_t shown, not_shown, extra_iters;
};
EnclosureStats enclosure_stats(const FuGpuAgmgHandle* h);

/* Number of `solve_device` calls on `h` accepted by the certified test while the 2-norm test
 * alone would have continued. */
uint64_t certified_stops(const FuGpuAgmgHandle* h);

} // namespace fu_agmg_internal

#endif /* FAST_UNSTEADY_GPU_AGMG_INTERNAL_H */
