// MIT License — Zero-Dependency CUDA 12.x Multi-Level Pairwise-Aggregation
// GPU AGMG-FCG/PCG Shared-Library Plugin (`libfast_unsteady_gpu_agmg.{so,dll}`)
//
// Ported from the verified P06 kill-test (`working/kill-tests/kt0b-gpu-agmg/kt0b_cuda_agmg.cu`)
// with zero external library dependencies beyond CUDA Runtime (`cudart`).
//
// Key properties:
//   - Accepts 0-based upper-triangle CSR directly from `fast_unsteady_linalg::CsrPattern`.
//   - Exact unscaled FP64 Notay (2010) double-pairwise aggregation with Napov-Notay (2012)
//     2x2 quality bound (preserves exact constant near-nullspace 1 in range(P)).
//   - Automatic O(N) in-VRAM coarse-diagonal refresh when off-diagonals are bitwise unchanged
//     (and zero-cost skip when all entries are bitwise equal).
//   - Adaptive cycle switching on the same uploaded hierarchy:
//       V-cycle + cheb2 + PCG  --->  K-top2 (0x6) + cheb4k3 + FCG(1)
//   - MP-SafeF32-All row-normalized FP32 smoothers with full FP64 residuals, Krylov, and
//     coarsest dense Cholesky (100% immune to FP32 diagonal absorption at 1e16x contrast).
//   - Pre-allocation VRAM MemoryBudget enforcement with clean error reporting (never exits).

#define FU_GPU_AGMG_EXPORTS
#include "agmg_plugin.h"
#include "agmg_internal.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_last_error;

static void set_error(std::string* slot, const std::string& msg) {
    g_last_error = msg;
    if (slot) *slot = msg;
}

static int32_t cuda_fail(std::string* slot, cudaError_t err, const char* expr, int line) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error at agmg_plugin.cu:%d (%s): %s",
                  line, expr, cudaGetErrorString(err));
    set_error(slot, buf);
    return FU_GPU_AGMG_ERR_CUDA;
}

#define CUDA_TRY(slot_ptr, call)                                  \
    do {                                                          \
        cudaError_t err__ = (call);                               \
        if (err__ != cudaSuccess) {                               \
            return cuda_fail((slot_ptr), err__, #call, __LINE__); \
        }                                                         \
    } while (0)

static inline uint64_t f64_bits(double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(double));
    return b;
}

// ============================================================================
// Host CSR & Unscaled FP64 Notay Double-Pairwise Aggregation
// ============================================================================

struct HostCsr {
    int32_t n = 0;
    int32_t nnz = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> diag;
    std::vector<int32_t> diag_pos;
    std::vector<double> l1_inv_diag;
    std::vector<double> jac_inv_diag;
};

struct HostLevel {
    HostCsr A;
    std::vector<int32_t> agg;
    std::vector<int32_t> agg_ptr;
    std::vector<int32_t> agg_members;
    // Gather CSR mapping fine (level l-1) full-CSR entries that sum into each coarse entry of A.
    // Empty on level 0; on level l >= 1, src_ptr has length A.nnz + 1.
    std::vector<int32_t> coarse_src_ptr;
    std::vector<int32_t> coarse_src_idx;
    int32_t n_coarse = 0;
};

static void populate_csr_diags(HostCsr& M) {
    M.diag.assign(M.n, 1.0);
    M.diag_pos.assign(M.n, -1);
    M.l1_inv_diag.assign(M.n, 1.0);
    M.jac_inv_diag.assign(M.n, 1.0);
    for (int32_t i = 0; i < M.n; ++i) {
        double off_abs = 0.0;
        double d = 1.0;
        int32_t dpos = M.row_ptr[i];
        for (int32_t k = M.row_ptr[i]; k < M.row_ptr[i + 1]; ++k) {
            if (M.col_idx[k] == i) {
                d = M.val[k];
                dpos = k;
            } else {
                off_abs += std::fabs(M.val[k]);
            }
        }
        M.diag[i] = d;
        M.diag_pos[i] = dpos;
        M.jac_inv_diag[i] = (d > 1e-300) ? (1.0 / d) : 0.0;
        double d_l1 = d + off_abs;
        M.l1_inv_diag[i] = (d_l1 > 1e-300) ? (1.0 / d_l1) : 0.0;
    }
}

// Expand 0-based upper-triangle CSR (diagonal first per row) into full symmetric CSR,
// omitting exact-zero off-diagonal entries so isolated dry cells have empty neighbor lists.
// Also builds `full_from_upper` (length `out.nnz`) and `upper_in_full` (length `u_row_ptr[n]`)
// for O(nnz) atomic-free GPU level-0 value refresh across timesteps.
static int32_t expand_upper_to_full_csr(int32_t n,
                                        const std::vector<int32_t>& u_row_ptr,
                                        const std::vector<int32_t>& u_col_idx,
                                        const double* u_val,
                                        HostCsr& out,
                                        std::vector<int32_t>& full_from_upper,
                                        std::vector<uint8_t>& upper_in_full,
                                        std::string* err) {
    int32_t u_nnz = u_row_ptr[n];
    upper_in_full.assign(static_cast<size_t>(u_nnz), 0);
    std::vector<int32_t> deg(n, 1); // Always include diagonal
    for (int32_t i = 0; i < n; ++i) {
        int32_t start = u_row_ptr[i];
        int32_t end = u_row_ptr[i + 1];
        double d = u_val[start];
        if (!std::isfinite(d) || d <= 0.0) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "non-positive or non-finite diagonal pivot at row %d (%g)", i, d);
            set_error(err, buf);
            return FU_GPU_AGMG_ERR_ZERO_PIVOT;
        }
        upper_in_full[start] = 1;
        for (int32_t k = start + 1; k < end; ++k) {
            double v = u_val[k];
            if (!std::isfinite(v)) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "non-finite off-diagonal entry at row %d", i);
                set_error(err, buf);
                return FU_GPU_AGMG_ERR_INVALID_ARG;
            }
            // Keep all fixed-pattern off-diagonals (even if initially 0.0 on dry faces) so
            // in-VRAM frozen-P Galerkin refresh handles advancing wetting fronts without rebuilds.
            int32_t j = u_col_idx[k];
            deg[i]++;
            deg[j]++;
            upper_in_full[k] = 1;
        }
    }

    out.n = n;
    out.row_ptr.resize(static_cast<size_t>(n) + 1);
    out.row_ptr[0] = 0;
    int64_t acc = 0;
    for (int32_t i = 0; i < n; ++i) {
        acc += deg[i];
        if (acc > INT32_MAX) {
            set_error(err, "expanded symmetric CSR nnz exceeds INT32_MAX");
            return FU_GPU_AGMG_ERR_PATTERN;
        }
        out.row_ptr[i + 1] = static_cast<int32_t>(acc);
    }
    out.nnz = static_cast<int32_t>(acc);
    out.col_idx.resize(static_cast<size_t>(out.nnz));
    out.val.resize(static_cast<size_t>(out.nnz));
    full_from_upper.resize(static_cast<size_t>(out.nnz));

    std::vector<int32_t> cursor(out.row_ptr.begin(), out.row_ptr.begin() + n);
    // Ascending row sweep: lower entries (j < i) arrive in strictly ascending order in row j,
    // then diagonal (i), then upper entries (j > i) which are already sorted.
    for (int32_t i = 0; i < n; ++i) {
        int32_t start = u_row_ptr[i];
        int32_t end = u_row_ptr[i + 1];
        // Diagonal entry for row i (all lower entries j < i have already been written to row i)
        int32_t pos_d = cursor[i]++;
        out.col_idx[pos_d] = i;
        out.val[pos_d] = u_val[start];
        full_from_upper[pos_d] = start;
        for (int32_t k = start + 1; k < end; ++k) {
            double v = u_val[k];
            int32_t j = u_col_idx[k];
            int32_t pos_i = cursor[i]++;
            out.col_idx[pos_i] = j;
            out.val[pos_i] = v;
            full_from_upper[pos_i] = k;
            int32_t pos_j = cursor[j]++;
            out.col_idx[pos_j] = i;
            out.val[pos_j] = v;
            full_from_upper[pos_j] = k;
        }
    }
    populate_csr_diags(out);
    return FU_GPU_AGMG_OK;
}

static HostCsr build_galerkin_boolean(const HostCsr& A,
                                      const std::vector<int32_t>& agg,
                                      int32_t n_c,
                                      std::vector<int32_t>& agg_ptr,
                                      std::vector<int32_t>& agg_members,
                                      std::vector<int32_t>* out_src_ptr = nullptr,
                                      std::vector<int32_t>* out_src_idx = nullptr) {
    agg_ptr.assign(static_cast<size_t>(n_c) + 1, 0);
    for (int32_t i = 0; i < A.n; ++i) {
        if (agg[i] >= 0) agg_ptr[agg[i] + 1]++;
    }
    for (int32_t I = 0; I < n_c; ++I) agg_ptr[I + 1] += agg_ptr[I];
    agg_members.resize(static_cast<size_t>(agg_ptr[n_c]));
    std::vector<int32_t> write_pos = agg_ptr;
    for (int32_t i = 0; i < A.n; ++i) {
        int32_t I = agg[i];
        if (I >= 0) agg_members[write_pos[I]++] = i;
    }

    HostCsr Ac;
    Ac.n = n_c;
    Ac.row_ptr.assign(static_cast<size_t>(n_c) + 1, 0);
    Ac.col_idx.reserve(static_cast<size_t>(n_c) * 8);
    Ac.val.reserve(static_cast<size_t>(n_c) * 8);

    const bool build_map = (out_src_ptr != nullptr && out_src_idx != nullptr);
    if (build_map) {
        out_src_ptr->clear();
        out_src_ptr->reserve(static_cast<size_t>(n_c) * 8 + 1);
        out_src_ptr->push_back(0);
        out_src_idx->clear();
        out_src_idx->reserve(static_cast<size_t>(A.nnz));
    }

    std::vector<int32_t> marker(n_c, -1);
    std::vector<double> acc(n_c, 0.0);
    std::vector<int32_t> cnt(build_map ? static_cast<size_t>(n_c) : 0, 0);
    std::vector<int32_t> src_cursor(build_map ? static_cast<size_t>(n_c) : 0, 0);
    std::vector<int32_t> row_cols;
    row_cols.reserve(64);
    std::vector<std::pair<int32_t, int32_t>> row_pairs;
    if (build_map) row_pairs.reserve(128);

    for (int32_t I = 0; I < n_c; ++I) {
        row_cols.clear();
        if (build_map) row_pairs.clear();
        for (int32_t p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
            int32_t i = agg_members[p];
            for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                int32_t J = agg[A.col_idx[k]];
                if (J < 0) continue;
                if (marker[J] != I) {
                    marker[J] = I;
                    acc[J] = A.val[k];
                    if (build_map) cnt[J] = 1;
                    row_cols.push_back(J);
                } else {
                    acc[J] += A.val[k];
                    if (build_map) cnt[J]++;
                }
                if (build_map) row_pairs.push_back({J, k});
            }
        }
        std::sort(row_cols.begin(), row_cols.end());
        int32_t total_src = build_map ? out_src_ptr->back() : 0;
        for (int32_t J : row_cols) {
            double v = acc[J];
            if (build_map || J == I || v != 0.0) {
                Ac.col_idx.push_back(J);
                Ac.val.push_back(v);
                if (build_map) {
                    src_cursor[J] = total_src;
                    total_src += cnt[J];
                    out_src_ptr->push_back(total_src);
                }
            }
        }
        if (build_map) {
            out_src_idx->resize(static_cast<size_t>(total_src));
            for (const auto& pr : row_pairs) {
                (*out_src_idx)[static_cast<size_t>(src_cursor[pr.first]++)] = pr.second;
            }
        }
        Ac.row_ptr[I + 1] = static_cast<int32_t>(Ac.col_idx.size());
    }
    Ac.nnz = static_cast<int32_t>(Ac.col_idx.size());
    populate_csr_diags(Ac);
    return Ac;
}

static int32_t single_pairwise_pass(const HostCsr& A,
                                    double beta,
                                    double mu_max,
                                    std::vector<int32_t>& agg_out) {
    const int32_t n = A.n;
    agg_out.assign(n, -2);

    std::vector<double> max_off(n, 0.0);
    std::vector<double> row_sum(n, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        double mo = 0.0, rs = 0.0;
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int32_t j = A.col_idx[k];
            double v = A.val[k];
            rs += v;
            if (j != i && -v > mo) mo = -v;
        }
        max_off[i] = mo;
        row_sum[i] = (rs > 0.0) ? rs : 0.0;
        if (mo <= 0.0) agg_out[i] = -1;
    }

    auto quality_mu = [&](int32_t i, int32_t j, double w) -> double {
        double ai = A.diag[i], aj = A.diag[j];
        double si = row_sum[i], sj = row_sum[j];
        double s_harm = (si + sj > 0.0) ? (si * sj / (si + sj)) : 0.0;
        double a_harm = (ai + aj > 0.0) ? (ai * aj / (ai + aj)) : 0.0;
        double denom = w + s_harm;
        return (denom > 1e-300) ? (a_harm / denom) : 1e30;
    };

    std::vector<int32_t> m_deg(n, 0);
    int32_t max_m = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (agg_out[i] == -1) continue;
        double thresh_i = beta * max_off[i];
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int32_t j = A.col_idx[k];
            if (j == i || agg_out[j] == -1) continue;
            if (-A.val[k] >= thresh_i) {
                m_deg[j]++;
                if (m_deg[j] > max_m) max_m = m_deg[j];
            }
        }
    }

    std::vector<int32_t> head(static_cast<size_t>(max_m) + 1, -1);
    std::vector<int32_t> prev(n, -1), next(n, -1);
    auto bucket_insert = [&](int32_t u, int32_t d) {
        int32_t h = head[d];
        prev[u] = -1;
        next[u] = h;
        if (h >= 0) prev[h] = u;
        head[d] = u;
    };
    auto bucket_remove = [&](int32_t u, int32_t d) {
        int32_t p = prev[u], nx = next[u];
        if (p >= 0) next[p] = nx;
        else head[d] = nx;
        if (nx >= 0) prev[nx] = p;
        prev[u] = -1;
        next[u] = -1;
    };

    for (int32_t i = n - 1; i >= 0; --i) {
        if (agg_out[i] == -2) bucket_insert(i, m_deg[i]);
    }

    int32_t n_agg = 0;
    int32_t cur_min_m = 0;

    auto decrement_neighbors = [&](int32_t u) {
        double thresh_u = beta * max_off[u];
        for (int32_t k = A.row_ptr[u]; k < A.row_ptr[u + 1]; ++k) {
            int32_t v = A.col_idx[k];
            if (v == u || agg_out[v] != -2) continue;
            if (-A.val[k] >= thresh_u && m_deg[v] > 0) {
                int32_t old_d = m_deg[v];
                bucket_remove(v, old_d);
                m_deg[v] = old_d - 1;
                bucket_insert(v, old_d - 1);
                if (old_d - 1 < cur_min_m) cur_min_m = old_d - 1;
            }
        }
    };

    while (cur_min_m <= max_m) {
        while (cur_min_m <= max_m && head[cur_min_m] < 0) cur_min_m++;
        if (cur_min_m > max_m) break;

        int32_t i = head[cur_min_m];
        bucket_remove(i, cur_min_m);

        int32_t best_j = -1, best_prio = 0;
        double best_mu = 1e30, best_w = -1.0;
        double thresh_i = beta * max_off[i];
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int32_t j = A.col_idx[k];
            if (j == i || agg_out[j] != -2) continue;
            double w = -A.val[k];
            if (w < thresh_i) continue;
            double mu = quality_mu(i, j, w);
            if (mu > mu_max) continue;
            int32_t prio = (w >= beta * max_off[j]) ? 2 : 1;
            if (prio > best_prio ||
                (prio == best_prio && (mu < best_mu - 1e-12 ||
                                       (std::fabs(mu - best_mu) <= 1e-12 && w > best_w)))) {
                best_prio = prio;
                best_mu = mu;
                best_w = w;
                best_j = j;
            }
        }

        if (best_j >= 0) {
            bucket_remove(best_j, m_deg[best_j]);
            agg_out[i] = n_agg;
            agg_out[best_j] = n_agg;
            n_agg++;
            decrement_neighbors(i);
            decrement_neighbors(best_j);
        } else {
            agg_out[i] = n_agg++;
            decrement_neighbors(i);
        }
    }
    return n_agg;
}

static std::vector<HostLevel> build_agmg_hierarchy(HostCsr&& fine_a,
                                                   double beta,
                                                   double mu_max,
                                                   int32_t coarsest_max,
                                                   int32_t max_levels = 16) {
    std::vector<HostLevel> levels;
    HostLevel lvl0;
    lvl0.A = std::move(fine_a);
    levels.push_back(std::move(lvl0));

    for (int32_t l = 0; l < max_levels - 1; ++l) {
        const HostCsr& Af = levels[l].A;
        if (Af.n <= coarsest_max) break;

        std::vector<int32_t> agg1;
        int32_t n1 = single_pairwise_pass(Af, beta, mu_max, agg1);
        if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) {
            n1 = single_pairwise_pass(Af, 0.10, 10.0, agg1);
            if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) break;
        }

        std::vector<int32_t> dummy_ptr, dummy_mem;
        HostCsr Ahalf = build_galerkin_boolean(Af, agg1, n1, dummy_ptr, dummy_mem);

        std::vector<int32_t> agg_final;
        int32_t n_coarse = n1;
        if (n1 > coarsest_max) {
            std::vector<int32_t> agg2;
            int32_t n2 = single_pairwise_pass(Ahalf, beta, mu_max, agg2);
            if (n2 > 0 && n2 < static_cast<int32_t>(0.85 * n1)) {
                agg_final.resize(Af.n);
                for (int32_t i = 0; i < Af.n; ++i) {
                    agg_final[i] = (agg1[i] >= 0) ? agg2[agg1[i]] : -1;
                }
                n_coarse = n2;
            } else {
                agg_final = std::move(agg1);
            }
        } else {
            agg_final = std::move(agg1);
        }

        std::vector<int32_t> agg_ptr, agg_members, coarse_src_ptr, coarse_src_idx;
        HostCsr Ac = build_galerkin_boolean(Af, agg_final, n_coarse, agg_ptr, agg_members,
                                            &coarse_src_ptr, &coarse_src_idx);

        levels[l].agg = std::move(agg_final);
        levels[l].agg_ptr = std::move(agg_ptr);
        levels[l].agg_members = std::move(agg_members);
        levels[l].n_coarse = n_coarse;

        HostLevel next_lvl;
        next_lvl.A = std::move(Ac);
        next_lvl.coarse_src_ptr = std::move(coarse_src_ptr);
        next_lvl.coarse_src_idx = std::move(coarse_src_idx);
        levels.push_back(std::move(next_lvl));
    }
    return levels;
}

// ============================================================================
// CUDA Device Kernels
// ============================================================================

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double block_reduce_sum(double val) {
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? smem[lane] : 0.0;
    // Prevent warps > 0 from re-entering a back-to-back block_reduce_sum and
    // overwriting smem[wid] before warp 0 has finished reading smem[lane].
    __syncthreads();
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// Fused SpMV + 2 dot products: q = A * d; out[0] += d^T q; out[1] += d^T r
__global__ void spmv_and_2dots_kernel(int n,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const double* __restrict__ val,
                                      const double* __restrict__ d,
                                      const double* __restrict__ r,
                                      double* __restrict__ q,
                                      double* __restrict__ out_dots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double dq = 0.0, dr = 0.0;
    if (i < n) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        double sum = 0.0;
        for (int k = start; k < end; ++k) sum += val[k] * __ldg(&d[col_idx[k]]);
        q[i] = sum;
        double di = d[i];
        dq = di * sum;
        dr = di * r[i];
    }
    double bdq = block_reduce_sum(dq);
    double bdr = block_reduce_sum(dr);
    if (threadIdx.x == 0) {
        atomicAdd(&out_dots[0], bdq);
        atomicAdd(&out_dots[1], bdr);
    }
}

__global__ void spmv_and_3dots_kernel(int n,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const double* __restrict__ val,
                                      const double* __restrict__ c2,
                                      const double* __restrict__ v1,
                                      const double* __restrict__ t,
                                      double* __restrict__ v2,
                                      double* __restrict__ out_dots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double g = 0.0, b = 0.0, a2 = 0.0;
    if (i < n) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        double sum = 0.0;
        for (int k = start; k < end; ++k) sum += val[k] * __ldg(&c2[col_idx[k]]);
        v2[i] = sum;
        double ci = c2[i];
        g = ci * v1[i];
        b = ci * sum;
        a2 = ci * t[i];
    }
    double bg = block_reduce_sum(g);
    double bb = block_reduce_sum(b);
    double ba = block_reduce_sum(a2);
    if (threadIdx.x == 0) {
        atomicAdd(&out_dots[0], bg);
        atomicAdd(&out_dots[1], bb);
        atomicAdd(&out_dots[2], ba);
    }
}

__global__ void dot_kernel(int n, const double* __restrict__ a, const double* __restrict__ b,
                           double* __restrict__ out_scalar) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = (i < n) ? (a[i] * b[i]) : 0.0;
    double s = block_reduce_sum(v);
    if (threadIdx.x == 0) atomicAdd(out_scalar, s);
}

__global__ void residual_and_norm2_kernel(int n,
                                          const int32_t* __restrict__ row_ptr,
                                          const int32_t* __restrict__ col_idx,
                                          const double* __restrict__ val,
                                          const double* __restrict__ b,
                                          const double* __restrict__ x,
                                          double* __restrict__ r,
                                          double* __restrict__ out_rr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double r2 = 0.0;
    if (i < n) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        double ax = 0.0;
        for (int k = start; k < end; ++k) ax += val[k] * __ldg(&x[col_idx[k]]);
        double ri = b[i] - ax;
        r[i] = ri;
        r2 = ri * ri;
    }
    double br2 = block_reduce_sum(r2);
    if (threadIdx.x == 0) atomicAdd(out_rr, br2);
}

// Ping-pong FCG(1) orthogonalization: d_cur = w - (wq / gamma_prev) * d_prev
__global__ void fcg1_ortho_kernel(int n, const double* __restrict__ w,
                                  const double* __restrict__ d_prev,
                                  const double* __restrict__ wq_ptr,
                                  const double* __restrict__ gamma_prev_ptr,
                                  double* __restrict__ d_cur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double g = *gamma_prev_ptr;
    double wq = *wq_ptr;
    double coeff = (isfinite(g) && g > 1e-300 && isfinite(wq)) ? (wq / g) : 0.0;
    d_cur[i] = (isfinite(coeff) && coeff != 0.0) ? (w[i] - coeff * d_prev[i]) : w[i];
}

// PCG direction update: p = w + (rz_new / rz_old) * p
__global__ void pcg_p_update_kernel(int n, const double* __restrict__ w,
                                    const double* __restrict__ rz_new_ptr,
                                    double rz_old,
                                    double* __restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rz_new = *rz_new_ptr;
    double beta = (isfinite(rz_old) && rz_old > 1e-300 && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0;
    p[i] = (isfinite(beta) && beta != 0.0) ? (w[i] + beta * p[i]) : w[i];
}

// Fused x += alpha * d; r -= alpha * q; out_rr += r_new^2
__global__ void fcg_update_xr_norm_kernel(int n,
                                          const double* __restrict__ dots,
                                          const double* __restrict__ d,
                                          const double* __restrict__ q,
                                          double* __restrict__ x,
                                          double* __restrict__ r,
                                          double* __restrict__ out_rr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double gamma = dots[0];
    double delta = dots[1];
    double alpha = (isfinite(gamma) && gamma > 1e-300 && isfinite(delta)) ? (delta / gamma) : 0.0;
    bool apply = isfinite(alpha) && alpha != 0.0;
    double r2 = 0.0;
    if (i < n) {
        double rn = r[i];
        if (apply) {
            x[i] += alpha * d[i];
            rn -= alpha * q[i];
            r[i] = rn;
        }
        r2 = rn * rn;
    }
    double br2 = block_reduce_sum(r2);
    if (threadIdx.x == 0) atomicAdd(out_rr, br2);
}

__global__ void kcycle_step1_res_kernel(int n, const double* __restrict__ dots1,
                                        const double* __restrict__ b,
                                        const double* __restrict__ v1,
                                        double* __restrict__ t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rho1 = dots1[0], alpha1 = dots1[1];
    double s = (isfinite(rho1) && rho1 > 1e-300 && isfinite(alpha1)) ? (alpha1 / rho1) : 0.0;
    t[i] = (isfinite(s) && s != 0.0) ? (b[i] - s * v1[i]) : b[i];
}

__global__ void kcycle_combine_kernel(int n, const double* __restrict__ dots1,
                                      const double* __restrict__ dots2,
                                      const double* __restrict__ c1,
                                      const double* __restrict__ c2,
                                      double* __restrict__ e_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rho1 = dots1[0], alpha1 = dots1[1];
    double gamma = dots2[0], beta = dots2[1], alpha2 = dots2[2];
    double eta2 = 0.0, eta1 = 0.0;
    if (isfinite(rho1) && rho1 > 1e-300 && isfinite(alpha1)) {
        double rho2_tilde = (isfinite(beta) && isfinite(gamma)) ? (beta - (gamma / rho1) * gamma) : 0.0;
        if (isfinite(rho2_tilde) && isfinite(alpha2) && beta > 1e-300 && rho2_tilde > 1e-24 * beta) {
            double e2 = alpha2 / rho2_tilde;
            if (isfinite(e2)) eta2 = e2;
        }
        double e1 = (eta2 != 0.0) ? ((alpha1 - eta2 * gamma) / rho1) : (alpha1 / rho1);
        if (isfinite(e1)) eta1 = e1;
    }
    double out = 0.0;
    if (eta1 != 0.0) out += eta1 * c1[i];
    if (eta2 != 0.0) out += eta2 * c2[i];
    e_out[i] = out;
}

// Smoothers
__global__ void smooth_init_f64_kernel(int n, double omega,
                                       const double* __restrict__ inv_d,
                                       const double* __restrict__ b,
                                       double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = omega * inv_d[i] * b[i];
}

__global__ void smooth_step_f64_kernel(int n, double omega,
                                       const int32_t* __restrict__ row_ptr,
                                       const int32_t* __restrict__ col_idx,
                                       const double* __restrict__ val,
                                       const double* __restrict__ inv_d,
                                       const double* __restrict__ b,
                                       const double* __restrict__ x_in,
                                       double* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double ax = 0.0;
    for (int k = start; k < end; ++k) ax += val[k] * __ldg(&x_in[col_idx[k]]);
    x_out[i] = x_in[i] + omega * inv_d[i] * (b[i] - ax);
}

__global__ void smooth_step_mp_safe_f32_kernel(int n, float omega,
                                               const int32_t* __restrict__ row_ptr,
                                               const int32_t* __restrict__ col_idx,
                                               const float* __restrict__ val_norm_f32,
                                               const float* __restrict__ b_scaled_f32,
                                               const float* __restrict__ x_in,
                                               float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_norm_f32[k] * __ldg(&x_in[col_idx[k]]);
    x_out[i] = x_in[i] + omega * (b_scaled_f32[i] - ax);
}

__global__ void smooth_step_mp_safe_f32_to_f64_kernel(int n, float omega,
                                                      const int32_t* __restrict__ row_ptr,
                                                      const int32_t* __restrict__ col_idx,
                                                      const float* __restrict__ val_norm_f32,
                                                      const float* __restrict__ b_scaled_f32,
                                                      const float* __restrict__ x_in,
                                                      double* __restrict__ x_out_f64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_norm_f32[k] * __ldg(&x_in[col_idx[k]]);
    x_out_f64[i] = static_cast<double>(x_in[i] + omega * (b_scaled_f32[i] - ax));
}

__global__ void scale_f64_to_f32_kernel(int n, const double* __restrict__ inv_d,
                                        const double* __restrict__ b,
                                        float* __restrict__ b_scaled,
                                        float* __restrict__ x_init, float omega0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float bs = static_cast<float>(inv_d[i] * b[i]);
        b_scaled[i] = bs;
        x_init[i] = omega0 * bs;
    }
}

__global__ void scale_b_only_f32_kernel(int n, const double* __restrict__ inv_d,
                                        const double* __restrict__ b,
                                        float* __restrict__ b_scaled) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b_scaled[i] = static_cast<float>(inv_d[i] * b[i]);
}

__global__ void smooth_pre_cheb2_mp_safe_f32_kernel(int n, float w_sum, float w_prod,
                                                    const int32_t* __restrict__ row_ptr,
                                                    const int32_t* __restrict__ col_idx,
                                                    const float* __restrict__ val_norm_f32,
                                                    const float* __restrict__ b_scaled_f32,
                                                    float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ab = 0.0f;
    for (int k = start; k < end; ++k) ab += val_norm_f32[k] * __ldg(&b_scaled_f32[col_idx[k]]);
    x_out[i] = w_sum * b_scaled_f32[i] - w_prod * ab;
}

// ----------------------------------------------------------------------------
// Opt-in T6 smoother operator (FU_GPU_AGMG_PREC_MP_T6_BF16)
//
//   w_ij = bf16(max(-A_ij, 0))            one value per symmetric pair
//   m_i  = bf16(max(sum_j A_ij, 0))       row sum including the diagonal
//   (A~ x)_i = m_i x_i + sum_j w_ij (x_i - x_j),    D~_i = m_i + sum_j w_ij
//
// Stored weights and masses are non-negative and symmetric, so the operator they define is
// symmetric positive semi-definite whatever their contrast, and rho(D~^-1 A~) <= 2. The
// diagonal is never stored: each kernel sums D~_i from the stored values. These statements
// concern the stored numbers, not the FP32 rounding of a sweep. The outer residual and the
// Krylov method still use the FP64 matrix.
// ----------------------------------------------------------------------------

// FP32 to BF16, round to nearest with ties to even. Negative values and NaN give zero.
__device__ __forceinline__ uint16_t bf16_from_f32_nonneg(float f) {
    if (!(f > 0.0f)) return 0;
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ float t6_divide(float num, float diag) {
    return (diag > 0.0f) ? (num / diag) : 0.0f;
}

__device__ __forceinline__ float t6_diagonal(int i, const int32_t* row_ptr,
                                             const uint16_t* w_bf16, const uint16_t* m_bf16) {
    float d = bf16_to_f32(m_bf16[i]);
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) d += bf16_to_f32(w_bf16[k]);
    return d;
}

// (A~ x)_i; `diag` receives D~_i, summed in the same order as `t6_diagonal`.
__device__ __forceinline__ float t6_row_apply(int i, const int32_t* row_ptr, const int32_t* col_idx,
                                              const uint16_t* w_bf16, const uint16_t* m_bf16,
                                              const float* x, float& diag) {
    float xi = __ldg(&x[i]);
    float mi = bf16_to_f32(m_bf16[i]);
    float d = mi;
    float ax = mi * xi;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        float w = bf16_to_f32(__ldg(&w_bf16[k]));
        d += w;
        ax += w * (xi - __ldg(&x[col_idx[k]]));
    }
    diag = d;
    return ax;
}

// Rebuild the stored weights and masses of one level from its FP64 values. Both halves of a
// pair take the value in the lower-numbered row, so they get identical bits even where two
// Galerkin sums differ in the last place. The diagonal slot holds weight zero.
__global__ void t6_pack_level_kernel(int n,
                                     const int32_t* __restrict__ row_ptr,
                                     const int32_t* __restrict__ col_idx,
                                     const double* __restrict__ val,
                                     uint16_t* __restrict__ w_bf16,
                                     uint16_t* __restrict__ m_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double row_sum = 0.0;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        int j = col_idx[k];
        double a = val[k];
        if (j == i) {
            row_sum += a;
            w_bf16[k] = 0;
            continue;
        }
        if (j < i) {
            for (int q = row_ptr[j]; q < row_ptr[j + 1]; ++q) {
                if (col_idx[q] == i) {
                    a = val[q];
                    break;
                }
            }
        }
        row_sum += a;
        w_bf16[k] = bf16_from_f32_nonneg(static_cast<float>(-a));
    }
    m_bf16[i] = bf16_from_f32_nonneg(static_cast<float>(row_sum));
}

// b_f32 = fl32(b); x = omega0 * D~^-1 b (the first sweep from a zero guess).
__global__ void t6_first_sweep_kernel(int n, float omega0,
                                      const int32_t* __restrict__ row_ptr,
                                      const uint16_t* __restrict__ w_bf16,
                                      const uint16_t* __restrict__ m_bf16,
                                      const double* __restrict__ b,
                                      float* __restrict__ b_f32,
                                      float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float bf = static_cast<float>(b[i]);
    b_f32[i] = bf;
    x_out[i] = omega0 * t6_divide(bf, t6_diagonal(i, row_ptr, w_bf16, m_bf16));
}

// Fused two-step Chebyshev pre-smoother from a zero guess, with y = D~^-1 b:
//   x = (omega1 + omega2) y - omega1 omega2 D~^-1 A~ y
__global__ void t6_smooth_pre_cheb2_kernel(int n, float w_sum, float w_prod,
                                           const int32_t* __restrict__ row_ptr,
                                           const int32_t* __restrict__ col_idx,
                                           const uint16_t* __restrict__ w_bf16,
                                           const uint16_t* __restrict__ m_bf16,
                                           const float* __restrict__ y,
                                           float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float diag = 0.0f;
    float ay = t6_row_apply(i, row_ptr, col_idx, w_bf16, m_bf16, y, diag);
    x_out[i] = w_sum * y[i] - w_prod * t6_divide(ay, diag);
}

__global__ void t6_smooth_step_kernel(int n, float omega,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const uint16_t* __restrict__ w_bf16,
                                      const uint16_t* __restrict__ m_bf16,
                                      const float* __restrict__ b_f32,
                                      const float* __restrict__ x_in,
                                      float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float diag = 0.0f;
    float ax = t6_row_apply(i, row_ptr, col_idx, w_bf16, m_bf16, x_in, diag);
    x_out[i] = x_in[i] + omega * t6_divide(b_f32[i] - ax, diag);
}

__global__ void t6_smooth_step_to_f64_kernel(int n, float omega,
                                             const int32_t* __restrict__ row_ptr,
                                             const int32_t* __restrict__ col_idx,
                                             const uint16_t* __restrict__ w_bf16,
                                             const uint16_t* __restrict__ m_bf16,
                                             const float* __restrict__ b_f32,
                                             const float* __restrict__ x_in,
                                             double* __restrict__ x_out_f64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float diag = 0.0f;
    float ax = t6_row_apply(i, row_ptr, col_idx, w_bf16, m_bf16, x_in, diag);
    x_out_f64[i] = static_cast<double>(x_in[i] + omega * t6_divide(b_f32[i] - ax, diag));
}

__global__ void residual_f64_kernel(int n,
                                    const int32_t* __restrict__ row_ptr,
                                    const int32_t* __restrict__ col_idx,
                                    const double* __restrict__ val,
                                    const double* __restrict__ b,
                                    const double* __restrict__ x,
                                    double* __restrict__ r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double ax = 0.0;
    for (int k = start; k < end; ++k) ax += val[k] * __ldg(&x[col_idx[k]]);
    r[i] = b[i] - ax;
}

__global__ void residual_f64_from_f32x_kernel(int n,
                                              const int32_t* __restrict__ row_ptr,
                                              const int32_t* __restrict__ col_idx,
                                              const double* __restrict__ val,
                                              const double* __restrict__ b,
                                              const float* __restrict__ x_f32,
                                              double* __restrict__ r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double ax = 0.0;
    for (int k = start; k < end; ++k) ax += val[k] * static_cast<double>(__ldg(&x_f32[col_idx[k]]));
    r[i] = b[i] - ax;
}

__global__ void restrict_f64_kernel(int n_c,
                                    const int32_t* __restrict__ agg_ptr,
                                    const int32_t* __restrict__ agg_members,
                                    const double* __restrict__ r,
                                    double* __restrict__ b_c) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    int start = agg_ptr[I], end = agg_ptr[I + 1];
    double s = 0.0;
    for (int p = start; p < end; ++p) s += r[agg_members[p]];
    b_c[I] = s;
}

__global__ void prolong_add_f64_kernel(int n, double omega_c,
                                       const int32_t* __restrict__ agg,
                                       const double* __restrict__ e_c,
                                       double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int I = agg[i];
    if (I >= 0) x[i] += omega_c * e_c[I];
}

__global__ void prolong_add_f64_to_f32_kernel(int n, double omega_c,
                                              const int32_t* __restrict__ agg,
                                              const double* __restrict__ e_c,
                                              float* __restrict__ x_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int I = agg[i];
    if (I >= 0) x_f32[i] += static_cast<float>(omega_c * e_c[I]);
}

// ============================================================================
// Fast O(N) GPU Coarse-Diagonal Refresh, Atomic-Free GPU Galerkin Refresh & 1-Block Coarsest Cholesky
// ============================================================================

__global__ void refresh_lvl0_from_upper_kernel(int n,
                                               const int32_t* __restrict__ row_ptr,
                                               const int32_t* __restrict__ col_idx,
                                               const int32_t* __restrict__ full_from_upper,
                                               const double* __restrict__ upper_val,
                                               double* __restrict__ val,
                                               double* __restrict__ diag,
                                               double* __restrict__ jac_inv_d,
                                               double* __restrict__ l1_inv_d,
                                               float* __restrict__ val_norm_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double d = 0.0;
    double off_abs = 0.0;
    for (int k = start; k < end; ++k) {
        double v = __ldg(&upper_val[full_from_upper[k]]);
        val[k] = v;
        if (col_idx[k] == i) {
            d = v;
        } else {
            off_abs += fabs(v);
        }
    }
    diag[i] = d;
    double jac_inv = (d > 1e-300) ? (1.0 / d) : 0.0;
    double d_l1 = d + off_abs;
    double l1_inv = (d_l1 > 1e-300) ? (1.0 / d_l1) : 0.0;
    jac_inv_d[i] = jac_inv;
    l1_inv_d[i] = l1_inv;
    if (val_norm_f32) {
        for (int k = start; k < end; ++k) {
            val_norm_f32[k] = static_cast<float>(val[k] * jac_inv);
        }
    }
}

__global__ void refresh_coarse_galerkin_kernel(int n_c,
                                               const int32_t* __restrict__ c_row_ptr,
                                               const int32_t* __restrict__ c_col_idx,
                                               const int32_t* __restrict__ src_ptr,
                                               const int32_t* __restrict__ src_idx,
                                               const double* __restrict__ fine_val,
                                               double* __restrict__ c_val,
                                               double* __restrict__ c_diag,
                                               double* __restrict__ c_jac_inv_d,
                                               double* __restrict__ c_l1_inv_d,
                                               float* __restrict__ c_val_norm_f32,
                                               int32_t* __restrict__ bad_diag_flag) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    int start = c_row_ptr[I], end = c_row_ptr[I + 1];
    double d = 0.0;
    double off_abs = 0.0;
    for (int k = start; k < end; ++k) {
        int ps = src_ptr[k], pe = src_ptr[k + 1];
        double sum = 0.0;
        for (int p = ps; p < pe; ++p) {
            sum += __ldg(&fine_val[src_idx[p]]);
        }
        c_val[k] = sum;
        if (c_col_idx[k] == I) {
            d = sum;
        } else {
            off_abs += fabs(sum);
        }
    }
    if (!(d > 0.0) || !isfinite(d)) {
        *bad_diag_flag = 1;
    }
    c_diag[I] = d;
    double jac_inv = (d > 1e-300) ? (1.0 / d) : 0.0;
    double d_l1 = d + off_abs;
    double l1_inv = (d_l1 > 1e-300) ? (1.0 / d_l1) : 0.0;
    c_jac_inv_d[I] = jac_inv;
    c_l1_inv_d[I] = l1_inv;
    if (c_val_norm_f32) {
        for (int k = start; k < end; ++k) {
            c_val_norm_f32[k] = static_cast<float>(c_val[k] * jac_inv);
        }
    }
}

__global__ void refresh_diag_lvl0_kernel(int n,
                                         const double* __restrict__ new_diag,
                                         const int32_t* __restrict__ diag_pos,
                                         const int32_t* __restrict__ row_ptr,
                                         double* __restrict__ val,
                                         double* __restrict__ diag,
                                         double* __restrict__ jac_inv_d,
                                         double* __restrict__ l1_inv_d,
                                         double* __restrict__ delta_d,
                                         float* __restrict__ val_norm_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double old_d = diag[i];
    double nd = new_diag[i];
    double dd = nd - old_d;
    delta_d[i] = dd;
    if (dd != 0.0) {
        diag[i] = nd;
        val[diag_pos[i]] = nd;
        double old_l1_inv = l1_inv_d[i];
        double old_l1 = (old_l1_inv > 0.0) ? (1.0 / old_l1_inv) : old_d;
        double new_l1 = old_l1 + dd;
        double new_jac_inv = (nd > 1e-300) ? (1.0 / nd) : 0.0;
        double new_l1_inv = (new_l1 > 1e-300) ? (1.0 / new_l1) : 0.0;
        jac_inv_d[i] = new_jac_inv;
        l1_inv_d[i] = new_l1_inv;
        if (val_norm_f32) {
            int start = row_ptr[i], end = row_ptr[i + 1];
            for (int k = start; k < end; ++k) {
                val_norm_f32[k] = static_cast<float>(val[k] * new_jac_inv);
            }
        }
    }
}

__global__ void refresh_diag_lvl0_from_upper_kernel(int n,
                                                    const double* __restrict__ upper_val,
                                                    const int32_t* __restrict__ upper_row_ptr,
                                                    const int32_t* __restrict__ diag_pos,
                                                    const int32_t* __restrict__ row_ptr,
                                                    double* __restrict__ val,
                                                    double* __restrict__ diag,
                                                    double* __restrict__ jac_inv_d,
                                                    double* __restrict__ l1_inv_d,
                                                    double* __restrict__ delta_d,
                                                    float* __restrict__ val_norm_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double old_d = diag[i];
    double nd = __ldg(&upper_val[upper_row_ptr[i]]);
    double dd = nd - old_d;
    delta_d[i] = dd;
    if (dd != 0.0) {
        diag[i] = nd;
        val[diag_pos[i]] = nd;
        double old_l1_inv = l1_inv_d[i];
        double old_l1 = (old_l1_inv > 0.0) ? (1.0 / old_l1_inv) : old_d;
        double new_l1 = old_l1 + dd;
        double new_jac_inv = (nd > 1e-300) ? (1.0 / nd) : 0.0;
        double new_l1_inv = (new_l1 > 1e-300) ? (1.0 / new_l1) : 0.0;
        jac_inv_d[i] = new_jac_inv;
        l1_inv_d[i] = new_l1_inv;
        if (val_norm_f32) {
            int start = row_ptr[i], end = row_ptr[i + 1];
            for (int k = start; k < end; ++k) {
                val_norm_f32[k] = static_cast<float>(val[k] * new_jac_inv);
            }
        }
    }
}

__global__ void refresh_diag_coarse_kernel(int n_c,
                                           const int32_t* __restrict__ agg_ptr,
                                           const int32_t* __restrict__ agg_members,
                                           const double* __restrict__ delta_fine,
                                           const int32_t* __restrict__ diag_pos,
                                           const int32_t* __restrict__ row_ptr,
                                           double* __restrict__ val,
                                           double* __restrict__ diag,
                                           double* __restrict__ jac_inv_d,
                                           double* __restrict__ l1_inv_d,
                                           double* __restrict__ delta_coarse,
                                           float* __restrict__ val_norm_f32) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double dd = 0.0;
    for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) dd += delta_fine[agg_members[p]];
    delta_coarse[I] = dd;
    if (dd != 0.0) {
        double old_d = diag[I];
        double nd = old_d + dd;
        diag[I] = nd;
        val[diag_pos[I]] = nd;
        double old_l1_inv = l1_inv_d[I];
        double old_l1 = (old_l1_inv > 0.0) ? (1.0 / old_l1_inv) : old_d;
        double new_l1 = old_l1 + dd;
        double new_jac_inv = (nd > 1e-300) ? (1.0 / nd) : 0.0;
        double new_l1_inv = (new_l1 > 1e-300) ? (1.0 / new_l1) : 0.0;
        jac_inv_d[I] = new_jac_inv;
        l1_inv_d[I] = new_l1_inv;
        if (val_norm_f32) {
            int start = row_ptr[I], end = row_ptr[I + 1];
            for (int k = start; k < end; ++k) {
                val_norm_f32[k] = static_cast<float>(val[k] * new_jac_inv);
            }
        }
    }
}

__global__ void coarsest_cholesky_factor_kernel(int n,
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
            if (j <= i) {
                L_row[i * n + j] = val[k];
            }
        }
    }
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            double d = L_row[k * n + k];
            double orig_d = fabs(orig_diag[k]);
            if (!isfinite(d) || d <= 0.0) {
                // Match CPU `DenseCholesky::factorize` proportional pivot shift on ultra-high-contrast
                // coarse levels, avoiding catastrophic 1e+15 Schur-complement blow-up.
                d = fmax(1e-15 * orig_d, 1e-30);
            }
            double s = sqrt(d);
            L_row[k * n + k] = s;
            double inv_v = 1.0 / s;
            inv_diag[k] = inv_v;
            // Broadcast via __shared__ (and omit __restrict__ on cross-thread outputs) so
            // nvcc/cicc cannot PRE-hoist global loads ahead of __syncthreads().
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

// ============================================================================
// Single-Block Shared-Memory Coarse Sub-Cycle Kernel (tiny levels n <= 512)
// ============================================================================

static constexpr int MAX_LEVELS = 16;

struct CoarseLevelDevView {
    int32_t n;
    int32_t n_coarse;
    const int32_t* row_ptr;
    const int32_t* col_idx;
    const double* val;
    const double* inv_d;
    const int32_t* agg;
    const int32_t* agg_ptr;
    const int32_t* agg_members;
    double* x;
    double* tmp;
    double* b;
    double* r;
    double* c1;
    double* v1;
    double* t;
    double* c2;
    double* v2;
};

struct CoarseSubcycleDesc {
    int start_level;
    int num_levels;
    uint32_t kcycle_mask;
    int num_pre;
    int num_post;
    double pre_omegas[3];
    double post_omegas[3];
    double omega_c;
    int coarsest_mode; // 0 = dense Cholesky, 1 = exact diagonal, 2 = iterative cheb
    CoarseLevelDevView lvl[MAX_LEVELS];
    double* L_row;
    double* L_col;
    double* L_inv_diag;
};

__device__ void sb_smooth_pre(const CoarseLevelDevView& L, int num_sweeps, const double omegas[3],
                              const double* b_in, double* x_out) {
    int n = L.n;
    double w0 = omegas[0];
    double* dst = (num_sweeps == 1) ? x_out : ((num_sweeps % 2 == 1) ? x_out : L.tmp);
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = w0 * L.inv_d[i] * b_in[i];
    __syncthreads();
    double* cur = dst;
    double* nxt = (cur == x_out) ? L.tmp : x_out;
    for (int s = 1; s < num_sweeps; ++s) {
        double w = omegas[s];
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            int st = L.row_ptr[i], en = L.row_ptr[i + 1];
            double ax = 0.0;
            for (int k = st; k < en; ++k) ax += L.val[k] * cur[L.col_idx[k]];
            nxt[i] = cur[i] + w * L.inv_d[i] * (b_in[i] - ax);
        }
        __syncthreads();
        double* sw = cur; cur = nxt; nxt = sw;
    }
}

__device__ void sb_smooth_post(const CoarseLevelDevView& L, int num_sweeps, const double omegas[3],
                               const double* b_in, double* x_io) {
    int n = L.n;
    double* cur = x_io;
    double* nxt = L.tmp;
    for (int s = 0; s < num_sweeps; ++s) {
        double w = omegas[s];
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            int st = L.row_ptr[i], en = L.row_ptr[i + 1];
            double ax = 0.0;
            for (int k = st; k < en; ++k) ax += L.val[k] * cur[L.col_idx[k]];
            nxt[i] = cur[i] + w * L.inv_d[i] * (b_in[i] - ax);
        }
        __syncthreads();
        double* sw = cur; cur = nxt; nxt = sw;
    }
    if (cur != x_io) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_io[i] = cur[i];
        __syncthreads();
    }
}

__device__ void sb_coarsest_solve(const CoarseSubcycleDesc& desc, const double* b_in, double* x_out) {
    const CoarseLevelDevView& L = desc.lvl[desc.num_levels - 1];
    int n = L.n;
    if (desc.coarsest_mode == 1) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = L.inv_d[i] * b_in[i];
        __syncthreads();
        return;
    }
    if (desc.coarsest_mode == 2) {
        sb_smooth_pre(L, desc.num_pre, desc.pre_omegas, b_in, x_out);
        for (int rep = 0; rep < 3; ++rep) {
            sb_smooth_post(L, desc.num_post, desc.post_omegas, b_in, x_out);
        }
        return;
    }
    __shared__ double s_vec[256];
    if (n <= 256) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) s_vec[i] = b_in[i];
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            if (threadIdx.x == 0) s_vec[j] *= desc.L_inv_diag[j];
            __syncthreads();
            double yj = s_vec[j];
            for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
                s_vec[i] -= desc.L_col[j * n + i] * yj;
            }
            __syncthreads();
        }
        for (int j = n - 1; j >= 0; --j) {
            if (threadIdx.x == 0) s_vec[j] *= desc.L_inv_diag[j];
            __syncthreads();
            double xj = s_vec[j];
            for (int i = threadIdx.x; i < j; i += blockDim.x) {
                s_vec[i] -= desc.L_row[j * n + i] * xj;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = s_vec[i];
        __syncthreads();
        return;
    }
    double* y = L.tmp;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = b_in[i];
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) {
            double v = y[j] * desc.L_inv_diag[j];
            y[j] = v;
            s_vec[0] = v;
        }
        __syncthreads();
        double yj = s_vec[0];
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) y[i] -= desc.L_col[j * n + i] * yj;
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (threadIdx.x == 0) {
            double v = y[j] * desc.L_inv_diag[j];
            y[j] = v;
            s_vec[0] = v;
        }
        __syncthreads();
        double xj = s_vec[0];
        for (int i = threadIdx.x; i < j; i += blockDim.x) y[i] -= desc.L_row[j * n + i] * xj;
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = y[i];
    __syncthreads();
}

__global__ void coarse_subcycle_single_block_kernel(CoarseSubcycleDesc desc,
                                                    const double* b_entry,
                                                    double* x_entry) {
    __shared__ double s_rho1[MAX_LEVELS];
    __shared__ double s_alpha1[MAX_LEVELS];
    __shared__ double s_bnorm2[MAX_LEVELS];
    __shared__ double s_scalars[4];

    const double* frame_b[MAX_LEVELS];
    double* frame_x[MAX_LEVELS];
    int frame_lvl[MAX_LEVELS];
    int frame_state[MAX_LEVELS];

    int sp = 0;
    frame_lvl[0] = desc.start_level;
    frame_b[0] = b_entry;
    frame_x[0] = x_entry;
    frame_state[0] = 0;

    while (sp >= 0) {
        int l = frame_lvl[sp];
        int st = frame_state[sp];
        const CoarseLevelDevView& L = desc.lvl[l];

        if (l == desc.num_levels - 1) {
            sb_coarsest_solve(desc, frame_b[sp], frame_x[sp]);
            sp--;
            continue;
        }

        const CoarseLevelDevView& Lc = desc.lvl[l + 1];
        bool k_on_next = ((desc.kcycle_mask & (1u << (l + 1))) != 0u) && (l + 1 < desc.num_levels - 1);

        if (st == 0) {
            sb_smooth_pre(L, desc.num_pre, desc.pre_omegas, frame_b[sp], frame_x[sp]);
            for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                int s0 = L.row_ptr[i], e0 = L.row_ptr[i + 1];
                double ax = 0.0;
                for (int k = s0; k < e0; ++k) ax += L.val[k] * frame_x[sp][L.col_idx[k]];
                L.r[i] = frame_b[sp][i] - ax;
            }
            __syncthreads();
            double b2 = 0.0;
            for (int I = threadIdx.x; I < L.n_coarse; I += blockDim.x) {
                double sum = 0.0;
                for (int p = L.agg_ptr[I]; p < L.agg_ptr[I + 1]; ++p) sum += L.r[L.agg_members[p]];
                Lc.b[I] = sum;
                b2 += sum * sum;
            }
            double tot_b2 = block_reduce_sum(b2);
            if (threadIdx.x == 0) s_bnorm2[l + 1] = tot_b2;
            __syncthreads();

            frame_state[sp] = 1;
            sp++;
            frame_lvl[sp] = l + 1;
            frame_b[sp] = Lc.b;
            frame_x[sp] = k_on_next ? Lc.c1 : Lc.x;
            frame_state[sp] = 0;
        } else if (st == 1) {
            if (!k_on_next) {
                for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                    int I = L.agg[i];
                    if (I >= 0) frame_x[sp][i] += desc.omega_c * Lc.x[I];
                }
                __syncthreads();
                sb_smooth_post(L, desc.num_post, desc.post_omegas, frame_b[sp], frame_x[sp]);
                sp--;
            } else {
                double d_rho = 0.0, d_alp = 0.0;
                for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                    int s0 = Lc.row_ptr[i], e0 = Lc.row_ptr[i + 1];
                    double ax = 0.0;
                    for (int k = s0; k < e0; ++k) ax += Lc.val[k] * Lc.c1[Lc.col_idx[k]];
                    Lc.v1[i] = ax;
                    double c = Lc.c1[i];
                    d_rho += c * ax;
                    d_alp += c * Lc.b[i];
                }
                double rho1 = block_reduce_sum(d_rho);
                double alpha1 = block_reduce_sum(d_alp);
                if (threadIdx.x == 0) {
                    s_rho1[l + 1] = rho1;
                    s_alpha1[l + 1] = alpha1;
                    double s1_raw = (isfinite(rho1) && rho1 > 1e-300 && isfinite(alpha1))
                                        ? (alpha1 / rho1)
                                        : 0.0;
                    s_scalars[0] = isfinite(s1_raw) ? s1_raw : 0.0;
                }
                __syncthreads();
                double s1 = s_scalars[0];
                double t2 = 0.0;
                for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                    double tv = (s1 != 0.0) ? (Lc.b[i] - s1 * Lc.v1[i]) : Lc.b[i];
                    Lc.t[i] = tv;
                    t2 += tv * tv;
                }
                double tot_t2 = block_reduce_sum(t2);
                if (threadIdx.x == 0) s_scalars[1] = tot_t2;
                __syncthreads();

                if (!isfinite(s_scalars[1]) || s_scalars[1] <= 0.0625 * s_bnorm2[l + 1] ||
                    !(s_rho1[l + 1] > 1e-300)) {
                    if (s1 != 0.0) {
                        for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                            int I = L.agg[i];
                            if (I >= 0) frame_x[sp][i] += s1 * Lc.c1[I];
                        }
                    }
                    __syncthreads();
                    sb_smooth_post(L, desc.num_post, desc.post_omegas, frame_b[sp], frame_x[sp]);
                    sp--;
                } else {
                    frame_state[sp] = 2;
                    sp++;
                    frame_lvl[sp] = l + 1;
                    frame_b[sp] = Lc.t;
                    frame_x[sp] = Lc.c2;
                    frame_state[sp] = 0;
                }
            }
        } else {
            double d_gam = 0.0, d_bet = 0.0, d_a2 = 0.0;
            for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                int s0 = Lc.row_ptr[i], e0 = Lc.row_ptr[i + 1];
                double ax = 0.0;
                for (int k = s0; k < e0; ++k) ax += Lc.val[k] * Lc.c2[Lc.col_idx[k]];
                Lc.v2[i] = ax;
                double c = Lc.c2[i];
                d_gam += c * Lc.v1[i];
                d_bet += c * ax;
                d_a2 += c * Lc.t[i];
            }
            double gam = block_reduce_sum(d_gam);
            double bet = block_reduce_sum(d_bet);
            double a2 = block_reduce_sum(d_a2);
            if (threadIdx.x == 0) {
                double rho1 = s_rho1[l + 1], alpha1 = s_alpha1[l + 1];
                double eta2 = 0.0, eta1 = 0.0;
                if (isfinite(rho1) && rho1 > 1e-300 && isfinite(alpha1)) {
                    double rho2_t = (isfinite(bet) && isfinite(gam)) ? (bet - (gam / rho1) * gam) : 0.0;
                    if (isfinite(rho2_t) && isfinite(a2) && bet > 1e-300 && rho2_t > 1e-24 * bet) {
                        double e2 = a2 / rho2_t;
                        if (isfinite(e2)) eta2 = e2;
                    }
                    double e1 = (eta2 != 0.0) ? ((alpha1 - eta2 * gam) / rho1) : (alpha1 / rho1);
                    if (isfinite(e1)) eta1 = e1;
                }
                s_scalars[0] = eta1;
                s_scalars[1] = eta2;
            }
            __syncthreads();
            double eta1 = s_scalars[0], eta2 = s_scalars[1];
            for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                int I = L.agg[i];
                if (I >= 0) {
                    double corr = 0.0;
                    if (eta1 != 0.0) corr += eta1 * Lc.c1[I];
                    if (eta2 != 0.0) corr += eta2 * Lc.c2[I];
                    frame_x[sp][i] += corr;
                }
            }
            __syncthreads();
            sb_smooth_post(L, desc.num_post, desc.post_omegas, frame_b[sp], frame_x[sp]);
            sp--;
        }
    }
}

// ============================================================================
// Device Hierarchy State
// ============================================================================

struct DevLevel {
    int32_t n = 0;
    int32_t nnz = 0;
    int32_t n_coarse = 0;
    int32_t* d_row_ptr = nullptr;
    int32_t* d_col_idx = nullptr;
    double* d_val = nullptr;
    double* d_diag = nullptr;
    int32_t* d_diag_pos = nullptr;
    double* d_jac_inv_d = nullptr;
    double* d_l1_inv_d = nullptr;
    int32_t* d_agg = nullptr;
    int32_t* d_agg_ptr = nullptr;
    int32_t* d_agg_members = nullptr;
    int32_t* d_src_ptr = nullptr;
    int32_t* d_src_idx = nullptr;
    int32_t src_idx_len = 0;

    float* d_val_norm_f32 = nullptr;
    uint16_t* d_w_bf16 = nullptr; // T6 edge weights (outer levels, opt-in)
    uint16_t* d_m_bf16 = nullptr; // T6 row masses
    float* d_x_f32 = nullptr;
    float* d_tmp_f32 = nullptr;
    float* d_b_f32 = nullptr;

    double* d_x = nullptr;
    double* d_tmp = nullptr;
    double* d_b = nullptr;
    double* d_r = nullptr;
    double* d_delta_d = nullptr;

    double* d_c1 = nullptr;
    double* d_v1 = nullptr;
    double* d_t = nullptr;
    double* d_c2 = nullptr;
    double* d_v2 = nullptr;
    double* d_dots1 = nullptr;
    double* d_dots2 = nullptr;
};

struct SmootherParams {
    int num_pre;
    int num_post;
    double pre_omegas[3];
    double post_omegas[3];
};

static SmootherParams make_cheb2() {
    SmootherParams p{};
    p.num_pre = 2;
    p.num_post = 2;
    double c = 1.125, d = 0.875;
    double w1 = 1.0 / (c + d * 0.7071067811865475);
    double w2 = 1.0 / (c - d * 0.7071067811865475);
    p.pre_omegas[0] = w1; p.pre_omegas[1] = w2;
    p.post_omegas[0] = w2; p.post_omegas[1] = w1;
    return p;
}

static SmootherParams make_cheb4k3() {
    SmootherParams p{};
    p.num_pre = 3;
    p.num_post = 3;
    double w1 = 1.0 / 1.9009688679024191;
    double w2 = 1.0 / 1.2225209339563144;
    double w3 = 1.0 / 0.3765101981412665;
    p.pre_omegas[0] = w1; p.pre_omegas[1] = w2; p.pre_omegas[2] = w3;
    p.post_omegas[0] = w3; p.post_omegas[1] = w2; p.post_omegas[2] = w1;
    return p;
}

} // namespace

struct FuGpuAgmgHandle {
    FuGpuAgmgConfig cfg{};
    std::string last_error;

    // Analyzed upper-triangle pattern
    bool analyzed = false;
    int32_t upper_n = 0;
    int32_t upper_nnz = 0;
    std::vector<int32_t> upper_row_ptr;
    std::vector<int32_t> upper_col_idx;

    // Cached upper values from last upload/refresh
    bool uploaded = false;
    std::vector<double> last_upper_values;
    std::vector<double> diag_scratch;
    std::vector<uint8_t> upper_in_full;

    // Adaptive frozen-P Galerkin refresh state
    int32_t steps_since_rebuild = 0;
    int32_t base_iters = 0;
    int32_t last_iters = 0;
    bool has_base_iters = false;
    bool force_rebuild_next = false;
    int32_t galerkin_refreshes = 0;

    // Device state
    std::vector<DevLevel> levels;
    int num_levels = 0;
    int fuse_start_level = 0;
    int coarsest_mode = 0; // 0 = dense Cholesky, 1 = exact diagonal, 2 = iterative cheb
    bool use_diag_precond_only = false;
    bool sticky_k_cycle = false;
    double operator_complexity = 1.0;
    uint64_t vram_used_bytes = 0;

    double* d_L_row = nullptr;
    double* d_L_col = nullptr;
    double* d_L_inv_diag = nullptr;

    double* d_x = nullptr;
    double* d_b = nullptr;
    double* d_r = nullptr;
    double* d_w = nullptr;
    double* d_D_hist[2] = {nullptr, nullptr};
    double* d_Q_hist[2] = {nullptr, nullptr};
    double* d_wq = nullptr;
    double* d_dots = nullptr;
    double* d_rr = nullptr;
    double* d_gamma_prev = nullptr;
    double* d_new_diag = nullptr;
    double* d_upper_val = nullptr;
    int32_t* d_full_from_upper = nullptr;
    int32_t* d_bad_diag = nullptr;
    double* h_scalars_pinned = nullptr;
    double* h_diag_pinned = nullptr;
    double* h_io_pinned = nullptr;
    double* h_upper_pinned = nullptr;
    int32_t* h_bad_diag_pinned = nullptr;

    cudaStream_t stream = nullptr;
    cudaStream_t external_stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaGraph_t v_graph = nullptr;
    cudaGraphExec_t v_graph_exec = nullptr;
    cudaGraph_t k_graph = nullptr;
    cudaGraphExec_t k_graph_exec = nullptr;

    CoarseSubcycleDesc v_sb_desc{};
    CoarseSubcycleDesc k_sb_desc{};

    // FP32 smoother vectors on the levels above the fused coarse sub-cycle.
    bool use_safe_f32() const {
        return cfg.precision_mode == FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL || use_t6();
    }

    // Those smoothers apply the BF16 edge-weight operator instead of the row-normalized one.
    bool use_t6() const {
        return cfg.precision_mode == FU_GPU_AGMG_PREC_MP_T6_BF16;
    }

    bool level_uses_f32(int l) const {
        return use_safe_f32() && l < fuse_start_level;
    }

    bool alloc_k_buffers_for(int l) const {
        if (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_V_PCG) return false;
        // K-top2 (0x6) uses K-cycle on levels 1 and 2 (when not the coarsest level)
        return (l == 1 || l == 2) && (l < num_levels - 1);
    }

    void free_gpu() {
        if (v_graph_exec) { cudaGraphExecDestroy(v_graph_exec); v_graph_exec = nullptr; }
        if (v_graph) { cudaGraphDestroy(v_graph); v_graph = nullptr; }
        if (k_graph_exec) { cudaGraphExecDestroy(k_graph_exec); k_graph_exec = nullptr; }
        if (k_graph) { cudaGraphDestroy(k_graph); k_graph = nullptr; }
        for (auto& dl : levels) {
            if (dl.d_row_ptr) cudaFree(dl.d_row_ptr);
            if (dl.d_col_idx) cudaFree(dl.d_col_idx);
            if (dl.d_val) cudaFree(dl.d_val);
            if (dl.d_diag) cudaFree(dl.d_diag);
            if (dl.d_diag_pos) cudaFree(dl.d_diag_pos);
            if (dl.d_jac_inv_d) cudaFree(dl.d_jac_inv_d);
            if (dl.d_l1_inv_d) cudaFree(dl.d_l1_inv_d);
            if (dl.d_agg) cudaFree(dl.d_agg);
            if (dl.d_agg_ptr) cudaFree(dl.d_agg_ptr);
            if (dl.d_agg_members) cudaFree(dl.d_agg_members);
            if (dl.d_src_ptr) cudaFree(dl.d_src_ptr);
            if (dl.d_src_idx) cudaFree(dl.d_src_idx);
            if (dl.d_val_norm_f32) cudaFree(dl.d_val_norm_f32);
            if (dl.d_w_bf16) cudaFree(dl.d_w_bf16);
            if (dl.d_m_bf16) cudaFree(dl.d_m_bf16);
            if (dl.d_x_f32) cudaFree(dl.d_x_f32);
            if (dl.d_tmp_f32) cudaFree(dl.d_tmp_f32);
            if (dl.d_b_f32) cudaFree(dl.d_b_f32);
            if (dl.d_x) cudaFree(dl.d_x);
            if (dl.d_tmp) cudaFree(dl.d_tmp);
            if (dl.d_b) cudaFree(dl.d_b);
            if (dl.d_r) cudaFree(dl.d_r);
            if (dl.d_delta_d) cudaFree(dl.d_delta_d);
            if (dl.d_c1) cudaFree(dl.d_c1);
            if (dl.d_v1) cudaFree(dl.d_v1);
            if (dl.d_t) cudaFree(dl.d_t);
            if (dl.d_c2) cudaFree(dl.d_c2);
            if (dl.d_v2) cudaFree(dl.d_v2);
            if (dl.d_dots1) cudaFree(dl.d_dots1);
            if (dl.d_dots2) cudaFree(dl.d_dots2);
        }
        levels.clear();
        num_levels = 0;
        if (d_L_row) { cudaFree(d_L_row); d_L_row = nullptr; }
        if (d_L_col) { cudaFree(d_L_col); d_L_col = nullptr; }
        if (d_L_inv_diag) { cudaFree(d_L_inv_diag); d_L_inv_diag = nullptr; }
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_b) { cudaFree(d_b); d_b = nullptr; }
        if (d_r) { cudaFree(d_r); d_r = nullptr; }
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        for (int j = 0; j < 2; ++j) {
            if (d_D_hist[j]) { cudaFree(d_D_hist[j]); d_D_hist[j] = nullptr; }
            if (d_Q_hist[j]) { cudaFree(d_Q_hist[j]); d_Q_hist[j] = nullptr; }
        }
        if (d_wq) { cudaFree(d_wq); d_wq = nullptr; }
        if (d_dots) { cudaFree(d_dots); d_dots = nullptr; }
        if (d_rr) { cudaFree(d_rr); d_rr = nullptr; }
        if (d_gamma_prev) { cudaFree(d_gamma_prev); d_gamma_prev = nullptr; }
        if (d_new_diag) { cudaFree(d_new_diag); d_new_diag = nullptr; }
        if (d_upper_val) { cudaFree(d_upper_val); d_upper_val = nullptr; }
        if (d_full_from_upper) { cudaFree(d_full_from_upper); d_full_from_upper = nullptr; }
        if (d_bad_diag) { cudaFree(d_bad_diag); d_bad_diag = nullptr; }
        if (h_scalars_pinned) { cudaFreeHost(h_scalars_pinned); h_scalars_pinned = nullptr; }
        if (h_diag_pinned) { cudaFreeHost(h_diag_pinned); h_diag_pinned = nullptr; }
        if (h_io_pinned) { cudaFreeHost(h_io_pinned); h_io_pinned = nullptr; }
        if (h_upper_pinned) { cudaFreeHost(h_upper_pinned); h_upper_pinned = nullptr; }
        if (h_bad_diag_pinned) { cudaFreeHost(h_bad_diag_pinned); h_bad_diag_pinned = nullptr; }
        if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
        if (ev_stop) { cudaEventDestroy(ev_stop); ev_stop = nullptr; }
        if (stream && stream != external_stream) { cudaStreamDestroy(stream); }
        stream = external_stream;
        uploaded = false;
        sticky_k_cycle = false;
        steps_since_rebuild = 0;
        has_base_iters = false;
        force_rebuild_next = false;
        base_iters = 0;
        last_iters = 0;
        vram_used_bytes = 0;
    }

    ~FuGpuAgmgHandle() { free_gpu(); }

    uint64_t compute_required_vram(const std::vector<HostLevel>& host_levels,
                                   int f_start,
                                   int c_mode) const {
        int nl = static_cast<int>(host_levels.size());
        uint64_t bytes = 0;
        for (int l = 0; l < nl; ++l) {
            uint64_t n = static_cast<uint64_t>(host_levels[l].A.n);
            uint64_t nnz = static_cast<uint64_t>(host_levels[l].A.nnz);
            bytes += (n + 1) * 4 + nnz * 4 + nnz * 8 + n * 8 * 3 + n * 4;
            if (l + 1 < nl) {
                uint64_t nc = static_cast<uint64_t>(host_levels[l].n_coarse);
                uint64_t nm = static_cast<uint64_t>(host_levels[l].agg_members.size());
                bytes += n * 4 + (nc + 1) * 4 + nm * 4;
            }
            if (l > 0) {
                uint64_t sp = static_cast<uint64_t>(host_levels[l].coarse_src_ptr.size());
                uint64_t si = static_cast<uint64_t>(host_levels[l].coarse_src_idx.size());
                bytes += sp * 4 + si * 4;
            }
            // d_x, d_tmp, d_b, d_r, d_delta_d
            bytes += n * 8 * 5;
            if (cfg.cycle_mode != FU_GPU_AGMG_CYCLE_V_PCG && (l == 1 || l == 2) && (l < nl - 1)) {
                bytes += n * 8 * 5 + 5 * 8;
            }
            if (use_safe_f32() && l < f_start) {
                bytes += (use_t6() ? nnz * 2 + n * 2 : nnz * 4) + n * 4 * 3;
            }
        }
        if (c_mode == 0) {
            uint64_t nc = static_cast<uint64_t>(host_levels[nl - 1].A.n);
            bytes += nc * nc * 8 * 2 + nc * 8;
        }
        uint64_t n0 = static_cast<uint64_t>(host_levels[0].A.n);
        uint64_t nnz0 = static_cast<uint64_t>(host_levels[0].A.nnz);
        uint64_t u_nnz = static_cast<uint64_t>(upper_nnz);
        // d_x, d_b, d_r, d_w, d_new_diag, 2*d_D_hist, 2*d_Q_hist + d_upper_val + d_full_from_upper + scalars
        bytes += n0 * 8 * 9 + u_nnz * 8 + nnz0 * 4 + 68;
        return bytes;
    }

    int32_t upload_hierarchy(const std::vector<HostLevel>& host_levels,
                             const std::vector<int32_t>& full_from_upper) {
        free_gpu();
        CUDA_TRY(&last_error, cudaSetDevice(cfg.device_id));

        int nl = static_cast<int>(host_levels.size());
        int f_start = nl - 1;
        for (int l = 1; l < nl; ++l) {
            if (host_levels[l].A.n <= cfg.fuse_threshold) {
                f_start = l;
                break;
            }
        }

        const HostCsr& Ac_last = host_levels[nl - 1].A;
        int c_mode = 0;
        bool diag_only = false;
        if (Ac_last.nnz == Ac_last.n) {
            c_mode = 1; // Exact diagonal coarsest level (e.g. all-dry mesh!)
            if (nl == 1) diag_only = true;
        } else if (Ac_last.n > 512) {
            c_mode = 2; // Safeguard: never allocate O(n^2) dense Cholesky for >512
            if (nl == 1) diag_only = true;
        }

        uint64_t req_bytes = compute_required_vram(host_levels, f_start, c_mode);
        if (cfg.max_vram_bytes > 0 && req_bytes > cfg.max_vram_bytes) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "VRAM memory budget exceeded: required %.1f MiB > configured cap %.1f MiB",
                          static_cast<double>(req_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(cfg.max_vram_bytes) / (1024.0 * 1024.0));
            set_error(&last_error, buf);
            return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
        }
        size_t free_vram = 0, total_vram = 0;
        CUDA_TRY(&last_error, cudaMemGetInfo(&free_vram, &total_vram));
        if (req_bytes > free_vram) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "insufficient free VRAM: required %.1f MiB > free %.1f MiB",
                          static_cast<double>(req_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(free_vram) / (1024.0 * 1024.0));
            set_error(&last_error, buf);
            return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
        }

        num_levels = nl;
        fuse_start_level = f_start;
        coarsest_mode = c_mode;
        use_diag_precond_only = diag_only;
        vram_used_bytes = req_bytes;

        double total_nnz = 0.0;
        for (const auto& hl : host_levels) total_nnz += static_cast<double>(hl.A.nnz);
        operator_complexity = (host_levels[0].A.nnz > 0)
                                  ? (total_nnz / static_cast<double>(host_levels[0].A.nnz))
                                  : 1.0;

        if (external_stream) {
            stream = external_stream;
        } else {
            CUDA_TRY(&last_error, cudaStreamCreate(&stream));
        }
        levels.resize(num_levels);

        for (int l = 0; l < num_levels; ++l) {
            const HostLevel& hl = host_levels[l];
            DevLevel& dl = levels[l];
            dl.n = hl.A.n;
            dl.nnz = hl.A.nnz;
            dl.n_coarse = hl.n_coarse;

            CUDA_TRY(&last_error, cudaMalloc(&dl.d_row_ptr, (dl.n + 1) * sizeof(int32_t)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_col_idx, dl.nnz * sizeof(int32_t)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_val, dl.nnz * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_diag, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_diag_pos, dl.n * sizeof(int32_t)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_jac_inv_d, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_l1_inv_d, dl.n * sizeof(double)));

            CUDA_TRY(&last_error, cudaMemcpy(dl.d_row_ptr, hl.A.row_ptr.data(), (dl.n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_col_idx, hl.A.col_idx.data(), dl.nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_val, hl.A.val.data(), dl.nnz * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_diag, hl.A.diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_diag_pos, hl.A.diag_pos.data(), dl.n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_jac_inv_d, hl.A.jac_inv_diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_TRY(&last_error, cudaMemcpy(dl.d_l1_inv_d, hl.A.l1_inv_diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));

            if (l + 1 < num_levels) {
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_agg, dl.n * sizeof(int32_t)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_agg_ptr, (dl.n_coarse + 1) * sizeof(int32_t)));
                size_t mem_count = std::max<size_t>(hl.agg_members.size(), 1);
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_agg_members, mem_count * sizeof(int32_t)));
                CUDA_TRY(&last_error, cudaMemcpy(dl.d_agg, hl.agg.data(), dl.n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_TRY(&last_error, cudaMemcpy(dl.d_agg_ptr, hl.agg_ptr.data(), (dl.n_coarse + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                if (!hl.agg_members.empty()) {
                    CUDA_TRY(&last_error, cudaMemcpy(dl.d_agg_members, hl.agg_members.data(), hl.agg_members.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
            }
            if (l > 0) {
                dl.src_idx_len = static_cast<int32_t>(hl.coarse_src_idx.size());
                size_t sp_count = std::max<size_t>(hl.coarse_src_ptr.size(), 1);
                size_t si_count = std::max<size_t>(hl.coarse_src_idx.size(), 1);
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_src_ptr, sp_count * sizeof(int32_t)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_src_idx, si_count * sizeof(int32_t)));
                if (!hl.coarse_src_ptr.empty()) {
                    CUDA_TRY(&last_error, cudaMemcpy(dl.d_src_ptr, hl.coarse_src_ptr.data(), hl.coarse_src_ptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
                if (!hl.coarse_src_idx.empty()) {
                    CUDA_TRY(&last_error, cudaMemcpy(dl.d_src_idx, hl.coarse_src_idx.data(), hl.coarse_src_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                }
            }

            CUDA_TRY(&last_error, cudaMalloc(&dl.d_x, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_tmp, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_b, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_r, dl.n * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&dl.d_delta_d, dl.n * sizeof(double)));

            if (alloc_k_buffers_for(l)) {
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_c1, dl.n * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_v1, dl.n * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_t, dl.n * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_c2, dl.n * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_v2, dl.n * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_dots1, 2 * sizeof(double)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_dots2, 3 * sizeof(double)));
            }

            if (level_uses_f32(l)) {
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_x_f32, dl.n * sizeof(float)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_tmp_f32, dl.n * sizeof(float)));
                CUDA_TRY(&last_error, cudaMalloc(&dl.d_b_f32, dl.n * sizeof(float)));
                if (use_t6()) {
                    CUDA_TRY(&last_error, cudaMalloc(&dl.d_w_bf16, dl.nnz * sizeof(uint16_t)));
                    CUDA_TRY(&last_error, cudaMalloc(&dl.d_m_bf16, dl.n * sizeof(uint16_t)));
                } else {
                    std::vector<float> vn(dl.nnz);
                    for (int32_t i = 0; i < dl.n; ++i) {
                        double inv = hl.A.jac_inv_diag[i];
                        for (int32_t k = hl.A.row_ptr[i]; k < hl.A.row_ptr[i + 1]; ++k) {
                            vn[k] = static_cast<float>(hl.A.val[k] * inv);
                        }
                    }
                    CUDA_TRY(&last_error, cudaMalloc(&dl.d_val_norm_f32, dl.nnz * sizeof(float)));
                    CUDA_TRY(&last_error, cudaMemcpy(dl.d_val_norm_f32, vn.data(), dl.nnz * sizeof(float), cudaMemcpyHostToDevice));
                }
            }
        }
        pack_t6_levels();

        if (coarsest_mode == 0) {
            int nc = levels[num_levels - 1].n;
            CUDA_TRY(&last_error, cudaMalloc(&d_L_row, static_cast<size_t>(nc) * nc * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&d_L_col, static_cast<size_t>(nc) * nc * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&d_L_inv_diag, nc * sizeof(double)));
            CUDA_TRY(&last_error, cudaMemset(d_L_inv_diag, 0, nc * sizeof(double)));
            factor_coarsest();
        }

        auto fill_sb_desc = [&](CoarseSubcycleDesc& desc, uint32_t kmask, const SmootherParams& sp) {
            desc.start_level = fuse_start_level;
            desc.num_levels = num_levels;
            desc.kcycle_mask = kmask;
            desc.num_pre = sp.num_pre;
            desc.num_post = sp.num_post;
            desc.omega_c = 1.0;
            desc.coarsest_mode = coarsest_mode;
            for (int s = 0; s < 3; ++s) {
                desc.pre_omegas[s] = sp.pre_omegas[s];
                desc.post_omegas[s] = sp.post_omegas[s];
            }
            desc.L_row = d_L_row;
            desc.L_col = d_L_col;
            desc.L_inv_diag = d_L_inv_diag;
            for (int l = 0; l < num_levels; ++l) {
                auto& v = desc.lvl[l];
                const auto& dl = levels[l];
                v.n = dl.n; v.n_coarse = dl.n_coarse;
                v.row_ptr = dl.d_row_ptr; v.col_idx = dl.d_col_idx; v.val = dl.d_val;
                v.inv_d = dl.d_jac_inv_d;
                v.agg = dl.d_agg; v.agg_ptr = dl.d_agg_ptr; v.agg_members = dl.d_agg_members;
                v.x = dl.d_x; v.tmp = dl.d_tmp; v.b = dl.d_b; v.r = dl.d_r;
                v.c1 = dl.d_c1; v.v1 = dl.d_v1; v.t = dl.d_t; v.c2 = dl.d_c2; v.v2 = dl.d_v2;
            }
        };
        fill_sb_desc(v_sb_desc, 0u, make_cheb2());
        fill_sb_desc(k_sb_desc, 0x6u, make_cheb4k3());

        int n0 = levels[0].n;
        int nnz0 = levels[0].nnz;
        CUDA_TRY(&last_error, cudaMalloc(&d_x, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_b, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_r, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_w, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_new_diag, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_upper_val, static_cast<size_t>(upper_nnz) * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_full_from_upper, static_cast<size_t>(nnz0) * sizeof(int32_t)));
        CUDA_TRY(&last_error, cudaMemcpy(d_full_from_upper, full_from_upper.data(),
                                         static_cast<size_t>(nnz0) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_TRY(&last_error, cudaMalloc(&d_bad_diag, sizeof(int32_t)));
        for (int j = 0; j < 2; ++j) {
            CUDA_TRY(&last_error, cudaMalloc(&d_D_hist[j], n0 * sizeof(double)));
            CUDA_TRY(&last_error, cudaMalloc(&d_Q_hist[j], n0 * sizeof(double)));
        }
        CUDA_TRY(&last_error, cudaMalloc(&d_wq, sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_dots, 2 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_rr, sizeof(double)));
        CUDA_TRY(&last_error, cudaMalloc(&d_gamma_prev, sizeof(double)));
        CUDA_TRY(&last_error, cudaMallocHost(&h_scalars_pinned, 4 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMallocHost(&h_diag_pinned, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMallocHost(&h_io_pinned, n0 * sizeof(double)));
        CUDA_TRY(&last_error, cudaMallocHost(&h_upper_pinned, static_cast<size_t>(upper_nnz) * sizeof(double)));
        CUDA_TRY(&last_error, cudaMallocHost(&h_bad_diag_pinned, sizeof(int32_t)));
        CUDA_TRY(&last_error, cudaEventCreate(&ev_start));
        CUDA_TRY(&last_error, cudaEventCreate(&ev_stop));

        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        if (cfg.use_cuda_graph && !use_diag_precond_only) {
            if (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1) {
                int32_t rc = capture_graph(true);
                if (rc != FU_GPU_AGMG_OK) return rc;
            } else {
                int32_t rc = capture_graph(false);
                if (rc != FU_GPU_AGMG_OK) return rc;
            }
        }
        uploaded = true;
        return FU_GPU_AGMG_OK;
    }

    void factor_coarsest() {
        if (coarsest_mode != 0) return;
        const DevLevel& L = levels[num_levels - 1];
        coarsest_cholesky_factor_kernel<<<1, 256, 0, stream>>>(
            L.n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_diag, d_L_row, d_L_col, d_L_inv_diag);
    }

    int32_t refresh_diagonals(const double* new_diag_host, double& gpu_refresh_ms) {
        int n0 = levels[0].n;
        int blk = 256;
        std::memcpy(h_diag_pinned, new_diag_host, static_cast<size_t>(n0) * sizeof(double));
        CUDA_TRY(&last_error, cudaMemcpyAsync(d_new_diag, h_diag_pinned, n0 * sizeof(double),
                                              cudaMemcpyHostToDevice, stream));
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        refresh_diag_lvl0_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, d_new_diag, levels[0].d_diag_pos, levels[0].d_row_ptr,
            levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d, levels[0].d_l1_inv_d,
            levels[0].d_delta_d, levels[0].d_val_norm_f32);
        for (int l = 0; l + 1 < num_levels; ++l) {
            int nc = levels[l + 1].n;
            refresh_diag_coarse_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, levels[l].d_agg_ptr, levels[l].d_agg_members, levels[l].d_delta_d,
                levels[l + 1].d_diag_pos, levels[l + 1].d_row_ptr,
                levels[l + 1].d_val, levels[l + 1].d_diag,
                levels[l + 1].d_jac_inv_d, levels[l + 1].d_l1_inv_d, levels[l + 1].d_delta_d,
                levels[l + 1].d_val_norm_f32);
        }
        pack_t6_levels();
        factor_coarsest();
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        return FU_GPU_AGMG_OK;
    }

    int32_t refresh_galerkin_device_only(const double* d_upper_src,
                                         double& gpu_refresh_ms,
                                         bool& bad_diag_out) {
        int n0 = levels[0].n;
        int blk = 256;
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        CUDA_TRY(&last_error, cudaMemsetAsync(d_bad_diag, 0, sizeof(int32_t), stream));
        refresh_lvl0_from_upper_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, levels[0].d_row_ptr, levels[0].d_col_idx, d_full_from_upper, d_upper_src,
            levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d, levels[0].d_l1_inv_d,
            levels[0].d_val_norm_f32);
        for (int l = 0; l + 1 < num_levels; ++l) {
            const DevLevel& fine = levels[l];
            DevLevel& coarse = levels[l + 1];
            int nc = coarse.n;
            refresh_coarse_galerkin_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, coarse.d_row_ptr, coarse.d_col_idx, coarse.d_src_ptr, coarse.d_src_idx,
                fine.d_val, coarse.d_val, coarse.d_diag, coarse.d_jac_inv_d, coarse.d_l1_inv_d,
                coarse.d_val_norm_f32, d_bad_diag);
        }
        pack_t6_levels();
        factor_coarsest();
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_bad_diag_pinned, d_bad_diag, sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        bad_diag_out = (*h_bad_diag_pinned != 0);
        return FU_GPU_AGMG_OK;
    }

    int32_t refresh_diagonals_from_upper_device(const double* d_upper_src,
                                                const int32_t* d_upper_row_ptr,
                                                double& gpu_refresh_ms) {
        int n0 = levels[0].n;
        int blk = 256;
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        refresh_diag_lvl0_from_upper_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, d_upper_src, d_upper_row_ptr, levels[0].d_diag_pos, levels[0].d_row_ptr,
            levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d, levels[0].d_l1_inv_d,
            levels[0].d_delta_d, levels[0].d_val_norm_f32);
        for (int l = 0; l + 1 < num_levels; ++l) {
            int nc = levels[l + 1].n;
            refresh_diag_coarse_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, levels[l].d_agg_ptr, levels[l].d_agg_members, levels[l].d_delta_d,
                levels[l + 1].d_diag_pos, levels[l + 1].d_row_ptr,
                levels[l + 1].d_val, levels[l + 1].d_diag,
                levels[l + 1].d_jac_inv_d, levels[l + 1].d_l1_inv_d, levels[l + 1].d_delta_d,
                levels[l + 1].d_val_norm_f32);
        }
        pack_t6_levels();
        factor_coarsest();
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        return FU_GPU_AGMG_OK;
    }

    int32_t refresh_galerkin(const double* upper_values_host,
                             double& gpu_refresh_ms,
                             bool& bad_diag_out) {
        int n0 = levels[0].n;
        int blk = 256;
        std::memcpy(h_upper_pinned, upper_values_host, static_cast<size_t>(upper_nnz) * sizeof(double));
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        CUDA_TRY(&last_error, cudaMemcpyAsync(d_upper_val, h_upper_pinned,
                                              static_cast<size_t>(upper_nnz) * sizeof(double),
                                              cudaMemcpyHostToDevice, stream));
        CUDA_TRY(&last_error, cudaMemsetAsync(d_bad_diag, 0, sizeof(int32_t), stream));
        refresh_lvl0_from_upper_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, levels[0].d_row_ptr, levels[0].d_col_idx, d_full_from_upper, d_upper_val,
            levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d, levels[0].d_l1_inv_d,
            levels[0].d_val_norm_f32);
        for (int l = 0; l + 1 < num_levels; ++l) {
            const DevLevel& fine = levels[l];
            DevLevel& coarse = levels[l + 1];
            int nc = coarse.n;
            refresh_coarse_galerkin_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, coarse.d_row_ptr, coarse.d_col_idx, coarse.d_src_ptr, coarse.d_src_idx,
                fine.d_val, coarse.d_val, coarse.d_diag, coarse.d_jac_inv_d, coarse.d_l1_inv_d,
                coarse.d_val_norm_f32, d_bad_diag);
        }
        pack_t6_levels();
        factor_coarsest();
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_bad_diag_pinned, d_bad_diag, sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        bad_diag_out = (*h_bad_diag_pinned != 0);
        return FU_GPU_AGMG_OK;
    }

    // No-op unless T6 is selected. Called after every change to the FP64 level values.
    void pack_t6_levels() {
        if (!use_t6()) return;
        for (int l = 0; l < fuse_start_level; ++l) {
            const DevLevel& L = levels[l];
            int blk = 256, grd = (L.n + blk - 1) / blk;
            t6_pack_level_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_w_bf16, L.d_m_bf16);
        }
    }

    // T6 pre-smoother: leaves its result in d_x_f32 and fl32(b) in d_b_f32.
    void launch_t6_smooth_pre(int l, const SmootherParams& sp, const double* b_in) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        if (sp.num_pre == 2) {
            t6_first_sweep_kernel<<<grd, blk, 0, stream>>>(
                L.n, 1.0f, L.d_row_ptr, L.d_w_bf16, L.d_m_bf16, b_in, L.d_b_f32, L.d_tmp_f32);
            float w_sum = static_cast<float>(sp.pre_omegas[0] + sp.pre_omegas[1]);
            float w_prod = static_cast<float>(sp.pre_omegas[0] * sp.pre_omegas[1]);
            t6_smooth_pre_cheb2_kernel<<<grd, blk, 0, stream>>>(
                L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_w_bf16, L.d_m_bf16,
                L.d_tmp_f32, L.d_x_f32);
            return;
        }
        float* cur = (sp.num_pre % 2 == 1) ? L.d_x_f32 : L.d_tmp_f32;
        float* nxt = (cur == L.d_x_f32) ? L.d_tmp_f32 : L.d_x_f32;
        t6_first_sweep_kernel<<<grd, blk, 0, stream>>>(
            L.n, static_cast<float>(sp.pre_omegas[0]), L.d_row_ptr, L.d_w_bf16, L.d_m_bf16,
            b_in, L.d_b_f32, cur);
        for (int s = 1; s < sp.num_pre; ++s) {
            t6_smooth_step_kernel<<<grd, blk, 0, stream>>>(
                L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                L.d_w_bf16, L.d_m_bf16, L.d_b_f32, cur, nxt);
            std::swap(cur, nxt);
        }
    }

    void launch_t6_smooth_post(int l, const SmootherParams& sp, double* x_io) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        float* cur = L.d_x_f32;
        float* nxt = L.d_tmp_f32;
        for (int s = 0; s < sp.num_post - 1; ++s) {
            t6_smooth_step_kernel<<<grd, blk, 0, stream>>>(
                L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                L.d_w_bf16, L.d_m_bf16, L.d_b_f32, cur, nxt);
            std::swap(cur, nxt);
        }
        t6_smooth_step_to_f64_kernel<<<grd, blk, 0, stream>>>(
            L.n, static_cast<float>(sp.post_omegas[sp.num_post - 1]), L.d_row_ptr, L.d_col_idx,
            L.d_w_bf16, L.d_m_bf16, L.d_b_f32, cur, x_io);
    }

    void launch_smooth_pre(int l, const SmootherParams& sp, const double* b_in, double* x_out) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        if (level_uses_f32(l)) {
            if (use_t6()) {
                launch_t6_smooth_pre(l, sp, b_in);
                return;
            }
            if (sp.num_pre == 2) {
                scale_b_only_f32_kernel<<<grd, blk, 0, stream>>>(L.n, L.d_jac_inv_d, b_in, L.d_b_f32);
                float w_sum = static_cast<float>(sp.pre_omegas[0] + sp.pre_omegas[1]);
                float w_prod = static_cast<float>(sp.pre_omegas[0] * sp.pre_omegas[1]);
                smooth_pre_cheb2_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, L.d_x_f32);
                return;
            }
            float* dst = (sp.num_pre % 2 == 1) ? L.d_x_f32 : L.d_tmp_f32;
            scale_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_jac_inv_d, b_in, L.d_b_f32, dst, static_cast<float>(sp.pre_omegas[0]));
            float* cur = dst;
            float* nxt = (cur == L.d_x_f32) ? L.d_tmp_f32 : L.d_x_f32;
            for (int s = 1; s < sp.num_pre; ++s) {
                smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                    L.d_val_norm_f32, L.d_b_f32, cur, nxt);
                std::swap(cur, nxt);
            }
            return;
        }
        double* dst = (sp.num_pre % 2 == 1) ? x_out : L.d_tmp;
        smooth_init_f64_kernel<<<grd, blk, 0, stream>>>(L.n, sp.pre_omegas[0], L.d_jac_inv_d, b_in, dst);
        double* cur = dst;
        double* nxt = (cur == x_out) ? L.d_tmp : x_out;
        for (int s = 1; s < sp.num_pre; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, sp.pre_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, L.d_jac_inv_d, b_in, cur, nxt);
            std::swap(cur, nxt);
        }
    }

    int32_t launch_smooth_post(int l, const SmootherParams& sp, const double* b_in, double* x_io) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        if (level_uses_f32(l)) {
            if (use_t6()) {
                launch_t6_smooth_post(l, sp, x_io);
                return FU_GPU_AGMG_OK;
            }
            float* cur = L.d_x_f32;
            float* nxt = L.d_tmp_f32;
            for (int s = 0; s < sp.num_post - 1; ++s) {
                smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                    L.d_val_norm_f32, L.d_b_f32, cur, nxt);
                std::swap(cur, nxt);
            }
            float w_last = static_cast<float>(sp.post_omegas[sp.num_post - 1]);
            smooth_step_mp_safe_f32_to_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, cur, x_io);
            return FU_GPU_AGMG_OK;
        }
        double* cur = x_io;
        double* nxt = L.d_tmp;
        for (int s = 0; s < sp.num_post; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, sp.post_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, L.d_jac_inv_d, b_in, cur, nxt);
            std::swap(cur, nxt);
        }
        if (cur != x_io) {
            CUDA_TRY(&last_error, cudaMemcpyAsync(x_io, cur, L.n * sizeof(double),
                                                  cudaMemcpyDeviceToDevice, stream));
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t launch_cycle(int l, bool k_mode, const double* b_in, double* x_out) {
        if (use_diag_precond_only) {
            int n0 = levels[0].n;
            int blk = 256, grd = (n0 + blk - 1) / blk;
            smooth_init_f64_kernel<<<grd, blk, 0, stream>>>(n0, 1.0, levels[0].d_jac_inv_d, b_in, x_out);
            return FU_GPU_AGMG_OK;
        }
        if (l >= fuse_start_level) {
            coarse_subcycle_single_block_kernel<<<1, 256, 0, stream>>>(
                k_mode ? k_sb_desc : v_sb_desc, b_in, x_out);
            return FU_GPU_AGMG_OK;
        }

        const SmootherParams sp = k_mode ? make_cheb4k3() : make_cheb2();
        const uint32_t kmask = k_mode ? 0x6u : 0u;
        const DevLevel& L = levels[l];
        const DevLevel& Lc = levels[l + 1];
        int blk = 256;
        int grd = (L.n + blk - 1) / blk;
        int grd_c = (Lc.n + blk - 1) / blk;

        launch_smooth_pre(l, sp, b_in, x_out);
        if (level_uses_f32(l)) {
            residual_f64_from_f32x_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, L.d_x_f32, L.d_r);
        } else {
            residual_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, x_out, L.d_r);
        }
        restrict_f64_kernel<<<grd_c, blk, 0, stream>>>(
            Lc.n, L.d_agg_ptr, L.d_agg_members, L.d_r, Lc.d_b);

        bool k_on_next = ((kmask & (1u << (l + 1))) != 0u) && (l + 1 < num_levels - 1);
        if (!k_on_next) {
            int32_t rc = launch_cycle(l + 1, k_mode, Lc.d_b, Lc.d_x);
            if (rc != FU_GPU_AGMG_OK) return rc;
        } else {
            int32_t rc = launch_cycle(l + 1, k_mode, Lc.d_b, Lc.d_c1);
            if (rc != FU_GPU_AGMG_OK) return rc;
            CUDA_TRY(&last_error, cudaMemsetAsync(Lc.d_dots1, 0, 2 * sizeof(double), stream));
            spmv_and_2dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c1, Lc.d_b, Lc.d_v1, Lc.d_dots1);
            kcycle_step1_res_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_b, Lc.d_v1, Lc.d_t);

            rc = launch_cycle(l + 1, k_mode, Lc.d_t, Lc.d_c2);
            if (rc != FU_GPU_AGMG_OK) return rc;
            CUDA_TRY(&last_error, cudaMemsetAsync(Lc.d_dots2, 0, 3 * sizeof(double), stream));
            spmv_and_3dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c2, Lc.d_v1, Lc.d_t, Lc.d_v2, Lc.d_dots2);
            kcycle_combine_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_dots2, Lc.d_c1, Lc.d_c2, Lc.d_x);
        }

        if (level_uses_f32(l)) {
            prolong_add_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(L.n, 1.0, L.d_agg, Lc.d_x, L.d_x_f32);
        } else {
            prolong_add_f64_kernel<<<grd, blk, 0, stream>>>(L.n, 1.0, L.d_agg, Lc.d_x, x_out);
        }
        return launch_smooth_post(l, sp, b_in, x_out);
    }

    int32_t capture_graph(bool k_mode) {
        cudaGraph_t& g = k_mode ? k_graph : v_graph;
        cudaGraphExec_t& ge = k_mode ? k_graph_exec : v_graph_exec;
        if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        if (g) { cudaGraphDestroy(g); g = nullptr; }
        CUDA_TRY(&last_error, cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        int32_t rc = launch_cycle(0, k_mode, d_r, d_w);
        cudaError_t end_err = cudaStreamEndCapture(stream, &g);
        if (rc != FU_GPU_AGMG_OK) {
            if (g) { cudaGraphDestroy(g); g = nullptr; }
            return rc;
        }
        if (end_err != cudaSuccess) {
            return cuda_fail(&last_error, end_err, "cudaStreamEndCapture", __LINE__);
        }
        CUDA_TRY(&last_error, cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        return FU_GPU_AGMG_OK;
    }

    int32_t apply_preconditioner(bool k_mode) {
        if (cfg.use_cuda_graph && !use_diag_precond_only) {
            cudaGraphExec_t& ge = k_mode ? k_graph_exec : v_graph_exec;
            if (!ge) {
                int32_t rc = capture_graph(k_mode);
                if (rc != FU_GPU_AGMG_OK) return rc;
            }
            CUDA_TRY(&last_error, cudaGraphLaunch(ge, stream));
            return FU_GPU_AGMG_OK;
        }
        return launch_cycle(0, k_mode, d_r, d_w);
    }

    int32_t run_pcg_phase(int n, int max_it, double target2, int& iters_done, bool& converged, double& rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        double rz_old = 0.0;
        converged = false;
        iters_done = 0;
        for (int it = 1; it <= max_it; ++it) {
            int32_t rc = apply_preconditioner(false);
            if (rc != FU_GPU_AGMG_OK) return rc;
            CUDA_TRY(&last_error, cudaMemsetAsync(d_wq, 0, sizeof(double), stream));
            dot_kernel<<<grd, blk, 0, stream>>>(n, d_r, d_w, d_wq);
            if (it == 1) {
                CUDA_TRY(&last_error, cudaMemcpyAsync(d_D_hist[0], d_w, n * sizeof(double),
                                                      cudaMemcpyDeviceToDevice, stream));
            } else {
                pcg_p_update_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_wq, rz_old, d_D_hist[0]);
            }
            CUDA_TRY(&last_error, cudaMemsetAsync(d_dots, 0, 2 * sizeof(double), stream));
            spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                d_D_hist[0], d_r, d_Q_hist[0], d_dots);
            CUDA_TRY(&last_error, cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
            fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(
                n, d_dots, d_D_hist[0], d_Q_hist[0], d_x, d_r, d_rr);

            CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[0], d_dots, 2 * sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[3], d_wq, sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            iters_done = it;
            rr_out = h_scalars_pinned[2];
            rz_old = h_scalars_pinned[3];
            if (!std::isfinite(rr_out) || !std::isfinite(h_scalars_pinned[0]) ||
                h_scalars_pinned[0] <= 0.0 || !std::isfinite(rz_old)) break;
            if (rr_out <= target2) {
                converged = true;
                break;
            }
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t run_fcg1_phase(int n, int max_it, double target2, int& iters_done, bool& converged, double& rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        converged = false;
        iters_done = 0;
        for (int it = 1; it <= max_it; ++it) {
            int32_t rc = apply_preconditioner(true);
            if (rc != FU_GPU_AGMG_OK) return rc;
            int cur = (it - 1) & 1;
            int prv = cur ^ 1;
            double* d_cur = d_D_hist[cur];
            double* q_cur = d_Q_hist[cur];
            if (it == 1) {
                CUDA_TRY(&last_error, cudaMemcpyAsync(d_cur, d_w, n * sizeof(double),
                                                      cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_TRY(&last_error, cudaMemsetAsync(d_wq, 0, sizeof(double), stream));
                dot_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_Q_hist[prv], d_wq);
                fcg1_ortho_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_D_hist[prv], d_wq, d_gamma_prev, d_cur);
            }
            CUDA_TRY(&last_error, cudaMemsetAsync(d_dots, 0, 2 * sizeof(double), stream));
            spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                d_cur, d_r, q_cur, d_dots);
            CUDA_TRY(&last_error, cudaMemcpyAsync(d_gamma_prev, &d_dots[0], sizeof(double),
                                                  cudaMemcpyDeviceToDevice, stream));
            CUDA_TRY(&last_error, cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
            fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(n, d_dots, d_cur, q_cur, d_x, d_r, d_rr);

            CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[0], d_dots, sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            iters_done = it;
            rr_out = h_scalars_pinned[2];
            if (!std::isfinite(rr_out) || !std::isfinite(h_scalars_pinned[0]) ||
                h_scalars_pinned[0] <= 0.0) break;
            if (rr_out <= target2) {
                converged = true;
                break;
            }
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t compute_true_residual_norm2_with_b(int n, const double* d_b_in, double& true_rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        CUDA_TRY(&last_error, cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
        residual_and_norm2_kernel<<<grd, blk, 0, stream>>>(
            n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val, d_b_in, d_x, d_r, d_rr);
        CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        true_rr_out = h_scalars_pinned[2];
        return FU_GPU_AGMG_OK;
    }

    int32_t compute_true_residual_norm2(int n, double& true_rr_out) {
        return compute_true_residual_norm2_with_b(n, d_b, true_rr_out);
    }
};

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

FU_GPU_AGMG_API int32_t fu_gpu_agmg_probe(FuGpuAgmgDeviceInfo* out) {
    if (!out) {
        set_error(nullptr, "fu_gpu_agmg_probe: null output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_error(nullptr, err == cudaSuccess ? "no CUDA-capable GPU detected"
                                              : std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    int dev_id = (out->device_id >= 0 && out->device_id < count) ? out->device_id : 0;
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev_id);
    if (err != cudaSuccess) {
        return cuda_fail(nullptr, err, "cudaGetDeviceProperties", __LINE__);
    }
    int mem_clock_khz = 0, mem_bus_bits = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev_id);
    cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev_id);
    double peak_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * (static_cast<double>(mem_bus_bits) / 8.0) / 1e6;

    size_t free_vram = 0, total_vram = prop.totalGlobalMem;
    if (cudaSetDevice(dev_id) == cudaSuccess) {
        cudaMemGetInfo(&free_vram, &total_vram);
    }

    std::memset(out, 0, sizeof(*out));
    out->abi_version = FU_GPU_AGMG_ABI_VERSION;
    out->device_id = dev_id;
    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    out->multiprocessor_count = prop.multiProcessorCount;
    out->unified_memory = prop.integrated ? 1 : 0;
    out->native_f64 = (prop.major >= 2) ? 1 : 0;
    out->total_vram_bytes = static_cast<uint64_t>(total_vram);
    out->free_vram_bytes = static_cast<uint64_t>(free_vram);
    out->peak_bandwidth_gb_s = peak_bw_gbs;
    std::snprintf(out->name, sizeof(out->name), "%s", prop.name);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_create(const FuGpuAgmgConfig* cfg, FuGpuAgmgHandle** out) {
    if (!cfg || !out) {
        set_error(nullptr, "fu_gpu_agmg_create: null config or output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (cfg->abi_version != FU_GPU_AGMG_ABI_VERSION) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "ABI version mismatch: expected %u, got %u",
                      FU_GPU_AGMG_ABI_VERSION, cfg->abi_version);
        set_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_ABI_MISMATCH;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_error(nullptr, err == cudaSuccess ? "no CUDA-capable GPU detected"
                                              : std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    if (cfg->device_id < 0 || cfg->device_id >= count) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "invalid CUDA device_id %d (available: %d)", cfg->device_id, count);
        set_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }

    FuGpuAgmgHandle* h = new FuGpuAgmgHandle();
    h->cfg = *cfg;
    if (h->cfg.precision_mode == FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL) {
        const char* bf16 = std::getenv("FAST_UNSTEADY_GPU_AMG_BF16");
        if (bf16 && std::strcmp(bf16, "1") == 0) h->cfg.precision_mode = FU_GPU_AGMG_PREC_MP_T6_BF16;
    }
    if (!std::isfinite(h->cfg.tol) || h->cfg.tol <= 0.0) h->cfg.tol = 1e-9;
    if (h->cfg.max_iters <= 0) h->cfg.max_iters = 100;
    if (h->cfg.adaptive_switch_iters <= 0) h->cfg.adaptive_switch_iters = 16;
    if (h->cfg.coarsest_max <= 0) h->cfg.coarsest_max = 64;
    if (h->cfg.fuse_threshold <= 0) h->cfg.fuse_threshold = 512;
    if (h->cfg.freeze_steps < 0) h->cfg.freeze_steps = 20;
    if (!std::isfinite(h->cfg.beta) || h->cfg.beta <= 0.0 || h->cfg.beta >= 1.0) h->cfg.beta = 0.25;
    if (!std::isfinite(h->cfg.mu_max) || h->cfg.mu_max <= 1.0) h->cfg.mu_max = 4.0;
    *out = h;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_analyze(FuGpuAgmgHandle* h,
                                            int32_t n,
                                            const int32_t* row_ptr,
                                            const int32_t* col_idx) {
    if (!h || !row_ptr || !col_idx) {
        set_error(h ? &h->last_error : nullptr, "fu_gpu_agmg_analyze: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (n <= 0 || row_ptr[0] != 0) {
        set_error(&h->last_error, "fu_gpu_agmg_analyze: n <= 0 or row_ptr[0] != 0");
        return FU_GPU_AGMG_ERR_PATTERN;
    }
    int32_t nnz = row_ptr[n];
    if (nnz < n) {
        set_error(&h->last_error, "fu_gpu_agmg_analyze: nnz < n (missing diagonals)");
        return FU_GPU_AGMG_ERR_PATTERN;
    }
    for (int32_t i = 0; i < n; ++i) {
        int32_t s = row_ptr[i], e = row_ptr[i + 1];
        if (s < 0 || s >= e || e > nnz) {
            set_error(&h->last_error, "fu_gpu_agmg_analyze: invalid row_ptr bounds");
            return FU_GPU_AGMG_ERR_PATTERN;
        }
        if (col_idx[s] != i) {
            set_error(&h->last_error, "fu_gpu_agmg_analyze: expected diagonal first in upper CSR row");
            return FU_GPU_AGMG_ERR_PATTERN;
        }
        for (int32_t k = s + 1; k < e; ++k) {
            if (col_idx[k] <= col_idx[k - 1] || col_idx[k] >= n) {
                set_error(&h->last_error, "fu_gpu_agmg_analyze: column indices not strictly increasing or out of range");
                return FU_GPU_AGMG_ERR_PATTERN;
            }
        }
    }

    h->free_gpu();
    h->upper_n = n;
    h->upper_nnz = nnz;
    h->upper_row_ptr.assign(row_ptr, row_ptr + n + 1);
    h->upper_col_idx.assign(col_idx, col_idx + nnz);
    h->last_upper_values.clear();
    h->upper_in_full.clear();
    h->diag_scratch.resize(n);
    h->galerkin_refreshes = 0;
    h->analyzed = true;
    h->uploaded = false;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_factor_solve(FuGpuAgmgHandle* h,
                                                 const double* upper_values,
                                                 const double* rhs,
                                                 double* sol,
                                                 FuGpuAgmgSolveInfo* info) {
    if (!h || !upper_values || !rhs || !sol) {
        set_error(h ? &h->last_error : nullptr, "fu_gpu_agmg_factor_solve: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->analyzed) {
        set_error(&h->last_error, "fu_gpu_agmg_factor_solve called before fu_gpu_agmg_analyze");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }

    CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.device_id));

    const int32_t n = h->upper_n;
    const int32_t nnz = h->upper_nnz;
    auto t_setup0 = std::chrono::steady_clock::now();

    auto do_full_rebuild = [&](double& out_setup_ms) -> int32_t {
        auto t0 = std::chrono::steady_clock::now();
        HostCsr full_a;
        std::vector<int32_t> full_from_upper;
        std::vector<uint8_t> upper_in_full;
        int32_t rc = expand_upper_to_full_csr(n, h->upper_row_ptr, h->upper_col_idx,
                                              upper_values, full_a, full_from_upper,
                                              upper_in_full, &h->last_error);
        if (rc != FU_GPU_AGMG_OK) return rc;
        std::vector<HostLevel> host_levels = build_agmg_hierarchy(
            std::move(full_a), h->cfg.beta, h->cfg.mu_max, h->cfg.coarsest_max, MAX_LEVELS);
        rc = h->upload_hierarchy(host_levels, full_from_upper);
        if (rc != FU_GPU_AGMG_OK) return rc;
        h->upper_in_full = std::move(upper_in_full);
        h->last_upper_values.assign(upper_values, upper_values + nnz);
        h->steps_since_rebuild = 0;
        h->has_base_iters = false;
        h->base_iters = 0;
        h->last_iters = 0;
        auto t1 = std::chrono::steady_clock::now();
        out_setup_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return FU_GPU_AGMG_OK;
    };

    int32_t refresh_kind = 0; // 0 = full rebuild, 1 = GPU diag refresh, 2 = bitwise skip, 3 = GPU Galerkin refresh
    bool has_cached = h->uploaded && static_cast<int32_t>(h->last_upper_values.size()) == nnz &&
                      static_cast<int32_t>(h->upper_in_full.size()) == nnz;
    bool all_diag_eq = true;
    bool all_off_eq = true;
    bool newly_nonzero = false;
    if (has_cached) {
        for (int32_t i = 0; i < n; ++i) {
            int32_t s = h->upper_row_ptr[i];
            int32_t e = h->upper_row_ptr[i + 1];
            double d = upper_values[s];
            if (!std::isfinite(d) || d <= 0.0) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "non-positive or non-finite diagonal pivot at row %d (%g)", i, d);
                set_error(&h->last_error, buf);
                return FU_GPU_AGMG_ERR_ZERO_PIVOT;
            }
            if (f64_bits(d) != f64_bits(h->last_upper_values[s])) {
                all_diag_eq = false;
            }
            for (int32_t k = s + 1; k < e; ++k) {
                double v = upper_values[k];
                if (!std::isfinite(v)) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf), "non-finite off-diagonal entry at row %d", i);
                    set_error(&h->last_error, buf);
                    return FU_GPU_AGMG_ERR_INVALID_ARG;
                }
                if (f64_bits(v) != f64_bits(h->last_upper_values[k])) {
                    all_off_eq = false;
                }
                if (!h->upper_in_full[k] && v != 0.0) {
                    newly_nonzero = true;
                }
            }
        }
    }

    double setup_ms = 0.0;
    bool iter_degraded = h->has_base_iters && (h->last_iters > std::max(25, 2 * h->base_iters));
    bool can_galerkin = has_cached && !newly_nonzero &&
                        !h->use_diag_precond_only &&
                        (h->cfg.freeze_steps > 0) &&
                        (h->steps_since_rebuild < h->cfg.freeze_steps) &&
                        !iter_degraded;

    if (has_cached && all_off_eq && all_diag_eq) {
        refresh_kind = 2;
        auto t_setup1 = std::chrono::steady_clock::now();
        setup_ms = std::chrono::duration<double, std::milli>(t_setup1 - t_setup0).count();
    } else if (has_cached && all_off_eq) {
        refresh_kind = 1;
        for (int32_t i = 0; i < n; ++i) {
            int32_t s = h->upper_row_ptr[i];
            h->diag_scratch[i] = upper_values[s];
            h->last_upper_values[s] = upper_values[s];
        }
        int32_t rc = h->refresh_diagonals(h->diag_scratch.data(), setup_ms);
        if (rc != FU_GPU_AGMG_OK) return rc;
    } else if (can_galerkin) {
        bool bad_diag = false;
        int32_t rc = h->refresh_galerkin(upper_values, setup_ms, bad_diag);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (!bad_diag) {
            refresh_kind = 3;
            h->last_upper_values.assign(upper_values, upper_values + nnz);
            h->steps_since_rebuild++;
            h->galerkin_refreshes++;
        } else {
            refresh_kind = 0;
            rc = do_full_rebuild(setup_ms);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
    } else {
        refresh_kind = 0;
        int32_t rc = do_full_rebuild(setup_ms);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }

    // Solve phase (pinned H2D/D2H for full PCIe DMA throughput)
    int blk = 256, grd = (n + blk - 1) / blk;
    std::memcpy(h->h_io_pinned, rhs, static_cast<size_t>(n) * sizeof(double));
    CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_b, h->h_io_pinned, n * sizeof(double),
                                             cudaMemcpyHostToDevice, h->stream));
    CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_rr, 0, sizeof(double), h->stream));
    dot_kernel<<<grd, blk, 0, h->stream>>>(n, h->d_b, h->d_b, h->d_rr);
    CUDA_TRY(&h->last_error, cudaMemcpyAsync(&h->h_scalars_pinned[2], h->d_rr, sizeof(double),
                                             cudaMemcpyDeviceToHost, h->stream));
    CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    double b_norm2 = h->h_scalars_pinned[2];

    if (!std::isfinite(b_norm2)) {
        set_error(&h->last_error, "rhs contains non-finite values");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }

    if (b_norm2 == 0.0) {
        std::memset(sol, 0, static_cast<size_t>(n) * sizeof(double));
        if (info) {
            std::memset(info, 0, sizeof(*info));
            info->converged = 1;
            info->iters = 0;
            info->num_levels = h->num_levels;
            info->used_diag_refresh = refresh_kind;
            info->used_k_cycle = 0;
            info->galerkin_refreshes = h->galerkin_refreshes;
            info->vram_used_bytes = h->vram_used_bytes;
            info->rel_residual = 0.0;
            info->setup_ms = setup_ms;
            info->solve_ms = 0.0;
            info->operator_complexity = h->operator_complexity;
        }
        return FU_GPU_AGMG_OK;
    }

    double target2 = h->cfg.tol * h->cfg.tol * b_norm2;
    int total_iters = 0;
    bool converged = false;
    bool used_k = false;
    double true_rr = b_norm2;
    double solve_ms = 0.0;

    auto run_krylov_solve = [&]() -> int32_t {
        total_iters = 0;
        converged = false;
        used_k = false;
        double rr = b_norm2;

        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, n * sizeof(double), h->stream));
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, h->d_b, n * sizeof(double),
                                                 cudaMemcpyDeviceToDevice, h->stream));
        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_start, h->stream));

        bool start_with_k = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1) ||
                            (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && h->sticky_k_cycle);

        if (start_with_k && !h->use_diag_precond_only) {
            used_k = true;
            int it_k = 0;
            int32_t rc = h->run_fcg1_phase(n, h->cfg.max_iters, target2, it_k, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_k;
        } else {
            int probe_limit = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && !h->use_diag_precond_only)
                                  ? std::min(h->cfg.adaptive_switch_iters, h->cfg.max_iters)
                                  : h->cfg.max_iters;
            int it_v = 0;
            int32_t rc = h->run_pcg_phase(n, probe_limit, target2, it_v, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_v;

            if (!converged && h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE &&
                !h->use_diag_precond_only && total_iters < h->cfg.max_iters) {
                bool fast_v_progress = std::isfinite(rr) && (rr <= 1e-11 * b_norm2);
                if (fast_v_progress) {
                    int it_v2 = 0;
                    rc = h->run_pcg_phase(n, h->cfg.max_iters - total_iters, target2, it_v2, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_v2;
                }
                if (!converged && total_iters < h->cfg.max_iters) {
                    used_k = true;
                    h->sticky_k_cycle = true;
                    double cur_true_rr = b_norm2;
                    rc = h->compute_true_residual_norm2(n, cur_true_rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    if (!std::isfinite(cur_true_rr) || cur_true_rr > b_norm2) {
                        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, n * sizeof(double), h->stream));
                        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, h->d_b, n * sizeof(double),
                                                                 cudaMemcpyDeviceToDevice, h->stream));
                    }
                    int it_k = 0;
                    rc = h->run_fcg1_phase(n, h->cfg.max_iters - total_iters, target2, it_k, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_k;
                }
            }
        }

        // Verify true residual on GPU; if recursive residual drifted slightly above tol, polish!
        true_rr = rr;
        {
            int32_t rc = h->compute_true_residual_norm2(n, true_rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            if (converged && true_rr > target2 && total_iters < h->cfg.max_iters) {
                int polish_max = std::min(4, h->cfg.max_iters - total_iters);
                int it_p = 0;
                bool p_conv = false;
                if (used_k && !h->use_diag_precond_only) {
                    rc = h->run_fcg1_phase(n, polish_max, target2, it_p, p_conv, true_rr);
                } else {
                    rc = h->run_pcg_phase(n, polish_max, target2, it_p, p_conv, true_rr);
                }
                if (rc != FU_GPU_AGMG_OK) return rc;
                total_iters += it_p;
                rc = h->compute_true_residual_norm2(n, true_rr);
                if (rc != FU_GPU_AGMG_OK) return rc;
            }
            converged = std::isfinite(true_rr) && (true_rr <= target2 * 1.05);
        }

        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_stop, h->stream));
        CUDA_TRY(&h->last_error, cudaEventSynchronize(h->ev_stop));
        float gpu_solve_ms_f = 0.0f;
        CUDA_TRY(&h->last_error, cudaEventElapsedTime(&gpu_solve_ms_f, h->ev_start, h->ev_stop));
        solve_ms = static_cast<double>(gpu_solve_ms_f);
        return FU_GPU_AGMG_OK;
    };

    int32_t solve_rc = run_krylov_solve();
    if (solve_rc != FU_GPU_AGMG_OK) return solve_rc;

    // Adaptive fallback: if frozen-P Galerkin refresh or diagonal-only refresh failed to converge
    // (e.g., sudden wetting-front conductance shock), immediately rebuild the hierarchy once.
    if ((refresh_kind == 3 || refresh_kind == 1) && !converged) {
        double rebuild_ms = 0.0;
        int32_t rc = do_full_rebuild(rebuild_ms);
        if (rc != FU_GPU_AGMG_OK) return rc;
        setup_ms += rebuild_ms;
        refresh_kind = 0;
        // Re-upload RHS into freshly allocated d_b after full rebuild.
        std::memcpy(h->h_io_pinned, rhs, static_cast<size_t>(n) * sizeof(double));
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_b, h->h_io_pinned, n * sizeof(double),
                                                 cudaMemcpyHostToDevice, h->stream));
        solve_rc = run_krylov_solve();
        if (solve_rc != FU_GPU_AGMG_OK) return solve_rc;
    }

    h->last_iters = total_iters;
    if (!h->has_base_iters) {
        h->base_iters = total_iters;
        h->has_base_iters = true;
    }

    CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_io_pinned, h->d_x, n * sizeof(double),
                                             cudaMemcpyDeviceToHost, h->stream));
    CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    std::memcpy(sol, h->h_io_pinned, static_cast<size_t>(n) * sizeof(double));
    double rel_res = std::sqrt(std::max(true_rr, 0.0)) / std::sqrt(b_norm2);

    if (info) {
        std::memset(info, 0, sizeof(*info));
        info->converged = converged ? 1 : 0;
        info->iters = total_iters;
        info->num_levels = h->num_levels;
        info->used_diag_refresh = refresh_kind;
        info->used_k_cycle = used_k ? 1 : 0;
        info->galerkin_refreshes = h->galerkin_refreshes;
        info->vram_used_bytes = h->vram_used_bytes;
        info->rel_residual = rel_res;
        info->setup_ms = setup_ms;
        info->solve_ms = solve_ms;
        info->operator_complexity = h->operator_complexity;
    }

    if (!converged) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "GPU AGMG did not converge in %d iterations (rel_res=%.3e > tol=%.3e)",
                      total_iters, rel_res, h->cfg.tol);
        set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API void fu_gpu_agmg_destroy(FuGpuAgmgHandle* h) {
    delete h;
}

FU_GPU_AGMG_API const char* fu_gpu_agmg_last_error(const FuGpuAgmgHandle* h) {
    if (h && !h->last_error.empty()) {
        return h->last_error.c_str();
    }
    return g_last_error.c_str();
}

} // extern "C"

// ============================================================================
// Internal Device-Resident Bridge for `dw_vram_engine.cu`
// ============================================================================

namespace fu_agmg_internal {

void bind_external_stream(FuGpuAgmgHandle* h, cudaStream_t stream) {
    if (!h) return;
    h->external_stream = stream;
    if (!h->stream) {
        h->stream = stream;
    }
}

uint64_t vram_used_bytes(const FuGpuAgmgHandle* h) {
    return h ? h->vram_used_bytes : 0ULL;
}

uint64_t estimate_vram_bytes(int32_t n, int32_t upper_nnz) {
    uint64_t nu = (n > 0) ? static_cast<uint64_t>(n) : 0ULL;
    uint64_t full_nnz = (upper_nnz > 0) ? (static_cast<uint64_t>(upper_nnz) * 2ULL) : 0ULL;
    return nu * 360ULL + full_nnz * 48ULL + (4ULL << 20);
}

const double* get_solution_device_ptr(const FuGpuAgmgHandle* h) {
    return h ? h->d_x : nullptr;
}

static int32_t rebuild_from_device_upper(FuGpuAgmgHandle* h,
                                         const double* d_upper_values,
                                         double& out_ms) {
    auto t0 = std::chrono::steady_clock::now();
    CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.device_id));
    const int32_t n = h->upper_n;
    const int32_t nnz = h->upper_nnz;
    std::vector<double> host_upper(static_cast<size_t>(nnz));
    if (h->stream) {
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(host_upper.data(), d_upper_values,
                                                 static_cast<size_t>(nnz) * sizeof(double),
                                                 cudaMemcpyDeviceToHost, h->stream));
        CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    } else {
        CUDA_TRY(&h->last_error, cudaMemcpy(host_upper.data(), d_upper_values,
                                            static_cast<size_t>(nnz) * sizeof(double),
                                            cudaMemcpyDeviceToHost));
    }
    HostCsr full_a;
    std::vector<int32_t> full_from_upper;
    std::vector<uint8_t> upper_in_full;
    int32_t rc = expand_upper_to_full_csr(n, h->upper_row_ptr, h->upper_col_idx,
                                          host_upper.data(), full_a, full_from_upper,
                                          upper_in_full, &h->last_error);
    if (rc != FU_GPU_AGMG_OK) return rc;
    std::vector<HostLevel> host_levels = build_agmg_hierarchy(
        std::move(full_a), h->cfg.beta, h->cfg.mu_max, h->cfg.coarsest_max, MAX_LEVELS);
    rc = h->upload_hierarchy(host_levels, full_from_upper);
    if (rc != FU_GPU_AGMG_OK) return rc;
    h->upper_in_full = std::move(upper_in_full);
    h->steps_since_rebuild = 0;
    h->has_base_iters = false;
    h->force_rebuild_next = false;
    h->base_iters = 0;
    h->last_iters = 0;
    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return FU_GPU_AGMG_OK;
}

int32_t refresh_galerkin_device(FuGpuAgmgHandle* h,
                                const double* d_upper_values,
                                bool force_rebuild,
                                int32_t& refresh_kind_out,
                                double& refresh_ms_out) {
    if (!h || !d_upper_values) {
        set_error(h ? &h->last_error : nullptr, "refresh_galerkin_device: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->analyzed) {
        set_error(&h->last_error, "refresh_galerkin_device called before analyze");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.device_id));

    bool iter_degraded = h->has_base_iters && (h->last_iters > std::max(25, 2 * h->base_iters));
    bool can_galerkin = h->uploaded &&
                        !force_rebuild &&
                        !h->force_rebuild_next &&
                        !h->use_diag_precond_only &&
                        (h->cfg.freeze_steps > 0) &&
                        (h->steps_since_rebuild < h->cfg.freeze_steps) &&
                        !iter_degraded;

    if (can_galerkin) {
        bool bad_diag = false;
        int32_t rc = h->refresh_galerkin_device_only(d_upper_values, refresh_ms_out, bad_diag);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (!bad_diag) {
            refresh_kind_out = 3;
            h->steps_since_rebuild++;
            h->galerkin_refreshes++;
            return FU_GPU_AGMG_OK;
        }
    }

    refresh_kind_out = 0;
    return rebuild_from_device_upper(h, d_upper_values, refresh_ms_out);
}

int32_t refresh_diag_from_upper_device(FuGpuAgmgHandle* h,
                                       const double* d_upper_values,
                                       const int32_t* d_upper_row_ptr,
                                       double& refresh_ms_out) {
    if (!h || !d_upper_values || !d_upper_row_ptr) {
        set_error(h ? &h->last_error : nullptr, "refresh_diag_from_upper_device: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->uploaded) {
        set_error(&h->last_error, "refresh_diag_from_upper_device called before hierarchy upload");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.device_id));
    return h->refresh_diagonals_from_upper_device(d_upper_values, d_upper_row_ptr, refresh_ms_out);
}

int32_t solve_device(FuGpuAgmgHandle* h,
                     const double* d_rhs,
                     const double* d_upper_values,
                     double* d_sol_out,
                     int32_t& refresh_kind_io,
                     int32_t& iters_out,
                     int32_t& used_k_out,
                     bool& converged_out,
                     double& solve_ms_out,
                     double& extra_rebuild_ms_out) {
    if (!h || !d_rhs || !d_upper_values) {
        set_error(h ? &h->last_error : nullptr, "solve_device: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->uploaded) {
        set_error(&h->last_error, "solve_device called before hierarchy upload");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    CUDA_TRY(&h->last_error, cudaSetDevice(h->cfg.device_id));

    const int32_t n = h->upper_n;
    const int blk = 256, grd = (n + blk - 1) / blk;
    extra_rebuild_ms_out = 0.0;
    solve_ms_out = 0.0;
    iters_out = 0;
    used_k_out = 0;
    converged_out = false;

    CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_rr, 0, sizeof(double), h->stream));
    dot_kernel<<<grd, blk, 0, h->stream>>>(n, d_rhs, d_rhs, h->d_rr);
    CUDA_TRY(&h->last_error, cudaMemcpyAsync(&h->h_scalars_pinned[2], h->d_rr, sizeof(double),
                                             cudaMemcpyDeviceToHost, h->stream));
    CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    double b_norm2 = h->h_scalars_pinned[2];

    if (!std::isfinite(b_norm2)) {
        set_error(&h->last_error, "device rhs contains non-finite values");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (b_norm2 == 0.0) {
        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, static_cast<size_t>(n) * sizeof(double), h->stream));
        if (d_sol_out && d_sol_out != h->d_x) {
            CUDA_TRY(&h->last_error, cudaMemsetAsync(d_sol_out, 0, static_cast<size_t>(n) * sizeof(double), h->stream));
        }
        converged_out = true;
        return FU_GPU_AGMG_OK;
    }

    double target2 = h->cfg.tol * h->cfg.tol * b_norm2;
    int total_iters = 0;
    bool converged = false;
    bool used_k = false;
    double true_rr = b_norm2;

    auto run_krylov_device = [&]() -> int32_t {
        total_iters = 0;
        converged = false;
        used_k = false;
        double rr = b_norm2;

        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, static_cast<size_t>(n) * sizeof(double), h->stream));
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, d_rhs, static_cast<size_t>(n) * sizeof(double),
                                                 cudaMemcpyDeviceToDevice, h->stream));
        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_start, h->stream));

        bool start_with_k = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1) ||
                            (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && h->sticky_k_cycle);

        if (start_with_k && !h->use_diag_precond_only) {
            used_k = true;
            int it_k = 0;
            int32_t rc = h->run_fcg1_phase(n, h->cfg.max_iters, target2, it_k, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_k;
        } else {
            int probe_limit = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && !h->use_diag_precond_only)
                                  ? std::min(h->cfg.adaptive_switch_iters, h->cfg.max_iters)
                                  : h->cfg.max_iters;
            int it_v = 0;
            int32_t rc = h->run_pcg_phase(n, probe_limit, target2, it_v, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_v;

            if (!converged && h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE &&
                !h->use_diag_precond_only && total_iters < h->cfg.max_iters) {
                bool fast_v_progress = std::isfinite(rr) && (rr <= 1e-11 * b_norm2);
                if (fast_v_progress) {
                    int it_v2 = 0;
                    rc = h->run_pcg_phase(n, h->cfg.max_iters - total_iters, target2, it_v2, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_v2;
                }
                if (!converged && total_iters < h->cfg.max_iters) {
                    used_k = true;
                    h->sticky_k_cycle = true;
                    double cur_true_rr = b_norm2;
                    rc = h->compute_true_residual_norm2_with_b(n, d_rhs, cur_true_rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    if (!std::isfinite(cur_true_rr) || cur_true_rr > b_norm2) {
                        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, static_cast<size_t>(n) * sizeof(double), h->stream));
                        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, d_rhs, static_cast<size_t>(n) * sizeof(double),
                                                                 cudaMemcpyDeviceToDevice, h->stream));
                    }
                    int it_k = 0;
                    rc = h->run_fcg1_phase(n, h->cfg.max_iters - total_iters, target2, it_k, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_k;
                }
            }
        }

        true_rr = rr;
        {
            int32_t rc = h->compute_true_residual_norm2_with_b(n, d_rhs, true_rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            if (converged && true_rr > target2 && total_iters < h->cfg.max_iters) {
                int polish_max = std::min(4, h->cfg.max_iters - total_iters);
                int it_p = 0;
                bool p_conv = false;
                if (used_k && !h->use_diag_precond_only) {
                    rc = h->run_fcg1_phase(n, polish_max, target2, it_p, p_conv, true_rr);
                } else {
                    rc = h->run_pcg_phase(n, polish_max, target2, it_p, p_conv, true_rr);
                }
                if (rc != FU_GPU_AGMG_OK) return rc;
                total_iters += it_p;
                rc = h->compute_true_residual_norm2_with_b(n, d_rhs, true_rr);
                if (rc != FU_GPU_AGMG_OK) return rc;
            }
            converged = std::isfinite(true_rr) && (true_rr <= target2 * 1.05);
        }

        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_stop, h->stream));
        CUDA_TRY(&h->last_error, cudaEventSynchronize(h->ev_stop));
        float ms_f = 0.0f;
        CUDA_TRY(&h->last_error, cudaEventElapsedTime(&ms_f, h->ev_start, h->ev_stop));
        solve_ms_out += static_cast<double>(ms_f);
        return FU_GPU_AGMG_OK;
    };

    int32_t rc = run_krylov_device();
    if (rc != FU_GPU_AGMG_OK) return rc;

    // Adaptive fallback if frozen-P Galerkin or diagonal-only refresh failed to converge
    if ((refresh_kind_io == 3 || refresh_kind_io == 1) && !converged) {
        rc = rebuild_from_device_upper(h, d_upper_values, extra_rebuild_ms_out);
        if (rc != FU_GPU_AGMG_OK) return rc;
        refresh_kind_io = 0;
        rc = run_krylov_device();
        if (rc != FU_GPU_AGMG_OK) return rc;
    }

    h->last_iters = total_iters;
    if (!h->has_base_iters) {
        h->base_iters = total_iters;
        h->has_base_iters = true;
    } else if (refresh_kind_io == 3 && total_iters > std::max(30, 3 * std::max(h->base_iters, 5))) {
        h->force_rebuild_next = true;
    }

    if (d_sol_out && d_sol_out != h->d_x) {
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(d_sol_out, h->d_x, static_cast<size_t>(n) * sizeof(double),
                                                 cudaMemcpyDeviceToDevice, h->stream));
    }

    iters_out = total_iters;
    used_k_out = used_k ? 1 : 0;
    converged_out = converged;

    if (!converged) {
        double rel_res = std::sqrt(std::max(true_rr, 0.0)) / std::sqrt(b_norm2);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "GPU AGMG (VRAM-DW) did not converge in %d iterations (rel_res=%.3e > tol=%.3e)",
                      total_iters, rel_res, h->cfg.tol);
        set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
    }
    return FU_GPU_AGMG_OK;
}

} // namespace fu_agmg_internal
