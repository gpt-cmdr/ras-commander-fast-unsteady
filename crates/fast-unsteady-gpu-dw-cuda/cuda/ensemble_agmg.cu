// MIT License — Ensemble-AGMG-B: batched multi-storm GPU PCG on one shared max-envelope
// Notay double-pairwise hierarchy (opt-in `fu_gpu_ens_*` exports; no single-storm path changes).
//
// B storms on one mesh give B SPD SDD M-matrices A_b = D_b + T_b with one sparsity pattern and
// different values. One unscaled boolean aggregation hierarchy {P_l} is built on the entrywise
// envelope of the storms (largest diagonal, most negative off-diagonal). Every storm then gets
// its own exact Galerkin operators P_l^T A_b P_l on the shared coarse patterns (a boolean P keeps
// each of them an SDD M-matrix carrying the storm's own storage), and all storms run V-cycle
// preconditioned CG together:
//   - one launch per kernel for the whole batch: row pointers, column indices, aggregate maps and
//     Galerkin gather lists are read once per row for all storms;
//   - values and vectors interleaved storm-fastest ([nnz][B], [n][B]) or storm-blocked
//     ([B][nnz], [B][n]);
//   - a per-storm active mask: a storm that reaches tolerance stops updating and its threads idle;
//   - every per-storm operation (products, smoother sweeps, restriction, prolongation, dot
//     products) uses explicitly rounded arithmetic and a reduction order fixed by the row count
//     alone, so one storm's iterates are bitwise the same for any batch size or layout.
//
// V-cycle: Chebyshev-2 Jacobi pre/post smoothing (the same weights as the single-storm plugin's
// cheb2), residual fused into the restriction, prolongation fused into the first post sweep, and
// an explicit dense inverse of each storm's coarsest operator (built on the host at update time).

#ifndef FU_GPU_AGMG_EXPORTS
#define FU_GPU_AGMG_EXPORTS
#endif
#include "agmg_plugin.h"

#include <cuda_runtime.h>
#include "cuda_device_scope.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_ens_error;

constexpr int kTile = 64;         // rows per block tile and per first-pass reduction
constexpr int kFinThreads = 256;  // threads of a second-pass reduction block
constexpr int kMaxLevels = 24;
constexpr int kMaxCoarsest = 1024;

// Chebyshev-2 Jacobi weights for a D^-1 A spectrum in [0.25, 2] (single-storm `make_cheb2`).
constexpr double kChebC = 1.125;
constexpr double kChebD = 0.875;

enum FinMode : int {
    FIN_NORM = 0,   // bnorm = sqrt(sum); a zero right-hand side is converged at once
    FIN_RZ0 = 1,    // rz = sum
    FIN_ALPHA = 2,  // alpha = rz / sum (breakdown stops the storm); iters += 1
    FIN_CONV = 3,   // rr = sum; stop the storm when sqrt(rr) <= tol * bnorm
    FIN_BETA = 4,   // beta = sum / rz; rz = sum
    FIN_TRUE = 5,   // rr = sum (true residual), every storm
};

static void ens_set_error(std::string* slot, const std::string& msg) {
    g_ens_error = msg;
    if (slot) *slot = msg;
}

static int32_t ens_cuda_fail(std::string* slot, cudaError_t err, const char* expr, int line) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error at ensemble_agmg.cu:%d (%s): %s", line, expr,
                  cudaGetErrorString(err));
    ens_set_error(slot, buf);
    return FU_GPU_AGMG_ERR_CUDA;
}

// Propagate a checked nested launch without discarding the original diagnostic.
#define GPU_RETURN_IF_ERROR(call)                  \
    do {                                           \
        const int32_t rc__ = (call);               \
        if (rc__ != FU_GPU_AGMG_OK) return rc__;   \
    } while (0)

#define ENS_TRY(slot_ptr, call)                                       \
    do {                                                              \
        cudaError_t err__ = (call);                                   \
        if (err__ != cudaSuccess) {                                   \
            return ens_cuda_fail((slot_ptr), err__, #call, __LINE__); \
        }                                                             \
    } while (0)

// ============================================================================
// Host CSR, envelope aggregation and boolean Galerkin patterns
// ============================================================================

struct EnsCsr {
    int32_t n = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> diag;
    std::vector<int32_t> diag_pos;
    int32_t nnz() const { return static_cast<int32_t>(col_idx.size()); }
};

static void ens_fill_diag(EnsCsr& m) {
    m.diag.assign(m.n, 1.0);
    m.diag_pos.assign(m.n, -1);
    for (int32_t i = 0; i < m.n; ++i) {
        for (int32_t k = m.row_ptr[i]; k < m.row_ptr[i + 1]; ++k) {
            if (m.col_idx[k] == i) {
                m.diag[i] = m.val[k];
                m.diag_pos[i] = k;
            }
        }
    }
}

struct EnsHostLevel {
    EnsCsr A;                           // shared pattern + envelope values (aggregation only)
    std::vector<int32_t> agg;           // row -> next-level aggregate, or -1 (isolated row)
    std::vector<int32_t> agg_ptr;       // next-level row -> members
    std::vector<int32_t> agg_members;
    std::vector<int32_t> src_ptr;       // this level's entry -> previous-level entries summed
    std::vector<int32_t> src_idx;
    int32_t n_coarse = 0;
};

// Boolean Galerkin P^T A P on full CSR: every coarse entry (I, J) is the sum of the fine
// entries (i, j) with agg[i] = I, agg[j] = J. Keeps every entry of the pattern (also zero
// envelope values) and records the gather list of each coarse entry.
static EnsCsr ens_galerkin(const EnsCsr& A, const std::vector<int32_t>& agg, int32_t n_c,
                           std::vector<int32_t>& agg_ptr, std::vector<int32_t>& agg_members,
                           std::vector<int32_t>* src_ptr, std::vector<int32_t>* src_idx) {
    agg_ptr.assign(static_cast<size_t>(n_c) + 1, 0);
    for (int32_t i = 0; i < A.n; ++i) {
        if (agg[i] >= 0) agg_ptr[agg[i] + 1]++;
    }
    for (int32_t I = 0; I < n_c; ++I) agg_ptr[I + 1] += agg_ptr[I];
    agg_members.assign(static_cast<size_t>(agg_ptr[n_c]), 0);
    std::vector<int32_t> wpos(agg_ptr.begin(), agg_ptr.end() - 1);
    for (int32_t i = 0; i < A.n; ++i) {
        if (agg[i] >= 0) agg_members[wpos[agg[i]]++] = i;
    }

    EnsCsr Ac;
    Ac.n = n_c;
    Ac.row_ptr.assign(static_cast<size_t>(n_c) + 1, 0);
    const bool map = src_ptr && src_idx;
    if (map) {
        src_ptr->assign(1, 0);
        src_idx->clear();
    }
    std::vector<int32_t> marker(n_c, -1);
    std::vector<double> acc(n_c, 0.0);
    std::vector<int32_t> cnt(n_c, 0);
    std::vector<int32_t> cursor(n_c, 0);
    std::vector<int32_t> cols;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int32_t I = 0; I < n_c; ++I) {
        cols.clear();
        pairs.clear();
        for (int32_t p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
            const int32_t i = agg_members[p];
            for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                const int32_t J = agg[A.col_idx[k]];
                if (J < 0) continue;
                if (marker[J] != I) {
                    marker[J] = I;
                    acc[J] = A.val[k];
                    cnt[J] = 1;
                    cols.push_back(J);
                } else {
                    acc[J] += A.val[k];
                    cnt[J]++;
                }
                pairs.push_back({J, k});
            }
        }
        std::sort(cols.begin(), cols.end());
        int32_t total = map ? src_ptr->back() : 0;
        for (int32_t J : cols) {
            Ac.col_idx.push_back(J);
            Ac.val.push_back(acc[J]);
            if (map) {
                cursor[J] = total;
                total += cnt[J];
                src_ptr->push_back(total);
            }
        }
        if (map) {
            src_idx->resize(static_cast<size_t>(total));
            for (const auto& pr : pairs) (*src_idx)[static_cast<size_t>(cursor[pr.first]++)] = pr.second;
        }
        Ac.row_ptr[I + 1] = static_cast<int32_t>(Ac.col_idx.size());
    }
    ens_fill_diag(Ac);
    return Ac;
}

// One Notay pairwise matching pass (minimum-degree order, strong negative couplings, pair
// quality bound) on the envelope values. Rows without off-diagonal coupling get -1.
static int32_t ens_pairwise(const EnsCsr& A, double beta, double mu_max, std::vector<int32_t>& agg) {
    const int32_t n = A.n;
    agg.assign(n, -2);
    std::vector<double> max_off(n, 0.0), row_sum(n, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        double mo = 0.0, rs = 0.0;
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const double v = A.val[k];
            rs += v;
            if (A.col_idx[k] != i && -v > mo) mo = -v;
        }
        max_off[i] = mo;
        row_sum[i] = rs > 0.0 ? rs : 0.0;
        if (mo <= 0.0) agg[i] = -1;
    }
    auto quality = [&](int32_t i, int32_t j, double w) {
        const double ai = A.diag[i], aj = A.diag[j], si = row_sum[i], sj = row_sum[j];
        const double s_h = (si + sj > 0.0) ? si * sj / (si + sj) : 0.0;
        const double a_h = (ai + aj > 0.0) ? ai * aj / (ai + aj) : 0.0;
        const double den = w + s_h;
        return den > 1e-300 ? a_h / den : 1e30;
    };
    std::vector<int32_t> deg(n, 0);
    int32_t max_d = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (agg[i] == -1) continue;
        const double th = beta * max_off[i];
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const int32_t j = A.col_idx[k];
            if (j == i || agg[j] == -1) continue;
            if (-A.val[k] >= th) max_d = std::max(max_d, ++deg[j]);
        }
    }
    std::vector<int32_t> head(static_cast<size_t>(max_d) + 1, -1), prv(n, -1), nxt(n, -1);
    auto ins = [&](int32_t u, int32_t d) {
        prv[u] = -1;
        nxt[u] = head[d];
        if (head[d] >= 0) prv[head[d]] = u;
        head[d] = u;
    };
    auto rem = [&](int32_t u, int32_t d) {
        if (prv[u] >= 0) nxt[prv[u]] = nxt[u];
        else head[d] = nxt[u];
        if (nxt[u] >= 0) prv[nxt[u]] = prv[u];
        prv[u] = nxt[u] = -1;
    };
    for (int32_t i = n - 1; i >= 0; --i) {
        if (agg[i] == -2) ins(i, deg[i]);
    }
    int32_t n_agg = 0, cur = 0;
    auto dec = [&](int32_t u) {
        const double th = beta * max_off[u];
        for (int32_t k = A.row_ptr[u]; k < A.row_ptr[u + 1]; ++k) {
            const int32_t v = A.col_idx[k];
            if (v == u || agg[v] != -2) continue;
            if (-A.val[k] >= th && deg[v] > 0) {
                rem(v, deg[v]);
                deg[v]--;
                ins(v, deg[v]);
                cur = std::min(cur, deg[v]);
            }
        }
    };
    while (cur <= max_d) {
        while (cur <= max_d && head[cur] < 0) cur++;
        if (cur > max_d) break;
        const int32_t i = head[cur];
        rem(i, cur);
        int32_t best = -1, best_prio = 0;
        double best_mu = 1e30, best_w = -1.0;
        const double th = beta * max_off[i];
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            const int32_t j = A.col_idx[k];
            if (j == i || agg[j] != -2) continue;
            const double w = -A.val[k];
            if (w < th) continue;
            const double mu = quality(i, j, w);
            if (mu > mu_max) continue;
            const int32_t prio = (w >= beta * max_off[j]) ? 2 : 1;
            if (prio > best_prio ||
                (prio == best_prio &&
                 (mu < best_mu - 1e-12 || (std::fabs(mu - best_mu) <= 1e-12 && w > best_w)))) {
                best_prio = prio;
                best_mu = mu;
                best_w = w;
                best = j;
            }
        }
        if (best >= 0) {
            rem(best, deg[best]);
            agg[i] = agg[best] = n_agg++;
            dec(i);
            dec(best);
        } else {
            agg[i] = n_agg++;
            dec(i);
        }
    }
    return n_agg;
}

// Double-pairwise hierarchy on the envelope (aggregates of at most four rows per level).
static std::vector<EnsHostLevel> ens_build_hierarchy(EnsCsr&& fine, double beta, double mu_max,
                                                     int32_t coarsest_max) {
    std::vector<EnsHostLevel> levels(1);
    levels[0].A = std::move(fine);
    for (int32_t l = 0; l < kMaxLevels - 1; ++l) {
        const EnsCsr& Af = levels[l].A;
        if (Af.n <= coarsest_max) break;
        std::vector<int32_t> agg1;
        int32_t n1 = ens_pairwise(Af, beta, mu_max, agg1);
        if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) {
            n1 = ens_pairwise(Af, 0.10, 10.0, agg1);
            if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) break;
        }
        std::vector<int32_t> agg_final = agg1;
        int32_t n_c = n1;
        if (n1 > coarsest_max) {
            std::vector<int32_t> p_ptr, p_mem;
            EnsCsr half = ens_galerkin(Af, agg1, n1, p_ptr, p_mem, nullptr, nullptr);
            std::vector<int32_t> agg2;
            int32_t n2 = ens_pairwise(half, beta, mu_max, agg2);
            // An aggregate without neighbours keeps its coarse row, as in `agmg_plugin.cu`.
            for (int32_t& id : agg2) {
                if (id < 0) id = n2++;
            }
            if (n2 > 0 && n2 < static_cast<int32_t>(0.85 * n1)) {
                for (int32_t i = 0; i < Af.n; ++i) agg_final[i] = agg1[i] >= 0 ? agg2[agg1[i]] : -1;
                n_c = n2;
            }
        }
        EnsHostLevel next;
        next.A = ens_galerkin(Af, agg_final, n_c, levels[l].agg_ptr, levels[l].agg_members,
                              &next.src_ptr, &next.src_idx);
        levels[l].agg = std::move(agg_final);
        levels[l].n_coarse = n_c;
        levels.push_back(std::move(next));
    }
    return levels;
}

// SPD inverse by Cholesky (row-major n x n, in place into `inv`). Returns false on a pivot <= 0.
static bool ens_spd_inverse(int32_t n, const double* a, double* inv, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n) * n, 0.0);
    for (int32_t j = 0; j < n; ++j) {
        double d = a[static_cast<size_t>(j) * n + j];
        for (int32_t k = 0; k < j; ++k) d -= L[static_cast<size_t>(j) * n + k] * L[static_cast<size_t>(j) * n + k];
        if (!(d > 0.0) || !std::isfinite(d)) return false;
        const double ljj = std::sqrt(d);
        L[static_cast<size_t>(j) * n + j] = ljj;
        for (int32_t i = j + 1; i < n; ++i) {
            double s = a[static_cast<size_t>(i) * n + j];
            for (int32_t k = 0; k < j; ++k) s -= L[static_cast<size_t>(i) * n + k] * L[static_cast<size_t>(j) * n + k];
            L[static_cast<size_t>(i) * n + j] = s / ljj;
        }
    }
    // W = L^-1 (lower), overwrite L's upper part unused.
    std::vector<double> W(static_cast<size_t>(n) * n, 0.0);
    for (int32_t j = 0; j < n; ++j) {
        W[static_cast<size_t>(j) * n + j] = 1.0 / L[static_cast<size_t>(j) * n + j];
        for (int32_t i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (int32_t k = j; k < i; ++k) s += L[static_cast<size_t>(i) * n + k] * W[static_cast<size_t>(k) * n + j];
            W[static_cast<size_t>(i) * n + j] = -s / L[static_cast<size_t>(i) * n + i];
        }
    }
    // inv = W^T W (symmetric).
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int32_t k = i; k < n; ++k) s += W[static_cast<size_t>(k) * n + i] * W[static_cast<size_t>(k) * n + j];
            inv[static_cast<size_t>(i) * n + j] = s;
            inv[static_cast<size_t>(j) * n + i] = s;
        }
    }
    return true;
}

// ============================================================================
// Device kernels (L = layout: 0 interleaved, 1 blocked)
// ============================================================================

__device__ __forceinline__ double dmul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double dadd(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double dsub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ double dfma(double a, double b, double c) { return dadd(dmul(a, b), c); }

template <int L>
__device__ __forceinline__ size_t vi(int i, int b, int len, int B) {
    return L == 0 ? static_cast<size_t>(i) * B + b : static_cast<size_t>(b) * len + i;
}

// Block of kTile * B threads: kTile rows x B storms. Interleaved: storm fastest within a warp
// (coalesced [n][B]); blocked: rows fastest (coalesced [B][n]).
template <int L>
__device__ __forceinline__ void map_thread(int B, int& r, int& b) {
    if (L == 0) {
        r = threadIdx.x / B;
        b = threadIdx.x - r * B;
    } else {
        b = threadIdx.x / kTile;
        r = threadIdx.x - b * kTile;
    }
}

template <int L>
__device__ __forceinline__ void flat_map(long long t, int len, int B, int& k, int& b) {
    if (L == 0) {
        k = static_cast<int>(t / B);
        b = static_cast<int>(t - static_cast<long long>(k) * B);
    } else {
        b = static_cast<int>(t / len);
        k = static_cast<int>(t - static_cast<long long>(b) * len);
    }
}

// Fixed-order tile reduction: each storm sums its kTile row values by a fixed binary tree and
// block x writes the storm's partial; independent of B and layout.
__device__ __forceinline__ void tile_reduce(double* sm, int r, int b, double v, double* partial,
                                            int ntiles) {
    sm[b * kTile + r] = v;
    __syncthreads();
    for (int s = kTile / 2; s > 0; s >>= 1) {
        if (r < s) sm[b * kTile + r] = dadd(sm[b * kTile + r], sm[b * kTile + r + s]);
        __syncthreads();
    }
    if (r == 0) partial[static_cast<size_t>(b) * ntiles + blockIdx.x] = sm[b * kTile];
}

template <int L>
__global__ void k_gather_level0(int nnz, int B, int unnz, const int* __restrict__ ffu,
                                const double* __restrict__ stage, double* __restrict__ val) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(nnz) * B) return;
    int k, b;
    flat_map<L>(t, nnz, B, k, b);
    val[vi<L>(k, b, nnz, B)] = stage[static_cast<size_t>(b) * unnz + ffu[k]];
}

template <int L>
__global__ void k_galerkin(int nnz_c, int B, int nnz_f, const int* __restrict__ src_ptr,
                           const int* __restrict__ src_idx, const double* __restrict__ fval,
                           double* __restrict__ cval) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(nnz_c) * B) return;
    int k, b;
    flat_map<L>(t, nnz_c, B, k, b);
    double s = 0.0;
    for (int q = src_ptr[k]; q < src_ptr[k + 1]; ++q) s = dadd(s, fval[vi<L>(src_idx[q], b, nnz_f, B)]);
    cval[vi<L>(k, b, nnz_c, B)] = s;
}

template <int L>
__global__ void k_inv_diag(int n, int B, int nnz, const int* __restrict__ diag_pos,
                           const double* __restrict__ val, double* __restrict__ inv) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(n) * B) return;
    int i, b;
    flat_map<L>(t, n, B, i, b);
    inv[vi<L>(i, b, n, B)] = 1.0 / val[vi<L>(diag_pos[i], b, nnz, B)];
}

template <int L>
__global__ void k_to_layout(int n, int B, const double* __restrict__ stage, double* __restrict__ out) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(n) * B) return;
    int i, b;
    flat_map<L>(t, n, B, i, b);
    out[vi<L>(i, b, n, B)] = stage[static_cast<size_t>(b) * n + i];
}

template <int L>
__global__ void k_from_layout(int n, int B, const double* __restrict__ in, double* __restrict__ stage) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(n) * B) return;
    int i, b;
    flat_map<L>(t, n, B, i, b);
    stage[static_cast<size_t>(b) * n + i] = in[vi<L>(i, b, n, B)];
}

template <int L>
__global__ void k_dense_extract(int nc, int B, int nnz, const int* __restrict__ row_ptr,
                                const int* __restrict__ col_idx, const double* __restrict__ val,
                                double* __restrict__ dense) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(nc) * B) return;
    int i, b;
    flat_map<L>(t, nc, B, i, b);
    double* row = dense + static_cast<size_t>(b) * nc * nc + static_cast<size_t>(i) * nc;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) row[col_idx[k]] = val[vi<L>(k, b, nnz, B)];
}

// Pre-smoothing from a zero start: x1 = w1 D^-1 b, x = x1 + w2 D^-1 (b - A x1) in one pass.
template <int L>
__global__ void k_presmooth(int n, int B, int nnz, const int* __restrict__ row_ptr,
                            const int* __restrict__ col_idx, const double* __restrict__ val,
                            const double* __restrict__ inv, const double* __restrict__ bv,
                            double* __restrict__ xo, double w1, double w2,
                            const int* __restrict__ active) {
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    if (i >= n || !active[b]) return;
    double acc = 0.0;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        const int j = col_idx[k];
        const size_t jv = vi<L>(j, b, n, B);
        const double xj = dmul(dmul(w1, inv[jv]), bv[jv]);
        acc = dfma(val[vi<L>(k, b, nnz, B)], xj, acc);
    }
    const size_t iv = vi<L>(i, b, n, B);
    const double bi = bv[iv], di = inv[iv];
    const double x1 = dmul(dmul(w1, di), bi);
    xo[iv] = dfma(dmul(w2, di), dsub(bi, acc), x1);
}

// Restriction of the fine residual: bc[I] = sum over members i of (b_i - (A x)_i).
template <int L>
__global__ void k_restrict(int nc, int n, int B, int nnz, const int* __restrict__ row_ptr,
                           const int* __restrict__ col_idx, const double* __restrict__ val,
                           const double* __restrict__ x, const double* __restrict__ bv,
                           const int* __restrict__ agg_ptr, const int* __restrict__ agg_members,
                           double* __restrict__ bc, const int* __restrict__ active) {
    int r, b;
    map_thread<L>(B, r, b);
    const int I = blockIdx.x * kTile + r;
    if (I >= nc || !active[b]) return;
    double s = 0.0;
    for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
        const int i = agg_members[p];
        double acc = 0.0;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            acc = dfma(val[vi<L>(k, b, nnz, B)], x[vi<L>(col_idx[k], b, n, B)], acc);
        }
        s = dadd(s, dsub(bv[vi<L>(i, b, n, B)], acc));
    }
    bc[vi<L>(I, b, nc, B)] = s;
}

// Coarsest level: x = C^-1 b with the explicit symmetric inverse (one block per storm).
template <int L>
__global__ void k_coarsest(int nc, int B, const double* __restrict__ cinv, const double* __restrict__ bv,
                           double* __restrict__ xo, const int* __restrict__ active) {
    extern __shared__ double sv[];
    const int b = blockIdx.x;
    if (!active[b]) return;
    for (int i = threadIdx.x; i < nc; i += blockDim.x) sv[i] = bv[vi<L>(i, b, nc, B)];
    __syncthreads();
    const double* m = cinv + static_cast<size_t>(b) * nc * nc;
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        double acc = 0.0;
        for (int j = 0; j < nc; ++j) acc = dfma(m[static_cast<size_t>(j) * nc + i], sv[j], acc);
        xo[vi<L>(i, b, nc, B)] = acc;
    }
}

// First post sweep with the prolongation fused: x' = x + omega_c P e, y = x' + w D^-1 (b - A x').
template <int L>
__global__ void k_post1(int n, int B, int nnz, const int* __restrict__ row_ptr,
                        const int* __restrict__ col_idx, const double* __restrict__ val,
                        const double* __restrict__ inv, const double* __restrict__ bv,
                        const double* __restrict__ x, const int* __restrict__ agg,
                        const double* __restrict__ e, int nc, double omega_c, double w,
                        double* __restrict__ yo, const int* __restrict__ active) {
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    if (i >= n || !active[b]) return;
    double acc = 0.0;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        const int j = col_idx[k];
        const int J = agg[j];
        const double xj0 = x[vi<L>(j, b, n, B)];
        const double xj = J >= 0 ? dfma(omega_c, e[vi<L>(J, b, nc, B)], xj0) : xj0;
        acc = dfma(val[vi<L>(k, b, nnz, B)], xj, acc);
    }
    const size_t iv = vi<L>(i, b, n, B);
    const int I = agg[i];
    const double xi = I >= 0 ? dfma(omega_c, e[vi<L>(I, b, nc, B)], x[iv]) : x[iv];
    yo[iv] = dfma(dmul(w, inv[iv]), dsub(bv[iv], acc), xi);
}

// Second post sweep; on the finest level it also reduces dot_with . x_out (r . z for PCG).
template <int L>
__global__ void k_post2(int n, int B, int nnz, const int* __restrict__ row_ptr,
                        const int* __restrict__ col_idx, const double* __restrict__ val,
                        const double* __restrict__ inv, const double* __restrict__ bv,
                        const double* __restrict__ x, double w, double* __restrict__ xo,
                        const int* __restrict__ active, const double* __restrict__ dot_with,
                        double* __restrict__ partial, int ntiles) {
    extern __shared__ double sm[];
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    double prod = 0.0;
    if (i < n && active[b]) {
        double acc = 0.0;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            acc = dfma(val[vi<L>(k, b, nnz, B)], x[vi<L>(col_idx[k], b, n, B)], acc);
        }
        const size_t iv = vi<L>(i, b, n, B);
        const double v = dfma(dmul(w, inv[iv]), dsub(bv[iv], acc), x[iv]);
        xo[iv] = v;
        if (dot_with) prod = dmul(dot_with[iv], v);
    }
    if (partial) tile_reduce(sm, r, b, prod, partial, ntiles);
}

template <int L>
__global__ void k_spmv_dot(int n, int B, int nnz, const int* __restrict__ row_ptr,
                           const int* __restrict__ col_idx, const double* __restrict__ val,
                           const double* __restrict__ p, double* __restrict__ q,
                           const int* __restrict__ active, double* __restrict__ partial, int ntiles) {
    extern __shared__ double sm[];
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    double prod = 0.0;
    if (i < n && active[b]) {
        double acc = 0.0;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            acc = dfma(val[vi<L>(k, b, nnz, B)], p[vi<L>(col_idx[k], b, n, B)], acc);
        }
        const size_t iv = vi<L>(i, b, n, B);
        q[iv] = acc;
        prod = dmul(p[iv], acc);
    }
    tile_reduce(sm, r, b, prod, partial, ntiles);
}

template <int L>
__global__ void k_axpy_dot(int n, int B, double* __restrict__ x, double* __restrict__ rv,
                           const double* __restrict__ p, const double* __restrict__ q,
                           const double* __restrict__ alpha, const int* __restrict__ active,
                           double* __restrict__ partial, int ntiles) {
    extern __shared__ double sm[];
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    double prod = 0.0;
    if (i < n && active[b]) {
        const size_t iv = vi<L>(i, b, n, B);
        const double a = alpha[b];
        x[iv] = dfma(a, p[iv], x[iv]);
        const double rn = dfma(-a, q[iv], rv[iv]);
        rv[iv] = rn;
        prod = dmul(rn, rn);
    }
    tile_reduce(sm, r, b, prod, partial, ntiles);
}

template <int L>
__global__ void k_dot(int n, int B, const double* __restrict__ u, const double* __restrict__ v,
                      const int* __restrict__ active, double* __restrict__ partial, int ntiles) {
    extern __shared__ double sm[];
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    double prod = 0.0;
    if (i < n && active[b]) {
        const size_t iv = vi<L>(i, b, n, B);
        prod = dmul(u[iv], v[iv]);
    }
    tile_reduce(sm, r, b, prod, partial, ntiles);
}

// True residual r = rhs - A x and its squared norm (every storm).
template <int L>
__global__ void k_residual(int n, int B, int nnz, const int* __restrict__ row_ptr,
                           const int* __restrict__ col_idx, const double* __restrict__ val,
                           const double* __restrict__ x, const double* __restrict__ rhs,
                           double* __restrict__ rv, double* __restrict__ partial, int ntiles) {
    extern __shared__ double sm[];
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    double prod = 0.0;
    if (i < n) {
        double acc = 0.0;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            acc = dfma(val[vi<L>(k, b, nnz, B)], x[vi<L>(col_idx[k], b, n, B)], acc);
        }
        const size_t iv = vi<L>(i, b, n, B);
        const double rr = dsub(rhs[iv], acc);
        rv[iv] = rr;
        prod = dmul(rr, rr);
    }
    tile_reduce(sm, r, b, prod, partial, ntiles);
}

template <int L>
__global__ void k_update_p(int n, int B, const double* __restrict__ z, double* __restrict__ p,
                           const double* __restrict__ beta, const int* __restrict__ active) {
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    if (i >= n || !active[b]) return;
    const size_t iv = vi<L>(i, b, n, B);
    p[iv] = dfma(beta[b], p[iv], z[iv]);
}

template <int L>
__global__ void k_copy_active(int n, int B, const double* __restrict__ src, double* __restrict__ dst,
                              const int* __restrict__ active) {
    int r, b;
    map_thread<L>(B, r, b);
    const int i = blockIdx.x * kTile + r;
    if (i >= n || !active[b]) return;
    const size_t iv = vi<L>(i, b, n, B);
    dst[iv] = src[iv];
}

// Second pass: one block per storm sums its tile partials in a fixed order, then applies `mode`.
__global__ void k_finalize(int ntiles, const double* __restrict__ partial, int mode, double tol,
                           int* __restrict__ active, int* __restrict__ iters,
                           double* __restrict__ alpha, double* __restrict__ beta,
                           double* __restrict__ rz, double* __restrict__ bnorm,
                           double* __restrict__ rr, int* __restrict__ breakdown) {
    __shared__ double sm[kFinThreads];
    const int b = blockIdx.x;
    double s = 0.0;
    for (int t = threadIdx.x; t < ntiles; t += kFinThreads) {
        s = dadd(s, partial[static_cast<size_t>(b) * ntiles + t]);
    }
    sm[threadIdx.x] = s;
    __syncthreads();
    for (int st = kFinThreads / 2; st > 0; st >>= 1) {
        if (static_cast<int>(threadIdx.x) < st) sm[threadIdx.x] = dadd(sm[threadIdx.x], sm[threadIdx.x + st]);
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    const double v = sm[0];
    switch (mode) {
        case FIN_NORM:
            bnorm[b] = sqrt(v);
            if (!(v > 0.0)) active[b] = 0;
            break;
        case FIN_RZ0:
            if (active[b]) rz[b] = v;
            break;
        case FIN_ALPHA:
            if (active[b]) {
                if (!(v > 0.0) || !isfinite(v) || !isfinite(rz[b])) {
                    active[b] = 0;
                    breakdown[b] = 1;
                } else {
                    alpha[b] = rz[b] / v;
                    iters[b] += 1;
                }
            }
            break;
        case FIN_CONV:
            if (active[b]) {
                rr[b] = v;
                if (sqrt(v) <= tol * bnorm[b]) active[b] = 0;
            }
            break;
        case FIN_BETA:
            if (active[b]) {
                beta[b] = v / rz[b];
                rz[b] = v;
            }
            break;
        case FIN_TRUE:
            rr[b] = v;
            break;
        default:
            break;
    }
}

struct EnsDevLevel {
    int32_t n = 0, nnz = 0, n_coarse = 0;
    int32_t* row_ptr = nullptr;
    int32_t* col_idx = nullptr;
    int32_t* diag_pos = nullptr;
    int32_t* agg = nullptr;
    int32_t* agg_ptr = nullptr;
    int32_t* agg_members = nullptr;
    int32_t* src_ptr = nullptr;
    int32_t* src_idx = nullptr;
    double* val = nullptr;
    double* inv = nullptr;
    double* x = nullptr;
    double* b = nullptr;
    double* y = nullptr;
};

}  // namespace

struct FuGpuEnsHandle {
    FuGpuEnsConfig cfg{};
    std::string last_error;
    int32_t B = 1;
    int32_t layout = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    bool ready = false;
    bool have_values = false;
    int32_t n = 0, unnz = 0, full_nnz = 0;
    std::vector<EnsDevLevel> lv;
    int32_t nc = 0;
    double operator_complexity = 0.0;

    int32_t* ffu = nullptr;
    double* upper_stage = nullptr;
    double* cinv = nullptr;
    double* cdense = nullptr;
    double *xs = nullptr, *r = nullptr, *z = nullptr, *p = nullptr, *q = nullptr, *rhs = nullptr,
           *stage = nullptr;
    double* partial = nullptr;
    int32_t ntiles = 0;
    double *alpha = nullptr, *beta = nullptr, *rz = nullptr, *bnorm = nullptr, *rr = nullptr;
    int32_t *active = nullptr, *ones = nullptr, *iters = nullptr, *breakdown = nullptr;
    int32_t* h_active = nullptr;  // pinned

    std::vector<void*> allocs;
    uint64_t bytes = 0;

    cudaGraphExec_t g1 = nullptr, g2 = nullptr;
    int64_t g1_nodes = 0, g2_nodes = 0;
    int64_t kernels = 0, launches = 0;
    double w1 = 0.0, w2 = 0.0;

    std::vector<double> h_dense, h_inv, h_chol;
    std::vector<int32_t> udiag;  // upper-CSR slot of each row's diagonal
};

namespace {

template <class T>
static int32_t ens_alloc(FuGpuEnsHandle* h, T** ptr, size_t count) {
    *ptr = nullptr;
    if (count == 0) count = 1;
    void* raw = nullptr;
    const size_t sz = count * sizeof(T);
    cudaError_t err = cudaMalloc(&raw, sz);
    if (err != cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cudaMalloc of %zu bytes failed (%s); handle holds %llu bytes", sz,
                      cudaGetErrorString(err), static_cast<unsigned long long>(h->bytes));
        ens_set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }
    h->allocs.push_back(raw);
    h->bytes += sz;
    *ptr = static_cast<T*>(raw);
    return FU_GPU_AGMG_OK;
}

template <class T>
static int32_t ens_upload(FuGpuEnsHandle* h, T** ptr, const std::vector<T>& v) {
    int32_t rc = ens_alloc(h, ptr, v.size());
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (!v.empty()) ENS_TRY(&h->last_error, cudaMemcpy(*ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return FU_GPU_AGMG_OK;
}

static void ens_drop_graphs(FuGpuEnsHandle* h) {
    if (h->g1) cudaGraphExecDestroy(h->g1);
    if (h->g2) cudaGraphExecDestroy(h->g2);
    h->g1 = h->g2 = nullptr;
}

static void ens_free_device(FuGpuEnsHandle* h) {
    if (h->stream) cudaStreamSynchronize(h->stream);
    ens_drop_graphs(h);
    for (void* p : h->allocs) cudaFree(p);
    h->allocs.clear();
    h->bytes = 0;
    if (h->h_active) cudaFreeHost(h->h_active);
    h->h_active = nullptr;
    h->lv.clear();
    h->ready = false;
    h->have_values = false;
}

static inline unsigned grid_for(long long count, int block) {
    return static_cast<unsigned>((count + block - 1) / block);
}

#define ENS_LAUNCH(h, kern, grid, block, smem, ...)                                       \
    do {                                                                                  \
        if ((h)->layout == 0) kern<0><<<(grid), (block), (smem), (h)->stream>>>(__VA_ARGS__); \
        else kern<1><<<(grid), (block), (smem), (h)->stream>>>(__VA_ARGS__);                  \
        ENS_TRY(&(h)->last_error, cudaPeekAtLastError());                                  \
        (h)->kernels++;                                                                   \
        (h)->launches++;                                                                  \
    } while (0)

static int32_t ens_finalize(FuGpuEnsHandle* h, int mode) {
    k_finalize<<<h->B, kFinThreads, 0, h->stream>>>(h->ntiles, h->partial, mode, h->cfg.tol, h->active,
                                                     h->iters, h->alpha, h->beta, h->rz, h->bnorm,
                                                     h->rr, h->breakdown);
    ENS_TRY(&h->last_error, cudaPeekAtLastError());
    h->kernels++;
    h->launches++;
    return FU_GPU_AGMG_OK;
}

// z = M r (V-cycle on the active storms); on exit h->partial holds the r . z tile partials.
static int32_t ens_vcycle(FuGpuEnsHandle* h) {
    const int B = h->B;
    const int blk = kTile * B;
    const size_t red = static_cast<size_t>(kTile) * B * sizeof(double);
    const int nl = static_cast<int>(h->lv.size());
    if (nl == 1) {
        const int cb = std::min(kMaxCoarsest, ((h->nc + 31) / 32) * 32);
        ENS_LAUNCH(h, k_coarsest, B, cb, static_cast<size_t>(h->nc) * sizeof(double), h->nc, B, h->cinv,
                   h->r, h->z, h->active);
        ENS_LAUNCH(h, k_dot, grid_for(h->n, kTile), blk, red, h->n, B, h->r, h->z, h->active, h->partial,
                   h->ntiles);
        return FU_GPU_AGMG_OK;
    }
    for (int l = 0; l + 1 < nl; ++l) {
        EnsDevLevel& f = h->lv[l];
        EnsDevLevel& c = h->lv[l + 1];
        ENS_LAUNCH(h, k_presmooth, grid_for(f.n, kTile), blk, 0, f.n, B, f.nnz, f.row_ptr, f.col_idx, f.val,
                   f.inv, f.b, f.x, h->w1, h->w2, h->active);
        ENS_LAUNCH(h, k_restrict, grid_for(c.n, kTile), blk, 0, c.n, f.n, B, f.nnz, f.row_ptr, f.col_idx,
                   f.val, f.x, f.b, f.agg_ptr, f.agg_members, c.b, h->active);
    }
    {
        EnsDevLevel& c = h->lv[nl - 1];
        const int cb = std::min(kMaxCoarsest, ((c.n + 31) / 32) * 32);
        ENS_LAUNCH(h, k_coarsest, B, cb, static_cast<size_t>(c.n) * sizeof(double), c.n, B, h->cinv, c.b,
                   c.x, h->active);
    }
    const double omega_c = h->cfg.omega_c;
    for (int l = nl - 2; l >= 0; --l) {
        EnsDevLevel& f = h->lv[l];
        EnsDevLevel& c = h->lv[l + 1];
        ENS_LAUNCH(h, k_post1, grid_for(f.n, kTile), blk, 0, f.n, B, f.nnz, f.row_ptr, f.col_idx, f.val,
                   f.inv, f.b, f.x, f.agg, c.x, c.n, omega_c, h->w2, f.y, h->active);
        const bool fine = (l == 0);
        ENS_LAUNCH(h, k_post2, grid_for(f.n, kTile), blk, fine ? red : 0, f.n, B, f.nnz, f.row_ptr,
                   f.col_idx, f.val, f.inv, f.b, f.y, h->w1, f.x, h->active, fine ? h->r : nullptr,
                   fine ? h->partial : nullptr, h->ntiles);
    }
    return FU_GPU_AGMG_OK;
}

// Graph 1 body: q = A p, alpha, x/r update, convergence, active flags to the host.
static int32_t ens_body1(FuGpuEnsHandle* h) {
    const int B = h->B;
    const int blk = kTile * B;
    const size_t red = static_cast<size_t>(kTile) * B * sizeof(double);
    const EnsDevLevel& f = h->lv[0];
    ENS_LAUNCH(h, k_spmv_dot, grid_for(h->n, kTile), blk, red, h->n, B, f.nnz, f.row_ptr, f.col_idx, f.val,
               h->p, h->q, h->active, h->partial, h->ntiles);
    GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_ALPHA));
    ENS_LAUNCH(h, k_axpy_dot, grid_for(h->n, kTile), blk, red, h->n, B, h->xs, h->r, h->p, h->q, h->alpha,
               h->active, h->partial, h->ntiles);
    GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_CONV));
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->h_active, h->active, sizeof(int32_t) * B,
                                            cudaMemcpyDeviceToHost, h->stream));
    return FU_GPU_AGMG_OK;
}

// Graph 2 body: z = M r, beta, p = z + beta p.
static int32_t ens_body2(FuGpuEnsHandle* h) {
    GPU_RETURN_IF_ERROR(ens_vcycle(h));
    GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_BETA));
    ENS_LAUNCH(h, k_update_p, grid_for(h->n, kTile), kTile * h->B, 0, h->n, h->B, h->z, h->p, h->beta,
               h->active);
    return FU_GPU_AGMG_OK;
}

static int32_t ens_capture(FuGpuEnsHandle* h, int which, cudaGraphExec_t* out, int64_t* nodes) {
    const int64_t k0 = h->kernels;
    ENS_TRY(&h->last_error, cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeThreadLocal));
    int32_t rc = FU_GPU_AGMG_OK;
    if (which == 1) rc = ens_body1(h);
    else rc = ens_body2(h);
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(h->stream, &graph);
    if (rc != FU_GPU_AGMG_OK) {
        if (graph) cudaGraphDestroy(graph);
        return rc;
    }
    if (err != cudaSuccess) return ens_cuda_fail(&h->last_error, err, "cudaStreamEndCapture", __LINE__);
    err = cudaGraphInstantiate(out, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return ens_cuda_fail(&h->last_error, err, "cudaGraphInstantiate", __LINE__);
    *nodes = h->kernels - k0;
    h->kernels = k0;  // capture does not execute
    h->launches -= *nodes;
    return FU_GPU_AGMG_OK;
}

static int32_t ens_run_body1(FuGpuEnsHandle* h) {
    if (h->g1) {
        ENS_TRY(&h->last_error, cudaGraphLaunch(h->g1, h->stream));
        h->kernels += h->g1_nodes;
        h->launches++;
        return FU_GPU_AGMG_OK;
    }
    return ens_body1(h);
}

static int32_t ens_run_body2(FuGpuEnsHandle* h) {
    if (h->g2) {
        ENS_TRY(&h->last_error, cudaGraphLaunch(h->g2, h->stream));
        h->kernels += h->g2_nodes;
        h->launches++;
        return FU_GPU_AGMG_OK;
    }
    return ens_body2(h);
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

extern "C" {

FU_GPU_AGMG_API int32_t fu_gpu_ens_create(const FuGpuEnsConfig* cfg, FuGpuEnsHandle** out) {
    if (!cfg || !out) {
        ens_set_error(nullptr, "fu_gpu_ens_create: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (cfg->abi_version != FU_GPU_ENS_ABI_VERSION) {
        ens_set_error(nullptr, "fu_gpu_ens_create: ABI version mismatch");
        return FU_GPU_AGMG_ERR_ABI_MISMATCH;
    }
    if (cfg->batch < 1 || cfg->batch > FU_GPU_ENS_MAX_BATCH) {
        ens_set_error(nullptr, "fu_gpu_ens_create: batch must be in 1..16");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (cfg->layout != FU_GPU_ENS_LAYOUT_INTERLEAVED && cfg->layout != FU_GPU_ENS_LAYOUT_BLOCKED) {
        ens_set_error(nullptr, "fu_gpu_ens_create: unknown layout");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        ens_set_error(nullptr, std::string("no CUDA device: ") + cudaGetErrorString(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    const int dev = cfg->device_id >= 0 && cfg->device_id < count ? cfg->device_id : 0;
    const DeviceScope selected_device(dev);
    if (selected_device.status() != cudaSuccess) {
        ens_set_error(nullptr, "fu_gpu_ens_create: cudaSetDevice failed");
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    auto* h = new FuGpuEnsHandle();
    h->cfg = *cfg;
    h->cfg.device_id = dev;
    if (!(h->cfg.tol > 0.0)) h->cfg.tol = 1e-12;
    if (h->cfg.max_iters <= 0) h->cfg.max_iters = 500;
    if (h->cfg.coarsest_max <= 0) h->cfg.coarsest_max = 128;
    h->cfg.coarsest_max = std::min(h->cfg.coarsest_max, kMaxCoarsest);
    if (!(h->cfg.beta > 0.0)) h->cfg.beta = 0.25;
    if (!(h->cfg.mu_max > 1.0)) h->cfg.mu_max = 4.0;
    if (!(h->cfg.omega_c > 0.0)) h->cfg.omega_c = 1.0;
    if (h->cfg.polish_rounds < 0) h->cfg.polish_rounds = 3;
    h->B = cfg->batch;
    h->layout = cfg->layout;
    h->w1 = 1.0 / (kChebC + kChebD * 0.7071067811865475);
    h->w2 = 1.0 / (kChebC - kChebD * 0.7071067811865475);
    if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&h->ev0) != cudaSuccess || cudaEventCreate(&h->ev1) != cudaSuccess) {
        ens_set_error(nullptr, "fu_gpu_ens_create: stream/event creation failed");
        if (h->ev0) cudaEventDestroy(h->ev0);
        if (h->ev1) cudaEventDestroy(h->ev1);
        if (h->stream) cudaStreamDestroy(h->stream);
        delete h;
        return FU_GPU_AGMG_ERR_CUDA;
    }
    *out = h;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_ens_setup(FuGpuEnsHandle* h, int32_t n, const int32_t* row_ptr,
                                         const int32_t* col_idx, int32_t num_env, const double* env_values,
                                         FuGpuEnsHierarchyInfo* info) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (n <= 0 || !row_ptr || !col_idx || num_env <= 0 || !env_values) {
        ens_set_error(&h->last_error, "fu_gpu_ens_setup: invalid arguments");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const DeviceScope selected_device(h->cfg.device_id);
    ENS_TRY(&h->last_error, selected_device.status());
    ens_free_device(h);

    // Validate the upper pattern and locate each row's diagonal.
    if (row_ptr[0] != 0) {
        ens_set_error(&h->last_error, "row_ptr[0] must be 0");
        return FU_GPU_AGMG_ERR_PATTERN;
    }
    const int32_t unnz = row_ptr[n];
    // Validate every offset before using any of them to index the caller's column array.
    for (int32_t i = 0; i < n; ++i) {
        if (row_ptr[i + 1] <= row_ptr[i] || row_ptr[i + 1] > unnz) {
            ens_set_error(&h->last_error, "row_ptr must be strictly increasing within nnz");
            return FU_GPU_AGMG_ERR_PATTERN;
        }
    }
    std::vector<int32_t> udiag(n, -1);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            const int32_t j = col_idx[k];
            if (j < i || j >= n) {
                ens_set_error(&h->last_error, "column outside the upper triangle");
                return FU_GPU_AGMG_ERR_PATTERN;
            }
            if (j == i) {
                if (udiag[i] >= 0) {
                    ens_set_error(&h->last_error, "duplicate diagonal");
                    return FU_GPU_AGMG_ERR_PATTERN;
                }
                udiag[i] = k;
            }
        }
        if (udiag[i] < 0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "row %d has no diagonal entry", i);
            ens_set_error(&h->last_error, buf);
            return FU_GPU_AGMG_ERR_PATTERN;
        }
    }

    // Envelope of the storms: largest diagonal, most negative off-diagonal.
    std::vector<double> env(static_cast<size_t>(unnz), 0.0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            if (k == udiag[i]) {
                double m = env_values[k];
                for (int32_t s = 1; s < num_env; ++s) m = std::max(m, env_values[static_cast<size_t>(s) * unnz + k]);
                env[k] = m;
            } else {
                double m = env_values[k];
                for (int32_t s = 1; s < num_env; ++s) m = std::min(m, env_values[static_cast<size_t>(s) * unnz + k]);
                env[k] = m;
            }
        }
        if (!(env[udiag[i]] > 0.0) || !std::isfinite(env[udiag[i]])) {
            ens_set_error(&h->last_error, "non-positive or non-finite envelope diagonal");
            return FU_GPU_AGMG_ERR_ZERO_PIVOT;
        }
    }

    // Expand to full symmetric CSR (sorted columns) with the full -> upper map.
    std::vector<int32_t> deg(n, 0);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            deg[i]++;
            if (col_idx[k] != i) deg[col_idx[k]]++;
        }
    }
    EnsCsr A0;
    A0.n = n;
    A0.row_ptr.assign(static_cast<size_t>(n) + 1, 0);
    int64_t acc = 0;
    for (int32_t i = 0; i < n; ++i) {
        acc += deg[i];
        if (acc > INT32_MAX) {
            ens_set_error(&h->last_error, "symmetric nnz exceeds INT32_MAX");
            return FU_GPU_AGMG_ERR_PATTERN;
        }
        A0.row_ptr[i + 1] = static_cast<int32_t>(acc);
    }
    const int32_t fnnz = static_cast<int32_t>(acc);
    A0.col_idx.assign(fnnz, 0);
    A0.val.assign(fnnz, 0.0);
    std::vector<int32_t> ffu(fnnz, 0);
    std::vector<int32_t> cur(A0.row_ptr.begin(), A0.row_ptr.end() - 1);
    std::vector<std::pair<int32_t, int32_t>> upper;
    for (int32_t i = 0; i < n; ++i) {
        // Lower entries of row i were appended by earlier rows in ascending column order.
        upper.clear();
        for (int32_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) upper.push_back({col_idx[k], k});
        std::sort(upper.begin(), upper.end());
        for (const auto& pr : upper) {
            const int32_t j = pr.first, k = pr.second;
            const int32_t pi = cur[i]++;
            A0.col_idx[pi] = j;
            A0.val[pi] = env[k];
            ffu[pi] = k;
            if (j != i) {
                const int32_t pj = cur[j]++;
                A0.col_idx[pj] = i;
                A0.val[pj] = env[k];
                ffu[pj] = k;
            }
        }
    }
    ens_fill_diag(A0);

    std::vector<EnsHostLevel> host = ens_build_hierarchy(std::move(A0), h->cfg.beta, h->cfg.mu_max,
                                                         h->cfg.coarsest_max);
    const int32_t coarsest = host.back().A.n;
    if (coarsest > kMaxCoarsest) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "coarsening stalled at %d rows (dense coarsest limit %d)", coarsest,
                      kMaxCoarsest);
        ens_set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_PATTERN;
    }

    const int B = h->B;
    h->udiag = std::move(udiag);
    h->n = n;
    h->unnz = unnz;
    h->full_nnz = fnnz;
    h->nc = coarsest;
    h->ntiles = static_cast<int32_t>(grid_for(n, kTile));
    double nnz_sum = 0.0;
    int32_t rc = FU_GPU_AGMG_OK;
#define ENS_RC(expr)                       \
    do {                                   \
        rc = (expr);                       \
        if (rc != FU_GPU_AGMG_OK) {        \
            ens_free_device(h);            \
            return rc;                     \
        }                                  \
    } while (0)
    const size_t vn = static_cast<size_t>(n) * B;
    ENS_RC(ens_upload(h, &h->ffu, ffu));
    ENS_RC(ens_alloc(h, &h->upper_stage, static_cast<size_t>(unnz) * B));
    ENS_RC(ens_alloc(h, &h->xs, vn));
    ENS_RC(ens_alloc(h, &h->r, vn));
    ENS_RC(ens_alloc(h, &h->z, vn));
    ENS_RC(ens_alloc(h, &h->p, vn));
    ENS_RC(ens_alloc(h, &h->q, vn));
    ENS_RC(ens_alloc(h, &h->rhs, vn));
    ENS_RC(ens_alloc(h, &h->stage, vn));
    ENS_RC(ens_alloc(h, &h->partial, static_cast<size_t>(h->ntiles) * B));
    ENS_RC(ens_alloc(h, &h->alpha, B));
    ENS_RC(ens_alloc(h, &h->beta, B));
    ENS_RC(ens_alloc(h, &h->rz, B));
    ENS_RC(ens_alloc(h, &h->bnorm, B));
    ENS_RC(ens_alloc(h, &h->rr, B));
    ENS_RC(ens_alloc(h, &h->active, B));
    ENS_RC(ens_alloc(h, &h->ones, B));
    ENS_RC(ens_alloc(h, &h->iters, B));
    ENS_RC(ens_alloc(h, &h->breakdown, B));
    ENS_RC(ens_alloc(h, &h->cinv, static_cast<size_t>(coarsest) * coarsest * B));
    ENS_RC(ens_alloc(h, &h->cdense, static_cast<size_t>(coarsest) * coarsest * B));
    {
        std::vector<int32_t> ones(B, 1);
        ENS_TRY(&h->last_error, cudaMemcpy(h->ones, ones.data(), sizeof(int32_t) * B, cudaMemcpyHostToDevice));
    }
    if (cudaMallocHost(&h->h_active, sizeof(int32_t) * FU_GPU_ENS_MAX_BATCH) != cudaSuccess) {
        ens_free_device(h);
        ens_set_error(&h->last_error, "cudaMallocHost failed");
        return FU_GPU_AGMG_ERR_CUDA;
    }

    h->lv.resize(host.size());
    for (size_t l = 0; l < host.size(); ++l) {
        EnsHostLevel& H = host[l];
        EnsDevLevel& D = h->lv[l];
        D.n = H.A.n;
        D.nnz = H.A.nnz();
        D.n_coarse = H.n_coarse;
        nnz_sum += D.nnz;
        ENS_RC(ens_upload(h, &D.row_ptr, H.A.row_ptr));
        ENS_RC(ens_upload(h, &D.col_idx, H.A.col_idx));
        ENS_RC(ens_upload(h, &D.diag_pos, H.A.diag_pos));
        ENS_RC(ens_alloc(h, &D.val, static_cast<size_t>(D.nnz) * B));
        ENS_RC(ens_alloc(h, &D.inv, static_cast<size_t>(D.n) * B));
        if (l + 1 < host.size()) {
            ENS_RC(ens_upload(h, &D.agg, H.agg));
            ENS_RC(ens_upload(h, &D.agg_ptr, H.agg_ptr));
            ENS_RC(ens_upload(h, &D.agg_members, H.agg_members));
            ENS_RC(ens_alloc(h, &D.y, static_cast<size_t>(D.n) * B));
        }
        if (l >= 1) {
            ENS_RC(ens_upload(h, &D.src_ptr, H.src_ptr));
            ENS_RC(ens_upload(h, &D.src_idx, H.src_idx));
            ENS_RC(ens_alloc(h, &D.x, static_cast<size_t>(D.n) * B));
            ENS_RC(ens_alloc(h, &D.b, static_cast<size_t>(D.n) * B));
        } else {
            D.x = h->z;
            D.b = h->r;
        }
    }
#undef ENS_RC
    // The pageable setup copies above run on the default stream and may
    // return after staging. Publish only once the nonblocking update stream
    // can safely consume every level and the active mask.
    ENS_TRY(&h->last_error, cudaStreamSynchronize(nullptr));
    h->operator_complexity = nnz_sum / static_cast<double>(h->lv[0].nnz);
    h->ready = true;
    if (info) {
        info->num_levels = static_cast<int32_t>(h->lv.size());
        info->coarsest_n = coarsest;
        info->n = n;
        info->full_nnz = fnnz;
        info->operator_complexity = h->operator_complexity;
        info->setup_ms = ms_since(t0);
        info->vram_bytes = h->bytes;
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_ens_update(FuGpuEnsHandle* h, const double* values, double* out_ms) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (!h->ready || !values) {
        ens_set_error(&h->last_error, "fu_gpu_ens_update: call fu_gpu_ens_setup first");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = h->B;
    const DeviceScope selected_device(h->cfg.device_id);
    ENS_TRY(&h->last_error, selected_device.status());
    for (int b = 0; b < B; ++b) {
        const double* v = values + static_cast<size_t>(b) * h->unnz;
        for (int32_t i = 0; i < h->n; ++i) {
            const double d = v[h->udiag[i]];
            if (!(d > 0.0) || !std::isfinite(d)) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "storm %d: non-positive or non-finite diagonal at row %d", b, i);
                ens_set_error(&h->last_error, buf);
                return FU_GPU_AGMG_ERR_ZERO_PIVOT;
            }
        }
    }
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->upper_stage, values, sizeof(double) * h->unnz * B,
                                            cudaMemcpyHostToDevice, h->stream));
    const int blk = 256;
    {
        EnsDevLevel& f = h->lv[0];
        ENS_LAUNCH(h, k_gather_level0, grid_for(static_cast<long long>(f.nnz) * B, blk), blk, 0, f.nnz, B,
                   h->unnz, h->ffu, h->upper_stage, f.val);
        ENS_LAUNCH(h, k_inv_diag, grid_for(static_cast<long long>(f.n) * B, blk), blk, 0, f.n, B, f.nnz,
                   f.diag_pos, f.val, f.inv);
    }
    for (size_t l = 1; l < h->lv.size(); ++l) {
        EnsDevLevel& f = h->lv[l - 1];
        EnsDevLevel& c = h->lv[l];
        ENS_LAUNCH(h, k_galerkin, grid_for(static_cast<long long>(c.nnz) * B, blk), blk, 0, c.nnz, B, f.nnz,
                   c.src_ptr, c.src_idx, f.val, c.val);
        ENS_LAUNCH(h, k_inv_diag, grid_for(static_cast<long long>(c.n) * B, blk), blk, 0, c.n, B, c.nnz,
                   c.diag_pos, c.val, c.inv);
    }
    const int nc = h->nc;
    const size_t dsz = static_cast<size_t>(nc) * nc * B;
    {
        EnsDevLevel& c = h->lv.back();
        ENS_TRY(&h->last_error, cudaMemsetAsync(h->cdense, 0, sizeof(double) * dsz, h->stream));
        ENS_LAUNCH(h, k_dense_extract, grid_for(static_cast<long long>(nc) * B, blk), blk, 0, nc, B, c.nnz,
                   c.row_ptr, c.col_idx, c.val, h->cdense);
    }
    h->h_dense.resize(dsz);
    h->h_inv.resize(dsz);
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->h_dense.data(), h->cdense, sizeof(double) * dsz,
                                            cudaMemcpyDeviceToHost, h->stream));
    ENS_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    ENS_TRY(&h->last_error, cudaGetLastError());
    for (int b = 0; b < B; ++b) {
        const size_t off = static_cast<size_t>(b) * nc * nc;
        if (!ens_spd_inverse(nc, h->h_dense.data() + off, h->h_inv.data() + off, h->h_chol)) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "storm %d: coarsest operator is not positive definite", b);
            ens_set_error(&h->last_error, buf);
            return FU_GPU_AGMG_ERR_ZERO_PIVOT;
        }
    }
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->cinv, h->h_inv.data(), sizeof(double) * dsz,
                                            cudaMemcpyHostToDevice, h->stream));
    ENS_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->have_values = true;
    if (out_ms) *out_ms = ms_since(t0);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_ens_solve(FuGpuEnsHandle* h, const double* rhs, double* sol,
                                         FuGpuEnsSolveInfo* info) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (!h->ready || !h->have_values || !rhs || !sol) {
        ens_set_error(&h->last_error, "fu_gpu_ens_solve: call fu_gpu_ens_setup and fu_gpu_ens_update first");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    const DeviceScope selected_device(h->cfg.device_id);
    ENS_TRY(&h->last_error, selected_device.status());
    const auto t0 = std::chrono::steady_clock::now();
    const int B = h->B;
    const int n = h->n;
    const size_t vn = static_cast<size_t>(n) * B;
    const int blk = kTile * B;
    const size_t red = static_cast<size_t>(kTile) * B * sizeof(double);
    const int64_t kernels0 = h->kernels, launches0 = h->launches;

    if (h->cfg.use_cuda_graph && !h->g1) {
        int32_t rc = ens_capture(h, 1, &h->g1, &h->g1_nodes);
        if (rc == FU_GPU_AGMG_OK) rc = ens_capture(h, 2, &h->g2, &h->g2_nodes);
        if (rc != FU_GPU_AGMG_OK) {
            ens_drop_graphs(h);
            (void)cudaGetLastError();
        }
    }

    ENS_TRY(&h->last_error, cudaEventRecord(h->ev0, h->stream));
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->stage, rhs, sizeof(double) * vn, cudaMemcpyHostToDevice, h->stream));
    ENS_LAUNCH(h, k_to_layout, grid_for(static_cast<long long>(vn), 256), 256, 0, n, B, h->stage, h->rhs);
    ENS_TRY(&h->last_error, cudaMemsetAsync(h->xs, 0, sizeof(double) * vn, h->stream));
    ENS_TRY(&h->last_error, cudaMemsetAsync(h->iters, 0, sizeof(int32_t) * B, h->stream));
    ENS_TRY(&h->last_error, cudaMemsetAsync(h->breakdown, 0, sizeof(int32_t) * B, h->stream));
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->active, h->ones, sizeof(int32_t) * B, cudaMemcpyDeviceToDevice,
                                            h->stream));
    ENS_LAUNCH(h, k_dot, grid_for(n, kTile), blk, red, n, B, h->rhs, h->rhs, h->active, h->partial, h->ntiles);
    GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_NORM));
    ENS_TRY(&h->last_error, cudaMemcpyAsync(h->r, h->rhs, sizeof(double) * vn, cudaMemcpyDeviceToDevice, h->stream));

    std::vector<double> rr_h(B), bn_h(B);
    std::vector<int32_t> need(B, 0);
    int32_t loop_iters = 0;
    int32_t rounds_used = 0;
    for (int round = 0; round <= h->cfg.polish_rounds; ++round) {
        // Start (or restart from the true residual): z = M r, rz = r . z, p = z.
        GPU_RETURN_IF_ERROR(ens_vcycle(h));
        GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_RZ0));
        ENS_LAUNCH(h, k_copy_active, grid_for(n, kTile), blk, 0, n, B, h->z, h->p, h->active);
        while (loop_iters < h->cfg.max_iters) {
            int32_t rc = ens_run_body1(h);
            if (rc != FU_GPU_AGMG_OK) return rc;
            ENS_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
            ++loop_iters;
            int alive = 0;
            for (int b = 0; b < B; ++b) alive += h->h_active[b] != 0;
            if (alive == 0) break;
            rc = ens_run_body2(h);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        // True residual of every storm.
        const EnsDevLevel& f = h->lv[0];
        ENS_LAUNCH(h, k_residual, grid_for(n, kTile), blk, red, n, B, f.nnz, f.row_ptr, f.col_idx, f.val, h->xs,
                   h->rhs, h->r, h->partial, h->ntiles);
        GPU_RETURN_IF_ERROR(ens_finalize(h, FIN_TRUE));
        ENS_TRY(&h->last_error, cudaMemcpyAsync(rr_h.data(), h->rr, sizeof(double) * B, cudaMemcpyDeviceToHost,
                                                h->stream));
        ENS_TRY(&h->last_error, cudaMemcpyAsync(bn_h.data(), h->bnorm, sizeof(double) * B, cudaMemcpyDeviceToHost,
                                                h->stream));
        ENS_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        int missing = 0;
        for (int b = 0; b < B; ++b) {
            const double rel = bn_h[b] > 0.0 ? std::sqrt(rr_h[b]) / bn_h[b] : 0.0;
            need[b] = (rel > h->cfg.tol || !std::isfinite(rel)) ? 1 : 0;
            missing += need[b];
        }
        if (missing == 0 || round == h->cfg.polish_rounds || loop_iters >= h->cfg.max_iters) break;
        rounds_used++;
        std::memcpy(h->h_active, need.data(), sizeof(int32_t) * B);
        ENS_TRY(&h->last_error, cudaMemcpyAsync(h->active, h->h_active, sizeof(int32_t) * B, cudaMemcpyHostToDevice,
                                                h->stream));
    }

    ENS_LAUNCH(h, k_from_layout, grid_for(static_cast<long long>(vn), 256), 256, 0, n, B, h->xs, h->stage);
    ENS_TRY(&h->last_error, cudaMemcpyAsync(sol, h->stage, sizeof(double) * vn, cudaMemcpyDeviceToHost, h->stream));
    ENS_TRY(&h->last_error, cudaEventRecord(h->ev1, h->stream));
    std::vector<int32_t> it_h(B), bd_h(B);
    ENS_TRY(&h->last_error, cudaMemcpyAsync(it_h.data(), h->iters, sizeof(int32_t) * B, cudaMemcpyDeviceToHost,
                                            h->stream));
    ENS_TRY(&h->last_error, cudaMemcpyAsync(bd_h.data(), h->breakdown, sizeof(int32_t) * B, cudaMemcpyDeviceToHost,
                                            h->stream));
    ENS_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    ENS_TRY(&h->last_error, cudaGetLastError());
    const double wall = ms_since(t0);
    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, h->ev0, h->ev1);

    int all = 1;
    if (info) {
        std::memset(info, 0, sizeof(*info));
        info->batch = B;
    }
    for (int b = 0; b < B; ++b) {
        const double rel = bn_h[b] > 0.0 ? std::sqrt(rr_h[b]) / bn_h[b] : 0.0;
        const int ok = (rel <= h->cfg.tol && std::isfinite(rel)) ? 1 : 0;
        all &= ok;
        if (info) {
            info->iters[b] = it_h[b];
            info->converged[b] = ok;
            info->rel_residual[b] = rel;
        }
    }
    if (info) {
        info->all_converged = all;
        info->solve_ms = wall;
        info->gpu_ms = gpu_ms;
        info->kernels = h->kernels - kernels0;
        info->launches = h->launches - launches0;
        info->polish_rounds_used = rounds_used;
        info->loop_iters = loop_iters;
        info->vram_bytes = h->bytes;
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) info->device_used_bytes = tot - fr;
    }
    if (!all) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "a storm missed tol %.3g within %d iterations", h->cfg.tol, h->cfg.max_iters);
        ens_set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API void fu_gpu_ens_destroy(FuGpuEnsHandle* h) {
    if (!h) return;
    const DeviceScope selected_device(h->cfg.device_id);
    ens_free_device(h);
    if (h->ev0) cudaEventDestroy(h->ev0);
    if (h->ev1) cudaEventDestroy(h->ev1);
    if (h->stream) cudaStreamDestroy(h->stream);
    delete h;
}

FU_GPU_AGMG_API const char* fu_gpu_ens_last_error(const FuGpuEnsHandle* h) {
    if (h && !h->last_error.empty()) return h->last_error.c_str();
    return g_ens_error.c_str();
}

}  // extern "C"
