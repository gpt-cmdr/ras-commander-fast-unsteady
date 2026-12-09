// MIT License — Self-Contained Zero-External-Dep CUDA 12.9 Multi-Level
// Pairwise-Aggregation GPU AMG-FCG/PCG Solver (KT-0B-GPU / P06 Kill-Test)
//
// Features:
//   - Exact unscaled FP64 Notay Double-Pairwise Aggregation (avoids R02 Jacobi-scaling bug)
//   - Exact O(N) GPU Coarse-Diagonal Refresh for Casulli inner iterations (zero rebuild!)
//   - Parallel GPU Smoothers: l1-Jacobi, Damped Jacobi (2/3), Cheb2, Cheb2/1, Cheb3
//   - Multi-Level Cycles: V-cycle (+ optional Braess over-relaxation), Full K-cycle,
//     Every-Other-Level K-cycle (K2), Selective K-cycle bitmask
//   - Single-Block Shared-Memory Fused Coarse Sub-Cycle for n <= fuse_thresh (e.g. <= 512)
//   - Single-Block Shared-Memory GPU Dense Cholesky Direct Solve & Fast GPU Re-Factor
//   - CUDA Graph capture of full preconditioner cycle (remains valid across diag refresh!)
//   - Precision ablation: Pure FP64 vs Safe Row-Scaled FP32 Smoothers vs Raw Unscaled FP32
//   - Outer Krylov: Zero-copy Ping-Pong FCG(1), FCG(4), and Exact PCG (for linear V-cycle)
//
// Build (CUDA 12.9, zero external libs beyond cudart):
//   nvcc -O3 -std=c++17 -arch=sm_75 kt0b_cuda_agmg.cu -o kt0b_cuda_agmg

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err__));                                       \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

// ============================================================================
// Data Structures: Host CSR & Multi-Level Hierarchy
// ============================================================================

struct CsrSystem {
    int32_t n = 0;
    int32_t nnz = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> rhs;
    std::vector<double> x_true;
    std::vector<double> diag_next;
    std::vector<double> cell_area;
};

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
    int32_t n_coarse = 0;
};

enum class SmootherType { L1Jacobi, DampedJacobi, Cheb2, Cheb4k2, Cheb2_1, Cheb3, Cheb4k3 };
enum class PrecType { FP64, MP_SafeF32L0, MP_SafeF32All, MP_RawF32Fine, MP_RawF32All };
enum class KrylovType { FCG1, FCG4, PCG };

// ============================================================================
// Binary CSR Loader & Standard 2D DW Matrix Generator
// ============================================================================

static CsrSystem load_binary_csr(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "KT0B", 4) != 0) {
        std::fprintf(stderr, "Invalid magic header in %s\n", path.c_str());
        std::exit(1);
    }
    CsrSystem sys;
    in.read(reinterpret_cast<char*>(&sys.n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&sys.nnz), sizeof(int32_t));
    sys.row_ptr.resize(sys.n + 1);
    sys.col_idx.resize(sys.nnz);
    sys.val.resize(sys.nnz);
    sys.rhs.resize(sys.n);
    sys.x_true.resize(sys.n);
    sys.diag_next.resize(sys.n);
    in.read(reinterpret_cast<char*>(sys.row_ptr.data()), (sys.n + 1) * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(sys.col_idx.data()), sys.nnz * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(sys.val.data()), sys.nnz * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.rhs.data()), sys.n * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.x_true.data()), sys.n * sizeof(double));
    in.read(reinterpret_cast<char*>(sys.diag_next.data()), sys.n * sizeof(double));

    sys.cell_area.resize(sys.n);
    for (int i = 0; i < sys.n; ++i) {
        double rs = 0.0;
        double d = 1.0;
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            rs += sys.val[k];
            if (sys.col_idx[k] == i) d = sys.val[k];
        }
        sys.cell_area[i] = (rs > 1e-15) ? rs : d;
    }
    return sys;
}

static CsrSystem generate_standard_dw_matrix(int nx, int ny, uint64_t seed = 123) {
    CsrSystem sys;
    const int n = nx * ny;
    sys.n = n;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    std::vector<uint8_t> is_dry(n, 0);
    std::vector<uint8_t> is_chan(n, 0);
    std::vector<double> cell_area(n, 2500.0);

    for (int y = 0; y < ny; ++y) {
        double yn = static_cast<double>(y) / ny;
        for (int x = 0; x < nx; ++x) {
            double xn = static_cast<double>(x) / nx;
            int id = y * nx + x;
            double chan_c = 0.50 + 0.12 * std::sin(2.0 * 3.141592653589793 * xn * 1.5);
            if (yn < 0.03 || yn > 0.97) {
                is_dry[id] = 1;
                cell_area[id] = 2500.0;
            } else if (std::fabs(yn - chan_c) < 0.03) {
                is_chan[id] = 1;
                cell_area[id] = 1500.0 * (0.8 + 0.4 * u01(rng));
            } else {
                cell_area[id] = 2500.0 * std::exp(0.20 * norm01(rng));
            }
        }
    }

    std::vector<double> wx(static_cast<size_t>(ny) * (nx - 1), 0.0);
    std::vector<double> wy(static_cast<size_t>(ny - 1) * nx, 0.0);

    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
            int a = y * nx + x, b = a + 1;
            if (is_dry[a] || is_dry[b]) continue;
            double logw = (is_chan[a] && is_chan[b]) ? (5.0 + 1.2 * u01(rng)) : (2.0 + 1.5 * u01(rng));
            wx[static_cast<size_t>(y) * (nx - 1) + x] = std::pow(10.0, logw);
        }
    }
    for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx; ++x) {
            int a = y * nx + x, b = a + nx;
            if (is_dry[a] || is_dry[b]) continue;
            double logw = (is_chan[a] && is_chan[b]) ? (5.0 + 1.2 * u01(rng)) : (2.0 + 1.5 * u01(rng));
            wy[static_cast<size_t>(y) * nx + x] = std::pow(10.0, logw);
        }
    }

    sys.row_ptr.resize(n + 1, 0);
    sys.col_idx.reserve(static_cast<size_t>(n) * 5);
    sys.val.reserve(static_cast<size_t>(n) * 5);
    sys.cell_area = cell_area;
    sys.diag_next.resize(n);

    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int id = y * nx + x;
            double w_up = (y > 0) ? wy[static_cast<size_t>(y - 1) * nx + x] : 0.0;
            double w_left = (x > 0) ? wx[static_cast<size_t>(y) * (nx - 1) + (x - 1)] : 0.0;
            double w_right = (x + 1 < nx) ? wx[static_cast<size_t>(y) * (nx - 1) + x] : 0.0;
            double w_down = (y + 1 < ny) ? wy[static_cast<size_t>(y) * nx + x] : 0.0;
            double diag = cell_area[id] + w_up + w_left + w_right + w_down;

            if (w_up > 0.0) { sys.col_idx.push_back(id - nx); sys.val.push_back(-w_up); }
            if (w_left > 0.0) { sys.col_idx.push_back(id - 1); sys.val.push_back(-w_left); }
            sys.col_idx.push_back(id);
            sys.val.push_back(diag);
            if (w_right > 0.0) { sys.col_idx.push_back(id + 1); sys.val.push_back(-w_right); }
            if (w_down > 0.0) { sys.col_idx.push_back(id + nx); sys.val.push_back(-w_down); }
            sys.row_ptr[id + 1] = static_cast<int32_t>(sys.col_idx.size());

            if (!is_dry[id] && u01(rng) < 0.05) {
                sys.diag_next[id] = diag + cell_area[id] * (0.5 + 3.5 * u01(rng));
            } else {
                sys.diag_next[id] = diag;
            }
        }
    }
    sys.nnz = static_cast<int32_t>(sys.col_idx.size());

    sys.x_true.resize(n, 0.0);
    for (int y = 0; y < ny; ++y) {
        double yn = static_cast<double>(y) / ny;
        for (int x = 0; x < nx; ++x) {
            double xn = static_cast<double>(x) / nx;
            int id = y * nx + x;
            if (!is_dry[id]) {
                sys.x_true[id] = 0.15 * std::sin(2.0 * 3.141592653589793 * xn) *
                                 std::cos(3.141592653589793 * yn) + 0.05 * norm01(rng);
            }
        }
    }
    sys.rhs.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = sys.row_ptr[i]; k < sys.row_ptr[i + 1]; ++k) {
            s += sys.val[k] * sys.x_true[sys.col_idx[k]];
        }
        sys.rhs[i] = s;
    }
    return sys;
}

// ============================================================================
// Exact Unscaled FP64 Notay Double-Pairwise Aggregation (Host Setup)
// ============================================================================

static void populate_csr_diags(HostCsr& M) {
    M.diag.assign(M.n, 1.0);
    M.diag_pos.assign(M.n, -1);
    M.l1_inv_diag.assign(M.n, 1.0);
    M.jac_inv_diag.assign(M.n, 1.0);
    for (int i = 0; i < M.n; ++i) {
        double off_abs = 0.0;
        double d = 1.0;
        int dpos = M.row_ptr[i];
        for (int k = M.row_ptr[i]; k < M.row_ptr[i + 1]; ++k) {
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

static HostCsr build_galerkin_boolean(const HostCsr& A, const std::vector<int32_t>& agg, int32_t n_c,
                                      std::vector<int32_t>& agg_ptr, std::vector<int32_t>& agg_members) {
    agg_ptr.assign(n_c + 1, 0);
    for (int i = 0; i < A.n; ++i) {
        if (agg[i] >= 0) agg_ptr[agg[i] + 1]++;
    }
    for (int I = 0; I < n_c; ++I) agg_ptr[I + 1] += agg_ptr[I];
    agg_members.resize(agg_ptr[n_c]);
    std::vector<int32_t> write_pos = agg_ptr;
    for (int i = 0; i < A.n; ++i) {
        int I = agg[i];
        if (I >= 0) agg_members[write_pos[I]++] = i;
    }

    HostCsr Ac;
    Ac.n = n_c;
    Ac.row_ptr.assign(n_c + 1, 0);
    Ac.col_idx.reserve(static_cast<size_t>(n_c) * 8);
    Ac.val.reserve(static_cast<size_t>(n_c) * 8);

    std::vector<int32_t> marker(n_c, -1);
    std::vector<double> acc(n_c, 0.0);
    std::vector<int32_t> row_cols;
    row_cols.reserve(64);

    for (int I = 0; I < n_c; ++I) {
        row_cols.clear();
        for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
            int i = agg_members[p];
            for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                int J = agg[A.col_idx[k]];
                if (J < 0) continue;
                if (marker[J] != I) {
                    marker[J] = I;
                    acc[J] = A.val[k];
                    row_cols.push_back(J);
                } else {
                    acc[J] += A.val[k];
                }
            }
        }
        std::sort(row_cols.begin(), row_cols.end());
        for (int J : row_cols) {
            double v = acc[J];
            if (J == I || v != 0.0) {
                Ac.col_idx.push_back(J);
                Ac.val.push_back(v);
            }
        }
        Ac.row_ptr[I + 1] = static_cast<int32_t>(Ac.col_idx.size());
    }
    Ac.nnz = static_cast<int32_t>(Ac.col_idx.size());
    populate_csr_diags(Ac);
    return Ac;
}

static int32_t single_pairwise_pass(const HostCsr& A, double beta, double mu_max,
                                    std::vector<int32_t>& agg_out) {
    const int n = A.n;
    agg_out.assign(n, -2);

    std::vector<double> max_off(n, 0.0);
    std::vector<double> row_sum(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double mo = 0.0, rs = 0.0;
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int j = A.col_idx[k];
            double v = A.val[k];
            rs += v;
            if (j != i && -v > mo) mo = -v;
        }
        max_off[i] = mo;
        row_sum[i] = (rs > 0.0) ? rs : 0.0;
        if (mo <= 0.0) agg_out[i] = -1;
    }

    auto quality_mu = [&](int i, int j, double w) -> double {
        double ai = A.diag[i], aj = A.diag[j];
        double si = row_sum[i], sj = row_sum[j];
        double s_harm = (si + sj > 0.0) ? (si * sj / (si + sj)) : 0.0;
        double a_harm = (ai + aj > 0.0) ? (ai * aj / (ai + aj)) : 0.0;
        double denom = w + s_harm;
        return (denom > 1e-300) ? (a_harm / denom) : 1e30;
    };

    std::vector<int32_t> m_deg(n, 0);
    int max_m = 0;
    for (int i = 0; i < n; ++i) {
        if (agg_out[i] == -1) continue;
        double thresh_i = beta * max_off[i];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int j = A.col_idx[k];
            if (j == i || agg_out[j] == -1) continue;
            if (-A.val[k] >= thresh_i) {
                m_deg[j]++;
                if (m_deg[j] > max_m) max_m = m_deg[j];
            }
        }
    }

    std::vector<int32_t> head(max_m + 1, -1);
    std::vector<int32_t> prev(n, -1), next(n, -1);
    auto bucket_insert = [&](int u, int d) {
        int h = head[d];
        prev[u] = -1; next[u] = h;
        if (h >= 0) prev[h] = u;
        head[d] = u;
    };
    auto bucket_remove = [&](int u, int d) {
        int p = prev[u], nx = next[u];
        if (p >= 0) next[p] = nx; else head[d] = nx;
        if (nx >= 0) prev[nx] = p;
        prev[u] = -1; next[u] = -1;
    };

    for (int i = n - 1; i >= 0; --i) {
        if (agg_out[i] == -2) bucket_insert(i, m_deg[i]);
    }

    int32_t n_agg = 0;
    int cur_min_m = 0;

    auto decrement_neighbors = [&](int u) {
        double thresh_u = beta * max_off[u];
        for (int k = A.row_ptr[u]; k < A.row_ptr[u + 1]; ++k) {
            int v = A.col_idx[k];
            if (v == u || agg_out[v] != -2) continue;
            if (-A.val[k] >= thresh_u && m_deg[v] > 0) {
                int old_d = m_deg[v];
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

        int i = head[cur_min_m];
        bucket_remove(i, cur_min_m);

        int best_j = -1, best_prio = 0;
        double best_mu = 1e30, best_w = -1.0;
        double thresh_i = beta * max_off[i];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int j = A.col_idx[k];
            if (j == i || agg_out[j] != -2) continue;
            double w = -A.val[k];
            if (w < thresh_i) continue;
            double mu = quality_mu(i, j, w);
            if (mu > mu_max) continue;
            int prio = (w >= beta * max_off[j]) ? 2 : 1;
            if (prio > best_prio ||
                (prio == best_prio && (mu < best_mu - 1e-12 || (std::fabs(mu - best_mu) <= 1e-12 && w > best_w)))) {
                best_prio = prio; best_mu = mu; best_w = w; best_j = j;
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

static std::vector<HostLevel> build_agmg_hierarchy(const CsrSystem& sys,
                                                   double beta = 0.25,
                                                   double mu_max = 4.0,
                                                   int coarsest_max = 64,
                                                   int max_levels = 14) {
    std::vector<HostLevel> levels;
    HostLevel lvl0;
    lvl0.A.n = sys.n;
    lvl0.A.nnz = sys.nnz;
    lvl0.A.row_ptr = sys.row_ptr;
    lvl0.A.col_idx = sys.col_idx;
    lvl0.A.val = sys.val;
    populate_csr_diags(lvl0.A);
    levels.push_back(std::move(lvl0));

    for (int l = 0; l < max_levels - 1; ++l) {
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
                for (int i = 0; i < Af.n; ++i) {
                    agg_final[i] = (agg1[i] >= 0) ? agg2[agg1[i]] : -1;
                }
                n_coarse = n2;
            } else {
                agg_final = std::move(agg1);
            }
        } else {
            agg_final = std::move(agg1);
        }

        std::vector<int32_t> agg_ptr, agg_members;
        HostCsr Ac = build_galerkin_boolean(Af, agg_final, n_coarse, agg_ptr, agg_members);

        levels[l].agg = std::move(agg_final);
        levels[l].agg_ptr = std::move(agg_ptr);
        levels[l].agg_members = std::move(agg_members);
        levels[l].n_coarse = n_coarse;

        HostLevel next_lvl;
        next_lvl.A = std::move(Ac);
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
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__global__ void csr_spmv_f64_kernel(int n,
                                    const int32_t* __restrict__ row_ptr,
                                    const int32_t* __restrict__ col_idx,
                                    const double* __restrict__ val,
                                    const double* __restrict__ x,
                                    double* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double sum = 0.0;
    for (int k = start; k < end; ++k) sum += val[k] * __ldg(&x[col_idx[k]]);
    y[i] = sum;
}

__global__ void csr_spmv_f32_kernel(int n,
                                    const int32_t* __restrict__ row_ptr,
                                    const int32_t* __restrict__ col_idx,
                                    const float* __restrict__ val,
                                    const float* __restrict__ x,
                                    float* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float sum = 0.0f;
    for (int k = start; k < end; ++k) sum += val[k] * __ldg(&x[col_idx[k]]);
    y[i] = sum;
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

// Ping-pong FCG(1) orthogonalization: d_cur = w - (wq / gamma_prev) * d_prev
__global__ void fcg1_ortho_kernel(int n, const double* __restrict__ w,
                                  const double* __restrict__ d_prev,
                                  const double* __restrict__ wq_ptr,
                                  const double* __restrict__ gamma_prev_ptr,
                                  double* __restrict__ d_cur) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double g = *gamma_prev_ptr;
    double coeff = (g > 1e-300) ? ((*wq_ptr) / g) : 0.0;
    d_cur[i] = w[i] - coeff * d_prev[i];
}

// PCG direction update: p = w + (rz_new / rz_old) * p
__global__ void pcg_p_update_kernel(int n, const double* __restrict__ w,
                                    const double* __restrict__ rz_new_ptr,
                                    double rz_old,
                                    double* __restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double beta = (rz_old > 1e-300) ? ((*rz_new_ptr) / rz_old) : 0.0;
    p[i] = w[i] + beta * p[i];
}

// FCG(m) multi-dot & update
__global__ void fcg_ortho_dots_kernel(int n, int m, const double* __restrict__ w,
                                      const double* const* __restrict__ q_ptrs,
                                      double* __restrict__ out_dots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double wi = (i < n) ? w[i] : 0.0;
    for (int j = 0; j < m; ++j) {
        double v = (i < n) ? (wi * q_ptrs[j][i]) : 0.0;
        double s = block_reduce_sum(v);
        if (threadIdx.x == 0) atomicAdd(&out_dots[j], s);
    }
}

__global__ void fcg_ortho_update_kernel(int n, int m, const double* __restrict__ w,
                                        const double* const* __restrict__ d_ptrs,
                                        const double* __restrict__ wq,
                                        const double* __restrict__ gammas,
                                        double* __restrict__ d_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double val = w[i];
    for (int j = 0; j < m; ++j) {
        double g = gammas[j];
        double coeff = (g > 1e-300) ? (wq[j] / g) : 0.0;
        val -= coeff * d_ptrs[j][i];
    }
    d_out[i] = val;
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
    double alpha = (gamma > 1e-300) ? (delta / gamma) : 0.0;
    double r2 = 0.0;
    if (i < n) {
        x[i] += alpha * d[i];
        double rn = r[i] - alpha * q[i];
        r[i] = rn;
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
    double s = (rho1 > 1e-300) ? (alpha1 / rho1) : 0.0;
    t[i] = b[i] - s * v1[i];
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
    if (rho1 > 1e-300) {
        double rho2_tilde = beta - (gamma * gamma) / rho1;
        if (rho2_tilde > 1e-24 * beta && beta > 1e-300) eta2 = alpha2 / rho2_tilde;
        eta1 = (alpha1 - eta2 * gamma) / rho1;
    }
    e_out[i] = eta1 * c1[i] + eta2 * c2[i];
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

// Last post-smooth step fused with cast to FP64 output! (Saves a full vector pass!)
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

__global__ void smooth_step_raw_f32_kernel(int n, float omega,
                                           const int32_t* __restrict__ row_ptr,
                                           const int32_t* __restrict__ col_idx,
                                           const float* __restrict__ val_f32,
                                           const float* __restrict__ inv_d_f32,
                                           const float* __restrict__ b_f32,
                                           const float* __restrict__ x_in,
                                           float* __restrict__ x_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_f32[k] * __ldg(&x_in[col_idx[k]]);
    x_out[i] = x_in[i] + omega * inv_d_f32[i] * (b_f32[i] - ax);
}

__global__ void smooth_step_raw_f32_to_f64_kernel(int n, float omega,
                                                  const int32_t* __restrict__ row_ptr,
                                                  const int32_t* __restrict__ col_idx,
                                                  const float* __restrict__ val_f32,
                                                  const float* __restrict__ inv_d_f32,
                                                  const float* __restrict__ b_f32,
                                                  const float* __restrict__ x_in,
                                                  double* __restrict__ x_out_f64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_f32[k] * __ldg(&x_in[col_idx[k]]);
    x_out_f64[i] = static_cast<double>(x_in[i] + omega * inv_d_f32[i] * (b_f32[i] - ax));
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

// Fused 2-step polynomial pre-smooth from x=0:
// x2 = (w1 + w2) * b_scaled - (w1 * w2) * A_norm * b_scaled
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

// Fused residual + boolean restriction (eliminates intermediate L.d_r write & read!)
__global__ void residual_restrict_f64_kernel(int n_c,
                                             const int32_t* __restrict__ agg_ptr,
                                             const int32_t* __restrict__ agg_members,
                                             const int32_t* __restrict__ row_ptr,
                                             const int32_t* __restrict__ col_idx,
                                             const double* __restrict__ val,
                                             const double* __restrict__ b,
                                             const double* __restrict__ x,
                                             double* __restrict__ b_c) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double sum_r = 0.0;
    for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
        int i = agg_members[p];
        int start = row_ptr[i], end = row_ptr[i + 1];
        double ax = 0.0;
        for (int k = start; k < end; ++k) ax += val[k] * __ldg(&x[col_idx[k]]);
        sum_r += (b[i] - ax);
    }
    b_c[I] = sum_r;
}

__global__ void residual_restrict_f64_from_f32x_kernel(int n_c,
                                                       const int32_t* __restrict__ agg_ptr,
                                                       const int32_t* __restrict__ agg_members,
                                                       const int32_t* __restrict__ row_ptr,
                                                       const int32_t* __restrict__ col_idx,
                                                       const double* __restrict__ val,
                                                       const double* __restrict__ b,
                                                       const float* __restrict__ x_f32,
                                                       double* __restrict__ b_c) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double sum_r = 0.0;
    for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
        int i = agg_members[p];
        int start = row_ptr[i], end = row_ptr[i + 1];
        double ax = 0.0;
        for (int k = start; k < end; ++k) ax += val[k] * static_cast<double>(__ldg(&x_f32[col_idx[k]]));
        sum_r += (b[i] - ax);
    }
    b_c[I] = sum_r;
}

__global__ void residual_restrict_raw_f32_kernel(int n_c,
                                                 const int32_t* __restrict__ agg_ptr,
                                                 const int32_t* __restrict__ agg_members,
                                                 const int32_t* __restrict__ row_ptr,
                                                 const int32_t* __restrict__ col_idx,
                                                 const float* __restrict__ val_f32,
                                                 const float* __restrict__ b_f32,
                                                 const float* __restrict__ x_f32,
                                                 double* __restrict__ b_c) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    double sum_r = 0.0;
    for (int p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
        int i = agg_members[p];
        int start = row_ptr[i], end = row_ptr[i + 1];
        float ax = 0.0f;
        for (int k = start; k < end; ++k) ax += val_f32[k] * __ldg(&x_f32[col_idx[k]]);
        sum_r += static_cast<double>(b_f32[i] - ax);
    }
    b_c[I] = sum_r;
}

__global__ void cast_f64_to_f32_init_kernel(int n, const double* __restrict__ b,
                                            const float* __restrict__ inv_d_f32,
                                            float* __restrict__ b_f32,
                                            float* __restrict__ x_init, float omega0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float bf = static_cast<float>(b[i]);
        b_f32[i] = bf;
        x_init[i] = omega0 * inv_d_f32[i] * bf;
    }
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

__global__ void residual_raw_f32_kernel(int n,
                                        const int32_t* __restrict__ row_ptr,
                                        const int32_t* __restrict__ col_idx,
                                        const float* __restrict__ val_f32,
                                        const float* __restrict__ b_f32,
                                        const float* __restrict__ x_f32,
                                        double* __restrict__ r_f64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_f32[k] * __ldg(&x_f32[col_idx[k]]);
    r_f64[i] = static_cast<double>(b_f32[i] - ax);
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

// ============================================================================
// Fast O(N) GPU Coarse-Diagonal Refresh & Fast Coarsest Cholesky
// ============================================================================

__global__ void refresh_diag_lvl0_kernel(int n,
                                         const double* __restrict__ new_diag,
                                         const int32_t* __restrict__ diag_pos,
                                         const int32_t* __restrict__ row_ptr,
                                         double* __restrict__ val,
                                         double* __restrict__ diag,
                                         double* __restrict__ jac_inv_d,
                                         double* __restrict__ l1_inv_d,
                                         double* __restrict__ delta_d,
                                         float* __restrict__ val_norm_f32,
                                         float* __restrict__ val_f32,
                                         float* __restrict__ inv_d_f32,
                                         bool use_l1_norm) {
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
            double inv = use_l1_norm ? new_l1_inv : new_jac_inv;
            int start = row_ptr[i], end = row_ptr[i + 1];
            for (int k = start; k < end; ++k) val_norm_f32[k] = static_cast<float>(val[k] * inv);
        }
        if (val_f32) val_f32[diag_pos[i]] = static_cast<float>(nd);
        if (inv_d_f32) inv_d_f32[i] = static_cast<float>(use_l1_norm ? new_l1_inv : new_jac_inv);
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
                                           float* __restrict__ val_norm_f32,
                                           float* __restrict__ val_f32,
                                           float* __restrict__ inv_d_f32,
                                           bool use_l1_norm) {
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
            double inv = use_l1_norm ? new_l1_inv : new_jac_inv;
            int start = row_ptr[I], end = row_ptr[I + 1];
            for (int k = start; k < end; ++k) val_norm_f32[k] = static_cast<float>(val[k] * inv);
        }
        if (val_f32) val_f32[diag_pos[I]] = static_cast<float>(nd);
        if (inv_d_f32) inv_d_f32[I] = static_cast<float>(use_l1_norm ? new_l1_inv : new_jac_inv);
    }
}

// Fast 1-block Cholesky factorization with ZERO sqrt() in inner update loop!
__global__ void coarsest_cholesky_factor_kernel(int n,
                                                const int32_t* __restrict__ row_ptr,
                                                const int32_t* __restrict__ col_idx,
                                                const double* __restrict__ val,
                                                double* __restrict__ L_row,
                                                double* __restrict__ L_col,
                                                double* __restrict__ inv_diag,
                                                bool fp32_coarsest) {
    int total = n * n;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) L_row[idx] = 0.0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            int j = col_idx[k];
            if (j <= i) {
                double v = fp32_coarsest ? static_cast<double>(static_cast<float>(val[k])) : val[k];
                L_row[i * n + j] = v;
            }
        }
    }
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            double d = L_row[k * n + k];
            double s = (d > 1e-300) ? sqrt(d) : 1e-15;
            L_row[k * n + k] = s;
            inv_diag[k] = 1.0 / s;
        }
        __syncthreads();
        double inv_k = inv_diag[k];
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
// Single-Block Shared-Memory Coarse Sub-Cycle Kernel (for tiny levels n <= 512)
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
    // Fast shared-memory path for n <= 256 (eliminates all vector global reads/writes!)
    __shared__ double s_vec[256];
    if (n <= 256) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) s_vec[i] = b_in[i];
        __syncthreads();
        // Forward solve L * y = b (in-place in s_vec)
        for (int j = 0; j < n; ++j) {
            if (threadIdx.x == 0) s_vec[j] *= desc.L_inv_diag[j];
            __syncthreads();
            double yj = s_vec[j];
            for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
                s_vec[i] -= desc.L_col[j * n + i] * yj;
            }
            __syncthreads();
        }
        // Backward solve L^T * x = y (in-place in s_vec)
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
    // Fallback for n > 256
    double* y = L.tmp;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = b_in[i];
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) y[j] *= desc.L_inv_diag[j];
        __syncthreads();
        double yj = y[j];
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) y[i] -= desc.L_col[j * n + i] * yj;
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (threadIdx.x == 0) y[j] *= desc.L_inv_diag[j];
        __syncthreads();
        double xj = y[j];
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
                    s_scalars[0] = (rho1 > 1e-300) ? (alpha1 / rho1) : 0.0;
                }
                __syncthreads();
                double s1 = s_scalars[0];
                double t2 = 0.0;
                for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                    double tv = Lc.b[i] - s1 * Lc.v1[i];
                    Lc.t[i] = tv;
                    t2 += tv * tv;
                }
                double tot_t2 = block_reduce_sum(t2);
                if (threadIdx.x == 0) s_scalars[1] = tot_t2;
                __syncthreads();

                if (s_scalars[1] <= 0.0625 * s_bnorm2[l + 1] || s_rho1[l + 1] <= 1e-300) {
                    for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                        int I = L.agg[i];
                        if (I >= 0) frame_x[sp][i] += s1 * Lc.c1[I];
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
                if (rho1 > 1e-300) {
                    double rho2_t = bet - (gam * gam) / rho1;
                    if (rho2_t > 1e-24 * bet && bet > 1e-300) eta2 = a2 / rho2_t;
                    eta1 = (alpha1 - eta2 * gam) / rho1;
                }
                s_scalars[0] = eta1;
                s_scalars[1] = eta2;
            }
            __syncthreads();
            double eta1 = s_scalars[0], eta2 = s_scalars[1];
            for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                int I = L.agg[i];
                if (I >= 0) frame_x[sp][i] += eta1 * Lc.c1[I] + eta2 * Lc.c2[I];
            }
            __syncthreads();
            sb_smooth_post(L, desc.num_post, desc.post_omegas, frame_b[sp], frame_x[sp]);
            sp--;
        }
    }
}

// ============================================================================
// GPU AGMG Solver Class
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

    float* d_val_norm_f32 = nullptr;
    float* d_val_f32 = nullptr;
    float* d_inv_d_f32 = nullptr;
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

class GpuAgmgSolver {
public:
    std::vector<DevLevel> levels;
    int num_levels = 0;
    int fuse_start_level = 0;
    uint32_t kcycle_mask = 0;
    double omega_c = 1.0;
    SmootherType smoother = SmootherType::Cheb2;
    PrecType prec = PrecType::FP64;
    KrylovType krylov = KrylovType::FCG1;
    int num_pre = 2, num_post = 2;
    double pre_omegas[3] = {0.0, 0.0, 0.0};
    double post_omegas[3] = {0.0, 0.0, 0.0};

    double* d_L_row = nullptr;
    double* d_L_col = nullptr;
    double* d_L_inv_diag = nullptr;

    int fcg_window = 1;
    double* d_x = nullptr;
    double* d_b = nullptr;
    double* d_r = nullptr;
    double* d_w = nullptr;
    std::vector<double*> d_D_hist;
    std::vector<double*> d_Q_hist;
    double** d_D_ptrs = nullptr;
    double** d_Q_ptrs = nullptr;
    double* d_gammas = nullptr;
    double* d_wq = nullptr;
    double* d_dots = nullptr; // [0]=d^Tq, [1]=d^Tr
    double* d_rr = nullptr;
    double* d_gamma_prev = nullptr;
    double* h_scalars_pinned = nullptr; // [0]=gamma, [1]=delta, [2]=rr
    double* d_new_diag = nullptr;

    cudaStream_t stream = nullptr;
    bool use_graph = false;
    cudaGraph_t precond_graph = nullptr;
    cudaGraphExec_t precond_graph_exec = nullptr;

    CoarseSubcycleDesc sb_desc{};

    void configure_smoother(SmootherType sm) {
        smoother = sm;
        if (sm == SmootherType::L1Jacobi) {
            num_pre = num_post = 1;
            pre_omegas[0] = post_omegas[0] = 1.0;
        } else if (sm == SmootherType::DampedJacobi) {
            num_pre = num_post = 1;
            pre_omegas[0] = post_omegas[0] = 2.0 / 3.0;
        } else if (sm == SmootherType::Cheb2) {
            num_pre = num_post = 2;
            double c = 1.125, d = 0.875;
            double w1 = 1.0 / (c + d * 0.7071067811865475);
            double w2 = 1.0 / (c - d * 0.7071067811865475);
            pre_omegas[0] = w1; pre_omegas[1] = w2;
            post_omegas[0] = w2; post_omegas[1] = w1;
        } else if (sm == SmootherType::Cheb4k2) {
            // Lottes (2023) 4th-kind Chebyshev deg-2 on (0, 2.0]: optimal multigrid smoother!
            // Roots: 1 - cos(2*pi/5) = 0.690983, 1 - cos(4*pi/5) = 1.809017
            num_pre = num_post = 2;
            double w1 = 1.0 / 1.8090169943749475; // 0.5527864
            double w2 = 1.0 / 0.6909830056250525; // 1.4472136
            pre_omegas[0] = w1; pre_omegas[1] = w2;
            post_omegas[0] = w2; post_omegas[1] = w1;
        } else if (sm == SmootherType::Cheb2_1) {
            num_pre = 2; num_post = 1;
            double w1 = 1.0 / 1.8090169943749475;
            double w2 = 1.0 / 0.6909830056250525;
            pre_omegas[0] = w1; pre_omegas[1] = w2;
            post_omegas[0] = 0.80;
        } else if (sm == SmootherType::Cheb4k3) {
            // Lottes (2023) 4th-kind Chebyshev deg-3 on (0, 2.0]
            num_pre = num_post = 3;
            double w1 = 1.0 / 1.9009688679024191;
            double w2 = 1.0 / 1.2225209339563144;
            double w3 = 1.0 / 0.3765101981412665;
            pre_omegas[0] = w1; pre_omegas[1] = w2; pre_omegas[2] = w3;
            post_omegas[0] = w3; post_omegas[1] = w2; post_omegas[2] = w1;
        } else {
            num_pre = num_post = 3;
            double c = 1.10, d = 0.90;
            double w1 = 1.0 / (c + d * 0.8660254037844386);
            double w2 = 1.0 / c;
            double w3 = 1.0 / (c - d * 0.8660254037844386);
            pre_omegas[0] = w1; pre_omegas[1] = w2; pre_omegas[2] = w3;
            post_omegas[0] = w3; post_omegas[1] = w2; post_omegas[2] = w1;
        }
    }

    bool uses_l1_diag() const { return smoother == SmootherType::L1Jacobi; }
    double* level_inv_d(int l) const { return uses_l1_diag() ? levels[l].d_l1_inv_d : levels[l].d_jac_inv_d; }

    bool level_uses_f32_smooth(int l) const {
        if (l >= fuse_start_level) return false;
        if (prec == PrecType::FP64) return false;
        if (prec == PrecType::MP_SafeF32L0 || prec == PrecType::MP_RawF32Fine) return (l == 0);
        return true; // MP_SafeF32All or MP_RawF32All
    }

    bool level_uses_raw_f32(int l) const {
        if (prec == PrecType::MP_RawF32Fine) return (l == 0);
        if (prec == PrecType::MP_RawF32All) return true;
        return false;
    }

    void upload(const std::vector<HostLevel>& host_levels, SmootherType sm, uint32_t kmask,
                double om_c, PrecType pr, KrylovType kr, bool enable_graph, int fuse_threshold = 512) {
        cleanup();
        configure_smoother(sm);
        kcycle_mask = kmask;
        omega_c = om_c;
        prec = pr;
        krylov = kr;
        fcg_window = (kr == KrylovType::FCG4) ? 4 : ((kr == KrylovType::FCG1) ? 2 : 1);
        use_graph = enable_graph;
        CUDA_CHECK(cudaStreamCreate(&stream));

        num_levels = static_cast<int>(host_levels.size());
        levels.resize(num_levels);

        fuse_start_level = num_levels - 1;
        for (int l = 1; l < num_levels; ++l) {
            if (host_levels[l].A.n <= fuse_threshold) {
                fuse_start_level = l;
                break;
            }
        }

        for (int l = 0; l < num_levels; ++l) {
            const HostLevel& hl = host_levels[l];
            DevLevel& dl = levels[l];
            dl.n = hl.A.n;
            dl.nnz = hl.A.nnz;
            dl.n_coarse = hl.n_coarse;

            CUDA_CHECK(cudaMalloc(&dl.d_row_ptr, (dl.n + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&dl.d_col_idx, dl.nnz * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&dl.d_val, dl.nnz * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_diag, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_diag_pos, dl.n * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&dl.d_jac_inv_d, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_l1_inv_d, dl.n * sizeof(double)));

            CUDA_CHECK(cudaMemcpy(dl.d_row_ptr, hl.A.row_ptr.data(), (dl.n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_col_idx, hl.A.col_idx.data(), dl.nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (prec == PrecType::MP_RawF32All && l >= 1) {
                // Deliberately quantize coarse operators to FP32 to empirically test R02 §4!
                std::vector<double> qval(dl.nnz);
                for (int k = 0; k < dl.nnz; ++k) qval[k] = static_cast<double>(static_cast<float>(hl.A.val[k]));
                CUDA_CHECK(cudaMemcpy(dl.d_val, qval.data(), dl.nnz * sizeof(double), cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemcpy(dl.d_val, hl.A.val.data(), dl.nnz * sizeof(double), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemcpy(dl.d_diag, hl.A.diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_diag_pos, hl.A.diag_pos.data(), dl.n * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_jac_inv_d, hl.A.jac_inv_diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dl.d_l1_inv_d, hl.A.l1_inv_diag.data(), dl.n * sizeof(double), cudaMemcpyHostToDevice));

            if (l + 1 < num_levels) {
                CUDA_CHECK(cudaMalloc(&dl.d_agg, dl.n * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&dl.d_agg_ptr, (dl.n_coarse + 1) * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&dl.d_agg_members, hl.agg_members.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(dl.d_agg, hl.agg.data(), dl.n * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_agg_ptr, hl.agg_ptr.data(), (dl.n_coarse + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dl.d_agg_members, hl.agg_members.data(), hl.agg_members.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            }

            CUDA_CHECK(cudaMalloc(&dl.d_x, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_tmp, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_b, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_r, dl.n * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&dl.d_delta_d, dl.n * sizeof(double)));

            if (l >= 1 && ((kcycle_mask & (1u << l)) != 0u)) {
                CUDA_CHECK(cudaMalloc(&dl.d_c1, dl.n * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_v1, dl.n * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_t, dl.n * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_c2, dl.n * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_v2, dl.n * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_dots1, 2 * sizeof(double)));
                CUDA_CHECK(cudaMalloc(&dl.d_dots2, 3 * sizeof(double)));
            }

            if (level_uses_f32_smooth(l)) {
                CUDA_CHECK(cudaMalloc(&dl.d_x_f32, dl.n * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&dl.d_tmp_f32, dl.n * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&dl.d_b_f32, dl.n * sizeof(float)));
                const auto& inv_ref = uses_l1_diag() ? hl.A.l1_inv_diag : hl.A.jac_inv_diag;
                if (!level_uses_raw_f32(l)) {
                    std::vector<float> vn(dl.nnz);
                    for (int i = 0; i < dl.n; ++i) {
                        double inv = inv_ref[i];
                        for (int k = hl.A.row_ptr[i]; k < hl.A.row_ptr[i + 1]; ++k) {
                            vn[k] = static_cast<float>(hl.A.val[k] * inv);
                        }
                    }
                    CUDA_CHECK(cudaMalloc(&dl.d_val_norm_f32, dl.nnz * sizeof(float)));
                    CUDA_CHECK(cudaMemcpy(dl.d_val_norm_f32, vn.data(), dl.nnz * sizeof(float), cudaMemcpyHostToDevice));
                } else {
                    std::vector<float> vf(dl.nnz), idf(dl.n);
                    for (int k = 0; k < dl.nnz; ++k) vf[k] = static_cast<float>(hl.A.val[k]);
                    for (int i = 0; i < dl.n; ++i) idf[i] = static_cast<float>(inv_ref[i]);
                    CUDA_CHECK(cudaMalloc(&dl.d_val_f32, dl.nnz * sizeof(float)));
                    CUDA_CHECK(cudaMalloc(&dl.d_inv_d_f32, dl.n * sizeof(float)));
                    CUDA_CHECK(cudaMemcpy(dl.d_val_f32, vf.data(), dl.nnz * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dl.d_inv_d_f32, idf.data(), dl.n * sizeof(float), cudaMemcpyHostToDevice));
                }
            }
        }

        int nc = levels[num_levels - 1].n;
        CUDA_CHECK(cudaMalloc(&d_L_row, static_cast<size_t>(nc) * nc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_L_col, static_cast<size_t>(nc) * nc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_L_inv_diag, nc * sizeof(double)));
        factor_coarsest();

        sb_desc.start_level = fuse_start_level;
        sb_desc.num_levels = num_levels;
        sb_desc.kcycle_mask = kcycle_mask;
        sb_desc.num_pre = num_pre;
        sb_desc.num_post = num_post;
        sb_desc.omega_c = omega_c;
        for (int s = 0; s < 3; ++s) {
            sb_desc.pre_omegas[s] = pre_omegas[s];
            sb_desc.post_omegas[s] = post_omegas[s];
        }
        sb_desc.L_row = d_L_row;
        sb_desc.L_col = d_L_col;
        sb_desc.L_inv_diag = d_L_inv_diag;
        for (int l = 0; l < num_levels; ++l) {
            auto& v = sb_desc.lvl[l];
            const auto& dl = levels[l];
            v.n = dl.n; v.n_coarse = dl.n_coarse;
            v.row_ptr = dl.d_row_ptr; v.col_idx = dl.d_col_idx; v.val = dl.d_val;
            v.inv_d = level_inv_d(l);
            v.agg = dl.d_agg; v.agg_ptr = dl.d_agg_ptr; v.agg_members = dl.d_agg_members;
            v.x = dl.d_x; v.tmp = dl.d_tmp; v.b = dl.d_b; v.r = dl.d_r;
            v.c1 = dl.d_c1; v.v1 = dl.d_v1; v.t = dl.d_t; v.c2 = dl.d_c2; v.v2 = dl.d_v2;
        }

        int n0 = levels[0].n;
        CUDA_CHECK(cudaMalloc(&d_x, n0 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_b, n0 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_r, n0 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_w, n0 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_new_diag, n0 * sizeof(double)));

        d_D_hist.resize(fcg_window);
        d_Q_hist.resize(fcg_window);
        for (int j = 0; j < fcg_window; ++j) {
            CUDA_CHECK(cudaMalloc(&d_D_hist[j], n0 * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_Q_hist[j], n0 * sizeof(double)));
        }
        CUDA_CHECK(cudaMalloc(&d_D_ptrs, fcg_window * sizeof(double*)));
        CUDA_CHECK(cudaMalloc(&d_Q_ptrs, fcg_window * sizeof(double*)));
        CUDA_CHECK(cudaMalloc(&d_gammas, fcg_window * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_wq, fcg_window * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_dots, 2 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_rr, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_gamma_prev, sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_scalars_pinned, 4 * sizeof(double)));

        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (use_graph) capture_precond_graph();
    }

    void factor_coarsest() {
        const DevLevel& L = levels[num_levels - 1];
        coarsest_cholesky_factor_kernel<<<1, 256, 0, stream>>>(
            L.n, L.d_row_ptr, L.d_col_idx, L.d_val, d_L_row, d_L_col, d_L_inv_diag,
            prec == PrecType::MP_RawF32All);
    }

    float refresh_diagonals_gpu(const std::vector<double>& new_diag_host) {
        int n0 = levels[0].n;
        CUDA_CHECK(cudaMemcpy(d_new_diag, new_diag_host.data(), n0 * sizeof(double), cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(e0, stream));

        int blk = 256;
        refresh_diag_lvl0_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, d_new_diag, levels[0].d_diag_pos, levels[0].d_row_ptr,
            levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d, levels[0].d_l1_inv_d,
            levels[0].d_delta_d, levels[0].d_val_norm_f32, levels[0].d_val_f32,
            levels[0].d_inv_d_f32, uses_l1_diag());

        for (int l = 0; l + 1 < num_levels; ++l) {
            int nc = levels[l + 1].n;
            refresh_diag_coarse_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, levels[l].d_agg_ptr, levels[l].d_agg_members, levels[l].d_delta_d,
                levels[l + 1].d_diag_pos, levels[l + 1].d_row_ptr,
                levels[l + 1].d_val, levels[l + 1].d_diag,
                levels[l + 1].d_jac_inv_d, levels[l + 1].d_l1_inv_d, levels[l + 1].d_delta_d,
                levels[l + 1].d_val_norm_f32, levels[l + 1].d_val_f32,
                levels[l + 1].d_inv_d_f32, uses_l1_diag());
        }
        factor_coarsest();

        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return ms;
    }

    void launch_smooth_pre(int l, const double* b_in, double* x_out) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;

        if (level_uses_f32_smooth(l)) {
            if (!level_uses_raw_f32(l) && num_pre == 2) {
                // Fused Cheb2 pre-smooth: writes ONLY b_scaled (no tmp x1 write/read!)
                scale_b_only_f32_kernel<<<grd, blk, 0, stream>>>(L.n, level_inv_d(l), b_in, L.d_b_f32);
                float w_sum = static_cast<float>(pre_omegas[0] + pre_omegas[1]);
                float w_prod = static_cast<float>(pre_omegas[0] * pre_omegas[1]);
                smooth_pre_cheb2_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, L.d_x_f32);
                return;
            }
            float* dst = (num_pre == 1) ? L.d_x_f32 : ((num_pre % 2 == 1) ? L.d_x_f32 : L.d_tmp_f32);
            if (!level_uses_raw_f32(l)) {
                scale_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, level_inv_d(l), b_in, L.d_b_f32, dst, static_cast<float>(pre_omegas[0]));
            } else {
                cast_f64_to_f32_init_kernel<<<grd, blk, 0, stream>>>(
                    L.n, b_in, L.d_inv_d_f32, L.d_b_f32, dst, static_cast<float>(pre_omegas[0]));
            }
            float* cur = dst;
            float* nxt = (cur == L.d_x_f32) ? L.d_tmp_f32 : L.d_x_f32;
            for (int s = 1; s < num_pre; ++s) {
                if (!level_uses_raw_f32(l)) {
                    smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_norm_f32, L.d_b_f32, cur, nxt);
                } else {
                    smooth_step_raw_f32_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_f32, L.d_inv_d_f32, L.d_b_f32, cur, nxt);
                }
                std::swap(cur, nxt);
            }
            return;
        }

        double* dst = (num_pre == 1) ? x_out : ((num_pre % 2 == 1) ? x_out : L.d_tmp);
        smooth_init_f64_kernel<<<grd, blk, 0, stream>>>(L.n, pre_omegas[0], level_inv_d(l), b_in, dst);
        double* cur = dst;
        double* nxt = (cur == x_out) ? L.d_tmp : x_out;
        for (int s = 1; s < num_pre; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, pre_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, level_inv_d(l), b_in, cur, nxt);
            std::swap(cur, nxt);
        }
    }

    void launch_smooth_post(int l, const double* b_in, double* x_io) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;

        if (level_uses_f32_smooth(l)) {
            float* cur = L.d_x_f32;
            float* nxt = L.d_tmp_f32;
            for (int s = 0; s < num_post - 1; ++s) {
                if (!level_uses_raw_f32(l)) {
                    smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_norm_f32, L.d_b_f32, cur, nxt);
                } else {
                    smooth_step_raw_f32_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_f32, L.d_inv_d_f32, L.d_b_f32, cur, nxt);
                }
                std::swap(cur, nxt);
            }
            // Final post-smooth sweep writes directly to FP64 x_io (saves full cast pass!)
            float w_last = static_cast<float>(post_omegas[num_post - 1]);
            if (!level_uses_raw_f32(l)) {
                smooth_step_mp_safe_f32_to_f64_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, cur, x_io);
            } else {
                smooth_step_raw_f32_to_f64_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_f32, L.d_inv_d_f32, L.d_b_f32, cur, x_io);
            }
            return;
        }

        double* cur = x_io;
        double* nxt = L.d_tmp;
        for (int s = 0; s < num_post; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, post_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, level_inv_d(l), b_in, cur, nxt);
            std::swap(cur, nxt);
        }
        if (cur != x_io) {
            CUDA_CHECK(cudaMemcpyAsync(x_io, cur, L.n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        }
    }

    void launch_cycle(int l, const double* b_in, double* x_out) {
        if (l >= fuse_start_level) {
            coarse_subcycle_single_block_kernel<<<1, 256, 0, stream>>>(sb_desc, b_in, x_out);
            return;
        }

        const DevLevel& L = levels[l];
        const DevLevel& Lc = levels[l + 1];
        int blk = 256;
        int grd = (L.n + blk - 1) / blk;
        int grd_c = (Lc.n + blk - 1) / blk;

        launch_smooth_pre(l, b_in, x_out);

        // Coalesced residual + atomic-free restriction (stride-1 reads on row_ptr/col_idx/val!)
        if (level_uses_f32_smooth(l)) {
            if (level_uses_raw_f32(l)) {
                residual_raw_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, L.d_row_ptr, L.d_col_idx, L.d_val_f32, L.d_b_f32, L.d_x_f32, L.d_r);
            } else {
                residual_f64_from_f32x_kernel<<<grd, blk, 0, stream>>>(
                    L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, L.d_x_f32, L.d_r);
            }
        } else {
            residual_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, x_out, L.d_r);
        }
        restrict_f64_kernel<<<grd_c, blk, 0, stream>>>(
            Lc.n, L.d_agg_ptr, L.d_agg_members, L.d_r, Lc.d_b);

        bool k_on_next = ((kcycle_mask & (1u << (l + 1))) != 0u) && (l + 1 < num_levels - 1);
        if (!k_on_next) {
            launch_cycle(l + 1, Lc.d_b, Lc.d_x);
        } else {
            launch_cycle(l + 1, Lc.d_b, Lc.d_c1);
            CUDA_CHECK(cudaMemsetAsync(Lc.d_dots1, 0, 2 * sizeof(double), stream));
            spmv_and_2dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c1, Lc.d_b, Lc.d_v1, Lc.d_dots1);
            kcycle_step1_res_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_b, Lc.d_v1, Lc.d_t);

            launch_cycle(l + 1, Lc.d_t, Lc.d_c2);
            CUDA_CHECK(cudaMemsetAsync(Lc.d_dots2, 0, 3 * sizeof(double), stream));
            spmv_and_3dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c2, Lc.d_v1, Lc.d_t, Lc.d_v2, Lc.d_dots2);
            kcycle_combine_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_dots2, Lc.d_c1, Lc.d_c2, Lc.d_x);
        }

        double om = k_on_next ? 1.0 : omega_c;
        if (level_uses_f32_smooth(l)) {
            prolong_add_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(L.n, om, L.d_agg, Lc.d_x, L.d_x_f32);
        } else {
            prolong_add_f64_kernel<<<grd, blk, 0, stream>>>(L.n, om, L.d_agg, Lc.d_x, x_out);
        }

        launch_smooth_post(l, b_in, x_out);
    }

    void capture_precond_graph() {
        if (precond_graph_exec) { cudaGraphExecDestroy(precond_graph_exec); precond_graph_exec = nullptr; }
        if (precond_graph) { cudaGraphDestroy(precond_graph); precond_graph = nullptr; }
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_cycle(0, d_r, d_w);
        CUDA_CHECK(cudaStreamEndCapture(stream, &precond_graph));
        CUDA_CHECK(cudaGraphInstantiate(&precond_graph_exec, precond_graph, nullptr, nullptr, 0));
    }

    void apply_preconditioner() {
        if (use_graph && precond_graph_exec) {
            CUDA_CHECK(cudaGraphLaunch(precond_graph_exec, stream));
        } else {
            launch_cycle(0, d_r, d_w);
        }
    }

    // Benchmark pure preconditioner cycle latency (isolated from outer Krylov)
    float bench_precond_ms(int reps = 20) {
        for (int w = 0; w < 3; ++w) apply_preconditioner();
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int r = 0; r < reps; ++r) apply_preconditioner();
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return ms / reps;
    }

    struct SolveResult {
        bool converged = false;
        int iters = 0;
        float solve_ms = 0.0f;
        double true_rel_res = 0.0;
        double max_depth_err_ft = 0.0; // max |r_i / D_i|
        double max_jac_err_ft = 0.0;   // max |r_i / A_ii|
        double max_dx_err_ft = 0.0;    // max |x_i - x_true_i|
        double l2_dx_err_ft = 0.0;     // RMS |x_i - x_true_i|
    };

    SolveResult solve(const std::vector<double>& rhs_host,
                      const std::vector<double>* x_init_host,
                      const std::vector<double>& x_true_host,
                      const std::vector<double>& cell_area_host,
                      const HostCsr& A0_host,
                      double tol, int max_iters,
                      std::vector<double>* x_out_host = nullptr) {
        int n = levels[0].n;
        int blk = 256, grd = (n + blk - 1) / blk;

        CUDA_CHECK(cudaMemcpy(d_b, rhs_host.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        if (x_init_host) {
            CUDA_CHECK(cudaMemcpy(d_x, x_init_host->data(), n * sizeof(double), cudaMemcpyHostToDevice));
            residual_f64_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val, d_b, d_x, d_r);
        } else {
            CUDA_CHECK(cudaMemsetAsync(d_x, 0, n * sizeof(double), stream));
            CUDA_CHECK(cudaMemcpyAsync(d_r, d_b, n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        }

        CUDA_CHECK(cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
        dot_kernel<<<grd, blk, 0, stream>>>(n, d_b, d_b, d_rr);
        CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double b_norm2 = h_scalars_pinned[2];
        double target2 = tol * tol * std::max(b_norm2, 1e-300);

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0, stream));

        bool converged = false;
        int it = 0;

        if (krylov == KrylovType::PCG) {
            // Exact symmetric PCG (zero orthogonalization memory, 1 dot r^Tw per iter)
            double rz_old = 0.0;
            for (it = 1; it <= max_iters; ++it) {
                apply_preconditioner();
                CUDA_CHECK(cudaMemsetAsync(d_wq, 0, sizeof(double), stream));
                dot_kernel<<<grd, blk, 0, stream>>>(n, d_r, d_w, d_wq);
                if (it == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(d_D_hist[0], d_w, n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                } else {
                    pcg_p_update_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_wq, rz_old, d_D_hist[0]);
                }
                CUDA_CHECK(cudaMemsetAsync(d_dots, 0, 2 * sizeof(double), stream));
                spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                    n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                    d_D_hist[0], d_r, d_Q_hist[0], d_dots);
                CUDA_CHECK(cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
                fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(
                    n, d_dots, d_D_hist[0], d_Q_hist[0], d_x, d_r, d_rr);

                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[0], d_dots, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[3], d_wq, sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                rz_old = h_scalars_pinned[3];
                if (!std::isfinite(h_scalars_pinned[2]) || h_scalars_pinned[0] <= 0.0) break;
                if (h_scalars_pinned[2] <= target2) { converged = true; break; }
            }
        } else if (krylov == KrylovType::FCG1) {
            // Zero-copy Ping-Pong FCG(1)
            for (it = 1; it <= max_iters; ++it) {
                apply_preconditioner();
                int cur = (it - 1) & 1;
                int prv = cur ^ 1;
                double* d_cur = d_D_hist[cur];
                double* q_cur = d_Q_hist[cur];
                if (it == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(d_cur, d_w, n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemsetAsync(d_wq, 0, sizeof(double), stream));
                    dot_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_Q_hist[prv], d_wq);
                    fcg1_ortho_kernel<<<grd, blk, 0, stream>>>(n, d_w, d_D_hist[prv], d_wq, d_gamma_prev, d_cur);
                }
                CUDA_CHECK(cudaMemsetAsync(d_dots, 0, 2 * sizeof(double), stream));
                spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                    n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                    d_cur, d_r, q_cur, d_dots);
                CUDA_CHECK(cudaMemcpyAsync(d_gamma_prev, &d_dots[0], sizeof(double), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
                fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(n, d_dots, d_cur, q_cur, d_x, d_r, d_rr);

                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[0], d_dots, sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (!std::isfinite(h_scalars_pinned[2]) || h_scalars_pinned[0] <= 0.0) break;
                if (h_scalars_pinned[2] <= target2) { converged = true; break; }
            }
        } else {
            // FCG(4)
            std::vector<double*> h_D_ptrs(fcg_window, nullptr), h_Q_ptrs(fcg_window, nullptr);
            std::vector<double> h_gammas(fcg_window, 1.0);
            for (it = 1; it <= max_iters; ++it) {
                apply_preconditioner();
                int slot = (it - 1) % fcg_window;
                int m = std::min(it - 1, fcg_window);
                double* d_cur = d_D_hist[slot];
                double* q_cur = d_Q_hist[slot];

                if (m == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_cur, d_w, n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                } else {
                    int active = 0;
                    int start_idx = it - 1 - m;
                    double ord_gammas[16];
                    for (int idx = start_idx; idx < it - 1; ++idx) {
                        int s = idx % fcg_window;
                        h_D_ptrs[active] = d_D_hist[s];
                        h_Q_ptrs[active] = d_Q_hist[s];
                        ord_gammas[active] = h_gammas[s];
                        active++;
                    }
                    bool aliases = (m == fcg_window);
                    double* d_dst = aliases ? levels[0].d_tmp : d_cur;
                    CUDA_CHECK(cudaMemcpyAsync(d_D_ptrs, h_D_ptrs.data(), active * sizeof(double*), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_Q_ptrs, h_Q_ptrs.data(), active * sizeof(double*), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_gammas, ord_gammas, active * sizeof(double), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemsetAsync(d_wq, 0, active * sizeof(double), stream));
                    fcg_ortho_dots_kernel<<<grd, blk, 0, stream>>>(n, active, d_w, d_Q_ptrs, d_wq);
                    fcg_ortho_update_kernel<<<grd, blk, 0, stream>>>(n, active, d_w, d_D_ptrs, d_wq, d_gammas, d_dst);
                    if (aliases) CUDA_CHECK(cudaMemcpyAsync(d_cur, d_dst, n * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaMemsetAsync(d_dots, 0, 2 * sizeof(double), stream));
                spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                    n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                    d_cur, d_r, q_cur, d_dots);
                CUDA_CHECK(cudaMemsetAsync(d_rr, 0, sizeof(double), stream));
                fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(n, d_dots, d_cur, q_cur, d_x, d_r, d_rr);

                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[0], d_dots, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_scalars_pinned[2], d_rr, sizeof(double), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                h_gammas[slot] = h_scalars_pinned[0];
                if (!std::isfinite(h_scalars_pinned[2]) || h_scalars_pinned[0] <= 0.0) break;
                if (h_scalars_pinned[2] <= target2) { converged = true; break; }
            }
        }

        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float solve_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&solve_ms, ev0, ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));

        std::vector<double> x_sol(n);
        CUDA_CHECK(cudaMemcpy(x_sol.data(), d_x, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (x_out_host) *x_out_host = x_sol;

        double r2 = 0.0, b2 = 0.0, max_dep = 0.0, max_jac = 0.0, max_dx = 0.0, l2_dx = 0.0;
        for (int i = 0; i < n; ++i) {
            double ax = 0.0;
            for (int k = A0_host.row_ptr[i]; k < A0_host.row_ptr[i + 1]; ++k) {
                ax += A0_host.val[k] * x_sol[A0_host.col_idx[k]];
            }
            double ri = rhs_host[i] - ax;
            r2 += ri * ri;
            b2 += rhs_host[i] * rhs_host[i];
            double dep = std::fabs(ri) / std::max(cell_area_host[i], 1e-12);
            if (dep > max_dep) max_dep = dep;
            double jac = std::fabs(ri) / std::max(A0_host.diag[i], 1e-30);
            if (jac > max_jac) max_jac = jac;
            double ex = std::fabs(x_sol[i] - x_true_host[i]);
            if (ex > max_dx) max_dx = ex;
            l2_dx += ex * ex;
        }

        SolveResult res;
        res.converged = converged;
        res.iters = std::min(it, max_iters);
        res.solve_ms = solve_ms;
        res.true_rel_res = std::sqrt(r2) / std::sqrt(std::max(b2, 1e-300));
        res.max_depth_err_ft = max_dep;
        res.max_jac_err_ft = max_jac;
        res.max_dx_err_ft = max_dx;
        res.l2_dx_err_ft = std::sqrt(l2_dx / n);
        return res;
    }

    void cleanup() {
        if (precond_graph_exec) { cudaGraphExecDestroy(precond_graph_exec); precond_graph_exec = nullptr; }
        if (precond_graph) { cudaGraphDestroy(precond_graph); precond_graph = nullptr; }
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
            if (dl.d_val_norm_f32) cudaFree(dl.d_val_norm_f32);
            if (dl.d_val_f32) cudaFree(dl.d_val_f32);
            if (dl.d_inv_d_f32) cudaFree(dl.d_inv_d_f32);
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
        if (d_L_row) { cudaFree(d_L_row); d_L_row = nullptr; }
        if (d_L_col) { cudaFree(d_L_col); d_L_col = nullptr; }
        if (d_L_inv_diag) { cudaFree(d_L_inv_diag); d_L_inv_diag = nullptr; }
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_b) { cudaFree(d_b); d_b = nullptr; }
        if (d_r) { cudaFree(d_r); d_r = nullptr; }
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        if (d_new_diag) { cudaFree(d_new_diag); d_new_diag = nullptr; }
        for (auto* p : d_D_hist) if (p) cudaFree(p);
        for (auto* p : d_Q_hist) if (p) cudaFree(p);
        d_D_hist.clear(); d_Q_hist.clear();
        if (d_D_ptrs) { cudaFree(d_D_ptrs); d_D_ptrs = nullptr; }
        if (d_Q_ptrs) { cudaFree(d_Q_ptrs); d_Q_ptrs = nullptr; }
        if (d_gammas) { cudaFree(d_gammas); d_gammas = nullptr; }
        if (d_wq) { cudaFree(d_wq); d_wq = nullptr; }
        if (d_dots) { cudaFree(d_dots); d_dots = nullptr; }
        if (d_rr) { cudaFree(d_rr); d_rr = nullptr; }
        if (d_gamma_prev) { cudaFree(d_gamma_prev); d_gamma_prev = nullptr; }
        if (h_scalars_pinned) { cudaFreeHost(h_scalars_pinned); h_scalars_pinned = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    ~GpuAgmgSolver() { cleanup(); }
};

static const char* smoother_name(SmootherType s) {
    switch (s) {
        case SmootherType::L1Jacobi: return "l1-jacobi";
        case SmootherType::DampedJacobi: return "jacobi-2/3";
        case SmootherType::Cheb2: return "cheb2";
        case SmootherType::Cheb4k2: return "cheb4k2";
        case SmootherType::Cheb2_1: return "cheb2/1";
        case SmootherType::Cheb3: return "cheb3";
        case SmootherType::Cheb4k3: return "cheb4k3";
    }
    return "?";
}

static const char* prec_name(PrecType p) {
    switch (p) {
        case PrecType::FP64: return "FP64";
        case PrecType::MP_SafeF32L0: return "MP-SafeF32-L0";
        case PrecType::MP_SafeF32All: return "MP-SafeF32-All";
        case PrecType::MP_RawF32Fine: return "MP-RawF32-L0";
        case PrecType::MP_RawF32All: return "MP-RawF32-All";
    }
    return "?";
}

static const char* krylov_name(KrylovType k) {
    switch (k) {
        case KrylovType::FCG1: return "FCG(1)";
        case KrylovType::FCG4: return "FCG(4)";
        case KrylovType::PCG: return "PCG";
    }
    return "?";
}

int main(int argc, char** argv) {
    std::string mat_path = "";
    int gen_nx = 0, gen_ny = 0;
    SmootherType smoother = SmootherType::Cheb2;
    std::string cycle_str = "k2";
    uint32_t kmask = 0xAAu; // K on odd levels (L1, L3, L5, L7)
    bool kmask_explicit = false;
    double omega_c = 1.0;
    PrecType prec = PrecType::FP64;
    KrylovType krylov = KrylovType::FCG1;
    double tol = 1e-6;
    int max_iters = 120;
    int runs = 5;
    bool use_graph = true;
    bool test_refresh = false;
    bool bench_spmv = false;
    double beta = 0.25;
    double mu_max = 4.0;
    int coarsest_max = 64;
    int fuse_thresh = 512;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--matrix") && i + 1 < argc) mat_path = argv[++i];
        else if (!std::strcmp(argv[i], "--gen-std") && i + 2 < argc) {
            gen_nx = std::atoi(argv[++i]); gen_ny = std::atoi(argv[++i]);
        }
        else if (!std::strcmp(argv[i], "--smoother") && i + 1 < argc) {
            ++i;
            if (!std::strcmp(argv[i], "l1jacobi")) smoother = SmootherType::L1Jacobi;
            else if (!std::strcmp(argv[i], "jacobi")) smoother = SmootherType::DampedJacobi;
            else if (!std::strcmp(argv[i], "cheb2")) smoother = SmootherType::Cheb2;
            else if (!std::strcmp(argv[i], "cheb4k2")) smoother = SmootherType::Cheb4k2;
            else if (!std::strcmp(argv[i], "cheb2_1")) smoother = SmootherType::Cheb2_1;
            else if (!std::strcmp(argv[i], "cheb3")) smoother = SmootherType::Cheb3;
            else if (!std::strcmp(argv[i], "cheb4k3")) smoother = SmootherType::Cheb4k3;
        }
        else if (!std::strcmp(argv[i], "--cycle") && i + 1 < argc) {
            cycle_str = argv[++i];
            if (cycle_str == "v") kmask = 0u;
            else if (cycle_str == "k") kmask = 0xFFFEu;        // Full K-cycle on all L>=1
            else if (cycle_str == "k2") kmask = 0xAAAAu;       // Every-other-level K (L1, L3, L5, L7)
            else if (cycle_str == "k2even") kmask = 0x5554u;   // Skip L1, K on L2, L4, L6
            else if (cycle_str == "ktop1") kmask = 0x0002u;    // K on L1 only
            else if (cycle_str == "ktop2") kmask = 0x0006u;    // K on L1 & L2 only
            else if (cycle_str == "kcoarse") kmask = 0xFFFCu;  // V on L1, K on L2+
        }
        else if (!std::strcmp(argv[i], "--kmask") && i + 1 < argc) {
            kmask = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
            kmask_explicit = true;
        }
        else if (!std::strcmp(argv[i], "--omega-c") && i + 1 < argc) omega_c = std::strtod(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--prec") && i + 1 < argc) {
            ++i;
            if (!std::strcmp(argv[i], "fp64")) prec = PrecType::FP64;
            else if (!std::strcmp(argv[i], "mp_safe")) prec = PrecType::MP_SafeF32L0;
            else if (!std::strcmp(argv[i], "mp_safe_all")) prec = PrecType::MP_SafeF32All;
            else if (!std::strcmp(argv[i], "mp_raw")) prec = PrecType::MP_RawF32Fine;
            else if (!std::strcmp(argv[i], "mp_raw_all")) prec = PrecType::MP_RawF32All;
        }
        else if (!std::strcmp(argv[i], "--krylov") && i + 1 < argc) {
            ++i;
            if (!std::strcmp(argv[i], "fcg1")) krylov = KrylovType::FCG1;
            else if (!std::strcmp(argv[i], "fcg4")) krylov = KrylovType::FCG4;
            else if (!std::strcmp(argv[i], "pcg")) krylov = KrylovType::PCG;
        }
        else if (!std::strcmp(argv[i], "--tol") && i + 1 < argc) tol = std::strtod(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--max-iters") && i + 1 < argc) max_iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--graph") && i + 1 < argc) use_graph = (std::atoi(argv[++i]) != 0);
        else if (!std::strcmp(argv[i], "--test-refresh")) test_refresh = true;
        else if (!std::strcmp(argv[i], "--bench-spmv")) bench_spmv = true;
        else if (!std::strcmp(argv[i], "--beta") && i + 1 < argc) beta = std::strtod(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--mu-max") && i + 1 < argc) mu_max = std::strtod(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--coarsest") && i + 1 < argc) coarsest_max = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fuse") && i + 1 < argc) fuse_thresh = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int mem_clock_khz = 0, mem_bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    double peak_bw_gbs = 2.0 * mem_clock_khz * (mem_bus_bits / 8.0) / 1e6;

    CsrSystem sys;
    std::string label;
    if (!mat_path.empty()) {
        sys = load_binary_csr(mat_path);
        label = mat_path;
    } else if (gen_nx > 0 && gen_ny > 0) {
        sys = generate_standard_dw_matrix(gen_nx, gen_ny);
        label = "std_dw_" + std::to_string(gen_nx) + "x" + std::to_string(gen_ny);
    } else {
        std::fprintf(stderr, "Specify --matrix <path> or --gen-std <nx> <ny>\n");
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<HostLevel> host_levels = build_agmg_hierarchy(sys, beta, mu_max, coarsest_max);
    auto t1 = std::chrono::steady_clock::now();
    double setup_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    double total_nnz = 0.0, total_n = 0.0;
    for (const auto& hl : host_levels) { total_nnz += hl.A.nnz; total_n += hl.A.n; }
    double c_op = total_nnz / host_levels[0].A.nnz;
    double c_grid = total_n / host_levels[0].A.n;

    size_t free_before = 0, total_vram = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

    auto tu0 = std::chrono::steady_clock::now();
    GpuAgmgSolver solver;
    solver.upload(host_levels, smoother, kmask, omega_c, prec, krylov, use_graph, fuse_thresh);
    auto tu1 = std::chrono::steady_clock::now();
    double upload_ms = std::chrono::duration<double, std::milli>(tu1 - tu0).count();

    size_t free_after = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    double vram_mb = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);

    std::printf("================================================================\n");
    std::printf("Device: %s (SM %d.%d, %.0f GB/s peak)\n", prop.name, prop.major, prop.minor, peak_bw_gbs);
    std::printf("Matrix: %s | N=%d, nnz=%d (%.2f/row)\n", label.c_str(), sys.n, sys.nnz, double(sys.nnz) / sys.n);
    std::printf("Config: cycle=%s(0x%x,oc=%.2f) | %s | %s | %s | graph=%d | fuse<=%d(L%d..L%d) | tol=%.1e\n",
                kmask_explicit ? "custom" : cycle_str.c_str(), kmask, omega_c,
                smoother_name(smoother), prec_name(prec), krylov_name(krylov),
                use_graph ? 1 : 0, fuse_thresh, solver.fuse_start_level, solver.num_levels - 1, tol);
    std::printf("Setup:  host=%.2f ms, upload+chol+graph=%.2f ms | levels=%d | C_op=%.3f | C_grid=%.3f | VRAM=%.1f MiB\n",
                setup_ms, upload_ms, solver.num_levels, c_op, c_grid, vram_mb);
    for (int l = 0; l < solver.num_levels; ++l) {
        std::printf("  L%d: n=%7d, nnz=%8d (%.2f/row)%s%s\n",
                    l, host_levels[l].A.n, host_levels[l].A.nnz,
                    double(host_levels[l].A.nnz) / host_levels[l].A.n,
                    (l >= 1 && l < solver.num_levels - 1 && (kmask & (1u << l))) ? " [K]" : "",
                    (l >= solver.fuse_start_level) ? " [SB]" : "");
    }

    if (bench_spmv) {
        int n = sys.n, blk = 256, grd = (n + blk - 1) / blk;
        CUDA_CHECK(cudaMemcpy(solver.d_b, sys.rhs.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        for (int w = 0; w < 10; ++w) {
            csr_spmv_f64_kernel<<<grd, blk, 0, solver.stream>>>(
                n, solver.levels[0].d_row_ptr, solver.levels[0].d_col_idx, solver.levels[0].d_val,
                solver.d_b, solver.d_w);
        }
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaStreamSynchronize(solver.stream));
        CUDA_CHECK(cudaEventRecord(e0, solver.stream));
        for (int r = 0; r < 100; ++r) {
            csr_spmv_f64_kernel<<<grd, blk, 0, solver.stream>>>(
                n, solver.levels[0].d_row_ptr, solver.levels[0].d_col_idx, solver.levels[0].d_val,
                solver.d_b, solver.d_w);
        }
        CUDA_CHECK(cudaEventRecord(e1, solver.stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms100 = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms100, e0, e1));
        double spmv_ms = ms100 / 100.0;
        double bw = ((12.0 * sys.nnz + 20.0 * sys.n) / (spmv_ms * 1e-3)) / 1e9;
        std::printf("Custom FP64 SpMV: %.3f ms/call (%.1f GB/s = %.1f%% peak)\n",
                    spmv_ms, bw, 100.0 * bw / peak_bw_gbs);

        // Also benchmark custom FP32 SpMV roofline
        float *d_vf32, *d_xf32, *d_yf32;
        CUDA_CHECK(cudaMalloc(&d_vf32, sys.nnz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xf32, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yf32, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_vf32, 0, sys.nnz * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_xf32, 0, n * sizeof(float)));
        for (int w = 0; w < 10; ++w) {
            csr_spmv_f32_kernel<<<grd, blk, 0, solver.stream>>>(
                n, solver.levels[0].d_row_ptr, solver.levels[0].d_col_idx, d_vf32, d_xf32, d_yf32);
        }
        CUDA_CHECK(cudaStreamSynchronize(solver.stream));
        CUDA_CHECK(cudaEventRecord(e0, solver.stream));
        for (int r = 0; r < 100; ++r) {
            csr_spmv_f32_kernel<<<grd, blk, 0, solver.stream>>>(
                n, solver.levels[0].d_row_ptr, solver.levels[0].d_col_idx, d_vf32, d_xf32, d_yf32);
        }
        CUDA_CHECK(cudaEventRecord(e1, solver.stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaEventElapsedTime(&ms100, e0, e1));
        double spmv32_ms = ms100 / 100.0;
        double bw32 = ((8.0 * sys.nnz + 12.0 * sys.n) / (spmv32_ms * 1e-3)) / 1e9;
        std::printf("Custom FP32 SpMV: %.3f ms/call (%.1f GB/s = %.1f%% peak)\n",
                    spmv32_ms, bw32, 100.0 * bw32 / peak_bw_gbs);
        CUDA_CHECK(cudaFree(d_vf32)); CUDA_CHECK(cudaFree(d_xf32)); CUDA_CHECK(cudaFree(d_yf32));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    }

    // Isolated preconditioner cycle time
    CUDA_CHECK(cudaMemcpy(solver.d_r, sys.rhs.data(), sys.n * sizeof(double), cudaMemcpyHostToDevice));
    float precond_ms = solver.bench_precond_ms(20);

    std::vector<double> x_sol_cold;
    auto warmup_res = solver.solve(sys.rhs, nullptr, sys.x_true, sys.cell_area,
                                   host_levels[0].A, tol, max_iters, &x_sol_cold);
    std::vector<float> times;
    GpuAgmgSolver::SolveResult last_res = warmup_res;
    for (int r = 0; r < runs; ++r) {
        last_res = solver.solve(sys.rhs, nullptr, sys.x_true, sys.cell_area,
                                host_levels[0].A, tol, max_iters);
        times.push_back(last_res.solve_ms);
    }
    std::sort(times.begin(), times.end());
    float med_ms = times[times.size() / 2];
    float min_ms = times.front();

    std::printf("SOLVE (Cold x0=0): status=%s | iters=%d | med=%.2f ms (min=%.2f ms, %.3f ms/iter, precond=%.3f ms)\n",
                last_res.converged ? "CONVERGED" : "MAX_ITERS",
                last_res.iters, med_ms, min_ms, med_ms / std::max(1, last_res.iters), precond_ms);
    std::printf("  Accuracy: true ||r||/||b||=%.3e | max|r/Aii|=%.3e ft | max|r/D|=%.3e ft | max|dx-dx*|=%.3e ft | L2(dx)=%.3e ft\n",
                last_res.true_rel_res, last_res.max_jac_err_ft, last_res.max_depth_err_ft,
                last_res.max_dx_err_ft, last_res.l2_dx_err_ft);

    if (test_refresh) {
        HostCsr A0_next = host_levels[0].A;
        std::vector<double> cell_area_next = sys.cell_area;
        for (int i = 0; i < sys.n; ++i) {
            double dd = sys.diag_next[i] - A0_next.diag[i];
            A0_next.val[A0_next.diag_pos[i]] = sys.diag_next[i];
            A0_next.diag[i] = sys.diag_next[i];
            cell_area_next[i] += dd;
        }
        std::vector<double> x_true_next = sys.x_true;
        std::mt19937_64 rng(999);
        std::normal_distribution<double> nd(0.0, 0.005);
        for (int i = 0; i < sys.n; ++i) {
            if (sys.diag_next[i] != host_levels[0].A.diag[i]) x_true_next[i] += nd(rng);
        }
        std::vector<double> rhs_next(sys.n, 0.0);
        for (int i = 0; i < sys.n; ++i) {
            double s = 0.0;
            for (int k = A0_next.row_ptr[i]; k < A0_next.row_ptr[i + 1]; ++k) {
                s += A0_next.val[k] * x_true_next[A0_next.col_idx[k]];
            }
            rhs_next[i] = s;
        }

        float refresh_ms = solver.refresh_diagonals_gpu(sys.diag_next);
        std::vector<float> t_cold_ref, t_warm_ref;
        GpuAgmgSolver::SolveResult res_cold_ref, res_warm_ref;
        for (int r = 0; r < runs; ++r) {
            res_cold_ref = solver.solve(rhs_next, nullptr, x_true_next, cell_area_next, A0_next, tol, max_iters);
            t_cold_ref.push_back(res_cold_ref.solve_ms);
        }
        for (int r = 0; r < runs; ++r) {
            res_warm_ref = solver.solve(rhs_next, &x_sol_cold, x_true_next, cell_area_next, A0_next, tol, max_iters);
            t_warm_ref.push_back(res_warm_ref.solve_ms);
        }
        std::sort(t_cold_ref.begin(), t_cold_ref.end());
        std::sort(t_warm_ref.begin(), t_warm_ref.end());
        std::printf("GPU DIAG-REFRESH: %.3f ms (zero rebuild, O(N) VRAM + coarsest GPU Cholesky)\n", refresh_ms);
        std::printf("  Refreshed Cold: status=%s | iters=%d | med=%.2f ms | true ||r||/||b||=%.3e | max|dx-dx*|=%.3e ft\n",
                    res_cold_ref.converged ? "CONVERGED" : "MAX_ITERS",
                    res_cold_ref.iters, t_cold_ref[t_cold_ref.size() / 2],
                    res_cold_ref.true_rel_res, res_cold_ref.max_dx_err_ft);
        std::printf("  Refreshed Warm: status=%s | iters=%d | med=%.2f ms | true ||r||/||b||=%.3e | max|dx-dx*|=%.3e ft\n",
                    res_warm_ref.converged ? "CONVERGED" : "MAX_ITERS",
                    res_warm_ref.iters, t_warm_ref[t_warm_ref.size() / 2],
                    res_warm_ref.true_rel_res, res_warm_ref.max_dx_err_ft);
    }

    return 0;
}
