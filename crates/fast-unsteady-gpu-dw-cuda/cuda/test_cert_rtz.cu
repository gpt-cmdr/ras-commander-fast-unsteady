// MIT License — unit tests for the RTZ Q0.16 smoother quantization and the certified-stop
// bounds of `agmg_plugin.cu` (built by build_plugin.sh as `test_cert_rtz`).
//
// The strict path is opt-in (FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1). The first test checks what the
// switch selects, off and on, through a real solve; it then stays on.
//
// The plugin source is included so the tests drive the exact device kernels the solver runs:
//   1. RTZ: `q16_mag_rd` (device, __ddiv_rd) equals the exact floor(65536 m / d) of the host
//      twin `q16_mag_exact_host` on the 2x2 counterexample (a11 = 5, a12 = -(3.75 - 2^-51):
//      49151, where multiplying by a rounded 1 / a11 stores 49152) and on a random batch with
//      exact quotient boundaries.
//   2. Dry-cell exactness: a dry cell (row sum 0) coupled to a wet one, with nonnegative
//      residuals, has max |e| equal to the Schur-Collatz bound (ratio 1 to 1e-12), where the
//      row-sum bound is unbounded and the legacy floor under-estimates.
//   3. Soundness: random sparse M-matrices with dry, sliver and wet rows across conductance
//      scales 1 .. 1e9: the Schur-Collatz bound is never below max |e| of a dense FP64 solve;
//      reports the median tightness and how often the legacy floor fell below max |e|.

#include "agmg_plugin.cu"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace cert_rtz_test {

#define T_CUDA(x)                                                                        \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),   \
                         __FILE__, __LINE__);                                            \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

__global__ void q16_rd_batch_kernel(int n, const double* m, const double* d, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q16_mag_rd(m[i], d[i]);
}

std::vector<double> device_q16(const std::vector<double>& m, const std::vector<double>& d) {
    const int n = static_cast<int>(m.size());
    double *dm = nullptr, *dd = nullptr, *dout = nullptr;
    T_CUDA(cudaMalloc(&dm, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dd, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dout, n * sizeof(double)));
    T_CUDA(cudaMemcpy(dm, m.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dd, d.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    q16_rd_batch_kernel<<<(n + 255) / 256, 256>>>(n, dm, dd, dout);
    T_CUDA(cudaGetLastError());
    std::vector<double> out(n);
    T_CUDA(cudaMemcpy(out.data(), dout, n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(dm);
    cudaFree(dd);
    cudaFree(dout);
    return out;
}

int test_rtz() {
    int fails = 0;
    // The 2x2 counterexample: m = |a12| = 3.75 - 2^-51, d = a11 = 5.
    const double d0 = 5.0;
    const double m0 = 3.75 - std::ldexp(1.0, -51);
    const double legacy = std::floor(m0 * (1.0 / d0) * 65536.0); // former reciprocal multiply
    const std::vector<double> dev = device_q16({m0}, {d0});
    const double host = q16_mag_exact_host(m0, d0);
    const bool ok0 = dev[0] == 49151.0 && host == 49151.0;
    std::printf("  [%s] RTZ 2x2 counterexample: device __ddiv_rd=%.0f host exact=%.0f "
                "(reciprocal multiply stored %.0f)\n",
                ok0 ? "PASS" : "FAIL", dev[0], host, legacy);
    if (!ok0) ++fails;

    // Random batch: diagonally dominant magnitudes (m <= d), plus quotients placed exactly on,
    // one ulp below and one ulp above a Q0.16 step boundary.
    std::mt19937_64 rng(20261219);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> kdist(1, 65535);
    std::vector<double> m, d;
    for (int t = 0; t < 200000; ++t) {
        const double dd = std::ldexp(0.5 + u01(rng), static_cast<int>(u01(rng) * 60.0) - 30);
        m.push_back(dd * u01(rng));
        d.push_back(dd);
    }
    for (int t = 0; t < 100000; ++t) {
        // d an integer below 2^36, so k d / 65536 is exact.
        const double dd = std::floor(1.0 + u01(rng) * 68719476735.0);
        const double mm = static_cast<double>(kdist(rng)) * dd / 65536.0;
        m.push_back(mm);
        d.push_back(dd);
        m.push_back(std::nextafter(mm, 0.0));
        d.push_back(dd);
        m.push_back(std::nextafter(mm, 1e300));
        d.push_back(dd);
    }
    const std::vector<double> got = device_q16(m, d);
    size_t mismatch = 0, legacy_over = 0;
    for (size_t i = 0; i < m.size(); ++i) {
        const double want = q16_mag_exact_host(m[i], d[i]);
        if (got[i] != want) ++mismatch;
        double lg = std::floor(m[i] * (1.0 / d[i]) * 65536.0);
        lg = std::min(std::max(lg, 0.0), 65535.0);
        if (lg > want) ++legacy_over;
    }
    std::printf("  [%s] RTZ batch: %zu of %zu device values differ from the exact floor "
                "(reciprocal multiply rounded up %zu)\n",
                mismatch == 0 ? "PASS" : "FAIL", mismatch, m.size(), legacy_over);
    if (mismatch != 0) ++fails;
    return fails;
}

void set_strict(const char* value) {
#ifdef _WIN32
    _putenv_s("FAST_UNSTEADY_GPU_AMG_CERT_STRICT", value ? value : "");
#else
    if (value) setenv("FAST_UNSTEADY_GPU_AMG_CERT_STRICT", value, 1);
    else unsetenv("FAST_UNSTEADY_GPU_AMG_CERT_STRICT");
#endif
}

// Solve one system through the C ABI under the current environment and compare every stored
// level-0 smoother weight with the exact floor. `over` counts weights above it. Returns false
// when the solve itself fails or no Q0.16 level was built.
bool solve_and_check_weights(bool want_strict, size_t& differ, size_t& over, size_t& total) {
    // A shuffled-conductance grid Laplacian plus a positive shift, upper CSR.
    const int nx = 160, ny = 160, n = nx * ny;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> diag(n);
    for (double& d : diag) d = 0.05 + u01(rng);
    std::vector<int32_t> rp{0}, ci;
    std::vector<double> val;
    for (int i = 0; i < n; ++i) {
        const size_t at = ci.size();
        ci.push_back(i);
        val.push_back(0.0);
        auto couple = [&](int j) {
            const double c = 0.1 + 10.0 * u01(rng);
            ci.push_back(j);
            val.push_back(-c);
            diag[i] += c;
            diag[j] += c;
        };
        if (i % nx + 1 < nx) couple(i + 1);
        if (i + nx < n) couple(i + nx);
        val[at] = diag[i]; // every coupling to a lower row is already in
        rp.push_back(static_cast<int32_t>(ci.size()));
    }
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    cfg.tol = 1e-9;
    cfg.max_iters = 1000;
    cfg.cycle_mode = FU_GPU_AGMG_CYCLE_ADAPTIVE;
    cfg.precision_mode = FU_GPU_AGMG_PREC_RTZ_Q16_V32;
    cfg.coarsest_max = 64;
    cfg.fuse_threshold = 512;
    cfg.freeze_steps = 20;
    cfg.beta = 0.25;
    cfg.mu_max = 4.0;
    FuGpuAgmgHandle* h = nullptr;
    if (fu_gpu_agmg_create(&cfg, &h) != FU_GPU_AGMG_OK) return false;
    bool ok = h->rtz_exact == want_strict;
    std::vector<double> b(n, 1.0), x(n, 0.0);
    FuGpuAgmgSolveInfo info{};
    ok = ok && fu_gpu_agmg_analyze(h, n, rp.data(), ci.data()) == FU_GPU_AGMG_OK &&
         fu_gpu_agmg_factor_solve(h, val.data(), b.data(), x.data(), &info) == FU_GPU_AGMG_OK &&
         info.converged;
    differ = over = total = 0;
    if (ok) {
        const DevLevel& L = h->levels[0];
        ok = L.d_off_packed || L.d_val_q16;
        const size_t nnz = static_cast<size_t>(L.nnz);
        std::vector<int32_t> frp(L.n + 1), fci(nnz);
        std::vector<double> fval(nnz), fdiag(L.n);
        std::vector<uint32_t> packed(nnz - L.n);
        std::vector<uint16_t> q16(nnz);
        T_CUDA(cudaMemcpy(frp.data(), L.d_row_ptr, frp.size() * 4, cudaMemcpyDeviceToHost));
        T_CUDA(cudaMemcpy(fci.data(), L.d_col_idx, nnz * 4, cudaMemcpyDeviceToHost));
        T_CUDA(cudaMemcpy(fval.data(), L.d_val, nnz * 8, cudaMemcpyDeviceToHost));
        T_CUDA(cudaMemcpy(fdiag.data(), L.d_diag, fdiag.size() * 8, cudaMemcpyDeviceToHost));
        if (L.d_off_packed) {
            T_CUDA(cudaMemcpy(packed.data(), L.d_off_packed, packed.size() * 4, cudaMemcpyDeviceToHost));
        } else if (L.d_val_q16) {
            T_CUDA(cudaMemcpy(q16.data(), L.d_val_q16, nnz * 2, cudaMemcpyDeviceToHost));
        }
        for (int i = 0; ok && i < L.n; ++i) {
            size_t p = static_cast<size_t>(frp[i] - i);
            for (int k = frp[i]; k < frp[i + 1]; ++k) {
                if (fci[k] == i) continue;
                const double got = L.d_off_packed ? static_cast<double>(packed[p++] & 0xFFFFu)
                                                  : static_cast<double>(q16[k]);
                const double want = q16_mag_exact_host(std::fabs(fval[k]), fdiag[i]);
                ++total;
                if (got != want) ++differ;
                if (got > want) ++over;
            }
        }
    }
    fu_gpu_agmg_destroy(h);
    return ok;
}

// FAST_UNSTEADY_GPU_AMG_CERT_STRICT selects the exact weights and the Schur-Collatz stop
// together; unset or 0 selects neither. Leaves the switch on for the tests that follow.
int test_strict_switch() {
    int fails = 0;
    for (const char* off : {static_cast<const char*>(nullptr), "0", "off"}) {
        set_strict(off);
        if (fu_agmg_internal::cert_strict() ||
            fu_agmg_internal::default_cert_mode() != FU_GPU_DW_CERT_LEGACY_FLOOR) {
            ++fails;
        }
    }
    size_t differ = 0, over = 0, total = 0;
    const bool solved_default = solve_and_check_weights(false, differ, over, total);
    // The reciprocal product is within one step of the exact floor.
    if (!solved_default || differ * 100 > total) ++fails;
    std::printf("  [%s] strict switch off: legacy-floor stop, %zu of %zu weights off the exact "
                "floor (%zu above)\n", fails == 0 ? "PASS" : "FAIL", differ, total, over);

    int strict_fails = 0;
    set_strict("1");
    if (!fu_agmg_internal::cert_strict() ||
        fu_agmg_internal::default_cert_mode() != FU_GPU_DW_CERT_SCHUR_COLLATZ) {
        ++strict_fails;
    }
    const bool solved_strict = solve_and_check_weights(true, differ, over, total);
    if (!solved_strict || differ != 0 || total == 0) ++strict_fails;
    std::printf("  [%s] strict switch on: schur-collatz stop, %zu of %zu weights off the exact "
                "floor\n", strict_fails == 0 ? "PASS" : "FAIL", differ, total);
    return fails + strict_fails;
}

// Symmetric sparse matrix in full CSR with explicit diagonal, plus the engine-side inputs.
struct CertCase {
    int n = 0;
    std::vector<int32_t> rp, ci;
    std::vector<double> val, diag, row_sum, area, r;
};

// Host twin of the engine's weight: 1 / (s - margin) rounded up, or -1 without margin.
double inv_s_like_engine(double s, double d, int row_nnz) {
    const double margin = (2.0 * row_nnz + 32.0) * DBL_EPSILON * std::fabs(d);
    const double s_safe = s - margin;
    if (!(s_safe > 0.0) || !std::isfinite(s_safe)) return -1.0;
    return std::nextafter(1.0 / s_safe, 1e308);
}

struct CertResult {
    double schur = 0.0, row_sum = 0.0, legacy = 0.0;
};

CertResult run_cert_kernels(const CertCase& c) {
    const int n = c.n;
    const int nnz = static_cast<int>(c.ci.size());
    std::vector<double> inv(n), legacy_w(n);
    std::vector<uint8_t> cand(n);
    for (int i = 0; i < n; ++i) {
        inv[i] = inv_s_like_engine(c.row_sum[i], c.diag[i], c.rp[i + 1] - c.rp[i]);
        cand[i] = (c.row_sum[i] < 0.1 * c.area[i] && c.diag[i] > 0.0) ? 1u : 0u;
        const double res_area = std::max(std::max(c.row_sum[i], 0.0), 0.1 * c.area[i]);
        legacy_w[i] = 1.0 / res_area;
    }
    int32_t *drp, *dci;
    double *dval, *ddiag, *dinv, *dr, *dlw, *dpart, *dout;
    uint8_t *dcand, *dmask;
    unsigned long long* dcount;
    const int grd = (n + 255) / 256;
    T_CUDA(cudaMalloc(&drp, (n + 1) * sizeof(int32_t)));
    T_CUDA(cudaMalloc(&dci, nnz * sizeof(int32_t)));
    T_CUDA(cudaMalloc(&dval, nnz * sizeof(double)));
    T_CUDA(cudaMalloc(&ddiag, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dinv, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dr, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dlw, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dpart, 2 * grd * sizeof(double)));
    T_CUDA(cudaMalloc(&dout, sizeof(double)));
    T_CUDA(cudaMalloc(&dcand, n));
    T_CUDA(cudaMalloc(&dmask, n));
    T_CUDA(cudaMalloc(&dcount, sizeof(unsigned long long)));
    T_CUDA(cudaMemset(dcount, 0, sizeof(unsigned long long)));
    T_CUDA(cudaMemcpy(drp, c.rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dci, c.ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dval, c.val.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(ddiag, c.diag.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dinv, inv.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dr, c.r.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dlw, legacy_w.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dcand, cand.data(), n, cudaMemcpyHostToDevice));

    CertResult out;
    cert_select_indep_slivers_kernel<<<grd, 256>>>(n, drp, dci, dval, ddiag, dinv, dcand, dmask, dcount);
    cert_schur_collatz_partial_kernel<<<grd, 256>>>(n, drp, dci, dval, ddiag, dinv, dmask, dr, dpart,
                                                    dpart + grd);
    cert_schur_collatz_final_kernel<<<1, 256>>>(grd, dpart, dpart + grd, dout);
    T_CUDA(cudaMemcpy(&out.schur, dout, sizeof(double), cudaMemcpyDeviceToHost));
    cert_schur_collatz_partial_kernel<<<grd, 256>>>(n, drp, dci, dval, ddiag, dinv, nullptr, dr, dpart,
                                                    dpart + grd);
    cert_schur_collatz_final_kernel<<<1, 256>>>(grd, dpart, dpart + grd, dout);
    T_CUDA(cudaMemcpy(&out.row_sum, dout, sizeof(double), cudaMemcpyDeviceToHost));
    cert_wmax_partial_kernel<<<grd, 256>>>(n, dr, dlw, dpart);
    cert_wmax_final_kernel<<<1, 256>>>(grd, dpart, dout);
    T_CUDA(cudaMemcpy(&out.legacy, dout, sizeof(double), cudaMemcpyDeviceToHost));
    T_CUDA(cudaGetLastError());

    // Independence of the selected set under negative couplings.
    std::vector<uint8_t> mask(n);
    T_CUDA(cudaMemcpy(mask.data(), dmask, n, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        for (int p = c.rp[i]; p < c.rp[i + 1]; ++p) {
            const int j = c.ci[p];
            if (j != i && c.val[p] < 0.0 && mask[j]) {
                std::fprintf(stderr, "  sliver set not independent: %d and %d\n", i, j);
                out.schur = -1.0;
            }
        }
    }
    cudaFree(drp); cudaFree(dci); cudaFree(dval); cudaFree(ddiag); cudaFree(dinv); cudaFree(dr);
    cudaFree(dlw); cudaFree(dpart); cudaFree(dout); cudaFree(dcand); cudaFree(dmask); cudaFree(dcount);
    return out;
}

// max |A^{-1} r| of the stored FP64 matrix by dense Gaussian elimination with partial pivoting
// in extended precision (the reference must be far more accurate than the 1e-9 comparison,
// also at conductance scale 1e9).
double dense_max_err(const CertCase& c) {
    const int n = c.n;
    std::vector<long double> a(static_cast<size_t>(n) * n, 0.0L), b(c.r.begin(), c.r.end());
    for (int i = 0; i < n; ++i) {
        for (int p = c.rp[i]; p < c.rp[i + 1]; ++p) a[static_cast<size_t>(i) * n + c.ci[p]] = c.val[p];
    }
    for (int k = 0; k < n; ++k) {
        int piv = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::fabs(a[static_cast<size_t>(i) * n + k]) > std::fabs(a[static_cast<size_t>(piv) * n + k])) piv = i;
        }
        if (piv != k) {
            for (int j = 0; j < n; ++j) std::swap(a[static_cast<size_t>(k) * n + j], a[static_cast<size_t>(piv) * n + j]);
            std::swap(b[k], b[piv]);
        }
        const long double akk = a[static_cast<size_t>(k) * n + k];
        for (int i = k + 1; i < n; ++i) {
            const long double f = a[static_cast<size_t>(i) * n + k] / akk;
            if (f == 0.0L) continue;
            for (int j = k; j < n; ++j) a[static_cast<size_t>(i) * n + j] -= f * a[static_cast<size_t>(k) * n + j];
            b[i] -= f * b[k];
        }
    }
    std::vector<long double> x(n, 0.0L);
    for (int i = n - 1; i >= 0; --i) {
        long double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= a[static_cast<size_t>(i) * n + j] * x[j];
        x[i] = s / a[static_cast<size_t>(i) * n + i];
    }
    long double m = 0.0L;
    for (long double v : x) m = std::max(m, std::fabs(v));
    return static_cast<double>(m);
}

// Assemble A = diag(s) + graph Laplacian(c) from an edge list.
CertCase assemble(int n, const std::vector<std::pair<int, int>>& edges, const std::vector<double>& cond,
                  const std::vector<double>& s, const std::vector<double>& area, const std::vector<double>& r) {
    std::vector<std::vector<std::pair<int, double>>> rows(n);
    std::vector<double> csum(n, 0.0);
    for (size_t e = 0; e < edges.size(); ++e) {
        const int i = edges[e].first, j = edges[e].second;
        rows[i].push_back({j, -cond[e]});
        rows[j].push_back({i, -cond[e]});
        csum[i] += cond[e];
        csum[j] += cond[e];
    }
    CertCase c;
    c.n = n;
    c.rp.push_back(0);
    for (int i = 0; i < n; ++i) {
        double d = s[i] + csum[i];
        double rs = s[i];
        if (d == 0.0) { d = area[i]; rs = area[i]; } // the engine's isolated dry-row floor
        c.diag.push_back(d);
        c.row_sum.push_back(rs);
        rows[i].push_back({i, d});
        std::sort(rows[i].begin(), rows[i].end());
        for (auto& kv : rows[i]) {
            c.ci.push_back(kv.first);
            c.val.push_back(kv.second);
        }
        c.rp.push_back(static_cast<int32_t>(c.ci.size()));
    }
    c.area = area;
    c.r = r;
    return c;
}

int test_dry_cell_exactness() {
    // Cell 0 dry (row sum 0, conductance 7 to cell 1), cell 1 wet (row sum 3), cell 2 an
    // isolated dry cell with zero diagonal (the engine floors it to its area).
    const double c01 = 7.0, s1 = 3.0, r0 = 0.25, r1 = 0.5, r2 = 1e-3;
    const CertCase c = assemble(3, {{0, 1}}, {c01}, {0.0, s1, 0.0}, {100.0, 100.0, 50.0}, {r0, r1, r2});
    const CertResult b = run_cert_kernels(c);
    const double e_max = dense_max_err(c);
    const double exact = (r0 + r1) / s1 + r0 / c01; // e_0, the largest error
    const double ratio = b.schur / e_max;
    const bool ok = std::fabs(e_max - exact) <= 1e-14 * exact && ratio >= 1.0 && ratio <= 1.0 + 1e-11 &&
                    b.row_sum >= 1e307 && b.legacy < e_max;
    std::printf("  [%s] dry-cell exactness: max|e|=%.15g schur-collatz=%.15g (ratio %.12f), "
                "row-sum=%s, legacy-floor=%.3g (%.1fx under)\n",
                ok ? "PASS" : "FAIL", e_max, b.schur, ratio, b.row_sum >= 1e307 ? "unbounded" : "finite",
                b.legacy, e_max / b.legacy);
    return ok ? 0 : 1;
}

int test_random_soundness() {
    std::mt19937_64 rng(1219);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int trials = 2000;
    int violations = 0, finite = 0, legacy_under = 0, rowsum_unbounded = 0, bad_sets = 0;
    int separated = 0, separated_finite = 0;
    std::vector<double> tight;
    for (int t = 0; t < trials; ++t) {
        // Even trials keep dry and sliver cells apart (one parity of the grid only), so the
        // whole candidate set is independent and the bound must be finite; odd trials let them
        // touch, where a dry row left outside the set makes the bound unbounded (sound).
        const bool apart = (t % 2) == 0;
        const int nx = 3 + static_cast<int>(u01(rng) * 6.0), ny = 3 + static_cast<int>(u01(rng) * 6.0);
        const int n = nx * ny;
        const double fo = std::pow(10.0, u01(rng) * 9.0); // conductance scale 1 .. 1e9
        std::vector<std::pair<int, int>> edges;
        std::vector<double> cond;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const int i = y * nx + x;
                if (x + 1 < nx) { edges.push_back({i, i + 1}); cond.push_back(fo * (0.05 + u01(rng))); }
                if (y + 1 < ny) { edges.push_back({i, i + nx}); cond.push_back(fo * (0.05 + u01(rng))); }
            }
        }
        std::vector<double> s(n), area(n), r(n);
        bool any_wet = false;
        for (int i = 0; i < n; ++i) {
            area[i] = 10.0 + 990.0 * u01(rng);
            const int x = i % nx, y = i / nx;
            const double kind = (apart && ((x + y) & 1)) ? 1.0 : u01(rng);
            if (kind < 0.2) {
                s[i] = 0.0;                                 // dry
            } else if (kind < 0.45) {
                s[i] = area[i] * 1e-6 * u01(rng);           // sliver
            } else {
                s[i] = area[i] * (0.1 + u01(rng));          // wet
                any_wet = true;
            }
            r[i] = (u01(rng) - 0.5) * area[i] * 1e-3;
        }
        if (!any_wet) s[0] = area[0];
        const CertCase c = assemble(n, edges, cond, s, area, r);
        const CertResult b = run_cert_kernels(c);
        if (b.schur < 0.0) { ++bad_sets; continue; }
        const double e_max = dense_max_err(c);
        // The dense solve carries its own rounding: allow 1e-9 relative on the comparison.
        if (b.schur < e_max * (1.0 - 1e-9)) {
            ++violations;
            if (violations <= 5) {
                std::fprintf(stderr, "    trial %d: bound %.6e < max|e| %.6e (Fo %.3e)\n", t, b.schur,
                             e_max, fo);
            }
        }
        if (b.schur < 1e307) {
            ++finite;
            if (e_max > 0.0) tight.push_back(b.schur / e_max);
        }
        if (apart) {
            ++separated;
            if (b.schur < 1e307) ++separated_finite;
        }
        if (b.row_sum >= 1e307) ++rowsum_unbounded;
        if (b.legacy < e_max) ++legacy_under;
    }
    std::sort(tight.begin(), tight.end());
    const double med = tight.empty() ? 0.0 : tight[tight.size() / 2];
    const bool ok = violations == 0 && bad_sets == 0 && separated_finite == separated;
    std::printf("  [%s] Fix 2 soundness: %d/%d violations; finite on %d/%d (separated slivers "
                "%d/%d); median tightness %.2fx; row-sum bound unbounded on %d; legacy floor "
                "below max|e| on %d (%.1f%%)\n",
                ok ? "PASS" : "FAIL", violations, trials, finite, trials, separated_finite,
                separated, med, rowsum_unbounded, legacy_under, 100.0 * legacy_under / trials);
    return ok ? 0 : 1;
}

} // namespace cert_rtz_test

int main() {
    using namespace cert_rtz_test;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::fprintf(stderr, "[FAIL] no CUDA device\n");
        return 1;
    }
    std::printf("=== RTZ Q0.16 and certified-stop bound tests ===\n");
    int fails = 0;
    fails += test_strict_switch();
    fails += test_rtz();
    fails += test_dry_cell_exactness();
    fails += test_random_soundness();
    std::printf("%s (%d failing)\n", fails == 0 ? "ALL PASS" : "FAILURES", fails);
    return fails == 0 ? 0 : 1;
}
