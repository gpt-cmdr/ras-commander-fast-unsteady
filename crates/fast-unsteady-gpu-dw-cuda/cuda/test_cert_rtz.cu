// MIT License — unit tests for the RTZ Q0.16 smoother quantization and the certified-stop
// bounds of `agmg_plugin.cu` (built by build_plugin.sh as `test_cert_rtz`).
//
// The strict path is opt-in (FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1). The first test checks what the
// switch selects, off and on, through a real solve; it then stays on.
//
// The plugin source is included so the tests drive the exact device kernels the solver runs:
//   1. RTZ: the multiply-and-correct floor `q16_mag_rtz` (device, one reciprocal per row) equals
//      the host `q16_mag_exact_host` and an independent __ddiv_rd reference on the 2x2
//      counterexample (a11 = 5, a12 = -(3.75 - 2^-51): 49151, where multiplying by a rounded
//      1 / a11 stores 49152), on a random batch with exact quotient boundaries, and on an
//      adversarial batch (near-integer quotients, extreme exponents, m >= d, m > 2^900).
//      Times the refresh kernel against the earlier per-entry __ddiv_rd rebuild.
//   2. Dry-cell exactness: a dry cell (row sum 0) coupled to a wet one, with nonnegative
//      residuals, has max |e| equal to the Schur-Collatz bound (ratio 1 to 1e-12), where the
//      row-sum bound is unbounded and the legacy floor under-estimates.
//   3. A row with no margin is never certified, also with no residual (3-cell counterexample).
//   4. Soundness: random sparse M-matrices with dry, sliver and wet rows across conductance
//      scales 1 .. 1e9: the Schur-Collatz bound is never below max |e| of a dense FP64 solve;
//      reports the median tightness and how often the legacy floor fell below max |e|.
//   4. Enclosure check: independently refuses a no-margin 3-cell system with an
//      error of 1.8e9 ft; never accepts a solution of random systems whose error reaches the
//      tolerance; and passes, counted, in solves that run through `solve_device`.

#include "agmg_plugin.cu"
#include "step_audit.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

// `mode` 0: the solver's multiply-and-correct floor (`q16_mag_rtz` with the per-row reciprocal
// 1 / d, as the rebuild kernels call it); 1: the independent directed-rounding reference
// floor(__ddiv_rd(m, d) * 2^16) clamped to [0, 65535] (the earlier device form, kept as the oracle).
__global__ void q16_rd_batch_kernel(int n, const double* m, const double* d, double* out, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mode == 0) {
        out[i] = q16_mag_rtz(m[i], d[i], 1.0 / d[i]);
        return;
    }
    const double mi = m[i], di = d[i];
    if (!(di > 1e-300) || !(mi > 0.0)) {
        out[i] = 0.0;
        return;
    }
    double mag = floor(__ddiv_rd(mi, di) * 65536.0);
    if (!(mag >= 0.0)) mag = 0.0;
    if (mag > 65535.0) mag = 65535.0;
    out[i] = mag;
}

std::vector<double> device_q16(const std::vector<double>& m, const std::vector<double>& d, int mode = 0) {
    const int n = static_cast<int>(m.size());
    double *dm = nullptr, *dd = nullptr, *dout = nullptr;
    T_CUDA(cudaMalloc(&dm, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dd, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dout, n * sizeof(double)));
    T_CUDA(cudaMemcpy(dm, m.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dd, d.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    q16_rd_batch_kernel<<<(n + 255) / 256, 256>>>(n, dm, dd, dout, mode);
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
    const std::vector<double> ref = device_q16({m0}, {d0}, 1);
    const double host = q16_mag_exact_host(m0, d0);
    const bool ok0 = dev[0] == 49151.0 && host == 49151.0 && ref[0] == 49151.0;
    std::printf("  [%s] RTZ 2x2 counterexample: device multiply-and-correct=%.0f __ddiv_rd=%.0f "
                "host exact=%.0f (reciprocal multiply stored %.0f)\n",
                ok0 ? "PASS" : "FAIL", dev[0], ref[0], host, legacy);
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
    const std::vector<double> oracle = device_q16(m, d, 1);
    size_t mismatch = 0, oracle_mismatch = 0, legacy_over = 0;
    for (size_t i = 0; i < m.size(); ++i) {
        const double want = q16_mag_exact_host(m[i], d[i]);
        if (got[i] != want) ++mismatch;
        if (got[i] != oracle[i]) ++oracle_mismatch;
        double lg = std::floor(m[i] * (1.0 / d[i]) * 65536.0);
        lg = std::min(std::max(lg, 0.0), 65535.0);
        if (lg > want) ++legacy_over;
    }
    std::printf("  [%s] RTZ batch: %zu of %zu device values differ from the host exact floor, "
                "%zu from the __ddiv_rd reference (reciprocal multiply rounded up %zu)\n",
                (mismatch == 0 && oracle_mismatch == 0) ? "PASS" : "FAIL", mismatch, m.size(),
                oracle_mismatch, legacy_over);
    if (mismatch != 0 || oracle_mismatch != 0) ++fails;

    // Adversarial batch: the full exponent range of d (1e-299 .. 1e299), weights above 1
    // (clamp), subnormal and zero magnitudes, quotients one ulp around 65535/65536 and 65536,
    // and non-finite inputs.
    // The host floor is checked against the oracle too: the earlier host twin returned 65535 once
    // 65536 m overflowed (m > 2.7e303) even where m / d was far below 1.
    std::vector<double> m2, d2;
    for (int t = 0; t < 120000; ++t) {
        double dd = std::ldexp(0.5 + u01(rng), static_cast<int>(u01(rng) * 1980.0) - 990);
        const int kind = t % 6;
        double mm;
        if (kind == 0) mm = dd * u01(rng) * 4.0;                       // up to w = 4 (clamped)
        else if (kind == 1) mm = std::nextafter(dd * (65535.0 / 65536.0), (t & 8) ? 0.0 : 1e300);
        else if (kind == 2) mm = std::nextafter(dd, (t & 8) ? 0.0 : 1e300);
        else if (kind == 3) mm = std::ldexp(u01(rng), -1060);           // subnormal magnitude
        else if (kind == 4) mm = dd * std::ldexp(u01(rng), -(static_cast<int>(u01(rng) * 30.0)));
        else {
            // magnitudes beyond 2^900, where 65536 m overflows unless both are rescaled
            dd = std::ldexp(0.5 + u01(rng), 900 + static_cast<int>(u01(rng) * 124.0));
            mm = dd * u01(rng);
        }
        m2.push_back(mm);
        d2.push_back(dd);
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double specials[][2] = {{0.0, 1.0}, {1.0, 0.0}, {1.0, 1e-300}, {1.0, 2e-300}, {1.0, inf},
                                  {inf, 1.0}, {nan, 1.0}, {1.0, nan}, {-1.0, 1.0}, {1e308, 1e-10},
                                  {1e-310, 1e300}, {1.7e308, 1.7e308}, {DBL_MAX, DBL_MAX},
                                  {DBL_MAX, 1.0}, {1e-300, DBL_MAX}, {inf, inf},
                                  {2.8e303, 1.7e308}, {1e300, 1e308}, {0x1p901, 0x1p902},
                                  {0x1.fffffffffffffp899, 0x1p900}, {5.0 * 0x1p950, 0x1p953}};
    for (const auto& s : specials) {
        m2.push_back(s[0]);
        d2.push_back(s[1]);
    }
    const std::vector<double> got2 = device_q16(m2, d2);
    const std::vector<double> ora2 = device_q16(m2, d2, 1);
    size_t mm2 = 0, om2 = 0;
    for (size_t i = 0; i < m2.size(); ++i) {
        if (got2[i] != q16_mag_exact_host(m2[i], d2[i])) ++mm2;
        if (got2[i] != ora2[i]) {
            ++om2;
            if (om2 <= 5) {
                std::fprintf(stderr, "    adversarial %zu: m=%a d=%a got %.0f ref %.0f\n", i, m2[i],
                             d2[i], got2[i], ora2[i]);
            }
        }
    }
    std::printf("  [%s] RTZ adversarial: %zu of %zu device values differ from the host exact "
                "floor, %zu from the __ddiv_rd reference\n",
                (mm2 == 0 && om2 == 0) ? "PASS" : "FAIL", mm2, m2.size(), om2);
    if (mm2 != 0 || om2 != 0) ++fails;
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

double inv_s_like_engine(double s, double d, int row_nnz);

// `solves` device solves in the enclosure mode: each must converge, pass the check and be counted, and
// lie within the tolerance of a second solve to a tolerance 1e4 times tighter.
bool solve_with_enclosure(FuGpuAgmgHandle* h, int n, const std::vector<double>& shift,
                          const std::vector<double>& diag, const std::vector<int32_t>& rp,
                          const std::vector<double>& val, int solves) {
    using namespace fu_agmg_internal;
    const double tol = 1e-6;
    std::vector<double> inv(n), b(n), x(n), y(n);
    for (int i = 0; i < n; ++i) inv[i] = inv_s_like_engine(shift[i], diag[i], 5);
    double *dinv, *drhs, *dval;
    uint8_t* dcand;
    T_CUDA(cudaMalloc(&dinv, n * sizeof(double)));
    T_CUDA(cudaMalloc(&drhs, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dval, val.size() * sizeof(double)));
    T_CUDA(cudaMalloc(&dcand, n));
    T_CUDA(cudaMemcpy(dinv, inv.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dval, val.data(), val.size() * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemset(dcand, 0, n));
    bool ok = static_cast<int>(rp.size()) == n + 1 &&
              set_certified_stop_mode(h, FU_CERT_ENCLOSURE, dcand, n) == FU_GPU_AGMG_OK;
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double worst = 0.0;
    for (int t = 0; ok && t < solves; ++t) {
        for (double& v : b) v = u01(rng) - 0.5;
        T_CUDA(cudaMemcpy(drhs, b.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        for (int pass = 0; ok && pass < 2; ++pass) {
            int32_t kind = 3, iters = 0, used_k = 0;
            bool converged = false;
            double ms = 0.0, extra = 0.0;
            ok = set_certified_stop(h, dinv, pass == 0 ? tol : 1e-4 * tol) == FU_GPU_AGMG_OK &&
                 solve_device(h, drhs, dval, nullptr, 1.0, kind, iters, used_k, converged, ms, extra) ==
                     FU_GPU_AGMG_OK && converged;
            T_CUDA(cudaMemcpy(pass == 0 ? x.data() : y.data(), get_solution_device_ptr(h),
                              n * sizeof(double), cudaMemcpyDeviceToHost));
        }
        for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(x[i] - y[i]));
    }
    const EnclosureStats s = enclosure_stats(h);
    FuGpuDwSolverStats p{};
    policy_stats(h, &p);
    ok = ok && s.shown == 2ULL * solves && s.not_shown == 0 && worst < tol * (1.0 + 1e-3) &&
         p.cert_mode == FU_GPU_DW_CERT_ENCLOSURE;
    std::printf("  [%s] enclosure in solve_device: %llu shown, %llu not shown, %llu extra iterations; "
                "largest change under a tighter solve %.3g ft of %.0e\n", ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(s.shown), static_cast<unsigned long long>(s.not_shown),
                static_cast<unsigned long long>(s.extra_iters), worst, tol);
    set_certified_stop(h, nullptr, 0.0);
    cudaFree(dinv); cudaFree(drhs); cudaFree(dval); cudaFree(dcand);
    return ok;
}

// Solve one system through the C ABI under the current environment and compare every stored
// level-0 smoother weight with the exact floor. `over` counts weights above it. Returns false
// when the solve itself fails or no Q0.16 level was built.
bool solve_and_check_weights(bool want_strict, size_t& differ, size_t& over, size_t& total,
                             int enclosure_solves = 0) {
    // A shuffled-conductance grid Laplacian plus a positive shift, upper CSR.
    const int nx = 160, ny = 160, n = nx * ny;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> diag(n);
    for (double& d : diag) d = 0.05 + u01(rng);
    const std::vector<double> shift = diag; // the row sums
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
    if (ok && enclosure_solves > 0) ok = solve_with_enclosure(h, n, shift, diag, rp, val, enclosure_solves);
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

// Refresh-kernel cost: the earlier per-entry `__ddiv_rd` Q0.16 rebuild against the
// multiply-and-correct one (`build_q16_m_kernel`), on a 2M-row M-matrix with 6 off-diagonals
// per row; the outputs must be identical.
__global__ void legacy_build_q16_m_kernel(int n, const int32_t* __restrict__ row_ptr,
                                          const int32_t* __restrict__ col_idx,
                                          const double* __restrict__ val,
                                          const double* __restrict__ diag,
                                          uint16_t* __restrict__ val_q16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double di = diag[i];
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        double mag = 0.0;
        const double m = -val[k];
        if (col_idx[k] != i && di > 1e-300 && m > 0.0) {
            mag = floor(__ddiv_rd(m, di) * 65536.0);
            if (!(mag >= 0.0)) mag = 0.0;
            if (mag > 65535.0) mag = 65535.0;
        }
        val_q16[k] = static_cast<uint16_t>(mag);
    }
}

// The reciprocal-multiply rebuild floor(m * (1 / d) * 2^16) (not RTZ: it can store one step
// above the exact floor), timed for comparison only.
__global__ void recip_build_q16_m_kernel(int n, const int32_t* __restrict__ row_ptr,
                                         const int32_t* __restrict__ col_idx,
                                         const double* __restrict__ val,
                                         const double* __restrict__ diag,
                                         uint16_t* __restrict__ val_q16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double di = diag[i];
    const double inv = 1.0 / di;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        double mag = 0.0;
        const double m = -val[k];
        if (col_idx[k] != i && di > 1e-300 && m > 0.0) {
            mag = floor(m * inv * 65536.0);
            if (!(mag >= 0.0)) mag = 0.0;
            if (mag > 65535.0) mag = 65535.0;
        }
        val_q16[k] = static_cast<uint16_t>(mag);
    }
}

int test_refresh_cost() {
    const int nx = 1414, n = nx * nx;
    std::mt19937_64 rng(77);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> rp(1, 0), ci;
    std::vector<double> val, diag(n);
    for (int i = 0; i < n; ++i) {
        const int x = i % nx;
        const int nb[6] = {i - nx, i - 1, i + 1, i + nx, i - 2 * nx, i + 2 * nx};
        double s = 0.0;
        std::vector<std::pair<int, double>> row;
        for (int t = 0; t < 6; ++t) {
            const int j = nb[t];
            if (j < 0 || j >= n || (t == 1 && x == 0) || (t == 2 && x == nx - 1)) continue;
            const double c = 0.05 + u01(rng);
            row.push_back({j, -c});
            s += c;
        }
        diag[i] = s + u01(rng);
        row.push_back({i, diag[i]});
        std::sort(row.begin(), row.end());
        for (auto& kv : row) {
            ci.push_back(kv.first);
            val.push_back(kv.second);
        }
        rp.push_back(static_cast<int32_t>(ci.size()));
    }
    const int nnz = static_cast<int>(ci.size());
    int32_t *drp, *dci;
    double *dval, *ddiag;
    uint16_t *dq_new, *dq_old;
    T_CUDA(cudaMalloc(&drp, (n + 1) * sizeof(int32_t)));
    T_CUDA(cudaMalloc(&dci, nnz * sizeof(int32_t)));
    T_CUDA(cudaMalloc(&dval, nnz * sizeof(double)));
    T_CUDA(cudaMalloc(&ddiag, n * sizeof(double)));
    T_CUDA(cudaMalloc(&dq_new, nnz * sizeof(uint16_t)));
    T_CUDA(cudaMalloc(&dq_old, nnz * sizeof(uint16_t)));
    T_CUDA(cudaMemcpy(drp, rp.data(), (n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dci, ci.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(dval, val.data(), nnz * sizeof(double), cudaMemcpyHostToDevice));
    T_CUDA(cudaMemcpy(ddiag, diag.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    // The solver kernel's Jacobi reciprocals (read by its default path only; `exact` is on here).
    std::vector<double> inv(n);
    for (int i = 0; i < n; ++i) inv[i] = 1.0 / diag[i];
    double* dinv = nullptr;
    T_CUDA(cudaMalloc(&dinv, n * sizeof(double)));
    T_CUDA(cudaMemcpy(dinv, inv.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    cudaEvent_t a, b;
    T_CUDA(cudaEventCreate(&a));
    T_CUDA(cudaEventCreate(&b));
    const int g = (n + 255) / 256, reps = 20;
    float ms_old = 0.0f, ms_new = 0.0f, ms_rcp = 0.0f;
    uint16_t* dq_rcp = nullptr;
    T_CUDA(cudaMalloc(&dq_rcp, nnz * sizeof(uint16_t)));
    for (int pass = 0; pass < 2; ++pass) { // pass 0 warms up
        T_CUDA(cudaEventRecord(a));
        for (int r = 0; r < reps; ++r) recip_build_q16_m_kernel<<<g, 256>>>(n, drp, dci, dval, ddiag, dq_rcp);
        T_CUDA(cudaEventRecord(b));
        T_CUDA(cudaEventSynchronize(b));
        T_CUDA(cudaEventElapsedTime(&ms_rcp, a, b));
        T_CUDA(cudaEventRecord(a));
        for (int r = 0; r < reps; ++r) legacy_build_q16_m_kernel<<<g, 256>>>(n, drp, dci, dval, ddiag, dq_old);
        T_CUDA(cudaEventRecord(b));
        T_CUDA(cudaEventSynchronize(b));
        T_CUDA(cudaEventElapsedTime(&ms_old, a, b));
        T_CUDA(cudaEventRecord(a));
        for (int r = 0; r < reps; ++r) build_q16_m_kernel<<<g, 256>>>(n, drp, dci, dval, ddiag, dinv, true, dq_new, nullptr);
        T_CUDA(cudaEventRecord(b));
        T_CUDA(cudaEventSynchronize(b));
        T_CUDA(cudaEventElapsedTime(&ms_new, a, b));
    }
    T_CUDA(cudaGetLastError());
    std::vector<uint16_t> qn(nnz), qo(nnz);
    T_CUDA(cudaMemcpy(qn.data(), dq_new, nnz * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    T_CUDA(cudaMemcpy(qo.data(), dq_old, nnz * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::vector<uint16_t> qr(nnz);
    T_CUDA(cudaMemcpy(qr.data(), dq_rcp, nnz * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    size_t diff = 0, rcp_over = 0;
    for (int k = 0; k < nnz; ++k) {
        diff += (qn[k] != qo[k]) ? 1 : 0;
        rcp_over += (qr[k] > qo[k]) ? 1 : 0;
    }
    std::printf("  [%s] refresh kernel, %d rows / %d nonzeros: __ddiv_rd %.3f ms, "
                "multiply-and-correct %.3f ms (%.2fx), reciprocal multiply %.3f ms (%zu values "
                "above the exact floor); %zu values differ\n",
                diff == 0 ? "PASS" : "FAIL", n, nnz, ms_old / reps, ms_new / reps,
                (ms_new > 0.0f) ? ms_old / ms_new : 0.0, ms_rcp / reps, rcp_over, diff);
    cudaFree(dq_rcp);
    cudaFree(dinv);
    cudaFree(drp); cudaFree(dci); cudaFree(dval); cudaFree(ddiag); cudaFree(dq_new); cudaFree(dq_old);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return diff == 0 ? 0 : 1;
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

int test_zero_margin_rejection() {
    // Rows 0 and 1 have no margin and cannot both be in S. Row 1 receives
    // zero residual from row 0. Its zero numerator does not certify the solve.
    const auto c = assemble(3, {{0,1}, {1,2}}, {1.0, 1.0}, {0.0, 0.0, 2.0},
                            {1.0, 1.0, 1.0}, {0.0, 0.0, 1e-8});
    const auto b = run_cert_kernels(c);
    const bool ok = b.schur >= 1e307 && b.row_sum >= 1e307;
    std::printf("  [%s] reject zero-residual complement without margin\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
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

// Two touching dry rows with a zero residual beside a wet one. Only one of them can be in S, and
// the other has no margin: neither bound may be finite, although every residual term there is zero.
int test_no_margin_zero_residual() {
    const double c01 = 1.5, c12 = 1e-17, s2 = 3.0, r2 = 1e-3;
    CertCase c = assemble(3, {{0, 1}, {1, 2}}, {c01, c12}, {0.0, 0.0, s2}, {100.0, 100.0, 10.0},
                          {0.0, 0.0, r2});
    int bad = 0;
    // The stored diagonals as assembled, and one rounding step to either side of the coupling.
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 2; ++i) {
            const double d = (k == 0) ? c01 : std::nextafter(c01, ((k == 1) == (i == 0)) ? 2.0 : 1.0);
            c.diag[i] = d;
            for (int p = c.rp[i]; p < c.rp[i + 1]; ++p) {
                if (c.ci[p] == i) c.val[p] = d;
            }
        }
        const CertResult b = run_cert_kernels(c);
        if (!(b.schur >= 1e307) || !(b.row_sum >= 1e307)) {
            ++bad;
            std::fprintf(stderr, "    case %d: schur-collatz %.3e, row-sum %.3e\n", k, b.schur, b.row_sum);
        }
    }
    std::printf("  [%s] rows without margin at a zero residual give no bound\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}

// A chain of three cells with conductances 1 and 2^-54 and row sums 0, 0, 1. FP64 absorbs the
// small conductance in the diagonal of cell 1, so the row sum of the stored matrix is -2^-54
// there and its solution for r = (0, 0, 1e-7) is e = (-1.8e9, -1.8e9, 0). Cell 0 is the sliver
// set; cell 1 is in the complement with no margin, no residual and no transfer. Accepting it
// certified 1e-7 ft.
int test_no_margin_row() {
    const double eps = std::ldexp(1.0, -54);
    const CertCase c =
        assemble(3, {{0, 1}, {1, 2}}, {1.0, eps}, {0.0, 0.0, 1.0}, {1.0, 1.0, 1.0}, {0.0, 0.0, 1e-7});
    const bool absorbed = c.diag[1] == 1.0 && c.diag[2] == 1.0;
    const CertResult b = run_cert_kernels(c);
    const double e_max = dense_max_err(c);
    const double exact = 1e-7 / eps;
    const bool ok = absorbed && std::fabs(e_max - exact) <= 1e-12 * exact && b.schur >= 1e307 && b.row_sum >= 1e307;
    std::printf("  [%s] row with no margin and no residual: max|e|=%.6g, schur-collatz=%.3g, row-sum=%.3g "
                "(both must be unbounded)\n",
                ok ? "PASS" : "FAIL", e_max, b.schur, b.row_sum);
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

// The two kernels of the enclosure check after the Schur-Collatz stop's, as `check_enclosure` runs them.
// Returns the rows not shown; `schur` gets the Schur-Collatz bound for the residual `c.r`.
unsigned int run_enclosure(const CertCase& c, const std::vector<double>& rhs, const std::vector<double>& x,
                           double tol, double& schur) {
    const int n = c.n, grd = (n + 255) / 256;
    std::vector<double> inv(n);
    std::vector<uint8_t> cand(n);
    for (int i = 0; i < n; ++i) {
        inv[i] = inv_s_like_engine(c.row_sum[i], c.diag[i], c.rp[i + 1] - c.rp[i]);
        cand[i] = (c.row_sum[i] < 0.1 * c.area[i] && c.diag[i] > 0.0) ? 1u : 0u;
    }
    std::vector<void*> owned;
    auto up = [&](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        T* p = nullptr;
        T_CUDA(cudaMalloc(&p, v.size() * sizeof(T)));
        T_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        owned.push_back(p);
        return p;
    };
    const auto rp = up(c.rp), ci = up(c.ci);
    const auto val = up(c.val), diag = up(c.diag), dinv = up(inv), r = up(c.r), b = up(rhs), dx = up(x);
    const auto part = up(std::vector<double>(2 * grd)), out = up(std::vector<double>(2));
    const auto dcand = up(cand), mask = up(cand);
    const auto count = up(std::vector<unsigned long long>(1, 0ULL));
    const auto failed = up(std::vector<unsigned int>(1, 0u));
    cert_select_indep_slivers_kernel<<<grd, 256>>>(n, rp, ci, val, diag, dinv, dcand, mask, count);
    cert_schur_collatz_partial_kernel<<<grd, 256>>>(n, rp, ci, val, diag, dinv, mask, r, part, part + grd);
    cert_schur_collatz_final_kernel<<<1, 256>>>(grd, part, part + grd, out);
    cert_enclosure_base_kernel<<<1, 256>>>(grd, part + grd, tol, out + 1);
    cert_enclosure_kernel<<<grd, 256>>>(n, rp, ci, val, diag, mask, b, dx, r, tol, out + 1, failed);
    T_CUDA(cudaGetLastError());
    unsigned int bad = 1;
    T_CUDA(cudaMemcpy(&schur, out, sizeof(double), cudaMemcpyDeviceToHost));
    T_CUDA(cudaMemcpy(&bad, failed, sizeof(bad), cudaMemcpyDeviceToHost));
    for (void* p : owned) cudaFree(p);
    return bad;
}

int test_enclosure() {
    const double tol = 1e-6;
    int fails = 0;
    // Cells 0 and 1 have no margin even though the residual of row 1 is exactly 0.
    {
        const double w = 0x1p-54;
        CertCase c;
        c.n = 3;
        c.rp = {0, 2, 5, 7};
        c.ci = {0, 1, 0, 1, 2, 1, 2};
        c.val = {1, -1, -1, 1 + w, -w, -w, 1 + w};
        c.diag = {1, 1 + w, 1 + w};
        c.row_sum = {0, 0, 1};
        c.area = {1, 1, 1};
        c.r = {0, 0, 1e-7};
        double schur = 0.0;
        const unsigned int bad = run_enclosure(c, c.r, {0, 0, 0}, tol, schur);
        // The no-margin guard now refuses this same counterexample independently
        // (see test_no_margin_row). Both safeguards must reject it.
        const bool ok = schur >= 1e307 && bad > 0;
        fails += !ok;
        std::printf("  [%s] enclosure: no-margin system with Schur-Collatz bound %.3g ft (error 1.8e9 ft) "
                    "has %u of 3 rows not shown\n", ok ? "PASS" : "FAIL", schur, bad);
    }
    std::mt19937_64 rng(1226);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int shown = 0, wrong = 0, refused = 0, stopped = 0, stopped_shown = 0;
    const int trials = 1500;
    for (int t = 0; t < trials; ++t) {
        const int nx = 3 + static_cast<int>(u01(rng) * 5.0), ny = 3 + static_cast<int>(u01(rng) * 5.0), n = nx * ny;
        const double fo = std::pow(10.0, u01(rng) * 6.0);
        std::vector<std::pair<int, int>> edges;
        std::vector<double> cond, s(n), area(n), x(n), rhs(n);
        for (int i = 0; i < n; ++i) {
            if (i % nx + 1 < nx) { edges.push_back({i, i + 1}); cond.push_back(fo * (0.05 + u01(rng))); }
            if (i + nx < n) { edges.push_back({i, i + nx}); cond.push_back(fo * (0.05 + u01(rng))); }
            area[i] = 10.0 + 990.0 * u01(rng);
            // Every other cell of the grid is wet, so slivers and dry cells never touch.
            const double kind = ((i % nx + i / nx) & 1) ? 1.0 : u01(rng);
            s[i] = kind < 0.2 ? 0.0 : kind < 0.45 ? area[i] * 1e-6 * u01(rng) : area[i] * (0.1 + u01(rng));
            x[i] = 10.0 * (u01(rng) - 0.5);
        }
        CertCase c = assemble(n, edges, cond, s, area, rhs);
        // Residuals from far below the tolerance to above it.
        const double size = tol * std::pow(10.0, 4.0 * u01(rng) - 3.0);
        for (int i = 0; i < n; ++i) {
            long double q = 0.0L;
            for (int p = c.rp[i]; p < c.rp[i + 1]; ++p) q += static_cast<long double>(c.val[p]) * x[c.ci[p]];
            rhs[i] = static_cast<double>(q + static_cast<long double>((u01(rng) - 0.5) * size * area[i]));
            c.r[i] = static_cast<double>(rhs[i] - q);
        }
        double schur = 0.0;
        const bool ok = run_enclosure(c, rhs, x, tol, schur) == 0;
        const double err = dense_max_err(c);
        if (ok) ++shown; else ++refused;
        if (ok && !(err < tol * (1.0 + 1e-9))) ++wrong;
        if (schur <= 0.99 * tol) { ++stopped; stopped_shown += ok; }
    }
    // The check may refuse a good solution (the sums carry the rounding of terms up to 1e7), but seldom.
    const bool ok = wrong == 0 && shown > trials / 10 && refused > trials / 10 && 10 * stopped_shown >= 9 * stopped;
    fails += !ok;
    std::printf("  [%s] enclosure on random systems: %d shown, %d of them wrong, %d refused; shown on %d of %d "
                "the Schur-Collatz stop accepts\n", ok ? "PASS" : "FAIL", shown, wrong, refused, stopped_shown,
                stopped);
    size_t differ = 0, over = 0, total = 0;
    if (!solve_and_check_weights(true, differ, over, total, 5)) {
        std::printf("  [FAIL] enclosure in solve_device\n");
        ++fails;
    }
    return fails;
}

struct AuditFixture {
    int count;
    __device__ double volume(int, double z) const { return z * z; }
    __device__ double outflow(int i) const { return i == 0 ? -3.0 : 2.0; }
    // A source on the last, dry cell must survive the unmasked reduction.
    __device__ double source(int i) const { return i == 512 ? 4.0 : 0.0; }
};

int test_step_balance() {
    constexpr int n = 513;
    const int blocks = fu_step::blocks(n);
    double* stage = nullptr;
    fu_step::Balance* balance = nullptr;
    fu_step::Terms* terms = nullptr;
    T_CUDA(cudaMalloc(&stage, 2 * n * sizeof(double)));
    T_CUDA(cudaMalloc(&balance, sizeof(*balance)));
    T_CUDA(cudaMalloc(&terms, blocks * sizeof(*terms)));
    T_CUDA(cudaMemset(balance, 0, sizeof(*balance)));
    std::vector<double> z(2 * n, 0);
    z[0] = 1;
    z[n] = 2;
    T_CUDA(cudaMemcpy(stage, z.data(), z.size() * sizeof(double), cudaMemcpyHostToDevice));
    for (int t = 0; t < 2; ++t) {
        fu_step::audit<<<blocks, 256>>>(AuditFixture{2}, n, stage + t * n,
            stage + (1 - t) * n, terms, balance);
        T_CUDA(cudaGetLastError());
    }
    fu_step::Balance got{};
    T_CUDA(cudaMemcpy(&got, balance, sizeof(got), cudaMemcpyDeviceToHost));
    T_CUDA(cudaFree(terms));
    T_CUDA(cudaFree(balance));
    T_CUDA(cudaFree(stage));
    // Each step takes in 3 + 4 and lets out 2; the storage goes from 1 to 4 and back.
    const bool ok = got.steps == 2 && got.arrived == 0 && got.storage == 1 && got.last == -8 &&
                    got.cumulative == -10 && got.worst == 8;
    std::printf("[%s] all-cell balance: dry sources, boundaries and counter reset\n",
                ok ? "PASS" : "FAIL");
    return !ok;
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
    fails += test_step_balance();
    fails += test_strict_switch();
    fails += test_rtz();
    fails += test_refresh_cost();
    fails += test_zero_margin_rejection();
    fails += test_dry_cell_exactness();
    fails += test_no_margin_zero_residual();
    fails += test_no_margin_row();
    fails += test_random_soundness();
    fails += test_enclosure();
    std::printf("%s (%d failing)\n", fails == 0 ? "ALL PASS" : "FAILURES", fails);
    return fails == 0 ? 0 : 1;
}
