// MIT License — C ABI Live Verification Harness for `libfast_unsteady_gpu_agmg.{so,dll}`
//
// Tests:
//   1. `fu_gpu_agmg_probe` device metadata & bandwidth
//   2. `MemoryBudget` enforcement (FU_GPU_AGMG_ERR_BUDGET_EXCEEDED on tight cap)
//   3. Standard 2D DW matrices (100k & 500k cells): cold V-cycle PCG, O(N) GPU diag refresh,
//      exact bitwise skip, and stage accuracy `max|dx - dx*| < 1e-4 ft`
//   4. Optional `dw_500k.bin` torture matrix (kappa >= 4.89e10, 6.31e10x contrast, 10.1% dry):
//      adaptive V-cycle -> K-top2 + cheb4k3 FCG(1) escalation + GPU diag refresh + accuracy
//   5. All-dry purely diagonal matrix safeguard (no O(N^2) dense Cholesky allocation)

#include "agmg_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct UpperSystem {
    int32_t n = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> val_diag_next;
    std::vector<double> rhs;
    std::vector<double> rhs_next;
    std::vector<double> x_true;
};

static std::vector<double> upper_spmv(const UpperSystem& s, const std::vector<double>& vals,
                                      const std::vector<double>& x) {
    std::vector<double> y(s.n, 0.0);
    for (int32_t i = 0; i < s.n; ++i) {
        for (int32_t k = s.row_ptr[i]; k < s.row_ptr[i + 1]; ++k) {
            int32_t j = s.col_idx[k];
            double v = vals[k];
            y[i] += v * x[j];
            if (j != i) y[j] += v * x[i];
        }
    }
    return y;
}

static bool load_kt0b_as_upper(const std::string& path, UpperSystem& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, "KT0B", 4) != 0) return false;

    int32_t n = 0, nnz = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&nnz), sizeof(int32_t));
    std::vector<int32_t> rp(n + 1), ci(nnz);
    std::vector<double> val(nnz), rhs(n), x_true(n), diag_next(n);
    in.read(reinterpret_cast<char*>(rp.data()), (n + 1) * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(ci.data()), nnz * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(val.data()), nnz * sizeof(double));
    in.read(reinterpret_cast<char*>(rhs.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(x_true.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(diag_next.data()), n * sizeof(double));

    out.n = n;
    out.row_ptr.assign(n + 1, 0);
    out.col_idx.reserve(nnz);
    out.val.reserve(nnz);
    out.val_diag_next.reserve(nnz);
    for (int32_t i = 0; i < n; ++i) {
        double d = 0.0;
        std::vector<std::pair<int32_t, double>> upper_entries;
        for (int32_t k = rp[i]; k < rp[i + 1]; ++k) {
            int32_t j = ci[k];
            if (j == i) d = val[k];
            else if (j > i) upper_entries.push_back({j, val[k]});
        }
        std::sort(upper_entries.begin(), upper_entries.end());
        out.col_idx.push_back(i);
        out.val.push_back(d);
        out.val_diag_next.push_back(diag_next[i]);
        for (const auto& e : upper_entries) {
            out.col_idx.push_back(e.first);
            out.val.push_back(e.second);
            out.val_diag_next.push_back(e.second);
        }
        out.row_ptr[i + 1] = static_cast<int32_t>(out.col_idx.size());
    }
    out.x_true = std::move(x_true);
    out.rhs = std::move(rhs);
    out.rhs_next = upper_spmv(out, out.val_diag_next, out.x_true);
    return true;
}

static UpperSystem gen_std_dw_upper(int32_t nx, int32_t ny, uint64_t seed = 123) {
    UpperSystem s;
    int32_t n = nx * ny;
    s.n = n;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    std::vector<uint8_t> is_dry(n, 0), is_chan(n, 0);
    std::vector<double> area(n, 2500.0);
    for (int32_t y = 0; y < ny; ++y) {
        double yn = static_cast<double>(y) / ny;
        for (int32_t x = 0; x < nx; ++x) {
            double xn = static_cast<double>(x) / nx;
            int32_t id = y * nx + x;
            double chan_c = 0.50 + 0.12 * std::sin(2.0 * 3.141592653589793 * xn * 1.5);
            if (yn < 0.03 || yn > 0.97) {
                is_dry[id] = 1;
            } else if (std::fabs(yn - chan_c) < 0.03) {
                is_chan[id] = 1;
                area[id] = 1500.0 * (0.8 + 0.4 * u01(rng));
            } else {
                area[id] = 2500.0 * std::exp(0.20 * norm01(rng));
            }
        }
    }

    std::vector<double> wx(static_cast<size_t>(ny) * (nx - 1), 0.0);
    std::vector<double> wy(static_cast<size_t>(ny - 1) * nx, 0.0);
    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx - 1; ++x) {
            int32_t a = y * nx + x, b = a + 1;
            if (is_dry[a] || is_dry[b]) continue;
            double logw = (is_chan[a] && is_chan[b]) ? (5.0 + 1.2 * u01(rng)) : (2.0 + 1.5 * u01(rng));
            wx[static_cast<size_t>(y) * (nx - 1) + x] = std::pow(10.0, logw);
        }
    }
    for (int32_t y = 0; y < ny - 1; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t a = y * nx + x, b = a + nx;
            if (is_dry[a] || is_dry[b]) continue;
            double logw = (is_chan[a] && is_chan[b]) ? (5.0 + 1.2 * u01(rng)) : (2.0 + 1.5 * u01(rng));
            wy[static_cast<size_t>(y) * nx + x] = std::pow(10.0, logw);
        }
    }

    s.row_ptr.assign(n + 1, 0);
    s.col_idx.reserve(static_cast<size_t>(n) * 3);
    s.val.reserve(static_cast<size_t>(n) * 3);
    s.val_diag_next.reserve(static_cast<size_t>(n) * 3);

    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            int32_t id = y * nx + x;
            double w_up = (y > 0) ? wy[static_cast<size_t>(y - 1) * nx + x] : 0.0;
            double w_left = (x > 0) ? wx[static_cast<size_t>(y) * (nx - 1) + (x - 1)] : 0.0;
            double w_right = (x + 1 < nx) ? wx[static_cast<size_t>(y) * (nx - 1) + x] : 0.0;
            double w_down = (y + 1 < ny) ? wy[static_cast<size_t>(y) * nx + x] : 0.0;
            double diag = area[id] + w_up + w_left + w_right + w_down;
            double diag2 = (!is_dry[id] && u01(rng) < 0.05)
                               ? (diag + area[id] * (0.5 + 3.5 * u01(rng)))
                               : diag;
            s.col_idx.push_back(id);
            s.val.push_back(diag);
            s.val_diag_next.push_back(diag2);
            if (w_right > 0.0) {
                s.col_idx.push_back(id + 1);
                s.val.push_back(-w_right);
                s.val_diag_next.push_back(-w_right);
            }
            if (w_down > 0.0) {
                s.col_idx.push_back(id + nx);
                s.val.push_back(-w_down);
                s.val_diag_next.push_back(-w_down);
            }
            s.row_ptr[id + 1] = static_cast<int32_t>(s.col_idx.size());
        }
    }

    s.x_true.assign(n, 0.0);
    for (int32_t y = 0; y < ny; ++y) {
        double yn = static_cast<double>(y) / ny;
        for (int32_t x = 0; x < nx; ++x) {
            double xn = static_cast<double>(x) / nx;
            int32_t id = y * nx + x;
            if (!is_dry[id]) {
                s.x_true[id] = 0.15 * std::sin(2.0 * 3.141592653589793 * xn) *
                               std::cos(3.141592653589793 * yn) + 0.05 * norm01(rng);
            }
        }
    }
    s.rhs = upper_spmv(s, s.val, s.x_true);
    s.rhs_next = upper_spmv(s, s.val_diag_next, s.x_true);
    return s;
}

// Precision mode used by `default_cfg`; the T6 section switches it.
static int32_t g_precision = FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;

static void set_bf16_env(const char* value) {
#ifdef _WIN32
    _putenv_s("FAST_UNSTEADY_GPU_AMG_BF16", value ? value : "");
#else
    if (value) {
        setenv("FAST_UNSTEADY_GPU_AMG_BF16", value, 1);
    } else {
        unsetenv("FAST_UNSTEADY_GPU_AMG_BF16");
    }
#endif
}

static FuGpuAgmgConfig default_cfg(double tol, int32_t max_iters) {
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    cfg.device_id = 0;
    cfg.max_vram_bytes = 0;
    cfg.tol = tol;
    cfg.max_iters = max_iters;
    cfg.cycle_mode = FU_GPU_AGMG_CYCLE_ADAPTIVE;
    cfg.precision_mode = g_precision;
    cfg.adaptive_switch_iters = 16;
    cfg.use_cuda_graph = 1;
    cfg.coarsest_max = 64;
    cfg.fuse_threshold = 512;
    cfg.freeze_steps = 20;
    cfg.beta = 0.25;
    cfg.mu_max = 4.0;
    return cfg;
}

static void compute_errors(const std::vector<double>& x, const std::vector<double>& xt,
                           double& max_err, double& l2_err) {
    max_err = 0.0;
    double sq = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double e = std::fabs(x[i] - xt[i]);
        if (e > max_err) max_err = e;
        sq += e * e;
    }
    l2_err = std::sqrt(sq / static_cast<double>(x.size()));
}

static std::vector<double> perturb_off_diags_upper(const UpperSystem& s, int step) {
    const int32_t n = s.n;
    std::vector<double> mass(n, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        int32_t st = s.row_ptr[i], en = s.row_ptr[i + 1];
        mass[i] += s.val[st];
        for (int32_t k = st + 1; k < en; ++k) {
            int32_t j = s.col_idx[k];
            double v = s.val[k];
            mass[i] += v;
            mass[j] += v;
        }
    }
    std::vector<double> out = s.val;
    std::vector<double> new_diag = mass;
    double drift = 0.04 * static_cast<double>(step);
    for (int32_t i = 0; i < n; ++i) {
        int32_t st = s.row_ptr[i], en = s.row_ptr[i + 1];
        for (int32_t k = st + 1; k < en; ++k) {
            int32_t j = s.col_idx[k];
            double frac = static_cast<double>((i ^ j) & 15) / 15.0;
            double mult = 1.0 + drift * (0.4 + 0.6 * frac);
            double v = s.val[k] * mult;
            out[k] = v;
            new_diag[i] -= v;
            new_diag[j] -= v;
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        out[s.row_ptr[i]] = new_diag[i];
    }
    return out;
}

// Solve once on a fresh handle and report the VRAM the plugin allocated, which differs
// between the row-normalized FP32 and the T6 BF16 smoother storage.
static uint64_t solve_vram_bytes(const UpperSystem& sys, int32_t precision_mode, int32_t* rc_out) {
    FuGpuAgmgConfig cfg = default_cfg(1e-9, 120);
    cfg.precision_mode = precision_mode;
    FuGpuAgmgHandle* h = nullptr;
    int32_t rc = fu_gpu_agmg_create(&cfg, &h);
    if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
    std::vector<double> sol(sys.n, 0.0);
    FuGpuAgmgSolveInfo info{};
    if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_factor_solve(h, sys.val.data(), sys.rhs.data(), sol.data(), &info);
    fu_gpu_agmg_destroy(h);
    *rc_out = rc;
    return info.vram_used_bytes;
}

// FAST_UNSTEADY_GPU_AMG_BF16 must be off unless it is exactly "1", and must leave FP64 alone.
static int run_bf16_opt_in_test(const UpperSystem& sys) {
    const char* prior = std::getenv("FAST_UNSTEADY_GPU_AMG_BF16");
    const std::string saved = prior ? prior : "";
    int32_t rc[6];
    set_bf16_env(nullptr);
    uint64_t f32 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, &rc[0]);
    uint64_t t6 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_MP_T6_BF16, &rc[1]);
    uint64_t f64 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_FP64, &rc[2]);
    set_bf16_env("0");
    uint64_t env0 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, &rc[3]);
    set_bf16_env("1");
    uint64_t env1 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, &rc[4]);
    uint64_t env1_f64 = solve_vram_bytes(sys, FU_GPU_AGMG_PREC_FP64, &rc[5]);
    set_bf16_env(prior ? saved.c_str() : nullptr);
    bool all_ok = true;
    for (int32_t r : rc) all_ok = all_ok && (r == FU_GPU_AGMG_OK);
    if (!all_ok || t6 >= f32 || env0 != f32 || env1 != t6 || env1_f64 != f64) {
        std::fprintf(stderr, "  [FAIL] BF16 opt-in: ok=%d VRAM f32=%llu t6=%llu f64=%llu env0=%llu env1=%llu env1_f64=%llu\n",
                     all_ok ? 1 : 0, static_cast<unsigned long long>(f32), static_cast<unsigned long long>(t6),
                     static_cast<unsigned long long>(f64), static_cast<unsigned long long>(env0),
                     static_cast<unsigned long long>(env1), static_cast<unsigned long long>(env1_f64));
        return 1;
    }
    std::printf("  [PASS] BF16 opt-in: VRAM FP32 %.2f MiB, BF16 %.2f MiB; env unset/0 = FP32, 1 = BF16, FP64 unaffected\n",
                static_cast<double>(f32) / 1048576.0, static_cast<double>(t6) / 1048576.0);
    return 0;
}

// Decoupled two-cell systems with conductance 2^30 and unit mass. Row-normalized FP32 rounds
// the off-diagonal W/(W+1) to 1, a singular stored block; T6 stores W and the mass.
static UpperSystem gen_stiff_pairs(int32_t pairs) {
    UpperSystem s;
    s.n = 2 * pairs;
    const double w = 1073741824.0;
    s.row_ptr.push_back(0);
    for (int32_t p = 0; p < pairs; ++p) {
        int32_t a = 2 * p;
        s.col_idx.push_back(a);
        s.val.push_back(w + 1.0);
        s.col_idx.push_back(a + 1);
        s.val.push_back(-w);
        s.row_ptr.push_back(static_cast<int32_t>(s.col_idx.size()));
        s.col_idx.push_back(a + 1);
        s.val.push_back(w + 1.0);
        s.row_ptr.push_back(static_cast<int32_t>(s.col_idx.size()));
    }
    s.x_true.resize(s.n);
    for (int32_t i = 0; i < s.n; ++i) s.x_true[i] = 0.01 * static_cast<double>(i % 37) - 0.1;
    s.val_diag_next = s.val;
    for (int32_t i = 0; i < s.n; ++i) s.val_diag_next[s.row_ptr[i]] += 0.5;
    s.rhs = upper_spmv(s, s.val, s.x_true);
    s.rhs_next = upper_spmv(s, s.val_diag_next, s.x_true);
    return s;
}

static int run_galerkin_10step_test(const char* label, const UpperSystem& sys, double tol,
                                    double max_err_gate, int32_t cycle_mode) {
    FuGpuAgmgConfig cfg = default_cfg(tol, 120);
    cfg.cycle_mode = cycle_mode;
    cfg.freeze_steps = 20;
    FuGpuAgmgHandle* h = nullptr;
    int32_t rc = fu_gpu_agmg_create(&cfg, &h);
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] %s: create rc=%d: %s\n", label, rc, fu_gpu_agmg_last_error(nullptr));
        return 1;
    }
    rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] %s: analyze rc=%d: %s\n", label, rc, fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }

    std::vector<double> sol(sys.n, 0.0);
    FuGpuAgmgSolveInfo cold_info{};
    rc = fu_gpu_agmg_factor_solve(h, sys.val.data(), sys.rhs.data(), sol.data(), &cold_info);
    if (rc != FU_GPU_AGMG_OK || !cold_info.converged) {
        std::fprintf(stderr, "[FAIL] %s cold: rc=%d err=%s\n", label, rc, fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }

    std::vector<double> ref_ms_list, solve_ms_list;
    double worst_err = 0.0, worst_res = 0.0;
    int total_iters = 0;
    int gal_count = 0;
    for (int step = 1; step <= 10; ++step) {
        std::vector<double> v_step = perturb_off_diags_upper(sys, step);
        std::vector<double> rhs_step = upper_spmv(sys, v_step, sys.x_true);
        FuGpuAgmgSolveInfo info{};
        rc = fu_gpu_agmg_factor_solve(h, v_step.data(), rhs_step.data(), sol.data(), &info);
        if (rc != FU_GPU_AGMG_OK || !info.converged) {
            std::fprintf(stderr, "[FAIL] %s step %d: rc=%d res=%.2e err=%s\n",
                         label, step, rc, info.rel_residual, fu_gpu_agmg_last_error(h));
            fu_gpu_agmg_destroy(h);
            return 1;
        }
        double me = 0.0, le = 0.0;
        compute_errors(sol, sys.x_true, me, le);
        worst_err = std::max(worst_err, me);
        worst_res = std::max(worst_res, info.rel_residual);
        total_iters += info.iters;
        if (info.used_diag_refresh == 3) gal_count++;
        ref_ms_list.push_back(info.setup_ms);
        solve_ms_list.push_back(info.solve_ms);
    }

    std::sort(ref_ms_list.begin(), ref_ms_list.end());
    std::sort(solve_ms_list.begin(), solve_ms_list.end());
    double med_ref = ref_ms_list[ref_ms_list.size() / 2];
    double med_sol = solve_ms_list[solve_ms_list.size() / 2];

    std::printf("  %-26s | cold=%6.1f+%5.2fms (it=%2d) | 10-step GPU-Galerkin (%2d/10): med H2D+refresh=%5.3fms solve=%5.2fms total=%5.2fms avg_it=%4.1f max_res=%.2e max|dx|=%.2e\n",
                label, cold_info.setup_ms, cold_info.solve_ms, cold_info.iters,
                gal_count, med_ref, med_sol, med_ref + med_sol,
                static_cast<double>(total_iters) / 10.0, worst_res, worst_err);

    fu_gpu_agmg_destroy(h);
    if (gal_count != 10) {
        std::fprintf(stderr, "[FAIL] %s: expected 10/10 GPU Galerkin refreshes, got %d\n", label, gal_count);
        return 1;
    }
    if (worst_err > max_err_gate) {
        std::fprintf(stderr, "[FAIL] %s: worst max|dx-dx*| %.3e > gate %.3e\n", label, worst_err, max_err_gate);
        return 1;
    }
    return 0;
}

static int run_system_test(const char* label, const UpperSystem& sys, double tol,
                           double max_err_gate, int32_t cycle_mode) {
    FuGpuAgmgConfig cfg = default_cfg(tol, 120);
    cfg.cycle_mode = cycle_mode;
    FuGpuAgmgHandle* h = nullptr;
    int32_t rc = fu_gpu_agmg_create(&cfg, &h);
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] %s: create rc=%d: %s\n", label, rc, fu_gpu_agmg_last_error(nullptr));
        return 1;
    }
    rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] %s: analyze rc=%d: %s\n", label, rc, fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }

    std::vector<double> sol(sys.n, 0.0);
    FuGpuAgmgSolveInfo info1{}, info2{}, info3{};

    // 1. Cold solve (full hierarchy build + upload)
    rc = fu_gpu_agmg_factor_solve(h, sys.val.data(), sys.rhs.data(), sol.data(), &info1);
    if (rc != FU_GPU_AGMG_OK || !info1.converged) {
        std::fprintf(stderr, "[FAIL] %s cold: rc=%d err=%s\n", label, rc, fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }
    double max_err1 = 0.0, l2_err1 = 0.0;
    compute_errors(sol, sys.x_true, max_err1, l2_err1);

    // 2. O(N) GPU diagonal refresh solve (off-diagonals bitwise identical!)
    rc = fu_gpu_agmg_factor_solve(h, sys.val_diag_next.data(), sys.rhs_next.data(), sol.data(), &info2);
    if (rc != FU_GPU_AGMG_OK || !info2.converged || info2.used_diag_refresh != 1) {
        std::fprintf(stderr, "[FAIL] %s diag-refresh: rc=%d used_diag_refresh=%d err=%s\n",
                     label, rc, info2.used_diag_refresh, fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }
    double max_err2 = 0.0, l2_err2 = 0.0;
    compute_errors(sol, sys.x_true, max_err2, l2_err2);

    // 3. Exact bitwise skip (repeat solve on identical values)
    rc = fu_gpu_agmg_factor_solve(h, sys.val_diag_next.data(), sys.rhs_next.data(), sol.data(), &info3);
    if (rc != FU_GPU_AGMG_OK || !info3.converged || info3.used_diag_refresh != 2) {
        std::fprintf(stderr, "[FAIL] %s bitwise-skip: rc=%d used_diag_refresh=%d\n",
                     label, rc, info3.used_diag_refresh);
        fu_gpu_agmg_destroy(h);
        return 1;
    }

    std::printf("  %-26s | N=%6d lvls=%d C_op=%.3f VRAM=%5.1f MiB | cold: setup=%6.2fms solve=%6.2fms it=%2d k=%d res=%.2e max|dx|=%.2e L2=%.2e\n",
                label, sys.n, info1.num_levels, info1.operator_complexity,
                static_cast<double>(info1.vram_used_bytes) / (1024.0 * 1024.0),
                info1.setup_ms, info1.solve_ms, info1.iters, info1.used_k_cycle,
                info1.rel_residual, max_err1, l2_err1);
    std::printf("  %-26s | diag-refresh: setup=%6.3fms solve=%6.2fms it=%2d k=%d res=%.2e max|dx|=%.2e | skip: setup=%5.3fms\n",
                "", info2.setup_ms, info2.solve_ms, info2.iters, info2.used_k_cycle,
                info2.rel_residual, max_err2, info3.setup_ms);

    fu_gpu_agmg_destroy(h);
    if (max_err1 > max_err_gate || max_err2 > max_err_gate) {
        std::fprintf(stderr, "[FAIL] %s: max|dx-dx*| %.3e > gate %.3e\n",
                     label, std::max(max_err1, max_err2), max_err_gate);
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* kt0b_path =
        argc > 1 ? argv[1]
                 : (std::getenv("FAST_UNSTEADY_DW_500K_BIN") ? std::getenv("FAST_UNSTEADY_DW_500K_BIN") : "dw_500k.bin");

    std::printf("=== P06 C ABI Live Verification ===\n");
    FuGpuAgmgDeviceInfo dev{};
    dev.device_id = 0;
    int32_t rc = fu_gpu_agmg_probe(&dev);
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "[FAIL] fu_gpu_agmg_probe rc=%d: %s\n", rc, fu_gpu_agmg_last_error(nullptr));
        return 1;
    }
    std::printf("Device: %s (SM %d.%d, %d SMs, VRAM %.0f/%.0f MiB free, %.0f GB/s, UMA=%d, FP64=%d, ABI=v%u)\n",
                dev.name, dev.sm_major, dev.sm_minor, dev.multiprocessor_count,
                static_cast<double>(dev.free_vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(dev.total_vram_bytes) / (1024.0 * 1024.0),
                dev.peak_bandwidth_gb_s, dev.unified_memory, dev.native_f64, dev.abi_version);

    int failures = 0;

    // Test 1: Standard 100k & 500k 2D DW (tol=1e-6 and tol=1e-9)
    std::printf("\n--- Standard 2D DW Matrices ---\n");
    UpperSystem dw100k = gen_std_dw_upper(320, 313, 123);
    failures += run_system_test("std_dw_100k (tol=1e-9)", dw100k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);

    UpperSystem dw500k = gen_std_dw_upper(800, 625, 123);
    failures += run_system_test("std_dw_500k (tol=1e-6)", dw500k, 1e-6, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_system_test("std_dw_500k (tol=1e-9)", dw500k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);

    std::printf("\n--- Step A2: 10-Step Perturbed Off-Diagonal GPU Galerkin Refresh (std_dw_500k) ---\n");
    failures += run_galerkin_10step_test("std_dw_500k (tol=1e-6)", dw500k, 1e-6, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_galerkin_10step_test("std_dw_500k (tol=1e-9)", dw500k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);

    // T6 BF16 smoother: opt-in gating, then the standard gates with the mode selected explicitly
    std::printf("\n--- T6 BF16 Edge-Weight Smoother (opt-in) ---\n");
    failures += run_bf16_opt_in_test(dw100k);
    g_precision = FU_GPU_AGMG_PREC_MP_T6_BF16;
    failures += run_system_test("T6 std_dw_100k (adapt 1e-9)", dw100k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_system_test("T6 std_dw_100k (K 1e-9)", dw100k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_KTOP2_FCG1);
    failures += run_galerkin_10step_test("T6 std_dw_100k (1e-9)", dw100k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_system_test("T6 stiff pairs W=2^30", gen_stiff_pairs(1000), 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    g_precision = FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;

    // Test 2: MemoryBudget enforcement on 500k matrix with tiny 16 MiB cap
    std::printf("\n--- MemoryBudget Enforcement ---\n");
    {
        FuGpuAgmgConfig cfg = default_cfg(1e-9, 100);
        cfg.max_vram_bytes = 16ULL * 1024ULL * 1024ULL; // 16 MiB cap (500k needs ~160 MiB)
        FuGpuAgmgHandle* h = nullptr;
        rc = fu_gpu_agmg_create(&cfg, &h);
        rc = (rc == FU_GPU_AGMG_OK) ? fu_gpu_agmg_analyze(h, dw500k.n, dw500k.row_ptr.data(), dw500k.col_idx.data()) : rc;
        std::vector<double> sol(dw500k.n, 0.0);
        FuGpuAgmgSolveInfo info{};
        rc = (rc == FU_GPU_AGMG_OK) ? fu_gpu_agmg_factor_solve(h, dw500k.val.data(), dw500k.rhs.data(), sol.data(), &info) : rc;
        if (rc == FU_GPU_AGMG_ERR_BUDGET_EXCEEDED) {
            std::printf("  [PASS] MemoryBudget rejected 500k under 16 MiB cap: %s\n", fu_gpu_agmg_last_error(h));
        } else {
            std::fprintf(stderr, "  [FAIL] Expected FU_GPU_AGMG_ERR_BUDGET_EXCEEDED (-4), got %d\n", rc);
            failures++;
        }
        fu_gpu_agmg_destroy(h);
    }

    // Test 3: All-dry diagonal matrix safeguard (10k cells, zero off-diagonals)
    std::printf("\n--- All-Dry Purely Diagonal Safeguard ---\n");
    {
        int32_t nd = 10000;
        std::vector<int32_t> rp(nd + 1), ci(nd);
        std::vector<double> val(nd), rhs(nd), sol(nd, 0.0);
        for (int32_t i = 0; i < nd; ++i) {
            rp[i] = i;
            ci[i] = i;
            val[i] = 2500.0 + i;
            rhs[i] = val[i] * (0.01 * (i % 100));
        }
        rp[nd] = nd;
        FuGpuAgmgConfig cfg = default_cfg(1e-9, 50);
        FuGpuAgmgHandle* h = nullptr;
        FuGpuAgmgSolveInfo info{};
        rc = fu_gpu_agmg_create(&cfg, &h);
        rc = (rc == FU_GPU_AGMG_OK) ? fu_gpu_agmg_analyze(h, nd, rp.data(), ci.data()) : rc;
        rc = (rc == FU_GPU_AGMG_OK) ? fu_gpu_agmg_factor_solve(h, val.data(), rhs.data(), sol.data(), &info) : rc;
        double max_e = 0.0;
        for (int32_t i = 0; i < nd; ++i) max_e = std::max(max_e, std::fabs(sol[i] - 0.01 * (i % 100)));
        if (rc == FU_GPU_AGMG_OK && max_e < 1e-12 && info.iters == 1) {
            std::printf("  [PASS] 10k all-dry diagonal solved in %d iter, max_err=%.2e, VRAM=%.2f MiB\n",
                        info.iters, max_e, static_cast<double>(info.vram_used_bytes) / (1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "  [FAIL] all-dry diagonal rc=%d iters=%d max_err=%.2e\n", rc, info.iters, max_e);
            failures++;
        }
        fu_gpu_agmg_destroy(h);
    }

    // Test 3b: Multi-warp coarsest Cholesky & racecheck regression (nc >= 34 and nc > 256)
    std::printf("\n--- Multi-Warp Coarsest Cholesky & Racecheck Regression (nc>=34, nc>256) ---\n");
    {
        // Pass 0 & 1: 33x33 = 1089 cells with coarsest_max=128 (hits nc ~ 60-128, guaranteed >= 34
        // so Warp 1 executes coarsest_cholesky_factor_kernel across both MP-SafeF32 and FP64).
        // Pass 2: 20x20 = 400 cells with coarsest_max=512 (num_levels == 1, guaranteed nc = 400 > 256
        // exercising sb_coarsest_solve's global-memory y[j] fallback path directly).
        UpperSystem dw_small = gen_std_dw_upper(33, 33, 777);
        UpperSystem dw_400 = gen_std_dw_upper(20, 20, 778);
        for (int pass = 0; pass < 3; ++pass) {
            const UpperSystem& sys_cur = (pass == 2) ? dw_400 : dw_small;
            FuGpuAgmgConfig cfg = default_cfg(1e-9, 100);
            cfg.cycle_mode = (pass == 0) ? FU_GPU_AGMG_CYCLE_ADAPTIVE : FU_GPU_AGMG_CYCLE_KTOP2_FCG1;
            cfg.precision_mode = (pass == 1) ? FU_GPU_AGMG_PREC_FP64 : FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;
            cfg.coarsest_max = (pass == 2) ? 512 : 128;
            cfg.freeze_steps = 0; // force fresh hierarchy & VRAM reallocation across steps
            FuGpuAgmgHandle* h = nullptr;
            rc = fu_gpu_agmg_create(&cfg, &h);
            if (rc != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] multi-warp pass=%d create rc=%d err=%s\n",
                             pass, rc, fu_gpu_agmg_last_error(nullptr));
                failures++;
                continue;
            }
            rc = fu_gpu_agmg_analyze(h, sys_cur.n, sys_cur.row_ptr.data(), sys_cur.col_idx.data());
            if (rc != FU_GPU_AGMG_OK) {
                std::fprintf(stderr, "  [FAIL] multi-warp pass=%d analyze rc=%d err=%s\n",
                             pass, rc, fu_gpu_agmg_last_error(h));
                fu_gpu_agmg_destroy(h);
                failures++;
                continue;
            }
            std::vector<double> sol(sys_cur.n, 0.0);
            bool ok = true;
            double worst_e = 0.0;
            int max_it = 0;
            int last_lvls = 0;
            for (int step = 0; step < 5 && ok; ++step) {
                std::vector<double> vals = (step == 0) ? sys_cur.val : perturb_off_diags_upper(sys_cur, step);
                std::vector<double> rhs = upper_spmv(sys_cur, vals, sys_cur.x_true);
                FuGpuAgmgSolveInfo info{};
                rc = fu_gpu_agmg_factor_solve(h, vals.data(), rhs.data(), sol.data(), &info);
                if (rc != FU_GPU_AGMG_OK || !info.converged) {
                    std::fprintf(stderr, "  [FAIL] multi-warp pass=%d step=%d rc=%d err=%s\n",
                                 pass, step, rc, fu_gpu_agmg_last_error(h));
                    ok = false;
                    break;
                }
                if (pass == 2 && info.num_levels != 1) {
                    std::fprintf(stderr, "  [FAIL] multi-warp pass=2 expected num_levels=1 (nc=400>256), got %d\n",
                                 info.num_levels);
                    ok = false;
                    break;
                }
                int iter_cap = (pass == 2) ? 2 : 35;
                if (info.iters > iter_cap) {
                    std::fprintf(stderr, "  [FAIL] multi-warp pass=%d step=%d iters=%d > cap=%d\n",
                                 pass, step, info.iters, iter_cap);
                    ok = false;
                    break;
                }
                double me = 0.0, le = 0.0;
                compute_errors(sol, sys_cur.x_true, me, le);
                if (!std::isfinite(me) || me > 1e-4) {
                    std::fprintf(stderr, "  [FAIL] multi-warp pass=%d step=%d max_err=%.3e\n", pass, step, me);
                    ok = false;
                    break;
                }
                worst_e = std::max(worst_e, me);
                max_it = std::max(max_it, info.iters);
                last_lvls = info.num_levels;
            }
            if (ok) {
                std::printf("  [PASS] multi-warp coarsest pass=%d (prec=%s, N=%d, lvls=%d, coarsest_max=%d): 5/5 rebuilds converged, max_it=%d, worst_err=%.2e\n",
                            pass, cfg.precision_mode == FU_GPU_AGMG_PREC_FP64 ? "FP64" : "MP-SafeF32",
                            sys_cur.n, last_lvls, cfg.coarsest_max, max_it, worst_e);
            } else {
                failures++;
            }
            fu_gpu_agmg_destroy(h);
        }
    }

    // Test 4: KT-0B dw_500k.bin torture matrix (kappa >= 4.89e10)
    UpperSystem kt0b;
    if (load_kt0b_as_upper(kt0b_path, kt0b)) {
        std::printf("\n--- KT-0B Torture Matrix (%s) ---\n", kt0b_path);
        failures += run_system_test("dw_500k.bin (adapt 1e-8)", kt0b, 1e-8, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
        failures += run_system_test("dw_500k.bin (adapt 1e-9)", kt0b, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
        failures += run_system_test("dw_500k.bin (K-top2 1e-9)", kt0b, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_KTOP2_FCG1);

        std::printf("\n--- Step A2: 10-Step Perturbed Off-Diagonal GPU Galerkin Refresh (dw_500k.bin) ---\n");
        failures += run_galerkin_10step_test("dw_500k.bin (adapt 1e-8)", kt0b, 1e-8, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
        failures += run_galerkin_10step_test("dw_500k.bin (K-top2 1e-9)", kt0b, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_KTOP2_FCG1);
    } else {
        std::printf("\n(Skipped dw_500k.bin: file not found at %s; generate via benchmarks/gpu-dw-agmg/gen_dw_matrix.py or set FAST_UNSTEADY_DW_500K_BIN)\n", kt0b_path);
    }

    std::printf("\n=== Summary: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
