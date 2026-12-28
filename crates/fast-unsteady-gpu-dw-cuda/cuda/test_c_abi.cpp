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

// `base` plus pairs of cells joined only to each other at conductances of 1e4 to 1e9 against
// storage of 400: the systems of the 300,219-cell rain plan on which a lost coarse row stalled the
// solver.
static UpperSystem with_isolated_pairs(UpperSystem s, int32_t pairs) {
    for (int32_t p = 0; p < pairs; ++p) {
        const int32_t i = s.n;
        const double w = std::pow(10.0, 4 + p % 6);
        for (std::vector<double>* v : {&s.val, &s.val_diag_next}) {
            const double extra = (v == &s.val) ? 0.0 : 25.0;
            v->insert(v->end(), {w + 400.0 + extra, -w, w + 370.0 + extra});
        }
        s.col_idx.insert(s.col_idx.end(), {i, i + 1, i + 1});
        const int32_t nnz = static_cast<int32_t>(s.val.size());
        s.row_ptr.insert(s.row_ptr.end(), {nnz - 1, nnz});
        s.x_true.insert(s.x_true.end(), {0.42, 0.42});
        s.n += 2;
    }
    s.rhs = upper_spmv(s, s.val, s.x_true);
    s.rhs_next = upper_spmv(s, s.val_diag_next, s.x_true);
    return s;
}

// Precision used by default_cfg; switched to repeat the matrix suites with the FP32 V-cycle.
static int32_t g_default_precision = FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;

static FuGpuAgmgConfig default_cfg(double tol, int32_t max_iters) {
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    cfg.device_id = 0;
    cfg.max_vram_bytes = 0;
    cfg.tol = tol;
    cfg.max_iters = max_iters;
    cfg.cycle_mode = FU_GPU_AGMG_CYCLE_ADAPTIVE;
    cfg.precision_mode = g_default_precision;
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

// Hinted solve: a diagonal-only hint solve must take the diagonal refresh path and
// meet the same accuracy gate, a loosened tolerance scale must still converge to its
// (looser) tolerance, and hierarchy telemetry must describe the built hierarchy.
static int run_hinted_test(const char* label, const UpperSystem& sys) {
    FuGpuAgmgConfig cfg = default_cfg(1e-9, 200);
    FuGpuAgmgHandle* h = nullptr;
    int32_t rc = fu_gpu_agmg_create(&cfg, &h);
    if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "  [FAIL] %s: create/analyze rc=%d: %s\n", label, rc,
                     fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }
    std::vector<double> sol(sys.n, 0.0);
    FuGpuAgmgSolveInfo info{};
    rc = fu_gpu_agmg_factor_solve(h, sys.val.data(), sys.rhs.data(), sol.data(), &info);
    if (rc != FU_GPU_AGMG_OK) {
        std::fprintf(stderr, "  [FAIL] %s: cold solve rc=%d: %s\n", label, rc,
                     fu_gpu_agmg_last_error(h));
        fu_gpu_agmg_destroy(h);
        return 1;
    }
    rc = fu_gpu_agmg_factor_solve_hinted(h, sys.val_diag_next.data(), sys.rhs_next.data(),
                                         sol.data(), &info, 1, 1.0);
    double max_err = 0.0, l2_err = 0.0;
    compute_errors(sol, sys.x_true, max_err, l2_err);
    bool ok = rc == FU_GPU_AGMG_OK && info.converged == 1 &&
              (info.used_diag_refresh == 1 || info.used_diag_refresh == 2) && max_err <= 1e-4;
    std::printf("  [%s] %s diag hint: rc=%d refresh=%d it=%d res=%.2e max|dx|=%.2e\n",
                ok ? "PASS" : "FAIL", label, rc, info.used_diag_refresh, info.iters,
                info.rel_residual, max_err);
    if (!ok) { fu_gpu_agmg_destroy(h); return 1; }
    rc = fu_gpu_agmg_factor_solve_hinted(h, sys.val_diag_next.data(), sys.rhs_next.data(),
                                         sol.data(), &info, 1, 100.0);
    ok = rc == FU_GPU_AGMG_OK && info.converged == 1 && info.rel_residual <= 1.2e-7;
    std::printf("  [%s] %s tol scale 100: rc=%d it=%d res=%.2e\n",
                ok ? "PASS" : "FAIL", label, rc, info.iters, info.rel_residual);
    if (!ok) { fu_gpu_agmg_destroy(h); return 1; }
    FuGpuAgmgHierarchyStats stats{};
    rc = fu_gpu_agmg_hierarchy_stats(h, &stats);
    ok = rc == FU_GPU_AGMG_OK && stats.num_levels > 0 && stats.coarsest_n > 0 &&
         stats.solves >= 3 && stats.iters_max >= stats.iters_p95 &&
         stats.iters_p95 >= stats.iters_median && stats.operator_complexity > 0.0;
    std::printf("  [%s] %s hierarchy: rc=%d levels=%d coarsest=%d solves=%d iters med/p95/max=%d/%d/%d C_op=%.3f\n",
                ok ? "PASS" : "FAIL", label, rc, stats.num_levels, stats.coarsest_n,
                stats.solves, stats.iters_median, stats.iters_p95, stats.iters_max,
                stats.operator_complexity);
    fu_gpu_agmg_destroy(h);
    return ok ? 0 : 1;
}

// Solve the same cold system and three perturbed Galerkin refreshes on fresh handles and
// require every solution, iteration count and residual to match the first run bit for bit.
// The system spans many 256-thread blocks, so it exercises the two-pass block reductions.
static int run_repeatability_test(const char* label, const UpperSystem& sys, int32_t cycle_mode,
                                  int32_t precision_mode) {
    const int runs = 4, steps = 4;
    std::vector<double> ref_sol;
    std::vector<double> ref_res;
    std::vector<int32_t> ref_it;
    for (int run = 0; run < runs; ++run) {
        FuGpuAgmgConfig cfg = default_cfg(1e-9, 120);
        cfg.cycle_mode = cycle_mode;
        cfg.precision_mode = precision_mode;
        FuGpuAgmgHandle* h = nullptr;
        int32_t rc = fu_gpu_agmg_create(&cfg, &h);
        if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] %s run %d: create/analyze rc=%d: %s\n", label, run, rc,
                         fu_gpu_agmg_last_error(h));
            fu_gpu_agmg_destroy(h);
            return 1;
        }
        std::vector<double> all_sol, all_res;
        std::vector<int32_t> all_it;
        std::vector<double> sol(sys.n, 0.0);
        for (int step = 0; step < steps; ++step) {
            std::vector<double> vals = (step == 0) ? sys.val : perturb_off_diags_upper(sys, step);
            std::vector<double> rhs = upper_spmv(sys, vals, sys.x_true);
            FuGpuAgmgSolveInfo info{};
            rc = fu_gpu_agmg_factor_solve(h, vals.data(), rhs.data(), sol.data(), &info);
            if (rc != FU_GPU_AGMG_OK || !info.converged) {
                std::fprintf(stderr, "  [FAIL] %s run %d step %d: rc=%d: %s\n", label, run, step, rc,
                             fu_gpu_agmg_last_error(h));
                fu_gpu_agmg_destroy(h);
                return 1;
            }
            all_sol.insert(all_sol.end(), sol.begin(), sol.end());
            all_res.push_back(info.rel_residual);
            all_it.push_back(info.iters);
        }
        fu_gpu_agmg_destroy(h);
        if (run == 0) {
            ref_sol = all_sol;
            ref_res = all_res;
            ref_it = all_it;
            continue;
        }
        size_t diff = 0;
        for (size_t i = 0; i < all_sol.size(); ++i) {
            if (std::memcmp(&all_sol[i], &ref_sol[i], sizeof(double)) != 0) diff++;
        }
        bool res_eq = std::memcmp(all_res.data(), ref_res.data(), all_res.size() * sizeof(double)) == 0;
        if (diff != 0 || !res_eq || all_it != ref_it) {
            std::fprintf(stderr, "  [FAIL] %s run %d differs from run 0: %zu of %zu solution values, "
                                 "residuals %s, iterations %s\n",
                         label, run, diff, all_sol.size(), res_eq ? "equal" : "differ",
                         all_it == ref_it ? "equal" : "differ");
            return 1;
        }
    }
    std::printf("  [PASS] %s: %d runs x %d solves bit-identical (N=%d, iterations %d/%d/%d/%d)\n",
                label, runs, steps, sys.n, ref_it[0], ref_it[1], ref_it[2], ref_it[3]);
    return 0;
}

// `max_iters` is a cap only: the same sequence of solves (cold, then perturbed Galerkin
// refreshes on one handle) under caps 100 and 1000 must give bit-identical solutions,
// residuals and iteration counts whenever no solve comes near the smaller cap. A
// `switch_iters` of 0 takes the plugin default; a small one forces V-PCG -> K-top2
// escalations, so the two-strike latch and its re-probe run on both handles too.
static int run_max_iters_invariance_test(const char* label, const UpperSystem& sys,
                                         int32_t precision_mode, int32_t switch_iters) {
    const int steps = 12;
    const int32_t caps[2] = {100, 1000};
    std::vector<double> sol_by_cap[2];
    std::vector<double> res_by_cap[2];
    std::vector<int32_t> it_by_cap[2];
    std::vector<int32_t> k_by_cap[2];
    for (int c = 0; c < 2; ++c) {
        FuGpuAgmgConfig cfg = default_cfg(1e-9, caps[c]);
        cfg.precision_mode = precision_mode;
        cfg.adaptive_switch_iters = switch_iters;
        FuGpuAgmgHandle* h = nullptr;
        int32_t rc = fu_gpu_agmg_create(&cfg, &h);
        if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
        if (rc != FU_GPU_AGMG_OK) {
            std::fprintf(stderr, "  [FAIL] %s cap %d: create/analyze rc=%d: %s\n", label, caps[c], rc,
                         fu_gpu_agmg_last_error(h));
            fu_gpu_agmg_destroy(h);
            return 1;
        }
        std::vector<double> sol(sys.n, 0.0);
        for (int step = 0; step < steps; ++step) {
            std::vector<double> vals = (step == 0) ? sys.val : perturb_off_diags_upper(sys, step);
            std::vector<double> rhs = upper_spmv(sys, vals, sys.x_true);
            FuGpuAgmgSolveInfo info{};
            rc = fu_gpu_agmg_factor_solve(h, vals.data(), rhs.data(), sol.data(), &info);
            if (rc != FU_GPU_AGMG_OK || !info.converged) {
                std::fprintf(stderr, "  [FAIL] %s cap %d step %d: rc=%d conv=%d: %s\n", label, caps[c],
                             step, rc, info.converged, fu_gpu_agmg_last_error(h));
                fu_gpu_agmg_destroy(h);
                return 1;
            }
            sol_by_cap[c].insert(sol_by_cap[c].end(), sol.begin(), sol.end());
            res_by_cap[c].push_back(info.rel_residual);
            it_by_cap[c].push_back(info.iters);
            k_by_cap[c].push_back(info.used_k_cycle);
        }
        fu_gpu_agmg_destroy(h);
    }
    int32_t max_it = 0, k_solves = 0;
    for (size_t s = 0; s < it_by_cap[0].size(); ++s) {
        max_it = std::max(max_it, it_by_cap[0][s]);
        k_solves += k_by_cap[0][s] ? 1 : 0;
    }
    if (max_it > caps[0] - 16) {
        std::fprintf(stderr, "  [FAIL] %s: a solve took %d iterations, too close to cap %d for the "
                             "invariance claim\n", label, max_it, caps[0]);
        return 1;
    }
    size_t diff = 0;
    for (size_t i = 0; i < sol_by_cap[0].size(); ++i) {
        if (std::memcmp(&sol_by_cap[0][i], &sol_by_cap[1][i], sizeof(double)) != 0) diff++;
    }
    const bool res_eq = std::memcmp(res_by_cap[0].data(), res_by_cap[1].data(),
                                    res_by_cap[0].size() * sizeof(double)) == 0;
    if (diff != 0 || !res_eq || it_by_cap[0] != it_by_cap[1] || k_by_cap[0] != k_by_cap[1]) {
        std::fprintf(stderr, "  [FAIL] %s: cap 100 vs 1000 differ: %zu of %zu solution values, "
                             "residuals %s, iterations %s, K-cycle use %s\n",
                     label, diff, sol_by_cap[0].size(), res_eq ? "equal" : "differ",
                     it_by_cap[0] == it_by_cap[1] ? "equal" : "differ",
                     k_by_cap[0] == k_by_cap[1] ? "equal" : "differ");
        return 1;
    }
    std::printf("  [PASS] %s: %d solves bit-identical under max_iters 100 and 1000 (N=%d, "
                "max %d iterations, %d K-cycle solves)\n",
                label, steps, sys.n, max_it, k_solves);
    return 0;
}

static void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Wave-3 opt-in modes: cold solve plus five perturbed refreshes on one handle,
// with the POD / VRAM-active environment switches set exactly as a run sets them
// (the plugin reads them at create; null unsets). Reports the cold VRAM charge.
static int run_wave3_mode_test(const char* label, const UpperSystem& sys, int32_t cycle_mode,
                               int32_t precision_mode, const char* pod_k_env,
                               const char* vram_env, uint64_t* vram_out) {
    set_env_var("FAST_UNSTEADY_GPU_POD_K", pod_k_env);
    set_env_var("FAST_UNSTEADY_GPU_VRAM_ACTIVE", vram_env);
    FuGpuAgmgConfig cfg = default_cfg(1e-9, 120);
    cfg.cycle_mode = cycle_mode;
    cfg.precision_mode = precision_mode;
    // With VRAM-active set, force a full hierarchy rebuild (and its buffer
    // frees) on every solve: the dedup aliases must survive repeated rebuilds.
    if (vram_env) cfg.freeze_steps = 0;
    FuGpuAgmgHandle* h = nullptr;
    int32_t rc = fu_gpu_agmg_create(&cfg, &h);
    if (rc == FU_GPU_AGMG_OK) rc = fu_gpu_agmg_analyze(h, sys.n, sys.row_ptr.data(), sys.col_idx.data());
    std::vector<double> sol(sys.n, 0.0);
    double worst_err = 0.0;
    int total_iters = 0;
    for (int step = 0; step <= 5 && rc == FU_GPU_AGMG_OK; ++step) {
        std::vector<double> vals = (step == 0) ? sys.val : perturb_off_diags_upper(sys, step);
        std::vector<double> rhs = upper_spmv(sys, vals, sys.x_true);
        FuGpuAgmgSolveInfo info{};
        rc = fu_gpu_agmg_factor_solve(h, vals.data(), rhs.data(), sol.data(), &info);
        if (rc != FU_GPU_AGMG_OK || !info.converged) break;
        if (step == 0 && vram_out) *vram_out = info.vram_used_bytes;
        double me = 0.0, le = 0.0;
        compute_errors(sol, sys.x_true, me, le);
        worst_err = std::max(worst_err, me);
        total_iters += info.iters;
    }
    fu_gpu_agmg_destroy(h);
    set_env_var("FAST_UNSTEADY_GPU_POD_K", nullptr);
    set_env_var("FAST_UNSTEADY_GPU_VRAM_ACTIVE", nullptr);
    bool ok = rc == FU_GPU_AGMG_OK && worst_err <= 1e-4;
    std::printf("  [%s] %s: rc=%d avg_it=%.1f worst|dx|=%.2e VRAM=%.1f MiB\n",
                ok ? "PASS" : "FAIL", label, rc, static_cast<double>(total_iters) / 6.0,
                worst_err,
                vram_out ? static_cast<double>(*vram_out) / (1024.0 * 1024.0) : 0.0);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const char* kt0b_path = (argc > 1) ? argv[1] : "/root/fast-unsteady-kill-tests/kt0b-amgx-dw/dw_500k.bin";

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
    failures += run_hinted_test("std_dw_100k hinted", dw100k);
    failures += run_system_test("isolated pairs (tol=1e-9)", with_isolated_pairs(dw100k, 60), 1e-9, 1e-4,
                                FU_GPU_AGMG_CYCLE_ADAPTIVE);

    UpperSystem dw500k = gen_std_dw_upper(800, 625, 123);
    failures += run_system_test("std_dw_500k (tol=1e-6)", dw500k, 1e-6, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_system_test("std_dw_500k (tol=1e-9)", dw500k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);

    std::printf("\n--- Step A2: 10-Step Perturbed Off-Diagonal GPU Galerkin Refresh (std_dw_500k) ---\n");
    failures += run_galerkin_10step_test("std_dw_500k (tol=1e-6)", dw500k, 1e-6, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_galerkin_10step_test("std_dw_500k (tol=1e-9)", dw500k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);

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
        for (int pass = 0; pass < 4; ++pass) { // pass 3: FP32 V-cycle
            const UpperSystem& sys_cur = (pass == 2) ? dw_400 : dw_small;
            FuGpuAgmgConfig cfg = default_cfg(1e-9, 100);
            cfg.cycle_mode = (pass == 0 || pass == 3) ? FU_GPU_AGMG_CYCLE_ADAPTIVE : FU_GPU_AGMG_CYCLE_KTOP2_FCG1;
            cfg.precision_mode = (pass == 1) ? FU_GPU_AGMG_PREC_FP64
                                 : (pass == 3) ? FU_GPU_AGMG_PREC_V_FP32
                                               : FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;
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
                            pass,
                            cfg.precision_mode == FU_GPU_AGMG_PREC_FP64     ? "FP64"
                            : cfg.precision_mode == FU_GPU_AGMG_PREC_V_FP32 ? "V-FP32"
                                                                            : "MP-SafeF32",
                            sys_cur.n, last_lvls, cfg.coarsest_max, max_it, worst_e);
            } else {
                failures++;
            }
            fu_gpu_agmg_destroy(h);
        }
    }

    // Test 3c: repeated solves must be bit-identical (no order-dependent block reductions)
    std::printf("\n--- Bitwise Repeatability (fresh handles) ---\n");
    failures += run_repeatability_test("adaptive MP-SafeF32", dw100k, FU_GPU_AGMG_CYCLE_ADAPTIVE,
                                       FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL);
    failures += run_repeatability_test("K-top2 MP-SafeF32", dw100k, FU_GPU_AGMG_CYCLE_KTOP2_FCG1,
                                       FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL);
    failures += run_repeatability_test("K-top2 FP64", dw100k, FU_GPU_AGMG_CYCLE_KTOP2_FCG1,
                                       FU_GPU_AGMG_PREC_FP64);
    failures += run_repeatability_test("adaptive V-FP32", dw100k, FU_GPU_AGMG_CYCLE_ADAPTIVE,
                                       FU_GPU_AGMG_PREC_V_FP32);
    failures += run_repeatability_test("K-top2 V-FP32", dw100k, FU_GPU_AGMG_CYCLE_KTOP2_FCG1,
                                       FU_GPU_AGMG_PREC_V_FP32);

    // Test 3c2: the iteration cap never steers the Krylov path (Patch 2 decoupling).
    std::printf("\n--- MAX_ITERS Cap Invariance (100 vs 1000) ---\n");
    failures += run_max_iters_invariance_test("adaptive RTZ-Q16-V32 default switch", dw100k,
                                              FU_GPU_AGMG_PREC_RTZ_Q16_V32, 0);
    failures += run_max_iters_invariance_test("adaptive RTZ-Q16-V32 switch=3 (latch + re-probe)",
                                              dw100k, FU_GPU_AGMG_PREC_RTZ_Q16_V32, 3);
    failures += run_max_iters_invariance_test("adaptive MP-SafeF32 switch=3", dw100k,
                                              FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, 3);

    // Test 3d: FP32 V-cycle inside the FP64 outer Krylov, true residual still in FP64.
    std::printf("\n--- FP32 V-Cycle Solve and Galerkin Refresh ---\n");
    g_default_precision = FU_GPU_AGMG_PREC_V_FP32;
    failures += run_system_test("std_dw_500k V-FP32 (tol=1e-9)", dw500k, 1e-9, 1e-4, FU_GPU_AGMG_CYCLE_ADAPTIVE);
    failures += run_hinted_test("std_dw_100k V-FP32 hinted", dw100k);
    failures += run_galerkin_10step_test("std_dw_500k V-FP32 (tol=1e-9)", dw500k, 1e-9, 1e-4,
                                         FU_GPU_AGMG_CYCLE_ADAPTIVE);
    g_default_precision = FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL;

    // Test 3e: Wave-3 opt-in modes (relaxed W-cycle, RTZ Q0.16 smoother, POD seed,
    // VRAM-active dedup). Defaults are untouched; each mode must still converge to
    // the same stage accuracy, and VRAM-active must charge strictly less VRAM.
    std::printf("\n--- Wave-3 Opt-In Modes ---\n");
    failures += run_repeatability_test("relaxed-W RTZ-Q16", dw100k, FU_GPU_AGMG_CYCLE_RELAXED_W,
                                       FU_GPU_AGMG_PREC_RTZ_Q16);
    failures += run_repeatability_test("adaptive RTZ-Q16-V32", dw100k, FU_GPU_AGMG_CYCLE_ADAPTIVE,
                                       FU_GPU_AGMG_PREC_RTZ_Q16_V32);
    uint64_t vram_base = 0, vram_active_bytes = 0, vram_tmp = 0;
    failures += run_wave3_mode_test("relaxed-W MP-SafeF32", dw100k, FU_GPU_AGMG_CYCLE_RELAXED_W,
                                    FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, nullptr, nullptr, &vram_tmp);
    failures += run_wave3_mode_test("adaptive RTZ-Q16", dw100k, FU_GPU_AGMG_CYCLE_ADAPTIVE,
                                    FU_GPU_AGMG_PREC_RTZ_Q16, nullptr, nullptr, &vram_tmp);
    failures += run_wave3_mode_test("adaptive RTZ-Q16-V32", dw100k, FU_GPU_AGMG_CYCLE_ADAPTIVE,
                                    FU_GPU_AGMG_PREC_RTZ_Q16_V32, nullptr, nullptr, &vram_tmp);
    failures += run_wave3_mode_test("relaxed-W RTZ-Q16 POD4", dw100k, FU_GPU_AGMG_CYCLE_RELAXED_W,
                                    FU_GPU_AGMG_PREC_RTZ_Q16, "4", nullptr, &vram_tmp);
    failures += run_wave3_mode_test("V-PCG baseline", dw100k, FU_GPU_AGMG_CYCLE_V_PCG,
                                    FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, nullptr, nullptr, &vram_base);
    failures += run_wave3_mode_test("V-PCG VRAM-active", dw100k, FU_GPU_AGMG_CYCLE_V_PCG,
                                    FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL, nullptr, "1", &vram_active_bytes);
    if (!(vram_active_bytes > 0 && vram_active_bytes < vram_base)) {
        std::fprintf(stderr, "  [FAIL] VRAM-active charge %llu not below baseline %llu\n",
                     static_cast<unsigned long long>(vram_active_bytes),
                     static_cast<unsigned long long>(vram_base));
        failures++;
    } else {
        std::printf("  [PASS] VRAM-active dedup: %.1f -> %.1f MiB\n",
                    static_cast<double>(vram_base) / (1024.0 * 1024.0),
                    static_cast<double>(vram_active_bytes) / (1024.0 * 1024.0));
    }

    // Test 3f: Rung 3 Frontier modes (bounded W-top2/3, higher fuse threshold,
    // fused FCG(8), adaptive W-top2 escalation, cross-Newton deflated FCG(8)).
    std::printf("\n--- Rung 3 Frontier Modes ---\n");
    {
        auto run_r3 = [&](const char* label, int32_t cycle, const char* fuse_env,
                          const char* wmask_env, const char* adapt_w_env, const char* wpcg_env,
                          const char* fcg_m_env, const char* def_k_env, const char* def_min_env) {
            set_env_var("FAST_UNSTEADY_GPU_AMG_FUSE_THRESHOLD", fuse_env);
            set_env_var("FAST_UNSTEADY_GPU_AMG_W_MASK", wmask_env);
            set_env_var("FAST_UNSTEADY_GPU_AMG_ADAPTIVE_W", adapt_w_env);
            set_env_var("FAST_UNSTEADY_GPU_AMG_W_PCG", wpcg_env);
            set_env_var("FAST_UNSTEADY_GPU_FCG_M", fcg_m_env);
            set_env_var("FAST_UNSTEADY_GPU_DEFLATE_K", def_k_env);
            set_env_var("FAST_UNSTEADY_GPU_DEFLATE_MIN_ITERS", def_min_env);
            int fail = run_wave3_mode_test(label, dw100k, cycle, FU_GPU_AGMG_PREC_RTZ_Q16_V32,
                                           nullptr, nullptr, &vram_tmp);
            fail += run_repeatability_test(label, dw100k, cycle, FU_GPU_AGMG_PREC_RTZ_Q16_V32);
            set_env_var("FAST_UNSTEADY_GPU_AMG_FUSE_THRESHOLD", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_AMG_W_MASK", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_AMG_ADAPTIVE_W", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_AMG_W_PCG", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_FCG_M", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_DEFLATE_K", nullptr);
            set_env_var("FAST_UNSTEADY_GPU_DEFLATE_MIN_ITERS", nullptr);
            return fail;
        };
        failures += run_r3("W-top2 FCG(4) fuse=2048", FU_GPU_AGMG_CYCLE_RELAXED_W, "2048", "0x6",
                           nullptr, "0", "4", nullptr, nullptr);
        failures += run_r3("W-top2 PCG fuse=2048", FU_GPU_AGMG_CYCLE_RELAXED_W, "2048", "0x6",
                           nullptr, "1", "4", nullptr, nullptr);
        failures += run_r3("W-top3 FCG(8) fuse=2048", FU_GPU_AGMG_CYCLE_RELAXED_W, "2048", "0xE",
                           nullptr, "0", "8", nullptr, nullptr);
        failures += run_r3("Adaptive W-top2 fuse=2048", FU_GPU_AGMG_CYCLE_ADAPTIVE, "2048", "0x6",
                           "1", "0", "4", nullptr, nullptr);
        failures += run_r3("W-top2 Deflate(8) FCG(8)", FU_GPU_AGMG_CYCLE_RELAXED_W, "2048", "0x6",
                           nullptr, "0", "8", "8", "1");
        failures += run_r3("V-cycle Deflate(8) FCG(8)", FU_GPU_AGMG_CYCLE_V_PCG, "2048", nullptr,
                           nullptr, nullptr, "8", "8", "1");
        set_env_var("FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS", "160");
        failures += run_r3("V-PCG-first adaptive switch=160", FU_GPU_AGMG_CYCLE_ADAPTIVE, "2048",
                           nullptr, nullptr, nullptr, "4", nullptr, nullptr);
        set_env_var("FAST_UNSTEADY_GPU_AMG_SMOOTHER", "jac1");
        failures += run_r3("V-PCG-first jac1 switch=160", FU_GPU_AGMG_CYCLE_ADAPTIVE, "2048",
                           nullptr, nullptr, nullptr, "4", nullptr, nullptr);
        set_env_var("FAST_UNSTEADY_GPU_AMG_SMOOTHER", nullptr);
        set_env_var("FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS", nullptr);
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
        std::printf("\n(Skipped dw_500k.bin: file not found at %s)\n", kt0b_path);
    }

    std::printf("\n=== Summary: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
