// MIT License — The hierarchy rebuild on the device against the host's, bit for bit.
//
// Includes the plugin source to reach both builders. Every matrix is built by the host
// (`build_agmg_hierarchy`) and on the device (`rebuild_on_device`); all aggregates, patterns, source
// maps and FP64 values (0 ULP), inverse diagonals and smoother flags have to agree. Each handle then
// rebuilds for changed values, so that recycled buffers are covered too.

#include "agmg_plugin.cu"

#include <random>
#include <set>

static int g_fail = 0;

struct Upper {
    int32_t n = 0;
    std::vector<int32_t> ptr, col;
    std::vector<double> val;
};

using Edge = std::tuple<int32_t, int32_t, double>; // i < j, off-diagonal value

// Diagonal: `mass[i]` plus the magnitudes of the couplings of the row.
static Upper assemble(int32_t n, std::vector<Edge> edges, const std::vector<double>& mass) {
    std::sort(edges.begin(), edges.end());
    std::vector<double> d(mass);
    for (const auto& [i, j, v] : edges) {
        d[i] += std::fabs(v);
        d[j] += std::fabs(v);
    }
    Upper u;
    u.n = n;
    u.ptr.push_back(0);
    size_t e = 0;
    for (int32_t i = 0; i < n; ++i) {
        u.col.push_back(i);
        u.val.push_back(d[i]);
        for (; e < edges.size() && std::get<0>(edges[e]) == i; ++e) {
            u.col.push_back(std::get<1>(edges[e]));
            u.val.push_back(std::get<2>(edges[e]));
        }
        u.ptr.push_back(static_cast<int32_t>(u.col.size()));
    }
    return u;
}

enum Kind { EQUAL, ROUGH, NEAR_TIES, DRY, SIGNED, HUBS, ISOLATED, KINDS };
static const char* const kNames[KINDS] = {"equal couplings", "contrast 1e12", "near ties (1e-12)",
                                          "wet and dry", "mixed signs", "hubs", "isolated pairs"};

// Same pattern for every `seed`, other values.
static Upper make_matrix(Kind kind, int32_t nx, int32_t ny, int seed) {
    const int32_t n = nx * ny;
    std::mt19937_64 rng(1000 * kind + seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<Edge> edges;
    auto weight = [&](int32_t i, int32_t j) -> double {
        switch (kind) {
            case EQUAL: return -1.0;
            case ROUGH: return -std::pow(10.0, 12.0 * u01(rng) - 6.0);
            // The quality moves by twice the step here: neighbors in value tie, others do not, and
            // the pairing's rule is no longer an order.
            case NEAR_TIES: return -(1.0 + 3.5e-13 * std::floor(6.0 * u01(rng)));
            case DRY: {
                const double r = u01(rng);
                const bool dry = ((i / nx) / 7 + (i % nx) / 9 + seed) % 3 == 0 ||
                                 ((j / nx) / 7 + (j % nx) / 9 + seed) % 3 == 0;
                return dry ? 0.0 : -(0.1 + r);
            }
            // In every third patch the cells hold together in pairs only. Such a pair has no
            // neighbor after the first pairing and still needs a coarse row of its own.
            case ISOLATED: {
                const double w = -(0.1 + u01(rng));
                const bool apart = ((i / nx) / 7 + (i % nx) / 9 + seed) % 3 == 0 ||
                                   ((j / nx) / 7 + (j % nx) / 9 + seed) % 3 == 0;
                return (!apart || (j == i + 1 && (i % nx) % 2 == 0)) ? w : 0.0;
            }
            case SIGNED: return u01(rng) < 0.1 ? 0.05 * u01(rng) : -u01(rng);
            default: return -(0.5 + u01(rng));
        }
    };
    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            const int32_t i = y * nx + x;
            if (x + 1 < nx) edges.emplace_back(i, i + 1, weight(i, i + 1));
            if (y + 1 < ny) edges.emplace_back(i, i + nx, weight(i, i + nx));
        }
    }
    if (kind == HUBS) {
        // Rows with up to 90 near-equal couplings: more candidates than are ranked, and coarse rows
        // too long for registers.
        std::mt19937_64 fixed(7);
        std::set<std::pair<int32_t, int32_t>> have;
        for (const auto& e : edges) have.insert({std::get<0>(e), std::get<1>(e)});
        for (int32_t h = 0; h < n; h += 211) {
            for (int c = 0; c < 90; ++c) {
                const int32_t j = static_cast<int32_t>(fixed() % n);
                if (j == h) continue;
                const std::pair<int32_t, int32_t> p{std::min(h, j), std::max(h, j)};
                if (have.insert(p).second) edges.emplace_back(p.first, p.second, -(0.9 + 0.1 * u01(rng)));
            }
        }
    }
    std::vector<double> mass(n);
    for (double& m : mass) m = (kind == EQUAL || kind == NEAR_TIES) ? 0.01 : 1e-3 * (1.0 + u01(rng));
    return assemble(n, std::move(edges), mass);
}

// The fixture publishes a finished matrix to potentially several nonblocking
// solver streams. A pageable host upload may return after staging, before DMA.
static void upload_upper(double* d_upper, const std::vector<double>& values) {
    cudaError_t err = cudaMemcpyAsync(d_upper, values.data(), values.size() * sizeof(double),
                                      cudaMemcpyHostToDevice, nullptr);
    if (err == cudaSuccess) err = cudaStreamSynchronize(nullptr);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "upper upload failed: %s\n", cudaGetErrorString(err));
        std::exit(2);
    }
}

template <class T>
static std::vector<T> from_device(const T* d_p, size_t count) {
    std::vector<T> v(count);
    if (count && cudaMemcpy(v.data(), d_p, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("copy from the device failed\n");
        std::exit(2);
    }
    return v;
}

template <class T>
static bool same(const char* what, int l, const std::vector<T>& want, const T* d_got) {
    const std::vector<T> got = from_device(d_got, want.size());
    if (want.empty() || std::memcmp(want.data(), got.data(), want.size() * sizeof(T)) == 0) return true;
    size_t at = 0, count = 0;
    for (size_t k = want.size(); k-- > 0;) {
        if (std::memcmp(&want[k], &got[k], sizeof(T)) != 0) { at = k; ++count; }
    }
    std::printf("    level %d %s: %zu of %zu differ, first at %zu\n", l, what, count, want.size(), at);
    return false;
}

static bool compare(FuGpuAgmgHandle* h, const std::vector<double>& upper) {
    HostTeam team(h->upper_n);
    HostCsr fine;
    std::vector<int32_t> map;
    std::vector<uint8_t> in_full;
    std::string err;
    if (expand_upper_to_full_csr(h->upper_n, h->upper_row_ptr, h->upper_col_idx, upper.data(), fine,
                                 map, in_full, team, &err) != FU_GPU_AGMG_OK) return false;
    const std::vector<HostLevel> want =
        build_agmg_hierarchy(std::move(fine), h->cfg.beta, h->cfg.mu_max, h->cfg.coarsest_max,
                             MAX_LEVELS, team, nullptr);
    if (static_cast<int>(want.size()) != h->num_levels) {
        std::printf("    %d levels, host has %zu\n", h->num_levels, want.size());
        return false;
    }
    bool ok = true;
    for (int l = 0; l < h->num_levels; ++l) {
        const HostLevel& w = want[l];
        const DevLevel& g = h->levels[l];
        if (w.A.n != g.n || w.A.nnz != g.nnz || w.n_coarse != g.n_coarse || w.n_src != g.src_idx_len) {
            std::printf("    level %d sizes differ\n", l);
            return false;
        }
        // Zeros may differ in sign: the device adds to 0.0, the host starts from the first value.
        std::vector<double> val(w.A.val), jac(w.A.n), l1(w.A.n);
        for (double& v : val) if (v == 0.0) v = 0.0;
        for (int32_t i = 0; i < w.A.n; ++i) {
            double off = 0.0;
            for (int32_t k = w.A.row_ptr[i]; k < w.A.row_ptr[i + 1]; ++k)
                if (w.A.col_idx[k] != i) off += std::fabs(w.A.val[k]);
            const double d = w.A.diag[i];
            jac[i] = d > 1e-300 ? 1.0 / d : 0.0;
            l1[i] = d + off > 1e-300 ? 1.0 / (d + off) : 0.0;
        }
        ok &= same("row_ptr", l, w.A.row_ptr, g.d_row_ptr);
        ok &= same("col_idx", l, w.A.col_idx, g.d_col_idx);
        ok &= same("diag_pos", l, w.A.diag_pos, g.d_diag_pos);
        ok &= same("val", l, val, g.d_val);
        ok &= same("diag", l, w.A.diag, g.d_diag);
        ok &= same("jac_inv_d", l, jac, g.d_jac_inv_d);
        ok &= same("l1_inv_d", l, l1, g.d_l1_inv_d);
        if (l > 0) {
            ok &= same("src_ptr", l, w.coarse_src_ptr, g.d_src_ptr);
            ok &= same("src_idx", l, w.coarse_src_idx, g.d_src_idx);
        }
        if (l + 1 < h->num_levels) {
            ok &= same("agg", l, w.agg, g.d_agg);
            ok &= same("agg_ptr", l, w.agg_ptr, g.d_agg_ptr);
            ok &= same("agg_members", l, w.agg_members, g.d_agg_members);
        }
        if (h->level_uses_f32(l) && h->use_q16() && w.A.m_matrix != g.q16_is_m_matrix) {
            std::printf("    level %d M-matrix flag differs\n", l);
            ok = false;
        }
    }
    return ok;
}

static void run_case(Kind kind, int32_t nx, int32_t ny, int32_t tail) {
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    FuGpuAgmgHandle* h = nullptr;
    if (fu_gpu_agmg_create(&cfg, &h) != FU_GPU_AGMG_OK) {
        std::printf("no usable device\n");
        std::exit(2);
    }
    fu_agmg_internal::set_vram_active(h, true);
    h->device_setup_min = 1;
    h->device_setup_tail = tail;
    bool ok = true;
    int32_t n = 0, nl = 0;
    double ms_dev = 0.0, ms_host = 0.0;
    int scans = 0;
    for (int seed = 0; seed < 3; ++seed) {
        const Upper u = make_matrix(kind, nx, ny, seed);
        n = u.n;
        if (seed == 0 && fu_gpu_agmg_analyze(h, u.n, u.ptr.data(), u.col.data()) != FU_GPU_AGMG_OK) {
            ok = false;
            break;
        }
        double* d_upper = nullptr;
        cudaMalloc(&d_upper, u.val.size() * sizeof(double));
        upload_upper(d_upper, u.val);
        double ms = 0.0;
        const uint64_t before = h->rebuild_times.on_device;
        const int32_t rc = fu_agmg_internal::rebuild_from_device_upper(h, d_upper, ms);
        if (rc != FU_GPU_AGMG_OK || h->rebuild_times.on_device != before + 1) {
            std::printf("    rebuild rc %d, on the device: %s (%s)\n", rc,
                        h->rebuild_times.on_device != before ? "yes" : "no", h->last_error.c_str());
            ok = false;
        } else {
            ok &= compare(h, u.val);
            nl = h->num_levels;
            scans += h->setup_scan_passes;
            if (seed == 2) ms_dev = ms;
        }
        if (seed == 2) { // The same values on the host path, for the time only.
            h->setup_side = FuGpuAgmgHandle::SETUP_ON_HOST;
            fu_agmg_internal::rebuild_from_device_upper(h, d_upper, ms_host);
            ok &= compare(h, u.val);
        }
        cudaFree(d_upper);
    }
    // The exact scan has to be exercised where rows cannot be ranked.
    if ((kind == NEAR_TIES || (kind == HUBS && n < 10000)) && scans == 0) {
        std::printf("    no row was scanned\n");
        ok = false;
    }
    std::printf("%s  %-18s n=%-8d tail=%-5d levels=%d scan passes=%d  host %.1f ms, device %.1f ms\n",
                ok ? "PASS" : "FAIL", kNames[kind], n, tail, nl, scans, ms_host, ms_dev);
    if (!ok) ++g_fail;
    fu_gpu_agmg_destroy(h);
}

// A value the host refuses gives the host's error, and the handle works again afterwards.
static void run_refusal() {
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    FuGpuAgmgHandle* h = nullptr;
    fu_gpu_agmg_create(&cfg, &h);
    fu_agmg_internal::set_vram_active(h, true);
    h->device_setup_min = 1;
    Upper u = make_matrix(ROUGH, 90, 80, 0);
    fu_gpu_agmg_analyze(h, u.n, u.ptr.data(), u.col.data());
    double* d_upper = nullptr;
    cudaMalloc(&d_upper, u.val.size() * sizeof(double));
    auto rebuild = [&]() {
        double ms = 0.0;
        upload_upper(d_upper, u.val);
        return fu_agmg_internal::rebuild_from_device_upper(h, d_upper, ms);
    };
    bool ok = rebuild() == FU_GPU_AGMG_OK;
    const double keep = u.val[u.ptr[4321]];
    u.val[u.ptr[4321]] = -1.0;
    ok &= rebuild() == FU_GPU_AGMG_ERR_ZERO_PIVOT;
    u.val[u.ptr[4321]] = keep;
    ok &= rebuild() == FU_GPU_AGMG_OK && compare(h, u.val);
    std::printf("%s  refused pivot\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    cudaFree(d_upper);
    fu_gpu_agmg_destroy(h);
}

// By default a storm alone on the card rebuilds there, and storms that share it on the host.
static void run_choice() {
    const Upper u = make_matrix(ROUGH, 90, 80, 0);
    double* d_upper = nullptr;
    cudaMalloc(&d_upper, u.val.size() * sizeof(double));
    upload_upper(d_upper, u.val);
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    FuGpuAgmgHandle* h[2] = {nullptr, nullptr};
    bool ok = true;
    for (auto*& p : h) {
        ok &= fu_gpu_agmg_create(&cfg, &p) == FU_GPU_AGMG_OK;
        fu_agmg_internal::set_vram_active(p, true);
        p->device_setup_min = 1;
        fu_gpu_agmg_analyze(p, u.n, u.ptr.data(), u.col.data());
    }
    auto on_device = [&](FuGpuAgmgHandle* p) {
        double ms = 0.0;
        const uint64_t before = p->rebuild_times.on_device;
        ok &= fu_agmg_internal::rebuild_from_device_upper(p, d_upper, ms) == FU_GPU_AGMG_OK;
        ok &= compare(p, u.val);
        return p->rebuild_times.on_device != before;
    };
    ok &= on_device(h[0]);
    ok &= !on_device(h[1]) && !on_device(h[0]);
    fu_gpu_agmg_destroy(h[1]);
    ok &= on_device(h[0]);
    fu_gpu_agmg_destroy(h[0]);
    cudaFree(d_upper);
    std::printf("%s  choice of side\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

// Two successive sub-threshold changes must be compared with the last
// complete Galerkin product, even when the earlier change was skipped.
static void run_selective() {
    using namespace fu_agmg_internal;
    FuGpuAgmgConfig cfg{};
    cfg.abi_version = FU_GPU_AGMG_ABI_VERSION;
    FuGpuAgmgHandle* h = nullptr;
    if (fu_gpu_agmg_create(&cfg, &h) != FU_GPU_AGMG_OK) std::exit(2);
    set_vram_active(h, true);
    set_selective_refresh(h, true);
    Upper u = make_matrix(EQUAL, 97, 83, 0);
    double *upper = nullptr, *weights = nullptr;
    uint8_t* cand = nullptr;
    if (fu_gpu_agmg_analyze(h, u.n, u.ptr.data(), u.col.data()) != FU_GPU_AGMG_OK ||
        cudaMalloc(&upper, u.val.size() * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&weights, u.n * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&cand, u.n) != cudaSuccess) std::exit(2);
    upload_upper(upper, u.val);
    upload_upper(weights, std::vector<double>(u.n, 200.0));
    double ms = 0.0;
    if (set_certified_stop(h, weights, 1e-6) != FU_GPU_AGMG_OK ||
        set_certified_stop_mode(h, FU_CERT_SCHUR_COLLATZ, cand, u.n) != FU_GPU_AGMG_OK ||
        rebuild_from_device_upper(h, upper, ms) != FU_GPU_AGMG_OK || h->num_levels < 2 ||
        cudaStreamSynchronize(h->stream) != cudaSuccess) std::exit(2);
    const auto coarse = from_device(h->levels[1].d_val, h->levels[1].nnz);
    const auto baseline = u.val;
    h->coarse_iters = 8;
    auto refresh = [&]() {
        upload_upper(upper, u.val);
        bool bad = false;
        int32_t newly_nonzero = 0;
        return h->refresh_galerkin_device_only(upper, ms, bad, newly_nonzero) == FU_GPU_AGMG_OK && !bad;
    };
    u.val[0] *= 1.0006;
    u.val[1] *= 0.9994;
    bool ok = refresh() && h->reused_coarse && from_device(h->levels[0].d_diag, 1)[0] == u.val[0] &&
              same("unchanged coarse", 1, coarse, h->levels[1].d_val) &&
              same("unchanged baseline", 0, baseline, h->d_upper_val);
    u.val[1] = baseline[1] * 0.9988;
    ok = ok && refresh() && !h->reused_coarse && same("new baseline", 0, u.val, h->d_upper_val);
    h->coarse_iters = 8;
    u.val[0] *= 1.002;
    ok = ok && refresh() && !h->reused_coarse;
    const auto counts = refresh_counts(h);
    ok = ok && counts.skipped == 1 && counts.full == 3;
    std::printf("%s  selective refresh, cumulative edge drift and diagonal change\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    fu_gpu_agmg_destroy(h);
    cudaFree(upper);
    cudaFree(weights);
    cudaFree(cand);
}

int main() {
    for (int k = 0; k < KINDS; ++k) {
        run_case(static_cast<Kind>(k), 97, 83, 64);
        run_case(static_cast<Kind>(k), 311, 257, 4096);
    }
    run_case(ROUGH, 1000, 700, 4096);
    run_case(DRY, 1000, 700, 4096);
    run_refusal();
    run_selective();
    run_choice();
    std::printf("failures: %d\n", g_fail);
    return g_fail ? 1 : 0;
}
