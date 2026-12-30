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

#ifndef FU_GPU_AGMG_EXPORTS
#define FU_GPU_AGMG_EXPORTS
#endif
#include "agmg_plugin.h"
#include "agmg_internal.h"
#include "selective_refresh.h"
#include "env_settings.h"
#include "krylov_check.h"
#include "rebuild_backoff.h"
#include "cert_enclosure.h"

#include <cuda_runtime.h>
#include "cuda_device_scope.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace {

thread_local std::string g_last_error;

static void set_error(std::string* slot, const std::string& msg) {
    g_last_error = msg;
    if (slot) *slot = msg;
}

// ---- Cards and drivers this file can run on ----------------------------------------------------
// The file carries machine code for the architectures it was built for, and PTX for the newest of
// them (a newer card compiles the PTX at load). __CUDA_ARCH_LIST__ is nvcc's own list of the
// architectures ("750,800,900"). A card outside that list, or a driver too old for this runtime or
// for that compile, must stop the run with a message that names the cause and the remedy. The
// engine prints the message and refuses the run; it does not continue on another solver.
#define FU_STR2(...) #__VA_ARGS__
#define FU_STR(...) FU_STR2(__VA_ARGS__)
#ifdef __CUDA_ARCH_LIST__
static const char kBuiltForArchs[] = FU_STR(__CUDA_ARCH_LIST__);
#else
static const char kBuiltForArchs[] = "";
#endif

// "750,800,900" -> "7.5, 8.0, 9.0"
static std::string built_for_text() {
    std::string out;
    const char* p = kBuiltForArchs;
    while (*p) {
        int v = 0;
        while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
        char one[16];
        std::snprintf(one, sizeof(one), "%d.%d", v / 100, (v / 10) % 10);
        if (!out.empty()) out += ", ";
        out += one;
        while (*p && !(*p >= '0' && *p <= '9')) ++p;
    }
    return out.empty() ? std::string("(not recorded)") : out;
}

// 12040 -> "12.4"; 0 (no driver found) -> "none".
static std::string cuda_version_text(int v) {
    if (v <= 0) return "none";
    char b[32];
    std::snprintf(b, sizeof(b), "%d.%d", v / 1000, (v % 1000) / 10);
    return b;
}

static const char kDriverNeeds[] =
    "an NVIDIA driver for CUDA 12 (Linux 525.60.13 or newer, Windows 528.33 or newer; "
    "Linux 550.54.15 or newer, Windows 551.78 or newer, for a card that compiles this file's PTX)";

// The text for the errors that mean "this card or this driver cannot run this file"; "" for any other
// error.
static std::string explain_cuda_error(cudaError_t err) {
    if (err != cudaErrorNoKernelImageForDevice && err != cudaErrorInsufficientDriver &&
        err != cudaErrorUnsupportedPtxVersion && err != cudaErrorCallRequiresNewerDriver) {
        return std::string();
    }
    int drv = 0;
    cudaDriverGetVersion(&drv);
    int dev = 0;
    cudaDeviceProp prop{};
    const bool have_card = cudaGetDevice(&dev) == cudaSuccess &&
                           cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
    (void)cudaGetLastError();
    const std::string driver = cuda_version_text(drv);
    char buf[1024];
    if (err == cudaErrorInsufficientDriver) {
        std::snprintf(buf, sizeof(buf),
                      "the NVIDIA driver is missing or too old for this plugin (the driver reports CUDA %s; "
                      "\"none\" means no driver was found). It needs %s.",
                      driver.c_str(), kDriverNeeds);
    } else if (err == cudaErrorNoKernelImageForDevice) {
        if (have_card) {
            std::snprintf(buf, sizeof(buf),
                          "GPU '%s' (compute capability %d.%d) is not supported by this plugin file: it holds code "
                          "for compute capability %s, plus PTX for the newest of them, which a newer card compiles "
                          "at load (the driver reports CUDA %s). To use this card, build the plugin for it "
                          "(CUDA_ARCH=sm_%d%d with build_plugin.sh, or -Arch sm_%d%d with build_plugin.ps1).",
                          prop.name, prop.major, prop.minor, built_for_text().c_str(), driver.c_str(),
                          prop.major, prop.minor, prop.major, prop.minor);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "this GPU is not supported by this plugin file: it holds code for compute capability "
                          "%s, plus PTX for the newest of them (the driver reports CUDA %s).",
                          built_for_text().c_str(), driver.c_str());
        }
    } else {
        std::snprintf(buf, sizeof(buf),
                      "the NVIDIA driver (it reports CUDA %s) cannot compile the PTX in this plugin file for %s"
                      ", or lacks a feature this CUDA 12.4 build needs. Update the driver: it needs %s.",
                      driver.c_str(), have_card ? prop.name : "this GPU", kDriverNeeds);
    }
    return buf;
}

static std::string no_device_message(cudaError_t err) {
    if (err == cudaSuccess) return "no CUDA-capable GPU detected";
    const std::string why = explain_cuda_error(err);
    return std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err) +
           (why.empty() ? std::string() : ". " + why);
}

static int32_t cuda_fail(std::string* slot, cudaError_t err, const char* expr, int line) {
    {
        const std::string why = explain_cuda_error(err);
        if (!why.empty()) {
            set_error(slot, why);
            return FU_GPU_AGMG_ERR_CUDA;
        }
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error at agmg_plugin.cu:%d (%s): %s",
                  line, expr, cudaGetErrorString(err));
    set_error(slot, buf);
    return FU_GPU_AGMG_ERR_CUDA;
}

// Propagate a checked nested launch without discarding the original diagnostic.
#define GPU_RETURN_IF_ERROR(call)                  \
    do {                                           \
        const int32_t rc__ = (call);               \
        if (rc__ != FU_GPU_AGMG_OK) return rc__;   \
    } while (0)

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

// Wall time of each stage of the hierarchy rebuilds of one handle. Printed when the handle is
// destroyed if FAST_UNSTEADY_GPU_REBUILD_STATS is set. In a rebuild on the device, LISTS is the
// device's part of the pairing with its download, PAIRWISE the host's greedy loop, and GALERKIN the
// device products (`agmg_setup.cuh`).
struct RebuildTimes {
    enum Stage { READBACK, EXPAND, LISTS, PAIRWISE, GALERKIN, LOCK, RELEASE, UPLOAD, FINISH, STAGES };
    double ms[STAGES] = {};
    uint64_t rebuilds = 0;
    uint64_t on_device = 0;

    void add(const RebuildTimes& other) {
        for (int s = 0; s < STAGES; ++s) ms[s] += other.ms[s];
        rebuilds += other.rebuilds;
        on_device += other.on_device;
    }

    void print(const char* label) const {
        if (rebuilds == 0 || !fu_env::flag_on("FAST_UNSTEADY_GPU_REBUILD_STATS")) return;
        double total = 0.0;
        for (double v : ms) total += v;
        std::fprintf(stderr,
                     "%s rebuilds: %llu (%llu on the device), %.1f ms total; readback %.1f, expand "
                     "%.1f, lists %.1f, pairwise %.1f, galerkin %.1f, lock %.1f, release %.1f, "
                     "upload %.1f, finish %.1f\n",
                     label, static_cast<unsigned long long>(rebuilds),
                     static_cast<unsigned long long>(on_device), total, ms[READBACK], ms[EXPAND],
                     ms[LISTS], ms[PAIRWISE], ms[GALERKIN], ms[LOCK], ms[RELEASE], ms[UPLOAD], ms[FINISH]);
    }
};

// Charges the time since the previous mark to a stage; a null target costs nothing.
struct RebuildClock {
    RebuildTimes* times;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    explicit RebuildClock(RebuildTimes* t) : times(t) {}
    // STAGES drops the time: another clock has charged it.
    void mark(RebuildTimes::Stage stage) {
        if (!times) return;
        const auto now = std::chrono::steady_clock::now();
        if (stage != RebuildTimes::STAGES) times->ms[stage] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
};

// ============================================================================
// Host CSR & Unscaled FP64 Notay Double-Pairwise Aggregation
// ============================================================================

// CPUs this process may run on.
static int host_cpus() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

// Worker threads of one hierarchy rebuild. They live only as long as the rebuild, and concurrent
// rebuilds (ensemble storms) split the CPUs. Every use below gives the same result for any number
// of threads.
class HostTeam {
  public:
    // Team for a matrix of `rows` rows; a small one is done before extra threads would start.
    explicit HostTeam(int32_t rows) {
        const int active = live().fetch_add(1) + 1;
        int n = (rows < 16384) ? 1 : std::min(8, std::max(1, host_cpus() / active));
        fu_env::Reader env;
        read_size(env, n);
        size_ = n;
        for (int w = 1; w < n; ++w) workers_.emplace_back([this, w] { work(w); });
    }
    ~HostTeam() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : workers_) t.join();
        live().fetch_sub(1);
    }
    HostTeam(const HostTeam&) = delete;
    HostTeam& operator=(const HostTeam&) = delete;

    int size() const { return size_; }

    // The team size of the environment. A handle is not created when it is unusable.
    static void read_size(fu_env::Reader& env, int& n) {
        env.integer("FAST_UNSTEADY_GPU_AMG_HOST_THREADS", 1, 64, n);
    }

    // Calls f(part, worker) once for every part in [0, parts), then returns.
    void run(int parts, const std::function<void(int, int)>& f) {
        if (size_ == 1 || parts <= 1) {
            for (int p = 0; p < parts; ++p) f(p, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            job_ = &f;
            parts_ = parts;
            next_.store(0);
            busy_ = size_ - 1;
            ++round_;
        }
        wake_.notify_all();
        for (int p = next_++; p < parts; p = next_++) f(p, 0);
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return busy_ == 0; });
    }

    // Calls f(begin, end) over [0, n) in contiguous pieces.
    template <class F>
    void rows(int32_t n, const F& f) {
        const int parts = split(n);
        run(parts, [&](int p, int) { f(first(n, parts, p), first(n, parts, p + 1)); });
    }

    // Pieces for `n` rows: one when the work is too small to share.
    int split(int32_t n) const {
        return (size_ == 1 || n < 16384) ? 1 : std::min(4 * size_, n / 4096);
    }
    static int32_t first(int32_t n, int parts, int p) {
        return static_cast<int32_t>(static_cast<int64_t>(n) * p / parts);
    }

  private:
    static std::atomic<int>& live() {
        static std::atomic<int> count{0};
        return count;
    }
    void work(int worker) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(m_);
        while (true) {
            wake_.wait(lock, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            const auto* f = job_;
            const int parts = parts_;
            lock.unlock();
            for (int p = next_++; p < parts; p = next_++) (*f)(p, worker);
            lock.lock();
            if (--busy_ == 0) done_.notify_one();
        }
    }

    int size_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(int, int)>* job_ = nullptr;
    std::atomic<int> next_{0};
    int parts_ = 0;
    int busy_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

// The smoother's inverse diagonals are computed on the device from the uploaded pattern.
struct HostCsr {
    int32_t n = 0;
    int32_t nnz = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> val;
    std::vector<double> diag;
    std::vector<int32_t> diag_pos;
    // Every diagonal above 1e-300 and no positive off-diagonal.
    bool m_matrix = false;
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
    // Lengths of `agg_members` and `coarse_src_idx`. A level built on the device has these and the
    // sizes in `A`, and empty arrays.
    int32_t n_members = 0;
    int32_t n_src = 0;
};

static void populate_csr_diags(HostCsr& M, HostTeam& team) {
    M.diag.resize(static_cast<size_t>(M.n));
    M.diag_pos.resize(static_cast<size_t>(M.n));
    std::atomic<bool> m_matrix{true};
    team.rows(M.n, [&](int32_t begin, int32_t end) {
        bool is_m = true;
        for (int32_t i = begin; i < end; ++i) {
            double d = 1.0;
            int32_t dpos = M.row_ptr[i];
            for (int32_t k = M.row_ptr[i]; k < M.row_ptr[i + 1]; ++k) {
                if (M.col_idx[k] == i) {
                    d = M.val[k];
                    dpos = k;
                } else if (M.val[k] > 0.0) {
                    is_m = false;
                }
            }
            M.diag[i] = d;
            M.diag_pos[i] = dpos;
            if (!(d > 1e-300)) is_m = false;
        }
        if (!is_m) m_matrix.store(false);
    });
    M.m_matrix = m_matrix.load();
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
                                        HostTeam& team,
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
    populate_csr_diags(out, team);
    return FU_GPU_AGMG_OK;
}

// New values on the pattern `expand_upper_to_full_csr` built: the pattern keeps every off-diagonal,
// so it never changes. Returns false when a value would be refused; the caller then expands again
// to get the error.
static bool refill_full_csr(HostCsr& A,
                            const std::vector<int32_t>& full_from_upper,
                            const double* u_val,
                            HostTeam& team) {
    std::atomic<bool> valid{true}, m_matrix{true};
    team.rows(A.n, [&](int32_t begin, int32_t end) {
        bool ok = true, is_m = true;
        for (int32_t i = begin; i < end; ++i) {
            for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                const double v = u_val[full_from_upper[k]];
                A.val[k] = v;
                if (!std::isfinite(v)) ok = false;
                if (k != A.diag_pos[i] && v > 0.0) is_m = false;
            }
            const double d = A.val[A.diag_pos[i]];
            A.diag[i] = d;
            if (!(d > 0.0)) ok = false;
            if (!(d > 1e-300)) is_m = false;
        }
        if (!ok) valid.store(false);
        if (!is_m) m_matrix.store(false);
    });
    A.m_matrix = m_matrix.load();
    return valid.load();
}

// Coarse matrix of the aggregation `agg`. Each coarse entry adds its fine entries in the order
// "aggregate members, then row entries", which the device refresh repeats through the source map.
static HostCsr build_galerkin_boolean(const HostCsr& A,
                                      const std::vector<int32_t>& agg,
                                      int32_t n_c,
                                      std::vector<int32_t>& agg_ptr,
                                      std::vector<int32_t>& agg_members,
                                      HostTeam& team,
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

    const bool build_map = (out_src_ptr != nullptr && out_src_idx != nullptr);

    // Each piece is a run of coarse rows with its own output, joined in row order below. Offsets in
    // `src_end` count from the start of the piece.
    struct Piece {
        std::vector<int32_t> col, src_end, src;
        std::vector<double> val;
    };
    // Per-worker accumulator over coarse columns. `marker` holds the last coarse row that touched a
    // column; rows are unique across pieces, so a worker can reuse it.
    struct Accumulator {
        std::vector<int32_t> marker, cnt, cursor, cols;
        std::vector<double> acc;
        std::vector<std::pair<int32_t, int32_t>> pairs;
    };
    const int parts = team.split(n_c);
    std::vector<Piece> pieces(static_cast<size_t>(parts));
    std::vector<Accumulator> accs(static_cast<size_t>(team.size()));

    team.run(parts, [&](int part, int worker) {
        const int32_t begin = HostTeam::first(n_c, parts, part);
        const int32_t end = HostTeam::first(n_c, parts, part + 1);
        Piece& out = pieces[static_cast<size_t>(part)];
        Accumulator& w = accs[static_cast<size_t>(worker)];
        if (w.marker.empty()) {
            w.marker.assign(static_cast<size_t>(n_c), -1);
            w.acc.resize(static_cast<size_t>(n_c));
            if (build_map) {
                w.cnt.resize(static_cast<size_t>(n_c));
                w.cursor.resize(static_cast<size_t>(n_c));
            }
        }
        const size_t guess = static_cast<size_t>(end - begin) * 8;
        out.col.reserve(guess);
        out.val.reserve(guess);
        if (build_map) {
            out.src_end.reserve(guess);
            out.src.reserve(2 * guess);
        }
        for (int32_t I = begin; I < end; ++I) {
            w.cols.clear();
            w.pairs.clear();
            for (int32_t p = agg_ptr[I]; p < agg_ptr[I + 1]; ++p) {
                const int32_t i = agg_members[p];
                for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                    const int32_t J = agg[A.col_idx[k]];
                    if (J < 0) continue;
                    if (w.marker[J] != I) {
                        w.marker[J] = I;
                        w.acc[J] = A.val[k];
                        if (build_map) w.cnt[J] = 1;
                        w.cols.push_back(J);
                    } else {
                        w.acc[J] += A.val[k];
                        if (build_map) w.cnt[J]++;
                    }
                    if (build_map) w.pairs.push_back({J, k});
                }
            }
            std::sort(w.cols.begin(), w.cols.end());
            int32_t total_src = static_cast<int32_t>(out.src.size());
            int32_t kept = 0;
            for (int32_t J : w.cols) {
                const double v = w.acc[J];
                if (build_map || J == I || v != 0.0) {
                    out.col.push_back(J);
                    out.val.push_back(v);
                    ++kept;
                    if (build_map) {
                        w.cursor[J] = total_src;
                        total_src += w.cnt[J];
                        out.src_end.push_back(total_src);
                    }
                }
            }
            if (build_map) {
                out.src.resize(static_cast<size_t>(total_src));
                for (const auto& pr : w.pairs) {
                    out.src[static_cast<size_t>(w.cursor[pr.first]++)] = pr.second;
                }
            }
            Ac.row_ptr[I + 1] = kept;
        }
    });

    for (int32_t I = 0; I < n_c; ++I) Ac.row_ptr[I + 1] += Ac.row_ptr[I];
    Ac.nnz = Ac.row_ptr[n_c];
    std::vector<size_t> src_at(static_cast<size_t>(parts) + 1, 0);
    for (int p = 0; p < parts; ++p) src_at[p + 1] = src_at[p] + pieces[p].src.size();
    Ac.col_idx.resize(static_cast<size_t>(Ac.nnz));
    Ac.val.resize(static_cast<size_t>(Ac.nnz));
    if (build_map) {
        out_src_ptr->resize(static_cast<size_t>(Ac.nnz) + 1);
        (*out_src_ptr)[0] = 0;
        out_src_idx->resize(src_at[parts]);
    }
    team.run(parts, [&](int part, int) {
        const Piece& in = pieces[static_cast<size_t>(part)];
        const size_t at = static_cast<size_t>(Ac.row_ptr[HostTeam::first(n_c, parts, part)]);
        std::copy(in.col.begin(), in.col.end(), Ac.col_idx.begin() + at);
        std::copy(in.val.begin(), in.val.end(), Ac.val.begin() + at);
        if (build_map) {
            const int32_t base = static_cast<int32_t>(src_at[part]);
            for (size_t k = 0; k < in.src_end.size(); ++k) {
                (*out_src_ptr)[at + k + 1] = base + in.src_end[k];
            }
            std::copy(in.src.begin(), in.src.end(), out_src_idx->begin() + src_at[part]);
        }
    });
    populate_csr_diags(Ac, team);
    return Ac;
}

// State of one row in the greedy pairing, kept together because the pairing visits rows in an
// order that has little to do with their numbering.
struct PairRow {
    int32_t prev, next; // neighbors in the bucket of rows with this `deg`
    int32_t deg;        // unpaired neighbors that couple strongly to this row
    int32_t agg;        // -2 = unpaired, -1 = no negative off-diagonal, else the pair number
    double strong;      // beta * largest negative off-diagonal magnitude
    double row_sum;
    double diag;
};

static int32_t single_pairwise_pass(const HostCsr& A,
                                    double beta,
                                    double mu_max,
                                    std::vector<int32_t>& agg_out,
                                    HostTeam& team) {
    const int32_t n = A.n;
    std::vector<PairRow> rows(static_cast<size_t>(n));
    std::vector<std::atomic<int32_t>> degrees(static_cast<size_t>(n));

    team.rows(n, [&](int32_t begin, int32_t end) {
        for (int32_t i = begin; i < end; ++i) {
            double mo = 0.0, rs = 0.0;
            for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                int32_t j = A.col_idx[k];
                double v = A.val[k];
                rs += v;
                if (j != i && -v > mo) mo = -v;
            }
            PairRow& r = rows[i];
            r.prev = -1;
            r.next = -1;
            r.agg = (mo <= 0.0) ? -1 : -2;
            r.strong = beta * mo;
            r.row_sum = (rs > 0.0) ? rs : 0.0;
            r.diag = A.diag[i];
            degrees[i].store(0, std::memory_order_relaxed);
        }
    });

    auto quality_mu = [&](const PairRow& a, const PairRow& b, double w) -> double {
        double ai = a.diag, aj = b.diag;
        double si = a.row_sum, sj = b.row_sum;
        double s_harm = (si + sj > 0.0) ? (si * sj / (si + sj)) : 0.0;
        double a_harm = (ai + aj > 0.0) ? (ai * aj / (ai + aj)) : 0.0;
        double denom = w + s_harm;
        return (denom > 1e-300) ? (a_harm / denom) : 1e30;
    };

    // Integer counts, so the order of the increments does not matter.
    const bool shared = team.split(n) > 1;
    team.rows(n, [&](int32_t begin, int32_t end) {
        for (int32_t i = begin; i < end; ++i) {
            if (rows[i].agg == -1) continue;
            const double strong = rows[i].strong;
            for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                int32_t j = A.col_idx[k];
                if (j == i || !(-A.val[k] >= strong) || rows[j].agg == -1) continue;
                if (shared) {
                    degrees[j].fetch_add(1, std::memory_order_relaxed);
                } else {
                    degrees[j].store(degrees[j].load(std::memory_order_relaxed) + 1,
                                     std::memory_order_relaxed);
                }
            }
        }
    });
    int32_t max_m = 0;
    for (int32_t i = 0; i < n; ++i) {
        rows[i].deg = degrees[i].load(std::memory_order_relaxed);
        max_m = std::max(max_m, rows[i].deg);
    }

    std::vector<int32_t> head(static_cast<size_t>(max_m) + 1, -1);
    auto bucket_insert = [&](int32_t u, int32_t d) {
        int32_t h = head[d];
        rows[u].prev = -1;
        rows[u].next = h;
        if (h >= 0) rows[h].prev = u;
        head[d] = u;
    };
    auto bucket_remove = [&](int32_t u, int32_t d) {
        int32_t p = rows[u].prev, nx = rows[u].next;
        if (p >= 0) rows[p].next = nx;
        else head[d] = nx;
        if (nx >= 0) rows[nx].prev = p;
        rows[u].prev = -1;
        rows[u].next = -1;
    };

    for (int32_t i = n - 1; i >= 0; --i) {
        if (rows[i].agg == -2) bucket_insert(i, rows[i].deg);
    }

    int32_t n_agg = 0;
    int32_t cur_min_m = 0;

    auto decrement_neighbors = [&](int32_t u) {
        const double strong = rows[u].strong;
        for (int32_t k = A.row_ptr[u]; k < A.row_ptr[u + 1]; ++k) {
            int32_t v = A.col_idx[k];
            if (v == u || rows[v].agg != -2) continue;
            if (-A.val[k] >= strong && rows[v].deg > 0) {
                int32_t old_d = rows[v].deg;
                bucket_remove(v, old_d);
                rows[v].deg = old_d - 1;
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
        const PairRow& ri = rows[i];
        for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int32_t j = A.col_idx[k];
            if (j == i || rows[j].agg != -2) continue;
            double w = -A.val[k];
            if (w < ri.strong) continue;
            double mu = quality_mu(ri, rows[j], w);
            if (mu > mu_max) continue;
            int32_t prio = (w >= rows[j].strong) ? 2 : 1;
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
            bucket_remove(best_j, rows[best_j].deg);
            rows[i].agg = n_agg;
            rows[best_j].agg = n_agg;
            n_agg++;
            decrement_neighbors(i);
            decrement_neighbors(best_j);
        } else {
            rows[i].agg = n_agg++;
            decrement_neighbors(i);
        }
    }
    agg_out.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) agg_out[i] = rows[i].agg;
    return n_agg;
}

// Give every pass-1 aggregate the second pass left out (-1) its own coarse row. A pair of cells
// joined only to each other has no neighbour after the first pass; left out of the coarse grid, its
// common mode has only the fine smoother, which damps it by storage over conductance a sweep (the
// host's `keep_isolated_aggregates`, `amg.rs`). Both rebuilds, host and device, call this.
static int32_t keep_isolated_aggregates(int32_t* agg2, int32_t n1, int32_t count) {
    for (int32_t i = 0; i < n1; ++i) {
        if (agg2[i] < 0) agg2[i] = count++;
    }
    return count;
}

// Most polish passes after a solve whose true residual misses tolerance.
static constexpr int POLISH_ROUNDS = 8;
// Rounds, and iterations in each, that a solution failing the enclosure check gets to pass it.
static constexpr int ENCLOSURE_ROUNDS = 3;
static constexpr int ENCLOSURE_ITERS = 8;

static std::vector<HostLevel> build_agmg_hierarchy(HostCsr&& fine_a,
                                                   double beta,
                                                   double mu_max,
                                                   int32_t coarsest_max,
                                                   int32_t max_levels,
                                                   HostTeam& team,
                                                   RebuildTimes* times) {
    RebuildClock clock(times);
    std::vector<HostLevel> levels;
    HostLevel lvl0;
    lvl0.A = std::move(fine_a);
    levels.push_back(std::move(lvl0));

    for (int32_t l = 0; l < max_levels - 1; ++l) {
        const HostCsr& Af = levels[l].A;
        if (Af.n <= coarsest_max) break;

        std::vector<int32_t> agg1;
        int32_t n1 = single_pairwise_pass(Af, beta, mu_max, agg1, team);
        if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) {
            n1 = single_pairwise_pass(Af, 0.10, 10.0, agg1, team);
            if (n1 <= 0 || n1 >= static_cast<int32_t>(0.90 * Af.n)) break;
        }
        clock.mark(RebuildTimes::PAIRWISE);

        std::vector<int32_t> dummy_ptr, dummy_mem;
        HostCsr Ahalf = build_galerkin_boolean(Af, agg1, n1, dummy_ptr, dummy_mem, team);
        clock.mark(RebuildTimes::GALERKIN);

        std::vector<int32_t> agg_final;
        int32_t n_coarse = n1;
        if (n1 > coarsest_max) {
            std::vector<int32_t> agg2;
            int32_t n2 = single_pairwise_pass(Ahalf, beta, mu_max, agg2, team);
            n2 = keep_isolated_aggregates(agg2.data(), n1, n2);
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
        clock.mark(RebuildTimes::PAIRWISE);

        std::vector<int32_t> agg_ptr, agg_members, coarse_src_ptr, coarse_src_idx;
        HostCsr Ac = build_galerkin_boolean(Af, agg_final, n_coarse, agg_ptr, agg_members, team,
                                            &coarse_src_ptr, &coarse_src_idx);
        clock.mark(RebuildTimes::GALERKIN);

        levels[l].agg = std::move(agg_final);
        levels[l].agg_ptr = std::move(agg_ptr);
        levels[l].agg_members = std::move(agg_members);
        levels[l].n_members = static_cast<int32_t>(levels[l].agg_members.size());
        levels[l].n_coarse = n_coarse;

        HostLevel next_lvl;
        next_lvl.A = std::move(Ac);
        next_lvl.coarse_src_ptr = std::move(coarse_src_ptr);
        next_lvl.coarse_src_idx = std::move(coarse_src_idx);
        next_lvl.n_src = static_cast<int32_t>(next_lvl.coarse_src_idx.size());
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

// ----------------------------------------------------------------------------
// Deterministic two-pass dot / norm reductions
//
// Pass 1 (the kernels below): each block writes its partial sum for value `v`
// to partial[v * gridDim.x + blockIdx.x]. No cross-block atomics, so no value
// depends on the order in which blocks finish.
// Pass 2 (`sum_block_partials_kernel`): one block adds the partials in an order
// fixed by the block count alone.
// A one-block launch has nothing to add, so the caller passes the final output
// as `partial` (the layout then coincides) and skips pass 2.
// ----------------------------------------------------------------------------
// ============================================================================
// Rung 3 Fused Krylov Orthogonalization & Deflation Parameter Packs
// ============================================================================
static constexpr int MAX_FCG_M = 16;
static constexpr int MAX_DEFLATE_K = 16;
static constexpr int MAX_ORTHO_PACK = MAX_FCG_M + MAX_DEFLATE_K; // 32

struct VecPtrPack32 {
    const double* p[MAX_ORTHO_PACK];
};
struct IntPack32 {
    int32_t v[MAX_ORTHO_PACK];
};
struct VecPtrPack16 {
    const double* p[MAX_DEFLATE_K];
};
struct MutVecPtrPack16 {
    double* p[MAX_DEFLATE_K];
};

__global__ void sum_block_partials_kernel(int num_blocks, int num_values,
                                          const double* partial, double* out) {
    for (int v = 0; v < num_values; ++v) {
        const double* p = partial + static_cast<size_t>(v) * num_blocks;
        double s = 0.0;
        for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) s += p[b];
        double total = block_reduce_sum(s);
        if (threadIdx.x == 0) out[v] = total;
    }
}

// Parallel multi-value block partial reduction (one block per value v = blockIdx.x).
__global__ void sum_block_partials_parallel_kernel(int num_blocks,
                                                   const double* __restrict__ partial,
                                                   double* __restrict__ out) {
    int v = blockIdx.x;
    const double* p = partial + static_cast<size_t>(v) * num_blocks;
    double s = 0.0;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) s += p[b];
    double total = block_reduce_sum(s);
    if (threadIdx.x == 0) out[v] = total;
}

// Block partial reduction that mirrors value 0 to up to two scalar slots (eliminates
// per-iteration 8-byte D2D cudaMemcpyAsync launches inside PCG/FCG loops).
__global__ void sum_block_partials_mirror_kernel(int num_blocks, int num_values,
                                                 const double* __restrict__ partial,
                                                 double* __restrict__ out,
                                                 double* __restrict__ mirror0_a,
                                                 double* __restrict__ mirror0_b) {
    for (int v = 0; v < num_values; ++v) {
        const double* p = partial + static_cast<size_t>(v) * num_blocks;
        double s = 0.0;
        for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) s += p[b];
        double total = block_reduce_sum(s);
        if (threadIdx.x == 0) {
            out[v] = total;
            if (v == 0) {
                if (mirror0_a) *mirror0_a = total;
                if (mirror0_b) *mirror0_b = total;
            }
        }
    }
}

// Fused multi-dot kernel for FCG(m) + deflated modes: reads `w[i]` ONCE and computes
// block partial sums for `m <= 32` dot products `w^T Q[j]` deterministically.
__global__ void fcg_multi_dots_kernel(int n, int m,
                                      const double* __restrict__ w,
                                      VecPtrPack32 Q,
                                      double* __restrict__ partials) {
    __shared__ double s_warp[8][MAX_ORTHO_PACK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    double wi = (i < n) ? w[i] : 0.0;
    for (int j = 0; j < m; ++j) {
        double v = (i < n) ? (wi * Q.p[j][i]) : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) s_warp[wid][j] = v;
    }
    __syncthreads();
    if (threadIdx.x < m) {
        int j = threadIdx.x;
        double sum = 0.0;
        for (int w_id = 0; w_id < nwarps; ++w_id) sum += s_warp[w_id][j];
        partials[static_cast<size_t>(j) * gridDim.x + blockIdx.x] = sum;
    }
}

// Fused multi-vector orthogonalization for FCG(m) + deflated modes: reads `w[i]` ONCE,
// subtracts all `m` projections, and writes directly into `d_out[i]`.
// Entries with `den_idx.v[j] < 0` use unit denominator 1.0 (A-orthonormal deflated mode).
__global__ void fcg_multi_ortho_kernel(int n, int m,
                                       const double* __restrict__ w,
                                       VecPtrPack32 D,
                                       const double* __restrict__ num,
                                       const double* __restrict__ den,
                                       IntPack32 den_idx,
                                       double* __restrict__ d_out) {
    __shared__ double s_coeff[MAX_ORTHO_PACK];
    if (threadIdx.x < m) {
        int j = threadIdx.x;
        double wq = num[j];
        int idx = den_idx.v[j];
        double g = (idx >= 0) ? den[idx] : 1.0;
        double c = (isfinite(g) && g > 1e-300 && isfinite(wq)) ? (wq / g) : 0.0;
        s_coeff[j] = isfinite(c) ? c : 0.0;
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double val = w[i];
    for (int j = 0; j < m; ++j) {
        double c = s_coeff[j];
        if (c != 0.0) val -= c * D.p[j][i];
    }
    d_out[i] = val;
}

// Multi-RHS FP64 SpMV for deflation basis setup: reads CSR matrix A ONCE for all k vectors.
__global__ void spmv_multi_f64_kernel(int n, int k,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const double* __restrict__ val,
                                      VecPtrPack16 U,
                                      MutVecPtrPack16 Q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double acc[MAX_DEFLATE_K];
    for (int j = 0; j < k; ++j) acc[j] = 0.0;
    int start = row_ptr[i], end = row_ptr[i + 1];
    for (int p = start; p < end; ++p) {
        double a = val[p];
        int col = col_idx[p];
        for (int j = 0; j < k; ++j) {
            acc[j] += a * __ldg(&U.p[j][col]);
        }
    }
    for (int j = 0; j < k; ++j) Q.p[j][i] = acc[j];
}

// In-place A-orthonormalization of deflation basis (U, Q) -> (V, W) with V^T A V = I_r,
// fused with the exact initial deflation update x += V * alpha, r -= W * alpha.
__global__ void deflate_transform_and_project_kernel(int n, int c, int r,
                                                     MutVecPtrPack16 U,
                                                     MutVecPtrPack16 Q,
                                                     const double* __restrict__ T,
                                                     const double* __restrict__ alpha,
                                                     double* __restrict__ x,
                                                     double* __restrict__ r_vec) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u_in[MAX_DEFLATE_K];
    double q_in[MAX_DEFLATE_K];
    for (int j = 0; j < c; ++j) {
        u_in[j] = U.p[j][i];
        q_in[j] = Q.p[j][i];
    }
    double dx = 0.0, dr = 0.0;
    for (int p = 0; p < r; ++p) {
        double vp = 0.0, wp = 0.0;
        const double* Tp = T + p * c;
        for (int j = 0; j < c; ++j) {
            double t = Tp[j];
            if (t != 0.0) {
                vp += t * u_in[j];
                wp += t * q_in[j];
            }
        }
        U.p[p][i] = vp;
        Q.p[p][i] = wp;
        double ap = alpha[p];
        dx += ap * vp;
        dr += ap * wp;
    }
    x[i] += dx;
    r_vec[i] -= dr;
}

// Fused SpMV + 2 dot products: q = A * d; out[0] = d^T q; out[1] = d^T r
__global__ void spmv_and_2dots_kernel(int n,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const double* __restrict__ val,
                                      const double* __restrict__ d,
                                      const double* __restrict__ r,
                                      double* __restrict__ q,
                                      double* __restrict__ partial) {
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
        partial[blockIdx.x] = bdq;
        partial[gridDim.x + blockIdx.x] = bdr;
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
                                      double* __restrict__ partial) {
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
        partial[blockIdx.x] = bg;
        partial[gridDim.x + blockIdx.x] = bb;
        partial[2 * gridDim.x + blockIdx.x] = ba;
    }
}

__global__ void dot_kernel(int n, const double* __restrict__ a, const double* __restrict__ b,
                           double* __restrict__ partial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = (i < n) ? (a[i] * b[i]) : 0.0;
    double s = block_reduce_sum(v);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

__global__ void residual_and_norm2_kernel(int n,
                                          const int32_t* __restrict__ row_ptr,
                                          const int32_t* __restrict__ col_idx,
                                          const double* __restrict__ val,
                                          const double* __restrict__ b,
                                          const double* __restrict__ x,
                                          double* __restrict__ r,
                                          double* __restrict__ partial) {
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
    if (threadIdx.x == 0) partial[blockIdx.x] = br2;
}

// Certified-inexact stop: per-block max_i |r_i| * w_i (a non-finite term counts as 1e308,
// which no tolerance accepts). Launched with 256 threads per block.
__global__ void cert_wmax_partial_kernel(int n,
                                         const double* __restrict__ r,
                                         const double* __restrict__ w,
                                         double* __restrict__ out) {
    __shared__ double s[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.0;
    if (i < n) {
        double t = fabs(r[i]) * w[i];
        v = isfinite(t) ? t : 1.0e308;
    }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            s[threadIdx.x] = fmax(s[threadIdx.x], s[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}

// Final single-block max over `num_blocks` partials (256 threads).
__global__ void cert_wmax_final_kernel(int num_blocks,
                                       const double* __restrict__ in,
                                       double* __restrict__ out) {
    __shared__ double s[256];
    double v = 0.0;
    for (int k = threadIdx.x; k < num_blocks; k += blockDim.x) v = fmax(v, in[k]);
    s[threadIdx.x] = v;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            s[threadIdx.x] = fmax(s[threadIdx.x], s[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s[0];
}

// ----------------------------------------------------------------------------
// Certified stop, row-sum (Fix 1) and 1-ring Schur-Collatz (Fix 2) barriers.
//
// A is a nonsingular M-matrix (Z-matrix, inverse-positive) with row sums s_i = (A 1)_i >= 0,
// and e = A^{-1} r is the error of the current iterate. The caller passes, per row,
// `inv_s[i]` = 1 / s_i (a value rounded so that 1 / inv_s never exceeds s_i), or -1 when
// s_i has no usable margin, and `cand[i]` = 1 for a sliver or dry cell (s_i < 0.1 |Omega_i|).
//
// Fix 2: S is an independent set of candidates (no two joined by a negative coupling), picked
// deterministically as strict local minima of (s_i, i). With delta_j = |r_j| / A_jj on S and
//   rho = max_{k not in S} (|r_k| + sum_{j in S} (-A_kj) delta_j) / s_k,
// the barrier b = rho on the complement and rho + delta_j on S satisfies A b >= |r|, so
// |e_i| <= rho + max_j delta_j for every i, also where s_j = 0 (machine-checked:
// `schur_collatz_sliver_bound`). A row of the complement with no margin gives 1e308, also when its
// residual and transfer are zero: the row sum of the stored matrix can be negative there, and then
// (A b)_k >= 0 does not hold. (Accepting such a row certified 1e-7 ft on a 3-cell
// chain whose error is 1.8e9 ft: `test_no_margin_row` in test_cert_rtz.cu.)
// Fix 1 is the same bound with S empty. Non-finite terms and a positive off-diagonal (A not
// a Z-matrix) give 1e308, which no tolerance accepts.
// ----------------------------------------------------------------------------

// Larger key = smaller row sum (a row without margin has the smallest, key +inf).
__device__ __forceinline__ double cert_slack_key(double inv_s) {
    return (inv_s < 0.0) ? 1.0e308 : inv_s;
}

__global__ void cert_select_indep_slivers_kernel(int n,
                                                 const int32_t* __restrict__ row_ptr,
                                                 const int32_t* __restrict__ col_idx,
                                                 const double* __restrict__ val,
                                                 const double* __restrict__ diag,
                                                 const double* __restrict__ inv_s,
                                                 const uint8_t* __restrict__ cand,
                                                 uint8_t* __restrict__ sliver_mask,
                                                 unsigned long long* __restrict__ sliver_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!cand[i] || !(diag[i] > 0.0)) {
        sliver_mask[i] = 0u;
        return;
    }
    const double ki = cert_slack_key(inv_s[i]);
    uint8_t keep = 1u;
    for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
        int j = col_idx[p];
        if (j == i || !(val[p] < 0.0) || !cand[j] || !(diag[j] > 0.0)) continue;
        const double kj = cert_slack_key(inv_s[j]);
        // j wins (and i leaves S) when j has the smaller row sum, ties to the lower index.
        if (kj > ki || (kj == ki && j < i)) {
            keep = 0u;
            break;
        }
    }
    sliver_mask[i] = keep;
    if (keep && sliver_count) atomicAdd(sliver_count, 1ULL);
}

// Per-block max of the complement terms (rho) and of the sliver lifts (delta). `sliver_mask`
// NULL means S is empty (Fix 1). 256 threads per block.
__global__ void cert_schur_collatz_partial_kernel(int n,
                                                  const int32_t* __restrict__ row_ptr,
                                                  const int32_t* __restrict__ col_idx,
                                                  const double* __restrict__ val,
                                                  const double* __restrict__ diag,
                                                  const double* __restrict__ inv_s,
                                                  const uint8_t* __restrict__ sliver_mask,
                                                  const double* __restrict__ r,
                                                  double* __restrict__ out_rho,
                                                  double* __restrict__ out_delta) {
    __shared__ double s_rho[256];
    __shared__ double s_del[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double v_rho = 0.0;
    double v_del = 0.0;
    if (i < n) {
        const double ri = fabs(r[i]);
        const bool in_s = sliver_mask && sliver_mask[i];
        double transfer = 0.0;
        bool z_ok = true;
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            const int j = col_idx[p];
            if (j == i) continue;
            const double a = val[p];
            if (a > 0.0) z_ok = false;
            if (!in_s && sliver_mask && sliver_mask[j] && a < 0.0) {
                const double dj = diag[j];
                transfer += (dj > 0.0) ? ((-a / dj) * fabs(r[j])) : 1.0e308;
            }
        }
        if (!z_ok || !isfinite(ri)) {
            v_rho = 1.0e308;
        } else if (in_s) {
            const double di = diag[i];
            const double t = (di > 0.0) ? (ri / di) : ((ri == 0.0) ? 0.0 : 1.0e308);
            v_del = isfinite(t) ? t : 1.0e308;
        } else {
            const double w = inv_s[i];
            if (w < 0.0) {
                v_rho = 1.0e308;
            } else {
                const double t = (ri + transfer) * w;
                v_rho = isfinite(t) ? t : 1.0e308;
            }
        }
    }
    s_rho[threadIdx.x] = v_rho;
    s_del[threadIdx.x] = v_del;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            s_rho[threadIdx.x] = fmax(s_rho[threadIdx.x], s_rho[threadIdx.x + stride]);
            s_del[threadIdx.x] = fmax(s_del[threadIdx.x], s_del[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_rho[blockIdx.x] = s_rho[0];
        out_delta[blockIdx.x] = s_del[0];
    }
}

// out = (max rho + max delta) * (1 + 1e-12): the relative slack covers the FP64 rounding of
// the transfer sums and quotients (each a few ulps, far below 1e-12). 256 threads.
__global__ void cert_schur_collatz_final_kernel(int num_blocks,
                                                const double* __restrict__ in_rho,
                                                const double* __restrict__ in_delta,
                                                double* __restrict__ out) {
    __shared__ double s_rho[256];
    __shared__ double s_del[256];
    double a = 0.0, b = 0.0;
    for (int k = threadIdx.x; k < num_blocks; k += blockDim.x) {
        a = fmax(a, in_rho[k]);
        b = fmax(b, in_delta[k]);
    }
    s_rho[threadIdx.x] = a;
    s_del[threadIdx.x] = b;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            s_rho[threadIdx.x] = fmax(s_rho[threadIdx.x], s_rho[threadIdx.x + stride]);
            s_del[threadIdx.x] = fmax(s_del[threadIdx.x], s_del[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double rho = s_rho[0], del = s_del[0];
        double c = (rho >= 1.0e308 || del >= 1.0e308) ? 1.0e308 : (rho + del) * (1.0 + 1e-12);
        *out = isfinite(c) ? c : 1.0e308;
    }
}

// The enclosure check (`cert_enclosure.h`), run on the solution a solve is about to return. The half
// width to try off the slivers is what the largest sliver lift leaves of the tolerance.
__global__ void cert_enclosure_base_kernel(int num_blocks, const double* __restrict__ in_delta,
                                           double tol, double* __restrict__ base) {
    __shared__ double s_del[256];
    double a = 0.0;
    for (int k = threadIdx.x; k < num_blocks; k += blockDim.x) a = fmax(a, in_delta[k]);
    s_del[threadIdx.x] = a;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            s_del[threadIdx.x] = fmax(s_del[threadIdx.x], s_del[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *base = (tol - s_del[0]) * 0.999;
}

// `failed` (zeroed before) counts the rows not shown; 0 certifies `x`. About one product's memory traffic.
__global__ void cert_enclosure_kernel(int n,
                                      const int32_t* __restrict__ row_ptr,
                                      const int32_t* __restrict__ col_idx,
                                      const double* __restrict__ val,
                                      const double* __restrict__ diag,
                                      const uint8_t* __restrict__ sliver_mask,
                                      const double* __restrict__ rhs,
                                      const double* __restrict__ x,
                                      const double* __restrict__ r,
                                      double tol,
                                      const double* __restrict__ base,
                                      unsigned int* __restrict__ failed) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const fu_enclosure::Bounds b{x, r, diag, sliver_mask, *base};
    if (!fu_enclosure::one(k, n, row_ptr, col_idx, val, rhs, tol, b)) atomicAdd(failed, 1u);
}

// Ping-pong FCG(1) orthogonalization: d_cur = w - (wq / gamma_prev) * d_prev
[[maybe_unused]] __global__ void fcg1_ortho_kernel(int n, const double* __restrict__ w,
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
[[maybe_unused]] __global__ void pcg_p_update_kernel(int n, const double* __restrict__ w,
                                    const double* __restrict__ rz_new_ptr,
                                    double rz_old,
                                    double* __restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rz_new = *rz_new_ptr;
    double beta = (isfinite(rz_old) && rz_old > 1e-300 && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0;
    p[i] = (isfinite(beta) && beta != 0.0) ? (w[i] + beta * p[i]) : w[i];
}

// PCG direction update with both rz values on the device, so a batch of PCG iterations
// can be enqueued without a host sync between them: p = w + (rz_new / rz_old) * p
__global__ void pcg_p_update_dev_kernel(int n, const double* __restrict__ w,
                                        const double* __restrict__ rz_new_ptr,
                                        const double* __restrict__ rz_old_ptr,
                                        double* __restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double rz_new = *rz_new_ptr;
    double rz_old = *rz_old_ptr;
    double beta = (isfinite(rz_old) && rz_old > 1e-300 && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0;
    p[i] = (isfinite(beta) && beta != 0.0) ? (w[i] + beta * p[i]) : w[i];
}

// Fused x += alpha * d; r -= alpha * q; rr = sum r_new^2
__global__ void fcg_update_xr_norm_kernel(int n,
                                          const double* __restrict__ dots,
                                          const double* __restrict__ d,
                                          const double* __restrict__ q,
                                          double* __restrict__ x,
                                          double* __restrict__ r,
                                          double* __restrict__ partial) {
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
    if (threadIdx.x == 0) partial[blockIdx.x] = br2;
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

// One row-normalized value decoded from RTZ Q0.16 magnitude + sign bit.
__device__ __forceinline__ float q16_decode(const uint16_t* __restrict__ val_q16,
                                            const uint32_t* __restrict__ sign_bits, int k) {
    float mag = static_cast<float>(val_q16[k]) * (1.0f / 65536.0f);
    return ((sign_bits[k >> 5] >> (k & 31)) & 1u) ? -mag : mag;
}

__global__ void smooth_step_mp_safe_f32_kernel(int n, float omega,
                                               const int32_t* __restrict__ row_ptr,
                                               const int32_t* __restrict__ col_idx,
                                               const float* __restrict__ val_norm_f32,
                                               const float* __restrict__ b_scaled_f32,
                                               const float* __restrict__ x_in,
                                               float* __restrict__ x_out,
                                               const int32_t* __restrict__ diag_pos,
                                               const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        // Strictly diagonal 32-row tile: every off-diagonal term is exactly 0 * x_j.
        ax = val_norm_f32[diag_pos[i]] * x_in[i];
    } else {
        for (int k = start; k < end; ++k) ax += val_norm_f32[k] * __ldg(&x_in[col_idx[k]]);
    }
    x_out[i] = x_in[i] + omega * (b_scaled_f32[i] - ax);
}

__global__ void smooth_step_mp_safe_f32_to_f64_kernel(int n, float omega,
                                                      const int32_t* __restrict__ row_ptr,
                                                      const int32_t* __restrict__ col_idx,
                                                      const float* __restrict__ val_norm_f32,
                                                      const float* __restrict__ b_scaled_f32,
                                                      const float* __restrict__ x_in,
                                                      double* __restrict__ x_out_f64,
                                                      const int32_t* __restrict__ diag_pos,
                                                      const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        ax = val_norm_f32[diag_pos[i]] * x_in[i];
    } else {
        for (int k = start; k < end; ++k) ax += val_norm_f32[k] * __ldg(&x_in[col_idx[k]]);
    }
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
                                                    float* __restrict__ x_out,
                                                    const int32_t* __restrict__ diag_pos,
                                                    const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ab = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        ab = val_norm_f32[diag_pos[i]] * b_scaled_f32[i];
    } else {
        for (int k = start; k < end; ++k) ab += val_norm_f32[k] * __ldg(&b_scaled_f32[col_idx[k]]);
    }
    x_out[i] = w_sum * b_scaled_f32[i] - w_prod * ab;
}

// RTZ Q0.16 smoothers: identical recurrences to the MP-SafeF32 ones above, with
// row-normalized values decoded from unsigned Q0.16 magnitudes (round-toward-zero
// at build time) plus one sign bit per value. Preconditioner only; the outer
// Krylov iteration, residuals and coarsest solve stay in exact FP64.
__global__ void smooth_step_q16_kernel(int n, float omega,
                                       const int32_t* __restrict__ row_ptr,
                                       const int32_t* __restrict__ col_idx,
                                       const uint16_t* __restrict__ val_q16,
                                       const uint32_t* __restrict__ sign_bits,
                                       const float* __restrict__ b_scaled_f32,
                                       const float* __restrict__ x_in,
                                       float* __restrict__ x_out,
                                       const int32_t* __restrict__ diag_pos,
                                       const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        ax = q16_decode(val_q16, sign_bits, diag_pos[i]) * x_in[i];
    } else {
        for (int k = start; k < end; ++k) ax += q16_decode(val_q16, sign_bits, k) * __ldg(&x_in[col_idx[k]]);
    }
    x_out[i] = x_in[i] + omega * (b_scaled_f32[i] - ax);
}

__global__ void smooth_step_q16_to_f64_kernel(int n, float omega,
                                              const int32_t* __restrict__ row_ptr,
                                              const int32_t* __restrict__ col_idx,
                                              const uint16_t* __restrict__ val_q16,
                                              const uint32_t* __restrict__ sign_bits,
                                              const float* __restrict__ b_scaled_f32,
                                              const float* __restrict__ x_in,
                                              double* __restrict__ x_out_f64,
                                              const int32_t* __restrict__ diag_pos,
                                              const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        ax = q16_decode(val_q16, sign_bits, diag_pos[i]) * x_in[i];
    } else {
        for (int k = start; k < end; ++k) ax += q16_decode(val_q16, sign_bits, k) * __ldg(&x_in[col_idx[k]]);
    }
    x_out_f64[i] = static_cast<double>(x_in[i] + omega * (b_scaled_f32[i] - ax));
}

__global__ void smooth_pre_cheb2_q16_kernel(int n, float w_sum, float w_prod,
                                            const int32_t* __restrict__ row_ptr,
                                            const int32_t* __restrict__ col_idx,
                                            const uint16_t* __restrict__ val_q16,
                                            const uint32_t* __restrict__ sign_bits,
                                            const float* __restrict__ b_scaled_f32,
                                            float* __restrict__ x_out,
                                            const int32_t* __restrict__ diag_pos,
                                            const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ab = 0.0f;
    if (tile_active && tile_active[i >> 5] == 0u) {
        ab = q16_decode(val_q16, sign_bits, diag_pos[i]) * b_scaled_f32[i];
    } else {
        for (int k = start; k < end; ++k) ab += q16_decode(val_q16, sign_bits, k) * __ldg(&b_scaled_f32[col_idx[k]]);
    }
    x_out[i] = w_sum * b_scaled_f32[i] - w_prod * ab;
}

// M-matrix RTZ Q0.16 smoothers (exact unit diagonal, non-positive off-diagonals
// stored as unsigned Q0.16 magnitudes with zero at the diagonal slot): zero
// sign-bit loads, zero atomicOr on rebuild, one scale multiply per row.
__global__ void smooth_step_q16_m_kernel(int n, float omega,
                                         const int32_t* __restrict__ row_ptr,
                                         const int32_t* __restrict__ col_idx,
                                         const uint16_t* __restrict__ val_q16,
                                         const float* __restrict__ b_scaled_f32,
                                         const float* __restrict__ x_in,
                                         float* __restrict__ x_out,
                                         const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = x_in[i];
    float ax = xi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        float off = 0.0f;
        for (int k = start; k < end; ++k) {
            off += static_cast<float>(val_q16[k]) * __ldg(&x_in[col_idx[k]]);
        }
        ax = xi - off * (1.0f / 65536.0f);
    }
    x_out[i] = xi + omega * (b_scaled_f32[i] - ax);
}

__global__ void smooth_step_q16_m_to_f64_kernel(int n, float omega,
                                                const int32_t* __restrict__ row_ptr,
                                                const int32_t* __restrict__ col_idx,
                                                const uint16_t* __restrict__ val_q16,
                                                const float* __restrict__ b_scaled_f32,
                                                const float* __restrict__ x_in,
                                                double* __restrict__ x_out_f64,
                                                const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = x_in[i];
    float ax = xi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        float off = 0.0f;
        for (int k = start; k < end; ++k) {
            off += static_cast<float>(val_q16[k]) * __ldg(&x_in[col_idx[k]]);
        }
        ax = xi - off * (1.0f / 65536.0f);
    }
    x_out_f64[i] = static_cast<double>(xi + omega * (b_scaled_f32[i] - ax));
}

__global__ void smooth_pre_cheb2_q16_m_kernel(int n, float w_sum, float w_prod,
                                              const int32_t* __restrict__ row_ptr,
                                              const int32_t* __restrict__ col_idx,
                                              const uint16_t* __restrict__ val_q16,
                                              const float* __restrict__ b_scaled_f32,
                                              float* __restrict__ x_out,
                                              const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float bi = b_scaled_f32[i];
    float ab = bi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        float off = 0.0f;
        for (int k = start; k < end; ++k) {
            off += static_cast<float>(val_q16[k]) * __ldg(&b_scaled_f32[col_idx[k]]);
        }
        ab = bi - off * (1.0f / 65536.0f);
    }
    x_out[i] = w_sum * bi - w_prod * ab;
}

// Packed 4-byte M-matrix RTZ Q0.16 off-diagonal kernels: each off-diagonal entry
// packs `(int16_t delta_col << 16) | uint16_t mag_q16` into one `uint32_t` and omits
// the implicit unit diagonal completely. Escape sentinel `delta_col == -32768` falls
// back to exact `col_idx` via `k = p + i + (p + i >= diag_pos[i])`.
__device__ __forceinline__ int32_t packed_q16_col(int i,
                                                  int p,
                                                  uint32_t entry,
                                                  const int32_t* __restrict__ col_idx,
                                                  const int32_t* __restrict__ diag_pos) {
    int32_t delta = static_cast<int32_t>(static_cast<int16_t>(entry >> 16));
    if (delta != -32768) return i + delta;
    int32_t pi = p + i;
    return col_idx[pi + ((pi >= diag_pos[i]) ? 1 : 0)];
}

__global__ void smooth_step_q16_packed_kernel(int n, float omega,
                                              const int32_t* __restrict__ row_ptr,
                                              const int32_t* __restrict__ col_idx,
                                              const int32_t* __restrict__ diag_pos,
                                              const uint32_t* __restrict__ off_packed,
                                              const float* __restrict__ b_scaled_f32,
                                              const float* __restrict__ x_in,
                                              float* __restrict__ x_out,
                                              const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = x_in[i];
    float ax = xi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int ps = row_ptr[i] - i;
        int pe = row_ptr[i + 1] - (i + 1);
        float off = 0.0f;
        for (int p = ps; p < pe; ++p) {
            uint32_t entry = off_packed[p];
            int32_t col = packed_q16_col(i, p, entry, col_idx, diag_pos);
            off += static_cast<float>(entry & 0xFFFFu) * __ldg(&x_in[col]);
        }
        ax = xi - off * (1.0f / 65536.0f);
    }
    x_out[i] = xi + omega * (b_scaled_f32[i] - ax);
}

__global__ void smooth_step_q16_packed_to_f64_kernel(int n, float omega,
                                                     const int32_t* __restrict__ row_ptr,
                                                     const int32_t* __restrict__ col_idx,
                                                     const int32_t* __restrict__ diag_pos,
                                                     const uint32_t* __restrict__ off_packed,
                                                     const float* __restrict__ b_scaled_f32,
                                                     const float* __restrict__ x_in,
                                                     double* __restrict__ x_out_f64,
                                                     const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = x_in[i];
    float ax = xi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int ps = row_ptr[i] - i;
        int pe = row_ptr[i + 1] - (i + 1);
        float off = 0.0f;
        for (int p = ps; p < pe; ++p) {
            uint32_t entry = off_packed[p];
            int32_t col = packed_q16_col(i, p, entry, col_idx, diag_pos);
            off += static_cast<float>(entry & 0xFFFFu) * __ldg(&x_in[col]);
        }
        ax = xi - off * (1.0f / 65536.0f);
    }
    x_out_f64[i] = static_cast<double>(xi + omega * (b_scaled_f32[i] - ax));
}

__global__ void smooth_pre_cheb2_q16_packed_kernel(int n, float w_sum, float w_prod,
                                                   const int32_t* __restrict__ row_ptr,
                                                   const int32_t* __restrict__ col_idx,
                                                   const int32_t* __restrict__ diag_pos,
                                                   const uint32_t* __restrict__ off_packed,
                                                   const float* __restrict__ b_scaled_f32,
                                                   float* __restrict__ x_out,
                                                   const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float bi = b_scaled_f32[i];
    float ab = bi;
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int ps = row_ptr[i] - i;
        int pe = row_ptr[i + 1] - (i + 1);
        float off = 0.0f;
        for (int p = ps; p < pe; ++p) {
            uint32_t entry = off_packed[p];
            int32_t col = packed_q16_col(i, p, entry, col_idx, diag_pos);
            off += static_cast<float>(entry & 0xFFFFu) * __ldg(&b_scaled_f32[col]);
        }
        ab = bi - off * (1.0f / 65536.0f);
    }
    x_out[i] = w_sum * bi - w_prod * ab;
}

// Exact sign of q * d - x without fused multiply-add, for an integer q in [0, 2^17 + 1],
// d > 1e-300 (finite), and x = p * m > 0.
// Rescaling d and x by an exact power of two places d in [2^-900, 2^900] so Veltkamp's split
// d = d_hi + d_lo (26 + 27 bits) neither overflows nor underflows. Since q uses at most 18 bits,
// p1 = q * d_hi (<= 44 bits) and p2 = q * d_lo (<= 45 bits) are both exact in binary64. TwoSum
// gives s + e = q * d exact with |e| <= 0.5 ulp(s). When s is within [0.5 x, 2 x], Sterbenz's
// lemma makes s - x exact and (s - x) + e has the exact sign of q * d - x; outside that range
// s - x already determines the sign.
__host__ __device__ __forceinline__ int rtz_qd_minus_x_sign(double q, double d, double x) {
    if (q == 0.0) return x > 0.0 ? -1 : 0;
    if (d > 0x1p900) {
        d *= 0x1p-200;
        x *= 0x1p-200;
    } else if (d < 0x1p-900) {
        d *= 0x1p200;
        x *= 0x1p200;
    }
    const double c = (0x1p27 + 1.0) * d;
    const double d_hi = c - (c - d);
    const double d_lo = d - d_hi;
    const double p1 = q * d_hi;
    const double p2 = q * d_lo;
    const double s = p1 + p2;
    const double v = s - p1;
    const double e = (p1 - (s - v)) + (p2 - v);
    if (s > 2.0 * x) return 1;
    if (s < 0.5 * x) return -1;
    const double r = (s - x) + e;
    return (r > 0.0) ? 1 : ((r < 0.0) ? -1 : 0);
}

// Exact floor(p m / d) clamped to [0, cap], for m > 0, d > 1e-300 (finite or +inf), p = 2^k
// with 8 <= k <= 40 and cap < p, cap + 2 <= 2^17, from r = RN(1 / d): one division per row
// instead of one directed-rounding division (`__ddiv_rd`) per entry.
//  - m >= d: the weight is at least 1 and the floor at least p > cap.
//  - m > 2^900: m and d are scaled by 2^-200 (exact, both stay normal), so x = p m is finite.
//  - Fast path: t = RN(x r) is within 2^-49 t of t* = x / d (r has relative error <= 2^-51
//    even when subnormal, since d <= DBL_MAX). A guess q = floor(t) > cap + 1 means t* > cap + 1.
//    Otherwise t < 2^17, so |t - t*| < 2^-32, and when the fraction t - q (exact: Sterbenz)
//    lies in [2^-30, 1 - 2^-30], t* lies in the same unit interval and floor(t*) = q.
//  - Slow path (a quotient within 2^-30 of an integer): q moves until q d <= x < (q + 1) d using
//    the exact, 0-FMA Dekker/Veltkamp sign test `rtz_qd_minus_x_sign`.
// Every path returns the exact clamped floor, so the host and the device store bit-identical
// magnitudes whichever path each takes.
__host__ __device__ __forceinline__ double rtz_floor_div(double m, double d, double p, double r,
                                                         double cap) {
    if (!(m < d)) return cap;
    if (m > 0x1p900) {
        m *= 0x1p-200;
        d *= 0x1p-200;
        r *= 0x1p200;
    }
    const double x = m * p;
    const double t = x * r;
    double q = floor(t);
    if (q > cap + 1.0) return cap;
    if (fabs((t - q) - 0.5) <= 0.5 - 0x1p-30) return (q < cap) ? q : cap;
    while (q > 0.0 && rtz_qd_minus_x_sign(q, d, x) > 0) q -= 1.0;
    while (q < cap && rtz_qd_minus_x_sign(q + 1.0, d, x) <= 0) q += 1.0;
    return (q < cap) ? q : cap;
}

// RTZ Q0.16 magnitude floor(65536 * m / d) of one normalized off-diagonal weight w = m / d
// (m = |a_ij| >= 0, d = a_ii, r = RN(1 / d)), clamped to 65535 and exact in IEEE-754 FP64 (see
// `rtz_floor_div`), so the stored magnitude never exceeds the exact weight (0 <= w_hat <= w).
// Rows with d <= 1e-300 store 0, as the zero Jacobi reciprocal did.
__host__ __device__ __forceinline__ double q16_mag_rtz(double m, double d, double r) {
    if (!(d > 1e-300) || !(m > 0.0) || !(d <= 1.7976931348623157e308)) return 0.0;
    return rtz_floor_div(m, d, 65536.0, r, 65535.0);
}

// One-entry host form (upload, tests): the reciprocal is the round-to-nearest 1 / d.
[[maybe_unused]] static inline double q16_mag_exact_host(double m, double d) {
    return q16_mag_rtz(m, d, 1.0 / d);
}

// Q0.16 magnitude of one weight, m = |a_ij|, d = a_ii, inv = the stored Jacobi reciprocal of d,
// r = RN(1 / d) (computed by the caller only when `exact`). `exact`
// (FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1) stores the exact floor of `q16_mag_rtz`. The default
// multiplies by the stored reciprocal, which can store one step more than the exact floor; that
// only touches the preconditioner, never the operator or the residual.
__device__ __forceinline__ double q16_mag(double m, double d, double inv, double r, bool exact) {
    if (exact) return q16_mag_rtz(m, d, r);
    double mag = floor(m * inv * 65536.0);
    if (!(mag >= 0.0)) mag = 0.0;
    if (mag > 65535.0) mag = 65535.0;
    return mag;
}

__global__ void build_packed_q16_m_kernel(int n,
                                          const int32_t* __restrict__ row_ptr,
                                          const int32_t* __restrict__ col_idx,
                                          const double* __restrict__ val,
                                          const double* __restrict__ diag,
                                          const double* __restrict__ jac_inv_d,
                                          bool exact,
                                          uint32_t* __restrict__ off_packed,
                                          int32_t* __restrict__ non_m_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double di = diag[i];
    const double ri = exact ? 1.0 / di : 0.0;
    int start = row_ptr[i], end = row_ptr[i + 1];
    int p = start - i;
    for (int k = start; k < end; ++k) {
        int32_t col = col_idx[k];
        if (col == i) continue;
        double a_ij = val[k];
        uint32_t mag_u = 0u;
        if (a_ij > 0.0 && di > 1e-300) {
            if (non_m_flag) *non_m_flag = 1;
        } else {
            mag_u = static_cast<uint32_t>(
                static_cast<uint16_t>(q16_mag(-a_ij, di, jac_inv_d[i], ri, exact)));
        }
        int32_t diff = col - i;
        int16_t d16 = (diff >= -32767 && diff <= 32767)
                          ? static_cast<int16_t>(diff)
                          : static_cast<int16_t>(-32768);
        off_packed[p++] = (static_cast<uint32_t>(static_cast<uint16_t>(d16)) << 16) | mag_u;
    }
}

// Atomic-free M-matrix RTZ Q0.16 rebuild: diagonal stored as 0 (implicit exact +1.0f),
// non-positive off-diagonals quantized by `q16_mag` (with `exact`, the exact floor of
// `q16_mag_rtz` from one reciprocal per row, so 0 <= w_hat <= w holds unconditionally). Flags any
// unexpected positive off-diagonal in `non_m_flag` so Galerkin refresh safely rebuilds signed.
__global__ void build_q16_m_kernel(int n,
                                   const int32_t* __restrict__ row_ptr,
                                   const int32_t* __restrict__ col_idx,
                                   const double* __restrict__ val,
                                   const double* __restrict__ diag,
                                   const double* __restrict__ jac_inv_d,
                                   bool exact,
                                   uint16_t* __restrict__ val_q16,
                                   int32_t* __restrict__ non_m_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double di = diag[i];
    const double ri = exact ? 1.0 / di : 0.0;
    int start = row_ptr[i], end = row_ptr[i + 1];
    for (int k = start; k < end; ++k) {
        if (col_idx[k] == i) {
            val_q16[k] = 0u;
        } else {
            double a_ij = val[k];
            if (a_ij > 0.0 && di > 1e-300) {
                if (non_m_flag) *non_m_flag = 1;
                val_q16[k] = 0u;
            } else {
                val_q16[k] = static_cast<uint16_t>(q16_mag(-a_ij, di, jac_inv_d[i], ri, exact));
            }
        }
    }
}

// Rebuild RTZ Q0.16 values from the FP64 matrix: q = min(65535, floor(65536 * |a_ij| / a_ii))
// by `q16_mag`; with `exact` (the exact floor of `q16_mag_rtz`), quantization only ever shrinks
// |w| (round toward zero) and row sums of |w| never grow. Sign bits must be zeroed first.
__global__ void build_q16_kernel(int n,
                                 const int32_t* __restrict__ row_ptr,
                                 const double* __restrict__ val,
                                 const double* __restrict__ diag,
                                 const double* __restrict__ jac_inv_d,
                                 bool exact,
                                 uint16_t* __restrict__ val_q16,
                                 uint32_t* __restrict__ sign_bits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double di = diag[i];
    const double ri = exact ? 1.0 / di : 0.0;
    int start = row_ptr[i], end = row_ptr[i + 1];
    for (int k = start; k < end; ++k) {
        double a = val[k];
        val_q16[k] = static_cast<uint16_t>(q16_mag(fabs(a), di, jac_inv_d[i], ri, exact));
        if (a < 0.0 && di > 1e-300) atomicOr(&sign_bits[k >> 5], 1u << (k & 31));
    }
}

// Bit k of `zero_bits` = stored value k is exactly zero. One thread per 32-bit word, no atomics.
__global__ void mark_zero_entries_kernel(int words,
                                         int nnz,
                                         const double* __restrict__ val,
                                         uint32_t* __restrict__ zero_bits) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) return;
    const int start = w * 32;
    const int len = min(32, nnz - start);
    uint32_t bits = 0u;
    for (int b = 0; b < len; ++b) {
        if (val[start + b] == 0.0) bits |= 1u << b;
    }
    zero_bits[w] = bits;
}

// One 32-row tile per word: nonzero when any row of the tile has a nonzero
// off-diagonal value. Tiles must be zeroed first.
__global__ void tile_mask_kernel(int n,
                                 const int32_t* __restrict__ row_ptr,
                                 const int32_t* __restrict__ col_idx,
                                 const double* __restrict__ val,
                                 uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    for (int k = start; k < end; ++k) {
        if (col_idx[k] != i && val[k] != 0.0) {
            atomicOr(&tile_active[i >> 5], 1u);
            return;
        }
    }
}

__global__ void spmv_f64_kernel(int n,
                                const int32_t* __restrict__ row_ptr,
                                const int32_t* __restrict__ col_idx,
                                const double* __restrict__ val,
                                const double* __restrict__ x,
                                double* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double ax = 0.0;
    for (int k = start; k < end; ++k) ax += val[k] * __ldg(&x[col_idx[k]]);
    y[i] = ax;
}

__global__ void axpy_f64_kernel(int n, double alpha, const double* __restrict__ x,
                                double* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

// x = c0*u0 + c1*u1 + c2*u2 + c3*u3 (POD/Galerkin seed combination).
__global__ void pod_combine_kernel(int n, double c0, double c1, double c2, double c3,
                                   const double* __restrict__ u0, const double* __restrict__ u1,
                                   const double* __restrict__ u2, const double* __restrict__ u3,
                                   double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = c0 * u0[i] + c1 * u1[i] + c2 * u2[i] + c3 * u3[i];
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

// Discard a warm-start guess that is no better than zero: unless ||b - A x|| < ||b||,
// reset to x = 0, r = b. The norm is read on the device, so no host sync is needed.
__global__ void warm_guess_select_kernel(int n, const double* __restrict__ rr0_ptr,
                                         double b_norm2, const double* __restrict__ b,
                                         double* __restrict__ x, double* __restrict__ r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (*rr0_ptr < b_norm2) return; // false for a NaN norm, which also resets
    x[i] = 0.0;
    r[i] = b[i];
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

// FP32 V-cycle residual in row-scaled space: r = D * (D^-1 b - (D^-1 A) x_f32), SpMV in FP32
// over the row-normalized values, one FP64 diagonal rescale per row. Preconditioner only.
__global__ void residual_f32_scaled_kernel(int n,
                                           const int32_t* __restrict__ row_ptr,
                                           const int32_t* __restrict__ col_idx,
                                           const float* __restrict__ val_norm_f32,
                                           const float* __restrict__ b_scaled_f32,
                                           const float* __restrict__ x_f32,
                                           const double* __restrict__ diag,
                                           float* __restrict__ r_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += val_norm_f32[k] * __ldg(&x_f32[col_idx[k]]);
    r_f32[i] = static_cast<float>(diag[i] * static_cast<double>(b_scaled_f32[i] - ax));
}

__global__ void residual_q16_packed_scaled_kernel(int n,
                                                  const int32_t* __restrict__ row_ptr,
                                                  const int32_t* __restrict__ col_idx,
                                                  const int32_t* __restrict__ diag_pos,
                                                  const uint32_t* __restrict__ off_packed,
                                                  const float* __restrict__ b_scaled_f32,
                                                  const float* __restrict__ x_f32,
                                                  const double* __restrict__ diag,
                                                  float* __restrict__ r_f32,
                                                  const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ax = x_f32[i];
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int ps = row_ptr[i] - i;
        int pe = row_ptr[i + 1] - (i + 1);
        float off = 0.0f;
        for (int p = ps; p < pe; ++p) {
            uint32_t entry = off_packed[p];
            int32_t col = packed_q16_col(i, p, entry, col_idx, diag_pos);
            off += static_cast<float>(entry & 0xFFFFu) * __ldg(&x_f32[col]);
        }
        ax -= off * (1.0f / 65536.0f);
    }
    r_f32[i] = static_cast<float>(diag[i] * static_cast<double>(b_scaled_f32[i] - ax));
}

__global__ void residual_q16_m_scaled_kernel(int n,
                                             const int32_t* __restrict__ row_ptr,
                                             const int32_t* __restrict__ col_idx,
                                             const uint16_t* __restrict__ val_q16,
                                             const float* __restrict__ b_scaled_f32,
                                             const float* __restrict__ x_f32,
                                             const double* __restrict__ diag,
                                             float* __restrict__ r_f32,
                                             const uint32_t* __restrict__ tile_active) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ax = x_f32[i];
    if (!(tile_active && tile_active[i >> 5] == 0u)) {
        int start = row_ptr[i], end = row_ptr[i + 1];
        float off = 0.0f;
        for (int k = start; k < end; ++k) {
            off += static_cast<float>(val_q16[k]) * __ldg(&x_f32[col_idx[k]]);
        }
        ax -= off * (1.0f / 65536.0f);
    }
    r_f32[i] = static_cast<float>(diag[i] * static_cast<double>(b_scaled_f32[i] - ax));
}

__global__ void residual_q16_scaled_kernel(int n,
                                           const int32_t* __restrict__ row_ptr,
                                           const int32_t* __restrict__ col_idx,
                                           const uint16_t* __restrict__ val_q16,
                                           const uint32_t* __restrict__ sign_bits,
                                           const float* __restrict__ b_scaled_f32,
                                           const float* __restrict__ x_f32,
                                           const double* __restrict__ diag,
                                           float* __restrict__ r_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    float ax = 0.0f;
    for (int k = start; k < end; ++k) ax += q16_decode(val_q16, sign_bits, k) * __ldg(&x_f32[col_idx[k]]);
    r_f32[i] = static_cast<float>(diag[i] * static_cast<double>(b_scaled_f32[i] - ax));
}

__global__ void restrict_f32_to_f64_kernel(int n_c,
                                           const int32_t* __restrict__ agg_ptr,
                                           const int32_t* __restrict__ agg_members,
                                           const float* __restrict__ r_f32,
                                           double* __restrict__ b_c) {
    int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= n_c) return;
    int start = agg_ptr[I], end = agg_ptr[I + 1];
    float s = 0.0f;
    for (int p = start; p < end; ++p) s += r_f32[agg_members[p]];
    b_c[I] = static_cast<double>(s);
}

__global__ void scale_vector_f64_kernel(int n, double scale, double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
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
                                               const int32_t* __restrict__ agg,
                                               double* __restrict__ val,
                                               double* __restrict__ diag,
                                               double* __restrict__ jac_inv_d,
                                               double* __restrict__ l1_inv_d,
                                               float* __restrict__ val_norm_f32,
                                               int32_t* __restrict__ newly_wet_count,
                                               const uint32_t* __restrict__ built_zero_bits,
                                               int32_t* __restrict__ newly_nonzero_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = row_ptr[i], end = row_ptr[i + 1];
    double d = 0.0;
    double off_abs = 0.0;
    int32_t newly_nonzero = 0;
    for (int k = start; k < end; ++k) {
        double v = __ldg(&upper_val[full_from_upper[k]]);
        val[k] = v;
        if (col_idx[k] == i) {
            d = v;
        } else {
            off_abs += fabs(v);
            if (built_zero_bits && v != 0.0 && ((__ldg(&built_zero_bits[k >> 5]) >> (k & 31)) & 1u)) {
                ++newly_nonzero;
            }
        }
    }
    if (agg && newly_wet_count && agg[i] < 0 && off_abs > 0.0) {
        atomicAdd(newly_wet_count, 1);
    }
    if (newly_nonzero_count && newly_nonzero > 0) {
        atomicAdd(newly_nonzero_count, newly_nonzero);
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

#include "agmg_setup.cuh"

// The factorization below in shared memory for a coarsest level of at most 64 rows (the default
// `coarsest_max`): the same steps, operations and order on every entry (zero, scatter the lower
// triangle, then per pivot k the pivot fix, sqrt, scale of column k and the trailing update in
// the same index split), with the matrix in a 32 KiB shared array instead of `L_row`, which is
// written once at the end with `L_col`. The result is bitwise that of the global-memory loop;
// only the latency of each step changes.
static constexpr int COARSEST_SHARED_N = 64;

__device__ void coarsest_cholesky_factor_shared(int n,
                                                const int32_t* __restrict__ row_ptr,
                                                const int32_t* __restrict__ col_idx,
                                                const double* __restrict__ val,
                                                const double* __restrict__ orig_diag,
                                                double* L_row,
                                                double* L_col,
                                                double* inv_diag) {
    __shared__ double sL[COARSEST_SHARED_N * COARSEST_SHARED_N];
    __shared__ double s_inv;
    const int total = n * n;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) sL[idx] = 0.0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            int j = col_idx[k];
            if (j <= i) {
                sL[i * n + j] = val[k];
            }
        }
    }
    __syncthreads();

    for (int k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            double d = sL[k * n + k];
            double orig_d = fabs(orig_diag[k]);
            if (!isfinite(d) || d <= 0.0) {
                d = fmax(1e-15 * orig_d, 1e-30);
            }
            double s = sqrt(d);
            sL[k * n + k] = s;
            double inv_v = 1.0 / s;
            inv_diag[k] = inv_v;
            s_inv = inv_v;
        }
        __syncthreads();
        double inv_k = s_inv;
        for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
            sL[i * n + k] *= inv_k;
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
                sL[i * n + j] -= sL[i * n + k] * sL[j * n + k];
            }
        }
        __syncthreads();
    }

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int i = idx / n;
        int j = idx % n;
        L_row[idx] = sL[idx];
        L_col[j * n + i] = (j <= i) ? sL[i * n + j] : 0.0;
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
    if (n <= COARSEST_SHARED_N) {
        coarsest_cholesky_factor_shared(n, row_ptr, col_idx, val, orig_diag, L_row, L_col, inv_diag);
        return;
    }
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
    double* delta_d;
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
    int w_mode;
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

// The dense coarsest solve (forward with `L_col`, backward with `L_row`) in one warp for
// n <= 32 * R: lane `l` holds rows l, l + 32, ... in registers and y_j / x_j reach every lane by
// shuffle, so the solve needs no block barrier and its loads of L can issue ahead of the
// broadcast. Each row sees exactly the operations of the shared-memory loop it replaces, in the
// same order (y_j = s_j * inv_diag_j, then s_i -= L_ij * y_j for j = 0, 1, ...), so the result
// is bitwise the same. Called by the threads of warp 0 only.
template <int R>
__device__ void sb_dense_solve_warp(const double* L_col, const double* L_row,
                                    const double* inv_diag, int n, const double* b_in,
                                    double* x_out) {
    const int lane = threadIdx.x;
    double s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = lane + 32 * r;
        s[r] = (i < n) ? b_in[i] : 0.0;
    }
    for (int j = 0; j < n; ++j) {
        const int slot = j >> 5;
        double sj = 0.0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r == slot) sj = s[r];
        }
        double yj = sj * inv_diag[j];
        yj = __shfl_sync(0xffffffffu, yj, j & 31);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
            if (i == j) {
                s[r] = yj;
            } else if (i > j && i < n) {
                s[r] -= L_col[j * n + i] * yj;
            }
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const int slot = j >> 5;
        double sj = 0.0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r == slot) sj = s[r];
        }
        double xj = sj * inv_diag[j];
        xj = __shfl_sync(0xffffffffu, xj, j & 31);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
            if (i == j) {
                s[r] = xj;
            } else if (i < j) {
                s[r] -= L_row[j * n + i] * xj;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = lane + 32 * r;
        if (i < n) x_out[i] = s[r];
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
    __shared__ double s_vec[1];
    if (n <= 256) {
        // One warp, no block barrier inside (see `sb_dense_solve_warp`).
        if (threadIdx.x < 32) {
            const double* Lc = desc.L_col;
            const double* Lr = desc.L_row;
            const double* id = desc.L_inv_diag;
            switch ((n + 31) >> 5) {
                case 0:
                case 1: sb_dense_solve_warp<1>(Lc, Lr, id, n, b_in, x_out); break;
                case 2: sb_dense_solve_warp<2>(Lc, Lr, id, n, b_in, x_out); break;
                case 3: sb_dense_solve_warp<3>(Lc, Lr, id, n, b_in, x_out); break;
                case 4: sb_dense_solve_warp<4>(Lc, Lr, id, n, b_in, x_out); break;
                case 5: sb_dense_solve_warp<5>(Lc, Lr, id, n, b_in, x_out); break;
                case 6: sb_dense_solve_warp<6>(Lc, Lr, id, n, b_in, x_out); break;
                case 7: sb_dense_solve_warp<7>(Lc, Lr, id, n, b_in, x_out); break;
                default: sb_dense_solve_warp<8>(Lc, Lr, id, n, b_in, x_out); break;
            }
        }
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
            if (desc.w_mode && (l + 1 < desc.num_levels - 1)) {
                for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                    int s0 = Lc.row_ptr[i], e0 = Lc.row_ptr[i + 1];
                    double ax = 0.0;
                    for (int k = s0; k < e0; ++k) ax += Lc.val[k] * Lc.x[Lc.col_idx[k]];
                    Lc.delta_d[i] = Lc.b[i] - ax;
                }
                __syncthreads();
                frame_state[sp] = 3;
                sp++;
                frame_lvl[sp] = l + 1;
                frame_b[sp] = Lc.delta_d;
                frame_x[sp] = Lc.b;
                frame_state[sp] = 0;
            } else if (!k_on_next) {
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
        } else if (st == 3) {
            for (int i = threadIdx.x; i < Lc.n; i += blockDim.x) {
                Lc.x[i] += Lc.b[i];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < L.n; i += blockDim.x) {
                int I = L.agg[i];
                if (I >= 0) frame_x[sp][i] += desc.omega_c * Lc.x[I];
            }
            __syncthreads();
            sb_smooth_post(L, desc.num_post, desc.post_omegas, frame_b[sp], frame_x[sp]);
            sp--;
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

// Device or pinned host buffers of one hierarchy, kept from one rebuild to the next. `cudaMalloc`
// and `cudaFree` can wait for the work of every stream, so a storm that reallocates its hierarchy at
// each rebuild holds up the others.
class BufferPool {
  public:
    enum Space { DEVICE, PINNED };
    explicit BufferPool(Space space) : space_(space) {}
    ~BufferPool() { trim(); }
    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    // Exchanges contents with a pool of the same space.
    void swap(BufferPool& other) {
        spare_.swap(other.spare_);
        live_.swap(other.live_);
        std::swap(mixed_sizes_, other.mixed_sizes_);
    }

    // For a pool that serves matrices of very different sizes: rounds up to powers of two (below
    // 4 MiB), so that a spare of one matrix fits the next.
    void set_mixed_sizes() { mixed_sizes_ = true; }

    // A buffer for `count` elements (at least one), from the spares when one fits.
    template <class T>
    cudaError_t take(T** out, size_t count) {
        const size_t bytes = rounded(std::max<size_t>(count, 1) * sizeof(T));
        size_t best = spare_.size();
        for (size_t s = 0; s < spare_.size(); ++s) {
            if (spare_[s].bytes >= bytes && spare_[s].bytes <= bytes + bytes / 4 &&
                (best == spare_.size() || spare_[s].bytes < spare_[best].bytes)) {
                best = s;
            }
        }
        Block b{nullptr, bytes};
        if (best < spare_.size()) {
            b = spare_[best];
            spare_[best] = spare_.back();
            spare_.pop_back();
        } else {
            cudaError_t err = allocate(&b.ptr, bytes);
            if (err == cudaErrorMemoryAllocation && !spare_.empty()) {
                trim();
                err = allocate(&b.ptr, bytes);
            }
            if (err != cudaSuccess) return err;
        }
        live_[b.ptr] = b.bytes;
        *out = static_cast<T*>(b.ptr);
        return cudaSuccess;
    }

    // Moves a buffer to the spares and clears the pointer.
    template <class T>
    void give(T*& p) {
        if (!p) return;
        auto it = live_.find(const_cast<std::remove_const_t<T>*>(p));
        spare_.push_back(Block{it->first, it->second});
        live_.erase(it);
        p = nullptr;
    }

    // Frees the spares.
    void trim() {
        for (const Block& b : spare_) {
            if (space_ == PINNED) cudaFreeHost(b.ptr);
            else cudaFree(b.ptr);
        }
        spare_.clear();
    }

    // As `take`, for a buffer handed back within the same rebuild: any spare that is large enough.
    template <class T>
    cudaError_t borrow(T** out, size_t count) {
        const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
        size_t best = spare_.size();
        for (size_t s = 0; s < spare_.size(); ++s) {
            if (spare_[s].bytes >= bytes &&
                (best == spare_.size() || spare_[s].bytes < spare_[best].bytes)) {
                best = s;
            }
        }
        if (best == spare_.size()) return take(out, count);
        const Block b = spare_[best];
        spare_[best] = spare_.back();
        spare_.pop_back();
        live_[b.ptr] = b.bytes;
        *out = static_cast<T*>(b.ptr);
        return cudaSuccess;
    }

    size_t live_bytes() const {
        size_t total = 0;
        for (const auto& b : live_) total += b.second;
        return total;
    }

    size_t spare_bytes() const {
        size_t total = 0;
        for (const Block& b : spare_) total += b.bytes;
        return total;
    }

  private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    cudaError_t allocate(void** p, size_t bytes) const {
        return space_ == PINNED ? cudaMallocHost(p, bytes) : cudaMalloc(p, bytes);
    }

    // Coarse levels change size a little at each rebuild; rounding lets their buffers fit again.
    // CUDA hands out large allocations in 2 MiB pages, so rounding those costs nothing.
    size_t rounded(size_t bytes) const {
        if (mixed_sizes_ && bytes <= (size_t{4} << 20)) {
            size_t p = 256;
            while (p < bytes) p *= 2;
            return p;
        }
        const size_t unit = (bytes > (size_t{1} << 20)) ? (size_t{2} << 20)
                            : (bytes > (size_t{64} << 10)) ? (size_t{64} << 10)
                                                          : size_t{256};
        return (bytes + unit - 1) / unit * unit;
    }

    const Space space_;
    bool mixed_sizes_ = false;
    std::vector<Block> spare_;
    std::map<void*, size_t> live_;
};

struct DevLevel {
    int32_t n = 0;
    int32_t nnz = 0;
    int32_t n_coarse = 0;
    // Pointers to const: on level 0 these buffers may be shared with other sessions.
    const int32_t* d_row_ptr = nullptr;
    const int32_t* d_col_idx = nullptr;
    double* d_val = nullptr;
    double* d_diag = nullptr;
    const int32_t* d_diag_pos = nullptr;
    double* d_jac_inv_d = nullptr;
    double* d_l1_inv_d = nullptr;
    int32_t* d_agg = nullptr;
    int32_t* d_agg_ptr = nullptr;
    int32_t* d_agg_members = nullptr;
    int32_t* d_src_ptr = nullptr;
    int32_t* d_src_idx = nullptr;
    int32_t src_idx_len = 0;

    float* d_val_norm_f32 = nullptr;
    uint16_t* d_val_q16 = nullptr;
    uint32_t* d_val_sign = nullptr;
    uint32_t* d_off_packed = nullptr;
    bool q16_is_m_matrix = false;
    uint32_t* d_tile_active = nullptr;
    float* d_x_f32 = nullptr;
    float* d_tmp_f32 = nullptr;
    float* d_b_f32 = nullptr;
    float* d_r_f32 = nullptr;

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

static SmootherParams make_jac1(double omega) {
    SmootherParams p{};
    p.num_pre = 1;
    p.num_post = 1;
    p.pre_omegas[0] = omega;
    p.post_omegas[0] = omega;
    return p;
}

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

// See `agmg_internal.h`.
struct fu_agmg_internal::SolverParts {
    // Spare bytes kept between two handles, per memory space; beyond this they are freed.
    static constexpr size_t KEEP_BYTES = size_t{32} << 20;

    BufferPool device{BufferPool::DEVICE};
    BufferPool pinned{BufferPool::PINNED};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    RebuildTimes times;

    SolverParts() {
        device.set_mixed_sizes();
        pinned.set_mixed_sizes();
    }
    ~SolverParts() {
        times.print("gpu-amg local-solve");
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
};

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
    // Full fine matrix on the host. Its pattern is fixed by the analysis; a rebuild replaces the
    // values.
    HostCsr host_fine;
    std::vector<int32_t> host_full_from_upper;

    // Adaptive frozen-P Galerkin refresh state
    int32_t steps_since_rebuild = 0;
    int32_t base_iters = 0;
    int32_t last_iters = 0;
    int32_t last_full_iters = 0;
    KrylovCheck next_check;
    bool has_base_iters = false;
    bool has_full_base_iters = false;
    bool force_rebuild_next = false;
    int32_t galerkin_refreshes = 0;
    RebuildTimes rebuild_times;

    // Rebuilds from device values of a matrix with at least `device_setup_min` rows run on the
    // device, down to the first level with at most `device_setup_tail` rows; the host builds the
    // rest. Both sides give the same hierarchy, bit for bit, so the choice is one of time only:
    // SETUP_AUTO takes the device while this process has one storm on the card. Several storms keep
    // a card busy, and then a rebuild on the host runs beside the work of the others instead of in
    // front of it. FAST_UNSTEADY_GPU_AMG_SETUP=device or host settles it.
    enum SetupSide { SETUP_AUTO, SETUP_ON_DEVICE, SETUP_ON_HOST };
    SetupSide setup_side = SETUP_AUTO;
    bool counted_storm = false; // in `storms_on`
    int32_t device_setup_min = 16384;
    int32_t device_setup_tail = 4096;
    int32_t* d_setup_flags = nullptr;
    int32_t* h_setup_flags = nullptr;
    PairRec* h_setup_rec = nullptr;
    uint32_t* h_setup_entries = nullptr;
    size_t h_setup_entries_cap = 0;
    int32_t* h_setup_agg = nullptr;
    std::vector<PairNode> setup_nodes;
    int32_t setup_scan_passes = 0; // pairings of the last rebuild with rows the device could not rank

    // Frozen-P staleness guards of the device (VRAM) Galerkin refresh. The pairwise aggregates
    // and their quality bound are built for one operator; a refresh reuses them only while the
    // operator stays close to it:
    //  - wetting: off-diagonal level-0 entries that were exactly zero at the build and are
    //    nonzero now, as a fraction of the level-0 off-diagonals (`rebuild_wet_frac`, 0 = off);
    //  - time step: dt outside [dt_build / r, dt_build * r] (`rebuild_dt_ratio` = r, <= 1 = off),
    //    because the Napov-Notay pair quality is not invariant under the Fourier number;
    //  - iterations: a full-tolerance solve above max(32, 1.5 base) or any solve above
    //    max(48, 2 base) (`legacy_degrade` restores max(60, 2 base) / max(80, 3 base)).
    double rebuild_wet_frac = 0.02;
    double rebuild_dt_ratio = 4.0;
    bool legacy_degrade = false;
    // Exact round-down Q0.16 smoother weights (FAST_UNSTEADY_GPU_AMG_CERT_STRICT; see `q16_mag`).
    bool rtz_exact = false;
    double dt_current = 0.0;
    double dt_at_rebuild = 0.0;
    uint32_t* d_built_zero_bits = nullptr; // level-0 entries that were 0.0 at the last build
    int32_t off_nnz0 = 0;
    uint64_t rebuilds_wet = 0;
    uint64_t rebuilds_dt = 0;
    uint64_t rebuilds_iters = 0;

    // Rests the slow-solve rules above while their rebuilds do not make the solves faster (device
    // refresh path; FAST_UNSTEADY_GPU_REBUILD_BACKOFF=0 restores the plain rules).
    RebuildBackoff backoff;
    uint64_t rebuilds_slow = 0;  // rebuilds for slow solves, both rules
    uint64_t rebuilds_held = 0;  // refreshes on which the rest replaced a rebuild
    uint64_t rebuilds_joined = 0;  // rebuilds for coupled rows outside the aggregates
    // Rows the last build left out of the aggregates although they had couplings: the pairwise
    // aggregation leaves strongly dominant rows to the smoother. `coupled_rows_drifted` counts
    // only the rows that came on top of these.
    int32_t outside_at_build = 0;
    bool count_outside_from_build = false;  // FAST_UNSTEADY_GPU_REBUILD_BACKOFF=1 or rows

    // Cumulative Krylov telemetry for this handle (all solves since create, across
    // rebuilds): a histogram of iterations per solve plus setup/solve time sums.
    std::vector<uint64_t> iters_hist;
    uint64_t stat_solves = 0;
    double stat_setup_ms = 0.0;
    double stat_solve_ms = 0.0;

    void record_solve_stats(int32_t iters, double setup_ms, double solve_ms) {
        if (iters < 0) iters = 0;
        if (static_cast<size_t>(iters) >= iters_hist.size()) {
            iters_hist.resize(static_cast<size_t>(iters) + 1, 0);
        }
        iters_hist[static_cast<size_t>(iters)]++;
        stat_solves++;
        if (std::isfinite(setup_ms) && setup_ms > 0.0) stat_setup_ms += setup_ms;
        if (std::isfinite(solve_ms) && solve_ms > 0.0) stat_solve_ms += solve_ms;
    }

    // Nearest-rank percentile of the recorded iterations-per-solve histogram.
    int32_t iters_percentile(double p) const {
        if (stat_solves == 0) return 0;
        uint64_t rank = static_cast<uint64_t>(std::ceil(p * static_cast<double>(stat_solves)));
        if (rank < 1) rank = 1;
        uint64_t cum = 0;
        for (size_t k = 0; k < iters_hist.size(); ++k) {
            cum += iters_hist[k];
            if (cum >= rank) return static_cast<int32_t>(k);
        }
        return iters_hist.empty() ? 0 : static_cast<int32_t>(iters_hist.size() - 1);
    }

    void fill_hierarchy_stats(FuGpuAgmgHierarchyStats* out) const {
        std::memset(out, 0, sizeof(*out));
        out->num_levels = num_levels;
        out->coarsest_n = levels.empty() ? 0 : levels.back().n;
        out->solves = static_cast<int32_t>(stat_solves);
        out->iters_median = iters_percentile(0.50);
        out->iters_p95 = iters_percentile(0.95);
        out->iters_max = iters_hist.empty() ? 0 : static_cast<int32_t>(iters_hist.size() - 1);
        out->operator_complexity = operator_complexity;
        out->setup_ms_total = stat_setup_ms;
        out->solve_ms_total = stat_solve_ms;
    }

    // Device state
    BufferPool buffers{BufferPool::DEVICE};
    BufferPool pinned_buffers{BufferPool::PINNED};
    // Where a short-lived handle takes its buffers, stream and events from (see `lend_parts`).
    fu_agmg_internal::SolverParts* parts = nullptr;
    bool holds_parts = false;
    // Fine-level pattern, uploaded once per analysis (see `upload_fine_pattern`).
    const int32_t* d_fine_row_ptr = nullptr;
    const int32_t* d_fine_col_idx = nullptr;
    const int32_t* d_fine_diag_pos = nullptr;
    const int32_t* d_full_from_upper = nullptr;
    std::vector<DevLevel> levels;
    int num_levels = 0;
    int fuse_start_level = 0;
    int coarsest_mode = 0; // 0 = dense Cholesky, 1 = exact diagonal, 2 = iterative cheb
    bool use_diag_precond_only = false;
    // Point-Jacobi PCG (`fu_agmg_internal::set_jacobi`). `jacobi_only` says whether the levels on
    // the device are the fine one alone; it is off while a fallback holds the hierarchy.
    static constexpr int64_t JACOBI_HOLD = 60;
    bool jacobi_wanted = false;
    bool jacobi_only = false;
    bool jacobi_uncapped = false; // no memory for the hierarchy: run on to `cfg.max_iters`
    fu_agmg_internal::JacobiOptions jacobi_opts{};
    fu_agmg_internal::JacobiStats jacobi_counts{};
    int64_t jacobi_hold = 0;      // matrix refreshes left before Jacobi is tried again
    int64_t jacobi_hold_len = JACOBI_HOLD;
    bool sticky_k_cycle = false;
    int32_t v_fail_streak = 0;
    // Sticky K-top2 solves since the latch; after `k_reprobe_interval` of them (or one that
    // converges in at most `K_REPROBE_FAST_ITERS`), the next solve probes V-PCG again, so a
    // transient wetting front cannot hold the K-cycle until the next rebuild. 0 = never.
    int32_t k_sticky_solves = 0;
    int32_t k_reprobe_interval = 20;
    static constexpr int K_REPROBE_FAST_ITERS = 12;
    double operator_complexity = 1.0;
    uint64_t vram_used_bytes = 0;

    double* d_L_row = nullptr;
    double* d_L_col = nullptr;
    double* d_L_inv_diag = nullptr;

    double* d_x = nullptr;
    double* d_b = nullptr;
    double* d_r = nullptr;
    double* d_w = nullptr;
    // FCG(m) cyclic direction window (m <= 16, default 4): search directions and
    // their matrix products, orthogonalized via fused multi-dot/multi-ortho kernels.
    double* d_D_hist[MAX_FCG_M] = {};
    double* d_Q_hist[MAX_FCG_M] = {};
    double* d_wq = nullptr;
    double* d_dots = nullptr;
    double* d_rr = nullptr;
    double* d_gamma_hist = nullptr; // hist_pairs FCG window denominators d_j^T q_j
    double* d_rz_pair = nullptr;    // 2-slot ping-pong r^T z for zero-memcpy PCG
    double* d_ortho_num = nullptr;  // MAX_ORTHO_PACK projection numerators for fused FCG/deflation
    // True when `d_x` holds the previous solve's solution on this pattern, usable
    // as the next solve's warm-start guess.
    bool has_prev_x = false;
    std::unique_ptr<fu_agmg_internal::JacobiSeed> pending_seed;
    // Per-iteration Krylov scalars of the current host-check batch (8 iterations x
    // [rr, gamma, rz]), written directly by `sum_block_partials_mirror_kernel` and
    // read back once per batch by the batched PCG/FCG convergence checks.
    double* d_scalars_hist = nullptr;
    double* d_partials = nullptr; // max(3, hist_pairs + deflate_k) * ceil(n0 / 256) partials
    double* d_new_diag = nullptr;
    double* d_upper_val = nullptr;
    // In a selective DW session d_upper_val is the immutable upper triangle
    // at the last complete coarse update. It never aliases the live fine rows.
    bool selective = false, reused_coarse = false;
    int coarse_iters = 0;
    fu_agmg_internal::RefreshCounts refresh_counts{};
    static constexpr size_t BAD_DIAG_SLOTS = 4;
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
    CoarseSubcycleDesc w_sb_desc{};
    CoarseSubcycleDesc k_sb_desc{};

    // Warm-start scale for the next solve, clamped on set and consumed by that solve.
    double warm_scale_pending = 1.0;

    // Wave-3 / Frontier opt-ins read from the environment at create.
    int32_t pod_k = 0;
    bool vram_active = false;
    bool use_packed_q16 = false;
    // Rung 3 controls: bounded top-k W-cycle, adaptive W escalation, fused FCG(m),
    // Braess-Notay over-relaxed prolongation omega_c, single-block coarse W-cycle,
    // and cross-Newton slow-mode deflated FCG (subspace recycling).
    uint32_t w_cycle_mask = 0x6u; // default W-top2 (levels 1 and 2 only, V below)
    bool adaptive_use_w = false;
    int32_t w_regime_iters = 0;  // FAST_UNSTEADY_GPU_AMG_W_REGIME, 0 = off (`note_v_converged`)
    bool w_use_pcg = false;
    bool sticky_k_persist = false;
    bool sb_w_mode = false;
    bool use_jac1_smoother = false;
    double jac1_omega = 0.8;
    double w_omega_c = 1.0;
    double v_omega_c = 1.0;
    int32_t v_grace_iters = -1;
    int32_t fcg_m = 4;
    int32_t deflate_k = 0;
    int32_t deflate_min_iters = 12;
    // Cross-Newton deflation subspace (V, W = A V) with V^T A V = I_r.
    double* d_def_U[MAX_DEFLATE_K] = {};
    double* d_def_Q[MAX_DEFLATE_K] = {};
    double* d_def_gram = nullptr;
    double* d_def_T = nullptr;
    double* d_def_alpha = nullptr;
    double* h_def_pinned = nullptr;
    int32_t def_count = 0;
    int32_t def_active = 0;
    int32_t def_next = 0;
    // Ring of the last accepted solution deltas for the POD/Galerkin seed. All four
    // slots are allocated when pod_k > 0 so the combine kernel always reads valid
    // pointers; only the first pod_k slots take part in the ring.
    double* d_pod_u[4] = {nullptr, nullptr, nullptr, nullptr};
    int32_t pod_count = 0;
    int32_t pod_next = 0;

    // Certified-inexact stop (device solves only; see `set_certified_stop`). The weights are
    // owned by the caller; the max scalar and its pinned mirror live outside `free_gpu`, so a
    // hierarchy rebuild keeps them.
    const double* cert_w = nullptr;
    double cert_tol = 0.0;
    double* d_cert_max = nullptr;
    double* h_cert_pinned = nullptr;
    bool cert_armed = false; // true only inside `solve_device`
    int32_t cert_n = 0;
    uint64_t cert_stop_count = 0;
    // Bound form (`fu_agmg_internal::FU_CERT_*`): legacy weights max |r_i| w_i, or the row-sum
    // (Fix 1) / 1-ring Schur-Collatz (Fix 2) barriers, where `cert_w` holds 1 / s_i (or -1) and
    // `cert_cand` the caller's sliver / dry candidate flags. The sliver mask and its counter
    // live outside `free_gpu` with the other certificate buffers.
    int32_t cert_mode = 0;
    const uint8_t* cert_cand = nullptr;
    uint8_t* d_sliver_mask = nullptr;
    int32_t sliver_mask_n = 0;
    unsigned long long* d_sliver_count = nullptr;
    // Pinned mirror of `d_sliver_count`, copied asynchronously after each selection; valid
    // once the solve's own stream syncs (no extra synchronization for telemetry).
    unsigned long long* h_sliver_count_pinned = nullptr;
    uint64_t sliver_selections = 0;
    // A12 acceptance telemetry of certified device solves (final true-residual decision).
    uint64_t accept_norm_only = 0;
    uint64_t accept_cert_only = 0;
    uint64_t accept_both = 0;
    uint64_t accept_none = 0;
    // Enclosure check of each accepted certified solve (FU_CERT_ENCLOSURE; `cert_mode` is then
    // FU_CERT_SCHUR_COLLATZ, which proposes when to stop). Buffers live outside `free_gpu`.
    bool cert_enclosure = false;
    double* d_enclosure_base = nullptr;
    unsigned int* d_enclosure_failed = nullptr;
    unsigned int* h_enclosure_failed_pinned = nullptr;
    uint64_t enclosure_shown = 0;
    uint64_t enclosure_not_shown = 0;
    uint64_t enclosure_extra_iters = 0;

    // Is `d_x` within `tol` of every exact solution of A y = d_b_in, in every cell? (one sync).
    // Needs `d_r` = d_b_in - A d_x and the sliver lifts `enqueue_cert_max` left for that `d_r`.
    int32_t check_enclosure(int n, const double* d_b_in, double tol, bool& shown) {
        shown = false;
        const DevLevel& L = levels[0];
        const int blk = 256, grd = (n + blk - 1) / blk;
        cert_enclosure_base_kernel<<<1, blk, 0, stream>>>(grd, d_partials + grd, tol, d_enclosure_base);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        CUDA_TRY(&last_error, cudaMemsetAsync(d_enclosure_failed, 0, sizeof(unsigned int), stream));
        cert_enclosure_kernel<<<grd, blk, 0, stream>>>(n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_diag,
                                                       d_sliver_mask, d_b_in, d_x, d_r, tol,
                                                       d_enclosure_base, d_enclosure_failed);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        // A launch that failed would leave the count at 0, which means "shown".
        CUDA_TRY(&last_error, cudaGetLastError());
        *h_enclosure_failed_pinned = 1u;
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_enclosure_failed_pinned, d_enclosure_failed,
                                              sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        shown = *h_enclosure_failed_pinned == 0u;
        return FU_GPU_AGMG_OK;
    }

    bool cert_enabled() const {
        return cert_w != nullptr && cert_tol > 0.0 && d_cert_max != nullptr &&
               (cert_mode == 0 || (levels.size() > 0 && (cert_mode == 1 || d_sliver_mask)));
    }

    // Pick this solve's independent sliver set from the current level-0 operator (Fix 2).
    int32_t select_cert_slivers(int n) {
        if (cert_mode != 2 || !d_sliver_mask || !cert_cand || levels.empty() || n > sliver_mask_n) return FU_GPU_AGMG_OK;
        const DevLevel& L = levels[0];
        int blk = 256, grd = (n + blk - 1) / blk;
        cert_select_indep_slivers_kernel<<<grd, blk, 0, stream>>>(
            n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_diag, cert_w, cert_cand, d_sliver_mask,
            d_sliver_count);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        if (d_sliver_count && h_sliver_count_pinned) {
            cudaMemcpyAsync(h_sliver_count_pinned, d_sliver_count, sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost, stream);
        }
        ++sliver_selections;
        return FU_GPU_AGMG_OK;
    }

    // Enqueue the certificate bound of the current `d_r` into `d_cert_max` and its async copy
    // to the pinned mirror; the caller's next stream sync makes `*h_cert_pinned` valid.
    int32_t enqueue_cert_max(int n) {
        int blk = 256, grd = (n + blk - 1) / blk;
        if (cert_mode != 0) {
            const DevLevel& L = levels[0];
            cert_schur_collatz_partial_kernel<<<grd, blk, 0, stream>>>(
                n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_diag, cert_w,
                (cert_mode == 2) ? d_sliver_mask : nullptr, d_r, d_partials, d_partials + grd);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            cert_schur_collatz_final_kernel<<<1, blk, 0, stream>>>(grd, d_partials, d_partials + grd,
                                                                   d_cert_max);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        } else if (grd > 1) {
            cert_wmax_partial_kernel<<<grd, blk, 0, stream>>>(n, d_r, cert_w, d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            cert_wmax_final_kernel<<<1, blk, 0, stream>>>(grd, d_partials, d_cert_max);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        } else {
            cert_wmax_partial_kernel<<<1, blk, 0, stream>>>(n, d_r, cert_w, d_cert_max);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_cert_pinned, d_cert_max, sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
        return FU_GPU_AGMG_OK;
    }

    // Weighted max of the current `d_r` (one sync).
    int32_t cert_residual_max(int n, double& out) {
        int32_t rc = enqueue_cert_max(n);
        if (rc != FU_GPU_AGMG_OK) return rc;
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        out = *h_cert_pinned;
        return FU_GPU_AGMG_OK;
    }

    bool use_v_fp32() const {
        return cfg.precision_mode == FU_GPU_AGMG_PREC_V_FP32 ||
               cfg.precision_mode == FU_GPU_AGMG_PREC_RTZ_Q16_V32;
    }

    bool use_q16() const {
        return cfg.precision_mode == FU_GPU_AGMG_PREC_RTZ_Q16 ||
               cfg.precision_mode == FU_GPU_AGMG_PREC_RTZ_Q16_V32;
    }

    bool use_relaxed_w() const {
        return cfg.cycle_mode == FU_GPU_AGMG_CYCLE_RELAXED_W;
    }

    // Adaptive-cycle escalation policy. `cfg.max_iters` is a cap and nothing else: none of
    // these depends on it, so two caps that are never reached give bitwise identical solves.
    int adaptive_probe_limit() const {
        if (jacobi_only) {
            return jacobi_uncapped ? cfg.max_iters : std::min(cfg.max_iters, jacobi_opts.max_iters);
        }
        return (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && !use_diag_precond_only)
                   ? std::min(cfg.max_iters, cfg.adaptive_switch_iters)
                   : cfg.max_iters;
    }

    int adaptive_grace_iters() const {
        return (v_grace_iters >= 0) ? v_grace_iters : 16;
    }

    // A V-PCG probe escalated to K-top2: latch after two in a row.
    void note_v_escalation() {
        if (++v_fail_streak >= 2) {
            sticky_k_cycle = true;
            k_sticky_solves = 0;
        }
    }

    // A V-PCG probe converged. With the relaxed-W regime on (`w_regime_iters` > 0), one that took
    // at least that many iterations makes the next solves run the relaxed W-cycle from the start,
    // until the latch is released as for K-top2 (`note_sticky_k_solve`) or by a rebuild. The
    // choice reads this handle's own iteration counts only.
    void note_v_converged(int iters) {
        v_fail_streak = 0;
        if (w_regime_iters > 0 && iters >= w_regime_iters && uses_w_cycle()) {
            sticky_k_cycle = true;
            k_sticky_solves = 0;
        }
    }

    // A solve ran K-top2 from the start because of the latch: release it periodically.
    void note_sticky_k_solve(bool conv, int iters) {
        if (!sticky_k_cycle || sticky_k_persist || k_reprobe_interval <= 0 ||
            cfg.cycle_mode != FU_GPU_AGMG_CYCLE_ADAPTIVE) {
            return;
        }
        if (++k_sticky_solves >= k_reprobe_interval || (conv && iters <= K_REPROBE_FAST_ITERS)) {
            sticky_k_cycle = false;
            v_fail_streak = 0;
            k_sticky_solves = 0;
        }
    }

    bool uses_w_cycle() const {
        return use_relaxed_w() || (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && adaptive_use_w);
    }

    bool w_at_level(int l, int nl) const {
        return ((w_cycle_mask & (1u << l)) != 0u) && (l >= 1) && (l < nl - 1);
    }

    bool use_safe_f32() const {
        return cfg.precision_mode == FU_GPU_AGMG_PREC_MP_SAFE_F32_ALL || use_v_fp32() ||
               use_q16();
    }

    bool level_uses_f32(int l) const {
        return use_safe_f32() && l < fuse_start_level;
    }

    bool level_uses_q16(int l) const {
        return use_q16() && l < fuse_start_level;
    }

    bool alloc_k_buffers_for(int l) const {
        if (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_V_PCG) return false;
        // Bounded W-cycle needs no K-cycle dot-product buffers at any level.
        if (uses_w_cycle()) return false;
        // K-top2 (0x6) uses K-cycle on levels 1 and 2 (when not the coarsest level)
        return (l == 1 || l == 2) && (l < num_levels - 1);
    }

    int alloc_hist_pairs() const {
        if (jacobi_only) return 1;
        const bool need_fcg =
            (cfg.cycle_mode != FU_GPU_AGMG_CYCLE_V_PCG) || (deflate_k > 0) || (pod_k > 0);
        if (vram_active && !need_fcg) return 1;
        return std::max(fcg_m, (pod_k > 0 ? 4 : 1));
    }

    // Returns the hierarchy's device buffers to `buffers` and resets the solver state. The stream,
    // the events, the pinned host buffers and the fine-level pattern stay for the next rebuild. The
    // GPU must be done with the buffers before they are handed out again.
    void recycle() {
        if (v_graph_exec) { cudaGraphExecDestroy(v_graph_exec); v_graph_exec = nullptr; }
        if (v_graph) { cudaGraphDestroy(v_graph); v_graph = nullptr; }
        if (k_graph_exec) { cudaGraphExecDestroy(k_graph_exec); k_graph_exec = nullptr; }
        if (k_graph) { cudaGraphDestroy(k_graph); k_graph = nullptr; }
        for (size_t l = 0; l < levels.size(); ++l) {
            DevLevel& dl = levels[l];
            if (l > 0) {
                buffers.give(dl.d_row_ptr);
                buffers.give(dl.d_col_idx);
                buffers.give(dl.d_diag_pos);
            }
            if (dl.d_delta_d == dl.d_tmp) dl.d_delta_d = nullptr;
            buffers.give(dl.d_val);
            buffers.give(dl.d_diag);
            buffers.give(dl.d_jac_inv_d);
            buffers.give(dl.d_l1_inv_d);
            buffers.give(dl.d_agg);
            buffers.give(dl.d_agg_ptr);
            buffers.give(dl.d_agg_members);
            buffers.give(dl.d_src_ptr);
            buffers.give(dl.d_src_idx);
            buffers.give(dl.d_val_norm_f32);
            buffers.give(dl.d_val_q16);
            buffers.give(dl.d_val_sign);
            buffers.give(dl.d_off_packed);
            buffers.give(dl.d_tile_active);
            buffers.give(dl.d_x_f32);
            buffers.give(dl.d_tmp_f32);
            buffers.give(dl.d_b_f32);
            buffers.give(dl.d_r_f32);
            buffers.give(dl.d_x);
            buffers.give(dl.d_tmp);
            buffers.give(dl.d_b);
            buffers.give(dl.d_r);
            buffers.give(dl.d_delta_d);
            buffers.give(dl.d_c1);
            buffers.give(dl.d_v1);
            buffers.give(dl.d_t);
            buffers.give(dl.d_c2);
            buffers.give(dl.d_v2);
            buffers.give(dl.d_dots1);
            buffers.give(dl.d_dots2);
        }
        levels.clear();
        num_levels = 0;
        buffers.give(d_L_row);
        buffers.give(d_L_col);
        buffers.give(d_L_inv_diag);
        buffers.give(d_x);
        buffers.give(d_b);
        buffers.give(d_r);
        if (d_new_diag == d_w) d_new_diag = nullptr;
        buffers.give(d_new_diag);
        buffers.give(d_w);
        for (int j = 0; j < MAX_FCG_M; ++j) {
            buffers.give(d_D_hist[j]);
            buffers.give(d_Q_hist[j]);
        }
        buffers.give(d_wq);
        buffers.give(d_dots);
        buffers.give(d_rr);
        buffers.give(d_gamma_hist);
        buffers.give(d_rz_pair);
        buffers.give(d_ortho_num);
        buffers.give(d_scalars_hist);
        buffers.give(d_partials);
        for (int j = 0; j < MAX_DEFLATE_K; ++j) {
            buffers.give(d_def_U[j]);
            buffers.give(d_def_Q[j]);
        }
        buffers.give(d_def_gram);
        buffers.give(d_def_T);
        buffers.give(d_def_alpha);
        for (int j = 0; j < 4; ++j) buffers.give(d_pod_u[j]);
        buffers.give(d_upper_val);
        buffers.give(d_bad_diag);
        buffers.give(d_setup_flags);
        def_count = 0;
        def_active = 0;
        def_next = 0;
        pod_count = 0;
        pod_next = 0;
        buffers.give(d_built_zero_bits);
        off_nnz0 = 0;
        uploaded = false;
        has_prev_x = false;
        if (!sticky_k_persist) {
            sticky_k_cycle = false;
            v_fail_streak = 0;
            k_sticky_solves = 0;
        }
        steps_since_rebuild = 0;
        has_base_iters = false;
        has_full_base_iters = false;
        force_rebuild_next = false;
        base_iters = 0;
        last_iters = 0;
        last_full_iters = 0;
        next_check = {};
        vram_used_bytes = 0;
    }

    // Releases everything tied to the analyzed pattern.
    void free_gpu() {
        recycle();
        auto release = [&](const int32_t*& p) {
            if (holds_parts) buffers.give(p);
            else fu_agmg_internal::release_buffer(const_cast<int32_t*>(p));
            p = nullptr;
        };
        release(d_fine_row_ptr);
        release(d_fine_col_idx);
        release(d_fine_diag_pos);
        release(d_full_from_upper);
        pinned_buffers.give(h_def_pinned);
        pinned_buffers.give(h_scalars_pinned);
        pinned_buffers.give(h_diag_pinned);
        pinned_buffers.give(h_io_pinned);
        pinned_buffers.give(h_upper_pinned);
        pinned_buffers.give(h_bad_diag_pinned);
        pinned_buffers.give(h_setup_flags);
        pinned_buffers.give(h_setup_rec);
        pinned_buffers.give(h_setup_entries);
        h_setup_entries_cap = 0;
        pinned_buffers.give(h_setup_agg);
        setup_nodes = std::vector<PairNode>();
        if (holds_parts) {
            for (BufferPool* pool : {&buffers, &pinned_buffers}) {
                if (pool->spare_bytes() > fu_agmg_internal::SolverParts::KEEP_BYTES) pool->trim();
            }
            swap_parts();
        }
        buffers.trim();
        pinned_buffers.trim();
        if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
        if (ev_stop) { cudaEventDestroy(ev_stop); ev_stop = nullptr; }
        if (stream && stream != external_stream) { cudaStreamDestroy(stream); }
        stream = external_stream;
        host_fine = HostCsr();
        host_full_from_upper.clear();
    }

    // Takes the lent parts, or hands them back.
    void swap_parts() {
        buffers.swap(parts->device);
        pinned_buffers.swap(parts->pinned);
        std::swap(stream, parts->stream);
        std::swap(ev_start, parts->ev_start);
        std::swap(ev_stop, parts->ev_stop);
        holds_parts = !holds_parts;
    }

    ~FuGpuAgmgHandle() {
        const DeviceScope selected_device(cfg.device_id);
        if (stream) cudaStreamSynchronize(stream);
        if (counted_storm) storms_on(cfg.device_id).fetch_sub(1);
        if (parts) parts->times.add(rebuild_times);
        else rebuild_times.print("gpu-amg");
        if (rebuilds_slow + rebuilds_held + rebuilds_joined + rebuilds_wet > 0 && fu_env::flag_on("FAST_UNSTEADY_GPU_REBUILD_STATS")) {
            std::fprintf(stderr, "gpu-amg rebuild reasons: slow solves %llu, wetting %llu, rows outside the aggregates %llu, time step %llu; "
                         "held back %llu\n",
                         static_cast<unsigned long long>(rebuilds_slow), static_cast<unsigned long long>(rebuilds_wet),
                         static_cast<unsigned long long>(rebuilds_joined),
                         static_cast<unsigned long long>(rebuilds_dt), static_cast<unsigned long long>(rebuilds_held));
        }
        free_gpu();
        if (d_cert_max) { cudaFree(d_cert_max); d_cert_max = nullptr; }
        if (h_cert_pinned) { cudaFreeHost(h_cert_pinned); h_cert_pinned = nullptr; }
        if (d_sliver_mask) { cudaFree(d_sliver_mask); d_sliver_mask = nullptr; }
        if (d_sliver_count) { cudaFree(d_sliver_count); d_sliver_count = nullptr; }
        if (h_sliver_count_pinned) { cudaFreeHost(h_sliver_count_pinned); h_sliver_count_pinned = nullptr; }
        if (d_enclosure_base) { cudaFree(d_enclosure_base); d_enclosure_base = nullptr; }
        if (d_enclosure_failed) { cudaFree(d_enclosure_failed); d_enclosure_failed = nullptr; }
        if (h_enclosure_failed_pinned) { cudaFreeHost(h_enclosure_failed_pinned); h_enclosure_failed_pinned = nullptr; }
    }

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
                uint64_t nm = static_cast<uint64_t>(host_levels[l].n_members);
                bytes += n * 4 + (nc + 1) * 4 + nm * 4;
            }
            if (l > 0) {
                uint64_t sp = nnz + 1;
                uint64_t si = static_cast<uint64_t>(host_levels[l].n_src);
                bytes += sp * 4 + si * 4;
            }
            // d_x, d_tmp, d_b, d_r, d_delta_d (delta aliased to d_tmp under vram_active
            // except on coarse levels where bounded/single-block W-cycle stores its residual)
            bool sep_delta = !vram_active ||
                             (uses_w_cycle() &&
                              (w_at_level(l, nl) || (sb_w_mode && l >= f_start && l < nl - 1)));
            bytes += n * 8 * (jacobi_only ? 1 : (sep_delta ? 5 : 4));
            if (cfg.cycle_mode != FU_GPU_AGMG_CYCLE_V_PCG && !uses_w_cycle() &&
                (l == 1 || l == 2) && (l < nl - 1)) {
                bytes += n * 8 * 5 + 5 * 8;
            }
            if (use_safe_f32() && l < f_start) {
                if (use_q16()) {
                    uint64_t q16_bytes = use_packed_q16
                                             ? ((nnz > n ? (nnz - n) : 1) * 4)
                                             : (nnz * 2 + ((nnz + 31) / 32) * 4);
                    bytes += std::max(q16_bytes, nnz * 2 + ((nnz + 31) / 32) * 4) + n * 4 * 3;
                } else {
                    bytes += nnz * 4 + n * 4 * 3;
                }
                if (use_v_fp32()) bytes += n * 4; // d_r_f32
                if (vram_active) bytes += ((n + 31) / 32) * 4; // d_tile_active
            }
        }
        if (c_mode == 0) {
            uint64_t nc = static_cast<uint64_t>(host_levels[nl - 1].A.n);
            bytes += nc * nc * 8 * 2 + nc * 8;
        }
        uint64_t n0 = static_cast<uint64_t>(host_levels[0].A.n);
        uint64_t nnz0 = static_cast<uint64_t>(host_levels[0].A.nnz);
        uint64_t u_nnz = static_cast<uint64_t>(upper_nnz);
        // d_x, d_b, d_r, d_w, d_new_diag, 4*d_D_hist, 4*d_Q_hist + d_upper_val + d_full_from_upper + scalars
        // (+ d_rz_prev, the 4 FCG denominators and the 24-double batched-check history)
        // Under vram_active: d_new_diag aliases d_w, a V-PCG-only handle keeps one
        // D/Q history pair, an embedded (external-stream) handle never uploads host
        // upper values, and the POD ring adds its four slots when enabled.
        {
            uint64_t hist_pairs = static_cast<uint64_t>(alloc_hist_pairs());
            uint64_t vecs = 5 + 2 * hist_pairs;
            if (vram_active) vecs -= 1;
            if (pod_k > 0) vecs += 4;
            if (deflate_k > 0) vecs += 2 * static_cast<uint64_t>(deflate_k);
            bytes += n0 * 8 * vecs + nnz0 * 4 + 76 + 16 + hist_pairs * 8 +
                     static_cast<uint64_t>(MAX_ORTHO_PACK) * 8 + 24 * 8;
            if (deflate_k > 0) {
                bytes += static_cast<uint64_t>(MAX_DEFLATE_K * (2 * MAX_DEFLATE_K + 3)) * 8;
            }
            if (selective || !(vram_active && external_stream)) bytes += u_nnz * 8;
        }
        {
            uint64_t p_slots = static_cast<uint64_t>(std::max(3, alloc_hist_pairs() + deflate_k));
            bytes += ((n0 + 255) / 256) * p_slots * 8; // d_partials
        }
        bytes += ((nnz0 + 31) / 32 + 1) * 4 + 4; // d_built_zero_bits + the 4th d_bad_diag slot
        return bytes;
    }

    // Full matrix of `u_val` in `host_fine`. The pattern is built once per analysis; later calls
    // only replace values.
    int32_t load_fine_matrix(const double* u_val, HostTeam& team) {
        if (host_fine.n == upper_n && !host_full_from_upper.empty() &&
            refill_full_csr(host_fine, host_full_from_upper, u_val, team)) {
            return FU_GPU_AGMG_OK;
        }
        return expand_upper_to_full_csr(upper_n, upper_row_ptr, upper_col_idx, u_val, host_fine,
                                        host_full_from_upper, upper_in_full, team, &last_error);
    }

    // Rebuilds the hierarchy for the upper-triangle values `u_val` and uploads it. `d_upper_src`
    // holds the same values on the device, or is null when they exist only on the host.
    int32_t rebuild(const double* u_val, const double* d_upper_src) {
        RebuildClock clock(&rebuild_times);
        HostTeam team(upper_n);
        int32_t rc = load_fine_matrix(u_val, team);
        if (rc != FU_GPU_AGMG_OK) return rc;
        clock.mark(RebuildTimes::EXPAND);
        std::vector<HostLevel> host_levels =
            build_agmg_hierarchy(std::move(host_fine), cfg.beta, cfg.mu_max, cfg.coarsest_max,
                                 jacobi_only ? 1 : MAX_LEVELS, team, &rebuild_times);
        rc = upload_hierarchy(host_levels, u_val, d_upper_src);
        host_fine = std::move(host_levels[0].A);
        return rc;
    }

    // The fine-level pattern depends only on the mesh, so it is uploaded once and ensemble storms
    // on one mesh share it.
    int32_t upload_fine_pattern(const HostCsr& A) {
        if (d_full_from_upper) return FU_GPU_AGMG_OK;
        struct { const int32_t** d_ptr; const std::vector<int32_t>* src; } arrays[] = {
            {&d_fine_row_ptr, &A.row_ptr},
            {&d_fine_col_idx, &A.col_idx},
            {&d_fine_diag_pos, &A.diag_pos},
            {&d_full_from_upper, &host_full_from_upper},
        };
        for (const auto& a : arrays) {
            if (*a.d_ptr) continue;
            if (holds_parts) { // a local pattern, of no use to other sessions
                CUDA_TRY(&last_error, buffers.take(a.d_ptr, a.src->size()));
                CUDA_TRY(&last_error, cudaMemcpyAsync(const_cast<int32_t*>(*a.d_ptr), a.src->data(),
                                                      a.src->size() * sizeof(int32_t),
                                                      cudaMemcpyHostToDevice, stream));
                continue;
            }
            void* d_ptr = nullptr;
            CUDA_TRY(&last_error, fu_agmg_internal::shared_upload(
                                      &d_ptr, a.src->data(), a.src->size() * sizeof(int32_t)));
            *a.d_ptr = static_cast<const int32_t*>(d_ptr);
        }
        return FU_GPU_AGMG_OK;
    }

    // Pinned host memory, allocated once and kept until `free_gpu`.
    template <class T>
    cudaError_t pinned(T** p, size_t count) {
        return *p ? cudaSuccess : pinned_buffers.take(p, count);
    }

    // ---- Rebuild on the device (`agmg_setup.cuh`) ---------------------------------------------
    //
    // The functions below return false when anything stands in the way (memory, a value the host
    // refuses, counts beyond their types). The caller then builds on the host, which gives the same
    // hierarchy or the error to report.

#define SETUP_TRY(call)                          \
    do {                                         \
        if ((call) != cudaSuccess) return false; \
    } while (0)

    // Device memory of one step of the rebuild, back in the pool at the end of the scope. Everything
    // runs on `stream`, so work already queued on a buffer precedes that of its next user.
    class Scratch {
      public:
        explicit Scratch(FuGpuAgmgHandle& h) : h_(h) {}
        ~Scratch() {
            for (void* p : held_) h_.buffers.give(p);
        }
        Scratch(const Scratch&) = delete;
        Scratch& operator=(const Scratch&) = delete;
        template <class T>
        cudaError_t take(T** p, size_t count) {
            const auto lock = h_.vram_lock();
            const cudaError_t err = h_.buffers.borrow(p, count);
            if (err == cudaSuccess) held_.push_back(*p);
            return err;
        }

      private:
        FuGpuAgmgHandle& h_;
        std::vector<void*> held_;
    };

    // Held while a concurrent storm's memory check must not see an allocation half done.
    std::unique_lock<std::mutex> vram_lock() const {
        std::unique_lock<std::mutex> lock(fu_agmg_internal::vram_mutex(cfg.device_id),
                                          std::defer_lock);
        if (fu_agmg_internal::shared_buffers()) lock.lock();
        return lock;
    }

    // A buffer of the hierarchy itself.
    template <class T>
    cudaError_t take_level(T** p, size_t count) {
        const auto lock = vram_lock();
        return buffers.take(p, count);
    }

    struct SetupMatrix {
        int32_t n, nnz;
        const int32_t* row_ptr;
        const int32_t* col_idx;
        const double* val;
        const double* diag;
    };

    static int blocks(int32_t n) { return (n + 255) / 256; }

    // Exclusive prefix sum of `in[0 .. n]`, with `in[n]` = 0, so that `out[n]` is the total.
    bool launch_scan(int32_t n, const int32_t* d_in, int32_t* d_out) {
        struct Pass { int32_t n; const int32_t* in; int32_t* out; };
        Scratch scratch(*this);
        std::vector<Pass> passes{{n + 1, d_in, d_out}};
        while (passes.back().n > SCAN_CHUNK) {
            const Pass p = passes.back();
            const int32_t chunks = (p.n + SCAN_CHUNK - 1) / SCAN_CHUNK;
            int32_t* d_sums = nullptr;
            SETUP_TRY(scratch.take(&d_sums, static_cast<size_t>(chunks)));
            scan_chunk_sums_kernel<<<chunks, SCAN_CHUNK, 0, stream>>>(p.n, p.in, d_sums);
            SETUP_TRY(cudaPeekAtLastError());
            passes.push_back({chunks, d_sums, d_sums});
        }
        for (size_t k = passes.size(); k-- > 0;) {
            const Pass& p = passes[k];
            scan_chunks_kernel<<<(p.n + SCAN_CHUNK - 1) / SCAN_CHUNK, SCAN_CHUNK, 0, stream>>>(
                p.n, p.in, k + 1 < passes.size() ? passes[k + 1].out : nullptr, p.out);
            SETUP_TRY(cudaPeekAtLastError());
        }
        return true;
    }

    cudaError_t zero(int32_t* d_p, size_t count) {
        return cudaMemsetAsync(d_p, 0, count * sizeof(int32_t), stream);
    }

    // Waits for the queued work and reads single integers from the device.
    bool read_counts(std::initializer_list<const int32_t*> d_src, int32_t* const* out) {
        int k = 0;
        for (const int32_t* d_p : d_src) {
            SETUP_TRY(cudaMemcpyAsync(&h_setup_flags[SETUP_FLAGS + k++], d_p, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream));
        }
        SETUP_TRY(cudaStreamSynchronize(stream));
        SETUP_TRY(cudaGetLastError());
        for (int j = 0; j < k; ++j) *out[j] = h_setup_flags[SETUP_FLAGS + j];
        return true;
    }

    // One pass of `single_pairwise_pass`. The pair numbers arrive in `h_agg`.
    bool device_pairwise(const SetupMatrix& A, double beta, double mu_max, int32_t* h_agg,
                         int32_t& n_agg, bool& m_matrix, RebuildClock& clock) {
        const size_t n = static_cast<size_t>(A.n);
        Scratch scratch(*this);
        double *d_strong = nullptr, *d_row_sum = nullptr;
        int32_t *d_cnt = nullptr, *d_deg = nullptr;
        PairRec* d_rec = nullptr;
        uint32_t* d_entries = nullptr;
        SETUP_TRY(scratch.take(&d_strong, n));
        SETUP_TRY(scratch.take(&d_row_sum, n));
        SETUP_TRY(scratch.take(&d_cnt, n + 1));
        SETUP_TRY(scratch.take(&d_deg, n));
        SETUP_TRY(scratch.take(&d_rec, n));
        SETUP_TRY(zero(d_setup_flags, SETUP_FLAGS));
        SETUP_TRY(zero(d_deg, n));
        SETUP_TRY(zero(d_cnt + n, 1));
        const int grid = blocks(A.n);
        pair_stats_kernel<<<grid, 256, 0, stream>>>(A.n, beta, A.row_ptr, A.col_idx, A.val, A.diag,
                                                    d_strong, d_row_sum, d_setup_flags);
        SETUP_TRY(cudaPeekAtLastError());
        pair_count_kernel<<<grid, 256, 0, stream>>>(A.n, A.row_ptr, A.col_idx, A.val, d_strong,
                                                    d_cnt, d_deg);
        SETUP_TRY(cudaPeekAtLastError());
        if (!launch_scan(A.n, d_cnt, d_cnt)) return false;
        int32_t n_entries = 0;
        {
            int32_t* const out[] = {&n_entries};
            if (!read_counts({d_cnt + n}, out)) return false;
        }
        SETUP_TRY(scratch.take(&d_entries, static_cast<size_t>(n_entries)));
        pair_rank_kernel<<<grid, 256, 0, stream>>>(A.n, mu_max, A.row_ptr, A.col_idx, A.val, A.diag,
                                                   d_row_sum, d_strong, d_cnt, d_deg, d_entries,
                                                   d_rec, d_setup_flags);
        SETUP_TRY(cudaPeekAtLastError());
        const size_t want = static_cast<size_t>(std::max(n_entries, 1));
        if (h_setup_entries_cap < want) {
            pinned_buffers.give(h_setup_entries);
            pinned_buffers.trim();
            h_setup_entries_cap = 0;
            const size_t room = std::min<size_t>(want + want / 8, static_cast<size_t>(A.nnz));
            SETUP_TRY(pinned_buffers.take(&h_setup_entries, std::max(want, room)));
            h_setup_entries_cap = std::max(want, room);
        }
        SETUP_TRY(cudaMemcpyAsync(h_setup_rec, d_rec, n * sizeof(PairRec), cudaMemcpyDeviceToHost,
                                  stream));
        SETUP_TRY(cudaMemcpyAsync(h_setup_entries, d_entries,
                                  static_cast<size_t>(n_entries) * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
        SETUP_TRY(cudaMemcpyAsync(h_setup_flags, d_setup_flags, SETUP_FLAGS * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
        SETUP_TRY(cudaStreamSynchronize(stream));
        SETUP_TRY(cudaGetLastError());
        if (h_setup_flags[SETUP_BAD_VALUE] || h_setup_flags[SETUP_TOO_WIDE]) return false;
        m_matrix = !h_setup_flags[SETUP_NOT_M];
        std::vector<double> mu_w;
        if (h_setup_flags[SETUP_SCAN_ROWS]) {
            ++setup_scan_passes;
            double* d_mu_w = nullptr;
            mu_w.resize(2 * want);
            SETUP_TRY(scratch.take(&d_mu_w, mu_w.size()));
            pair_scan_values_kernel<<<grid, 256, 0, stream>>>(A.n, A.row_ptr, A.col_idx, A.val,
                                                              A.diag, d_row_sum, d_strong, d_cnt,
                                                              d_mu_w);
            SETUP_TRY(cudaPeekAtLastError());
            SETUP_TRY(cudaMemcpyAsync(mu_w.data(), d_mu_w, mu_w.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream));
            SETUP_TRY(cudaStreamSynchronize(stream));
            SETUP_TRY(cudaGetLastError());
        }
        clock.mark(RebuildTimes::LISTS);
        n_agg = pair_rows_from_lists(A.n, h_setup_rec, h_setup_entries, mu_w.data(), setup_nodes,
                                     h_agg);
        clock.mark(RebuildTimes::PAIRWISE);
        return true;
    }

    // Members of every aggregate, ascending, and the room the product kernels need for long rows.
    bool device_members(const SetupMatrix& A, const int32_t* d_agg, int32_t n_c, int32_t* d_agg_ptr,
                        int32_t** d_members, bool keep, int32_t& n_members, int32_t* d_room_ptr,
                        Scratch& scratch) {
        const size_t nc = static_cast<size_t>(n_c);
        SETUP_TRY(zero(d_room_ptr, nc + 1));
        count_members_kernel<<<blocks(A.n), 256, 0, stream>>>(A.n, d_agg, d_room_ptr);
        SETUP_TRY(cudaPeekAtLastError());
        if (!launch_scan(n_c, d_room_ptr, d_agg_ptr)) return false;
        int32_t* const out[] = {&n_members};
        if (!read_counts({d_agg_ptr + nc}, out)) return false;
        const size_t nm = static_cast<size_t>(n_members);
        SETUP_TRY(keep ? take_level(d_members, nm) : scratch.take(d_members, nm));
        SETUP_TRY(zero(d_room_ptr, nc + 1));
        place_members_kernel<<<blocks(A.n), 256, 0, stream>>>(A.n, d_agg, d_agg_ptr, d_room_ptr,
                                                              *d_members);
        SETUP_TRY(cudaPeekAtLastError());
        sort_members_kernel<<<blocks(n_c), 256, 0, stream>>>(n_c, d_agg_ptr, A.row_ptr, *d_members,
                                                             d_room_ptr, d_setup_flags);
        SETUP_TRY(cudaPeekAtLastError());
        return launch_scan(n_c, d_room_ptr, d_room_ptr);
    }

    // The matrix between the two pairings of a level, in `scratch`.
    bool device_half_product(const SetupMatrix& A, const int32_t* d_agg, int32_t n_c,
                             SetupMatrix& out, Scratch& scratch) {
        const size_t nc = static_cast<size_t>(n_c);
        int32_t *d_row_ptr = nullptr, *d_col = nullptr;
        double *d_val = nullptr, *d_diag = nullptr;
        SETUP_TRY(scratch.take(&d_row_ptr, nc + 1));
        Scratch local(*this);
        int32_t *d_agg_ptr = nullptr, *d_members = nullptr, *d_room_ptr = nullptr;
        uint64_t* d_room = nullptr;
        SETUP_TRY(local.take(&d_agg_ptr, nc + 1));
        SETUP_TRY(local.take(&d_room_ptr, nc + 1));
        int32_t n_members = 0, n_room = 0, too_wide = 0;
        if (!device_members(A, d_agg, n_c, d_agg_ptr, &d_members, false, n_members, d_room_ptr, local))
            return false;
        int32_t* const room_out[] = {&n_room, &too_wide};
        if (!read_counts({d_room_ptr + nc, d_setup_flags + SETUP_TOO_WIDE}, room_out) || too_wide)
            return false;
        SETUP_TRY(local.take(&d_room, static_cast<size_t>(n_room)));
        const int grid = blocks(n_c);
        SETUP_TRY(zero(d_row_ptr + nc, 1));
        const ProductIn in{d_agg_ptr, d_members, A.row_ptr, A.col_idx, d_agg};
        half_count_kernel<<<grid, 256, 0, stream>>>(n_c, in, A.val, d_room_ptr, d_room, d_row_ptr);
        SETUP_TRY(cudaPeekAtLastError());
        if (!launch_scan(n_c, d_row_ptr, d_row_ptr)) return false;
        int32_t nnz = 0;
        int32_t* const nnz_out[] = {&nnz};
        if (!read_counts({d_row_ptr + nc}, nnz_out)) return false;
        SETUP_TRY(scratch.take(&d_col, static_cast<size_t>(nnz)));
        SETUP_TRY(scratch.take(&d_val, static_cast<size_t>(nnz)));
        SETUP_TRY(scratch.take(&d_diag, nc));
        half_values_kernel<<<grid, 256, 0, stream>>>(n_c, in, A.val, d_room_ptr, d_room, d_row_ptr,
                                                     d_col, d_val, d_diag);
        SETUP_TRY(cudaPeekAtLastError());
        out = SetupMatrix{n_c, nnz, d_row_ptr, d_col, d_val, d_diag};
        return true;
    }

    // The next level and the aggregate lists of `fine`, in buffers of the hierarchy.
    bool device_coarse_level(const SetupMatrix& A, int32_t n_c, DevLevel& fine, DevLevel& coarse,
                             HostLevel& fine_sizes, HostLevel& coarse_sizes) {
        const size_t nc = static_cast<size_t>(n_c);
        Scratch local(*this);
        int32_t *d_room_ptr = nullptr, *d_src_begin = nullptr, *d_row_ptr = nullptr;
        uint64_t* d_room = nullptr;
        SETUP_TRY(take_level(&fine.d_agg_ptr, nc + 1));
        SETUP_TRY(local.take(&d_room_ptr, nc + 1));
        if (!device_members(A, fine.d_agg, n_c, fine.d_agg_ptr, &fine.d_agg_members, true,
                            fine_sizes.n_members, d_room_ptr, local))
            return false;
        int32_t n_room = 0, too_wide = 0;
        int32_t* const room_out[] = {&n_room, &too_wide};
        if (!read_counts({d_room_ptr + nc, d_setup_flags + SETUP_TOO_WIDE}, room_out) || too_wide)
            return false;
        SETUP_TRY(local.take(&d_room, static_cast<size_t>(n_room)));
        SETUP_TRY(take_level(&d_row_ptr, nc + 1));
        coarse.d_row_ptr = d_row_ptr;
        SETUP_TRY(local.take(&d_src_begin, nc + 1));
        SETUP_TRY(zero(d_row_ptr + nc, 1));
        SETUP_TRY(zero(d_src_begin + nc, 1));
        const int grid = blocks(n_c);
        const ProductIn in{fine.d_agg_ptr, fine.d_agg_members, A.row_ptr, A.col_idx, fine.d_agg};
        map_count_kernel<<<grid, 256, 0, stream>>>(n_c, in, d_room_ptr, d_room, d_row_ptr,
                                                   d_src_begin);
        SETUP_TRY(cudaPeekAtLastError());
        if (!launch_scan(n_c, d_row_ptr, d_row_ptr) || !launch_scan(n_c, d_src_begin, d_src_begin))
            return false;
        int32_t nnz = 0, n_src = 0;
        int32_t* const out[] = {&nnz, &n_src};
        if (!read_counts({d_row_ptr + nc, d_src_begin + nc}, out)) return false;

        int32_t *d_col = nullptr, *d_diag_pos = nullptr;
        SETUP_TRY(take_level(&d_col, static_cast<size_t>(nnz)));
        coarse.d_col_idx = d_col;
        SETUP_TRY(take_level(&d_diag_pos, nc));
        coarse.d_diag_pos = d_diag_pos;
        SETUP_TRY(take_level(&coarse.d_src_ptr, static_cast<size_t>(nnz) + 1));
        SETUP_TRY(take_level(&coarse.d_src_idx, static_cast<size_t>(n_src)));
        SETUP_TRY(take_level(&coarse.d_val, static_cast<size_t>(nnz)));
        SETUP_TRY(take_level(&coarse.d_diag, nc));
        SETUP_TRY(take_level(&coarse.d_jac_inv_d, nc));
        SETUP_TRY(take_level(&coarse.d_l1_inv_d, nc));
        coarse.n = n_c;
        coarse.nnz = nnz;
        coarse.src_idx_len = n_src;
        SETUP_TRY(zero(coarse.d_src_ptr, 1));
        map_fill_kernel<<<grid, 256, 0, stream>>>(n_c, in, d_room_ptr, d_room, d_row_ptr,
                                                  d_src_begin, d_col, d_diag_pos, coarse.d_src_ptr,
                                                  coarse.d_src_idx);
        SETUP_TRY(cudaPeekAtLastError());
        // The next pairing checks every diagonal itself; the flag of this kernel is not read.
        refresh_coarse_galerkin_kernel<<<grid, 256, 0, stream>>>(
            n_c, coarse.d_row_ptr, coarse.d_col_idx, coarse.d_src_ptr, coarse.d_src_idx, A.val,
            coarse.d_val, coarse.d_diag, coarse.d_jac_inv_d, coarse.d_l1_inv_d, nullptr,
            &d_setup_flags[SETUP_FLAGS]);
        SETUP_TRY(cudaPeekAtLastError());
        coarse_sizes.A.n = n_c;
        coarse_sizes.A.nnz = nnz;
        coarse_sizes.n_src = n_src;
        fine_sizes.n_coarse = n_c;
        return true;
    }

    // Copies a level to the host.
    bool download_level(const DevLevel& dl, HostCsr& A) {
        A.n = dl.n;
        A.nnz = dl.nnz;
        A.row_ptr.resize(static_cast<size_t>(dl.n) + 1);
        A.col_idx.resize(static_cast<size_t>(dl.nnz));
        A.val.resize(static_cast<size_t>(dl.nnz));
        SETUP_TRY(cudaMemcpyAsync(A.row_ptr.data(), dl.d_row_ptr, A.row_ptr.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
        SETUP_TRY(cudaMemcpyAsync(A.col_idx.data(), dl.d_col_idx, A.col_idx.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
        SETUP_TRY(cudaMemcpyAsync(A.val.data(), dl.d_val, A.val.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream));
        SETUP_TRY(cudaStreamSynchronize(stream));
        SETUP_TRY(cudaGetLastError());
        return true;
    }

    // `build_agmg_hierarchy` on the device, from the upper-triangle values `d_upper_src`.
    bool build_on_device(const double* d_upper_src, std::vector<HostLevel>& host,
                         std::vector<DevLevel>& dev, RebuildClock& clock) {
        const size_t n0 = static_cast<size_t>(host_fine.n);
        const size_t nnz0 = static_cast<size_t>(host_fine.nnz);
        setup_scan_passes = 0;
        dev.reserve(MAX_LEVELS); // references into it stay valid
        host.reserve(MAX_LEVELS);
        dev.emplace_back();
        host.emplace_back();
        SETUP_TRY(pinned(&h_setup_flags, SETUP_FLAGS + 4));
        SETUP_TRY(pinned(&h_setup_rec, n0));
        SETUP_TRY(pinned(&h_setup_agg, 2 * n0));
        SETUP_TRY(take_level(&d_setup_flags, SETUP_FLAGS + 1));
        {
            DevLevel& dl = dev[0];
            dl.n = host_fine.n;
            dl.nnz = host_fine.nnz;
            dl.d_row_ptr = d_fine_row_ptr;
            dl.d_col_idx = d_fine_col_idx;
            dl.d_diag_pos = d_fine_diag_pos;
            host[0].A.n = dl.n;
            host[0].A.nnz = dl.nnz;
            SETUP_TRY(take_level(&dl.d_val, nnz0));
            SETUP_TRY(take_level(&dl.d_diag, n0));
            SETUP_TRY(take_level(&dl.d_jac_inv_d, n0));
            SETUP_TRY(take_level(&dl.d_l1_inv_d, n0));
            refresh_lvl0_from_upper_kernel<<<blocks(dl.n), 256, 0, stream>>>(
                dl.n, dl.d_row_ptr, dl.d_col_idx, d_full_from_upper, d_upper_src, nullptr, dl.d_val,
                dl.d_diag, dl.d_jac_inv_d, dl.d_l1_inv_d, nullptr, nullptr, nullptr, nullptr);
            SETUP_TRY(cudaPeekAtLastError());
        }
        for (int32_t l = 0; l < MAX_LEVELS - 1; ++l) {
            DevLevel& fine = dev[l];
            if (fine.n <= std::max(device_setup_tail, cfg.coarsest_max)) {
                HostCsr A;
                if (!download_level(fine, A)) return false;
                clock.mark(RebuildTimes::LISTS);
                HostTeam team(A.n);
                populate_csr_diags(A, team);
                std::vector<HostLevel> tail =
                    build_agmg_hierarchy(std::move(A), cfg.beta, cfg.mu_max, cfg.coarsest_max,
                                         MAX_LEVELS - l, team, &rebuild_times);
                tail[0].n_src = host[l].n_src;
                host[l] = std::move(tail[0]);
                // On the device already.
                for (auto* v : {&host[l].A.row_ptr, &host[l].A.col_idx, &host[l].A.diag_pos}) v->clear();
                for (size_t t = 1; t < tail.size(); ++t) host.push_back(std::move(tail[t]));
                clock = RebuildClock(&rebuild_times);
                return true;
            }
            const size_t n = static_cast<size_t>(fine.n);
            const SetupMatrix A{fine.n, fine.nnz, fine.d_row_ptr, fine.d_col_idx, fine.d_val,
                                fine.d_diag};
            const int32_t most = static_cast<int32_t>(0.90 * A.n);
            int32_t* const h_agg1 = h_setup_agg;
            int32_t n1 = 0;
            bool m_matrix = false;
            if (!device_pairwise(A, cfg.beta, cfg.mu_max, h_agg1, n1, m_matrix, clock)) return false;
            host[l].A.m_matrix = m_matrix;
            if (n1 <= 0 || n1 >= most) {
                if (!device_pairwise(A, 0.10, 10.0, h_agg1, n1, m_matrix, clock)) return false;
                if (n1 <= 0 || n1 >= most) return true;
            }
            SETUP_TRY(take_level(&fine.d_agg, n));
            SETUP_TRY(cudaMemcpyAsync(fine.d_agg, h_agg1, n * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream));
            int32_t n_coarse = n1;
            if (n1 > cfg.coarsest_max) {
                Scratch scratch(*this);
                SetupMatrix half{};
                if (!device_half_product(A, fine.d_agg, n1, half, scratch)) return false;
                clock.mark(RebuildTimes::GALERKIN);
                int32_t* const h_agg2 = h_setup_agg + n;
                int32_t n2 = 0;
                if (!device_pairwise(half, cfg.beta, cfg.mu_max, h_agg2, n2, m_matrix, clock))
                    return false;
                n2 = keep_isolated_aggregates(h_agg2, n1, n2);
                if (n2 > 0 && n2 < static_cast<int32_t>(0.85 * n1)) {
                    int32_t* d_agg2 = nullptr;
                    SETUP_TRY(scratch.take(&d_agg2, static_cast<size_t>(n1)));
                    SETUP_TRY(cudaMemcpyAsync(d_agg2, h_agg2,
                                              static_cast<size_t>(n1) * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, stream));
                    compose_aggregates_kernel<<<blocks(A.n), 256, 0, stream>>>(A.n, d_agg2,
                                                                               fine.d_agg);
                    SETUP_TRY(cudaPeekAtLastError());
                    n_coarse = n2;
                }
            }
            dev.emplace_back();
            host.emplace_back();
            // Ends with a wait for the queue, so the host buffers are free for the next level.
            if (!device_coarse_level(A, n_coarse, fine, dev[l + 1], host[l], host[l + 1]))
                return false;
            clock.mark(RebuildTimes::GALERKIN);
        }
        // The deepest level allowed: only its smoother form is still open.
        HostCsr A;
        if (!download_level(dev.back(), A)) return false;
        HostTeam team(A.n);
        populate_csr_diags(A, team);
        host.back().A.m_matrix = A.m_matrix;
        return true;
    }

    // Handles on a device that rebuild a large hierarchy from device values: one per storm.
    static std::atomic<int>& storms_on(int device) {
        static std::atomic<int> count[64];
        return count[static_cast<unsigned>(device) % 64];
    }

    // Whether the next rebuild from device values runs on the device.
    bool wants_device_setup() {
        if (jacobi_only) return false;
        if (upper_n < device_setup_min || upper_n >= PAIR_MAX_ROWS || parts) return false;
        if (!counted_storm) {
            counted_storm = true;
            storms_on(cfg.device_id).fetch_add(1);
        }
        if (setup_side != SETUP_AUTO) return setup_side == SETUP_ON_DEVICE;
        return storms_on(cfg.device_id).load() == 1;
    }

    // Rebuilds the hierarchy from the upper-triangle values `d_upper_src` on the device; needs the
    // fine pattern in `host_fine`. `done` stays false when the host has to build instead.
    int32_t rebuild_on_device(const double* d_upper_src, bool& done) {
        done = false;
        const DeviceScope selected_device(cfg.device_id);
        CUDA_TRY(&last_error, selected_device.status());
        if (external_stream) stream = external_stream;
        else if (!stream) CUDA_TRY(&last_error, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        int32_t rc = FU_GPU_AGMG_OK;
        {
            const auto lock = vram_lock();
            rc = upload_fine_pattern(host_fine);
        }
        if (rc != FU_GPU_AGMG_OK) return rc;
        RebuildClock clock(&rebuild_times);
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        clock.mark(RebuildTimes::READBACK);
        recycle();
        clock.mark(RebuildTimes::RELEASE);
        std::vector<HostLevel> host;
        std::vector<DevLevel> dev;
        if (!build_on_device(d_upper_src, host, dev, clock)) {
            // Whatever was built goes back to the pool. A CUDA fault that lasts comes up again on
            // the host path.
            cudaStreamSynchronize(stream);
            cudaGetLastError();
            levels = std::move(dev);
            recycle();
            return FU_GPU_AGMG_OK;
        }
        rc = upload_hierarchy(host, nullptr, d_upper_src, std::move(dev));
        done = rc == FU_GPU_AGMG_OK;
        if (done) ++rebuild_times.on_device;
        return rc;
    }
#undef SETUP_TRY

    // `built` holds the buffers a rebuild on the device has filled already; the rest of each level is
    // allocated and, where `host_levels` has arrays for it, uploaded here.
    int32_t upload_hierarchy(const std::vector<HostLevel>& host_levels, const double* u_val,
                             const double* d_upper_src,
                             std::vector<DevLevel>&& built = {}) {
        RebuildClock clock(&rebuild_times);
        const DeviceScope selected_device(cfg.device_id);
        CUDA_TRY(&last_error, selected_device.status());
        if (stream) CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        recycle();
        // Owned by `levels` from here on, so that a refusal below cannot lose the buffers.
        const bool adopted = !built.empty();
        const int built_levels = adopted ? static_cast<int>(built.size()) - 1 : 0;
        levels = std::move(built);
        clock.mark(RebuildTimes::RELEASE);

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
        if (jacobi_only) { // no coarse factor, whatever the size
            c_mode = 2;
            diag_only = true;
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

        // Concurrent storms check and allocate one at a time; the copies below run unlocked.
        std::unique_lock<std::mutex> vram(fu_agmg_internal::vram_mutex(cfg.device_id),
                                          std::defer_lock);
        if (fu_agmg_internal::shared_buffers()) vram.lock();
        clock.mark(RebuildTimes::LOCK);

        const size_t n0 = static_cast<size_t>(host_levels[0].A.n);
        const size_t nnz0 = static_cast<size_t>(host_levels[0].A.nnz);
        const uint64_t held = buffers.spare_bytes() + (adopted ? buffers.live_bytes() : 0) +
                              (d_full_from_upper ? (2 * n0 + 1 + 2 * nnz0) * sizeof(int32_t) : 0);
        size_t free_vram = 0, total_vram = 0;
        CUDA_TRY(&last_error, cudaMemGetInfo(&free_vram, &total_vram));
        if (req_bytes > free_vram + held) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "insufficient free VRAM: required %.1f MiB > free %.1f MiB",
                          static_cast<double>(req_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(free_vram + held) / (1024.0 * 1024.0));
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
        } else if (!stream) {
            CUDA_TRY(&last_error, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        {
            int32_t rc = upload_fine_pattern(host_levels[0].A);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }

        levels.resize(num_levels);
        for (int l = 0; l < num_levels; ++l) {
            const HostLevel& hl = host_levels[l];
            DevLevel& dl = levels[l];
            dl.n = hl.A.n;
            dl.nnz = hl.A.nnz;
            dl.n_coarse = hl.n_coarse;
            const size_t n = static_cast<size_t>(dl.n);
            const size_t nnz = static_cast<size_t>(dl.nnz);

            if (l == 0) {
                dl.d_row_ptr = d_fine_row_ptr;
                dl.d_col_idx = d_fine_col_idx;
                dl.d_diag_pos = d_fine_diag_pos;
            } else if (!dl.d_row_ptr) {
                dl.src_idx_len = hl.n_src;
                CUDA_TRY(&last_error, buffers.take(&dl.d_row_ptr, n + 1));
                CUDA_TRY(&last_error, buffers.take(&dl.d_col_idx, nnz));
                CUDA_TRY(&last_error, buffers.take(&dl.d_diag_pos, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_src_ptr, nnz + 1));
                CUDA_TRY(&last_error, buffers.take(&dl.d_src_idx, hl.n_src));
            }
            if (!dl.d_val) {
                CUDA_TRY(&last_error, buffers.take(&dl.d_val, nnz));
                CUDA_TRY(&last_error, buffers.take(&dl.d_diag, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_jac_inv_d, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_l1_inv_d, n));
            }
            if (l + 1 < num_levels && !dl.d_agg) {
                CUDA_TRY(&last_error, buffers.take(&dl.d_agg, n));
                CUDA_TRY(&last_error,
                         buffers.take(&dl.d_agg_ptr, static_cast<size_t>(hl.n_coarse) + 1));
                CUDA_TRY(&last_error, buffers.take(&dl.d_agg_members, hl.n_members));
            }

            CUDA_TRY(&last_error, buffers.take(&dl.d_tmp, n)); // also `d_delta_d` of a diagonal refresh
            if (!jacobi_only) { // vectors of the multigrid cycle
                CUDA_TRY(&last_error, buffers.take(&dl.d_x, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_b, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_r, n));
            }
            bool sep_delta = !vram_active ||
                             (uses_w_cycle() &&
                              (w_at_level(l, num_levels) ||
                               (sb_w_mode && l >= fuse_start_level && l < num_levels - 1)));
            if (!sep_delta) {
                // d_delta_d is touched only by the diagonal-refresh kernels on levels
                // without a bounded W-cycle; alias it to d_tmp instead of allocating.
                dl.d_delta_d = dl.d_tmp;
            } else {
                CUDA_TRY(&last_error, buffers.take(&dl.d_delta_d, n));
            }

            if (alloc_k_buffers_for(l)) {
                CUDA_TRY(&last_error, buffers.take(&dl.d_c1, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_v1, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_t, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_c2, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_v2, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_dots1, 2));
                CUDA_TRY(&last_error, buffers.take(&dl.d_dots2, 3));
            }

            if (level_uses_f32(l)) {
                CUDA_TRY(&last_error, buffers.take(&dl.d_x_f32, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_tmp_f32, n));
                CUDA_TRY(&last_error, buffers.take(&dl.d_b_f32, n));
                if (use_v_fp32()) CUDA_TRY(&last_error, buffers.take(&dl.d_r_f32, n));
                if (use_q16()) {
                    dl.q16_is_m_matrix = hl.A.m_matrix;
                    if (dl.q16_is_m_matrix && use_packed_q16) {
                        CUDA_TRY(&last_error, buffers.take(&dl.d_off_packed, nnz > n ? nnz - n : 1));
                    } else {
                        CUDA_TRY(&last_error, buffers.take(&dl.d_val_q16, nnz));
                        if (!dl.q16_is_m_matrix) {
                            CUDA_TRY(&last_error, buffers.take(&dl.d_val_sign, (nnz + 31) / 32));
                        }
                    }
                } else {
                    CUDA_TRY(&last_error, buffers.take(&dl.d_val_norm_f32, nnz));
                }
                if (vram_active) CUDA_TRY(&last_error, buffers.take(&dl.d_tile_active, (n + 31) / 32));
            }
        }

        if (coarsest_mode == 0) {
            const size_t nc = static_cast<size_t>(levels[num_levels - 1].n);
            CUDA_TRY(&last_error, buffers.take(&d_L_row, nc * nc));
            CUDA_TRY(&last_error, buffers.take(&d_L_col, nc * nc));
            CUDA_TRY(&last_error, buffers.take(&d_L_inv_diag, nc));
            CUDA_TRY(&last_error, cudaMemsetAsync(d_L_inv_diag, 0, nc * sizeof(double), stream));
        }

        auto fill_sb_desc = [&](CoarseSubcycleDesc& desc, uint32_t kmask, int wmode,
                                double om_c, const SmootherParams& sp) {
            desc.start_level = fuse_start_level;
            desc.num_levels = num_levels;
            desc.kcycle_mask = kmask;
            desc.w_mode = wmode;
            desc.num_pre = sp.num_pre;
            desc.num_post = sp.num_post;
            desc.omega_c = om_c;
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
                v.delta_d = dl.d_delta_d;
                v.c1 = dl.d_c1; v.v1 = dl.d_v1; v.t = dl.d_t; v.c2 = dl.d_c2; v.v2 = dl.d_v2;
            }
        };
        const SmootherParams v_sp = use_jac1_smoother ? make_jac1(jac1_omega) : make_cheb2();
        fill_sb_desc(v_sb_desc, 0u, 0, v_omega_c, v_sp);
        fill_sb_desc(w_sb_desc, 0u, sb_w_mode ? 1 : 0, w_omega_c, v_sp);
        fill_sb_desc(k_sb_desc, 0x6u, 0, 1.0, make_cheb4k3());

        CUDA_TRY(&last_error, buffers.take(&d_x, n0));
        CUDA_TRY(&last_error, buffers.take(&d_b, n0));
        CUDA_TRY(&last_error, buffers.take(&d_r, n0));
        CUDA_TRY(&last_error, buffers.take(&d_w, n0));
        if (vram_active) {
            // d_new_diag is used only by the host diagonal-refresh upload, before
            // any preconditioner application writes d_w.
            d_new_diag = d_w;
        } else {
            CUDA_TRY(&last_error, buffers.take(&d_new_diag, n0));
        }
        if (selective || !(vram_active && external_stream)) {
            CUDA_TRY(&last_error, buffers.take(&d_upper_val, static_cast<size_t>(upper_nnz)));
        }
        // [0] = bad coarse diag, [1] = newly wet unaggregated L0 rows, [2] = non-M-matrix Q16 flag,
        // [3] = L0 off-diagonals nonzero now but exactly zero at this build
        CUDA_TRY(&last_error, buffers.take(&d_bad_diag, BAD_DIAG_SLOTS));
        CUDA_TRY(&last_error, buffers.take(&d_built_zero_bits, (nnz0 + 31) / 32));
        off_nnz0 = static_cast<int32_t>(nnz0 - n0); // every row stores its diagonal once
        dt_at_rebuild = dt_current;
        const int hist_pairs = alloc_hist_pairs();
        for (int j = 0; j < hist_pairs; ++j) {
            CUDA_TRY(&last_error, buffers.take(&d_D_hist[j], n0));
            CUDA_TRY(&last_error, buffers.take(&d_Q_hist[j], n0));
        }
        if (deflate_k > 0) {
            for (int j = 0; j < deflate_k; ++j) {
                CUDA_TRY(&last_error, buffers.take(&d_def_U[j], n0));
                CUDA_TRY(&last_error, buffers.take(&d_def_Q[j], n0));
            }
            const size_t gram = static_cast<size_t>(MAX_DEFLATE_K * (MAX_DEFLATE_K + 2));
            CUDA_TRY(&last_error, buffers.take(&d_def_gram, gram));
            CUDA_TRY(&last_error,
                     buffers.take(&d_def_T, static_cast<size_t>(MAX_DEFLATE_K * MAX_DEFLATE_K)));
            CUDA_TRY(&last_error, buffers.take(&d_def_alpha, static_cast<size_t>(MAX_DEFLATE_K)));
            CUDA_TRY(&last_error, pinned(&h_def_pinned, gram));
        }
        if (pod_k > 0) {
            for (int j = 0; j < 4; ++j) {
                CUDA_TRY(&last_error, buffers.take(&d_pod_u[j], n0));
                // Zeroed so unused combine slots contribute exactly 0 * 0, never
                // 0 * uninitialized memory.
                CUDA_TRY(&last_error,
                         cudaMemsetAsync(d_pod_u[j], 0, n0 * sizeof(double), stream));
            }
        }
        CUDA_TRY(&last_error, buffers.take(&d_wq, 1));
        CUDA_TRY(&last_error, buffers.take(&d_dots, 2));
        CUDA_TRY(&last_error, buffers.take(&d_rr, 1));
        CUDA_TRY(&last_error, buffers.take(&d_gamma_hist, static_cast<size_t>(hist_pairs)));
        CUDA_TRY(&last_error, buffers.take(&d_rz_pair, 2));
        CUDA_TRY(&last_error, buffers.take(&d_ortho_num, static_cast<size_t>(MAX_ORTHO_PACK)));
        CUDA_TRY(&last_error, buffers.take(&d_scalars_hist, 24));
        const int partial_slots = std::max(3, hist_pairs + deflate_k);
        CUDA_TRY(&last_error, buffers.take(&d_partials,
                                           static_cast<size_t>(partial_slots) * ((n0 + 255) / 256)));
        // Spares no level of this hierarchy could use. Lent ones may fit the next local solve.
        if (!holds_parts) buffers.trim();
        if (vram.owns_lock()) vram.unlock();

        // 4 legacy scalar slots + the 24-double batched-check history readback.
        CUDA_TRY(&last_error, pinned(&h_scalars_pinned, 28));
        if (!(vram_active && external_stream)) {
            // An embedded handle only ever runs the device paths, which touch none
            // of these host staging buffers.
            CUDA_TRY(&last_error, pinned(&h_diag_pinned, n0));
            CUDA_TRY(&last_error, pinned(&h_io_pinned, n0));
            CUDA_TRY(&last_error, pinned(&h_upper_pinned, static_cast<size_t>(upper_nnz)));
        }
        CUDA_TRY(&last_error, pinned(&h_bad_diag_pinned, BAD_DIAG_SLOTS));
        if (!ev_start) CUDA_TRY(&last_error, cudaEventCreate(&ev_start));
        if (!ev_stop) CUDA_TRY(&last_error, cudaEventCreate(&ev_stop));

        // Patterns go up on this handle's own stream: a copy on the default stream would wait for
        // the queued work of every other storm.
        auto put = [&](const int32_t* d_dst, const std::vector<int32_t>& src) {
            return src.empty() ? cudaSuccess
                               : cudaMemcpyAsync(const_cast<int32_t*>(d_dst), src.data(),
                                                 src.size() * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream);
        };
        for (int l = 0; l < num_levels; ++l) {
            const HostLevel& hl = host_levels[l];
            const DevLevel& dl = levels[l];
            if (l > 0) {
                CUDA_TRY(&last_error, put(dl.d_row_ptr, hl.A.row_ptr));
                CUDA_TRY(&last_error, put(dl.d_col_idx, hl.A.col_idx));
                CUDA_TRY(&last_error, put(dl.d_diag_pos, hl.A.diag_pos));
                CUDA_TRY(&last_error, put(dl.d_src_ptr, hl.coarse_src_ptr));
                CUDA_TRY(&last_error, put(dl.d_src_idx, hl.coarse_src_idx));
            }
            if (l + 1 < num_levels) {
                CUDA_TRY(&last_error, put(dl.d_agg, hl.agg));
                CUDA_TRY(&last_error, put(dl.d_agg_ptr, hl.agg_ptr));
                CUDA_TRY(&last_error, put(dl.d_agg_members, hl.agg_members));
            }
        }
        if (!d_upper_src) {
            if (!d_upper_val) {
                set_error(&last_error, "an embedded handle needs device matrix values");
                return FU_GPU_AGMG_ERR_INVALID_ARG;
            }
            std::memcpy(h_upper_pinned, u_val, static_cast<size_t>(upper_nnz) * sizeof(double));
            CUDA_TRY(&last_error, cudaMemcpyAsync(d_upper_val, h_upper_pinned,
                                                  static_cast<size_t>(upper_nnz) * sizeof(double),
                                                  cudaMemcpyHostToDevice, stream));
            d_upper_src = d_upper_val;
        }
        clock.mark(RebuildTimes::UPLOAD);

        // The device computes every level's values with the kernels of the Galerkin refresh, which
        // add the same numbers in the same order as `build_galerkin_boolean`.
        CUDA_TRY(&last_error,
                 cudaMemsetAsync(d_bad_diag, 0, BAD_DIAG_SLOTS * sizeof(int32_t), stream));
        GPU_RETURN_IF_ERROR(launch_level_values(d_upper_src, false, built_levels));
        {
            const int words = static_cast<int>((nnz0 + 31) / 32);
            mark_zero_entries_kernel<<<(words + 255) / 256, 256, 0, stream>>>(
                words, static_cast<int>(nnz0), levels[0].d_val, d_built_zero_bits);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        GPU_RETURN_IF_ERROR(factor_coarsest());
        CUDA_TRY(&last_error, cudaGetLastError());
        CUDA_TRY(&last_error, cudaMemcpyAsync(&h_bad_diag_pinned[1], &d_bad_diag[1], sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        outside_at_build = count_outside_from_build ? h_bad_diag_pinned[1] : 0;
        clock.mark(RebuildTimes::FINISH);
        if (cfg.use_cuda_graph && !use_diag_precond_only) {
            if (cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1 || use_relaxed_w()) {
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

    // Pass-1 destination and pass-2 launch of a deterministic reduction over
    // `grd` blocks. Every level has at most as many blocks as level 0, and each
    // pass-2 launch directly follows its pass 1 on the same stream, so one
    // shared `d_partials` buffer is enough.
    double* partial_dest(int grd, double* out) const {
        return (grd > 1) ? d_partials : out;
    }

    int32_t sum_partials(int grd, int num_values, double* out) {
        if (grd > 1) {
            sum_block_partials_kernel<<<1, 256, 0, stream>>>(grd, num_values, d_partials, out);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t sum_partials_mirror(int grd, int num_values, double* out, double* mirror0_a,
                             double* mirror0_b = nullptr) {
        sum_block_partials_mirror_kernel<<<1, 256, 0, stream>>>(
            grd, num_values, d_partials, out, mirror0_a, mirror0_b);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        return FU_GPU_AGMG_OK;
    }

    int32_t launch_dot(int n, const double* a, const double* b, double* out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        dot_kernel<<<grd, blk, 0, stream>>>(n, a, b, partial_dest(grd, out));
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        GPU_RETURN_IF_ERROR(sum_partials(grd, 1, out));
        return FU_GPU_AGMG_OK;
    }

    int32_t launch_dot_mirror(int n, const double* a, const double* b, double* out,
                           double* mirror0_a, double* mirror0_b = nullptr) {
        int blk = 256, grd = (n + blk - 1) / blk;
        dot_kernel<<<grd, blk, 0, stream>>>(n, a, b, d_partials);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        GPU_RETURN_IF_ERROR(sum_partials_mirror(grd, 1, out, mirror0_a, mirror0_b));
        return FU_GPU_AGMG_OK;
    }

    // Rebuild the RTZ Q0.16 smoother values and the 32-row active-tile masks from
    // the current FP64 level values. Every value-changing path (upload, diagonal
    // refresh, Galerkin refresh) funnels through `factor_coarsest`, which calls
    // this first.
    int32_t refresh_q16_and_tiles(int32_t* d_non_m_flag = nullptr, bool fine_only = false) {
        if (!use_q16() && !vram_active) return FU_GPU_AGMG_OK;
        int blk = 256;
        for (int l = 0; l < (fine_only ? 1 : num_levels); ++l) {
            if (!level_uses_f32(l)) continue;
            DevLevel& dl = levels[l];
            int grd = (dl.n + blk - 1) / blk;
            if (use_q16() && (dl.d_off_packed || dl.d_val_q16)) {
                if (dl.d_off_packed) {
                    build_packed_q16_m_kernel<<<grd, blk, 0, stream>>>(
                        dl.n, dl.d_row_ptr, dl.d_col_idx, dl.d_val, dl.d_diag, dl.d_jac_inv_d,
                        rtz_exact, dl.d_off_packed, d_non_m_flag);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else if (dl.q16_is_m_matrix) {
                    build_q16_m_kernel<<<grd, blk, 0, stream>>>(
                        dl.n, dl.d_row_ptr, dl.d_col_idx, dl.d_val, dl.d_diag, dl.d_jac_inv_d,
                        rtz_exact, dl.d_val_q16, d_non_m_flag);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else {
                    cudaMemsetAsync(dl.d_val_sign, 0,
                                    static_cast<size_t>((dl.nnz + 31) / 32) * sizeof(uint32_t),
                                    stream);
                    build_q16_kernel<<<grd, blk, 0, stream>>>(
                        dl.n, dl.d_row_ptr, dl.d_val, dl.d_diag, dl.d_jac_inv_d, rtz_exact,
                        dl.d_val_q16, dl.d_val_sign);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
            }
            if (vram_active && dl.d_tile_active) {
                cudaMemsetAsync(dl.d_tile_active, 0,
                                static_cast<size_t>((dl.n + 31) / 32) * sizeof(uint32_t),
                                stream);
                tile_mask_kernel<<<grd, blk, 0, stream>>>(
                    dl.n, dl.d_row_ptr, dl.d_col_idx, dl.d_val, dl.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t factor_coarsest(int32_t* d_non_m_flag = nullptr) {
        GPU_RETURN_IF_ERROR(refresh_q16_and_tiles(d_non_m_flag));
        if (coarsest_mode != 0) return FU_GPU_AGMG_OK;
        const DevLevel& L = levels[num_levels - 1];
        coarsest_cholesky_factor_kernel<<<1, 256, 0, stream>>>(
            L.n, L.d_row_ptr, L.d_col_idx, L.d_val, L.d_diag, d_L_row, d_L_col, d_L_inv_diag);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        return FU_GPU_AGMG_OK;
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
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        for (int l = 0; l + 1 < num_levels; ++l) {
            int nc = levels[l + 1].n;
            refresh_diag_coarse_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, levels[l].d_agg_ptr, levels[l].d_agg_members, levels[l].d_delta_d,
                levels[l + 1].d_diag_pos, levels[l + 1].d_row_ptr,
                levels[l + 1].d_val, levels[l + 1].d_diag,
                levels[l + 1].d_jac_inv_d, levels[l + 1].d_l1_inv_d, levels[l + 1].d_delta_d,
                levels[l + 1].d_val_norm_f32);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        GPU_RETURN_IF_ERROR(factor_coarsest());
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        return FU_GPU_AGMG_OK;
    }

    // Values and inverse diagonals of every level, from the upper-triangle values `d_upper_src`.
    // `count_new` adds up in `d_bad_diag[3]` the level-0 off-diagonals that are nonzero now and
    // were exactly zero at the last build.
    // Levels 1 to `built` hold their FP64 values already and keep them.
    int32_t launch_level_values(const double* d_upper_src, bool count_new, int built = 0, bool fine_only = false) {
        int n0 = levels[0].n;
        int blk = 256;
        refresh_lvl0_from_upper_kernel<<<(n0 + blk - 1) / blk, blk, 0, stream>>>(
            n0, levels[0].d_row_ptr, levels[0].d_col_idx, d_full_from_upper, d_upper_src,
            levels[0].d_agg, levels[0].d_val, levels[0].d_diag, levels[0].d_jac_inv_d,
            levels[0].d_l1_inv_d, levels[0].d_val_norm_f32, &d_bad_diag[1],
            count_new ? d_built_zero_bits : nullptr, count_new ? &d_bad_diag[3] : nullptr);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        if (fine_only) return refresh_q16_and_tiles(&d_bad_diag[2], true);
        for (int l = 0; l + 1 < num_levels; ++l) {
            const DevLevel& fine = levels[l];
            DevLevel& coarse = levels[l + 1];
            if (l + 1 <= built && !coarse.d_val_norm_f32) continue;
            int nc = coarse.n;
            refresh_coarse_galerkin_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, coarse.d_row_ptr, coarse.d_col_idx, coarse.d_src_ptr, coarse.d_src_idx,
                fine.d_val, coarse.d_val, coarse.d_diag, coarse.d_jac_inv_d, coarse.d_l1_inv_d,
                coarse.d_val_norm_f32, &d_bad_diag[0]);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        return FU_GPU_AGMG_OK;
    }

    // Jacobi only: the new matrix values and their inverse diagonal.
    int32_t refresh_jacobi_values(const double* d_upper_src, double& gpu_refresh_ms) {
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        GPU_RETURN_IF_ERROR(launch_level_values(d_upper_src, false));
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        return FU_GPU_AGMG_OK;
    }

    int32_t remember_coarse(const double* upper) {
        reused_coarse = false;
        ++refresh_counts.full;
        if (selective) {
            coarse_iters = 0;
            CUDA_TRY(&last_error, cudaMemcpyAsync(d_upper_val, upper, size_t(upper_nnz) * sizeof(double),
                                                  cudaMemcpyDeviceToDevice, stream));
        }
        return FU_GPU_AGMG_OK;
    }

    // `newly_nonzero_out`: level-0 off-diagonals nonzero now that were exactly zero at the
    // last build (the refresh is complete either way; the caller decides whether to rebuild).
    int32_t refresh_galerkin_device_only(const double* d_upper_src,
                                         double& gpu_refresh_ms,
                                         bool& bad_diag_out,
                                         int32_t& newly_nonzero_out, bool allow_skip = true) {
        int n0 = levels[0].n;
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        CUDA_TRY(&last_error,
                 cudaMemsetAsync(d_bad_diag, 0, BAD_DIAG_SLOTS * sizeof(int32_t), stream));
        reused_coarse = false;
        if (allow_skip && selective && num_levels > 1 && coarse_iters > 0 && cert_enabled()) {
            // d_rr is idle between solves. The comparison includes every diagonal
            // and off-diagonal, including a dry zero becoming a live coupling.
            CUDA_TRY(&last_error, fu_agmg_internal::upper_drift(upper_nnz, d_upper_val, d_upper_src, d_rr, stream));
            CUDA_TRY(&last_error, cudaMemcpyAsync(h_scalars_pinned, d_rr, sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            reused_coarse = fu_selective::reuse(h_scalars_pinned[0]);
        }
        GPU_RETURN_IF_ERROR(launch_level_values(d_upper_src, true, 0, reused_coarse));
        if (reused_coarse) ++refresh_counts.skipped;
        else {
            GPU_RETURN_IF_ERROR(factor_coarsest(&d_bad_diag[2]));
            GPU_RETURN_IF_ERROR(remember_coarse(d_upper_src));
        }
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_bad_diag_pinned, d_bad_diag,
                                              BAD_DIAG_SLOTS * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        bad_diag_out = (h_bad_diag_pinned[0] != 0) || coupled_rows_drifted(n0) ||
                       (h_bad_diag_pinned[2] != 0);
        newly_nonzero_out = h_bad_diag_pinned[3];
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
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        for (int l = 0; l + 1 < num_levels; ++l) {
            int nc = levels[l + 1].n;
            refresh_diag_coarse_kernel<<<(nc + blk - 1) / blk, blk, 0, stream>>>(
                nc, levels[l].d_agg_ptr, levels[l].d_agg_members, levels[l].d_delta_d,
                levels[l + 1].d_diag_pos, levels[l + 1].d_row_ptr,
                levels[l + 1].d_val, levels[l + 1].d_diag,
                levels[l + 1].d_jac_inv_d, levels[l + 1].d_l1_inv_d, levels[l + 1].d_delta_d,
                levels[l + 1].d_val_norm_f32);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        GPU_RETURN_IF_ERROR(factor_coarsest());
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        return FU_GPU_AGMG_OK;
    }

    // Whether more than 2 % of the rows (at least 512) gained couplings outside the aggregates
    // since the last build. Reads the counters of the refresh that just ended.
    bool coupled_rows_drifted(int32_t n0) {
        const int32_t wet_thresh = std::max<int32_t>(512, n0 / 50);
        const bool drifted = h_bad_diag_pinned[1] - outside_at_build > wet_thresh;
        if (drifted) ++rebuilds_joined;
        return drifted;
    }

    int32_t refresh_galerkin(const double* upper_values_host,
                             double& gpu_refresh_ms,
                             bool& bad_diag_out) {
        int n0 = levels[0].n;
        std::memcpy(h_upper_pinned, upper_values_host, static_cast<size_t>(upper_nnz) * sizeof(double));
        CUDA_TRY(&last_error, cudaEventRecord(ev_start, stream));
        CUDA_TRY(&last_error, cudaMemcpyAsync(d_upper_val, h_upper_pinned,
                                              static_cast<size_t>(upper_nnz) * sizeof(double),
                                              cudaMemcpyHostToDevice, stream));
        CUDA_TRY(&last_error,
                 cudaMemsetAsync(d_bad_diag, 0, BAD_DIAG_SLOTS * sizeof(int32_t), stream));
        GPU_RETURN_IF_ERROR(launch_level_values(d_upper_val, false));
        GPU_RETURN_IF_ERROR(factor_coarsest(&d_bad_diag[2]));
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_bad_diag_pinned, d_bad_diag,
                                              BAD_DIAG_SLOTS * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaEventRecord(ev_stop, stream));
        CUDA_TRY(&last_error, cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_TRY(&last_error, cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_refresh_ms = static_cast<double>(ms);
        bad_diag_out = (h_bad_diag_pinned[0] != 0) || coupled_rows_drifted(n0) ||
                       (h_bad_diag_pinned[2] != 0);
        return FU_GPU_AGMG_OK;
    }

    int32_t launch_smooth_pre(int l, const SmootherParams& sp, const double* b_in, double* x_out) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        if (level_uses_q16(l)) {
            if (sp.num_pre == 2) {
                scale_b_only_f32_kernel<<<grd, blk, 0, stream>>>(L.n, L.d_jac_inv_d, b_in, L.d_b_f32);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                float w_sum = static_cast<float>(sp.pre_omegas[0] + sp.pre_omegas[1]);
                float w_prod = static_cast<float>(sp.pre_omegas[0] * sp.pre_omegas[1]);
                if (L.d_off_packed) {
                    smooth_pre_cheb2_q16_packed_kernel<<<grd, blk, 0, stream>>>(
                        L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_diag_pos, L.d_off_packed,
                        L.d_b_f32, L.d_x_f32, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else if (L.q16_is_m_matrix) {
                    smooth_pre_cheb2_q16_m_kernel<<<grd, blk, 0, stream>>>(
                        L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_val_q16,
                        L.d_b_f32, L.d_x_f32, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else {
                    smooth_pre_cheb2_q16_kernel<<<grd, blk, 0, stream>>>(
                        L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_val_q16, L.d_val_sign,
                        L.d_b_f32, L.d_x_f32, L.d_diag_pos, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                return FU_GPU_AGMG_OK;
            }
            float* dst = (sp.num_pre % 2 == 1) ? L.d_x_f32 : L.d_tmp_f32;
            scale_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_jac_inv_d, b_in, L.d_b_f32, dst, static_cast<float>(sp.pre_omegas[0]));
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            float* cur = dst;
            float* nxt = (cur == L.d_x_f32) ? L.d_tmp_f32 : L.d_x_f32;
            for (int s = 1; s < sp.num_pre; ++s) {
                if (L.d_off_packed) {
                    smooth_step_q16_packed_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_diag_pos, L.d_off_packed, L.d_b_f32, cur, nxt, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else if (L.q16_is_m_matrix) {
                    smooth_step_q16_m_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_q16, L.d_b_f32, cur, nxt, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else {
                    smooth_step_q16_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_q16, L.d_val_sign, L.d_b_f32, cur, nxt, L.d_diag_pos,
                        L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                std::swap(cur, nxt);
            }
            return FU_GPU_AGMG_OK;
        }
        if (level_uses_f32(l)) {
            if (sp.num_pre == 2) {
                scale_b_only_f32_kernel<<<grd, blk, 0, stream>>>(L.n, L.d_jac_inv_d, b_in, L.d_b_f32);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                float w_sum = static_cast<float>(sp.pre_omegas[0] + sp.pre_omegas[1]);
                float w_prod = static_cast<float>(sp.pre_omegas[0] * sp.pre_omegas[1]);
                smooth_pre_cheb2_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_sum, w_prod, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, L.d_x_f32,
                    L.d_diag_pos, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                return FU_GPU_AGMG_OK;
            }
            float* dst = (sp.num_pre % 2 == 1) ? L.d_x_f32 : L.d_tmp_f32;
            scale_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_jac_inv_d, b_in, L.d_b_f32, dst, static_cast<float>(sp.pre_omegas[0]));
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            float* cur = dst;
            float* nxt = (cur == L.d_x_f32) ? L.d_tmp_f32 : L.d_x_f32;
            for (int s = 1; s < sp.num_pre; ++s) {
                smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, static_cast<float>(sp.pre_omegas[s]), L.d_row_ptr, L.d_col_idx,
                    L.d_val_norm_f32, L.d_b_f32, cur, nxt, L.d_diag_pos, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                std::swap(cur, nxt);
            }
            return FU_GPU_AGMG_OK;
        }
        double* dst = (sp.num_pre % 2 == 1) ? x_out : L.d_tmp;
        smooth_init_f64_kernel<<<grd, blk, 0, stream>>>(L.n, sp.pre_omegas[0], L.d_jac_inv_d, b_in, dst);
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        double* cur = dst;
        double* nxt = (cur == x_out) ? L.d_tmp : x_out;
        for (int s = 1; s < sp.num_pre; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, sp.pre_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, L.d_jac_inv_d, b_in, cur, nxt);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            std::swap(cur, nxt);
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t launch_smooth_post(int l, const SmootherParams& sp, const double* b_in, double* x_io) {
        const DevLevel& L = levels[l];
        int blk = 256, grd = (L.n + blk - 1) / blk;
        if (level_uses_q16(l)) {
            float* cur = L.d_x_f32;
            float* nxt = L.d_tmp_f32;
            for (int s = 0; s < sp.num_post - 1; ++s) {
                if (L.d_off_packed) {
                    smooth_step_q16_packed_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_diag_pos, L.d_off_packed, L.d_b_f32, cur, nxt, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else if (L.q16_is_m_matrix) {
                    smooth_step_q16_m_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_q16, L.d_b_f32, cur, nxt, L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                } else {
                    smooth_step_q16_kernel<<<grd, blk, 0, stream>>>(
                        L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                        L.d_val_q16, L.d_val_sign, L.d_b_f32, cur, nxt, L.d_diag_pos,
                        L.d_tile_active);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
                std::swap(cur, nxt);
            }
            float w_last = static_cast<float>(sp.post_omegas[sp.num_post - 1]);
            if (L.d_off_packed) {
                smooth_step_q16_packed_to_f64_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_diag_pos, L.d_off_packed,
                    L.d_b_f32, cur, x_io, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            } else if (L.q16_is_m_matrix) {
                smooth_step_q16_m_to_f64_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_q16,
                    L.d_b_f32, cur, x_io, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            } else {
                smooth_step_q16_to_f64_kernel<<<grd, blk, 0, stream>>>(
                    L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_q16, L.d_val_sign,
                    L.d_b_f32, cur, x_io, L.d_diag_pos, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
            return FU_GPU_AGMG_OK;
        }
        if (level_uses_f32(l)) {
            float* cur = L.d_x_f32;
            float* nxt = L.d_tmp_f32;
            for (int s = 0; s < sp.num_post - 1; ++s) {
                smooth_step_mp_safe_f32_kernel<<<grd, blk, 0, stream>>>(
                    L.n, static_cast<float>(sp.post_omegas[s]), L.d_row_ptr, L.d_col_idx,
                    L.d_val_norm_f32, L.d_b_f32, cur, nxt, L.d_diag_pos, L.d_tile_active);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                std::swap(cur, nxt);
            }
            float w_last = static_cast<float>(sp.post_omegas[sp.num_post - 1]);
            smooth_step_mp_safe_f32_to_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, w_last, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, cur, x_io,
                L.d_diag_pos, L.d_tile_active);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            return FU_GPU_AGMG_OK;
        }
        double* cur = x_io;
        double* nxt = L.d_tmp;
        for (int s = 0; s < sp.num_post; ++s) {
            smooth_step_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, sp.post_omegas[s], L.d_row_ptr, L.d_col_idx, L.d_val, L.d_jac_inv_d, b_in, cur, nxt);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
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
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            return FU_GPU_AGMG_OK;
        }
        if (l >= fuse_start_level) {
            // In bounded-W mode, optionally run a zero-launch L2-resident W-cycle
            // inside the single-block coarse tail (`w_sb_desc`).
            const CoarseSubcycleDesc& sb =
                k_mode ? (uses_w_cycle() ? w_sb_desc : k_sb_desc) : v_sb_desc;
            coarse_subcycle_single_block_kernel<<<1, 256, 0, stream>>>(sb, b_in, x_out);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            return FU_GPU_AGMG_OK;
        }

        const bool w_mode = k_mode && uses_w_cycle();
        const SmootherParams v_sp = use_jac1_smoother ? make_jac1(jac1_omega) : make_cheb2();
        const SmootherParams sp = (k_mode && !uses_w_cycle()) ? make_cheb4k3() : v_sp;
        const uint32_t kmask = (k_mode && !uses_w_cycle()) ? 0x6u : 0u;
        const DevLevel& L = levels[l];
        const DevLevel& Lc = levels[l + 1];
        int blk = 256;
        int grd = (L.n + blk - 1) / blk;
        int grd_c = (Lc.n + blk - 1) / blk;

        GPU_RETURN_IF_ERROR(launch_smooth_pre(l, sp, b_in, x_out));
        if (level_uses_f32(l)) {
            if (use_v_fp32()) {
                if (level_uses_q16(l)) {
                    if (L.d_off_packed) {
                        residual_q16_packed_scaled_kernel<<<grd, blk, 0, stream>>>(
                            L.n, L.d_row_ptr, L.d_col_idx, L.d_diag_pos, L.d_off_packed,
                            L.d_b_f32, L.d_x_f32, L.d_diag, L.d_r_f32, L.d_tile_active);
                        CUDA_TRY(&last_error, cudaPeekAtLastError());
                    } else if (L.q16_is_m_matrix) {
                        residual_q16_m_scaled_kernel<<<grd, blk, 0, stream>>>(
                            L.n, L.d_row_ptr, L.d_col_idx, L.d_val_q16, L.d_b_f32, L.d_x_f32,
                            L.d_diag, L.d_r_f32, L.d_tile_active);
                        CUDA_TRY(&last_error, cudaPeekAtLastError());
                    } else {
                        residual_q16_scaled_kernel<<<grd, blk, 0, stream>>>(
                            L.n, L.d_row_ptr, L.d_col_idx, L.d_val_q16, L.d_val_sign, L.d_b_f32,
                            L.d_x_f32, L.d_diag, L.d_r_f32);
                        CUDA_TRY(&last_error, cudaPeekAtLastError());
                    }
                } else {
                    residual_f32_scaled_kernel<<<grd, blk, 0, stream>>>(
                        L.n, L.d_row_ptr, L.d_col_idx, L.d_val_norm_f32, L.d_b_f32, L.d_x_f32,
                        L.d_diag, L.d_r_f32);
                    CUDA_TRY(&last_error, cudaPeekAtLastError());
                }
            } else {
                residual_f64_from_f32x_kernel<<<grd, blk, 0, stream>>>(
                    L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, L.d_x_f32, L.d_r);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
        } else {
            residual_f64_kernel<<<grd, blk, 0, stream>>>(
                L.n, L.d_row_ptr, L.d_col_idx, L.d_val, b_in, x_out, L.d_r);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        if (use_v_fp32() && level_uses_f32(l)) {
            restrict_f32_to_f64_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, L.d_agg_ptr, L.d_agg_members, L.d_r_f32, Lc.d_b);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        } else {
            restrict_f64_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, L.d_agg_ptr, L.d_agg_members, L.d_r, Lc.d_b);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }

        bool w_on_next = w_mode && w_at_level(l + 1, num_levels);
        bool k_on_next = ((kmask & (1u << (l + 1))) != 0u) && (l + 1 < num_levels - 1);
        if (w_on_next) {
            // Bounded top-k dot-product-free W-cycle: two coarse visits ONLY on
            // levels selected by `w_cycle_mask` (default 0x6 = L1 & L2), V-cycle
            // below. Zero inner dot products; 100% captured in one CUDA graph.
            int32_t rc = launch_cycle(l + 1, k_mode, Lc.d_b, Lc.d_x);
            if (rc != FU_GPU_AGMG_OK) return rc;
            residual_f64_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_b, Lc.d_x, Lc.d_delta_d);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            rc = launch_cycle(l + 1, k_mode, Lc.d_delta_d, Lc.d_b);
            if (rc != FU_GPU_AGMG_OK) return rc;
            axpy_f64_kernel<<<grd_c, blk, 0, stream>>>(Lc.n, 1.0, Lc.d_b, Lc.d_x);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        } else if (!k_on_next) {
            int32_t rc = launch_cycle(l + 1, k_mode, Lc.d_b, Lc.d_x);
            if (rc != FU_GPU_AGMG_OK) return rc;
        } else {
            int32_t rc = launch_cycle(l + 1, k_mode, Lc.d_b, Lc.d_c1);
            if (rc != FU_GPU_AGMG_OK) return rc;
            spmv_and_2dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c1, Lc.d_b, Lc.d_v1,
                partial_dest(grd_c, Lc.d_dots1));
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials(grd_c, 2, Lc.d_dots1));
            kcycle_step1_res_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_b, Lc.d_v1, Lc.d_t);
            CUDA_TRY(&last_error, cudaPeekAtLastError());

            rc = launch_cycle(l + 1, k_mode, Lc.d_t, Lc.d_c2);
            if (rc != FU_GPU_AGMG_OK) return rc;
            spmv_and_3dots_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_row_ptr, Lc.d_col_idx, Lc.d_val, Lc.d_c2, Lc.d_v1, Lc.d_t, Lc.d_v2,
                partial_dest(grd_c, Lc.d_dots2));
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials(grd_c, 3, Lc.d_dots2));
            kcycle_combine_kernel<<<grd_c, blk, 0, stream>>>(
                Lc.n, Lc.d_dots1, Lc.d_dots2, Lc.d_c1, Lc.d_c2, Lc.d_x);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }

        const double om_c = w_mode ? w_omega_c : (k_mode ? 1.0 : v_omega_c);
        if (level_uses_f32(l)) {
            prolong_add_f64_to_f32_kernel<<<grd, blk, 0, stream>>>(L.n, om_c, L.d_agg, Lc.d_x, L.d_x_f32);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        } else {
            prolong_add_f64_kernel<<<grd, blk, 0, stream>>>(L.n, om_c, L.d_agg, Lc.d_x, x_out);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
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

    // Batched host convergence check: the Krylov loop enqueues up to
    // `KRYLOV_CHECK_EVERY` iterations (each iteration's [rr, gamma, rz] scalars are
    // copied device-to-device into `d_scalars_hist`) and syncs to the host only once
    // per batch. A batch ends the phase when its last iteration meets target2, or when
    // any iteration broke down (non-finite value or non-positive denominator).
    // Updates after a breakdown are guarded (alpha is 0 when gamma is unusable), and
    // the true-residual verification after the phase is unaffected.
    static constexpr int KRYLOV_CHECK_EVERY = KrylovCheck::EVERY;

    // How the last batch ended its phase, for `note_next_check`: the phase's iterations, and the
    // iteration of the last failed check when only the certificate accepted (else -1).
    int stop_iters = 0;
    int stop_failed_at = -1;

    // Iterations to enqueue before the next host check, given `done` already run in
    // this phase (`krylov_check.h`). A certified solve keeps its aim across a rebuild of the
    // hierarchy: a new one needs no more iterations as a rule, and a miss costs one more sync.
    int krylov_batch_len(int done) const {
        if (!has_base_iters && !cert_armed) return KRYLOV_CHECK_EVERY;
        if (!cert_armed) {
            const int ahead = last_iters - done;
            return ahead <= 0 ? 2 : std::min(ahead, KRYLOV_CHECK_EVERY);
        }
        return next_check.batch(done);
    }

    // Aim the next certified solve, this one having taken `total` iterations in all its phases.
    void note_next_check(int total) {
        if (stop_failed_at >= 0 && stop_iters == total) {
            next_check.stopped(total, stop_failed_at);
        } else {
            next_check.needed(total);
        }
    }

    int32_t read_krylov_batch(int batch_n, double target2, bool need_rz, bool& converged,
                              bool& bad, double& rr_out, int& used, int failed_at) {
        stop_failed_at = -1;
        // The certified test reads the residual of the batch's last iteration in the same sync.
        const bool cert = cert_armed;
        if (cert) {
            int32_t rc = enqueue_cert_max(cert_n);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        CUDA_TRY(&last_error, cudaMemcpyAsync(&h_scalars_pinned[4], d_scalars_hist,
                                              24 * sizeof(double), cudaMemcpyDeviceToHost,
                                              stream));
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
        converged = false;
        bad = false;
        // Iterations of this batch up to and including the one that ended the phase.
        used = batch_n;
        rr_out = h_scalars_pinned[4 + batch_n - 1];
        // `d_x` is the solution after the *last* enqueued iteration, and Krylov residual
        // norms are not monotone: accept the batch only if it ends converged. `used` is
        // then the first iteration from which the batch stayed converged.
        if (std::isfinite(rr_out) && rr_out <= target2) {
            converged = true;
            while (used > 1 && h_scalars_pinned[4 + used - 2] <= target2) --used;
            return FU_GPU_AGMG_OK;
        }
        for (int k = 0; k < batch_n; ++k) {
            double rr_k = h_scalars_pinned[4 + k];
            double gamma_k = h_scalars_pinned[12 + k];
            double rz_k = h_scalars_pinned[20 + k];
            if (!std::isfinite(rr_k) || !std::isfinite(gamma_k) || gamma_k <= 0.0 ||
                (need_rz && !std::isfinite(rz_k))) {
                bad = true;
                rr_out = rr_k;
                used = k + 1;
                return FU_GPU_AGMG_OK;
            }
        }
        if (cert && std::isfinite(rr_out) && *h_cert_pinned <= cert_tol) {
            converged = true;
            stop_failed_at = failed_at;
        }
        return FU_GPU_AGMG_OK;
    }

    // Record the just-accepted solution (a stage delta in the DW Newton loop) in
    // the POD ring. Called after a converged solve leaves the solution in `d_x`.
    void pod_record(int n) {
        if (pod_k <= 0 || !d_pod_u[0]) return;
        cudaMemcpyAsync(d_pod_u[pod_next], d_x, static_cast<size_t>(n) * sizeof(double),
                        cudaMemcpyDeviceToDevice, stream);
        pod_next = (pod_next + 1) % pod_k;
        if (pod_count < pod_k) ++pod_count;
    }

    // Seed a Krylov solve: warm-start from the previous solve's solution kept in
    // `d_x` (scaled by the pending time-step ratio) when that lowers the residual
    // below the zero guess's, else start from zero. Successive systems are
    // corrections that can shrink by orders of magnitude, and starting far above
    // ||b|| lets the recursive residual drift beyond what the true-residual check
    // accepts. No host sync either way.
    int32_t seed_initial_guess(int n, const double* d_rhs_vec, double b_norm2) {
        if (has_prev_x && warm_scale_pending != 1.0) {
            int blk0 = 256, grd0 = (n + blk0 - 1) / blk0;
            scale_vector_f64_kernel<<<grd0, blk0, 0, stream>>>(n, warm_scale_pending, d_x);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
        }
        warm_scale_pending = 1.0;
        if (pod_k > 0 && pod_count > 0 && !use_diag_precond_only && d_pod_u[0]) {
            // POD/Galerkin predictor: the A-energy-optimal point of span(U) for
            // this right-hand side solves (U^T A U) c = U^T b. The tiny system is
            // formed with device dots (reusing the FCG Q window for A*U, which the
            // coming Krylov phase overwrites anyway) and solved on the host; a
            // non-SPD or non-finite Gram matrix falls through to the warm start.
            // The candidate then faces the same keep-only-if-it-lowers-the-residual
            // device guard as the warm guess, so it can never seed worse than zero.
            const int m = pod_count;
            int blk = 256, grd = (n + blk - 1) / blk;
            for (int j = 0; j < m; ++j) {
                spmv_f64_kernel<<<grd, blk, 0, stream>>>(
                    n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                    d_pod_u[j], d_Q_hist[j]);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
            for (int i2 = 0; i2 < m; ++i2) {
                for (int j = 0; j < m; ++j) {
                    GPU_RETURN_IF_ERROR(launch_dot(n, d_pod_u[i2], d_Q_hist[j], &d_scalars_hist[i2 * 4 + j]));
                }
            }
            for (int j = 0; j < m; ++j) {
                GPU_RETURN_IF_ERROR(launch_dot(n, d_pod_u[j], d_rhs_vec, &d_scalars_hist[16 + j]));
            }
            CUDA_TRY(&last_error, cudaMemcpyAsync(h_scalars_pinned, d_scalars_hist,
                                                  20 * sizeof(double),
                                                  cudaMemcpyDeviceToHost, stream));
            CUDA_TRY(&last_error, cudaStreamSynchronize(stream));
            double gram[4][4] = {};
            double rhs_g[4] = {};
            bool finite = true;
            for (int i2 = 0; i2 < m; ++i2) {
                rhs_g[i2] = h_scalars_pinned[16 + i2];
                if (!std::isfinite(rhs_g[i2])) finite = false;
                for (int j = 0; j < m; ++j) {
                    double v = 0.5 * (h_scalars_pinned[i2 * 4 + j] +
                                      h_scalars_pinned[j * 4 + i2]);
                    gram[i2][j] = v;
                    if (!std::isfinite(v)) finite = false;
                }
            }
            double coef[4] = {0.0, 0.0, 0.0, 0.0};
            bool ok = finite;
            if (ok) {
                for (int col = 0; col < m && ok; ++col) {
                    double piv = gram[col][col];
                    for (int s = 0; s < col; ++s) piv -= gram[col][s] * gram[col][s];
                    if (!(piv > 0.0) || !std::isfinite(piv)) { ok = false; break; }
                    gram[col][col] = std::sqrt(piv);
                    for (int row = col + 1; row < m; ++row) {
                        double v = gram[row][col];
                        for (int s = 0; s < col; ++s) v -= gram[row][s] * gram[col][s];
                        gram[row][col] = v / gram[col][col];
                    }
                }
            }
            if (ok) {
                double y[4] = {};
                for (int row = 0; row < m; ++row) {
                    double v = rhs_g[row];
                    for (int s = 0; s < row; ++s) v -= gram[row][s] * y[s];
                    y[row] = v / gram[row][row];
                }
                for (int row = m - 1; row >= 0; --row) {
                    double v = y[row];
                    for (int s = row + 1; s < m; ++s) v -= gram[s][row] * coef[s];
                    coef[row] = v / gram[row][row];
                    if (!std::isfinite(coef[row])) ok = false;
                }
            }
            if (ok) {
                pod_combine_kernel<<<grd, blk, 0, stream>>>(
                    n, coef[0], coef[1], coef[2], coef[3], d_pod_u[0], d_pod_u[1],
                    d_pod_u[2], d_pod_u[3], d_x);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                residual_and_norm2_kernel<<<grd, blk, 0, stream>>>(
                    n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                    d_rhs_vec, d_x, d_r, partial_dest(grd, d_rr));
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                GPU_RETURN_IF_ERROR(sum_partials(grd, 1, d_rr));
                warm_guess_select_kernel<<<grd, blk, 0, stream>>>(n, d_rr, b_norm2,
                                                                  d_rhs_vec, d_x, d_r);
                CUDA_TRY(&last_error, cudaGetLastError());
                return FU_GPU_AGMG_OK;
            }
        }
        if (has_prev_x) {
            int blk = 256, grd = (n + blk - 1) / blk;
            residual_and_norm2_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                d_rhs_vec, d_x, d_r, partial_dest(grd, d_rr));
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials(grd, 1, d_rr));
            warm_guess_select_kernel<<<grd, blk, 0, stream>>>(n, d_rr, b_norm2, d_rhs_vec,
                                                              d_x, d_r);
            CUDA_TRY(&last_error, cudaGetLastError());
            return FU_GPU_AGMG_OK;
        }
        CUDA_TRY(&last_error, cudaMemsetAsync(d_x, 0, n * sizeof(double), stream));
        CUDA_TRY(&last_error, cudaMemcpyAsync(d_r, d_rhs_vec, n * sizeof(double),
                                              cudaMemcpyDeviceToDevice, stream));
        return FU_GPU_AGMG_OK;
    }

    // Prepare A-orthonormal cross-Newton deflation basis (V, W = A V) with V^T A V = I_r
    // from the `def_count` recycled slow directions in `d_def_U`, and apply exact initial
    // A-orthogonal projection `x += V (V^T r)`, `r -= W (V^T r)`.
    int32_t prepare_deflation(int n) {
        def_active = 0;
        if (deflate_k <= 0 || def_count <= 0 || use_diag_precond_only || !d_def_U[0]) {
            return FU_GPU_AGMG_OK;
        }
        const int c = std::min(def_count, deflate_k);
        int blk = 256, grd = (n + blk - 1) / blk;
        VecPtrPack16 U_pack{};
        MutVecPtrPack16 Q_mut{};
        MutVecPtrPack16 U_mut{};
        for (int j = 0; j < c; ++j) {
            U_pack.p[j] = d_def_U[j];
            U_mut.p[j] = d_def_U[j];
            Q_mut.p[j] = d_def_Q[j];
        }
        spmv_multi_f64_kernel<<<grd, blk, 0, stream>>>(
            n, c, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val, U_pack, Q_mut);
        CUDA_TRY(&last_error, cudaPeekAtLastError());

        int offset = 0;
        for (int a = 0; a < c; ++a) {
            VecPtrPack32 Q_sub{};
            int m_row = 0;
            for (int b = a; b < c; ++b) Q_sub.p[m_row++] = d_def_Q[b];
            Q_sub.p[m_row++] = d_r;
            fcg_multi_dots_kernel<<<grd, blk, 0, stream>>>(n, m_row, d_def_U[a], Q_sub, d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            sum_block_partials_parallel_kernel<<<m_row, 256, 0, stream>>>(
                grd, d_partials, &d_def_gram[offset]);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            offset += m_row;
        }
        CUDA_TRY(&last_error, cudaMemcpyAsync(h_def_pinned, d_def_gram,
                                              static_cast<size_t>(offset) * sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
        CUDA_TRY(&last_error, cudaStreamSynchronize(stream));

        double G[MAX_DEFLATE_K][MAX_DEFLATE_K] = {};
        double g[MAX_DEFLATE_K] = {};
        int pos = 0;
        for (int a = 0; a < c; ++a) {
            for (int b = a; b < c; ++b) {
                double v = h_def_pinned[pos++];
                G[a][b] = v;
                G[b][a] = v;
            }
            g[a] = h_def_pinned[pos++];
        }

        double scale[MAX_DEFLATE_K] = {};
        for (int a = 0; a < c; ++a) {
            if (std::isfinite(G[a][a]) && G[a][a] > 1e-300) {
                scale[a] = 1.0 / std::sqrt(G[a][a]);
            }
        }
        double C[MAX_DEFLATE_K][MAX_DEFLATE_K] = {};
        for (int a = 0; a < c; ++a) {
            for (int b = 0; b < c; ++b) {
                double v = scale[a] * scale[b] * G[a][b];
                C[a][b] = std::isfinite(v) ? v : 0.0;
            }
        }

        // Pivoted Cholesky on the scaled correlation matrix C with strict rank cutoff
        // (pivot > 1e-6 => cond(L) <= 1e3, guaranteeing clean A-orthonormality).
        int perm[MAX_DEFLATE_K] = {};
        uint8_t used[MAX_DEFLATE_K] = {};
        double L_work[MAX_DEFLATE_K][MAX_DEFLATE_K] = {};
        double diag_rem[MAX_DEFLATE_K] = {};
        for (int a = 0; a < c; ++a) diag_rem[a] = (scale[a] > 0.0) ? 1.0 : 0.0;
        int r = 0;
        for (int step = 0; step < c; ++step) {
            int best = -1;
            double best_v = 1e-6;
            for (int a = 0; a < c; ++a) {
                if (!used[a] && std::isfinite(diag_rem[a]) && diag_rem[a] > best_v) {
                    best_v = diag_rem[a];
                    best = a;
                }
            }
            if (best < 0) break;
            used[best] = 1;
            perm[r] = best;
            double diag_l = std::sqrt(best_v);
            L_work[best][r] = diag_l;
            for (int a = 0; a < c; ++a) {
                if (used[a] || scale[a] == 0.0) continue;
                double v = C[a][best];
                for (int p = 0; p < r; ++p) v -= L_work[a][p] * L_work[best][p];
                double l_val = v / diag_l;
                L_work[a][r] = l_val;
                diag_rem[a] -= l_val * l_val;
            }
            ++r;
        }
        if (r <= 0) {
            def_count = 0;
            def_next = 0;
            return FU_GPU_AGMG_OK;
        }

        // Invert lower-triangular L_sub[p][q] = L_work[perm[p]][q] -> Y[p][q].
        double Y[MAX_DEFLATE_K][MAX_DEFLATE_K] = {};
        bool ok = true;
        for (int p = 0; p < r && ok; ++p) {
            double lp = L_work[perm[p]][p];
            if (!std::isfinite(lp) || lp <= 1e-12) { ok = false; break; }
            Y[p][p] = 1.0 / lp;
            for (int q = 0; q < p; ++q) {
                double s = 0.0;
                for (int m = q; m < p; ++m) s += L_work[perm[p]][m] * Y[m][q];
                Y[p][q] = -s / lp;
                if (!std::isfinite(Y[p][q])) ok = false;
            }
        }
        if (!ok) {
            def_count = 0;
            def_next = 0;
            return FU_GPU_AGMG_OK;
        }

        // Build row-major T (r x c) and initial projection alpha (r).
        double* h_T = h_def_pinned;
        double* h_alpha = h_def_pinned + r * c;
        std::memset(h_T, 0, static_cast<size_t>(r * c) * sizeof(double));
        for (int p = 0; p < r; ++p) {
            double ap = 0.0;
            for (int q = 0; q <= p; ++q) {
                int col = perm[q];
                double t_pq = Y[p][q] * scale[col];
                h_T[p * c + col] = t_pq;
                ap += t_pq * g[col];
            }
            if (!std::isfinite(ap)) ok = false;
            h_alpha[p] = ap;
        }
        if (!ok) {
            def_count = 0;
            def_next = 0;
            return FU_GPU_AGMG_OK;
        }

        CUDA_TRY(&last_error, cudaMemcpyAsync(d_def_T, h_T,
                                              static_cast<size_t>(r * c) * sizeof(double),
                                              cudaMemcpyHostToDevice, stream));
        CUDA_TRY(&last_error, cudaMemcpyAsync(d_def_alpha, h_alpha,
                                              static_cast<size_t>(r) * sizeof(double),
                                              cudaMemcpyHostToDevice, stream));
        deflate_transform_and_project_kernel<<<grd, blk, 0, stream>>>(
            n, c, r, U_mut, Q_mut, d_def_T, d_def_alpha, d_x, d_r);
        CUDA_TRY(&last_error, cudaGetLastError());
        def_active = r;
        def_count = r;
        def_next = (r < deflate_k) ? r : (def_next % deflate_k);
        return FU_GPU_AGMG_OK;
    }

    // Recycle the slowest Krylov search directions from a converged stiff solve
    // into the cross-Newton deflation pool.
    void deflate_record(int n, int total_iters, bool ran_fcg, int fcg_iters) {
        if (deflate_k <= 0 || !d_def_U[0] || use_diag_precond_only) return;
        if (total_iters < deflate_min_iters) return;
        if (ran_fcg && fcg_iters > 0) {
            const int avail = std::min(fcg_iters, fcg_m);
            const int n_add = (def_count < deflate_k)
                                  ? std::min(avail, deflate_k - def_count)
                                  : std::min(avail, std::max(1, deflate_k / 4));
            for (int s = 0; s < n_add; ++s) {
                int src_slot = (fcg_iters - 1 - s) % fcg_m;
                cudaMemcpyAsync(d_def_U[def_next], d_D_hist[src_slot],
                                static_cast<size_t>(n) * sizeof(double),
                                cudaMemcpyDeviceToDevice, stream);
                def_next = (def_next + 1) % deflate_k;
                if (def_count < deflate_k) ++def_count;
            }
        } else if (d_D_hist[0]) {
            cudaMemcpyAsync(d_def_U[def_next], d_D_hist[0],
                            static_cast<size_t>(n) * sizeof(double),
                            cudaMemcpyDeviceToDevice, stream);
            def_next = (def_next + 1) % deflate_k;
            if (def_count < deflate_k) ++def_count;
        }
    }

    int32_t run_pcg_phase(int n, int max_it, double target2, bool k_mode, int& iters_done,
                          bool& converged, double& rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        converged = false;
        iters_done = 0;
        int batch_start = 1;
        int batch_len = krylov_batch_len(0);
        for (int it = 1; it <= max_it; ++it) {
            int32_t rc = apply_preconditioner(k_mode);
            if (rc != FU_GPU_AGMG_OK) return rc;
            int slot = it - batch_start;
            double* rz_cur = &d_rz_pair[it & 1];
            double* rz_prv = &d_rz_pair[(it - 1) & 1];
            GPU_RETURN_IF_ERROR(launch_dot_mirror(n, d_r, d_w, rz_cur, &d_scalars_hist[16 + slot]));
            if (it == 1) {
                CUDA_TRY(&last_error, cudaMemcpyAsync(d_D_hist[0], d_w, n * sizeof(double),
                                                      cudaMemcpyDeviceToDevice, stream));
            } else {
                pcg_p_update_dev_kernel<<<grd, blk, 0, stream>>>(n, d_w, rz_cur, rz_prv, d_D_hist[0]);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
            spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                d_D_hist[0], d_r, d_Q_hist[0], d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials_mirror(grd, 2, d_dots, &d_scalars_hist[8 + slot]));
            fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(
                n, d_dots, d_D_hist[0], d_Q_hist[0], d_x, d_r, d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials_mirror(grd, 1, d_rr, &d_scalars_hist[slot]));

            if (slot != batch_len - 1 && it != max_it) continue;
            bool bad = false;
            int used = 0;
            rc = read_krylov_batch(slot + 1, target2, true, converged, bad, rr_out, used,
                                   batch_start - 1);
            if (rc != FU_GPU_AGMG_OK) return rc;
            iters_done = stop_iters = it - (slot + 1) + used;
            if (bad || converged) break;
            batch_start = it + 1;
            batch_len = krylov_batch_len(it);
        }
        return FU_GPU_AGMG_OK;
    }

    // Fused FCG(m) + cross-Newton deflated orthogonalization: reads `d_w` ONCE for all
    // `num_prev + def_active` inner products (`fcg_multi_dots_kernel`) and ONCE for all
    // projections (`fcg_multi_ortho_kernel`), writing directly into `d_cur` with zero
    // scalar D2D `cudaMemcpyAsync` launches inside the Krylov loop.
    int32_t run_fcg_phase(int n, int max_it, double target2, bool k_mode, int& iters_done,
                          bool& converged, double& rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        converged = false;
        iters_done = 0;
        int batch_start = 1;
        int batch_len = krylov_batch_len(0);
        for (int it = 1; it <= max_it; ++it) {
            int32_t rc = apply_preconditioner(k_mode);
            if (rc != FU_GPU_AGMG_OK) return rc;
            int k = it - 1;
            int cur = k % fcg_m;
            double* d_cur = d_D_hist[cur];
            double* q_cur = d_Q_hist[cur];
            int num_prev = (k < fcg_m) ? k : fcg_m;
            int m_tot = num_prev + def_active;
            if (m_tot == 0) {
                CUDA_TRY(&last_error, cudaMemcpyAsync(d_cur, d_w, n * sizeof(double),
                                                      cudaMemcpyDeviceToDevice, stream));
            } else {
                VecPtrPack32 Q_pack{};
                VecPtrPack32 D_pack{};
                IntPack32 den_idx{};
                for (int j = 0; j < num_prev; ++j) {
                    int prv = (k - 1 - j) % fcg_m;
                    Q_pack.p[j] = d_Q_hist[prv];
                    D_pack.p[j] = d_D_hist[prv];
                    den_idx.v[j] = prv;
                }
                for (int d = 0; d < def_active; ++d) {
                    Q_pack.p[num_prev + d] = d_def_Q[d];
                    D_pack.p[num_prev + d] = d_def_U[d];
                    den_idx.v[num_prev + d] = -1;
                }
                fcg_multi_dots_kernel<<<grd, blk, 0, stream>>>(n, m_tot, d_w, Q_pack, d_partials);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                sum_block_partials_parallel_kernel<<<m_tot, 256, 0, stream>>>(
                    grd, d_partials, d_ortho_num);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
                fcg_multi_ortho_kernel<<<grd, blk, 0, stream>>>(
                    n, m_tot, d_w, D_pack, d_ortho_num, d_gamma_hist, den_idx, d_cur);
                CUDA_TRY(&last_error, cudaPeekAtLastError());
            }
            int slot = it - batch_start;
            spmv_and_2dots_kernel<<<grd, blk, 0, stream>>>(
                n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val,
                d_cur, d_r, q_cur, d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials_mirror(grd, 2, d_dots, &d_gamma_hist[cur], &d_scalars_hist[8 + slot]));
            fcg_update_xr_norm_kernel<<<grd, blk, 0, stream>>>(
                n, d_dots, d_cur, q_cur, d_x, d_r, d_partials);
            CUDA_TRY(&last_error, cudaPeekAtLastError());
            GPU_RETURN_IF_ERROR(sum_partials_mirror(grd, 1, d_rr, &d_scalars_hist[slot], &d_scalars_hist[16 + slot]));

            if (slot != batch_len - 1 && it != max_it) continue;
            bool bad = false;
            int used = 0;
            rc = read_krylov_batch(slot + 1, target2, false, converged, bad, rr_out, used,
                                   batch_start - 1);
            if (rc != FU_GPU_AGMG_OK) return rc;
            iters_done = stop_iters = it - (slot + 1) + used;
            if (bad || converged) break;
            batch_start = it + 1;
            batch_len = krylov_batch_len(it);
        }
        return FU_GPU_AGMG_OK;
    }

    int32_t compute_true_residual_norm2_with_b(int n, const double* d_b_in, double& true_rr_out) {
        int blk = 256, grd = (n + blk - 1) / blk;
        residual_and_norm2_kernel<<<grd, blk, 0, stream>>>(
            n, levels[0].d_row_ptr, levels[0].d_col_idx, levels[0].d_val, d_b_in, d_x, d_r,
            partial_dest(grd, d_rr));
        CUDA_TRY(&last_error, cudaPeekAtLastError());
        GPU_RETURN_IF_ERROR(sum_partials(grd, 1, d_rr));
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

// Make `dev_id` the current device and check that this file holds code the card can run (machine
// code for its architecture, or PTX the driver can compile). Kernels load lazily, so without this
// check the first launch fails deep inside a solve with a bare CUDA error. A card or driver that
// cannot run the file is "no device" to the engine, which refuses the run and prints the message.
static int32_t device_ready(int dev_id, std::string* slot) {
    const DeviceScope selected_device(dev_id);
    cudaError_t err = selected_device.status();
    if (err == cudaSuccess) {
        cudaFuncAttributes attr{};
        err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(dot_kernel));
    }
    if (err == cudaSuccess) return FU_GPU_AGMG_OK;
    const std::string why = explain_cuda_error(err);
    if (why.empty()) return cuda_fail(slot, err, "cudaFuncGetAttributes", __LINE__);
    set_error(slot, why);
    (void)cudaGetLastError();
    return FU_GPU_AGMG_ERR_NO_DEVICE;
}

// Overrides the defaults of `h` with the environment. False, with the message, when a set variable
// cannot be used.
static bool read_env_settings(FuGpuAgmgHandle* h, std::string& invalid) {
    using fu_env::Low;
    constexpr double ANY = std::numeric_limits<double>::max();
    fu_env::Reader env;
    // Coarsening stops at or below this many rows. The upper bound is the largest
    // coarsest level that is factored densely.
    env.integer("FAST_UNSTEADY_GPU_AMG_COARSEST_MAX", 8, 512, h->cfg.coarsest_max);
    env.integer("FAST_UNSTEADY_GPU_POD_K", 0, 4, h->pod_k);
    env.flag("FAST_UNSTEADY_GPU_VRAM_ACTIVE", h->vram_active);
    env.flag("FAST_UNSTEADY_GPU_PACKED_Q16", h->use_packed_q16);
    env.integer("FAST_UNSTEADY_GPU_AMG_FUSE_THRESHOLD", 64, 8192, h->cfg.fuse_threshold);
    env.integer("FAST_UNSTEADY_GPU_AMG_W_MASK", 0, 0xFFFF, h->w_cycle_mask, 0);
    env.flag("FAST_UNSTEADY_GPU_AMG_ADAPTIVE_W", h->adaptive_use_w);
    int32_t w_regime = 0;
    env.integer("FAST_UNSTEADY_GPU_AMG_W_REGIME", 0, 1000, w_regime);
    if (w_regime > 0 && h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE) {
        h->w_regime_iters = w_regime;
        h->adaptive_use_w = true;
    }
    env.flag("FAST_UNSTEADY_GPU_AMG_W_PCG", h->w_use_pcg);
    env.flag("FAST_UNSTEADY_GPU_AMG_STICKY_PERSIST", h->sticky_k_persist);
    env.flag("FAST_UNSTEADY_GPU_AMG_SB_W", h->sb_w_mode);
    env.real("FAST_UNSTEADY_GPU_AMG_OMEGA_C", Low::Excluded, 0.0, 1.95, h->w_omega_c);
    env.real("FAST_UNSTEADY_GPU_AMG_V_OMEGA_C", Low::Excluded, 0.0, 1.95, h->v_omega_c);
    env.integer("FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS", 4, 1000, h->cfg.adaptive_switch_iters);
    std::string word;
    // Setup is a case-sensitive backend name, matching GpuAmgOptions::resolve.
    if (const char* raw = std::getenv("FAST_UNSTEADY_GPU_AMG_SETUP")) {
        std::string side(raw);
        const auto first = side.find_first_not_of(" \t\r\n\v\f");
        if (first != std::string::npos)
            side = side.substr(first, side.find_last_not_of(" \t\r\n\v\f") - first + 1);
        if (side == "host") h->setup_side = FuGpuAgmgHandle::SETUP_ON_HOST;
        else if (side == "device") h->setup_side = FuGpuAgmgHandle::SETUP_ON_DEVICE;
        else if (side == "auto") h->setup_side = FuGpuAgmgHandle::SETUP_AUTO;
        else env.refuse("FAST_UNSTEADY_GPU_AMG_SETUP", "auto, host or device");
    }
    if (env.text("FAST_UNSTEADY_GPU_AMG_SMOOTHER", word)) {
        const bool jacobi = word == "jac1" || word == "1" || word == "damped-jacobi";
        if (jacobi || word == "cheb2" || word == "chebyshev" || word == "0") {
            h->use_jac1_smoother = jacobi;
        } else {
            env.refuse("FAST_UNSTEADY_GPU_AMG_SMOOTHER", "cheb2 (default) or jac1");
        }
    }
    env.real("FAST_UNSTEADY_GPU_AMG_JAC_OMEGA", Low::Excluded, 0.0, 1.2, h->jac1_omega);
    env.integer("FAST_UNSTEADY_GPU_AMG_V_GRACE", 0, 1000, h->v_grace_iters);
    env.flag("FAST_UNSTEADY_GPU_AMG_CERT_STRICT", h->rtz_exact);
    env.integer("FAST_UNSTEADY_GPU_AMG_K_REPROBE", 0, 100000, h->k_reprobe_interval);
    env.real("FAST_UNSTEADY_GPU_AMG_REBUILD_WET_FRAC", Low::Included, 0.0, 1.0, h->rebuild_wet_frac);
    env.real("FAST_UNSTEADY_GPU_AMG_REBUILD_DT_RATIO", Low::Included, 0.0, ANY, h->rebuild_dt_ratio);
    env.flag("FAST_UNSTEADY_GPU_AMG_LEGACY_DEGRADE", h->legacy_degrade);
    if (env.text("FAST_UNSTEADY_GPU_REBUILD_BACKOFF", word)) {
        bool both = false;
        if (fu_env::parse_flag(word, both) || word == "slow" || word == "rows") {
            h->backoff.enabled = both || word == "slow";
            h->count_outside_from_build = both || word == "rows";
        } else {
            env.refuse("FAST_UNSTEADY_GPU_REBUILD_BACKOFF", "0, 1, slow or rows");
        }
    }
    env.integer("FAST_UNSTEADY_GPU_FCG_M", 1, MAX_FCG_M, h->fcg_m);
    env.integer("FAST_UNSTEADY_GPU_DEFLATE_K", 0, MAX_DEFLATE_K, h->deflate_k);
    env.integer("FAST_UNSTEADY_GPU_DEFLATE_MIN_ITERS", 1, 1000, h->deflate_min_iters);
    // Read where they are used; refused here.
    int threads = 1;
    HostTeam::read_size(env, threads);
    bool stats = false;
    env.flag("FAST_UNSTEADY_GPU_REBUILD_STATS", stats);
    env.flag("FAST_UNSTEADY_GPU_MESH_STATS", stats);
    invalid = env.error();
    return env.ok();
}

extern "C" {

FU_GPU_AGMG_API int32_t fu_gpu_agmg_probe(FuGpuAgmgDeviceInfo* out) {
    if (!out) {
        set_error(nullptr, "fu_gpu_agmg_probe: null output pointer");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_error(nullptr, no_device_message(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    int dev_id = (out->device_id >= 0 && out->device_id < count) ? out->device_id : 0;
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev_id);
    if (err != cudaSuccess) {
        return cuda_fail(nullptr, err, "cudaGetDeviceProperties", __LINE__);
    }
    // A card this file has no code for stops here, with the card named, before any solve.
    {
        const int32_t ready = device_ready(dev_id, nullptr);
        if (ready != FU_GPU_AGMG_OK) return ready;
    }
    int mem_clock_khz = 0, mem_bus_bits = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev_id);
    cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev_id);
    double peak_bw_gbs = 2.0 * static_cast<double>(mem_clock_khz) * (static_cast<double>(mem_bus_bits) / 8.0) / 1e6;

    size_t free_vram = 0, total_vram = prop.totalGlobalMem;
    const DeviceScope selected_device(dev_id);
    if (selected_device.status() == cudaSuccess) {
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
        set_error(nullptr, no_device_message(err));
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    if (cfg->device_id < 0 || cfg->device_id >= count) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "invalid CUDA device_id %d (available: %d)", cfg->device_id, count);
        set_error(nullptr, buf);
        return FU_GPU_AGMG_ERR_NO_DEVICE;
    }
    {
        const int32_t ready = device_ready(cfg->device_id, nullptr);
        if (ready != FU_GPU_AGMG_OK) return ready;
    }

    FuGpuAgmgHandle* h = new FuGpuAgmgHandle();
    h->cfg = *cfg;
    if (!std::isfinite(h->cfg.tol) || h->cfg.tol <= 0.0) h->cfg.tol = 1e-9;
    if (h->cfg.max_iters <= 0) h->cfg.max_iters = 1000;
    // V-PCG -> K-top2 escalation threshold, independent of `max_iters` (a cap only). It used
    // to be 160 silently clamped to max(16, max_iters / 2), so max_iters = 100 and 1000 took
    // different solver paths even where neither cap was reached. 160 keeps the trajectory the
    // release benchmarks ran (max_iters = 1000); an earlier switch (48) moved stiff solves into
    // the costlier K-top2 cycle and slowed every multi-hour 1660 Ti benchmark (1.07-2.1x).
    if (h->cfg.adaptive_switch_iters <= 0) h->cfg.adaptive_switch_iters = 160;
    if (h->cfg.coarsest_max <= 0) h->cfg.coarsest_max = 64;
    h->backoff.enabled = false;  // both rules are opt-in
    {
        std::string invalid;
        if (!read_env_settings(h, invalid)) {
            set_error(nullptr, invalid);
            delete h;
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    if (h->cfg.fuse_threshold <= 0) h->cfg.fuse_threshold = 2048;
    if (h->cfg.freeze_steps < 0) h->cfg.freeze_steps = 60;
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

    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());
    if (h->stream) CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->free_gpu();
    if (h->parts) h->swap_parts();
    h->sticky_k_cycle = false;
    h->v_fail_streak = 0;
    h->k_sticky_solves = 0;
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

static int32_t factor_solve_impl(FuGpuAgmgHandle* h,
                                 const double* upper_values,
                                 const double* rhs,
                                 double* sol,
                                 FuGpuAgmgSolveInfo* info,
                                 bool diag_only_hint,
                                 double tol_scale_in) {
    if (!h || !upper_values || !rhs || !sol) {
        set_error(h ? &h->last_error : nullptr, "fu_gpu_agmg_factor_solve: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (!h->analyzed) {
        set_error(&h->last_error, "fu_gpu_agmg_factor_solve called before fu_gpu_agmg_analyze");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }

    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());

    const int32_t n = h->upper_n;
    const int32_t nnz = h->upper_nnz;
    auto t_setup0 = std::chrono::steady_clock::now();

    auto do_full_rebuild = [&](double& out_setup_ms) -> int32_t {
        auto t0 = std::chrono::steady_clock::now();
        h->rebuild_times.rebuilds++;
        int32_t rc = h->rebuild(upper_values, nullptr);
        if (rc != FU_GPU_AGMG_OK) return rc;
        h->last_upper_values.assign(upper_values, upper_values + nnz);
        h->steps_since_rebuild = 0;
        h->has_base_iters = false;
        h->has_full_base_iters = false;
        h->base_iters = 0;
        h->last_iters = 0;
        h->last_full_iters = 0;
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
    if (has_cached && diag_only_hint) {
        // The caller guarantees every off-diagonal is bitwise identical to the last
        // factored values, so only the diagonals are validated and compared here.
        for (int32_t i = 0; i < n; ++i) {
            int32_t s = h->upper_row_ptr[i];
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
        }
    } else if (has_cached) {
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
    bool iter_degraded =
        (h->has_full_base_iters &&
         h->last_full_iters > std::max(60, 2 * std::max(h->base_iters, 10))) ||
        (h->has_base_iters && h->last_iters > std::max(80, 3 * std::max(h->base_iters, 10)));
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
    std::memcpy(h->h_io_pinned, rhs, static_cast<size_t>(n) * sizeof(double));
    CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_b, h->h_io_pinned, n * sizeof(double),
                                             cudaMemcpyHostToDevice, h->stream));
    GPU_RETURN_IF_ERROR(h->launch_dot(n, h->d_b, h->d_b, h->d_rr));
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

    double tol_scale = (std::isfinite(tol_scale_in) && tol_scale_in > 1.0)
                             ? std::min(tol_scale_in, 1000.0)
                             : 1.0;
    double eff_tol = h->cfg.tol * tol_scale;
    double target2 = eff_tol * eff_tol * b_norm2;
    int total_iters = 0;
    bool converged = false;
    bool used_k = false;
    bool ran_fcg = false;
    int last_fcg_iters = 0;
    double true_rr = b_norm2;
    double solve_ms = 0.0;

    auto run_krylov_solve = [&]() -> int32_t {
        total_iters = 0;
        converged = false;
        used_k = false;
        ran_fcg = false;
        last_fcg_iters = 0;
        double rr = b_norm2;

        {
            int32_t rc = h->seed_initial_guess(n, h->d_b, b_norm2);
            if (rc != FU_GPU_AGMG_OK) return rc;
            rc = h->prepare_deflation(n);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_start, h->stream));

        bool start_with_k = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1) ||
                            h->use_relaxed_w() ||
                            (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && h->sticky_k_cycle);

        auto run_phase = [&](bool k_mode, int limit, int& it_out, bool& conv_out,
                             double& rr_val) -> int32_t {
            const bool use_pcg =
                (!k_mode && h->def_active == 0) ||
                (k_mode && h->uses_w_cycle() && h->w_use_pcg && h->def_active == 0);
            if (use_pcg) {
                return h->run_pcg_phase(n, limit, target2, k_mode, it_out, conv_out, rr_val);
            }
            ran_fcg = true;
            int32_t rc = h->run_fcg_phase(n, limit, target2, k_mode, it_out, conv_out, rr_val);
            last_fcg_iters = it_out;
            return rc;
        };

        if (start_with_k && !h->use_diag_precond_only) {
            used_k = true;
            int it_k = 0;
            int32_t rc = run_phase(true, h->cfg.max_iters, it_k, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_k;
            h->note_sticky_k_solve(converged, it_k);
        } else {
            // `max_iters` is only a cap: the escalation point is `adaptive_switch_iters`.
            int probe_limit = h->adaptive_probe_limit();
            int it_v = 0;
            int32_t rc = run_phase(false, probe_limit, it_v, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_v;

            if (converged) {
                h->note_v_converged(it_v);
            } else if (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE &&
                       !h->use_diag_precond_only && total_iters < h->cfg.max_iters) {
                // A probe that already reached 1e-11 of ||b||^2 gets a short V-PCG grace
                // before escalating to true-residual restart + K-top2 FCG(m).
                bool fast_v_progress = std::isfinite(rr) && (rr <= 1e-11 * b_norm2);
                int grace = h->adaptive_grace_iters();
                if (fast_v_progress && grace > 0) {
                    int it_v2 = 0;
                    int lim = std::min(grace, h->cfg.max_iters - total_iters);
                    rc = run_phase(false, lim, it_v2, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_v2;
                }
                if (converged) {
                    h->v_fail_streak = 0;
                } else if (total_iters < h->cfg.max_iters) {
                    used_k = true;
                    // Latch sticky K escalation only after 2 consecutive V-PCG escalations, so
                    // one isolated stiff solve never poisons normal solves.
                    h->note_v_escalation();
                    double cur_true_rr = b_norm2;
                    rc = h->compute_true_residual_norm2(n, cur_true_rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    if (!std::isfinite(cur_true_rr) || cur_true_rr > b_norm2) {
                        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, n * sizeof(double), h->stream));
                        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, h->d_b, n * sizeof(double),
                                                                 cudaMemcpyDeviceToDevice, h->stream));
                    }
                    int it_k = 0;
                    rc = run_phase(true, h->cfg.max_iters - total_iters, it_k, converged, rr);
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
            // Each round restarts from the true residual just computed. Rounds after the
            // first run only where the solve would otherwise be rejected.
            for (int round = 0; round < POLISH_ROUNDS && converged &&
                                true_rr > (round == 0 ? target2 : target2 * 1.05) &&
                                total_iters < h->cfg.max_iters;
                 ++round) {
                int polish_max = std::min((round == 0) ? 4 : 8, h->cfg.max_iters - total_iters);
                int it_p = 0;
                bool p_conv = false;
                rc = run_phase(used_k && !h->use_diag_precond_only, polish_max, it_p, p_conv,
                               true_rr);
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
    if (tol_scale <= 1.01) {
        h->last_full_iters = total_iters;
        if (!h->has_full_base_iters) {
            h->base_iters = total_iters;
            h->has_full_base_iters = true;
            h->has_base_iters = true;
        }
    } else if (!h->has_base_iters) {
        h->base_iters = std::max(total_iters, 10);
        h->has_base_iters = true;
    }

    CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->h_io_pinned, h->d_x, n * sizeof(double),
                                             cudaMemcpyDeviceToHost, h->stream));
    CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    std::memcpy(sol, h->h_io_pinned, static_cast<size_t>(n) * sizeof(double));
    h->has_prev_x = converged;
    if (converged) {
        h->pod_record(n);
        h->deflate_record(n, total_iters, ran_fcg, last_fcg_iters);
    }
    h->record_solve_stats(total_iters, setup_ms, solve_ms);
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
                      total_iters, rel_res, eff_tol);
        set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
    }
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_factor_solve(FuGpuAgmgHandle* h,
                                                 const double* upper_values,
                                                 const double* rhs,
                                                 double* sol,
                                                 FuGpuAgmgSolveInfo* info) {
    return factor_solve_impl(h, upper_values, rhs, sol, info, false, 1.0);
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_factor_solve_hinted(FuGpuAgmgHandle* h,
                                                        const double* upper_values,
                                                        const double* rhs,
                                                        double* sol,
                                                        FuGpuAgmgSolveInfo* info,
                                                        int32_t diag_only_hint,
                                                        double tol_scale) {
    return factor_solve_impl(h, upper_values, rhs, sol, info, diag_only_hint != 0,
                             tol_scale);
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_hierarchy_stats(const FuGpuAgmgHandle* h,
                                                    FuGpuAgmgHierarchyStats* out) {
    if (!h || !out) {
        set_error(h ? const_cast<std::string*>(&h->last_error) : nullptr,
                  "fu_gpu_agmg_hierarchy_stats: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->fill_hierarchy_stats(out);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_agmg_set_warm_scale(FuGpuAgmgHandle* h, double scale) {
    if (!h) {
        set_error(nullptr, "fu_gpu_agmg_set_warm_scale: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->warm_scale_pending = (std::isfinite(scale) && scale > 0.0)
                                 ? std::min(2.0, std::max(0.25, scale))
                                 : 1.0;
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

namespace {

struct DigestOrder {
    bool operator()(const SharedDigest& a, const SharedDigest& b) const {
        return std::tie(a.bytes, a.lo, a.hi) < std::tie(b.bytes, b.lo, b.hi);
    }
};
// A device mesh is leased one immutable array at a time. The upload image is
// retained once per distinct resident buffer, including derived CSR patterns.
// Independent callers must prove equality even on a digest collision.
struct SharedEntry {
    std::vector<unsigned char> image;
    std::weak_ptr<const void> owner;
    const void* source = nullptr;
    void* ptr = nullptr;
    uint64_t refs = 0;
};

// One device's pool. Uploads and confirmations run under its mutex, so a buffer is never handed
// out before its bytes are on the device; the pools of two devices do not wait for each other.
struct DevicePool {
    std::mutex mutex;
    std::map<SharedDigest, SharedEntry, DigestOrder> entries;
    std::map<void*, SharedDigest> by_ptr;
    SharedPoolStats stats{};

    // Drops one reference. `known` says whether the pool holds the buffer, the result whether
    // the caller must free it.
    bool drop(void* d_ptr, bool& known) {
        std::lock_guard<std::mutex> lock(mutex);
        auto at = by_ptr.find(d_ptr);
        known = at != by_ptr.end();
        if (!known) return false;
        auto it = entries.find(at->second);
        if (--it->second.refs > 0) {
            stats.saved -= at->second.bytes;
            return false;
        }
        stats.resident -= at->second.bytes;
        entries.erase(it);
        by_ptr.erase(at);
        return true;
    }
};

std::mutex g_devices_mutex;
std::map<int, DevicePool> g_pools;         // nodes stay where they are
std::map<int, std::mutex> g_vram_mutexes;  // likewise
std::atomic<bool> g_shared_on{false};

DevicePool& device_pool(int device) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    return g_pools[device];
}

std::vector<DevicePool*> device_pools() {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    std::vector<DevicePool*> pools;
    for (auto& entry : g_pools) pools.push_back(&entry.second);
    return pools;
}

} // namespace

// 128-bit content digest: four multiply-xorshift lanes over 32-byte blocks, folded twice.
SharedDigest shared_digest(const void* src, size_t bytes) {
    auto mix = [](uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    static const uint64_t k[4] = {0x9e3779b97f4a7c15ULL, 0xc2b2ae3d27d4eb4fULL,
                                  0x165667b19e3779f9ULL, 0xd6e8feb86659fd93ULL};
    uint64_t lane[4] = {k[0] ^ bytes, k[1], k[2], k[3]};
    const unsigned char* p = static_cast<const unsigned char*>(src);
    size_t left = bytes;
    while (left > 0) {
        uint64_t w[4] = {0, 0, 0, 0};
        const size_t take = std::min<size_t>(left, sizeof(w));
        std::memcpy(w, p, take);
        for (int j = 0; j < 4; ++j) {
            lane[j] = (lane[j] ^ w[j]) * k[j];
            lane[j] ^= lane[j] >> 29;
        }
        p += take;
        left -= take;
    }
    const uint64_t a = mix(lane[0]) ^ lane[1], b = mix(lane[2]) ^ lane[3];
    return SharedDigest{bytes, mix(a + 3 * mix(b)), mix(b + 5 * mix(a ^ k[2]))};
}

namespace {

cudaError_t plain_upload(void** d_ptr, const void* src, size_t bytes) {
    cudaError_t err = cudaMalloc(d_ptr, bytes);
    if (err != cudaSuccess) return err;
    // Publish a shared allocation only after its upload is visible to nonblocking streams.
    err = cudaMemcpy(*d_ptr, src, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaStreamSynchronize(nullptr);
    if (err != cudaSuccess) {
        cudaFree(*d_ptr);
        *d_ptr = nullptr;
    }
    return err;
}

} // namespace

std::mutex& vram_mutex(int device) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    return g_vram_mutexes[device];
}

void set_shared_buffers(bool on) { g_shared_on.store(on); }
bool shared_buffers() { return g_shared_on.load(); }

cudaError_t shared_upload(void** d_ptr, const void* src, size_t bytes,
                          const std::shared_ptr<const void>& owner, const SharedDigest* known) {
    *d_ptr = nullptr;
    if (!shared_buffers() || bytes == 0) return plain_upload(d_ptr, src, bytes);
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    const SharedDigest key = known ? *known : shared_digest(src, bytes);
    DevicePool& pool = device_pool(device);
    std::lock_guard<std::mutex> lock(pool.mutex);
    auto it = pool.entries.find(key);
    if (it != pool.entries.end()) {
        auto& entry = it->second;
        const bool borrowed = owner && entry.source == src && entry.owner.lock() == owner;
        if (!borrowed) {
            if (std::memcmp(entry.image.data(), src, bytes) != 0)
                return plain_upload(d_ptr, src, bytes);
            entry.owner = owner;
            entry.source = src;
        }
        if (fu_env::flag_on("FAST_UNSTEADY_GPU_MESH_STATS"))
            std::fprintf(stderr, "[mesh] %s bytes=%zu\n", borrowed ? "borrow" : "verified", bytes);
        ++it->second.refs;
        pool.stats.saved += bytes;
        pool.stats.saved_peak = std::max(pool.stats.saved_peak, pool.stats.saved);
        *d_ptr = it->second.ptr;
        return cudaSuccess;
    }
    SharedEntry entry;
    const auto* data = static_cast<const unsigned char*>(src);
    try {
        entry.image.assign(data, data + bytes);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    err = plain_upload(d_ptr, entry.image.data(), bytes);
    if (err != cudaSuccess) return err;
    entry.owner = owner;
    entry.source = src;
    entry.ptr = *d_ptr;
    entry.refs = 1;
    pool.entries.emplace(key, std::move(entry));
    pool.by_ptr[*d_ptr] = key;
    pool.stats.resident += bytes;
    pool.stats.resident_peak = std::max(pool.stats.resident_peak, pool.stats.resident);
    return cudaSuccess;
}

uint64_t shared_resident_bytes(int device, const std::vector<SharedDigest>& arrays) {
    if (!shared_buffers()) return 0;
    DevicePool& pool = device_pool(device);
    std::lock_guard<std::mutex> lock(pool.mutex);
    uint64_t found = 0;
    for (const SharedDigest& array : arrays) {
        if (array.bytes > 0 && pool.entries.count(array) != 0) found += array.bytes;
    }
    return found;
}

void release_buffer(void* d_ptr) {
    if (!d_ptr) return;
    // A device address belongs to one device, so at most one pool knows it.
    for (DevicePool* pool : device_pools()) {
        bool known = false;
        const bool last = pool->drop(d_ptr, known);
        if (!known) continue;
        if (last) cudaFree(d_ptr);
        return;
    }
    cudaFree(d_ptr);
}

SharedPoolStats shared_pool_stats(int device) {
    SharedPoolStats sum{};
    for (DevicePool* pool : device >= 0 ? std::vector<DevicePool*>{&device_pool(device)}
                                        : device_pools()) {
        std::lock_guard<std::mutex> lock(pool->mutex);
        sum.resident += pool->stats.resident;
        sum.saved += pool->stats.saved;
        sum.resident_peak += pool->stats.resident_peak;
        sum.saved_peak += pool->stats.saved_peak;
    }
    return sum;
}

void bind_external_stream(FuGpuAgmgHandle* h, cudaStream_t stream) {
    if (!h) return;
    h->external_stream = stream;
    if (!h->stream) {
        h->stream = stream;
    }
}

SolverParts* create_parts() { return new SolverParts(); }

void destroy_parts(SolverParts* parts) { delete parts; }

void lend_parts(FuGpuAgmgHandle* h, SolverParts* parts) {
    if (h && !h->analyzed) h->parts = parts;
}

void set_selective_refresh(FuGpuAgmgHandle* h, bool on) { h->selective = on; }
RefreshCounts refresh_counts(const FuGpuAgmgHandle* h) { return h->refresh_counts; }

void set_vram_active(FuGpuAgmgHandle* h, bool active) {
    if (!h) return;
    h->vram_active = active;
}

void set_jacobi(FuGpuAgmgHandle* h, const JacobiOptions& opts) {
    if (!h) return;
    h->jacobi_wanted = h->jacobi_only = true;
    h->jacobi_opts = opts;
}

static bool can_fork_jacobi(FuGpuAgmgHandle* h) {
    // Multigrid levels and recycled subspaces are not part of a Jacobi snapshot.
    return h->jacobi_only && !h->jacobi_uncapped && !h->jacobi_counts.fallbacks &&
           !h->pod_k && !h->deflate_k;
}

int32_t export_jacobi_seed(FuGpuAgmgHandle* h, JacobiSeed& out) {
    if (!can_fork_jacobi(h)) return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    if (h->has_prev_x) {
        out.x.resize(h->upper_n);
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(out.x.data(), h->d_x, out.x.size() * sizeof(double),
                                                 cudaMemcpyDeviceToHost, h->stream));
        CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    }
    out.last = h->last_iters;
    out.next_check = h->next_check.aim;
    out.last_full = h->last_full_iters;
    out.base = h->base_iters;
    out.has_base = h->has_base_iters;
    out.has_full_base = h->has_full_base_iters;
    out.sticky = h->sticky_k_cycle;
    out.failures = h->v_fail_streak;
    out.sticky_solves = h->k_sticky_solves;
    out.scale = h->warm_scale_pending;
    return FU_GPU_AGMG_OK;
}

int32_t import_jacobi_seed(FuGpuAgmgHandle* h, const JacobiSeed& in) {
    if (!can_fork_jacobi(h) || h->uploaded || (!in.x.empty() && in.x.size() != size_t(h->upper_n)))
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    try {
        h->pending_seed = std::make_unique<JacobiSeed>(in);
    } catch (const std::bad_alloc&) {
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }
    return FU_GPU_AGMG_OK;
}

JacobiStats jacobi_stats(const FuGpuAgmgHandle* h) { return h ? h->jacobi_counts : JacobiStats{}; }

int32_t set_certified_stop(FuGpuAgmgHandle* h, const double* d_inv_weight, double tol) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (!d_inv_weight || !(std::isfinite(tol) && tol > 0.0)) {
        h->cert_w = nullptr;
        h->cert_tol = 0.0;
        return FU_GPU_AGMG_OK;
    }
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());
    if (!h->d_cert_max) {
        CUDA_TRY(&h->last_error, cudaMalloc(&h->d_cert_max, sizeof(double)));
    }
    if (!h->h_cert_pinned) {
        CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_cert_pinned, sizeof(double)));
    }
    h->cert_w = d_inv_weight;
    h->cert_tol = tol;
    return FU_GPU_AGMG_OK;
}

bool cert_strict() { return fu_env::flag_on("FAST_UNSTEADY_GPU_AMG_CERT_STRICT"); }

void read_cert_mode(fu_env::Reader& env, const char* name, int32_t& mode) {
    std::string v;
    if (!env.text(name, v)) return;
    if (v == "schur-collatz" || v == "schur" || v == "fix2") {
        mode = FU_CERT_SCHUR_COLLATZ;
    } else if (v == "enclosure") {
        mode = FU_CERT_ENCLOSURE;
    } else if (v == "row-sum" || v == "collatz" || v == "fix1") {
        mode = FU_CERT_ROW_SUM;
    } else if (v == "legacy-floor" || v == "legacy") {
        mode = FU_CERT_LEGACY_FLOOR;
    } else {
        env.refuse(name, "schur-collatz, enclosure, row-sum or legacy-floor");
    }
}

int32_t set_certified_stop_mode(FuGpuAgmgHandle* h, int32_t mode, const uint8_t* d_cand, int32_t n) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    const bool enclosure = mode == FU_CERT_ENCLOSURE;
    if (enclosure) mode = FU_CERT_SCHUR_COLLATZ;
    if (mode != FU_CERT_LEGACY_FLOOR && mode != FU_CERT_ROW_SUM && mode != FU_CERT_SCHUR_COLLATZ) {
        set_error(&h->last_error, "set_certified_stop_mode: unknown mode");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (mode == FU_CERT_SCHUR_COLLATZ && (!d_cand || n <= 0)) {
        set_error(&h->last_error, "set_certified_stop_mode: schur-collatz needs candidate flags");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());
    if (mode == FU_CERT_SCHUR_COLLATZ && n > h->sliver_mask_n) {
        if (h->d_sliver_mask) { cudaFree(h->d_sliver_mask); h->d_sliver_mask = nullptr; }
        h->sliver_mask_n = 0;
        CUDA_TRY(&h->last_error, cudaMalloc(&h->d_sliver_mask, static_cast<size_t>(n)));
        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_sliver_mask, 0, static_cast<size_t>(n), h->stream));
        h->sliver_mask_n = n;
    }
    if (mode == FU_CERT_SCHUR_COLLATZ && !h->d_sliver_count) {
        CUDA_TRY(&h->last_error, cudaMalloc(&h->d_sliver_count, sizeof(unsigned long long)));
        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_sliver_count, 0, sizeof(unsigned long long), h->stream));
    }
    if (mode == FU_CERT_SCHUR_COLLATZ && !h->h_sliver_count_pinned) {
        CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_sliver_count_pinned, sizeof(unsigned long long)));
        *h->h_sliver_count_pinned = 0ULL;
    }
    if (enclosure && !h->d_enclosure_base) {
        CUDA_TRY(&h->last_error, cudaMalloc(&h->d_enclosure_base, sizeof(double)));
    }
    if (enclosure && !h->d_enclosure_failed) {
        CUDA_TRY(&h->last_error, cudaMalloc(&h->d_enclosure_failed, sizeof(unsigned int)));
    }
    if (enclosure && !h->h_enclosure_failed_pinned) {
        CUDA_TRY(&h->last_error, cudaMallocHost(&h->h_enclosure_failed_pinned, sizeof(unsigned int)));
    }
    h->cert_enclosure = enclosure;
    h->cert_mode = mode;
    h->cert_cand = (mode == FU_CERT_SCHUR_COLLATZ) ? d_cand : nullptr;
    return FU_GPU_AGMG_OK;
}

void policy_stats(const FuGpuAgmgHandle* h, FuGpuDwSolverStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!h) return;
    out->cert_mode = !(h->cert_armed || h->cert_w) ? -1
                     : h->cert_enclosure           ? FU_CERT_ENCLOSURE
                                                   : h->cert_mode;
    out->adaptive_switch_iters = h->cfg.adaptive_switch_iters;
    out->accept_norm_only = h->accept_norm_only;
    out->accept_cert_only = h->accept_cert_only;
    out->accept_both = h->accept_both;
    out->accept_none = h->accept_none;
    out->sliver_selections = h->sliver_selections;
    // The pinned mirror is current after the last solve's stream sync (every device solve ends
    // with one), so telemetry adds no synchronization.
    if (h->h_sliver_count_pinned) out->sliver_cells = static_cast<uint64_t>(*h->h_sliver_count_pinned);
    out->rebuilds_wet = h->rebuilds_wet;
    out->rebuilds_dt = h->rebuilds_dt;
    out->rebuilds_iters = h->rebuilds_iters;
    out->galerkin_refreshes = static_cast<uint64_t>(h->galerkin_refreshes);
}

EnclosureStats enclosure_stats(const FuGpuAgmgHandle* h) {
    if (!h) return {};
    return {h->enclosure_shown, h->enclosure_not_shown, h->enclosure_extra_iters};
}

uint64_t certified_stops(const FuGpuAgmgHandle* h) {
    return h ? h->cert_stop_count : 0ULL;
}

uint64_t vram_used_bytes(const FuGpuAgmgHandle* h) {
    return h ? h->vram_used_bytes : 0ULL;
}

uint64_t estimate_vram_bytes(int32_t n, int32_t upper_nnz) {
    uint64_t nu = (n > 0) ? static_cast<uint64_t>(n) : 0ULL;
    uint64_t full_nnz = (upper_nnz > 0) ? (static_cast<uint64_t>(upper_nnz) * 2ULL) : 0ULL;
    return nu * 360ULL + full_nnz * 48ULL + (4ULL << 20);
}

void note_step_dt(FuGpuAgmgHandle* h, double dt) {
    if (!h) return;
    h->dt_current = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
    if (h->dt_at_rebuild <= 0.0 && h->uploaded) h->dt_at_rebuild = h->dt_current;
}

void set_warm_scale(FuGpuAgmgHandle* h, double scale) {
    if (!h) return;
    h->warm_scale_pending = (std::isfinite(scale) && scale > 0.0)
                                 ? std::min(2.0, std::max(0.25, scale))
                                 : 1.0;
}

const double* get_solution_device_ptr(const FuGpuAgmgHandle* h) {
    return h ? h->d_x : nullptr;
}

// The producer must order d_upper_values before reads on h->stream. The
// resident engines share that stream, so rebuilds need no default-stream fence.
static int32_t rebuild_from_device_upper(FuGpuAgmgHandle* h,
                                         const double* d_upper_values,
                                         double& out_ms) {
    auto t0 = std::chrono::steady_clock::now();
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());
    const int32_t nnz = h->upper_nnz;
    RebuildClock clock(&h->rebuild_times);
    h->rebuild_times.rebuilds++;
    std::vector<double> host_upper;
    auto read_back = [&]() -> int32_t {
        if (!host_upper.empty()) return FU_GPU_AGMG_OK;
        host_upper.resize(static_cast<size_t>(nnz));
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(host_upper.data(), d_upper_values,
                                                 static_cast<size_t>(nnz) * sizeof(double),
                                                 cudaMemcpyDeviceToHost, h->stream));
        CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        clock.mark(RebuildTimes::READBACK);
        return FU_GPU_AGMG_OK;
    };
    bool done = false;
    if (h->wants_device_setup()) {
        if (h->host_full_from_upper.empty()) {
            // The first build of a mesh: the host works out the fine pattern once.
            int32_t rc = read_back();
            if (rc != FU_GPU_AGMG_OK) return rc;
            HostTeam team(h->upper_n);
            rc = h->load_fine_matrix(host_upper.data(), team);
            if (rc != FU_GPU_AGMG_OK) return rc;
            clock.mark(RebuildTimes::EXPAND);
        }
        const int32_t rc = h->rebuild_on_device(d_upper_values, done);
        if (rc != FU_GPU_AGMG_OK) return rc;
        clock.mark(RebuildTimes::STAGES);
    }
    if (!done) {
        int32_t rc = read_back();
        if (rc != FU_GPU_AGMG_OK) return rc;
        rc = h->rebuild(host_upper.data(), d_upper_values);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    h->steps_since_rebuild = 0;
    h->has_base_iters = false;
    h->has_full_base_iters = false;
    h->force_rebuild_next = false;
    h->base_iters = 0;
    h->last_iters = 0;
    h->last_full_iters = 0;
    GPU_RETURN_IF_ERROR(h->remember_coarse(d_upper_values));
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
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());

    if (h->jacobi_wanted && !h->jacobi_only && --h->jacobi_hold <= 0) {
        h->jacobi_only = true; // the fallback has run its time: back to the fine level alone
        force_rebuild = true;
    }
    if (h->jacobi_only && h->uploaded && !force_rebuild) {
        refresh_kind_out = 3;
        return h->refresh_jacobi_values(d_upper_values, refresh_ms_out);
    }

    // Frozen-P staleness guards (see `rebuild_wet_frac` on the handle).
    const double r = h->rebuild_dt_ratio;
    const bool dt_drifted = r > 1.0 && h->dt_at_rebuild > 0.0 && h->dt_current > 0.0 &&
                            (h->dt_current > r * h->dt_at_rebuild ||
                             h->dt_current * r < h->dt_at_rebuild);
    const int32_t base = std::max(h->base_iters, 10);
    bool iter_degraded =
        h->legacy_degrade
            ? ((h->has_full_base_iters && h->last_full_iters > std::max(60, 2 * base)) ||
               (h->has_base_iters && h->last_iters > std::max(80, 3 * base)))
            : ((h->has_full_base_iters && h->last_full_iters > std::max(32, (3 * base) / 2)) ||
               (h->has_base_iters && h->last_iters > std::max(48, 2 * base)));
    h->backoff.close_epoch();
    const bool may_keep = h->uploaded && !force_rebuild && !h->use_diag_precond_only &&
                          h->cfg.freeze_steps > 0 && h->steps_since_rebuild < h->cfg.freeze_steps;
    bool slow = iter_degraded || h->force_rebuild_next;
    if (may_keep && slow && !dt_drifted && h->backoff.holding()) {
        iter_degraded = false;
        h->force_rebuild_next = false;
        slow = false;
        ++h->rebuilds_held;
    }
    if (may_keep && dt_drifted) {
        h->backoff.clear();
    } else if (may_keep && slow) {
        h->backoff.rebuilt_for_slow_solves();
        ++h->rebuilds_slow;
    }
    bool can_galerkin = h->uploaded &&
                        !force_rebuild &&
                        !h->force_rebuild_next &&
                        !h->use_diag_precond_only &&
                        (h->cfg.freeze_steps > 0) &&
                        (h->steps_since_rebuild < h->cfg.freeze_steps) &&
                        !dt_drifted &&
                        !iter_degraded;
    if (h->uploaded && !force_rebuild && !h->force_rebuild_next && !h->use_diag_precond_only &&
        (h->cfg.freeze_steps > 0) && (h->steps_since_rebuild < h->cfg.freeze_steps)) {
        if (dt_drifted) {
            ++h->rebuilds_dt;
        } else if (iter_degraded) {
            ++h->rebuilds_iters;
        }
    }

    if (can_galerkin) {
        bool bad_diag = false;
        int32_t newly_nonzero = 0;
        int32_t rc = h->refresh_galerkin_device_only(d_upper_values, refresh_ms_out, bad_diag,
                                                     newly_nonzero);
        if (rc != FU_GPU_AGMG_OK) return rc;
        const bool wet_drifted =
            h->rebuild_wet_frac > 0.0 && h->off_nnz0 > 0 &&
            static_cast<double>(newly_nonzero) >
                h->rebuild_wet_frac * static_cast<double>(h->off_nnz0);
        if (!bad_diag && wet_drifted) {
            ++h->rebuilds_wet;
            h->backoff.clear();
        }
        if (!bad_diag && !wet_drifted) {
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
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());
    if (h->selective && h->num_levels > 1) {
        // A normal diagonal refresh propagates deltas through *all* levels.
        // With a stale coarse matrix that would accumulate an untracked offset.
        bool bad = false;
        int32_t newly_nonzero = 0;
        GPU_RETURN_IF_ERROR(h->refresh_galerkin_device_only(d_upper_values, refresh_ms_out, bad, newly_nonzero));
        if (bad) return rebuild_from_device_upper(h, d_upper_values, refresh_ms_out);
        return FU_GPU_AGMG_OK;
    }
    return h->refresh_diagonals_from_upper_device(d_upper_values, d_upper_row_ptr, refresh_ms_out);
}

int32_t solve_device(FuGpuAgmgHandle* h,
                     const double* d_rhs,
                     const double* d_upper_values,
                     double* d_sol_out,
                     double tol_scale_in,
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
    const DeviceScope selected_device(h->cfg.device_id);
    CUDA_TRY(&h->last_error, selected_device.status());

    const int32_t n = h->upper_n;
    const int blk = 256, grd = (n + blk - 1) / blk;
    extra_rebuild_ms_out = 0.0;
    solve_ms_out = 0.0;
    iters_out = 0;
    used_k_out = 0;
    converged_out = false;

    // The first refresh builds the level and resets its Krylov history. Restore
    // only now, before even a zero-RHS solve can overwrite the retained vector.
    if (h->pending_seed) {
        const auto& seed = *h->pending_seed;
        if (!seed.x.empty()) {
            CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_x, seed.x.data(), seed.x.size() * sizeof(double),
                                                     cudaMemcpyHostToDevice, h->stream));
            CUDA_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        }
        h->has_prev_x = !seed.x.empty();
        h->last_iters = seed.last;
        h->next_check.aim = seed.next_check;
        h->last_full_iters = seed.last_full;
        h->base_iters = seed.base;
        h->has_base_iters = seed.has_base;
        h->has_full_base_iters = seed.has_full_base;
        h->sticky_k_cycle = seed.sticky;
        h->v_fail_streak = seed.failures;
        h->k_sticky_solves = seed.sticky_solves;
        h->warm_scale_pending = seed.scale;
        h->pending_seed.reset();
    }

    // Two-pass deterministic reduction, as in `launch_dot`: `dot_kernel` writes one partial
    // per block, so it must not write into the single-double `d_rr` directly.
    dot_kernel<<<grd, blk, 0, h->stream>>>(n, d_rhs, d_rhs, h->partial_dest(grd, h->d_rr));
    CUDA_TRY(&h->last_error, cudaPeekAtLastError());
    GPU_RETURN_IF_ERROR(h->sum_partials(grd, 1, h->d_rr));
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

    double tol_scale = (std::isfinite(tol_scale_in) && tol_scale_in > 1.0)
                             ? std::min(tol_scale_in, 1000.0)
                             : 1.0;
    // A relative residual below 1e-12 is round-off, not accuracy.
    double eff_tol = h->cfg.tol * tol_scale;
    if (h->jacobi_only) eff_tol = std::min(eff_tol, std::max(eff_tol * h->jacobi_opts.tighten, 1e-12));
    double target2 = eff_tol * eff_tol * b_norm2;
    int total_iters = 0;
    bool converged = false;
    bool used_k = false;
    bool ran_fcg = false;
    int last_fcg_iters = 0;
    double true_rr = b_norm2;

    // Arm the certified test for this solve only; disarmed on every return below.
    struct CertArm {
        FuGpuAgmgHandle* h;
        double tol;
        CertArm(FuGpuAgmgHandle* hh, int32_t nn) : h(hh), tol(hh->cert_tol) {
            h->cert_armed = h->cert_enabled();
            h->cert_n = nn;
            if (h->jacobi_only) h->cert_tol = tol * h->jacobi_opts.tighten;
        }
        ~CertArm() {
            h->cert_armed = false;
            h->cert_tol = tol;
        }
    } cert_arm(h, n);
    if (h->cert_armed) GPU_RETURN_IF_ERROR(h->select_cert_slivers(n));

    bool verified_trial = false;
    auto run_krylov_device = [&]() -> int32_t {
        total_iters = 0;
        converged = false;
        used_k = false;
        ran_fcg = false;
        last_fcg_iters = 0;
        double rr = b_norm2;

        {
            int32_t rc = h->seed_initial_guess(n, d_rhs, b_norm2);
            if (rc != FU_GPU_AGMG_OK) return rc;
            rc = h->prepare_deflation(n);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        CUDA_TRY(&h->last_error, cudaEventRecord(h->ev_start, h->stream));

        bool start_with_k = (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_KTOP2_FCG1) ||
                            h->use_relaxed_w() ||
                            (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE && h->sticky_k_cycle);

        auto run_phase = [&](bool k_mode, int limit, int& it_out, bool& conv_out,
                             double& rr_val) -> int32_t {
            const bool use_pcg =
                (!k_mode && h->def_active == 0) ||
                (k_mode && h->uses_w_cycle() && h->w_use_pcg && h->def_active == 0);
            if (use_pcg) {
                return h->run_pcg_phase(n, limit, target2, k_mode, it_out, conv_out, rr_val);
            }
            ran_fcg = true;
            int32_t rc = h->run_fcg_phase(n, limit, target2, k_mode, it_out, conv_out, rr_val);
            last_fcg_iters = it_out;
            return rc;
        };

        if (start_with_k && !h->use_diag_precond_only) {
            used_k = true;
            int it_k = 0;
            int32_t rc = run_phase(true, h->cfg.max_iters, it_k, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_k;
            h->note_sticky_k_solve(converged, it_k);
        } else {
            int probe_limit = h->adaptive_probe_limit();
            int it_v = 0;
            int32_t rc = run_phase(false, probe_limit, it_v, converged, rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            total_iters += it_v;

            if (converged) {
                h->note_v_converged(it_v);
            } else if (h->cfg.cycle_mode == FU_GPU_AGMG_CYCLE_ADAPTIVE &&
                       !h->use_diag_precond_only && total_iters < h->cfg.max_iters) {
                bool fast_v_progress = std::isfinite(rr) && (rr <= 1e-11 * b_norm2);
                int grace = h->adaptive_grace_iters();
                if (fast_v_progress && grace > 0) {
                    int it_v2 = 0;
                    int lim = std::min(grace, h->cfg.max_iters - total_iters);
                    rc = run_phase(false, lim, it_v2, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_v2;
                }
                if (converged) {
                    h->v_fail_streak = 0;
                } else if (total_iters < h->cfg.max_iters) {
                    used_k = true;
                    h->note_v_escalation();
                    double cur_true_rr = b_norm2;
                    rc = h->compute_true_residual_norm2_with_b(n, d_rhs, cur_true_rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    if (!std::isfinite(cur_true_rr) || cur_true_rr > b_norm2) {
                        CUDA_TRY(&h->last_error, cudaMemsetAsync(h->d_x, 0, static_cast<size_t>(n) * sizeof(double), h->stream));
                        CUDA_TRY(&h->last_error, cudaMemcpyAsync(h->d_r, d_rhs, static_cast<size_t>(n) * sizeof(double),
                                                                 cudaMemcpyDeviceToDevice, h->stream));
                    }
                    int it_k = 0;
                    rc = run_phase(true, h->cfg.max_iters - total_iters, it_k, converged, rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_k;
                }
            }
        }

        true_rr = rr;
        {
            int32_t rc = h->compute_true_residual_norm2_with_b(n, d_rhs, true_rr);
            if (rc != FU_GPU_AGMG_OK) return rc;
            // The certified test on the true residual (`d_r` now holds rhs - A x).
            bool cert_ok = false;
            auto check_cert = [&]() -> int32_t {
                cert_ok = false;
                if (!h->cert_armed || !std::isfinite(true_rr)) return FU_GPU_AGMG_OK;
                double cmax = 0.0;
                int32_t crc = h->cert_residual_max(n, cmax);
                if (crc != FU_GPU_AGMG_OK) return crc;
                cert_ok = cmax <= h->cert_tol;
                return FU_GPU_AGMG_OK;
            };
            rc = check_cert();
            if (rc != FU_GPU_AGMG_OK) return rc;
            // Same bounded polish as the host path.
            for (int round = 0; round < POLISH_ROUNDS && converged && !cert_ok &&
                                true_rr > (round == 0 ? target2 : target2 * 1.05) &&
                                total_iters < h->cfg.max_iters;
                 ++round) {
                int polish_max = std::min((round == 0) ? 4 : 8, h->cfg.max_iters - total_iters);
                int it_p = 0;
                bool p_conv = false;
                rc = run_phase(used_k && !h->use_diag_precond_only, polish_max, it_p, p_conv,
                               true_rr);
                if (rc != FU_GPU_AGMG_OK) return rc;
                total_iters += it_p;
                rc = h->compute_true_residual_norm2_with_b(n, d_rhs, true_rr);
                if (rc != FU_GPU_AGMG_OK) return rc;
                rc = check_cert();
                if (rc != FU_GPU_AGMG_OK) return rc;
            }
            bool norm_ok = std::isfinite(true_rr) && (true_rr <= target2 * 1.05);
            bool enclosure_shown = false;
            // Enclosure check of the solution to be returned. Where it isn't shown, iterate on against
            // tighter stops; a solve still not shown rests on the tests above and is counted.
            if (h->cert_armed && h->cert_enclosure && (norm_ok || cert_ok)) {
                const double full_target2 = target2, full_tol = h->cert_tol;
                bool shown = false;
                rc = h->check_enclosure(n, d_rhs, full_tol, shown);
                if (rc != FU_GPU_AGMG_OK) return rc;
                double tighter = 1.0;
                for (int round = 0; round < ENCLOSURE_ROUNDS && !shown && std::isfinite(true_rr) &&
                                    total_iters < h->cfg.max_iters;
                     ++round) {
                    tighter *= 0.1;
                    target2 = full_target2 * tighter * tighter;
                    h->cert_tol = full_tol * tighter;
                    int it_e = 0;
                    bool e_conv = false;
                    rc = run_phase(used_k && !h->use_diag_precond_only,
                                   std::min(ENCLOSURE_ITERS, h->cfg.max_iters - total_iters), it_e,
                                   e_conv, true_rr);
                    target2 = full_target2;
                    h->cert_tol = full_tol;
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    total_iters += it_e;
                    h->enclosure_extra_iters += static_cast<uint64_t>(it_e);
                    rc = h->compute_true_residual_norm2_with_b(n, d_rhs, true_rr);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    rc = check_cert();
                    if (rc != FU_GPU_AGMG_OK) return rc;
                    rc = h->check_enclosure(n, d_rhs, full_tol, shown);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                }
                norm_ok = std::isfinite(true_rr) && (true_rr <= target2 * 1.05);
                enclosure_shown = shown;
                ++(shown ? h->enclosure_shown : h->enclosure_not_shown);
                // A shown solution is within the tolerance, whatever the residual norm says.
                cert_ok = cert_ok || shown;
            }
            if (h->reused_coarse) {
                // A stale preconditioner must earn a positive certificate on the
                // true fine residual. A norm-only exit cannot authorize reuse.
                verified_trial = cert_ok && (!h->cert_enclosure || enclosure_shown);
            }
            if (cert_ok && !norm_ok) ++h->cert_stop_count;
            // A12 three-way acceptance telemetry (certified solves only).
            if (h->cert_armed) {
                if (norm_ok && cert_ok) {
                    ++h->accept_both;
                } else if (norm_ok) {
                    ++h->accept_norm_only;
                } else if (cert_ok) {
                    ++h->accept_cert_only;
                } else {
                    ++h->accept_none;
                }
            }
            converged = norm_ok || cert_ok;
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

    int capped_iters = 0; // Jacobi iterations of a solve the hierarchy took over
    if (h->reused_coarse && fu_selective::retry(verified_trial, total_iters, h->coarse_iters)) {
        // No failed solution is exposed or recorded as a seed. Rebuild from the
        // original device matrix, clear previous-x reuse and retry exactly once.
        ++h->refresh_counts.retries;
        capped_iters = total_iters;
        h->has_prev_x = false;
        bool bad = false;
        int32_t newly_nonzero = 0;
        rc = h->refresh_galerkin_device_only(d_upper_values, extra_rebuild_ms_out, bad, newly_nonzero, false);
        if (rc != FU_GPU_AGMG_OK) return rc;
        refresh_kind_io = 3;
        if (bad) {
            double ms = 0.0;
            GPU_RETURN_IF_ERROR(rebuild_from_device_upper(h, d_upper_values, ms));
            extra_rebuild_ms_out += ms;
            refresh_kind_io = 0;
        }
        rc = run_krylov_device();
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    if (h->jacobi_only) {
        auto& c = h->jacobi_counts;
        ++c.solves;
        c.iters += static_cast<uint64_t>(total_iters);
        c.max_iters = std::max(c.max_iters, static_cast<uint64_t>(total_iters));
        if (!converged && !h->jacobi_uncapped) {
            ++c.fallbacks;
            capped_iters = total_iters;
            eff_tol = h->cfg.tol * tol_scale;
            target2 = eff_tol * eff_tol * b_norm2;
            h->cert_tol = cert_arm.tol;
            h->jacobi_only = false;
            rc = rebuild_from_device_upper(h, d_upper_values, extra_rebuild_ms_out);
            if (rc == FU_GPU_AGMG_OK) {
                h->jacobi_hold = h->jacobi_hold_len;
                h->jacobi_hold_len *= 2;
            } else {
                ++c.no_memory;
                (void)cudaGetLastError();
                h->jacobi_only = h->jacobi_uncapped = true;
                double again_ms = 0.0;
                rc = rebuild_from_device_upper(h, d_upper_values, again_ms);
                if (rc != FU_GPU_AGMG_OK) return rc;
                extra_rebuild_ms_out += again_ms;
            }
            refresh_kind_io = 0;
            rc = run_krylov_device();
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
    }

    // Adaptive fallback if frozen-P Galerkin or diagonal refresh failed to converge
    if (!h->jacobi_only && (refresh_kind_io == 3 || refresh_kind_io == 1) && !converged) {
        rc = rebuild_from_device_upper(h, d_upper_values, extra_rebuild_ms_out);
        if (rc != FU_GPU_AGMG_OK) return rc;
        refresh_kind_io = 0;
        rc = run_krylov_device();
        if (rc != FU_GPU_AGMG_OK) return rc;
    }

    if (h->selective && !h->reused_coarse && converged) h->coarse_iters = total_iters;
    h->last_iters = total_iters;
    h->note_next_check(total_iters);
    h->backoff.note_solve(total_iters);
    if (tol_scale <= 1.01) {
        h->last_full_iters = total_iters;
        if (!h->has_full_base_iters) {
            h->base_iters = total_iters;
            h->has_full_base_iters = true;
            h->has_base_iters = true;
        }
        if ((refresh_kind_io == 3 || refresh_kind_io == 1) &&
            total_iters > std::max(60, 2 * std::max(h->base_iters, 10))) {
            h->force_rebuild_next = true;
        }
    } else {
        if (!h->has_base_iters) {
            h->base_iters = std::max(total_iters, 10);
            h->has_base_iters = true;
        }
        if ((refresh_kind_io == 3 || refresh_kind_io == 1) &&
            total_iters > std::max(80, 3 * std::max(h->base_iters, 10))) {
            h->force_rebuild_next = true;
        }
    }

    if (d_sol_out && d_sol_out != h->d_x) {
        CUDA_TRY(&h->last_error, cudaMemcpyAsync(d_sol_out, h->d_x, static_cast<size_t>(n) * sizeof(double),
                                                 cudaMemcpyDeviceToDevice, h->stream));
    }

    h->has_prev_x = converged;
    if (converged) {
        h->pod_record(n);
        h->deflate_record(n, total_iters, ran_fcg, last_fcg_iters);
    }
    h->record_solve_stats(total_iters, extra_rebuild_ms_out, solve_ms_out);
    iters_out = total_iters + capped_iters;
    used_k_out = used_k ? 1 : 0;
    converged_out = converged;

    if (!converged) {
        double rel_res = std::sqrt(std::max(true_rr, 0.0)) / std::sqrt(b_norm2);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "GPU AGMG (VRAM-DW) did not converge in %d iterations (rel_res=%.3e > tol=%.3e)",
                      total_iters, rel_res, eff_tol);
        set_error(&h->last_error, buf);
        return FU_GPU_AGMG_ERR_NOT_CONVERGED;
    }
    return FU_GPU_AGMG_OK;
}

int32_t hierarchy_stats(const FuGpuAgmgHandle* h, FuGpuAgmgHierarchyStats* out) {
    if (!h || !out) {
        set_error(h ? const_cast<std::string*>(&h->last_error) : nullptr,
                  "hierarchy_stats: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    h->fill_hierarchy_stats(out);
    return FU_GPU_AGMG_OK;
}

} // namespace fu_agmg_internal
