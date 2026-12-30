// Exercise the actual burst and certificate kernels without a CUDA device.
// One simulated thread per block, a tiny symmetric strip and outward-padded
// arithmetic. This tests control flow, not GPU rounding or block scheduling.
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "selective_refresh.h"

namespace {
using std::isfinite;
constexpr int BLOCK = 1;
struct Lane { int x; } threadIdx{}, blockIdx{};
#define __global__
#define __device__
#define __shared__
void __syncthreads() {}
int __syncthreads_or(int live) { return live; }
int atomicAdd(int* counter, int n) { int old = *counter; *counter += n; return old; }
// A simulated 1-thread block has no peer lanes contributing to its sum.
double __shfl_down_sync(unsigned, double, int) { return 0.0; }
void atomicExch(int* dst, int v) { *dst = v; }
double __longlong_as_double(long long) { return INFINITY; }
double __dadd_ru(double x, double y) { return std::nextafter(x + y, INFINITY); }
double __dadd_rd(double x, double y) { return std::nextafter(x + y, -INFINITY); }
double __dsub_ru(double x, double y) { return __dadd_ru(x, -y); }
double __dsub_rd(double x, double y) { return __dadd_rd(x, -y); }
double __dmul_ru(double x, double y) { return std::nextafter(x * y, INFINITY); }
double __dmul_rd(double x, double y) { return std::nextafter(x * y, -INFINITY); }
double __ddiv_ru(double x, double y) { return std::nextafter(x / y, INFINITY); }
double __drcp_ru(double x) { return __ddiv_ru(1.0, x); }
double trial_reciprocal(double x) { return 1.0 / x; }

struct SweList { const int* ids = nullptr; int size = 3; int index() const { return blockIdx.x; } };
struct Mesh {
    int P = 3;
    int upper_row_ptr[4]{0,2,4,5}, upper_col[5]{0,1,1,2,2};
    int lower_ptr[4]{0,0,1,2}, lower_slot[2]{1,3}, lower_row[2]{0,1};
};
struct Pressure {
    Mesh m;
    double* diag;
    double* hyd;
    double* rhs;
    double* inv;
    uint8_t* cand;
    bool active(int) const { return true; }
    double edge(int, int) const { return -0.25; }
    template<class F> void neighbours(int i, F fn) const {
        if (i < 2) fn(i+1, -0.25);
        if (i > 0) fn(i-1, -0.25);
    }
};

#include "swe_jacobi.cuh"
#include "swe_jacobi_f32.cuh"

struct Trial {
    double diag[3]{1.0, 1.5, 1.0}, hyd[3]{0.25, 0.5, 0.25}, rhs[3]{1.0, -0.1, 0.25}, inv[3]{2, 2, 2};
    uint8_t cand[3]{}, sliver[3]{};
    Pressure a{Mesh{}, diag, hyd, rhs, inv, cand};
    int packed[3]{};
    double vectors[8][3]{};
    float work[5][3]{}, off[5]{};
    CgSums sums[3]{};
    CgControl ctl{};
    Cg g{vectors[0], vectors[1], vectors[2], vectors[3], vectors[4], vectors[5], vectors[6], vectors[7], sliver, sums, &ctl, nullptr};
    IrCg f{work[0], work[1], work[2], work[3], work[4], off};

    template<class F> void rows(F fn) {
        for (blockIdx.x = 0; blockIdx.x < 3; ++blockIdx.x) fn();
        blockIdx.x = 0;
    }
    void run(bool first, int cap = 12) {
        const int tiles = ctl.tiles;
        ctl = {};
        if (first) {
            rows([&] { k_cg_start(a, {}, g); });
            rows([&] { k_spmv_dots<false, true>(a, g, g.packed, 0.965 * 0.965); });
            assert(!ctl.rejected);
        } else {
            ctl.tiles = tiles;
        }
        rows([&] { k_ir_start(a, {}, g, f, first); });
        for (int k = 0; k <= cap && !ctl.status; ++k) {
            rows([&] { k_ir_dots(a, g, f, g.packed); });
            k_ir_reduce(g, 3, cap);
            rows([&] { k_ir_update(a, {}, g, f); });
        }
        if (ctl.status != 1) return;
        rows([&] { k_ir_accumulate(a, {}, g, f); });
        Pressure verify = a;
        verify.inv = g.w;
        rows([&] { k_true_residual(verify, {}, g); });
        rows([&] { k_spmv_dots<true>(verify, g, g.packed); });
        k_cg_reduce<true>(g, 3, 1e-11, cap);
    }
};
} // namespace

int main() {
    Trial t;
    const int cells[] = {1, 2};
    assert(t.f.index({cells, 2}, t.g) == 1);
    blockIdx.x = 1;
    assert(t.f.index({cells, 2}, t.g) == 2 && t.f.id(nullptr, 1) == 1);
    blockIdx.x = 2;
    assert(t.f.index({cells, 2}, t.g) == -1);
    blockIdx.x = 0;
    t.run(true);
    assert(t.ctl.status == -1 && !t.ctl.bad); // the first float correction cannot pass
    t.run(false);
    assert(t.ctl.status == 2);
    for (int i = 0; i < 3; ++i) {
        double r = t.rhs[i] - t.diag[i] * t.g.x[i];
        t.a.neighbours(i, [&](int j, double c) { r -= c * t.g.x[j]; });
        assert(std::abs(r) < 1e-11 && t.inv[i] == 2);
    }
    Trial packed;
    packed.g.packed = packed.packed;
    packed.run(true);
    assert(packed.ctl.tiles == 3);
    std::swap(packed.packed[0], packed.packed[2]);
    packed.run(false);
    assert(packed.ctl.status == 2 && packed.ctl.tiles == 3);
    for (int i = 0; i < 3; ++i) assert(t.g.x[i] == packed.g.x[i]);

    // A rejected walk stops before any correction. A borderline provisional
    // bound repeats the current iteration with exact division.
    Trial guard;
    guard.rows([&] { k_cg_start(guard.a, {}, guard.g); });
    guard.rows([&] { k_spmv_dots<false, true>(guard.a, guard.g, nullptr, 0.0); });
    k_cg_reduce<false>(guard.g, 3, 1e-10, 8);
    assert(guard.ctl.rejected && guard.ctl.status == -1 && !guard.ctl.steps);
    guard.ctl = {};
    guard.sums[0] = {1.0, 1.0, 1.0, 0.0};
    guard.sums[1] = guard.sums[2] = {};
    k_cg_reduce<false>(guard.g, 3, 1.0, 8);
    assert(guard.ctl.status == CgControl::retry_exact && !guard.ctl.steps);
    guard.g.inv_sc = nullptr;
    guard.ctl.status = 0;
    k_cg_reduce<false>(guard.g, 3, 1.0, 8);
    assert(!guard.ctl.status && guard.ctl.steps == 1);
    t.run(true, 1);
    assert(t.ctl.status == -1 && t.ctl.bad == IR_CAP);
    t.rows([&] { k_cg_start(t.a, {}, t.g); });
    assert(t.g.x[0] == 0 && t.g.r[0] == 1);
    for (double v : {1e-48, 1e60, std::numeric_limits<double>::infinity()}) {
        Trial bad;
        bad.rhs[0] = v;
        bad.run(true);
        assert(bad.ctl.status == -1 && bad.ctl.bad == IR_RANGE);
    }
    Trial sliver;
    sliver.cand[0] = 1;
    sliver.hyd[0] = sliver.diag[0];
    sliver.run(true);
    assert(sliver.ctl.bad == IR_RANGE);
    assert(fu_selective::reuse(0.0) && fu_selective::reuse(0.000999));
    assert(!fu_selective::reuse(0.001) && !fu_selective::reuse(NAN));
    assert(!fu_selective::retry(true, 12, 8));
    assert(fu_selective::retry(true, 13, 8) && fu_selective::retry(false, 1, 8));
    std::puts("PASS: packed tiles, walk gate, retry_exact, two-pass IR, true residual, private bounds, restart, cap, range, sliver, selective policy");
}
