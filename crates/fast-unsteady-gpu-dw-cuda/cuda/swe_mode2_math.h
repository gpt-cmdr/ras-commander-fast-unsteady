// swe_mode2_math.h: the arithmetic shared by the two Mode 2 units, swe_mode2_engine.cu (one step for
// every cell) and swe_mode2_lts.cu (local steps). Only these two include it.
//
// The same operations, in the same order, as crates/fast-unsteady-swe-mode2/src/kernels.rs: when you
// change an expression here, change it there too.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define M2_CUDA 1
#define M2_HD __host__ __device__ __forceinline__
#else
#define M2_CUDA 0
#define M2_HD inline
#endif

// Rattle-proved, verbatim (mode2_proved/SHA256SUMS).
#include "mode2_proved/donor_limiter.h"
#include "mode2_proved/face_table.h"

namespace fu_m2_engine {

// ---------------------------------------------------------------------------------------------
// Arithmetic that cannot be contracted.
// ---------------------------------------------------------------------------------------------
M2_HD double m2_add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
M2_HD double m2_mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
M2_HD double m2_div(double a, double b) {
#ifdef __CUDA_ARCH__
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
M2_HD double m2_sqrt(double a) {
#ifdef __CUDA_ARCH__
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
M2_HD uint64_t m2_bits(double x) {
#ifdef __CUDA_ARCH__
    return (uint64_t)__double_as_longlong(x);
#else
    uint64_t b;
    std::memcpy(&b, &x, 8);
    return b;
#endif
}
M2_HD double m2_from_bits(uint64_t b) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)b);
#else
    double x;
    std::memcpy(&x, &b, 8);
    return x;
#endif
}

// A double whose operators are the calls above. Expressions written with it read like the Rust
// ones and keep their order; a plain `double` never meets another in a product followed by a sum.
struct D {
    double v;
    M2_HD D() : v(0.0) {}
    M2_HD D(double x) : v(x) {}
};
M2_HD D operator+(D a, D b) { return D(m2_add(a.v, b.v)); }
M2_HD D operator-(D a, D b) { return D(m2_add(a.v, -b.v)); }
M2_HD D operator-(D a) { return D(-a.v); }
M2_HD D operator*(D a, D b) { return D(m2_mul(a.v, b.v)); }
M2_HD D operator/(D a, D b) { return D(m2_div(a.v, b.v)); }
M2_HD bool operator<(D a, D b) { return a.v < b.v; }
M2_HD bool operator>(D a, D b) { return a.v > b.v; }
M2_HD bool operator<=(D a, D b) { return a.v <= b.v; }
M2_HD bool operator>=(D a, D b) { return a.v >= b.v; }
M2_HD bool operator==(D a, D b) { return a.v == b.v; }
M2_HD D dsqrt(D a) { return D(m2_sqrt(a.v)); }

constexpr double RMIN = 1.0e-6;

// ---------------------------------------------------------------------------------------------
// Pieces of the kernels (kernels.rs: cbrt_det, cell_inverse, face_friction, bed_limited).
// ---------------------------------------------------------------------------------------------
M2_HD D cbrt_det(D x) {
    const uint32_t hi = (uint32_t)(m2_bits(x.v) >> 32);
    D t = m2_from_bits(((uint64_t)(hi / 3u + 715094163u)) << 32);
    for (int it = 0; it < 4; ++it) {
        const D t3 = t * t * t;
        t = t * (t3 + (x + x)) / ((t3 + t3) + x);
    }
    return t;
}

struct Inv {
    D eta, slope;
};
M2_HD Inv cell_inverse(const float* z, const float* v, int n, D surf, D vol) {
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int m = lo + (hi - lo) / 2;
        if ((double)v[m] <= vol.v) lo = m;
        else hi = m;
    }
    const D zk = (double)z[lo], vk = (double)v[lo];
    if (lo + 1 == n) return {zk + (vol - vk) / surf, surf};
    const D dz = D((double)z[lo + 1]) - zk;
    const D dv = D((double)v[lo + 1]) - vk;
    return {zk + (vol - vk) * dz / dv, dv / dz};
}

struct Fwd {
    D vol, slope;
};
// Volume and storage slope of a cell at a stage (kernels.rs: cell_forward).
M2_HD Fwd cell_forward(const float* z, const float* v, int n, D surf, D eta) {
    if (!((double)z[0] < eta.v)) return {D(0.0), cell_inverse(z, v, n, surf, D(0.0)).slope};
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int m = lo + (hi - lo) / 2;
        if ((double)z[m] <= eta.v) lo = m;
        else hi = m;
    }
    const D zk = (double)z[lo], vk = (double)v[lo];
    if (lo + 1 == n) return {vk + (eta - zk) * surf, surf};
    const D slope = (D((double)v[lo + 1]) - vk) / (D((double)z[lo + 1]) - zk);
    return {vk + (eta - zk) * slope, slope};
}

// fu_face::look with the interval it found (-1 below the first row, n - 1 at or above the last).
// The arithmetic is the proved `inside` and `above`; like `look`, the search is not proved.
struct Look {
    D area, k;
    int interval;
};
M2_HD Look m2_look(const float* z, const float* a, const double* k, int n, D width, D eta) {
    if (!((double)z[0] <= eta.v)) return {D(0.0), D(0.0), -1};
    if ((double)z[n - 1] <= eta.v) {
        const fu_face::Pair p = fu_face::above(z[n - 1], a[n - 1], k[n - 1], width.v, eta.v);
        return {D(p.area), D(p.k), n - 1};
    }
    int i = 0, end = n - 1;
    while (end - i > 1) {
        const int m = i + (end - i) / 2;
        if ((double)z[m] <= eta.v) i = m;
        else end = m;
    }
    const fu_face::Pair p = fu_face::inside(z[i], z[i + 1], a[i], a[i + 1], k[i], eta.v);
    return {D(p.area), D(p.k), i};
}

struct Fric {
    D rad, nn;
};
M2_HD Fric face_friction(const float* z, const float* a, const float* r, const float* nn, int n, D eta, Look at) {
    if (at.interval < 0) return {D((double)r[0]), D((double)nn[0])};
    const int i = at.interval;
    if (i + 1 == n) {
        const D lr = (double)r[i];
        const D rad = lr > 0.0 ? lr * at.area / D((double)a[i]) : eta - D((double)z[i]);
        return {rad, D((double)nn[i])};
    }
    const D zi = (double)z[i], ri = (double)r[i], ni = (double)nn[i];
    const D t = (eta - zi) / (D((double)z[i + 1]) - zi);
    return {ri + t * (D((double)r[i + 1]) - ri), ni + t * (D((double)nn[i + 1]) - ni)};
}

M2_HD D bed_limited(D ea, D eb, D bed_a, D bed_b, D crest) {
    const bool a_high = ea >= eb;
    const D upper = a_high ? ea : eb, lower = a_high ? eb : ea;
    const D bed_hi = a_high ? bed_a : bed_b, bed_lo = a_high ? bed_b : bed_a;
    const D bd = bed_hi - bed_lo;
    const D depth = upper - bed_hi;
    const D tr = bd + bd;
    if (bd <= 0.0 || upper <= crest || depth >= tr) return upper;
    const D base = crest < lower ? lower : crest;
    const D bdep = base - bed_hi;
    const D limited = base + (depth * depth - bdep * bdep) / tr;
    const D interp = depth > bd ? ((tr - depth) * limited + (depth - bd) * upper) / bd : limited;
    return interp < upper ? interp : upper;
}

}  // namespace fu_m2_engine
