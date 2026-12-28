// mode2_checks.h: the stability margin of an explicit cell, and the mean flow area of a face between two water levels.
//
// The operations and their order are those of `stable` in the proved Rattle crate `fjury` and `secant_area` in `fsecant`.
// This file is a hand translation, tested against their source (test_mode2.cu), not itself proved.
#pragma once
#ifdef __CUDACC__
#define FU_M2_HD __host__ __device__ __forceinline__
#else
#define FU_M2_HD inline
#endif

namespace fu_mode2 {
constexpr double LIMIT = 0x1p332, ROOM = 0x1p830, UNIT = 0x1p-50, HAIR = 0x1p-960;
FU_M2_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);  // never fused, so -fmad has no effect here
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_M2_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
FU_M2_HD bool within(double v, double limit) { return -limit <= v && v <= limit; }
FU_M2_HD double below(double z) { return add(z, -add(mul(z < 0.0 ? -z : z, UNIT), HAIR)); }
FU_M2_HD double add_below(double s, double a, double x) { return below(add(s, below(mul(a, x)))); }

// True only if sum(w) <= theta (1 + gamma) storage exactly, for the gamma of every explicit face of the cell.
// False means "not shown": step the cell implicitly. weight(k), gamma(k): the cell's explicit faces only.
template <class W, class G>
FU_M2_HD bool stable(int faces, const W& weight, const G& gamma, double storage, double theta) {
    if (!within(storage, LIMIT) || !within(theta, LIMIT)) return false;
    double under = 0.0, least = 1.0;
    for (int k = 0; k < faces; ++k) {
        const double w = weight(k), g = gamma(k);
        if (!within(w, LIMIT) || !within(g, LIMIT) || !(0.0 <= g)) return false;
        under = add_below(under, -1.0, w);
        if (!within(under, ROOM)) return false;
        if (g < least) least = g;
    }
    const double base = add_below(0.0, theta, storage);
    if (!within(base, LIMIT) || !(0.0 <= base)) return false;
    return -under <= add_below(base, base, least);
}

FU_M2_HD double rising(double low, double high, double k_low, double k_high, double a_low, double a_high, bool straight) {
    const double gap = add(high, -low);
    if (!(0.0 < gap)) return a_low;
    const double mean = straight ? mul(0.5, add(a_low, a_high)) : add(k_high, -k_low) / gap;
    return mean <= a_low ? a_low : a_high <= mean ? a_high : mean;
}
// (K(b) - K(a)) / (b - a), never outside the two areas, the same bits from either side of the face.
// straight: both levels are in one interval of the table. Needs an area that never falls as the water rises.
FU_M2_HD double secant_area(double a, double b, double k_a, double k_b, double area_a, double area_b, bool straight) {
    return b < a ? rising(b, a, k_b, k_a, area_b, area_a, straight) : rising(a, b, k_a, k_b, area_a, area_b, straight);
}
}  // namespace fu_mode2
