// edge_charge.h: does a cell's storage carry the charge of its explicit faces, sum w (1 + price / own) <= 4 (1 - margin) storage?
//
// The operations and their order are those of `charged` in the proved Rattle crate `fcharge`.
// This file is a hand translation, tested against its source (test_charge.cu), not itself proved.
#pragma once
#ifdef __CUDACC__
#define FU_EC_HD __host__ __device__ __forceinline__
#else
#define FU_EC_HD inline
#endif

namespace fu_charge {
constexpr double LIMIT = 0x1p332, ROOM = 0x1p830, UNIT = 0x1p-50, HAIR = 0x1p-960;
FU_EC_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);  // never fused, so -fmad has no effect here
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_EC_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
FU_EC_HD bool within(double v, double limit) { return -limit <= v && v <= limit; }
FU_EC_HD double below(double z) { return add(z, -add(mul(z < 0.0 ? -z : z, UNIT), HAIR)); }
FU_EC_HD double add_below(double s, double a, double x) { return below(add(s, below(mul(a, x)))); }

// True only if the bound holds exactly, and own > 0, storage > 0, 0 <= margin < 1, every weight >= 0 and every price > 0.
// False means "not shown": step the cell implicitly. weight(k), price(k): the cell's explicit faces, and the cells behind them.
// The whole-mesh theorem also needs what one cell can't see: both sides of a face use the same weight, and every cell passes.
template <class W, class P>
FU_EC_HD bool charged(int faces, const W& weight, const P& price, double own, double storage, double margin) {
    if (!within(own, LIMIT) || !within(storage, LIMIT) || !within(margin, LIMIT)) return false;
    if (!(0.0 < own) || !(0.0 < storage) || !(0.0 <= margin) || !(margin < 1.0)) return false;
    double under = 0.0;
    for (int k = 0; k < faces; ++k) {
        const double w = weight(k), p = price(k);
        if (!within(w, LIMIT) || !within(p, LIMIT) || !(0.0 <= w) || !(0.0 < p)) return false;
        const double half = add_below(under, -own, w);
        if (!within(half, ROOM)) return false;
        under = add_below(half, -p, w);
        if (!within(under, ROOM)) return false;
    }
    const double base = add_below(0.0, storage, own);
    if (!within(base, LIMIT)) return false;
    const double four = add_below(base, 3.0, base);
    if (!within(four, LIMIT)) return false;
    return -under <= add_below(four, -margin, four);
}
}  // namespace fu_charge
