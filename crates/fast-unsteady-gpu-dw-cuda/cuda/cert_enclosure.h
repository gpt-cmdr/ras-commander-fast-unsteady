// MIT License. cert_enclosure.h: does x lie within tol of EVERY exact solution of A y = rhs, in every cell?
//
// The operations are those of `certify`, a program proved in IEEE binary64, rounding included, with Rattle
// (crate `fcert`; the statement is `IsNear`). `row_sums` and `one` are its loop over the rows and `cell_ok` its loop
// over the cells. __dadd_rn/__dmul_rn are never fused, so -fmad has no effect here. The proof covers `certify`; this
// file is a hand translation, compared with it bit for bit in tests, and is not itself proved.
//
// It assumes nothing about how A, x or the bounds came about: not the margins, the assembly, the slivers, or r.
// "No" means only "not shown": keep iterating or use the usual path. "Yes" is the certificate.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define FU_HD __host__ __device__ __forceinline__
#else
#define FU_HD inline
#endif

namespace fu_enclosure {
constexpr double LIMIT = 0x1p332, ROOM = 0x1p830, UNIT = 0x1p-50, HAIR = 0x1p-960;

FU_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
FU_HD bool within(double v, double limit) { return -limit <= v && v <= limit; }
FU_HD double below(double z) {
    const double size = z < 0.0 ? -z : z;
    return add(z, -add(mul(size, UNIT), HAIR));
}
FU_HD double add_below(double s, double a, double x) { return below(add(s, below(mul(a, x)))); }

// The half width to try in cell j. The check is sound for any value; this one is chosen to pass: `base` off the
// slivers; on them also |r_j|/A_jj, and a few roundings of the row's sums (about A_jj |x_j|), for which the
// row sum of a dry cell leaves no room.
FU_HD double width(double base, bool sliver, double r, double diag, double x) {
    if (!sliver) return base;
    const double lift = (r < 0.0 ? -r : r) / diag, room = mul(x < 0.0 ? -x : x, 0x1p-44);
    return add(add(mul(base, 1.0 + 1e-12), lift), room);
}
FU_HD bool cell_ok(double rhs, double x, double lo, double hi, double tol) {
    return within(rhs, LIMIT) && within(x, LIMIT) && within(lo, LIMIT) && within(hi, LIMIT) && lo < hi &&
           hi <= add_below(add_below(0.0, 1.0, tol), 1.0, x) && -lo <= add_below(add_below(0.0, 1.0, tol), -1.0, x);
}
// At most (A hi)_k and at most -(A lo)_k; false if an entry can't be used.
// lo_hi(j, lo, hi) has to give the same pair wherever cell j is used.
template <class LoHi>
FU_HD bool row_sums(int k, int n, const int32_t* row, const int32_t* col, const double* val, const LoHi& lo_hi, double& over, double& under) {
    over = 0.0;
    under = 0.0;
    for (int p = row[k]; p < row[k + 1]; ++p) {
        const int j = col[p];
        const double a = val[p];
        if (j < 0 || j >= n || !within(a, LIMIT) || (j != k && !(a <= 0.0))) return false;
        double lo, hi;
        lo_hi(j, lo, hi);
        over = add_below(over, a, hi);
        under = add_below(under, a, -lo);
        if (!within(over, ROOM) || !within(under, ROOM)) return false;
    }
    return true;
}
struct Bounds {
    const double *x, *r, *diag;
    const uint8_t* sliver;  // may be null
    double base;
    FU_HD void operator()(int j, double& lo, double& hi) const {
        const double b = width(base, sliver && sliver[j], r[j], diag[j], x[j]);
        lo = add(x[j], -b);
        hi = add(x[j], b);
    }
};
FU_HD bool one(int k, int n, const int32_t* row, const int32_t* col, const double* val, const double* rhs, double tol, const Bounds& b) {
    double lo, hi, over, under;
    b(k, lo, hi);
    return within(tol, LIMIT) && cell_ok(rhs[k], b.x[k], lo, hi, tol) && row_sums(k, n, row, col, val, b, over, under) &&
           rhs[k] < over && -rhs[k] < under;
}
}  // namespace fu_enclosure
