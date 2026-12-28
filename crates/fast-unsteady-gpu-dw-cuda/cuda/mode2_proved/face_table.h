// face_table.h: the flow area of a face and its integral over the water level, from the face's table.
//
// The operations and their order are those of `knot`, `inside` and `above` in the proved Rattle crate `fktab`.
// This file is a hand translation, tested against their source (test_ktab.cu), not itself proved. Nor is `look`, which finds the interval.
#pragma once
#ifdef __CUDACC__
#define FU_FT_HD __host__ __device__ __forceinline__
#else
#define FU_FT_HD inline
#endif

namespace fu_face {
FU_FT_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);  // never fused, so -fmad has no effect here
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_FT_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
struct Pair { double area, k; };
FU_FT_HD double under(double k, double a0, double a, double x) { return add(k, mul(mul(0.5, add(a0, a)), x)); }
// K at the upper row of an interval. A table starts with K = 0.
FU_FT_HD double knot(double z0, double z1, double a0, double a1, double k0) { return under(k0, a0, a1, add(z1, -z0)); }
// z0 <= eta <= z1, a0 <= a1
FU_FT_HD Pair inside(double z0, double z1, double a0, double a1, double k0, double eta) {
    const double gap = add(z1, -z0), x = add(eta, -z0);
    const double line = 0.0 < gap ? add(a0, mul(x / gap, add(a1, -a0))) : a0, a = line < a1 ? line : a1;
    return {a, under(k0, a0, a, x)};
}
// eta >= z, above the last row
FU_FT_HD Pair above(double z, double a, double k, double width, double eta) {
    const double x = add(eta, -z), top = add(a, mul(width, x));
    return {top, under(k, a, top, x)};
}
// The whole table of n rows: nothing below the first row.
FU_FT_HD Pair look(const float* z, const float* a, const double* k, int n, double width, double eta) {
    if (!(z[0] <= eta)) return {0.0, 0.0};
    if (z[n - 1] <= eta) return above(z[n - 1], a[n - 1], k[n - 1], width, eta);
    int i = 0, end = n - 1;  // z[i] <= eta < z[end]
    while (end - i > 1) { const int m = i + (end - i) / 2; if (z[m] <= eta) i = m; else end = m; }
    return inside(z[i], z[i + 1], a[i], a[i + 1], k[i], eta);
}
}  // namespace fu_face
