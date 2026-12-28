// donor_limiter.h: a volume limiter that can't leave a cell below zero, in rounded arithmetic.
//
// The operations and their order are those of `donor_factor` and `new_volume` in the proved Rattle crate `fdonor`.
// Proved there, for flows, volumes and dt from 0 to 2^300 and at most 2^20 faces per cell:
//   - the factor is from 0 to 1, and exactly 1.0 when the cell can afford all its outflows;
//   - the new volume is an ordinary number and not below 0;
//   - it is the exact balance up to (faces + 1) roundings of the volume held.
// Both cells of a face compute `exchange` from the same three numbers, so what one loses the other gains, bit for bit.
// This file is a hand translation, tested against the crate's source (test_donor.cu), not itself proved.
//
// Pass 1, each cell:  factor[i] = donor_factor(V[i], faces, out, dt)
// Pass 2, each cell:  V'[i] = new_volume(V[i], factor[i], faces, out, other, in, theirs, dt)
// out(k), in(k) are the one-way flows, both >= 0. With a donor limiter other(k) is 1.0 and theirs(k) the neighbour's
// factor. With one factor per face, min of the two cells, both are least(factor[i], factor[j]).
// Don't change the order of the faces of a cell between the passes, and don't fuse or reassociate: the test in pass 1
// is a promise about the very sum in pass 2.
#pragma once
#ifdef __CUDACC__
#define FU_DL_HD __host__ __device__ __forceinline__
#else
#define FU_DL_HD inline
#endif

namespace fu_donor {
constexpr double SHAVE = 1.0 - 0x1p-48, BACK = 1.0 - 0x1p-30;

FU_DL_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);  // never fused, so -fmad has no effect here
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_DL_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
FU_DL_HD double exchange(double flow, double factor, double dt) { return mul(dt, mul(factor, flow)); }
FU_DL_HD double least(double a, double b) { return b < a ? b : a; }

template <class Out>
FU_DL_HD double drawn(int faces, const Out& out, double factor, double dt) {
    double sum = 0.0;
    for (int k = 0; k < faces; ++k) sum = add(sum, exchange(out(k), factor, dt));
    return sum;
}
template <class Out>
FU_DL_HD double donor_factor(double volume, int faces, const Out& out, double dt) {
    const double all = drawn(faces, out, 1.0, dt);
    if (all <= volume) return 1.0;
    const double near = mul(volume / all, SHAVE);
    if (drawn(faces, out, near, dt) <= volume) return near;
    const double less = mul(near, BACK);
    if (drawn(faces, out, less, dt) <= volume) return less;
    return 0.0;
}
template <class Out, class Other, class In, class Theirs>
FU_DL_HD double new_volume(double volume, double mine, int faces, const Out& out, const Other& other, const In& in, const Theirs& theirs, double dt) {
    double held = volume, lost = 0.0;  // two sums that don't touch, so one loop gives the bits of the crate's two
    for (int k = 0; k < faces; ++k) {
        held = add(held, exchange(in(k), theirs(k), dt));
        lost = add(lost, exchange(out(k), least(mine, other(k)), dt));
    }
    return add(held, -lost);
}
}  // namespace fu_donor
