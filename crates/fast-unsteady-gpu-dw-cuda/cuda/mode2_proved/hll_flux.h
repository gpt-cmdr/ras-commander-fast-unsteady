// hll_flux.h: the flow through a face between two cells, as what leaves each of them (Harten, Lax and van Leer).
//
// The operations and their order are those of `slowest`, `outflow` and `net` in the proved Rattle crate `fhll`.
// This file is a hand translation, tested against their source (test_flux.cu), not itself proved.
#pragma once
#ifdef __CUDACC__
#define FU_HLL_HD __host__ __device__ __forceinline__
#else
#define FU_HLL_HD inline
#endif

namespace fu_hll {
constexpr double STILL = 0x1p-100;
FU_HLL_HD double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);  // never fused, so -fmad has no effect here
#else
    return a + b;  // build host code with -ffp-contract=off
#endif
}
FU_HLL_HD double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
// The slower backward wave, speed - wave on either side; wave >= 0. Speeds and waves up to 2^39.
FU_HLL_HD double slowest(double speed_a, double wave_a, double speed_b, double wave_b) {
    const double a = add(speed_a, -wave_a), b = add(speed_b, -wave_b);
    return b < a ? b : a;
}
// What leaves a cell: from 0 to 2^300. speed, back and front count away from the cell, up to 2^40; back <= speed. Area from 0 to 2^100.
FU_HLL_HD double outflow(double area, double speed, double back, double front) {
    const double ahead = 0.0 < front ? front : 0.0, behind = back < 0.0 ? -back : 0.0, spread = add(ahead, behind);
    if (!(STILL < spread)) return 0.0;
    return mul(area, mul(ahead, add(speed, behind)) / spread);
}
struct Face { double from_left, from_right; };
// The flow to the right; its size is what donor_factor takes, for the cell it leaves.
FU_HLL_HD double net(double from_left, double from_right) { return add(from_left, -from_right); }
// Wave speeds of Davis. For a dry side, or another estimate, call `outflow` with other waves: back <= u_left, u_right <= front.
FU_HLL_HD Face face(double area_l, double u_l, double wave_l, double area_r, double u_r, double wave_r) {
    const double back = slowest(u_l, wave_l, u_r, wave_r), front = -slowest(-u_r, wave_r, -u_l, wave_l);
    return {outflow(area_l, u_l, back, front), outflow(area_r, -u_r, -front, -back)};
}
}  // namespace fu_hll
