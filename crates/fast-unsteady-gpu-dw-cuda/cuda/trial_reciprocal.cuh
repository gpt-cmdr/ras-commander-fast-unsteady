// An ordinary CUDA FP64 divide lowers to a sequence containing DFMA even
// with -fmad=false. For trial arithmetic only, refine the hardware reciprocal
// seed with separate round-to-nearest products and differences. Never used by
// the FP64 operator, residual, enclosure or fallback.
#pragma once
__device__ inline double trial_reciprocal(double x) {
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y *= 2.0 - x * y;
    y *= 2.0 - x * y;
    return y;
}
