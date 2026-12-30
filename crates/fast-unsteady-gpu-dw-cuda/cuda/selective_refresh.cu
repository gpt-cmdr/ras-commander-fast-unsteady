// Separate translation unit so the drift comparison uses -fmad=false without
// changing the arithmetic of the established DW and AMG kernels.
#include "agmg_internal.h"
#include <cfloat>
#include "trial_reciprocal.cuh"

namespace {
// One independent reduction per block. All candidates are nonnegative, so
// integer max preserves their ordering. A new coupling always forces refresh.
__global__ void k_upper_drift(int n, const double* saved, const double* current,
                              unsigned long long* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d = 0.0;
    if (i < n) {
        double a = saved[i], b = current[i];
        if (!isfinite(a) || !isfinite(b)) d = DBL_MAX;
        else if (a != b) {
            double delta = b > a ? __dsub_ru(b, a) : __dsub_ru(a, b);
            // Prove that the reciprocal bounds 1/|a| from above. A zero,
            // subnormal or an unproved bound forces a full refresh.
            double x = fabs(a);
            double inv = __dmul_ru(trial_reciprocal(x), 1.0 + 8.0 * DBL_EPSILON);
            d = x >= DBL_MIN && isfinite(inv) && __dmul_rd(x, inv) >= 1.0
                    ? __dmul_ru(delta, inv) : DBL_MAX;
        }
    }
    __shared__ double max_d[256];
    int t = threadIdx.x;
    max_d[t] = d;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (t < k) max_d[t] = fmax(max_d[t], max_d[t + k]);
        __syncthreads();
    }
    if (!t) atomicMax(result, static_cast<unsigned long long>(__double_as_longlong(max_d[0])));
}
}

cudaError_t fu_agmg_internal::upper_drift(int n, const double* saved, const double* current,
                                          double* result, cudaStream_t stream) {
    auto rc = cudaMemsetAsync(result, 0, sizeof(double), stream);
    if (rc != cudaSuccess) return rc;
    k_upper_drift<<<(n - 1) / 256 + 1, 256, 0, stream>>>(
        n, saved, current, reinterpret_cast<unsigned long long*>(result));
    return cudaPeekAtLastError();
}
