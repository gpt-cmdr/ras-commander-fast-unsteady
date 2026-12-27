// MIT License. All-cell water balance of an accepted step, reduced on the device.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace fu_step {

struct Terms {
    double storage_change, inward, outward, storage;
    __device__ void add(const Terms& v) {
        storage_change += v.storage_change;
        inward += v.inward;
        outward += v.outward;
        storage += v.storage;
    }
    __device__ void source(double v) {
        if (v >= 0) inward += v;
        else outward -= v;
    }
};

/// Totals since the audit was switched on, ft^3. `storage` is the water after the last step.
struct Balance {
    unsigned arrived;
    unsigned long long steps;
    double storage, last, cumulative, worst;
};

inline int blocks(int n) { return (n + 255) / 256; }

static __device__ Terms reduce(Terms v) {
    __shared__ Terms sh[256];
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) sh[t].add(sh[t + d]);
        __syncthreads();
    }
    return sh[0];
}

// One launch per accepted step, after the stage update, over every physical cell: dry and inactive
// cells included, no tolerance. Only the last block reduces the partials, in index order; the
// counter elects a block, never the summation order. Each session owns its buffers.
template<class Model>
__global__ void audit(Model model, int n, const double* before, const double* after,
                      Terms* partial, Balance* state) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Terms v{};
    if (i < n) {
        v.storage = model.volume(i, after[i]);
        v.storage_change = v.storage - model.volume(i, before[i]);
        v.source(model.source(i));
    }
    for (int j = i; j < model.count; j += gridDim.x * blockDim.x)
        v.source(-model.outflow(j));
    const Terms block = reduce(v);
    __shared__ bool last;
    if (!threadIdx.x) {
        // Volatile loads/stores bypass non-coherent L1 on pre-Ampere GPUs.
        volatile Terms& p = partial[blockIdx.x];
        p.storage_change = block.storage_change;
        p.inward = block.inward;
        p.outward = block.outward;
        p.storage = block.storage;
        __threadfence();
        last = atomicInc(&state->arrived, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    Terms sum{};
    for (int j = threadIdx.x; j < gridDim.x; j += blockDim.x) {
        const volatile Terms& p = partial[j];
        sum.add({p.storage_change, p.inward, p.outward, p.storage});
    }
    const Terms total = reduce(sum);
    if (!threadIdx.x) {
        state->steps += 1;
        state->storage = total.storage;
        state->last = (total.storage_change + total.outward) - total.inward;
        state->cumulative += state->last;
        state->worst = fmax(state->worst, fabs(state->last));
    }
}

} // namespace fu_step
