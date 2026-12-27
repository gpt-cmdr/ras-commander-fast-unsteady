// MIT License
#pragma once

#include "device_scope.h"
#include <cuda_runtime.h>

// The handle's device is current from here to the end of the entry point, whichever device the
// calling thread worked on before, and the caller's device is current again afterwards.
struct CudaDeviceApi {
    using Error = cudaError_t;
    static constexpr cudaError_t Ok = cudaSuccess;
    static cudaError_t get(int* device) { return cudaGetDevice(device); }
    static cudaError_t set(int device) { return cudaSetDevice(device); }
};
using DeviceScope = BasicDeviceScope<CudaDeviceApi>;
