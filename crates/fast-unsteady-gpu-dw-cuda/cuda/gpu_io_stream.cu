// MIT License - page-locked transfers and device-side envelopes. See gpu_io_stream.h.

#ifndef FU_GPU_IO_EXPORTS
#define FU_GPU_IO_EXPORTS
#endif
#include "gpu_io_stream.h"
#include "cuda_device_scope.h"

#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <new>

namespace {

thread_local char g_io_error[256] = "";

int32_t io_invalid(const char* message) {
    std::snprintf(g_io_error, sizeof(g_io_error), "%s", message);
    return GPU_IO_INVALID_ARG;
}

int32_t io_cuda(cudaError_t err, const char* what) {
    std::snprintf(g_io_error, sizeof(g_io_error), "%s: %s", what, cudaGetErrorString(err));
    return GPU_IO_CUDA;
}

#define IO_TRY(call)                                                  \
    do {                                                              \
        const cudaError_t io_err__ = (call);                          \
        if (io_err__ != cudaSuccess) return io_cuda(io_err__, #call); \
    } while (0)

constexpr int IO_BLOCK = 256;

int io_blocks(int64_t n) { return static_cast<int>((n + IO_BLOCK - 1) / IO_BLOCK); }

uint64_t aligned(uint64_t bytes) { return (bytes + (GPU_IO_ALIGN - 1)) / GPU_IO_ALIGN * GPU_IO_ALIGN; }

// The bytes of one field (below 2^34), or 0 when it is not a field a snapshot can take.
uint64_t field_bytes(const GpuIoField& f) {
    if (!f.source || f.count > static_cast<uint64_t>(INT_MAX)) return 0;
    switch (f.kind) {
        case GPU_IO_COPY_F64: return f.count * 8;
        case GPU_IO_COPY_F32:
        case GPU_IO_F64_TO_F32: return f.count * 4;
        default: return 0;
    }
}

__global__ void io_narrow(int n, const double* __restrict__ in, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(in[i]);
}

__global__ void io_envelope_cells(GpuEnvelopeF32 e, const double* __restrict__ wse,
                                  const double* __restrict__ reference, float days) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.num_cells) return;
    const double z = wse[i];
    const float value = static_cast<float>(z);
    if (value > e.max_wse[i]) {
        e.max_wse[i] = value;
        e.max_wse_days[i] = days;
        if (e.max_depth) {
            const float depth = value - e.cell_bed[i];
            e.max_depth[i] = depth > 0.0f ? depth : 0.0f;
        }
    }
    if (e.min_wse && value < e.min_wse[i]) {
        e.min_wse[i] = value;
        e.min_wse_days[i] = days;
    }
    if (e.max_error) {
        const double bed = static_cast<double>(e.cell_bed[i]);
        const double from = reference[i] > bed ? reference[i] : bed;
        const double error = fabs(z - from);
        if (error > e.max_error[i]) {
            e.max_error[i] = error;
            e.max_error_days[i] = days;
        }
    }
}

__global__ void io_envelope_faces(GpuEnvelopeF32 e, const double* __restrict__ velocity, float days) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= e.num_faces) return;
    const float value = static_cast<float>(velocity[f]);
    if (value != 0.0f) {
        if (!e.velocity_started[f]) {
            e.velocity_started[f] = 1;
        } else if (fabsf(value) > fabsf(e.max_velocity[f])) {
            e.max_velocity[f] = value;
            e.max_velocity_days[f] = days;
        }
    }
    if (e.min_velocity && !e.skip_min_velocity && fabsf(value) < fabsf(e.min_velocity[f])) {
        e.min_velocity[f] = value;
        e.min_velocity_days[f] = days;
    }
}

enum class SlotState : uint8_t { FREE, QUEUED, WAITING, WAITED };

struct Slot {
    char* host = nullptr;
    cudaEvent_t ready = nullptr;  // the fields are in the staging buffer
    cudaEvent_t begin = nullptr;  // the copy to the host starts
    cudaEvent_t done = nullptr;   // the copy to the host is complete
    uint64_t ticket = 0;
    uint64_t bytes = 0;
    SlotState state = SlotState::FREE;
};

}  // namespace

struct GpuIoRing {
    int32_t device = 0;
    uint64_t capacity = 0;
    char* staging = nullptr;  // device
    cudaStream_t io_stream = nullptr;
    Slot slots[GPU_IO_SLOTS];
    uint64_t next = 0;
    uint64_t snapshots = 0;
    uint64_t bytes = 0;
    double copy_ms = 0.0;
    std::mutex producer;  // one enqueue at a time, even across independent sessions
    std::mutex mutex;  // the slot marks and totals; never held across a wait
};

extern "C" {

FU_GPU_IO_API const char* gpu_io_last_error(void) { return g_io_error; }

FU_GPU_IO_API int32_t gpu_pinned_alloc(uint64_t bytes, void** out) {
    if (!out) return io_invalid("gpu_pinned_alloc: null output");
    *out = nullptr;
    if (bytes == 0 || bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return io_invalid("gpu_pinned_alloc: size is zero or out of range");
    }
    IO_TRY(cudaHostAlloc(out, static_cast<size_t>(bytes), cudaHostAllocPortable));
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_pinned_free(void* ptr) {
    if (ptr) IO_TRY(cudaFreeHost(ptr));
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_envelope_update_f64_to_f32(const GpuEnvelopeF32* envelope, const double* wse,
                                                     const double* reference, const double* velocity, float days,
                                                     void* stream) {
    if (!envelope || envelope->abi_version != FU_GPU_IO_ABI_VERSION) {
        return io_invalid("gpu_envelope_update_f64_to_f32: null envelope or another ABI version");
    }
    const GpuEnvelopeF32& e = *envelope;
    if (!std::isfinite(days) || e.num_cells < 0 || e.num_faces < 0) {
        return io_invalid("gpu_envelope_update_f64_to_f32: non-finite day or negative count");
    }
    const bool cells = e.max_wse != nullptr, faces = e.max_velocity != nullptr;
    if (cells != (e.num_cells > 0) || faces != (e.num_faces > 0) || (!cells && !faces)) {
        return io_invalid("gpu_envelope_update_f64_to_f32: counts disagree with the maxima given");
    }
    if (cells && (!wse || !e.max_wse_days || (e.min_wse != nullptr) != (e.min_wse_days != nullptr) ||
                  (e.max_error != nullptr) != (e.max_error_days != nullptr) || (e.max_error && !reference) ||
                  ((e.max_depth || e.max_error) && !e.cell_bed))) {
        return io_invalid("gpu_envelope_update_f64_to_f32: a cell array is missing");
    }
    if (!cells && (e.min_wse || e.max_depth || e.max_error)) {
        return io_invalid("gpu_envelope_update_f64_to_f32: the cell records need max_wse");
    }
    if (faces && (!velocity || !e.max_velocity_days || !e.velocity_started ||
                  (e.min_velocity != nullptr) != (e.min_velocity_days != nullptr))) {
        return io_invalid("gpu_envelope_update_f64_to_f32: a face array is missing");
    }
    if (!faces && e.min_velocity) {
        return io_invalid("gpu_envelope_update_f64_to_f32: the face records need max_velocity");
    }
    auto on = static_cast<cudaStream_t>(stream);
    if (cells) {
        io_envelope_cells<<<io_blocks(e.num_cells), IO_BLOCK, 0, on>>>(e, wse, reference, days);
        IO_TRY(cudaGetLastError());
    }
    if (faces) {
        io_envelope_faces<<<io_blocks(e.num_faces), IO_BLOCK, 0, on>>>(e, velocity, days);
        IO_TRY(cudaGetLastError());
    }
    return GPU_IO_OK;
}

FU_GPU_IO_API uint64_t gpu_io_snapshot_bytes(const GpuIoField* fields, int32_t count) {
    if (!fields || count <= 0) return 0;
    uint64_t total = 0;  // below 2^31 fields of 2^34 bytes: no overflow in 64 bits
    for (int32_t k = 0; k < count; ++k) {
        const uint64_t bytes = field_bytes(fields[k]);
        if (bytes == 0) return 0;
        total = aligned(total) + bytes;
    }
    return total;
}

FU_GPU_IO_API int32_t gpu_io_ring_device(const GpuIoRing* ring) { return ring ? ring->device : -1; }

FU_GPU_IO_API void gpu_io_ring_destroy(GpuIoRing* ring) {
    if (!ring) return;
    const DeviceScope device(ring->device);
    if (ring->io_stream) cudaStreamSynchronize(ring->io_stream);
    for (Slot& slot : ring->slots) {
        for (cudaEvent_t event : {slot.ready, slot.begin, slot.done}) {
            if (event) cudaEventDestroy(event);
        }
        if (slot.host) cudaFreeHost(slot.host);
    }
    if (ring->staging) cudaFree(ring->staging);
    if (ring->io_stream) cudaStreamDestroy(ring->io_stream);
    delete ring;
}

FU_GPU_IO_API int32_t gpu_io_ring_create(int32_t device, uint64_t capacity, GpuIoRing** out) {
    if (!out) return io_invalid("gpu_io_ring_create: null output");
    *out = nullptr;
    if (device < 0 || capacity == 0 || capacity > static_cast<uint64_t>(PTRDIFF_MAX) - GPU_IO_ALIGN) {
        return io_invalid("gpu_io_ring_create: bad device or size");
    }
    const DeviceScope selected(device);
    IO_TRY(selected.status());
    auto* ring = new (std::nothrow) GpuIoRing();
    if (!ring) return io_invalid("gpu_io_ring_create: out of host memory");
    ring->device = device;
    ring->capacity = aligned(capacity);
    const size_t bytes = static_cast<size_t>(ring->capacity);
    cudaError_t err = cudaStreamCreateWithFlags(&ring->io_stream, cudaStreamNonBlocking);
    if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void**>(&ring->staging), bytes);
    for (Slot& slot : ring->slots) {
        if (err == cudaSuccess) {
            err = cudaHostAlloc(reinterpret_cast<void**>(&slot.host), bytes, cudaHostAllocPortable);
        }
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming);
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&slot.begin, cudaEventDefault);
        // The writer thread sleeps on this one instead of spinning beside the solver.
        if (err == cudaSuccess) err = cudaEventCreateWithFlags(&slot.done, cudaEventBlockingSync);
    }
    if (err != cudaSuccess) {
        gpu_io_ring_destroy(ring);
        return io_cuda(err, "gpu_io_ring_create");
    }
    *out = ring;
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_stream_snapshot_async(GpuIoRing* ring, void* compute_stream, const GpuIoField* fields,
                                                int32_t count, uint64_t* ticket) {
    if (!ring || !ticket) return io_invalid("gpu_stream_snapshot_async: null ring or ticket");
    const uint64_t bytes = gpu_io_snapshot_bytes(fields, count);
    if (bytes == 0 || bytes > ring->capacity) {
        return io_invalid("gpu_stream_snapshot_async: invalid field, or more bytes than a buffer holds");
    }
    const DeviceScope device(ring->device);
    IO_TRY(device.status());
    std::lock_guard<std::mutex> producer(ring->producer);
    const uint64_t row = ring->next;
    Slot& slot = ring->slots[row % GPU_IO_SLOTS];
    {
        std::lock_guard<std::mutex> lock(ring->mutex);
        if (slot.state != SlotState::FREE) {
            io_invalid("gpu_stream_snapshot_async: the buffer of this row is not released");
            return GPU_IO_BUSY;
        }
    }
    auto compute = static_cast<cudaStream_t>(compute_stream);
    // The staging buffer is free once the previous row has left the device.
    if (row > 0) IO_TRY(cudaStreamWaitEvent(compute, ring->slots[(row - 1) % GPU_IO_SLOTS].done, 0));
    // A failed enqueue may leave either stream touching staging with no recorded
    // completion event. Drain both before the slot can be reused or destroyed.
    struct DrainOnError {
        cudaStream_t compute, io;
        bool armed = true;
        ~DrainOnError() {
            if (!armed) return;
            cudaStreamSynchronize(compute);
            cudaStreamSynchronize(io);
        }
    } drain{compute, ring->io_stream};
    uint64_t at = 0;
    for (int32_t k = 0; k < count; ++k) {
        const GpuIoField& f = fields[k];
        at = aligned(at);
        if (f.kind == GPU_IO_F64_TO_F32) {
            io_narrow<<<io_blocks(static_cast<int64_t>(f.count)), IO_BLOCK, 0, compute>>>(
                static_cast<int>(f.count), static_cast<const double*>(f.source),
                reinterpret_cast<float*>(ring->staging + at));
            IO_TRY(cudaGetLastError());
        } else {
            IO_TRY(cudaMemcpyAsync(ring->staging + at, f.source, static_cast<size_t>(field_bytes(f)),
                                   cudaMemcpyDeviceToDevice, compute));
        }
        at += field_bytes(f);
    }
    IO_TRY(cudaEventRecord(slot.ready, compute));
    IO_TRY(cudaStreamWaitEvent(ring->io_stream, slot.ready, 0));
    IO_TRY(cudaEventRecord(slot.begin, ring->io_stream));
    IO_TRY(cudaMemcpyAsync(slot.host, ring->staging, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost,
                           ring->io_stream));
    IO_TRY(cudaEventRecord(slot.done, ring->io_stream));
    {
        std::lock_guard<std::mutex> lock(ring->mutex);
        slot.ticket = row;
        slot.bytes = bytes;
        slot.state = SlotState::QUEUED;
        drain.armed = false;
    }
    ring->next = row + 1;
    *ticket = row;
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_io_ring_wait(GpuIoRing* ring, uint64_t ticket, const void** data, uint64_t* bytes) {
    if (!ring || !data || !bytes) return io_invalid("gpu_io_ring_wait: null argument");
    *data = nullptr;
    *bytes = 0;
    Slot& slot = ring->slots[ticket % GPU_IO_SLOTS];
    {
        std::lock_guard<std::mutex> lock(ring->mutex);
        if (slot.state != SlotState::QUEUED || slot.ticket != ticket)
            return io_invalid("gpu_io_ring_wait: row absent or already claimed");
        slot.state = SlotState::WAITING;
    }
    // No other waiter can claim the buffer while we sleep without the mutex.
    const DeviceScope device(ring->device);
    cudaError_t err = device.status();
    if (err == cudaSuccess) err = cudaEventSynchronize(slot.done);
    float ms = 0.0f;
    if (err == cudaSuccess) err = cudaEventElapsedTime(&ms, slot.begin, slot.done);
    std::lock_guard<std::mutex> lock(ring->mutex);
    if (err != cudaSuccess) {
        slot.state = SlotState::QUEUED;
        return io_cuda(err, "gpu_io_ring_wait");
    }
    slot.state = SlotState::WAITED;
    ring->snapshots += 1;
    ring->bytes += slot.bytes;
    ring->copy_ms += static_cast<double>(ms);
    *data = slot.host;
    *bytes = slot.bytes;
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_io_ring_release(GpuIoRing* ring, uint64_t ticket) {
    if (!ring) return io_invalid("gpu_io_ring_release: null ring");
    std::lock_guard<std::mutex> lock(ring->mutex);
    Slot& slot = ring->slots[ticket % GPU_IO_SLOTS];
    if (slot.state != SlotState::WAITED || slot.ticket != ticket) {
        return io_invalid("gpu_io_ring_release: no such row, or it was not waited for");
    }
    slot.state = SlotState::FREE;
    return GPU_IO_OK;
}

FU_GPU_IO_API int32_t gpu_io_ring_stats(GpuIoRing* ring, GpuIoRingStats* out) {
    if (!ring || !out) return io_invalid("gpu_io_ring_stats: null argument");
    std::lock_guard<std::mutex> lock(ring->mutex);
    *out = {ring->snapshots, ring->bytes, ring->copy_ms, GPU_IO_SLOTS * ring->capacity, ring->capacity};
    return GPU_IO_OK;
}

}  // extern "C"
