// Tests of gpu_io_stream.cu on a device. The file is compiled in, as an engine library of its own
// (`swe_mode2_lts.cu`) would do it. Exit code 0 when every check passes, 77 without a device.

#include "gpu_io_stream.cu"

#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::printf("FAILED %s:%d: %s (%s)\n", __FILE__, __LINE__, #condition, gpu_io_last_error()); \
            ++failures;                                                                        \
        }                                                                                      \
    } while (0)

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <typename T>
struct Device {
    T* ptr = nullptr;
    size_t count;
    explicit Device(const std::vector<T>& from) : count(from.size()) {
        CHECK(cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess);
        put(from);
    }
    ~Device() { cudaFree(ptr); }
    void put(const std::vector<T>& from) {
        CHECK(cudaMemcpy(ptr, from.data(), count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        CHECK(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

// A step that takes the device a while, then overwrites both fields with values of its number.
__global__ void fill_after_work(int n, double* cells, double* faces, int step, int spin) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = 1.0 + i;
    for (int k = 0; k < spin; ++k) x = sqrt(x + 1.0);
    const double keep = x < 0.0 ? 1.0 : 0.0;  // never true, but the loop must stay
    cells[i] = step * 1000003.0 + i + keep;
    faces[i] = (step + 0.1) * (i + 1) + keep;
}

// Every row must hold the fields of its own step although the solver overwrites them at once and
// the reader is slow.
void rows_hold_their_own_step() {
    constexpr int N = 400000, ROWS = 24;
    std::vector<double> zero(N, 0.0);
    Device<double> cells(zero), faces(zero);
    cudaStream_t compute;
    CHECK(cudaStreamCreate(&compute) == cudaSuccess);
    const GpuIoField fields[] = {{cells.ptr, N, GPU_IO_COPY_F64, 0}, {faces.ptr, N, GPU_IO_F64_TO_F32, 0}};
    const uint64_t bytes = gpu_io_snapshot_bytes(fields, 2);
    CHECK(bytes == N * 12ull);
    GpuIoRing* ring = nullptr;
    CHECK(gpu_io_ring_create(0, bytes, &ring) == GPU_IO_OK);
    if (!ring) return;
    std::mutex mutex;
    int launched = 0, wrong = 0;
    bool stop = false;
    std::thread writer([&] {
        for (int row = 0; row < ROWS; ++row) {
            for (;;) {
                std::lock_guard<std::mutex> lock(mutex);
                if (stop || launched > row) break;
            }
            const void* data = nullptr;
            uint64_t got = 0;
            if (gpu_io_ring_wait(ring, row, &data, &got) != GPU_IO_OK || got != bytes) {
                ++wrong;
                return;
            }
            if (row % 5 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(8));
            const auto* z = static_cast<const double*>(data);
            const auto* v = reinterpret_cast<const float*>(z + N);
            for (int i = 0; i < N; ++i) {
                wrong += z[i] != row * 1000003.0 + i || v[i] != static_cast<float>((row + 0.1) * (i + 1));
            }
            if (gpu_io_ring_release(ring, row) != GPU_IO_OK) ++wrong;
        }
    });
    int busy = 0;
    for (int row = 0; row < ROWS; ++row) {
        fill_after_work<<<io_blocks(N), IO_BLOCK, 0, compute>>>(N, cells.ptr, faces.ptr, row, 64);
        uint64_t ticket = 0;
        int32_t rc;
        while ((rc = gpu_stream_snapshot_async(ring, compute, fields, 2, &ticket)) == GPU_IO_BUSY) {
            ++busy;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        CHECK(rc == GPU_IO_OK && ticket == static_cast<uint64_t>(row));
        std::lock_guard<std::mutex> lock(mutex);
        launched = row + 1;
    }
    // The fields change again while the last rows may still be on their way.
    fill_after_work<<<io_blocks(N), IO_BLOCK, 0, compute>>>(N, cells.ptr, faces.ptr, ROWS, 0);
    writer.join();
    CHECK(wrong == 0);
    CHECK(busy > 0);  // the slow reader made the solver side wait at least once
    GpuIoRingStats stats{};
    CHECK(gpu_io_ring_stats(ring, &stats) == GPU_IO_OK);
    CHECK(stats.snapshots == ROWS && stats.bytes == ROWS * bytes && stats.copy_ms > 0.0);
    CHECK(stats.pinned_bytes == 2 * aligned(bytes) && stats.device_bytes == aligned(bytes));
    std::printf("rows: %d of %llu bytes, %.2f GB/s on the copy stream, busy %d\n", ROWS,
                (unsigned long long)bytes, stats.bytes / stats.copy_ms * 1e-6, busy);
    gpu_io_ring_destroy(ring);
    cudaStreamDestroy(compute);
}

// The extremes of a run on the host, step by step, as the summary of a result file is defined.
struct Host {
    std::vector<float> zmax, zmax_day, zmin, zmin_day, depth, vmax, vmax_day, vmin, vmin_day;
    std::vector<double> error;
    std::vector<float> error_day;
    std::vector<uint8_t> started;

    void fold(const std::vector<double>& z, const std::vector<double>& from, const std::vector<double>& v,
              const std::vector<float>& bed, float day, bool minimum) {
        for (size_t i = 0; i < z.size(); ++i) {
            const float value = static_cast<float>(z[i]);
            if (value > zmax[i]) {
                zmax[i] = value;
                zmax_day[i] = day;
                depth[i] = std::max(value - bed[i], 0.0f);
            }
            if (value < zmin[i]) {
                zmin[i] = value;
                zmin_day[i] = day;
            }
            const double e = std::fabs(z[i] - std::max(from[i], static_cast<double>(bed[i])));
            if (e > error[i]) {
                error[i] = e;
                error_day[i] = day;
            }
        }
        for (size_t f = 0; f < v.size(); ++f) {
            const float value = static_cast<float>(v[f]);
            if (value != 0.0f) {
                if (started[f] && std::fabs(value) > std::fabs(vmax[f])) {
                    vmax[f] = value;
                    vmax_day[f] = day;
                }
                started[f] = 1;
            }
            if (minimum && std::fabs(value) < std::fabs(vmin[f])) {
                vmin[f] = value;
                vmin_day[f] = day;
            }
        }
    }
};

void envelopes_match_the_host() {
    constexpr int C = 20011, F = 40009, STEPS = 60;
    std::mt19937_64 random(20261227);
    std::vector<float> bed(C);
    for (auto& b : bed) b = static_cast<float>(random() % 1000) * 0.01f;
    Host host;
    host.zmax.assign(C, 1.0f);
    host.zmax_day.assign(C, 0.5f);
    host.zmin.assign(C, 9.0f);
    host.zmin_day.assign(C, 0.25f);
    host.depth.assign(C, 0.0f);
    host.error.assign(C, 0.0);
    host.error_day.assign(C, 0.0f);
    host.vmax.assign(F, 0.0f);
    host.vmax_day.assign(F, 0.0f);
    host.vmin.assign(F, 3.4e38f);
    host.vmin_day.assign(F, 0.0f);
    host.started.assign(F, 0);
    Device<float> d_bed(bed), zmax(host.zmax), zmax_day(host.zmax_day), zmin(host.zmin), zmin_day(host.zmin_day),
        depth(host.depth), error_day(host.error_day), vmax(host.vmax), vmax_day(host.vmax_day), vmin(host.vmin),
        vmin_day(host.vmin_day);
    Device<double> error(host.error);
    Device<uint8_t> started(host.started);
    std::vector<double> z(C), from(C), v(F);
    Device<double> d_z(z), d_from(from), d_v(v);
    GpuEnvelopeF32 e{};
    e.abi_version = FU_GPU_IO_ABI_VERSION;
    e.num_cells = C;
    e.num_faces = F;
    e.max_wse = zmax.ptr;
    e.max_wse_days = zmax_day.ptr;
    e.min_wse = zmin.ptr;
    e.min_wse_days = zmin_day.ptr;
    e.max_depth = depth.ptr;
    e.cell_bed = d_bed.ptr;
    e.max_error = error.ptr;
    e.max_error_days = error_day.ptr;
    e.max_velocity = vmax.ptr;
    e.max_velocity_days = vmax_day.ptr;
    e.velocity_started = started.ptr;
    e.min_velocity = vmin.ptr;
    e.min_velocity_days = vmin_day.ptr;
    for (int step = 1; step <= STEPS; ++step) {
        for (int i = 0; i < C; ++i) {
            // Coarse values repeat (ties); a last-bit change must not beat an equal binary32 value.
            z[i] = static_cast<double>(random() % 40) * 0.25;
            if (random() % 3 == 0) z[i] = std::nextafter(z[i], 1e9);
            from[i] = static_cast<double>(random() % 40) * 0.25;
        }
        for (int f = 0; f < F; ++f) {
            const auto pick = random() % 8;
            const double size = pick == 0 ? 0.0 : pick == 1 ? 1e-42 : static_cast<double>(random() % 30) * 0.1;
            v[f] = random() % 2 ? size : -size;
        }
        const float day = static_cast<float>(step * 20.0 / 3600.0) / 24.0f;
        e.skip_min_velocity = step % 7 == 0;
        host.fold(z, from, v, bed, day, !e.skip_min_velocity);
        d_z.put(z);
        d_from.put(from);
        d_v.put(v);
        CHECK(gpu_envelope_update_f64_to_f32(&e, d_z.ptr, d_from.ptr, d_v.ptr, day, nullptr) == GPU_IO_OK);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(same_bits(zmax.get(), host.zmax) && same_bits(zmax_day.get(), host.zmax_day));
    CHECK(same_bits(zmin.get(), host.zmin) && same_bits(zmin_day.get(), host.zmin_day));
    CHECK(same_bits(depth.get(), host.depth));
    CHECK(same_bits(error.get(), host.error) && same_bits(error_day.get(), host.error_day));
    CHECK(same_bits(vmax.get(), host.vmax) && same_bits(vmax_day.get(), host.vmax_day));
    CHECK(same_bits(vmin.get(), host.vmin) && same_bits(vmin_day.get(), host.vmin_day));
    CHECK(same_bits(started.get(), host.started));

    // Records that are off, and calls that must be refused before anything runs.
    GpuEnvelopeF32 bad = e;
    bad.abi_version = 9;
    CHECK(gpu_envelope_update_f64_to_f32(&bad, d_z.ptr, d_from.ptr, d_v.ptr, 1.0f, nullptr) == GPU_IO_INVALID_ARG);
    bad = e;
    bad.num_cells = -1;
    CHECK(gpu_envelope_update_f64_to_f32(&bad, d_z.ptr, d_from.ptr, d_v.ptr, 1.0f, nullptr) == GPU_IO_INVALID_ARG);
    bad = e;
    bad.cell_bed = nullptr;
    CHECK(gpu_envelope_update_f64_to_f32(&bad, d_z.ptr, d_from.ptr, d_v.ptr, 1.0f, nullptr) == GPU_IO_INVALID_ARG);
    CHECK(gpu_envelope_update_f64_to_f32(&e, d_z.ptr, nullptr, d_v.ptr, 1.0f, nullptr) == GPU_IO_INVALID_ARG);
    CHECK(gpu_envelope_update_f64_to_f32(&e, d_z.ptr, d_from.ptr, d_v.ptr, NAN, nullptr) == GPU_IO_INVALID_ARG);
    CHECK(gpu_envelope_update_f64_to_f32(nullptr, d_z.ptr, d_from.ptr, d_v.ptr, 1.0f, nullptr) == GPU_IO_INVALID_ARG);
}

void bad_calls_are_refused() {
    void* host = nullptr;
    CHECK(gpu_pinned_alloc(0, &host) == GPU_IO_INVALID_ARG && !host);
    CHECK(gpu_pinned_alloc(UINT64_MAX, &host) == GPU_IO_INVALID_ARG && !host);
    CHECK(gpu_pinned_alloc(64, nullptr) == GPU_IO_INVALID_ARG);
    CHECK(gpu_pinned_alloc(4096, &host) == GPU_IO_OK && host);
    std::memset(host, 7, 4096);
    CHECK(gpu_pinned_free(host) == GPU_IO_OK && gpu_pinned_free(nullptr) == GPU_IO_OK);

    Device<double> values(std::vector<double>(64, 1.5));
    const GpuIoField field{values.ptr, 64, GPU_IO_COPY_F64, 0};
    GpuIoField wrong = field;
    wrong.kind = 7;
    CHECK(gpu_io_snapshot_bytes(&wrong, 1) == 0);
    wrong = field;
    wrong.count = UINT64_MAX;
    CHECK(gpu_io_snapshot_bytes(&wrong, 1) == 0);
    wrong.count = 0;
    CHECK(gpu_io_snapshot_bytes(&wrong, 1) == 0);
    CHECK(gpu_io_snapshot_bytes(nullptr, 1) == 0 && gpu_io_snapshot_bytes(&field, 0) == 0);
    const GpuIoField two[] = {{values.ptr, 3, GPU_IO_COPY_F64, 0}, {values.ptr, 5, GPU_IO_F64_TO_F32, 0}};
    CHECK(gpu_io_snapshot_bytes(two, 2) == 64 + 20);

    GpuIoRing* ring = nullptr;
    CHECK(gpu_io_ring_create(0, 0, &ring) == GPU_IO_INVALID_ARG && !ring);
    CHECK(gpu_io_ring_create(-1, 64, &ring) == GPU_IO_INVALID_ARG && !ring);
    CHECK(gpu_io_ring_create(0, 256, &ring) == GPU_IO_OK && ring);
    if (!ring) return;
    uint64_t ticket = 99;
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &field, 1, &ticket) == GPU_IO_INVALID_ARG && ticket == 99);
    const GpuIoField small{values.ptr, 32, GPU_IO_COPY_F64, 0};
    const void* data = nullptr;
    uint64_t bytes = 0;
    CHECK(gpu_io_ring_wait(ring, 0, &data, &bytes) == GPU_IO_INVALID_ARG);
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &small, 1, &ticket) == GPU_IO_OK && ticket == 0);
    CHECK(gpu_io_ring_release(ring, 0) == GPU_IO_INVALID_ARG);  // not waited for
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &small, 1, &ticket) == GPU_IO_OK && ticket == 1);
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &small, 1, &ticket) == GPU_IO_BUSY && ticket == 1);
    CHECK(gpu_io_ring_wait(ring, 2, &data, &bytes) == GPU_IO_INVALID_ARG);
    CHECK(gpu_io_ring_wait(ring, 0, &data, &bytes) == GPU_IO_OK && bytes == 256);
    CHECK(gpu_io_ring_device(ring) == 0);
    const void* duplicate = nullptr;
    uint64_t duplicate_bytes = 0;
    CHECK(gpu_io_ring_wait(ring, 0, &duplicate, &duplicate_bytes) == GPU_IO_INVALID_ARG);
    CHECK(!duplicate && !duplicate_bytes);
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &small, 1, &ticket) == GPU_IO_BUSY);
    CHECK(data && static_cast<const double*>(data)[31] == 1.5);
    CHECK(gpu_io_ring_release(ring, 0) == GPU_IO_OK && gpu_io_ring_release(ring, 0) == GPU_IO_INVALID_ARG);
    CHECK(gpu_stream_snapshot_async(ring, nullptr, &small, 1, &ticket) == GPU_IO_OK && ticket == 2);
    // Hold the winning borrow until both threads have returned.
    int32_t result[2]{};
    auto wait_one = [&](int i) {
        const void* p = nullptr;
        uint64_t size = 0;
        result[i] = gpu_io_ring_wait(ring, 1, &p, &size);
    };
    std::thread other(wait_one, 1);
    wait_one(0);
    other.join();
    CHECK((result[0] == GPU_IO_OK && result[1] == GPU_IO_INVALID_ARG) ||
          (result[1] == GPU_IO_OK && result[0] == GPU_IO_INVALID_ARG));
    CHECK(gpu_io_ring_release(ring, 1) == GPU_IO_OK);
    gpu_io_ring_destroy(ring);  // with the last row still in the ring
    gpu_io_ring_destroy(nullptr);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skipped: no CUDA device\n");
        return 77;
    }
    bad_calls_are_refused();
    envelopes_match_the_host();
    rows_hold_their_own_step();
    std::printf(failures ? "test_gpu_io_stream: %d failed\n" : "test_gpu_io_stream: all passed\n", failures);
    return failures ? 1 : 0;
}
