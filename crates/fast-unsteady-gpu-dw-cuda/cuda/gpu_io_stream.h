/* MIT License - page-locked transfers and device-side envelopes for the CUDA engines.
 *
 * Standalone: this header and gpu_io_stream.cu use the CUDA runtime alone, so any engine library
 * (the VRAM-resident diffusion-wave and SWE engines here, `swe_mode2_lts.cu` in its own library)
 * compiles the one file in and calls the functions below.
 *
 *   gpu_pinned_alloc / gpu_pinned_free   page-locked host memory
 *   gpu_envelope_update_f64_to_f32       folds one step's state into running maxima and minima
 *   gpu_io_ring_*                        two page-locked buffers, one device staging buffer and a
 *                                        copy stream of their own
 *   gpu_stream_snapshot_async            starts one copy of a step's fields and returns at once
 *
 * The transfer of output row k (`gpu_stream_snapshot_async`), without a host wait:
 *
 *   compute stream   ... step k | fields -> staging | ready(k) | step k+1 ...
 *   copy stream      wait ready(k) | staging -> buffer k%2 | done(k)
 *   writer thread    gpu_io_ring_wait(k) | read the buffer | gpu_io_ring_release(k)
 *
 * Every function returns GPU_IO_OK or a negative GPU_IO_* code (the values of the matching
 * FU_GPU_AGMG_ERR_* codes) and never throws. Pointers marked "device" are device addresses; streams
 * are `cudaStream_t` passed as `void*`, so a C or Rust caller needs no CUDA header. Sizes are
 * checked before anything is launched. */
#ifndef FU_GPU_IO_STREAM_H
#define FU_GPU_IO_STREAM_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(FU_GPU_AGMG_EXPORTS) || defined(FU_GPU_IO_EXPORTS)
#define FU_GPU_IO_API __declspec(dllexport)
#else
#define FU_GPU_IO_API __declspec(dllimport)
#endif
#else
#define FU_GPU_IO_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FU_GPU_IO_ABI_VERSION 1u

#define GPU_IO_OK 0
#define GPU_IO_INVALID_ARG -1  /* a null pointer, a bad count or kind, or a size over the buffer */
#define GPU_IO_CUDA -5         /* the CUDA runtime refused a call */
#define GPU_IO_BUSY -8         /* the buffer of this row has not been released yet */

/* The buffers of a ring, and the alignment of every field in one. */
#define GPU_IO_SLOTS 2
#define GPU_IO_ALIGN 64

/* The message of the last failure on the calling thread (never NULL). */
FU_GPU_IO_API const char *gpu_io_last_error(void);

/* `bytes` of page-locked host memory that every device can copy to and from. */
FU_GPU_IO_API int32_t gpu_pinned_alloc(uint64_t bytes, void **out);
/* NULL is allowed. */
FU_GPU_IO_API int32_t gpu_pinned_free(void *ptr);

/* Running extremes of a run, in device memory the caller owns. Values are binary32, as result files
 * hold them; a day is the time of the step that set a value. A NULL maximum turns its group off;
 * within a group the pointers without "may be NULL" are required.
 *
 * Every comparison is strict and made on the binary32 value, so a tie keeps the earlier step. */
typedef struct GpuEnvelopeF32 {
    uint32_t abi_version;         /* FU_GPU_IO_ABI_VERSION */
    int32_t num_cells;            /* cells folded, 0 without max_wse */
    int32_t num_faces;            /* faces folded, 0 without max_velocity */
    int32_t skip_min_velocity;    /* 1: this step sets no minimum velocity */
    /* Water surface, per cell */
    float *max_wse;
    float *max_wse_days;
    float *min_wse;               /* may be NULL, with its days */
    float *min_wse_days;
    /* Largest depth, per cell: max_wse - cell_bed, not below 0. Its day is max_wse_days. Set when
     * max_wse rises, so seed it with max_wse. May be NULL. */
    float *max_depth;
    const float *cell_bed;        /* needed by max_depth and max_error */
    /* Largest |wse - max(reference, bed)|, per cell, compared in binary64. May be NULL. */
    double *max_error;
    float *max_error_days;
    /* Face velocity: largest and smallest magnitude, with its sign. The first nonzero value of a
     * face only starts the record (velocity_started), the rule of the HEC-RAS summary. */
    float *max_velocity;
    float *max_velocity_days;
    uint8_t *velocity_started;
    float *min_velocity;          /* may be NULL, with its days */
    float *min_velocity_days;
} GpuEnvelopeF32;

/* Fold a step into `envelope`: `wse` (num_cells, device), `velocity` (num_faces, device) and, for
 * `max_error`, `reference` (num_cells, device). Runs on `stream` and does not wait. */
FU_GPU_IO_API int32_t gpu_envelope_update_f64_to_f32(const GpuEnvelopeF32 *envelope,
                                                     const double *wse,
                                                     const double *reference,
                                                     const double *velocity,
                                                     float days,
                                                     void *stream);

#define GPU_IO_COPY_F64 0        /* binary64 as it is */
#define GPU_IO_COPY_F32 1        /* binary32 as it is */
#define GPU_IO_F64_TO_F32 2      /* binary64 rounded to the nearest binary32 on the device */

/* One field of a snapshot: `count` values at `source` (device). Fields follow each other in the
 * buffer, each at the next multiple of GPU_IO_ALIGN. */
typedef struct GpuIoField {
    const void *source;
    uint64_t count;
    int32_t kind;                /* GPU_IO_COPY_F64 ... */
    int32_t _pad0;
} GpuIoField;

typedef struct GpuIoRing GpuIoRing;

typedef struct GpuIoRingStats {
    uint64_t snapshots;          /* copies waited for */
    uint64_t bytes;              /* their bytes */
    double copy_ms;              /* their time on the copy stream */
    uint64_t pinned_bytes;       /* page-locked host memory the ring holds */
    uint64_t device_bytes;       /* device memory the ring holds */
} GpuIoRingStats;

/* The buffer bytes a snapshot of `fields` takes; 0 when a field is invalid. */
FU_GPU_IO_API uint64_t gpu_io_snapshot_bytes(const GpuIoField *fields, int32_t count);

/* A ring on `device` whose buffers hold `capacity` bytes each. */
FU_GPU_IO_API int32_t gpu_io_ring_create(int32_t device, uint64_t capacity, GpuIoRing **out);

/* Copy `fields` as they stand on `compute_stream` into the buffer of the next row. Returns once the
 * copies are queued: work queued on `compute_stream` afterwards may overwrite the fields. The
 * compute stream waits only when the previous row has not left the device yet. `ticket` numbers the
 * rows from 0. GPU_IO_BUSY: the row two before this one is not released. One thread at a time. */
FU_GPU_IO_API int32_t gpu_stream_snapshot_async(GpuIoRing *ring,
                                                void *compute_stream,
                                                const GpuIoField *fields,
                                                int32_t count,
                                                uint64_t *ticket);

/* Owning CUDA device, or -1 for a null ring. */
FU_GPU_IO_API int32_t gpu_io_ring_device(const GpuIoRing *ring);

/* Claim a row once, from any thread. Concurrent or duplicate waits return GPU_IO_INVALID_ARG.
 * The bytes remain valid until the sole owner releases them. */
FU_GPU_IO_API int32_t gpu_io_ring_wait(GpuIoRing *ring,
                                       uint64_t ticket,
                                       const void **data,
                                       uint64_t *bytes);

/* Give the buffer of a row that was waited for back. */
FU_GPU_IO_API int32_t gpu_io_ring_release(GpuIoRing *ring, uint64_t ticket);

FU_GPU_IO_API int32_t gpu_io_ring_stats(GpuIoRing *ring, GpuIoRingStats *out);

/* Waits for the copies in flight, then frees everything the ring holds. NULL is allowed. */
FU_GPU_IO_API void gpu_io_ring_destroy(GpuIoRing *ring);

#ifdef __cplusplus
}
#endif

#endif
