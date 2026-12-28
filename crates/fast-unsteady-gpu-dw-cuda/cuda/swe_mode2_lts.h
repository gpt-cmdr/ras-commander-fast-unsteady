// swe_mode2_lts.h: C ABI of the Mode 2 local-time-stepping engine (fu_gpu_m2_lts_*).
//
// The kernels of crates/fast-unsteady-swe-mode2/src/lts_cpu.rs on a CUDA device. The host decides
// between two rebuilds (lts.rs); inside a period nothing comes back to it. An engine carries one or
// more storms over one mesh. Opt-in, non-parity physics, in a library of its own: see
// swe_mode2_engine.h for the quarantine.
//
// Every function returns 0 on success. On failure it returns a nonzero code and
// fu_gpu_m2_lts_last_error(engine) gives the reason. An engine is used from one thread at a time.
#pragma once
#include "swe_mode2_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FU_GPU_M2_LTS_ABI_VERSION 3
#define FU_GPU_M2_LTS_LEVELS 7

typedef struct fu_gpu_m2_lts_config {
    double gravity, film, front, guard_ratio, guard_jump;
    double longitudinal, transverse, smagorinsky;  // eddy viscosity; all zero: none
    int32_t advect;
    int32_t stepping;  // 0 global, 1 global but not on dry ground, 2 local
    int32_t l_max, halo, rings;
    int32_t skip_idle;  // leave out what is at rest (only right with one round per rebuild)
    int32_t steps;      // base steps between two rebuilds
    int32_t storms;
} fu_gpu_m2_lts_config;

// The next period of one storm.
typedef struct fu_gpu_m2_lts_plan {
    uint64_t t_us, us;
    double f_cfl;
    double dtl[FU_GPU_M2_LTS_LEVELS];  // seconds of a step at each level
    int32_t active, reserved;
} fu_gpu_m2_lts_plan;

typedef struct fu_gpu_m2_lts_look {
    double least;               // smallest step limit
    uint64_t ratio, jump, bad;  // cells past their limit, stages above everything around, bad volumes
    uint64_t thin;              // cells past their limit with no more than a film in them
} fu_gpu_m2_lts_look;

// The last n faces of the mesh, whose flow a boundary line or a structure gives (structures.rs, Specials).
typedef struct fu_gpu_m2_specials {
    uint64_t n, links, series, pieces, gates;
    const uint32_t* kind;         // n: 0 stage, 1 flow, 2 normal depth, 3 structure
    const double* root;           // n
    const int32_t* link;          // n
    const double *x0, *x1;        // n
    const uint32_t* point;        // 2 n
    const uint32_t* piece_ptr;    // n + 1
    const double* piece;          // 4 pieces
    const uint32_t* gate_ptr;     // n + 1
    const double* gate;           // 6 gates
    const uint32_t* gate_series;  // gates
    const double* link_values;    // 7 links
} fu_gpu_m2_specials;

FU_M2_API int fu_gpu_m2_lts_abi_version(void);

// device >= 0: that CUDA device. device < 0: the same kernels on the host, one thread. bslot[c] is the
// place of cell c in the boundary gains, or -1. Returns NULL on failure with the reason in err.
FU_M2_API void* fu_gpu_m2_lts_create(const fu_gpu_m2_mesh* mesh, const fu_gpu_m2_lts_config* config,
                                     const int32_t* bslot, uint64_t slots, int device, char* err, size_t err_len);
FU_M2_API void fu_gpu_m2_lts_destroy(void* engine);
FU_M2_API const char* fu_gpu_m2_lts_last_error(void* engine);
FU_M2_API int fu_gpu_m2_lts_on_device(void* engine);

// State of one storm: vol, eta, slope (nc), u, qlag (nf).
FU_M2_API int fu_gpu_m2_lts_write_state(void* engine, uint32_t storm, const double* vol, const double* eta,
                                        const double* slope, const double* u, const double* qlag);
FU_M2_API int fu_gpu_m2_lts_read_state(void* engine, uint32_t storm, double* vol, double* eta, double* slope,
                                       double* u, double* qlag);
FU_M2_API int fu_gpu_m2_lts_set_window(void* engine, uint32_t storm, uint64_t span_us, const double* e0,
                                       const double* e1, const double* src);

// Once, before the first window, for a mesh that has them.
FU_M2_API int fu_gpu_m2_lts_set_specials(void* engine, const fu_gpu_m2_specials* specials);
// Flow of each such face (n) and opening of each gate schedule (series) at the ends of the window.
FU_M2_API int fu_gpu_m2_lts_set_drive(void* engine, uint32_t storm, const double* q0, const double* q1,
                                      const double* open0, const double* open1);
// The breach opening of every structure (5 links) over the next period.
FU_M2_API int fu_gpu_m2_lts_set_breach(void* engine, const double* openings);
// A new table and crest for one face, over the rows the mesh set aside for it.
FU_M2_API int fu_gpu_m2_lts_set_face(void* engine, uint32_t face, uint32_t rows, double crest, const float* z,
                                     const float* a, const float* r, const float* n, const double* k);

// The calls of LtsBackend (lts.rs). mask: one byte per storm. plans and out: one per storm.
FU_M2_API int fu_gpu_m2_lts_look_at(void* engine, const uint8_t* mask, const fu_gpu_m2_lts_plan* judge,
                                    fu_gpu_m2_lts_look* out);
FU_M2_API int fu_gpu_m2_lts_keep(void* engine, const uint8_t* mask);
FU_M2_API int fu_gpu_m2_lts_tighten(void* engine, const uint8_t* mask, double* least);
FU_M2_API int fu_gpu_m2_lts_save(void* engine, const uint8_t* mask);
FU_M2_API int fu_gpu_m2_lts_restore(void* engine, const uint8_t* mask);
// cells, faces: FU_GPU_M2_LTS_LEVELS counts per storm.
FU_M2_API int fu_gpu_m2_lts_assign(void* engine, const fu_gpu_m2_lts_plan* plans, uint64_t* cells, uint64_t* faces);
FU_M2_API int fu_gpu_m2_lts_run(void* engine);

FU_M2_API int fu_gpu_m2_lts_read_limits(void* engine, uint32_t storm, double* out);
FU_M2_API int fu_gpu_m2_lts_peek(void* engine, uint32_t storm, int faces, const uint32_t* idx, uint64_t n, double* out);
// Clusters of the redistribution (drd.rs, Clusters) and the new limit of every member.
FU_M2_API int fu_gpu_m2_lts_set_clusters(void* engine, uint32_t clusters, const uint32_t* member_ptr,
                                         const uint32_t* cell, const double* share, const double* limit,
                                         const uint32_t* hood_ptr, const uint32_t* entry_ptr, const uint32_t* entry);
FU_M2_API int fu_gpu_m2_lts_read_levels(void* engine, uint32_t storm, uint8_t* cells, uint8_t* faces);
// gain: the boundary gain of every slot, as rounded and what the rounding lost (2 per slot).
FU_M2_API int fu_gpu_m2_lts_tallies(void* engine, uint32_t storm, double* gain, uint64_t* limited, uint64_t* drd_cut);
FU_M2_API int fu_gpu_m2_lts_sync(void* engine);
FU_M2_API int fu_gpu_m2_lts_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free, uint64_t* device_total);
FU_M2_API int fu_gpu_m2_lts_device_name(void* engine, char* out, size_t len);

// Device time of every kernel, from events around each launch. `on` starts afresh.
FU_M2_API int fu_gpu_m2_lts_profile(void* engine, int on);
// Kernel k: its name, seconds and launches. Returns 1 past the last one.
FU_M2_API int fu_gpu_m2_lts_profile_read(void* engine, uint32_t k, char* name, size_t len, double* seconds,
                                         uint64_t* launches, uint64_t* items);

#ifdef __cplusplus
}
#endif
