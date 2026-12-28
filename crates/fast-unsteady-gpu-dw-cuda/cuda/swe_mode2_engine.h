// swe_mode2_engine.h: C ABI of the Mode 2 engine (fu_gpu_m2_*).
//
// Mode 2 is the opt-in, non-parity physics of the fast-unsteady solver (swe-hll-tsg, swe-sx). It is
// quarantined from Mode 1: this header and swe_mode2_engine.cu share no source, no header and no
// symbol with the Mode 1 engines (agmg_plugin.cu, dw_vram_engine.cu, swe_vram_engine.cu), and they
// build into a library of their own. Nothing here can change a regulatory result.
//
// Every function returns 0 on success. On failure it returns a nonzero code and
// fu_gpu_m2_last_error(engine) gives the reason. An engine is used from one thread at a time.
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(FU_M2_BUILD)
#    define FU_M2_API __declspec(dllexport)
#  else
#    define FU_M2_API __declspec(dllimport)
#  endif
#else
#  define FU_M2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FU_GPU_M2_ABI_VERSION 1

// The mesh arrays of crates/fast-unsteady-swe-mode2 (Mesh), unchanged. The engine copies them.
typedef struct fu_gpu_m2_mesh {
    uint64_t nc, nf;            // cells, interior faces
    uint64_t face_rows;         // rows of the face tables
    uint64_t cell_rows;         // rows of the cell tables
    uint64_t cf_len;            // entries of cf_face (2 * nf)
    uint64_t n_imposed;         // cells whose stage the host gives
    uint64_t n_bfaces;          // faces between an imposed cell and an updated one
    int32_t has_tilt;
    int32_t reserved;
    const uint32_t *ca, *cb;                                    // nf
    const double *nx, *ny, *width, *inv_dist, *crest;           // nf
    const double *rax, *ray, *rbx, *rby, *beta_a, *beta_b;      // nf
    const uint32_t *ft_off, *ft_cnt;                            // nf
    const float *ft_z, *ft_a, *ft_r, *ft_n;                     // face_rows
    const double *ft_k;                                         // face_rows
    const uint32_t *cf_ptr;                                     // nc + 1
    const uint32_t *cf_face;                                    // cf_len: face << 1 | side
    const uint32_t *ct_ptr;                                     // nc + 1
    const float *ct_z, *ct_v;                                   // cell_rows
    const double *surf, *bed;                                   // nc
    const int32_t *imp_index;                                   // nc: -1, or the place in imposed
    const double *sbm;                                          // nc (has_tilt)
    const double *cf_cos;                                       // cf_len (has_tilt)
    const double *zsa, *zsb;                                    // nf (has_tilt)
    const uint32_t *bfaces;                                     // n_bfaces
} fu_gpu_m2_mesh;

// The switches of crates/fast-unsteady-swe-mode2 (Config) that the kernels read.
typedef struct fu_gpu_m2_config {
    double gravity, eps, r_hi, r_lo, froude_cap;
    int32_t thrust, hll, tilt, advect, semi, band_lo;
} fu_gpu_m2_config;

FU_M2_API int fu_gpu_m2_abi_version(void);

// device >= 0: that CUDA device. device < 0: the same kernels on the host, one thread (a reference
// that needs no card). Returns NULL on failure with the reason in err.
FU_M2_API void* fu_gpu_m2_create(const fu_gpu_m2_mesh* mesh, const fu_gpu_m2_config* config, int device,
                                 char* err, size_t err_len);
FU_M2_API void fu_gpu_m2_destroy(void* engine);
FU_M2_API const char* fu_gpu_m2_last_error(void* engine);
// 1 on a CUDA device, 0 on the host.
FU_M2_API int fu_gpu_m2_on_device(void* engine);
// 1 if the device code was built with multiply-add contraction allowed (-fmad=true), else 0. The
// arithmetic does not depend on it (see the .cu file); the flag is for the test that shows so.
FU_M2_API int fu_gpu_m2_built_with_fmad(void);

// State: vol, eta, eta_prev, s_area (nc doubles each), u, qlag (nf doubles each), flags (nc bytes).
FU_M2_API int fu_gpu_m2_write_state(void* engine, const double* vol, const double* eta, const double* eta_prev,
                                    const double* s_area, const double* u, const double* qlag,
                                    const uint8_t* flags);
FU_M2_API int fu_gpu_m2_read_state(void* engine, double* vol, double* eta, double* eta_prev, double* s_area,
                                   double* u, double* qlag, uint8_t* flags);
// One volume rate per cell.
FU_M2_API int fu_gpu_m2_set_source(void* engine, const double* src);
// [stage, volume, storage slope] of each imposed cell at the end of the next step.
FU_M2_API int fu_gpu_m2_set_imposed(void* engine, const double* vals);

// K1 to K4. Leaves the state untouched. flagged and wet are 0 unless config.semi.
FU_M2_API int fu_gpu_m2_begin(void* engine, double dt, uint64_t* flagged, uint64_t* wet);
// The flags K4 left on every cell (nc bytes).
FU_M2_API int fu_gpu_m2_read_flags(void* engine, uint8_t* out);
// [ustar, area, gamma, flux] of n faces, as K3 left them (4 doubles each).
FU_M2_API int fu_gpu_m2_gather_faces(void* engine, const uint32_t* idx, uint64_t n, double* out);
// [volume, stage, stage one step back, source] of n cells (4 doubles each).
FU_M2_API int fu_gpu_m2_gather_cells(void* engine, const uint32_t* idx, uint64_t n, double* out);
// Replaces [flux, velocity] of n faces, each named once (2 doubles each).
FU_M2_API int fu_gpu_m2_scatter_faces(void* engine, const uint32_t* idx, uint64_t n, const double* val);
// K5 to K8. Advances the state.
FU_M2_API int fu_gpu_m2_finish(void* engine, double dt, double* rate_max, double* boundary_in, uint64_t* limited);
// The largest wave rate of the state as it stands (K1 to K3 at dt = 0).
FU_M2_API int fu_gpu_m2_probe_rate(void* engine, double* rate);

// Bytes the engine holds on the device (or the host), and the device's free and total memory
// (both 0 on the host).
FU_M2_API int fu_gpu_m2_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free, uint64_t* device_total);
// The device's name ("host" on the host).
FU_M2_API int fu_gpu_m2_device_name(void* engine, char* out, size_t len);
// Waits for the device to finish what was launched (for timing).
FU_M2_API int fu_gpu_m2_sync(void* engine);

#ifdef __cplusplus
}
#endif
