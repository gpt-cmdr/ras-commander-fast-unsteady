// ras2025_lts.h: C ABI of the Mode 2b (`ras2025-explicit`) engine (fu_gpu_r25_*).
//
// The explicit shallow-water scheme of HEC-RAS 2025 0.1.0.5048-dev, as written on the CPU in
// crates/fast-unsteady-swe-mode2/src/ras2025/{engine,culverts,diffusion,inflow,stage_bc,tables,weather}.rs, on a CUDA device. It is a
// translation unit and a library of its own (libfast_unsteady_gpu_ras2025): no Mode 1 file and
// neither Mode 2 engine (fu_gpu_m2_*, fu_gpu_m2_lts_*) shares a symbol with it, so nothing here can
// change a `swe-sx` or a regulatory result. Opt-in, non-parity physics; see docs/ras2025-explicit.md.
//
// The host owns the clock (run.rs) and the forcing series. One global step is: `limits` with the
// source rate of every cell and the total flow of every inflow line for the step, then `step` with
// the length the clock chose. Inside a global step nothing comes back to the host: an overdrawn cell
// raises a device flag that stops every later kernel of the step, and the refine/retake loop, the
// acceptance test and the ledger all run where the state is. One readback ends the step.
//
// Every function returns 0 on success. On failure it returns a nonzero code and
// fu_gpu_r25_last_error(engine) gives the reason. An engine is used from one thread at a time.
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(FU_R25_BUILD)
#    define FU_R25_API __declspec(dllexport)
#  else
#    define FU_R25_API __declspec(dllimport)
#  endif
#else
#  define FU_R25_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// 3: stage lines, mixing, culverts, sparse sources, cached rain and six ledger entries.
#define FU_GPU_R25_ABI_VERSION 3
// No cell on this side of a face (problem::OUTSIDE).
#define FU_GPU_R25_OUTSIDE 0xFFFFFFFFu

// The mesh, tables and edge classification of ras2025::problem and ras2025::engine, flattened.
// The engine copies every array. Face normals point from cell `a` to cell `b`, or outward.
typedef struct fu_gpu_r25_mesh {
    uint64_t nc, nf;          // cells, faces
    uint64_t cf_len;          // entries of cf / cf_sign
    uint64_t cell_rows;       // rows of the cell tables
    uint64_t face_rows;       // rows of the face tables
    uint64_t n_inflows;       // flow boundaries (rating tables below)
    uint64_t n_always;        // cells looked at whether or not they are wet
    uint64_t n_edge_faces;    // perimeter faces of kind 1 and 2, in face order
    uint64_t rating_rows;     // rows of all rating tables together
    uint64_t rating_shares;   // entries of rating_share (a row per face of the line)
    uint64_t rating_faces;    // faces of all rating tables together
    uint64_t rain_columns;    // rain rates in use at a time (1 when uniform); 0 for a plan without rain
    uint64_t n_sources;       // distinct source cells
    const uint32_t *a, *b;                                    // nf (b may be FU_GPU_R25_OUTSIDE)
    const double *nx, *ny, *dist, *da, *db;                   // nf
    const uint32_t* cf_ptr;                                   // nc + 1
    const uint32_t* cf;                                       // cf_len
    const double* cf_sign;                                    // cf_len: +1 where the flow leaves
    const double* area;                                       // nc: plan area, faces straight
    const uint32_t* cell_ptr;                                 // nc + 1
    const double *cell_z, *cell_v;                            // cell_rows
    const double* cell_plan;                                  // nc
    const uint32_t* face_ptr;                                 // nf + 1
    const double *face_z, *face_a, *face_x, *face_p, *face_n; // face_rows (x: smoothness)
    const double *face_gain, *face_plan;                      // nf
    const int32_t* edge_kind;    // nf: 0 wall, 1 inflow, 2 normal depth, 3 stage line
    const int32_t* edge_inflow;  // nf: the inflow of kind 1, the line of kind 3, else -1
    const int32_t* edge_place;   // nf: the face's place in its inflow, else -1
    const double* edge_root;     // nf: sqrt(slope) of kind 2, else 0
    const uint32_t* always;      // n_always
    const uint32_t* edge_faces;  // n_edge_faces
    const uint32_t* rating_ptr;        // n_inflows + 1: rows of each rating table
    const uint32_t* rating_face_ptr;   // n_inflows + 1: faces of each rating table
    const uint32_t* rating_share_ptr;  // n_inflows + 1: shares of each rating table
    const double *rating_stage, *rating_flow;  // rating_rows
    const double* rating_share;              // rating_shares
    const uint32_t* rating_faces_flat;       // rating_faces
    const uint32_t* rain_column;             // nc: the rate each cell takes; NULL without rain
    const uint32_t* source_cells;            // n_sources, strictly increasing
} fu_gpu_r25_mesh;

// The constants (problem::Constants) and the plan settings the scheme honours (problem::Plan).
typedef struct fu_gpu_r25_config {
    double gravity, friction, manning, min_depth, min_weight, max_rise;
    double safety, least_outflow_step, damp_ratio, implicit_share;
    int32_t levels;     // 1 to 4
    int32_t advection;  // 0 or 1
    int32_t symmetric;  // 0 or 1 (flow, velocity, flow with half volume steps)
    int32_t reserved;
} fu_gpu_r25_config;

// The culvert barrels of ras2025::culverts, with the tables the host made. Barrel i has two
// tables, 2 * i for water that enters where its line starts and 2 * i + 1 for water that enters
// where it ends. The arrays of two entries per barrel are by barrel and then by end.
#define FU_GPU_R25_CLOSED 10
typedef struct fu_gpu_r25_culverts {
    uint64_t n;                         // barrels
    uint64_t columns;                   // flows of a table
    uint64_t rows;                      // tailwater rows of all tables together
    const uint32_t* cell;               // 2 * n
    const double *invert, *along;       // 2 * n; along: the x and y of the line's direction
    const uint32_t* row_ptr;            // 2 * n + 1: rows of each table
    const double* row;                  // 2 * n: height between the rows of each table
    const double* flow;                 // 2 * n * columns
    const double *headwater, *velocity; // rows * columns, by row and then by flow
    const double* closed;               // 2 * n * FU_GPU_R25_CLOSED: culverts::Closed, in its order
    const uint32_t* cell_ptr;           // nc + 1: the barrels at each cell, rising
    const uint32_t* cell_barrel;        // 2 * n
    const double* cell_sign;            // 2 * n: +1 where a flow along the line leaves the cell
} fu_gpu_r25_culverts;

FU_R25_API int fu_gpu_r25_abi_version(void);
// 1 if the device code was built with multiply-add contraction allowed (-fmad=true), else 0. The
// arithmetic does not depend on it (every operation is an uncontracted `D` call); the flag is for
// the test that shows so. The build scripts compile this file with -fmad=false regardless.
FU_R25_API int fu_gpu_r25_built_with_fmad(void);

// device >= 0: that CUDA device. device < 0: the same kernels on the host, one thread (a reference
// that needs no card). Returns NULL on failure with the reason in err.
FU_R25_API void* fu_gpu_r25_create(const fu_gpu_r25_mesh* mesh, const fu_gpu_r25_config* config,
                                   int device, char* err, size_t err_len);
FU_R25_API void fu_gpu_r25_destroy(void* engine);
FU_R25_API const char* fu_gpu_r25_last_error(void* engine);
// 1 on a CUDA device, 0 on the host.
FU_R25_API int fu_gpu_r25_on_device(void* engine);
FU_R25_API int fu_gpu_r25_device_name(void* engine, char* out, size_t len);
FU_R25_API int fu_gpu_r25_sync(void* engine);
FU_R25_API int fu_gpu_r25_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free,
                                 uint64_t* device_total);

// Lays the culvert barrels of a problem that has any, once, before the first step. The engine copies
// every array. The cells at their ends must be among `always`.
FU_R25_API int fu_gpu_r25_set_culverts(void* engine, const fu_gpu_r25_culverts* culverts);
// Culverts::rest: no flow in any barrel, as before the first global step of a warm-up or of a run.
FU_R25_API int fu_gpu_r25_rest_culverts(void* engine);
// Flow and velocity of every barrel (n) as HEC-RAS 2025 saves them: the tables' at the present stages.
FU_R25_API int fu_gpu_r25_read_culverts(void* engine, double* flow, double* velocity);

// State from cell volumes (nc) and face velocities (nf); stages follow. The fitted cell
// velocities, the flows and the ledger start at zero, as after Engine::new, and culverts at rest.
FU_R25_API int fu_gpu_r25_set_state(void* engine, const double* vol, const double* u);
// vol, eta (nc), u, q (nf), the ledger [inflow, outflow, sources, not_entered, rain, rain_missed]
// and the number of steps taken again with finer levels. Any output may be NULL.
FU_R25_API int fu_gpu_r25_read_state(void* engine, double* vol, double* eta, double* u, double* q,
                                     double* ledger, uint64_t* refined);
// Zeroes the ledger and forgets what global steps hand on to the next (the end of a warm-up).
FU_R25_API int fu_gpu_r25_clear_ledger(void* engine);

// Optional ABI 3 extension. Call before any steps (including warm-up) to wake cells on
// current positive rain. Without this call the reference rule applies for the whole run.
FU_R25_API int fu_gpu_r25_enable_first_step_dry_rain(void* engine);

// Once, right after `create` and before `set_state`, for a plan with either: `global_step` 1 for one
// global step without levels (problem::Plan::global; needs levels == 1), and the coefficients of
// turbulent mixing [base, longitudinal, transverse, smagorinsky] (diffusion::Mixing), or NULL.
FU_R25_API int fu_gpu_r25_set_scheme(void* engine, int global_step, const double* mixing);

// Once, right after `create` and before `limits`, with or without stage lines: the number of stage
// lines and, rising, the faces whose flow changes within a global step (those of stage lines, and
// those of normal depth in a plain plan with several levels). The ledger adds these up as they go.
FU_R25_API int fu_gpu_r25_set_stage_lines(void* engine, uint64_t n_lines, uint64_t n_moved,
                                          const uint32_t* moved_faces);
// Before each `limits` of a mesh with stage lines: the stage of every line in the last global step
// and in the next (n_lines each).
FU_R25_API int fu_gpu_r25_set_stages(void* engine, const double* last, const double* next);

// Engine::limits for one global step: `source` is the rate of each source cell (n_sources) and `inflow_total`
// the flow of every inflow line (n_inflows), both already read from their series by the host.
// Shares the boundary flows, finds the active cells (wet, always, and three rings; every cell in
// a plan with rain), keeps the edge
// flows from before the step and writes the shortest cell limit to `least`.
FU_R25_API int fu_gpu_r25_limits(void* engine, const double* source, const double* inflow_total,
                                 double* least);
// Engine::step: one global step of `g` seconds after `limits`. `again` after a refusal, which
// keeps the levels. Writes 1 to `accepted` when the step stands, 0 when it is refused with the
// state as it was. `rain_mean` holds the mean rate of each column over the step, ft/s
// (rain_columns). When raining, NULL reuses the last upload. Pass raining=0 during warm-up.
FU_R25_API int fu_gpu_r25_step(void* engine, double g, int again, int raining, const double* rain_mean, int* accepted);

// Optional ABI 3 extension: the rain taken (ft3/s) on the last attempt, nc doubles.
FU_R25_API int fu_gpu_r25_read_rain_flow(void* engine, double* flow);
// The limits of the last `limits` call (nc), the cell levels (nc) and the face levels (nf) of the
// last step, for tests. Any output may be NULL.
FU_R25_API int fu_gpu_r25_read_diag(void* engine, double* limit, uint8_t* level, uint8_t* face_level);

#ifdef __cplusplus
}
#endif
