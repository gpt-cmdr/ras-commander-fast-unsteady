// MIT License — VRAM-resident SWE-ELM / SWE-LIA step engine (one 2D area, FP64).
//
// One timestep of the host engine `swe_elm::step::SweElm::advance` on the device:
//   1. Opening state: the iterate starts from the accepted stage with this step's ghost stages and
//      from the carried face velocities; the terminal fields start from the accepted ones.
//   2. Outer sweeps: normal-depth boundary refresh, (SWE-ELM) node velocity fit, face sections
//      from the face tables, the momentum start (SWE-LIA: the face's carried velocity; SWE-ELM:
//      the characteristic departure sampled from the accepted terminal fields), the Manning
//      friction factor, the continuity targets with frozen transport outside a partial grid,
//      boundary-line and rain terms.
//   3. Inner Newton loop on the masked full-size SPD system (inactive rows are identity rows
//      with a zero right-hand side): residual depth test, in-VRAM Galerkin refresh on the first
//      solve of a sweep and diagonal refresh after it, AGMG Krylov solve, correction of the
//      active rows.
//   4. Face velocities, terminal face midpoints and (SWE-ELM) node sectors, the stage-change
//      test, and either acceptance or the reselection of the partial grid (5 halo layers, 30 %
//      cap) with the discharge of the faces leaving it frozen.
// The host reads back the accepted state; it prescribes the boundary faces and the rain. On a
// step coupled to a structure connection it also names the structure's perimeter faces (wet
// walls that keep momentum and friction), prescribes the structure flows on the connection
// faces, and the step opens on the previous-stage selection (`PartialGrid::from_previous_stage`).

#ifndef FU_GPU_AGMG_EXPORTS
#define FU_GPU_AGMG_EXPORTS
#endif
#include "agmg_plugin.h"
#include "agmg_internal.h"
#include "cuda_device_scope.h"
#include "env_settings.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cub/block/block_scan.cuh>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_swe_last_error;

void set_swe_error(std::string* slot, const std::string& msg) {
    g_swe_last_error = msg;
    if (slot) *slot = msg;
}

int32_t swe_cuda_fail(std::string* slot, cudaError_t err, const char* expr, int line) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error at swe_vram_engine.cu:%d (%s): %s", line, expr,
                  cudaGetErrorString(err));
    set_swe_error(slot, buf);
    return FU_GPU_AGMG_ERR_CUDA;
}

#define SWE_TRY(slot_ptr, call)                                       \
    do {                                                              \
        cudaError_t err__ = (call);                                   \
        if (err__ != cudaSuccess) {                                   \
            return swe_cuda_fail((slot_ptr), err__, #call, __LINE__); \
        }                                                             \
    } while (0)

// Returns `wrap(error)` from an entry point whose device could not be selected.
#define SWE_ON_DEVICE(scope, wrap)                                                                      \
    do {                                                                                                \
        if ((scope).status() != cudaSuccess)                                                            \
            return wrap(swe_cuda_fail(&h->last_error, (scope).status(), "select the device", __LINE__)); \
    } while (0)

constexpr double DEFAULT_MANNING_SCALE = 0.6729843849755062;  // 0.3048^(1/3)
constexpr double MINIMUM_RADIUS = 1e-6;
constexpr double RESIDUAL_AREA_FRACTION = 0.1;
constexpr double TRACE_EPSILON_SQUARED = 1e-12;
constexpr double EDGE_FRACTION_EPSILON = 1e-6;
constexpr int32_t TRACE_LIMIT = 1 << 20;
constexpr int HALO_LAYERS = 5;
constexpr double MAX_CELL_FRACTION = 0.3;
constexpr int BLOCK = 256;
// Relative residual the multigrid pressure solves end at. HEC-RAS factors these systems, and cells
// that don't settle amplify what a looser solve leaves until a step takes another number of
// iterations: on one 508k-cell window 19 of 1,081 steps do at 1e-10, and none at 1e-11.
constexpr double SWE_PRESSURE_TOL = 1e-12;
// The general default of `FAST_UNSTEADY_GPU_AMG_TOL`, which this engine doesn't use for multigrid.
constexpr double AGMG_DEFAULT_TOL = 1e-9;
// Certified stop of the pressure solves (opt-in with multigrid): the largest estimated stage error of a correction (ft)
// and of the face velocities it sets (ft/s). See `step_cert_tol`.
constexpr double SWE_CERT_TOL = 1e-6;
constexpr double SWE_CERT_VTOL = 1e-5;
// What `FAST_UNSTEADY_GPU_PRECOND=jacobi` multiplies the tolerances of a pressure solve by.
constexpr double SWE_JACOBI_TIGHTEN = 1e-2;

struct ArgMax {
    double value;
    int32_t cell;
    int32_t error;
};

inline int blocks_for(int64_t n) {
    return static_cast<int>(std::max<int64_t>(1, (n + BLOCK - 1) / BLOCK));
}

// ----------------------------------------------------------------------------------------------
// Device helpers: tables and face stages
// ----------------------------------------------------------------------------------------------

// First row of `curve` (stride `cols`) at or above `z`: `partition_point(row[0] < z)`.
__device__ __forceinline__ int first_at_or_above(const float* curve, int cols, int rows, double z) {
    int lo = 0, hi = rows;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (static_cast<double>(curve[mid * cols]) < z) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ void cell_storage(const float* curve, int rows, double surface, double z,
                                             double& volume, double& slope) {
    if (rows == 0 || isnan(z)) {
        volume = 0.0;
        slope = 0.0;
        return;
    }
    int upper = first_at_or_above(curve, 2, rows, z);
    if (upper < 1) upper = 1;
    const double l0 = curve[(upper - 1) * 2];
    const double l1 = curve[(upper - 1) * 2 + 1];
    if (upper < rows) {
        const double h0 = curve[upper * 2];
        const double h1 = curve[upper * 2 + 1];
        slope = (h1 - l1) / (h0 - l0);
    } else {
        slope = surface;
    }
    volume = (z <= static_cast<double>(curve[0])) ? 0.0 : l1 + (z - l0) * slope;
}

struct Section {
    double area;
    double manning_n;
    double radius;
    double perimeter;
};

__device__ __forceinline__ double knot_radius(const float* knot) {
    const float area = knot[1];
    const float perimeter = knot[2];
    return perimeter > 0.0f ? static_cast<double>(area / perimeter) : 0.0;
}

__device__ __forceinline__ double roughness(double n, double scale) {
    return static_cast<double>(static_cast<float>(n * scale));
}

// Cut tables retain their four-column layout. Immutable tables share three
// geometry columns, with an independent roughness value at every knot.
template <int Stride>
__device__ Section face_section(const float* curve, const float* tab_n, int rows, double length, double z, double scale) {
    auto manning = [&](int i) { return roughness(Stride == 4 ? curve[4 * i + 3] : tab_n[i], scale); };
    Section s{};
    if (rows == 0 || isnan(z)) return s;
    const float* first = curve;
    if (z <= static_cast<double>(first[0])) {
        s.perimeter = first[2];
        s.area = first[1];
        s.manning_n = manning(0);
        s.radius = knot_radius(first);
        return s;
    }
    const int upper = first_at_or_above(curve, Stride, rows, z);
    const float* low = curve + (upper - 1) * Stride;
    const double low_radius = knot_radius(low);
    if (upper < rows) {
        const float* high = curve + upper * Stride;
        const double fraction =
            (static_cast<double>(high[0]) - z) / (static_cast<double>(low[0]) - static_cast<double>(high[0]));
        const double high_radius = knot_radius(high);
        const double lower_n = manning(upper - 1);
        const double upper_n = manning(upper);
        s.area = static_cast<double>(high[1]) +
                 (static_cast<double>(high[1]) - static_cast<double>(low[1])) * fraction;
        s.perimeter = static_cast<double>(high[2]) +
                      (static_cast<double>(high[2]) - static_cast<double>(low[2])) * fraction;
        s.manning_n = upper_n + (upper_n - lower_n) * fraction;
        s.radius = high_radius + (high_radius - low_radius) * fraction;
        return s;
    }
    const double depth = z - static_cast<double>(low[0]);
    s.perimeter = low[2];
    s.area = static_cast<double>(low[1]) + depth * length;
    s.radius = low_radius > 0.0 ? low_radius * s.area / static_cast<double>(low[1]) : depth;
    s.manning_n = manning(upper - 1);
    return s;
}

__device__ __forceinline__ double bed_limited_face_stage(double s0, double s1, double i0, double i1,
                                                         double face_invert) {
    const bool first_high = s0 >= s1;
    const double upper = first_high ? s0 : s1;
    const double lower_stage = first_high ? s1 : s0;
    const double high_invert = first_high ? i0 : i1;
    const double low_invert = first_high ? i1 : i0;
    const double bed_difference = high_invert - low_invert;
    const double depth = upper - high_invert;
    const double transition = bed_difference + bed_difference;
    if (bed_difference <= 0.0 || upper <= face_invert || depth >= transition) return upper;
    const double base = fmax(face_invert, lower_stage);
    const double base_depth = base - high_invert;
    const double limited = base + (depth * depth - base_depth * base_depth) / transition;
    const double interpolated =
        depth > bed_difference
            ? ((transition - depth) * limited + (depth - bed_difference) * upper) / bed_difference
            : limited;
    return fmin(upper, interpolated);
}

// `swe_elm::ordered_row_product` over `n` terms.
template <typename Scalar = double, typename Term>
__device__ __forceinline__ Scalar ordered_row_product(int n, Term term) {
    const int tail = n - n % 4;
    Scalar dot{};
    for (int i = 0; i < tail; i += 4) {
        const Scalar even = term(i) + term(i + 2);
        const Scalar odd = term(i + 1) + term(i + 3);
        dot = dot + (even + odd);
    }
    for (int i = n - 1; i >= tail; --i) dot = dot + term(i);
    return dot;
}

// ----------------------------------------------------------------------------------------------
// Device mesh
// ----------------------------------------------------------------------------------------------

struct DevMesh {
    int32_t C, P, F, N;
    int32_t local_inertia;
    double gravity;
    double theta = 1.0;
    double manning_scale;
    const float* cell_min;
    const float* cell_surface;
    const int32_t* vol_ptr;
    const float* vol;
    const int32_t* ring_ptr;
    const int32_t* ring_face;
    const int32_t* ring_orient;
    const double* ring_edge;
    const int32_t* face_cells;
    const int32_t* face_points;
    const double* normal;
    const float* face_length;
    const float* face_min;
    const double* inv_dist;
    const double* inv_length;
    const int32_t* tab_ptr;
    const float* tab_geom;
    float* tab_n;
    // Mutable crest tables of an open breach (`fu_gpu_swe_set_cut_faces`): per-face
    // slot into `cut_ptr`/`cut_tab`, -1 where the mesh's own table stands.
    const int32_t* cut_slot;
    const int32_t* cut_ptr;
    const float* cut_tab;
    const int32_t* tangent_face;
    const double* tangent_coef;
    const int32_t* boundary_side;
    const int32_t* upper_row_ptr;
    const int32_t* upper_col;
    const int32_t* face_slot;
    const int32_t* slot_face;
    // Per physical row: the upper slots of the earlier rows that name it, in row order (the
    // reflected half of the host's symmetric product).
    const int32_t* lower_ptr;
    const int32_t* lower_slot;
    const int32_t* lower_row;
    const int32_t* nfit_ptr;
    const int32_t* nfit_face;
    const double* nfit_weight;
    const int32_t* fan_ptr;
    const int32_t* fan_face;
    const int32_t* fan_next;
    const int32_t* fan_cell_ptr;
    const int32_t* fan_cell;
    const uint8_t* fan_perimeter;
};

// Physical cell and outward sign of a perimeter face, or -1.
__device__ __forceinline__ int boundary_cell(const DevMesh& m, int f, int& sign) {
    const int a = m.face_cells[2 * f];
    const int b = m.face_cells[2 * f + 1];
    const bool pa = a < m.P;
    const bool pb = b < m.P;
    if (pa && !pb) {
        sign = 1;
        return a;
    }
    if (!pa && pb) {
        sign = -1;
        return b;
    }
    sign = 0;
    return -1;
}

__device__ __forceinline__ Section table_section(const DevMesh& m, int f, double z) {
    if (m.cut_slot && m.cut_slot[f] >= 0) {
        const int slot = m.cut_slot[f];
        const int start = m.cut_ptr[slot];
        const int rows = m.cut_ptr[slot + 1] - start;
        return face_section<4>(m.cut_tab + 4 * start, nullptr, rows, static_cast<double>(m.face_length[f]), z,
                            m.manning_scale);
    }
    const int start = m.tab_ptr[f];
    const int rows = m.tab_ptr[f + 1] - start;
    return face_section<3>(m.tab_geom + 3 * start, m.tab_n + start, rows,
                           static_cast<double>(m.face_length[f]), z, m.manning_scale);
}

__device__ __forceinline__ void storage_of(const DevMesh& m, int c, double z, double& volume, double& slope) {
    const int start = m.vol_ptr[c];
    cell_storage(m.vol + 2 * start, m.vol_ptr[c + 1] - start, static_cast<double>(m.cell_surface[c]), z,
                 volume, slope);
}

// ----------------------------------------------------------------------------------------------
// Characteristic trace (SWE-ELM): `swe_elm::advection` on the device.
// ----------------------------------------------------------------------------------------------

struct TracePoint {
    int32_t node;      // >= 0: a node; -1: a face point
    int32_t face;
    double fraction;
};

struct Departure {
    int32_t cell;
    TracePoint entry;
    TracePoint exit;
    double travel_fraction;
};

__device__ __forceinline__ double oriented_fraction(double fraction, int orientation) {
    return orientation < 0 ? 1.0 - fraction : fraction;
}

// 0 miss, 1 edge, 2 vertex, 3 collinear.
__device__ int ray_crossing(double rx, double ry, double vx, double vy, double ex, double ey,
                            double& fraction, double& seconds) {
    const double speed_squared = vx * vx + vy * vy;
    const double length_squared = ex * ex + ey * ey;
    const double determinant = vx * ey - vy * ex;
    const double travel_threshold = TRACE_EPSILON_SQUARED * length_squared;
    if (determinant * determinant > (TRACE_EPSILON_SQUARED * speed_squared) * length_squared) {
        fraction = (vx * ry - vy * rx) / determinant;
        if (fraction <= -EDGE_FRACTION_EPSILON || fraction >= 1.0 + EDGE_FRACTION_EPSILON) return 0;
        seconds = (ex * ry - ey * rx) / determinant;
        if ((seconds * fabs(seconds)) * speed_squared <= travel_threshold) return 0;
        return (fraction >= EDGE_FRACTION_EPSILON && fraction <= 1.0 - EDGE_FRACTION_EPSILON) ? 1 : 2;
    }
    const double projection = ex * rx + ey * ry;
    if (projection * projection < (0.999999999999 * length_squared) * (rx * rx + ry * ry)) return 0;
    const double along = projection / length_squared;
    const double time_per_fraction = (ex * vx + ey * vy) / speed_squared;
    if (time_per_fraction > 0.0) {
        fraction = 1.0;
        seconds = (1.0 - along) * time_per_fraction;
    } else {
        fraction = 0.0;
        seconds = -(along * time_per_fraction);
    }
    return ((seconds * fabs(seconds)) * speed_squared > travel_threshold) ? 3 : 0;
}

__device__ bool first_crossing(const DevMesh& m, int cell, const TracePoint& entry, double vx, double vy,
                               TracePoint& exit, double& seconds) {
    const int r0 = m.ring_ptr[cell];
    const int r1 = m.ring_ptr[cell + 1];
    double rx = 0.0, ry = 0.0;
    for (int k = r0; k < r1; ++k) {
        const double dx = m.ring_edge[2 * k];
        const double dy = m.ring_edge[2 * k + 1];
        const int face = m.ring_face[k];
        const int orient = m.ring_orient[k];
        if (entry.node < 0 && face == entry.face) {
            const double w = oriented_fraction(entry.fraction, orient);
            rx += w * dx;
            ry += w * dy;
            break;
        }
        if (entry.node >= 0 && m.face_points[2 * face + (orient < 0 ? 1 : 0)] == entry.node) break;
        rx += dx;
        ry += dy;
    }
    for (int k = r0; k < r1; ++k) {
        const double ex = m.ring_edge[2 * k];
        const double ey = m.ring_edge[2 * k + 1];
        const int face = m.ring_face[k];
        const int orient = m.ring_orient[k];
        double fraction = 0.0, secs = 0.0;
        const int hit = ray_crossing(rx, ry, vx, vy, ex, ey, fraction, secs);
        if (hit == 1) {
            exit.node = -1;
            exit.face = face;
            exit.fraction = oriented_fraction(fraction, orient);
            seconds = secs;
            return true;
        }
        if (hit == 2 || hit == 3) {
            const double native = oriented_fraction(fraction, orient);
            exit.node = m.face_points[2 * face + (native > 0.5 ? 1 : 0)];
            exit.face = -1;
            exit.fraction = 0.0;
            seconds = secs;
            return true;
        }
        rx -= ex;
        ry -= ey;
    }
    return false;
}

// `TerminalVelocityFit::node_trace_host`: false when the node has no fan cell at all.
__device__ bool node_trace_host(const DevMesh& m, int node, double u, double v, int& cell, bool& continues) {
    const int s0 = m.fan_ptr[node];
    const int n = m.fan_ptr[node + 1] - s0;
    const int c0 = m.fan_cell_ptr[node];
    const int cells = m.fan_cell_ptr[node + 1] - c0;
    const double tolerance = 1e-12 * (u * u + v * v);
    const int offset = m.fan_perimeter[node] ? 1 : 0;
    auto signed_projection = [&](int i) {
        const int face = m.fan_face[s0 + i];
        const double projection = m.normal[2 * face] * u + m.normal[2 * face + 1] * v;
        const double signed_square = projection * fabs(projection);
        return m.fan_next[s0 + i] == 1 ? signed_square : -signed_square;
    };
    const int top = n - offset;
    for (int i = top - 1; i >= 0; --i) {
        if (signed_projection(i) <= tolerance && signed_projection((i + 1) % n) >= -tolerance) {
            cell = m.fan_cell[c0 + i + offset];
            continues = true;
            return true;
        }
    }
    if (cells == 0) return false;
    cell = m.fan_cell[c0];
    continues = false;
    return true;
}

// 0: no departure (stationary); 1: departure; < 0: error code (negated).
__device__ int trace_departure(const DevMesh& m, int face, double seconds, const double* nodes, Departure& out) {
    TracePoint entry{-1, face, 0.5};
    double remaining = seconds;
    for (int32_t guard = 0; guard < TRACE_LIMIT; ++guard) {
        double vx, vy;
        if (entry.node < 0) {
            const int p0 = m.face_points[2 * entry.face];
            const int p1 = m.face_points[2 * entry.face + 1];
            const double w = entry.fraction;
            vx = -((1.0 - w) * nodes[2 * p0] + w * nodes[2 * p1]);
            vy = -((1.0 - w) * nodes[2 * p0 + 1] + w * nodes[2 * p1 + 1]);
        } else {
            vx = -nodes[2 * entry.node];
            vy = -nodes[2 * entry.node + 1];
        }
        if (vx * vx + vy * vy < TRACE_EPSILON_SQUARED) return 0;
        int cell;
        bool continues;
        if (entry.node < 0) {
            const double projection = m.normal[2 * entry.face] * vx + m.normal[2 * entry.face + 1] * vy;
            const bool toward_right =
                projection * fabs(projection) > TRACE_EPSILON_SQUARED * (vx * vx + vy * vy);
            cell = m.face_cells[2 * entry.face + (toward_right ? 1 : 0)];
            continues = true;
        } else if (!node_trace_host(m, entry.node, vx, vy, cell, continues)) {
            return -FU_GPU_SWE_ERR_TRACE_SECTOR;
        }
        TracePoint exit{};
        double secs = 0.0;
        const bool crossed = continues && cell < m.P && first_crossing(m, cell, entry, vx, vy, exit, secs);
        if (!crossed) {
            out.cell = cell;
            out.entry = entry;
            out.exit = entry;
            out.travel_fraction = 0.0;
            return 1;
        }
        if (remaining < secs) {
            out.cell = cell;
            out.entry = entry;
            out.exit = exit;
            out.travel_fraction = remaining / secs;
            return 1;
        }
        const double next = remaining - secs;
        if (next >= remaining) return -FU_GPU_SWE_ERR_TRACE_TIME;
        remaining = next;
        entry = exit;
    }
    return -FU_GPU_SWE_ERR_TRACE_LIMIT;
}

// Node sector vector of `cell` in `node`'s fan, if the fan holds the cell.
__device__ __forceinline__ bool node_sample(const DevMesh& m, const double* nodev, int node, int cell,
                                            double& x, double& y) {
    const int c0 = m.fan_cell_ptr[node];
    const int c1 = m.fan_cell_ptr[node + 1];
    for (int k = c0; k < c1; ++k) {
        if (m.fan_cell[k] == cell) {
            x = nodev[2 * k];
            y = nodev[2 * k + 1];
            return true;
        }
    }
    return false;
}

__device__ void face_sample(const DevMesh& m, const double* mid, const double* nodev, int cell, int face,
                            double fraction, double& x, double& y) {
    const int side = m.face_cells[2 * face] != cell ? 1 : 0;
    const double mx = mid[4 * face + 2 * side];
    const double my = mid[4 * face + 2 * side + 1];
    const int node = m.face_points[2 * face + (fraction > 0.5 ? 1 : 0)];
    double ex, ey;
    if (!node_sample(m, nodev, node, cell, ex, ey) || fraction == 0.5) {
        x = mx;
        y = my;
        return;
    }
    double middle_weight, node_weight;
    if (fraction < 0.5) {
        middle_weight = fraction;
        node_weight = 0.5 - fraction;
    } else {
        middle_weight = 1.0 - fraction;
        node_weight = fraction - 0.5;
    }
    x = 2.0 * (middle_weight * mx + node_weight * ex);
    y = 2.0 * (middle_weight * my + node_weight * ey);
}

__device__ void point_sample(const DevMesh& m, const double* mid, const double* nodev, int cell,
                             const TracePoint& p, double& x, double& y) {
    if (p.node < 0) {
        face_sample(m, mid, nodev, cell, p.face, p.fraction, x, y);
    } else if (!node_sample(m, nodev, p.node, cell, x, y)) {
        x = 0.0;
        y = 0.0;
    }
}

// ----------------------------------------------------------------------------------------------
// Kernels
// ----------------------------------------------------------------------------------------------

__global__ void k_fill_nan(int n, double* stage) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) stage[i] = __longlong_as_double(0x7ff8000000000000LL);
}

__global__ void k_bnd_scatter(int nb, const FuGpuSweBoundaryFace* bnd, int32_t* face_bnd) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nb) return;
    face_bnd[bnd[e].face] = e;
}

// `set_ghost_stages`.
__global__ void k_ghosts(DevMesh m, const int32_t* face_bnd, const FuGpuSweBoundaryFace* bnd, double* stage,
                         int floor_walls, int floor_flow) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    int sign;
    const int cell = boundary_cell(m, f, sign);
    if (cell < 0) return;
    const int ghost = m.face_cells[2 * f + (sign > 0 ? 1 : 0)];
    const double invert = static_cast<double>(m.face_min[f]);
    const int e = face_bnd[f];
    double value;
    if (e < 0) {
        value = floor_walls ? fmax(stage[cell], invert) : stage[cell];
    } else {
        switch (bnd[e].kind) {
            case FU_GPU_SWE_BC_STAGE: value = bnd[e].elevation; break;
            case FU_GPU_SWE_BC_NORMAL:
            case FU_GPU_SWE_BC_CONNECTION: value = floor_walls ? fmax(stage[cell], invert) : stage[cell]; break;
            default: value = floor_walls && floor_flow ? fmax(stage[cell], invert) : stage[cell]; break;
        }
    }
    stage[ghost] = value;
}

// Normal-depth faces: the section and discharge of this sweep's boundary stage. A flow face that
// carries zero flow only reports that stage (`nd_stage`); its section stays as prescribed.
__global__ void k_normal_depth(DevMesh m, int nb, FuGpuSweBoundaryFace* bnd, const double* prev,
                               const double* iter, double* nd_stage, int sweep) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nb) return;
    const bool zero_flow = bnd[e].kind == FU_GPU_SWE_BC_FLOW && bnd[e].discharge == 0.0;
    if (!zero_flow && bnd[e].kind != FU_GPU_SWE_BC_NORMAL) return;
    FuGpuSweBoundaryFace b = bnd[e];
    const double invert = static_cast<double>(m.face_min[b.face]);
    const double old_ghost = fmax(prev[b.cell], invert);
    const double stage = sweep == 1 ? old_ghost : 0.5 * old_ghost + 0.5 * iter[b.cell];
    nd_stage[e] = stage;
    if (zero_flow) return;
    b.elevation = fmax(stage, invert);
    const Section s = table_section(m, b.face, b.elevation);
    b.area = s.area;
    b.manning_n = s.manning_n;
    b.radius = s.radius;
    const double slope = b.energy_slope;
    if (s.area > 0.0 && s.manning_n > 0.0 && s.radius > 0.0 && slope > 1e-10) {
        const double power = pow(s.radius, 2.0 / 3.0);
        const double conveyance = (power * s.area) / s.manning_n;
        b.discharge = ((static_cast<double>(b.outward_sign) * conveyance) * slope) / sqrt(slope);
    } else {
        b.discharge = 0.0;
    }
    bnd[e] = b;
}

// Accumulate both fits in exactly the scalar grouping, gathering the trace once.
struct FitPair {
    double x, y;
    __device__ FitPair operator+(FitPair other) const { return {x + other.x, y + other.y}; }
};

// SWE-ELM node velocities from the trace velocity 0.5 carry + 0.5 iterate.
__global__ void k_node_fit(DevMesh m, const double* carry, const double* iter_nv, double* nodes,
                           const uint8_t* node_mask, int partial) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= m.N) return;
    if (partial && !node_mask[n]) return;
    const int r0 = m.nfit_ptr[n];
    const int len = m.nfit_ptr[n + 1] - r0;
    const FitPair fit = ordered_row_product<FitPair>(len, [&](int i) {
        const int face = m.nfit_face[r0 + i];
        const double trace = 0.5 * carry[face] + 0.5 * iter_nv[face];
        const double* w = m.nfit_weight + 2 * (r0 + i);
        return FitPair{w[0] * trace, w[1] * trace};
    });
    nodes[2 * n] = fit.x;
    nodes[2 * n + 1] = fit.y;
}

struct Momentum {
    double normal = 1.0, tangent = 0.0;
    double wind_x = 0.0, wind_y = 0.0;
    const double* factors = nullptr;
    double* friction = nullptr;
};

// A null list denotes the ordinary dense grid. Lists contain increasing global IDs.
struct SweList {
    const int* ids;
    int size;
    __device__ int index() const {
        const int k = blockIdx.x * blockDim.x + threadIdx.x;
        return k < size ? (ids ? ids[k] : k) : -1;
    }
};

// Independent per-tile counts, a single CTA prefix, then a stable local prefix. The tile
// list also keeps each CG reduction at exactly its original global block and lane.
__global__ void k_tile_counts(int n, const uint8_t* flags, int* offsets) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    int count = __syncthreads_count(i < n && flags[i]);
    if (!threadIdx.x) offsets[blockIdx.x] = count;
}

__global__ void k_tile_prefix(int n, int* offsets, int* tiles, int* sizes) {
    using Scan = cub::BlockScan<int, BLOCK>;
    __shared__ typename Scan::TempStorage temp;
    int base = 0, nt = 0;
    for (int start = 0; start < n; start += BLOCK) {
        int t = start + threadIdx.x;
        int count = t < n ? offsets[t] : 0;
        int pos, total;
        Scan(temp).ExclusiveSum(count, pos, total);
        if (t < n) offsets[t] = base + pos;
        base += total;
        __syncthreads();
        if (tiles) {
            Scan(temp).ExclusiveSum(int(count != 0), pos, total);
            if (count) tiles[nt + pos] = t;
            nt += total;
            __syncthreads();
        }
    }
    if (!threadIdx.x) { sizes[0] = base; sizes[1] = nt; }
}

__global__ void k_make_list(int n, const uint8_t* flags, const int* offsets, int* ids) {
    using Scan = cub::BlockScan<int, BLOCK>;
    __shared__ typename Scan::TempStorage temp;
    int i = blockIdx.x * BLOCK + threadIdx.x;
    int flag = i < n && flags[i], pos;
    Scan(temp).ExclusiveSum(flag, pos);
    if (flag) ids[offsets[blockIdx.x] + pos] = i;
}

struct FaceArgs {
    const int32_t* face_bnd;
    const FuGpuSweBoundaryFace* bnd;
    const double* prev;
    const double* iter;
    const double* carry;
    const double* mid_prev;
    const double* mid_iter;
    const double* nodev_prev;
    const double* nodes;
    const uint8_t* face_mask;
    const uint8_t* structure;  // perimeter faces of a structure connection (coupled step)
    double* area;
    double* b;
    double* gamma;
    double* known;
    double* weight;
    int32_t* error;
    double seconds;
    int sweep;
    int partial;
};

// Face sections of every face, and the momentum of the faces of this sweep.
__device__ Section face_section(const DevMesh& m, const FaceArgs& a, int f) {
    int sign;
    const int cell = boundary_cell(m, f, sign);
    const int e = a.face_bnd[f];
    const bool structure = a.structure[f] != 0;
    Section s;
    if ((e >= 0 && a.bnd[e].kind == FU_GPU_SWE_BC_CONNECTION) || (structure && e < 0)) {
        // Structure perimeter faces take the higher time-averaged side, including the ghost
        // floored at the face invert.
        const int c0 = m.face_cells[2 * f];
        const int c1 = m.face_cells[2 * f + 1];
        const double left = 0.5 * a.prev[c0] + 0.5 * a.iter[c0];
        const double right = 0.5 * a.prev[c1] + 0.5 * a.iter[c1];
        s = table_section(m, f, fmax(left, right));
    } else if (e >= 0) {
        s.area = a.bnd[e].area;
        s.manning_n = a.bnd[e].manning_n;
        s.radius = a.bnd[e].radius;
    } else if (cell >= 0) {
        s = table_section(m, f, 0.5 * a.prev[cell] + 0.5 * a.iter[cell]);
    } else {
        const int c0 = m.face_cells[2 * f];
        const int c1 = m.face_cells[2 * f + 1];
        const double stage = bed_limited_face_stage(
            0.5 * a.prev[c0] + 0.5 * a.iter[c0], 0.5 * a.prev[c1] + 0.5 * a.iter[c1],
            static_cast<double>(m.cell_min[c0]), static_cast<double>(m.cell_min[c1]),
            static_cast<double>(m.face_min[f]));
        s = table_section(m, f, stage);
    }
    return s;
}

// B in the pressure equation includes the old stage gradient. Keep the
// departure itself in d_b: the velocity carried by an interior face uses
// the whole new gradient, so subtracting the old term back would lose bits.
__device__ __forceinline__ double pressure_b(const DevMesh& m, int f, const double* prev,
                                              double seconds, double departure) {
    if (m.theta == 1.0) return departure;
    const double drop = prev[m.face_cells[2 * f]] - prev[m.face_cells[2 * f + 1]];
    return departure + m.gravity * ((1.0 - m.theta) * seconds) * drop * m.inv_dist[f];
}

// On sweep one, interior stages are still the accepted stages. The face
// stage cannot exceed the higher side. Only skip a zero-area first knot
// when the first velocity sample would terminate the trace as stationary.
// Moving dry fronts still trace and report errors. Never infer dryness from
// the invert alone, or drop the later tangent fit of a dry face.
__device__ bool stationary_dry(const DevMesh& m, const FaceArgs& a, int f) {
    int l = m.face_cells[2 * f], r = m.face_cells[2 * f + 1];
    if (l >= m.P || r >= m.P || a.face_bnd[f] >= 0 || a.structure[f] || m.cut_slot[f] >= 0) return false;
    int k = m.tab_ptr[f];
    if (k == m.tab_ptr[f + 1]) return false;
    const float* knot = m.tab_geom + 3 * k;
    double left = 0.5 * a.prev[l] + 0.5 * a.iter[l];
    double right = 0.5 * a.prev[r] + 0.5 * a.iter[r];
    if (!(left <= knot[0] && right <= knot[0] && knot[1] == 0.0f && isfinite(m.inv_dist[f]))) return false;
    int p = m.face_points[2 * f], q = m.face_points[2 * f + 1];
    double x = 0.5 * a.nodes[2 * p] + 0.5 * a.nodes[2 * q];
    double y = 0.5 * a.nodes[2 * p + 1] + 0.5 * a.nodes[2 * q + 1];
    return x * x + y * y < TRACE_EPSILON_SQUARED;
}

// The step prologue zeroes area, weight and known. Only b and gamma need
// resetting. Independent face writes permit any order between blocks.
__global__ void k_pack_momentum(DevMesh m, FaceArgs a, int* faces, int* size) {
    using Scan = cub::BlockScan<int, BLOCK>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int base;
    int f = blockIdx.x * BLOCK + threadIdx.x;
    bool skip = f < m.F && stationary_dry(m, a, f);
    if (skip) a.b[f] = a.gamma[f] = 0.0;
    int live = f < m.F && !skip, pos, total;
    Scan(temp).ExclusiveSum(live, pos, total);
    if (!threadIdx.x && total) base = atomicAdd(size, total);
    __syncthreads();
    if (live) faces[base + pos] = f;
}

template <bool forced>
__global__ void k_faces(DevMesh m, FaceArgs a, SweList list, Momentum forcing, const int* count = nullptr) {
    if (count) list.size = *count;
    const int f = list.index();
    if (f < 0) return;
    int sign;
    const int cell = boundary_cell(m, f, sign);
    const int e = a.face_bnd[f];
    const bool structure = a.structure[f] != 0;
    Section s = face_section(m, a, f);
    a.area[f] = s.area;
    if (a.partial && !a.face_mask[f]) return;

    // Ordinary walls carry no momentum. Native traces the perimeter faces of a structure
    // connection and applies friction to them wherever they are wet.
    const bool no_advection = cell >= 0 && e < 0 && !structure;
    double b = 0.0;
    if (!no_advection) {
        if (m.local_inertia) {
            b = a.carry[f];
            if constexpr (forced) {
                if (forcing.tangent != 0.0) {
                    const double* p = a.mid_prev + 4 * f;
                    const double u = (p[0] + p[2]) * 0.5;
                    const double v = (p[1] + p[3]) * 0.5;
                    const double tangent = -(m.normal[2 * f + 1] * u) + m.normal[2 * f] * v;
                    b = b * forcing.normal + tangent * forcing.tangent;
                }
            }
        } else {
            Departure d;
            const int rc = trace_departure(m, f, a.seconds, a.nodes, d);
            if (rc < 0) {
                atomicCAS(a.error, 0, -rc);
                return;
            }
            if (rc == 1) {
                double ex, ey, xx, xy;
                point_sample(m, a.mid_prev, a.nodev_prev, d.cell, d.entry, ex, ey);
                point_sample(m, a.mid_prev, a.nodev_prev, d.cell, d.exit, xx, xy);
                const double w = d.travel_fraction;
                const double u = (1.0 - w) * ex + w * xx;
                const double v = (1.0 - w) * ey + w * xy;
                b = m.normal[2 * f] * u + m.normal[2 * f + 1] * v;
                if constexpr (forced) {
                    if (forcing.tangent != 0.0) {
                        const double tangent = -(m.normal[2 * f + 1] * u) + m.normal[2 * f] * v;
                        b = b * forcing.normal + tangent * forcing.tangent;
                    }
                }
            }
        }
    }
    if constexpr (forced) {
        if (forcing.friction) {
            double* t = forcing.friction + 3ull * f;
            t[0] = t[1] = t[2] = 0.0;
        }
    }
    double gamma = 0.0;
    if (!no_advection && s.radius > MINIMUM_RADIUS) {
        const double power = pow(s.radius, 4.0 / 3.0);
        const double* p = a.mid_prev + 4 * f;
        double speed;
        if (a.sweep == 1) {
            const double u = (p[0] + p[2]) * 0.5;
            const double v = (p[1] + p[3]) * 0.5;
            speed = sqrt(u * u + v * v);
        } else {
            const double* q = a.mid_iter + 4 * f;
            const double u = (((p[0] + p[2]) + q[0]) + q[2]) * 0.25;
            const double v = (((p[1] + p[3]) + q[1]) + q[3]) * 0.25;
            speed = sqrt(u * u + v * v);
        }
        const double gravity_step = m.gravity * a.seconds;
        if constexpr (forced) {
            if (forcing.factors) s.manning_n *= forcing.factors[f];
            if (forcing.friction) {
                double* t = forcing.friction + 3ull * f;
                t[0] = s.radius;
                t[1] = s.manning_n;
                t[2] = speed;
            }
        }
        const double drag = ((s.manning_n * s.manning_n) * gravity_step) * speed;
        gamma = power / (drag + power);
    }
    if constexpr (forced) {
        if (!no_advection && (forcing.wind_x != 0.0 || forcing.wind_y != 0.0)) {
            const double width = e >= 0 ? static_cast<double>(m.face_length[f]) : s.perimeter;
            const double depth = s.area / width;
            if (depth > 0.0) {
                b += (forcing.wind_x * m.normal[2 * f] + forcing.wind_y * m.normal[2 * f + 1]) * a.seconds / depth;
            }
        }
    }
    const double implicit = m.theta * a.seconds;
    const double pressure_scale = m.gravity * (implicit * implicit);
    const double weight = ((pressure_scale * s.area) * gamma) * m.inv_dist[f];
    if (!(weight >= 0.0) || isinf(weight)) atomicCAS(a.error, 0, FU_GPU_SWE_ERR_WEIGHT);
    a.b[f] = b;
    a.gamma[f] = gamma;
    double known = ((s.area * implicit) * gamma) * pressure_b(m, f, a.prev, a.seconds, b);
    if (m.theta != 1.0) known += ((1.0 - m.theta) * a.seconds) * s.area * a.carry[f];
    a.known[f] = known;
    a.weight[f] = weight;
}

// Acceptance uses ALL boundary areas, even when the last sweep was compact.
__global__ void k_boundary_area(DevMesh m, FaceArgs a, int nb) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nb) return;
    int f = a.bnd[k].face;
    if (!a.face_mask[f]) a.area[f] = face_section(m, a, f).area;
}

// Compact sweeps refresh only selected faces and prescribed boundaries. Recompute
// the remaining sections only if a consumer asks for accepted discharges.
__global__ void k_unselected_area(DevMesh m, FaceArgs a, SweList faces) {
    const int f = faces.index();
    if (f < 0 || a.face_mask[f] || a.face_bnd[f] >= 0) return;
    a.area[f] = face_section(m, a, f).area;
}

// Departure samples use only the accepted node vectors. A node leaving the selection
// must retain its last wet/dry partition, including faces just outside the selection.
// An unselected midpoint cannot change without selecting both endpoints again.
__global__ void k_fan_breaks(DevMesh m, FaceArgs a, const uint8_t* mask, uint8_t* touched,
                             uint8_t* dry, bool compact) {
    int node = blockIdx.x * BLOCK + threadIdx.x;
    if (node >= m.N || (a.partial && !mask[node])) return;
    touched[node] = 1;
    for (int k = m.fan_ptr[node]; k < m.fan_ptr[node + 1]; ++k) {
        int f = m.fan_face[k];
        double area = compact && !a.face_mask[f] ? face_section(m, a, f).area : a.area[f];
        dry[k] = area <= 0.0;
    }
}

#include "swe_pressure.cuh"
#include "swe_jacobi.cuh"
#include "trial_reciprocal.cuh"
#include "swe_jacobi_f32.cuh"

// Inner Newton assembly of the masked full-size system and the residual depth of each wet row.
// The product of the hydraulic matrix with the iterate follows `native_pressure_product`: the
// row's full-grid upper slots in grouped order, then the reflected slots of the earlier rows in
// row order. Rows outside the selection become identity rows with a zero right-hand side.
//
// With `cert_inv` non-null it also writes the weights of the certified stop
// (`fu_agmg_internal::set_certified_stop_mode`). The off-diagonals of a row sum to minus its
// hydraulic diagonal, less the boundary terms (which only add to the diagonal), so the storage
// slope bounds the row sum from below:
//  - legacy floor: 1 / max(slope, 0.1 area), the weight of the engine's own residual depth;
//  - row sum and Schur-Collatz: 1 / (slope - rounding margin), or -1 without a margin.
__global__ void k_assemble(Pressure a, SweList cells, const double* iter, double* metric, int32_t* error,
                           int cert_mode, bool first, bool opening) {
    const int i = cells.index();
    if (i < 0) return;
    if (!a.active(i)) { metric[i] = -1.0; return; }
    const DevMesh& m = a.m;
    const int d = m.upper_row_ptr[i];
    const int end = m.upper_row_ptr[i + 1];
    double* cert_inv = a.inv;
    uint8_t* cert_cand = a.cand;
    const double s = iter[i];
    double volume, slope;
    storage_of(m, i, s, volume, slope);
    if (first) {
        // Physical iterates are copied from prev on entry. k_ghosts writes ghosts only.
        double previous = volume;
        if (!opening) {
            double unused;
            storage_of(m, i, a.prev[i], previous, unused);
        }
        a.prepare(i, previous);
    }
    // All incident hydraulic weights are nonnegative. A zero sum makes every
    // upper and reflected term zero, including multi-face pairs.
    double product = 0.0;
    if (a.hyd[i] != 0.0) {
        product = ordered_row_product(end - d, [&](int k) {
            return (k ? a.edge(i, d + k) : a.hyd[i]) * iter[m.upper_col[d + k]];
        });
        for (int l = m.lower_ptr[i]; l < m.lower_ptr[i + 1]; ++l) {
            product += a.edge(m.lower_row[l], m.lower_slot[l]) * iter[m.lower_row[l]];
        }
    }
    a.diag[i] = a.hyd[i] + slope;
    const double r = (a.target[i] - volume) - product;
    a.rhs[i] = r;
    if (!isfinite(a.diag[i]) || a.diag[i] <= 0.0 || slope < 0.0 || !isfinite(r)) {
        atomicCAS(error, 0, FU_GPU_SWE_ERR_ROW);
    }
    if (s > static_cast<double>(m.cell_min[i])) {
        const double floor_area = RESIDUAL_AREA_FRACTION * static_cast<double>(m.cell_surface[i]);
        metric[i] = fabs(r / fmax(slope, floor_area));
    } else {
        metric[i] = -1.0;
    }
    if (cert_inv) {
        const double cert_floor = RESIDUAL_AREA_FRACTION * static_cast<double>(m.cell_surface[i]);
        if (cert_mode == fu_agmg_internal::FU_CERT_LEGACY_FLOOR) {
            const double area = fmax(slope, cert_floor);
            // A cell without area has no weight: only a zero residual there passes (0 * inf is
            // counted as a miss by the solver, so the 2-norm test ends that solve).
            cert_inv[i] = 1.0 / area;
        } else {
            const int entries = (end - d) + (m.lower_ptr[i + 1] - m.lower_ptr[i]);
            const double margin = (2.0 * static_cast<double>(entries) + 32.0) * DBL_EPSILON * fabs(a.diag[i]);
            const double safe = slope - margin;
            cert_inv[i] = (safe > 0.0 && isfinite(safe)) ? __drcp_ru(safe) : -1.0;
            if (cert_cand) cert_cand[i] = (slope < cert_floor && a.diag[i] > 0.0) ? 1 : 0;
        }
    }
}

__global__ void k_apply_delta(int P, const double* delta, const uint8_t* row_active, double* iter, int partial, SweList list) {
    const int i = list.index();
    if (i < 0) return;
    if (partial && !row_active[i]) return;
    iter[i] += delta[i];
}

// Largest metric (>= 0) with the smallest index among equals: the host's first-largest scan.
__global__ void k_argmax_blocks(int n, const double* metric, ArgMax* partial_out, const int* ids) {
    __shared__ double sv[BLOCK];
    __shared__ int32_t si[BLOCK];
    double best = -1.0;
    int32_t idx = -1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const int cell = ids ? ids[i] : i;
        const double v = metric[cell];
        if (v >= 0.0 && (idx < 0 || v > best)) {
            best = v;
            idx = cell;
        }
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const double ov = sv[threadIdx.x + stride];
            const int32_t oi = si[threadIdx.x + stride];
            const double mv = sv[threadIdx.x];
            const int32_t mi = si[threadIdx.x];
            if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial_out[blockIdx.x].value = sv[0];
        partial_out[blockIdx.x].cell = si[0];
        partial_out[blockIdx.x].error = 0;
    }
}

__global__ void k_argmax_final(int blocks, const ArgMax* partial_in, const int32_t* error, ArgMax* out) {
    __shared__ double sv[BLOCK];
    __shared__ int32_t si[BLOCK];
    double best = -1.0;
    int32_t idx = -1;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const double v = partial_in[b].value;
        const int32_t c = partial_in[b].cell;
        if (c >= 0 && (idx < 0 || v > best || (v == best && c < idx))) {
            best = v;
            idx = c;
        }
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const double ov = sv[threadIdx.x + stride];
            const int32_t oi = si[threadIdx.x + stride];
            const double mv = sv[threadIdx.x];
            const int32_t mi = si[threadIdx.x];
            if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out->value = si[0] >= 0 ? sv[0] : 0.0;
        out->cell = si[0];
        out->error = *error;
    }
}

__global__ void k_count_blocks(int n, const uint8_t* flags, int64_t* partial_out) {
    __shared__ int64_t s[BLOCK];
    int64_t count = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) count += flags[i] ? 1 : 0;
    s[threadIdx.x] = count;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial_out[blockIdx.x] = s[0];
}

__global__ void k_count_final(int blocks, const int64_t* partial_in, int64_t* out) {
    __shared__ int64_t s[BLOCK];
    int64_t count = 0;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) count += partial_in[b];
    s[threadIdx.x] = count;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s[0];
}

__device__ __forceinline__ bool face_selected(int f, const uint8_t* face_mask, int partial) {
    return !partial || face_mask[f];
}

// Normal velocities of this sweep's faces from the corrected stages.
__global__ void k_velocity(DevMesh m, const int32_t* face_bnd, const FuGpuSweBoundaryFace* bnd,
                           const double* prev, const double* iter, const double* area, const double* b,
                           const double* gamma, const uint8_t* face_mask, double* iter_nv, const double* carry,
                           double* stage_mean, double seconds, int partial, SweList list) {
    const int f = list.index();
    if (f < 0 || !face_selected(f, face_mask, partial)) return;
    const double s0 = iter[m.face_cells[2 * f]];
    const double s1 = iter[m.face_cells[2 * f + 1]];
    const double g = gamma[f];
    int sign;
    const bool perimeter = boundary_cell(m, f, sign) >= 0;
    const int e = face_bnd[f];
    double velocity;
    const int kind = e >= 0 ? bnd[e].kind : -1;
    if (kind == FU_GPU_SWE_BC_FLOW) {
        const double q = bnd[e].discharge;
        velocity = area[f] > 0.0 ? static_cast<double>(static_cast<float>(q / area[f])) : q;
    } else if ((kind < 0 || kind == FU_GPU_SWE_BC_CONNECTION) && perimeter && g == 0.0) {
        // A wet structure perimeter face keeps its momentum velocity for the terminal fit;
        // ordinary walls have no friction factor and stay at zero.
        velocity = 0.0;
    } else if (kind == FU_GPU_SWE_BC_NORMAL && g == 0.0) {
        velocity = 0.0;
    } else {
        // Fit the terminal field to the full new gradient, even on a stage
        // line. Only after that fit does the line take the transport mean.
        const double gradient = (s1 - s0) * m.inv_dist[f];
        velocity = (gradient * -(m.gravity * seconds) + b[f]) * g;
        if (kind == FU_GPU_SWE_BC_STAGE) {
            if (s0 == s1 && g == 0.0) velocity = b[f] * 0.0;
            if (m.theta != 1.0) {
                const double start = pressure_b(m, f, prev, seconds, b[f]);
                const double solved = (gradient * -(m.gravity * (m.theta * seconds)) + start) * g;
                stage_mean[e] = m.theta * solved + (1.0 - m.theta) * carry[f];
            }
        }
    }
    iter_nv[f] = velocity;
}

// Terminal face midpoints (`DoubleC::velocity`) of this sweep's faces.
__global__ void k_midpoints(DevMesh m, const double* nv, const double* area, const uint8_t* face_mask,
                            double* mid, int partial, SweList list) {
    const int f = list.index();
    if (f < 0 || !face_selected(f, face_mask, partial)) return;
    const double nx = m.normal[2 * f];
    const double ny = m.normal[2 * f + 1];
    const double vn = nv[f];
    double tangent[2];
    for (int side = 0; side < 2; ++side) {
        const int base = 6 * f + 3 * side;
        // ordered_row_product over three terms: ((0 + t2) + t1) + t0.
        double dot = 0.0;
        for (int i = 2; i >= 0; --i) dot += m.tangent_coef[base + i] * nv[m.tangent_face[base + i]];
        tangent[side] = dot;
    }
    const int bside = m.boundary_side[f];
    if (bside >= 0) {
        const double t = tangent[bside];
        tangent[0] = t;
        tangent[1] = t;
    } else if (area[f] > 0.0) {
        const double t = (tangent[0] + tangent[1]) * 0.5;
        tangent[0] = t;
        tangent[1] = t;
    }
    for (int side = 0; side < 2; ++side) {
        mid[4 * f + 2 * side] = vn * nx - tangent[side] * ny;
        mid[4 * f + 2 * side + 1] = vn * ny + tangent[side] * nx;
    }
}

// Inverse-length-weighted average of the fan sectors `start..end` (`NodeFan::average`).
__device__ void fan_average(const DevMesh& m, int s0, int n, const double* mid, int start, int end, bool bounded,
                            double& x, double& y) {
    double sx = 0.0, sy = 0.0, weight = 0.0;
    int next = start;
    if (bounded) {
        const int k = s0 + start % n;
        const int face = m.fan_face[k];
        weight = m.inv_length[face];
        const int side = m.fan_next[k];
        sx = mid[4 * face + 2 * side] * weight;
        sy = mid[4 * face + 2 * side + 1] * weight;
        next += 1;
    }
    const int last = end + (bounded ? 1 : 0);
    for (int i = next; i < last; ++i) {
        const int k = s0 + i % n;
        const int face = m.fan_face[k];
        const double* q = mid + 4 * face;
        double vx, vy;
        if (bounded && i == end) {
            const int side = 1 - m.fan_next[k];
            vx = q[2 * side];
            vy = q[2 * side + 1];
        } else {
            vx = (q[0] + q[2]) * 0.5;
            vy = (q[1] + q[3]) * 0.5;
        }
        const double w = m.inv_length[face];
        weight += w;
        sx += vx * w;
        sy += vy * w;
    }
    // Dry stationary sectors have zero sums. Test the actual components so
    // tangential motion on a dry face survives, as do the signs of both zeros.
    if (sx == 0.0 && sy == 0.0 && weight > 0.0 && isfinite(weight)) {
        x = sx;
        y = sy;
        return;
    }
    x = sx / weight;
    y = sy / weight;
}

// Node sector vectors (`NodeFan::refresh`) of this sweep's nodes.
__global__ void k_fans(DevMesh m, const double* mid, const uint8_t* dry, const uint8_t* node_mask, double* nodev,
                       int partial) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= m.N) return;
    if (partial && !node_mask[node]) return;
    const int s0 = m.fan_ptr[node];
    const int n = m.fan_ptr[node + 1] - s0;
    const bool perimeter = m.fan_perimeter[node] != 0;
    double* values = nodev + 2 * m.fan_cell_ptr[node];
    const int slots = m.fan_cell_ptr[node + 1] - m.fan_cell_ptr[node];
    if (n <= (perimeter ? 1 : 0)) {
        for (int k = 0; k < slots; ++k) {
            values[2 * k] = 0.0;
            values[2 * k + 1] = 0.0;
        }
        return;
    }
    auto is_break = [&](int i) {
        const bool end = perimeter && (i == 0 || i == n - 1);
        return end || dry[s0 + i];
    };
    int first = -1;
    for (int i = 0; i < n; ++i) {
        if (is_break(i)) {
            first = i;
            break;
        }
    }
    if (first < 0) {
        double x, y;
        fan_average(m, s0, n, mid, 0, n, false, x, y);
        for (int k = 0; k < slots; ++k) {
            values[2 * k] = x;
            values[2 * k + 1] = y;
        }
        return;
    }
    int start = first;
    while (true) {
        int end = -1;
        for (int i = start + 1; i < n; ++i) {
            if (is_break(i)) {
                end = i;
                break;
            }
        }
        if (end < 0) {
            if (perimeter) break;
            end = n + first;
        }
        double x, y;
        fan_average(m, s0, n, mid, start, end, true, x, y);
        for (int j = start; j < end; ++j) {
            const int slot = perimeter ? j + 1 : j % n;
            values[2 * slot] = x;
            values[2 * slot + 1] = y;
        }
        if (end >= n) break;
        start = end;
    }
    if (perimeter) {
        values[0] = values[2];
        values[1] = values[3];
        values[2 * n] = values[2 * (n - 1)];
        values[2 * n + 1] = values[2 * (n - 1) + 1];
    }
}

__global__ void k_correction(DevMesh m, const double* iter, const double* before, const uint8_t* row_active,
                             double* metric, int partial, SweList list) {
    const int i = list.index();
    if (i < 0) return;
    if ((partial && !row_active[i]) || !(iter[i] > static_cast<double>(m.cell_min[i]))) {
        metric[i] = -1.0;
        return;
    }
    metric[i] = fabs(iter[i] - before[i]);
}

__global__ void k_accept_cells(DevMesh m, double* stage) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.P) return;
    stage[i] = fmax(stage[i], static_cast<double>(m.cell_min[i]));
}

// Walls and structure connection faces of the accepted state carry no velocity.
__global__ void k_accept_faces(DevMesh m, const int32_t* face_bnd, const FuGpuSweBoundaryFace* bnd,
                               const double* stage_mean, double* nv) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    int sign;
    if (boundary_cell(m, f, sign) < 0) return;
    const int e = face_bnd[f];
    if (e < 0 || bnd[e].kind == FU_GPU_SWE_BC_CONNECTION) nv[f] = 0.0;
    else if (m.theta != 1.0 && bnd[e].kind == FU_GPU_SWE_BC_STAGE) nv[f] = stage_mean[e];
}

// Boundary carry: discharge over section for stage and normal-depth faces after the warm-up.
__global__ void k_accept_boundary(int nb, const FuGpuSweBoundaryFace* bnd, const double* area, const double* nv,
                                  double* carry, int warmup) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nb) return;
    const FuGpuSweBoundaryFace& b = bnd[e];
    const double section = b.kind == FU_GPU_SWE_BC_NORMAL ? b.area : area[b.face];
    double discharge;
    if (b.kind == FU_GPU_SWE_BC_NORMAL && b.radius <= MINIMUM_RADIUS) {
        discharge = 0.0;
    } else if (b.kind == FU_GPU_SWE_BC_STAGE) {
        discharge = nv[b.face] * section;
    } else {
        discharge = b.discharge;
    }
    if (!warmup && (b.kind == FU_GPU_SWE_BC_STAGE || b.kind == FU_GPU_SWE_BC_NORMAL) && section > 0.0) {
        carry[b.face] = static_cast<double>(static_cast<float>(discharge) / static_cast<float>(section));
    }
}

__global__ void k_flag_faces(int n, const int32_t* faces, uint8_t* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) flags[faces[i]] = 1;
}

// Opening seeds of a coupled step (`PartialGrid::from_previous_stage`): the wet physical cells.
__global__ void k_mark_wet(DevMesh m, const double* stage, uint8_t* marked) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.C) return;
    marked[c] = (c < m.P && stage[c] > static_cast<double>(m.cell_min[c])) ? 1 : 0;
}

// Opening seeds of a coupled step: the ghosts of the prescribed and structure faces.
__global__ void k_mark_ghosts(DevMesh m, int nb, const FuGpuSweBoundaryFace* bnd, int ns, const int32_t* structure,
                              uint8_t* marked) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb + ns) return;
    const int f = i < nb ? bnd[i].face : structure[i - nb];
    int sign;
    if (boundary_cell(m, f, sign) < 0) return;
    marked[m.face_cells[2 * f + (sign > 0 ? 1 : 0)]] = 1;
}

// Reselection seeds: cells of the current selection whose stage moved by more than `tol`.
__global__ void k_mark_change(int C, const double* before, const double* after, const uint8_t* selected,
                              uint8_t* marked, double tol, int have_selection) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const bool in = !have_selection || selected[c];
    marked[c] = (in && fabs(after[c] - before[c]) > tol) ? 1 : 0;
}

__global__ void k_expand_faces(DevMesh m, const uint8_t* marked, uint8_t* expanded, uint8_t* face_mask) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    const int a = m.face_cells[2 * f];
    const int b = m.face_cells[2 * f + 1];
    if (marked[a] || marked[b]) {
        face_mask[f] = 1;
        expanded[a] = 1;
        expanded[b] = 1;
    }
}

__global__ void k_expand_boundary(DevMesh m, uint8_t* marked, uint8_t* face_mask) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    int sign;
    const int cell = boundary_cell(m, f, sign);
    if (cell >= 0 && marked[cell]) {
        face_mask[f] = 1;
        marked[m.face_cells[2 * f + (sign > 0 ? 1 : 0)]] = 1;
    }
}

// Discharge frozen on the faces leaving the selection.
__global__ void k_freeze(DevMesh m, const uint8_t* old_mask, const uint8_t* new_mask, const double* iter,
                         const double* prev, const double* carry, const double* area, const double* b,
                         const double* gamma, double* frozen, double seconds, int partial) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    if (!face_selected(f, old_mask, partial) || new_mask[f]) return;
    const double s0 = iter[m.face_cells[2 * f]];
    const double s1 = iter[m.face_cells[2 * f + 1]];
    const double gradient = (s1 - s0) * m.inv_dist[f];
    const double start = pressure_b(m, f, prev, seconds, b[f]);
    const double solved = (gradient * -(m.gravity * (m.theta * seconds)) + start) * gamma[f];
    const double mean = m.theta == 1.0 ? solved : m.theta * solved + (1.0 - m.theta) * carry[f];
    frozen[f] = mean * area[f];
}

// The values the host asked for of the accepted step: stages of cells, normal velocities of faces, and
// the accepted and reference stage of the correction cell.
__global__ void k_watch(int cells, int faces, const int32_t* ids, const double* stage, const double* nv,
                        const double* reference, int correction, double* out, DevMesh m, FaceArgs a,
                        bool sections, bool compact, const double* carry) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) out[i] = stage[ids[i]];
    if (i < faces) out[cells + i] = nv[ids[cells + i]];
    if (sections) {
        // Match read_sections without materializing every unselected area. Prescribed
        // boundaries have already been refreshed by k_boundary_area.
        double* extra = out + size_t(cells) + faces + 2;
        if (i < cells) extra[i] = reference[ids[i]];
        if (i < faces) {
            const int f = ids[cells + i];
            extra[cells + i] = compact && !a.face_mask[f] && a.face_bnd[f] < 0
                                   ? face_section(m, a, f).area
                                   : a.area[f];
            if (carry) extra[size_t(cells) + faces + i] = carry[f];
        }
    }
    if (i == 0) {
        out[cells + faces] = correction >= 0 ? stage[correction] : NAN;
        out[cells + faces + 1] = correction >= 0 ? reference[correction] : NAN;
    }
}

__global__ void k_node_mask(DevMesh m, const uint8_t* face_mask, uint8_t* node_mask) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F || !face_mask[f]) return;
    node_mask[m.face_points[2 * f]] = 1;
    node_mask[m.face_points[2 * f + 1]] = 1;
}

}  // namespace

// ----------------------------------------------------------------------------------------------
// Handle
// ----------------------------------------------------------------------------------------------

struct FuGpuSweHandle {
    std::string last_error;
    // The CUDA device that holds the handle; -1 until the pressure solver is created there, and
    // nothing is allocated before that.
    int32_t device_id = -1;
    cudaStream_t stream = nullptr;
    FuGpuAgmgHandle* agmg = nullptr;
    DevMesh m{};
    Momentum momentum{};
    int32_t floor_flow = 0;
    double* d_factors = nullptr;
    double* d_friction = nullptr;
    bool forced = false;
    int32_t nnz = 0;
    int32_t fan_slots = 0;
    uint64_t vram_bytes = 0;
    std::vector<void*> owned;
    std::vector<void*> shared;  // static mesh arrays held through the shared-buffer pool

    // Upper CSR
    int32_t* d_row_ptr = nullptr;
    int32_t* d_col_idx = nullptr;
    // State
    double* d_prev = nullptr;      // accepted stage (C)
    double* d_iter = nullptr;      // iterate stage (C)
    double* d_before = nullptr;    // stage at the start of the inner loop (C)
    double* d_reference = nullptr; // `before` of the accepted sweep (C)
    double* d_prev_nv = nullptr;   // accepted normal velocity (F)
    double* d_iter_nv = nullptr;
    double* d_carry = nullptr;
    // The carried velocity before the last step, for fu_gpu_swe_undo_step (null until asked for).
    double* d_carry_start = nullptr;
    bool can_undo = false;  // a step was taken since the last undo
    double* d_mid_prev = nullptr;  // 4F
    double* d_mid_iter = nullptr;
    double* d_nodev_prev = nullptr; // 2 * fan slots
    double* d_nodev_iter = nullptr;
    double* d_nodes = nullptr;     // 2N
    // Sweep fields (F)
    double* d_area = nullptr;
    double* d_b = nullptr;
    double* d_gamma = nullptr;
    double* d_known = nullptr;
    double* d_weight = nullptr;
    double* d_frozen = nullptr;
    // Rows (P)
    double* d_target = nullptr;
    double* d_hyd = nullptr;       // P: hydraulic diagonal of the sweep
    double* d_diag = nullptr;      // P: full Newton diagonal
    double* d_values = nullptr;    // nnz
    double* d_rhs = nullptr;
    double* d_metric = nullptr;
    double* d_rain = nullptr;
    // Masks
    uint8_t* d_face_mask = nullptr;
    uint8_t* d_new_face_mask = nullptr;
    uint8_t* d_selected = nullptr;  // C
    uint8_t* d_marked = nullptr;    // C
    uint8_t* d_expanded = nullptr;  // C
    uint8_t* d_row_active = nullptr; // alias of d_selected (physical prefix)
    uint8_t* d_node_mask = nullptr;  // N
    // Boundary
    int32_t* d_face_bnd = nullptr;  // F
    FuGpuSweBoundaryFace* d_bnd = nullptr;
    int32_t bnd_capacity = 0;
    FuGpuSweBoundaryFace* h_bnd = nullptr;
    int32_t* h_grp_entry = nullptr;
    int32_t* d_grp_entry = nullptr;
    double* d_nd_stage = nullptr;
    double* d_stage_mean = nullptr;
    int32_t stage_mean_capacity = 0;
    uint8_t* d_structure = nullptr;        // F: structure connection perimeter faces of the step
    int32_t* d_structure_list = nullptr;
    int32_t structure_capacity = 0;
    // Reductions
    ArgMax* d_argmax_partial = nullptr;
    ArgMax* d_argmax = nullptr;
    int64_t* d_count_partial = nullptr;
    int64_t* d_count = nullptr;
    int32_t* d_error = nullptr;
    ArgMax* h_argmax = nullptr;  // pinned
    int64_t* h_count = nullptr;  // pinned

    // The step values the host asked for (fu_gpu_swe_set_watch).
    int32_t watch_cells = 0, watch_faces = 0;
    bool watch_sections = false, watch_carry = false;
    size_t watch_values = 0;
    int32_t* d_watch_ids = nullptr;
    double* d_watch = nullptr;
    double* h_watch = nullptr;   // pinned
    // The run's extremes: `env` points into the one allocation `d_env`.
    char* d_env = nullptr;
    uint64_t env_bytes = 0;
    GpuEnvelopeF32 env{};

    int reduce_blocks = 1;

    bool compact = true, fused = false, sparse = true;
    bool assembled_warmup = false;  // fused request that switched to Jacobi before using AMG
    bool try_sparse_faces = true;
    uint64_t face_probes = 0, face_skips = 0, packed_solves = 0, skipped_tiles = 0;
    bool last_step_compact = false;  // accepted interior sections need a lazy refresh
    Cg cg{};
    bool fp32_ir = false;
    IrCg ir{};
    uint64_t ir_attempts = 0, ir_certified = 0, ir_iters = 0, ir_checks = 0;
    uint64_t ir_range = 0, ir_stall = 0, ir_cap = 0, ir_miss = 0;
    double ir_ms = 0.0;
    int hold = 0;
    uint64_t attempts = 0, fallbacks = 0, certified = 0, cg_iters = 0;
    std::vector<uint64_t> mesh_key;
    bool imported = false;
    int *d_active_cells = nullptr, *d_active_faces = nullptr, *d_tiles = nullptr;
    int *d_offsets = nullptr, *d_sizes = nullptr;
    int n_tiles = 0, n_faces = 0;
    uint8_t *d_touched = nullptr, *d_dry = nullptr;
    uint64_t compact_sweeps = 0;
    int32_t partial = 0;
    int64_t selected_count = 0;
    int64_t active_rows = 0;

    // Certified stop of the pressure solves (`SweCertSettings`). `cert_tol` = 0 is the earlier
    // solve: the relative 2-norm tolerance only.
    double cert_tol = 0.0;           // ft
    double pressure_tol = 0.0;       // relative residual, for the diagnostics
    double cert_vtol = 0.0;          // ft/s
    int32_t cert_mode = 0;           // fu_agmg_internal::FU_CERT_*
    bool cert_enclosure = false;     // `cert_mode` is Schur-Collatz and each solution is checked
    bool inexact = false;
    double max_inv_dist = 0.0;       // 1 / the shortest cell-to-cell distance of the mesh
    // Cut-face crest override (`fu_gpu_swe_set_cut_faces`), freed on replace/destroy.
    int32_t* d_cut_slot = nullptr;  // F, -1 = mesh table
    int32_t* d_cut_ptr = nullptr;   // cut faces + 1
    float* d_cut_tab = nullptr;     // 4 * cut rows
    double* d_cert_inv = nullptr;    // P
    uint8_t* d_cert_cand = nullptr;  // P, Schur-Collatz only
    bool jacobi = false;             // FAST_UNSTEADY_GPU_PRECOND
    fu_agmg_internal::JacobiOptions jacobi_opts{};

    // Totals of the run, printed at destroy with FAST_UNSTEADY_DW_DIAG.
    bool diag = false;
    uint64_t steps = 0;
    uint64_t sweeps = 0;
    uint64_t solves = 0;
    uint64_t krylov = 0;
    uint64_t limited_steps = 0;
    double step_ms = 0.0;
    double solve_ms = 0.0;
    double refresh_ms = 0.0;
    double min_step_tol = 0.0;
};

namespace {

template <typename T>
int32_t dev_alloc(FuGpuSweHandle* h, T** ptr, size_t count) {
    const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
    SWE_TRY(&h->last_error, cudaMalloc(reinterpret_cast<void**>(ptr), bytes));
    h->owned.push_back(*ptr);
    h->vram_bytes += bytes;
    SWE_TRY(&h->last_error, cudaMemsetAsync(*ptr, 0, bytes, h->stream));
    return FU_GPU_AGMG_OK;
}

// What a session's creation derives from the static mesh arrays.
struct SweStatics {
    std::vector<double> inv_length;  // F
    // The reflected half: for each row, the earlier rows whose upper slots name it, in row order
    // (the order the host adds them).
    std::vector<int32_t> lower_ptr, lower_slot, lower_row, slot_face;
    // The static arrays as the shared pools know them (shared buffers on).
    std::map<const void*, fu_agmg_internal::SharedDigest> digests;
    const char* error = nullptr;

    void build(const FuGpuSweMeshDesc& mesh, bool pooled);
};

// Every static array of the mesh with its bytes.
std::vector<std::pair<const void*, size_t>> static_arrays(const FuGpuSweMeshDesc& mesh) {
    const size_t C = mesh.num_cells, P = mesh.num_physical, F = mesh.num_faces, N = mesh.num_nodes;
    const size_t ring = mesh.ring_ptr[C];
    std::vector<std::pair<const void*, size_t>> a = {
        {mesh.cell_min_elev, C * 4}, {mesh.cell_surface_area, C * 4}, {mesh.cell_vol_ptr, (C + 1) * 4},
        {mesh.cell_vol, static_cast<size_t>(mesh.cell_vol_ptr[C]) * 8}, {mesh.ring_ptr, (C + 1) * 4},
        {mesh.ring_face, ring * 4}, {mesh.ring_orient, ring * 4}, {mesh.face_cells, F * 8},
        {mesh.face_points, F * 8}, {mesh.face_normal, F * 16}, {mesh.face_length, F * 4},
        {mesh.face_min_elev, F * 4}, {mesh.face_inv_dist, F * 8}, {mesh.face_tab_ptr, (F + 1) * 4},
        {mesh.face_tab, static_cast<size_t>(mesh.face_tab_ptr[F]) * 12}, {mesh.tangent_face, F * 24},
        {mesh.tangent_coef, F * 48}, {mesh.boundary_side, F * 4}, {mesh.upper_row_ptr, (P + 1) * 4},
        {mesh.face_upper_slot, F * 4}, {mesh.upper_col_idx, static_cast<size_t>(mesh.upper_nnz) * 4}};
    if (!mesh.local_inertia) {
        const size_t fit = mesh.nfit_ptr[N], fan = mesh.fan_ptr[N];
        a.insert(a.end(), {{mesh.ring_edge, ring * 16}, {mesh.nfit_ptr, (N + 1) * 4}, {mesh.nfit_face, fit * 4},
                           {mesh.nfit_weight, fit * 16}, {mesh.fan_ptr, (N + 1) * 4}, {mesh.fan_face, fan * 4},
                           {mesh.fan_next_side, fan * 4}, {mesh.fan_cell_ptr, (N + 1) * 4},
                           {mesh.fan_cell, static_cast<size_t>(mesh.fan_cell_ptr[N]) * 4}, {mesh.fan_perimeter, N}});
    }
    return a;
}

void SweStatics::build(const FuGpuSweMeshDesc& mesh, bool pooled) {
    const int32_t P = mesh.num_physical, F = mesh.num_faces;
    inv_length.resize(F);
    for (int32_t f = 0; f < F; ++f) inv_length[f] = 1.0 / static_cast<double>(mesh.face_length[f]);
    slot_face.assign(mesh.upper_nnz, -1);
    for (int i = 0; i < P; ++i) {
        for (int k = mesh.ring_ptr[i]; k < mesh.ring_ptr[i + 1]; ++k) {
            int f = mesh.ring_face[k], a = mesh.face_cells[2*f], b = mesh.face_cells[2*f+1];
            int j = a == i ? b : a;
            if (j <= i || j >= P) continue;
            int at = mesh.face_upper_slot[f];
            if (at <= mesh.upper_row_ptr[i] || at >= mesh.upper_row_ptr[i+1] || mesh.upper_col_idx[at] != j) {
                error = "fu_gpu_swe_create: invalid upper slot of an interior face";
                return;
            }
            slot_face[at] = slot_face[at] == -1 ? f : -2;
        }
    }
    lower_ptr.assign(static_cast<size_t>(P) + 1, 0);
    for (int32_t r = 0; r < P; ++r) {
        if (mesh.upper_row_ptr[r] >= mesh.upper_row_ptr[r + 1] || mesh.upper_col_idx[mesh.upper_row_ptr[r]] != r) {
            error = "fu_gpu_swe_create: a row does not start with its diagonal";
            return;
        }
        for (int32_t k = mesh.upper_row_ptr[r] + 1; k < mesh.upper_row_ptr[r + 1]; ++k) {
            const int32_t c = mesh.upper_col_idx[k];
            if (c <= r || c >= P) {
                error = "fu_gpu_swe_create: upper pattern is not strictly upper";
                return;
            }
            lower_ptr[static_cast<size_t>(c) + 1] += 1;
        }
    }
    for (int32_t r = 0; r < P; ++r) lower_ptr[r + 1] += lower_ptr[r];
    lower_slot.resize(static_cast<size_t>(lower_ptr[P]));
    lower_row.resize(static_cast<size_t>(lower_ptr[P]));
    std::vector<int32_t> fill(lower_ptr.begin(), lower_ptr.end() - 1);
    for (int32_t r = 0; r < P; ++r) {
        for (int32_t k = mesh.upper_row_ptr[r] + 1; k < mesh.upper_row_ptr[r + 1]; ++k) {
            const int32_t at = fill[mesh.upper_col_idx[k]]++;
            lower_slot[at] = k;
            lower_row[at] = r;
        }
    }
    if (!pooled) return;
    auto known = [&](const void* p, size_t bytes) {
        if (p && bytes > 0) digests.emplace(p, fu_agmg_internal::shared_digest(p, bytes));
    };
    for (const auto& a : static_arrays(mesh)) known(a.first, a.second);
    known(inv_length.data(), inv_length.size() * 8);
    for (const auto* v : {&lower_ptr, &lower_slot, &lower_row}) known(v->data(), v->size() * 4);
}

// The statics of a mesh. Sessions being created at the same time from the same arrays hold one
// copy. The key is the arrays' addresses and sizes: an entry lives only while a creation uses it,
// and that creation's caller keeps the arrays alive and unchanged, so equal addresses are equal
// arrays (the diffusion-wave engine's `host_statics` rule).
std::shared_ptr<const SweStatics> swe_statics(const FuGpuSweMeshDesc& mesh, bool pooled) {
    struct Slot {
        std::mutex mutex;
        bool built = false;
        SweStatics value;
    };
    if (!pooled) {
        auto own = std::make_shared<SweStatics>();
        own->build(mesh, false);
        return own;
    }
    static std::mutex slots_mutex;
    static std::map<std::vector<uint64_t>, std::weak_ptr<Slot>> slots;
    std::vector<uint64_t> key{static_cast<uint64_t>(mesh.num_cells), static_cast<uint64_t>(mesh.num_physical),
                              static_cast<uint64_t>(mesh.num_faces), static_cast<uint64_t>(mesh.num_nodes),
                              static_cast<uint64_t>(mesh.upper_nnz), static_cast<uint64_t>(mesh.local_inertia)};
    for (const auto& a : static_arrays(mesh)) {
        key.push_back(reinterpret_cast<uintptr_t>(a.first));
        key.push_back(a.second);
    }
    std::shared_ptr<Slot> slot;
    {
        std::lock_guard<std::mutex> lock(slots_mutex);
        for (auto it = slots.begin(); it != slots.end();) it = it->second.expired() ? slots.erase(it) : std::next(it);
        slot = slots[key].lock();
        if (!slot) {
            slot = std::make_shared<Slot>();
            slots[key] = slot;
        }
    }
    std::lock_guard<std::mutex> lock(slot->mutex);
    if (!slot->built) slot->value.build(mesh, true);
    slot->built = true;
    return std::shared_ptr<const SweStatics>(slot, &slot->value);
}

// A static mesh array: with shared buffers on, sessions of one device hold one copy of equal
// arrays (no kernel writes them).
template <typename T>
int32_t dev_upload(FuGpuSweHandle* h, const std::shared_ptr<const SweStatics>& statics, const T** out, const T* src,
                   size_t count) {
    if (fu_agmg_internal::shared_buffers() && count > 0) {
        const size_t bytes = count * sizeof(T);
        const auto at = statics->digests.find(src);
        const bool known = at != statics->digests.end() && at->second.bytes == bytes;
        void* raw = nullptr;
        SWE_TRY(&h->last_error, fu_agmg_internal::shared_upload(&raw, src, bytes, known ? statics : nullptr,
                                                                known ? &at->second : nullptr));
        h->shared.push_back(raw);
        h->vram_bytes += bytes;
        *out = static_cast<const T*>(raw);
        return FU_GPU_AGMG_OK;
    }
    T* ptr = nullptr;
    int32_t rc = dev_alloc(h, &ptr, count);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (count > 0) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, h->stream));
    }
    *out = ptr;
    return FU_GPU_AGMG_OK;
}

void release(FuGpuSweHandle* h) {
    if (!h) return;
    if (h->device_id < 0) {
        delete h;
        return;
    }
    // Freed on its own device. A device that cannot be selected any more is left to the frees,
    // which report nothing.
    const DeviceScope device(h->device_id);
    if (h->stream) cudaStreamSynchronize(h->stream);
    if (h->diag && h->agmg && h->steps > 0) {
        FuGpuDwSolverStats s{};
        fu_agmg_internal::policy_stats(h->agmg, &s);
        std::fprintf(stderr,
                     "[gpu-swe-diag] steps=%llu sweeps=%llu pressure_solves=%llu krylov=%llu limited_steps=%llu "
                     "step_ms=%.1f solve_ms=%.1f refresh_ms=%.1f rel_tol=%.0e cert_mode=%d cert_tol=%.3e min_step_tol=%.3e "
                     "min_dist=%.3f inexact=%d cert_stops=%llu accept(norm,cert,both,none)=%llu,%llu,%llu,%llu "
                     "rebuilds(wet,dt,iters)=%llu,%llu,%llu galerkin=%llu\n",
                     (unsigned long long)h->steps, (unsigned long long)h->sweeps, (unsigned long long)h->solves,
                     (unsigned long long)h->krylov, (unsigned long long)h->limited_steps, h->step_ms, h->solve_ms,
                     h->refresh_ms, h->pressure_tol, h->cert_tol > 0.0 ? h->cert_mode : -1, h->cert_tol, h->min_step_tol,
                     h->max_inv_dist > 0.0 ? 1.0 / h->max_inv_dist : 0.0, h->inexact ? 1 : 0,
                     (unsigned long long)fu_agmg_internal::certified_stops(h->agmg),
                     (unsigned long long)s.accept_norm_only, (unsigned long long)s.accept_cert_only,
                     (unsigned long long)s.accept_both, (unsigned long long)s.accept_none,
                     (unsigned long long)s.rebuilds_wet, (unsigned long long)s.rebuilds_dt,
                     (unsigned long long)s.rebuilds_iters, (unsigned long long)s.galerkin_refreshes);
        if (h->cert_enclosure) {
            const auto e = fu_agmg_internal::enclosure_stats(h->agmg);
            std::fprintf(stderr, "[gpu-swe-diag] enclosure shown=%llu not_shown=%llu extra_iters=%llu\n",
                         (unsigned long long)e.shown, (unsigned long long)e.not_shown,
                         (unsigned long long)e.extra_iters);
        }
    }
    if (h->diag) {
        std::fprintf(stderr, "[gpu-swe-sparse] face_probes=%llu skipped_faces=%llu packed_solves=%llu skipped_tiles=%llu\n",
                     (unsigned long long)h->face_probes, (unsigned long long)h->face_skips,
                     (unsigned long long)h->packed_solves, (unsigned long long)h->skipped_tiles);
        std::fprintf(stderr, "[gpu-swe-compact] sweeps=%llu cg_attempts=%llu certified=%llu cg_iters=%llu amg=%llu\n",
                     (unsigned long long)h->compact_sweeps, (unsigned long long)h->attempts,
                     (unsigned long long)h->certified, (unsigned long long)h->cg_iters,
                     (unsigned long long)h->fallbacks);
    }
    if (h->diag && h->fp32_ir) {
        std::fprintf(stderr, "[gpu-swe-ir] attempts=%llu certified=%llu fallbacks=%llu iters=%llu "
                     "checks=%llu misses=%llu range=%llu stall=%llu cap=%llu ms=%.3f\n",
                     (unsigned long long)h->ir_attempts, (unsigned long long)h->ir_certified,
                     (unsigned long long)(h->ir_attempts - h->ir_certified), (unsigned long long)h->ir_iters,
                     (unsigned long long)h->ir_checks, (unsigned long long)h->ir_miss, (unsigned long long)h->ir_range,
                     (unsigned long long)h->ir_stall, (unsigned long long)h->ir_cap, h->ir_ms);
    }
    if (h->diag && h->jacobi && h->agmg) {
        const auto j = fu_agmg_internal::jacobi_stats(h->agmg);
        std::fprintf(stderr,
                     "[gpu-swe-jacobi] solves=%llu iters=%llu max_iters=%llu cap=%d tighten=%.1e fallbacks=%llu "
                     "no_memory=%llu agmg_mib=%.1f\n",
                     (unsigned long long)j.solves, (unsigned long long)j.iters, (unsigned long long)j.max_iters,
                     h->jacobi_opts.max_iters, h->jacobi_opts.tighten, (unsigned long long)j.fallbacks,
                     (unsigned long long)j.no_memory,
                     static_cast<double>(fu_agmg_internal::vram_used_bytes(h->agmg)) / (1024.0 * 1024.0));
    }
    if (h->agmg) fu_gpu_agmg_destroy(h->agmg);
    cudaFree(h->d_cut_ptr);
    cudaFree(h->d_cut_tab);
    for (void* p : h->shared) fu_agmg_internal::release_buffer(p);
    for (void* p : h->owned) cudaFree(p);
    if (h->h_bnd) cudaFreeHost(h->h_bnd);
    if (h->h_grp_entry) cudaFreeHost(h->h_grp_entry);
    if (h->h_argmax) cudaFreeHost(h->h_argmax);
    if (h->h_count) cudaFreeHost(h->h_count);
    if (h->d_watch_ids) cudaFree(h->d_watch_ids);
    if (h->d_watch) cudaFree(h->d_watch);
    if (h->h_watch) cudaFreeHost(h->h_watch);
    if (h->stream) cudaStreamDestroy(h->stream);
    delete h;
}

int32_t argmax(FuGpuSweHandle* h, int n, const double* metric, ArgMax& out, const int* ids = nullptr) {
    const int blocks = std::min(blocks_for(n), h->reduce_blocks);
    k_argmax_blocks<<<blocks, BLOCK, 0, h->stream>>>(n, metric, h->d_argmax_partial, ids);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    k_argmax_final<<<1, BLOCK, 0, h->stream>>>(blocks, h->d_argmax_partial, h->d_error, h->d_argmax);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_argmax, h->d_argmax, sizeof(ArgMax), cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    out = *h->h_argmax;
    return FU_GPU_AGMG_OK;
}

int32_t count(FuGpuSweHandle* h, int n, const uint8_t* flags, int64_t& out) {
    k_count_blocks<<<h->reduce_blocks, BLOCK, 0, h->stream>>>(n, flags, h->d_count_partial);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    k_count_final<<<1, BLOCK, 0, h->stream>>>(h->reduce_blocks, h->d_count_partial, h->d_count);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_count, h->d_count, sizeof(int64_t), cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    out = *h->h_count;
    return FU_GPU_AGMG_OK;
}

bool jacobi_requested(const fu_env::Reader& env) {
    std::string v;
    return env.text("FAST_UNSTEADY_GPU_PRECOND", v) && (v == "jacobi" || v == "auto");
}

// Settings of the certified stop. A value that cannot be read is refused, so a run never uses a
// stop other than the one it names.
bool read_cert_settings(FuGpuSweHandle* h) {
    using fu_env::Low;
    constexpr double ANY = std::numeric_limits<double>::max();
    fu_env::Reader env;
    // On by default only with Jacobi, whose tolerances are its own. Its estimate, and either rule
    // ending a solve by itself, are too loose for multigrid (`SWE_PRESSURE_TOL`).
    bool on = jacobi_requested(env);
    env.flag("FAST_UNSTEADY_GPU_SWE_CERT_STOP", on);
    double tol = SWE_CERT_TOL;
    env.real("FAST_UNSTEADY_GPU_SWE_CERT_TOL", Low::Excluded, 0.0, ANY, tol);
    h->cert_tol = on ? tol : 0.0;
    h->cert_vtol = SWE_CERT_VTOL;
    env.real("FAST_UNSTEADY_GPU_SWE_CERT_VTOL", Low::Excluded, 0.0, ANY, h->cert_vtol);
    h->cert_mode = fu_agmg_internal::default_cert_mode();
    fu_agmg_internal::read_cert_mode(env, "FAST_UNSTEADY_GPU_SWE_CERT_MODE", h->cert_mode);
    h->cert_enclosure = h->cert_mode == fu_agmg_internal::FU_CERT_ENCLOSURE;
    if (h->cert_enclosure) h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
    h->inexact = on;
    env.flag("FAST_UNSTEADY_GPU_SWE_INEXACT", h->inexact);
    env.flag("FAST_UNSTEADY_DW_DIAG", h->diag);
    if (!env.ok()) set_swe_error(&h->last_error, env.error());
    return env.ok();
}

// Preconditioner of the pressure solves. A value that cannot be read is refused.
bool read_precond_settings(FuGpuSweHandle* h) {
    fu_env::Reader env;
    std::string v;
    if (env.text("FAST_UNSTEADY_GPU_PRECOND", v) && v != "amg" && v != "jacobi" && v != "auto")
        env.refuse("FAST_UNSTEADY_GPU_PRECOND", "amg, jacobi or auto");
    h->jacobi = jacobi_requested(env);
    h->compact = true;
    env.flag("FAST_UNSTEADY_GPU_SWE_COMPACT", h->compact);
    env.flag("FAST_UNSTEADY_GPU_SWE_SPARSE", h->sparse);
    h->sparse &= h->compact;
    if (h->jacobi && !env.text("FAST_UNSTEADY_GPU_SWE_CERT_MODE", v))
        h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
    h->jacobi_opts.tighten = h->cert_tol > 0 && h->cert_mode == fu_agmg_internal::FU_CERT_SCHUR_COLLATZ
                                 ? 1.0 : SWE_JACOBI_TIGHTEN;
    env.real("FAST_UNSTEADY_GPU_JACOBI_TIGHTEN", fu_env::Low::Excluded, 0.0, 1.0, h->jacobi_opts.tighten);
    env.flag("FAST_UNSTEADY_GPU_SWE_FP32_IR", h->fp32_ir);
    h->fused = h->fp32_ir;
    env.flag("FAST_UNSTEADY_GPU_SWE_FUSED", h->fused);
    if (h->fp32_ir && !h->fused) env.refuse("FAST_UNSTEADY_GPU_SWE_FP32_IR", "SWE_FUSED enabled");
    env.integer("FAST_UNSTEADY_GPU_JACOBI_MAX_ITERS", 1, 100000, h->jacobi_opts.max_iters);
    if (!env.ok()) {
        set_swe_error(&h->last_error, env.error());
        return false;
    }
    if (h->fused && !(h->jacobi && h->cert_tol > 0 &&
                      h->cert_mode == fu_agmg_internal::FU_CERT_SCHUR_COLLATZ)) {
        set_swe_error(&h->last_error, "FAST_UNSTEADY_GPU_SWE_FUSED requires Jacobi and Schur-Collatz");
        return false;
    }
    return true;
}

// Relative residual tolerance of the session's solver. A tolerance the caller names stands.
bool read_pressure_tol(FuGpuSweHandle* h, double& tol) {
    fu_env::Reader env;
    std::string v;
    if (env.text("FAST_UNSTEADY_GPU_AMG_TOL", v) && !v.empty()) {
        env.real("FAST_UNSTEADY_GPU_AMG_TOL", fu_env::Low::Excluded, 0.0, std::numeric_limits<double>::max(), tol);
    } else if (!h->jacobi && h->cert_tol == 0.0 && (!(tol > 0.0) || tol == AGMG_DEFAULT_TOL)) {
        tol = SWE_PRESSURE_TOL;
    }
    h->pressure_tol = tol;
    if (!env.ok()) set_swe_error(&h->last_error, env.error());
    return env.ok();
}

const char* device_error_text(int32_t code) {
    switch (code) {
        case FU_GPU_SWE_ERR_TRACE_SECTOR: return "characteristic trace MissingNodeSector";
        case FU_GPU_SWE_ERR_TRACE_TIME: return "characteristic trace TimeDidNotAdvance";
        case FU_GPU_SWE_ERR_TRACE_LIMIT: return "characteristic trace crossed too many cells";
        case FU_GPU_SWE_ERR_WEIGHT: return "invalid SWE pressure weight";
        case FU_GPU_SWE_ERR_ROW: return "invalid native SWE continuity row";
        default: return "unknown device error";
    }
}

// Certified-stop tolerance of a step (ft): the setting, a thousandth of the step's volume
// tolerance, and the stage error that moves no face velocity by more than `cert_vtol`. A face's
// velocity is (b - g dt (s1 - s0) / dn) gamma with gamma <= 1, so a stage error of at most `e` in
// both cells moves it by at most 2 g dt e / dn; the shortest `dn` of the mesh bounds every face.
double step_cert_tol(const FuGpuSweHandle* h, double volume_tolerance, double seconds) {
    double tol = std::min(h->cert_tol, 1e-3 * volume_tolerance);
    const double gain = 2.0 * h->m.gravity * seconds * h->max_inv_dist;
    if (gain > 0.0) tol = std::min(tol, h->cert_vtol / gain);
    return tol;
}

int32_t device_failure(FuGpuSweHandle* h, int32_t code) {
    set_swe_error(&h->last_error, std::string("SWE-VRAM step: ") + device_error_text(code));
    return FU_GPU_AGMG_ERR_INVALID_ARG;
}

// Grow the seeds in `d_marked` by the halo layers (`PartialGrid::expand`). Leaves the selection
// unchanged when it returns None. After a sweep (`freeze`), the discharge of the faces leaving
// the sweep's face list is frozen.
int32_t expand(FuGpuSweHandle* h, int64_t cap, bool freeze, double seconds) {
    const DevMesh& m = h->m;
    const int gf = blocks_for(m.F);
    int64_t seeds = 0;
    int32_t rc = count(h, m.C, h->d_marked, seeds);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (seeds == 0 || seeds > cap) return FU_GPU_AGMG_OK;
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_new_face_mask, 0, m.F, h->stream));
    int64_t marked_count = seeds;
    for (int layer = 0; layer < HALO_LAYERS; ++layer) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_expanded, h->d_marked, m.C, cudaMemcpyDeviceToDevice, h->stream));
        k_expand_faces<<<gf, BLOCK, 0, h->stream>>>(m, h->d_marked, h->d_expanded, h->d_new_face_mask);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        int64_t expanded = 0;
        rc = count(h, m.C, h->d_expanded, expanded);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (expanded > cap) return FU_GPU_AGMG_OK;
        if (expanded == marked_count) break;
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_marked, h->d_expanded, m.C, cudaMemcpyDeviceToDevice, h->stream));
        marked_count = expanded;
    }
    int64_t physical = 0;
    rc = count(h, m.P, h->d_marked, physical);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (physical == 0) return FU_GPU_AGMG_OK;
    k_expand_boundary<<<gf, BLOCK, 0, h->stream>>>(m, h->d_marked, h->d_new_face_mask);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    int64_t total = 0;
    rc = count(h, m.C, h->d_marked, total);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (total > cap) return FU_GPU_AGMG_OK;
    // Accept the subset.
    if (freeze) {
        k_freeze<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_mask, h->d_new_face_mask, h->d_iter, h->d_prev,
                                               h->d_carry, h->d_area, h->d_b, h->d_gamma, h->d_frozen, seconds,
                                               h->partial);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
    }
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_face_mask, h->d_new_face_mask, m.F, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_selected, h->d_marked, m.C, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_node_mask, 0, std::max(m.N, 1), h->stream));
    k_node_mask<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_mask, h->d_node_mask);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    h->partial = 1;
    h->selected_count = total;
    h->active_rows = physical;
    return FU_GPU_AGMG_OK;
}

int32_t compact_selection(FuGpuSweHandle* h) {
    auto select = [&](int n, const uint8_t* flags, int* ids, int* tiles, int* sizes) -> int32_t {
        int blocks = blocks_for(n);
        k_tile_counts<<<blocks, BLOCK, 0, h->stream>>>(n, flags, h->d_offsets);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_tile_prefix<<<1, BLOCK, 0, h->stream>>>(blocks, h->d_offsets, tiles, sizes);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_make_list<<<blocks, BLOCK, 0, h->stream>>>(n, flags, h->d_offsets, ids);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        return FU_GPU_AGMG_OK;
    };
    int32_t rc = select(h->m.P, h->d_selected, h->d_active_cells, h->d_tiles, h->d_sizes);
    if (rc != FU_GPU_AGMG_OK) return rc;
    rc = select(h->m.F, h->d_face_mask, h->d_active_faces, nullptr, h->d_sizes + 2);
    if (rc != FU_GPU_AGMG_OK) return rc;
    int sizes[4];
    SWE_TRY(&h->last_error, cudaMemcpyAsync(sizes, h->d_sizes, sizeof(sizes), cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    if (sizes[0] != h->active_rows || sizes[1] < 1 || sizes[2] < 0 || sizes[2] > h->m.F) {
        set_swe_error(&h->last_error, "SWE selection disagrees with its compact list");
        return FU_GPU_AGMG_ERR_PATTERN;
    }
    h->n_tiles = sizes[1];
    h->n_faces = sizes[2];
    return FU_GPU_AGMG_OK;
}

// Private trial. No materialization, state update or change to the incoming
// certificate weights until the stored FP64 solution has passed the same
// directed enclosure used by the full-precision solver.
int32_t try_ir(FuGpuSweHandle* h, Pressure a, SweList cells, Cg g, double tol,
               int packed_tiles, int& iters, const double*& solution) {
    const int full = blocks_for(a.m.P), gr = blocks_for(cells.size);
    const int tiles = cells.ids ? h->n_tiles : full;
    const int* ids = cells.ids ? h->d_tiles : g.packed;
    const auto stream = h->stream;
    ++h->ir_attempts;
    for (int pass = 0; pass < 2; ++pass) {
        const int cap = std::min(48, h->jacobi_opts.max_iters - iters);
        if (cap <= 0) { ++h->ir_cap; break; }
        // Keep the tile count from k_cg_start, including on the second pass.
        CgControl initial{};
        initial.tiles = packed_tiles;
        SWE_TRY(&h->last_error, cudaMemcpyAsync(g.ctl, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream));
        k_ir_start<<<gr, BLOCK, 0, stream>>>(a, cells, g, h->ir, pass == 0);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        CgControl ctl{};
        for (int k = 0; k <= cap; k += 8) {
            for (int j = k; j < k + 8 && j <= cap; ++j) {
                k_ir_dots<<<tiles, BLOCK, 0, stream>>>(a, g, h->ir, ids);
                k_ir_reduce<<<1, BLOCK, 0, stream>>>(g, full, cap);
                if (j < cap) k_ir_update<<<gr, BLOCK, 0, stream>>>(a, cells, g, h->ir);
            }
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            SWE_TRY(&h->last_error, cudaMemcpyAsync(&ctl, g.ctl, sizeof(ctl), cudaMemcpyDeviceToHost, stream));
            SWE_TRY(&h->last_error, cudaStreamSynchronize(stream));
            if (ctl.status) break;
        }
        iters += ctl.steps;
        h->ir_iters += ctl.steps;
        if (ctl.status != 1) {
            if (ctl.bad == IR_CAP) ++h->ir_cap;
            else if (ctl.bad == IR_RANGE) ++h->ir_range;
            else ++h->ir_stall;
            break;
        }
        k_ir_accumulate<<<gr, BLOCK, 0, stream>>>(a, cells, g, h->ir);
        Pressure verify = a;
        verify.inv = g.w;
        k_true_residual<<<gr, BLOCK, 0, stream>>>(verify, cells, g);
        k_spmv_dots<true><<<tiles, BLOCK, 0, stream>>>(verify, g, ids);
        k_cg_reduce<true><<<1, BLOCK, 0, stream>>>(g, full, tol, cap);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        SWE_TRY(&h->last_error, cudaMemcpyAsync(&ctl, g.ctl, sizeof(ctl), cudaMemcpyDeviceToHost, stream));
        SWE_TRY(&h->last_error, cudaStreamSynchronize(stream));
        ++h->ir_checks;
        if (ctl.status == 2) {
            ++h->ir_certified;
            solution = g.x;
            break;
        }
        ++h->ir_miss;
    }
    return FU_GPU_AGMG_OK;
}

// The caller materializes CSR only on a miss and retries the unchanged
// right side. A failed correction never touches the stage.
int32_t try_jacobi(FuGpuSweHandle* h, Pressure a, SweList cells, double tol, bool warmup, int& iters,
                    const double*& solution) {
    if (h->hold > 0) { --h->hold; return FU_GPU_AGMG_OK; }
    ++h->attempts;
    Cg g = h->cg;
    if (!g.r) g.r = h->d_nodev_iter;
    const int n = a.m.P;
    g.p = g.r + n;
    g.w = g.p + n;
    g.s = g.w + n;
    g.x = g.s + n;
    g.sc = g.x + n;
    g.walk = g.sc + n;
    // The assembly argmax has consumed these P entries. The next assembly
    // or correction overwrites them after this solve, including on fallback.
    g.inv_sc = h->d_metric;
    int gr = blocks_for(cells.size), full = blocks_for(n);
    int tiles = cells.ids ? h->n_tiles : full;
    // The partial-grid tile list must survive successive Newton solves. Only
    // borrow that storage on a full grid. The original sum slots stay fixed.
    if (h->sparse && !a.selected && !a.m.local_inertia && !h->forced && a.m.F >= 4096 &&
        h->try_sparse_faces) g.packed = h->d_tiles;
    const int* ids = cells.ids ? h->d_tiles : g.packed;
    auto stream = h->stream;
    SWE_TRY(&h->last_error, cudaMemsetAsync(g.ctl, 0, sizeof(CgControl), stream));
    k_cg_start<<<gr, BLOCK, 0, stream>>>(a, cells, g);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    const double gate = h->fallbacks ? 0.945 : 0.965;
    if (cells.ids) SWE_TRY(&h->last_error, cudaMemsetAsync(g.sums, 0, full * sizeof(CgSums), stream));
    if (h->fp32_ir) {
        // The fused first FP64 product owns the walk test for both paths.
        // No update has run. Preserve its packed list and global reduction slots.
        k_spmv_dots<false, true><<<tiles, BLOCK, 0, stream>>>(a, g, ids, gate * gate);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        CgControl first{};
        SWE_TRY(&h->last_error, cudaMemcpyAsync(&first, g.ctl, sizeof(first), cudaMemcpyDeviceToHost, stream));
        SWE_TRY(&h->last_error, cudaStreamSynchronize(stream));
        if (!first.rejected) {
            const auto start = std::chrono::steady_clock::now();
            const auto rc = try_ir(h, a, cells, g, tol, first.tiles, iters, solution);
            h->ir_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (rc != FU_GPU_AGMG_OK) return rc;
            h->cg_iters += iters;
            if (solution) {
                if (g.packed) {
                    ++h->packed_solves;
                    h->skipped_tiles += full - first.tiles;
                }
                ++h->certified;
                return FU_GPU_AGMG_OK;
            }
            // Restart from the original system. Reset the packing counter
            // before k_cg_start repopulates the list and computes inv_sc.
            SWE_TRY(&h->last_error, cudaMemsetAsync(g.ctl, 0, sizeof(CgControl), stream));
            k_cg_start<<<gr, BLOCK, 0, stream>>>(a, cells, g);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
    }
    const int cap = h->jacobi_opts.max_iters;
    CgControl ctl{};
    for (int k = 0; k <= cap; k += 4) {
        for (int j = k; j < k + 4 && j <= cap; ++j) {
            if (j == 0) {
                k_spmv_dots<false, true><<<tiles, BLOCK, 0, stream>>>(a, g, ids, gate * gate);
            } else {
                k_spmv_dots<false><<<tiles, BLOCK, 0, stream>>>(a, g, ids);
            }
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            k_cg_reduce<false><<<1, BLOCK, 0, stream>>>(g, full, tol, cap);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            if (j < cap) {
                k_cg_update<<<gr, BLOCK, 0, stream>>>(a, cells, g);
                SWE_TRY(&h->last_error, cudaPeekAtLastError());
            }
        }
        k_true_residual<<<gr, BLOCK, 0, stream>>>(a, cells, g);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_spmv_dots<true><<<tiles, BLOCK, 0, stream>>>(a, g, ids);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_cg_reduce<true><<<1, BLOCK, 0, stream>>>(g, full, tol, cap);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        SWE_TRY(&h->last_error, cudaMemcpyAsync(&ctl, g.ctl, sizeof(ctl), cudaMemcpyDeviceToHost, stream));
        SWE_TRY(&h->last_error, cudaStreamSynchronize(stream));
        if (ctl.status == CgControl::retry_exact) {
            // No update was made at the ambiguous stop. Repeat this product
            // using the original divisions, retaining the same recurrence.
            ctl.status = 0;
            g.inv_sc = nullptr;
            SWE_TRY(&h->last_error, cudaMemcpyAsync(g.ctl, &ctl, sizeof(ctl), cudaMemcpyHostToDevice, stream));
            k = ctl.steps - 4; // the loop increments by four
            continue;
        }
        if (ctl.status) break;
    }
    if (g.packed) {
        ++h->packed_solves;
        h->skipped_tiles += full - ctl.tiles;
    }
    iters += ctl.steps;
    h->cg_iters += ctl.steps;
    if (ctl.status == 2) {
        ++h->certified;
        solution = g.x;
        return FU_GPU_AGMG_OK;
    }
    if (!warmup || h->fallbacks) {
        ++h->fallbacks;
        h->hold = 19;
    }
    return FU_GPU_AGMG_OK;
}

// Partial-grid reselection after a sweep (`PartialGrid::after_sweep`).
int32_t reselect(FuGpuSweHandle* h, double tolerance, double seconds) {
    const DevMesh& m = h->m;
    k_mark_change<<<blocks_for(m.C), BLOCK, 0, h->stream>>>(m.C, h->d_before, h->d_iter, h->d_selected,
                                                             h->d_marked, tolerance, h->partial);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    const int64_t cap = h->partial ? static_cast<int64_t>(static_cast<double>(h->selected_count) * MAX_CELL_FRACTION)
                                   : static_cast<int64_t>(static_cast<double>(m.C) * MAX_CELL_FRACTION);
    return expand(h, cap, true, seconds);
}

// Opening selection of a coupled step (`PartialGrid::from_previous_stage`): the accepted wet
// cells and the ghosts of the prescribed and structure faces.
int32_t open_selection(FuGpuSweHandle* h, int nb, int ns) {
    const DevMesh& m = h->m;
    k_mark_wet<<<blocks_for(m.C), BLOCK, 0, h->stream>>>(m, h->d_prev, h->d_marked);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    if (nb + ns > 0) {
        k_mark_ghosts<<<blocks_for(nb + ns), BLOCK, 0, h->stream>>>(m, nb, h->d_bnd, ns, h->d_structure_list,
                                                                    h->d_marked);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
    }
    const int64_t cap = static_cast<int64_t>(static_cast<double>(m.C) * MAX_CELL_FRACTION);
    return expand(h, cap, false, 0.0);
}

}  // namespace

// All per-step masks and pressure vectors are reset or recomputed before use.
// Assembled Jacobi retains a correction and convergence hints. Fused CG starts at zero.
struct FuGpuSweState {
    std::vector<uint64_t> mesh_key;
    std::vector<double> data;
    fu_agmg_internal::JacobiSeed seed;
    int device, mode, cap;
    bool fused, assembled_warmup, inexact;
    double gravity, manning, theta, tol, vtol, tighten;
};

namespace {

// Visit the arrays of an envelope in the order they share one allocation, binary64 first.
template <typename Visit>
void each_envelope_array(GpuEnvelopeF32& e, Visit visit) {
    const size_t cells = size_t(e.num_cells), faces = size_t(e.num_faces);
    visit(e.max_error, cells);
    visit(e.max_error_days, cells);
    visit(e.max_wse, cells);
    visit(e.max_wse_days, cells);
    visit(e.min_wse, cells);
    visit(e.min_wse_days, cells);
    visit(e.max_depth, cells);
    visit(e.max_velocity, faces);
    visit(e.max_velocity_days, faces);
    visit(e.min_velocity, faces);
    visit(e.min_velocity_days, faces);
    visit(e.velocity_started, faces);
}

// The records of `e` laid out from address `base`, and the bytes they take.
std::pair<GpuEnvelopeF32, uint64_t> place_envelope(GpuEnvelopeF32 e, uintptr_t base) {
    uint64_t at = 0;
    each_envelope_array(e, [&](auto*& array, size_t count) {
        if (!array) return;
        at = (at + (GPU_IO_ALIGN - 1)) / GPU_IO_ALIGN * GPU_IO_ALIGN;
        array = reinterpret_cast<std::remove_reference_t<decltype(array)>>(base + at);
        at += count * sizeof(*array);
    });
    return {e, at};
}

// Copy between two host envelopes of the same records and sizes.
void copy_envelope(GpuEnvelopeF32 from, GpuEnvelopeF32 to) {
    std::vector<const void*> sources;
    each_envelope_array(from, [&](auto*& array, size_t) { sources.push_back(array); });
    size_t k = 0;
    each_envelope_array(to, [&](auto*& array, size_t count) {
        if (array) std::memcpy(array, sources[k], count * sizeof(*array));
        ++k;
    });
}

bool same_records(GpuEnvelopeF32 a, GpuEnvelopeF32 b) {
    std::vector<bool> kept;
    each_envelope_array(a, [&](auto*& array, size_t) { kept.push_back(array != nullptr); });
    size_t k = 0;
    bool same = true;
    each_envelope_array(b, [&](auto*& array, size_t) { same = kept[k++] == (array != nullptr) && same; });
    return same;
}

struct Pinned {
    void* ptr = nullptr;
    ~Pinned() { gpu_pinned_free(ptr); }
};

std::array<GpuIoField, 2> snapshot_fields(const FuGpuSweHandle* h) {
    return {{{h->d_prev, uint64_t(h->m.C), GPU_IO_COPY_F64, 0}, {h->d_carry, uint64_t(h->m.F), GPU_IO_F64_TO_F32, 0}}};
}

size_t snapshot_size(const FuGpuSweHandle* h) {
    return 2 * size_t(h->m.C) + 6 * size_t(h->m.F) + 2 * size_t(h->fan_slots);
}

int32_t transfer_snapshot(FuGpuSweHandle* h, const double* input, double* output) {
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    size_t offset = 0;
    for (auto part : std::initializer_list<std::pair<double*, size_t>>{{h->d_prev, size_t(h->m.C)}, {h->d_reference, size_t(h->m.C)},
                      {h->d_prev_nv, size_t(h->m.F)}, {h->d_carry, size_t(h->m.F)},
                      {h->d_mid_prev, 4 * size_t(h->m.F)}, {h->d_nodev_prev, 2 * size_t(h->fan_slots)}}) {
        size_t bytes = part.second * sizeof(double);
        if (bytes) {
            if (input) {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(part.first, input + offset, bytes,
                                                        cudaMemcpyHostToDevice, h->stream));
            } else {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(output + offset, part.first, bytes,
                                                        cudaMemcpyDeviceToHost, h->stream));
            }
        }
        offset += part.second;
    }
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}
} // namespace

extern "C" {

// A matrix-free rejection during warm-up must not discard the prefix's
// ability to fork. Hand the original RHS to assembled Jacobi *before* AMG
// builds any hierarchy. Stay on this path so every subsequent solver hint
// and correction can be restored by the existing Jacobi snapshot.
static int32_t select_warmup_jacobi(FuGpuSweHandle* h) {
    if (!h->d_values) {
        const int32_t rc = dev_alloc(h, &h->d_values, h->nnz);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    fu_agmg_internal::set_jacobi(h->agmg, h->jacobi_opts);
    h->assembled_warmup = true;
    if (h->diag) std::fprintf(stderr, "[gpu-swe-fork] selected assembled Jacobi after fused rejection\n");
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_export_state(FuGpuSweHandle* h, FuGpuSweState** out) {
    if (!out) return FU_GPU_AGMG_ERR_INVALID_ARG;
    *out = nullptr;
    if (!h || !h->steps || !h->jacobi || h->fallbacks || fu_agmg_internal::jacobi_stats(h->agmg).fallbacks) {
        set_swe_error(h ? &h->last_error : nullptr, "SWE fork requires an accepted Jacobi prefix without AMG history");
        return FU_GPU_AGMG_ERR_OUT_OF_ORDER;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    try {
        auto state = std::make_unique<FuGpuSweState>();
        state->mesh_key = h->mesh_key;
        state->device = h->device_id;
        state->gravity = h->m.gravity;
        state->theta = h->m.theta;
        state->manning = h->m.manning_scale;
        state->mode = h->cert_mode;
        state->tol = h->cert_tol;
        state->vtol = h->cert_vtol;
        state->inexact = h->inexact;
        state->cap = h->jacobi_opts.max_iters;
        state->tighten = h->jacobi_opts.tighten;
        state->fused = h->fused;
        state->assembled_warmup = h->assembled_warmup;
        state->data.resize(snapshot_size(h));
        int rc = transfer_snapshot(h, nullptr, state->data.data());
        if (rc == FU_GPU_AGMG_OK && (!h->fused || h->assembled_warmup)) {
            rc = fu_agmg_internal::export_jacobi_seed(h->agmg, state->seed);
            if (rc != FU_GPU_AGMG_OK)
                set_swe_error(&h->last_error, "cannot export Jacobi history with deflation, POD or AMG fallback");
        }
        if (rc == FU_GPU_AGMG_OK) *out = state.release();
        return rc;
    } catch (const std::bad_alloc&) {
        set_swe_error(&h->last_error, "SWE snapshot allocation failed");
        return FU_GPU_AGMG_ERR_BUDGET_EXCEEDED;
    }
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_import_state(FuGpuSweHandle* h, const FuGpuSweState* state) {
    if (!h || !state || h->steps || h->imported || !h->jacobi || state->mesh_key != h->mesh_key ||
        state->device != h->device_id || state->gravity != h->m.gravity || state->manning != h->m.manning_scale ||
        state->theta != h->m.theta || state->mode != h->cert_mode || state->tol != h->cert_tol || state->vtol != h->cert_vtol ||
        state->inexact != h->inexact || state->cap != h->jacobi_opts.max_iters ||
        state->tighten != h->jacobi_opts.tighten || state->fused != h->fused || state->data.size() != snapshot_size(h)) {
        set_swe_error(h ? &h->last_error : nullptr, "incompatible SWE snapshot or non-fresh target");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    if (state->assembled_warmup && !h->assembled_warmup) {
        const int32_t rc = select_warmup_jacobi(h);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    if (!h->fused || h->assembled_warmup) {
        int rc = fu_agmg_internal::import_jacobi_seed(h->agmg, state->seed);
        if (rc != FU_GPU_AGMG_OK) {
            set_swe_error(&h->last_error, "cannot import Jacobi history into this pressure solver");
            return rc;
        }
    }
    int rc = transfer_snapshot(h, state->data.data(), nullptr);
    h->imported = rc == FU_GPU_AGMG_OK;
    h->last_step_compact = false;
    return rc;
}

FU_GPU_AGMG_API void fu_gpu_swe_destroy_state(FuGpuSweState* state) { delete state; }


static int32_t create_swe(const FuGpuSweMeshDesc*, const FuGpuSweConfig*, bool, const float*, FuGpuSweHandle**);

FU_GPU_AGMG_API int32_t fu_gpu_swe_create(const FuGpuSweMeshDesc* mesh, const FuGpuSweConfig* cfg,
                                          FuGpuSweHandle** out) {
    try {
        return create_swe(mesh, cfg, false, nullptr, out);
    } catch (const std::bad_alloc&) {
        set_swe_error(nullptr, "fu_gpu_swe_create: face table allocation failed");
        return FU_GPU_AGMG_ERR_CUDA;
    }
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_create_split(const FuGpuSweMeshDesc* mesh, const FuGpuSweConfig* cfg,
                                                const float* tab_n, FuGpuSweHandle** out) {
    return create_swe(mesh, cfg, true, tab_n, out);
}

static int32_t create_swe(const FuGpuSweMeshDesc* mesh, const FuGpuSweConfig* cfg, bool split,
                          const float* tab_n, FuGpuSweHandle** out) {
    if (!mesh || !cfg || !out) {
        set_swe_error(nullptr, "fu_gpu_swe_create: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (mesh->abi_version != FU_GPU_SWE_ABI_VERSION || cfg->abi_version != FU_GPU_SWE_ABI_VERSION) {
        set_swe_error(nullptr, "fu_gpu_swe_create: ABI version mismatch");
        return FU_GPU_AGMG_ERR_ABI_MISMATCH;
    }
    const int32_t C = mesh->num_cells, P = mesh->num_physical, F = mesh->num_faces, N = mesh->num_nodes;
    if (P <= 0 || C < P || F <= 0 || N < 0 || mesh->upper_nnz < P || !(mesh->gravity > 0.0)) {
        set_swe_error(nullptr, "fu_gpu_swe_create: invalid mesh dimensions");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const bool elm = mesh->local_inertia == 0;
    if (!mesh->cell_min_elev || !mesh->cell_surface_area || !mesh->cell_vol_ptr || !mesh->ring_ptr ||
        !mesh->ring_face || !mesh->ring_orient || !mesh->face_cells || !mesh->face_points || !mesh->face_normal ||
        !mesh->face_length || !mesh->face_min_elev || !mesh->face_inv_dist || !mesh->face_tab_ptr ||
        !mesh->tangent_face || !mesh->tangent_coef || !mesh->boundary_side || !mesh->upper_row_ptr ||
        !mesh->upper_col_idx || !mesh->face_upper_slot || !mesh->initial_stage || !mesh->initial_velocity ||
        (elm && (!mesh->ring_edge || !mesh->nfit_ptr || !mesh->fan_ptr || !mesh->fan_cell_ptr ||
                 !mesh->fan_perimeter))) {
        set_swe_error(nullptr, "fu_gpu_swe_create: missing mesh array");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const int32_t tab_rows = mesh->face_tab_ptr[F];
    if (mesh->face_tab_ptr[0] != 0 || tab_rows < 0 || tab_rows > INT32_MAX / 3 ||
        !std::is_sorted(mesh->face_tab_ptr, mesh->face_tab_ptr + size_t(F) + 1) ||
        (tab_rows && (!mesh->face_tab || (split && !tab_n)))) {
        set_swe_error(nullptr, "fu_gpu_swe_create: invalid face table");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    // Keep both directions of ABI compatibility without changing the descriptor size.
    FuGpuSweMeshDesc converted{};
    std::vector<float> geometry, roughness_n;
    if (!split && tab_rows) {
        geometry.resize(3ull * tab_rows);
        roughness_n.resize(tab_rows);
        for (int i = 0; i < tab_rows; ++i) {
            std::memcpy(geometry.data() + 3 * i, mesh->face_tab + 4ull * i, 3 * sizeof(float));
            roughness_n[i] = mesh->face_tab[4ull * i + 3];
        }
        converted = *mesh;
        converted.face_tab = geometry.data();
        mesh = &converted;
        tab_n = roughness_n.data();
    }
    auto* h = new FuGpuSweHandle();
    auto fail = [&](int32_t code) {
        set_swe_error(nullptr, h->last_error);
        release(h);
        return code;
    };
    if (!read_cert_settings(h) || !read_precond_settings(h)) return fail(FU_GPU_AGMG_ERR_INVALID_ARG);
    const bool pooled = fu_agmg_internal::shared_buffers();
    const std::shared_ptr<const SweStatics> statics = swe_statics(*mesh, pooled);
    if (statics->error) {
        set_swe_error(&h->last_error, statics->error);
        return fail(FU_GPU_AGMG_ERR_PATTERN);
    }
    int32_t rc = FU_GPU_AGMG_OK;
    FuGpuAgmgConfig agmg_cfg = cfg->agmg;
    if (!read_pressure_tol(h, agmg_cfg.tol)) return fail(FU_GPU_AGMG_ERR_INVALID_ARG);
    // The solver's create refuses a device that does not exist, with the device named, so its
    // error comes before the scope's.
    const DeviceScope device(agmg_cfg.device_id);
    rc = fu_gpu_agmg_create(&agmg_cfg, &h->agmg);
    if (rc != FU_GPU_AGMG_OK) {
        h->last_error = fu_gpu_agmg_last_error(nullptr);
        return fail(rc);
    }
    h->device_id = agmg_cfg.device_id;
    SWE_ON_DEVICE(device, fail);
    fu_agmg_internal::set_vram_active(h->agmg, true);
    if (h->jacobi) {
        // Include the pressure solver controls without hashing padding bytes.
        h->mesh_key = {uint64_t(P), uint64_t(C), uint64_t(F), uint64_t(N),
                       uint64_t(mesh->local_inertia), uint64_t(agmg_cfg.max_iters),
                       uint64_t(agmg_cfg.cycle_mode), uint64_t(agmg_cfg.precision_mode),
                       uint64_t(agmg_cfg.adaptive_switch_iters), uint64_t(agmg_cfg.use_cuda_graph),
                       uint64_t(agmg_cfg.coarsest_max), uint64_t(agmg_cfg.fuse_threshold),
                       uint64_t(agmg_cfg.freeze_steps), uint64_t(h->fp32_ir)};
        for (double value : {agmg_cfg.tol, agmg_cfg.beta, agmg_cfg.mu_max}) {
            uint64_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            h->mesh_key.push_back(bits);
        }
        // A warm-up cannot cross storms with different roughness profiles.
        if (tab_rows) {
            const auto n = fu_agmg_internal::shared_digest(tab_n, size_t(tab_rows) * sizeof(float));
            h->mesh_key.insert(h->mesh_key.end(), {n.bytes, n.lo, n.hi});
        }
        // Pooled meshes already have the digests. A snapshot carries no device pointers.
        for (const auto& arr : static_arrays(*mesh)) {
            if (!arr.second) { h->mesh_key.push_back(0); continue; }
            const auto cached = statics->digests.find(arr.first);
            const auto digest = cached != statics->digests.end() && cached->second.bytes == arr.second
                ? cached->second : fu_agmg_internal::shared_digest(arr.first, arr.second);
            h->mesh_key.insert(h->mesh_key.end(), {digest.bytes, digest.lo, digest.hi});
        }
    }
    if (h->jacobi && !h->fused) fu_agmg_internal::set_jacobi(h->agmg, h->jacobi_opts);
    rc = fu_gpu_agmg_analyze(h->agmg, P, mesh->upper_row_ptr, mesh->upper_col_idx);
    if (rc != FU_GPU_AGMG_OK) {
        h->last_error = fu_gpu_agmg_last_error(h->agmg);
        return fail(rc);
    }
    if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return fail(swe_cuda_fail(&h->last_error, cudaGetLastError(), "cudaStreamCreate", __LINE__));
    }
    fu_agmg_internal::bind_external_stream(h->agmg, h->stream);

    DevMesh& m = h->m;
    m.C = C;
    m.P = P;
    m.F = F;
    m.N = N;
    m.local_inertia = mesh->local_inertia ? 1 : 0;
    m.gravity = mesh->gravity;
    m.manning_scale = cfg->manning_scale > 0.0 ? cfg->manning_scale : DEFAULT_MANNING_SCALE;
    h->nnz = mesh->upper_nnz;
    const int32_t vol_rows = mesh->cell_vol_ptr[C];
    const int32_t ring_len = mesh->ring_ptr[C];
    // Hierarchy rebuilds on this device wait until the session holds its buffers.
    std::unique_lock<std::mutex> admit(fu_agmg_internal::vram_mutex(cfg->agmg.device_id), std::defer_lock);
    if (pooled) admit.lock();
#define UP(dst, src, n)                                                                                 \
    if ((rc = dev_upload(h, statics, &(dst), (src), static_cast<size_t>(n))) != FU_GPU_AGMG_OK) return fail(rc)
    UP(m.cell_min, mesh->cell_min_elev, C);
    UP(m.cell_surface, mesh->cell_surface_area, C);
    UP(m.vol_ptr, mesh->cell_vol_ptr, C + 1);
    UP(m.vol, mesh->cell_vol, 2 * static_cast<size_t>(vol_rows));
    UP(m.ring_ptr, mesh->ring_ptr, C + 1);
    UP(m.ring_face, mesh->ring_face, ring_len);
    UP(m.ring_orient, mesh->ring_orient, ring_len);
    UP(m.face_cells, mesh->face_cells, 2 * static_cast<size_t>(F));
    UP(m.face_points, mesh->face_points, 2 * static_cast<size_t>(F));
    UP(m.normal, mesh->face_normal, 2 * static_cast<size_t>(F));
    UP(m.face_length, mesh->face_length, F);
    UP(m.face_min, mesh->face_min_elev, F);
    UP(m.inv_dist, mesh->face_inv_dist, F);
    UP(m.inv_length, statics->inv_length.data(), F);
    UP(m.tab_ptr, mesh->face_tab_ptr, F + 1);
    UP(m.tab_geom, mesh->face_tab, 3 * static_cast<size_t>(tab_rows));
    // Never retain a second host image of the per-storm column in DevicePool.
    if ((rc = dev_alloc(h, &m.tab_n, tab_rows)) != FU_GPU_AGMG_OK) return fail(rc);
    if (tab_rows) {
        const auto copy = cudaMemcpyAsync(m.tab_n, tab_n, sizeof(float) * tab_rows, cudaMemcpyHostToDevice, h->stream);
        if (copy != cudaSuccess) return fail(swe_cuda_fail(&h->last_error, copy, "copy Manning n", __LINE__));
    }
    if ((rc = dev_alloc(h, &h->d_cut_slot, static_cast<size_t>(F))) != FU_GPU_AGMG_OK) return fail(rc);
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_cut_slot, 0xFF, sizeof(int32_t) * static_cast<size_t>(F), h->stream));
    m.cut_slot = h->d_cut_slot;
    m.cut_ptr = nullptr;
    m.cut_tab = nullptr;
    UP(m.tangent_face, mesh->tangent_face, 6 * static_cast<size_t>(F));
    UP(m.tangent_coef, mesh->tangent_coef, 6 * static_cast<size_t>(F));
    UP(m.boundary_side, mesh->boundary_side, F);
    UP(m.upper_row_ptr, mesh->upper_row_ptr, P + 1);
    UP(m.face_slot, mesh->face_upper_slot, F);
    UP(m.slot_face, statics->slot_face.data(), statics->slot_face.size());
    UP(m.upper_col, mesh->upper_col_idx, mesh->upper_nnz);
    h->d_col_idx = const_cast<int32_t*>(m.upper_col);
    UP(m.lower_ptr, statics->lower_ptr.data(), P + 1);
    UP(m.lower_slot, statics->lower_slot.data(), statics->lower_slot.size());
    UP(m.lower_row, statics->lower_row.data(), statics->lower_row.size());
    if (elm) {
        UP(m.ring_edge, mesh->ring_edge, 2 * static_cast<size_t>(ring_len));
        UP(m.nfit_ptr, mesh->nfit_ptr, N + 1);
        UP(m.nfit_face, mesh->nfit_face, mesh->nfit_ptr[N]);
        UP(m.nfit_weight, mesh->nfit_weight, 2 * static_cast<size_t>(mesh->nfit_ptr[N]));
        UP(m.fan_ptr, mesh->fan_ptr, N + 1);
        UP(m.fan_face, mesh->fan_face, mesh->fan_ptr[N]);
        UP(m.fan_next, mesh->fan_next_side, mesh->fan_ptr[N]);
        UP(m.fan_cell_ptr, mesh->fan_cell_ptr, N + 1);
        UP(m.fan_cell, mesh->fan_cell, mesh->fan_cell_ptr[N]);
        UP(m.fan_perimeter, mesh->fan_perimeter, N);
        h->fan_slots = mesh->fan_cell_ptr[N];
    }
#undef UP
#define AL(ptr, n)                                                                 \
    if ((rc = dev_alloc(h, &(ptr), static_cast<size_t>(n))) != FU_GPU_AGMG_OK) return fail(rc)
    AL(h->d_prev, C);
    AL(h->d_iter, C);
    AL(h->d_before, C);
    AL(h->d_reference, C);
    AL(h->d_prev_nv, F);
    AL(h->d_iter_nv, F);
    AL(h->d_carry, F);
    AL(h->d_mid_prev, 4 * static_cast<size_t>(F));
    AL(h->d_mid_iter, 4 * static_cast<size_t>(F));
    AL(h->d_nodev_prev, 2 * static_cast<size_t>(h->fan_slots));
    AL(h->d_nodev_iter, 2 * static_cast<size_t>(h->fan_slots));
    AL(h->d_nodes, 2 * static_cast<size_t>(N));
    if (h->fused) {
        // The next node vectors have no readers until acceptance. Borrow their storage
        // during CG, also on alternating steps after the accepted vectors swap.
        const size_t needed = 7 * static_cast<size_t>(P);
        if (2 * static_cast<size_t>(h->fan_slots) < needed) { AL(h->cg.r, needed); }
        AL(h->cg.sums, blocks_for(P));
        AL(h->cg.ctl, 1);
        AL(h->cg.sliver, P);
        if (h->fp32_ir) {
            AL(h->ir.r, 5ull * P);
            h->ir.p = h->ir.r + P;
            h->ir.w = h->ir.p + P;
            h->ir.s = h->ir.w + P;
            h->ir.dx = h->ir.s + P;
            AL(h->ir.off, h->nnz);
        }
    }
    AL(h->d_area, F);
    AL(h->d_b, F);
    AL(h->d_gamma, F);
    AL(h->d_known, F);
    AL(h->d_weight, F);
    AL(h->d_frozen, F);
    AL(h->d_target, P);
    AL(h->d_hyd, P);
    AL(h->d_diag, P);
    if (!h->fused) { AL(h->d_values, mesh->upper_nnz); }
    AL(h->d_rhs, P);
    AL(h->d_metric, P);
    AL(h->d_rain, P);
    AL(h->d_face_mask, F);
    AL(h->d_new_face_mask, F);
    AL(h->d_selected, C);
    AL(h->d_marked, C);
    AL(h->d_expanded, C);
    AL(h->d_node_mask, N);
    if (elm) {
        AL(h->d_touched, N);
        AL(h->d_dry, mesh->fan_ptr[N]);
    }
    if (h->compact) {
        AL(h->d_active_cells, P / 4 + 1);
        AL(h->d_active_faces, F);
        AL(h->d_tiles, blocks_for(P));
        AL(h->d_offsets, blocks_for(std::max(P, F)));
        AL(h->d_sizes, 4);
    }
    AL(h->d_face_bnd, F);
    AL(h->d_structure, F);
    AL(h->d_error, 1);
    h->reduce_blocks = std::min(blocks_for(std::max(C, F)), 1024);
    AL(h->d_argmax_partial, h->reduce_blocks);
    AL(h->d_argmax, 1);
    AL(h->d_count_partial, h->reduce_blocks);
    AL(h->d_count, 1);
    if (h->cert_tol > 0.0) {
        for (int32_t f = 0; f < F; ++f) {
            const double inv = static_cast<double>(mesh->face_inv_dist[f]);
            if (std::isfinite(inv) && inv > h->max_inv_dist) h->max_inv_dist = inv;
        }
        AL(h->d_cert_inv, P);
        if (h->cert_mode == fu_agmg_internal::FU_CERT_SCHUR_COLLATZ) AL(h->d_cert_cand, P);
        rc = fu_agmg_internal::set_certified_stop(h->agmg, h->d_cert_inv, h->cert_tol);
        if (rc == FU_GPU_AGMG_OK) {
            rc = fu_agmg_internal::set_certified_stop_mode(
                h->agmg, h->cert_enclosure ? fu_agmg_internal::FU_CERT_ENCLOSURE : h->cert_mode, h->d_cert_cand, P);
        }
        if (rc != FU_GPU_AGMG_OK) {
            h->last_error = fu_gpu_agmg_last_error(h->agmg);
            return fail(rc);
        }
    }
#undef AL
    h->d_row_active = h->d_selected;
    h->d_row_ptr = const_cast<int32_t*>(m.upper_row_ptr);
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_face_bnd, 0xff, sizeof(int32_t) * static_cast<size_t>(F), h->stream));
    if (cudaMallocHost(reinterpret_cast<void**>(&h->h_argmax), sizeof(ArgMax)) != cudaSuccess ||
        cudaMallocHost(reinterpret_cast<void**>(&h->h_count), sizeof(int64_t)) != cudaSuccess) {
        return fail(swe_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost", __LINE__));
    }
    auto err = cudaMemcpyAsync(h->d_prev, mesh->initial_stage, sizeof(double) * C, cudaMemcpyHostToDevice, h->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(h->d_prev_nv, mesh->initial_velocity, sizeof(double) * F, cudaMemcpyHostToDevice, h->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(h->d_carry, mesh->initial_velocity, sizeof(double) * F, cudaMemcpyHostToDevice, h->stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(h->stream);
    if (err != cudaSuccess) return fail(swe_cuda_fail(&h->last_error, err, "initial state upload", __LINE__));
    *out = h;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_step(FuGpuSweHandle* h, const FuGpuSweStepInput* in, FuGpuSweStepOutput* out,
                                        double* out_normal_stage) {
    if (!h || !in || !out) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_step: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    const auto t0 = std::chrono::steady_clock::now();
    const DevMesh& m = h->m;
    if (!(in->seconds > 0.0) || !(in->stage_tolerance > 0.0) || !(in->volume_tolerance > 0.0) ||
        in->maximum_sweeps <= 0 || in->num_boundary < 0 || (in->num_boundary > 0 && !in->boundary) ||
        in->num_structure_faces < 0 || (in->num_structure_faces > 0 && !in->structure_faces) ||
        (in->num_structure_faces > 0 && !in->coupled)) {
        set_swe_error(&h->last_error, "invalid SWE-ELM step controls");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const int nb = in->num_boundary;
    const int ns = in->num_structure_faces;
    for (int k = 0; k < ns; ++k) {
        if (in->structure_faces[k] < 0 || in->structure_faces[k] >= m.F) {
            set_swe_error(&h->last_error, "fu_gpu_swe_step: structure face outside the mesh");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    // An accepted step already waits for its stream. On any error drain queued
    // uploads before Rust drops its inputs or a retry reuses the pinned pair.
    struct StepGuard {
        cudaStream_t stream;
        ~StepGuard() { if (stream) cudaStreamSynchronize(stream); }
    } guard{h->stream};
    // Boundary faces and their cell groups in boundary-line order.
    for (int e = 0; e < nb; ++e) {
        const FuGpuSweBoundaryFace& b = in->boundary[e];
        if (b.face < 0 || b.face >= m.F || b.cell < 0 || b.cell >= m.P || b.kind < 0 ||
            b.kind > FU_GPU_SWE_BC_CONNECTION) {
            set_swe_error(&h->last_error, "fu_gpu_swe_step: invalid boundary face");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    if (nb > h->bnd_capacity) {
        // Commit a growth only when every allocation succeeds. Keep the old
        // pinned pair valid on OOM, including a subsequent smaller step.
        FuGpuSweBoundaryFace* bnd = nullptr;
        int32_t* group = nullptr;
        double* nd = nullptr;
        int32_t rc;
        if ((rc = dev_alloc(h, &bnd, nb)) != FU_GPU_AGMG_OK) return rc;
        if ((rc = dev_alloc(h, &nd, nb)) != FU_GPU_AGMG_OK) return rc;
        if ((rc = dev_alloc(h, &group, nb)) != FU_GPU_AGMG_OK) return rc;
        FuGpuSweBoundaryFace* entries = nullptr;
        int32_t* order = nullptr;
        SWE_TRY(&h->last_error, cudaMallocHost(&entries, sizeof(*entries) * nb));
        const auto status = cudaMallocHost(&order, sizeof(*order) * nb);
        if (status != cudaSuccess) {
            cudaFreeHost(entries);
            return swe_cuda_fail(&h->last_error, status, "boundary order", __LINE__);
        }
        if (h->h_bnd) cudaFreeHost(h->h_bnd);
        if (h->h_grp_entry) cudaFreeHost(h->h_grp_entry);
        h->h_bnd = entries;
        h->h_grp_entry = order;
        h->d_bnd = bnd;
        h->d_nd_stage = nd;
        h->d_grp_entry = group;
        h->bnd_capacity = nb;
    }
    // Allocate `d_stage_mean` lazily whenever non-unit theta is active (including after a
    // mid-session warm-up -> main-run theta transition where `bnd_capacity` was already grown at
    // theta = 1.0).
    if (m.theta != 1.0 && nb > h->stage_mean_capacity) {
        double* stage_mean = nullptr;
        int32_t rc = dev_alloc(h, &stage_mean, nb);
        if (rc != FU_GPU_AGMG_OK) return rc;
        h->d_stage_mean = stage_mean;
        h->stage_mean_capacity = nb;
    }
    // A step that failed part-way may have left its boundary map behind.
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_face_bnd, 0xff, sizeof(int32_t) * static_cast<size_t>(m.F), h->stream));
    if (nb > 0) {
        std::copy_n(in->boundary, nb, h->h_bnd);
        for (int e = 0; e < nb; ++e) h->h_grp_entry[e] = e;
        std::stable_sort(h->h_grp_entry, h->h_grp_entry + nb,
                         [&](int32_t a, int32_t b) { return h->h_bnd[a].cell < h->h_bnd[b].cell; });
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_bnd, h->h_bnd, sizeof(FuGpuSweBoundaryFace) * nb,
                                                cudaMemcpyHostToDevice, h->stream));
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_grp_entry, h->h_grp_entry, sizeof(int32_t) * nb,
                                                cudaMemcpyHostToDevice, h->stream));
        if (m.theta != 1.0)
            SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_stage_mean, 0, sizeof(double) * nb, h->stream));
        k_fill_nan<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_nd_stage);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_bnd_scatter<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_bnd, h->d_face_bnd);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
    }
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_structure, 0, static_cast<size_t>(m.F), h->stream));
    if (ns > 0) {
        if (ns > h->structure_capacity) {
            int32_t rc;
            if ((rc = dev_alloc(h, &h->d_structure_list, ns)) != FU_GPU_AGMG_OK) return rc;
            h->structure_capacity = ns;
        }
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_structure_list, in->structure_faces, sizeof(int32_t) * ns,
                                                cudaMemcpyHostToDevice, h->stream));
        k_flag_faces<<<blocks_for(ns), BLOCK, 0, h->stream>>>(ns, h->d_structure_list, h->d_structure);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
    }
    const bool rain = in->rain_volume != nullptr;
    if (rain) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_rain, in->rain_volume, sizeof(double) * m.P,
                                                cudaMemcpyHostToDevice, h->stream));
    }
    const size_t C = m.C, F = m.F;
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_iter, h->d_prev, sizeof(double) * C, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_iter_nv, h->d_carry, sizeof(double) * F, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_mid_iter, h->d_mid_prev, sizeof(double) * 4 * F, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_nodes, 0, sizeof(double) * 2 * std::max(m.N, 1), h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_area, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_known, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_weight, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_frozen, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_error, 0, sizeof(int32_t), h->stream));
    if (!m.local_inertia) SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_touched, 0, m.N, h->stream));
    const int gf = blocks_for(m.F), gp = blocks_for(m.P), gn = blocks_for(std::max(m.N, 1));
    k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 1, h->floor_flow);
    SWE_TRY(&h->last_error, cudaPeekAtLastError());
    // A step marked coupled without rain opens on the selection of the accepted wet cells and the
    // ghosts of the prescribed and structure faces when it stays under the cap. The host marks a
    // standalone step coupled, with no structure faces, when its own opening selection is partial
    // (a nearly dry mesh); any other standalone step opens on the full grid.
    h->partial = 0;
    h->selected_count = 0;
    h->active_rows = m.P;
    if (in->coupled && !rain) {
        int32_t rc = open_selection(h, nb, ns);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    int pressure_solves = 0;
    int total_iters = 0;
    double solve_ms = 0.0, refresh_ms = 0.0;
    const double seconds = in->seconds;
    if (h->cert_tol > 0.0) {
        const double tol = step_cert_tol(h, in->volume_tolerance, seconds);
        const int32_t rc = fu_agmg_internal::set_certified_stop(h->agmg, h->d_cert_inv, tol);
        if (rc != FU_GPU_AGMG_OK) {
            set_swe_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
            return rc;
        }
        if (h->min_step_tol == 0.0 || tol < h->min_step_tol) h->min_step_tol = tol;
    }
    if (h->momentum.friction) {
        SWE_TRY(&h->last_error, cudaMemsetAsync(h->momentum.friction, 0, 3 * sizeof(double) * F, h->stream));
    }
    for (int sweep = 1; sweep <= in->maximum_sweeps; ++sweep) {
        const int partial = h->partial;
        const bool compact = h->compact && (sweep > 1 || h->sparse) && partial && 4 * h->active_rows < m.P;
        if (compact) {
            int rc = compact_selection(h);
            if (rc != FU_GPU_AGMG_OK) return rc;
            ++h->compact_sweeps;
        }
        SweList cells{compact ? h->d_active_cells : nullptr, compact ? int(h->active_rows) : m.P};
        SweList faces{compact ? h->d_active_faces : nullptr, compact ? h->n_faces : m.F};
        int gr = blocks_for(cells.size), gface = blocks_for(std::max(faces.size, 1));
        if (nb > 0) {
            k_normal_depth<<<blocks_for(nb), BLOCK, 0, h->stream>>>(m, nb, h->d_bnd, h->d_prev, h->d_iter,
                                                                     h->d_nd_stage, sweep);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
        if (!m.local_inertia) {
            k_node_fit<<<gn, BLOCK, 0, h->stream>>>(m, h->d_carry, h->d_iter_nv, h->d_nodes, h->d_node_mask, partial);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
        FaceArgs fa{h->d_face_bnd, h->d_bnd,       h->d_prev,  h->d_iter,      h->d_carry,    h->d_mid_prev,
                    h->d_mid_iter, h->d_nodev_prev, h->d_nodes, h->d_face_mask, h->d_structure, h->d_area,
                    h->d_b,        h->d_gamma,      h->d_known, h->d_weight,    h->d_error,    seconds,
                    sweep,         partial};
        // Probe periodically so that a drying run can re-enter the sparse path.
        const bool pack_faces = h->sparse && sweep == 1 && !partial && !m.local_inertia &&
                                !h->forced && m.F >= 4096 && (h->try_sparse_faces || h->steps % 64 == 0) &&
                                std::isfinite(m.gravity * (seconds * seconds));
        if (pack_faces) {
            SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_sizes, 0, sizeof(int), h->stream));
            k_pack_momentum<<<gf, BLOCK, 0, h->stream>>>(m, fa, h->d_active_faces, h->d_sizes);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            k_faces<false><<<gf, BLOCK, 0, h->stream>>>(m, fa, SweList{h->d_active_faces, m.F}, Momentum{}, h->d_sizes);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        } else if (h->forced) {
            k_faces<true><<<gface, BLOCK, 0, h->stream>>>(m, fa, faces, h->momentum);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        } else {
            k_faces<false><<<gface, BLOCK, 0, h->stream>>>(m, fa, faces, Momentum{});
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
        if (compact && nb) {
            k_boundary_area<<<blocks_for(nb), BLOCK, 0, h->stream>>>(m, fa, nb);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
        if (!m.local_inertia) {
            k_fan_breaks<<<gn, BLOCK, 0, h->stream>>>(m, fa, h->d_node_mask, h->d_touched, h->d_dry, compact);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
        }
        Pressure pressure{m, h->d_weight, h->d_known, h->d_prev, h->d_frozen, rain ? h->d_rain : nullptr,
                          partial ? h->d_face_mask : nullptr, partial ? h->d_selected : nullptr, h->d_bnd,
                          h->d_grp_entry, nb, seconds, h->d_target, h->d_hyd, h->d_diag, h->d_rhs,
                          h->d_cert_inv, h->d_cert_cand};
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_before, h->d_iter, sizeof(double) * C, cudaMemcpyDeviceToDevice, h->stream));
        bool galerkin_done = false;
        ArgMax residual{0.0, -1, 0};
        for (int inner = 0; inner < in->maximum_sweeps; ++inner) {
            k_assemble<<<gr, BLOCK, 0, h->stream>>>(pressure, cells, h->d_iter, h->d_metric, h->d_error,
                                                      h->cert_mode, inner == 0, sweep == 1);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            if (pack_faces && inner == 0) {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_count, h->d_sizes, sizeof(int),
                                                        cudaMemcpyDeviceToHost, h->stream));
            }
            int32_t rc = argmax(h, cells.size, h->d_metric, residual, cells.ids);
            if (rc != FU_GPU_AGMG_OK) return rc;
            if (residual.error != 0) return device_failure(h, residual.error);
            if (pack_faces && inner == 0) {
                int n;
                std::memcpy(&n, h->h_count, sizeof(n));
                ++h->face_probes;
                h->face_skips += m.F - n;
                h->try_sparse_faces = n < m.F / 2;
            }
            const bool above = residual.cell >= 0 && residual.value >= in->volume_tolerance;
            if (inner > 0 && !above) break;
            if (h->fused && !h->assembled_warmup) {
                const auto start = std::chrono::steady_clock::now();
                const double* correction = nullptr;
                int count = 0;
                const double tol = step_cert_tol(h, in->volume_tolerance, seconds) * h->jacobi_opts.tighten;
                rc = try_jacobi(h, pressure, cells, tol, in->warmup, count, correction);
                if (rc != FU_GPU_AGMG_OK) return rc;
                solve_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                total_iters += count;
                if (correction) {
                    k_apply_delta<<<gr, BLOCK, 0, h->stream>>>(m.P, correction, h->d_row_active, h->d_iter, partial, cells);
                    SWE_TRY(&h->last_error, cudaPeekAtLastError());
                    ++pressure_solves;
                    if (!above) break;
                    continue;
                }
                if (in->warmup && !h->fallbacks) {
                    rc = select_warmup_jacobi(h);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                } else if (!h->d_values) {
                    rc = dev_alloc(h, &h->d_values, h->nnz);
                    if (rc != FU_GPU_AGMG_OK) return rc;
                }
            }
            k_materialize<<<gp, BLOCK, 0, h->stream>>>(pressure, h->d_values);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            int32_t kind = 1;
            double ms = 0.0;
            if (!galerkin_done) {
                rc = fu_agmg_internal::refresh_galerkin_device(h->agmg, h->d_values, false, kind, ms);
                galerkin_done = true;
            } else {
                rc = fu_agmg_internal::refresh_diag_from_upper_device(h->agmg, h->d_values, h->d_row_ptr, ms);
                kind = 1;
            }
            if (rc != FU_GPU_AGMG_OK) {
                set_swe_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            refresh_ms += ms;
            int32_t iters = 0, used_k = 0;
            bool converged = false;
            double sms = 0.0, extra = 0.0;
            // Inexact Newton (the diffusion-wave engine's rule): a solve that starts far above the
            // volume tolerance is followed by another one, so its 2-norm tolerance is loosened by
            // the ratio, up to 1000. At the tolerance the full 2-norm tolerance is back.
            const double tol_scale =
                h->inexact && above ? std::min(residual.value / in->volume_tolerance, 1000.0) : 1.0;
            rc = fu_agmg_internal::solve_device(h->agmg, h->d_rhs, h->d_values, nullptr, tol_scale, kind, iters,
                                                used_k, converged, sms, extra);
            if (rc != FU_GPU_AGMG_OK) {
                set_swe_error(&h->last_error, fu_gpu_agmg_last_error(h->agmg));
                return rc;
            }
            if (!converged) {
                set_swe_error(&h->last_error, "SWE-VRAM step: the AGMG pressure solve did not converge");
                return FU_GPU_AGMG_ERR_NOT_CONVERGED;
            }
            solve_ms += sms;
            refresh_ms += extra;
            total_iters += iters;
            const double* delta = fu_agmg_internal::get_solution_device_ptr(h->agmg);
            k_apply_delta<<<gr, BLOCK, 0, h->stream>>>(m.P, delta, h->d_row_active, h->d_iter, partial, cells);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            pressure_solves += 1;
            if (!above) break;
        }
        k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 0, h->floor_flow);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_velocity<<<gface, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_prev, h->d_iter, h->d_area, h->d_b,
                                                 h->d_gamma, h->d_face_mask, h->d_iter_nv, h->d_carry, h->d_stage_mean,
                                                 seconds, partial, faces);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_midpoints<<<gface, BLOCK, 0, h->stream>>>(m, h->d_iter_nv, h->d_area, h->d_face_mask, h->d_mid_iter, partial, faces);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        k_correction<<<gr, BLOCK, 0, h->stream>>>(m, h->d_iter, h->d_before, h->d_row_active, h->d_metric, partial, cells);
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        ArgMax correction{0.0, -1, 0};
        int32_t rc = argmax(h, cells.size, h->d_metric, correction, cells.ids);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (correction.error != 0) return device_failure(h, correction.error);
        const bool reached = pressure_solves >= in->maximum_sweeps;
        const bool converged = correction.value < in->stage_tolerance;
        if (converged || reached) {
            if (!m.local_inertia) {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_nodev_iter, h->d_nodev_prev,
                        sizeof(double) * 2 * h->fan_slots, cudaMemcpyDeviceToDevice, h->stream));
                k_fans<<<gn, BLOCK, 0, h->stream>>>(m, h->d_mid_iter, h->d_dry, h->d_touched, h->d_nodev_iter, 1);
                SWE_TRY(&h->last_error, cudaPeekAtLastError());
            }
            k_accept_cells<<<gp, BLOCK, 0, h->stream>>>(m, h->d_iter);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 1, h->floor_flow);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            k_accept_faces<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_stage_mean, h->d_iter_nv);
            SWE_TRY(&h->last_error, cudaPeekAtLastError());
            if (h->d_carry_start) {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_carry_start, h->d_carry, sizeof(double) * F, cudaMemcpyDeviceToDevice, h->stream));
            }
            SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_carry, h->d_iter_nv, sizeof(double) * F, cudaMemcpyDeviceToDevice, h->stream));
            if (nb > 0) {
                k_accept_boundary<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_bnd, h->d_area, h->d_iter_nv,
                                                                            h->d_carry, in->warmup);
                SWE_TRY(&h->last_error, cudaPeekAtLastError());
            }
            h->last_step_compact = compact;
            std::swap(h->d_reference, h->d_before);
            std::swap(h->d_prev, h->d_iter);
            std::swap(h->d_prev_nv, h->d_iter_nv);
            std::swap(h->d_mid_prev, h->d_mid_iter);
            std::swap(h->d_nodev_prev, h->d_nodev_iter);
            h->can_undo = h->d_carry_start != nullptr;
            if (nb > 0 && out_normal_stage) {
                SWE_TRY(&h->last_error, cudaMemcpyAsync(out_normal_stage, h->d_nd_stage, sizeof(double) * nb,
                                                        cudaMemcpyDeviceToHost, h->stream));
            }
            if (h->d_watch) {
                const int nc = h->watch_cells, nf = h->watch_faces;
                // fa.prev still points at the start of the step. Use the stage
                // before the accepted correction for compact section lookups.
                fa.iter = h->d_reference;
                k_watch<<<blocks_for(std::max({nc, nf, 1})), BLOCK, 0, h->stream>>>(
                    nc, nf, h->d_watch_ids, h->d_prev, h->d_prev_nv, h->d_reference, correction.cell, h->d_watch,
                    m, fa, h->watch_sections, compact, h->watch_carry ? h->d_carry : nullptr);
                SWE_TRY(&h->last_error, cudaPeekAtLastError());
                SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_watch, h->d_watch, sizeof(double) * h->watch_values,
                                                        cudaMemcpyDeviceToHost, h->stream));
            }
            SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
            guard.stream = nullptr;
            out->sweeps = sweep;
            out->pressure_solves = pressure_solves;
            out->converged = converged ? 1 : 0;
            out->reached_limit = reached ? 1 : 0;
            out->residual = residual.value;
            out->residual_cell = residual.cell;
            out->correction = correction.value;
            out->correction_cell = correction.cell;
            out->active_cells = static_cast<int32_t>(h->partial ? h->active_rows : m.P);
            out->krylov_iters = total_iters;
            out->solve_ms = solve_ms;
            out->refresh_ms = refresh_ms;
            out->step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out->vram_used_bytes = h->vram_bytes + fu_agmg_internal::vram_used_bytes(h->agmg);
            h->steps += 1;
            h->sweeps += static_cast<uint64_t>(sweep);
            h->solves += static_cast<uint64_t>(pressure_solves);
            h->krylov += static_cast<uint64_t>(total_iters);
            h->limited_steps += reached ? 1 : 0;
            h->step_ms += out->step_ms;
            h->solve_ms += solve_ms;
            h->refresh_ms += refresh_ms;
            return FU_GPU_AGMG_OK;
        }
        rc = reselect(h, in->stage_tolerance, seconds);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    set_swe_error(&h->last_error, "SWE-VRAM step: the last sweep did not accept the timestep");
    return FU_GPU_AGMG_ERR_INVALID_ARG;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_read_state(FuGpuSweHandle* h, double* out_stage, double* out_normal_velocity,
                                              double* out_carry_velocity, double* out_reference_stage) {
    if (!h) {
        set_swe_error(nullptr, "fu_gpu_swe_read_state: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    const size_t C = h->m.C, F = h->m.F;
    if (out_stage) SWE_TRY(&h->last_error, cudaMemcpyAsync(out_stage, h->d_prev, sizeof(double) * C, cudaMemcpyDeviceToHost, h->stream));
    if (out_normal_velocity)
        SWE_TRY(&h->last_error, cudaMemcpyAsync(out_normal_velocity, h->d_prev_nv, sizeof(double) * F, cudaMemcpyDeviceToHost, h->stream));
    if (out_carry_velocity)
        SWE_TRY(&h->last_error, cudaMemcpyAsync(out_carry_velocity, h->d_carry, sizeof(double) * F, cudaMemcpyDeviceToHost, h->stream));
    if (out_reference_stage)
        SWE_TRY(&h->last_error, cudaMemcpyAsync(out_reference_stage, h->d_reference, sizeof(double) * C, cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_keep_start(FuGpuSweHandle* h) {
    if (!h) {
        set_swe_error(nullptr, "fu_gpu_swe_keep_start: null handle");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (h->d_carry_start) return FU_GPU_AGMG_OK;
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    return dev_alloc(h, &h->d_carry_start, h->m.F);
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_undo_step(FuGpuSweHandle* h) {
    if (!h || !h->can_undo) {
        set_swe_error(h ? &h->last_error : nullptr,
                      "fu_gpu_swe_undo_step: needs a step taken since fu_gpu_swe_keep_start and the last undo");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    // The acceptance swapped the start of the step into the buffers of the next iterate.
    std::swap(h->d_prev, h->d_iter);
    std::swap(h->d_prev_nv, h->d_iter_nv);
    std::swap(h->d_mid_prev, h->d_mid_iter);
    std::swap(h->d_nodev_prev, h->d_nodev_iter);
    std::swap(h->d_carry, h->d_carry_start);
    h->can_undo = false;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_theta(FuGpuSweHandle* h, double theta) {
    if (!h || !(theta >= 0.5 && theta <= 1.0) || (theta != 1.0 && h->m.local_inertia)) {
        set_swe_error(h ? &h->last_error : nullptr,
                      "fu_gpu_swe_set_theta: requires theta in [0.5, 1] and SWE-ELM below 1");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (h->m.theta == theta) return FU_GPU_AGMG_OK;
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->m.theta = theta;
    h->hold = 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_momentum(FuGpuSweHandle* h, double normal, double tangent,
                                                double wind_x, double wind_y, int32_t floor_flow,
                                                int32_t count, const double* factors, int32_t track_friction) {
    if (!h || (count != 0 && (count != h->m.F || !factors)) ||
        !std::isfinite(normal) || !std::isfinite(tangent) ||
        !std::isfinite(wind_x) || !std::isfinite(wind_y)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_set_momentum: invalid forcing");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    if (count) {
        if (!h->d_factors) {
            const int32_t rc = dev_alloc(h, &h->d_factors, count);
            if (rc != FU_GPU_AGMG_OK) return rc;
        }
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_factors, factors, sizeof(double) * count,
                                                cudaMemcpyHostToDevice, h->stream));
        SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    }
    if (track_friction && !h->d_friction) {
        const int32_t rc = dev_alloc(h, &h->d_friction, 3ull * h->m.F);
        if (rc != FU_GPU_AGMG_OK) return rc;
    }
    h->momentum = Momentum{normal, tangent, wind_x, wind_y, count ? h->d_factors : nullptr,
                           track_friction ? h->d_friction : nullptr};
    h->floor_flow = floor_flow;
    h->forced = track_friction || count || tangent != 0.0 || wind_x != 0.0 || wind_y != 0.0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_ir_stats(const FuGpuSweHandle* h, uint64_t* attempts,
                                             uint64_t* certified, uint64_t* fallbacks) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (attempts) *attempts = h->ir_attempts;
    if (certified) *certified = h->ir_certified;
    if (fallbacks) *fallbacks = h->ir_attempts - h->ir_certified;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_read_sections(FuGpuSweHandle* h, int32_t count, double* out_area, double* out_friction) {
    if (!h || (out_friction && !h->momentum.friction) || !out_area || count != h->m.F || count <= 0) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_read_sections: expected one area per face");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    if (h->last_step_compact) {
        FaceArgs fa{};
        fa.face_bnd = h->d_face_bnd;
        fa.bnd = h->d_bnd;
        fa.prev = h->d_iter;       // start of step, after the acceptance swaps
        fa.iter = h->d_reference;  // start of the accepted sweep
        fa.structure = h->d_structure;
        fa.face_mask = h->d_face_mask;
        fa.area = h->d_area;
        k_unselected_area<<<blocks_for(h->m.F), BLOCK, 0, h->stream>>>(h->m, fa, SweList{nullptr, h->m.F});
        SWE_TRY(&h->last_error, cudaPeekAtLastError());
        h->last_step_compact = false;
    }
    if (out_friction) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(out_friction, h->momentum.friction, 3 * sizeof(double) * count,
                                               cudaMemcpyDeviceToHost, h->stream));
    }
    SWE_TRY(&h->last_error, cudaMemcpyAsync(out_area, h->d_area, sizeof(double) * count,
                                             cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

static int32_t set_swe_watch(FuGpuSweHandle* h, int32_t num_cells, const int32_t* cells,
                             int32_t num_faces, const int32_t* faces, bool sections, bool carry = false) {
    if (!h || h->d_watch || num_cells < 0 || num_faces < 0 || (num_cells > 0 && !cells) || (num_faces > 0 && !faces)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_set_watch: needs cell and face lists, named once");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const size_t ids = size_t(num_cells) + num_faces;
    if (ids > size_t(INT32_MAX) - 2) {
        set_swe_error(&h->last_error, "fu_gpu_swe_set_watch: cell and face counts exceed the index limit");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto inside = [](int32_t n, const int32_t* ids, int32_t bound) {
        return !n || std::all_of(ids, ids + n, [bound](int32_t id) { return id >= 0 && id < bound; });
    };
    if (!inside(num_cells, cells, h->m.C) || !inside(num_faces, faces, h->m.F)) {
        set_swe_error(&h->last_error, "fu_gpu_swe_set_watch: index outside the mesh");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    const size_t values = ids * (sections ? 2 : 1) + 2 + (carry ? num_faces : 0);
    const size_t id_bytes = sizeof(int32_t) * std::max<size_t>(ids, 1);
    // Commit only after the pinned allocation, both device allocations and the uploads
    // succeed. An OOM leaves the session unregistered and its VRAM counter unchanged.
    struct Pending {
        int32_t* ids = nullptr;
        double *values = nullptr, *host = nullptr;
        ~Pending() {
            if (ids) cudaFree(ids);
            if (values) cudaFree(values);
            if (host) cudaFreeHost(host);
        }
    } pending;
    SWE_TRY(&h->last_error, cudaMallocHost(&pending.host, sizeof(double) * values));
    SWE_TRY(&h->last_error, cudaMalloc(&pending.ids, id_bytes));
    SWE_TRY(&h->last_error, cudaMalloc(&pending.values, sizeof(double) * values));
    int32_t* d_ids = pending.ids;
    if (num_cells) SWE_TRY(&h->last_error, cudaMemcpyAsync(d_ids, cells, sizeof(int32_t) * num_cells, cudaMemcpyHostToDevice, h->stream));
    if (num_faces) SWE_TRY(&h->last_error, cudaMemcpyAsync(d_ids + num_cells, faces, sizeof(int32_t) * num_faces, cudaMemcpyHostToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->h_watch = std::exchange(pending.host, nullptr);
    h->vram_bytes += id_bytes + sizeof(double) * values;
    std::fill_n(h->h_watch, values, std::numeric_limits<double>::quiet_NaN());
    h->watch_values = values;
    h->watch_sections = sections;
    h->watch_carry = carry;
    h->watch_cells = num_cells;
    h->watch_faces = num_faces;
    h->d_watch_ids = std::exchange(pending.ids, nullptr);
    h->d_watch = std::exchange(pending.values, nullptr);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_clear_watch(FuGpuSweHandle* h) {
    if (!h) return FU_GPU_AGMG_ERR_INVALID_ARG;
    if (!h->d_watch) return FU_GPU_AGMG_OK;
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    const size_t ids = size_t(h->watch_cells) + h->watch_faces;
    cudaFree(std::exchange(h->d_watch_ids, nullptr));
    cudaFree(std::exchange(h->d_watch, nullptr));
    cudaFreeHost(std::exchange(h->h_watch, nullptr));
    h->vram_bytes -= sizeof(int32_t) * std::max<size_t>(ids, 1) + sizeof(double) * h->watch_values;
    h->watch_sections = h->watch_carry = false;
    h->watch_cells = h->watch_faces = 0;
    h->watch_values = 0;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_watch(FuGpuSweHandle* h, int32_t num_cells, const int32_t* cells,
                                             int32_t num_faces, const int32_t* faces) {
    return set_swe_watch(h, num_cells, cells, num_faces, faces, false);
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_line_watch(FuGpuSweHandle* h, int32_t nc, const int32_t* cells,
                                                  int32_t nf, const int32_t* faces) {
    return set_swe_watch(h, nc, cells, nf, faces, true);
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_read_line_watch(FuGpuSweHandle* h, int32_t nc, double* reference,
                                                   int32_t nf, double* area) {
    if (!h || !h->watch_sections || nc != h->watch_cells || nf != h->watch_faces ||
        (nc && !reference) || (nf && !area)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_read_line_watch: expected registered lengths");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const double* extra = h->h_watch + size_t(nc) + nf + 2;
    if (nc) std::memcpy(reference, extra, sizeof(double) * nc);
    if (nf) std::memcpy(area, extra + nc, sizeof(double) * nf);
    return FU_GPU_AGMG_OK;
}

// The same gathered line payload, extended by the carried velocity for
// point rings. The original count-checked line reader still works on it.
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_reference_watch(FuGpuSweHandle* h, int32_t nc, const int32_t* cells,
                                                       int32_t nf, const int32_t* faces) {
    return set_swe_watch(h, nc, cells, nf, faces, true, true);
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_read_reference_watch(FuGpuSweHandle* h, double* reference,
                                                        double* carry, double* area) {
    if (!h || !h->watch_carry || (h->watch_faces && !carry)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_read_reference_watch: missing watch or output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const int nc = h->watch_cells, nf = h->watch_faces;
    const auto rc = fu_gpu_swe_read_line_watch(h, nc, reference, nf, area);
    if (rc == FU_GPU_AGMG_OK && nf)
        std::memcpy(carry, h->h_watch + h->watch_values - nf, sizeof(double) * nf);
    return rc;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_read_watch(FuGpuSweHandle* h, double* out_stage, double* out_velocity,
                                              double* out_correction) {
    if (!h || !h->d_watch || !out_correction || (h->watch_cells && !out_stage) || (h->watch_faces && !out_velocity)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_read_watch: nothing watched or null output");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    // The step that wrote the pinned values waited for them.
    const double* at = h->h_watch;
    if (h->watch_cells) std::memcpy(out_stage, at, sizeof(double) * h->watch_cells);
    if (h->watch_faces) std::memcpy(out_velocity, at + h->watch_cells, sizeof(double) * h->watch_faces);
    std::memcpy(out_correction, at + h->watch_cells + h->watch_faces, sizeof(double) * 2);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_start(FuGpuSweHandle* h, const GpuEnvelopeF32* seed) {
    if (!h || !seed || h->d_env || seed->abi_version != FU_GPU_IO_ABI_VERSION || seed->num_cells != h->m.P ||
        seed->num_faces != h->m.F || !seed->max_wse || !seed->max_wse_days || !seed->max_velocity ||
        !seed->max_velocity_days || !seed->velocity_started || (!seed->min_wse != !seed->min_wse_days) ||
        (!seed->max_error != !seed->max_error_days) || (!seed->min_velocity != !seed->min_velocity_days)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_envelope_start: a missing array, another mesh, or started before");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    const uint64_t bytes = place_envelope(*seed, 0).second;
    char* slab = nullptr;
    const int32_t rc = dev_alloc(h, &slab, bytes);
    if (rc != FU_GPU_AGMG_OK) return rc;
    Pinned pinned;
    if (gpu_pinned_alloc(bytes, &pinned.ptr) != GPU_IO_OK) {
        set_swe_error(&h->last_error, gpu_io_last_error());
        return FU_GPU_AGMG_ERR_CUDA;
    }
    copy_envelope(*seed, place_envelope(*seed, reinterpret_cast<uintptr_t>(pinned.ptr)).first);
    SWE_TRY(&h->last_error, cudaMemcpyAsync(slab, pinned.ptr, bytes, cudaMemcpyHostToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    h->env = place_envelope(*seed, reinterpret_cast<uintptr_t>(slab)).first;
    h->env.cell_bed = h->m.cell_min;
    h->env.skip_min_velocity = 0;
    h->env_bytes = bytes;
    h->d_env = slab;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_update(FuGpuSweHandle* h, float days) {
    if (!h || !h->d_env) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_envelope_update: not started");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    const int32_t rc = gpu_envelope_update_f64_to_f32(&h->env, h->d_prev, h->d_reference, h->d_carry, days, h->stream);
    if (rc != GPU_IO_OK) set_swe_error(&h->last_error, gpu_io_last_error());
    return rc;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_envelope_read(FuGpuSweHandle* h, const GpuEnvelopeF32* out) {
    if (!h || !h->d_env || !out || out->abi_version != FU_GPU_IO_ABI_VERSION || out->num_cells != h->m.P || out->num_faces != h->m.F ||
        !same_records(*out, h->env)) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_envelope_read: not started, or other records than the seed's");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    Pinned pinned;
    if (gpu_pinned_alloc(h->env_bytes, &pinned.ptr) != GPU_IO_OK) {
        set_swe_error(&h->last_error, gpu_io_last_error());
        return FU_GPU_AGMG_ERR_CUDA;
    }
    SWE_TRY(&h->last_error, cudaMemcpyAsync(pinned.ptr, h->d_env, h->env_bytes, cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    copy_envelope(place_envelope(*out, reinterpret_cast<uintptr_t>(pinned.ptr)).first, *out);
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_io_ring(FuGpuSweHandle* h, GpuIoRing** out) {
    if (!h || !out) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_io_ring: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto fields = snapshot_fields(h);
    const int32_t rc = gpu_io_ring_create(h->device_id, gpu_io_snapshot_bytes(fields.data(), int32_t(fields.size())), out);
    if (rc != GPU_IO_OK) {
        set_swe_error(&h->last_error, gpu_io_last_error());
        return rc;
    }
    GpuIoRingStats held{};
    gpu_io_ring_stats(*out, &held);
    h->vram_bytes += held.device_bytes;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_snapshot(FuGpuSweHandle* h, GpuIoRing* ring, uint64_t* ticket) {
    if (!h || !ring || !ticket) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_snapshot: null argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    if (gpu_io_ring_device(ring) != h->device_id) {
        set_swe_error(&h->last_error, "snapshot: output ring belongs to another device");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const auto fields = snapshot_fields(h);
    const int32_t rc = gpu_stream_snapshot_async(ring, h->stream, fields.data(), int32_t(fields.size()), ticket);
    if (rc != GPU_IO_OK) set_swe_error(&h->last_error, gpu_io_last_error());
    return rc;
}

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_carry(FuGpuSweHandle* h, int32_t count, const int32_t* faces,
                                             const double* velocity) {
    if (!h || count < 0 || (count > 0 && (!faces || !velocity))) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_set_carry: invalid argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    for (int32_t k = 0; k < count; ++k) {
        if (faces[k] < 0 || faces[k] >= h->m.F) {
            set_swe_error(&h->last_error, "fu_gpu_swe_set_carry: face outside the mesh");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_carry + faces[k], velocity + k, sizeof(double),
                                                cudaMemcpyHostToDevice, h->stream));
    }
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    return FU_GPU_AGMG_OK;
}

// Replace the crest tables the named faces read (a breach's cut faces, in the order
// given): `row_ends[k]` ends face `faces[k]`'s rows in `rows` (4 floats per row, the
// face-table layout). Count 0 restores every face's mesh table.
FU_GPU_AGMG_API int32_t fu_gpu_swe_set_cut_faces(FuGpuSweHandle* h, int32_t count, const int32_t* faces,
                                                 const int32_t* row_ends, const float* rows) {
    if (!h || count < 0 || (count > 0 && (!faces || !row_ends || !rows))) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_set_cut_faces: invalid argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
    const DeviceScope device(h->device_id);
    SWE_ON_DEVICE(device, );
    for (int32_t k = 0; k < count; ++k) {
        if (faces[k] < 0 || faces[k] >= h->m.F || row_ends[k] <= (k ? row_ends[k - 1] : 0)) {
            set_swe_error(&h->last_error, "fu_gpu_swe_set_cut_faces: face or rows outside the mesh");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
    }
    cudaFree(h->d_cut_ptr);
    cudaFree(h->d_cut_tab);
    h->d_cut_ptr = nullptr;
    h->d_cut_tab = nullptr;
    h->m.cut_ptr = nullptr;
    h->m.cut_tab = nullptr;
    if (count == 0) {
        SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_cut_slot, 0xff, sizeof(int32_t) * h->m.F, h->stream));
        SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
        return FU_GPU_AGMG_OK;
    }
    std::vector<int32_t> ptr(static_cast<size_t>(count) + 1, 0);
    std::vector<int32_t> slot(h->m.F, -1);
    for (int32_t k = 0; k < count; ++k) {
        ptr[static_cast<size_t>(k) + 1] = row_ends[k];
        slot[faces[k]] = k;
    }
    const size_t floats = 4 * static_cast<size_t>(row_ends[count - 1]);
    int32_t rc = dev_alloc(h, &h->d_cut_ptr, ptr.size());
    if (rc != FU_GPU_AGMG_OK) return rc;
    h->owned.pop_back();
    rc = dev_alloc(h, &h->d_cut_tab, floats);
    if (rc != FU_GPU_AGMG_OK) return rc;
    h->owned.pop_back();
    auto err = cudaMemcpyAsync(h->d_cut_ptr, ptr.data(), ptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(h->d_cut_tab, rows, floats * sizeof(float), cudaMemcpyHostToDevice, h->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(h->d_cut_slot, slot.data(), slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream);
    const auto done = cudaStreamSynchronize(h->stream);
    SWE_TRY(&h->last_error, err);
    SWE_TRY(&h->last_error, done);
    h->m.cut_ptr = h->d_cut_ptr;
    h->m.cut_tab = h->d_cut_tab;
    return FU_GPU_AGMG_OK;
}

FU_GPU_AGMG_API void fu_gpu_swe_destroy(FuGpuSweHandle* h) { release(h); }

FU_GPU_AGMG_API const char* fu_gpu_swe_last_error(const FuGpuSweHandle* h) {
    if (h && !h->last_error.empty()) return h->last_error.c_str();
    return g_swe_last_error.c_str();
}

}  // extern "C"
