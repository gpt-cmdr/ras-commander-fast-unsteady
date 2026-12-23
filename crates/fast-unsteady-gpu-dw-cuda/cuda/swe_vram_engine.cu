// MIT License — VRAM-resident SWE-ELM / SWE-LIA step engine (unit theta, one 2D area, FP64).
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

#define FU_GPU_AGMG_EXPORTS
#include "agmg_plugin.h"
#include "agmg_internal.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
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

constexpr double DEFAULT_MANNING_SCALE = 0.6729843849755062;  // 0.3048^(1/3)
constexpr double MINIMUM_RADIUS = 1e-6;
constexpr double RESIDUAL_AREA_FRACTION = 0.1;
constexpr double TRACE_EPSILON_SQUARED = 1e-12;
constexpr double EDGE_FRACTION_EPSILON = 1e-6;
constexpr int32_t TRACE_LIMIT = 1 << 20;
constexpr int HALO_LAYERS = 5;
constexpr double MAX_CELL_FRACTION = 0.3;
constexpr int BLOCK = 256;
// Certified stop of the pressure solves: the largest estimated stage error of a correction (ft)
// and of the face velocities it sets (ft/s). See `step_cert_tol`.
constexpr double SWE_CERT_TOL = 1e-6;
constexpr double SWE_CERT_VTOL = 1e-5;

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
};

__device__ __forceinline__ double knot_radius(const float* knot) {
    const float area = knot[1];
    const float perimeter = knot[2];
    return perimeter > 0.0f ? static_cast<double>(area / perimeter) : 0.0;
}

__device__ __forceinline__ double roughness(double n, double scale) {
    return static_cast<double>(static_cast<float>(n * scale));
}

__device__ Section face_section(const float* curve, int rows, double length, double z, double scale) {
    Section s{0.0, 0.0, 0.0};
    if (rows == 0 || isnan(z)) return s;
    const float* first = curve;
    if (z <= static_cast<double>(first[0])) {
        s.area = first[1];
        s.manning_n = roughness(first[3], scale);
        s.radius = knot_radius(first);
        return s;
    }
    const int upper = first_at_or_above(curve, 4, rows, z);
    const float* low = curve + (upper - 1) * 4;
    const double low_radius = knot_radius(low);
    if (upper < rows) {
        const float* high = curve + upper * 4;
        const double fraction =
            (static_cast<double>(high[0]) - z) / (static_cast<double>(low[0]) - static_cast<double>(high[0]));
        const double high_radius = knot_radius(high);
        const double lower_n = roughness(low[3], scale);
        const double upper_n = roughness(high[3], scale);
        s.area = static_cast<double>(high[1]) +
                 (static_cast<double>(high[1]) - static_cast<double>(low[1])) * fraction;
        s.manning_n = upper_n + (upper_n - lower_n) * fraction;
        s.radius = high_radius + (high_radius - low_radius) * fraction;
        return s;
    }
    const double depth = z - static_cast<double>(low[0]);
    s.area = static_cast<double>(low[1]) + depth * length;
    s.radius = low_radius > 0.0 ? low_radius * s.area / static_cast<double>(low[1]) : depth;
    s.manning_n = roughness(low[3], scale);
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
template <typename Term>
__device__ __forceinline__ double ordered_row_product(int n, Term term) {
    const int tail = n - n % 4;
    double dot = 0.0;
    for (int i = 0; i < tail; i += 4) {
        const double even = term(i) + term(i + 2);
        const double odd = term(i + 1) + term(i + 3);
        dot += even + odd;
    }
    for (int i = n - 1; i >= tail; --i) dot += term(i);
    return dot;
}

// ----------------------------------------------------------------------------------------------
// Device mesh
// ----------------------------------------------------------------------------------------------

struct DevMesh {
    int32_t C, P, F, N;
    int32_t local_inertia;
    double gravity;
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
    const float* tab;
    const int32_t* tangent_face;
    const double* tangent_coef;
    const int32_t* boundary_side;
    const int32_t* upper_row_ptr;
    const int32_t* upper_col;
    const int32_t* face_slot;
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
    const int start = m.tab_ptr[f];
    const int rows = m.tab_ptr[f + 1] - start;
    return face_section(m.tab + 4 * start, rows, static_cast<double>(m.face_length[f]), z, m.manning_scale);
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

__global__ void k_bnd_scatter(int nb, const FuGpuSweBoundaryFace* bnd, int32_t* face_bnd, int set) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nb) return;
    face_bnd[bnd[e].face] = set ? e : -1;
}

// `set_ghost_stages`.
__global__ void k_ghosts(DevMesh m, const int32_t* face_bnd, const FuGpuSweBoundaryFace* bnd, double* stage,
                         int floor_walls) {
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
            default: value = stage[cell]; break;
        }
    }
    stage[ghost] = value;
}

// Normal-depth faces: the section and discharge of this sweep's boundary stage.
__global__ void k_normal_depth(DevMesh m, int nb, FuGpuSweBoundaryFace* bnd, const double* prev,
                               const double* iter, double* nd_stage, int sweep) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nb || bnd[e].kind != FU_GPU_SWE_BC_NORMAL) return;
    FuGpuSweBoundaryFace b = bnd[e];
    const double invert = static_cast<double>(m.face_min[b.face]);
    const double old_ghost = fmax(prev[b.cell], invert);
    const double stage = sweep == 1 ? old_ghost : 0.5 * old_ghost + 0.5 * iter[b.cell];
    nd_stage[e] = stage;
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

// SWE-ELM node velocities from the trace velocity 0.5 carry + 0.5 iterate.
__global__ void k_node_fit(DevMesh m, const double* carry, const double* iter_nv, double* nodes,
                           const uint8_t* node_mask, int partial) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= m.N) return;
    if (partial && !node_mask[n]) return;
    const int r0 = m.nfit_ptr[n];
    const int len = m.nfit_ptr[n + 1] - r0;
    for (int comp = 0; comp < 2; ++comp) {
        nodes[2 * n + comp] = ordered_row_product(len, [&](int i) {
            const int face = m.nfit_face[r0 + i];
            const double trace = 0.5 * carry[face] + 0.5 * iter_nv[face];
            return m.nfit_weight[2 * (r0 + i) + comp] * trace;
        });
    }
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
__global__ void k_faces(DevMesh m, FaceArgs a) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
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
    a.area[f] = s.area;
    if (a.partial && !a.face_mask[f]) return;

    // Ordinary walls carry no momentum. Native traces the perimeter faces of a structure
    // connection and applies friction to them wherever they are wet.
    const bool no_advection = cell >= 0 && e < 0 && !structure;
    double b = 0.0;
    if (!no_advection) {
        if (m.local_inertia) {
            b = a.carry[f];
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
            }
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
        const double drag = ((s.manning_n * s.manning_n) * gravity_step) * speed;
        gamma = power / (drag + power);
    }
    const double pressure_scale = m.gravity * (a.seconds * a.seconds);
    const double weight = ((pressure_scale * s.area) * gamma) * m.inv_dist[f];
    if (!(weight >= 0.0) || isinf(weight)) atomicCAS(a.error, 0, FU_GPU_SWE_ERR_WEIGHT);
    a.b[f] = b;
    a.gamma[f] = gamma;
    a.known[f] = ((s.area * a.seconds) * gamma) * b;
    a.weight[f] = weight;
}

// Interior continuity targets of the active rows.
__global__ void k_targets(DevMesh m, const double* prev, const double* known, const double* frozen,
                          const uint8_t* face_mask, const uint8_t* row_active, double* target, double seconds,
                          int partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.P) return;
    if (partial && !row_active[i]) {
        target[i] = 0.0;
        return;
    }
    double volume, slope;
    storage_of(m, i, prev[i], volume, slope);
    double t = volume;
    for (int k = m.ring_ptr[i]; k < m.ring_ptr[i + 1]; ++k) {
        const int f = m.ring_face[k];
        int sign;
        if (boundary_cell(m, f, sign) >= 0) continue;
        const double orientation = static_cast<double>(m.ring_orient[k]);
        if (partial && !face_mask[f]) {
            t -= (orientation * frozen[f]) * seconds;
        } else {
            t -= orientation * known[f];
        }
    }
    target[i] = t;
}

// Hydraulic matrix of this sweep (`ActivePressure::prepare_native`): each active row's diagonal
// sums its selected interior weights in ring order; each upper slot holds minus the weights of
// the selected faces it links. Rows outside the selection are zero.
__global__ void k_prepare(DevMesh m, const double* weight, const uint8_t* face_mask, const uint8_t* row_active,
                          double* hyd, int partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.P) return;
    const int d = m.upper_row_ptr[i];
    const int end = m.upper_row_ptr[i + 1];
    for (int k = d; k < end; ++k) hyd[k] = 0.0;
    if (partial && !row_active[i]) return;
    double diag = 0.0;
    for (int k = m.ring_ptr[i]; k < m.ring_ptr[i + 1]; ++k) {
        const int f = m.ring_face[k];
        int sign;
        if (boundary_cell(m, f, sign) >= 0) continue;
        if (partial && !face_mask[f]) continue;
        diag += weight[f];
        const int c0 = m.face_cells[2 * f];
        const int j = c0 == i ? m.face_cells[2 * f + 1] : c0;
        if (j > i) hyd[m.face_slot[f]] -= weight[f];
    }
    hyd[d] = diag;
}

// Boundary-line terms, one thread per cell group in boundary-line order. A stage face adds its
// weight to the hydraulic diagonal in that order, after the interior weights.
__global__ void k_bnd_targets(int groups, const int32_t* grp_ptr, const int32_t* grp_entry,
                              const FuGpuSweBoundaryFace* bnd, const int32_t* upper_row_ptr, const double* known,
                              const double* weight, const uint8_t* face_mask, double* target, double* hyd,
                              double seconds, int partial) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    for (int k = grp_ptr[g]; k < grp_ptr[g + 1]; ++k) {
        const FuGpuSweBoundaryFace& b = bnd[grp_entry[k]];
        if (partial && !face_mask[b.face]) continue;
        const double sign = static_cast<double>(b.outward_sign);
        double t = target[b.cell];
        if (b.kind == FU_GPU_SWE_BC_STAGE) {
            hyd[upper_row_ptr[b.cell]] += weight[b.face];
            t = (t - sign * known[b.face]) + weight[b.face] * b.elevation;
        } else {
            t = t - (sign * b.discharge) * seconds;
        }
        target[b.cell] = t;
    }
}

__global__ void k_rain(int P, const double* rain, const uint8_t* row_active, double* target, int partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    if (partial && !row_active[i]) return;
    target[i] += rain[i];
}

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
__global__ void k_assemble(DevMesh m, const double* iter, const uint8_t* row_active, const double* target,
                           const double* hyd, double* values, double* rhs, double* metric, int32_t* error,
                           int partial, double* cert_inv, uint8_t* cert_cand, int cert_mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.P) return;
    const int d = m.upper_row_ptr[i];
    const int end = m.upper_row_ptr[i + 1];
    if (partial && !row_active[i]) {
        for (int k = d + 1; k < end; ++k) values[k] = 0.0;
        values[d] = 1.0;
        rhs[i] = 0.0;
        metric[i] = -1.0;
        if (cert_inv) cert_inv[i] = 1.0;
        if (cert_cand) cert_cand[i] = 0;
        return;
    }
    const double s = iter[i];
    double volume, slope;
    storage_of(m, i, s, volume, slope);
    double product = ordered_row_product(end - d, [&](int k) { return hyd[d + k] * iter[m.upper_col[d + k]]; });
    for (int l = m.lower_ptr[i]; l < m.lower_ptr[i + 1]; ++l) {
        product += hyd[m.lower_slot[l]] * iter[m.lower_row[l]];
    }
    for (int k = d + 1; k < end; ++k) values[k] = hyd[k];
    values[d] = hyd[d] + slope;
    const double r = (target[i] - volume) - product;
    rhs[i] = r;
    if (!isfinite(values[d]) || values[d] <= 0.0 || slope < 0.0 || !isfinite(r)) {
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
            const double margin = (2.0 * static_cast<double>(entries) + 32.0) * DBL_EPSILON * fabs(values[d]);
            const double safe = slope - margin;
            cert_inv[i] = (safe > 0.0 && isfinite(safe)) ? __drcp_ru(safe) : -1.0;
            if (cert_cand) cert_cand[i] = (slope < cert_floor && values[d] > 0.0) ? 1 : 0;
        }
    }
}

__global__ void k_apply_delta(int P, const double* delta, const uint8_t* row_active, double* iter, int partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    if (partial && !row_active[i]) return;
    iter[i] += delta[i];
}

// Largest metric (>= 0) with the smallest index among equals: the host's first-largest scan.
__global__ void k_argmax_blocks(int n, const double* metric, ArgMax* partial_out) {
    __shared__ double sv[BLOCK];
    __shared__ int32_t si[BLOCK];
    double best = -1.0;
    int32_t idx = -1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const double v = metric[i];
        if (v >= 0.0 && (idx < 0 || v > best)) {
            best = v;
            idx = i;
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
                           const double* iter, const double* area, const double* b, const double* gamma,
                           const uint8_t* face_mask, double* iter_nv, double seconds, int partial) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F || !face_selected(f, face_mask, partial)) return;
    const double s0 = iter[m.face_cells[2 * f]];
    const double s1 = iter[m.face_cells[2 * f + 1]];
    const double g = gamma[f];
    const double gravity_step = m.gravity * seconds;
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
    } else if (kind == FU_GPU_SWE_BC_STAGE && s0 == s1 && g == 0.0) {
        velocity = b[f] * 0.0;
    } else {
        const double gradient = (s1 - s0) * m.inv_dist[f];
        velocity = (gradient * -gravity_step + b[f]) * g;
    }
    iter_nv[f] = velocity;
}

// Terminal face midpoints (`DoubleC::velocity`) of this sweep's faces.
__global__ void k_midpoints(DevMesh m, const double* nv, const double* area, const uint8_t* face_mask,
                            double* mid, int partial) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F || !face_selected(f, face_mask, partial)) return;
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
    x = sx / weight;
    y = sy / weight;
}

// Node sector vectors (`NodeFan::refresh`) of this sweep's nodes.
__global__ void k_fans(DevMesh m, const double* mid, const double* area, const uint8_t* node_mask, double* nodev,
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
        return end || area[m.fan_face[s0 + i]] <= 0.0;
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
                             double* metric, int partial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.P) return;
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
__global__ void k_accept_faces(DevMesh m, const int32_t* face_bnd, const FuGpuSweBoundaryFace* bnd, double* nv) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    int sign;
    if (boundary_cell(m, f, sign) < 0) return;
    const int e = face_bnd[f];
    if (e < 0 || bnd[e].kind == FU_GPU_SWE_BC_CONNECTION) nv[f] = 0.0;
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
                         const double* area, const double* b, const double* gamma, double* frozen, double seconds,
                         int partial) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    if (!face_selected(f, old_mask, partial) || new_mask[f]) return;
    const double s0 = iter[m.face_cells[2 * f]];
    const double s1 = iter[m.face_cells[2 * f + 1]];
    const double gradient = (s1 - s0) * m.inv_dist[f];
    frozen[f] = ((gradient * -(m.gravity * seconds) + b[f]) * gamma[f]) * area[f];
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
    cudaStream_t stream = nullptr;
    FuGpuAgmgHandle* agmg = nullptr;
    DevMesh m{};
    int32_t nnz = 0;
    int32_t fan_slots = 0;
    uint64_t vram_bytes = 0;
    std::vector<void*> owned;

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
    double* d_hyd = nullptr;       // nnz: hydraulic matrix of the sweep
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
    int32_t* d_grp_ptr = nullptr;
    int32_t* d_grp_entry = nullptr;
    int32_t grp_capacity = 0;
    double* d_nd_stage = nullptr;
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
    int reduce_blocks = 1;

    int32_t partial = 0;
    int64_t selected_count = 0;
    int64_t active_rows = 0;

    // Certified stop of the pressure solves (`SweCertSettings`). `cert_tol` = 0 is the earlier
    // solve: the relative 2-norm tolerance only.
    double cert_tol = 0.0;           // ft
    double cert_vtol = 0.0;          // ft/s
    int32_t cert_mode = 0;           // fu_agmg_internal::FU_CERT_*
    bool inexact = false;
    double max_inv_dist = 0.0;       // 1 / the shortest cell-to-cell distance of the mesh
    double* d_cert_inv = nullptr;    // P
    uint8_t* d_cert_cand = nullptr;  // P, Schur-Collatz only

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
    SWE_TRY(&h->last_error, cudaMemset(*ptr, 0, bytes));
    return FU_GPU_AGMG_OK;
}

template <typename T>
int32_t dev_upload(FuGpuSweHandle* h, const T** out, const T* src, size_t count) {
    T* ptr = nullptr;
    int32_t rc = dev_alloc(h, &ptr, count);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (count > 0) {
        SWE_TRY(&h->last_error, cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    *out = ptr;
    return FU_GPU_AGMG_OK;
}

void release(FuGpuSweHandle* h) {
    if (!h) return;
    if (h->stream) cudaStreamSynchronize(h->stream);
    if (h->diag && h->agmg && h->steps > 0) {
        FuGpuDwSolverStats s{};
        fu_agmg_internal::policy_stats(h->agmg, &s);
        std::fprintf(stderr,
                     "[gpu-swe-diag] steps=%llu sweeps=%llu pressure_solves=%llu krylov=%llu limited_steps=%llu "
                     "step_ms=%.1f solve_ms=%.1f refresh_ms=%.1f cert_mode=%d cert_tol=%.3e min_step_tol=%.3e "
                     "min_dist=%.3f inexact=%d cert_stops=%llu accept(norm,cert,both,none)=%llu,%llu,%llu,%llu "
                     "rebuilds(wet,dt,iters)=%llu,%llu,%llu galerkin=%llu\n",
                     (unsigned long long)h->steps, (unsigned long long)h->sweeps, (unsigned long long)h->solves,
                     (unsigned long long)h->krylov, (unsigned long long)h->limited_steps, h->step_ms, h->solve_ms,
                     h->refresh_ms, h->cert_tol > 0.0 ? h->cert_mode : -1, h->cert_tol, h->min_step_tol,
                     h->max_inv_dist > 0.0 ? 1.0 / h->max_inv_dist : 0.0, h->inexact ? 1 : 0,
                     (unsigned long long)fu_agmg_internal::certified_stops(h->agmg),
                     (unsigned long long)s.accept_norm_only, (unsigned long long)s.accept_cert_only,
                     (unsigned long long)s.accept_both, (unsigned long long)s.accept_none,
                     (unsigned long long)s.rebuilds_wet, (unsigned long long)s.rebuilds_dt,
                     (unsigned long long)s.rebuilds_iters, (unsigned long long)s.galerkin_refreshes);
    }
    if (h->agmg) fu_gpu_agmg_destroy(h->agmg);
    for (void* p : h->owned) cudaFree(p);
    if (h->h_argmax) cudaFreeHost(h->h_argmax);
    if (h->h_count) cudaFreeHost(h->h_count);
    if (h->stream) cudaStreamDestroy(h->stream);
    delete h;
}

int32_t argmax(FuGpuSweHandle* h, int n, const double* metric, ArgMax& out) {
    k_argmax_blocks<<<h->reduce_blocks, BLOCK, 0, h->stream>>>(n, metric, h->d_argmax_partial);
    k_argmax_final<<<1, BLOCK, 0, h->stream>>>(h->reduce_blocks, h->d_argmax_partial, h->d_error, h->d_argmax);
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_argmax, h->d_argmax, sizeof(ArgMax), cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    out = *h->h_argmax;
    return FU_GPU_AGMG_OK;
}

int32_t count(FuGpuSweHandle* h, int n, const uint8_t* flags, int64_t& out) {
    k_count_blocks<<<h->reduce_blocks, BLOCK, 0, h->stream>>>(n, flags, h->d_count_partial);
    k_count_final<<<1, BLOCK, 0, h->stream>>>(h->reduce_blocks, h->d_count_partial, h->d_count);
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->h_count, h->d_count, sizeof(int64_t), cudaMemcpyDeviceToHost, h->stream));
    SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
    out = *h->h_count;
    return FU_GPU_AGMG_OK;
}

std::string lower_env(const char* name, bool& present) {
    const char* e = std::getenv(name);
    present = e != nullptr && *e != '\0';
    std::string v(present ? e : "");
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return v;
}

bool is_off(const std::string& v) { return v == "0" || v == "off" || v == "false" || v == "no"; }

bool positive_number(const std::string& v, double& out) {
    char* end = nullptr;
    out = std::strtod(v.c_str(), &end);
    return end != v.c_str() && *end == '\0' && std::isfinite(out) && out > 0.0;
}

// Settings of the certified stop. A value that cannot be read is refused, so a run never uses a
// stop other than the one it names.
bool read_cert_settings(FuGpuSweHandle* h) {
    bool present = false;
    std::string v = lower_env("FAST_UNSTEADY_GPU_SWE_CERT_STOP", present);
    const bool on = !present || !is_off(v);
    h->cert_tol = on ? SWE_CERT_TOL : 0.0;
    h->cert_vtol = SWE_CERT_VTOL;
    h->cert_mode = fu_agmg_internal::default_cert_mode();
    h->inexact = on;
    v = lower_env("FAST_UNSTEADY_GPU_SWE_CERT_TOL", present);
    if (present && on && !positive_number(v, h->cert_tol)) {
        set_swe_error(&h->last_error, "FAST_UNSTEADY_GPU_SWE_CERT_TOL must be a positive number (ft)");
        return false;
    }
    v = lower_env("FAST_UNSTEADY_GPU_SWE_CERT_VTOL", present);
    if (present && !positive_number(v, h->cert_vtol)) {
        set_swe_error(&h->last_error, "FAST_UNSTEADY_GPU_SWE_CERT_VTOL must be a positive number (ft/s)");
        return false;
    }
    v = lower_env("FAST_UNSTEADY_GPU_SWE_CERT_MODE", present);
    if (present) {
        if (v == "schur-collatz") {
            h->cert_mode = fu_agmg_internal::FU_CERT_SCHUR_COLLATZ;
        } else if (v == "row-sum") {
            h->cert_mode = fu_agmg_internal::FU_CERT_ROW_SUM;
        } else if (v == "legacy-floor") {
            h->cert_mode = fu_agmg_internal::FU_CERT_LEGACY_FLOOR;
        } else {
            set_swe_error(&h->last_error,
                          "FAST_UNSTEADY_GPU_SWE_CERT_MODE must be schur-collatz, row-sum or legacy-floor");
            return false;
        }
    }
    v = lower_env("FAST_UNSTEADY_GPU_SWE_INEXACT", present);
    if (present) h->inexact = !is_off(v);
    v = lower_env("FAST_UNSTEADY_DW_DIAG", present);
    h->diag = present && !is_off(v);
    return true;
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
    int64_t total = 0;
    rc = count(h, m.C, h->d_marked, total);
    if (rc != FU_GPU_AGMG_OK) return rc;
    if (total > cap) return FU_GPU_AGMG_OK;
    // Accept the subset.
    if (freeze) {
        k_freeze<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_mask, h->d_new_face_mask, h->d_iter, h->d_area, h->d_b,
                                               h->d_gamma, h->d_frozen, seconds, h->partial);
    }
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_face_mask, h->d_new_face_mask, m.F, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_selected, h->d_marked, m.C, cudaMemcpyDeviceToDevice, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_node_mask, 0, std::max(m.N, 1), h->stream));
    k_node_mask<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_mask, h->d_node_mask);
    h->partial = 1;
    h->selected_count = total;
    h->active_rows = physical;
    return FU_GPU_AGMG_OK;
}

// Partial-grid reselection after a sweep (`PartialGrid::after_sweep`).
int32_t reselect(FuGpuSweHandle* h, double tolerance, double seconds) {
    const DevMesh& m = h->m;
    k_mark_change<<<blocks_for(m.C), BLOCK, 0, h->stream>>>(m.C, h->d_before, h->d_iter, h->d_selected,
                                                             h->d_marked, tolerance, h->partial);
    const int64_t cap = h->partial ? static_cast<int64_t>(static_cast<double>(h->selected_count) * MAX_CELL_FRACTION)
                                   : static_cast<int64_t>(static_cast<double>(m.C) * MAX_CELL_FRACTION);
    return expand(h, cap, true, seconds);
}

// Opening selection of a coupled step (`PartialGrid::from_previous_stage`): the accepted wet
// cells and the ghosts of the prescribed and structure faces.
int32_t open_selection(FuGpuSweHandle* h, int nb, int ns) {
    const DevMesh& m = h->m;
    k_mark_wet<<<blocks_for(m.C), BLOCK, 0, h->stream>>>(m, h->d_prev, h->d_marked);
    if (nb + ns > 0) {
        k_mark_ghosts<<<blocks_for(nb + ns), BLOCK, 0, h->stream>>>(m, nb, h->d_bnd, ns, h->d_structure_list,
                                                                    h->d_marked);
    }
    const int64_t cap = static_cast<int64_t>(static_cast<double>(m.C) * MAX_CELL_FRACTION);
    return expand(h, cap, false, 0.0);
}

}  // namespace

extern "C" {

FU_GPU_AGMG_API int32_t fu_gpu_swe_create(const FuGpuSweMeshDesc* mesh, const FuGpuSweConfig* cfg,
                                          FuGpuSweHandle** out) {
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
    auto* h = new FuGpuSweHandle();
    auto fail = [&](int32_t code) {
        set_swe_error(nullptr, h->last_error);
        release(h);
        return code;
    };
    if (!read_cert_settings(h)) return fail(FU_GPU_AGMG_ERR_INVALID_ARG);
    int32_t rc = FU_GPU_AGMG_OK;
    FuGpuAgmgConfig agmg_cfg = cfg->agmg;
    rc = fu_gpu_agmg_create(&agmg_cfg, &h->agmg);
    if (rc != FU_GPU_AGMG_OK) {
        set_swe_error(nullptr, fu_gpu_agmg_last_error(nullptr));
        delete h;
        return rc;
    }
    fu_agmg_internal::set_vram_active(h->agmg, true);
    rc = fu_gpu_agmg_analyze(h->agmg, P, mesh->upper_row_ptr, mesh->upper_col_idx);
    if (rc != FU_GPU_AGMG_OK) {
        h->last_error = fu_gpu_agmg_last_error(h->agmg);
        return fail(rc);
    }
    if (cudaStreamCreate(&h->stream) != cudaSuccess) {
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
    const int32_t tab_rows = mesh->face_tab_ptr[F];
    std::vector<double> inv_length(F);
    for (int32_t f = 0; f < F; ++f) inv_length[f] = 1.0 / static_cast<double>(mesh->face_length[f]);
#define UP(dst, src, n)                                              \
    if ((rc = dev_upload(h, &(dst), (src), static_cast<size_t>(n))) != FU_GPU_AGMG_OK) return fail(rc)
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
    UP(m.inv_length, inv_length.data(), F);
    UP(m.tab_ptr, mesh->face_tab_ptr, F + 1);
    UP(m.tab, mesh->face_tab, 4 * static_cast<size_t>(tab_rows));
    UP(m.tangent_face, mesh->tangent_face, 6 * static_cast<size_t>(F));
    UP(m.tangent_coef, mesh->tangent_coef, 6 * static_cast<size_t>(F));
    UP(m.boundary_side, mesh->boundary_side, F);
    UP(m.upper_row_ptr, mesh->upper_row_ptr, P + 1);
    UP(m.face_slot, mesh->face_upper_slot, F);
    UP(m.upper_col, mesh->upper_col_idx, mesh->upper_nnz);
    h->d_col_idx = const_cast<int32_t*>(m.upper_col);
    {
        // The reflected half: for each row, the earlier rows whose upper slots name it, in row
        // order (the order the host adds them).
        std::vector<int32_t> lower_count(static_cast<size_t>(P) + 1, 0);
        for (int32_t r = 0; r < P; ++r) {
            if (mesh->upper_row_ptr[r] >= mesh->upper_row_ptr[r + 1] ||
                mesh->upper_col_idx[mesh->upper_row_ptr[r]] != r) {
                set_swe_error(&h->last_error, "fu_gpu_swe_create: a row does not start with its diagonal");
                return fail(FU_GPU_AGMG_ERR_PATTERN);
            }
            for (int32_t k = mesh->upper_row_ptr[r] + 1; k < mesh->upper_row_ptr[r + 1]; ++k) {
                const int32_t c = mesh->upper_col_idx[k];
                if (c <= r || c >= P) {
                    set_swe_error(&h->last_error, "fu_gpu_swe_create: upper pattern is not strictly upper");
                    return fail(FU_GPU_AGMG_ERR_PATTERN);
                }
                lower_count[static_cast<size_t>(c) + 1] += 1;
            }
        }
        for (int32_t r = 0; r < P; ++r) lower_count[r + 1] += lower_count[r];
        std::vector<int32_t> lower_slot(static_cast<size_t>(lower_count[P]));
        std::vector<int32_t> lower_row(static_cast<size_t>(lower_count[P]));
        std::vector<int32_t> fill(lower_count.begin(), lower_count.end() - 1);
        for (int32_t r = 0; r < P; ++r) {
            for (int32_t k = mesh->upper_row_ptr[r] + 1; k < mesh->upper_row_ptr[r + 1]; ++k) {
                const int32_t at = fill[mesh->upper_col_idx[k]]++;
                lower_slot[at] = k;
                lower_row[at] = r;
            }
        }
        UP(m.lower_ptr, lower_count.data(), P + 1);
        UP(m.lower_slot, lower_slot.data(), lower_slot.size());
        UP(m.lower_row, lower_row.data(), lower_row.size());
    }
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
    AL(h->d_area, F);
    AL(h->d_b, F);
    AL(h->d_gamma, F);
    AL(h->d_known, F);
    AL(h->d_weight, F);
    AL(h->d_frozen, F);
    AL(h->d_target, P);
    AL(h->d_hyd, mesh->upper_nnz);
    AL(h->d_values, mesh->upper_nnz);
    AL(h->d_rhs, P);
    AL(h->d_metric, P);
    AL(h->d_rain, P);
    AL(h->d_face_mask, F);
    AL(h->d_new_face_mask, F);
    AL(h->d_selected, C);
    AL(h->d_marked, C);
    AL(h->d_expanded, C);
    AL(h->d_node_mask, N);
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
            rc = fu_agmg_internal::set_certified_stop_mode(h->agmg, h->cert_mode, h->d_cert_cand, P);
        }
        if (rc != FU_GPU_AGMG_OK) {
            h->last_error = fu_gpu_agmg_last_error(h->agmg);
            return fail(rc);
        }
    }
#undef AL
    h->d_row_active = h->d_selected;
    h->d_row_ptr = const_cast<int32_t*>(m.upper_row_ptr);
    SWE_TRY(&h->last_error, cudaMemset(h->d_face_bnd, 0xff, sizeof(int32_t) * static_cast<size_t>(F)));
    if (cudaMallocHost(reinterpret_cast<void**>(&h->h_argmax), sizeof(ArgMax)) != cudaSuccess ||
        cudaMallocHost(reinterpret_cast<void**>(&h->h_count), sizeof(int64_t)) != cudaSuccess) {
        return fail(swe_cuda_fail(&h->last_error, cudaGetLastError(), "cudaMallocHost", __LINE__));
    }
    if (cudaMemcpy(h->d_prev, mesh->initial_stage, sizeof(double) * C, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(h->d_prev_nv, mesh->initial_velocity, sizeof(double) * F, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(h->d_carry, mesh->initial_velocity, sizeof(double) * F, cudaMemcpyHostToDevice) != cudaSuccess) {
        return fail(swe_cuda_fail(&h->last_error, cudaGetLastError(), "initial state upload", __LINE__));
    }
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
    // Boundary faces and their cell groups in boundary-line order.
    std::vector<int32_t> order(nb);
    for (int e = 0; e < nb; ++e) {
        const FuGpuSweBoundaryFace& b = in->boundary[e];
        if (b.face < 0 || b.face >= m.F || b.cell < 0 || b.cell >= m.P || b.kind < 0 ||
            b.kind > FU_GPU_SWE_BC_CONNECTION) {
            set_swe_error(&h->last_error, "fu_gpu_swe_step: invalid boundary face");
            return FU_GPU_AGMG_ERR_INVALID_ARG;
        }
        order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return in->boundary[a].cell < in->boundary[b].cell; });
    std::vector<int32_t> grp_ptr{0};
    for (int k = 0; k < nb; ++k) {
        if (k > 0 && in->boundary[order[k]].cell != in->boundary[order[k - 1]].cell) {
            grp_ptr.push_back(k);
        }
    }
    if (nb > 0) grp_ptr.push_back(nb);
    const int groups = static_cast<int>(grp_ptr.size()) - 1;
    if (nb > h->bnd_capacity) {
        int32_t rc;
        if ((rc = dev_alloc(h, &h->d_bnd, nb)) != FU_GPU_AGMG_OK) return rc;
        if ((rc = dev_alloc(h, &h->d_nd_stage, nb)) != FU_GPU_AGMG_OK) return rc;
        if ((rc = dev_alloc(h, &h->d_grp_entry, nb)) != FU_GPU_AGMG_OK) return rc;
        if ((rc = dev_alloc(h, &h->d_grp_ptr, nb + 1)) != FU_GPU_AGMG_OK) return rc;
        h->bnd_capacity = nb;
    }
    // A step that failed part-way may have left its boundary map behind.
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_face_bnd, 0xff, sizeof(int32_t) * static_cast<size_t>(m.F), h->stream));
    if (nb > 0) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_bnd, in->boundary, sizeof(FuGpuSweBoundaryFace) * nb,
                                                cudaMemcpyHostToDevice, h->stream));
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_grp_entry, order.data(), sizeof(int32_t) * nb,
                                                cudaMemcpyHostToDevice, h->stream));
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_grp_ptr, grp_ptr.data(), sizeof(int32_t) * grp_ptr.size(),
                                                cudaMemcpyHostToDevice, h->stream));
        std::vector<double> nan_stage(nb, std::numeric_limits<double>::quiet_NaN());
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_nd_stage, nan_stage.data(), sizeof(double) * nb,
                                                cudaMemcpyHostToDevice, h->stream));
        k_bnd_scatter<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_bnd, h->d_face_bnd, 1);
        // The device copy of nan_stage must be complete before the vector goes out of scope.
        SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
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
    if (h->fan_slots > 0) {
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_nodev_iter, h->d_nodev_prev, sizeof(double) * 2 * h->fan_slots,
                                                cudaMemcpyDeviceToDevice, h->stream));
    }
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_nodes, 0, sizeof(double) * 2 * std::max(m.N, 1), h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_area, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_known, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_weight, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_frozen, 0, sizeof(double) * F, h->stream));
    SWE_TRY(&h->last_error, cudaMemsetAsync(h->d_error, 0, sizeof(int32_t), h->stream));
    const int gc = blocks_for(m.C), gf = blocks_for(m.F), gp = blocks_for(m.P), gn = blocks_for(std::max(m.N, 1));
    k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 1);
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
    for (int sweep = 1; sweep <= in->maximum_sweeps; ++sweep) {
        const int partial = h->partial;
        if (nb > 0) {
            k_normal_depth<<<blocks_for(nb), BLOCK, 0, h->stream>>>(m, nb, h->d_bnd, h->d_prev, h->d_iter,
                                                                     h->d_nd_stage, sweep);
        }
        if (!m.local_inertia) {
            k_node_fit<<<gn, BLOCK, 0, h->stream>>>(m, h->d_carry, h->d_iter_nv, h->d_nodes, h->d_node_mask, partial);
        }
        FaceArgs fa{h->d_face_bnd, h->d_bnd,       h->d_prev,  h->d_iter,      h->d_carry,    h->d_mid_prev,
                    h->d_mid_iter, h->d_nodev_prev, h->d_nodes, h->d_face_mask, h->d_structure, h->d_area,
                    h->d_b,        h->d_gamma,      h->d_known, h->d_weight,    h->d_error,    seconds,
                    sweep,         partial};
        k_faces<<<gf, BLOCK, 0, h->stream>>>(m, fa);
        k_targets<<<gp, BLOCK, 0, h->stream>>>(m, h->d_prev, h->d_known, h->d_frozen, h->d_face_mask,
                                                h->d_row_active, h->d_target, seconds, partial);
        k_prepare<<<gp, BLOCK, 0, h->stream>>>(m, h->d_weight, h->d_face_mask, h->d_row_active, h->d_hyd, partial);
        if (groups > 0) {
            k_bnd_targets<<<blocks_for(groups), BLOCK, 0, h->stream>>>(
                groups, h->d_grp_ptr, h->d_grp_entry, h->d_bnd, m.upper_row_ptr, h->d_known, h->d_weight,
                h->d_face_mask, h->d_target, h->d_hyd, seconds, partial);
        }
        if (rain) k_rain<<<gp, BLOCK, 0, h->stream>>>(m.P, h->d_rain, h->d_row_active, h->d_target, partial);
        SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_before, h->d_iter, sizeof(double) * C, cudaMemcpyDeviceToDevice, h->stream));
        bool galerkin_done = false;
        ArgMax residual{0.0, -1, 0};
        for (int inner = 0; inner < in->maximum_sweeps; ++inner) {
            k_assemble<<<gp, BLOCK, 0, h->stream>>>(m, h->d_iter, h->d_row_active, h->d_target, h->d_hyd,
                                                     h->d_values, h->d_rhs, h->d_metric, h->d_error, partial,
                                                     h->d_cert_inv, h->d_cert_cand, h->cert_mode);
            int32_t rc = argmax(h, m.P, h->d_metric, residual);
            if (rc != FU_GPU_AGMG_OK) return rc;
            if (residual.error != 0) return device_failure(h, residual.error);
            const bool above = residual.cell >= 0 && residual.value >= in->volume_tolerance;
            if (inner > 0 && !above) break;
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
            k_apply_delta<<<gp, BLOCK, 0, h->stream>>>(m.P, delta, h->d_row_active, h->d_iter, partial);
            pressure_solves += 1;
            if (!above) break;
        }
        k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 0);
        k_velocity<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, h->d_area, h->d_b, h->d_gamma,
                                                 h->d_face_mask, h->d_iter_nv, seconds, partial);
        k_midpoints<<<gf, BLOCK, 0, h->stream>>>(m, h->d_iter_nv, h->d_area, h->d_face_mask, h->d_mid_iter, partial);
        if (!m.local_inertia) {
            k_fans<<<gn, BLOCK, 0, h->stream>>>(m, h->d_mid_iter, h->d_area, h->d_node_mask, h->d_nodev_iter, partial);
        }
        k_correction<<<gp, BLOCK, 0, h->stream>>>(m, h->d_iter, h->d_before, h->d_row_active, h->d_metric, partial);
        ArgMax correction{0.0, -1, 0};
        int32_t rc = argmax(h, m.P, h->d_metric, correction);
        if (rc != FU_GPU_AGMG_OK) return rc;
        if (correction.error != 0) return device_failure(h, correction.error);
        const bool reached = pressure_solves >= in->maximum_sweeps;
        const bool converged = correction.value < in->stage_tolerance;
        if (converged || reached) {
            k_accept_cells<<<gp, BLOCK, 0, h->stream>>>(m, h->d_iter);
            k_ghosts<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter, 1);
            k_accept_faces<<<gf, BLOCK, 0, h->stream>>>(m, h->d_face_bnd, h->d_bnd, h->d_iter_nv);
            SWE_TRY(&h->last_error, cudaMemcpyAsync(h->d_carry, h->d_iter_nv, sizeof(double) * F, cudaMemcpyDeviceToDevice, h->stream));
            if (nb > 0) {
                k_accept_boundary<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_bnd, h->d_area, h->d_iter_nv,
                                                                            h->d_carry, in->warmup);
            }
            std::swap(h->d_reference, h->d_before);
            std::swap(h->d_prev, h->d_iter);
            std::swap(h->d_prev_nv, h->d_iter_nv);
            std::swap(h->d_mid_prev, h->d_mid_iter);
            std::swap(h->d_nodev_prev, h->d_nodev_iter);
            if (nb > 0) {
                if (out_normal_stage) {
                    SWE_TRY(&h->last_error, cudaMemcpyAsync(out_normal_stage, h->d_nd_stage, sizeof(double) * nb,
                                                            cudaMemcpyDeviceToHost, h->stream));
                }
                k_bnd_scatter<<<blocks_for(nb), BLOCK, 0, h->stream>>>(nb, h->d_bnd, h->d_face_bnd, 0);
            }
            SWE_TRY(&h->last_error, cudaStreamSynchronize(h->stream));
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

FU_GPU_AGMG_API int32_t fu_gpu_swe_set_carry(FuGpuSweHandle* h, int32_t count, const int32_t* faces,
                                             const double* velocity) {
    if (!h || count < 0 || (count > 0 && (!faces || !velocity))) {
        set_swe_error(h ? &h->last_error : nullptr, "fu_gpu_swe_set_carry: invalid argument");
        return FU_GPU_AGMG_ERR_INVALID_ARG;
    }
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

FU_GPU_AGMG_API void fu_gpu_swe_destroy(FuGpuSweHandle* h) { release(h); }

FU_GPU_AGMG_API const char* fu_gpu_swe_last_error(const FuGpuSweHandle* h) {
    if (h && !h->last_error.empty()) return h->last_error.c_str();
    return g_swe_last_error.c_str();
}

}  // extern "C"
