// ras2025_lts.cu: Mode 2b (`ras2025-explicit`) on a CUDA device. C ABI fu_gpu_r25_*.
//
// QUARANTINE. A translation unit and a library of its own (fast_unsteady_gpu_ras2025), built from
// this file alone. It includes swe_mode2_math.h for the uncontracted `D` arithmetic and `cbrt_det`
// and nothing of Mode 1 or of the Mode 2 engines; swe_mode2_lts.cu is not touched by it and the
// reverse holds too.
//
// SAME BITS AS THE CPU ENGINE (crates/fast-unsteady-swe-mode2/src/ras2025/engine.rs, with tables.rs,
// diffusion.rs and inflow.rs): the same operations in the same order through `D`. A kernel writes only what
// belongs to its own cell or face; the sums over a cell's faces run in face-list order inside one
// thread, never scattered with atomics. What is reduced across cells is a minimum, a count, or a
// flag, or it is summed by one thread in mesh order (the ledger). The row hint of tables.rs is
// dropped: it never changes the row found, so each lookup searches from the first row, which also
// keeps two cells' fits from writing one face's hint. When you change an expression here, change it
// in engine.rs too, and the other way round.
//
// OVERDRAFT AND THE DEVICE-SIDE EARLY EXIT. The CPU stops an advance at the first local step in
// which a cell gives away more than it holds, and only the cells short at that step are refined.
// Running the whole period and sorting the flags out afterwards would let later steps move water
// through a cell already below zero and flag cells the CPU never reached; asking the host between
// launches would cost a synchronisation per half step. So `k_fill` (BodyFill) sets `short[c]` and
// raises `d_bad` (atomicExch), a one-thread kernel then arms `d_stop` from `d_bad`, and every later
// kernel of the advance returns at once when it sees `d_stop`. Arming a second flag, instead of
// testing `d_bad` itself, is what keeps the cells of one fill phase together: the CPU fills every
// due level of the phase before it looks, so the fills of a phase must not stop each other. One
// readback of `d_bad` on a non-blocking stream ends the advance; the refine/retake loop, the
// acceptance test and the ledger run on the device inside `step`.
//
// CULVERTS (culverts.rs). A barrel's flow is one number, made by one thread, and both its cells take
// that number in their own sums, in barrel order: nothing is scattered. The tables come from the
// host, which makes them for the CPU engine too; a kernel only reads between their entries. Without
// barrels no culvert kernel is launched.
// RAIN (weather.rs, `Shower`). A plan with rain has flags of the faces that can carry water, found
// before a level moves and gating fit, gather and velocity, and a flow of rain onto every cell. Its
// half steps fill the coarsest level first and arm `d_stop` after every level, since there the CPU
// looks after every level too. A plan without rain takes none of these paths. The rain in the ledger
// is summed in blocks of 256 cells, then in blocks of those sums, on the CPU as here.
//
// CUDA GRAPHS. With FAST_UNSTEADY_R25_GRAPHS=1 the launches of one advance are captured per
// (lowest level, list counts, plan switches) and replayed while the shape holds; the step lengths
// are read from device memory, so a replay needs no new arguments. Off by default: the direct
// launches are the tested path, and a capture that fails falls back to them.

#define FU_R25_BUILD 1
#include "ras2025_lts.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include "swe_mode2_math.h"

#if M2_CUDA
#include <cub/cub.cuh>
#endif

namespace fu_r25 {
using namespace fu_m2_engine;

constexpr uint32_t OUTSIDE = FU_GPU_R25_OUTSIDE;
constexpr double LEAST_EDGE_AREA = 1.0e-4;  // engine.rs
constexpr uint32_t MOST_REFINED = 3;        // engine.rs
constexpr int MARGIN = 3;                   // engine.rs
constexpr int MAX_LEVEL = 4;                // problem::Plan levels are 1..=4; lists also hold 0
constexpr int32_t ASLEEP = 2;               // engine.rs: how far over the coarsest level a cell may start
constexpr uint32_t SUM_BLOCK = 256;         // weather.rs BLOCK: it decides the bits of the ledger
[[maybe_unused]] constexpr uint32_t BLOCK = 256;  // kernel launches only; the host reference loops
constexpr double INF = std::numeric_limits<double>::infinity();

// f64::min / f64::max of Rust: the other number when one is NaN, -0 below +0.
M2_HD double rmin(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return a < b ? a : b;
}
M2_HD double rmax(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return a > b ? a : b;
}
M2_HD int imin(int a, int b) { return a < b ? a : b; }

M2_HD void mark(int* where) {
#ifdef __CUDA_ARCH__
    atomicExch(where, 1);
#else
    *where = 1;
#endif
}
M2_HD void min_into(int* where, int v) {
#ifdef __CUDA_ARCH__
    atomicMin(where, v);
#else
    if (v < *where) *where = v;
#endif
}
M2_HD int bump(int* where) {
#ifdef __CUDA_ARCH__
    return atomicAdd(where, 1);
#else
    return (*where)++;
#endif
}

// Everything a kernel reads or writes. Host and device hold the same layout; on the host the
// pointers name ordinary memory and the bodies run in a loop.
struct Dev {
    uint32_t nc, nf;
    int32_t levels, advection, symmetric;
    double gravity, friction, manning, min_depth, min_weight, max_rise;
    double safety, least_outflow_step, damp_ratio, implicit_share;
    // the mesh
    uint32_t *a, *b, *cf_ptr, *cf, *cell_ptr, *face_ptr;
    double *nx, *ny, *dist, *da, *db, *cf_sign, *area;
    double *cell_z, *cell_v, *cell_plan;
    double *face_z, *face_a, *face_x, *face_p, *face_n, *face_gain, *face_plan;
    int32_t *edge_kind, *edge_inflow, *edge_place;
    double* edge_root;
    uint32_t* always;
    uint32_t n_always;
    uint32_t* edge_faces;
    uint32_t n_edge;
    // the inflow rating tables (inflow.rs, built by the host crate)
    uint32_t n_inflows;
    uint32_t *rating_ptr, *rating_face_ptr, *rating_share_ptr, *rating_faces_flat;
    double *rating_stage, *rating_flow, *rating_share;
    // the state and the working vectors of engine.rs
    double *vol, *eta, *u, *q, *farea, *surf, *vx, *vy, *win, *mx, *my;
    double *source, *limit, *wave_limit, *keep, *dry_wave;
    double *saved_vol, *saved_eta, *saved_u, *saved_vx, *saved_vy, *own_vx, *own_vy;
    double *edge_u, *edge_q, *edge_area;
    double *inflow_total, *inflow_entry, *inflow_stage, *inflow_flow;
    int32_t *raw, *level, *face_level, *near_level, *is_short, *is_active, *face_active, *active_next;
    uint32_t *active, *active_faces, *list_cells, *list_faces, *list_near, *iota_c, *iota_f;
    int32_t* counts;   // 3 * (MAX_LEVEL + 1): cells, faces, near
    int32_t* offsets;  // the same, exclusive sums, then the scatter cursors
    int32_t *d_bad, *d_stop, *d_flag;
    double* d_scratch;  // [wave_least, floor, least]
    uint32_t n_sources;
    uint32_t* source_cells;
    double *rates, *minima;
    double* ledger;     // 6
    double *dt_level, *dt_half;  // MAX_LEVEL + 1 each, by level
    // stage_bc.rs: the stage of each line in the last global step and in this one, and the volumes
    // that crossed the faces whose flow changes within a global step
    uint32_t n_lines, n_moved;
    double *stage_last, *stage_next;
    uint32_t* moved_face;
    double *moved_in, *moved_out;
    int32_t mixed;               // more than one level steps in this advance
    // engine.rs, Whole: a plan of one global step and what each hands on to the next
    int32_t whole;
    double *outlet, *start_q, *start_area, *start_outlet;
    // diffusion.rs: the coefficients of the mixing and what it keeps. `side` holds two per face.
    int32_t mixing;
    double mix_base, mix_long, mix_trans, mix_smag;
    double *nu, *strain, *side, *start_side, *mix_limit, *soft;
    // culvert barrels
    uint32_t n_culverts, culvert_columns;
    uint32_t *culvert_cell, *culvert_row_ptr, *culvert_cell_ptr, *culvert_at;
    double *culvert_invert, *culvert_along, *culvert_row, *culvert_flow, *culvert_headwater, *culvert_speed;
    double *culvert_closed, *culvert_sign;
    double *culvert_q, *culvert_v, *culvert_before_q, *culvert_before_v, *culvert_saved_q, *culvert_saved_v;
    double* culvert_dt;   // 2: Engine::culvert_steps
    int32_t *culvert_level, *culvert_idle, *culvert_still;
    // weather.rs, only in a plan with rain
    int32_t rain;         // 0 or 1
    int32_t first_step_dry_rain;  // explicit opt-in, zero at engine creation
    int32_t hold;         // Shower::keep: flags stay up, once an attempt at the step has failed
    uint32_t* rain_column;
    double *rain_mean, *falls, *rain_flow;
    int32_t *touched, *fixed, *stirs;
    double *sum_taken, *sum_missed;  // the block sums of every round, one round after the other
};

// ---------------------------------------------------------------------------------------------
// tables.rs, without the row hint (see the head comment).
// ---------------------------------------------------------------------------------------------
M2_HD uint32_t row_last(const double* key, uint32_t lo, uint32_t hi, double x) {
    uint32_t k = lo;
    while (k + 1 < hi && key[k + 1] <= x) ++k;
    return k;
}

M2_HD double cell_stage(const Dev& d, uint32_t c, double vol, double* surf) {
    const uint32_t lo = d.cell_ptr[c], hi = d.cell_ptr[c + 1];
    const uint32_t k = row_last(d.cell_v, lo, hi, vol);
    if (k + 1 == hi) {
        const D s = d.cell_plan[c];
        *surf = s.v;
        return (D(d.cell_z[k]) + (D(vol) - D(d.cell_v[k])) / s).v;
    }
    const D s = (D(d.cell_v[k + 1]) - D(d.cell_v[k])) / (D(d.cell_z[k + 1]) - D(d.cell_z[k]));
    *surf = s.v;
    if (vol <= d.cell_v[lo]) return d.cell_z[lo];
    return (D(d.cell_z[k]) + (D(vol) - D(d.cell_v[k])) / s).v;
}

M2_HD double face_area(const Dev& d, uint32_t f, double stage) {
    const uint32_t lo = d.face_ptr[f], hi = d.face_ptr[f + 1];
    if (stage <= d.face_z[lo]) return 0.0;
    const uint32_t k = row_last(d.face_z, lo, hi, stage);
    if (k + 1 == hi) return (D(d.face_a[k]) + D(d.face_plan[f]) * (D(stage) - D(d.face_z[k]))).v;
    const D t = (D(stage) - D(d.face_z[k])) / (D(d.face_z[k + 1]) - D(d.face_z[k]));
    return (D(d.face_a[k]) + t * (D(d.face_a[k + 1]) - D(d.face_a[k]))).v;
}

M2_HD void face_section(const Dev& d, uint32_t f, double stage, double* area, double* smooth) {
    const uint32_t lo = d.face_ptr[f], hi = d.face_ptr[f + 1];
    if (stage <= d.face_z[lo]) {
        *area = 0.0;
        *smooth = 0.0;
        return;
    }
    const uint32_t k = row_last(d.face_z, lo, hi, stage);
    if (k + 1 == hi) {
        const D a = D(d.face_a[k]) + D(d.face_plan[f]) * (D(stage) - D(d.face_z[k]));
        *area = a.v;
        *smooth = (a * D(d.face_gain[f])).v;
        return;
    }
    const D t = (D(stage) - D(d.face_z[k])) / (D(d.face_z[k + 1]) - D(d.face_z[k]));
    *area = (D(d.face_a[k]) + t * (D(d.face_a[k + 1]) - D(d.face_a[k]))).v;
    *smooth = (D(d.face_x[k]) + t * (D(d.face_x[k + 1]) - D(d.face_x[k]))).v;
}

// FaceTables::conveyance: area, perimeter and n each linear between the rows.
M2_HD double face_conveyance(const Dev& d, uint32_t f, double stage) {
    const uint32_t lo = d.face_ptr[f], hi = d.face_ptr[f + 1];
    const double area = face_area(d, f, stage);
    if (!(area > 0.0)) return 0.0;
    const uint32_t k = row_last(d.face_z, lo, hi, stage);
    D p = d.face_p[k], n = d.face_n[k];
    if (k + 1 < hi) {
        const D t = (D(stage) - D(d.face_z[k])) / (D(d.face_z[k + 1]) - D(d.face_z[k]));
        p = p + t * (D(d.face_p[k + 1]) - p);
        n = n + t * (D(d.face_n[k + 1]) - n);
    }
    const D r = D(area) / p;
    return (D(area) * cbrt_det(r * r) / n).v;
}

constexpr int32_t STAGE = 3;  // edge_kind of a face under a stage line; edge_inflow is its line

// Engine::face_stage and Engine::area_now. `lines` is the stage of every line as the faces see it:
// d.stage_last while a global step starts, d.stage_next from its first velocity step on.
M2_HD double face_stage_at(const Dev& d, uint32_t f, double u, const double* lines) {
    const double ea = d.eta[d.a[f]];
    if (d.b[f] == OUTSIDE) {
        if (d.edge_kind[f] != STAGE) return ea;
        return (D(0.5) * (D(ea) + D(lines[d.edge_inflow[f]]))).v;
    }
    const double eb = d.eta[d.b[f]];
    if (u > 0.0) return ea;
    if (u < 0.0) return eb;
    return rmax(ea, eb);
}
M2_HD double face_stage_of(const Dev& d, uint32_t f, double u) { return face_stage_at(d, f, u, d.stage_next); }
M2_HD double area_now(const Dev& d, uint32_t f) { return face_area(d, f, face_stage_of(d, f, d.u[f])); }

// ---------------------------------------------------------------------------------------------
// inflow.rs: the entry stage and the shares at one stage, from the table the host built.
// ---------------------------------------------------------------------------------------------
M2_HD double rating_entry(const Dev& d, uint32_t i, double flow) {
    const uint32_t lo = d.rating_ptr[i], hi = d.rating_ptr[i + 1];
    const double need = flow < 0.0 ? -flow : flow;
    uint32_t k = lo;
    while (k < hi && d.rating_flow[k] < need) ++k;
    if (k == lo) return d.rating_stage[lo];
    if (k == hi) return d.rating_stage[hi - 1];
    const D t = (D(need) - D(d.rating_flow[k - 1])) / (D(d.rating_flow[k]) - D(d.rating_flow[k - 1]));
    return (D(d.rating_stage[k - 1]) + t * (D(d.rating_stage[k]) - D(d.rating_stage[k - 1]))).v;
}

// Engine::share for one inflow line.
M2_HD void share_one(const Dev& d, uint32_t i) {
    const double total = d.inflow_total[i];
    const double entry = rating_entry(d, i, total);
    d.inflow_entry[i] = entry;
    const uint32_t flo = d.rating_face_ptr[i], nf_i = d.rating_face_ptr[i + 1] - flo;
    double stage = entry;
    for (uint32_t k = 0; k < nf_i; ++k) {
        const uint32_t c = d.a[d.rating_faces_flat[flo + k]];
        if (d.vol[c] > 0.0) stage = rmax(stage, d.eta[c]);
    }
    d.inflow_stage[i] = stage;
    const uint32_t lo = d.rating_ptr[i], rows = d.rating_ptr[i + 1] - lo;
    uint32_t k = 0;
    while (k < rows && d.rating_stage[lo + k] <= stage) ++k;
    if (k < 1) k = 1;
    if (k > rows - 1) k = rows - 1;
    D t = (D(stage) - D(d.rating_stage[lo + k - 1])) / (D(d.rating_stage[lo + k]) - D(d.rating_stage[lo + k - 1]));
    t = rmin(rmax(t.v, 0.0), 1.0);
    const uint32_t slo = d.rating_share_ptr[i];
    for (uint32_t j = 0; j < nf_i; ++j) {
        const D low = d.rating_share[slo + (k - 1) * nf_i + j];
        const D share = low + t * (D(d.rating_share[slo + k * nf_i + j]) - low);
        d.inflow_flow[flo + j] = (share * D(total)).v;
    }
}

// Engine::flows for one face, and Engine::level_flows for the faces that get their flow again.
M2_HD void flow_one(const Dev& d, uint32_t f, const double* lines) {
    const int32_t kind = d.edge_kind[f];
    const double area = kind == 1 ? face_area(d, f, d.inflow_stage[d.edge_inflow[f]])
                                  : face_area(d, f, face_stage_at(d, f, d.u[f], lines));
    d.farea[f] = area;
    if (kind == STAGE) {
        d.q[f] = (D(area) * D(d.u[f])).v;
    } else if (kind == 0) {
        if (d.b[f] == OUTSIDE) {
            d.u[f] = 0.0;
            d.q[f] = 0.0;
        } else {
            d.q[f] = (D(area) * D(d.u[f])).v;
        }
    } else if (kind == 1) {
        const uint32_t i = (uint32_t)d.edge_inflow[f];
        const double q = -d.inflow_flow[d.rating_face_ptr[i] + (uint32_t)d.edge_place[f]];
        d.u[f] = (D(q) / D(rmax(area, LEAST_EDGE_AREA))).v;
        d.q[f] = q;
    } else {
        const double z = d.eta[d.a[f]];
        const double q = (D(d.edge_root[f]) * D(d.manning) * D(face_conveyance(d, f, z))).v;
        d.q[f] = q;
        d.u[f] = (D(q) / D(rmax(area, LEAST_EDGE_AREA))).v;
    }
}

// Engine::flows for one face: flow_one, but in a plan of one global step for what the last one hands on
// once the run has `begun`, and for an outlet, which looks at the stage of the last middle.
M2_HD void first_flow_one(const Dev& d, uint32_t f, bool begun) {
    const int32_t kind = d.edge_kind[f];
    const bool wall = kind == 0 && d.b[f] == OUTSIDE;
    const bool own = kind == 0 || kind == STAGE;  // a face with a velocity of its own
    if (begun && (wall || (d.symmetric && (own || (kind == 1 && d.inflow_total[d.edge_inflow[f]] == 0.0))))) {
        if (d.b[f] == OUTSIDE && kind != STAGE) d.u[f] = 0.0;
        return;
    }
    if (d.whole && kind == 2 && d.outlet[f] == d.outlet[f]) {
        const double z = d.outlet[f];
        const double area = face_area(d, f, z);
        const double q = (D(d.edge_root[f]) * D(d.manning) * D(face_conveyance(d, f, z))).v;
        d.farea[f] = area;
        d.q[f] = q;
        d.u[f] = (D(q) / D(rmax(area, LEAST_EDGE_AREA))).v;
        return;
    }
    flow_one(d, f, d.stage_last);
}

// ---------------------------------------------------------------------------------------------
// culverts.rs.
// ---------------------------------------------------------------------------------------------
// culverts::Flow: a flow, its velocity, and how it changes with the two stages.
struct Pipe {
    double q, v, up, down;
};
constexpr double LEAST_FALL = 1e-4;

// Closed::flow. `k` is culverts::Closed: headwater, tailwater, drop, loss, area, cap, lift, height, y, c.
M2_HD Pipe closed_flow(const double* k, double headwater, double tailwater) {
    const D drop = k[2], loss = k[3], area = k[4], cap = k[5], lift = k[6], height = k[7], y = k[8], c = k[9];
    const D fall = rmax((D(headwater) - (D(tailwater) - drop)).v, 0.0);
    D q = dsqrt(fall / loss);
    D up = D(0.5) / (loss * q);
    D down = up;
    const D room = ((D(headwater) + lift) / height - y) / c;
    if (room.v > 0.0) {
        const D most = cap * dsqrt(room);
        if (most < q) {
            q = most;
            up = D(0.5) * most / (room * c * height);
            down = 0.0;
        }
    }
    return {q.v, (q / area).v, up.v, down.v};
}

// Table::flow of table t.
M2_HD Pipe table_flow(const Dev& d, uint32_t t, double headwater, double tailwater) {
    const double* k = d.culvert_closed + t * FU_GPU_R25_CLOSED;
    if ((D(headwater) - (D(tailwater) - D(k[2]))).v < LEAST_FALL) return {0.0, 0.0, 0.0, 0.0};
    if (headwater >= k[0] && tailwater >= k[1]) return closed_flow(k, headwater, tailwater);
    const D row = d.culvert_row[t];
    const uint32_t columns = d.culvert_columns, last = d.culvert_row_ptr[t + 1] - d.culvert_row_ptr[t] - 2;
    const D place = D(rmax(tailwater, 0.0)) / row;
    const uint32_t j = place.v < (double)last ? (uint32_t)place.v : last;
    const D w = place - D((double)j);
    const double* flow = d.culvert_flow + (size_t)t * columns;
    const size_t at = (size_t)(d.culvert_row_ptr[t] + j) * columns;
    const double *hw = d.culvert_headwater + at, *sp = d.culvert_speed + at;
    D low = 0.0, low_v = 0.0;
    for (uint32_t i = 0; i < columns; ++i) {
        const D dh = D(hw[columns + i]) - D(hw[i]);
        const D dv = D(sp[columns + i]) - D(sp[i]);
        const D high = D(hw[i]) + w * dh, high_v = D(sp[i]) + w * dv;
        if (i == 0) {
            if (headwater <= high.v) return {0.0, 0.0, 0.0, 0.0};
        } else if (high.v >= headwater) {
            const D up = (D(flow[i]) - D(flow[i - 1])) / (high - low);
            const D over = D(headwater) - low;
            return {(D(flow[i - 1]) + over * up).v, (low_v + over / (high - low) * (high_v - low_v)).v, up.v,
                    (up * (dh / row)).v};
        }
        low = high;
        low_v = high_v;
    }
    return {flow[columns - 1], low_v.v, 0.0, 0.0};
}

// Culverts::table_flow with Laid::flow, for barrel i at the present stages.
M2_HD D culvert_head(const Dev& d, uint32_t i, uint32_t c) {
    if (*d.culvert_still) return 0.0;
    const D v = rmax((D(d.vx[c]) * D(d.culvert_along[2 * i]) + D(d.vy[c]) * D(d.culvert_along[2 * i + 1])).v, 0.0);
    return v * v / (D(2.0) * D(d.gravity));
}
M2_HD Pipe culvert_now(const Dev& d, uint32_t i) {
    const uint32_t a = d.culvert_cell[2 * i], z = d.culvert_cell[2 * i + 1];
    const D from = d.culvert_invert[2 * i], to = d.culvert_invert[2 * i + 1];
    const D da = D(d.eta[a]) - from, dz = D(d.eta[z]) - to;
    const D ea = da + culvert_head(d, i, a), ez = dz + culvert_head(d, i, z);
    if (ea >= ez - (from - to)) return table_flow(d, 2 * i, ea.v, dz.v);
    const Pipe f = table_flow(d, 2 * i + 1, ez.v, da.v);
    return {-f.q, -f.v, f.up, f.down};
}

// Culverts::follow.
M2_HD void culvert_follow_one(const Dev& d, uint32_t i, double dt) {
    const Pipe f = culvert_now(d, i);
    if (f.q < 0.0) {
        d.culvert_q[i] = f.q;
        d.culvert_v[i] = f.v;
        return;
    }
    const uint32_t a = d.culvert_cell[2 * i], z = d.culvert_cell[2 * i + 1];
    const D slower = D(1.0) + D(dt) * (D(f.up) / D(d.surf[a]) + D(f.down) / D(d.surf[z]));
    const D q = d.culvert_q[i], v = d.culvert_v[i];
    d.culvert_q[i] = (q + (D(f.q) - q) / slower).v;
    d.culvert_v[i] = (v + (D(f.v) - v) / slower).v;
}

// Culverts::net, and Culverts::leaving for the time limits, which count an idle barrel too.
M2_HD D culvert_net(const Dev& d, uint32_t c) {
    D out = 0.0;
    for (uint32_t k = d.culvert_cell_ptr[c]; k < d.culvert_cell_ptr[c + 1]; ++k) {
        const uint32_t i = d.culvert_at[k];
        if (!d.culvert_idle[i]) out = out + D(d.culvert_sign[k]) * D(d.culvert_q[i]);
    }
    return out;
}
M2_HD D culvert_leaving(const Dev& d, uint32_t c) {
    D out = 0.0;
    for (uint32_t k = d.culvert_cell_ptr[c]; k < d.culvert_cell_ptr[c + 1]; ++k)
        out = out + D(rmax((D(d.culvert_sign[k]) * D(d.culvert_q[d.culvert_at[k]])).v, 0.0));
    return out;
}

// ---------------------------------------------------------------------------------------------
// engine.rs: fit, gather, velocity, fill, and the two halves of limits. `due_mask` has bit l set
// for every face level about to take a velocity step (the `due` closure of the CPU code).
// ---------------------------------------------------------------------------------------------
M2_HD bool due(uint32_t mask, int32_t level) { return (mask >> (uint32_t)level) & 1u; }

// Shower::carries: whether a face can carry water in the local step at hand.
M2_HD bool carries(const Dev& d, uint32_t f) { return !d.rain || d.stirs[f]; }

M2_HD void fit_one(const Dev& d, uint32_t c, uint32_t due_mask) {
    const D least = D(d.min_weight) * D(d.area[c]);
    D xx = 0.0, xy = 0.0, yy = 0.0, rx = 0.0, ry = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        const bool moves = d.b[f] != OUTSIDE || d.edge_kind[f] != 0;
        const double area = moves && due(due_mask, d.face_level[f]) && carries(d, f) ? area_now(d, f) : d.farea[f];
        const D w = rmax(area, least.v);
        const D nx = d.nx[f], ny = d.ny[f];
        xx = xx + w * nx * nx;
        xy = xy + w * nx * ny;
        yy = yy + w * ny * ny;
        const D wu = w * D(d.u[f]);
        rx = rx + wu * nx;
        ry = ry + wu * ny;
    }
    const D det = xx * yy - xy * xy;
    const D trace = xx + yy;
    if (det.v > (D(1.0e-12) * trace * trace).v) {
        d.vx[c] = ((yy * rx - xy * ry) / det).v;
        d.vy[c] = ((xx * ry - xy * rx) / det).v;
    } else {
        d.vx[c] = 0.0;
        d.vy[c] = 0.0;
    }
}

M2_HD void gather_one(const Dev& d, uint32_t c, uint32_t due_mask) {
    D w = 0.0, mx = 0.0, my = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        const bool moves = due(due_mask, d.face_level[f]) && carries(d, f);
        const D q = moves ? D(area_now(d, f)) * D(d.u[f]) : D(d.farea[f]) * D(d.u[f]);
        const D inward = D(-d.cf_sign[k]) * q;
        if (inward.v > 0.0) {
            const uint32_t other = d.a[f] == c ? d.b[f] : d.a[f];
            D vx, vy;
            if (other == OUTSIDE) {
                vx = D(d.u[f]) * D(d.nx[f]);
                vy = D(d.u[f]) * D(d.ny[f]);
            } else {
                vx = d.vx[other];
                vy = d.vy[other];
            }
            w = w + inward;
            mx = mx + inward * vx;
            my = my + inward * vy;
        }
    }
    if (d.n_culverts) {
        for (uint32_t k = d.culvert_cell_ptr[c]; k < d.culvert_cell_ptr[c + 1]; ++k) {
            const uint32_t i = d.culvert_at[k];
            const D inward = -(D(d.culvert_sign[k]) * D(d.culvert_q[i]));
            if (inward.v > 0.0 && !d.culvert_idle[i]) {
                w = w + inward;
                mx = mx + inward * (D(d.culvert_v[i]) * D(d.culvert_along[2 * i]));
                my = my + inward * (D(d.culvert_v[i]) * D(d.culvert_along[2 * i + 1]));
            }
        }
    }
    d.win[c] = w.v;
    d.mx[c] = mx.v;
    d.my[c] = my.v;
}

// Engine::strict: whether two rules only plans with mixing or one global step have apply.
M2_HD bool strict(const Dev& d) { return d.mixing || d.whole; }

// Engine::waits: a face that has carried nothing so far in a global step, beside a cell of a finer level.
M2_HD bool waits(const Dev& d, uint32_t f, int32_t finest) {
    return d.mixed && finest < d.face_level[f] && d.farea[f] == 0.0;
}

// Engine::drag_velocities: the cell velocities the drag of an inner face takes.
M2_HD void drag_velocities(const Dev& d, uint32_t f, int32_t finest, const double** svx, const double** svy) {
    if (!d.mixed) {
        *svx = d.vx;
        *svy = d.vy;
    } else if (waits(d, f, finest)) {
        *svx = d.saved_vx;
        *svy = d.saved_vy;
    } else {
        *svx = d.own_vx;
        *svy = d.own_vy;
    }
}

// Engine::next_stage_velocity with stage_bc::next_velocity.
M2_HD void stage_velocity_one(const Dev& d, uint32_t f, double dtv) {
    const uint32_t a = d.a[f];
    const double cell = d.eta[a];
    const double line = d.stage_next[d.edge_inflow[f]];
    double s_area, s_smooth;
    face_section(d, f, (D(0.5) * (D(cell) + D(line))).v, &s_area, &s_smooth);
    if (!(s_area > 0.0)) {
        d.u[f] = 0.0;
        return;
    }
    const D u0 = d.u[f], smooth = s_smooth, dt = dtv;
    D along = 0.0;  // the drag of a face that waits takes nothing from its cell
    if (!waits(d, f, d.level[a])) {
        const double *svx, *svy;
        drag_velocities(d, f, d.level[a], &svx, &svy);
        along = D(svy[a]) * D(d.nx[f]) - D(svx[a]) * D(d.ny[f]);
    }
    const D drag = D(d.friction) / (smooth * cbrt_det(smooth)) * dsqrt(u0 * u0 + along * along);
    const D push = D(d.gravity) * (D(line) - D(cell)) / D(d.da[f]);
    const D u = (u0 - dt * push) / (D(1.0) + dt * drag);
    if (u.v <= 0.0) d.u[f] = u.v;
    else d.u[f] = d.vol[a] > 0.0 ? (u * D(d.keep[a])).v : 0.0;
}

M2_HD void velocity_one(const Dev& d, uint32_t f, double dtv) {
    if (d.b[f] == OUTSIDE) {
        if (d.edge_kind[f] == STAGE) stage_velocity_one(d, f, dtv);
        return;
    }
    if (!carries(d, f)) return;
    const uint32_t a = d.a[f], b = d.b[f];
    const D u0 = d.u[f];
    const double z = face_stage_of(d, f, u0.v);
    double s_area, s_smooth;
    face_section(d, f, z, &s_area, &s_smooth);
    if (!(s_area > 0.0)) {
        d.u[f] = 0.0;
        return;
    }
    const double *svx, *svy;
    drag_velocities(d, f, imin(d.level[a], d.level[b]), &svx, &svy);
    const D along = D(0.5) * ((D(svy[a]) + D(svy[b])) * D(d.nx[f]) - (D(svx[a]) + D(svx[b])) * D(d.ny[f]));
    const D speed = dsqrt(u0 * u0 + along * along);
    const D smooth = s_smooth;
    const D drag = D(d.friction) / (smooth * cbrt_det(smooth)) * speed;
    D c0 = 0.0, c1 = 0.0;
    if (d.advection || d.mixing) {
        const D da = d.da[f], db = d.db[f];
        const D depth = da * (D(d.vol[a]) / D(d.surf[a])) + db * (D(d.vol[b]) / D(d.surf[b]));
        const D den = rmax(depth.v, (D(d.min_depth) * (da + db)).v);
        const D wa = da / D(d.area[a]) / den;
        const D wb = db / D(d.area[b]) / den;
        c0 = wa * D(d.win[a]) + wb * D(d.win[b]);
        c1 = wa * (D(d.mx[a]) * D(d.nx[f]) + D(d.my[a]) * D(d.ny[f])) +
             wb * (D(d.mx[b]) * D(d.nx[f]) + D(d.my[b]) * D(d.ny[f]));
    }
    const D push = D(d.gravity) * (D(d.eta[b]) - D(d.eta[a])) / D(d.dist[f]);
    const D now = D(d.implicit_share) * c0;
    const D dt = dtv;
    const D u = (u0 - dt * push + dt * (c1 - (c0 - now) * u0)) / (D(1.0) + dt * drag + dt * now);
    const uint32_t from = u.v > 0.0 ? a : b;
    const uint32_t before = u0.v > 0.0 ? a : b;
    d.u[f] = d.vol[from] > 0.0 ? (u * D(d.keep[strict(d) ? before : from])).v : 0.0;
}

M2_HD void fill_one(const Dev& d, uint32_t c, double dtv) {
    D out = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) out = out + D(d.cf_sign[k]) * D(d.q[d.cf[k]]);
    if (d.n_culverts) out = out + culvert_net(d, c);
    const D gain = d.rain ? D(d.source[c]) + D(d.rain_flow[c]) : D(d.source[c]);
    const D vol = D(d.vol[c]) + D(dtv) * (gain - out);
    d.vol[c] = vol.v;
    if (vol.v < 0.0) {
        d.is_short[c] = 1;
        mark(d.d_bad);
    }
    double surf;
    d.eta[c] = cell_stage(d, c, vol.v, &surf);
    d.surf[c] = surf;
}

M2_HD void stage_one(const Dev& d, uint32_t c) {
    double surf;
    d.eta[c] = cell_stage(d, c, d.vol[c], &surf);
    d.surf[c] = surf;
}

// The first half of Engine::limits. The wave floor needs every wave limit, so `limit` holds the
// outflow limit until floor_one.
M2_HD void limit_one(const Dev& d, uint32_t c) {
    const D g = d.gravity;
    D wave = 0.0, out = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        if (d.b[f] != OUTSIDE) wave = wave + g * D(d.farea[f]) / D(d.dist[f]);
        out = out + D(rmax((D(d.cf_sign[k]) * D(d.q[f])).v, 0.0));
    }
    const D piped = d.n_culverts ? culvert_leaving(d, c) : D(0.0);
    if (piped.v > 0.0) out = out + piped;
    if (d.rain) out = out - D(d.falls[c]);
    const D wave_dt = wave.v > 0.0 ? dsqrt(D(2.0) * D(d.surf[c]) / wave) : D(INF);
    const bool wet = d.vol[c] > 0.0;
    d.dry_wave[c] = wet ? INF : wave_dt.v;
    d.wave_limit[c] = wet ? wave_dt.v : INF;
    d.limit[c] = out.v > 0.0 && (wet || piped.v > 0.0) ? (D(d.vol[c]) / out).v : INF;
}

M2_HD void floor_one(const Dev& d, uint32_t c, double floor_v) {
    D dt = d.limit[c];
    d.keep[c] = 1.0;
    if (dt.v < floor_v && d.surf[c] <= (D(d.damp_ratio) * D(d.cell_plan[c])).v) {
        d.keep[c] = (dt / D(floor_v)).v;
        dt = floor_v;
    }
    d.limit[c] = rmin(dt.v, d.wave_limit[c]);
}

// Each cell contributes one candidate. The two reductions contain only minima,
// so changing the tree cannot reassociate any hydraulic arithmetic.
M2_HD double candidate(const Dev& d, uint32_t i, bool wave) {
    const uint32_t c = d.active[i];
    double v = wave ? d.wave_limit[c] : d.limit[c];
    if (strict(d)) v = rmin(v, d.dry_wave[c]);
    return !wave && d.mixing ? rmin(v, d.mix_limit[c]) : v;
}

M2_HD void save_minimum(const Dev& d, bool wave, double least) {
    if (wave) {
        d.d_scratch[0] = least;
        d.d_scratch[1] = rmin((D(d.least_outflow_step) / D(d.safety)).v, least);
    } else {
        d.d_scratch[2] = least;
    }
}

#if M2_CUDA
// At most BLOCK partials, so the second pass is a single block even on a large mesh.
__global__ void minimum_kernel(Dev d, uint32_t n, bool wave, bool partials) {
    __shared__ double values[BLOCK];
    const uint32_t lane = threadIdx.x;
    double v = INF;
    for (uint32_t i = blockIdx.x * BLOCK + lane; i < n; i += gridDim.x * BLOCK)
        v = rmin(v, partials ? d.minima[i] : candidate(d, i, wave));
    values[lane] = v;
    __syncthreads();
    for (uint32_t offset = BLOCK / 2; offset; offset >>= 1) {
        if (lane < offset) values[lane] = rmin(values[lane], values[lane + offset]);
        __syncthreads();
    }
    if (lane == 0) {
        if (gridDim.x == 1) save_minimum(d, wave, values[0]);
        else d.minima[blockIdx.x] = values[0];
    }
}
#endif

// Whether the flow of an edge face changes within a global step (stage_bc::Moved).
M2_HD bool changes(const Dev& d, uint32_t f) {
    const int32_t kind = d.edge_kind[f];
    return kind == STAGE || (kind == 2 && !d.symmetric && d.levels > 1);
}

// Engine::record, one thread in mesh order so the sums keep the CPU's rounding.
M2_HD void record_serial(const Dev& d, double g) {
    D inflow = d.ledger[0], outflow = d.ledger[1], sources = d.ledger[2], not_entered = d.ledger[3];
    for (uint32_t i = 0; i < d.n_edge; ++i) {
        const uint32_t f = d.edge_faces[i];
        if (!changes(d, f)) {
            const D q = d.q[f];
            inflow = inflow + D(rmax((-q).v, 0.0)) * D(g);
            outflow = outflow + D(rmax(q.v, 0.0)) * D(g);
        }
    }
    for (uint32_t s = 0; s < d.n_moved; ++s) {
        inflow = inflow + D(d.moved_in[s]);
        outflow = outflow + D(d.moved_out[s]);
    }
    for (uint32_t i = 0; i < d.n_inflows; ++i) {
        D entered = 0.0;
        for (uint32_t k = d.rating_face_ptr[i]; k < d.rating_face_ptr[i + 1]; ++k)
            entered = entered + D(-d.q[d.rating_faces_flat[k]]);
        not_entered = not_entered + (D(d.inflow_total[i]) - entered) * D(g);
    }
    D sum = 0.0;
    for (uint32_t i = 0; i < d.n_sources; ++i) sum = sum + D(d.rates[i]);
    sources = sources + sum * D(g);
    d.ledger[0] = inflow.v;
    d.ledger[1] = outflow.v;
    d.ledger[2] = sources.v;
    d.ledger[3] = not_entered.v;
}

// ---------------------------------------------------------------------------------------------
// diffusion.rs. `due_mask` holds the levels about to take a velocity step.
// ---------------------------------------------------------------------------------------------
// Now::beside: whether a cell beside a face has a level that is due.
M2_HD bool beside(const Dev& d, uint32_t f, uint32_t due_mask) {
    const uint32_t a = d.a[f], b = d.b[f];
    return (d.is_active[a] && due(due_mask, d.level[a])) ||
           (b != OUTSIDE && d.is_active[b] && due(due_mask, d.level[b]));
}
// Now::area.
M2_HD double mix_area(const Dev& d, uint32_t f, uint32_t due_mask) {
    return due(due_mask, d.face_level[f]) ? area_now(d, f) : d.farea[f];
}

// diffusion::sides.
M2_HD void sides_one(const Dev& d, uint32_t f, uint32_t due_mask) {
    const uint32_t a = d.a[f], b = d.b[f] == OUTSIDE ? a : d.b[f];
    const D nx = d.nx[f], ny = d.ny[f];
    const double mean = (D(0.5) * ((D(d.vy[a]) + D(d.vy[b])) * nx - (D(d.vx[a]) + D(d.vx[b])) * ny)).v;
    const bool alone = d.b[f] == OUTSIDE;
    const bool open = !alone && mix_area(d, f, due_mask) > 0.0;
    d.side[2 * (size_t)f] = alone || (open && d.vol[a] > 0.0) ? mean : (D(d.vy[a]) * nx - D(d.vx[a]) * ny).v;
    d.side[2 * (size_t)f + 1] = alone || (open && d.vol[b] > 0.0) ? mean : (D(d.vy[b]) * nx - D(d.vx[b]) * ny).v;
}

// diffusion::strain.
M2_HD void strain_one(const Dev& d, uint32_t c) {
    D xx = 0.0, shear = 0.0, yy = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        const D nx = d.nx[f], ny = d.ny[f], u = d.u[f];
        const D t = d.side[2 * (size_t)f + (d.a[f] != c ? 1 : 0)];
        const D wx = u * nx - t * ny, wy = u * ny + t * nx;
        const D l = D(d.cf_sign[k]) * D(d.face_plan[f]);
        xx = xx + l * (wx * nx);
        shear = shear + l * (wx * ny + wy * nx);
        yy = yy + l * (wy * ny);
    }
    d.strain[c] = (dsqrt(D(2.0) * (xx * xx + yy * yy) + shear * shear) / D(d.area[c])).v;
}

// diffusion::radius.
M2_HD D face_radius(const Dev& d, uint32_t f, double stage) {
    const uint32_t lo = d.face_ptr[f], hi = d.face_ptr[f + 1];
    const uint32_t k = row_last(d.face_z, lo, hi, stage);
    const D over = D(stage) - D(d.face_z[k]);
    if (k + 1 == hi) return (D(d.face_a[k]) + D(d.face_plan[f]) * over) / D(d.face_p[k]);
    const D low = d.face_p[k] > 0.0 ? D(d.face_a[k]) / D(d.face_p[k]) : D(0.0);
    const D high = d.face_p[k + 1] > 0.0 ? D(d.face_a[k + 1]) / D(d.face_p[k + 1]) : D(0.0);
    return low + over / (D(d.face_z[k + 1]) - D(d.face_z[k])) * (high - low);
}

// diffusion::viscosity, for an open inner face. A shut one keeps what it had.
M2_HD void viscosity_one(const Dev& d, uint32_t f) {
    const uint32_t a = d.a[f], b = d.b[f];
    const double z = face_stage_of(d, f, d.u[f]);
    double s_area, s_smooth;
    face_section(d, f, z, &s_area, &s_smooth);
    if (!(s_area > 0.0)) return;
    const D u = d.u[f], along = d.side[2 * (size_t)f];
    const D uu = u * u, tt = along * along;
    const D speed = dsqrt(uu + tt);
    D still = 0.0;
    if (speed.v > 0.0) {
        const D radius = face_radius(d, f, z);
        const D root = cbrt_det(D(s_smooth));
        const D shear = dsqrt(D(d.friction) * radius) / (root * root);
        still = (D(d.mix_long) * uu + D(d.mix_trans) * tt) / speed * shear * radius;
    }
    const D da = d.da[f], db = d.db[f];
    const D both = da + db;
    const D area = (da * D(d.area[a]) + db * D(d.area[b])) / both;
    const D rate = (da * D(d.strain[a]) + db * D(d.strain[b])) / both;
    d.nu[f] = (D(d.mix_base) + still + D(d.mix_smag) * area * rate).v;
}

// Mix::limits for one cell, after floor_one's floor is known.
M2_HD void mix_limit_one(const Dev& d, uint32_t c, double floor_v) {
    D rate = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        if (d.b[f] != OUTSIDE) rate = rate + D(d.nu[f]) * D(d.farea[f]) / D(d.dist[f]);
    }
    double limit = INF;
    if (rate.v > 0.0) limit = (D(2.0) * D(rmax(d.vol[c], (D(d.surf[c]) * D(d.min_depth)).v)) / rate).v;
    d.soft[c] = 1.0;
    if (limit < floor_v) {
        d.soft[c] = (D(limit) / D(floor_v)).v;
        limit = floor_v;
    }
    d.mix_limit[c] = limit;
}

// Mix::add: on top of what gather_one found, or alone in a plan without advection.
M2_HD void mix_one(const Dev& d, uint32_t c, uint32_t due_mask) {
    D x = d.advection ? d.mx[c] : 0.0, y = d.advection ? d.my[c] : 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t f = d.cf[k];
        if (d.b[f] == OUTSIDE) continue;
        const uint32_t other = d.a[f] == c ? d.b[f] : d.a[f];
        const D rate = D(d.nu[f]) * D(mix_area(d, f, due_mask)) / D(d.dist[f]) * D(d.soft[c]);
        x = x + rate * (D(d.vx[other]) - D(d.vx[c]));
        y = y + rate * (D(d.vy[other]) - D(d.vy[c]));
    }
    d.mx[c] = x.v;
    d.my[c] = y.v;
}

// weather.rs: which faces can carry water, and the rain each cell takes.
// ---------------------------------------------------------------------------------------------
// Shower::awake.
M2_HD bool wakes(const Dev& d, uint32_t c) {
    if (d.fixed[c] || (d.first_step_dry_rain && d.falls[c] > 0.0)) return true;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k)
        if (d.farea[d.cf[k]] > 0.0) return true;
    return false;
}

// Shower::wake for one face.
M2_HD void wake_one(const Dev& d, uint32_t f) {
    const bool on = (d.hold && d.stirs[f]) || wakes(d, d.a[f]) || (d.b[f] != OUTSIDE && wakes(d, d.b[f]));
    d.stirs[f] = on ? 1 : 0;
}

M2_HD void raise_faces(const Dev& d, uint32_t c) {
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) d.stirs[d.cf[k]] = 1;
}

// Shower::set for one cell.
M2_HD void pour_one(const Dev& d, uint32_t c) {
    const D falls = D(d.rain_mean[d.rain_column[c]]) * D(d.cell_plan[c]);
    // Read the current attempt here, without changing the previous step's fixed flags.
    bool takes = d.first_step_dry_rain && falls.v > 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1] && !takes; ++k) takes = d.stirs[d.cf[k]] != 0;
    d.falls[c] = falls.v;
    d.rain_flow[c] = takes ? falls.v : 0.0;
}

// ---------------------------------------------------------------------------------------------
// Bodies: one thread per list entry. The same body runs as a kernel and, for device -1, in a loop.
// ---------------------------------------------------------------------------------------------
struct BodyStageAll {
    M2_HD void operator()(const Dev& d, uint32_t c) const { stage_one(d, c); }
};
struct BodyShare {
    M2_HD void operator()(const Dev& d, uint32_t i) const { share_one(d, i); }
};
struct BodyFlowList {
    const uint32_t* list;
    bool begun;
    M2_HD void operator()(const Dev& d, uint32_t i) const { first_flow_one(d, list[i], begun); }
};
struct BodyMixSides {
    const uint32_t* list;
    uint32_t mask;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        if (beside(d, list[i], mask)) sides_one(d, list[i], mask);
    }
};
struct BodyMixStrain {
    const uint32_t* list;
    bool wet_only;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        if (!wet_only || d.vol[list[i]] > 0.0) strain_one(d, list[i]);
    }
};
// `all` at the start of a run, when every inner face gets its first viscosity.
struct BodyMixViscosity {
    const uint32_t* list;
    uint32_t mask;
    bool all;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t f = list[i];
        if (d.b[f] != OUTSIDE && (all || beside(d, f, mask))) viscosity_one(d, f);
    }
};
struct BodyMixLimit {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const { mix_limit_one(d, list[i], d.d_scratch[1]); }
};
struct BodyMix {
    const uint32_t* list;
    uint32_t mask;
    M2_HD void operator()(const Dev& d, uint32_t i) const { mix_one(d, list[i], mask); }
};
// A due face of plain/symmetric (Engine::level_flows): its flow again inside, under a stage line and,
// in a plain plan, at an outlet; its area again on the other boundaries.
struct BodyFlowOrArea {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t f = list[i];
        if (d.b[f] != OUTSIDE || changes(d, f)) flow_one(d, f, d.stage_next);
        else if (d.edge_kind[f] != 0 || d.whole) d.farea[f] = area_now(d, f);
        if (d.whole && d.edge_kind[f] != 0) d.outlet[f] = d.eta[d.a[f]];
    }
};
struct BodyFit {
    const uint32_t* list;
    uint32_t mask;
    M2_HD void operator()(const Dev& d, uint32_t i) const { fit_one(d, list[i], mask); }
};
struct BodyGather {
    const uint32_t* list;
    uint32_t mask;
    M2_HD void operator()(const Dev& d, uint32_t i) const { gather_one(d, list[i], mask); }
};
struct BodyVelocity {
    const uint32_t* list;
    const double* dtp;
    M2_HD void operator()(const Dev& d, uint32_t i) const { velocity_one(d, list[i], *dtp); }
};
struct BodyFill {
    const uint32_t* list;
    const double* dtp;
    M2_HD void operator()(const Dev& d, uint32_t i) const { fill_one(d, list[i], *dtp); }
};
// stage_bc::Moved::add for one face, after the cells of a level were filled.
struct BodyMoved {
    int32_t level;
    const double* dtp;
    M2_HD void operator()(const Dev& d, uint32_t s) const {
        const uint32_t f = d.moved_face[s];
        if (d.level[d.a[f]] != level) return;
        const D q = d.q[f], dt = *dtp;
        d.moved_in[s] = (D(d.moved_in[s]) + dt * D(rmax((-q).v, 0.0))).v;
        d.moved_out[s] = (D(d.moved_out[s]) + dt * D(rmax(q.v, 0.0))).v;
    }
};
// Engine::step: the velocities before the global step. A dry cell has none.
struct BodySaveVelocity {
    M2_HD void operator()(const Dev& d, uint32_t c) const {
        const bool wet = d.vol[c] > 0.0;
        d.saved_vx[c] = wet ? d.vx[c] : 0.0;
        d.saved_vy[c] = wet ? d.vy[c] : 0.0;
    }
};
struct BodyOwnCopy {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        d.own_vx[c] = d.vx[c];
        d.own_vy[c] = d.vy[c];
    }
};
// Culverts::follow for the barrels of a level; `middle` in the middle of a local step.
struct BodyCulvertFollow {
    int32_t level, middle;
    const double* dtp;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        if (d.culvert_level[i] == level && !(middle && d.culvert_idle[i])) culvert_follow_one(d, i, *dtp);
    }
};
// Culverts::moving: a cell velocity has been fitted.
struct BodyCulvertMoving {
    M2_HD void operator()(const Dev& d, uint32_t) const { *d.culvert_still = 0; }
};
struct BodyCulvertRest {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        d.culvert_q[i] = 0.0;
        d.culvert_v[i] = 0.0;
        if (i == 0) *d.culvert_still = 1;
    }
};
// Culverts::set_idle, from the limits as Engine::limits left them.
struct BodyCulvertIdle {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t a = d.culvert_cell[2 * i], z = d.culvert_cell[2 * i + 1];
        d.culvert_idle[i] = rmin(d.limit[a], d.dry_wave[a]) < INF || rmin(d.limit[z], d.dry_wave[z]) < INF ? 0 : 1;
    }
};
// Culverts::set_levels: the finer level of the two cells, which both then take at the least.
struct BodyCulvertLevel {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t a = d.culvert_cell[2 * i], z = d.culvert_cell[2 * i + 1];
        const int32_t l = imin(d.raw[a], d.raw[z]);
        d.culvert_level[i] = l;
        min_into(d.level + a, l);
        min_into(d.level + z, l);
    }
};
// Culverts::tie, one thread in barrel order: of two barrels at a cell the later one has the last word.
struct BodyCulvertTie {
    M2_HD void operator()(const Dev& d, uint32_t) const {
        for (uint32_t i = 0; i < d.n_culverts; ++i) {
            const uint32_t a = d.culvert_cell[2 * i], z = d.culvert_cell[2 * i + 1];
            const int32_t l = imin(d.level[a], d.level[z]);
            d.raw[a] = l;
            d.raw[z] = l;
        }
    }
};
// Culverts::after_refusal: a barrel goes on from the flow a refused step left it, if that is a number.
struct BodyCulvertAfterRefusal {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const double q = d.culvert_q[i], v = d.culvert_v[i];
        if (!(q - q == 0.0 && v - v == 0.0)) {
            d.culvert_q[i] = d.culvert_before_q[i];
            d.culvert_v[i] = d.culvert_before_v[i];
        }
    }
};
struct BodyCulvertSave {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const Pipe f = culvert_now(d, i);
        d.culvert_saved_q[i] = f.q;
        d.culvert_saved_v[i] = f.v;
    }
};
struct BodyClearShort {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const { d.is_short[list[i]] = 0; }
};
struct BodyLimit {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const { limit_one(d, list[i]); }
};
struct BodyFloor {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const { floor_one(d, list[i], d.d_scratch[1]); }
};
struct BodyEdgeSave {
    M2_HD void operator()(const Dev& d, uint32_t s) const {
        const uint32_t f = d.edge_faces[s];
        d.edge_u[s] = d.u[f];
        d.edge_q[s] = d.q[f];
        d.edge_area[s] = d.farea[f];
    }
};
struct BodyEdgeRestore {
    M2_HD void operator()(const Dev& d, uint32_t s) const {
        const uint32_t f = d.edge_faces[s];
        d.u[f] = d.edge_u[s];
        d.q[f] = d.edge_q[s];
        d.farea[f] = d.edge_area[s];
    }
};
M2_HD bool wakes(const Dev& d, uint32_t c);
// Engine::set_levels for one active cell: the level its own limit asks for. In rain a cell that takes
// no part on its own account starts over the coarsest one.
struct BodyRawLevel {
    const uint32_t* list;
    double finest;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        if (d.rain && !wakes(d, c)) {
            d.raw[c] = d.levels + ASLEEP;
            return;
        }
        const D have = D(d.safety) * D(rmin(d.limit[c], d.dry_wave[c]));
        int32_t l = 1;
        while (l < d.levels && have.v >= (D(finest) * D((double)(1u << (uint32_t)l))).v) ++l;
        d.raw[c] = l;
    }
};
struct BodyLevelInit {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        d.level[c] = imin(d.raw[c], d.levels);
    }
};
// Engine::spread_levels, the face pass. A cell past the margin counts as the coarsest level when
// the face's level is chosen, exactly as the `raw` closure of the CPU code has it; its own stored
// level still takes the minimum, also as there.
struct BodyFaceLevel {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t f = list[i];
        const uint32_t a = d.a[f], b = d.b[f];
        int32_t l = d.is_active[a] ? imin(d.raw[a], d.levels) : d.levels;
        if (b != OUTSIDE) {
            l = imin(l, d.is_active[b] ? imin(d.raw[b], d.levels) : d.levels);
            min_into(d.level + b, l);
        }
        min_into(d.level + a, l);
        d.face_level[f] = l;
    }
};
struct BodyNearInit {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        d.near_level[c] = d.level[c];
    }
};
struct BodyNearSpread {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t f = list[i];
        const uint32_t a = d.a[f], b = d.b[f];
        if (b != OUTSIDE) {
            const int32_t l = imin(d.level[a], d.level[b]);
            min_into(d.near_level + a, l);
            min_into(d.near_level + b, l);
        }
    }
};
// group 0 cells by level, 1 faces by face_level, 2 cells by near_level.
struct BodyCount {
    const uint32_t* list;
    int32_t group;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t x = list[i];
        const int32_t key = group == 0 ? d.level[x] : group == 1 ? d.face_level[x] : d.near_level[x];
        bump(d.counts + group * (MAX_LEVEL + 1) + key);
    }
};
struct BodyScatter {
    const uint32_t* list;
    uint32_t* out;
    int32_t group;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t x = list[i];
        const int32_t key = group == 0 ? d.level[x] : group == 1 ? d.face_level[x] : d.near_level[x];
        out[bump(d.offsets + group * (MAX_LEVEL + 1) + key)] = x;
    }
};
// Engine::refine: a short cell that can still ask finer does so. The flags say whether one could,
// whether one of those took part in the step, and whether one could not.
constexpr int REFINE_FLAGS = 3;
struct BodyRefine {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        if (!d.is_short[c]) return;
        if (d.raw[c] <= 1) {
            mark(d.d_flag + 2);
            return;
        }
        if (d.raw[c] <= d.levels) mark(d.d_flag + 1);
        d.raw[c] -= 1;
        mark(d.d_flag);
    }
};
// Engine::acceptable, as a flag for the first reason against.
// An infinity or a NaN less itself is not zero.
M2_HD bool finite(double x) { return x - x == 0.0; }
struct BodyAcceptable {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        const double moved = d.eta[c] - d.saved_eta[c];
        // Written so that a stage that is not a number is refused.
        if (d.is_short[c] || !((moved < 0.0 ? -moved : moved) <= d.max_rise) || !finite(d.vol[c])) mark(d.d_flag);
    }
};
// The other half of Engine::acceptable: every velocity, flow and area is a finite number.
struct BodyFacesFinite {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t f = list[i];
        if (!(finite(d.u[f]) && finite(d.q[f]) && finite(d.farea[f]))) mark(d.d_flag);
    }
};
struct BodyMarkSeed {
    M2_HD void operator()(const Dev& d, uint32_t c) const {
        d.is_active[c] = d.vol[c] != 0.0 || d.rain ? 1 : 0;
    }
};
struct BodyMarkAlways {
    M2_HD void operator()(const Dev& d, uint32_t i) const { d.is_active[d.always[i]] = 1; }
};
// One ring of Engine::activate: neighbours of the active cells join them.
struct BodyExpand {
    M2_HD void operator()(const Dev& d, uint32_t f) const {
        const uint32_t a = d.a[f], b = d.b[f];
        if (b == OUTSIDE) return;
        if (d.is_active[a]) d.active_next[b] = 1;
        if (d.is_active[b]) d.active_next[a] = 1;
    }
};
struct BodyMarkFaces {
    M2_HD void operator()(const Dev& d, uint32_t f) const {
        d.face_active[f] = (d.is_active[d.a[f]] || (d.b[f] != OUTSIDE && d.is_active[d.b[f]])) ? 1 : 0;
    }
};
struct BodyArmStop {
    M2_HD void operator()(const Dev& d, uint32_t) const {
        if (*d.d_bad) *d.d_stop = 1;
    }
};
struct BodySource {
    M2_HD void operator()(const Dev& d, uint32_t i) const { d.source[d.source_cells[i]] = d.rates[i]; }
};
struct BodyRecord {
    double g;
    M2_HD void operator()(const Dev& d, uint32_t) const { record_serial(d, g); }
};

// Shower::begin for one active cell; the flags of the faces follow with BodyWake.
struct BodyFixed {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        d.fixed[c] = d.touched[c] || d.falls[c] > 0.0 ? 1 : 0;
    }
};
struct BodyWake {
    const uint32_t* list;
    M2_HD void operator()(const Dev& d, uint32_t i) const { wake_one(d, list[i]); }
};
// Shower::failed: flags are only ever raised here, so it does not matter who raises one first.
struct BodyFailed {
    const uint32_t* list;
    int32_t again;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t c = list[i];
        if (!d.is_short[c] || d.raw[c] > d.levels) return;
        raise_faces(d, c);
        for (uint32_t k = d.cf_ptr[c]; again && d.raw[c] < d.levels && k < d.cf_ptr[c + 1]; ++k) {
            const uint32_t f = d.cf[k];
            raise_faces(d, d.a[f]);
            if (d.b[f] != OUTSIDE) raise_faces(d, d.b[f]);
        }
    }
};
struct BodyPour {
    M2_HD void operator()(const Dev& d, uint32_t c) const { pour_one(d, c); }
};
// Shower::sums: the first round, over cells.
struct BodySumRain {
    M2_HD void operator()(const Dev& d, uint32_t b) const {
        D taken = 0.0, missed = 0.0;
        const uint32_t from = b * SUM_BLOCK;
        const uint32_t to = d.nc - from < SUM_BLOCK ? d.nc : from + SUM_BLOCK;
        for (uint32_t c = from; c < to; ++c) {
            taken = taken + D(d.rain_flow[c]);
            missed = missed + (D(d.falls[c]) - D(d.rain_flow[c]));
        }
        d.sum_taken[b] = taken.v;
        d.sum_missed[b] = missed.v;
    }
};
// The later rounds: `n` sums from `in` on, a block of them at a time, to `out` on.
struct BodySumSums {
    uint32_t in, n, out;
    M2_HD void operator()(const Dev& d, uint32_t b) const {
        D taken = 0.0, missed = 0.0;
        const uint32_t from = b * SUM_BLOCK;
        const uint32_t to = n - from < SUM_BLOCK ? n : from + SUM_BLOCK;
        for (uint32_t i = from; i < to; ++i) {
            taken = taken + D(d.sum_taken[in + i]);
            missed = missed + D(d.sum_missed[in + i]);
        }
        d.sum_taken[out + b] = taken.v;
        d.sum_missed[out + b] = missed.v;
    }
};
struct BodyRecordRain {
    uint32_t at;
    double g;
    M2_HD void operator()(const Dev& d, uint32_t) const {
        d.ledger[4] = (D(d.ledger[4]) + D(d.sum_taken[at]) * D(g)).v;
        d.ledger[5] = (D(d.ledger[5]) + D(d.sum_missed[at]) * D(g)).v;
    }
};

// ---------------------------------------------------------------------------------------------
// The engine: allocation, launches, and the host side of a global step.
// ---------------------------------------------------------------------------------------------
struct Engine {
    Dev d{};
    bool on_device = false;
    int device = -1;
    std::string err;
    std::vector<void*> owned;
    uint64_t bytes = 0;
    uint64_t refined = 0;
    uint32_t n_active = 0, n_active_faces = 0;
    bool scheme_set = false;
    bool whole_begun = false, mix_begun = false;  // Whole::begun, Mix::begun
    uint64_t lines_needed = 0;  // from the stage faces of the mesh
    bool lines_set = false;
    uint64_t rain_columns = 0;
    bool have_rain = false;
    int32_t cnt[3][MAX_LEVEL + 1] = {};
    int32_t off[3][MAX_LEVEL + 1] = {};
    bool graphs_on = false;
    bool graphs_broken = false;
    // pinned staging (device) or plain staging (host) for the small readbacks and the step lengths
    int32_t* h_flag = nullptr;
    int32_t* h_counts = nullptr;
    double* h_dt = nullptr;  // 2 * (MAX_LEVEL + 1): level, then half; then 2 for the culverts
    double* h_least = nullptr;
    uint32_t* h_num = nullptr;
#if M2_CUDA
    cudaStream_t stream = nullptr;
    void* cub_temp = nullptr;
    size_t cub_bytes = 0;
    std::map<std::string, cudaGraphExec_t> graphs;
#endif
};

bool fail(Engine* e, const std::string& what) {
    e->err = what;
    return false;
}

template <typename T>
T* alloc(Engine* e, uint64_t n) {
    if (n == 0) n = 1;
    void* p = nullptr;
    if (e->on_device) {
#if M2_CUDA
        if (cudaMalloc(&p, sizeof(T) * (size_t)n) != cudaSuccess) return nullptr;
#endif
    } else {
        p = std::calloc((size_t)n, sizeof(T));
        if (!p) return nullptr;
    }
    e->owned.push_back(p);
    e->bytes += sizeof(T) * n;
    return (T*)p;
}

template <typename T>
bool put(Engine* e, T* dst, const T* src, uint64_t n) {
    if (n == 0) return true;
    if (!e->on_device) {
        std::memcpy(dst, src, sizeof(T) * (size_t)n);
        return true;
    }
#if M2_CUDA
    return cudaMemcpyAsync(dst, src, sizeof(T) * (size_t)n, cudaMemcpyHostToDevice, e->stream) == cudaSuccess;
#else
    return false;
#endif
}

template <typename T>
bool get(Engine* e, T* dst, const T* src, uint64_t n) {
    if (n == 0) return true;
    if (!e->on_device) {
        std::memcpy(dst, src, sizeof(T) * (size_t)n);
        return true;
    }
#if M2_CUDA
    return cudaMemcpyAsync(dst, src, sizeof(T) * (size_t)n, cudaMemcpyDeviceToHost, e->stream) == cudaSuccess &&
           cudaStreamSynchronize(e->stream) == cudaSuccess;
#else
    return false;
#endif
}

template <typename T>
bool copy_within(Engine* e, T* dst, const T* src, uint64_t n) {
    if (n == 0) return true;
    if (!e->on_device) {
        std::memcpy(dst, src, sizeof(T) * (size_t)n);
        return true;
    }
#if M2_CUDA
    return cudaMemcpyAsync(dst, src, sizeof(T) * (size_t)n, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
#else
    return false;
#endif
}

template <typename T>
bool zero(Engine* e, T* dst, uint64_t n) {
    if (n == 0) return true;
    if (!e->on_device) {
        std::memset(dst, 0, sizeof(T) * (size_t)n);
        return true;
    }
#if M2_CUDA
    return cudaMemsetAsync(dst, 0, sizeof(T) * (size_t)n, e->stream) == cudaSuccess;
#else
    return false;
#endif
}

bool sync(Engine* e) {
    if (!e->on_device) return true;
#if M2_CUDA
    return cudaStreamSynchronize(e->stream) == cudaSuccess;
#else
    return false;
#endif
}

#if M2_CUDA
template <typename B>
__global__ void kern(Dev d, B body, uint32_t n, const int32_t* stop) {
    if (stop && *stop) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) body(d, i);
}
#endif

// One launch of a body over n entries. Guarded launches of an advance stop with the rest when a
// cell was overdrawn in an earlier fill phase.
template <typename B>
bool launch(Engine* e, B body, uint32_t n, bool guarded) {
    if (n == 0) return true;
    if (!e->on_device) {
        if (guarded && *e->d.d_stop) return true;
        for (uint32_t i = 0; i < n; ++i) body(e->d, i);
        return true;
    }
#if M2_CUDA
    const uint32_t blocks = (n + BLOCK - 1) / BLOCK;
    kern<B><<<blocks, BLOCK, 0, e->stream>>>(e->d, body, n, guarded ? e->d.d_stop : nullptr);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

template <typename B>
bool launch_one(Engine* e, B body) {
    return launch(e, body, 1, false);
}

// The entries of one level of a sorted list, as (first, count) for a launch.
struct Slice {
    const uint32_t* at;
    uint32_t n;
};
Slice level_slice(Engine* e, int group, const uint32_t* base, int level) {
    return {base + e->off[group][level], (uint32_t)e->cnt[group][level]};
}

// Engine::activate: the wet cells, the always-looked-at ones, and three rings round them; their
// faces. With rain in the plan they are all of them, found once. The rings here are three
// whole-mesh expansions from the seed set, which reach exactly the cells within three faces of it,
// and the lists are the flagged indices in mesh order (CUB
// DeviceSelect::Flagged on a device), which is the sorted order the CPU keeps.
bool activate(Engine* e) {
    Dev& d = e->d;
    if (d.rain && e->n_active == d.nc && e->n_active_faces == d.nf) return true;
    if (!launch(e, BodyMarkSeed{}, d.nc, false)) return fail(e, "marking the wet cells failed");
    if (!launch(e, BodyMarkAlways{}, d.n_always, false)) return fail(e, "marking the boundary cells failed");
    for (int ring = 0; ring < (d.rain ? 0 : MARGIN); ++ring) {
        if (!copy_within(e, d.active_next, d.is_active, d.nc)) return fail(e, "copying the active set failed");
        if (!launch(e, BodyExpand{}, d.nf, false)) return fail(e, "expanding the active set failed");
        if (!copy_within(e, d.is_active, d.active_next, d.nc)) return fail(e, "copying the active set failed");
    }
    if (!launch(e, BodyMarkFaces{}, d.nf, false)) return fail(e, "marking the active faces failed");
    if (!e->on_device) {
        e->n_active = 0;
        for (uint32_t c = 0; c < d.nc; ++c)
            if (d.is_active[c]) d.active[e->n_active++] = c;
        e->n_active_faces = 0;
        for (uint32_t f = 0; f < d.nf; ++f)
            if (d.face_active[f]) d.active_faces[e->n_active_faces++] = f;
        return true;
    }
#if M2_CUDA
    uint32_t* d_num = (uint32_t*)d.d_flag;  // one word of device scratch, free between steps
    size_t bytes = e->cub_bytes;
    if (cub::DeviceSelect::Flagged(e->cub_temp, bytes, d.iota_c, d.is_active, d.active, d_num, (int)d.nc,
                                   e->stream) != cudaSuccess)
        return fail(e, "collecting the active cells failed");
    if (!get(e, e->h_num, d_num, 1)) return fail(e, "reading the active count failed");
    e->n_active = *e->h_num;
    bytes = e->cub_bytes;
    if (cub::DeviceSelect::Flagged(e->cub_temp, bytes, d.iota_f, d.face_active, d.active_faces, d_num, (int)d.nf,
                                   e->stream) != cudaSuccess)
        return fail(e, "collecting the active faces failed");
    if (!get(e, e->h_num, d_num, 1)) return fail(e, "reading the active face count failed");
    e->n_active_faces = *e->h_num;
    return true;
#else
    return fail(e, "this build has no CUDA device path");
#endif
}

// Engine::spread_levels, ending in the three lists sorted by level. The sort is a counting sort:
// one count per level, an exclusive sum (CUB DeviceScan on a device), one scatter. The order
// inside a level is mesh order on the host and any order on a device; no body over a list reads
// another entry's output, so the bits do not depend on it.
bool spread_levels(Engine* e) {
    Dev& d = e->d;
    const Slice cells{d.active, e->n_active}, faces{d.active_faces, e->n_active_faces};
    bool ok = launch(e, BodyLevelInit{cells.at}, cells.n, false) &&
              launch(e, BodyFaceLevel{faces.at}, faces.n, false) &&
              launch(e, BodyCulvertLevel{}, d.n_culverts, false) &&
              launch(e, BodyNearInit{cells.at}, cells.n, false) &&
              launch(e, BodyNearSpread{faces.at}, faces.n, false);
    if (!ok) return fail(e, "spreading the levels failed");
    if (!zero(e, d.counts, 3 * (MAX_LEVEL + 1))) return fail(e, "clearing the level counts failed");
    ok = launch(e, BodyCount{cells.at, 0}, cells.n, false) && launch(e, BodyCount{faces.at, 1}, faces.n, false) &&
         launch(e, BodyCount{cells.at, 2}, cells.n, false);
    if (!ok) return fail(e, "counting the levels failed");
    if (!get(e, e->h_counts, d.counts, 3 * (MAX_LEVEL + 1))) return fail(e, "reading the level counts failed");
    for (int g = 0; g < 3; ++g) {
        int32_t run = 0;
        for (int l = 0; l <= MAX_LEVEL; ++l) {
            e->cnt[g][l] = e->h_counts[g * (MAX_LEVEL + 1) + l];
            e->off[g][l] = run;
            run += e->cnt[g][l];
        }
    }
    if (e->on_device) {
#if M2_CUDA
        for (int g = 0; g < 3; ++g) {
            size_t bytes = e->cub_bytes;
            if (cub::DeviceScan::ExclusiveSum(e->cub_temp, bytes, d.counts + g * (MAX_LEVEL + 1),
                                              d.offsets + g * (MAX_LEVEL + 1), MAX_LEVEL + 1, e->stream) != cudaSuccess)
                return fail(e, "summing the level counts failed");
        }
#endif
    } else {
        for (int g = 0; g < 3; ++g)
            for (int l = 0; l <= MAX_LEVEL; ++l) d.offsets[g * (MAX_LEVEL + 1) + l] = e->off[g][l];
    }
    ok = launch(e, BodyScatter{cells.at, d.list_cells, 0}, cells.n, false) &&
         launch(e, BodyScatter{faces.at, d.list_faces, 1}, faces.n, false) &&
         launch(e, BodyScatter{cells.at, d.list_near, 2}, cells.n, false);
    if (!ok) return fail(e, "sorting by level failed");
    return true;
}

// Engine::tie_levels.
bool tie_levels(Engine* e) {
    if (!e->d.n_culverts) return true;
    if (!launch_one(e, BodyCulvertTie{})) return fail(e, "tying the levels of the culverts failed");
    return spread_levels(e);
}

bool set_levels(Engine* e, double g) {
    const int top = e->d.levels;
    const double finest = g / (double)(1u << (uint32_t)(top - 1));
    if (!launch(e, BodyCulvertIdle{}, e->d.n_culverts, false)) return fail(e, "looking for idle culverts failed");
    if (!launch(e, BodyRawLevel{e->d.active, finest}, e->n_active, false)) return fail(e, "asking for levels failed");
    return spread_levels(e);
}

bool flows(Engine* e) {
    if (!launch(e, BodyFlowList{e->d.active_faces, e->whole_begun}, e->n_active_faces, false)) return fail(e, "the flows failed");
    return true;
}

bool share_all(Engine* e) {
    if (!launch(e, BodyShare{}, e->d.n_inflows, false)) return fail(e, "sharing the boundary flows failed");
    return true;
}

bool restore(Engine* e) {
    Dev& d = e->d;
    bool ok = copy_within(e, d.vol, d.saved_vol, d.nc) && copy_within(e, d.eta, d.saved_eta, d.nc) &&
              copy_within(e, d.u, d.saved_u, d.nf) && copy_within(e, d.vx, d.saved_vx, d.nc) &&
              copy_within(e, d.vy, d.saved_vy, d.nc) && launch(e, BodyStageAll{}, d.nc, false) &&
              (!d.mixing || copy_within(e, d.side, d.start_side, 2 * (uint64_t)d.nf));
    if (!ok) return fail(e, "going back to the start of the step failed");
    return true;
}

// Engine::mix: renews the sides, strains and viscosities the due levels renew, then adds the mixing to
// the momentum of the cells of a group (0 cells, 2 near).
bool mix_launches(Engine* e, int group, const uint32_t* base, uint32_t mask) {
    Dev& d = e->d;
    if (!d.mixing) return true;
    bool ok = launch(e, BodyMixSides{d.active_faces, mask}, e->n_active_faces, true);
    for (int l = 1; l <= MAX_LEVEL; ++l) {
        if (!due(mask, l)) continue;
        const Slice s = level_slice(e, 2, d.list_near, l);
        ok = ok && launch(e, BodyMixStrain{s.at, false}, s.n, true);
    }
    ok = ok && launch(e, BodyMixViscosity{d.active_faces, mask, false}, e->n_active_faces, true);
    for (int l = 1; l <= MAX_LEVEL; ++l) {
        if (!due(mask, l)) continue;
        const Slice s = level_slice(e, group, base, l);
        ok = ok && launch(e, BodyMix{s.at, mask}, s.n, true);
    }
    return ok;
}

// Shower::begin.
bool begin_rain(Engine* e) {
    Dev& d = e->d;
    if (!d.rain) return true;
    d.hold = 0;
    if (!launch(e, BodyFixed{d.active}, e->n_active, false) || !zero(e, d.stirs, d.nf) ||
        !launch(e, BodyWake{d.active_faces}, e->n_active_faces, false))
        return fail(e, "finding the faces that can carry water failed");
    return true;
}

// Shower::failed. Only active cells are looked at: another one's `is_short` may be of an old step.
bool failed_rain(Engine* e, bool again) {
    Dev& d = e->d;
    if (!d.rain) return true;
    d.hold = 1;
    if (!launch(e, BodyFailed{d.active, again ? 1 : 0}, e->n_active, false))
        return fail(e, "raising the flags of a failed attempt failed");
    return true;
}

// Engine::pour, with the mean rates as the host sent them for this step.
bool pour(Engine* e, bool raining) {
    if (raining && !launch(e, BodyPour{}, e->d.nc, false)) return fail(e, "the rain failed");
    return true;
}

uint32_t blocks_of(uint32_t n) { return n / SUM_BLOCK + (n % SUM_BLOCK != 0 ? 1u : 0u); }

// The rain of a finished step, added to the ledger.
bool record_rain(Engine* e, double g) {
    if (!e->d.rain) return true;
    uint32_t at = 0, n = blocks_of(e->d.nc);
    bool ok = launch(e, BodySumRain{}, n, false);
    while (ok && n > 1) {
        const uint32_t next = blocks_of(n);
        ok = launch(e, BodySumSums{at, n, at + n}, next, false);
        at += n;
        n = next;
    }
    if (!ok || !launch_one(e, BodyRecordRain{at, g})) return fail(e, "the ledger of the rain failed");
    return true;
}

// The launches of Engine::plain and Engine::symmetric. Nothing here synchronises, so the whole
// sequence can be captured as one graph.
bool advance_launches(Engine* e, int lowest, int top, uint32_t ticks) {
    Dev& d = e->d;
    auto period = [&](int l) { return 1u << (uint32_t)(l - lowest); };
    bool ok = true;
    // Engine::follow: every barrel at the start of the global step, then those of a level in the
    // middle of its local steps.
    auto follow = [&](int l, bool middle) {
        return launch(e, BodyCulvertFollow{l, middle ? 1 : 0, d.culvert_dt + (middle ? 1 : 0)}, d.n_culverts, true);
    };
    auto moving = [&]() { return launch(e, BodyCulvertMoving{}, d.n_culverts ? 1u : 0u, true); };
    for (int l = lowest; l <= top; ++l) ok = ok && follow(l, false);
    // Engine::wake, for the levels in the mask.
    auto wake = [&](uint32_t mask) {
        bool good = true;
        for (int l = lowest; d.rain && l <= top; ++l) {
            if (due(mask, l)) {
                const Slice s = level_slice(e, 1, d.list_faces, l);
                good = good && launch(e, BodyWake{s.at}, s.n, true);
            }
        }
        return good;
    };
    if (!d.symmetric) {
        for (uint32_t tick = 0; tick < ticks && ok; ++tick) {
            for (int l = lowest; l <= top; ++l) {
                if (tick > 0 && tick % period(l) == 0) {
                    const Slice s = level_slice(e, 1, d.list_faces, l);
                    ok = ok && launch(e, BodyFlowOrArea{s.at}, s.n, true);
                }
            }
            uint32_t ends_mask = 0;
            for (int l = lowest; l <= top; ++l)
                if ((tick + 1) % period(l) == 0) ends_mask |= 1u << (uint32_t)l;
            ok = ok && wake(ends_mask);
            for (int l = lowest; l <= top; ++l) {
                if (tick % period(l) == 0) {
                    const Slice s = level_slice(e, 0, d.list_cells, l);
                    ok = ok && launch(e, BodyFit{s.at, 0u}, s.n, true);
                }
            }
            ok = ok && moving();
            for (int l = lowest; l <= top; ++l) {
                if (ends_mask & (1u << (uint32_t)l)) {
                    const Slice s = level_slice(e, 0, d.list_cells, l);
                    ok = ok && launch(e, BodyFill{s.at, d.dt_level + l}, s.n, true);
                    ok = ok && launch(e, BodyMoved{l, d.dt_level + l}, d.n_moved, true);
                }
            }
            ok = ok && launch_one(e, BodyArmStop{});
            if (d.advection) {
                for (int l = lowest; l <= top; ++l) {
                    if (ends_mask & (1u << (uint32_t)l)) {
                        const Slice s = level_slice(e, 0, d.list_cells, l);
                        ok = ok && launch(e, BodyGather{s.at, ends_mask}, s.n, true);
                    }
                }
            }
            ok = ok && mix_launches(e, 0, d.list_cells, ends_mask);
            for (int l = lowest; l <= top; ++l) {
                if (ends_mask & (1u << (uint32_t)l)) {
                    const Slice s = level_slice(e, 1, d.list_faces, l);
                    ok = ok && launch(e, BodyVelocity{s.at, d.dt_level + l}, s.n, true);
                }
            }
            for (int l = lowest; l <= top; ++l)
                if (ends_mask & (1u << (uint32_t)l)) ok = ok && follow(l, true);
        }
        return ok;
    }
    for (uint32_t half = 0; half < 2 * ticks && ok; ++half) {
        auto middle = [&](int l) { return half % (2 * period(l)) == period(l); };
        if (half > 0) {
            uint32_t mask = 0;
            for (int l = lowest; l <= top; ++l)
                if (middle(l)) mask |= 1u << (uint32_t)l;
            ok = ok && wake(mask);
            for (int l = lowest; l <= top; ++l) {
                if (middle(l)) {
                    const Slice s = level_slice(e, 2, d.list_near, l);
                    ok = ok && launch(e, BodyFit{s.at, d.whole ? 0u : mask}, s.n, true);
                }
            }
            if (mask) ok = ok && moving();
            if (d.mixed) {
                for (int l = lowest; l <= top; ++l) {
                    if (middle(l)) {
                        const Slice s = level_slice(e, 0, d.list_cells, l);
                        ok = ok && launch(e, BodyOwnCopy{s.at}, s.n, true);
                    }
                }
            }
            if (d.advection) {
                for (int l = lowest; l <= top; ++l) {
                    if (middle(l)) {
                        const Slice s = level_slice(e, 2, d.list_near, l);
                        ok = ok && launch(e, BodyGather{s.at, mask}, s.n, true);
                    }
                }
            }
            ok = ok && mix_launches(e, 2, d.list_near, mask);
            for (int l = lowest; l <= top; ++l) {
                if (middle(l)) {
                    const Slice s = level_slice(e, 1, d.list_faces, l);
                    ok = ok && launch(e, BodyVelocity{s.at, d.dt_level + l}, s.n, true);
                }
            }
            for (int l = lowest; l <= top; ++l) {
                if (middle(l)) {
                    const Slice s = level_slice(e, 1, d.list_faces, l);
                    ok = ok && launch(e, BodyFlowOrArea{s.at}, s.n, true);
                }
            }
            for (int l = lowest; l <= top; ++l)
                if (middle(l)) ok = ok && follow(l, true);
        }
        // In rain the coarsest cells come first, and the first level with an overdrawn cell ends the
        // attempt.
        for (int k = lowest; k <= top; ++k) {
            const int l = d.rain ? top - (k - lowest) : k;
            if ((half + 1) % period(l) == 0) {
                const Slice s = level_slice(e, 0, d.list_cells, l);
                ok = ok && launch(e, BodyFill{s.at, d.dt_half + l}, s.n, true);
                ok = ok && launch(e, BodyMoved{l, d.dt_half + l}, d.n_moved, true);
                if (d.rain) ok = ok && launch_one(e, BodyArmStop{});
            }
        }
        ok = ok && launch_one(e, BodyArmStop{});
    }
    return ok;
}

// Engine::advance, with the step lengths staged through pinned memory so a captured graph reads
// the lengths of the step it replays.
bool advance(Engine* e, double g) {
    Dev& d = e->d;
    const int top = d.levels;
    int lowest = top;
    for (int l = 1; l <= top; ++l) {
        if (e->cnt[1][l] > 0) {
            lowest = l;
            break;
        }
    }
    const uint32_t ticks = 1u << (uint32_t)(top - lowest);
    const double dt = g / (double)ticks;
    for (int l = 0; l <= MAX_LEVEL; ++l) {
        const double p = l >= lowest ? (double)(1u << (uint32_t)(l - lowest)) : 0.0;
        e->h_dt[l] = dt * p;
        e->h_dt[MAX_LEVEL + 1 + l] = 0.5 * dt * p;
    }
    // Engine::culvert_steps.
    double* piped = e->h_dt + 2 * (MAX_LEVEL + 1);
    piped[0] = dt * (double)ticks;
    piped[1] = 0.5 * (piped[0] / (double)(1u << (uint32_t)(top - 1)));
    // Engine::symmetric sets it, Engine::plain never does: a plain plan keeps the fitted velocities.
    d.mixed = d.symmetric && lowest < top ? 1 : 0;
    auto prologue = [&]() {
        bool ok = launch(e, BodyClearShort{d.active}, e->n_active, false) && zero(e, d.d_bad, 1) && zero(e, d.d_stop, 1) &&
                  put(e, d.dt_level, e->h_dt, MAX_LEVEL + 1) && put(e, d.dt_half, e->h_dt + MAX_LEVEL + 1, MAX_LEVEL + 1) &&
                  zero(e, d.moved_in, d.n_moved) && zero(e, d.moved_out, d.n_moved);
        if (ok && d.n_culverts) ok = put(e, d.culvert_dt, piped, 2);
        if (ok && d.symmetric && d.mixed)
            ok = copy_within(e, d.own_vx, d.saved_vx, d.nc) && copy_within(e, d.own_vy, d.saved_vy, d.nc);
        return ok;
    };
#if M2_CUDA
    if (e->on_device && e->graphs_on && !e->graphs_broken) {
        char keybuf[256];
        std::snprintf(keybuf, sizeof(keybuf), "%d/%d/%u/%d%d%d%d%d/%d,%d,%d,%d,%d/%d,%d,%d,%d,%d/%d,%d,%d,%d,%d", lowest, top,
                      ticks, d.symmetric, d.advection, d.mixed, d.rain, d.hold, e->cnt[0][0], e->cnt[0][1], e->cnt[0][2], e->cnt[0][3],
                      e->cnt[0][4], e->cnt[1][0], e->cnt[1][1], e->cnt[1][2], e->cnt[1][3], e->cnt[1][4], e->cnt[2][0],
                      e->cnt[2][1], e->cnt[2][2], e->cnt[2][3], e->cnt[2][4]);
        const std::string key = keybuf;
        auto found = e->graphs.find(key);
        if (found == e->graphs.end()) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool captured = cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess;
            if (captured) captured = prologue() && advance_launches(e, lowest, top, ticks);
            if (cudaStreamEndCapture(e->stream, &graph) != cudaSuccess) captured = false;
            if (captured && cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) captured = false;
            if (graph) cudaGraphDestroy(graph);
            if (!captured) {
                if (exec) cudaGraphExecDestroy(exec);
                e->graphs_broken = true;
                (void)cudaGetLastError();
            } else {
                found = e->graphs.emplace(key, exec).first;
            }
        }
        if (found != e->graphs.end()) {
            if (cudaGraphLaunch(found->second, e->stream) != cudaSuccess) return fail(e, "launching the captured advance failed");
            return true;
        }
    }
#endif
    if (!prologue() || !advance_launches(e, lowest, top, ticks)) return fail(e, "the advance failed");
    return true;
}

bool read_flag(Engine* e, int32_t* src, bool* out) {
    if (!get(e, e->h_flag, src, 1)) return fail(e, "reading a device flag failed");
    *out = *e->h_flag != 0;
    return true;
}

// The switches of fu_gpu_r25_set_scheme with the arrays they need. Once, right after the engine is
// made: captured graphs hold the pointers.
bool set_scheme(Engine* e, bool whole, const double* mixing) {
    Dev& d = e->d;
    if (e->scheme_set || (whole && d.levels != 1)) return fail(e, "the scheme does not fit the engine");
    bool ok = true;
    auto make_d = [&](double*& dst, uint64_t n) { dst = alloc<double>(e, n); ok = ok && dst && zero(e, dst, n); };
    if (whole) {
        for (double** x : {&d.outlet, &d.start_q, &d.start_area, &d.start_outlet}) make_d(*x, d.nf);
    }
    if (mixing) {
        d.mix_base = mixing[0];
        d.mix_long = mixing[1];
        d.mix_trans = mixing[2];
        d.mix_smag = mixing[3];
        make_d(d.nu, d.nf);
        make_d(d.strain, d.nc);
        make_d(d.side, 2 * (uint64_t)d.nf);
        make_d(d.start_side, 2 * (uint64_t)d.nf);
        make_d(d.mix_limit, d.nc);
        make_d(d.soft, d.nc);
    }
    if (!ok) return fail(e, "out of memory for the scheme");
    d.whole = whole ? 1 : 0;
    d.mixing = mixing ? 1 : 0;
    e->scheme_set = true;
    return true;
}

// Whole and Mix as a run begins: nothing handed on. A NaN outlet stands for the stage of its cell.
bool forget(Engine* e) {
    Dev& d = e->d;
    e->whole_begun = e->mix_begun = false;
    if (d.whole) {
        const std::vector<double> none(d.nf, std::numeric_limits<double>::quiet_NaN());
        if (!put(e, d.outlet, none.data(), d.nf) || !sync(e)) return fail(e, "clearing the outlet stages failed");
    }
    if (d.mixing && !(zero(e, d.nu, d.nf) && zero(e, d.strain, d.nc) && zero(e, d.side, 2 * (uint64_t)d.nf)))
        return fail(e, "clearing the mixing failed");
    return true;
}

// Mix::limits, once the floor is known.
bool mix_limits(Engine* e) {
    Dev& d = e->d;
    if (!d.mixing) return true;
    bool ok = true;
    if (!e->mix_begun) {
        e->mix_begun = true;
        ok = launch(e, BodyMixStrain{d.active, true}, e->n_active, false) &&
             launch(e, BodyMixViscosity{d.active_faces, 0u, true}, e->n_active_faces, false);
    }
    if (!ok || !launch(e, BodyMixLimit{d.active}, e->n_active, false)) return fail(e, "the limits of the mixing failed");
    return true;
}

// The lines of the stage faces and the faces whose flow changes within a global step. Once, right
// after the engine is made: captured graphs hold the pointers.
bool set_stage_lines(Engine* e, uint64_t n_lines, uint64_t n_moved, const uint32_t* moved) {
    Dev& d = e->d;
    if (e->lines_set || n_lines < e->lines_needed || n_lines > 0x7fffffffULL || n_moved > d.nf)
        return fail(e, "the stage lines do not fit the mesh");
    for (uint64_t i = 0; i < n_moved; ++i)
        if (moved[i] >= d.nf) return fail(e, "a face of a stage line is not in the mesh");
    d.stage_last = alloc<double>(e, n_lines);
    d.stage_next = alloc<double>(e, n_lines);
    d.moved_face = alloc<uint32_t>(e, n_moved);
    d.moved_in = alloc<double>(e, n_moved);
    d.moved_out = alloc<double>(e, n_moved);
    if (!d.stage_last || !d.stage_next || !d.moved_face || !d.moved_in || !d.moved_out)
        return fail(e, "out of memory for the stage lines");
    if (!put(e, d.moved_face, moved, n_moved) || !zero(e, d.stage_last, n_lines) || !zero(e, d.stage_next, n_lines) ||
        !zero(e, d.moved_in, n_moved) || !zero(e, d.moved_out, n_moved) || !sync(e))
        return fail(e, "sending the stage lines failed");
    d.n_lines = (uint32_t)n_lines;
    d.n_moved = (uint32_t)n_moved;
    e->lines_set = true;
    return true;
}

bool set_stages(Engine* e, const double* last, const double* next) {
    Dev& d = e->d;
    if (!put(e, d.stage_last, last, d.n_lines) || !put(e, d.stage_next, next, d.n_lines) || !sync(e))
        return fail(e, "sending the stages failed");
    return true;
}

bool minimum(Engine* e, bool wave) {
    const uint32_t n = e->n_active;
    if (!e->on_device) {
        double v = INF;
        for (uint32_t i = 0; i < n; ++i) v = rmin(v, candidate(e->d, i, wave));
        save_minimum(e->d, wave, v);
        return true;
    }
#if M2_CUDA
    const uint32_t blocks = std::min(BLOCK, std::max(1u, (n + BLOCK - 1) / BLOCK));
    minimum_kernel<<<blocks, BLOCK, 0, e->stream>>>(e->d, n, wave, false);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (blocks > 1) minimum_kernel<<<1, BLOCK, 0, e->stream>>>(e->d, blocks, wave, true);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

bool limits(Engine* e, const double* source, const double* inflow_total, double* least) {
    Dev& d = e->d;
    if (!e->lines_set) return fail(e, "fu_gpu_r25_set_stage_lines was not called");
    // Engine::force, with the series already read by the host, then Engine::activate.
    if (!put(e, d.rates, source, d.n_sources) || !launch(e, BodySource{}, d.n_sources, false) || !put(e, d.inflow_total, inflow_total, d.n_inflows))
        return fail(e, "sending the forcing failed");
    if (!share_all(e) || !activate(e)) return false;
    if (!launch(e, BodyEdgeSave{}, d.n_edge, false)) return fail(e, "keeping the edge flows failed");
    if (!flows(e) || !begin_rain(e)) return false;
    if (d.whole) {
        e->whole_begun = true;
        if (!copy_within(e, d.start_q, d.q, d.nf) || !copy_within(e, d.start_area, d.farea, d.nf) ||
            !copy_within(e, d.start_outlet, d.outlet, d.nf))
            return fail(e, "keeping the first flows failed");
    }
    if (!launch(e, BodyLimit{d.active}, e->n_active, false)) return fail(e, "the cell limits failed");
    if (!minimum(e, true)) return fail(e, "the wave floor failed");
    if (!launch(e, BodyFloor{d.active}, e->n_active, false)) return fail(e, "flooring the cell limits failed");
    if (!mix_limits(e)) return false;
    if (!minimum(e, false)) return fail(e, "the shortest limit failed");
    if (!get(e, e->h_least, d.d_scratch + 2, 1)) return fail(e, "reading the shortest limit failed");
    *least = *e->h_least;
    return true;
}

bool step(Engine* e, double g, bool again, bool raining, const double* rain_mean, bool* accepted) {
    Dev& d = e->d;
    if (raining && !d.rain) return fail(e, "rain for an engine made without");
    if (raining && rain_mean) {
        if (!put(e, d.rain_mean, rain_mean, e->rain_columns)) return fail(e, "sending the rain failed");
        e->have_rain = true;
    }
    if (raining && !e->have_rain) return fail(e, "no rain rates have been uploaded");
    if (!pour(e, raining)) return false;
    if (again && d.whole) {
        if (!copy_within(e, d.q, d.start_q, d.nf) || !copy_within(e, d.farea, d.start_area, d.nf) ||
            !copy_within(e, d.outlet, d.start_outlet, d.nf))
            return fail(e, "going back to the first flows failed");
    } else if (again) {
        if (!share_all(e) || !flows(e) || !tie_levels(e)) return false;
    } else if (!set_levels(e, g)) {
        return false;
    }
    bool ok = copy_within(e, d.saved_vol, d.vol, d.nc) && copy_within(e, d.saved_eta, d.eta, d.nc) &&
              copy_within(e, d.saved_u, d.u, d.nf) && launch(e, BodySaveVelocity{}, d.nc, false) &&
              (!d.mixing || copy_within(e, d.start_side, d.side, 2 * (uint64_t)d.nf)) &&
              copy_within(e, d.culvert_before_q, d.culvert_q, d.n_culverts) &&
              copy_within(e, d.culvert_before_v, d.culvert_v, d.n_culverts);
    if (!ok) return fail(e, "saving the start of the step failed");
    uint32_t refined = 0;
    for (;;) {
        if (!advance(e, g)) return false;
        bool bad = false;
        if (!read_flag(e, d.d_bad, &bad)) return false;
        if (refined < MOST_REFINED && bad) {
            if (!zero(e, d.d_flag, REFINE_FLAGS) || !launch(e, BodyRefine{d.active}, e->n_active, false))
                return fail(e, "refining the short cells failed");
            if (!get(e, e->h_counts, d.d_flag, REFINE_FLAGS)) return fail(e, "reading a flag failed");
            const bool any = e->h_counts[0] != 0, finer = e->h_counts[1] != 0, stuck = e->h_counts[2] != 0;
            if (any && !(stuck && d.rain)) {
                if (finer) ++refined;
                ++e->refined;
                if (!restore(e) || !failed_rain(e, true) || !pour(e, raining)) return false;
                if (!copy_within(e, d.culvert_q, d.culvert_before_q, d.n_culverts) ||
                    !copy_within(e, d.culvert_v, d.culvert_before_v, d.n_culverts))
                    return fail(e, "putting the culvert flows back failed");
                if (!spread_levels(e) || !tie_levels(e) || !flows(e)) return false;
                if (!launch(e, BodyEdgeRestore{}, d.n_edge, false)) return fail(e, "restoring the edge flows failed");
                continue;
            }
        }
        if (!zero(e, d.d_flag, 1) || !launch(e, BodyAcceptable{d.active}, e->n_active, false) ||
            !launch(e, BodyFacesFinite{d.active_faces}, e->n_active_faces, false))
            return fail(e, "the acceptance test failed");
        bool refused = false;
        if (!read_flag(e, d.d_flag, &refused)) return false;
        if (!refused) {
            if (!launch_one(e, BodyRecord{g})) return fail(e, "the ledger failed");
            if (!record_rain(e, g)) return false;
            *accepted = true;
        } else {
            if (!failed_rain(e, false) || !restore(e)) return false;
            if (!launch(e, BodyCulvertAfterRefusal{}, d.n_culverts, false)) return fail(e, "checking the culvert flows failed");
            *accepted = false;
        }
        return true;
    }
}

void release(Engine* e);

void write_err(const std::string& what, char* err, size_t err_len) {
    if (!err || err_len == 0) return;
    std::snprintf(err, err_len, "%s", what.c_str());
}

Engine* make(const fu_gpu_r25_mesh* m, const fu_gpu_r25_config* cfg, int device, std::string* why) {
    if (!m || !cfg) {
        *why = "no mesh or no config";
        return nullptr;
    }
    if (m->nc == 0 || m->nf == 0 || m->nc > 0x7fffffffULL || m->nf > 0x7fffffffULL) {
        *why = "the mesh is empty or too large";
        return nullptr;
    }
    if (cfg->levels < 1 || cfg->levels > MAX_LEVEL) {
        *why = "levels must be 1 to 4";
        return nullptr;
    }
    if (m->n_sources > m->nc || (m->n_sources && !m->source_cells)) {
        *why = "invalid source cell count";
        return nullptr;
    }
    for (uint64_t i = 0; i < m->n_sources; ++i) {
        if (m->source_cells[i] >= m->nc || (i && m->source_cells[i] <= m->source_cells[i - 1])) {
            *why = "source cells must be in range and strictly increasing";
            return nullptr;
        }
    }
    if (m->rain_columns > 0 && !m->rain_column) {
        *why = "rain without the column of each cell";
        return nullptr;
    }
    if (m->rain_columns > 0 && std::any_of(m->rain_column, m->rain_column + m->nc, [&](uint32_t k) { return k >= m->rain_columns; })) {
        *why = "a cell takes a column of the rain that there is not";
        return nullptr;
    }
    Engine* e = new (std::nothrow) Engine();
    if (!e) {
        *why = "out of memory";
        return nullptr;
    }
    e->device = device;
    e->on_device = device >= 0;
    if (e->on_device) {
#if M2_CUDA
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking) != cudaSuccess) {
            *why = "cannot open CUDA device " + std::to_string(device) + ": " + cudaGetErrorString(cudaGetLastError());
            delete e;
            return nullptr;
        }
#else
        *why = "this build of the ras2025 GPU library has no CUDA device path";
        delete e;
        return nullptr;
#endif
    }
    {
        std::string graphs;
#ifdef _WIN32
        char* dup = nullptr;
        size_t dup_len = 0;
        if (_dupenv_s(&dup, &dup_len, "FAST_UNSTEADY_R25_GRAPHS") == 0 && dup) graphs = dup;
        std::free(dup);
#else
        if (const char* g = std::getenv("FAST_UNSTEADY_R25_GRAPHS")) graphs = g;
#endif
        e->graphs_on = graphs == "1";
    }
    Dev& d = e->d;
    d.nc = (uint32_t)m->nc;
    d.nf = (uint32_t)m->nf;
    d.levels = cfg->levels;
    d.advection = cfg->advection;
    d.symmetric = cfg->symmetric;
    d.gravity = cfg->gravity;
    d.friction = cfg->friction;
    d.manning = cfg->manning;
    d.min_depth = cfg->min_depth;
    d.min_weight = cfg->min_weight;
    d.max_rise = cfg->max_rise;
    d.safety = cfg->safety;
    d.least_outflow_step = cfg->least_outflow_step;
    d.damp_ratio = cfg->damp_ratio;
    d.implicit_share = cfg->implicit_share;
    d.n_always = (uint32_t)m->n_always;
    d.n_edge = (uint32_t)m->n_edge_faces;
    d.n_inflows = (uint32_t)m->n_inflows;
    for (uint64_t f = 0; f < m->nf; ++f) {
        if (m->edge_kind[f] != STAGE) continue;
        if (m->edge_inflow[f] < 0 || m->b[f] != OUTSIDE) {
            *why = "a stage face has no line or is not on the perimeter";
            release(e);
            return nullptr;
        }
        e->lines_needed = std::max(e->lines_needed, (uint64_t)m->edge_inflow[f] + 1);
    }
    bool ok = true;
    auto take_u = [&](uint32_t*& dst, const uint32_t* src, uint64_t n) { dst = alloc<uint32_t>(e, n); ok = ok && dst && put(e, dst, src, n); };
    auto take_i = [&](int32_t*& dst, const int32_t* src, uint64_t n) { dst = alloc<int32_t>(e, n); ok = ok && dst && put(e, dst, src, n); };
    auto take_d = [&](double*& dst, const double* src, uint64_t n) { dst = alloc<double>(e, n); ok = ok && dst && put(e, dst, src, n); };
    auto make_d = [&](double*& dst, uint64_t n) { dst = alloc<double>(e, n); ok = ok && dst && zero(e, dst, n); };
    auto make_i = [&](int32_t*& dst, uint64_t n) { dst = alloc<int32_t>(e, n); ok = ok && dst && zero(e, dst, n); };
    auto make_u = [&](uint32_t*& dst, uint64_t n) { dst = alloc<uint32_t>(e, n); ok = ok && dst && zero(e, dst, n); };
    take_u(d.a, m->a, m->nf);
    take_u(d.b, m->b, m->nf);
    take_u(d.cf_ptr, m->cf_ptr, m->nc + 1);
    take_u(d.cf, m->cf, m->cf_len);
    take_u(d.cell_ptr, m->cell_ptr, m->nc + 1);
    take_u(d.face_ptr, m->face_ptr, m->nf + 1);
    take_u(d.always, m->always, m->n_always);
    take_u(d.edge_faces, m->edge_faces, m->n_edge_faces);
    take_u(d.rating_ptr, m->rating_ptr, m->n_inflows + 1);
    take_u(d.rating_face_ptr, m->rating_face_ptr, m->n_inflows + 1);
    take_u(d.rating_share_ptr, m->rating_share_ptr, m->n_inflows + 1);
    take_u(d.rating_faces_flat, m->rating_faces_flat, m->rating_faces);
    take_i(d.edge_kind, m->edge_kind, m->nf);
    take_i(d.edge_inflow, m->edge_inflow, m->nf);
    take_i(d.edge_place, m->edge_place, m->nf);
    take_d(d.nx, m->nx, m->nf);
    take_d(d.ny, m->ny, m->nf);
    take_d(d.dist, m->dist, m->nf);
    take_d(d.da, m->da, m->nf);
    take_d(d.db, m->db, m->nf);
    take_d(d.cf_sign, m->cf_sign, m->cf_len);
    take_d(d.area, m->area, m->nc);
    take_d(d.cell_z, m->cell_z, m->cell_rows);
    take_d(d.cell_v, m->cell_v, m->cell_rows);
    take_d(d.cell_plan, m->cell_plan, m->nc);
    take_d(d.face_z, m->face_z, m->face_rows);
    take_d(d.face_a, m->face_a, m->face_rows);
    take_d(d.face_x, m->face_x, m->face_rows);
    take_d(d.face_p, m->face_p, m->face_rows);
    take_d(d.face_n, m->face_n, m->face_rows);
    take_d(d.face_gain, m->face_gain, m->nf);
    take_d(d.face_plan, m->face_plan, m->nf);
    take_d(d.edge_root, m->edge_root, m->nf);
    take_d(d.rating_stage, m->rating_stage, m->rating_rows);
    take_d(d.rating_flow, m->rating_flow, m->rating_rows);
    take_d(d.rating_share, m->rating_share, m->rating_shares);
    make_d(d.vol, m->nc);
    make_d(d.eta, m->nc);
    make_d(d.u, m->nf);
    make_d(d.q, m->nf);
    make_d(d.farea, m->nf);
    make_d(d.surf, m->nc);
    make_d(d.vx, m->nc);
    make_d(d.vy, m->nc);
    make_d(d.win, m->nc);
    make_d(d.mx, m->nc);
    make_d(d.my, m->nc);
    d.n_sources = (uint32_t)m->n_sources;
    take_u(d.source_cells, m->source_cells, m->n_sources);
    make_d(d.rates, m->n_sources);
    make_d(d.minima, BLOCK);
    make_d(d.source, m->nc);
    make_d(d.limit, m->nc);
    make_d(d.wave_limit, m->nc);
    make_d(d.keep, m->nc);
    make_d(d.dry_wave, m->nc);
    make_d(d.saved_vol, m->nc);
    make_d(d.saved_eta, m->nc);
    make_d(d.saved_u, m->nf);
    make_d(d.saved_vx, m->nc);
    make_d(d.saved_vy, m->nc);
    make_d(d.own_vx, m->nc);
    make_d(d.own_vy, m->nc);
    make_d(d.edge_u, m->n_edge_faces);
    make_d(d.edge_q, m->n_edge_faces);
    make_d(d.edge_area, m->n_edge_faces);
    make_d(d.inflow_total, m->n_inflows);
    make_d(d.inflow_entry, m->n_inflows);
    make_d(d.inflow_stage, m->n_inflows);
    make_d(d.inflow_flow, m->rating_faces);
    make_d(d.d_scratch, 3);
    make_d(d.ledger, 6);
    make_d(d.dt_level, MAX_LEVEL + 1);
    make_d(d.dt_half, MAX_LEVEL + 1);
    make_i(d.raw, m->nc);
    make_i(d.level, m->nc);
    make_i(d.face_level, m->nf);
    make_i(d.near_level, m->nc);
    make_i(d.is_short, m->nc);
    make_i(d.is_active, m->nc);
    make_i(d.face_active, m->nf);
    make_i(d.active_next, m->nc);
    make_i(d.counts, 3 * (MAX_LEVEL + 1));
    make_i(d.offsets, 3 * (MAX_LEVEL + 1));
    make_i(d.d_bad, 1);
    make_i(d.d_stop, 1);
    make_i(d.d_flag, REFINE_FLAGS);
    make_u(d.active, m->nc);
    make_u(d.active_faces, m->nf);
    make_u(d.list_cells, m->nc);
    make_u(d.list_faces, m->nf);
    make_u(d.list_near, m->nc);
    make_u(d.iota_c, m->nc);
    make_u(d.iota_f, m->nf);
    d.rain = m->rain_columns > 0 ? 1 : 0;
    e->rain_columns = m->rain_columns;
    if (d.rain) {
        uint64_t sums = 0;
        for (uint32_t n = d.nc; n > 1 || sums == 0;) {
            n = blocks_of(n);
            sums += n;
        }
        take_u(d.rain_column, m->rain_column, m->nc);
        make_d(d.rain_mean, m->rain_columns);
        make_d(d.falls, m->nc);
        make_d(d.rain_flow, m->nc);
        make_d(d.sum_taken, sums);
        make_d(d.sum_missed, sums);
        make_i(d.touched, m->nc);
        make_i(d.fixed, m->nc);
        make_i(d.stirs, m->nf);
        // Shower::new.
        std::vector<int32_t> touched((size_t)m->nc, 0);
        for (uint64_t i = 0; i < m->n_always; ++i) touched[m->always[i]] = 1;
        ok = ok && put(e, d.touched, touched.data(), m->nc) && put(e, d.fixed, touched.data(), m->nc) && sync(e);
    }
    if (ok) {
        std::vector<uint32_t> iota(std::max(m->nc, m->nf));
        for (uint64_t i = 0; i < iota.size(); ++i) iota[(size_t)i] = (uint32_t)i;
        std::vector<double> infs((size_t)m->nc, INF), ones((size_t)m->nc, 1.0);
        ok = put(e, d.iota_c, iota.data(), m->nc) && put(e, d.iota_f, iota.data(), m->nf) &&
             put(e, d.limit, infs.data(), m->nc) && put(e, d.wave_limit, infs.data(), m->nc) &&
             put(e, d.dry_wave, infs.data(), m->nc) && put(e, d.keep, ones.data(), m->nc);
    }
#if M2_CUDA
    if (ok && e->on_device) {
        size_t need_c = 0, need_f = 0, need_s = 0;
        cub::DeviceSelect::Flagged(nullptr, need_c, d.iota_c, d.is_active, d.active, (uint32_t*)d.d_flag, (int)d.nc);
        cub::DeviceSelect::Flagged(nullptr, need_f, d.iota_f, d.face_active, d.active_faces, (uint32_t*)d.d_flag, (int)d.nf);
        cub::DeviceScan::ExclusiveSum(nullptr, need_s, d.counts, d.offsets, MAX_LEVEL + 1);
        e->cub_bytes = std::max(std::max(need_c, need_f), need_s);
        ok = cudaMalloc(&e->cub_temp, e->cub_bytes) == cudaSuccess;
        if (ok) e->owned.push_back(e->cub_temp);
    }
#endif
    // The small staging: pinned beside a device so the readbacks of an advance stay on the
    // non-blocking stream, plain beside the host reference.
    auto stage = [&](auto*& p, uint64_t n) {
        using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
        if (e->on_device) {
#if M2_CUDA
            ok = ok && cudaMallocHost((void**)&p, sizeof(T) * (size_t)n) == cudaSuccess;
#endif
        } else {
            p = (T*)std::calloc((size_t)n, sizeof(T));
            ok = ok && p != nullptr;
        }
    };
    stage(e->h_flag, 1);
    stage(e->h_counts, 3 * (MAX_LEVEL + 1));
    stage(e->h_dt, 2 * (MAX_LEVEL + 1) + 2);
    stage(e->h_least, 1);
    stage(e->h_num, 1);
    if (!ok || !sync(e)) {
        *why = "allocating or filling the engine failed" + (e->err.empty() ? std::string() : ": " + e->err);
        release(e);
        return nullptr;
    }
    return e;
}

// Culverts::new, the finished tables copied.
bool set_culverts(Engine* e, const fu_gpu_r25_culverts* k) {
    Dev& d = e->d;
    if (d.n_culverts || k->n == 0) return fail(e, d.n_culverts ? "the culverts are already laid" : "no culverts to lay");
    if (k->n > 0x3fffffffULL || k->columns < 2 || k->columns > 0xffffULL || k->rows > 0x7fffffffULL)
        return fail(e, "the culvert tables are empty or too large");
    for (uint64_t i = 0; i < 2 * k->n; ++i)
        if (k->cell[i] >= d.nc || k->cell_barrel[i] >= k->n || k->row_ptr[i + 1] > k->rows || k->row_ptr[i + 1] < k->row_ptr[i] + 2)
            return fail(e, "the culverts do not fit the mesh");
    bool ok = true;
    auto take_u = [&](uint32_t*& dst, const uint32_t* src, uint64_t n) { dst = alloc<uint32_t>(e, n); ok = ok && dst && put(e, dst, src, n); };
    auto take_d = [&](double*& dst, const double* src, uint64_t n) { dst = alloc<double>(e, n); ok = ok && dst && put(e, dst, src, n); };
    auto make_d = [&](double*& dst, uint64_t n) { dst = alloc<double>(e, n); ok = ok && dst && zero(e, dst, n); };
    auto make_i = [&](int32_t*& dst, uint64_t n) { dst = alloc<int32_t>(e, n); ok = ok && dst && zero(e, dst, n); };
    const uint64_t n = k->n;
    take_u(d.culvert_cell, k->cell, 2 * n);
    take_u(d.culvert_row_ptr, k->row_ptr, 2 * n + 1);
    take_u(d.culvert_cell_ptr, k->cell_ptr, (uint64_t)d.nc + 1);
    take_u(d.culvert_at, k->cell_barrel, 2 * n);
    take_d(d.culvert_invert, k->invert, 2 * n);
    take_d(d.culvert_along, k->along, 2 * n);
    take_d(d.culvert_row, k->row, 2 * n);
    take_d(d.culvert_flow, k->flow, 2 * n * k->columns);
    take_d(d.culvert_headwater, k->headwater, k->rows * k->columns);
    take_d(d.culvert_speed, k->velocity, k->rows * k->columns);
    take_d(d.culvert_closed, k->closed, 2 * n * FU_GPU_R25_CLOSED);
    take_d(d.culvert_sign, k->cell_sign, 2 * n);
    make_d(d.culvert_q, n);
    make_d(d.culvert_v, n);
    make_d(d.culvert_before_q, n);
    make_d(d.culvert_before_v, n);
    make_d(d.culvert_saved_q, n);
    make_d(d.culvert_saved_v, n);
    make_d(d.culvert_dt, 2);
    make_i(d.culvert_level, n);
    make_i(d.culvert_idle, n);
    make_i(d.culvert_still, 1);
    // The barrels count from here on, once everything they need is there.
    if (ok) {
        d.culvert_columns = (uint32_t)k->columns;
        d.n_culverts = (uint32_t)n;
        ok = launch(e, BodyCulvertRest{}, d.n_culverts, false) && sync(e);
        if (!ok) d.n_culverts = 0;
    }
    return ok || fail(e, "laying the culverts failed");
}

void release(Engine* e) {
    if (!e) return;
#if M2_CUDA
    if (e->on_device) {
        cudaSetDevice(e->device);
        for (auto& kv : e->graphs) cudaGraphExecDestroy(kv.second);
        if (e->stream) cudaStreamDestroy(e->stream);
        for (void* p : e->owned) cudaFree(p);
        if (e->h_flag) cudaFreeHost(e->h_flag);
        if (e->h_counts) cudaFreeHost(e->h_counts);
        if (e->h_dt) cudaFreeHost(e->h_dt);
        if (e->h_least) cudaFreeHost(e->h_least);
        if (e->h_num) cudaFreeHost(e->h_num);
        delete e;
        return;
    }
#endif
    for (void* p : e->owned) std::free(p);
    std::free(e->h_flag);
    std::free(e->h_counts);
    std::free(e->h_dt);
    std::free(e->h_least);
    std::free(e->h_num);
    delete e;
}

Engine* as_engine(void* p) { return (Engine*)p; }

bool on(Engine* e) {
    if (!e) return false;
#if M2_CUDA
    if (e->on_device) cudaSetDevice(e->device);
#endif
    return true;
}

}  // namespace fu_r25

extern "C" {

FU_R25_API int fu_gpu_r25_abi_version(void) { return FU_GPU_R25_ABI_VERSION; }

FU_R25_API int fu_gpu_r25_built_with_fmad(void) {
    // Every product that could be contracted goes through `D`, whose operators are the
    // round-to-nearest intrinsics; the build scripts also pass -fmad=false.
    return 0;
}

FU_R25_API void* fu_gpu_r25_create(const fu_gpu_r25_mesh* mesh, const fu_gpu_r25_config* config, int device, char* err,
                                   size_t err_len) {
    std::string why;
    fu_r25::Engine* e = fu_r25::make(mesh, config, device, &why);
    if (!e) fu_r25::write_err(why, err, err_len);
    return e;
}

FU_R25_API void fu_gpu_r25_destroy(void* engine) { fu_r25::release(fu_r25::as_engine(engine)); }

FU_R25_API const char* fu_gpu_r25_last_error(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    return e ? e->err.c_str() : "no engine";
}

FU_R25_API int fu_gpu_r25_on_device(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    return e && e->on_device ? 1 : 0;
}

FU_R25_API int fu_gpu_r25_device_name(void* engine, char* out, size_t len) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !out || len == 0) return 1;
#if M2_CUDA
    if (e->on_device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, e->device) != cudaSuccess) return 1;
        std::snprintf(out, len, "%s", prop.name);
        return 0;
    }
#endif
    std::snprintf(out, len, "host");
    return 0;
}

FU_R25_API int fu_gpu_r25_sync(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    return fu_r25::on(e) && fu_r25::sync(e) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free, uint64_t* device_total) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    if (engine_bytes) *engine_bytes = e->bytes;
    size_t free_b = 0, total_b = 0;
#if M2_CUDA
    if (e->on_device) cudaMemGetInfo(&free_b, &total_b);
#endif
    if (device_free) *device_free = (uint64_t)free_b;
    if (device_total) *device_total = (uint64_t)total_b;
    return 0;
}

FU_R25_API int fu_gpu_r25_set_culverts(void* engine, const fu_gpu_r25_culverts* culverts) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !culverts) return 1;
    return fu_r25::set_culverts(e, culverts) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_rest_culverts(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    bool ok = fu_r25::launch(e, fu_r25::BodyCulvertRest{}, e->d.n_culverts, false) && fu_r25::sync(e);
    if (!ok) fu_r25::fail(e, "setting the culverts at rest failed");
    return ok ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_read_culverts(void* engine, double* flow, double* velocity) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !flow || !velocity) return 1;
    fu_r25::Dev& d = e->d;
    bool ok = fu_r25::launch(e, fu_r25::BodyCulvertSave{}, d.n_culverts, false) &&
              fu_r25::get(e, flow, d.culvert_saved_q, d.n_culverts) && fu_r25::get(e, velocity, d.culvert_saved_v, d.n_culverts);
    if (!ok) fu_r25::fail(e, "reading the culverts failed");
    return ok ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_set_state(void* engine, const double* vol, const double* u) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !vol || !u) return 1;
    fu_r25::Dev& d = e->d;
    bool ok = fu_r25::put(e, d.vol, vol, d.nc) && fu_r25::put(e, d.u, u, d.nf) &&
              fu_r25::launch(e, fu_r25::BodyStageAll{}, d.nc, false) &&
              fu_r25::launch(e, fu_r25::BodyCulvertRest{}, d.n_culverts, false) && fu_r25::sync(e);
    if (!ok) fu_r25::fail(e, "setting the state failed");
    return ok ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_read_state(void* engine, double* vol, double* eta, double* u, double* q, double* ledger,
                                     uint64_t* refined) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    fu_r25::Dev& d = e->d;
    bool ok = true;
    if (vol) ok = ok && fu_r25::get(e, vol, d.vol, d.nc);
    if (eta) ok = ok && fu_r25::get(e, eta, d.eta, d.nc);
    if (u) ok = ok && fu_r25::get(e, u, d.u, d.nf);
    if (q) ok = ok && fu_r25::get(e, q, d.q, d.nf);
    if (ledger) ok = ok && fu_r25::get(e, ledger, d.ledger, 6);
    if (refined) *refined = e->refined;
    if (!ok) fu_r25::fail(e, "reading the state failed");
    return ok ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_clear_ledger(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    return fu_r25::forget(e) && fu_r25::zero(e, e->d.ledger, 6) && fu_r25::sync(e) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_enable_first_step_dry_rain(void* engine) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    e->d.first_step_dry_rain = 1;
    return 0;
}

FU_R25_API int fu_gpu_r25_set_scheme(void* engine, int global_step, const double* mixing) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    return fu_r25::set_scheme(e, global_step != 0, mixing) && fu_r25::forget(e) && fu_r25::sync(e) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_set_stage_lines(void* engine, uint64_t n_lines, uint64_t n_moved, const uint32_t* moved) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || (n_moved && !moved)) return 1;
    return fu_r25::set_stage_lines(e, n_lines, n_moved, moved) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_set_stages(void* engine, const double* last, const double* next) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || (e->d.n_lines && (!last || !next))) return 1;
    return fu_r25::set_stages(e, last, next) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_limits(void* engine, const double* source, const double* inflow_total, double* least) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || (e->d.n_sources && !source) || !least || (e->d.n_inflows && !inflow_total)) return 1;
    return fu_r25::limits(e, source, inflow_total, least) ? 0 : 1;
}

FU_R25_API int fu_gpu_r25_step(void* engine, double g, int again, int raining, const double* rain_mean, int* accepted) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !accepted) return 1;
    bool ok_step = false;
    if (!fu_r25::step(e, g, again != 0, raining != 0, rain_mean, &ok_step)) return 1;
    *accepted = ok_step ? 1 : 0;
    return 0;
}

FU_R25_API int fu_gpu_r25_read_rain_flow(void* engine, double* flow) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e) || !e->d.rain || !flow) return 1;
    if (fu_r25::get(e, flow, e->d.rain_flow, e->d.nc)) return 0;
    fu_r25::fail(e, "reading rain flows failed");
    return 1;
}

FU_R25_API int fu_gpu_r25_read_diag(void* engine, double* limit, uint8_t* level, uint8_t* face_level) {
    fu_r25::Engine* e = fu_r25::as_engine(engine);
    if (!fu_r25::on(e)) return 1;
    fu_r25::Dev& d = e->d;
    bool ok = true;
    if (limit) ok = ok && fu_r25::get(e, limit, d.limit, d.nc);
    auto narrow = [&](uint8_t* out, int32_t* src, uint32_t n) {
        if (!out) return;
        std::vector<int32_t> wide(n);
        ok = ok && fu_r25::get(e, wide.data(), src, n);
        if (ok)
            for (uint32_t i = 0; i < n; ++i) out[i] = (uint8_t)wide[i];
    };
    narrow(level, d.level, d.nc);
    narrow(face_level, d.face_level, d.nf);
    if (!ok) fu_r25::fail(e, "reading the diagnostics failed");
    return ok ? 0 : 1;
}

}  // extern "C"
