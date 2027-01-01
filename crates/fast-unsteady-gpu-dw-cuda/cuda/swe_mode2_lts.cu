// swe_mode2_lts.cu: Mode 2 swe-sx with local time steps on a CUDA device. C ABI fu_gpu_m2_lts_*.
//
// QUARANTINE. As swe_mode2_engine.cu: opt-in, non-parity physics, no Mode 1 header, a library of its
// own (fast_unsteady_gpu_mode2_lts).
//
// SAME BITS AS THE CPU ENGINE (crates/fast-unsteady-swe-mode2/src/lts_cpu.rs): the same operations in
// the same order through the uncontracted `D` type. A kernel writes only what belongs to its own cell
// or face; the one scatter (a donor writes its outflow faces) has one writer per face, because a
// face has one donor. What is reduced with atomics is a minimum or a count, so the order is no matter.
// When you change an expression here, change it in lts_cpu.rs too.
//
// HOW A PERIOD RUNS. `assign` gives every cell and face a level and sorts them into two lists, level
// by level and in mesh order inside a level (a count per block of 256, a prefix sum, a write: no
// atomic, the same list every time). What steps at base step m has a level up to ctz(m), which is a
// prefix of the list: every kernel is launched once per base step, however many levels are due.
// `run` queues all base steps of the period without a word from the host.
//
// Storms lie one behind the other in every state array and share the mesh; an element is named by
// storm * nc + cell (or storm * nf + face).

#define FU_M2_BUILD 1
#include "swe_mode2_lts.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "swe_mode2_math.h"
#include "mode2_device_scope.h"
#include "swe_mode2_structures.h"

#if M2_CUDA
#include <cub/cub.cuh>
#endif

namespace fu_m2_lts {
using namespace fu_m2_engine;

const int LEVELS = FU_GPU_M2_LTS_LEVELS;
constexpr double NO_LIMIT = 1.0e30;
const uint8_t IDLE = 255;
const uint32_t BLOCK = 256;

struct Plan {
    uint64_t t_us, us, span_us;
    double f_cfl;
    double dtl[LEVELS];
    int32_t active, reserved;
};

// Everything a kernel reads or writes.
struct Dev {
    uint32_t nc, nf, nimp, slots, storms, steps, m;
    int32_t advect, stepping, l_max, skip, judge;
    double gravity, film, front, guard_ratio, guard_jump;
    // the mesh
    uint32_t *ca, *cb, *ft_off, *ft_cnt, *cf_ptr, *cf_face, *ct_ptr;
    int32_t *imp_index, *bslot;
    float *ft_z, *ft_a, *ft_r, *ft_n, *ct_z, *ct_v;
    double *nx, *ny, *width, *inv_dist, *crest, *rax, *ray, *rbx, *rby, *beta_a, *beta_b, *ft_k, *surf, *bed;
    // per storm and cell
    double *vol, *eta, *slope, *uxy, *adv, *phi, *v1, *src, *limit, *limit0;
    uint8_t *ok, *lc, *l0, *l1, *work, *in_cluster;
    // per storm and face
    double *u, *qlag, *un, *q, *acc, *cond;
    uint8_t *lf, *busy;
    // per storm
    Plan* plan;
    double *e0, *e1, *gain;
    uint64_t *limited, *drd_cut, *least;
    uint64_t *n_ratio, *n_jump, *n_bad, *n_thin;
    // the state at the start of the period
    double *s_vol, *s_eta, *s_slope, *s_u, *s_qlag, *s_gain;
    // lists
    uint32_t *cells, *faces;
    uint8_t* code;
    // clusters
    uint32_t *cl_member, *cl_cell, *cl_hood, *cl_entry_ptr, *cl_entry;
    double *cl_share, *cl_limit, *cl_start, *cl_lift;
    // eddy viscosity: strain rate per storm and cell, nu A / d per storm and face, momentum per time
    // per storm and cell
    int32_t eddy;
    double longitudinal, transverse, smagorinsky;
    double *shear, *visc, *mix;
    // the faces from nf0 on, whose flow a law gives
    uint32_t nf0, nsp, links, series;
    uint32_t *sp_kind, *sp_point, *sp_piece_ptr, *sp_gate_ptr, *sp_gate_series;
    int32_t* sp_link;
    double *sp_root, *sp_x0, *sp_x1, *sp_piece, *sp_gate, *sp_links;
    // per storm: their flows and the gate openings at the two ends of the window
    double *sp_q0, *sp_q1, *sp_open0, *sp_open1;
    // per storm: how fast the flow of each special face follows its stages
    double* sp_follow;
    double* sp_breach;
    // staging of a gather
    uint32_t* idx;
    double* val;
};

struct At {
    uint32_t s, i;
};
M2_HD At split(const Dev& d, uint32_t g, uint32_t per) {
    if (d.storms == 1) return {0u, g};
    const uint32_t s = g / per;
    return {s, g - s * per};
}

M2_HD void count_one(uint64_t* where) {
#ifdef __CUDA_ARCH__
    atomicAdd(reinterpret_cast<unsigned long long*>(where), 1ull);
#else
    *where += 1;
#endif
}

M2_HD uint32_t other_cell(const Dev& d, uint32_t e) { return (e & 1u) == 0 ? d.cb[e >> 1] : d.ca[e >> 1]; }
// One-way flow out of a cell through entry e of its face list, and into it; q is the storm's.
M2_HD double out_of(const double* q, uint32_t e) {
    const double v = q[e >> 1];
    const double o = (e & 1u) == 0 ? v : -v;
    return o > 0.0 ? o : 0.0;
}
M2_HD double into(const double* q, uint32_t e) {
    const double v = q[e >> 1];
    const double i = (e & 1u) == 0 ? -v : v;
    return i > 0.0 ? i : 0.0;
}
// Whether cell c may count on the inflow from nb for its whole step.
M2_HD bool counted(const Dev& d, const uint8_t* lc, const uint8_t* ok, uint32_t nb, uint32_t c) {
    return d.imp_index[nb] >= 0 || (ok[nb] != 0 && lc[nb] >= lc[c]);
}

M2_HD void recon(const Dev& d, const double* u, uint32_t c, double* out) {
    D ux = 0.0, uy = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t e = d.cf_face[k], f = e >> 1;
        const D uf = u[f];
        if ((e & 1u) == 0) {
            ux = ux + D(d.rax[f]) * uf;
            uy = uy + D(d.ray[f]) * uf;
        } else {
            ux = ux + D(d.rbx[f]) * uf;
            uy = uy + D(d.rby[f]) * uf;
        }
    }
    out[0] = ux.v;
    out[1] = uy.v;
}

// ---------------------------------------------------------------------------------------------
// Kernels over the elements that are due: a body gets the element's name.
// ---------------------------------------------------------------------------------------------

// K2: momentum the last inflows carry into a cell, and that inflow.
struct BodyCarry {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        const double* qlag = d.qlag + (size_t)a.s * d.nf;
        const double* uxy = d.uxy + 2 * (size_t)a.s * d.nc;
        D fx = 0.0, fy = 0.0, qin = 0.0;
        for (uint32_t k = d.cf_ptr[a.i]; k < d.cf_ptr[a.i + 1]; ++k) {
            const uint32_t e = d.cf_face[k];
            const double ql = qlag[e >> 1];
            const D inflow = (e & 1u) == 0 ? -ql : ql;
            if (inflow > 0.0) {
                const uint32_t nb = other_cell(d, e);
                fx = fx + inflow * D(uxy[2 * (size_t)nb]);
                fy = fy + inflow * D(uxy[2 * (size_t)nb + 1]);
                qin = qin + inflow;
            }
        }
        double* out = d.adv + 3 * (size_t)g;
        out[0] = fx.v;
        out[1] = fy.v;
        out[2] = qin.v;
    }
};

// E1: size of the strain rate of a cell, from the mean velocities on its faces.
M2_HD double strain(const Dev& d, const double* uxy, uint32_t c) {
    D xx = 0.0, xy = 0.0, yx = 0.0, yy = 0.0;
    for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
        const uint32_t e = d.cf_face[k], f = e >> 1;
        if (f >= d.nf0) continue;
        const uint32_t nb = other_cell(d, e);
        const D half = (e & 1u) == 0 ? D(0.5) * D(d.width[f]) : D(-0.5) * D(d.width[f]);
        const D du = (D(uxy[2 * (size_t)nb]) - D(uxy[2 * (size_t)c])) * half;
        const D dv = (D(uxy[2 * (size_t)nb + 1]) - D(uxy[2 * (size_t)c + 1])) * half;
        const D nx = d.nx[f], ny = d.ny[f];
        xx = xx + du * nx;
        xy = xy + du * ny;
        yx = yx + dv * nx;
        yy = yy + dv * ny;
    }
    const D shear = xy + yx;
    return (dsqrt(D(2.0) * (xx * xx + yy * yy) + shear * shear) / D(d.surf[c])).v;
}
struct BodyStrain {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        (*this)(d, a.s, a.i);
    }
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t c) const {
        const size_t cb = (size_t)s * d.nc;
        d.shear[cb + c] = strain(d, d.uxy + 2 * cb, c);
    }
};

// E2: nu A / d of a face, the volume per time over which its two cells share momentum.
M2_HD double exchange_rate(const Dev& d, const double* vol, const double* eta, const double* uxy, const double* shear,
                           uint32_t f) {
    if (f >= d.nf0) return 0.0;
    const uint32_t a = d.ca[f], b = d.cb[f];
    const D film = d.film, sa = d.surf[a], sb = d.surf[b];
    if (!(D(vol[a]) > film * sa) || !(D(vol[b]) > film * sb)) return 0.0;
    const uint32_t lo = d.ft_off[f];
    const int n = (int)d.ft_cnt[f];
    const float *tz = d.ft_z + lo, *ta = d.ft_a + lo;
    const D width = d.width[f];
    const D zs = bed_limited(D(eta[a]), D(eta[b]), D(d.bed[a]), D(d.bed[b]), D(d.crest[f]));
    const Look p = m2_look(tz, ta, d.ft_k + lo, n, width, zs);
    const Fric fr = face_friction(tz, ta, d.ft_r + lo, d.ft_n + lo, n, zs, p);
    if (!(p.area > 0.0) || !(fr.rad > RMIN)) return 0.0;
    const D gr = d.gravity;
    const D depth = p.area / width;
    const double *ua = uxy + 2 * (size_t)a, *ub = uxy + 2 * (size_t)b;
    const D vx = D(0.5) * (D(ua[0]) + D(ub[0]));
    const D vy = D(0.5) * (D(ua[1]) + D(ub[1]));
    const D v2 = vx * vx + vy * vy;
    D nu = 0.0;
    if (v2 > 0.0) {
        const D along = vx * D(d.nx[f]) + vy * D(d.ny[f]);
        const D share = along * along / v2;
        const D mix = D(d.longitudinal) * share + D(d.transverse) * (D(1.0) - share);
        const D drag = dsqrt(gr * v2) * fr.nn / dsqrt(cbrt_det(fr.rad));
        nu = mix * depth * drag;
    }
    const D spin = D(0.5) * (sa * D(shear[a]) + sb * D(shear[b]));
    nu = nu + D(d.smagorinsky) * D(d.smagorinsky) * spin;
    const D inverse_distance = d.inv_dist[f];
    const D most = D(0.25) * dsqrt(gr * depth) / inverse_distance;
    if (!(nu < most)) nu = most;
    return (nu * p.area * inverse_distance).v;
}
struct BodyExchange {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nf);
        (*this)(d, a.s, a.i);
    }
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t f) const {
        const size_t cb = (size_t)s * d.nc;
        d.visc[(size_t)s * d.nf + f] = exchange_rate(d, d.vol + cb, d.eta + cb, d.uxy + 2 * cb, d.shear + cb, f);
    }
};

// E3: momentum per time a cell takes from its neighbours by eddies.
struct BodyMix {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        const double* visc = d.visc + (size_t)a.s * d.nf;
        const double* uxy = d.uxy + 2 * (size_t)a.s * d.nc;
        const double* own = uxy + 2 * (size_t)a.i;
        D fx = 0.0, fy = 0.0;
        for (uint32_t k = d.cf_ptr[a.i]; k < d.cf_ptr[a.i + 1]; ++k) {
            const uint32_t e = d.cf_face[k];
            const D rate = visc[e >> 1];
            if (rate > 0.0) {
                const double* there = uxy + 2 * (size_t)other_cell(d, e);
                fx = fx + rate * (D(there[0]) - D(own[0]));
                fy = fy + rate * (D(there[1]) - D(own[1]));
            }
        }
        double* out = d.mix + 2 * (size_t)g;
        out[0] = fx.v;
        out[1] = fy.v;
    }
};

// K3: velocity and flux of a face at the end of its step.
struct BodyDrive {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At at = split(d, g, d.nf);
        const uint32_t f = at.i, a = d.ca[f], b = d.cb[f];
        const size_t base = (size_t)at.s * d.nc;
        const D dt = d.plan[at.s].dtl[d.lf[g]];
        D unew = 0.0, q = 0.0;
        step(d, d.eta + base, d.vol + base, d.uxy + 2 * base, d.adv + 3 * base, d.eddy ? d.mix + 2 * base : nullptr,
             D(d.u[g]), dt, f, a, b, unew, q);
        d.un[g] = unew.v;
        d.q[g] = q.v;
        d.u[g] = unew.v;
        d.qlag[g] = q.v;
    }
    M2_HD static void step(const Dev& d, const double* eta, const double* vol, const double* uxy, const double* adv,
                           const double* mix, D u0, D dt, uint32_t f, uint32_t a, uint32_t b, D& unew, D& q) {
        const D ea = eta[a], eb = eta[b];
        const uint32_t lo = d.ft_off[f];
        const int n = (int)d.ft_cnt[f];
        const float *tz = d.ft_z + lo, *ta = d.ft_a + lo;
        const D zs = bed_limited(ea, eb, D(d.bed[a]), D(d.bed[b]), D(d.crest[f]));
        const Look p = m2_look(tz, ta, d.ft_k + lo, n, D(d.width[f]), zs);
        const D area = p.area;
        if (!(area > 0.0)) return;
        const Fric fr = face_friction(tz, ta, d.ft_r + lo, d.ft_n + lo, n, zs, p);
        const D rad = fr.rad, nn = fr.nn;
        if (!(rad > RMIN)) return;
        const D gr = d.gravity, nx = d.nx[f], ny = d.ny[f];
        const double *adva = adv + 3 * (size_t)a, *advb = adv + 3 * (size_t)b;
        D ustar = u0;
        if (d.advect) {
            const D beta_a = d.beta_a[f], beta_b = d.beta_b[f];
            const D ssum = beta_a * D(adva[2]) + beta_b * D(advb[2]);
            if (ssum > 0.0) {
                const D mass = beta_a * D(vol[a]) + beta_b * D(vol[b]);
                const D ga = D(adva[0]) * nx + D(adva[1]) * ny;
                const D gb = D(advb[0]) * nx + D(advb[1]) * ny;
                const D gsum = beta_a * ga + beta_b * gb;
                const D lam = dt * ssum;
                ustar = lam >= mass ? gsum / ssum : u0 + (dt * gsum - lam * u0) / mass;
            }
        }
        if (mix) {
            const D beta_a = d.beta_a[f], beta_b = d.beta_b[f];
            const D mass = beta_a * D(vol[a]) + beta_b * D(vol[b]);
            if (mass > 0.0) {
                const D ga = D(mix[2 * (size_t)a]) * nx + D(mix[2 * (size_t)a + 1]) * ny;
                const D gb = D(mix[2 * (size_t)b]) * nx + D(mix[2 * (size_t)b + 1]) * ny;
                ustar = ustar + dt * (beta_a * ga + beta_b * gb) / mass;
            }
        }
        const D head = eb - ea;
        const D r = ustar - gr * dt * head * D(d.inv_dist[f]);
        D gam = 1.0;
        if (nn > 0.0) {
            const D r43 = rad * cbrt_det(rad);
            const D kf = gr * nn * nn * dt / r43;
            const D ar = r < 0.0 ? -r : r;
            D sp = (ar + ar) / (D(1.0) + dsqrt(D(1.0) + D(4.0) * kf * ar));
            const double *uxa = uxy + 2 * (size_t)a, *uxb = uxy + 2 * (size_t)b;
            const D utx = D(0.5) * (D(uxa[0]) + D(uxb[0]));
            const D uty = D(0.5) * (D(uxa[1]) + D(uxb[1]));
            const D ut = uty * nx - utx * ny;
            const D ut2 = ut * ut;
            if (ut2 > 0.0) {
                for (int it = 0; it < 2; ++it) {
                    const D sq = dsqrt(sp * sp + ut2);
                    const D fval = sp * (D(1.0) + kf * sq) - ar;
                    const D dfv = D(1.0) + kf * sq + kf * sp * sp / sq;
                    const D nsp = sp - fval / dfv;
                    sp = nsp > 0.0 ? nsp : D(0.0);
                }
            }
            gam = D(1.0) / (D(1.0) + kf * dsqrt(sp * sp + ut2));
        }
        unew = r * gam;
        q = area * unew;
    }
};

// S1: flow and velocity of a face a law drives (structures.rs, given in lts_cpu.rs). Runs over all of
// them, storm by storm; one whose step does not start now is left alone.
struct Area {
    D area, carry;
};
// Flow area of a special face at the stage of its inner cell, and its conveyance.
M2_HD Area inner_section(const Dev& d, uint32_t f, D eta) {
    const uint32_t lo = d.ft_off[f];
    const int n = (int)d.ft_cnt[f];
    const float *tz = d.ft_z + lo, *ta = d.ft_a + lo;
    const D z = high(eta, d.crest[f]);
    const Look p = m2_look(tz, ta, d.ft_k + lo, n, D(d.width[f]), z);
    if (!(p.area > 0.0)) return {D(0.0), D(0.0)};
    const Fric fr = face_friction(tz, ta, d.ft_r + lo, d.ft_n + lo, n, z, p);
    if (!(fr.rad > RMIN) || !(fr.nn > 0.0)) return {p.area, D(0.0)};
    const D c = cbrt_det(fr.rad);
    return {p.area, p.area * (c * c) / fr.nn};
}
struct BodySpecial {
    int32_t top;
    // The tail water at one end of a link face.
    M2_HD static D point(const Dev& d, const double* eta, const double* vol, uint32_t p, uint32_t b, D own) {
        if (p == NO_FACE || !(vol[b] > 0.0)) return own;
        const uint32_t pa = d.ca[p], pb = d.cb[p];
        const bool a_high = eta[pa] >= eta[pb];
        if (!(vol[a_high ? pa : pb] > 0.0)) return own;
        const D crest = d.crest[p];
        D z = bed_limited(D(eta[pa]), D(eta[pb]), D(d.bed[pa]), D(d.bed[pb]), crest);
        z = high(z, eta[a_high ? pb : pa]);
        return z > crest ? z : own;
    }
    // Flow from the storage area into the 2D area through link face k.
    M2_HD static Drawn link_flow(const Dev& d, uint32_t s, uint32_t k, D share) {
        const double *eta = d.eta + (size_t)s * d.nc, *vol = d.vol + (size_t)s * d.nc;
        const double *open0 = d.sp_open0 + (size_t)s * d.series, *open1 = d.sp_open1 + (size_t)s * d.series;
        const uint32_t f = d.nf0 + k, a = d.ca[f], b = d.cb[f];
        const D g = d.gravity, pool = eta[a];
        const D own = !(vol[b] > 0.0) && eta[b] > pool.v ? pool : D(eta[b]);
        const D end0 = point(d, eta, vol, d.sp_point[2 * k], b, own), end1 = point(d, eta, vol, d.sp_point[2 * k + 1], b, own);
        const D x0 = d.sp_x0[k], x1 = d.sp_x1[k];
        const D mid = D(0.5) * (x0 + x1);
        const double* link = d.sp_links + (size_t)LINK_VALUES * (uint32_t)d.sp_link[k];
        const double* o = d.sp_breach + (size_t)BREACH_VALUES * (uint32_t)d.sp_link[k];
        Drawn all = {D(0.0), D(0.0)};
        for (uint32_t j = d.sp_gate_ptr[k]; j < d.sp_gate_ptr[k + 1]; ++j) {
            const uint32_t i = d.sp_gate_series[j];
            const D opened = D(open0[i]) + share * (D(open1[i]) - D(open0[i]));
            all.add(gate_flow(g, d.sp_gate + (size_t)GATE_VALUES * j, opened, pool, own), pool, own);
        }
        // The stretch an open breach has taken out of the crest.
        D cut0 = 0.0, cut1 = 0.0;
        if (o[0] > 1.5) {
            const D depth = high(link[6], o[2]) - D(o[2]);
            const D reach_left = D(0.5) * D(o[1]) + D(o[3]) * depth;
            const D reach_right = D(0.5) * D(o[1]) + D(o[4]) * depth;
            cut0 = D(link[3]) - reach_left;
            cut1 = D(link[3]) + reach_right;
        }
        for (uint32_t j = d.sp_piece_ptr[k]; j < d.sp_piece_ptr[k + 1]; ++j) {
            const double* p = d.sp_piece + (size_t)PIECE_VALUES * j;
            const D from = p[0], to = p[1];
            const D mean = D(0.5) * (from + to);
            const D tail = p[3] < 0.5 ? end0 + (mean - x0) * (own - end0) / (mid - x0)
                                      : own + (mean - mid) * (end1 - own) / (x1 - mid);
            const D gone = high(low(to, cut1) - high(from, cut0), 0.0);
            const D length = to - from - gone;
            if (length > 0.0) all.add(crest_flow(link, p[2], length, pool, tail), pool, tail);
        }
        if (o[0] > 1.5) {
            const Drawn left = open_flow(link, o, pool, x0, end0, mid, own);
            const Drawn right = open_flow(link, o, pool, mid, own, x1, end1);
            all.q = all.q + left.q;
            all.rate = all.rate + left.rate;
            all.q = all.q + right.q;
            all.rate = all.rate + right.rate;
        } else if (o[0] > 0.5 && x0 <= link[3] && D(link[3]) < x1) {
            const D tail = end0 + (D(link[3]) - x0) * (end1 - end0) / (x1 - x0);
            all.add(pipe_flow(g, link, o, pool, tail), pool, tail);
        }
        return all;
    }
    M2_HD void operator()(const Dev& d, uint32_t n) const {
        const At at = split(d, n, d.nsp);
        const uint32_t k = at.i, f = d.nf0 + k, kind = d.sp_kind[k];
        const Plan& plan = d.plan[at.s];
        const size_t g = (size_t)at.s * d.nf + f;
        const uint32_t l = d.lf[g];
        if (kind == KIND_STAGE || !plan.active || (int32_t)l > top) return;
        const uint64_t num = 2 * (plan.t_us * d.steps + (uint64_t)d.m * plan.us) + (plan.us << l);
        const uint64_t den = 2 * plan.span_us * d.steps;
        const D share = den == 0 ? D(1.0) : D((double)num) / D((double)den);
        const Area in = inner_section(d, f, D(d.eta[(size_t)at.s * d.nc + d.cb[f]]));
        D q = 0.0, rate = 0.0;
        if (kind == KIND_FLOW) {
            const size_t i = (size_t)at.s * d.nsp + k;
            q = D(d.sp_q0[i]) + share * (D(d.sp_q1[i]) - D(d.sp_q0[i]));
        } else if (kind == KIND_SLOPE) {
            q = -(in.carry * D(d.sp_root[k]));
        } else {
            const Drawn all = link_flow(d, at.s, k, share);
            q = all.q;
            rate = all.rate;
        }
        const D u = face_velocity(D(d.gravity), D(d.width[f]), in.area, q);
        d.un[g] = u.v;
        d.q[g] = q.v;
        d.u[g] = u.v;
        d.qlag[g] = q.v;
        d.sp_follow[(size_t)at.s * d.nsp + k] = rate.v;
    }
};
// S2: what such a face adds to the step limits. It is always at work.
struct BodyOpenSpecial {
    M2_HD void operator()(const Dev& d, uint32_t n) const {
        const At at = split(d, n, d.nsp);
        const uint32_t f = d.nf0 + at.i, kind = d.sp_kind[at.i];
        if (kind == KIND_STAGE || !d.plan[at.s].active) return;
        const size_t cb = (size_t)at.s * d.nc, g = (size_t)at.s * d.nf + f;
        const D q = d.qlag[g], eb = d.eta[cb + d.cb[f]];
        D c = inner_section(d, f, eb).area * D(d.inv_dist[f]);
        if (kind == KIND_LINK) {
            const D rate = d.sp_follow[(size_t)at.s * d.nsp + at.i];
            c = c + D(8.0) * (rate * rate) / (D(d.gravity) * D(d.slope[cb + d.cb[f]]));
        }
        d.cond[2 * g] = c.v;
        d.cond[2 * g + 1] = q.v;
        d.busy[g] = 1;
    }
};

// K5: can a cell afford all its outflows from what it holds?
struct BodyAfford {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        if (d.imp_index[a.i] >= 0) {
            d.ok[g] = 1;
            return;
        }
        const double* q = d.q + (size_t)a.s * d.nf;
        const uint32_t lo = d.cf_ptr[a.i];
        const int n = (int)(d.cf_ptr[a.i + 1] - lo);
        const auto out = [&](int k) -> double { return out_of(q, d.cf_face[lo + k]); };
        const double all = fu_donor::drawn(n, out, 1.0, d.plan[a.s].dtl[d.lc[g]]);
        d.ok[g] = all <= d.vol[g] ? 1 : 0;
    }
};

// K6: the gains that are certain over the cell's own step, the donor factor, and what a donor with a
// share below one, or with shorter steps than the cell it feeds, writes on its outflow faces.
struct BodyShare {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        const uint32_t c = a.i;
        if (d.imp_index[c] >= 0) {
            d.v1[g] = d.vol[g];
            d.phi[g] = 1.0;
            return;
        }
        const size_t fb = (size_t)a.s * d.nf, cb = (size_t)a.s * d.nc;
        const double* q = d.q + fb;
        const uint8_t *lc = d.lc + cb, *ok = d.ok + cb;
        const double dt = d.plan[a.s].dtl[lc[c]];
        const uint32_t lo = d.cf_ptr[c];
        const int n = (int)(d.cf_ptr[c + 1] - lo);
        const auto zero = [](int) -> double { return 0.0; };
        const auto one = [](int) -> double { return 1.0; };
        const auto certain = [&](int k) -> double {
            if (k == 0) return d.src[g];
            const uint32_t e = d.cf_face[lo + k - 1];
            const double inflow = into(q, e);
            return inflow > 0.0 && counted(d, lc, ok, other_cell(d, e), c) ? inflow : 0.0;
        };
        const auto out = [&](int k) -> double { return out_of(q, d.cf_face[lo + k]); };
        const double v1 = fu_donor::new_volume(d.vol[g], 1.0, n + 1, zero, one, certain, one, dt);
        const double phi = fu_donor::donor_factor(v1, n, out, dt);
        const double was = d.phi[g];
        d.v1[g] = v1;
        d.phi[g] = phi;
        if (phi < 1.0) count_one(d.limited + a.s);
        for (int k = 0; k < n; ++k) {
            const uint32_t e = d.cf_face[lo + k];
            const double o = out_of(q, e);
            if (!(o > 0.0)) continue;
            const size_t f = fb + (e >> 1);
            if (phi < 1.0 || was < 1.0) {
                d.u[f] = (D(phi) * D(d.un[f])).v;
                d.qlag[f] = (D(phi) * D(d.q[f])).v;
            }
            const uint8_t to = lc[other_cell(d, e)];
            if (to > lc[c]) {
                const double moved = fu_donor::exchange(o, phi, dt);
                const bool first = (d.m & ((1u << to) - 1u)) == 0;
                d.acc[f] = first ? moved : (D(d.acc[f]) + D(moved)).v;
            }
        }
    }
};

// K7 and K1: volume, stage and velocity vector of a cell at the end of its step (d.m is that base step).
struct BodyClose {
    M2_HD void operator()(const Dev& d, uint32_t g) const {
        const At a = split(d, g, d.nc);
        const uint32_t c = a.i;
        const Plan& p = d.plan[a.s];
        const size_t fb = (size_t)a.s * d.nf, cb = (size_t)a.s * d.nc;
        const uint32_t t0 = d.ct_ptr[c];
        const int rows = (int)(d.ct_ptr[c + 1] - t0);
        const float *tz = d.ct_z + t0, *tv = d.ct_v + t0;
        const int32_t ii = d.imp_index[c];
        if (ii >= 0) {
            const size_t k = (size_t)a.s * d.nimp + (size_t)ii;
            const uint64_t num = p.t_us * d.steps + (uint64_t)d.m * p.us, den = p.span_us * d.steps;
            const D e0 = d.e0[k], e1 = d.e1[k];
            const D eta = num >= den ? e1 : e0 + D((double)num) / D((double)den) * (e1 - e0);
            const Fwd w = cell_forward(tz, tv, rows, D(d.surf[c]), eta);
            d.vol[g] = w.vol.v;
            d.eta[g] = eta.v;
            d.slope[g] = w.slope.v;
        } else {
            const double* q = d.q + fb;
            const double* phis = d.phi + cb;
            const uint8_t *lc = d.lc + cb, *ok = d.ok + cb;
            const double dt = p.dtl[lc[c]];
            const uint32_t lo = d.cf_ptr[c];
            const int n = (int)(d.cf_ptr[c + 1] - lo);
            const auto out = [&](int k) -> double { return out_of(q, d.cf_face[lo + k]); };
            const auto one = [](int) -> double { return 1.0; };
            const auto rest = [&](int k) -> double {
                const uint32_t e = d.cf_face[lo + k];
                const double inflow = into(q, e);
                if (!(inflow > 0.0)) return 0.0;
                const uint32_t nb = other_cell(d, e);
                return counted(d, lc, ok, nb, c) || lc[nb] < lc[c] ? 0.0 : inflow;
            };
            const auto theirs = [&](int k) -> double { return phis[other_cell(d, d.cf_face[lo + k])]; };
            D vnew = fu_donor::new_volume(d.v1[g], phis[c], n, out, one, rest, theirs, dt);
            // What donors on shorter steps let go while this cell held still.
            for (int k = 0; k < n; ++k) {
                const uint32_t e = d.cf_face[lo + k];
                if (into(q, e) > 0.0) {
                    const uint32_t nb = other_cell(d, e);
                    if (d.imp_index[nb] < 0 && lc[nb] < lc[c]) vnew = vnew + D(d.acc[fb + (e >> 1)]);
                }
            }
            const int32_t slot = d.bslot[c];
            if (slot >= 0) {
                D gain = 0.0;
                for (int k = 0; k < n; ++k) {
                    const uint32_t e = d.cf_face[lo + k];
                    if (d.imp_index[other_cell(d, e)] >= 0) {
                        gain = gain + D(fu_donor::exchange(into(q, e), 1.0, dt));
                        gain = gain + D(-fu_donor::exchange(out_of(q, e), phis[c], dt));
                    }
                }
                // The sum as rounded, and what it lost (lts.rs, Exact::add).
                double* w = d.gain + 2 * ((size_t)a.s * d.slots + (size_t)slot);
                const D sum = w[0], t = sum + gain;
                const D size = sum < 0.0 ? -sum : sum, more = gain < 0.0 ? -gain : gain;
                w[1] = (D(w[1]) + (size >= more ? (sum - t) + gain : (gain - t) + sum)).v;
                w[0] = t.v;
            }
            if (vnew.v != d.vol[g]) {
                const Inv inv = cell_inverse(tz, tv, rows, D(d.surf[c]), vnew);
                d.vol[g] = vnew.v;
                d.eta[g] = inv.eta.v;
                d.slope[g] = inv.slope.v;
            }
        }
        recon(d, d.u + fb, c, d.uxy + 2 * (size_t)g);
    }
};

// Delta redistribution of cluster k (drd.rs, spread).
struct BodySpread {
    int32_t top;
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const uint32_t m0 = d.cl_member[k], m1 = d.cl_member[k + 1];
        if ((int32_t)d.lc[d.cl_cell[m0]] > top) return;
        for (uint32_t i = m0; i < m1; ++i) d.cl_lift[i] = 0.0;
        for (uint32_t h = d.cl_hood[k]; h < d.cl_hood[k + 1]; ++h) {
            D store = 0.0, dv = 0.0;
            for (uint32_t j = d.cl_entry_ptr[h]; j < d.cl_entry_ptr[h + 1]; ++j) {
                const uint32_t i = d.cl_entry[j];
                store = store + D(d.cl_start[2 * i + 1]) * D(d.cl_share[i]);
                dv = dv + D(d.cl_share[i]) * (D(d.vol[d.cl_cell[i]]) - D(d.cl_start[2 * i]));
            }
            const D rise = dv / store;
            for (uint32_t j = d.cl_entry_ptr[h]; j < d.cl_entry_ptr[h + 1]; ++j) {
                const uint32_t i = d.cl_entry[j];
                d.cl_lift[i] = (D(d.cl_lift[i]) + rise).v;
            }
        }
        const auto fresh = [&](uint32_t i) -> D {
            return D(d.cl_start[2 * i]) + D(d.cl_start[2 * i + 1]) * (D(d.cl_share[i]) * D(d.cl_lift[i]));
        };
        D part = 1.0;
        for (uint32_t i = m0; i < m1; ++i) {
            const D n = fresh(i), raw = d.vol[d.cl_cell[i]];
            if (n < 0.0) {
                const D p = raw / (raw - n) * D(fu_donor::SHAVE);
                if (p < part) part = p;
            }
        }
        const bool cut = part < 1.0;
        if (cut) {
            count_one(d.drd_cut);
            for (uint32_t i = m0; i < m1; ++i) {
                const D raw = d.vol[d.cl_cell[i]];
                if (raw + part * (fresh(i) - raw) < 0.0) part = 0.0;
            }
        }
        for (uint32_t i = m0; i < m1; ++i) {
            const uint32_t c = d.cl_cell[i];
            const D raw = d.vol[c];
            const D v = cut ? raw + part * (fresh(i) - raw) : fresh(i);
            if (v.v != raw.v) {
                const uint32_t t0 = d.ct_ptr[c];
                const Inv inv =
                    cell_inverse(d.ct_z + t0, d.ct_v + t0, (int)(d.ct_ptr[c + 1] - t0), D(d.surf[c]), v);
                d.vol[c] = v.v;
                d.eta[c] = inv.eta.v;
                d.slope[c] = inv.slope.v;
            }
        }
        for (uint32_t i = m0; i < m1; ++i) {
            d.cl_start[2 * i] = d.vol[d.cl_cell[i]];
            d.cl_start[2 * i + 1] = d.slope[d.cl_cell[i]];
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Kernels over whole storms: a body gets the storm and the cell or face. Storms that sit out
// (plan.active == 0, set from the mask of the call) are left alone.
// ---------------------------------------------------------------------------------------------
struct BodyReconAll {
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t c) const {
        recon(d, d.u + (size_t)s * d.nf, c, d.uxy + 2 * ((size_t)s * d.nc + c));
    }
};

// The open area of a face as the stages stand, and whether it does anything.
struct BodyOpen {
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t f) const {
        const double* eta = d.eta + (size_t)s * d.nc;
        const uint32_t a = d.ca[f], b = d.cb[f], lo = d.ft_off[f];
        const D zs = bed_limited(D(eta[a]), D(eta[b]), D(d.bed[a]), D(d.bed[b]), D(d.crest[f]));
        const D area = m2_look(d.ft_z + lo, d.ft_a + lo, d.ft_k + lo, (int)d.ft_cnt[f], D(d.width[f]), zs).area;
        const size_t g = (size_t)s * d.nf + f;
        const D k = area * D(d.inv_dist[f]);
        d.cond[2 * g] = k.v;
        d.cond[2 * g + 1] = (area * D(d.u[g])).v;
        d.busy[g] = k > 0.0 || d.u[g] != 0.0 || d.qlag[g] != 0.0 ? 1 : 0;
    }
};

// The step limit of a cell, and with d.judge the grade of the step it just took. Returns the limit;
// bits: 1 stepped past it, 2 stage jumped, 4 bad volume.
struct BodyLimit {
    M2_HD double operator()(const Dev& d, uint32_t s, uint32_t c, uint32_t& bits) const {
        const size_t g = (size_t)s * d.nc + c;
        const double* cond = d.cond + 2 * (size_t)s * d.nf;
        const uint8_t* busy = d.busy + (size_t)s * d.nf;
        const uint32_t lo = d.cf_ptr[c], hi = d.cf_ptr[c + 1];
        const double vol = d.vol[g];
        const double* visc = d.eddy ? d.visc + (size_t)s * d.nf : nullptr;
        D sum = 0.0, out = 0.0, mix = 0.0;
        uint8_t at_work = 0;
        for (uint32_t k = lo; k < hi; ++k) {
            const uint32_t e = d.cf_face[k], f = e >> 1;
            if (visc) mix = mix + D(visc[f]);
            at_work |= busy[f];
            sum = sum + D(cond[2 * (size_t)f]);
            const double au = cond[2 * (size_t)f + 1];
            const D o = (e & 1u) == 0 ? au : -au;
            if (o > 0.0) out = out + o;
        }
        d.work[g] = at_work;
        const bool imposed = d.imp_index[c] >= 0;
        double limit = NO_LIMIT;
        if (!imposed) {
            const D slope = d.slope[g];
            D rate = dsqrt(D(d.gravity) * sum / (slope + slope));
            // Match DRY_FILM_FRACTION in Rust: residual volume after drainage must not
            // let outflow or viscosity on a still-open face collapse the base step.
            if (D(vol) > D(1.0e-6) * slope * D(d.film)) {
                rate = rate + out / (D(vol) + slope * D(d.film));
                if (visc) rate = rate + (mix + mix) / (D(vol) + slope * D(d.film));
            }
            if (rate > 0.0) limit = (D(1.0) / rate).v;
        }
        d.limit[g] = limit;
        bits = 0;
        if (d.judge && !imposed) {
            if (!(vol >= 0.0 && vol < NO_LIMIT)) {
                bits = 4;
            } else {
                const D used = d.plan[s].dtl[d.lc[g]];
                if (d.guard_ratio > 0.0 && used > D(d.guard_ratio) * D(limit) && !d.in_cluster[g])
                    bits |= D(vol) > D(d.film) * D(d.surf[c]) ? 1 : 8;
                if (d.guard_jump > 0.0) {
                    const double* before = d.s_eta + (size_t)s * d.nc;
                    double top = before[c];
                    for (uint32_t k = lo; k < hi; ++k) {
                        const double n = before[other_cell(d, d.cf_face[k])];
                        if (top < n) top = n;
                    }
                    if (D(d.eta[g]) > D(top) + D(d.guard_jump)) bits |= 2;
                }
            }
        }
        return limit < NO_LIMIT ? limit : NO_LIMIT;
    }
};

struct BodyTighten {
    M2_HD double operator()(const Dev& d, uint32_t s, uint32_t c, uint32_t& bits) const {
        const size_t g = (size_t)s * d.nc + c;
        bits = 0;
        if (d.limit[g] < d.limit0[g]) d.limit0[g] = d.limit[g];
        const double l = d.limit0[g];
        return l < NO_LIMIT ? l : NO_LIMIT;
    }
};

// L0, and the level a cell of a front spreads around it.
struct BodyLevel {
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t c) const {
        const size_t cb = (size_t)s * d.nc, g = cb + c;
        const uint8_t top = (uint8_t)d.l_max;
        uint8_t l = 0;
        if (d.stepping == 1) {
            l = d.work[g] != 0 || d.vol[g] > 0.0 ? 0 : top;
        } else if (d.stepping == 2) {
            const D lim = D(d.plan[s].f_cfl) * D(d.limit0[g]);
            while (l < top && lim >= D(d.plan[s].dtl[l + 1])) ++l;
        }
        d.l0[g] = l;
        d.l1[g] = l < top && leads(d, s, c) ? l : top;
    }
    M2_HD static bool leads(const Dev& d, uint32_t s, uint32_t c) {
        if (!(d.front > 0.0)) return true;
        const double* eta = d.eta + (size_t)s * d.nc;
        const double* cond = d.cond + 2 * (size_t)s * d.nf;
        const D own = D(eta[c]) - D(d.bed[c]);
        for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
            const uint32_t e = d.cf_face[k];
            if (e >> 1 >= d.nf0 || !(cond[2 * (size_t)(e >> 1)] > 0.0)) continue;
            const uint32_t nb = other_cell(d, e);
            const D there = D(eta[nb]) - D(d.bed[nb]);
            const D over = D(eta[c]) - D(d.bed[nb]);
            const D comes = over < own ? over : own;
            if (comes > D(d.film) && comes > there + D(d.front) * there) return true;
        }
        return false;
    }
};

// to[c] = min over c and its neighbours of from (and also, if given).
struct BodyAround {
    const uint8_t *from, *also;
    uint8_t* to;
    M2_HD uint8_t at(size_t g) const {
        const uint8_t a = from[g];
        if (!also) return a;
        const uint8_t b = also[g];
        return b < a ? b : a;
    }
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t c) const {
        const size_t cb = (size_t)s * d.nc;
        uint8_t l = at(cb + c);
        for (uint32_t k = d.cf_ptr[c]; k < d.cf_ptr[c + 1]; ++k) {
            const uint8_t n = at(cb + other_cell(d, d.cf_face[k]));
            if (n < l) l = n;
        }
        to[cb + c] = l;
    }
};

// The level of a face from those of its cells, and its place in the list (IDLE: none).
struct BodyFaceLevel {
    const uint8_t *from, *also;
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t f) const {
        const size_t cb = (size_t)s * d.nc, g = (size_t)s * d.nf + f;
        const BodyAround r = {from, also, nullptr};
        const uint8_t a = r.at(cb + d.ca[f]), b = r.at(cb + d.cb[f]);
        const uint8_t l = b < a ? b : a;
        d.lf[g] = l;
        if (d.skip && l == (uint8_t)d.l_max && d.busy[g] == 0) {
            d.un[g] = 0.0;
            d.q[g] = 0.0;
            d.code[g] = IDLE;
        } else {
            d.code[g] = l;
        }
    }
};
struct BodyCellCode {
    M2_HD void operator()(const Dev& d, uint32_t s, uint32_t c) const {
        const size_t g = (size_t)s * d.nc + c;
        const uint8_t l = d.lc[g];
        if (d.skip && l == (uint8_t)d.l_max && d.imp_index[c] < 0 && !(d.src[g] > 0.0) && d.work[g] == 0) {
            d.ok[g] = 1;
            d.phi[g] = 1.0;
            d.code[g] = IDLE;
        } else {
            d.code[g] = l;
        }
    }
};

// Kernels over small lists (one storm).
struct BodyClusterLevel {
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const uint32_t m0 = d.cl_member[k], m1 = d.cl_member[k + 1];
        uint8_t l = IDLE;
        for (uint32_t i = m0; i < m1; ++i)
            if (d.lc[d.cl_cell[i]] < l) l = d.lc[d.cl_cell[i]];
        for (uint32_t i = m0; i < m1; ++i) {
            const uint32_t c = d.cl_cell[i];
            d.lc[c] = l;
            d.cl_start[2 * i] = d.vol[c];
            d.cl_start[2 * i + 1] = d.slope[c];
        }
    }
};
struct BodyMember {
    uint8_t in;
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        d.in_cluster[d.cl_cell[i]] = in;
        if (in) d.limit0[d.cl_cell[i]] = d.cl_limit[i];
    }
};
struct BodyPeek {
    size_t base;
    bool faces;
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const size_t g = base + d.idx[k];
        d.val[2 * (size_t)k] = faces ? d.cond[2 * g] : d.vol[g];
        d.val[2 * (size_t)k + 1] = faces ? d.cond[2 * g + 1] : d.slope[g];
    }
};

// ---------------------------------------------------------------------------------------------
// Launchers.
// ---------------------------------------------------------------------------------------------
#if M2_CUDA
template <class Body>
__global__ void k_list(Dev d, const uint32_t* list, uint32_t n, Body body) {
    const uint32_t i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) body(d, list[i]);
}
template <class Body>
__global__ void k_few(Dev d, uint32_t n, Body body) {
    const uint32_t i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) body(d, i);
}
template <class Body>
__global__ void k_all(Dev d, uint32_t per, uint32_t blocks, Body body) {
    const uint32_t s = blockIdx.x / blocks;
    if (!d.plan[s].active) return;
    const uint32_t i = (blockIdx.x - s * blocks) * BLOCK + threadIdx.x;
    if (i < per) body(d, s, i);
}
// Each block reduces its own cells, then one atomic each for the minimum and the counts. Positive
// doubles are ordered as their bits are.
template <class Body>
__global__ void k_least(Dev d, uint32_t per, uint32_t blocks, Body body) {
    __shared__ double sh[BLOCK];
    __shared__ uint32_t n0[BLOCK / 32], n1[BLOCK / 32], n2[BLOCK / 32], n3[BLOCK / 32];
    const uint32_t s = blockIdx.x / blocks;
    if (!d.plan[s].active) return;
    const uint32_t t = threadIdx.x, i = (blockIdx.x - s * blocks) * BLOCK + t;
    uint32_t bits = 0;
    sh[t] = i < per ? body(d, s, i, bits) : NO_LIMIT;
    const uint32_t w = t / 32;
    const uint32_t b0 = __popc(__ballot_sync(0xffffffffu, bits & 1u)), b1 = __popc(__ballot_sync(0xffffffffu, bits & 2u)),
                   b2 = __popc(__ballot_sync(0xffffffffu, bits & 4u)), b3 = __popc(__ballot_sync(0xffffffffu, bits & 8u));
    if (t % 32 == 0) {
        n0[w] = b0;
        n1[w] = b1;
        n2[w] = b2;
        n3[w] = b3;
    }
    __syncthreads();
    for (uint32_t h = BLOCK / 2; h > 0; h >>= 1) {
        if (t < h && sh[t + h] < sh[t]) sh[t] = sh[t + h];
        __syncthreads();
    }
    if (t == 0) {
        uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (uint32_t k = 0; k < BLOCK / 32; ++k) {
            c0 += n0[k];
            c1 += n1[k];
            c2 += n2[k];
            c3 += n3[k];
        }
        atomicMin(reinterpret_cast<unsigned long long*>(d.least + s), (unsigned long long)m2_bits(sh[0]));
        if (c0) atomicAdd(reinterpret_cast<unsigned long long*>(d.n_ratio + s), (unsigned long long)c0);
        if (c1) atomicAdd(reinterpret_cast<unsigned long long*>(d.n_jump + s), (unsigned long long)c1);
        if (c2) atomicAdd(reinterpret_cast<unsigned long long*>(d.n_bad + s), (unsigned long long)c2);
        if (c3) atomicAdd(reinterpret_cast<unsigned long long*>(d.n_thin + s), (unsigned long long)c3);
    }
}

// How many elements of each level a block holds: count[level * all_blocks + block].
__global__ void k_tally(const uint8_t* code, uint32_t per, uint32_t blocks, uint32_t all, uint32_t* count) {
    __shared__ uint32_t sh[BLOCK / 32][LEVELS];
    const uint32_t s = blockIdx.x / blocks, t = threadIdx.x, i = (blockIdx.x - s * blocks) * BLOCK + t;
    const uint32_t l = i < per ? code[(size_t)s * per + i] : IDLE;
    for (uint32_t k = 0; k < (uint32_t)LEVELS; ++k) {
        const uint32_t n = __popc(__ballot_sync(0xffffffffu, l == k));
        if (t % 32 == 0) sh[t / 32][k] = n;
    }
    __syncthreads();
    if (t < (uint32_t)LEVELS) {
        uint32_t n = 0;
        for (uint32_t w = 0; w < BLOCK / 32; ++w) n += sh[w][t];
        count[(size_t)t * all + blockIdx.x] = n;
    }
}
// Writes every element behind the ones of its level in the blocks and lanes before it.
__global__ void k_place(const uint8_t* code, uint32_t per, uint32_t blocks, uint32_t all, const uint32_t* first,
                        uint32_t* list) {
    __shared__ uint32_t sh[BLOCK / 32][LEVELS];
    const uint32_t s = blockIdx.x / blocks, t = threadIdx.x, i = (blockIdx.x - s * blocks) * BLOCK + t;
    const uint32_t g = s * per + i, l = i < per ? code[g] : IDLE;
    uint32_t before = 0;
    for (uint32_t k = 0; k < (uint32_t)LEVELS; ++k) {
        const uint32_t mask = __ballot_sync(0xffffffffu, l == k);
        if (t % 32 == 0) sh[t / 32][k] = __popc(mask);
        if (l == k) before = __popc(mask & ((1u << (t % 32)) - 1u));
    }
    __syncthreads();
    if (l == IDLE) return;
    for (uint32_t w = 0; w < t / 32; ++w) before += sh[w][l];
    list[first[(size_t)l * all + blockIdx.x] + before] = g;
}
#endif

enum Kernel {
    K_CARRY, K_DRIVE, K_AFFORD, K_SHARE, K_CLOSE, K_SPREAD,             // the scheme
    K_OPEN, K_LIMIT, K_TIGHTEN,                                         // the look at the state
    K_LEVEL, K_RING, K_HALO, K_FACE_LEVEL, K_CELL_CODE, K_CLUSTER, K_SORT,  // the rebuild
    K_RECON, K_COPY, K_PEEK,                                            // the rest
    K_EDDY, K_SPECIAL, K_LOOK_EDDY, K_LOOK_SPECIAL,                     // eddies, lines and structures
    KERNELS
};
const char* const NAMES[KERNELS] = {
    "step: K2 advection", "step: K3 faces", "step: K5 afford", "step: K6 limiter", "step: K7+K1 volume and velocity",
    "step: redistribution", "look: open areas", "look: limits and guard", "look: tighten", "rebuild: level 0",
    "rebuild: rings", "rebuild: halo", "rebuild: face levels", "rebuild: cell codes", "rebuild: clusters",
    "rebuild: lists", "restore: velocity", "save: copies", "peek", "step: eddies", "step: lines and structures",
    "look: eddies", "look: lines and structures"};

struct Profile {
    bool on = false;
    double seconds[KERNELS] = {};
    uint64_t launches[KERNELS] = {}, items[KERNELS] = {};
#if M2_CUDA
    std::vector<cudaEvent_t> events;  // pairs
    std::vector<int> which;
#endif
};

struct Engine {
    Dev d;
    bool on_device = false;
    int device = -1;
    std::string error;
    std::vector<void*> owned;
    uint64_t bytes = 0;
    int halo = 1, rings = 0;
    std::vector<Plan> plans;
    std::vector<uint64_t> spans;
    uint32_t blocks_c = 0, blocks_f = 0;      // blocks per storm
    uint32_t *count = nullptr, *first = nullptr;
    void* scan_temp = nullptr;
    size_t scan_bytes = 0;
    uint32_t cells_to[LEVELS] = {}, faces_to[LEVELS] = {};
    uint32_t clusters = 0, members = 0;
    std::vector<uint32_t> face_capacity;
    size_t cap_share = 0, cap_limit = 0, cap_lift = 0, cap_start = 0, cap_val = 0;
    size_t cap_member = 0, cap_cell = 0, cap_hood = 0, cap_entry_ptr = 0, cap_entry = 0, cap_idx = 0;
    std::vector<uint32_t> h_first;
    std::vector<uint64_t> h_u64;
    Profile prof;
    Engine() { std::memset(&d, 0, sizeof(d)); }
};

bool fail(Engine& e, const std::string& what) {
    e.error = what;
    return false;
}
#if M2_CUDA
bool cuda_ok(Engine& e, cudaError_t code, const char* what) {
    if (code == cudaSuccess) return true;
    return fail(e, std::string(what) + ": " + cudaGetErrorString(code));
}
#endif

void release(Engine& e, void* p) {
    if (!p) return;
#if M2_CUDA
    if (e.on_device) {
        cudaFree(p);
        return;
    }
#endif
    (void)e;
    std::free(p);
}
template <class T>
bool reserve(Engine& e, T*& p, size_t n, bool track = true) {
    p = nullptr;
    const size_t size = (n ? n : 1) * sizeof(T);
#if M2_CUDA
    if (e.on_device) {
        void* raw = nullptr;
        if (!cuda_ok(e, cudaMalloc(&raw, size), "device allocation")) return false;
        p = static_cast<T*>(raw);
    } else
#endif
    {
        p = static_cast<T*>(std::malloc(size));
        if (!p) return fail(e, "host allocation failed");
    }
    if (track) e.owned.push_back(p);
    e.bytes += size;
    return true;
}
// Room for n, kept from call to call.
template <class T>
bool grow(Engine& e, T*& p, size_t& cap, size_t n) {
    if (n <= cap) return true;
    release(e, p);
    e.bytes -= cap * sizeof(T);
    cap = 0;
    if (!reserve(e, p, n + n / 2 + 64, false)) return false;
    cap = n + n / 2 + 64;
    return true;
}
enum Way { TO, FROM, WITHIN };
template <class T>
bool copy(Engine& e, T* dst, const T* src, size_t n, Way way) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        const cudaMemcpyKind kind =
            way == TO ? cudaMemcpyHostToDevice : way == FROM ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
        return cuda_ok(e, cudaMemcpy(dst, src, n * sizeof(T), kind), "copy");
    }
#endif
    (void)e;
    (void)way;
    std::memcpy(dst, src, n * sizeof(T));
    return true;
}
template <class T>
bool zero(Engine& e, T* dst, size_t n) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) return cuda_ok(e, cudaMemset(dst, 0, n * sizeof(T)), "clear on device");
#endif
    (void)e;
    std::memset(dst, 0, n * sizeof(T));
    return true;
}
template <class T, class S>
bool load(Engine& e, T*& dst, const S* src, size_t n) {
    if (!reserve(e, dst, n)) return false;
    if (n > 0 && !src) return fail(e, "a mesh array is missing");
    return copy(e, dst, reinterpret_cast<const T*>(src), n, TO);
}
uint32_t blocks_of(uint32_t n) { return (n + BLOCK - 1) / BLOCK; }

[[maybe_unused]] const size_t PAIRS = 1024;
bool flush(Engine& e) {
#if M2_CUDA
    Profile& p = e.prof;
    if (p.which.empty()) return true;
    if (!cuda_ok(e, cudaDeviceSynchronize(), "wait for the device")) return false;
    for (size_t k = 0; k < p.which.size(); ++k) {
        float ms = 0.0f;
        if (!cuda_ok(e, cudaEventElapsedTime(&ms, p.events[2 * k], p.events[2 * k + 1]), "read a timer")) return false;
        p.seconds[p.which[k]] += 1.0e-3 * (double)ms;
    }
    p.which.clear();
#endif
    (void)e;
    return true;
}
bool tick(Engine& e, Kernel k, uint64_t items, bool begin) {
    Profile& p = e.prof;
    if (!p.on) return true;
    if (begin) {
        p.launches[k] += 1;
        p.items[k] += items;
    }
#if M2_CUDA
    if (!e.on_device) return true;
    if (begin && p.which.size() == PAIRS && !flush(e)) return false;
    if (p.events.empty()) {
        p.events.resize(2 * PAIRS);
        for (cudaEvent_t& ev : p.events)
            if (!cuda_ok(e, cudaEventCreate(&ev), "make a timer")) return false;
    }
    if (begin) {
        if (!cuda_ok(e, cudaEventRecord(p.events[2 * p.which.size()]), "start a timer")) return false;
    } else {
        if (!cuda_ok(e, cudaEventRecord(p.events[2 * p.which.size() + 1]), "stop a timer")) return false;
        p.which.push_back(k);
    }
#endif
    return true;
}

template <class Body>
bool run_list(Engine& e, Kernel k, const uint32_t* list, uint32_t n, Body body) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        if (!tick(e, k, n, true)) return false;
        k_list<<<blocks_of(n), BLOCK>>>(e.d, list, n, body);
        return cuda_ok(e, cudaGetLastError(), NAMES[k]) && tick(e, k, n, false);
    }
#endif
    tick(e, k, n, true);
    for (uint32_t i = 0; i < n; ++i) body(e.d, list[i]);
    return true;
}
template <class Body>
bool run_few(Engine& e, Kernel k, uint32_t n, Body body) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        if (!tick(e, k, n, true)) return false;
        k_few<<<blocks_of(n), BLOCK>>>(e.d, n, body);
        return cuda_ok(e, cudaGetLastError(), NAMES[k]) && tick(e, k, n, false);
    }
#endif
    tick(e, k, n, true);
    for (uint32_t i = 0; i < n; ++i) body(e.d, i);
    return true;
}
template <class Body>
bool run_all(Engine& e, Kernel k, bool faces, Body body) {
    const uint32_t per = faces ? e.d.nf : e.d.nc;
    if (per == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        const uint32_t nb = faces ? e.blocks_f : e.blocks_c;
        if (!tick(e, k, (uint64_t)per * e.d.storms, true)) return false;
        k_all<<<nb * e.d.storms, BLOCK>>>(e.d, per, nb, body);
        return cuda_ok(e, cudaGetLastError(), NAMES[k]) && tick(e, k, 0, false);
    }
#endif
    tick(e, k, (uint64_t)per * e.d.storms, true);
    for (uint32_t s = 0; s < e.d.storms; ++s)
        if (e.d.plan[s].active)
            for (uint32_t i = 0; i < per; ++i) body(e.d, s, i);
    return true;
}
// Runs body over the cells and brings back, per storm, the least of what it returns and its counts.
template <class Body>
bool run_least(Engine& e, Kernel k, Body body, const uint8_t* mask, fu_gpu_m2_lts_look* out) {
    Dev& d = e.d;
    const uint32_t b = d.storms;
    // least, ratio, jump, bad, thin lie one behind the other
    for (uint32_t s = 0; s < b; ++s) {
        e.h_u64[s] = m2_bits(NO_LIMIT);
        e.h_u64[b + s] = e.h_u64[2 * (size_t)b + s] = e.h_u64[3 * (size_t)b + s] = e.h_u64[4 * (size_t)b + s] = 0;
    }
    if (!copy(e, d.least, (const uint64_t*)e.h_u64.data(), 5 * (size_t)b, TO)) return false;
#if M2_CUDA
    if (e.on_device) {
        if (!tick(e, k, (uint64_t)d.nc * b, true)) return false;
        k_least<<<e.blocks_c * b, BLOCK>>>(d, d.nc, e.blocks_c, body);
        if (!cuda_ok(e, cudaGetLastError(), NAMES[k]) || !tick(e, k, 0, false)) return false;
    } else
#endif
    {
        tick(e, k, (uint64_t)d.nc * b, true);
        for (uint32_t s = 0; s < b; ++s) {
            if (!d.plan[s].active) continue;
            double least = NO_LIMIT;
            for (uint32_t c = 0; c < d.nc; ++c) {
                uint32_t bits = 0;
                const double l = body(d, s, c, bits);
                if (l < least) least = l;
                d.n_ratio[s] += bits & 1u;
                d.n_jump[s] += (bits >> 1) & 1u;
                d.n_bad[s] += (bits >> 2) & 1u;
                d.n_thin[s] += (bits >> 3) & 1u;
            }
            d.least[s] = m2_bits(least);
        }
    }
    if (!copy(e, e.h_u64.data(), (const uint64_t*)d.least, 5 * (size_t)b, FROM)) return false;
    for (uint32_t s = 0; s < b; ++s)
        if (mask[s]) {
            out[s].least = m2_from_bits(e.h_u64[s]);
            out[s].ratio = e.h_u64[b + s];
            out[s].jump = e.h_u64[2 * (size_t)b + s];
            out[s].bad = e.h_u64[3 * (size_t)b + s];
            out[s].thin = e.h_u64[4 * (size_t)b + s];
        }
    return true;
}

bool put_plans(Engine& e) { return copy(e, e.d.plan, (const Plan*)e.plans.data(), e.plans.size(), TO); }
// The storms of a call that names them with a mask. Leaves everything else of the plans as it was.
bool only(Engine& e, const uint8_t* mask) {
    for (uint32_t s = 0; s < e.d.storms; ++s) e.plans[s].active = mask[s] != 0;
    return put_plans(e);
}
void take(Engine& e, const fu_gpu_m2_lts_plan* plans) {
    for (uint32_t s = 0; s < e.d.storms; ++s) {
        Plan& p = e.plans[s];
        p.t_us = plans[s].t_us;
        p.us = plans[s].us;
        p.span_us = e.spans[s];
        p.f_cfl = plans[s].f_cfl;
        for (int l = 0; l < LEVELS; ++l) p.dtl[l] = plans[s].dtl[l];
        p.active = plans[s].active;
    }
}

// Sorts the elements by level into `list`. Fills how many there are up to each level, and how many
// of each level each storm has.
bool sort(Engine& e, bool faces, uint32_t* list, uint32_t* up_to, uint64_t* census) {
    Dev& d = e.d;
    const uint32_t per = faces ? d.nf : d.nc, b = d.storms;
    uint32_t at = 0;
#if M2_CUDA
    if (e.on_device) {
        const uint32_t nb = faces ? e.blocks_f : e.blocks_c, all = nb * b;
        const uint32_t n = (uint32_t)LEVELS * all + 1;
        if (!tick(e, K_SORT, (uint64_t)per * b, true)) return false;
        k_tally<<<all, BLOCK>>>(d.code, per, nb, all, e.count);
        if (!cuda_ok(e, cudaGetLastError(), "count the levels")) return false;
        if (!zero(e, e.count + (n - 1), 1)) return false;
        size_t bytes = e.scan_bytes;
        if (!cuda_ok(e, cub::DeviceScan::ExclusiveSum(e.scan_temp, bytes, e.count, e.first, (int)n), "prefix sum")) return false;
        k_place<<<all, BLOCK>>>(d.code, per, nb, all, e.first, list);
        if (!cuda_ok(e, cudaGetLastError(), "write the lists") || !tick(e, K_SORT, 0, false)) return false;
        // where each storm's part of each level begins
        const size_t rows = (size_t)LEVELS * b;
        if (!cuda_ok(e, cudaMemcpy2D(e.h_first.data(), sizeof(uint32_t), e.first, nb * sizeof(uint32_t), sizeof(uint32_t), rows + 1, cudaMemcpyDeviceToHost), "read the counts")) return false;
        for (int l = 0; l < LEVELS; ++l) {
            for (uint32_t s = 0; s < b; ++s) census[(size_t)s * LEVELS + l] = e.h_first[(size_t)l * b + s + 1] - e.h_first[(size_t)l * b + s];
            up_to[l] = e.h_first[(size_t)(l + 1) * b];
        }
        return true;
    }
#endif
    tick(e, K_SORT, (uint64_t)per * b, true);
    for (int l = 0; l < LEVELS; ++l) {
        for (uint32_t s = 0; s < b; ++s) {
            const uint32_t from = at;
            for (uint32_t i = 0; i < per; ++i)
                if (d.code[(size_t)s * per + i] == l) list[at++] = s * per + i;
            census[(size_t)s * LEVELS + l] = at - from;
        }
        up_to[l] = at;
    }
    return true;
}

// Marks the storms that sit out as idle: the lists name only the others.
bool clear_codes(Engine& e, uint32_t per) {
    bool all = true;
    for (const Plan& p : e.plans) all = all && p.active;
    if (all) return true;
#if M2_CUDA
    if (e.on_device) return cuda_ok(e, cudaMemset(e.d.code, IDLE, (size_t)per * e.d.storms), "clear the codes");
#endif
    std::memset(e.d.code, IDLE, (size_t)per * e.d.storms);
    return true;
}

bool open_steps(Engine& e, int z, uint32_t m) {
    e.d.m = m;
    const uint32_t nc = e.cells_to[z], nf = e.faces_to[z];
    if (e.d.eddy && !(run_list(e, K_EDDY, e.d.cells, nc, BodyStrain()) && run_list(e, K_EDDY, e.d.faces, nf, BodyExchange()) &&
                      run_list(e, K_EDDY, e.d.cells, nc, BodyMix())))
        return false;
    return (!e.d.advect || run_list(e, K_CARRY, e.d.cells, nc, BodyCarry())) && run_list(e, K_DRIVE, e.d.faces, nf, BodyDrive()) &&
           run_few(e, K_SPECIAL, e.d.nsp * e.d.storms, BodySpecial{z}) &&
           run_list(e, K_AFFORD, e.d.cells, nc, BodyAfford()) && run_list(e, K_SHARE, e.d.cells, nc, BodyShare());
}
bool close_steps(Engine& e, int z, uint32_t m) {
    e.d.m = m;
    return run_list(e, K_CLOSE, e.d.cells, e.cells_to[z], BodyClose()) &&
           (e.clusters == 0 || run_few(e, K_SPREAD, e.clusters, BodySpread{z}));
}

// Copies whole storms: one copy when all are named.
template <class T>
bool copy_storms(Engine& e, T* dst, const T* src, size_t per, const uint8_t* mask) {
    bool all = true;
    for (uint32_t s = 0; s < e.d.storms; ++s) all = all && mask[s];
    if (all) return copy(e, dst, src, per * e.d.storms, WITHIN);
    for (uint32_t s = 0; s < e.d.storms; ++s)
        if (mask[s] && !copy(e, dst + s * per, src + s * per, per, WITHIN)) return false;
    return true;
}

bool build(Engine& e, const fu_gpu_m2_mesh& m, const fu_gpu_m2_lts_config& c, const int32_t* bslot, uint64_t slots) {
    if (m.nc == 0 || m.nc >= (1ull << 31) || m.nf >= (1ull << 31) || m.cf_len != 2 * m.nf)
        return fail(e, "the mesh sizes are out of range");
    if (m.face_rows >= (1ull << 32) || m.cell_rows >= (1ull << 32) || m.n_imposed > m.nc || slots > m.nc)
        return fail(e, "the mesh tables are out of range");
    if (c.storms < 1 || c.storms > 64 || m.nc * (uint64_t)c.storms >= (1ull << 32) || m.nf * (uint64_t)c.storms >= (1ull << 32))
        return fail(e, "too many storms for this mesh");
    if (c.l_max < 0 || c.l_max >= LEVELS || c.halo < 1 || c.halo > 2 || c.rings < 0 || c.steps < 1 || c.stepping < 0 ||
        c.stepping > 2 || c.steps % (1 << c.l_max) != 0)
        return fail(e, "the configuration is out of range");
    if (!(c.longitudinal >= 0.0) || !(c.transverse >= 0.0) || !(c.smagorinsky >= 0.0))
        return fail(e, "an eddy viscosity coefficient is out of range");
    Dev& d = e.d;
    d.nc = (uint32_t)m.nc;
    d.nf = (uint32_t)m.nf;
    d.nimp = (uint32_t)m.n_imposed;
    d.slots = (uint32_t)slots;
    d.storms = (uint32_t)c.storms;
    d.steps = (uint32_t)c.steps;
    d.advect = c.advect != 0;
    d.stepping = c.stepping;
    d.l_max = c.l_max;
    d.skip = c.skip_idle != 0;
    d.gravity = c.gravity;
    d.film = c.film;
    d.front = c.front;
    d.guard_ratio = c.guard_ratio;
    d.guard_jump = c.guard_jump;
    d.longitudinal = c.longitudinal;
    d.transverse = c.transverse;
    d.smagorinsky = c.smagorinsky;
    d.eddy = c.longitudinal > 0.0 || c.transverse > 0.0 || c.smagorinsky > 0.0;
    d.nf0 = d.nf;
    // A reserved breach table can be moved to the end of storage. Measure
    // the space up to the next table in storage order, not face index order.
    if (d.nf && (!m.ft_off || !m.ft_cnt)) return fail(e, "face table offsets are missing");
    e.face_capacity.resize(d.nf);
    {
        std::vector<uint32_t> faces(d.nf);
        for (uint32_t f = 0; f < d.nf; ++f) faces[f] = f;
        std::sort(faces.begin(), faces.end(), [&](uint32_t i, uint32_t j) { return m.ft_off[i] < m.ft_off[j]; });
        uint32_t end = static_cast<uint32_t>(m.face_rows);
        for (auto it = faces.rbegin(); it != faces.rend(); ++it) {
            const uint32_t f = *it;
            if (m.ft_off[f] >= end || m.ft_cnt[f] == 0 || m.ft_cnt[f] > end - m.ft_off[f])
                return fail(e, "overlapping or empty face table");
            e.face_capacity[f] = end - m.ft_off[f];
            end = m.ft_off[f];
        }
    }
    e.halo = c.halo;
    e.rings = c.stepping == 2 ? c.rings : 0;
    const size_t nc = d.nc, nf = d.nf, b = d.storms, bc = b * nc, bf = b * nf;
    bool ok = load(e, d.ca, m.ca, nf) && load(e, d.cb, m.cb, nf) && load(e, d.nx, m.nx, nf) && load(e, d.ny, m.ny, nf) &&
              load(e, d.width, m.width, nf) && load(e, d.inv_dist, m.inv_dist, nf) && load(e, d.crest, m.crest, nf) &&
              load(e, d.rax, m.rax, nf) && load(e, d.ray, m.ray, nf) && load(e, d.rbx, m.rbx, nf) &&
              load(e, d.rby, m.rby, nf) && load(e, d.beta_a, m.beta_a, nf) && load(e, d.beta_b, m.beta_b, nf) &&
              load(e, d.ft_off, m.ft_off, nf) && load(e, d.ft_cnt, m.ft_cnt, nf) && load(e, d.ft_z, m.ft_z, m.face_rows) &&
              load(e, d.ft_a, m.ft_a, m.face_rows) && load(e, d.ft_r, m.ft_r, m.face_rows) &&
              load(e, d.ft_n, m.ft_n, m.face_rows) && load(e, d.ft_k, m.ft_k, m.face_rows) &&
              load(e, d.cf_ptr, m.cf_ptr, nc + 1) && load(e, d.cf_face, m.cf_face, m.cf_len) &&
              load(e, d.ct_ptr, m.ct_ptr, nc + 1) && load(e, d.ct_z, m.ct_z, m.cell_rows) &&
              load(e, d.ct_v, m.ct_v, m.cell_rows) && load(e, d.surf, m.surf, nc) && load(e, d.bed, m.bed, nc) &&
              load(e, d.imp_index, m.imp_index, nc) && load(e, d.bslot, bslot, nc);
    if (!ok) return false;
    double** cell_arrays[] = {&d.vol, &d.eta, &d.slope, &d.phi, &d.v1, &d.src, &d.limit, &d.limit0, &d.s_vol, &d.s_eta, &d.s_slope};
    for (double** p : cell_arrays)
        if (!reserve(e, *p, bc) || !zero(e, *p, bc)) return false;
    double** face_arrays[] = {&d.u, &d.qlag, &d.un, &d.q, &d.acc, &d.s_u, &d.s_qlag};
    for (double** p : face_arrays)
        if (!reserve(e, *p, bf) || !zero(e, *p, bf)) return false;
    uint8_t** cell_bytes[] = {&d.ok, &d.lc, &d.l0, &d.l1, &d.work, &d.in_cluster};
    for (uint8_t** p : cell_bytes)
        if (!reserve(e, *p, bc) || !zero(e, *p, bc)) return false;
    ok = reserve(e, d.uxy, 2 * bc) && zero(e, d.uxy, 2 * bc) && reserve(e, d.adv, 3 * bc) && zero(e, d.adv, 3 * bc) &&
         reserve(e, d.cond, 2 * bf) && zero(e, d.cond, 2 * bf) && reserve(e, d.lf, bf) && zero(e, d.lf, bf) &&
         reserve(e, d.busy, bf) && zero(e, d.busy, bf) && reserve(e, d.plan, b) && zero(e, d.plan, b) &&
         reserve(e, d.e0, b * d.nimp) && zero(e, d.e0, b * d.nimp) && reserve(e, d.e1, b * d.nimp) && zero(e, d.e1, b * d.nimp) &&
         reserve(e, d.gain, 2 * b * slots) && zero(e, d.gain, 2 * b * slots) && reserve(e, d.s_gain, 2 * b * slots) &&
         zero(e, d.s_gain, 2 * b * slots) && reserve(e, d.limited, b) && zero(e, d.limited, b) && reserve(e, d.drd_cut, b) &&
         zero(e, d.drd_cut, b) && reserve(e, d.least, 5 * b) && zero(e, d.least, 5 * b) && reserve(e, d.cells, bc) &&
         reserve(e, d.faces, bf) && reserve(e, d.code, bc > bf ? bc : bf);
    if (d.eddy)
        ok = ok && reserve(e, d.shear, bc) && zero(e, d.shear, bc) && reserve(e, d.visc, bf) && zero(e, d.visc, bf) &&
             reserve(e, d.mix, 2 * bc) && zero(e, d.mix, 2 * bc);
    if (!ok) return false;
    d.n_ratio = d.least + b;
    d.n_jump = d.least + 2 * b;
    d.n_bad = d.least + 3 * b;
    d.n_thin = d.least + 4 * b;
    e.plans.assign(b, Plan());
    e.spans.assign(b, 0);
    e.h_u64.resize(5 * b);
    e.h_first.resize((size_t)LEVELS * b + 1);
    e.blocks_c = blocks_of(d.nc);
    e.blocks_f = blocks_of(d.nf);
#if M2_CUDA
    if (e.on_device) {
        const size_t n = (size_t)LEVELS * b * (e.blocks_c > e.blocks_f ? e.blocks_c : e.blocks_f) + 1;
        if (!reserve(e, e.count, n) || !reserve(e, e.first, n)) return false;
        if (!cuda_ok(e, cub::DeviceScan::ExclusiveSum(nullptr, e.scan_bytes, e.count, e.first, (int)n), "size the prefix sum")) return false;
        uint8_t* temp = nullptr;
        if (!reserve(e, temp, e.scan_bytes)) return false;
        e.scan_temp = temp;
    }
#endif
    return true;
}

Engine* as_engine(void* p) { return static_cast<Engine*>(p); }

}  // namespace fu_m2_lts

using namespace fu_m2_lts;

extern "C" {

int fu_gpu_m2_lts_abi_version(void) { return FU_GPU_M2_LTS_ABI_VERSION; }

void* fu_gpu_m2_lts_create(const fu_gpu_m2_mesh* mesh, const fu_gpu_m2_lts_config* config, const int32_t* bslot,
                           uint64_t slots, int device, char* err, size_t err_len) {
    const auto say = [&](const std::string& s) {
        if (err && err_len > 0) std::snprintf(err, err_len, "%s", s.c_str());
    };
    if (!mesh || !config || !bslot) {
        say("a mesh, a configuration and the boundary slots are required");
        return nullptr;
    }
    Mode2DeviceScope device_scope;
    Engine* e = new (std::nothrow) Engine();
    if (!e) {
        say("out of memory");
        return nullptr;
    }
    if (device >= 0) {
#if M2_CUDA
        e->on_device = true;
        e->device = device;
        int count = 0;
        if (!cuda_ok(*e, cudaGetDeviceCount(&count), "count devices") || device >= count || !device_scope.enter(*e)) {
            say(e->error.empty() ? "no such CUDA device" : e->error);
            delete e;
            return nullptr;
        }
#else
        say("this build has no CUDA: only the host reference (device < 0) exists");
        delete e;
        return nullptr;
#endif
    }
    if (!build(*e, *mesh, *config, bslot, slots)) {
        say(e->error);
        fu_gpu_m2_lts_destroy(e);
        return nullptr;
    }
    say("");
    return e;
}

void fu_gpu_m2_lts_destroy(void* engine) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return;
    if (!device_scope.enter(*e)) return;
#if M2_CUDA
    if (e->on_device) cudaStreamSynchronize(nullptr);
#endif
    for (void* p : e->owned) release(*e, p);
    Dev& d = e->d;
    void* loose[] = {d.cl_member, d.cl_cell, d.cl_share, d.cl_limit, d.cl_start, d.cl_lift, d.cl_hood, d.cl_entry_ptr, d.cl_entry, d.idx, d.val};
    for (void* p : loose) release(*e, p);
#if M2_CUDA
    for (cudaEvent_t ev : e->prof.events) cudaEventDestroy(ev);
#endif
    delete e;
}

const char* fu_gpu_m2_lts_last_error(void* engine) {
    Engine* e = as_engine(engine);
    return e ? e->error.c_str() : "no engine";
}

int fu_gpu_m2_lts_on_device(void* engine) {
    Engine* e = as_engine(engine);
    return e && e->on_device ? 1 : 0;
}

int fu_gpu_m2_lts_write_state(void* engine, uint32_t storm, const double* vol, const double* eta, const double* slope,
                              const double* u, const double* qlag) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || !vol || !eta || !slope || !u || !qlag) return fail(*e, "a state array is missing") ? 0 : 2;
    const size_t c = (size_t)storm * d.nc, f = (size_t)storm * d.nf;
    bool ok = device_scope.enter(*e) && copy(*e, d.vol + c, vol, d.nc, TO) && copy(*e, d.eta + c, eta, d.nc, TO) &&
              copy(*e, d.slope + c, slope, d.nc, TO) && copy(*e, d.u + f, u, d.nf, TO) &&
              copy(*e, d.un + f, u, d.nf, TO) && copy(*e, d.qlag + f, qlag, d.nf, TO) && copy(*e, d.q + f, qlag, d.nf, TO);
    const std::vector<uint8_t> one(d.nc, 1);
    const std::vector<double> whole(d.nc, 1.0);
    std::vector<uint8_t> mask(d.storms, 0);
    mask[storm] = 1;
    ok = ok && copy(*e, d.ok + c, one.data(), d.nc, TO) && copy(*e, d.phi + c, whole.data(), d.nc, TO) &&
         only(*e, mask.data()) && run_all(*e, K_RECON, false, BodyReconAll());
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_read_state(void* engine, uint32_t storm, double* vol, double* eta, double* slope, double* u, double* qlag) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || !vol || !eta || !slope || !u || !qlag) return fail(*e, "a state array is missing") ? 0 : 2;
    const size_t c = (size_t)storm * d.nc, f = (size_t)storm * d.nf;
    const bool ok = device_scope.enter(*e) && copy(*e, vol, d.vol + c, d.nc, FROM) && copy(*e, eta, d.eta + c, d.nc, FROM) &&
                    copy(*e, slope, d.slope + c, d.nc, FROM) && copy(*e, u, d.u + f, d.nf, FROM) &&
                    copy(*e, qlag, d.qlag + f, d.nf, FROM);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_set_window(void* engine, uint32_t storm, uint64_t span_us, const double* e0, const double* e1, const double* src) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || !src || (d.nimp > 0 && (!e0 || !e1))) return fail(*e, "a forcing array is missing") ? 0 : 2;
    const size_t k = (size_t)storm * d.nimp;
    const bool ok = device_scope.enter(*e) && copy(*e, d.e0 + k, e0, d.nimp, TO) && copy(*e, d.e1 + k, e1, d.nimp, TO) &&
                    copy(*e, d.src + (size_t)storm * d.nc, src, d.nc, TO);
    e->spans[storm] = span_us;
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_set_specials(void* engine, const fu_gpu_m2_specials* s) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (!s || d.nsp > 0 || s->n == 0 || s->n > d.nf || s->n * d.storms >= (1ull << 32) || s->links >= (1ull << 31) ||
        !s->kind || !s->link || !s->point || !s->piece_ptr || !s->gate_ptr || (s->gates > 0 && !s->gate_series))
        return fail(*e, "the driven faces do not fit the mesh, or are set already") ? 0 : 2;
    const size_t n = (size_t)s->n, b = d.storms;
    bool fits = s->piece_ptr[0] == 0 && s->gate_ptr[0] == 0 && s->piece_ptr[n] == s->pieces && s->gate_ptr[n] == s->gates;
    for (size_t k = 0; k < n; ++k) {
        fits = fits && s->kind[k] <= KIND_LINK && s->piece_ptr[k] <= s->piece_ptr[k + 1] && s->gate_ptr[k] <= s->gate_ptr[k + 1];
        fits = fits && (s->kind[k] != KIND_LINK || (s->link[k] >= 0 && (uint64_t)s->link[k] < s->links));
        for (int i = 0; i < 2; ++i) fits = fits && (s->point[2 * k + i] == NO_FACE || s->point[2 * k + i] < d.nf);
    }
    for (uint64_t j = 0; fits && j < s->gates; ++j) fits = s->gate_series[j] < s->series;
    if (!fits) return fail(*e, "a driven face names something that is not there") ? 0 : 2;
    const bool ok = device_scope.enter(*e) && load(*e, d.sp_kind, s->kind, n) && load(*e, d.sp_root, s->root, n) &&
                    load(*e, d.sp_link, s->link, n) && load(*e, d.sp_x0, s->x0, n) && load(*e, d.sp_x1, s->x1, n) &&
                    load(*e, d.sp_point, s->point, 2 * n) && load(*e, d.sp_piece_ptr, s->piece_ptr, n + 1) &&
                    load(*e, d.sp_piece, s->piece, PIECE_VALUES * s->pieces) && load(*e, d.sp_gate_ptr, s->gate_ptr, n + 1) &&
                    load(*e, d.sp_gate, s->gate, GATE_VALUES * s->gates) && load(*e, d.sp_gate_series, s->gate_series, s->gates) &&
                    load(*e, d.sp_links, s->link_values, LINK_VALUES * s->links) && reserve(*e, d.sp_q0, b * n) &&
                    zero(*e, d.sp_q0, b * n) && reserve(*e, d.sp_q1, b * n) && zero(*e, d.sp_q1, b * n) &&
                    reserve(*e, d.sp_follow, b * n) && zero(*e, d.sp_follow, b * n) &&
                    reserve(*e, d.sp_open0, b * s->series) && zero(*e, d.sp_open0, b * s->series) &&
                    reserve(*e, d.sp_open1, b * s->series) && zero(*e, d.sp_open1, b * s->series) &&
                    reserve(*e, d.sp_breach, BREACH_VALUES * s->links) && zero(*e, d.sp_breach, BREACH_VALUES * s->links);
    if (!ok) return 3;
    d.nsp = (uint32_t)n;
    d.nf0 = d.nf - d.nsp;
    d.links = (uint32_t)s->links;
    d.series = (uint32_t)s->series;
    return 0;
}

int fu_gpu_m2_lts_set_drive(void* engine, uint32_t storm, const double* q0, const double* q1, const double* open0, const double* open1) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || !q0 || !q1 || (d.series > 0 && (!open0 || !open1))) return fail(*e, "a drive array is missing") ? 0 : 2;
    const size_t k = (size_t)storm * d.nsp, i = (size_t)storm * d.series;
    const bool ok = device_scope.enter(*e) && copy(*e, d.sp_q0 + k, q0, d.nsp, TO) && copy(*e, d.sp_q1 + k, q1, d.nsp, TO) &&
                    copy(*e, d.sp_open0 + i, open0, d.series, TO) && copy(*e, d.sp_open1 + i, open1, d.series, TO);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_set_breach(void* engine, const double* openings) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!openings) return fail(*e, "the openings are missing") ? 0 : 2;
    return device_scope.enter(*e) && copy(*e, e->d.sp_breach, openings, (size_t)BREACH_VALUES * e->d.links, TO) ? 0 : 3;
}

int fu_gpu_m2_lts_set_face(void* engine, uint32_t face, uint32_t rows, double crest, const float* z, const float* a,
                           const float* r, const float* n, const double* k) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (face >= d.nf || rows == 0 || !z || !a || !r || !n || !k) return fail(*e, "a face table is missing") ? 0 : 2;
    if (rows > e->face_capacity[face]) return fail(*e, "face table exceeds its reserved rows") ? 0 : 2;
    uint32_t lo = 0;
    const bool ok = device_scope.enter(*e) && copy(*e, &lo, (const uint32_t*)d.ft_off + face, 1, FROM) &&
                    copy(*e, d.ft_z + lo, z, rows, TO) && copy(*e, d.ft_a + lo, a, rows, TO) && copy(*e, d.ft_r + lo, r, rows, TO) &&
                    copy(*e, d.ft_n + lo, n, rows, TO) && copy(*e, d.ft_k + lo, k, rows, TO) &&
                    copy(*e, d.ft_cnt + face, (const uint32_t*)&rows, 1, TO) && copy(*e, d.crest + face, (const double*)&crest, 1, TO);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_look_at(void* engine, const uint8_t* mask, const fu_gpu_m2_lts_plan* judge, fu_gpu_m2_lts_look* out) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!mask || !out) return fail(*e, "a look needs its storms and somewhere to put the answer") ? 0 : 2;
    if (judge) take(*e, judge);
    e->d.judge = judge != nullptr;
    const bool ok = device_scope.enter(*e) && only(*e, mask) && run_all(*e, K_OPEN, true, BodyOpen()) &&
                    run_few(*e, K_LOOK_SPECIAL, e->d.nsp * e->d.storms, BodyOpenSpecial()) &&
                    (!e->d.eddy || (run_all(*e, K_LOOK_EDDY, false, BodyStrain()) && run_all(*e, K_LOOK_EDDY, true, BodyExchange()))) &&
                    run_least(*e, K_LIMIT, BodyLimit(), mask, out);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_keep(void* engine, const uint8_t* mask) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!mask) return fail(*e, "keep needs its storms") ? 0 : 2;
    return device_scope.enter(*e) && tick(*e, K_COPY, 0, true) && copy_storms(*e, e->d.limit0, e->d.limit, e->d.nc, mask) && tick(*e, K_COPY, 0, false) ? 0 : 3;
}

int fu_gpu_m2_lts_tighten(void* engine, const uint8_t* mask, double* least) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!mask || !least) return fail(*e, "tighten needs its storms and somewhere to put the answer") ? 0 : 2;
    std::vector<fu_gpu_m2_lts_look> out(e->d.storms);
    if (!device_scope.enter(*e) || !only(*e, mask) || !run_least(*e, K_TIGHTEN, BodyTighten(), mask, out.data())) return 3;
    for (uint32_t s = 0; s < e->d.storms; ++s)
        if (mask[s]) least[s] = out[s].least;
    return 0;
}

int fu_gpu_m2_lts_save(void* engine, const uint8_t* mask) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!mask) return fail(*e, "save needs its storms") ? 0 : 2;
    Dev& d = e->d;
    const bool ok = device_scope.enter(*e) && tick(*e, K_COPY, 0, true) && copy_storms(*e, d.s_vol, d.vol, d.nc, mask) &&
                    copy_storms(*e, d.s_eta, d.eta, d.nc, mask) && copy_storms(*e, d.s_slope, d.slope, d.nc, mask) &&
                    copy_storms(*e, d.s_u, d.u, d.nf, mask) && copy_storms(*e, d.s_qlag, d.qlag, d.nf, mask) &&
                    copy_storms(*e, d.s_gain, d.gain, 2 * (size_t)d.slots, mask) && tick(*e, K_COPY, 0, false);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_restore(void* engine, const uint8_t* mask) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!mask) return fail(*e, "restore needs its storms") ? 0 : 2;
    Dev& d = e->d;
    const bool ok = device_scope.enter(*e) && tick(*e, K_COPY, 0, true) && copy_storms(*e, d.vol, d.s_vol, d.nc, mask) &&
                    copy_storms(*e, d.eta, d.s_eta, d.nc, mask) && copy_storms(*e, d.slope, d.s_slope, d.nc, mask) &&
                    copy_storms(*e, d.u, d.s_u, d.nf, mask) && copy_storms(*e, d.qlag, d.s_qlag, d.nf, mask) &&
                    copy_storms(*e, d.gain, d.s_gain, 2 * (size_t)d.slots, mask) && tick(*e, K_COPY, 0, false) && only(*e, mask) &&
                    run_all(*e, K_RECON, false, BodyReconAll());
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_assign(void* engine, const fu_gpu_m2_lts_plan* plans, uint64_t* cells, uint64_t* faces) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!plans || !cells || !faces) return fail(*e, "assign needs the plans and somewhere to put the counts") ? 0 : 2;
    Dev& d = e->d;
    take(*e, plans);
    if (!device_scope.enter(*e) || !put_plans(*e) || !run_all(*e, K_LEVEL, false, BodyLevel())) return 3;
    // Rings: from l1 to lc and back. The halo then reads the smaller of l0 and what the rings made.
    uint8_t *ring_levels = d.l1, *next = d.lc;
    for (int r = 0; r < e->rings; ++r) {
        if (!run_all(*e, K_RING, false, BodyAround{ring_levels, nullptr, next})) return 3;
        uint8_t* t = ring_levels;
        ring_levels = next;
        next = t;
    }
    const uint8_t *from = d.l0, *also = e->rings > 0 ? ring_levels : nullptr;
    if (e->rings > 0 && ring_levels == d.lc) {
        // lc is about to be written: move what the rings made out of the way
        if (!copy(*e, d.l1, (const uint8_t*)d.lc, (size_t)d.storms * d.nc, WITHIN)) return 3;
        also = d.l1;
    }
    if (!run_all(*e, K_HALO, false, BodyAround{from, also, d.lc})) return 3;
    if (e->halo == 2) {
        if (!copy(*e, d.l0, (const uint8_t*)d.lc, (size_t)d.storms * d.nc, WITHIN)) return 3;
        from = d.l0;
        also = nullptr;
        if (!run_all(*e, K_HALO, false, BodyAround{from, also, d.lc})) return 3;
    }
    const bool ok = clear_codes(*e, d.nf) && run_all(*e, K_FACE_LEVEL, true, BodyFaceLevel{from, also}) &&
                    sort(*e, true, d.faces, e->faces_to, faces) &&
                    (e->clusters == 0 || run_few(*e, K_CLUSTER, e->clusters, BodyClusterLevel())) && clear_codes(*e, d.nc) &&
                    run_all(*e, K_CELL_CODE, false, BodyCellCode()) && sort(*e, false, d.cells, e->cells_to, cells);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_run(void* engine) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!device_scope.enter(*e)) return 3;
    const int top = e->d.l_max;
    for (uint32_t m = 0; m < e->d.steps; ++m) {
        int z = 0;
        while (z < top && (m & ((2u << z) - 1u)) == 0) ++z;
        if (m > 0 && !close_steps(*e, z, m)) return 3;
        if (!open_steps(*e, z, m)) return 3;
    }
    return close_steps(*e, top, e->d.steps) ? 0 : 3;
}

int fu_gpu_m2_lts_read_limits(void* engine, uint32_t storm, double* out) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (storm >= e->d.storms || !out) return fail(*e, "read_limits needs somewhere to put them") ? 0 : 2;
    return device_scope.enter(*e) && copy(*e, out, e->d.limit0 + (size_t)storm * e->d.nc, e->d.nc, FROM) ? 0 : 3;
}

int fu_gpu_m2_lts_peek(void* engine, uint32_t storm, int faces, const uint32_t* idx, uint64_t n, double* out) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (n == 0) return 0;
    Dev& d = e->d;
    const uint32_t per = faces ? d.nf : d.nc;
    if (storm >= d.storms || !idx || !out || n > per) return fail(*e, "a peek needs its indexes and somewhere to put the values") ? 0 : 2;
    for (uint64_t k = 0; k < n; ++k)
        if (idx[k] >= per) return fail(*e, "a peek names an element the mesh does not have") ? 0 : 2;
    if (!device_scope.enter(*e) || !grow(*e, d.val, e->cap_val, 2 * n) || !grow(*e, d.idx, e->cap_idx, n)) return 3;
    const bool ok = copy(*e, d.idx, idx, n, TO) && run_few(*e, K_PEEK, (uint32_t)n, BodyPeek{(size_t)storm * per, faces != 0}) &&
                    copy(*e, out, d.val, 2 * n, FROM);
    return ok ? 0 : 3;
}

int fu_gpu_m2_lts_set_clusters(void* engine, uint32_t clusters, const uint32_t* member_ptr, const uint32_t* cell,
                               const double* share, const double* limit, const uint32_t* hood_ptr, const uint32_t* entry_ptr,
                               const uint32_t* entry) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    uint32_t n = 0, h = 0, t = 0;
    if (clusters) {
        if (d.storms != 1 || clusters > d.nc)
            return fail(*e, "clusters require a single storm and at most one cluster per cell") ? 0 : 2;
        if (!member_ptr || !cell || !share || !limit || !hood_ptr || !entry_ptr || !entry)
            return fail(*e, "a cluster array is missing") ? 0 : 2;
        n = member_ptr[clusters];
        h = hood_ptr[clusters];
        if (member_ptr[0] || hood_ptr[0] || entry_ptr[0] || n > d.nc || h > n)
            return fail(*e, "invalid cluster offsets") ? 0 : 2;
        for (uint32_t i = 0; i < clusters; ++i) {
            if (member_ptr[i] >= member_ptr[i + 1] || hood_ptr[i] >= hood_ptr[i + 1])
                return fail(*e, "empty cluster or decreasing offsets") ? 0 : 2;
        }
        for (uint32_t i = 0; i < h; ++i)
            if (entry_ptr[i] >= entry_ptr[i + 1])
                return fail(*e, "empty neighbourhood or decreasing offsets") ? 0 : 2;
        t = entry_ptr[h];
        for (uint32_t i = 0; i < n; ++i)
            if (cell[i] >= d.nc || !(limit[i] > 0.0) || !(share[i] > 0.0 && share[i] <= 1.0))
                return fail(*e, "invalid cluster member, limit or share") ? 0 : 2;
        for (uint32_t i = 0; i < clusters; ++i)
            for (uint32_t j = entry_ptr[hood_ptr[i]]; j < entry_ptr[hood_ptr[i + 1]]; ++j)
                if (entry[j] < member_ptr[i] || entry[j] >= member_ptr[i + 1])
                    return fail(*e, "a cluster names a member it does not have") ? 0 : 2;
    }
    if (!device_scope.enter(*e) || !run_few(*e, K_CLUSTER, e->members, BodyMember{0})) return 3;
    e->clusters = 0;
    e->members = 0;
    if (clusters == 0) return 0;
    const bool ok = grow(*e, d.cl_member, e->cap_member, (size_t)clusters + 1) && grow(*e, d.cl_share, e->cap_share, n) &&
                    grow(*e, d.cl_limit, e->cap_limit, n) && grow(*e, d.cl_lift, e->cap_lift, n) && grow(*e, d.cl_start, e->cap_start, 2 * (size_t)n) &&
                    grow(*e, d.cl_cell, e->cap_cell, n) && grow(*e, d.cl_hood, e->cap_hood, (size_t)clusters + 1) &&
                    grow(*e, d.cl_entry_ptr, e->cap_entry_ptr, (size_t)h + 1) && grow(*e, d.cl_entry, e->cap_entry, t) &&
                    copy(*e, d.cl_member, member_ptr, (size_t)clusters + 1, TO) && copy(*e, d.cl_cell, cell, n, TO) &&
                    copy(*e, d.cl_share, share, n, TO) && copy(*e, d.cl_limit, limit, n, TO) &&
                    copy(*e, d.cl_hood, hood_ptr, (size_t)clusters + 1, TO) &&
                    copy(*e, d.cl_entry_ptr, entry_ptr, (size_t)h + 1, TO) && copy(*e, d.cl_entry, entry, t, TO) &&
                    run_few(*e, K_CLUSTER, n, BodyMember{1});
    if (!ok) return 3;
    e->clusters = clusters;
    e->members = n;
    return 0;
}

int fu_gpu_m2_lts_read_levels(void* engine, uint32_t storm, uint8_t* cells, uint8_t* faces) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || !cells || !faces) return fail(*e, "read_levels needs somewhere to put them") ? 0 : 2;
    return device_scope.enter(*e) && copy(*e, cells, d.lc + (size_t)storm * d.nc, d.nc, FROM) && copy(*e, faces, d.lf + (size_t)storm * d.nf, d.nf, FROM) ? 0 : 3;
}

int fu_gpu_m2_lts_tallies(void* engine, uint32_t storm, double* gain, uint64_t* limited, uint64_t* drd_cut) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    Dev& d = e->d;
    if (storm >= d.storms || (!gain && d.slots > 0) || !limited || !drd_cut) return fail(*e, "tallies needs somewhere to put them") ? 0 : 2;
    return device_scope.enter(*e) && copy(*e, gain, d.gain + 2 * (size_t)storm * d.slots, 2 * (size_t)d.slots, FROM) && copy(*e, limited, d.limited + storm, 1, FROM) &&
                   copy(*e, drd_cut, d.drd_cut + storm, 1, FROM)
               ? 0
               : 3;
}

int fu_gpu_m2_lts_sync(void* engine) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
#if M2_CUDA
    if (e->on_device) return device_scope.enter(*e) && cuda_ok(*e, cudaDeviceSynchronize(), "wait for the device") ? 0 : 3;
#endif
    return 0;
}

int fu_gpu_m2_lts_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free, uint64_t* device_total) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!engine_bytes || !device_free || !device_total) return fail(*e, "memory needs somewhere to put its numbers") ? 0 : 2;
    *engine_bytes = e->bytes;
    *device_free = *device_total = 0;
#if M2_CUDA
    if (e->on_device) {
        size_t f = 0, t = 0;
        if (!device_scope.enter(*e) || !cuda_ok(*e, cudaMemGetInfo(&f, &t), "ask for the free memory")) return 3;
        *device_free = f;
        *device_total = t;
    }
#endif
    return 0;
}

int fu_gpu_m2_lts_device_name(void* engine, char* out, size_t len) {
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!out || len == 0) return fail(*e, "device_name needs somewhere to put it") ? 0 : 2;
#if M2_CUDA
    if (e->on_device) {
        cudaDeviceProp prop;
        if (!cuda_ok(*e, cudaGetDeviceProperties(&prop, e->device), "ask for the device's name")) return 3;
        std::snprintf(out, len, "%s", prop.name);
        return 0;
    }
#endif
    std::snprintf(out, len, "host reference");
    return 0;
}

int fu_gpu_m2_lts_profile(void* engine, int on) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!device_scope.enter(*e) || !flush(*e)) return 3;
    Profile& p = e->prof;
    p.on = on != 0;
    for (int k = 0; k < KERNELS; ++k) {
        p.seconds[k] = 0.0;
        p.launches[k] = p.items[k] = 0;
    }
    return 0;
}

int fu_gpu_m2_lts_profile_read(void* engine, uint32_t k, char* name, size_t len, double* seconds, uint64_t* launches, uint64_t* items) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e || k >= (uint32_t)KERNELS || !name || len == 0 || !seconds || !launches || !items) return 1;
    if (!device_scope.enter(*e) || !flush(*e)) return 3;
    std::snprintf(name, len, "%s", NAMES[k]);
    *seconds = e->prof.seconds[k];
    *launches = e->prof.launches[k];
    *items = e->prof.items[k];
    return 0;
}

}  // extern "C"
