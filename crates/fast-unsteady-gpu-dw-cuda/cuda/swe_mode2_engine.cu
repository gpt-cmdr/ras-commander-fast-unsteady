// swe_mode2_engine.cu: the Mode 2 engine (swe-hll-tsg, swe-sx) on a CUDA device. C ABI fu_gpu_m2_*.
//
// QUARANTINE. Mode 2 is opt-in, non-parity physics. This translation unit is isolated from Mode 1:
// it includes none of the Mode 1 headers, exports only fu_gpu_m2_* symbols, and builds into its own
// library (fast_unsteady_gpu_mode2). Do not include it from, or share a header with, agmg_plugin.cu,
// dw_vram_engine.cu or swe_vram_engine.cu.
//
// SAME BITS AS THE CPU ENGINE. The kernels below are the kernels of
// crates/fast-unsteady-swe-mode2/src/kernels.rs, operation for operation, in the same order:
//   * every floating-point operation goes through __dadd_rn / __dmul_rn / __ddiv_rn / __dsqrt_rn
//     (the `D` type below, and the Rattle-proved headers, which are included verbatim), so the
//     device code has no multiply-add to contract: its results do not depend on -fmad. The build
//     still passes -fmad=false, and the test builds it both ways and compares;
//   * only + - * / sqrt are used, all correctly rounded on host and device. No pow, cbrt, fmin,
//     fmax: the cube root is `cbrt_det` (bit seed + four Halley steps), picks are comparisons;
//   * every kernel is gather-only: a thread writes the values of its own cell or face and nothing
//     else. There is no atomic and no scatter. Reductions (a maximum, two counts) are per block,
//     each block writing its own slot; the boundary volumes are summed on the host in face order.
// When you change an expression here, change it in kernels.rs too, and keep the order.
//
// The file also compiles as plain C++ (no CUDA): then only the host reference exists
// (fu_gpu_m2_create with device < 0), the same kernel bodies in a loop. Build host code with
// -ffp-contract=off.

#define FU_M2_BUILD 1
#include "swe_mode2_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

// The arithmetic both Mode 2 units share, and two of the five Rattle-proved kernels.
#include "swe_mode2_math.h"
#include "mode2_device_scope.h"

// The other three, verbatim (mode2_proved/SHA256SUMS). Only this file includes them.
#include "mode2_proved/edge_charge.h"
#include "mode2_proved/hll_flux.h"
#include "mode2_proved/mode2_checks.h"

// A named namespace, not an unnamed one: the kernel templates below take these types as arguments.
namespace fu_m2_engine {

constexpr double HUGE_SLOPE = 1.0e300;
constexpr double IMPOSED_PRICE = 0x1p-30;
enum : uint8_t { FLAG_BACKBONE = 1, FLAG_BAND = 2 };
enum { F_USTAR = 0, F_AREA = 1, F_GAM = 2, F_WCH = 3, F_UNEW = 4, F_Q = 5 };

// Everything a kernel reads or writes: device pointers on a card, host pointers on the host.
struct Dev {
    uint32_t nc, nf, nbf, nimp;
    int32_t has_tilt, thrust, hll, tilt, advect, semi, band_lo, pad;
    double gravity, eps, r_hi, r_lo, froude_cap, dt;
    uint32_t *ca, *cb, *ft_off, *ft_cnt, *cf_ptr, *cf_face, *ct_ptr, *bfaces;
    int32_t* imp_index;
    float *ft_z, *ft_a, *ft_r, *ft_n, *ct_z, *ct_v;
    double *nx, *ny, *width, *inv_dist, *crest, *rax, *ray, *rbx, *rby, *beta_a, *beta_b;
    double *ft_k, *surf, *bed, *sbm, *cf_cos, *zsa, *zsb;
    double *vol, *eta, *eta_prev, *s_area, *u, *qlag, *src, *imposed;
    uint8_t *flags_old, *flags, *ok;
    double *uxy, *adv, *fw, *lim, *gain;
    uint32_t* idx;  // staging: indexes of a gather or scatter
    double* val;    // staging: its values
};

// The one-way flow out of a cell through entry e of its face list, and into it.
M2_HD double out_of(const Dev& d, uint32_t e) {
    const double q = d.fw[6 * (size_t)(e >> 1) + F_Q];
    const double o = (e & 1u) == 0 ? q : -q;
    return o > 0.0 ? o : 0.0;
}
M2_HD uint32_t other_cell(const Dev& d, uint32_t e) { return (e & 1u) == 0 ? d.cb[e >> 1] : d.ca[e >> 1]; }
M2_HD double into(const Dev& d, uint32_t e) {
    const double q = d.fw[6 * (size_t)(e >> 1) + F_Q];
    const double inflow = (e & 1u) == 0 ? -q : q;
    return inflow > 0.0 ? inflow : 0.0;
}

// ---------------------------------------------------------------------------------------------
// The kernels, one body per cell or face. Each writes only its own index.
// ---------------------------------------------------------------------------------------------

// K1, each cell: Perot's velocity vector from the face-normal velocities.
struct BodyRecon {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        D ux = 0.0, uy = 0.0;
        for (uint32_t k = d.cf_ptr[i]; k < d.cf_ptr[i + 1]; ++k) {
            const uint32_t e = d.cf_face[k], f = e >> 1;
            const D uf = d.u[f];
            if ((e & 1u) == 0) {
                ux = ux + D(d.rax[f]) * uf;
                uy = uy + D(d.ray[f]) * uf;
            } else {
                ux = ux + D(d.rbx[f]) * uf;
                uy = uy + D(d.rby[f]) * uf;
            }
        }
        d.uxy[2 * (size_t)i] = ux.v;
        d.uxy[2 * (size_t)i + 1] = uy.v;
    }
};

// K2, each cell: the momentum the last step's inflows carry in, the tilt weight, the mean depth.
struct BodyAdv {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const uint32_t lo = d.cf_ptr[i], hi = d.cf_ptr[i + 1];
        D fx = 0.0, fy = 0.0, qin = 0.0;
        for (uint32_t k = lo; k < hi; ++k) {
            const uint32_t e = d.cf_face[k], f = e >> 1;
            const double ql = d.qlag[f];
            const D inflow = (e & 1u) == 0 ? -ql : ql;
            const uint32_t nb = other_cell(d, e);
            if (inflow > 0.0) {
                fx = fx + inflow * D(d.uxy[2 * (size_t)nb]);
                fy = fy + inflow * D(d.uxy[2 * (size_t)nb + 1]);
                qin = qin + inflow;
            }
        }
        const D hbar = D(d.vol[i]) / D(d.surf[i]);
        D alpha = 0.0;
        if (d.tilt && d.has_tilt && d.sbm[i] > 0.0 && d.vol[i] > 0.0) {
            const D ei = d.eta[i];
            D up = HUGE_SLOPE, dn = HUGE_SLOPE;
            uint32_t nup = 0, ndn = 0;
            bool blocked = false;
            for (uint32_t k = lo; k < hi; ++k) {
                const D cs = d.cf_cos[k];
                if (!(cs > 0.5 || cs < -0.5)) continue;
                const uint32_t e = d.cf_face[k], f = e >> 1;
                const D en = d.eta[other_cell(d, e)];
                const D top = ei < en ? en : ei;
                if (!(top > D(d.crest[f]))) {
                    blocked = true;
                    continue;
                }
                const D g = (en - ei) * D(d.inv_dist[f]) / cs;
                if (cs > 0.0) {
                    if (g < up) up = g;
                    nup += 1;
                } else {
                    if (g < dn) dn = g;
                    ndn += 1;
                }
            }
            if (!blocked && nup > 0 && ndn > 0 && up > 0.0 && dn > 0.0) {
                const D mm = up < dn ? up : dn;
                const D ratio = mm / D(d.sbm[i]);
                alpha = ratio < 1.0 ? ratio : D(1.0);
            }
        }
        double* out = d.adv + 5 * (size_t)i;
        out[0] = fx.v;
        out[1] = fy.v;
        out[2] = qin.v;
        out[3] = alpha.v;
        out[4] = hbar.v;
    }
};

// K3, each face: advected velocity, pressure, drag and the mass flux, all explicit.
struct BodyFace {
    M2_HD void operator()(const Dev& d, uint32_t f) const {
        double* out = d.fw + 6 * (size_t)f;
        const uint32_t a = d.ca[f], b = d.cb[f];
        const D ea = d.eta[a], eb = d.eta[b];
        const uint32_t lo = d.ft_off[f];
        const int n = (int)d.ft_cnt[f];
        const float *tz = d.ft_z + lo, *ta = d.ft_a + lo, *tr = d.ft_r + lo, *tn = d.ft_n + lo;
        const double* tk = d.ft_k + lo;
        const D width = d.width[f], crest = d.crest[f];
        const double *adva = d.adv + 5 * (size_t)a, *advb = d.adv + 5 * (size_t)b;
        const double *uxa = d.uxy + 2 * (size_t)a, *uxb = d.uxy + 2 * (size_t)b;
        const D g = d.gravity, dt = d.dt;
        D area, head, rad, nn, aa = 0.0, ab = 0.0, ka = 0.0, kb = 0.0;
        if (d.thrust) {
            D sa = ea, sb = eb;
            if (d.tilt && d.has_tilt) {
                sa = ea + D(adva[3]) * (D(d.zsa[f]) + D(adva[4]) - ea);
                sb = eb + D(advb[3]) * (D(d.zsb[f]) + D(advb[4]) - eb);
            }
            const D za = sa < crest ? crest : sa;
            const D zb = sb < crest ? crest : sb;
            const Look pa = m2_look(tz, ta, tk, n, width, za);
            const Look pb = m2_look(tz, ta, tk, n, width, zb);
            aa = pa.area;
            ab = pb.area;
            ka = pa.k;
            kb = pb.k;
            const bool straight = pa.interval == pb.interval && pa.interval >= 0;
            area = fu_mode2::secant_area(za.v, zb.v, ka.v, kb.v, aa.v, ab.v, straight);
            const bool b_high = za < zb;
            const Fric fr = face_friction(tz, ta, tr, tn, n, b_high ? zb : za, b_high ? pb : pa);
            rad = fr.rad;
            nn = fr.nn;
            head = area > 0.0 ? (zb - za) + (aa * (sa - ea) + ab * (eb - sb)) / area : D(0.0);
        } else {
            const D zs = bed_limited(ea, eb, D(d.bed[a]), D(d.bed[b]), crest);
            const Look p = m2_look(tz, ta, tk, n, width, zs);
            area = p.area;
            const Fric fr = face_friction(tz, ta, tr, tn, n, zs, p);
            rad = fr.rad;
            nn = fr.nn;
            head = eb - ea;
        }
        if (!(area > 0.0) || !(rad > RMIN)) {
            for (int j = 0; j < 6; ++j) out[j] = 0.0;
            return;
        }
        const D nx = d.nx[f], ny = d.ny[f];
        const D u0 = d.u[f];
        D ustar = u0;
        if (d.advect) {
            const D beta_a = d.beta_a[f], beta_b = d.beta_b[f];
            const D mass = beta_a * D(d.vol[a]) + beta_b * D(d.vol[b]);
            const D ga = D(adva[0]) * nx + D(adva[1]) * ny;
            const D gb = D(advb[0]) * nx + D(advb[1]) * ny;
            const D gsum = beta_a * ga + beta_b * gb;
            const D ssum = beta_a * D(adva[2]) + beta_b * D(advb[2]);
            if (ssum > 0.0) {
                const D lam = dt * ssum;
                ustar = lam >= mass ? gsum / ssum : u0 + (dt * gsum - lam * u0) / mass;
            }
        }
        const D r = ustar - g * dt * head * D(d.inv_dist[f]);
        D gam = 1.0;
        if (nn > 0.0) {
            const D r43 = rad * cbrt_det(rad);
            const D kf = g * nn * nn * dt / r43;
            const D ar = r < 0.0 ? -r : r;
            D sp = (ar + ar) / (D(1.0) + dsqrt(D(1.0) + D(4.0) * kf * ar));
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
        const D unew = r * gam;
        D q;
        if (d.hll) {
            const D wa = aa > 0.0 ? dsqrt(D(2.0) * g * ka / aa) : D(0.0);
            const D wb = ab > 0.0 ? dsqrt(D(2.0) * g * kb / ab) : D(0.0);
            const D wl = aa > 0.0 ? wa : wb + wb;
            const D wr = ab > 0.0 ? wb : wa + wa;
            const fu_hll::Face fl = fu_hll::face(aa.v, unew.v, wl.v, ab.v, unew.v, wr.v);
            q = fu_hll::net(fl.from_left, fl.from_right);
        } else {
            q = area * unew;
        }
        const D w = g * dt * dt * gam * area * D(d.inv_dist[f]);
        const D cel = dsqrt(g * area / width);
        const D au = unew < 0.0 ? -unew : unew;
        const D fr = cel > 0.0 ? au / cel : D(0.0);
        const D frc = fr < D(d.froude_cap) ? fr : D(d.froude_cap);
        const D wch = w * (D(1.0) + frc) * (D(1.0) + frc);
        out[F_USTAR] = ustar.v;
        out[F_AREA] = area.v;
        out[F_GAM] = gam.v;
        out[F_WCH] = wch.v;
        out[F_UNEW] = unew.v;
        out[F_Q] = q.v;
    }
};

// K4, each cell (swe-sx): can the cell's storage carry the charge of its faces if they all stay
// explicit? Writes the cell's new flags. Returns bit 0: flagged, bit 1: wet and updated.
struct BodySelect {
    M2_HD uint32_t operator()(const Dev& d, uint32_t i) const {
        const uint32_t wet = (d.imp_index[i] < 0 && d.vol[i] > 0.0) ? 2u : 0u;
        if (d.imp_index[i] >= 0 || !(d.vol[i] > 0.0)) {
            d.flags[i] = 0;
            return wet;
        }
        const uint32_t lo = d.cf_ptr[i];
        const int n = (int)(d.cf_ptr[i + 1] - lo);
        const D si = d.s_area[i];
        D gmin = 1.0;
        for (int k = 0; k < n; ++k) {
            const double* w = d.fw + 6 * (size_t)(d.cf_face[lo + k] >> 1);
            if (w[F_AREA] > 0.0 && w[F_GAM] < gmin.v) gmin = w[F_GAM];
        }
        const D base = (D(1.0) + gmin) * (D(1.0) - D(d.eps)) * D(0.5);
        const D own = D(1.0) / si;
        const auto weight = [&](int k) -> double { return d.fw[6 * (size_t)(d.cf_face[lo + k] >> 1) + F_WCH]; };
        const auto price = [&](int k) -> double {
            const uint32_t nb = other_cell(d, d.cf_face[lo + k]);
            return d.imp_index[nb] >= 0 ? (own * D(IMPOSED_PRICE)).v : (D(1.0) / D(d.s_area[nb])).v;
        };
        const bool was = (d.flags_old[i] & FLAG_BACKBONE) != 0;
        const bool pass_lo = fu_charge::charged(n, weight, price, own.v, si.v, (D(1.0) - D(d.r_lo) * base).v);
        bool fail_lo = false, fail_hi = false;
        if (!pass_lo) {
            fail_lo = true;
            fail_hi = !fu_charge::charged(n, weight, price, own.v, si.v, (D(1.0) - D(d.r_hi) * base).v);
        }
        const bool bb = fail_hi || (was && fail_lo);
        const bool band = bb != was || (d.band_lo && fail_lo && !bb);
        const uint8_t flags = (uint8_t)((bb ? FLAG_BACKBONE : 0) | (band ? FLAG_BAND : 0));
        d.flags[i] = flags;
        return wet | (flags != 0 ? 1u : 0u);
    }
};

// K5, each cell: can it afford all its outflows from what it holds now?
struct BodyLimitA {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        if (d.imp_index[i] >= 0) {
            d.ok[i] = 1;
            return;
        }
        const uint32_t lo = d.cf_ptr[i];
        const int n = (int)(d.cf_ptr[i + 1] - lo);
        const auto out = [&](int k) -> double { return out_of(d, d.cf_face[lo + k]); };
        const double all = fu_donor::drawn(n, out, 1.0, d.dt);
        d.ok[i] = all <= d.vol[i] ? 1 : 0;
    }
};

// K6, each cell: the gains that are certain, then the proved donor factor on the volume so far.
// Returns 1 if the cell's outflows were scaled.
struct BodyLimitB {
    M2_HD uint32_t operator()(const Dev& d, uint32_t i) const {
        double* lim = d.lim + 2 * (size_t)i;
        if (d.imp_index[i] >= 0) {
            lim[0] = d.vol[i];
            lim[1] = 1.0;
            return 0;
        }
        const uint32_t lo = d.cf_ptr[i];
        const int n = (int)(d.cf_ptr[i + 1] - lo);
        const auto zero = [](int) -> double { return 0.0; };
        const auto one = [](int) -> double { return 1.0; };
        const auto certain = [&](int k) -> double {
            if (k == 0) return d.src[i];
            const uint32_t e = d.cf_face[lo + k - 1];
            return d.ok[other_cell(d, e)] != 0 ? into(d, e) : 0.0;
        };
        const auto out = [&](int k) -> double { return out_of(d, d.cf_face[lo + k]); };
        const double v1 = fu_donor::new_volume(d.vol[i], 1.0, n + 1, zero, one, certain, one, d.dt);
        const double factor = fu_donor::donor_factor(v1, n, out, d.dt);
        lim[0] = v1;
        lim[1] = factor;
        return factor < 1.0 ? 1u : 0u;
    }
};

// K7, each cell: the proved volume update with the remaining inflows, then the stage. In place:
// it reads other cells only through fw, ok and lim, which this kernel does not write.
struct BodyUpdate {
    M2_HD void operator()(const Dev& d, uint32_t i) const {
        const double eta_old = d.eta[i];
        const int32_t ii = d.imp_index[i];
        if (ii >= 0) {
            const double* t = d.imposed + 3 * (size_t)ii;
            d.eta_prev[i] = eta_old;
            d.vol[i] = t[1];
            d.eta[i] = t[0];
            d.s_area[i] = t[2];
            return;
        }
        const uint32_t lo = d.cf_ptr[i];
        const int n = (int)(d.cf_ptr[i + 1] - lo);
        const auto out = [&](int k) -> double { return out_of(d, d.cf_face[lo + k]); };
        const auto one = [](int) -> double { return 1.0; };
        const auto rest = [&](int k) -> double {
            const uint32_t e = d.cf_face[lo + k];
            return d.ok[other_cell(d, e)] != 0 ? 0.0 : into(d, e);
        };
        const auto theirs = [&](int k) -> double { return d.lim[2 * (size_t)other_cell(d, d.cf_face[lo + k]) + 1]; };
        const double* lim = d.lim + 2 * (size_t)i;
        const double vnew = fu_donor::new_volume(lim[0], lim[1], n, out, one, rest, theirs, d.dt);
        const double vol_old = d.vol[i];
        d.eta_prev[i] = eta_old;
        d.vol[i] = vnew;
        if (vnew == vol_old) return;  // a cell whose volume did not change keeps its stage bit for bit
        const uint32_t t0 = d.ct_ptr[i];
        const Inv inv = cell_inverse(d.ct_z + t0, d.ct_v + t0, (int)(d.ct_ptr[i + 1] - t0), D(d.surf[i]), D(vnew));
        d.eta[i] = inv.eta.v;
        d.s_area[i] = inv.slope.v;
    }
};

// K8, each face: the velocity and flux the limiter left. Returns the face's wave rate.
struct BodyFinishFace {
    M2_HD double operator()(const Dev& d, uint32_t f) const {
        const double* w = d.fw + 6 * (size_t)f;
        const double q = w[F_Q];
        const D phi = q > 0.0 ? d.lim[2 * (size_t)d.ca[f] + 1] : q < 0.0 ? d.lim[2 * (size_t)d.cb[f] + 1] : 1.0;
        const D unew = phi * D(w[F_UNEW]);
        const D au = unew < 0.0 ? -unew : unew;
        const D cel = dsqrt(D(d.gravity) * D(w[F_AREA]) / D(d.width[f]));
        d.u[f] = unew.v;
        d.qlag[f] = (phi * D(q)).v;
        return ((au + cel) * D(d.inv_dist[f])).v;
    }
};

// The wave rate of a face as K3 left it (probe_rate).
struct BodyProbe {
    M2_HD double operator()(const Dev& d, uint32_t f) const {
        const double* w = d.fw + 6 * (size_t)f;
        const D unew = w[F_UNEW];
        const D au = unew < 0.0 ? -unew : unew;
        const D cel = dsqrt(D(d.gravity) * D(w[F_AREA]) / D(d.width[f]));
        return ((au + cel) * D(d.inv_dist[f])).v;
    }
};

// The volume boundary face k moved into its cell that is not imposed: the very `exchange` of K7.
struct BodyGain {
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const uint32_t f = d.bfaces[k];
        const double q = d.fw[6 * (size_t)f + F_Q];
        const uint32_t a = d.ca[f], b = d.cb[f];
        const bool forward = q > 0.0;
        const double flow = forward ? q : -q;
        const uint32_t from = forward ? a : b, to = forward ? b : a;
        const double moved = fu_donor::exchange(flow, d.lim[2 * (size_t)from + 1], d.dt);
        d.gain[k] = d.imp_index[to] < 0 ? moved : -moved;
    }
};

struct BodyKeepBackbone {
    M2_HD void operator()(const Dev& d, uint32_t i) const { d.flags_old[i] = d.flags[i] & FLAG_BACKBONE; }
};

// Gathers and the write-back of island faces: entry k reads or writes the element idx[k] names.
struct BodyPackFaces {
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const double* w = d.fw + 6 * (size_t)d.idx[k];
        double* o = d.val + 4 * (size_t)k;
        o[0] = w[F_USTAR];
        o[1] = w[F_AREA];
        o[2] = w[F_GAM];
        o[3] = w[F_Q];
    }
};
struct BodyPackCells {
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        const uint32_t c = d.idx[k];
        double* o = d.val + 4 * (size_t)k;
        o[0] = d.vol[c];
        o[1] = d.eta[c];
        o[2] = d.eta_prev[c];
        o[3] = d.src[c];
    }
};
// Each face is named once, so no two threads write the same element.
struct BodyUnpackFaces {
    M2_HD void operator()(const Dev& d, uint32_t k) const {
        double* w = d.fw + 6 * (size_t)d.idx[k];
        w[F_Q] = d.val[2 * (size_t)k];
        w[F_UNEW] = d.val[2 * (size_t)k + 1];
    }
};

// ---------------------------------------------------------------------------------------------
// Launchers.
// ---------------------------------------------------------------------------------------------
const uint32_t BLOCK = 256;

#if M2_CUDA
template <class Body>
__global__ void k_each(Dev d, uint32_t n, Body body) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) body(d, i);
}

// The maximum of body(i) over the block, in the block's own slot. Rates are not negative.
template <class Body>
__global__ void k_max(Dev d, uint32_t n, Body body, double* part) {
    __shared__ double sh[BLOCK];
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    double mine = 0.0;
    if (i < n) mine = body(d, i);
    sh[threadIdx.x] = mine;
    __syncthreads();
    for (uint32_t s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const double o = sh[threadIdx.x + s];
            if (sh[threadIdx.x] < o) sh[threadIdx.x] = o;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

// How many bodies set bit 0 and how many bit 1, in the block's own two slots.
template <class Body>
__global__ void k_count(Dev d, uint32_t n, Body body, uint32_t* part) {
    __shared__ uint32_t s0[BLOCK];
    __shared__ uint32_t s1[BLOCK];
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t bits = 0;
    if (i < n) bits = body(d, i);
    s0[threadIdx.x] = bits & 1u;
    s1[threadIdx.x] = (bits >> 1) & 1u;
    __syncthreads();
    for (uint32_t s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s0[threadIdx.x] += s0[threadIdx.x + s];
            s1[threadIdx.x] += s1[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part[2 * blockIdx.x] = s0[0];
        part[2 * blockIdx.x + 1] = s1[0];
    }
}
#endif

struct Engine {
    Dev d;
    bool on_device = false;
    int device = -1;
    std::string error;
    std::vector<void*> owned;  // every allocation, for destroy
    uint64_t bytes = 0;
    size_t idx_cap = 0, val_cap = 0;
    uint32_t blocks_max = 0;
    double* part_d = nullptr;
    uint32_t* part_u = nullptr;
    std::vector<double> h_part_d;
    std::vector<uint32_t> h_part_u;
    std::vector<double> h_gain;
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

template <class T>
bool put(Engine& e, T* dst, const T* src, size_t n) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) return cuda_ok(e, cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice), "copy to device");
#endif
    (void)e;
    std::memcpy(dst, src, n * sizeof(T));
    return true;
}

template <class T>
bool get(Engine& e, T* dst, const T* src, size_t n) {
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) return cuda_ok(e, cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost), "copy from device");
#endif
    (void)e;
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
    return put(e, dst, reinterpret_cast<const T*>(src), n);
}

uint32_t blocks_of(uint32_t n) { return (n + BLOCK - 1) / BLOCK; }


// Each launcher is given the kernel's name: a device error then says which kernel it is. (A fault
// inside a kernel surfaces at a later call unless CUDA_LAUNCH_BLOCKING=1 is set; with it, here.)
template <class Body>
bool run_each(Engine& e, const char* what, uint32_t n, Body body) {
    (void)what;
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        k_each<<<blocks_of(n), BLOCK>>>(e.d, n, body);
        return cuda_ok(e, cudaGetLastError(), what);
    }
#endif
    for (uint32_t i = 0; i < n; ++i) body(e.d, i);
    return true;
}

template <class Body>
bool run_max(Engine& e, const char* what, uint32_t n, Body body, double& out) {
    (void)what;
    out = 0.0;
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        const uint32_t nb = blocks_of(n);
        k_max<<<nb, BLOCK>>>(e.d, n, body, e.part_d);
        if (!cuda_ok(e, cudaGetLastError(), what)) return false;
        if (!get(e, e.h_part_d.data(), e.part_d, nb)) return false;
        for (uint32_t b = 0; b < nb; ++b)
            if (out < e.h_part_d[b]) out = e.h_part_d[b];
        return true;
    }
#endif
    for (uint32_t i = 0; i < n; ++i) {
        const double r = body(e.d, i);
        if (out < r) out = r;
    }
    return true;
}

template <class Body>
bool run_count(Engine& e, const char* what, uint32_t n, Body body, uint64_t& bit0, uint64_t& bit1) {
    (void)what;
    bit0 = 0;
    bit1 = 0;
    if (n == 0) return true;
#if M2_CUDA
    if (e.on_device) {
        const uint32_t nb = blocks_of(n);
        k_count<<<nb, BLOCK>>>(e.d, n, body, e.part_u);
        if (!cuda_ok(e, cudaGetLastError(), what)) return false;
        if (!get(e, e.h_part_u.data(), e.part_u, 2 * (size_t)nb)) return false;
        for (uint32_t b = 0; b < nb; ++b) {
            bit0 += e.h_part_u[2 * (size_t)b];
            bit1 += e.h_part_u[2 * (size_t)b + 1];
        }
        return true;
    }
#endif
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bits = body(e.d, i);
        bit0 += bits & 1u;
        bit1 += (bits >> 1) & 1u;
    }
    return true;
}

// Room for a gather or scatter of n entries of `per` doubles.
bool stage(Engine& e, uint64_t n, size_t per) {
    if (n > e.idx_cap) {
        release(e, e.d.idx);
        e.bytes -= (e.idx_cap ? e.idx_cap : 1) * sizeof(uint32_t);
        e.idx_cap = 0;
        const size_t want = (size_t)n + (size_t)n / 2 + 1024;
        if (!reserve(e, e.d.idx, want, false)) return false;
        e.idx_cap = want;
    }
    if (n * per > e.val_cap) {
        release(e, e.d.val);
        e.bytes -= (e.val_cap ? e.val_cap : 1) * sizeof(double);
        e.val_cap = 0;
        const size_t want = (size_t)(n * per) + (size_t)(n * per) / 2 + 4096;
        if (!reserve(e, e.d.val, want, false)) return false;
        e.val_cap = want;
    }
    return true;
}

// K1 to K3 at the step d.dt.
bool faces(Engine& e) {
    return run_each(e, "K1 reconstruction kernel", e.d.nc, BodyRecon()) && run_each(e, "K2 advection kernel", e.d.nc, BodyAdv()) &&
           run_each(e, "K3 face kernel", e.d.nf, BodyFace());
}

bool build(Engine& e, const fu_gpu_m2_mesh& m, const fu_gpu_m2_config& c) {
    if (m.nc == 0 || m.nc >= (1ull << 31) || m.nf >= (1ull << 31) || m.cf_len != 2 * m.nf)
        return fail(e, "the mesh sizes are out of range");
    if (m.face_rows >= (1ull << 32) || m.cell_rows >= (1ull << 32) || m.n_imposed > m.nc || m.n_bfaces > m.nf)
        return fail(e, "the mesh tables are out of range");
    Dev& d = e.d;
    d.nc = (uint32_t)m.nc;
    d.nf = (uint32_t)m.nf;
    d.nbf = (uint32_t)m.n_bfaces;
    d.nimp = (uint32_t)m.n_imposed;
    d.has_tilt = m.has_tilt != 0;
    d.thrust = c.thrust != 0;
    d.hll = c.hll != 0;
    d.tilt = c.tilt != 0;
    d.advect = c.advect != 0;
    d.semi = c.semi != 0;
    d.band_lo = c.band_lo != 0;
    d.gravity = c.gravity;
    d.eps = c.eps;
    d.r_hi = c.r_hi;
    d.r_lo = c.r_lo;
    d.froude_cap = c.froude_cap;
    const size_t nc = d.nc, nf = d.nf;
    bool ok = load(e, d.ca, m.ca, nf) && load(e, d.cb, m.cb, nf) && load(e, d.nx, m.nx, nf) && load(e, d.ny, m.ny, nf) &&
              load(e, d.width, m.width, nf) && load(e, d.inv_dist, m.inv_dist, nf) && load(e, d.crest, m.crest, nf) &&
              load(e, d.rax, m.rax, nf) && load(e, d.ray, m.ray, nf) && load(e, d.rbx, m.rbx, nf) &&
              load(e, d.rby, m.rby, nf) && load(e, d.beta_a, m.beta_a, nf) && load(e, d.beta_b, m.beta_b, nf) &&
              load(e, d.ft_off, m.ft_off, nf) && load(e, d.ft_cnt, m.ft_cnt, nf) &&
              load(e, d.ft_z, m.ft_z, m.face_rows) && load(e, d.ft_a, m.ft_a, m.face_rows) &&
              load(e, d.ft_r, m.ft_r, m.face_rows) && load(e, d.ft_n, m.ft_n, m.face_rows) &&
              load(e, d.ft_k, m.ft_k, m.face_rows) && load(e, d.cf_ptr, m.cf_ptr, nc + 1) &&
              load(e, d.cf_face, m.cf_face, m.cf_len) && load(e, d.ct_ptr, m.ct_ptr, nc + 1) &&
              load(e, d.ct_z, m.ct_z, m.cell_rows) && load(e, d.ct_v, m.ct_v, m.cell_rows) &&
              load(e, d.surf, m.surf, nc) && load(e, d.bed, m.bed, nc) && load(e, d.imp_index, m.imp_index, nc) &&
              load(e, d.bfaces, m.bfaces, m.n_bfaces);
    if (!ok) return false;
    if (d.has_tilt) {
        ok = load(e, d.sbm, m.sbm, nc) && load(e, d.cf_cos, m.cf_cos, m.cf_len) && load(e, d.zsa, m.zsa, nf) &&
             load(e, d.zsb, m.zsb, nf);
        if (!ok) return false;
    }
    ok = reserve(e, d.vol, nc) && reserve(e, d.eta, nc) && reserve(e, d.eta_prev, nc) && reserve(e, d.s_area, nc) &&
         reserve(e, d.u, nf) && reserve(e, d.qlag, nf) && reserve(e, d.src, nc) && reserve(e, d.imposed, 3 * (size_t)d.nimp) &&
         reserve(e, d.flags_old, nc) && reserve(e, d.flags, nc) && reserve(e, d.ok, nc) && reserve(e, d.uxy, 2 * nc) &&
         reserve(e, d.adv, 5 * nc) && reserve(e, d.fw, 6 * nf) && reserve(e, d.lim, 2 * nc) && reserve(e, d.gain, d.nbf);
    if (!ok) return false;
    ok = zero(e, d.vol, nc) && zero(e, d.eta, nc) && zero(e, d.eta_prev, nc) && zero(e, d.s_area, nc) && zero(e, d.u, nf) &&
         zero(e, d.qlag, nf) && zero(e, d.src, nc) && zero(e, d.imposed, 3 * (size_t)d.nimp) && zero(e, d.flags_old, nc) &&
         zero(e, d.flags, nc) && zero(e, d.ok, nc) && zero(e, d.uxy, 2 * nc) && zero(e, d.adv, 5 * nc) &&
         zero(e, d.fw, 6 * nf) && zero(e, d.lim, 2 * nc) && zero(e, d.gain, d.nbf);
    if (!ok) return false;
    const uint32_t most = d.nc > d.nf ? d.nc : d.nf;
    e.blocks_max = blocks_of(most);
    if (e.on_device) {
        if (!reserve(e, e.part_d, e.blocks_max) || !reserve(e, e.part_u, 2 * (size_t)e.blocks_max)) return false;
        e.h_part_d.resize(e.blocks_max);
        e.h_part_u.resize(2 * (size_t)e.blocks_max);
    }
    e.h_gain.resize(d.nbf);
    return true;
}

Engine* as_engine(void* p) { return static_cast<Engine*>(p); }

}  // namespace fu_m2_engine

using namespace fu_m2_engine;

// ---------------------------------------------------------------------------------------------
// C ABI.
// ---------------------------------------------------------------------------------------------
extern "C" {

int fu_gpu_m2_abi_version(void) { return FU_GPU_M2_ABI_VERSION; }

int fu_gpu_m2_built_with_fmad(void) {
#if defined(FU_M2_FMAD)
    return 1;
#else
    return 0;
#endif
}

void* fu_gpu_m2_create(const fu_gpu_m2_mesh* mesh, const fu_gpu_m2_config* config, int device, char* err, size_t err_len) {
    const auto say = [&](const std::string& s) {
        if (err && err_len > 0) std::snprintf(err, err_len, "%s", s.c_str());
    };
    if (!mesh || !config) {
        say("a mesh and a configuration are required");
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
        if (!cuda_ok(*e, cudaGetDeviceCount(&count), "count devices") || device >= count) {
            say(e->error.empty() ? "no such CUDA device" : e->error);
            delete e;
            return nullptr;
        }
        if (!device_scope.enter(*e)) {
            say(e->error);
            delete e;
            return nullptr;
        }
#else
        say("this build has no CUDA: only the host reference (device < 0) exists");
        delete e;
        return nullptr;
#endif
    }
    if (!build(*e, *mesh, *config)) {
        say(e->error);
        fu_gpu_m2_destroy(e);
        return nullptr;
    }
    say("");
    return e;
}

void fu_gpu_m2_destroy(void* engine) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return;
    if (!device_scope.enter(*e)) return;
#if M2_CUDA
    if (e->on_device) cudaStreamSynchronize(nullptr);
#endif
    for (void* p : e->owned) release(*e, p);
    release(*e, e->d.idx);
    release(*e, e->d.val);
    delete e;
}

const char* fu_gpu_m2_last_error(void* engine) {
    Engine* e = as_engine(engine);
    return e ? e->error.c_str() : "no engine";
}

int fu_gpu_m2_on_device(void* engine) {
    Engine* e = as_engine(engine);
    return e && e->on_device ? 1 : 0;
}

int fu_gpu_m2_write_state(void* engine, const double* vol, const double* eta, const double* eta_prev, const double* s_area,
                          const double* u, const double* qlag, const uint8_t* flags) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!vol || !eta || !eta_prev || !s_area || !u || !qlag || !flags) return fail(*e, "a state array is missing") ? 0 : 2;
    Dev& d = e->d;
    const bool ok = device_scope.enter(*e) && put(*e, d.vol, vol, d.nc) && put(*e, d.eta, eta, d.nc) && put(*e, d.eta_prev, eta_prev, d.nc) &&
                    put(*e, d.s_area, s_area, d.nc) && put(*e, d.u, u, d.nf) && put(*e, d.qlag, qlag, d.nf) &&
                    put(*e, d.flags_old, flags, d.nc);
    return ok ? 0 : 3;
}

int fu_gpu_m2_read_state(void* engine, double* vol, double* eta, double* eta_prev, double* s_area, double* u, double* qlag,
                         uint8_t* flags) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!vol || !eta || !eta_prev || !s_area || !u || !qlag || !flags) return fail(*e, "a state array is missing") ? 0 : 2;
    Dev& d = e->d;
    const bool ok = device_scope.enter(*e) && get(*e, vol, d.vol, d.nc) && get(*e, eta, d.eta, d.nc) && get(*e, eta_prev, d.eta_prev, d.nc) &&
                    get(*e, s_area, d.s_area, d.nc) && get(*e, u, d.u, d.nf) && get(*e, qlag, d.qlag, d.nf) &&
                    get(*e, flags, d.flags_old, d.nc);
    return ok ? 0 : 3;
}

int fu_gpu_m2_set_source(void* engine, const double* src) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!src) return fail(*e, "a source array is missing") ? 0 : 2;
    return device_scope.enter(*e) && put(*e, e->d.src, src, e->d.nc) ? 0 : 3;
}

int fu_gpu_m2_set_imposed(void* engine, const double* vals) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!vals && e->d.nimp > 0) return fail(*e, "the imposed values are missing") ? 0 : 2;
    return device_scope.enter(*e) && put(*e, e->d.imposed, vals, 3 * (size_t)e->d.nimp) ? 0 : 3;
}

int fu_gpu_m2_begin(void* engine, double dt, uint64_t* flagged, uint64_t* wet) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!flagged || !wet) return fail(*e, "begin needs somewhere to put its counts") ? 0 : 2;
    *flagged = 0;
    *wet = 0;
    e->d.dt = dt;
    if (!device_scope.enter(*e) || !faces(*e)) return 3;
    if (e->d.semi) {
        uint64_t wet_cells = 0;
        if (!run_count(*e, "K4 selection kernel", e->d.nc, BodySelect(), *flagged, wet_cells)) return 3;
        *wet = wet_cells;
    }
    return 0;
}

int fu_gpu_m2_read_flags(void* engine, uint8_t* out) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!out) return fail(*e, "read_flags needs somewhere to put them") ? 0 : 2;
    return device_scope.enter(*e) && get(*e, out, e->d.flags, e->d.nc) ? 0 : 3;
}

static int gather(Engine* e, const uint32_t* idx, uint64_t n, double* out, bool cells) {
    if (!e) return 1;
    if (n == 0) return 0;
    if (!idx || !out) return fail(*e, "a gather needs its indexes and somewhere to put the values") ? 0 : 2;
    const uint32_t limit = cells ? e->d.nc : e->d.nf;
    if (n > limit) return fail(*e, "a gather names more elements than there are") ? 0 : 2;
    for (uint64_t k = 0; k < n; ++k)
        if (idx[k] >= limit) return fail(*e, "a gather names an element that is not in the mesh") ? 0 : 2;
    Mode2DeviceScope device_scope;
    if (!device_scope.enter(*e) || !stage(*e, n, 4) || !put(*e, e->d.idx, idx, n)) return 3;
    const bool ran = cells ? run_each(*e, "cell gather kernel", (uint32_t)n, BodyPackCells())
                           : run_each(*e, "face gather kernel", (uint32_t)n, BodyPackFaces());
    return ran && get(*e, out, e->d.val, 4 * (size_t)n) ? 0 : 3;
}

int fu_gpu_m2_gather_faces(void* engine, const uint32_t* idx, uint64_t n, double* out) {
    return gather(as_engine(engine), idx, n, out, false);
}

int fu_gpu_m2_gather_cells(void* engine, const uint32_t* idx, uint64_t n, double* out) {
    return gather(as_engine(engine), idx, n, out, true);
}

int fu_gpu_m2_scatter_faces(void* engine, const uint32_t* idx, uint64_t n, const double* val) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (n == 0) return 0;
    if (!idx || !val) return fail(*e, "a write-back needs its indexes and values") ? 0 : 2;
    if (n > e->d.nf) return fail(*e, "a write-back names more faces than there are") ? 0 : 2;
    for (uint64_t k = 0; k < n; ++k)
        if (idx[k] >= e->d.nf) return fail(*e, "a write-back names a face that is not in the mesh") ? 0 : 2;
    const bool ok = device_scope.enter(*e) && stage(*e, n, 2) && put(*e, e->d.idx, idx, n) && put(*e, e->d.val, val, 2 * (size_t)n) &&
                    run_each(*e, "face write-back kernel", (uint32_t)n, BodyUnpackFaces());
    return ok ? 0 : 3;
}

int fu_gpu_m2_finish(void* engine, double dt, double* rate_max, double* boundary_in, uint64_t* limited) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!rate_max || !boundary_in || !limited) return fail(*e, "finish needs somewhere to put its results") ? 0 : 2;
    Dev& d = e->d;
    d.dt = dt;
    uint64_t unused = 0;
    if (!device_scope.enter(*e) || !run_each(*e, "K5 limiter kernel", d.nc, BodyLimitA()) ||
        !run_count(*e, "K6 limiter kernel", d.nc, BodyLimitB(), *limited, unused))
        return 3;
    if (!run_each(*e, "boundary gain kernel", d.nbf, BodyGain()) || !get(*e, e->h_gain.data(), d.gain, d.nbf)) return 3;
    double sum = 0.0;
    for (uint32_t k = 0; k < d.nbf; ++k) sum = sum + e->h_gain[k];  // in face order, as the CPU engine sums
    *boundary_in = sum;
    if (!run_each(*e, "K7 update kernel", d.nc, BodyUpdate()) || !run_max(*e, "K8 face kernel", d.nf, BodyFinishFace(), *rate_max))
        return 3;
    if (d.semi && !run_each(*e, "backbone kernel", d.nc, BodyKeepBackbone())) return 3;
    return 0;
}

int fu_gpu_m2_probe_rate(void* engine, double* rate) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!rate) return fail(*e, "probe_rate needs somewhere to put the rate") ? 0 : 2;
    e->d.dt = 0.0;
    return device_scope.enter(*e) && faces(*e) && run_max(*e, "wave rate kernel", e->d.nf, BodyProbe(), *rate) ? 0 : 3;
}

int fu_gpu_m2_memory(void* engine, uint64_t* engine_bytes, uint64_t* device_free, uint64_t* device_total) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (engine_bytes) *engine_bytes = e->bytes;
    size_t free_b = 0, total_b = 0;
#if M2_CUDA
    if (e->on_device && (!device_scope.enter(*e) || !cuda_ok(*e, cudaMemGetInfo(&free_b, &total_b), "device memory"))) return 3;
#endif
    if (device_free) *device_free = free_b;
    if (device_total) *device_total = total_b;
    return 0;
}

int fu_gpu_m2_device_name(void* engine, char* out, size_t len) {
    Engine* e = as_engine(engine);
    if (!e) return 1;
    if (!out || len == 0) return fail(*e, "device_name needs somewhere to put the name") ? 0 : 2;
#if M2_CUDA
    if (e->on_device) {
        cudaDeviceProp prop;
        if (!cuda_ok(*e, cudaGetDeviceProperties(&prop, e->device), "device properties")) return 3;
        std::snprintf(out, len, "%s", prop.name);
        return 0;
    }
#endif
    std::snprintf(out, len, "host");
    return 0;
}

int fu_gpu_m2_sync(void* engine) {
    Mode2DeviceScope device_scope;
    Engine* e = as_engine(engine);
    if (!e) return 1;
#if M2_CUDA
    if (e->on_device) return device_scope.enter(*e) && cuda_ok(*e, cudaDeviceSynchronize(), "synchronize") ? 0 : 3;
#endif
    return 0;
}

}  // extern "C"
