//! The per-cell and per-face kernels of a Mode 2 step.
//!
//! Every kernel is a pure function of one cell or one face: it reads its neighbours and writes
//! only its own values (gather only, no scatter). `swe_mode2_engine.cu` holds the same kernels
//! with the same operations in the same order, on `__dadd_rn` / `__dmul_rn`, so a CPU step and a
//! GPU step give the same bits. Only `+ - * / sqrt` on doubles are used: all are correctly
//! rounded on both sides. There is no `pow`, no `cbrt`, no `min`/`max` library call.
//!
//! When you change an expression here, change it in the `.cu` file too, and keep the order.

use crate::config::Config;
use crate::mesh::Mesh;
use crate::proved::{charge, donor, hll, ktab, secant};

/// A face at or below this hydraulic radius is closed.
pub const RMIN: f64 = 1.0e-6;
/// Stands for "no slope seen" in the tilt limiter.
const HUGE: f64 = 1.0e300;
/// The price of an imposed neighbour as a share of the cell's own: it is not an unknown.
const IMPOSED_PRICE: f64 = 9.313225746154785e-10;

/// Backbone flag of a cell: its faces are implicit.
pub const FLAG_BACKBONE: u8 = 1;
/// The cell entered or left the backbone in this step (or is in the lower band): its explicit
/// faces are damped.
pub const FLAG_BAND: u8 = 2;

/// Cube root by Halley's iteration from a bit-pattern seed: the same bits wherever it runs.
/// `x` is positive and normal. Not correctly rounded (a few ulp), but deterministic.
#[inline(always)]
pub fn cbrt_det(x: f64) -> f64 {
    let hi = (x.to_bits() >> 32) as u32;
    let mut t = f64::from_bits(((hi / 3 + 715_094_163) as u64) << 32);
    for _ in 0..4 {
        let t3 = t * t * t;
        t = t * (t3 + (x + x)) / ((t3 + t3) + x);
    }
    t
}

/// Stage and storage slope `dV/dz` of a cell holding `vol >= 0`. The table starts at volume 0.
#[inline(always)]
pub fn cell_inverse(z: &[f32], v: &[f32], surf: f64, vol: f64) -> (f64, f64) {
    let n = z.len();
    let (mut lo, mut hi) = (0usize, n);
    while hi - lo > 1 {
        let m = lo + (hi - lo) / 2;
        if v[m] as f64 <= vol {
            lo = m;
        } else {
            hi = m;
        }
    }
    let (zk, vk) = (z[lo] as f64, v[lo] as f64);
    if lo + 1 == n {
        (zk + (vol - vk) / surf, surf)
    } else {
        let dz = z[lo + 1] as f64 - zk;
        let dv = v[lo + 1] as f64 - vk;
        (zk + (vol - vk) * dz / dv, dv / dz)
    }
}

/// Volume and storage slope of a cell at a stage (host side only: initial state, imposed cells,
/// island solves). At or below the first row the volume is 0 and the slope is the one the cell
/// starts to fill with.
pub fn cell_forward(z: &[f32], v: &[f32], surf: f64, eta: f64) -> (f64, f64) {
    let n = z.len();
    if !((z[0] as f64) < eta) {
        return (0.0, cell_inverse(z, v, surf, 0.0).1);
    }
    let (mut lo, mut hi) = (0usize, n);
    while hi - lo > 1 {
        let m = lo + (hi - lo) / 2;
        if z[m] as f64 <= eta {
            lo = m;
        } else {
            hi = m;
        }
    }
    let (zk, vk) = (z[lo] as f64, v[lo] as f64);
    if lo + 1 == n {
        (vk + (eta - zk) * surf, surf)
    } else {
        let slope = (v[lo + 1] as f64 - vk) / (z[lo + 1] as f64 - zk);
        (vk + (eta - zk) * slope, slope)
    }
}

/// Hydraulic radius and Manning n of a face at a level, given what `ktab::look` found there.
#[inline(always)]
pub fn face_friction(
    z: &[f32],
    a: &[f32],
    r: &[f32],
    nn: &[f32],
    eta: f64,
    at: ktab::Pair,
) -> (f64, f64) {
    let n = z.len();
    if at.interval < 0 {
        return (r[0] as f64, nn[0] as f64);
    }
    let i = at.interval as usize;
    if i + 1 == n {
        let lr = r[i] as f64;
        let rad = if lr > 0.0 {
            lr * at.area / a[i] as f64
        } else {
            eta - z[i] as f64
        };
        return (rad, nn[i] as f64);
    }
    let t = (eta - z[i] as f64) / (z[i + 1] as f64 - z[i] as f64);
    (
        r[i] as f64 + t * (r[i + 1] as f64 - r[i] as f64),
        nn[i] as f64 + t * (nn[i + 1] as f64 - nn[i] as f64),
    )
}

/// The stage a face takes its area at under the HEC-RAS face rule: the higher of the two stages,
/// lowered where the higher cell's bed stands above the lower cell's.
#[inline(always)]
pub fn bed_limited(ea: f64, eb: f64, bed_a: f64, bed_b: f64, crest: f64) -> f64 {
    let (upper, lower, bed_hi, bed_lo) = if ea >= eb {
        (ea, eb, bed_a, bed_b)
    } else {
        (eb, ea, bed_b, bed_a)
    };
    let bd = bed_hi - bed_lo;
    let depth = upper - bed_hi;
    let tr = bd + bd;
    if bd <= 0.0 || upper <= crest || depth >= tr {
        return upper;
    }
    let base = if crest < lower { lower } else { crest };
    let bdep = base - bed_hi;
    let limited = base + (depth * depth - bdep * bdep) / tr;
    let interp = if depth > bd {
        ((tr - depth) * limited + (depth - bd) * upper) / bd
    } else {
        limited
    };
    if interp < upper { interp } else { upper }
}

/// The flow area of a face at the stages of its two cells under the scheme's face rule, without
/// tilt (host side only: the mass flux a moving initial state starts with).
pub fn face_area(m: &Mesh, thrust: bool, eta: &[f64], f: usize) -> f64 {
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let (tz, ta, tk) = (&m.ft_z[lo..hi], &m.ft_a[lo..hi], &m.ft_k[lo..hi]);
    let (width, crest) = (m.width[f], m.crest[f]);
    if thrust {
        let za = if eta[a] < crest { crest } else { eta[a] };
        let zb = if eta[b] < crest { crest } else { eta[b] };
        let pa = ktab::look(tz, ta, tk, width, za);
        let pb = ktab::look(tz, ta, tk, width, zb);
        let straight = pa.interval == pb.interval && pa.interval >= 0;
        secant::secant_area(za, zb, pa.k, pb.k, pa.area, pb.area, straight)
    } else {
        let zs = bed_limited(eta[a], eta[b], m.bed[a], m.bed[b], crest);
        ktab::look(tz, ta, tk, width, zs).area
    }
}

/// What the kernels read of the state.
pub struct View<'a> {
    pub m: &'a Mesh,
    pub c: &'a Config,
    pub dt: f64,
    pub vol: &'a [f64],
    pub eta: &'a [f64],
    pub s_area: &'a [f64],
    pub u: &'a [f64],
    pub qlag: &'a [f64],
    pub src: &'a [f64],
}

/// K1, each cell: Perot's velocity vector from the face-normal velocities.
#[inline(always)]
pub fn k_recon(v: &View, i: usize) -> [f64; 2] {
    let m = v.m;
    let (mut ux, mut uy) = (0.0, 0.0);
    for &e in m.cell_faces(i) {
        let f = (e >> 1) as usize;
        let uf = v.u[f];
        if e & 1 == 0 {
            ux += m.rax[f] * uf;
            uy += m.ray[f] * uf;
        } else {
            ux += m.rbx[f] * uf;
            uy += m.rby[f] * uf;
        }
    }
    [ux, uy]
}

/// K2, each cell: the momentum the last step's inflows carry in (`fx`, `fy`, and the inflow
/// `qin`), the tilt weight `alpha` and the mean depth `hbar`.
#[inline(always)]
pub fn k_adv(v: &View, uxy: &[[f64; 2]], i: usize) -> [f64; 5] {
    let m = v.m;
    let faces = m.cell_faces(i);
    let (mut fx, mut fy, mut qin) = (0.0, 0.0, 0.0);
    for &e in faces {
        let f = (e >> 1) as usize;
        let ql = v.qlag[f];
        let (inflow, nb) = if e & 1 == 0 {
            (-ql, m.cb[f] as usize)
        } else {
            (ql, m.ca[f] as usize)
        };
        if inflow > 0.0 {
            fx += inflow * uxy[nb][0];
            fy += inflow * uxy[nb][1];
            qin += inflow;
        }
    }
    let hbar = v.vol[i] / m.surf[i];
    let mut alpha = 0.0;
    if v.c.tilt && m.has_tilt && m.sbm[i] > 0.0 && v.vol[i] > 0.0 {
        let base = m.cf_ptr[i] as usize;
        let ei = v.eta[i];
        let (mut up, mut dn) = (HUGE, HUGE);
        let (mut nup, mut ndn, mut blocked) = (0u32, 0u32, false);
        for (k, &e) in faces.iter().enumerate() {
            let cs = m.cf_cos[base + k];
            if !(cs > 0.5 || cs < -0.5) {
                continue;
            }
            let f = (e >> 1) as usize;
            let nb = if e & 1 == 0 {
                m.cb[f] as usize
            } else {
                m.ca[f] as usize
            };
            let en = v.eta[nb];
            let top = if ei < en { en } else { ei };
            if !(top > m.crest[f]) {
                blocked = true;
                continue;
            }
            let g = (en - ei) * m.inv_dist[f] / cs;
            if cs > 0.0 {
                if g < up {
                    up = g;
                }
                nup += 1;
            } else {
                if g < dn {
                    dn = g;
                }
                ndn += 1;
            }
        }
        if !blocked && nup > 0 && ndn > 0 && up > 0.0 && dn > 0.0 {
            let mm = if up < dn { up } else { dn };
            let ratio = mm / m.sbm[i];
            alpha = if ratio < 1.0 { ratio } else { 1.0 };
        }
    }
    [fx, fy, qin, alpha, hbar]
}

/// What K3 leaves on a face.
pub const F_USTAR: usize = 0;
pub const F_AREA: usize = 1;
pub const F_GAM: usize = 2;
pub const F_WCH: usize = 3;
pub const F_UNEW: usize = 4;
pub const F_Q: usize = 5;

/// K3, each face: advected velocity, pressure, drag and the mass flux, all explicit.
/// Returns `[ustar, area, gamma, charge weight, new velocity, flux a -> b]`; zeros when closed.
#[inline(always)]
pub fn k_face(v: &View, uxy: &[[f64; 2]], adv: &[[f64; 5]], f: usize) -> [f64; 6] {
    let (m, c, dt) = (v.m, v.c, v.dt);
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let (ea, eb) = (v.eta[a], v.eta[b]);
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let (tz, ta, tk, tr, tn) = (
        &m.ft_z[lo..hi],
        &m.ft_a[lo..hi],
        &m.ft_k[lo..hi],
        &m.ft_r[lo..hi],
        &m.ft_n[lo..hi],
    );
    let (width, crest) = (m.width[f], m.crest[f]);
    let (area, head, rad, nn);
    let (mut aa, mut ab, mut ka, mut kb) = (0.0, 0.0, 0.0, 0.0);
    if c.thrust {
        let (sa, sb) = if c.tilt && m.has_tilt {
            (
                ea + adv[a][3] * (m.zsa[f] + adv[a][4] - ea),
                eb + adv[b][3] * (m.zsb[f] + adv[b][4] - eb),
            )
        } else {
            (ea, eb)
        };
        let za = if sa < crest { crest } else { sa };
        let zb = if sb < crest { crest } else { sb };
        let pa = ktab::look(tz, ta, tk, width, za);
        let pb = ktab::look(tz, ta, tk, width, zb);
        aa = pa.area;
        ab = pb.area;
        ka = pa.k;
        kb = pb.k;
        let straight = pa.interval == pb.interval && pa.interval >= 0;
        area = secant::secant_area(za, zb, ka, kb, aa, ab, straight);
        let (zh, ph) = if za < zb { (zb, pb) } else { (za, pa) };
        (rad, nn) = face_friction(tz, ta, tr, tn, zh, ph);
        head = if area > 0.0 {
            (zb - za) + (aa * (sa - ea) + ab * (eb - sb)) / area
        } else {
            0.0
        };
    } else {
        let zs = bed_limited(ea, eb, m.bed[a], m.bed[b], crest);
        let p = ktab::look(tz, ta, tk, width, zs);
        area = p.area;
        (rad, nn) = face_friction(tz, ta, tr, tn, zs, p);
        head = eb - ea;
    }
    if !(area > 0.0) || !(rad > RMIN) {
        return [0.0; 6];
    }
    let (nx, ny) = (m.nx[f], m.ny[f]);
    let u0 = v.u[f];
    let mut ustar = u0;
    if c.advect {
        let mass = m.beta_a[f] * v.vol[a] + m.beta_b[f] * v.vol[b];
        let ga = adv[a][0] * nx + adv[a][1] * ny;
        let gb = adv[b][0] * nx + adv[b][1] * ny;
        let gsum = m.beta_a[f] * ga + m.beta_b[f] * gb;
        let ssum = m.beta_a[f] * adv[a][2] + m.beta_b[f] * adv[b][2];
        if ssum > 0.0 {
            let lam = dt * ssum;
            ustar = if lam >= mass {
                gsum / ssum
            } else {
                u0 + (dt * gsum - lam * u0) / mass
            };
        }
    }
    let r = ustar - c.gravity * dt * head * m.inv_dist[f];
    let mut gam = 1.0;
    if nn > 0.0 {
        let r43 = rad * cbrt_det(rad);
        let kf = c.gravity * nn * nn * dt / r43;
        let ar = if r < 0.0 { -r } else { r };
        let mut sp = (ar + ar) / (1.0 + (1.0 + 4.0 * kf * ar).sqrt());
        let utx = 0.5 * (uxy[a][0] + uxy[b][0]);
        let uty = 0.5 * (uxy[a][1] + uxy[b][1]);
        let ut = uty * nx - utx * ny;
        let ut2 = ut * ut;
        if ut2 > 0.0 {
            for _ in 0..2 {
                let sq = (sp * sp + ut2).sqrt();
                let fval = sp * (1.0 + kf * sq) - ar;
                let dfv = 1.0 + kf * sq + kf * sp * sp / sq;
                let nsp = sp - fval / dfv;
                sp = if nsp > 0.0 { nsp } else { 0.0 };
            }
        }
        gam = 1.0 / (1.0 + kf * (sp * sp + ut2).sqrt());
    }
    let unew = r * gam;
    let q = if c.hll {
        let wa = if aa > 0.0 {
            (2.0 * c.gravity * ka / aa).sqrt()
        } else {
            0.0
        };
        let wb = if ab > 0.0 {
            (2.0 * c.gravity * kb / ab).sqrt()
        } else {
            0.0
        };
        let wl = if aa > 0.0 { wa } else { wb + wb };
        let wr = if ab > 0.0 { wb } else { wa + wa };
        let (from_l, from_r) = hll::face(aa, unew, wl, ab, unew, wr);
        hll::net(from_l, from_r)
    } else {
        area * unew
    };
    let w = c.gravity * dt * dt * gam * area * m.inv_dist[f];
    let cel = (c.gravity * area / width).sqrt();
    let au = if unew < 0.0 { -unew } else { unew };
    let fr = if cel > 0.0 { au / cel } else { 0.0 };
    let frc = if fr < c.froude_cap { fr } else { c.froude_cap };
    let wch = w * (1.0 + frc) * (1.0 + frc);
    [ustar, area, gam, wch, unew, q]
}

/// K4, each cell (`swe-sx`): can the cell's storage carry the charge of its faces if they all
/// stay explicit? Returns the cell's new flags from its old backbone flag.
#[inline(always)]
pub fn k_select(v: &View, fw: &[[f64; 6]], old: u8, i: usize) -> u8 {
    let (m, c) = (v.m, v.c);
    if m.imp_index[i] >= 0 || !(v.vol[i] > 0.0) {
        return 0;
    }
    let faces = m.cell_faces(i);
    let si = v.s_area[i];
    let mut gmin = 1.0;
    for &e in faces {
        let w = &fw[(e >> 1) as usize];
        if w[F_AREA] > 0.0 && w[F_GAM] < gmin {
            gmin = w[F_GAM];
        }
    }
    let base = (1.0 + gmin) * (1.0 - c.eps) * 0.5;
    let own = 1.0 / si;
    let weight = |k: usize| fw[(faces[k] >> 1) as usize][F_WCH];
    let price = |k: usize| {
        let e = faces[k];
        let f = (e >> 1) as usize;
        let nb = if e & 1 == 0 {
            m.cb[f] as usize
        } else {
            m.ca[f] as usize
        };
        if m.imp_index[nb] >= 0 {
            own * IMPOSED_PRICE
        } else {
            1.0 / v.s_area[nb]
        }
    };
    let n = faces.len();
    let was = old & FLAG_BACKBONE != 0;
    let pass_lo = charge::charged(n, &weight, &price, own, si, 1.0 - c.r_lo * base);
    let (fail_lo, fail_hi) = if pass_lo {
        (false, false)
    } else {
        (
            true,
            !charge::charged(n, &weight, &price, own, si, 1.0 - c.r_hi * base),
        )
    };
    let bb = fail_hi || (was && fail_lo);
    let band = bb != was || (c.band_lo && fail_lo && !bb);
    (if bb { FLAG_BACKBONE } else { 0 }) | (if band { FLAG_BAND } else { 0 })
}

/// The one-way flow out of cell `i` through entry `e` of its face list.
#[inline(always)]
fn out_of(fw: &[[f64; 6]], e: u32) -> f64 {
    let q = fw[(e >> 1) as usize][F_Q];
    let o = if e & 1 == 0 { q } else { -q };
    if o > 0.0 { o } else { 0.0 }
}

/// The one-way flow into cell `i` through entry `e`, and the cell it comes from.
#[inline(always)]
fn into(m: &Mesh, fw: &[[f64; 6]], e: u32) -> (f64, usize) {
    let f = (e >> 1) as usize;
    let q = fw[f][F_Q];
    let (inflow, nb) = if e & 1 == 0 {
        (-q, m.cb[f] as usize)
    } else {
        (q, m.ca[f] as usize)
    };
    (if inflow > 0.0 { inflow } else { 0.0 }, nb)
}

/// K5, each cell: can it afford all its outflows from what it holds now? Such a cell's outflows
/// are certain, and its neighbours may count on them.
#[inline(always)]
pub fn k_limit_a(v: &View, fw: &[[f64; 6]], i: usize) -> u8 {
    let m = v.m;
    if m.imp_index[i] >= 0 {
        return 1;
    }
    let faces = m.cell_faces(i);
    let all = donor::drawn(faces.len(), &|k| out_of(fw, faces[k]), 1.0, v.dt);
    u8::from(all <= v.vol[i])
}

/// K6, each cell: first the gains that are certain (the source, and inflows from cells that
/// afford their outflows), then the proved donor factor on the volume so far.
/// Returns `[volume after the certain gains, factor]`.
#[inline(always)]
pub fn k_limit_b(v: &View, fw: &[[f64; 6]], ok: &[u8], i: usize) -> [f64; 2] {
    let m = v.m;
    if m.imp_index[i] >= 0 {
        return [v.vol[i], 1.0];
    }
    let faces = m.cell_faces(i);
    let n = faces.len();
    let certain = |k: usize| {
        if k == 0 {
            return v.src[i];
        }
        let (inflow, nb) = into(m, fw, faces[k - 1]);
        if ok[nb] != 0 { inflow } else { 0.0 }
    };
    let v1 = donor::new_volume(
        v.vol[i],
        1.0,
        n + 1,
        &|_| 0.0,
        &|_| 1.0,
        &certain,
        &|_| 1.0,
        v.dt,
    );
    let factor = donor::donor_factor(v1, n, &|k| out_of(fw, faces[k]), v.dt);
    [v1, factor]
}

/// K7, each cell: the proved volume update with the remaining inflows, then the stage. A cell
/// whose volume did not change keeps its stage bit for bit (so a lake at rest stays at rest).
/// Returns `[volume, stage, storage slope]`.
#[inline(always)]
pub fn k_update(
    v: &View,
    fw: &[[f64; 6]],
    ok: &[u8],
    lim: &[[f64; 2]],
    imposed: &[[f64; 3]],
    i: usize,
) -> [f64; 3] {
    let m = v.m;
    let ii = m.imp_index[i];
    if ii >= 0 {
        let t = imposed[ii as usize];
        return [t[1], t[0], t[2]];
    }
    let faces = m.cell_faces(i);
    let rest = |k: usize| {
        let (inflow, nb) = into(m, fw, faces[k]);
        if ok[nb] != 0 { 0.0 } else { inflow }
    };
    let theirs = |k: usize| {
        let e = faces[k];
        let f = (e >> 1) as usize;
        lim[if e & 1 == 0 {
            m.cb[f] as usize
        } else {
            m.ca[f] as usize
        }][1]
    };
    let vnew = donor::new_volume(
        lim[i][0],
        lim[i][1],
        faces.len(),
        &|k| out_of(fw, faces[k]),
        &|_| 1.0,
        &rest,
        &theirs,
        v.dt,
    );
    if vnew == v.vol[i] {
        return [vnew, v.eta[i], v.s_area[i]];
    }
    let (z, tv) = m.cell_table(i);
    let (eta, slope) = cell_inverse(z, tv, m.surf[i], vnew);
    [vnew, eta, slope]
}

/// K8, each face: the velocity and flux the limiter left, and the face's wave rate.
/// Returns `[velocity, flux, (|u| + c) / distance]`.
#[inline(always)]
pub fn k_finish(v: &View, fw: &[[f64; 6]], lim: &[[f64; 2]], f: usize) -> [f64; 3] {
    let m = v.m;
    let w = &fw[f];
    let q = w[F_Q];
    let phi = if q > 0.0 {
        lim[m.ca[f] as usize][1]
    } else if q < 0.0 {
        lim[m.cb[f] as usize][1]
    } else {
        1.0
    };
    let unew = phi * w[F_UNEW];
    let au = if unew < 0.0 { -unew } else { unew };
    let cel = (v.c.gravity * w[F_AREA] / m.width[f]).sqrt();
    [unew, phi * q, (au + cel) * m.inv_dist[f]]
}

/// The volume a boundary face moved into its cell that is not imposed, in this step: the very
/// `exchange` of the volume update.
#[inline(always)]
pub fn boundary_gain(v: &View, fw: &[[f64; 6]], lim: &[[f64; 2]], f: usize) -> f64 {
    let m = v.m;
    let q = fw[f][F_Q];
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let (flow, from) = if q > 0.0 { (q, a) } else { (-q, b) };
    let moved = donor::exchange(flow, lim[from][1], v.dt);
    let to = if q > 0.0 { b } else { a };
    if m.imp_index[to] < 0 { moved } else { -moved }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cube_root_is_good_to_a_few_ulp() {
        let mut x = 1.0e-6;
        while x < 1.0e6 {
            let t = cbrt_det(x);
            assert!((t * t * t / x - 1.0).abs() < 1e-15, "{x}");
            assert!((t / x.cbrt() - 1.0).abs() < 1e-15, "{x}");
            x *= 1.37;
        }
        assert_eq!(cbrt_det(8.0), 2.0);
        assert_eq!(cbrt_det(1.0), 1.0);
    }

    #[test]
    fn a_cell_table_reads_the_same_both_ways() {
        let z = [1.0f32, 2.0, 2.5, 4.0];
        let v = [0.0f32, 0.0, 3.0, 12.0];
        let surf = 10.0;
        assert_eq!(cell_inverse(&z, &v, surf, 0.0), (2.0, 6.0));
        assert_eq!(cell_forward(&z, &v, surf, 0.5), (0.0, 6.0));
        assert_eq!(cell_forward(&z, &v, surf, 2.0), (0.0, 6.0));
        assert_eq!(cell_forward(&z, &v, surf, 2.25), (1.5, 6.0));
        assert_eq!(cell_inverse(&z, &v, surf, 1.5), (2.25, 6.0));
        assert_eq!(cell_forward(&z, &v, surf, 3.0), (6.0, 6.0));
        assert_eq!(cell_forward(&z, &v, surf, 5.0), (22.0, 10.0));
        assert_eq!(cell_inverse(&z, &v, surf, 22.0), (5.0, 10.0));
        // one row: a prism
        assert_eq!(cell_forward(&z[..1], &v[..1], 4.0, 1.5), (2.0, 4.0));
        assert_eq!(cell_inverse(&z[..1], &v[..1], 4.0, 2.0), (1.5, 4.0));
        assert_eq!(cell_inverse(&z[..1], &v[..1], 4.0, 0.0), (1.0, 4.0));
    }

    #[test]
    fn the_face_rule_lowers_the_stage_over_a_step_only() {
        // level beds: the higher stage
        assert_eq!(bed_limited(5.0, 3.0, 1.0, 1.0, 1.0), 5.0);
        assert_eq!(bed_limited(3.0, 5.0, 1.0, 1.0, 1.0), 5.0);
        // the higher cell stands on a step of 2: shallow water on it is limited
        let s = bed_limited(3.5, 1.5, 3.0, 1.0, 3.0);
        assert!(s > 3.0 && s < 3.5, "{s}");
        // deep enough on the step: the higher stage again
        assert_eq!(bed_limited(8.0, 1.5, 3.0, 1.0, 3.0), 8.0);
        // at or below the crest: the higher stage (the face is dry anyway)
        assert_eq!(bed_limited(3.0, 1.5, 3.0, 1.0, 3.0), 3.0);
    }

    #[test]
    fn friction_of_a_one_row_face_is_the_depth() {
        let (z, a, r, n) = ([2.0f32], [0.0f32], [0.0f32], [0.03f32]);
        let k = [0.0f64];
        let at = ktab::look(&z, &a, &k, 5.0, 3.5);
        assert_eq!(at.area, 7.5);
        let (rad, nn) = face_friction(&z, &a, &r, &n, 3.5, at);
        assert_eq!(rad, 1.5);
        assert_eq!(nn, 0.03f32 as f64);
    }
}
