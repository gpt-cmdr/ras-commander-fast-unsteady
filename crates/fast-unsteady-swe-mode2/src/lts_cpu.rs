//! The LTS kernels on host threads: the reference the CUDA engine is compared with, bit for bit.
//!
//! `swe_mode2_lts.cu` holds the same kernels with the same operations in the same order. When you
//! change an expression here, change it there too.

use std::sync::Arc;

use crate::backend::par_fill;
use crate::config::State;
use crate::drd::Clusters;
use crate::kernels::{RMIN, bed_limited, cbrt_det, cell_forward, cell_inverse, face_friction};
use crate::lts::{
    Census, DRY_FILM_FRACTION, Eddy, Exact, LEVELS_MAX, Look, LtsBackend, LtsConfig, LtsDriver,
    NO_LIMIT, Plan, Stepping, Tallies, boundary_slots, level_at,
};
use crate::mesh::{FaceTable, Mesh};
use crate::proved::{donor, ktab};
use crate::quarantine::{Mode2Error, UnqualifiedMode2Token};
use crate::structures::{
    BREACH_VALUES, Drawn, DriveEnds, KIND_FLOW, KIND_SLOPE, KIND_STAGE, Opening, face_velocity,
    inner_section, link_flow, special_conductance,
};

/// Stage of an imposed cell: linear in time over the window, in integers up to the one division.
#[inline(always)]
fn imposed_stage(e0: f64, e1: f64, num: u64, den: u64) -> f64 {
    if num >= den {
        e1
    } else {
        e0 + num as f64 / den as f64 * (e1 - e0)
    }
}

#[inline(always)]
fn other(m: &Mesh, e: u32) -> usize {
    let f = (e >> 1) as usize;
    (if e & 1 == 0 { m.cb[f] } else { m.ca[f] }) as usize
}

/// One-way flow out of a cell through entry `e` of its face list.
#[inline(always)]
fn out_of(q: &[f64], e: u32) -> f64 {
    let v = q[(e >> 1) as usize];
    let o = if e & 1 == 0 { v } else { -v };
    if o > 0.0 { o } else { 0.0 }
}

/// One-way flow into it.
#[inline(always)]
fn into(q: &[f64], e: u32) -> f64 {
    let v = q[(e >> 1) as usize];
    let i = if e & 1 == 0 { -v } else { v };
    if i > 0.0 { i } else { 0.0 }
}

/// Whether cell `c` may count on the inflow from `nb` for its whole step: an imposed cell always
/// gives; another must afford its outflows in a step at least as long.
#[inline(always)]
fn counted(m: &Mesh, lc: &[u8], ok: &[u8], nb: usize, c: usize) -> bool {
    m.imp_index[nb] >= 0 || (ok[nb] != 0 && lc[nb] >= lc[c])
}

/// Perot's cell velocity (K1).
#[inline(always)]
fn recon(m: &Mesh, u: &[f64], i: usize) -> [f64; 2] {
    let (mut ux, mut uy) = (0.0, 0.0);
    for &e in m.cell_faces(i) {
        let f = (e >> 1) as usize;
        let uf = u[f];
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

/// Momentum the last inflows carry into cell `i`, and that inflow (K2 without the tilt).
#[inline(always)]
fn carried(m: &Mesh, qlag: &[f64], uxy: &[[f64; 2]], i: usize) -> [f64; 3] {
    let (mut fx, mut fy, mut qin) = (0.0, 0.0, 0.0);
    for &e in m.cell_faces(i) {
        let ql = qlag[(e >> 1) as usize];
        let inflow = if e & 1 == 0 { -ql } else { ql };
        if inflow > 0.0 {
            let nb = other(m, e);
            fx += inflow * uxy[nb][0];
            fy += inflow * uxy[nb][1];
            qin += inflow;
        }
    }
    [fx, fy, qin]
}

/// Size of the strain rate of a cell, from the mean velocities on its faces (Green-Gauss). A closed
/// face or one on the edge of the area adds nothing.
#[inline(always)]
fn strain(m: &Mesh, uxy: &[[f64; 2]], i: usize) -> f64 {
    let nf0 = m.first_special();
    let (mut xx, mut xy, mut yx, mut yy) = (0.0, 0.0, 0.0, 0.0);
    for &e in m.cell_faces(i) {
        let f = (e >> 1) as usize;
        if f >= nf0 {
            continue;
        }
        let nb = other(m, e);
        let half = if e & 1 == 0 {
            0.5 * m.width[f]
        } else {
            -0.5 * m.width[f]
        };
        let du = (uxy[nb][0] - uxy[i][0]) * half;
        let dv = (uxy[nb][1] - uxy[i][1]) * half;
        xx += du * m.nx[f];
        xy += du * m.ny[f];
        yx += dv * m.nx[f];
        yy += dv * m.ny[f];
    }
    let shear = xy + yx;
    (2.0 * (xx * xx + yy * yy) + shear * shear).sqrt() / m.surf[i]
}

/// What a face's eddy viscosity reads of the state.
struct Mixing<'a> {
    m: &'a Mesh,
    g: f64,
    film: f64,
    eddy: Eddy,
    vol: &'a [f64],
    eta: &'a [f64],
    uxy: &'a [[f64; 2]],
    shear: &'a [f64],
}

/// `nu A / d` of a face: the volume per time over which its two cells share momentum. None between
/// cells that hold no more than a film, or through a closed face or one on the edge of the area.
#[inline(always)]
fn exchange_rate(w: &Mixing, f: usize) -> f64 {
    let m = w.m;
    if f >= m.first_special() {
        return 0.0;
    }
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    if !(w.vol[a] > w.film * m.surf[a]) || !(w.vol[b] > w.film * m.surf[b]) {
        return 0.0;
    }
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let (tz, ta) = (&m.ft_z[lo..hi], &m.ft_a[lo..hi]);
    let zs = bed_limited(w.eta[a], w.eta[b], m.bed[a], m.bed[b], m.crest[f]);
    let p = ktab::look(tz, ta, &m.ft_k[lo..hi], m.width[f], zs);
    let (rad, nn) = face_friction(tz, ta, &m.ft_r[lo..hi], &m.ft_n[lo..hi], zs, p);
    if !(p.area > 0.0) || !(rad > RMIN) {
        return 0.0;
    }
    let depth = p.area / m.width[f];
    let vx = 0.5 * (w.uxy[a][0] + w.uxy[b][0]);
    let vy = 0.5 * (w.uxy[a][1] + w.uxy[b][1]);
    let v2 = vx * vx + vy * vy;
    let mut nu = 0.0;
    if v2 > 0.0 {
        let along = vx * m.nx[f] + vy * m.ny[f];
        let share = along * along / v2;
        let mix = w.eddy.longitudinal * share + w.eddy.transverse * (1.0 - share);
        // u* = |V| sqrt(g) n / R^(1/6)
        let drag = (w.g * v2).sqrt() * nn / cbrt_det(rad).sqrt();
        nu = mix * depth * drag;
    }
    let spin = 0.5 * (m.surf[a] * w.shear[a] + m.surf[b] * w.shear[b]);
    nu += w.eddy.smagorinsky * w.eddy.smagorinsky * spin;
    // No eddy is longer than the cells are apart, nor faster than half a wave.
    let most = 0.25 * (w.g * depth).sqrt() / m.inv_dist[f];
    if !(nu < most) {
        nu = most;
    }
    nu * p.area * m.inv_dist[f]
}

/// Momentum per time cell `i` takes from its neighbours by eddies.
#[inline(always)]
fn mixed(m: &Mesh, visc: &[f64], uxy: &[[f64; 2]], i: usize) -> [f64; 2] {
    let (mut fx, mut fy) = (0.0, 0.0);
    for &e in m.cell_faces(i) {
        let k = visc[(e >> 1) as usize];
        if k > 0.0 {
            let nb = other(m, e);
            fx += k * (uxy[nb][0] - uxy[i][0]);
            fy += k * (uxy[nb][1] - uxy[i][1]);
        }
    }
    [fx, fy]
}

/// Flow area of a face as the stages stand.
#[inline(always)]
fn open_area(m: &Mesh, eta: &[f64], f: usize) -> f64 {
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let zs = bed_limited(eta[a], eta[b], m.bed[a], m.bed[b], m.crest[f]);
    ktab::look(
        &m.ft_z[lo..hi],
        &m.ft_a[lo..hi],
        &m.ft_k[lo..hi],
        m.width[f],
        zs,
    )
    .area
}

/// The state a face kernel reads.
struct Around<'a> {
    m: &'a Mesh,
    g: f64,
    advect: bool,
    vol: &'a [f64],
    eta: &'a [f64],
    uxy: &'a [[f64; 2]],
    adv: &'a [[f64; 3]],
    /// Momentum per time each cell takes by eddies.
    mix: Option<&'a [[f64; 2]]>,
}

/// K3 of `swe-sx`: velocity and flux of a face after `dt`. The operations are the ones of
/// [`crate::kernels::k_face`] that these two numbers need, in its order.
#[inline(always)]
fn drive(w: &Around, u0: f64, dt: f64, f: usize) -> [f64; 2] {
    let (m, g, adv) = (w.m, w.g, w.adv);
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let (ea, eb) = (w.eta[a], w.eta[b]);
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let (tz, ta) = (&m.ft_z[lo..hi], &m.ft_a[lo..hi]);
    let zs = bed_limited(ea, eb, m.bed[a], m.bed[b], m.crest[f]);
    let p = ktab::look(tz, ta, &m.ft_k[lo..hi], m.width[f], zs);
    let (rad, nn) = face_friction(tz, ta, &m.ft_r[lo..hi], &m.ft_n[lo..hi], zs, p);
    let area = p.area;
    if !(area > 0.0) || !(rad > RMIN) {
        return [0.0; 2];
    }
    let (nx, ny) = (m.nx[f], m.ny[f]);
    let mut ustar = u0;
    if w.advect {
        let ssum = m.beta_a[f] * adv[a][2] + m.beta_b[f] * adv[b][2];
        if ssum > 0.0 {
            let mass = m.beta_a[f] * w.vol[a] + m.beta_b[f] * w.vol[b];
            let ga = adv[a][0] * nx + adv[a][1] * ny;
            let gb = adv[b][0] * nx + adv[b][1] * ny;
            let gsum = m.beta_a[f] * ga + m.beta_b[f] * gb;
            let lam = dt * ssum;
            ustar = if lam >= mass {
                gsum / ssum
            } else {
                u0 + (dt * gsum - lam * u0) / mass
            };
        }
    }
    if let Some(mix) = w.mix {
        let mass = m.beta_a[f] * w.vol[a] + m.beta_b[f] * w.vol[b];
        if mass > 0.0 {
            let ga = mix[a][0] * nx + mix[a][1] * ny;
            let gb = mix[b][0] * nx + mix[b][1] * ny;
            ustar += dt * (m.beta_a[f] * ga + m.beta_b[f] * gb) / mass;
        }
    }
    let head = eb - ea;
    let r = ustar - g * dt * head * m.inv_dist[f];
    let mut gam = 1.0;
    if nn > 0.0 {
        let r43 = rad * cbrt_det(rad);
        let kf = g * nn * nn * dt / r43;
        let ar = if r < 0.0 { -r } else { r };
        let mut sp = (ar + ar) / (1.0 + (1.0 + 4.0 * kf * ar).sqrt());
        let utx = 0.5 * (w.uxy[a][0] + w.uxy[b][0]);
        let uty = 0.5 * (w.uxy[a][1] + w.uxy[b][1]);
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
    [unew, area * unew]
}

/// The step limit of a cell in the state as it stands, and the number of its busy faces.
/// `cond` holds `[A/d, A u]` of every face.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_limit(
    m: &Mesh,
    g: f64,
    film: f64,
    vol: f64,
    slope: f64,
    cond: &[[f64; 2]],
    visc: Option<&[f64]>,
    busy: &[u8],
    i: usize,
) -> [f64; 2] {
    let (mut sum, mut out, mut at_work) = (0.0, 0.0, 0.0);
    let mut mix = 0.0;
    for &e in m.cell_faces(i) {
        if let Some(visc) = visc {
            mix += visc[(e >> 1) as usize];
        }
        at_work += f64::from(busy[(e >> 1) as usize]);
        let c = &cond[(e >> 1) as usize];
        sum += c[0];
        let o = if e & 1 == 0 { c[1] } else { -c[1] };
        if o > 0.0 {
            out += o;
        }
    }
    if m.imp_index[i] >= 0 {
        return [NO_LIMIT, at_work];
    }
    let mut rate = (g * sum / (slope + slope)).sqrt();
    if vol > DRY_FILM_FRACTION * slope * film {
        rate += out / (vol + slope * film);
        if visc.is_some() {
            rate += (mix + mix) / (vol + slope * film);
        }
    }
    [if rate > 0.0 { 1.0 / rate } else { NO_LIMIT }, at_work]
}

/// Whether the water of cell `i` stands ready to deepen a neighbour by more than the share
/// `front` of its depth: `i` is behind a bore or a wetting front.
#[inline(always)]
fn leads(m: &Mesh, eta: &[f64], cond: &[[f64; 2]], (front, film): (f64, f64), i: usize) -> bool {
    let own = eta[i] - m.bed[i];
    let nf0 = m.first_special() as u32;
    for &e in m.cell_faces(i) {
        if e >> 1 >= nf0 || !(cond[(e >> 1) as usize][0] > 0.0) {
            continue;
        }
        let nb = other(m, e);
        let there = eta[nb] - m.bed[nb];
        let over = eta[i] - m.bed[nb];
        let comes = if over < own { over } else { own };
        if comes > film && comes > there + front * there {
            return true;
        }
    }
    false
}

/// The kernels of one storm on host threads.
pub struct LtsCpu {
    mesh: Arc<Mesh>,
    cfg: LtsConfig,
    vol: Vec<f64>,
    eta: Vec<f64>,
    slope: Vec<f64>,
    /// Velocity and flux of each face with the limiter's share taken ...
    u: Vec<f64>,
    qlag: Vec<f64>,
    /// ... and before it.
    un: Vec<f64>,
    q: Vec<f64>,
    uxy: Vec<[f64; 2]>,
    adv: Vec<[f64; 3]>,
    ok: Vec<u8>,
    phi: Vec<f64>,
    /// Volume of a cell once its certain gains are in.
    v1: Vec<f64>,
    /// Volume a donor on shorter steps let through a face since the acceptor's step began.
    acc: Vec<f64>,
    src: Vec<f64>,
    cond: Vec<[f64; 2]>,
    /// Whether a face is open or still carries something from its last step.
    busy: Vec<u8>,
    /// Step limit of each cell, and the number of its busy faces.
    limit: Vec<[f64; 2]>,
    limit0: Vec<f64>,
    lc: Vec<u8>,
    lf: Vec<u8>,
    /// Cells and faces by level, and how many have a level up to `z`.
    cells: Vec<u32>,
    faces: Vec<u32>,
    cells_to: [usize; LEVELS_MAX],
    faces_to: [usize; LEVELS_MAX],
    span_us: u64,
    e0: Vec<f64>,
    e1: Vec<f64>,
    ends: DriveEnds,
    breach: Vec<Opening>,
    /// How fast the flow of each special face follows its stages.
    follow: Vec<f64>,
    /// Strain rate of each cell, `nu A / d` of each face, and the momentum each cell takes by it
    /// (empty without eddy viscosity).
    shear: Vec<f64>,
    visc: Vec<f64>,
    mix: Vec<[f64; 2]>,
    bslot: Vec<i32>,
    gain: Vec<Exact>,
    clusters: Clusters,
    start: Vec<[f64; 2]>,
    in_cluster: Vec<bool>,
    saved: [Vec<f64>; 5],
    saved_gain: Vec<Exact>,
    limited: u64,
    drd_cut: u64,
}

impl LtsCpu {
    pub fn new(mesh: Arc<Mesh>, cfg: LtsConfig, st: &State) -> Result<Self, Mode2Error> {
        cfg.check()?;
        let (nc, nf) = (mesh.nc, mesh.nf);
        if [st.vol.len(), st.eta.len(), st.s_area.len()] != [nc; 3]
            || [st.u.len(), st.qlag.len()] != [nf; 2]
        {
            return Err(Mode2Error::Input("the state does not fit the mesh".into()));
        }
        let (bslot, slots) = boundary_slots(&mesh);
        let (ec, ef) = if cfg.eddy.is_some() { (nc, nf) } else { (0, 0) };
        let driven = mesh.specials.kind.len();
        let mut me = Self {
            vol: st.vol.clone(),
            eta: st.eta.clone(),
            slope: st.s_area.clone(),
            u: st.u.clone(),
            qlag: st.qlag.clone(),
            un: st.u.clone(),
            q: st.qlag.clone(),
            uxy: vec![[0.0; 2]; nc],
            adv: vec![[0.0; 3]; nc],
            ok: vec![1; nc],
            phi: vec![1.0; nc],
            v1: vec![0.0; nc],
            acc: vec![0.0; nf],
            src: vec![0.0; nc],
            cond: vec![[0.0; 2]; nf],
            busy: vec![0; nf],
            limit: vec![[NO_LIMIT, 0.0]; nc],
            limit0: vec![NO_LIMIT; nc],
            lc: vec![0; nc],
            lf: vec![0; nf],
            cells: Vec::new(),
            faces: Vec::new(),
            cells_to: [0; LEVELS_MAX],
            faces_to: [0; LEVELS_MAX],
            span_us: 0,
            e0: vec![0.0; mesh.imposed.len()],
            e1: vec![0.0; mesh.imposed.len()],
            ends: DriveEnds {
                q0: vec![0.0; driven],
                q1: vec![0.0; driven],
                open0: vec![0.0; mesh.specials.series],
                open1: vec![0.0; mesh.specials.series],
            },
            breach: vec![[0.0; BREACH_VALUES]; mesh.specials.links.len()],
            follow: vec![0.0; driven],
            shear: vec![0.0; ec],
            visc: vec![0.0; ef],
            mix: vec![[0.0; 2]; ec],
            bslot,
            gain: vec![Exact::default(); slots],
            clusters: Clusters::default(),
            start: Vec::new(),
            in_cluster: vec![false; nc],
            saved: std::array::from_fn(|_| Vec::new()),
            saved_gain: Vec::new(),
            limited: 0,
            drd_cut: 0,
            mesh,
            cfg,
        };
        me.reconstruct_all();
        Ok(me)
    }

    /// An engine for one storm on host threads.
    pub fn driver(
        token: &UnqualifiedMode2Token,
        mesh: Arc<Mesh>,
        cfg: LtsConfig,
        st: &State,
    ) -> Result<LtsDriver<Self>, Mode2Error> {
        let be = Self::new(mesh.clone(), cfg.clone(), st)?;
        LtsDriver::new(token, &mesh, cfg, be)
    }

    fn reconstruct_all(&mut self) {
        let (m, u) = (&*self.mesh, &self.u);
        par_fill(&mut self.uxy, self.cfg.threads, |i| recon(m, u, i));
    }

    /// The exchange rates of faces, in their order.
    fn exchange_rates(&self, m: &Mesh, eddy: Eddy, faces: &[u32]) -> Vec<f64> {
        let w = Mixing {
            m,
            g: self.cfg.gravity,
            film: self.cfg.film,
            eddy,
            vol: &self.vol,
            eta: &self.eta,
            uxy: &self.uxy,
            shear: &self.shear,
        };
        let mut out = vec![0.0; faces.len()];
        par_fill(&mut out, self.cfg.threads, |k| {
            exchange_rate(&w, faces[k] as usize)
        });
        out
    }

    /// `[velocity, flow]` of special face `k` at level `l` from base step `m` on; none for a face
    /// the momentum equation keeps. A flow that is given goes linearly over the window, and a step
    /// takes it at its middle, so that the steps add up to the whole of it.
    fn given(&self, m: &Mesh, k: usize, step: u32, plan: &Plan) -> Option<[f64; 3]> {
        let s = &m.specials;
        let f = m.first_special() + k;
        let g = self.cfg.gravity;
        if s.kind[k] == KIND_STAGE {
            return None;
        }
        let steps = u64::from(self.cfg.substeps());
        let num = 2 * (plan.t_us * steps + u64::from(step) * plan.us) + (plan.us << self.lf[f]);
        let share = num as f64 / (2 * self.span_us * steps) as f64;
        let between = |a: f64, b: f64| a + share * (b - a);
        let own = self.eta[m.cb[f] as usize];
        let [area, carry] = inner_section(m, f, own);
        let mut rate = 0.0;
        let q = if s.kind[k] == KIND_FLOW {
            between(self.ends.q0[k], self.ends.q1[k])
        } else if s.kind[k] == KIND_SLOPE {
            -(carry * s.root[k])
        } else {
            let opened = |i: usize| between(self.ends.open0[i], self.ends.open1[i]);
            let all = link_flow(m, g, k, &self.eta, &self.vol, opened, &self.breach);
            rate = all.rate;
            all.q
        };
        Some([face_velocity(g, m.width[f], area, q), q, rate])
    }

    /// Starts the steps of every element at a level up to `z` at base step `m`: advection, fluxes,
    /// and the share the limiter allows each cell for its step ahead.
    fn open(&mut self, z: usize, m: u32, plan: &Plan) {
        let dtl = &plan.dtl;
        let mesh = self.mesh.clone();
        let msh = &*mesh;
        let t = self.cfg.threads;
        let cells = &self.cells[..self.cells_to[z]];
        let faces = &self.faces[..self.faces_to[z]];
        if let Some(eddy) = self.cfg.eddy {
            let mut out = vec![0.0; cells.len()];
            let uxy = &self.uxy;
            par_fill(&mut out, t, |k| strain(msh, uxy, cells[k] as usize));
            for (&c, o) in cells.iter().zip(&out) {
                self.shear[c as usize] = *o;
            }
            let out = self.exchange_rates(msh, eddy, faces);
            for (&f, o) in faces.iter().zip(&out) {
                self.visc[f as usize] = *o;
            }
            let mut out = vec![[0.0; 2]; cells.len()];
            let (uxy, visc) = (&self.uxy, &self.visc);
            par_fill(&mut out, t, |k| mixed(msh, visc, uxy, cells[k] as usize));
            for (&c, o) in cells.iter().zip(&out) {
                self.mix[c as usize] = *o;
            }
        }
        if self.cfg.advect {
            let mut out = vec![[0.0; 3]; cells.len()];
            let (qlag, uxy) = (&self.qlag, &self.uxy);
            par_fill(&mut out, t, |k| carried(msh, qlag, uxy, cells[k] as usize));
            for (&c, o) in cells.iter().zip(&out) {
                self.adv[c as usize] = *o;
            }
        }
        {
            let mut out = vec![[0.0; 2]; faces.len()];
            let w = Around {
                m: msh,
                g: self.cfg.gravity,
                advect: self.cfg.advect,
                vol: &self.vol,
                eta: &self.eta,
                uxy: &self.uxy,
                adv: &self.adv,
                mix: self.cfg.eddy.map(|_| &self.mix[..]),
            };
            let (u, lf) = (&self.u, &self.lf);
            par_fill(&mut out, t, |k| {
                let f = faces[k] as usize;
                drive(&w, u[f], dtl[lf[f] as usize], f)
            });
            for (&f, o) in faces.iter().zip(&out) {
                let f = f as usize;
                self.un[f] = o[0];
                self.q[f] = o[1];
                self.u[f] = o[0];
                self.qlag[f] = o[1];
            }
        }
        for k in 0..msh.specials.kind.len() {
            let f = msh.first_special() + k;
            if usize::from(self.lf[f]) > z {
                continue;
            }
            if let Some(o) = self.given(msh, k, m, plan) {
                self.follow[k] = o[2];
                self.un[f] = o[0];
                self.q[f] = o[1];
                self.u[f] = o[0];
                self.qlag[f] = o[1];
            }
        }
        // K5: which cells afford all their outflows from what they hold.
        {
            let mut out = vec![0u8; cells.len()];
            let (vol, q, lc) = (&self.vol, &self.q, &self.lc);
            par_fill(&mut out, t, |k| {
                let c = cells[k] as usize;
                if msh.imp_index[c] >= 0 {
                    return 1;
                }
                let list = msh.cell_faces(c);
                let dt = dtl[lc[c] as usize];
                u8::from(donor::drawn(list.len(), &|j| out_of(q, list[j]), 1.0, dt) <= vol[c])
            });
            for (&c, o) in cells.iter().zip(&out) {
                self.ok[c as usize] = *o;
            }
        }
        // K6: the gains that are certain over the cell's own step, then the donor factor.
        let mut out = vec![[0.0; 2]; cells.len()];
        {
            let (vol, q, lc, ok, src) = (&self.vol, &self.q, &self.lc, &self.ok, &self.src);
            par_fill(&mut out, t, |k| {
                let c = cells[k] as usize;
                if msh.imp_index[c] >= 0 {
                    return [vol[c], 1.0];
                }
                let list = msh.cell_faces(c);
                let dt = dtl[lc[c] as usize];
                let certain = |j: usize| {
                    if j == 0 {
                        return src[c];
                    }
                    let inflow = into(q, list[j - 1]);
                    if inflow > 0.0 && counted(msh, lc, ok, other(msh, list[j - 1]), c) {
                        inflow
                    } else {
                        0.0
                    }
                };
                let v1 = donor::new_volume(
                    vol[c],
                    1.0,
                    list.len() + 1,
                    &|_| 0.0,
                    &|_| 1.0,
                    &certain,
                    &|_| 1.0,
                    dt,
                );
                let phi = donor::donor_factor(v1, list.len(), &|j| out_of(q, list[j]), dt);
                [v1, phi]
            });
        }
        for (&c, o) in cells.iter().zip(&out) {
            let c = c as usize;
            let (phi, was) = (o[1], self.phi[c]);
            self.v1[c] = o[0];
            self.phi[c] = phi;
            if msh.imp_index[c] >= 0 {
                continue;
            }
            self.limited += u64::from(phi < 1.0);
            let (dt, l) = (dtl[self.lc[c] as usize], self.lc[c]);
            for &e in msh.cell_faces(c) {
                let o = out_of(&self.q, e);
                if !(o > 0.0) {
                    continue;
                }
                let f = (e >> 1) as usize;
                if phi < 1.0 || was < 1.0 {
                    self.u[f] = phi * self.un[f];
                    self.qlag[f] = phi * self.q[f];
                }
                let to = self.lc[other(msh, e)];
                if to > l {
                    let moved = donor::exchange(o, phi, dt);
                    let first = m & ((1u32 << to) - 1) == 0;
                    self.acc[f] = if first { moved } else { self.acc[f] + moved };
                }
            }
        }
    }

    /// Ends the steps of every cell at a level up to `z` at base step `m_end`: volume, stage, and
    /// the velocity the next fluxes see.
    fn close(&mut self, z: usize, m_end: u32, plan: &Plan) {
        let mesh = self.mesh.clone();
        let msh = &*mesh;
        let cells = &self.cells[..self.cells_to[z]];
        let steps = u64::from(self.cfg.substeps());
        let num = plan.t_us * steps + u64::from(m_end) * plan.us;
        let den = self.span_us * steps;
        // [volume, stage, slope, boundary gain, velocity]
        let mut out = vec![[0.0; 6]; cells.len()];
        {
            let me = &*self;
            par_fill(&mut out, self.cfg.threads, |k| {
                let c = cells[k] as usize;
                let [v, e, s, gain] = me.fill(msh, c, plan.dtl[me.lc[c] as usize], num, den);
                let w = recon(msh, &me.u, c);
                [v, e, s, gain, w[0], w[1]]
            });
        }
        for (&c, o) in cells.iter().zip(&out) {
            let c = c as usize;
            self.vol[c] = o[0];
            self.eta[c] = o[1];
            self.slope[c] = o[2];
            self.uxy[c] = [o[4], o[5]];
            if self.bslot[c] >= 0 {
                self.gain[self.bslot[c] as usize].add(o[3]);
            }
        }
        for k in 0..self.clusters.len() {
            let first = self.clusters.cell[self.clusters.member_ptr[k] as usize] as usize;
            if self.lc[first] as usize <= z {
                self.drd_cut += u64::from(self.clusters.spread(
                    k,
                    msh,
                    &mut self.start,
                    &mut self.vol,
                    &mut self.eta,
                    &mut self.slope,
                ));
            }
        }
    }

    /// K7: `[volume, stage, slope, volume from boundary faces]` of a cell at the end of its step.
    #[inline(always)]
    fn fill(&self, m: &Mesh, c: usize, dt: f64, num: u64, den: u64) -> [f64; 4] {
        let (z, tv) = m.cell_table(c);
        let ii = m.imp_index[c];
        if ii >= 0 {
            let i = ii as usize;
            let eta = imposed_stage(self.e0[i], self.e1[i], num, den);
            let (vol, slope) = cell_forward(z, tv, m.surf[c], eta);
            return [vol, eta, slope, 0.0];
        }
        let list = m.cell_faces(c);
        let (q, lc) = (&self.q, &self.lc);
        let rest = |j: usize| {
            let inflow = into(q, list[j]);
            if !(inflow > 0.0) {
                return 0.0;
            }
            let nb = other(m, list[j]);
            if counted(m, lc, &self.ok, nb, c) || lc[nb] < lc[c] {
                0.0
            } else {
                inflow
            }
        };
        let theirs = |j: usize| self.phi[other(m, list[j])];
        let mut vnew = donor::new_volume(
            self.v1[c],
            self.phi[c],
            list.len(),
            &|j| out_of(q, list[j]),
            &|_| 1.0,
            &rest,
            &theirs,
            dt,
        );
        // What donors on shorter steps let go while this cell held still.
        for &e in list {
            if into(q, e) > 0.0 {
                let nb = other(m, e);
                if m.imp_index[nb] < 0 && lc[nb] < lc[c] {
                    vnew += self.acc[(e >> 1) as usize];
                }
            }
        }
        let mut gain = 0.0;
        if self.bslot[c] >= 0 {
            for &e in list {
                if m.imp_index[other(m, e)] >= 0 {
                    gain += donor::exchange(into(q, e), 1.0, dt);
                    gain += -donor::exchange(out_of(q, e), self.phi[c], dt);
                }
            }
        }
        if vnew == self.vol[c] {
            return [vnew, self.eta[c], self.slope[c], gain];
        }
        let (eta, slope) = cell_inverse(z, tv, m.surf[c], vnew);
        [vnew, eta, slope, gain]
    }
}

impl LtsBackend for LtsCpu {
    fn name(&self) -> &'static str {
        "cpu-lts"
    }

    fn storms(&self) -> usize {
        1
    }

    fn set_window(
        &mut self,
        _storm: usize,
        span_us: u64,
        e0: &[f64],
        e1: &[f64],
        src: &[f64],
    ) -> Result<(), Mode2Error> {
        if e0.len() != self.e0.len() || e1.len() != self.e1.len() || src.len() != self.mesh.nc {
            return Err(Mode2Error::Input(
                "the forcing does not fit the mesh".into(),
            ));
        }
        self.span_us = span_us;
        self.e0.copy_from_slice(e0);
        self.e1.copy_from_slice(e1);
        self.src.copy_from_slice(src);
        Ok(())
    }

    fn set_drive(&mut self, _storm: usize, ends: &DriveEnds) -> Result<(), Mode2Error> {
        let sizes = |e: &DriveEnds| [e.q0.len(), e.q1.len(), e.open0.len(), e.open1.len()];
        if sizes(ends) != sizes(&self.ends) {
            return Err(Mode2Error::Input("the drive does not fit the mesh".into()));
        }
        self.ends = ends.clone();
        Ok(())
    }

    fn set_breach(&mut self, openings: &[Opening]) -> Result<(), Mode2Error> {
        self.breach.copy_from_slice(openings);
        Ok(())
    }

    fn set_faces(&mut self, faces: &[(u32, FaceTable)]) -> Result<(), Mode2Error> {
        let m = Arc::make_mut(&mut self.mesh);
        for (f, t) in faces {
            m.replace_table(*f as usize, t);
        }
        Ok(())
    }

    fn look(
        &mut self,
        mask: &[bool],
        judge: Option<&[Plan]>,
        out: &mut [Look],
    ) -> Result<(), Mode2Error> {
        if !mask[0] {
            return Ok(());
        }
        let (m, t) = (&*self.mesh, self.cfg.threads);
        let (eta, u) = (&self.eta, &self.u);
        par_fill(&mut self.cond, t, |f| {
            let area = open_area(m, eta, f);
            [area * m.inv_dist[f], area * u[f]]
        });
        // A face whose flow is given is always at work.
        let given = |f: usize| {
            f >= m.first_special() && m.specials.kind[f - m.first_special()] != KIND_STAGE
        };
        for f in m.first_special()..m.nf {
            if given(f) {
                let all = Drawn {
                    q: self.qlag[f],
                    rate: self.follow[f - m.first_special()],
                };
                self.cond[f] = special_conductance(m, self.cfg.gravity, f, eta, &self.slope, all);
            }
        }
        if let Some(eddy) = self.cfg.eddy {
            let uxy = &self.uxy;
            par_fill(&mut self.shear, t, |i| strain(m, uxy, i));
            let w = Mixing {
                m,
                g: self.cfg.gravity,
                film: self.cfg.film,
                eddy,
                vol: &self.vol,
                eta,
                uxy,
                shear: &self.shear,
            };
            par_fill(&mut self.visc, t, |f| exchange_rate(&w, f));
        }
        let visc = self.cfg.eddy.map(|_| &self.visc[..]);
        let (cond, qlag) = (&self.cond, &self.qlag);
        par_fill(&mut self.busy, t, |f| {
            u8::from(cond[f][0] > 0.0 || u[f] != 0.0 || qlag[f] != 0.0 || given(f))
        });
        let (vol, slope, busy) = (&self.vol, &self.slope, &self.busy);
        let (g, film) = (self.cfg.gravity, self.cfg.film);
        par_fill(&mut self.limit, t, |i| {
            step_limit(m, g, film, vol[i], slope[i], cond, visc, busy, i)
        });
        let mut l = Look::default();
        for c in 0..m.nc {
            if self.limit[c][0] < l.least {
                l.least = self.limit[c][0];
            }
            let Some(plans) = judge else {
                continue;
            };
            if m.imp_index[c] >= 0 {
                continue;
            }
            if !(self.vol[c] >= 0.0 && self.vol[c] < NO_LIMIT) {
                l.bad += 1;
                continue;
            }
            let used = plans[0].dtl[self.lc[c] as usize];
            if self.cfg.guard_ratio > 0.0
                && used > self.cfg.guard_ratio * self.limit[c][0]
                && !self.in_cluster[c]
            {
                if self.vol[c] > film * m.surf[c] {
                    l.ratio += 1;
                } else {
                    l.thin += 1;
                }
            }
            if self.cfg.guard_jump > 0.0 {
                let before = &self.saved[1];
                let mut top = before[c];
                for &e in m.cell_faces(c) {
                    let n = before[other(m, e)];
                    if top < n {
                        top = n;
                    }
                }
                l.jump += u64::from(self.eta[c] > top + self.cfg.guard_jump);
            }
        }
        out[0] = l;
        Ok(())
    }

    fn keep(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        if mask[0] {
            for (k, l) in self.limit0.iter_mut().zip(&self.limit) {
                *k = l[0];
            }
        }
        Ok(())
    }

    fn tighten(&mut self, mask: &[bool], least: &mut [f64]) -> Result<(), Mode2Error> {
        if mask[0] {
            least[0] = NO_LIMIT;
            for (k, l) in self.limit0.iter_mut().zip(&self.limit) {
                if l[0] < *k {
                    *k = l[0];
                }
                if *k < least[0] {
                    least[0] = *k;
                }
            }
        }
        Ok(())
    }

    fn save(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        if mask[0] {
            let from = [&self.vol, &self.eta, &self.slope, &self.u, &self.qlag];
            for (to, from) in self.saved.iter_mut().zip(from) {
                to.clone_from(from);
            }
            self.saved_gain.clone_from(&self.gain);
        }
        Ok(())
    }

    fn restore(&mut self, mask: &[bool]) -> Result<(), Mode2Error> {
        if mask[0] {
            let to = [
                &mut self.vol,
                &mut self.eta,
                &mut self.slope,
                &mut self.u,
                &mut self.qlag,
            ];
            for (from, to) in self.saved.iter().zip(to) {
                to.clone_from(from);
            }
            self.gain.clone_from(&self.saved_gain);
            self.reconstruct_all();
        }
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn assign(&mut self, plans: &[Plan], out: &mut [Census]) -> Result<(), Mode2Error> {
        let plan = &plans[0];
        let mesh = self.mesh.clone();
        let m = &*mesh;
        let (t, top, stepping) = (self.cfg.threads, self.cfg.l_max as u8, self.cfg.stepping);
        let mut l0 = vec![0u8; m.nc];
        {
            let (limit0, limit, vol) = (&self.limit0, &self.limit, &self.vol);
            par_fill(&mut l0, t, |i| match stepping {
                Stepping::Global => 0,
                Stepping::GlobalWet => {
                    if limit[i][1] > 0.0 || vol[i] > 0.0 {
                        0
                    } else {
                        top
                    }
                }
                Stepping::Local => {
                    let d = plan.f_cfl * limit0[i];
                    let mut l = 0;
                    while l < top && d >= plan.dtl[l as usize + 1] {
                        l += 1;
                    }
                    l
                }
            });
        }
        let around = |from: &[u8], i: usize| {
            let mut l = from[i];
            for &e in m.cell_faces(i) {
                l = l.min(from[other(m, e)]);
            }
            l
        };
        if stepping == Stepping::Local && self.cfg.rings > 0 {
            let (eta, cond, tune) = (&self.eta, &self.cond, (self.cfg.front, self.cfg.film));
            let mut near = vec![0u8; m.nc];
            par_fill(&mut near, t, |i| {
                if tune.0 > 0.0 && !leads(m, eta, cond, tune, i) {
                    top
                } else {
                    l0[i]
                }
            });
            for _ in 0..self.cfg.rings {
                par_fill(&mut self.lc, t, |i| around(&near, i));
                near.copy_from_slice(&self.lc);
            }
            l0.iter_mut()
                .zip(&near)
                .for_each(|(l, n)| *l = (*l).min(*n));
        }
        par_fill(&mut self.lc, t, |i| around(&l0, i));
        if self.cfg.halo == 2 {
            l0.copy_from_slice(&self.lc);
            par_fill(&mut self.lc, t, |i| around(&l0, i));
        }
        par_fill(&mut self.lf, t, |f| {
            l0[m.ca[f] as usize].min(l0[m.cb[f] as usize])
        });
        // The cells of a cluster step together, at the lowest level among them.
        for k in 0..self.clusters.len() {
            let members = &self.clusters.cell
                [self.clusters.member_ptr[k] as usize..self.clusters.member_ptr[k + 1] as usize];
            let l = members.iter().map(|&c| self.lc[c as usize]).min().unwrap();
            for &c in members {
                self.lc[c as usize] = l;
            }
        }
        self.start = self
            .clusters
            .cell
            .iter()
            .map(|&c| [self.vol[c as usize], self.slope[c as usize]])
            .collect();
        // Left out: a face at the top level that is closed and at rest, and a cell at the top level
        // whose faces are all like that and that takes in nothing. Neither would change if it
        // stepped, and with one round per rebuild it steps once.
        let skip = self.cfg.skip_idle && self.cfg.reuse == 1;
        let mut by_level: Vec<Vec<u32>> = vec![Vec::new(); LEVELS_MAX];
        out[0] = Census::default();
        for f in 0..m.nf {
            if skip && self.lf[f] == top && self.busy[f] == 0 {
                self.un[f] = 0.0;
                self.q[f] = 0.0;
            } else {
                by_level[self.lf[f] as usize].push(f as u32);
            }
        }
        self.faces.clear();
        for (l, list) in by_level.iter_mut().enumerate() {
            out[0].faces[l] = list.len() as u64;
            self.faces.append(list);
            self.faces_to[l] = self.faces.len();
        }
        for c in 0..m.nc {
            let idle = skip
                && self.lc[c] == top
                && m.imp_index[c] < 0
                && !(self.src[c] > 0.0)
                && !(self.limit[c][1] > 0.0);
            if idle {
                self.ok[c] = 1;
                self.phi[c] = 1.0;
            } else {
                by_level[self.lc[c] as usize].push(c as u32);
            }
        }
        self.cells.clear();
        for (l, list) in by_level.iter_mut().enumerate() {
            out[0].cells[l] = list.len() as u64;
            self.cells.append(list);
            self.cells_to[l] = self.cells.len();
        }
        Ok(())
    }

    fn run(&mut self, plans: &[Plan]) -> Result<(), Mode2Error> {
        let plan = &plans[0];
        let (steps, top) = (self.cfg.substeps(), self.cfg.l_max);
        for m in 0..steps {
            let z = level_at(m, top);
            if m > 0 {
                self.close(z, m, plan);
            }
            self.open(z, m, plan);
        }
        self.close(top, steps, plan);
        Ok(())
    }

    fn read_limits(&mut self, _storm: usize, out: &mut [f64]) -> Result<(), Mode2Error> {
        out.copy_from_slice(&self.limit0);
        Ok(())
    }

    fn peek_cells(&mut self, _storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error> {
        Ok(idx
            .iter()
            .map(|&c| [self.vol[c as usize], self.slope[c as usize]])
            .collect())
    }

    fn peek_faces(&mut self, _storm: usize, idx: &[u32]) -> Result<Vec<[f64; 2]>, Mode2Error> {
        Ok(idx.iter().map(|&f| self.cond[f as usize]).collect())
    }

    fn set_clusters(
        &mut self,
        _storm: usize,
        clusters: &Clusters,
        limits: &[(u32, f64)],
    ) -> Result<(), Mode2Error> {
        for &c in &self.clusters.cell {
            self.in_cluster[c as usize] = false;
        }
        self.clusters = clusters.clone();
        for &c in &self.clusters.cell {
            self.in_cluster[c as usize] = true;
        }
        for &(c, l) in limits {
            self.limit0[c as usize] = l;
        }
        Ok(())
    }

    fn read_state(&mut self, _storm: usize, st: &mut State) -> Result<(), Mode2Error> {
        st.vol.clone_from(&self.vol);
        st.eta.clone_from(&self.eta);
        st.eta_prev.clone_from(&self.eta);
        st.s_area.clone_from(&self.slope);
        st.u.clone_from(&self.u);
        st.qlag.clone_from(&self.qlag);
        st.flags = vec![0; self.mesh.nc];
        Ok(())
    }

    fn read_levels(
        &mut self,
        _storm: usize,
        cells: &mut [u8],
        faces: &mut [u8],
    ) -> Result<(), Mode2Error> {
        cells.copy_from_slice(&self.lc);
        faces.copy_from_slice(&self.lf);
        Ok(())
    }

    fn tallies(&mut self, _storm: usize) -> Result<Tallies, Mode2Error> {
        Ok(Tallies {
            boundary_in: Exact::of(self.gain.iter().flat_map(|g| g.parts())),
            limited: self.limited,
            drd_cut: self.drd_cut,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::step_limit;
    use crate::analytic::{GridSpec, grid};

    #[test]
    fn dry_film_keeps_only_the_wave_rate() {
        let (g, slope, film) = (32.2_f64, 4.0, 0.01);
        let mesh = grid(&GridSpec::flat_strip(2, 2.0, 2.0, 0.0, g)).unwrap();
        let (out, mix) = (400.0, 100.0);
        let wave = (g / (slope + slope)).sqrt();
        let cutoff = 1.0e-6 * slope * film;
        let cond = [[1.0, out]];
        let viscosity = [mix];
        for visc in [None, Some(viscosity.as_slice())] {
            let limit = |vol| step_limit(&mesh, g, film, vol, slope, &cond, visc, &[1], 0)[0];
            for vol in [0.0, 1.0e-14, cutoff] {
                assert_eq!(limit(vol), 1.0 / wave, "volume {vol:e}");
            }
            for vol in [2.0 * cutoff, 4.0] {
                let storage = vol + slope * film;
                let diffusion = if visc.is_some() {
                    2.0 * mix / storage
                } else {
                    0.0
                };
                assert_eq!(limit(vol), 1.0 / (wave + out / storage + diffusion));
            }
        }
    }
}
