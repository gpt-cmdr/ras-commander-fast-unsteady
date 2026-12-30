//! Turbulent mixing (`Use Diffusion`) of the HEC-RAS 2025 explicit scheme.
//!
//! Neighbouring cells exchange momentum over the face between them at a rate `nu A / d`: the eddy
//! viscosity of the face, its area and the distance of the two centres along its normal. What a
//! cell takes in that way joins the momentum its inflow brings, and reaches the faces with the same
//! weights. The perimeter exchanges nothing, so walls are without drag.
//!
//! The viscosity of a face is
//!
//! ```text
//! nu = nu0 + (DL cos² + DT sin²) u* R + Cs A |S|
//! ```
//!
//! with the angle between the velocity at the face and its normal, `u*` and the hydraulic radius
//! `R` from the terms of the face's friction, and `A` and `|S|` the plan areas and strain rates of
//! the two cells, weighted by their distances from the face. The strain rate of a cell is that of
//! the velocities on its faces: the face's own along the normal, and along the face the mean of what
//! its two cells carry, or the cell's own where the face is shut, the cell is dry or there is no
//! other. So a wall adds no shear.
//!
//! What a face or cell was last given holds until its turn comes again: see [`Mix`]. The limit a
//! global step takes from the mixing is that of the viscosities of the step before.

use super::par::{each, least};
use super::problem::{Constants, Mesh, OUTSIDE};
use super::tables::row_from;
use crate::kernels::cbrt_det;

/// The plan's mixing coefficients.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mixing {
    /// Viscosity everywhere (ft2/s).
    pub base: f64,
    /// Coefficients of `u* R` along the flow and across it.
    pub longitudinal: f64,
    pub transverse: f64,
    /// Coefficient of the plan area times the strain rate.
    pub smagorinsky: f64,
}

impl Mixing {
    pub fn check(&self) -> Result<(), String> {
        for (name, v) in [
            ("base eddy viscosity", self.base),
            ("longitudinal mixing coefficient", self.longitudinal),
            ("transverse mixing coefficient", self.transverse),
            ("Smagorinsky mixing coefficient", self.smagorinsky),
        ] {
            if !(v >= 0.0 && v.is_finite()) {
                return Err(format!("a {name} of {v}"));
            }
        }
        Ok(())
    }
}

/// Velocity along a face, from its normal's right to its left: the mean of its two cells, or its
/// one cell's own.
#[inline(always)]
fn along(m: &Mesh, f: usize, vx: &[f64], vy: &[f64]) -> f64 {
    let a = m.a[f] as usize;
    let b = if m.b[f] == OUTSIDE {
        a
    } else {
        m.b[f] as usize
    };
    0.5 * ((vy[a] + vy[b]) * m.nx[f] - (vx[a] + vx[b]) * m.ny[f])
}

/// Velocity along a face as each of its two cells feels it: the mean of both when the face is open
/// and the cell wet, else the cell's own.
#[inline(always)]
fn sides(now: &Now, f: usize, due: &impl Fn(u8) -> bool) -> [f64; 2] {
    let (m, vx, vy) = (now.m, now.vx, now.vy);
    let mean = along(m, f, vx, vy);
    if m.b[f] == OUTSIDE {
        return [mean; 2];
    }
    let open = now.area(f, due) > 0.0;
    [m.a[f], m.b[f]].map(|c| {
        let c = c as usize;
        if open && now.vol[c] > 0.0 {
            mean
        } else {
            vy[c] * m.nx[f] - vx[c] * m.ny[f]
        }
    })
}

/// Strain rate `sqrt(2 ux² + 2 vy² + (uy + vx)²)` of a cell from the normal velocities of its faces
/// and those along them, `side`, as [`sides`] gives them.
#[inline(always)]
fn strain(m: &Mesh, c: usize, u: &[f64], side: &[[f64; 2]]) -> f64 {
    let (mut xx, mut shear, mut yy) = (0.0, 0.0, 0.0);
    for k in m.faces_of(c) {
        let f = m.cf[k] as usize;
        let (nx, ny) = (m.nx[f], m.ny[f]);
        let t = side[f][usize::from(m.a[f] as usize != c)];
        let (wx, wy) = (u[f] * nx - t * ny, u[f] * ny + t * nx);
        let l = m.cf_sign[k] * m.face.plan[f];
        xx += l * (wx * nx);
        shear += l * (wx * ny + wy * nx);
        yy += l * (wy * ny);
    }
    (2.0 * (xx * xx + yy * yy) + shear * shear).sqrt() / m.area[c]
}

/// Hydraulic radius of an open face: `A / P` of the rows, linear between them, with the last
/// perimeter above them.
#[inline(always)]
fn radius(m: &Mesh, f: usize, stage: f64, row: u32) -> f64 {
    let t = &m.face;
    let (lo, hi) = (t.ptr[f] as usize, t.ptr[f + 1] as usize);
    let k = row_from(&t.z, lo, hi, row, stage);
    if k + 1 == hi {
        return (t.a[k] + t.plan[f] * (stage - t.z[k])) / t.p[k];
    }
    let at = |k: usize| {
        if t.p[k] > 0.0 { t.a[k] / t.p[k] } else { 0.0 }
    };
    let w = (stage - t.z[k]) / (t.z[k + 1] - t.z[k]);
    let low = at(k);
    low + w * (at(k + 1) - low)
}

/// Eddy viscosity of an open inner face. `along` is the velocity along it, and `smooth` and
/// `radius` are its smoothness and hydraulic radius at its stage.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn viscosity(
    x: &Mixing,
    k: &Constants,
    m: &Mesh,
    f: usize,
    [u, along]: [f64; 2],
    smooth: f64,
    radius: f64,
    strain: &[f64],
) -> f64 {
    let (a, b) = (m.a[f] as usize, m.b[f] as usize);
    let (uu, tt) = (u * u, along * along);
    let speed = (uu + tt).sqrt();
    // u* R = |V| R sqrt(g n² / (k² R^(1/3))), and both parts of it over |V|² times u² and v².
    let still = if speed > 0.0 {
        let root = cbrt_det(smooth);
        let shear = (k.friction * radius).sqrt() / (root * root);
        (x.longitudinal * uu + x.transverse * tt) / speed * shear * radius
    } else {
        0.0
    };
    let (da, db) = (m.da[f], m.db[f]);
    let whole = da + db;
    let area = (da * m.area[a] + db * m.area[b]) / whole;
    let rate = (da * strain[a] + db * strain[b]) / whole;
    x.base + still + x.smagorinsky * area * rate
}

/// The engine as the mixing sees it.
pub(super) struct Now<'e> {
    pub m: &'e Mesh,
    pub k: &'e Constants,
    pub grain: usize,
    pub vol: &'e [f64],
    pub eta: &'e [f64],
    pub surf: &'e [f64],
    pub u: &'e [f64],
    pub vx: &'e [f64],
    pub vy: &'e [f64],
    /// Areas of the last flows.
    pub area: &'e [f64],
    pub face_row: &'e [u32],
    pub level: &'e [u8],
    pub face_level: &'e [u8],
    pub active: &'e [u32],
    pub active_faces: &'e [u32],
    pub is_active: &'e [bool],
}

impl Now<'_> {
    /// Stage at an inner face: that of the cell the flow comes from, or the higher one.
    #[inline(always)]
    fn stage(&self, f: usize) -> f64 {
        let [a, b] = [self.m.a[f], self.m.b[f]].map(|c| self.eta[c as usize]);
        if self.u[f] > 0.0 {
            a
        } else if self.u[f] < 0.0 {
            b
        } else {
            a.max(b)
        }
    }

    /// Area of an inner face as the engine gathers momentum over it: at the present stages when the
    /// face is about to take a velocity step, else that of its last flow.
    #[inline(always)]
    fn area(&self, f: usize, due: &impl Fn(u8) -> bool) -> f64 {
        if due(self.face_level[f]) {
            self.m
                .face
                .area(f, self.stage(f), &mut { self.face_row[f] })
        } else {
            self.area[f]
        }
    }

    /// Whether a cell beside a face has a level that is due.
    #[inline(always)]
    fn beside(&self, f: usize, due: &impl Fn(u8) -> bool) -> bool {
        let ends =
            |c: u32| c != OUTSIDE && self.is_active[c as usize] && due(self.level[c as usize]);
        ends(self.m.a[f]) || ends(self.m.b[f])
    }
}

/// What the mixing keeps between velocity steps. A cell's level being due renews the velocities
/// along its faces and their viscosities, and the strain rates of it and its neighbours. A face that
/// is shut then keeps the viscosity it had.
pub(super) struct Mix {
    x: Mixing,
    nu: Vec<f64>,
    strain: Vec<f64>,
    /// Velocity along each face as its two cells feel it, and that at the start of the global step.
    side: Vec<[f64; 2]>,
    start: Vec<[f64; 2]>,
    /// The step each cell's mixing allows, and what is left of the mixing of a cell that would not
    /// allow the plan's least step.
    limit: Vec<f64>,
    soft: Vec<f64>,
    begun: bool,
}

impl Mix {
    pub fn new(x: Mixing, m: &Mesh) -> Self {
        Self {
            x,
            nu: vec![0.0; m.nf],
            strain: vec![0.0; m.nc],
            side: vec![[0.0; 2]; m.nf],
            start: vec![[0.0; 2]; m.nf],
            limit: vec![f64::INFINITY; m.nc],
            soft: vec![1.0; m.nc],
            begun: false,
        }
    }

    /// Forgets the steps so far, as at the end of a warm-up.
    pub fn forget(&mut self) {
        self.nu.fill(0.0);
        self.strain.fill(0.0);
        self.side.fill([0.0; 2]);
        self.begun = false;
    }

    /// Keeps, and goes back to, the velocities along the faces at the start of a global step.
    pub fn keep(&mut self) {
        self.start.copy_from_slice(&self.side);
    }
    pub fn restore(&mut self) {
        self.side.copy_from_slice(&self.start);
    }

    /// The longest global step the mixing allows. No cell asks for less than `floor`: its mixing is
    /// cut in proportion. The levels of local time stepping do not follow this limit.
    pub fn limits(&mut self, now: &Now, floor: f64) -> f64 {
        let m = now.m;
        if !std::mem::replace(&mut self.begun, true) {
            // At the start cells have no velocity yet, and dry ones no strain.
            let side = &self.side;
            each(now.grain, now.active, &mut self.strain[..], |c, i, s| {
                if now.vol[c] > 0.0 {
                    s[i] = strain(m, c, now.u, side);
                }
            });
            self.viscosities(now, |_| true);
        }
        let nu = &self.nu;
        let out = (&mut self.limit[..], &mut self.soft[..]);
        each(now.grain, now.active, out, |c, i, (limit, soft)| {
            let mut rate = 0.0;
            for k in m.faces_of(c) {
                let f = m.cf[k] as usize;
                if m.b[f] != OUTSIDE {
                    rate += nu[f] * now.area[f] / m.dist[f];
                }
            }
            limit[i] = if rate > 0.0 {
                2.0 * now.vol[c].max(now.surf[c] * now.k.min_depth) / rate
            } else {
                f64::INFINITY
            };
            soft[i] = 1.0;
            if limit[i] < floor {
                soft[i] = limit[i] / floor;
                limit[i] = floor;
            }
        });
        let limit = &self.limit;
        least(now.grain, now.active, &|c| limit[c])
    }

    /// Renews what the due levels renew before their velocity step. `near` lists the cells by the
    /// finest level among them and their neighbours.
    pub fn renew(&mut self, now: &Now, near: &[Vec<u32>], due: impl Fn(u8) -> bool + Sync) {
        each(
            now.grain,
            now.active_faces,
            &mut self.side[..],
            |f, i, side| {
                if now.beside(f, &due) {
                    side[i] = sides(now, f, &due);
                }
            },
        );
        let side = &self.side;
        for (_, list) in (0u8..).zip(near).filter(|&(l, _)| due(l)) {
            each(now.grain, list, &mut self.strain[..], |c, i, s| {
                s[i] = strain(now.m, c, now.u, side);
            });
        }
        self.viscosities(now, |f| now.beside(f, &due));
    }

    fn viscosities(&mut self, now: &Now, turn: impl Fn(usize) -> bool + Sync) {
        let m = now.m;
        let (x, side, strain) = (&self.x, &self.side, &self.strain);
        each(now.grain, now.active_faces, &mut self.nu[..], |f, i, nu| {
            if m.b[f] == OUTSIDE || !turn(f) {
                return;
            }
            let z = now.stage(f);
            let mut row = now.face_row[f];
            let s = m.face.section(f, z, &mut row);
            if s.area > 0.0 {
                let v = [now.u[f], side[f][0]];
                nu[i] = viscosity(x, now.k, m, f, v, s.smooth, radius(m, f, z, row), strain);
            }
        });
    }

    /// Adds the momentum the cells of a list take in by mixing to what `mx` and `my` hold; with
    /// `alone`, puts it there instead.
    pub fn add(
        &self,
        now: &Now,
        list: &[u32],
        due: impl Fn(u8) -> bool + Sync,
        alone: bool,
        mx: &mut [f64],
        my: &mut [f64],
    ) {
        let m = now.m;
        each(now.grain, list, (mx, my), |c, i, (mx, my)| {
            let (mut x, mut y) = if alone { (0.0, 0.0) } else { (mx[i], my[i]) };
            for k in m.faces_of(c) {
                let f = m.cf[k] as usize;
                if m.b[f] == OUTSIDE {
                    continue;
                }
                let other = if m.a[f] as usize == c { m.b[f] } else { m.a[f] } as usize;
                let rate = self.nu[f] * now.area(f, &due) / m.dist[f] * self.soft[c];
                x += rate * (now.vx[other] - now.vx[c]);
                y += rate * (now.vy[other] - now.vy[c]);
            }
            (mx[i], my[i]) = (x, y);
        });
    }
}
