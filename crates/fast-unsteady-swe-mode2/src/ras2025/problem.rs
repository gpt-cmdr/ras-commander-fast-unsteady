//! What an `ras2025-explicit` run solves: the mesh, its tables, the plan and the forcing.

use super::culverts::{self, Barrel};
use super::diffusion::Mixing;
use super::tables::{CellTables, FaceTables};
use super::weather::Rain;
use crate::quarantine::Mode2Error;

/// No cell on this side of a face.
pub const OUTSIDE: u32 = u32::MAX;
/// Ticks of the simulation clock in a second (100 ns ticks, the unit of the input file).
pub const TICKS_PER_SECOND: i64 = 10_000_000;

pub fn seconds(ticks: i64) -> f64 {
    ticks as f64 / TICKS_PER_SECOND as f64
}

/// Constants of the scheme in the units of the model (feet and seconds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constants {
    pub gravity: f64,
    /// `g / k^2` of Manning's equation.
    pub friction: f64,
    /// `k` of Manning's equation for boundary flows.
    pub manning: f64,
    /// The least depth of the advective divisor.
    pub min_depth: f64,
    /// The least weight of a face in the cell velocity fit, over the plan area of the cell.
    pub min_weight: f64,
    /// A global step that moves a cell's stage further than this is taken again, halved.
    pub max_rise: f64,
}

impl Constants {
    /// The values of HEC-RAS 2025 0.1.0.5048-dev in US Customary units.
    pub const US: Self = Self {
        gravity: 32.174_048_556_430_44,
        friction: 14.571_883_418_003_706,
        manning: 1.485_918_577_496_260_7,
        min_depth: 0.01 / 0.3048,
        min_weight: 0.001,
        max_rise: 0.25 / 0.3048,
    };
}

/// Mesh and tables. Face normals are unit vectors pointing from cell `a` to cell `b`, or outward
/// where `b` is [`OUTSIDE`].
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub nc: usize,
    pub nf: usize,
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub nx: Vec<f64>,
    pub ny: Vec<f64>,
    /// Distance between the two centres along the normal (0 on the perimeter).
    pub dist: Vec<f64>,
    /// Distance from each centre to the face along the normal.
    pub da: Vec<f64>,
    pub db: Vec<f64>,
    /// Faces of a cell, with `+1` where its flow leaves the cell.
    pub cf_ptr: Vec<u32>,
    pub cf: Vec<u32>,
    pub cf_sign: Vec<f64>,
    pub cell: CellTables,
    pub face: FaceTables,
    /// Plan area of each cell with its faces taken as straight. The scheme's weights use it; the
    /// tables follow the terrain along the faces' polylines.
    pub area: Vec<f64>,
    pub centre: Vec<[f64; 2]>,
    /// End points of each face, in the order that puts its normal on the right.
    pub ends: Vec<[[f64; 2]; 2]>,
}

/// Geometry as stored, from which [`Mesh::new`] derives the rest.
pub struct MeshParts {
    /// The stored point of each cell, which the scheme measures distances from. It is not always
    /// the centroid.
    pub centre: Vec<[f64; 2]>,
    /// `[cell a, cell b or -1, first point, second point]`.
    pub faces: Vec<[i32; 4]>,
    pub nodes: Vec<[f64; 2]>,
    /// Points inside each face's polyline.
    pub inner: Vec<Vec<[f64; 2]>>,
    pub cell: CellTables,
    pub face: FaceTables,
}

fn refuse<T>(what: String) -> Result<T, Mode2Error> {
    Err(Mode2Error::Input(what))
}

impl Mesh {
    pub fn new(parts: MeshParts) -> Result<Self, Mode2Error> {
        let MeshParts {
            centre,
            faces,
            nodes,
            inner,
            mut cell,
            mut face,
        } = parts;
        let (nc, nf) = (centre.len(), faces.len());
        if face.ptr.len() != nf + 1 || inner.len() != nf || nc.max(nf) >= OUTSIDE as usize {
            return refuse("mesh arrays disagree in length".into());
        }
        if nc == 0 {
            return refuse("the area has no cells".into());
        }
        cell.check(nc)
            .map_err(|e| Mode2Error::Input(format!("cell tables: {e}")))?;
        let mut points = centre.iter().chain(&nodes).chain(inner.iter().flatten());
        if points.any(|p| !(p[0].is_finite() && p[1].is_finite())) {
            return refuse(
                "a cell, face or perimeter point is not a pair of finite numbers".into(),
            );
        }
        let mut m = Self {
            nc,
            nf,
            ..Self::default()
        };
        cell.plan = vec![0.0; nc];
        face.plan = vec![0.0; nf];
        m.area = vec![0.0; nc];
        let mut degree = vec![0u32; nc];
        for (f, &[a, b, p, q]) in faces.iter().enumerate() {
            let side = |c: i32| usize::try_from(c).ok().filter(|&c| c < nc);
            let (Some(a), Some(p), Some(q)) = (
                side(a),
                usize::try_from(p).ok().and_then(|i| nodes.get(i)),
                usize::try_from(q).ok().and_then(|i| nodes.get(i)),
            ) else {
                return refuse(format!("face {f}: a cell or point index is out of range"));
            };
            let b = if b == -1 {
                None
            } else if let Some(b) = side(b) {
                Some(b)
            } else {
                return refuse(format!("face {f}: cell index {b} is out of range"));
            };
            let (tx, ty) = (q[0] - p[0], q[1] - p[1]);
            let chord = (tx * tx + ty * ty).sqrt();
            if !(chord > 0.0) {
                return refuse(format!("face {f} has no length"));
            }
            let (nx, ny) = (ty / chord, -tx / chord);
            let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
            let along =
                |from: [f64; 2], to: [f64; 2]| (to[0] - from[0]) * nx + (to[1] - from[1]) * ny;
            let dist = b.map_or(0.0, |b| along(centre[a], centre[b]));
            if b.is_some() && !(dist > 0.0) {
                return refuse(format!(
                    "face {f}: its cell centres do not lie on their own sides of it"
                ));
            }
            // Twice the area swept from the first cell's centre, which keeps the numbers small.
            let swept = |o: [f64; 2], s: [f64; 2], e: [f64; 2]| {
                0.5 * ((s[0] - o[0]) * (e[1] - o[1]) - (e[0] - o[0]) * (s[1] - o[1]))
            };
            face.plan[f] = chord;
            m.area[a] += swept(centre[a], *p, *q);
            if let Some(b) = b {
                m.area[b] -= swept(centre[b], *p, *q);
            }
            let mut last = *p;
            for next in inner[f].iter().copied().chain([*q]) {
                cell.plan[a] += swept(centre[a], last, next);
                if let Some(b) = b {
                    cell.plan[b] -= swept(centre[b], last, next);
                }
                last = next;
            }
            degree[a] += 1;
            if let Some(b) = b {
                degree[b] += 1;
            }
            m.a.push(a as u32);
            m.b.push(b.map_or(OUTSIDE, |b| b as u32));
            m.nx.push(nx);
            m.ny.push(ny);
            m.dist.push(dist);
            m.da.push(along(centre[a], mid).abs());
            m.db.push(b.map_or(0.0, |b| along(mid, centre[b]).abs()));
            m.ends.push([*p, *q]);
        }
        if let Some(c) = (0..nc).find(|&c| !(cell.plan[c] > 0.0 && m.area[c] > 0.0)) {
            return refuse(format!("cell {c} has no plan area"));
        }
        m.cf_ptr = std::iter::once(0)
            .chain(degree.iter().scan(0, |s, d| {
                *s += d;
                Some(*s)
            }))
            .collect();
        let total = m.cf_ptr[nc] as usize;
        let mut at = m.cf_ptr.clone();
        m.cf = vec![0; total];
        m.cf_sign = vec![0.0; total];
        for f in 0..nf {
            for (c, sign) in [(m.a[f], 1.0), (m.b[f], -1.0)] {
                if c != OUTSIDE {
                    let k = at[c as usize] as usize;
                    m.cf[k] = f as u32;
                    m.cf_sign[k] = sign;
                    at[c as usize] += 1;
                }
            }
        }
        m.cell = cell;
        m.face = face;
        m.centre = centre;
        Ok(m)
    }

    /// Fails unless every array has a value for each cell or face, and every index is in range.
    fn check(&self) -> Result<(), Mode2Error> {
        let (nc, nf, sides) = (self.nc, self.nf, self.cf.len());
        let cells = [self.area.len(), self.cell.plan.len(), self.centre.len()];
        let floats = [&self.nx, &self.ny, &self.dist, &self.da, &self.db];
        let faces = [self.a.len(), self.b.len(), self.ends.len()];
        let faces = faces.into_iter().chain(floats.map(Vec::len));
        let tables = [self.face.plan.len(), self.face.gain.len()];
        let fits = cells.iter().all(|n| *n == nc)
            && faces.chain(tables).all(|n| n == nf)
            && self.cell.ptr.len() == nc + 1
            && self.face.ptr.len() == nf + 1
            && self.cf_sign.len() == sides
            && self.cf_ptr.len() == nc + 1
            && self.cf_ptr[nc] as usize == sides
            && self.cf_ptr.windows(2).all(|w| w[0] <= w[1])
            && self.cf.iter().all(|&f| (f as usize) < nf)
            && self.a.iter().all(|&c| (c as usize) < nc)
            && self.b.iter().all(|&c| c == OUTSIDE || (c as usize) < nc);
        if fits {
            Ok(())
        } else {
            refuse("mesh arrays disagree in length or an index is out of range".into())
        }
    }

    pub fn faces_of(&self, c: usize) -> std::ops::Range<usize> {
        self.cf_ptr[c] as usize..self.cf_ptr[c + 1] as usize
    }
}

/// A flow or other quantity in time: linear between its points, held outside them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Series {
    pub ticks: Vec<i64>,
    pub value: Vec<f64>,
}

impl Series {
    pub fn constant(value: f64) -> Self {
        Self {
            ticks: vec![0],
            value: vec![value],
        }
    }

    /// Fails unless there is a finite value for each time and the times rise.
    fn check(&self) -> Result<(), String> {
        if self.ticks.is_empty() || self.ticks.len() != self.value.len() {
            return Err(format!(
                "its series has {} times and {} values",
                self.ticks.len(),
                self.value.len()
            ));
        }
        if self.ticks.windows(2).any(|w| w[1] <= w[0]) {
            return Err("the times of its series do not rise".into());
        }
        match self.value.iter().find(|v| !v.is_finite()) {
            Some(v) => Err(format!("its series holds the value {v}")),
            None => Ok(()),
        }
    }

    pub fn at(&self, t: i64) -> f64 {
        let k = self.ticks.partition_point(|&x| x <= t);
        if k == 0 {
            return self.value.first().copied().unwrap_or(0.0);
        }
        if k == self.ticks.len() {
            return self.value[k - 1];
        }
        let (t0, t1) = (self.ticks[k - 1], self.ticks[k]);
        let w = (t - t0) as f64 / (t1 - t0) as f64;
        self.value[k - 1] + w * (self.value[k] - self.value[k - 1])
    }
}

#[derive(Debug, Clone)]
pub enum Boundary {
    /// Flow into the area through perimeter faces, shared by conveyance.
    Flow {
        name: String,
        faces: Vec<u32>,
        series: Series,
    },
    /// Flow into cells along a line inside the area, shared by length.
    Source {
        name: String,
        /// `(cell, share)`.
        cells: Vec<(u32, f64)>,
        series: Series,
    },
    /// Uniform outflow at a friction slope through perimeter faces.
    NormalDepth {
        name: String,
        faces: Vec<u32>,
        slope: f64,
    },
    /// Water held at a stage outside perimeter faces: see [`super::stage_bc`].
    Stage {
        name: String,
        faces: Vec<u32>,
        series: Series,
    },
}

impl Boundary {
    pub fn name(&self) -> &str {
        match self {
            Self::Flow { name, .. }
            | Self::Source { name, .. }
            | Self::NormalDepth { name, .. }
            | Self::Stage { name, .. } => name,
        }
    }

    /// Fails unless the line acts on perimeter faces or cells of the mesh with sound numbers.
    fn check(&self, m: &Mesh) -> Result<(), String> {
        match self {
            Self::Flow { series, .. }
            | Self::Source { series, .. }
            | Self::Stage { series, .. } => series.check()?,
            Self::NormalDepth { slope, .. } => {
                if !(*slope > 0.0 && slope.is_finite()) {
                    return Err(format!("its friction slope is {slope}"));
                }
            }
        }
        match self {
            Self::Flow { faces, .. }
            | Self::NormalDepth { faces, .. }
            | Self::Stage { faces, .. } => {
                if faces.is_empty() {
                    return Err("it acts on no face".into());
                }
                let edge = |f: u32| m.b.get(f as usize) == Some(&OUTSIDE);
                match faces.iter().find(|&&f| !edge(f)) {
                    Some(f) => Err(format!("face {f} is not on the perimeter")),
                    None => Ok(()),
                }
            }
            Self::Source { cells, .. } => {
                let total: f64 = cells.iter().map(|c| c.1).sum();
                let sound = |&(c, share): &(u32, f64)| (c as usize) < m.nc && share > 0.0;
                if cells.iter().all(sound) && (total - 1.0).abs() < 1e-9 {
                    Ok(())
                } else {
                    Err("the shares of its cells do not add up to one".into())
                }
            }
        }
    }
}

/// Fails when two lines act on one face, or one line does twice: a face carries one flow, so the
/// result would follow the order of the lines and one of them would lose water unnoticed.
fn one_owner_each(m: &Mesh, boundaries: &[Boundary]) -> Result<(), Mode2Error> {
    let mut owner: Vec<Option<usize>> = vec![None; m.nf];
    for (i, b) in boundaries.iter().enumerate() {
        let (Boundary::Flow { faces, .. }
        | Boundary::NormalDepth { faces, .. }
        | Boundary::Stage { faces, .. }) = b
        else {
            continue;
        };
        for &f in faces {
            match owner[f as usize].replace(i) {
                None => {}
                Some(j) if j == i => {
                    return refuse(format!("boundary line {:?} names face {f} twice", b.name()));
                }
                Some(j) => {
                    return refuse(format!(
                        "boundary lines {:?} and {:?} both act on face {f}; a face takes one \
                         boundary",
                        boundaries[j].name(),
                        b.name()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The plan settings the scheme honours.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub start: i64,
    pub duration: i64,
    pub warm_up: i64,
    pub base_step: i64,
    pub output_every: i64,
    /// Levels of local time stepping, 1 to 4.
    pub levels: u32,
    pub safety: f64,
    /// In a cell with at most `damp_ratio` of its plan area wet, the outflow limit times the
    /// safety factor is no shorter than this (s), nor than the shortest wave limit of any cell.
    pub least_outflow_step: f64,
    pub damp_ratio: f64,
    pub advection: bool,
    /// Share of the advected velocity taken at the end of the step, 0 to 1.
    pub implicit: f64,
    /// Flow, velocity, flow with half volume steps; else one volume step and one velocity step.
    pub symmetric: bool,
    /// One step for the whole area (`GlobalStepping`). It is not quite one level: see
    /// [`super::engine`].
    pub global: bool,
    /// Turbulent mixing, when the plan uses it.
    pub mixing: Option<Mixing>,
}

impl Plan {
    fn check(&self) -> Result<(), Mode2Error> {
        if self.duration <= 0 || self.base_step <= 0 || self.output_every <= 0 || self.warm_up < 0 {
            return refuse("the plan's times are not positive".into());
        }
        if self.output_every % self.base_step != 0 {
            return refuse("the output interval is not a whole number of base time steps".into());
        }
        if !(self.safety > 0.0 && self.safety <= 1.0) {
            return refuse(format!("time step safety factor {}", self.safety));
        }
        if !(1..=4).contains(&self.levels) {
            return refuse(format!("{} levels of local time stepping", self.levels));
        }
        let not_negative = |x: f64| x >= 0.0 && x.is_finite();
        if !(not_negative(self.least_outflow_step) && not_negative(self.damp_ratio)) {
            return refuse(format!(
                "a least outflow step of {} s up to a wet ratio of {}",
                self.least_outflow_step, self.damp_ratio
            ));
        }
        if !(0.0..=1.0).contains(&self.implicit) {
            return refuse(format!("advection implicit factor {}", self.implicit));
        }
        if self.global && self.levels != 1 {
            return refuse(format!("one global step with {} levels", self.levels));
        }
        if let Some(e) = self.mixing.and_then(|x| x.check().err()) {
            return refuse(e);
        }
        Ok(())
    }
}

/// Everything a run needs.
#[derive(Debug, Clone)]
pub struct Problem {
    pub mesh: Mesh,
    pub plan: Plan,
    pub boundaries: Vec<Boundary>,
    pub culverts: Vec<Barrel>,
    /// Rain on the cells after the warm-up.
    pub rain: Option<Rain>,
    /// Present only for the separately granted in-solver extension.
    pub infiltration: Option<super::infiltration::Layer>,
    /// Depth over each cell's lowest point and velocity on each face at the start.
    pub depth: Vec<f64>,
    pub velocity: Vec<f64>,
    pub constants: Constants,
    pub area: String,
}

impl Problem {
    /// Fails unless the parts fit each other and hold sound numbers, and every perimeter face has
    /// one boundary at most. [`super::load`] checks what it reads, and [`super::run`] checks again,
    /// because a caller can make or change a problem of its own.
    pub fn check(&self) -> Result<(), Mode2Error> {
        self.mesh.check()?;
        self.plan.check()?;
        for b in &self.boundaries {
            b.check(&self.mesh)
                .map_err(|e| Mode2Error::Input(format!("boundary line {:?}: {e}", b.name())))?;
        }
        one_owner_each(&self.mesh, &self.boundaries)?;
        culverts::check(&self.culverts, self.mesh.nc)?;
        if self
            .infiltration
            .as_ref()
            .is_some_and(|layer| layer.cells != self.mesh.nc)
        {
            return refuse("the infiltration layer does not fit the mesh".into());
        }
        if let Some(rain) = &self.rain {
            rain.check(self.mesh.nc)?;
        }
        if self.depth.len() != self.mesh.nc || self.velocity.len() != self.mesh.nf {
            return refuse("the initial conditions do not fit the mesh".into());
        }
        if !self.depth.iter().all(|d| *d >= 0.0 && d.is_finite())
            || !self.velocity.iter().all(|u| u.is_finite())
        {
            return refuse(
                "the initial conditions hold a negative depth or a value that is not a number"
                    .into(),
            );
        }
        if self.constants != Constants::US {
            return refuse("the scheme runs with the constants of US Customary units only".into());
        }
        Ok(())
    }
}
