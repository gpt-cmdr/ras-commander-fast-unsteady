//! What drives a 2D area from outside: boundary lines, storage areas, and the structures and breaches
//! between them or inside the area.
//!
//! [`Drive::install`] turns the description into cells and faces of the mesh, so that everything the
//! scheme promises holds for them too. A storage area is one more cell with its own volume table. A
//! boundary line's face joins a ghost cell to the 2D area, a structure's face joins the storage area
//! to it. The donor limiter, the volume accounts of the local steps, the rollback and the mass tally
//! treat them as any other cell or face; only the flow of the face comes from a law
//! ([`crate::structures`]) and not from the momentum equation. A stage line does use the momentum
//! equation: its ghost cell is a cell with an imposed stage.
//!
//! A connection inside the 2D area with overflow by the 2D equations is a line of ordinary faces
//! that take the crest line as their table. A breach cuts new tables for them as it grows.

use std::ops::Range;
use std::sync::Arc;

use crate::breach::{
    BreachSpec, CREST_ROWS, Growth, crest_at, crest_table, cut_crest, prepare_crest,
};
use crate::config::State;
use crate::kernels::{cell_inverse, face_area};
use crate::mesh::{EdgeFace, FaceTable, Mesh, NewCell};
use crate::quarantine::Mode2Error;
use crate::structures::{
    BREACH_VALUES, DriveEnds, GATE_VALUES, KIND_FLOW, KIND_LINK, KIND_SLOPE, KIND_STAGE, NO_FACE,
    Opening, Specials, inner_section,
};

fn bad(message: String) -> Mode2Error {
    Mode2Error::Input(message)
}

/// Values at rising times (seconds from the start of the simulation), linear between them and held
/// at both ends.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Series {
    times: Vec<f64>,
    values: Vec<f64>,
}

impl Series {
    pub fn new(times: Vec<f64>, values: Vec<f64>) -> Result<Self, Mode2Error> {
        let ok = !times.is_empty()
            && times.len() == values.len()
            && times.windows(2).all(|w| w[0] < w[1])
            && times.iter().chain(&values).all(|v| v.is_finite());
        if ok {
            Ok(Self { times, values })
        } else {
            Err(bad("a time series must rise in time and be finite".into()))
        }
    }

    pub fn constant(value: f64) -> Self {
        Self {
            times: vec![0.0],
            values: vec![value],
        }
    }

    pub fn at(&self, t: f64) -> f64 {
        let i = self.times.partition_point(|x| *x <= t);
        if i == 0 {
            return self.values[0];
        }
        if i == self.times.len() {
            return self.values[i - 1];
        }
        let (t0, t1) = (self.times[i - 1], self.times[i]);
        self.values[i - 1] + (t - t0) / (t1 - t0) * (self.values[i] - self.values[i - 1])
    }

    fn least(&self) -> f64 {
        self.values.iter().fold(f64::INFINITY, |a, v| a.min(*v))
    }
}

/// What a boundary line gives.
#[derive(Debug, Clone, PartialEq)]
pub enum LineLaw {
    /// Flow into the area, spread over the faces by their conveyance at the stage at which the line
    /// carries it on the energy slope.
    Flow {
        flow: Series,
        slope: f64,
    },
    Stage(Series),
    /// Outflow at normal depth on a friction slope.
    Slope(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub name: String,
    pub law: LineLaw,
    pub faces: Vec<EdgeFace>,
    /// The share of each face that lies under the line (1 for all but the ends).
    pub share: Vec<f64>,
}

/// A storage area with a level pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Pool {
    pub name: String,
    pub z: Vec<f32>,
    pub v: Vec<f32>,
    pub stage: f64,
    pub inflow: Vec<Series>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateGroup {
    pub name: String,
    /// Invert, width, height, sluice, orifice and weir coefficients.
    pub values: [f64; GATE_VALUES],
    /// The station of each gate.
    pub stations: Vec<f64>,
    pub opening: Series,
}

/// A structure between a storage area and the edge of the 2D area.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolLink {
    pub name: String,
    /// Its place in [`Drive::pools`].
    pub pool: usize,
    pub coefficient: f64,
    /// Of an ogee crest; not positive for a broad one.
    pub design_head: f64,
    pub decay: f64,
    pub crest: Vec<[f64; 2]>,
    /// Stations of the face points on the 2D side (one more than faces).
    pub stations: Vec<f64>,
    pub faces: Vec<EdgeFace>,
    /// The mesh face that ends at each face point between two of those cells, or [`NO_FACE`].
    pub points: Vec<u32>,
    pub gates: Vec<GateGroup>,
    pub breach: Option<BreachSpec>,
}

/// A connection inside the 2D area whose overflow the 2D equations carry.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshLink {
    pub name: String,
    pub crest: Vec<[f32; 2]>,
    pub stations: Vec<f32>,
    /// Faces of the mesh, one between every two stations, and the head-water cell of each.
    pub faces: Vec<u32>,
    pub head_cells: Vec<u32>,
    pub breach: Option<BreachSpec>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Drive {
    pub lines: Vec<Line>,
    pub pools: Vec<Pool>,
    pub links: Vec<PoolLink>,
    pub mesh_links: Vec<MeshLink>,
}

/// A mesh with its drive built in.
#[derive(Debug, Clone)]
pub struct Driven {
    pub mesh: Arc<Mesh>,
    pub drive: Drive,
    /// Cells of the 2D area: the first ones. The storage areas come next, then the ghosts.
    pub cells: usize,
    /// Faces of each line and of each link, counted from the first special face.
    pub line_faces: Vec<Range<usize>>,
    pub link_faces: Vec<Range<usize>>,
    ghost_beds: Vec<f64>,
}

/// The forcing of one window.
#[derive(Debug, Clone, Default)]
pub struct Forcing {
    pub e0: Vec<f64>,
    pub e1: Vec<f64>,
    pub src: Vec<f64>,
    pub ends: DriveEnds,
}

impl Drive {
    /// Every time in `(from, to)` at which a series bends.
    pub fn knots(&self, from: f64, to: f64) -> Vec<f64> {
        let mut all: Vec<f64> = Vec::new();
        let mut take = |s: &Series| {
            all.extend(s.times.iter().filter(|t| from < **t && **t < to));
        };
        for l in &self.lines {
            match &l.law {
                LineLaw::Flow { flow, .. } => take(flow),
                LineLaw::Stage(s) => take(s),
                LineLaw::Slope(_) => {}
            }
        }
        self.pools
            .iter()
            .flat_map(|p| &p.inflow)
            .for_each(&mut take);
        for g in self.links.iter().flat_map(|l| &l.gates) {
            take(&g.opening);
        }
        all.sort_by(f64::total_cmp);
        all.dedup();
        all
    }

    pub fn has_breach(&self) -> bool {
        self.links.iter().any(|l| l.breach.is_some())
            || self.mesh_links.iter().any(|l| l.breach.is_some())
    }

    fn check(&self) -> Result<(), Mode2Error> {
        for l in &self.lines {
            let law = match &l.law {
                // Water taken out of a dry line has no law here.
                LineLaw::Flow { flow, slope } => flow.least() >= 0.0 && *slope > 0.0,
                LineLaw::Stage(_) => true,
                LineLaw::Slope(s) => *s > 0.0 && s.is_finite(),
            };
            if !law || l.faces.is_empty() || l.faces.len() != l.share.len() {
                return Err(bad(format!(
                    "line {}: a negative flow, a slope that is not positive, or no faces",
                    l.name
                )));
            }
        }
        for p in &self.pools {
            if p.inflow.iter().any(|s| s.least() < 0.0) || p.z.len() < 2 {
                return Err(bad(format!(
                    "storage area {}: a negative inflow or no table",
                    p.name
                )));
            }
        }
        for l in &self.links {
            let n = l.faces.len();
            let whole = l.decay >= 1.0 && l.decay <= 8.0 && l.decay.fract() == 0.0;
            let rises = |s: &[f64]| s.windows(2).all(|w| w[0] < w[1]);
            if l.pool >= self.pools.len()
                || n == 0
                || l.stations.len() != n + 1
                || l.points.len() != n + 1
                || !rises(&l.stations)
                || !(l.coefficient > 0.0)
                || !whole
            {
                return Err(bad(format!(
                    "structure {}: its faces, coefficient or submergence exponent",
                    l.name
                )));
            }
            let level = l
                .crest
                .windows(2)
                .all(|w| w[0][0] <= w[1][0] && (w[0][0] == w[1][0] || w[0][1] == w[1][1]));
            if l.crest.len() < 2 || !level {
                return Err(bad(format!(
                    "structure {}: only level crest pieces are run",
                    l.name
                )));
            }
            for g in &l.gates {
                let v = &g.values;
                let top = g.opening.values.iter().fold(0.0f64, |a, o| a.max(*o));
                if v[1..].iter().any(|x| !(*x > 0.0)) || g.opening.least() < 0.0 || top > v[2] {
                    return Err(bad(format!(
                        "gate {} of {}: a value that is not positive, or an opening above its height",
                        g.name, l.name
                    )));
                }
            }
            if let Some(b) = &l.breach {
                b.check().map_err(bad)?;
                let top = level_at(&l.crest, b.station);
                let reach_left = 0.5 * b.final_width + b.left_slope * (top - b.final_invert);
                let reach_right = 0.5 * b.final_width + b.right_slope * (top - b.final_invert);
                let whole = [-reach_left, reach_right]
                    .iter()
                    .all(|d| level_at(&l.crest, b.station + d) == top);
                if !(top > b.final_invert) || !whole {
                    return Err(bad(format!(
                        "structure {}: the breach must lie in one level crest piece",
                        l.name
                    )));
                }
            }
        }
        for l in &self.mesh_links {
            let n = l.faces.len();
            if n == 0 || l.stations.len() != n + 1 || l.head_cells.len() != n || l.crest.len() < 2 {
                return Err(bad(format!("connection {}: its faces or crest", l.name)));
            }
            if let Some(b) = &l.breach {
                b.check().map_err(bad)?;
            }
        }
        Ok(())
    }

    /// Builds the drive into `mesh`. Cells it held imposed before are ordinary cells after.
    pub fn install(self, mut mesh: Mesh) -> Result<Driven, Mode2Error> {
        self.check()?;
        let cells = mesh.nc;
        for l in &self.mesh_links {
            let (stations, line) = prepare_crest(&l.crest, &l.stations);
            for (k, &f) in l.faces.iter().enumerate() {
                let f = f as usize;
                if f >= mesh.nf {
                    return Err(bad(format!("connection {}: face {f}", l.name)));
                }
                let n = mesh.ft_n[mesh.ft_off[f] as usize];
                let t = crest_table(&line, stations[k], stations[k + 1], n)
                    .map_err(|e| bad(format!("connection {}: {e}", l.name)))?;
                let room = if l.breach.is_some() {
                    CREST_ROWS
                } else {
                    t.rows()
                };
                mesh.reserve_table(f, room);
                mesh.replace_table(f, &t);
            }
        }
        let mut added: Vec<NewCell> = Vec::new();
        for p in &self.pools {
            let n = p.z.len();
            let slope = |a: usize, b: usize| {
                (f64::from(p.v[b]) - f64::from(p.v[a])) / (f64::from(p.z[b]) - f64::from(p.z[a]))
            };
            added.push(NewCell {
                z: p.z.clone(),
                v: p.v.clone(),
                surf: slope(n - 2, n - 1),
                bed: f64::from(p.z[0]),
                at: [0.0; 2],
                ghost: false,
            });
        }
        let mut faces: Vec<(usize, EdgeFace)> = Vec::new();
        let mut s = Specials {
            piece_ptr: vec![0],
            gate_ptr: vec![0],
            ..Specials::default()
        };
        let mut ghost_beds = Vec::new();
        let mut line_faces = Vec::new();
        for l in &self.lines {
            let first = faces.len();
            for f in &l.faces {
                let c = f.inner as usize;
                if c >= cells {
                    return Err(bad(format!("line {}: cell {c}", l.name)));
                }
                ghost_beds.push(mesh.bed[c]);
                faces.push((added.len(), f.clone()));
                added.push(NewCell {
                    z: vec![mesh.bed[c] as f32],
                    v: vec![0.0],
                    surf: mesh.surf[c],
                    bed: mesh.bed[c],
                    at: [0.5 * (f.p0[0] + f.p1[0]), 0.5 * (f.p0[1] + f.p1[1])],
                    ghost: true,
                });
                let (kind, root) = match &l.law {
                    LineLaw::Flow { .. } => (KIND_FLOW, 0.0),
                    LineLaw::Stage(_) => (KIND_STAGE, 0.0),
                    LineLaw::Slope(slope) => (KIND_SLOPE, slope.sqrt()),
                };
                s.kind.push(kind);
                s.root.push(root);
                s.link.push(-1);
                s.x0.push(0.0);
                s.x1.push(0.0);
                s.points.push([NO_FACE; 2]);
                s.piece_ptr.push(0);
                s.gate_ptr.push(0);
            }
            line_faces.push(first..faces.len());
        }
        let mut link_faces = Vec::new();
        for (i, l) in self.links.iter().enumerate() {
            let first = faces.len();
            let mut held = vec![0usize; l.gates.len()];
            for (k, f) in l.faces.iter().enumerate() {
                let (x0, x1) = (l.stations[k], l.stations[k + 1]);
                faces.push((l.pool, f.clone()));
                s.kind.push(KIND_LINK);
                s.root.push(0.0);
                s.link.push(i as i32);
                s.x0.push(x0);
                s.x1.push(x1);
                for p in [l.points[k], l.points[k + 1]] {
                    if p != NO_FACE && p as usize >= mesh.nf {
                        return Err(bad(format!("structure {}: point face {p}", l.name)));
                    }
                }
                s.points.push([l.points[k], l.points[k + 1]]);
                let mid = 0.5 * (x0 + x1);
                for (half, (lo, hi)) in [(x0, mid), (mid, x1)].into_iter().enumerate() {
                    for w in l.crest.windows(2) {
                        let (from, to) = (w[0][0].max(lo), w[1][0].min(hi));
                        if to > from {
                            s.pieces.push([from, to, w[0][1], half as f64]);
                        }
                    }
                }
                s.piece_ptr.push(s.pieces.len() as u32);
                for (g, group) in l.gates.iter().enumerate() {
                    for x in &group.stations {
                        if x0 <= *x && *x < x1 {
                            s.gates.push(group.values);
                            s.gate_series.push((s.series + g) as u32);
                            held[g] += 1;
                        }
                    }
                }
                s.gate_ptr.push(s.gates.len() as u32);
            }
            if l.gates
                .iter()
                .zip(&held)
                .any(|(g, h)| g.stations.len() != *h)
            {
                return Err(bad(format!(
                    "structure {}: a gate stands on no face of the 2D side",
                    l.name
                )));
            }
            s.series += l.gates.len();
            let b = l.breach.as_ref();
            s.links.push([
                l.coefficient,
                l.design_head,
                l.decay,
                b.map_or(0.0, |b| b.station),
                b.map_or(0.0, |b| b.pipe_coefficient),
                b.map_or(0.0, |b| b.weir_coefficient),
                b.map_or(0.0, |b| level_at(&l.crest, b.station)),
            ]);
            link_faces.push(first..faces.len());
        }
        mesh.append(&added, &faces, s)?;
        let ghosts: Vec<u32> = (cells + self.pools.len()..mesh.nc)
            .map(|c| c as u32)
            .collect();
        mesh.set_imposed(&ghosts)?;
        Ok(Driven {
            mesh: Arc::new(mesh),
            drive: self,
            cells,
            line_faces,
            link_faces,
            ghost_beds,
        })
    }
}

/// The level of a crest of level pieces at a station (not a number off its ends).
fn level_at(crest: &[[f64; 2]], x: f64) -> f64 {
    crest
        .windows(2)
        .find(|w| w[0][0] < w[1][0] && w[0][0] <= x && x <= w[1][0])
        .map_or(f64::NAN, |w| w[0][1])
}

impl Driven {
    /// The cell of a storage area.
    pub fn pool_cell(&self, pool: usize) -> usize {
        self.cells + pool
    }

    /// The flow of each face of a flow line that carries `flow` in all.
    fn split(&self, line: usize, flow: f64, slope: f64) -> Vec<f64> {
        let l = &self.drive.lines[line];
        let m = &*self.mesh;
        let faces = self.line_faces[line].clone();
        let nf0 = m.first_special();
        let total = |z: f64| -> f64 {
            faces
                .clone()
                .zip(&l.share)
                .map(|(k, s)| s * inner_section(m, nf0 + k, z)[1])
                .sum()
        };
        if !(flow > 0.0) {
            return vec![0.0; faces.len()];
        }
        let want = flow / slope.sqrt();
        let mut lo = faces
            .clone()
            .map(|k| m.crest[nf0 + k])
            .fold(f64::INFINITY, f64::min);
        let mut reach = 1.0;
        while total(lo + reach) < want && reach < 1.0e5 {
            reach *= 2.0;
        }
        let mut hi = lo + reach;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if total(mid) < want {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let sum = total(hi);
        faces
            .clone()
            .zip(&l.share)
            .map(|(k, s)| {
                if sum > 0.0 {
                    flow * (s * inner_section(m, nf0 + k, hi)[1] / sum)
                } else {
                    flow / faces.len() as f64
                }
            })
            .collect()
    }

    fn ghost_stages(&self, t: f64) -> Vec<f64> {
        let mut e = self.ghost_beds.clone();
        for (l, faces) in self.drive.lines.iter().zip(&self.line_faces) {
            if let LineLaw::Stage(s) = &l.law {
                for (g, v) in e[faces.clone()].iter_mut().enumerate() {
                    // A stage below the bed is a dry ghost.
                    *v = s.at(t).max(self.ghost_beds[faces.start + g]);
                }
            }
        }
        e
    }

    fn drive_at(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0; self.mesh.specials.kind.len()];
        for (i, l) in self.drive.lines.iter().enumerate() {
            if let LineLaw::Flow { flow, slope } = &l.law {
                q[self.line_faces[i].clone()].copy_from_slice(&self.split(i, flow.at(t), *slope));
            }
        }
        let gates = self.drive.links.iter().flat_map(|l| &l.gates);
        (q, gates.map(|g| g.opening.at(t)).collect())
    }

    /// The forcing from `t0` to `t1` seconds: no series may bend between them. `rain` is the volume
    /// rate of every cell of the 2D area.
    pub fn window(&self, t0: f64, t1: f64, rain: &[f64]) -> Forcing {
        let mut src = rain.to_vec();
        src.resize(self.mesh.nc, 0.0);
        for (i, p) in self.drive.pools.iter().enumerate() {
            src[self.cells + i] = p
                .inflow
                .iter()
                .map(|s| 0.5 * (s.at(t0) + s.at(t1)))
                .sum::<f64>();
        }
        let ((q0, open0), (q1, open1)) = (self.drive_at(t0), self.drive_at(t1));
        Forcing {
            e0: self.ghost_stages(t0),
            e1: self.ghost_stages(t1),
            src,
            ends: DriveEnds {
                q0,
                q1,
                open0,
                open1,
            },
        }
    }

    /// A state from the stages of the 2D area's cells, the velocities of its faces, and the stage of
    /// each storage area. Boundary and structure faces start with no flow.
    pub fn state(
        &self,
        t: f64,
        eta: &[f64],
        u: &[f64],
        pools: &[f64],
    ) -> Result<State, Mode2Error> {
        let m = &*self.mesh;
        if eta.len() != self.cells
            || u.len() != m.first_special()
            || pools.len() != self.drive.pools.len()
        {
            return Err(bad("the first state does not fit the driven mesh".into()));
        }
        let all: Vec<f64> = eta
            .iter()
            .chain(pools)
            .copied()
            .chain(self.ghost_stages(t))
            .collect();
        let mut speeds = u.to_vec();
        speeds.resize(m.nf, 0.0);
        let areas: Vec<f64> = (0..m.nf)
            .map(|f| {
                if f < m.first_special() {
                    face_area(m, false, &all, f)
                } else {
                    0.0
                }
            })
            .collect();
        State::from_stage(m, &all, &speeds, Some(&areas))
    }

    /// The breaches of this drive, to be attached to a driver; none without a breach.
    pub fn control(&self, step_s: f64) -> Option<Control> {
        let m = &*self.mesh;
        let mut runs = Vec::new();
        for (i, l) in self.drive.links.iter().enumerate() {
            if let Some(b) = &l.breach {
                runs.push(BreachRun {
                    spec: b.clone(),
                    crest: level_at(&l.crest, b.station),
                    head_cells: [self.pool_cell(l.pool) as u32; 2],
                    place: Place::Pool { link: i },
                    now: Growth::default(),
                    next: Growth::default(),
                    at_s: None,
                });
            }
        }
        for l in &self.drive.mesh_links {
            if let Some(b) = &l.breach {
                let (stations, _) = prepare_crest(&l.crest, &l.stations);
                let at = stations
                    .partition_point(|x| f64::from(*x) <= b.station)
                    .clamp(1, l.faces.len())
                    - 1;
                runs.push(BreachRun {
                    spec: b.clone(),
                    crest: f64::from(crest_at(&l.crest, b.station as f32, true)),
                    head_cells: {
                        let f = l.faces[at] as usize;
                        let (a, b) = (m.ca[f], m.cb[f]);
                        let head = l.head_cells[at];
                        [head, if a == head { b } else { a }]
                    },
                    place: Place::Mesh {
                        crest: l.crest.clone(),
                        stations: l.stations.clone(),
                        faces: l.faces.clone(),
                        n: l.faces
                            .iter()
                            .map(|&f| m.ft_n[m.ft_off[f as usize] as usize])
                            .collect(),
                        cut: None,
                    },
                    now: Growth::default(),
                    next: Growth::default(),
                    at_s: None,
                });
            }
        }
        // A pool is the head water on both sides, and breaches of one dam share it: every cell once.
        let mut heads: Vec<u32> = runs.iter().flat_map(|r| r.head_cells).collect();
        heads.sort_unstable();
        heads.dedup();
        (!runs.is_empty()).then(|| Control {
            mesh: self.mesh.clone(),
            heads,
            links: self.drive.links.len(),
            start_s: 0.0,
            step_s,
            runs,
        })
    }
}

#[derive(Debug, Clone)]
enum Place {
    /// Between a storage area and the 2D area: the law of the structure takes the opening.
    Pool { link: usize },
    /// Inside the 2D area: the faces take crest tables with the opening cut into them.
    Mesh {
        crest: Vec<[f32; 2]>,
        stations: Vec<f32>,
        faces: Vec<u32>,
        n: Vec<f32>,
        cut: Option<Opening>,
    },
}

#[derive(Debug, Clone)]
struct BreachRun {
    spec: BreachSpec,
    crest: f64,
    /// The cells whose higher water is the head water: the pool, or the two beside the breach.
    head_cells: [u32; 2],
    place: Place,
    /// Growth at the start of the period, and at its end if it stands.
    now: Growth,
    next: Growth,
    /// Begins at this time (seconds of the simulation) whatever the head water.
    at_s: Option<f64>,
}

/// Grows the breaches of a run, one period at a time. A period that is undone has not grown them.
#[derive(Debug, Clone)]
pub struct Control {
    mesh: Arc<Mesh>,
    links: usize,
    /// Seconds from the start of the simulation to the start of the window.
    pub start_s: f64,
    /// The plan's step: while a breach grows no period is longer than this or a thousandth of its
    /// formation, whichever is more.
    step_s: f64,
    /// The head-water cells of all breaches, each once, in rising order.
    heads: Vec<u32>,
    runs: Vec<BreachRun>,
}

impl Control {
    /// The faces of connections inside the mesh whose table the opening at the start of a period has
    /// changed. HEC-RAS cuts the crest with the opening the step before ended with, and moves no
    /// water through a pipe there.
    pub fn cuts(&mut self) -> Result<Vec<(u32, FaceTable)>, Mode2Error> {
        let mut out = Vec::new();
        for r in &mut self.runs {
            let Place::Mesh {
                crest,
                stations,
                faces,
                n,
                cut,
            } = &mut r.place
            else {
                continue;
            };
            let Some(o) = r.now.shape.filter(|o| o[0] > 1.5) else {
                continue;
            };
            if *cut == Some(o) {
                continue;
            }
            let (line, ends) = cut_crest(crest, r.spec.station, &o).map_err(bad)?;
            let (held, line) = prepare_crest(&line, stations);
            for (k, &f) in faces.iter().enumerate() {
                if held[k + 1] > ends[0] && held[k] < ends[1] {
                    let t = crest_table(&line, held[k], held[k + 1], n[k]).map_err(bad)?;
                    out.push((f, t));
                }
            }
            *cut = Some(o);
        }
        Ok(out)
    }

    /// The longest period from `t` microseconds into the window.
    pub fn cap_us(&self) -> u64 {
        self.runs
            .iter()
            .filter(|r| {
                r.now.started.is_some()
                    && r.now
                        .shape
                        .is_some_and(|o| o[1] < r.spec.final_width || o[2] > r.spec.final_invert)
            })
            .map(|r| (self.step_s.max(r.spec.formation_s * 1.0e-3) * 1.0e6) as u64)
            .min()
            .unwrap_or(u64::MAX)
            .max(1)
    }

    /// Microseconds from `t_us` to the end of the plan's first step, in which HEC-RAS starts no
    /// breach. A period ends there, so that a breach starts at the same time whatever the levels.
    pub fn wait_us(&self, t_us: u64) -> u64 {
        let end = ((self.step_s - self.start_s) * 1.0e6).round();
        let left = (end.max(0.0) as u64).saturating_sub(t_us);
        if left == 0 { u64::MAX } else { left }
    }

    /// The cells whose stages start the breaches, each once: never more than the mesh has.
    pub fn head_cells(&self) -> &[u32] {
        &self.heads
    }

    /// Grows a copy of every breach over the next period; `held` is `[volume, slope]` of the
    /// [`head_cells`](Self::head_cells), in their order. The openings of the structures at a storage area, for the engine.
    pub fn try_period(&mut self, t_us: u64, us: u64, held: &[[f64; 2]]) -> Vec<Opening> {
        assert_eq!(held.len(), self.heads.len(), "one value per head cell");
        let (m, heads) = (&*self.mesh, &self.heads);
        let from = self.start_s + t_us as f64 * 1.0e-6;
        let to = from + us as f64 * 1.0e-6;
        let first = self.wait_us(t_us) != u64::MAX;
        let mut openings = vec![[0.0; BREACH_VALUES]; self.links];
        for r in &mut self.runs {
            let stage = |cell: u32| {
                let at = heads.binary_search(&cell).expect("a listed head cell");
                let c = cell as usize;
                let (z, v) = m.cell_table(c);
                cell_inverse(z, v, m.surf[c], held[at][0]).0
            };
            let mut head = stage(r.head_cells[0]).max(stage(r.head_cells[1]));
            if first && r.now.started.is_none() && r.at_s.is_none() {
                head = f64::NEG_INFINITY;
            }
            if let Some(at) = r.at_s {
                r.spec.trigger = if from >= at {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
            let roof = match r.place {
                Place::Pool { .. } => f64::INFINITY,
                Place::Mesh { .. } => r.crest,
            };
            r.next = r.spec.step(&r.now, [r.crest, roof], from, to, head);
            if let (Place::Pool { link }, Some(o)) = (&r.place, r.next.shape) {
                openings[*link] = o;
            }
        }
        openings
    }

    /// Has the breach of a node begin at a time instead of at its trigger stage. For telling how a
    /// breach runs apart from when it starts.
    pub fn begin_at(&mut self, node: usize, seconds: f64) -> Result<(), Mode2Error> {
        let run = self.runs.iter_mut().find(|r| r.spec.node == node);
        run.ok_or_else(|| bad(format!("no breach of node {node}")))?
            .at_s = Some(seconds);
        Ok(())
    }

    /// The period stands.
    pub fn accept(&mut self) {
        for r in &mut self.runs {
            r.now = r.next.clone();
        }
    }

    /// `(node, growth)` of every breach.
    pub fn growth(&self) -> Vec<(usize, Growth)> {
        self.runs
            .iter()
            .map(|r| (r.spec.node, r.now.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_series_is_linear_and_held_at_its_ends() {
        let s = Series::new(vec![0.0, 10.0, 30.0], vec![1.0, 3.0, 2.0]).unwrap();
        assert_eq!(
            [s.at(-1.0), s.at(5.0), s.at(20.0), s.at(99.0)],
            [1.0, 2.0, 2.5, 2.0]
        );
        assert!(Series::new(vec![0.0, 0.0], vec![1.0, 1.0]).is_err());
    }
}
