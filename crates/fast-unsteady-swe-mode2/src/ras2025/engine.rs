//! One global step of the HEC-RAS 2025 explicit scheme, with local time stepping.
//!
//! A global step of length `g` has levels `1..=L`; level `l` steps by `g / 2^(L - l)`. A cell's
//! own level comes from its time limit. A face steps at the lower level of its two cells and a
//! cell at the lowest level of its faces, so a face's flow is constant over every volume step of
//! both its cells and what leaves one enters the other.
//!
//! `symmetric` plans take half a volume step, a velocity step and half a volume step. The flow is
//! recomputed right after the velocity, so the second half of one step and the first half of the
//! next carry the same flow. Other plans take a volume step and then a velocity step.
//!
//! When a cell gives away more than it holds, the global step stops there and is taken again with
//! that cell one level finer, at most [`MOST_REFINED`] times. When that does not help, when a stage
//! moves too far, or when a number stops being finite, the step is refused and the caller halves it.
//!
//! A `global` plan has one level and rules of its own. A symmetric one starts each step from the flows
//! and areas the inner faces were left with in the middle of the last, and its outlets from the
//! stages there. The areas of walls, which only weight the fitted velocities, stay what they were
//! when the run began, or in a symmetric plan what they last were in a middle.
//!
//! The loops over cells and faces run on the threads of the rayon pool the engine is called in and
//! give the same bits on any number of them: see [`super::par`].
//!
//! The engine is private to the crate. The one way to it is [`super::run`], which asks for the
//! opt-in to `ras2025-explicit`.

use std::sync::atomic::{AtomicBool, Ordering};

use super::culverts::{Cells, Culverts};
use super::diffusion::{Mix, Now};
use super::inflow::Rating;
use super::par::{all, copy, each, least};
use super::problem::{Boundary, Mesh, OUTSIDE, Problem, seconds};
use super::stage_bc::{self, Moved, StageLines};
use super::tables::Section;
use super::weather::Shower;
use crate::kernels::cbrt_det;

/// Which boundary value a perimeter face carries.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Edge {
    Wall,
    /// `(inflow index, place in it)`.
    Inflow(u32, u32),
    Normal(f64),
    /// Under a line of [`StageLines`].
    Stage,
}

#[derive(Debug, Clone)]
struct Inflow {
    rating: Rating,
    boundary: usize,
    /// The whole flow for this global step and the least stage it enters at.
    total: f64,
    entry: f64,
    /// The stage all its faces see, and the flow of each at that stage.
    stage: f64,
    flow: Vec<f64>,
}

/// Cell volumes and face velocities, with the stages the volumes give.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    pub vol: Vec<f64>,
    pub eta: Vec<f64>,
    pub u: Vec<f64>,
}

/// What a `global` plan carries from one global step to the next.
struct Whole {
    /// The run has taken its first flows.
    begun: bool,
    /// Stage each outlet face takes its flow at: a NaN stands for that of its cell.
    outlet: Vec<f64>,
    /// Flows, areas and outlet stages at the start of the global step.
    start: [Vec<f64>; 3],
}

/// Volumes that crossed the edge of the area (ft3).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Ledger {
    pub inflow: f64,
    pub outflow: f64,
    pub sources: f64,
    /// Asked for at the inflow lines less what entered there: see [`Rating::entry_stage`]. A step
    /// taken again with finer levels lets in the flow of the step before it.
    pub not_entered: f64,
    /// Rain the cells took, and rain that fell on cells not yet taking part: see
    /// [`super::weather`].
    pub rain: f64,
    pub rain_missed: f64,
}

pub struct Engine<'a> {
    p: &'a Problem,
    pub state: State,
    pub ledger: Ledger,
    pub(super) storm: Option<super::infiltration::Storm<'a>>,
    /// Times a global step was taken again with finer levels.
    pub refined: u64,
    edge: Vec<Edge>,
    inflows: Vec<Inflow>,
    stages: StageLines,
    /// What crossed the faces whose flow changes within a global step.
    moved: Moved,
    /// Source rate of each cell this global step, and the cells that can have one, rising.
    source: Vec<f64>,
    source_cells: Vec<u32>,
    /// The next global step leaves the sources out.
    held: bool,
    /// Barrels between cells, and the flow in each.
    pub(super) culverts: Culverts,
    /// The rain of a plan that has some, whether it may fall yet, and the time of the global step
    /// at hand.
    shower: Option<Shower>,
    raining: bool,
    now: i64,
    /// Flow of each face and the area it was computed with.
    pub q: Vec<f64>,
    area: Vec<f64>,
    /// Surface area of each cell at its stage.
    surf: Vec<f64>,
    cell_row: Vec<u32>,
    face_row: Vec<u32>,
    vx: Vec<f64>,
    vy: Vec<f64>,
    /// Inflow into each cell and the momentum it carries.
    win: Vec<f64>,
    mx: Vec<f64>,
    my: Vec<f64>,
    pub limit: Vec<f64>,
    wave_limit: Vec<f64>,
    /// What a cell whose outflow limit was raised keeps of the velocities that empty it.
    keep: Vec<f64>,
    raw: Vec<u8>,
    pub level: Vec<u8>,
    face_level: Vec<u8>,
    /// Cells and faces of each level.
    cells: Vec<Vec<u32>>,
    faces: Vec<Vec<u32>>,
    /// Cells by the finest level among themselves and their neighbours: when velocities are fitted
    /// in a symmetric plan.
    near: Vec<Vec<u32>>,
    near_level: Vec<u8>,
    /// Cells whose volume went below zero in some local step of this global step, and whether there
    /// is one.
    short: Vec<bool>,
    overdrawn: bool,
    /// Wave limit of a dry cell with wet faces. It sets the cell's level, not the global step.
    dry_wave: Vec<f64>,
    saved: State,
    /// The fitted velocities before the global step.
    saved_v: [Vec<f64>; 2],
    /// Each cell's velocity as last fitted in the middle of its own local step, for the drag in a
    /// symmetric plan with more than one level.
    own_v: [Vec<f64>; 2],
    mixed: bool,
    /// Cells that hold water or that water could reach within a global step, and their faces.
    /// All others are dry and still, and no step changes them. They follow from which cells are
    /// wet, and are found again only when that changes.
    wet: Vec<bool>,
    active: Vec<u32>,
    active_faces: Vec<u32>,
    is_active: Vec<bool>,
    face_active: Vec<bool>,
    /// Cells looked at whether or not they are wet: beside a boundary, with a source, or with a
    /// face below the bed of a dry neighbour.
    always: Vec<u32>,
    /// Velocity, flow and area of every edge face before the boundary flows of this global step.
    /// Those of stage lines are not here: they keep a velocity, as inner faces do.
    edge_before: Vec<(u32, [f64; 3])>,
    mix: Option<Mix>,
    whole: Option<Whole>,
    /// Two rules the scheme has in plans with mixing or one global step, and that are not yet
    /// applied to others, whose results would move: the wave limit of a dry cell holds the global
    /// step too, and a velocity is cut by the cell it came from before it changed.
    strict: bool,
    /// Items one task of a loop takes; see [`super::par`].
    grain: usize,
}

/// Least area a flow over an edge face is divided by for its velocity.
const LEAST_EDGE_AREA: f64 = 1e-4;

/// Times a global step is taken again with finer levels before it is refused.
const MOST_REFINED: u32 = 3;
/// How far over the coarsest level a cell that takes no part in a step starts, in rain. It is
/// overdrawn that often before its faces can carry water: see [`Shower::failed`].
const ASLEEP: u8 = 2;

/// Lists of cells by level: a cell's own, or the finest among it and its neighbours.
#[derive(Clone, Copy)]
enum Group {
    Cells,
    Near,
}

/// Rings of dry cells kept active round the wet ones. Water crosses at most two in a global step:
/// one over a face of a wet cell, and one over a face updated after that.
const MARGIN: usize = 3;

impl<'a> Engine<'a> {
    pub fn new(p: &'a Problem, grain: usize) -> Self {
        let m = &p.mesh;
        let mut edge = vec![Edge::Wall; m.nf];
        let mut inflows = Vec::new();
        for (i, b) in p.boundaries.iter().enumerate() {
            match b {
                Boundary::Flow { faces, .. } => {
                    for (k, &f) in faces.iter().enumerate() {
                        edge[f as usize] = Edge::Inflow(inflows.len() as u32, k as u32);
                    }
                    inflows.push(Inflow {
                        rating: Rating::new(m, &p.constants, faces),
                        boundary: i,
                        total: 0.0,
                        entry: f64::NEG_INFINITY,
                        stage: f64::NEG_INFINITY,
                        flow: vec![0.0; faces.len()],
                    });
                }
                Boundary::NormalDepth { faces, slope, .. } => {
                    for &f in faces {
                        edge[f as usize] = Edge::Normal(slope.sqrt());
                    }
                }
                Boundary::Stage { faces, .. } => {
                    for &f in faces {
                        edge[f as usize] = Edge::Stage;
                    }
                }
                Boundary::Source { .. } => {}
            }
        }
        let mut e = Self {
            p,
            state: State::default(),
            ledger: Ledger::default(),
            storm: super::infiltration::Storm::new(p),
            refined: 0,
            edge,
            inflows,
            stages: StageLines::new(p),
            moved: Moved::new(p),
            source: vec![0.0; m.nc],
            source_cells: Vec::new(),
            held: false,
            culverts: Culverts::new(&p.culverts, m.nc),
            shower: None,
            raining: false,
            now: 0,
            q: vec![0.0; m.nf],
            area: vec![0.0; m.nf],
            surf: vec![0.0; m.nc],
            cell_row: vec![0; m.nc],
            face_row: vec![0; m.nf],
            vx: vec![0.0; m.nc],
            vy: vec![0.0; m.nc],
            win: vec![0.0; m.nc],
            mx: vec![0.0; m.nc],
            my: vec![0.0; m.nc],
            limit: vec![f64::INFINITY; m.nc],
            wave_limit: vec![f64::INFINITY; m.nc],
            keep: vec![1.0; m.nc],
            raw: vec![0; m.nc],
            level: vec![0; m.nc],
            face_level: vec![0; m.nf],
            cells: vec![Vec::new(); 5],
            faces: vec![Vec::new(); 5],
            near: vec![Vec::new(); 5],
            near_level: vec![0; m.nc],
            short: vec![false; m.nc],
            overdrawn: false,
            dry_wave: vec![f64::INFINITY; m.nc],
            saved: State::default(),
            saved_v: [vec![0.0; m.nc], vec![0.0; m.nc]],
            own_v: [vec![0.0; m.nc], vec![0.0; m.nc]],
            mixed: false,
            wet: Vec::new(),
            active: Vec::new(),
            active_faces: Vec::new(),
            is_active: vec![false; m.nc],
            face_active: vec![false; m.nf],
            always: Vec::new(),
            edge_before: Vec::new(),
            mix: p.plan.mixing.map(|x| Mix::new(x, m)),
            whole: p.plan.global.then(|| Whole {
                begun: false,
                outlet: vec![f64::NAN; m.nf],
                start: [vec![0.0; m.nf], vec![0.0; m.nf], vec![f64::NAN; m.nf]],
            }),
            strict: p.plan.mixing.is_some() || p.plan.global,
            grain,
        };
        e.set(&vec![0.0; m.nc], &vec![0.0; m.nf]);
        e.saved = e.state.clone();
        for f in 0..m.nf {
            if !matches!(e.edge[f], Edge::Wall | Edge::Stage) {
                e.edge_before.push((f as u32, [0.0; 3]));
            }
            if e.edge[f] != Edge::Wall || e.area_now(f) > 0.0 {
                e.always.push(m.a[f]);
                if m.b[f] != OUTSIDE {
                    e.always.push(m.b[f]);
                }
            }
        }
        for b in &p.boundaries {
            if let Boundary::Source { cells, .. } = b {
                e.source_cells.extend(cells.iter().map(|&(c, _)| c));
            }
        }
        e.source_cells.sort_unstable();
        e.source_cells.dedup();
        e.always.extend(&e.source_cells);
        e.always.extend(e.culverts.cells());
        e.shower = p.rain.as_ref().map(|_| Shower::new(m, &e.always));
        e
    }

    /// Whether a face can carry water in the local step at hand: see [`Shower::carries`].
    #[inline(always)]
    fn carries(&self, f: usize) -> bool {
        self.shower.as_ref().is_none_or(|s| s.carries(f))
    }

    /// Finds which faces of the levels at hand can carry water, before any of them moves.
    fn wake(&mut self, levels: std::ops::RangeInclusive<usize>, due: impl Fn(usize) -> bool) {
        if let Some(shower) = &mut self.shower {
            for l in levels.filter(|&l| due(l)) {
                shower.wake(&self.p.mesh, self.grain, &self.faces[l], &self.area);
            }
        }
    }

    /// Finds the active cells and faces. With rain in the plan they are all of them: it may fall
    /// anywhere, and each failed attempt at a step can let it onto cells further from the water.
    fn activate(&mut self) {
        let m = &self.p.mesh;
        if self.shower.is_some() {
            if self.active.len() < m.nc || self.active_faces.len() < m.nf {
                self.is_active.fill(true);
                self.face_active.fill(true);
                self.active = (0..m.nc as u32).collect();
                self.active_faces = (0..m.nf as u32).collect();
            }
            return;
        }
        let vol = &self.state.vol;
        let wet = |c: usize| vol[c] != 0.0;
        let same = |(c, was): (usize, &bool)| *was == wet(c);
        if self.wet.len() == vol.len() && self.wet.iter().enumerate().all(same) {
            return;
        }
        self.wet.clear();
        self.wet.extend((0..vol.len()).map(wet));
        self.is_active.copy_from_slice(&self.wet);
        self.face_active.fill(false);
        self.active_faces.clear();
        rising(&mut self.active, &self.is_active);
        for &c in &self.always {
            if !std::mem::replace(&mut self.is_active[c as usize], true) {
                self.active.push(c);
            }
        }
        let mut from = 0;
        for ring in 0..=MARGIN {
            let to = self.active.len();
            for i in from..to {
                for k in m.faces_of(self.active[i] as usize) {
                    let f = m.cf[k] as usize;
                    if !std::mem::replace(&mut self.face_active[f], true) {
                        self.active_faces.push(f as u32);
                    }
                    for c in [m.a[f], m.b[f]] {
                        if ring < MARGIN
                            && c != OUTSIDE
                            && !std::mem::replace(&mut self.is_active[c as usize], true)
                        {
                            self.active.push(c);
                        }
                    }
                }
            }
            from = to;
        }
        rising(&mut self.active, &self.is_active);
        rising(&mut self.active_faces, &self.face_active);
    }

    /// Sets the state from depths over the cells' lowest points and face velocities.
    pub fn set(&mut self, depth: &[f64], velocity: &[f64]) {
        let t = &self.p.mesh.cell;
        self.state.vol = (0..depth.len())
            .map(|c| t.volume(c, t.bottom(c) + depth[c]))
            .collect();
        self.state.eta = vec![0.0; depth.len()];
        self.state.u = velocity.to_vec();
        let every: Vec<u32> = (0..depth.len() as u32).collect();
        self.stages(&every);
        self.culverts.rest();
    }

    /// The state of the cells as the culverts see it.
    fn cells_now(&self) -> Cells<'_> {
        Cells {
            eta: &self.state.eta,
            surf: &self.surf,
            vx: &self.vx,
            vy: &self.vy,
        }
    }

    /// Flow and velocity of a culvert barrel as HEC-RAS 2025 saves them.
    pub fn saved_culvert(&self, i: usize) -> (f64, f64) {
        self.culverts.saved(i, self.cells_now())
    }

    /// What the culvert flows are moved over in a global step of `g`: all of it where it starts,
    /// then in the middle of each local step half the finest step the plan has levels for, whatever
    /// the level of the barrel, as in HEC-RAS 2025.
    fn culvert_steps(top: usize, g: f64) -> [f64; 2] {
        [g, 0.5 * (g / f64::from(1u32 << (top - 1)))]
    }

    /// Moves the culvert flows of a level towards the present stages: over `dt`, at the start of a
    /// global step or in the `middle` of a local one.
    fn follow(&mut self, level: usize, middle: bool, dt: f64) {
        if self.culverts.is_empty() {
            return;
        }
        let mut culverts = std::mem::take(&mut self.culverts);
        culverts.follow(self.grain, level, middle, dt, self.cells_now());
        self.culverts = culverts;
    }

    /// Depth of a cell as HEC-RAS 2025 saves it: the difference of two `f32` stages.
    pub fn saved_depth(&self, c: usize) -> f32 {
        self.state.eta[c] as f32 - self.p.mesh.cell.bottom(c) as f32
    }

    /// Flow of a face as HEC-RAS 2025 saves it: its velocity through its area at the present
    /// stages. A boundary face saves the flow of the last step.
    pub fn saved_flow(&self, f: usize) -> f32 {
        let m = &self.p.mesh;
        if m.b[f] == OUTSIDE && self.edge[f] != Edge::Stage {
            return self.q[f] as f32;
        }
        let u = self.state.u[f];
        let z = Self::face_stage(m, &self.stages, &self.state.eta, f, u);
        (m.face.area(f, z, &mut 0) * u) as f32
    }

    /// Stage and surface area of the cells of a list at their volumes.
    fn stages(&mut self, list: &[u32]) {
        let (t, vol) = (&self.p.mesh.cell, &self.state.vol);
        let out = (
            &mut self.state.eta[..],
            &mut self.surf[..],
            &mut self.cell_row[..],
        );
        each(self.grain, list, out, |c, i, (eta, surf, row)| {
            (eta[i], surf[i]) = t.stage(c, vol[c], &mut row[i]);
        });
    }

    pub fn volume(&self) -> f64 {
        self.state.vol.iter().sum()
    }

    /// Stage at a face: the cell the flow comes from, or the higher one when nothing moves. A stage
    /// line has its own rule.
    #[inline(always)]
    fn face_stage(m: &Mesh, lines: &StageLines, eta: &[f64], f: usize, u: f64) -> f64 {
        let ea = eta[m.a[f] as usize];
        if m.b[f] == OUTSIDE {
            return lines.face_stage(f, ea);
        }
        let eb = eta[m.b[f] as usize];
        if u > 0.0 {
            ea
        } else if u < 0.0 {
            eb
        } else {
            ea.max(eb)
        }
    }

    /// Area of a face at the present stages. The caller keeps the row it was found in or not.
    #[inline(always)]
    fn area_at(m: &Mesh, lines: &StageLines, eta: &[f64], f: usize, u: f64, row: &mut u32) -> f64 {
        m.face.area(f, Self::face_stage(m, lines, eta, f, u), row)
    }

    fn area_now(&self, f: usize) -> f64 {
        let u = self.state.u[f];
        Self::area_at(&self.p.mesh, &self.stages, &self.state.eta, f, u, &mut 0)
    }

    /// Leaves the sources out of the next global step, the first after a warm-up. The run begins
    /// anew there, from the state the warm-up left.
    pub fn hold_sources(&mut self) {
        self.held = true;
        self.culverts.rest();
        if let Some(x) = &mut self.mix {
            x.forget();
        }
        if let Some(w) = &mut self.whole {
            w.begun = false;
            w.outlet.fill(f64::NAN);
        }
    }

    /// Lets the rain fall: a warm-up has none.
    pub fn open_weather(&mut self, first_step_dry_rain: bool) {
        self.raining = self.p.rain.is_some();
        if let Some(shower) = &mut self.shower {
            shower.first_step_dry_rain = first_step_dry_rain;
        }
    }

    /// Boundary flows and sources for a global step from time `t`, in full when `ramp` is 1.
    fn force(&mut self, t: i64, ramp: f64) {
        for &c in &self.source_cells {
            self.source[c as usize] = 0.0;
        }
        for b in self.p.boundaries.iter().filter(|_| !self.held) {
            if let Boundary::Source { cells, series, .. } = b {
                let q = series.at(t) * ramp;
                for &(c, share) in cells {
                    self.source[c as usize] += q * share;
                }
            }
        }
        for inflow in &mut self.inflows {
            let Boundary::Flow { series, .. } = &self.p.boundaries[inflow.boundary] else {
                unreachable!("an inflow is made from a flow boundary")
            };
            inflow.total = series.at(t) * ramp;
            inflow.entry = inflow.rating.entry_stage(inflow.total);
        }
        self.stages.read(self.p, t, ramp);
        self.share();
    }

    /// Shares each boundary flow at the present stages: all its faces see the highest stage of
    /// their wet cells, and at least the one the flow enters at.
    fn share(&mut self) {
        let m = &self.p.mesh;
        for inflow in &mut self.inflows {
            let mut stage = inflow.entry;
            for &f in inflow.rating.faces() {
                let c = m.a[f as usize] as usize;
                if self.state.vol[c] > 0.0 {
                    stage = stage.max(self.state.eta[c]);
                }
            }
            inflow.stage = stage;
            inflow.rating.shares(stage, &mut inflow.flow);
            for q in &mut inflow.flow {
                *q *= inflow.total;
            }
        }
    }

    /// Recomputes the flow of every active face from its velocity. The perimeter faces of a boundary
    /// get both from the boundary, once at the start of a global step; those of a stage line keep the
    /// stage of the last global step until the velocities move.
    fn flows(&mut self) {
        self.stages.go_back();
        let (p, m) = (self.p, &self.p.mesh);
        let (edge, inflows, eta) = (&self.edge, &self.inflows, &self.state.eta);
        let whole = self.whole.as_ref();
        let carries = whole.is_some_and(|w| w.begun);
        let holds = |f: usize| match edge[f] {
            Edge::Wall => m.b[f] == OUTSIDE || p.plan.symmetric,
            Edge::Inflow(line, _) => p.plan.symmetric && inflows[line as usize].total == 0.0,
            Edge::Stage => p.plan.symmetric,
            Edge::Normal(_) => false,
        };
        let lines = &self.stages;
        let out = (
            &mut self.state.u[..],
            &mut self.q[..],
            &mut self.area[..],
            &mut self.face_row[..],
        );
        each(self.grain, &self.active_faces, out, |f, i, out| {
            let (u, q) = (&mut out.0[i], &mut out.1[i]);
            let (area, row) = (&mut out.2[i], &mut out.3[i]);
            if carries && holds(f) {
                if m.b[f] == OUTSIDE && edge[f] != Edge::Stage {
                    *u = 0.0;
                }
                return;
            }
            *area = match edge[f] {
                Edge::Inflow(line, _) => m.face.area(f, inflows[line as usize].stage, row),
                _ => Self::area_at(m, lines, eta, f, *u, row),
            };
            match edge[f] {
                Edge::Wall if m.b[f] == OUTSIDE => (*u, *q) = (0.0, 0.0),
                Edge::Wall | Edge::Stage => *q = *area * *u,
                Edge::Inflow(line, k) => {
                    // A face over the line's stage may still have a share, from the row above that
                    // stage in the table. Its cell gets the water; the face shows no velocity.
                    *q = -inflows[line as usize].flow[k as usize];
                    *u = *q / area.max(LEAST_EDGE_AREA);
                }
                Edge::Normal(root) => {
                    let mut z = eta[m.a[f] as usize];
                    if let Some(w) = whole.filter(|w| !w.outlet[f].is_nan()) {
                        z = w.outlet[f];
                        *area = m.face.area(f, z, row);
                    }
                    (*u, *q) = Self::outlet(p, z, f, root, *area);
                }
            }
        });
        self.stages.go_on();
    }

    /// The velocity and flow at a face of a normal-depth line that is open over `area`.
    #[inline(always)]
    fn outlet(p: &Problem, z: f64, f: usize, root: f64, area: f64) -> (f64, f64) {
        let q = root * p.constants.manning * p.mesh.face.conveyance(f, z);
        (q / area.max(LEAST_EDGE_AREA), q)
    }

    /// Recomputes the flow of the inner faces of a level and of those of stage lines, and the area
    /// alone of its other boundary faces. A plain plan looks at its outlets again as well, at the
    /// start of each of their own steps; a symmetric one holds their flow through the global step.
    fn level_flows(&mut self, level: usize) {
        let (p, m) = (self.p, &self.p.mesh);
        let walls = self.whole.is_some();
        if let Some(w) = &mut self.whole {
            for &(f, _) in &self.edge_before {
                w.outlet[f as usize] = self.state.eta[m.a[f as usize] as usize];
            }
        }
        let (edge, eta) = (&self.edge, &self.state.eta);
        let lines = &self.stages;
        let plain = !p.plan.symmetric;
        let out = (
            &mut self.state.u[..],
            &mut self.q[..],
            &mut self.area[..],
            &mut self.face_row[..],
        );
        each(self.grain, &self.faces[level], out, |f, i, out| {
            let (u, q) = (&mut out.0[i], &mut out.1[i]);
            let (area, row) = (&mut out.2[i], &mut out.3[i]);
            let inner = m.b[f] != OUTSIDE || edge[f] == Edge::Stage;
            if inner || walls || edge[f] != Edge::Wall {
                *area = Self::area_at(m, lines, eta, f, *u, row);
            }
            if inner {
                *q = *area * *u;
            } else if let (true, Edge::Normal(root)) = (plain, edge[f]) {
                (*u, *q) = Self::outlet(p, eta[m.a[f] as usize], f, root, *area);
            }
        });
    }

    /// The longest step of every active cell; returns the shortest of them. A cell that is mostly
    /// dry has a floor under its outflow limit, and its outflow is cut in proportion.
    pub fn limits(&mut self, t: i64, ramp: f64) -> f64 {
        self.force(t, ramp);
        self.activate();
        for (f, before) in &mut self.edge_before {
            let f = *f as usize;
            *before = [self.state.u[f], self.q[f], self.area[f]];
        }
        self.flows();
        if let Some(w) = &mut self.whole {
            w.begun = true;
            let [q, area, outlet] = &mut w.start;
            for (to, from) in [(q, &self.q), (area, &self.area), (outlet, &w.outlet)] {
                copy(self.grain, to, from);
            }
        }
        let m = &self.p.mesh;
        self.now = t;
        if let Some(shower) = &mut self.shower {
            shower.begin(m, self.grain, &self.active, &self.active_faces, &self.area);
        }
        let g = self.p.constants.gravity;
        // The outflow limit goes to `limit` first; the floor under it needs every wave limit.
        let (area, q) = (&self.area, &self.q);
        let rained = self.shower.as_ref().map(|s| &s.falls[..]);
        let (surf, vol) = (&self.surf, &self.state.vol);
        let culverts = &self.culverts;
        let out = (
            &mut self.limit[..],
            &mut self.wave_limit[..],
            &mut self.dry_wave[..],
        );
        each(
            self.grain,
            &self.active,
            out,
            |c, i, (limit, wave_limit, dry_wave)| {
                let (mut wave, mut out) = (0.0, 0.0);
                for k in m.faces_of(c) {
                    let f = m.cf[k] as usize;
                    if m.b[f] != OUTSIDE {
                        wave += g * area[f] / m.dist[f];
                    }
                    out += (m.cf_sign[k] * q[f]).max(0.0);
                }
                let piped = culverts.leaving(c);
                if piped > 0.0 {
                    out += piped;
                }
                if let Some(rained) = rained {
                    out -= rained[c];
                }
                let wave = if wave > 0.0 {
                    (2.0 * surf[c] / wave).sqrt()
                } else {
                    f64::INFINITY
                };
                let wet = vol[c] > 0.0;
                wave_limit[i] = if wet { wave } else { f64::INFINITY };
                dry_wave[i] = if wet { f64::INFINITY } else { wave };
                // A barrel can draw on a dry cell, whose bed is over the invert: no step is short
                // enough for that.
                limit[i] = if out > 0.0 && (wet || piped > 0.0) {
                    vol[c] / out
                } else {
                    f64::INFINITY
                };
            },
        );
        let wave_limit = &self.wave_limit;
        let dry_wave = &self.dry_wave;
        let strict = self.strict;
        let wave_least = least(self.grain, &self.active, &|c| {
            if strict {
                wave_limit[c].min(dry_wave[c])
            } else {
                wave_limit[c]
            }
        });
        let floor = (self.p.plan.least_outflow_step / self.p.plan.safety).min(wave_least);
        let damp = self.p.plan.damp_ratio;
        let out = (&mut self.limit[..], &mut self.keep[..]);
        each(self.grain, &self.active, out, |c, i, (limit, keep)| {
            let mut dt = limit[i];
            keep[i] = 1.0;
            if dt < floor && surf[c] <= damp * m.cell.plan[c] {
                keep[i] = dt / floor;
                dt = floor;
            }
            limit[i] = dt.min(wave_limit[c]);
        });
        let mixing = if let Some(mut x) = self.mix.take() {
            let longest = x.limits(&self.now(), floor);
            self.mix = Some(x);
            longest
        } else {
            f64::INFINITY
        };
        let (limit, dry_wave) = (&self.limit, &self.dry_wave);
        let longest = least(self.grain, &self.active, &|c| {
            if strict {
                limit[c].min(dry_wave[c])
            } else {
                limit[c]
            }
        });
        longest.min(mixing)
    }

    /// Sets the levels for a global step of `g` seconds from the limits last computed.
    fn set_levels(&mut self, g: f64) {
        let (limit, dry_wave) = (&self.limit, &self.dry_wave);
        self.culverts
            .set_idle(|c| limit[c].min(dry_wave[c]) < f64::INFINITY);
        let top = self.p.plan.levels;
        let finest = g / f64::from(1u32 << (top - 1));
        let (safety, limit, dry_wave) = (self.p.plan.safety, &self.limit, &self.dry_wave);
        let (m, shower, area) = (&self.p.mesh, self.shower.as_ref(), &self.area);
        each(self.grain, &self.active, &mut self.raw[..], |c, i, raw| {
            if shower.is_some_and(|s| !s.awake(m, c, area)) {
                raw[i] = top as u8 + ASLEEP;
                return;
            }
            let have = safety * limit[c].min(dry_wave[c]);
            let mut l = 1;
            while l < top && have >= finest * f64::from(1u32 << l) {
                l += 1;
            }
            raw[i] = l as u8;
        });
        self.spread_levels();
    }

    /// Gives each face the finer level of its two cells, and each cell the finest level of its
    /// faces, from the levels the cells ask for themselves.
    fn spread_levels(&mut self) {
        let top = self.p.plan.levels;
        let m = &self.p.mesh;
        for list in self
            .cells
            .iter_mut()
            .chain(&mut self.faces)
            .chain(&mut self.near)
        {
            list.clear();
        }
        for &c in &self.active {
            self.level[c as usize] = self.raw[c as usize].min(top as u8);
        }
        for &f in &self.active_faces {
            let f = f as usize;
            let (a, b) = (m.a[f] as usize, m.b[f]);
            // A cell past the margin is dry, and so at the coarsest level.
            let raw = |c: usize| {
                if self.is_active[c] {
                    self.raw[c].min(top as u8)
                } else {
                    top as u8
                }
            };
            let mut l = raw(a);
            if b != OUTSIDE {
                l = l.min(raw(b as usize));
                self.level[b as usize] = self.level[b as usize].min(l);
            }
            self.level[a] = self.level[a].min(l);
            self.face_level[f] = l;
            self.faces[l as usize].push(f as u32);
        }
        let level = &mut self.level;
        self.culverts
            .set_levels(&self.raw, |c, l| level[c] = level[c].min(l));
        for &c in &self.active {
            self.cells[self.level[c as usize] as usize].push(c);
            self.near_level[c as usize] = self.level[c as usize];
        }
        for &f in &self.active_faces {
            let (a, b) = (m.a[f as usize] as usize, m.b[f as usize]);
            if b != OUTSIDE {
                let b = b as usize;
                let l = self.level[a].min(self.level[b]);
                self.near_level[a] = self.near_level[a].min(l);
                self.near_level[b] = self.near_level[b].min(l);
            }
        }
        for &c in &self.active {
            self.near[self.near_level[c as usize] as usize].push(c);
        }
    }

    /// Has both cells of every barrel ask for the finer level the two have come to, and spreads the
    /// levels again: before a global step is taken again, not before its first try.
    fn tie_levels(&mut self) {
        if self.culverts.is_empty() {
            return;
        }
        let raw = &mut self.raw;
        self.culverts.tie(&self.level, |c, l| raw[c] = l);
        self.spread_levels();
    }

    fn group(&self, group: Group, level: usize) -> &[u32] {
        match group {
            Group::Cells => &self.cells[level],
            Group::Near => &self.near[level],
        }
    }

    /// Fits a velocity to the face velocities of every cell of a list. `due` tells which face
    /// levels are about to take a velocity step: their areas are taken at the present stages. The
    /// others, and those of walls and outlets always, are the areas of their last flows.
    fn fit(&mut self, group: Group, level: usize, due: impl Fn(u8) -> bool + Sync) {
        let (mut vx, mut vy) = (std::mem::take(&mut self.vx), std::mem::take(&mut self.vy));
        let p = self.p;
        let m = &p.mesh;
        let list = self.group(group, level);
        each(
            self.grain,
            list,
            (&mut vx[..], &mut vy[..]),
            |c, i, (vx, vy)| {
                let least = p.constants.min_weight * m.area[c];
                let (mut xx, mut xy, mut yy, mut rx, mut ry) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for k in m.faces_of(c) {
                    let f = m.cf[k] as usize;
                    let u = self.state.u[f];
                    let moves = m.b[f] != OUTSIDE || self.edge[f] != Edge::Wall;
                    let area = if moves && due(self.face_level[f]) && self.carries(f) {
                        Self::area_at(m, &self.stages, &self.state.eta, f, u, &mut {
                            self.face_row[f]
                        })
                    } else {
                        self.area[f]
                    };
                    let w = area.max(least);
                    let (nx, ny) = (m.nx[f], m.ny[f]);
                    xx += w * nx * nx;
                    xy += w * nx * ny;
                    yy += w * ny * ny;
                    let wu = w * u;
                    rx += wu * nx;
                    ry += wu * ny;
                }
                let det = xx * yy - xy * xy;
                let trace = xx + yy;
                (vx[i], vy[i]) = if det > 1e-12 * trace * trace {
                    ((yy * rx - xy * ry) / det, (xx * ry - xy * rx) / det)
                } else {
                    (0.0, 0.0)
                };
            },
        );
        (self.vx, self.vy) = (vx, vy);
        self.culverts.moving();
    }

    /// Sums the inflow of every cell of a list and the momentum it brings. `due` tells which face
    /// levels are about to take a velocity step: those carry their old velocity through their new
    /// area.
    fn gather(&mut self, group: Group, level: usize, due: impl Fn(u8) -> bool + Sync) {
        let mut sums = [&mut self.win, &mut self.mx, &mut self.my].map(std::mem::take);
        let m = &self.p.mesh;
        let list = self.group(group, level);
        let [win, mx, my] = &mut sums;
        let out = (&mut win[..], &mut mx[..], &mut my[..]);
        each(self.grain, list, out, |c, i, out| {
            let (mut w, mut mx, mut my) = (0.0, 0.0, 0.0);
            for k in m.faces_of(c) {
                let f = m.cf[k] as usize;
                let u = self.state.u[f];
                let area = if due(self.face_level[f]) && self.carries(f) {
                    Self::area_at(m, &self.stages, &self.state.eta, f, u, &mut {
                        self.face_row[f]
                    })
                } else {
                    self.area[f]
                };
                let inward = -m.cf_sign[k] * (area * u);
                if inward > 0.0 {
                    let other = if m.a[f] as usize == c { m.b[f] } else { m.a[f] };
                    let (vx, vy) = if other == OUTSIDE {
                        (u * m.nx[f], u * m.ny[f])
                    } else {
                        (self.vx[other as usize], self.vy[other as usize])
                    };
                    w += inward;
                    mx += inward * vx;
                    my += inward * vy;
                }
            }
            if !self.culverts.is_empty() {
                let mut sums = [w, mx, my];
                self.culverts.gather(c, &mut sums);
                [w, mx, my] = sums;
            }
            (out.0[i], out.1[i], out.2[i]) = (w, mx, my);
        });
        [self.win, self.mx, self.my] = sums;
    }

    fn now(&self) -> Now<'_> {
        Now {
            m: &self.p.mesh,
            k: &self.p.constants,
            grain: self.grain,
            vol: &self.state.vol,
            eta: &self.state.eta,
            surf: &self.surf,
            u: &self.state.u,
            vx: &self.vx,
            vy: &self.vy,
            area: &self.area,
            face_row: &self.face_row,
            level: &self.level,
            face_level: &self.face_level,
            active: &self.active,
            active_faces: &self.active_faces,
            is_active: &self.is_active,
        }
    }

    /// Adds the momentum the cells of the due levels take in by turbulent mixing to what
    /// [`Engine::gather`] found, for the same cells.
    fn mix(&mut self, group: Group, due: impl Fn(u8) -> bool + Sync) {
        let Some(mut x) = self.mix.take() else { return };
        let (mut mx, mut my) = (std::mem::take(&mut self.mx), std::mem::take(&mut self.my));
        let now = self.now();
        x.renew(&now, &self.near, &due);
        let alone = !self.p.plan.advection;
        for l in (0..self.near.len()).filter(|&l| due(l as u8)) {
            x.add(&now, self.group(group, l), &due, alone, &mut mx, &mut my);
        }
        (self.mix, self.mx, self.my) = (Some(x), mx, my);
    }

    /// The velocity step of the inner faces of a level and of those of stage lines.
    fn velocity(&mut self, level: usize, dt: f64) {
        let mut u = std::mem::take(&mut self.state.u);
        let mut row = std::mem::take(&mut self.face_row);
        let out = (&mut u[..], &mut row[..]);
        each(self.grain, &self.faces[level], out, |f, i, (u, row)| {
            if self.p.mesh.b[f] != OUTSIDE && self.carries(f) {
                u[i] = self.next_velocity(f, dt, u[i], &mut row[i]);
            } else if let Some(stage) = self.stages.of(f) {
                u[i] = self.next_stage_velocity(f, dt, u[i], stage, &mut row[i]);
            }
        });
        (self.state.u, self.face_row) = (u, row);
    }

    /// Whether a face has carried nothing so far in a global step and is beside a cell of a finer
    /// level, `finest` being the finer level of its cells.
    #[inline(always)]
    fn waits(&self, f: usize, finest: u8) -> bool {
        self.mixed && finest < self.face_level[f] && self.area[f] == 0.0
    }

    /// The cell velocities the drag of an inner face takes, `finest` being the finer level of its cells.
    #[inline(always)]
    fn drag_velocities(&self, f: usize, finest: u8) -> [&[f64]; 2] {
        // With several levels the drag takes each cell's velocity from the middle of the cell's own
        // step. A face that carried nothing so far, beside a cell of a finer level, takes the
        // velocities before the global step.
        if !self.mixed {
            [&self.vx, &self.vy]
        } else if self.waits(f, finest) {
            [&self.saved_v[0], &self.saved_v[1]]
        } else {
            [&self.own_v[0], &self.own_v[1]]
        }
    }

    /// The velocity of an inner face `dt` after it was `u`.
    #[inline(always)]
    fn next_velocity(&self, f: usize, dt: f64, u: f64, row: &mut u32) -> f64 {
        let p = self.p;
        let (m, k) = (&p.mesh, &p.constants);
        let (a, b) = (m.a[f] as usize, m.b[f] as usize);
        let z = Self::face_stage(m, &self.stages, &self.state.eta, f, u);
        let s: Section = m.face.section(f, z, row);
        if !(s.area > 0.0) {
            return 0.0;
        }
        let [vx, vy] = self.drag_velocities(f, self.level[a].min(self.level[b]));
        let along = 0.5 * ((vy[a] + vy[b]) * m.nx[f] - (vx[a] + vx[b]) * m.ny[f]);
        let speed = (u * u + along * along).sqrt();
        let drag = k.friction / (s.smooth * cbrt_det(s.smooth)) * speed;
        let (mut c0, mut c1) = (0.0, 0.0);
        if p.plan.advection || self.mix.is_some() {
            let (da, db) = (m.da[f], m.db[f]);
            let (sa, sb) = (self.surf[a], self.surf[b]);
            let depth = da * (self.state.vol[a] / sa) + db * (self.state.vol[b] / sb);
            let den = depth.max(k.min_depth * (da + db));
            let (wa, wb) = (da / m.area[a] / den, db / m.area[b] / den);
            c0 = wa * self.win[a] + wb * self.win[b];
            c1 = wa * (self.mx[a] * m.nx[f] + self.my[a] * m.ny[f])
                + wb * (self.mx[b] * m.nx[f] + self.my[b] * m.ny[f]);
        }
        let push = k.gravity * (self.state.eta[b] - self.state.eta[a]) / m.dist[f];
        let now = p.plan.implicit * c0;
        let before = if u > 0.0 { a } else { b };
        let u = (u - dt * push + dt * (c1 - (c0 - now) * u)) / (1.0 + dt * drag + dt * now);
        let from = if u > 0.0 { a } else { b };
        // Turned towards a dry cell, a face is at rest: next time it looks at the higher side.
        if self.state.vol[from] > 0.0 {
            u * self.keep[if self.strict { before } else { from }]
        } else {
            0.0
        }
    }

    /// The velocity of a face under a stage line `dt` after it was `u`.
    fn next_stage_velocity(&self, f: usize, dt: f64, u: f64, stage: f64, row: &mut u32) -> f64 {
        let m = &self.p.mesh;
        let a = m.a[f] as usize;
        let cell = self.state.eta[a];
        let s = m.face.section(f, stage_bc::mean_stage(cell, stage), row);
        // The drag of a face that waits takes nothing from its cell.
        let along = if self.waits(f, self.level[a]) {
            0.0
        } else {
            let [vx, vy] = self.drag_velocities(f, self.level[a]);
            vy[a] * m.nx[f] - vx[a] * m.ny[f]
        };
        let u = stage_bc::next_velocity(&self.p.constants, &s, u, along, dt, stage - cell, m.da[f]);
        if u <= 0.0 {
            u
        } else if self.state.vol[a] > 0.0 {
            u * self.keep[a]
        } else {
            0.0
        }
    }

    /// Moves the volumes of the cells of a level over `dt` with the flows their faces carry.
    fn fill(&mut self, level: usize, dt: f64) {
        let m = &self.p.mesh;
        let (q, source, culverts) = (&self.q, &self.source, &self.culverts);
        let rain = self.shower.as_ref().map(|s| &s.flow[..]);
        // A flag that is only ever raised: which thread raises it first does not matter.
        let overdrawn = AtomicBool::new(self.overdrawn);
        let out = (
            (&mut self.state.vol[..], &mut self.short[..]),
            (&mut self.state.eta[..], &mut self.surf[..]),
            &mut self.cell_row[..],
        );
        each(self.grain, &self.cells[level], out, |c, i, out| {
            let ((vol, short), (eta, surf), row) = out;
            let mut out = 0.0;
            for k in m.faces_of(c) {
                out += m.cf_sign[k] * q[m.cf[k] as usize];
            }
            if !culverts.is_empty() {
                out += culverts.net(c);
            }
            let gain = rain.map_or(source[c], |rain| source[c] + rain[c]);
            vol[i] += dt * (gain - out);
            if vol[i] < 0.0 {
                short[i] = true;
                overdrawn.store(true, Ordering::Relaxed);
            }
            (eta[i], surf[i]) = m.cell.stage(c, vol[i], &mut row[i]);
        });
        self.overdrawn = overdrawn.into_inner();
        self.moved.add(&m.a, &self.level, level, q, dt);
    }

    /// Sets the rain of an attempt at a step of `g` ticks.
    fn pour(&mut self, g: i64) {
        if self.raining
            && let (Some(shower), Some(rain)) = (&mut self.shower, &self.p.rain)
        {
            if let Some(storm) = &self.storm {
                shower.distribute(
                    &self.p.mesh,
                    self.grain,
                    super::weather::Rates::PerCell(&storm.excess),
                );
            } else {
                shower.set((&self.p.mesh, rain), self.grain, self.now, g);
            }
        }
    }

    /// Takes one global step of `ticks` ticks after [`Engine::limits`]; `again` after a refusal, which
    /// keeps the levels. Returns false, with the state as it was, when the step is refused.
    pub fn step(&mut self, ticks: i64, again: bool) -> Result<bool, crate::quarantine::Mode2Error> {
        if self.raining
            && let (Some(storm), Some(rain)) = (&mut self.storm, &self.p.rain)
        {
            storm.trial(rain, self.now, ticks)?;
        }
        self.pour(ticks);
        let g = seconds(ticks);
        if let (true, Some(w)) = (again, &mut self.whole) {
            let [q, area, outlet] = &w.start;
            for (to, from) in [
                (&mut self.q, q),
                (&mut self.area, area),
                (&mut w.outlet, outlet),
            ] {
                copy(self.grain, to, from);
            }
        } else if again {
            self.share();
            self.flows();
            self.tie_levels();
        } else {
            self.set_levels(g);
        }
        // A cell that is dry now has no velocity, whatever its faces last had.
        let [saved_x, saved_y] = &mut self.saved_v;
        let (vx, vy, vol) = (&self.vx, &self.vy, &self.state.vol);
        let out = (&mut saved_x[..], &mut saved_y[..]);
        each(self.grain, &self.active, out, |c, i, (x, y)| {
            (x[i], y[i]) = if vol[c] > 0.0 {
                (vx[c], vy[c])
            } else {
                (0.0, 0.0)
            };
        });
        for (to, from) in [
            (&mut self.saved.vol, &self.state.vol),
            (&mut self.saved.eta, &self.state.eta),
            (&mut self.saved.u, &self.state.u),
        ] {
            copy(self.grain, to, from);
        }
        if let Some(x) = &mut self.mix {
            x.keep();
        }
        self.culverts.keep();
        let mut refined = 0;
        loop {
            self.advance(g);
            if refined < MOST_REFINED
                && let Some(finer) = self.refine()
            {
                refined += u32::from(finer);
                self.refined += 1;
                self.restore();
                self.culverts.put_back();
                self.raise(true);
                self.pour(ticks);
                self.spread_levels();
                self.tie_levels();
                self.flows();
                // The edge faces go back further, to what they carried in the last global step.
                for &(f, [u, q, area]) in &self.edge_before {
                    let f = f as usize;
                    self.state.u[f] = u;
                    self.q[f] = q;
                    self.area[f] = area;
                }
                continue;
            }
            let good = self.acceptable();
            if good {
                self.held = false;
                self.record(g);
            } else {
                self.raise(false);
                self.restore();
                self.culverts.after_refusal();
            }
            return Ok(good);
        }
    }

    /// Makes every cell that gave away more than it held ask for the next finer level. Returns
    /// nothing when the step is not worth another attempt: no such cell could, or, in rain, one of
    /// them could not. Otherwise returns whether the attempt counts, which it does once the level
    /// of a cell that takes part gets finer.
    fn refine(&mut self) -> Option<bool> {
        if !self.overdrawn {
            return None;
        }
        let top = self.p.plan.levels as u8;
        let (mut any, mut finer, mut stuck) = (false, false, false);
        for &c in &self.active {
            let c = c as usize;
            if self.short[c] && self.raw[c] > 1 {
                finer |= self.raw[c] <= top;
                self.raw[c] -= 1;
                any = true;
            } else if self.short[c] {
                stuck = true;
            }
        }
        (any && !(stuck && self.shower.is_some())).then_some(finer)
    }

    /// Lets faces carry water after a failed attempt: see [`Shower::failed`].
    fn raise(&mut self, again: bool) {
        if let Some(shower) = &mut self.shower {
            let level = |c: usize| if self.short[c] { self.raw[c] } else { u8::MAX };
            shower.failed(&self.p.mesh, level, self.p.plan.levels as u8, again);
        }
    }

    /// Goes back to the start of the global step.
    fn restore(&mut self) {
        for (to, from) in [
            (&mut self.state.vol, &self.saved.vol),
            (&mut self.state.eta, &self.saved.eta),
            (&mut self.state.u, &self.saved.u),
            (&mut self.vx, &self.saved_v[0]),
            (&mut self.vy, &self.saved_v[1]),
        ] {
            copy(self.grain, to, from);
        }
        if let Some(x) = &mut self.mix {
            x.restore();
        }
        let active = std::mem::take(&mut self.active);
        self.stages(&active);
        self.active = active;
    }

    /// Whether no cell was overdrawn, no stage moved further than the scheme accepts, and every
    /// volume, stage, velocity and flow is a finite number.
    fn acceptable(&self) -> bool {
        let most = self.p.constants.max_rise;
        let (now, before) = (&self.state, &self.saved);
        !self.overdrawn
            && all(self.grain, &self.active, &|c| {
                // Written so that a stage that is not a number is refused.
                (now.eta[c] - before.eta[c]).abs() <= most && now.vol[c].is_finite()
            })
            && all(self.grain, &self.active_faces, &|f| {
                now.u[f].is_finite() && self.q[f].is_finite() && self.area[f].is_finite()
            })
    }

    /// Runs the local steps of a global step, up to the first in which a cell is overdrawn.
    fn advance(&mut self, g: f64) {
        if std::mem::take(&mut self.overdrawn) {
            self.short.fill(false);
        }
        self.moved.clear();
        let top = self.p.plan.levels as usize;
        let lowest = (1..=top)
            .find(|&l| !self.faces[l].is_empty())
            .unwrap_or(top);
        let ticks = 1usize << (top - lowest);
        let dt = g / ticks as f64;
        if self.p.plan.symmetric {
            self.symmetric(lowest, top, ticks, dt);
        } else {
            self.plain(lowest, top, ticks, dt);
        }
    }

    /// Adds a finished global step to the ledger. Sources and most flows over the edge hold through
    /// it; the others were added up as they went.
    fn record(&mut self, g: f64) {
        let l = &mut self.ledger;
        for &(f, _) in &self.edge_before {
            if self.moved.has(f) {
                continue;
            }
            let q = self.q[f as usize];
            l.inflow += (-q).max(0.0) * g;
            l.outflow += q.max(0.0) * g;
        }
        for &[into, out] in self.moved.volumes() {
            l.inflow += into;
            l.outflow += out;
        }
        for i in &self.inflows {
            let entered: f64 = i.rating.faces().iter().map(|&f| -self.q[f as usize]).sum();
            l.not_entered += (i.total - entered) * g;
        }
        let sources = self.source_cells.iter().map(|&c| self.source[c as usize]);
        l.sources += sources.sum::<f64>() * g;
        if let Some(shower) = &self.shower {
            if self.raining
                && let (Some(storm), Some(rain)) = (&mut self.storm, &self.p.rain)
            {
                storm.accept(rain, &self.p.mesh.cell.plan, &shower.flow, g);
            }
            let [taken, missed] = shower.sums(self.grain);
            l.rain += taken * g;
            l.rain_missed += missed * g;
        }
    }

    /// Volume step, then velocity step.
    fn plain(&mut self, lowest: usize, top: usize, ticks: usize, dt: f64) {
        let piped = Self::culvert_steps(top, dt * ticks as f64);
        for l in lowest..=top {
            self.follow(l, false, piped[0]);
        }
        for tick in 0..ticks {
            let period = |l: usize| 1usize << (l - lowest);
            for l in lowest..=top {
                if tick > 0 && tick % period(l) == 0 {
                    self.level_flows(l);
                }
            }
            let ends = |l: usize| (tick + 1) % period(l) == 0;
            self.wake(lowest..=top, ends);
            for l in lowest..=top {
                if tick % period(l) == 0 {
                    self.fit(Group::Cells, l, |_| false);
                }
            }
            for l in (lowest..=top).filter(|&l| ends(l)) {
                self.fill(l, dt * period(l) as f64);
            }
            if self.overdrawn {
                return;
            }
            if self.p.plan.advection {
                for l in (lowest..=top).filter(|&l| ends(l)) {
                    self.gather(Group::Cells, l, |l| ends(l as usize));
                }
            }
            self.mix(Group::Cells, |l| {
                (lowest..=top).contains(&(l as usize)) && ends(l as usize)
            });
            for l in (lowest..=top).filter(|&l| ends(l)) {
                self.velocity(l, dt * period(l) as f64);
            }
            for l in (lowest..=top).filter(|&l| ends(l)) {
                self.follow(l, true, piped[1]);
            }
        }
    }

    /// Half a volume step, velocity step, half a volume step.
    fn symmetric(&mut self, lowest: usize, top: usize, ticks: usize, dt: f64) {
        self.mixed = lowest < top;
        if self.mixed {
            for (to, from) in self.own_v.iter_mut().zip(&self.saved_v) {
                copy(self.grain, to, from);
            }
        }
        // One global step fits the velocities to the areas of the last flows.
        let moving = self.whole.is_none();
        let piped = Self::culvert_steps(top, dt * ticks as f64);
        for l in lowest..=top {
            self.follow(l, false, piped[0]);
        }
        for half in 0..2 * ticks {
            let period = |l: usize| 1usize << (l - lowest);
            let middle = |l: usize| half % (2 * period(l)) == period(l);
            if half > 0 {
                self.wake(lowest..=top, middle);
                for l in (lowest..=top).filter(|&l| middle(l)) {
                    self.fit(Group::Near, l, |l| moving && middle(l as usize));
                }
                if self.mixed {
                    for l in (lowest..=top).filter(|&l| middle(l)) {
                        let [x, y] = &mut self.own_v;
                        let (vx, vy) = (&self.vx, &self.vy);
                        let out = (&mut x[..], &mut y[..]);
                        each(self.grain, &self.cells[l], out, |c, i, (x, y)| {
                            (x[i], y[i]) = (vx[c], vy[c]);
                        });
                    }
                }
                if self.p.plan.advection {
                    for l in (lowest..=top).filter(|&l| middle(l)) {
                        self.gather(Group::Near, l, |l| middle(l as usize));
                    }
                }
                self.mix(Group::Near, |l| {
                    (lowest..=top).contains(&(l as usize)) && middle(l as usize)
                });
                for l in (lowest..=top).filter(|&l| middle(l)) {
                    self.velocity(l, dt * period(l) as f64);
                }
                for l in (lowest..=top).filter(|&l| middle(l)) {
                    self.level_flows(l);
                }
                for l in (lowest..=top).filter(|&l| middle(l)) {
                    self.follow(l, true, piped[1]);
                }
            }
            let filled = |l: usize| (half + 1) % period(l) == 0;
            if self.shower.is_some() {
                // In rain the coarsest cells come first, and the first level with an overdrawn cell
                // ends the attempt: the finer cells are not looked at.
                for l in (lowest..=top).rev().filter(|&l| filled(l)) {
                    self.fill(l, 0.5 * dt * period(l) as f64);
                    if self.overdrawn {
                        return;
                    }
                }
            } else {
                for l in (lowest..=top).filter(|&l| filled(l)) {
                    self.fill(l, 0.5 * dt * period(l) as f64);
                }
                if self.overdrawn {
                    return;
                }
            }
        }
    }
}

/// The indices that are flagged, rising.
fn rising(list: &mut Vec<u32>, flags: &[bool]) {
    list.clear();
    list.extend((0..).zip(flags).filter(|(_, on)| **on).map(|(i, _)| i));
}

#[cfg(test)]
mod tests {
    use super::super::par::SERIAL;
    use super::super::problem::TICKS_PER_SECOND;
    use super::super::tests::{plain_or_symmetric, with_rain_or_not};
    use super::*;

    /// The last thing a step without half steps does is to move the velocities, so a bad one has
    /// not reached a volume yet when the step is looked at.
    #[test]
    fn a_step_that_ends_in_a_value_that_is_not_a_number_is_refused_and_undone() {
        for symmetric in [false, true] {
            let p = plain_or_symmetric(symmetric);
            let mut e = Engine::new(&p, SERIAL);
            e.set(&p.depth, &p.velocity);
            e.limits(0, 1.0);
            let (before, ledger) = (e.state.clone(), e.ledger);
            for bad in [f64::NAN, f64::INFINITY] {
                e.keep.fill(bad);
                assert!(
                    !e.step(TICKS_PER_SECOND / 10, false).unwrap(),
                    "{symmetric} {bad}"
                );
                assert_eq!(e.state, before, "{symmetric} {bad}");
                assert_eq!(e.ledger, ledger);
            }
            e.keep.fill(1.0);
            assert!(e.step(TICKS_PER_SECOND / 10, true).unwrap());
            assert_ne!(e.state, before);
        }
    }

    /// Cell 9 is dry, and so are its faces. It has to be overdrawn twice before its own faces
    /// can carry water, and once more before those of the cells next to it can. The attempts count
    /// from then on, and there is none after the finest level.
    #[test]
    fn a_dry_cell_wakes_step_by_step_as_it_is_overdrawn() {
        let p = with_rain_or_not("wakes", true);
        let mut e = Engine::new(&p, SERIAL);
        e.set(&p.depth, &p.velocity);
        e.limits(0, 1.0);
        e.set_levels(1.0);
        let (c, m) = (9, &p.mesh);
        let edges = |c: usize| m.faces_of(c).map(|k| m.cf[k] as usize);
        // Outer faces, as an inner one may be a face of a cell that is awake.
        let outer = |c| edges(c).find(|&f| m.b[f] == OUTSIDE).unwrap();
        let (own, next) = (outer(c), outer(14));
        let mut seen = Vec::new();
        assert_eq!((e.raw[c], e.level[c]), (5, 3));
        loop {
            e.short.fill(false);
            (e.short[c], e.overdrawn) = (true, true);
            let counts = e.refine();
            e.raise(true);
            seen.push((counts, e.carries(own), e.carries(next)));
            if counts.is_none() {
                break;
            }
        }
        assert_eq!(
            seen,
            [
                (Some(false), false, false),
                (Some(false), true, false),
                (Some(true), true, true),
                (Some(true), true, true),
                (None, true, true),
            ]
        );
    }

    #[test]
    fn a_short_cell_at_the_finest_level_ends_the_attempts_in_rain_only() {
        for rain in [false, true] {
            let p = with_rain_or_not("stuck", rain);
            let mut e = Engine::new(&p, SERIAL);
            e.set(&p.depth, &p.velocity);
            e.limits(0, 1.0);
            e.set_levels(1.0);
            (e.raw[0], e.raw[1], e.overdrawn) = (1, 3, true);
            (e.short[0], e.short[1]) = (true, true);
            assert_eq!(e.refine(), if rain { None } else { Some(true) });
            assert_eq!((e.raw[0], e.raw[1]), (1, 2));
        }
    }
}
