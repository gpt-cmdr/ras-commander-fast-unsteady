//! Stage hydrographs on perimeter faces.
//!
//! A stage line holds the water outside its faces at a given level. Each of its faces keeps a
//! velocity of its own, as an inner face does, and differs from one in four ways:
//!
//! - its stage is the mean of the cell's and the line's, whichever way the water goes;
//! - the slope runs over the distance from the cell's centre to the face;
//! - the drag takes the flow along the face from its one cell;
//! - nothing is advected into it. What enters the cell carries the velocity of the face.
//!
//! The line's stage is read at the start of a global step and holds through it. It acts from the
//! first velocity step on: the volumes moved before that still go with the flow the last global
//! step ended with. The lines have no part in the wave limit of their cells.
//!
//! In a warm-up the stage rises from the lowest point of the line's faces to its first value, in step
//! with the flows.
//!
//! Only the perimeter takes a stage. HEC-RAS 2025 itself refuses one on a line inside the area.

use super::problem::{Boundary, Constants, OUTSIDE, Problem};
use super::tables::{CellTables, Section};
use crate::kernels::cbrt_det;

/// No stage line on a face.
const NONE: u32 = u32::MAX;

/// The stage lines of a problem and what the water outside them does in a global step.
#[derive(Debug, Clone, Default)]
pub(super) struct StageLines {
    /// The boundary of each line.
    boundary: Vec<usize>,
    /// The line of each face, or [`NONE`]. Empty when there is no line at all.
    line: Vec<u32>,
    /// The lowest point of the faces of each line, where a warm-up starts.
    floor: Vec<f64>,
    /// The stage of each line in the last global step, in the next, and as the faces see it now.
    last: Vec<f64>,
    next: Vec<f64>,
    now: Vec<f64>,
}

/// The volumes that crossed the perimeter in a global step at the faces whose flow changes within
/// it: those of stage lines, and those of normal-depth lines in a plain plan with several levels.
#[derive(Debug, Clone, Default)]
pub(super) struct Moved {
    /// The faces, rising.
    faces: Vec<u32>,
    /// In and out over each of them so far.
    volumes: Vec<[f64; 2]>,
}

/// Stage at a face under a stage line: the mean of the two sides.
#[inline(always)]
pub(super) fn mean_stage(cell: f64, line: f64) -> f64 {
    0.5 * (cell + line)
}

/// The velocity out of the area at a face under a stage line, `dt` after it was `u`. `along` is the
/// velocity of the cell along the face, `rise` how far the line stands above the cell and `dist` how
/// far the cell's centre is from the face.
#[inline(always)]
pub(super) fn next_velocity(
    k: &Constants,
    s: &Section,
    u: f64,
    along: f64,
    dt: f64,
    rise: f64,
    dist: f64,
) -> f64 {
    if !(s.area > 0.0) {
        return 0.0;
    }
    let drag = k.friction / (s.smooth * cbrt_det(s.smooth)) * (u * u + along * along).sqrt();
    let push = k.gravity * rise / dist;
    (u - dt * push) / (1.0 + dt * drag)
}

/// The depths a run starts from, given those of the file. HEC-RAS 2025 starts from the stages, in
/// single precision. In a pool at rest that last bit decides which way the first trickle over a face
/// goes, and so which side the face takes its stage from when a line begins to rise. A dry cell stays
/// dry. The file may hold more or fewer depths than there are cells: [`Problem::check`] looks at that.
pub(super) fn start_depths(cell: &CellTables, depth: &[f32]) -> Vec<f64> {
    let cells = cell.ptr.len() - 1;
    let depth = depth.iter().enumerate();
    depth
        .map(|(c, &d)| {
            if c >= cells || !(d > 0.0) {
                return f64::from(d);
            }
            let bottom = cell.bottom(c);
            f64::from(bottom as f32 + d) - bottom
        })
        .collect()
}

impl StageLines {
    pub fn new(p: &Problem) -> Self {
        let mut s = Self::default();
        for (i, b) in p.boundaries.iter().enumerate() {
            let Boundary::Stage { faces, .. } = b else {
                continue;
            };
            s.line.resize(p.mesh.nf, NONE);
            for &f in faces {
                debug_assert_eq!(p.mesh.b[f as usize], OUTSIDE);
                s.line[f as usize] = s.boundary.len() as u32;
            }
            let bottoms = faces.iter().map(|&f| p.mesh.face.bottom(f as usize));
            s.floor.push(bottoms.fold(f64::INFINITY, f64::min));
            s.boundary.push(i);
        }
        // The first global step has none before it: its stage is there from the start.
        s.next = s.at(p, 0);
        s.last.clone_from(&s.next);
        s.now.clone_from(&s.next);
        s
    }

    /// The stage of every line at a time.
    fn at(&self, p: &Problem, t: i64) -> Vec<f64> {
        let stage = |&i: &usize| match &p.boundaries[i] {
            Boundary::Stage { series, .. } => series.at(t),
            _ => unreachable!("a stage line is made from a stage boundary"),
        };
        self.boundary.iter().map(stage).collect()
    }

    /// Reads the stages for the global step that starts at `t`. A `ramp` under 1 is that far into the
    /// rise of a warm-up.
    pub fn read(&mut self, p: &Problem, t: i64, ramp: f64) {
        if !self.boundary.is_empty() {
            let mut next = self.at(p, t);
            if ramp < 1.0 {
                for (z, floor) in next.iter_mut().zip(&self.floor) {
                    *z = floor + ramp * (*z - floor);
                }
            }
            self.last = std::mem::replace(&mut self.next, next);
        }
    }

    /// The faces see the stages of the global step before this one.
    pub fn go_back(&mut self) {
        self.now.copy_from_slice(&self.last);
    }

    /// The faces see the stages of this global step.
    pub fn go_on(&mut self) {
        self.now.copy_from_slice(&self.next);
    }

    /// The line of a face and its stage now.
    #[inline(always)]
    pub fn of(&self, f: usize) -> Option<f64> {
        match self.line.get(f) {
            Some(&line) if line != NONE => Some(self.now[line as usize]),
            _ => None,
        }
    }

    /// Stage at a perimeter face whose cell stands at `cell`.
    #[inline(always)]
    pub fn face_stage(&self, f: usize, cell: f64) -> f64 {
        match self.of(f) {
            Some(line) => mean_stage(cell, line),
            None => cell,
        }
    }

    /// The line of a face, for the GPU engine.
    pub fn line(&self, f: usize) -> Option<u32> {
        self.line.get(f).copied().filter(|&line| line != NONE)
    }

    /// The stages of the last global step and of the next, for the GPU engine.
    pub fn stages(&self) -> (&[f64], &[f64]) {
        (&self.last, &self.next)
    }
}

impl Moved {
    pub fn new(p: &Problem) -> Self {
        let outlets = !p.plan.symmetric && p.plan.levels > 1;
        let mut faces = Vec::new();
        for b in &p.boundaries {
            match b {
                Boundary::Stage { faces: f, .. } => faces.extend(f),
                Boundary::NormalDepth { faces: f, .. } if outlets => faces.extend(f),
                _ => {}
            }
        }
        faces.sort_unstable();
        let volumes = vec![[0.0; 2]; faces.len()];
        Self { faces, volumes }
    }

    pub fn faces(&self) -> &[u32] {
        &self.faces
    }

    pub fn has(&self, f: u32) -> bool {
        self.faces.binary_search(&f).is_ok()
    }

    /// Starts a global step, or the same one again.
    pub fn clear(&mut self) {
        self.volumes.fill([0.0; 2]);
    }

    /// Adds what the faces of the cells of a level moved over `dt`.
    pub fn add(&mut self, a: &[u32], level_of: &[u8], level: usize, q: &[f64], dt: f64) {
        for (&f, [into, out]) in self.faces.iter().zip(&mut self.volumes) {
            let f = f as usize;
            if level_of[a[f] as usize] as usize == level {
                *into += dt * (-q[f]).max(0.0);
                *out += dt * q[f].max(0.0);
            }
        }
    }

    /// Volumes in and out over each face in this global step.
    pub fn volumes(&self) -> &[[f64; 2]] {
        &self.volumes
    }
}
