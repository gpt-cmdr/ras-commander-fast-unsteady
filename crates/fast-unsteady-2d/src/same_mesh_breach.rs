//! A breach of a connection inside one 2D area, beside the crest tables of `same_mesh_link`.
//!
//! Compared with HEC-RAS 7.0.2 on derived BaldEagle p03 (Sayers Dam, 30 s steps) and p04 (Upper
//! Levee, 20 s steps):
//!
//! - The breach starts in the first step whose starting water surface in the higher of the two
//!   cells of the face interval that holds the breach station reaches the trigger, but never in
//!   the first step of the run.
//! - A piping breach on a connection with a gate moves water between the two cells of that
//!   interval, beside the gate transfers and relaxed with them. It is evaluated again in every
//!   outer iteration, at 0.9 of the iteration's heads and 0.1 of the step's starting heads. The
//!   heads are the connection's face-point stages interpolated to the breach station.
//! - On a connection without a gate HEC-RAS reports the pipe's flow but moves no water with it:
//!   on p04 every cell stage and face velocity equals the run without the breach, bit for bit,
//!   until the pipe has collapsed (about half an hour with up to 35 cfs reported).
//! - The connection reports the face-point stages at the first point of the interval as its breach
//!   stages, with the same weights; without a gate or a pipe in the step, those of the step's
//!   start.
//! - Where the tail water stands above the head water the pipe flows back by the same law, with a
//!   negative flow and velocity.
//! - The pipe opens in the step in which it reaches the water of the higher cell, or the crest
//!   where that lies lower. That step moves no water through the breach.
//! - From the next step on the opening is cut into the crest profile and the affected faces take
//!   new crest tables by the ordinary knot rule, so the mesh faces carry the breach flow. The
//!   sides of the opening count in the wetted perimeter along their float32 line ([`side_line`]),
//!   whose foot a nearly vertical side puts up to feet off the bottom. A step
//!   reads the opening the step before ended with and reports its own.
//! - The breach reports the flow and the flow area of every face its present opening reaches, each
//!   as the step read it: a face the opening has only just reached counts whole and uncut.
//! - A cell beside a face cut below its bed takes the cut as its bed (`cell_beds`), already in
//!   the volume reported for the step that ends with that opening.

use crate::breach::{Input, Opening, Progress};
use crate::cell_beds::CellBeds;
use crate::dw::{Transfer, TransferMode};
use crate::forcing::CutFace;
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::{UNSET_CREST, crest_at, face_crest_table, point_stages, prepare_crest};
use std::cell::RefCell;

/// Weights of the current heads and of the step's starting heads in the pipe law.
const HEAD_WEIGHTS: [f32; 2] = [0.9, 0.1];

/// The breach of one connection.
#[derive(Debug)]
pub(crate) struct LinkBreach {
    pub(crate) input: Input,
    /// The face interval that holds the breach station.
    interval: usize,
    /// The crest at the breach station.
    crest: f32,
    /// The ogee crest's design head; not positive (NaN) on a broad crest.
    design_head: f32,
}

/// Head or tail water at a breach.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Water {
    /// At the first face point of the interval, as the connection reports it.
    point: f32,
    /// At the breach station, between the interval's face points.
    station: f32,
}

impl LinkBreach {
    /// Refuses a breach whose final opening does not lie inside the crest profile.
    pub(crate) fn new(
        input: Input,
        layout: &SameMeshLayout,
        design_head: f32,
    ) -> Result<Self, String> {
        let name = &layout.name;
        let (Some(first), Some(last)) = (layout.crest.first(), layout.crest.last()) else {
            return Err(format!("{name}: a breach needs a crest profile"));
        };
        let station = input.station;
        if !(first[0] < station && station < last[0]) {
            return Err(format!(
                "{name}: the breach station is off the crest profile"
            ));
        }
        let crest = crest_at(&layout.crest, station, true);
        let input = input.with_crest(crest);
        let full = Opening {
            width: input.growth.final_width,
            bottom: input.growth.final_invert,
            left_slope: input.growth.left_slope,
            right_slope: input.growth.right_slope,
            top: None,
        };
        let low = layout
            .crest
            .iter()
            .filter(|p| (p[0] - station).abs() <= 0.5 * full.width)
            .map(|p| p[1])
            .fold(crest, f32::min);
        if low <= input.pipe_center() || cut_profile(&layout.crest, station, full).is_none() {
            return Err(format!(
                "{name}: the full breach does not lie within the crest profile, above the pipe \
                 centre"
            ));
        }
        Ok(Self {
            interval: layout.interval(station),
            input,
            crest,
            design_head,
        })
    }

    /// Head and tail water at the breach.
    fn heads(&self, layout: &SameMeshLayout, beds: &CellBeds, stage: &[f64]) -> [Water; 2] {
        let k = self.interval;
        let [x0, x1] = [layout.stations[k], layout.stations[k + 1]];
        [&layout.headwater_cells, &layout.tailwater_cells].map(|cells| {
            let points = point_stages(stage, cells, beds);
            let [z0, z1] = [points[k], points[k + 1]];
            Water {
                point: z0,
                station: z1 + ((x1 - self.input.station) * (z1 - z0)) / (x0 - x1),
            }
        })
    }

    /// The structure is evaluated at `stage`.
    pub(crate) fn evaluated_at(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        beds: &CellBeds,
        stage: &[f64],
    ) {
        let heads = self.heads(layout, beds, stage);
        state.track.borrow_mut().read(heads);
    }

    /// The cells either side of the breach.
    pub(crate) fn cells(&self, layout: &SameMeshLayout) -> [usize; 2] {
        [
            layout.headwater_cells[self.interval],
            layout.tailwater_cells[self.interval],
        ]
    }

    pub(crate) fn interval(&self) -> usize {
        self.interval
    }

    /// Take the step from `step_start` to `elapsed` seconds that starts at `stage`.
    pub(crate) fn begin_step(
        &self,
        state: &mut BreachState,
        layout: &SameMeshLayout,
        (area, beds): (&FlowArea, &CellBeds),
        stage: &[f64],
        [step_start, elapsed]: [f64; 2],
    ) -> Result<(), String> {
        state.start_heads = self.heads(layout, beds, stage);
        state.track.take();
        // The step reads the crest with the opening the last step ended with.
        if let Some(cut) = state.next_cut.take() {
            state.cut = Some(cut);
        }
        // The higher of the two waters starts the breach and opens the pipe, but not in the first
        // step of the run.
        let water = if step_start > 0.0 {
            let [head, tail] = self.cells(layout).map(|cell| stage[cell] as f32);
            head.max(tail)
        } else {
            f32::NEG_INFINITY
        };
        (state.progress, state.opening) =
            self.input
                .trial_under(state.progress, elapsed, step_start, water, self.crest);
        if let Some(open) = state.opening.filter(|opening| opening.top.is_none())
            && state.cut.as_ref().is_none_or(|cut| cut.opening != open)
        {
            state.next_cut = Some(self.cut(layout, area, open)?);
        }
        Ok(())
    }

    /// The crest tables of the faces under `opening`.
    fn cut(
        &self,
        layout: &SameMeshLayout,
        area: &FlowArea,
        opening: Opening,
    ) -> Result<Cut, String> {
        let invalid = || format!("{}: the breach leaves the crest profile", layout.name);
        let (profile, extent) =
            cut_profile(&layout.crest, self.input.station, opening).ok_or_else(invalid)?;
        let prepared = prepare_crest(&profile, &layout.stations);
        let half = 0.5 * opening.width;
        let sides = [(-half, false), (half, true)].map(|(offset, up)| {
            let line = side_line(&layout.crest, self.input.station, half, opening, up);
            (self.input.station + offset, line)
        });
        let mut faces = Vec::new();
        for (k, &face) in layout.faces.iter().enumerate() {
            let [start, end] = [prepared.stations[k], prepared.stations[k + 1]];
            if end <= extent[0] || start >= extent[1] || end <= start {
                continue;
            }
            let roughness = area
                .tables
                .face_area
                .curve(face)
                .first()
                .map(|row| row[3])
                .ok_or_else(invalid)?;
            let (_, mut curve) =
                face_crest_table(&prepared.profile, start, end, roughness).ok_or_else(invalid)?;
            for (side, &(corner, line)) in sides.iter().enumerate() {
                if let Some(line) = line
                    && start < corner
                    && corner < end
                {
                    let far = extent[side].clamp(start, end);
                    let reach = side_top(&layout.crest, &prepared.profile, corner, far, side == 1);
                    let whole = far == extent[side];
                    let slope = if side == 1 {
                        opening.right_slope
                    } else {
                        opening.left_slope
                    };
                    follow_side_line(&mut curve, opening.bottom, slope, line, (reach, whole));
                }
            }
            faces.push(CutSection {
                interval: k,
                table: CutFace { face, curve },
            });
        }
        Ok(Cut { opening, faces })
    }

    /// The pipe's flow from head water to tail water and its area. The higher water drives the
    /// law, so the flow is negative where the tail water stands above the head water.
    fn pipe(&self, opening: Opening, top: f32, [head, tail]: [Water; 2]) -> [f32; 2] {
        let [head, tail] = [head.station, tail.station];
        let law = |high, low| {
            let (flow, area, _) =
                self.input
                    .pipe_discharge(opening, top, high, low, self.design_head);
            [flow, area]
        };
        if tail > head {
            let [flow, area] = law(tail, head);
            [-flow, area]
        } else if tail == head && head > opening.bottom {
            // Level water moves nothing, but the pipe keeps its area.
            [0.0, opening.width * (top - opening.bottom)]
        } else {
            law(head, tail)
        }
    }

    /// The transfer of a piping breach at `stage`; `None` in any other step.
    pub(crate) fn pipe_transfer(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        (area, beds): (&FlowArea, &CellBeds),
        stage: &[f64],
    ) -> Option<Transfer> {
        let opening = state.opening?;
        let heads = state.weighted(self.heads(layout, beds, stage));
        let [flow, _] = self.pipe(opening, opening.top?, heads);
        let face = layout.faces[self.interval];
        let [headwater, _] = self.cells(layout);
        let toward = if area.mesh.faces[face].cells[0] == headwater {
            1.0
        } else {
            -1.0
        };
        Some(Transfer {
            face,
            cell: headwater,
            sign: toward,
            toward,
            group: 0,
            discharge: f64::from(flow),
            slope: 0.0,
            mode: TransferMode::AddBetweenCells {
                cells: area.mesh.faces[face].cells,
            },
            evaluated: flow,
            open_area: 0.0,
            submergence: 0.0,
        })
    }

    /// Stop the run when the pipe beside a gate ends a step drawing from a dry cell. HEC-RAS 7.0.2
    /// then moves far less water than the law gives at the cell's bed (derived BaldEagle p03,
    /// `docs/2d-breach.md`).
    pub(crate) fn check_pipe(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        beds: &CellBeds,
        stage: &[f64],
    ) -> Result<(), String> {
        let Some((opening, top)) = state.opening.and_then(|o| Some((o, o.top?))) else {
            return Ok(());
        };
        let heads = self.heads(layout, beds, stage);
        let [head, tail] = heads.map(|water| water.station);
        let side = usize::from(tail > head);
        let source = self.cells(layout)[side];
        if !beds.wet(source, stage[source]) && self.pipe(opening, top, heads)[0] != 0.0 {
            return Err(format!(
                "{}: flow through a piping breach out of a dry {}-water cell is unsupported \
                 beside a gate (head water {head} ft, tail water {tail} ft)",
                layout.name,
                ["head", "tail"][side]
            ));
        }
        Ok(())
    }

    /// The ten `Breaching Variables` after a step, and the pipe flow that the connection's total
    /// counts. `stage` is the stage the connection reports: the accepted one when `weighted`, for
    /// a step with a gate or a pipe, and else the one the step started from. `flow` gives the
    /// discharge from head water to tail water and the flow area of an interval's face.
    ///
    /// Beside a gate the two reported stages are not those of `stage`: HEC-RAS 7.0.2 blends them
    /// over the step's outer iterations as it does the gate's flow ([`HeadTrack`]).
    pub(crate) fn sample(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        beds: &CellBeds,
        (stage, weighted): (&[f64], bool),
        flow: impl Fn(usize) -> [f64; 2],
    ) -> ([f32; 10], f32) {
        let now = self.heads(layout, beds, stage);
        let tracked = state.track.borrow().reported().filter(|_| weighted);
        let heads = match tracked {
            Some(heads) => heads,
            None if weighted && state.stepped() => state.weighted(now),
            None => now,
        };
        let mut values = [f32::NAN; 10];
        values[..2].copy_from_slice(&heads.map(|water| water.point));
        let Some(opening) = state.opening else {
            return (values, 0.0);
        };
        let mut pipe_flow = 0.0;
        let [discharge, wetted] = if let Some(top) = opening.top {
            let [q, wetted] = self.pipe(opening, top, heads);
            pipe_flow = q;
            [q, wetted]
        } else {
            // The opening the step ended with decides the faces; the step's own reads, the flows.
            let mut total = [0.0_f64; 2];
            for face in state.present_cut().iter().flat_map(|cut| &cut.faces) {
                let [q, wetted] = flow(face.interval);
                total[0] += q;
                total[1] += wetted;
            }
            total.map(|v| v as f32)
        };
        let [left_slope, right_slope] = opening
            .top
            .map_or([opening.left_slope, opening.right_slope], |_| [f32::NAN; 2]);
        values[2..].copy_from_slice(&[
            opening.width,
            opening.bottom,
            left_slope,
            right_slope,
            discharge,
            if wetted > 0.0 {
                discharge / wetted
            } else {
                0.0
            },
            wetted,
            opening.top.unwrap_or(f32::NAN),
        ]);
        (values, pipe_flow)
    }
}

/// The breach of one connection in one run.
#[derive(Debug, Default, Clone)]
pub(crate) struct BreachState {
    progress: Progress,
    /// The opening the last step ended with.
    opening: Option<Opening>,
    /// The crest cut the last step read.
    cut: Option<Cut>,
    /// The cut the last step's opening makes, for the next step; `None` when it is `cut`.
    next_cut: Option<Cut>,
    /// Head and tail water at the start of the last step; zero before any step.
    start_heads: [Water; 2],
    /// The stages at the breach in the last step's evaluations.
    track: RefCell<HeadTrack>,
}

/// Head and tail water at the breach through the outer iterations of one step beside a gate.
///
/// Every evaluation of the structure is blended with the stages before it at the weight its flow
/// is blended with (`gate_coupling`), and the last blend is what `Breaching Variables` reports.
/// The accepted stage is not one of them. Read off BaldEagle p03 written at every 30 s step
/// (HEC-RAS 7.0.2, one core): exact on the 202 rows before the first stored digit of any cell
/// differs, where 0.9 of the accepted and 0.1 of the starting stage is up to 0.068 ft off.
#[derive(Debug, Default, Clone)]
struct HeadTrack {
    /// The stages as each evaluation read them and as blended, by outer iteration.
    held: Vec<[[Water; 2]; 2]>,
    /// The latest evaluation, as read and as blended.
    latest: [[Water; 2]; 2],
    /// `latest` has been blended.
    blended: bool,
}

impl HeadTrack {
    fn read(&mut self, heads: [Water; 2]) {
        self.latest = [heads; 2];
        self.blended = false;
    }

    /// Blend the evaluation that enters outer iteration `k` at the weight `r` of the one before.
    fn blend(&mut self, k: usize, r: f32) {
        self.held.truncate(k);
        if let Some([_, before]) = self.held.last() {
            for (water, before) in self.latest[1].iter_mut().zip(before) {
                water.point = (1.0 - r) * water.point + r * before.point;
                water.station = (1.0 - r) * water.station + r * before.station;
            }
        }
        self.blended = true;
    }

    /// The step goes on from the latest evaluation. One that was not blended is the step's first,
    /// or an earlier one the full mesh takes up again after its local grid gave no answer.
    fn hold(&mut self) {
        let earlier = (!self.blended)
            .then(|| self.held.iter().rposition(|held| held[0] == self.latest[0]))
            .flatten();
        match earlier {
            Some(at) => self.held.truncate(at + 1),
            None => self.held.push(self.latest),
        }
        self.blended = false;
    }

    /// The stages after the last evaluation of a step with a gate.
    fn reported(&self) -> Option<[Water; 2]> {
        (self.held.len() > 1).then(|| self.held[self.held.len() - 1][1])
    }
}

impl BreachState {
    /// When the breach started, seconds after the simulation start.
    pub(crate) fn started_at(&self) -> Option<f64> {
        self.progress.started_at
    }

    /// Whether the last step moved water through a pipe.
    pub(crate) fn piping(&self) -> bool {
        self.opening.is_some_and(|opening| opening.top.is_some())
    }

    /// Blend the latest evaluated stages as the structure's flow entering outer iteration `k`.
    pub(crate) fn blend_heads(&self, k: usize, weight: f32) {
        self.track.borrow_mut().blend(k, weight);
    }

    /// The step takes the latest evaluated stages.
    pub(crate) fn hold_heads(&self) {
        self.track.borrow_mut().hold();
    }

    fn stepped(&self) -> bool {
        self.start_heads != [Water::default(); 2]
    }

    fn weighted(&self, now: [Water; 2]) -> [Water; 2] {
        let mean = |now: f32, start: f32| HEAD_WEIGHTS[0] * now + HEAD_WEIGHTS[1] * start;
        std::array::from_fn(|side| Water {
            point: mean(now[side].point, self.start_heads[side].point),
            station: mean(now[side].station, self.start_heads[side].station),
        })
    }

    /// The cut of the opening the last step ended with, whether or not that step read it.
    fn present_cut(&self) -> Option<&Cut> {
        self.next_cut.as_ref().or(self.cut.as_ref())
    }

    /// The tables the faces under the open breach are read through.
    pub(crate) fn cut_faces(&self) -> impl Iterator<Item = &CutFace> {
        self.cut
            .iter()
            .flat_map(|cut| cut.faces.iter().map(|face| &face.table))
    }

    /// The faces the last step's opening cuts, when the step changed it: (face, cut elevation).
    pub(crate) fn new_cut(&self) -> impl Iterator<Item = (usize, f64)> {
        self.next_cut
            .iter()
            .flat_map(|cut| &cut.faces)
            .map(|face| (face.table.face, face.table.invert()))
    }

    /// Whether the steps read an interval's face through the breach's cut.
    pub(crate) fn is_cut(&self, interval: usize) -> bool {
        self.cut
            .as_ref()
            .is_some_and(|cut| cut.faces.iter().any(|face| face.interval == interval))
    }
}

/// The crest as an open breach has cut it.
#[derive(Debug, Clone)]
struct Cut {
    opening: Opening,
    faces: Vec<CutSection>,
}

#[derive(Debug, Clone)]
struct CutSection {
    interval: usize,
    table: CutFace,
}

/// The crest with the trapezoid cut into it, and the stations where its sides meet the crest.
/// Each side runs up from the bottom corner until it meets the crest. `None` when a side does not
/// meet it inside the profile.
fn cut_profile(
    crest: &[[f32; 2]],
    station: f32,
    opening: Opening,
) -> Option<(Vec<[f32; 2]>, [f32; 2])> {
    let half = 0.5 * opening.width;
    let corners = [station - half, station + half];
    if corners[0] <= crest.first()?[0] || corners[1] >= crest.last()?[0] {
        return None;
    }
    let (left, kept_left) = side_meets_crest(crest, corners[0], opening, false)?;
    let (right, kept_right) = side_meets_crest(crest, corners[1], opening, true)?;
    let mut profile = crest[..kept_left].to_vec();
    profile.extend([
        left,
        [corners[0], opening.bottom],
        [corners[1], opening.bottom],
        right,
    ]);
    profile.extend_from_slice(&crest[kept_right..]);
    Some((profile, [left[0], right[0]]))
}

/// Where the side that starts at the bottom corner `corner` meets the crest, going to higher
/// stations when `up`, and the crest points kept beyond it: the count from the start of the
/// profile on the low side, the first index on the high side.
fn side_meets_crest(
    crest: &[[f32; 2]],
    corner: f32,
    opening: Opening,
    up: bool,
) -> Option<([f32; 2], usize)> {
    let outward = if up { 1.0 } else { -1.0 };
    let slope = if up {
        opening.right_slope
    } else {
        opening.left_slope
    };
    let wing = |z: f32| corner + outward * (slope * (z - opening.bottom));
    // The first crest point outward of the corner; the near end of the first span is the
    // crest at the corner itself.
    let mut next = if up {
        crest.partition_point(|p| p[0] <= corner)
    } else {
        crest.partition_point(|p| p[0] < corner)
    };
    let mut near = [corner, crest_at(crest, corner, up)];
    if near[1] <= opening.bottom {
        return None;
    }
    if slope == 0.0 {
        return Some((near, next));
    }
    loop {
        let index = if up { next } else { next.checked_sub(1)? };
        let far = *crest.get(index)?;
        // How far the crest stands above the side at both ends of the span.
        let gap = |p: [f32; 2]| p[1] - (opening.bottom + outward * (p[0] - corner) / slope);
        let [near_gap, far_gap] = [gap(near), gap(far)];
        if far_gap <= 0.0 {
            let meeting = if near[1] == far[1] {
                [wing(near[1]), near[1]]
            } else if near[0] == far[0] {
                [near[0], near[1] - near_gap]
            } else {
                let part = near_gap / (near_gap - far_gap);
                [
                    near[0] + part * (far[0] - near[0]),
                    near[1] + part * (far[1] - near[1]),
                ]
            };
            return Some((meeting, next));
        }
        near = far;
        next = if up { next + 1 } else { index };
    }
}

/// Elevations of the float32 line of an opening's side.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SideLine {
    /// Where it passes the bottom corner.
    foot: f32,
    /// Where it passes the crossing with the crest.
    top: f32,
}

/// The float32 line of the side of an opening, `half` a width from the breach `station` on the
/// high side (`up`) or the low side. `None` for a side without a line: a vertical one, or one
/// whose crossing with the crest falls on the corner.
///
/// All stations count from the first crest station. The side is drawn from the corner to 1 ft
/// above the highest crest elevation. Its crossing with the crest is measured from the start of
/// the crest span that holds it, and then counted from the first crest station again. The line
/// `z = gradient * x + intercept` runs through crossing and corner, with the intercept taken from
/// the end at the lower station: the crossing on the low side, the corner on the high side.
///
/// A side of 7e-5 ft/ft at station 3,200 has an intercept near 4.5e7 ft, where float32 steps by
/// 4 ft, so the line can pass the corner feet above or below the bottom. The step shrinks as the
/// side leans: 0.125 ft at 0.0015 ft/ft, 0.004 ft at 0.1 ft/ft. Every rounding below decides some
/// step of the HEC-RAS 7.0.2 runs it was read off (derived BaldEagle p03 and p04,
/// `docs/2d-breach.md`), so the order of the operations matters.
fn side_line(
    crest: &[[f32; 2]],
    station: f32,
    half: f32,
    opening: Opening,
    up: bool,
) -> Option<SideLine> {
    let bottom = opening.bottom;
    let slope = if up {
        opening.right_slope
    } else {
        opening.left_slope
    };
    let datum = crest.first()?[0];
    if slope == 0.0 {
        return None;
    }
    let outward = if up { 1.0 } else { -1.0 };
    let corner = (station - datum) + outward * half;
    let highest = crest
        .iter()
        .map(|p| p[1])
        .filter(|&z| z < UNSET_CREST)
        .fold(f32::MIN, f32::max);
    let peak = highest + 1.0;
    let end = corner + outward * (slope * (peak - bottom));
    // The crest span above the corner, or the first one outward that holds the crossing.
    let mut next = crest.partition_point(|p| {
        let x = p[0] - datum;
        x < corner || (up && x == corner)
    });
    let (crossing, height) = loop {
        let (&[x0, z0], &[x1, z1]) = (crest.get(next.checked_sub(1)?)?, crest.get(next)?);
        let (x0, x1) = (x0 - datum, x1 - datum);
        if x0 < x1 {
            // Distances from the start of the span.
            let crest_height = |u: f32| z0 + (z1 - z0) * u / (x1 - x0);
            let [near, far] = [corner - x0, end - x0];
            let [low, high] = [crest_height(near) - bottom, crest_height(far) - peak];
            let along = near + low / (low - high) * (far - near);
            let crossing = x0 + along;
            if x0 <= crossing && crossing <= x1 {
                break (crossing, crest_height(along));
            }
        }
        next = if up { next + 1 } else { next - 1 };
    };
    if crossing == corner {
        return None;
    }
    let (gradient, intercept) = if up {
        let gradient = (height - bottom) / (crossing - corner);
        (gradient, bottom - gradient * corner)
    } else {
        let gradient = (bottom - height) / (corner - crossing);
        (gradient, height - gradient * crossing)
    };
    let [foot, top] = [corner, crossing].map(|x| gradient * x + intercept);
    Some(SideLine { foot, top })
}

/// The highest elevation of an opening's side between its bottom corner and the station `far`. A
/// side so steep that its top falls on the corner in float32 reaches the uncut crest there.
fn side_top(crest: &[[f32; 2]], cut: &[[f32; 2]], corner: f32, far: f32, up: bool) -> f32 {
    if far == corner {
        crest_at(crest, corner, up)
    } else {
        crest_at(cut, far, !up)
    }
}

/// Count a side of the opening in the wetted perimeters of its face along its float32 `line`,
/// from the foot of the line instead of from the bottom. `reach` is the side's highest elevation
/// inside the face, and `whole` tells that the side meets the crest there. Areas do not change.
///
/// A row up to `reach`, itself included, wets the side up to the water, or to the top of the line
/// where that is lower. A higher row wets the whole side, up to the top of the line. The row that
/// carries the table on above its last knot counts the side as that knot does. A side whose foot
/// stands above a row is dry there.
fn follow_side_line(
    curve: &mut [[f32; 4]],
    bottom: f32,
    slope: f32,
    line: SideLine,
    (reach, whole): (f32, bool),
) {
    let stretch = slope.hypot(1.0);
    let last_knot = curve.iter().rev().nth(1).map_or(f32::MAX, |row| row[0]);
    for row in curve {
        let water = row[0].min(last_knot);
        let end = if water <= reach {
            water.min(line.top)
        } else if whole {
            line.top
        } else {
            reach
        };
        let moved = (end - line.foot).max(0.0);
        let true_length = (water.min(reach) - bottom).max(0.0);
        row[2] = (row[2] + (moved - true_length) * stretch).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HeadTrack, LinkBreach, Opening, SideLine, Water, cut_profile, follow_side_line, side_line,
        side_top,
    };
    use crate::breach::tests::small_breach;

    /// The Upper Levee crest of derived BaldEagle p04 around the breaches, with its first and its
    /// highest point.
    const LEVEE: [[f32; 2]; 7] = [
        [0.0895, 576.95],
        [3058.091, 574.496],
        [3160.421, 574.237],
        [3262.86, 573.914],
        [3466.207, 573.685],
        [3569.051, 573.485],
        [8673.381, 580.058],
    ];

    /// The Sayers Dam crest of derived BaldEagle p03 beside the breach.
    const DAM: [[f32; 2]; 3] = [[-0.08, 683.0], [2374.3, 683.0], [6823.917, 683.0]];

    /// The levee with a level crest between stations 2,500 and 4,000.
    const LEVEL: [[f32; 2]; 4] = [
        [0.0895, 576.95],
        [2500.0, 576.7],
        [4000.0, 576.7],
        [8673.381, 580.058],
    ];

    /// Foot and top of both side lines; the bottom twice for a side without a line.
    fn lines(crest: &[[f32; 2]], station: f32, bottom: f32, shape: [f32; 2]) -> [[f32; 2]; 2] {
        let [width, side_slope] = shape;
        let opening = Opening {
            width,
            bottom,
            left_slope: side_slope,
            right_slope: side_slope,
            top: None,
        };
        [false, true].map(|up| {
            side_line(crest, station, 0.5 * width, opening, up)
                .map_or([bottom; 2], |line| [line.foot, line.top])
        })
    }

    #[test]
    fn reported_stages_blend_the_evaluations_of_a_step_beside_a_gate() {
        let water = |point: f32| Water {
            point,
            station: point + 0.5,
        };
        let mut track = HeadTrack::default();
        // The evaluation at the start of the step, then three iterations at the weights of the
        // evaluation before.
        track.read([water(600.0), water(500.0)]);
        track.hold();
        assert_eq!(track.reported(), None);
        let mut expected = 500.0_f32;
        for (k, (tail, weight)) in [(501.0, 0.1_f32), (503.0, 0.7), (502.0, 0.6)]
            .into_iter()
            .enumerate()
        {
            track.read([water(600.0), water(tail)]);
            track.blend(k + 1, weight);
            track.hold();
            expected = (1.0 - weight) * tail + weight * expected;
            let [head, reported] = track.reported().unwrap();
            assert_eq!(head.point, 600.0);
            assert_eq!(reported.point, expected);
            assert!((reported.station - expected - 0.5).abs() < 1e-3);
        }
        // A retry of a shorter step must leave the saved breach history intact.
        let saved = track.clone();
        // Going back to the evaluation of the first iteration drops the later ones.
        track.read([water(600.0), water(501.0)]);
        track.hold();
        assert_eq!(track.held.len(), 2);
        assert_eq!(saved.reported().unwrap()[1].point, expected);
        let first = (1.0 - 0.1_f32) * 501.0 + 0.1 * 500.0;
        assert_eq!(track.reported().unwrap()[1].point, first);
    }

    /// The feet of both sides above the bottom of 565 ft.
    fn levee_feet(station: f32, width: f32, side_slope: f32) -> [f32; 2] {
        lines(&LEVEE, station, 565.0, [width, side_slope]).map(|[foot, _]| foot - 565.0)
    }

    #[test]
    fn a_nearly_vertical_side_misses_the_bottom_by_float32_steps_of_its_line() {
        // (breach station, width, side slope) read by steps of three derived p04 runs, and the
        // feet that explain the HEC-RAS flow through the face in each of them.
        for (station, width, side_slope, feet) in [
            (3200.0, 2.888_941_8, 7.046_750_4e-5, [3.0, -1.0]),
            (3200.0, 2.916_717_5, 1.409_047_7e-4, [-1.0, -1.0]),
            (3200.0, 2.944_493_3, 2.113_420_3e-4, [0.0, 0.0]),
            (3200.0, 3.083_384, 5.635_586_6e-4, [-0.5, 0.0]),
            (3200.0, 3.166_711_3, 7.748_704_5e-4, [-0.25, 0.0]),
            (3200.0, 3.611_159_3, 1.901_958e-3, [0.125, 0.0]),
            (3200.0, 4.333_389, 3.733_479_7e-3, [0.0625, 0.0]),
            (3200.0, 2.916_717_5, 5.636_191e-6, [0.0, 0.0]),
            (3200.0, 2.944_493_3, 8.453_682e-6, [3.0, 3.0]),
            (3200.0, 3.250_050_5, 3.944_85e-5, [3.0, -1.0]),
            (3200.0, 3.555_607_8, 7.044_331e-5, [-1.0, -1.0]),
            (3500.0, 2.861_142_2, 1.408_547_1e-5, [3.0, 3.0]),
            (3500.0, 2.916_693_7, 4.225_641e-5, [-1.0, -1.0]),
            (3500.0, 3.222_251, 1.972_086_6e-4, [1.0, 1.0]),
        ] {
            let found = levee_feet(station, width, side_slope);
            assert_eq!(found, feet, "station {station}, slope {side_slope}");
        }
        // A vertical side keeps the bottom, and a leaning one is off by thousandths at most.
        assert_eq!(levee_feet(3200.0, 2.861_154, 0.0), [0.0, 0.0]);
        let feet = levee_feet(3200.0, 200.0, 0.5);
        assert!(feet.iter().all(|foot| foot.abs() < 2e-3), "{feet:?}");
    }

    #[test]
    fn the_crossing_with_the_crest_counts_from_the_start_of_its_span() {
        // Four steps of the 0.02 ft/ft levee breach. With the crossing taken from the first crest
        // station the left feet are -1, -1, 0.25 and 0 ft, which HEC-RAS 7.0.2 does not show.
        for (width, side_slope, feet) in [
            (4.416_728, 1.577_927_3e-4, [1.0, -1.0]),
            (6.194_532, 3.381_275_7e-4, [0.0, 0.0]),
            (14.888_881, 1.220_054_9e-3, [0.0, 0.0]),
            (16.916_481, 1.425_731_2e-3, [0.25, 0.0]),
        ] {
            assert_eq!(levee_feet(3200.0, width, side_slope), feet, "{side_slope}");
        }
        // A level crest: 2 ft too low on the left with the crossing from the first station.
        let shape = [77.818_344, 3.134_821_3e-4];
        let [[left, _], [right, _]] = lines(&DAM, 5250.0, 590.0, shape);
        assert_eq!([left, right], [590.0, 590.0]);
        let [[left, _], [right, _]] = lines(&LEVEL, 3200.0, 565.0, [6.277_859, 3.658_938_8e-4]);
        assert_eq!([left, right], [566.0, 565.0]);
    }

    #[test]
    fn a_side_one_float32_step_wide_ends_at_the_top_of_its_line() {
        // On these steps of derived p03 and p04 the right side counts 64 and 0 ft at any stage.
        let dam = lines(&DAM, 5250.0, 590.0, [77.818_344, 3.134_821_6e-6]);
        assert_eq!(dam, [[576.0, 704.0], [576.0, 640.0]]);
        let levee = lines(&LEVEL, 3200.0, 565.0, [2.777_803, 1.125_848_2e-5]);
        assert_eq!(levee, [[560.0, 576.0], [560.0, 560.0]]);
    }

    #[test]
    fn a_side_whose_top_rounds_onto_its_corner_still_reaches_the_crest() {
        // Step 6991 of the 0.02 ft/ft breach at station 3200, and a leaning side.
        for (width, side_slope, on_corner) in [(2.944_493_3, 8.453_682e-6, true), (3.0, 0.1, false)]
        {
            let opening = Opening {
                width,
                bottom: 565.0,
                left_slope: side_slope,
                right_slope: side_slope,
                top: None,
            };
            let (cut, extent) = cut_profile(&LEVEE, 3200.0, opening).unwrap();
            for (side, up) in [false, true].into_iter().enumerate() {
                let corner = 3200.0 + if up { 0.5 * width } else { -0.5 * width };
                assert_eq!(extent[side] == corner, on_corner);
                let top = side_top(&LEVEE, &cut, corner, extent[side], up);
                assert!((574.1..574.2).contains(&top), "{top}");
            }
        }
    }

    #[test]
    fn a_side_counts_from_its_foot_in_the_wetted_perimeter() {
        // A 3 ft opening with sides from 565 to 574 ft: the rows hold 3 ft plus two wet sides.
        let (bottom, side_slope) = (565.0, 1.0e-4);
        // The last knot stands above the crest or on it; one more row carries the table on.
        let perimeters = |last: f32, [foot, top]: [f32; 2], whole: bool| {
            let rows = [565.0, 567.5, 568.0, last, 674.0].map(|z: f32| {
                let wet = z.min(574.0) - 565.0;
                [z, 3.0 * (z - 565.0), 3.0 + 2.0 * wet, 0.035]
            });
            let mut curve = rows;
            follow_side_line(
                &mut curve,
                bottom,
                side_slope,
                SideLine { foot, top },
                (574.0, whole),
            );
            assert!((0..5).all(|k| curve[k][..2] == rows[k][..2] && curve[k][3] == rows[k][3]));
            curve.map(|row| row[2])
        };
        let above = |line, whole| perimeters(574.5, line, whole);
        assert_eq!(above([565.0, 574.0], true), [3.0, 8.0, 9.0, 21.0, 21.0]);
        // 1 ft too low, foot and top: 1 ft more in every row that does not wet it whole.
        assert_eq!(above([564.0, 573.0], true), [4.0, 9.0, 10.0, 21.0, 21.0]);
        // 3 ft too high: dry up to 568 ft, whole again above the crest.
        assert_eq!(above([568.0, 577.0], true), [3.0, 5.5, 6.0, 21.0, 21.0]);
        // A last knot on the crest leaves it 3 ft short at any stage (derived Chippewa_2D p02,
        // `docs/2d-breach.md`).
        let short = perimeters(574.0, [568.0, 577.0], true);
        assert_eq!(short, [3.0, 5.5, 6.0, 18.0, 18.0]);
        // A line that ends below the water counts up to its top.
        assert_eq!(above([564.0, 566.0], true), [4.0, 7.5, 8.0, 14.0, 14.0]);
        // A side that runs on into the next face counts up to the face's end.
        assert_eq!(above([568.0, 577.0], false), [3.0, 5.5, 6.0, 18.0, 18.0]);
    }

    fn opening(width: f32, side_slope: f32) -> Opening {
        Opening {
            width,
            bottom: 590.0,
            left_slope: side_slope,
            right_slope: side_slope,
            top: None,
        }
    }

    /// Rows of HEC-RAS 7.0.2 on derived Chippewa_2D p02, whose pipe coefficient is the 0.5 of
    /// `small_breach`: the flow, velocity and area of a pipe whose tail water stands `steps`
    /// float32 steps (2^-14 ft) above its head water.
    #[test]
    fn a_pipe_under_a_higher_tail_water_flows_back() {
        let breach = LinkBreach {
            input: small_breach(),
            interval: 0,
            crest: 675.0,
            design_head: f32::NAN,
        };
        let at = |station| Water {
            point: station,
            station,
        };
        // Width, bottom, top; steps; flow, velocity, area.
        let rows = [
            // Diffusion wave, 5 s step.
            (
                [0.185_185_67, 673.807_43, 673.992_6],
                1,
                [-0.001_074_559_9, -0.031_334_847, 0.034_292_806],
            ),
            // SWE-ELM, 20 s step.
            (
                [0.370_371_34, 673.714_84, 674.085_2],
                17,
                [-0.017_722_094, -0.129_196_88, 0.137_171_22],
            ),
            // Level water: no flow, but the area of the pipe.
            (
                [0.370_371_34, 673.714_84, 674.085_2],
                0,
                [0.0, 0.0, 0.137_171_22],
            ),
        ];
        for ([width, bottom, top], steps, [flow, velocity, area]) in rows {
            let opening = Opening {
                width,
                bottom,
                left_slope: 0.0,
                right_slope: 0.0,
                top: Some(top),
            };
            let low = 680.588_f32;
            let high = f32::from_bits(low.to_bits() + steps);
            let [q, wetted] = breach.pipe(opening, top, [at(low), at(high)]);
            for (got, native) in [(q, flow), (q / wetted, velocity), (wetted, area)] {
                assert!(
                    (got - native).abs() <= 1e-6 * native.abs(),
                    "{got} {native}"
                );
            }
            // The same water the other way round drives the same flow forward.
            assert_eq!(breach.pipe(opening, top, [at(high), at(low)]), [-q, wetted]);
        }
    }

    /// Derived BaldEagle p03: a level crest at 683 ft around station 5250, with the spillway
    /// notch away from it.
    #[test]
    fn the_trapezoid_is_cut_into_a_level_crest() {
        let crest = [
            [0.0, 683.0],
            [1774.3, 683.0],
            [1774.3, 657.0],
            [2374.3, 657.0],
            [2374.3, 683.0],
            [6882.06, 683.0],
        ];
        let (profile, extent) = cut_profile(&crest, 5250.0, opening(446.0, 0.1)).unwrap();
        assert_eq!(profile[..5], crest[..5]);
        assert_eq!(
            profile[5..],
            [
                [5017.7, 683.0],
                [5027.0, 590.0],
                [5473.0, 590.0],
                [5482.3, 683.0],
                [6882.06, 683.0]
            ]
        );
        assert_eq!(extent, [5017.7, 5482.3]);
        // Straight after the collapse the sides are vertical.
        let (profile, extent) = cut_profile(&crest, 5250.0, opening(80.0, 0.0)).unwrap();
        assert_eq!(
            profile[5..9],
            [
                [5210.0, 683.0],
                [5210.0, 590.0],
                [5290.0, 590.0],
                [5290.0, 683.0]
            ]
        );
        assert_eq!(extent, [5210.0, 5290.0]);
        // A side that leaves the profile has no cut.
        assert!(cut_profile(&crest, 6700.0, opening(446.0, 0.1)).is_none());
    }

    #[test]
    fn the_sides_stop_where_they_meet_a_sloped_or_stepped_crest() {
        let crest = [[0.0, 600.0], [100.0, 600.0], [100.0, 620.0], [300.0, 600.0]];
        let cut = |width, slope| cut_profile(&crest, 150.0, opening(width, slope)).unwrap();
        // Left side: 590 at 110 rises 0.5 ft/ft (slope 2) to 595 at the step, below its foot,
        // and meets the 600 ft crest at station 90. Right side: 590 at 190 rises to meet the
        // crest line 620 - (x - 100) / 10.
        let (profile, extent) = cut(80.0, 2.0);
        assert_eq!(extent[0], 90.0);
        assert_eq!(profile[..3], [[0.0, 600.0], [90.0, 600.0], [110.0, 590.0]]);
        let right = extent[1];
        assert!((590.0 + (right - 190.0) / 2.0 - (620.0 - (right - 100.0) / 10.0)).abs() < 1e-3);
        assert_eq!(profile.last(), Some(&[300.0, 600.0]));
        // A steeper side meets the face of the step.
        let (profile, extent) = cut(80.0, 0.5);
        assert_eq!(extent[0], 100.0);
        assert_eq!(
            profile[..4],
            [[0.0, 600.0], [100.0, 600.0], [100.0, 610.0], [110.0, 590.0]]
        );
    }

    #[test]
    fn unequal_side_slopes_cut_independently_and_follow_their_own_lines() {
        let crest = [[0.0, 683.0], [6882.06, 683.0]];
        let asym = Opening {
            width: 200.0,
            bottom: 595.0,
            left_slope: 0.25,
            right_slope: 0.75,
            top: None,
        };
        let (profile, extent) = cut_profile(&crest, 5700.0, asym).unwrap();
        // Left wing: 0.25 * 88 = 22 ft -> 5600 - 22 = 5578. Right wing: 0.75 * 88 = 66 ft -> 5800 + 66 = 5866.
        assert_eq!(extent, [5578.0, 5866.0]);
        assert_eq!(
            profile,
            [
                [0.0, 683.0],
                [5578.0, 683.0],
                [5600.0, 595.0],
                [5800.0, 595.0],
                [5866.0, 683.0],
                [6882.06, 683.0],
            ]
        );
        // Vertical left side (0.0) and sloping right side (0.6): left has no side_line, right does.
        let vert_left = Opening {
            width: 200.0,
            bottom: 595.0,
            left_slope: 0.0,
            right_slope: 0.6,
            top: None,
        };
        let (_, extent) = cut_profile(&crest, 5700.0, vert_left).unwrap();
        assert_eq!(extent, [5600.0, 5852.8]);
        assert!(side_line(&crest, 5700.0, 100.0, vert_left, false).is_none());
        assert!(side_line(&crest, 5700.0, 100.0, vert_left, true).is_some());
    }
}
