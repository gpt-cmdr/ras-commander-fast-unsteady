//! A breach of a connection inside one 2D area, beside the crest tables of `same_mesh_link`.
//!
//! Compared with HEC-RAS 7.0.2 on derived BaldEagle p03 (Sayers Dam, 30 s steps) and p04 (Upper
//! Levee, 20 s steps):
//!
//! - The breach starts in the first step whose starting water surface in the head-water cell of
//!   the face interval that holds the breach station reaches the trigger.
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
//! - The step in which the pipe reaches the head water carries no breach flow.
//! - From the next step on the opening is cut into the crest profile and the affected faces take
//!   new crest tables by the ordinary knot rule, so the mesh faces carry the breach flow. A step
//!   reads the opening the step before ended with and reports its own.
//! - A cell beside a face cut below its bed takes the cut as its bed (`cell_beds`), already in
//!   the volume reported for the step that ends with that opening.

use crate::breach::{Input, Opening, Progress};
use crate::cell_beds::CellBeds;
use crate::dw::{Transfer, TransferMode};
use crate::forcing::CutFace;
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::{
    clip_profile, crest_at, face_crest_table, point_stages, prepare_crest, section,
};

/// Weights of the current heads and of the step's starting heads.
const HEAD_WEIGHTS: [f32; 2] = [0.9, 0.1];

/// The breach of one connection.
#[derive(Debug)]
pub(crate) struct LinkBreach {
    pub(crate) input: Input,
    /// The face interval that holds the breach station.
    interval: usize,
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
        let input = input.with_crest(crest_at(&layout.crest, station, true));
        let full = Opening {
            width: input.growth.final_width,
            bottom: input.growth.final_invert,
            side_slope: input.growth.side_slope,
            top: None,
        };
        let low = layout
            .crest
            .iter()
            .filter(|p| (p[0] - station).abs() <= 0.5 * full.width)
            .map(|p| p[1])
            .fold(crest_at(&layout.crest, station, true), f32::min);
        if low <= input.pipe_center() || cut_profile(&layout.crest, station, full).is_none() {
            return Err(format!(
                "{name}: the full breach does not lie within the crest profile, above the pipe \
                 centre"
            ));
        }
        Ok(Self {
            interval: layout.interval(station),
            input,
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
        // The step reads the crest with the opening the last step ended with.
        if let Some(cut) = state.next_cut.take() {
            state.cut = Some(cut);
        }
        for face in state.cut.iter_mut().flat_map(|cut| &mut cut.faces) {
            let [a, b] = area.mesh.faces[face.table.face].cells;
            face.take_share(stage[a].max(stage[b]));
        }
        let [headwater, _] = self.cells(layout);
        (state.progress, state.opening) =
            self.input
                .trial(state.progress, elapsed, step_start, stage[headwater] as f32);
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
            let (_, curve) =
                face_crest_table(&prepared.profile, start, end, roughness).ok_or_else(invalid)?;
            let inside = [start.max(extent[0]), end.min(extent[1])];
            faces.push(CutSection {
                interval: k,
                whole: clip_profile(&prepared.profile, start, end),
                breach: clip_profile(&prepared.profile, inside[0], inside[1]),
                share: 1.0,
                table: CutFace { face, curve },
            });
        }
        Ok(Cut { opening, faces })
    }

    /// The pipe's flow, area and slope with the head water at these heads.
    fn pipe(&self, opening: Opening, top: f32, [head, tail]: [Water; 2]) -> (f32, f32, f32) {
        self.input
            .pipe_discharge(opening, top, head.station, tail.station, self.design_head)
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
        let (flow, _, _) = self.pipe(opening, opening.top?, heads);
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
                downstream_slope: 0.0,
            },
            evaluated: flow,
            open_area: 0.0,
            submergence: 0.0,
        })
    }

    /// Stop the run when a piping breach ends a step with the tail water above the head water:
    /// no HEC-RAS result has been compared with reverse flow through a pipe.
    pub(crate) fn check_pipe(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        beds: &CellBeds,
        stage: &[f64],
    ) -> Result<(), String> {
        if state.piping() {
            let [head, tail] = self.heads(layout, beds, stage).map(|water| water.station);
            if tail > head {
                return Err(format!(
                    "{}: reverse flow through a piping breach is unsupported (head water {head} \
                     ft, tail water {tail} ft)",
                    layout.name
                ));
            }
        }
        Ok(())
    }

    /// The ten `Breaching Variables` after a step, and the pipe flow that the connection's total
    /// counts. `stage` is the stage the connection reports: the accepted one when `weighted`, for
    /// a step with a gate or a pipe, and else the one the step started from. `flow` gives the
    /// discharge from head water to tail water and the flow area of an interval's face.
    pub(crate) fn sample(
        &self,
        state: &BreachState,
        layout: &SameMeshLayout,
        beds: &CellBeds,
        (stage, weighted): (&[f64], bool),
        flow: impl Fn(usize) -> [f64; 2],
    ) -> ([f32; 10], f32) {
        let now = self.heads(layout, beds, stage);
        let heads = if weighted && state.stepped() {
            state.weighted(now)
        } else {
            now
        };
        let mut values = [f32::NAN; 10];
        values[..2].copy_from_slice(&heads.map(|water| water.point));
        let Some(opening) = state.opening else {
            return (values, 0.0);
        };
        let mut pipe_flow = 0.0;
        let [discharge, wetted] = match (opening.top, &state.cut) {
            (Some(top), _) => {
                let (q, wetted, _) = self.pipe(opening, top, heads);
                pipe_flow = q;
                [q, wetted]
            }
            (None, Some(cut)) => {
                let mut total = [0.0_f64; 2];
                for face in &cut.faces {
                    let [q, wetted] = flow(face.interval);
                    total[0] += q * face.share;
                    total[1] += wetted * face.share;
                }
                total.map(|v| v as f32)
            }
            // The step in which the pipe collapses.
            (None, None) => [0.0; 2],
        };
        let side_slope = opening.top.map_or(opening.side_slope, |_| f32::NAN);
        values[2..].copy_from_slice(&[
            opening.width,
            opening.bottom,
            side_slope,
            side_slope,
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
#[derive(Debug, Default)]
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
#[derive(Debug)]
struct Cut {
    opening: Opening,
    faces: Vec<CutSection>,
}

#[derive(Debug)]
struct CutSection {
    interval: usize,
    /// The crest section of the face, and the part of it inside the breach.
    whole: Vec<[f64; 2]>,
    breach: Vec<[f64; 2]>,
    /// The part of the face's flow area that lies in the breach in the last step: 1 unless the
    /// water also covered crest beside it.
    share: f64,
    table: CutFace,
}

impl CutSection {
    fn take_share(&mut self, water: f64) {
        let whole = section(&self.whole, water).0;
        self.share = if whole > 0.0 {
            section(&self.breach, water).0 / whole
        } else {
            1.0
        };
    }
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
    let slope = opening.side_slope;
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

#[cfg(test)]
mod tests {
    use super::{Opening, cut_profile};

    fn opening(width: f32, side_slope: f32) -> Opening {
        Opening {
            width,
            bottom: 590.0,
            side_slope,
            top: None,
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
}
