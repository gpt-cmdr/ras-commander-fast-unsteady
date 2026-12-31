//! Weir-equation overflow of a same-mesh SA/2D connection (`Use 2D for Overflow = 0`).
//!
//! Each connection face carries the broad-crested weir flow over its own stretch of the printed
//! crest profile, in place of the face's own flux. The head follows the law of a crest between
//! two meshes (`mesh_connection`). On each side the water surface of a cell runs as two half
//! lines over the stretch of crest the cell borders, from the face point at its start to the cell
//! stage at its middle and on to the face point at its end. The stretch covers all neighbouring
//! connection faces of the cell: on a derived Chippewa crest whose 84 ft and 14 ft faces border
//! one cell, the head native's flow over the 14 ft face stands for lies 0.147 of the way from the
//! face point's stage to the cell's on every row, which is 7.21 ft of the 49.04 ft half stretch.
//!
//! A face point has the bed-limited water surface of the diffusion wave on the cell's next mesh
//! face round that point, also at the two ends of the connection: on the same crest the stage
//! native's last segment stands for is that of the mesh face beyond the connection's end, to
//! 2e-4 ft on every row. Its cells count at the stages the step began with, or, in the first
//! evaluation of a step, those the step before it began with
//! (`StructureFlux::face_point_stage`).
//!
//! The crest is taken piece by piece between profile points and the middle of the face. Over a
//! piece the flow is `C L H^1.5` where head and crest run within 1e-4 ft/ft of each other, with
//! the head at the start of the piece, else the integral of `C h^1.5` over the wet part. Each
//! piece is reduced by the broad-crested submergence curve at its mean heads, raised to the
//! plan's 1D-2D weir submergence decay exponent, and the flow runs from the higher water line to
//! the lower. A crest below the higher of the face's two cell beds is taken at that bed, so a
//! dry cell passes no water.
//!
//! Derived BaldEagle p05 with Sayers Dam as such a weir (HEC-RAS 7.0.2, one core): from native's
//! own cell stages the law gives the flow of each of the three overtopped faces to 1e-4 ft of
//! head over the 26 h of overflow, which is the float32 rounding of the reported stages. The cell
//! stages alone miss it by up to 0.015 ft.
//!
//! The `Weir Variables` row follows the two-mesh connection's rule: the wet extent, width and
//! area of every wetted piece, the largest head over the higher of crest and tailwater, the mean
//! depth and the flow-weighted submergence.

use crate::cell_beds::CellBeds;
use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::mesh_connection::{CrestLaw, OgeeFlow, crest_line, crest_line_flow};
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::{UNSET_CREST, prepare_crest};
use fast_unsteady_bundle::Bundle;

/// The water a weir is evaluated at.
#[derive(Clone, Copy)]
pub(crate) struct WeirWater<'a> {
    /// The cell stages of the evaluation.
    pub(crate) stage: &'a [f64],
    /// The cell stages the face points are read at.
    pub(crate) start: &'a [f64],
    pub(crate) beds: &'a CellBeds,
}

/// One straight piece of crest: its two stations and the line `[slope, intercept]` it lies on.
///
/// The pieces a water line's bend cuts from one stretch of crest keep the line of the whole
/// stretch. So do those of HEC-RAS 7.0.2: on a derived Chippewa crest falling 15 ft over 5,552 ft
/// the flow over two cut faces is native's to the last bit on 25 of 26 rows, and none is with a
/// line through each piece's own rounded elevations.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Piece {
    stations: [f32; 2],
    crest: [f32; 2],
}

impl Piece {
    /// The water line of each side over this piece, of the two [`WeirFace::half_lines`] gives.
    fn lines(&self, face: &WeirFace, lines: &[[[f32; 2]; 2]; 2]) -> [[f32; 2]; 2] {
        [0, 1].map(|side| lines[side][usize::from(self.stations[0] >= middle(face.stretch[side]))])
    }
}

/// A mesh face that ends at a face point of the crest: its cells and minimum elevation.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PointFace {
    cells: [usize; 2],
    invert: f64,
}

/// One connection face and the crest over it.
#[derive(Debug, Clone)]
struct WeirFace {
    face: usize,
    /// Headwater and tailwater cell.
    cells: [usize; 2],
    first_cell_is_headwater: bool,
    /// Stations of the face's two face points.
    span: [f32; 2],
    /// Per side, the stations of the two ends of the stretch along which the face's cell borders
    /// the crest: neighbouring faces of one cell share a stretch.
    stretch: [[f32; 2]; 2],
    /// Per side, the mesh face that gives the stage of the face point at either end of the
    /// stretch: the next face of the side's cell round the point. None on the area's perimeter.
    points: [[Option<PointFace>; 2]; 2],
    pieces: Vec<Piece>,
}

impl WeirFace {
    /// The water lines `[slope, intercept]` of one side over the face, before and after the middle
    /// of its stretch; twice the same line where the middle lies outside the face. Each passes
    /// through a face point: the intercept comes from there. A face point inside the stretch takes
    /// its stage from the line between the stretch's end and its middle.
    ///
    /// The order of the float32 operations is that of HEC-RAS 7.0.2: on a derived Chippewa crest
    /// whose faces 27 and 28 border one cell it gives native's flow over both to the last bit on
    /// 11 of 11 rows, where one line over the whole half stretch is off by 1e-5 of the flow.
    fn half_lines(&self, side: usize, water: WeirWater) -> [[f32; 2]; 2] {
        let cell = self.cells[side];
        let level = water.stage[cell] as f32;
        if !water.beds.wet(cell, water.stage[cell]) {
            return [[0.0, level]; 2];
        }
        let ends = self.points[side].map(|point| {
            point
                .and_then(|face| {
                    let start = face.cells.map(|cell| water.start[cell]);
                    let stage = water
                        .beds
                        .interior_face_stage(face.cells, start, face.invert);
                    (stage > face.invert).then_some(stage as f32)
                })
                .unwrap_or(level)
        });
        let stretch = self.stretch[side];
        let middle = middle(stretch);
        let slope = |[x0, z0]: [f32; 2], [x1, z1]: [f32; 2]| (z0 - z1) / (x0 - x1);
        let at = |x: f32| {
            let end = usize::from(x > middle);
            if x == stretch[end] {
                ends[end]
            } else {
                level + slope([stretch[end], ends[end]], [middle, level]) * (x - middle)
            }
        };
        let [first, last] = self.span.map(|x| [x, at(x)]);
        let through = |point: [f32; 2], slope: f32| [slope, point[1] - slope * point[0]];
        if first[0] < middle && middle < last[0] {
            let bend = [middle, level];
            [
                through(first, slope(first, bend)),
                through(last, slope(bend, last)),
            ]
        } else {
            [through(first, slope(first, last)); 2]
        }
    }
}

/// Shallower water over a crest carries too little flow to count as drowned (ft).
const DROWNED_HEAD: f32 = 0.01;

fn middle([start, end]: [f32; 2]) -> f32 {
    (start + end) * 0.5
}

#[derive(Debug, Clone)]
pub(crate) struct EquationOverflow {
    faces: Vec<WeirFace>,
    coefficient: f32,
    submergence_exponent: f32,
    /// The most the crest was raised to a cell bed, ft; 0 for a crest above the beds.
    raised: f32,
}

impl EquationOverflow {
    pub(crate) fn read_culvert_start(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Option<Self> {
        if layout.faces.len() != 1
            || layout
                .crest
                .iter()
                .any(|point| point[1] != layout.crest[0][1])
        {
            return None;
        }
        let shapes = bundle
            .h5
            .compound_strings("Geometry/Structures/Attributes", &["Weir Shape"])
            .ok()?;
        if shapes.get(layout.structure)?.first()?.as_str() != "Broad Crested" {
            return None;
        }
        // Mesh overflow can run with inactive weir settings. A first-row equation report
        // needs a usable equation, so those plans keep their mesh overflow report.
        Self::read(bundle, area, layout).ok()
    }

    pub(crate) fn read(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Result<Self, String> {
        if bundle.summary.units_system != "US Customary" {
            return Err(format!(
                "{}: weir equation routing requires US customary units",
                layout.name
            ));
        }
        let coefficient = bundle
            .h5
            .compound_f32("Geometry/Structures/Attributes", "Weir Coef")?
            .get(layout.structure)
            .copied()
            .filter(|c| c.is_finite() && *c > 0.0)
            .ok_or_else(|| format!("{}: invalid weir coefficient", layout.name))?;
        let submergence_exponent = bundle
            .summary
            .plan_parameters
            .get("1D-2D Weir Flow Submergence Decay Exponent")
            .and_then(fast_unsteady_bundle::hdf::Value::as_f64)
            .filter(|value| (1.0..=3.0).contains(value))
            .ok_or_else(|| format!("{}: invalid weir submergence exponent", layout.name))?
            as f32;
        let prepared = prepare_crest(&layout.crest, &layout.stations);
        let sides = [&layout.headwater_cells, &layout.tailwater_cells];
        let stretches = sides.map(|cells| stretches(cells));
        let mut faces = Vec::with_capacity(layout.faces.len());
        let mut raised = 0.0_f32;
        for (k, &face) in layout.faces.iter().enumerate() {
            let span = [prepared.stations[k], prepared.stations[k + 1]];
            let cells = [layout.headwater_cells[k], layout.tailwater_cells[k]];
            let floor = cells
                .iter()
                .map(|&cell| area.mesh.cells[cell].minimum_elevation)
                .fold(f32::NEG_INFINITY, f32::max);
            let ends = stretches.each_ref().map(|side| side[k]);
            let stretch = ends.map(|side| side.map(|point| prepared.stations[point]));
            for piece in face_pieces(&prepared.profile, span, [span[0]; 2], f32::NEG_INFINITY) {
                let [slope, level] = piece.crest;
                for station in piece.stations {
                    raised = raised.max(floor - (slope * station + level));
                }
            }
            let pieces = face_pieces(&prepared.profile, span, stretch.map(middle), floor);
            if !pieces.is_empty() {
                faces.push(WeirFace {
                    face,
                    cells,
                    first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
                    span,
                    stretch,
                    points: [0, 1].map(|side| {
                        ends[side].map(|point| {
                            point_face(area, layout, cells[side], layout.face_points[point])
                        })
                    }),
                    pieces,
                });
            }
        }
        if faces.is_empty() {
            return Err(format!(
                "{}: weir equation needs a crest over the connection faces",
                layout.name
            ));
        }
        Ok(Self {
            faces,
            coefficient,
            submergence_exponent,
            raised,
        })
    }

    /// The most the crest was raised to a cell bed, ft.
    pub(crate) fn raised(&self) -> f32 {
        self.raised
    }

    /// The highest submergence of a crest piece under more than [`DROWNED_HEAD`]: the lower water
    /// over the higher one, both above the crest, at most 1 (a sloping piece wet over part of its
    /// length can have the higher mean depth on the lower side). Level water on both sides passes
    /// no flow and counts as 1. 0 without such a piece.
    pub(crate) fn submergence(&self, water: WeirWater) -> f32 {
        let mut highest = 0.0_f32;
        for face in &self.faces {
            for piece in self.face_flow(face, water).1 {
                if piece.mean_head > DROWNED_HEAD {
                    let crest = (piece.sill[0] + piece.sill[1]) * 0.5;
                    highest = highest.max(((piece.mean_tail - crest) / piece.mean_head).min(1.0));
                }
            }
            let lines = [0, 1].map(|side| face.half_lines(side, water));
            for piece in &face.pieces {
                let mean = |[slope, level]: [f32; 2]| {
                    let [start, end] = piece.stations.map(|x| slope * x + level);
                    (start + end) * 0.5
                };
                let [head, tail] = piece.lines(face, &lines).map(mean);
                if head == tail && head - mean(piece.crest) > DROWNED_HEAD {
                    highest = 1.0;
                }
            }
        }
        highest
    }

    /// The wet pieces of one face with their flow, and the face's flow from head water to tail
    /// water (negative the other way).
    fn face_flow(&self, face: &WeirFace, water: WeirWater) -> (f32, Vec<OgeeFlow>) {
        let lines = [0, 1].map(|side| face.half_lines(side, water));
        let mut total = 0.0_f32;
        let mut wet = Vec::new();
        for piece in &face.pieces {
            let [head, tail] = piece.lines(face, &lines);
            let mean = |[slope, level]: [f32; 2]| {
                let [start, end] = piece.stations.map(|x| slope * x + level);
                (start + end) * 0.5
            };
            // The upper water is the line with the higher mean, whichever side it is on.
            let (upper, lower, sign) = match mean(head).total_cmp(&mean(tail)) {
                std::cmp::Ordering::Greater => (head, tail, 1.0),
                std::cmp::Ordering::Less => (tail, head, -1.0),
                std::cmp::Ordering::Equal => continue,
            };
            if let Some(flow) = crest_line_flow(
                piece.stations,
                piece.crest,
                self.coefficient,
                CrestLaw::BroadCrested,
                false,
                self.submergence_exponent,
                upper,
                lower,
            ) {
                total += sign * flow.discharge;
                wet.push(flow);
            }
        }
        (total, wet)
    }

    /// The connection's weir flow on the first row of a culvert connection with mesh overflow.
    pub(crate) fn culvert_start_flow(&self, hour: f32, water: WeirWater) -> Option<f32> {
        (hour == 0.0).then(|| {
            self.faces
                .iter()
                .fold(0.0_f32, |sum, face| sum + self.face_flow(face, water).0)
        })
    }

    /// The mesh faces whose flux the weir equation replaces.
    pub(crate) fn faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().map(|face| face.face)
    }

    /// The cells whose stages the weir equation reads: those beside its faces, and those beside the
    /// faces that give the stage of a face point.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn cells(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().flat_map(|face| {
            let points = face.points.iter().flatten().flatten();
            face.cells
                .into_iter()
                .chain(points.flat_map(|point| point.cells))
        })
    }

    /// One transfer per face that has a crest, in face order, also when it carries no flow.
    pub(crate) fn transfers(&self, water: WeirWater) -> Vec<Transfer> {
        self.faces
            .iter()
            .map(|face| {
                let flow = self.face_flow(face, water).0;
                let reverse = flow < 0.0;
                Transfer {
                    face: face.face,
                    cell: face.cells[usize::from(reverse)],
                    sign: if face.first_cell_is_headwater != reverse {
                        1.0
                    } else {
                        -1.0
                    },
                    toward: if face.first_cell_is_headwater {
                        1.0
                    } else {
                        -1.0
                    },
                    group: 0,
                    discharge: f64::from(flow.abs()),
                    slope: 0.0,
                    mode: TransferMode::ReplaceFace,
                    evaluated: flow,
                    open_area: 0.0,
                    submergence: 0.0,
                }
            })
            .collect()
    }

    /// The number of transfers [`Self::transfers`] gives.
    pub(crate) fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// The flow area over each face, in face order.
    pub(crate) fn velocity_sections(&self, water: WeirWater) -> Vec<(usize, f64)> {
        self.faces
            .iter()
            .map(|face| {
                let wet = self.face_flow(face, water).1;
                let area = wet.iter().fold(0.0_f32, |sum, piece| sum + piece.area());
                // Only the reported velocity uses the headwater-to-tailwater orientation.
                let oriented = if face.first_cell_is_headwater {
                    area
                } else {
                    -area
                };
                (face.face, f64::from(oriented))
            })
            .collect()
    }

    /// The `Weir Variables` row at `water` for the weir flow `discharge` the step took.
    pub(crate) fn sample(&self, water: WeirWater, discharge: f32) -> [f32; 9] {
        let wet: Vec<OgeeFlow> = self
            .faces
            .iter()
            .flat_map(|face| self.face_flow(face, water).1)
            .collect();
        if discharge == 0.0 || wet.is_empty() {
            return crate::coupling::dry_weir_variables(
                discharge,
                fast_unsteady_bundle::ruleset::RuleSet::Hecras70,
            );
        }
        let [mut width, mut area, mut depth] = [0.0_f32; 3];
        let [mut flow, mut submerged] = [0.0_f32; 2];
        let [mut start, mut end] = [f32::INFINITY, f32::NEG_INFINITY];
        for piece in &wet {
            width += piece.stations[1] - piece.stations[0];
            area += piece.area();
            for k in 0..2 {
                depth = depth.max(piece.water[k] - piece.sill[k].max(piece.tail[k]));
            }
            start = start.min(piece.stations[0]);
            end = end.max(piece.stations[1]);
            flow += piece.discharge;
            let crest = (piece.sill[0] + piece.sill[1]) * 0.5;
            if piece.mean_tail > crest {
                submerged += piece.discharge * ((piece.mean_tail - crest) / piece.mean_head);
            }
        }
        [
            discharge,
            start,
            end,
            width,
            depth,
            area / width,
            area,
            self.coefficient,
            if flow > 0.0 { submerged / flow } else { 0.0 },
        ]
    }
}

/// The mesh face of `cell` that ends at `point` and is not a face of the connection; none on the
/// area's perimeter.
fn point_face(
    area: &FlowArea,
    layout: &SameMeshLayout,
    cell: usize,
    point: usize,
) -> Option<PointFace> {
    let mesh = &area.mesh;
    let (_, face) = mesh.faces.iter().enumerate().find(|(index, face)| {
        face.points.contains(&point) && face.cells.contains(&cell) && !layout.faces.contains(index)
    })?;
    face.cells
        .iter()
        .all(|&cell| mesh.is_physical_cell(cell))
        .then_some(PointFace {
            cells: face.cells,
            invert: f64::from(face.minimum_elevation),
        })
}

/// For each face, the first and last face point of the run of faces with the same cell of
/// `cells` around it.
fn stretches(cells: &[usize]) -> Vec<[usize; 2]> {
    let mut first = 0;
    cells
        .chunk_by(|a, b| a == b)
        .flat_map(|run| {
            let ends = [first, first + run.len()];
            first = ends[1];
            std::iter::repeat_n(ends, run.len())
        })
        .collect()
}

/// The crest pieces over one face's station span `[start, end]` of the prepared profile, raised
/// to `floor` where they lie below it and cut at each of the `bends` of the two water lines
/// inside them. A piece with an unset end has no crest.
fn face_pieces(
    profile: &[[f32; 2]],
    [start, end]: [f32; 2],
    mut bends: [f32; 2],
    floor: f32,
) -> Vec<Piece> {
    let mut pieces: Vec<Piece> = Vec::new();
    bends.sort_by(f32::total_cmp);
    let mut push = |[mut start, end]: [f32; 2], crest: [f32; 2]| {
        for bend in bends {
            if start < bend && bend < end {
                let stations = [start, bend];
                pieces.push(Piece { stations, crest });
                start = bend;
            }
        }
        let stations = [start, end];
        pieces.push(Piece { stations, crest });
    };
    let raised = [0.0, floor];
    for pair in profile.windows(2) {
        let ([x0, z0], [x1, z1]) = (pair[0], pair[1]);
        if x0 < start || x1 > end || x1 <= x0 || z0 >= UNSET_CREST || z1 >= UNSET_CREST {
            continue;
        }
        let crest = crest_line([x0, x1], [z0, z1]);
        if (z0 - floor) * (z1 - floor) < 0.0 {
            // The piece crosses the floor: split it there.
            let x = x0 + (x1 - x0) * ((floor - z0) / (z1 - z0));
            let [before, after] = if z0 < floor {
                [raised, crest]
            } else {
                [crest, raised]
            };
            push([x0, x], before);
            push([x, x1], after);
        } else {
            push([x0, x1], if z0.max(z1) <= floor { raised } else { crest });
        }
    }
    pieces
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        EquationOverflow, Piece, PointFace, WeirFace, WeirWater, crest_line, face_pieces, middle,
        stretches,
    };
    use crate::cell_beds::CellBeds;
    use crate::forcing::tests::two_cell_area;

    /// One face over `[0, length]` with its cells far above their beds, and no point faces.
    fn weir(profile: &[[f32; 2]], length: f32, first_cell_is_headwater: bool) -> EquationOverflow {
        EquationOverflow {
            faces: vec![WeirFace {
                face: 0,
                cells: [0, 1],
                first_cell_is_headwater,
                span: [0.0, length],
                stretch: [[0.0, length]; 2],
                points: Default::default(),
                pieces: face_pieces(profile, [0.0, length], [length * 0.5; 2], 0.0),
            }],
            coefficient: 3.0,
            submergence_exponent: 1.0,
            raised: 0.0,
        }
    }

    fn level(crest: f32, first_cell_is_headwater: bool) -> EquationOverflow {
        weir(&[[0.0, crest], [4.0, crest]], 4.0, first_cell_is_headwater)
    }

    /// A level crest over the interior face 2 of the two-cell test area, raised to a cell bed by
    /// `raised`.
    pub(crate) fn level_on_the_interior_face(crest: f32, raised: f32) -> EquationOverflow {
        let mut weir = level(crest, true);
        weir.faces[0].face = 2;
        weir.raised = raised;
        weir
    }

    /// Beds 100 and 100.5 ft, lowered out of the way.
    pub(crate) fn low_beds() -> CellBeds {
        let mut beds = CellBeds::of(&two_cell_area().mesh);
        beds.lower(0, -10.0);
        beds.lower(1, -10.0);
        beds
    }

    fn at<'a>(stage: &'a [f64], beds: &'a CellBeds) -> WeirWater<'a> {
        WeirWater {
            stage,
            start: stage,
            beds,
        }
    }

    #[test]
    fn the_culvert_start_row_has_signed_weir_flow() {
        let beds = low_beds();
        let weir = level(100.0, false);
        let flow = |hour, stage: [f64; 2]| weir.culvert_start_flow(hour, at(&stage, &beds));
        assert_eq!(flow(0.0, [104.0, 100.0]), Some(96.0));
        assert_eq!(flow(0.0, [100.0, 104.0]), Some(-96.0));
        assert_eq!(flow(0.0, [100.0, 100.0]), Some(0.0));
        assert_eq!(flow(0.01, [104.0, 100.0]), None);
    }

    #[test]
    fn a_level_crest_uses_the_submergence_chart_in_either_direction() {
        let beds = low_beds();
        let mut weir = level(0.0, true);
        let flow = |weir: &EquationOverflow, levels: [f64; 2]| {
            weir.face_flow(&weir.faces[0], at(&levels, &beds)).0
        };
        let free = flow(&weir, [4.0, 0.0]);
        assert_eq!(free, 96.0);
        assert!((flow(&weir, [4.0, 3.6]) - free * 0.93).abs() < 1e-4);
        assert_eq!(flow(&weir, [3.6, 4.0]), -flow(&weir, [4.0, 3.6]));
        assert_eq!(flow(&weir, [4.0, 4.0]), 0.0);
        assert_eq!(flow(&weir, [0.0, -1.0]), 0.0);
        weir.submergence_exponent = 3.0;
        let drowned = flow(&weir, [4.0, 3.6]);
        assert!((drowned - free * 0.93_f32.powi(3)).abs() < 1e-4);
    }

    #[test]
    fn submergence_is_the_lower_water_over_the_higher_above_the_crest() {
        let beds = low_beds();
        let weir = level(100.0, true);
        let of = |stage: [f64; 2]| weir.submergence(at(&stage, &beds));
        assert_eq!(of([104.0, 103.0]), 0.75);
        assert_eq!(of([103.0, 104.0]), 0.75);
        assert_eq!(of([104.0, 99.0]), 0.0);
        assert_eq!(of([99.0, 98.0]), 0.0);
        assert_eq!(of([100.009, 100.008]), 0.0);
        // A steep piece that both waters leave partly dry never counts as more than drowned.
        let steep = super::tests::weir(&[[0.0, 100.0], [4.0, 110.0]], 4.0, true);
        let submergence = steep.submergence(at(&[104.0, 103.9], &beds));
        assert!((0.0..=1.0).contains(&submergence), "{submergence}");
    }

    /// A sloping piece carries the integral of `C h^1.5` over its wet part: a 10 ft piece rising
    /// 2 ft under water 1 ft above its low end is wet over 5 ft and carries
    /// `0.4 C 10 (1^2.5 - 0) / 2`.
    #[test]
    fn velocity_is_positive_from_headwater_even_for_reversed_mesh_faces() {
        let beds = low_beds();
        let water = at(&[101.0, 90.0], &beds);
        for first in [false, true] {
            let weir = level(100.0, first);
            let (_, oriented) = weir.velocity_sections(water)[0];
            assert_eq!(oriented.is_sign_positive(), first);
            let transfer = &weir.transfers(water)[0];
            assert!(transfer.headwater_flow() > 0.);
        }
    }

    #[test]
    fn a_sloping_piece_integrates_the_head_over_its_wet_part() {
        let beds = low_beds();
        let weir = weir(&[[0.0, 100.0], [10.0, 102.0]], 10.0, true);
        let stage = [101.0, 90.0];
        let water = at(&stage, &beds);
        let (flow, wet) = weir.face_flow(&weir.faces[0], water);
        assert!((flow - 0.4 * 3.0 * 10.0 / 2.0).abs() < 1e-4, "{flow}");
        assert_eq!(wet.len(), 1);
        assert_eq!(wet[0].stations, [0.0, 5.0]);
        assert_eq!(wet[0].sill, [100.0, 101.0]);
        let [(_, area)] = weir.velocity_sections(water)[..] else {
            panic!("one face");
        };
        assert!((area - 2.5).abs() < 1e-6, "{area}");
        let row = weir.sample(water, flow);
        assert_eq!(row[1..5], [0.0, 5.0, 5.0, 1.0]);
        assert_eq!(row[6], 2.5);
        assert_eq!(row[8], 0.0);
    }

    /// Sayers Dam of derived BaldEagle p05 `dwcul2` at its highest pool, row 3900 of the
    /// connection output (HEC-RAS 7.0.2, one core): the flows of the three faces under the
    /// 600 ft notch, from the stages native reports for the cells beside them. The pool holds
    /// still there, so the step began with the same stages. Cell 11248 (664.30426 ft) lies between
    /// the head-water cells 15698 and 15700 and stands above both.
    #[test]
    fn sayers_notch_flows_follow_the_water_line_through_the_face_points() {
        let beds = CellBeds::level(4, 640.0);
        let crest = [
            [1762.9553, 683.0],
            [1774.3, 683.0],
            [1774.3, 657.0],
            [1965.4525, 657.0],
            [2237.3694, 657.0],
            [2374.3, 657.0],
            [2374.3, 683.0],
            [2457.5545, 683.0],
        ];
        // Stations and stages of the face points, the cell between them, and native's flow.
        let faces: [([f32; 2], [f64; 3], f32); 3] = [
            (
                [1762.9553, 1965.4525],
                [664.31982, 664.29193, 664.29193],
                9797.863,
            ),
            (
                [1965.4525, 2237.3694],
                [664.29193, 664.26746, 664.30426],
                13894.832,
            ),
            (
                [2237.3694, 2457.5545],
                [664.30426, 664.29944, 664.30756],
                7026.769,
            ),
        ];
        for (span, [first, cell, last], native) in faces {
            let point = |cell: usize| {
                Some(PointFace {
                    cells: [cell; 2],
                    invert: 645.0,
                })
            };
            let mut weir = weir(&[[0.0, 1.0]; 2], 1.0, true);
            weir.coefficient = 2.6;
            weir.faces[0].span = span;
            weir.faces[0].stretch = [span; 2];
            weir.faces[0].pieces = face_pieces(&crest, span, [middle(span); 2], 0.0);
            let water = [cell, 660.8, first, last];
            let water = WeirWater {
                stage: &water,
                start: &water,
                beds: &beds,
            };
            let level = weir.face_flow(&weir.faces[0], water).0;
            weir.faces[0].points[0] = [point(2), point(3)];
            let line = weir.face_flow(&weir.faces[0], water).0;
            assert!((line / native - 1.0).abs() < 4e-5, "{line} {native}");
            assert!((level / native - 1.0).abs() > 5e-4, "{level} {native}");
        }
    }

    #[test]
    fn face_pieces_are_cut_at_the_middle_and_raise_the_crest_to_the_cell_beds() {
        let piece = |stations, elevations| Piece {
            stations,
            crest: crest_line(stations, elevations),
        };
        let profile = [[0.0, 100.0], [5.0, 100.0], [10.0, 100.0], [20.0, 104.0]];
        assert_eq!(
            face_pieces(&profile, [0.0, 20.0], [10.0; 2], 99.0),
            [
                piece([0.0, 5.0], [100.0; 2]),
                piece([5.0, 10.0], [100.0; 2]),
                piece([10.0, 20.0], [100.0, 104.0]),
            ]
        );
        assert_eq!(
            face_pieces(&profile, [0.0, 20.0], [10.0; 2], 102.0),
            [
                piece([0.0, 5.0], [102.0; 2]),
                piece([5.0, 10.0], [102.0; 2]),
                piece([10.0, 15.0], [102.0; 2]),
                piece([15.0, 20.0], [102.0, 104.0]),
            ]
        );
        assert_eq!(
            face_pieces(&[[0.0, 1.0], [8.0, 3.0]], [0.0, 8.0], [4.0; 2], 0.0),
            [piece([0.0, 4.0], [1.0, 2.0]), piece([4.0, 8.0], [2.0, 3.0])]
        );
        let unset = [[0.0, 1.0e38], [5.0, 1.0e38]];
        assert!(face_pieces(&unset, [0.0, 5.0], [2.5; 2], 0.0).is_empty());
        assert!(face_pieces(&profile, [5.0, 5.0], [5.0; 2], 0.0).is_empty());
        // The two water lines bend at the middle of their own stretch, inside the face or not.
        assert_eq!(
            face_pieces(&[[0.0, 1.0], [8.0, 3.0]], [0.0, 8.0], [6.0, 2.0], 0.0),
            [
                piece([0.0, 2.0], [1.0, 1.5]),
                piece([2.0, 6.0], [1.5, 2.5]),
                piece([6.0, 8.0], [2.5, 3.0]),
            ]
        );
        assert_eq!(
            face_pieces(&[[0.0, 1.0], [8.0, 1.0]], [0.0, 8.0], [8.0, 9.0], 0.0),
            [piece([0.0, 8.0], [1.0; 2])]
        );
    }

    #[test]
    fn neighbouring_faces_of_one_cell_share_a_stretch() {
        assert_eq!(
            stretches(&[4, 7, 7, 7, 4]),
            [[0, 1], [1, 4], [1, 4], [1, 4], [4, 5]]
        );
        // 84 ft and 14 ft faces of cell 2, whose water stands 1 ft over a level crest at its
        // middle and at the crest at the far end of the stretch.
        let beds = low_beds();
        let mut weir = weir(&[[0.0, 100.0], [98.0, 100.0]], 98.0, true);
        let ends = [
            None,
            Some(PointFace {
                cells: [1, 1],
                invert: 90.0,
            }),
        ];
        weir.faces[0].points = [ends, Default::default()];
        let whole = weir.faces[0].half_lines(0, at(&[101.0, 100.0], &beds));
        assert_eq!(whole[0], [0.0, 101.0]);
        let height = |x: f32| whole[1][0] * x + whole[1][1];
        assert!((height(49.0) - 101.0).abs() < 1e-4 && (height(98.0) - 100.0).abs() < 1e-4);
        assert!((height(90.79) - 100.147).abs() < 1e-3);
        // The 14 ft face alone lies past the middle: one line, on the same water.
        weir.faces[0].span = [84.0, 98.0];
        let short = weir.faces[0].half_lines(0, at(&[101.0, 100.0], &beds));
        assert_eq!(short[0], short[1]);
        assert!((short[1][0] * 90.79 + short[1][1] - 100.147).abs() < 1e-3);
    }
}
