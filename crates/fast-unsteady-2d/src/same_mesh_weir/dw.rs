//! Weir-equation overflow of a same-mesh SA/2D connection (`Use 2D for Overflow = 0`).
//!
//! Each connection face carries the broad-crested weir flow over its own stretch of the printed
//! crest profile, in place of the face's own flux. The head follows the law of a crest between
//! two meshes (`mesh_connection`). On each side the water surface runs as two half lines, from
//! the face point at the start of the face to the cell stage at its middle and on to the face
//! point at its end. A face point has the water surface of the mesh face between the cells
//! beside it as the step began, bed-limited as in the diffusion wave. A cell that lies between
//! those two gives the point two such faces: it takes the higher (an assumption where neither is
//! the higher of all).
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
use crate::mesh_connection::{CrestLaw, OgeeFlow, ogee_piece};
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::{UNSET_CREST, prepare_crest};
use fast_unsteady_bundle::Bundle;

/// The water a weir is evaluated at.
#[derive(Clone, Copy)]
pub(crate) struct WeirWater<'a> {
    /// The cell stages of the evaluation.
    pub(crate) stage: &'a [f64],
    /// The cell stages the step began with.
    pub(crate) start: &'a [f64],
    pub(crate) beds: &'a CellBeds,
}

/// One straight piece of crest: its two stations and elevations.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Piece {
    stations: [f32; 2],
    elevations: [f32; 2],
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
    /// Per side, the mesh faces that give the stage of the face point at either end; none at an
    /// end of the connection.
    points: [[Vec<PointFace>; 2]; 2],
    pieces: Vec<Piece>,
}

impl WeirFace {
    /// The water line `[slope, intercept]` of one side over the first and the second half of the
    /// face. Each passes through its face point: the intercept comes from there.
    fn half_lines(&self, side: usize, water: WeirWater) -> [[f32; 2]; 2] {
        let cell = self.cells[side];
        let level = water.stage[cell] as f32;
        if water.stage[cell] <= water.beds.levels()[cell] {
            return [[0.0, level]; 2];
        }
        let point = |faces: &[PointFace]| {
            faces
                .iter()
                .filter_map(|face| {
                    let start = face.cells.map(|cell| water.start[cell]);
                    let stage = water
                        .beds
                        .interior_face_stage(face.cells, start, face.invert);
                    (stage > face.invert).then_some(stage as f32)
                })
                .reduce(f32::max)
                .unwrap_or(level)
        };
        let ends = self.points[side].each_ref().map(|faces| point(faces));
        let [a, b] = self.span;
        let middle = self.middle();
        let rise = (ends[0] - level) / (a - middle);
        let fall = (level - ends[1]) / (middle - b);
        [[rise, ends[0] - rise * a], [fall, ends[1] - fall * b]]
    }

    fn middle(&self) -> f32 {
        (self.span[0] + self.span[1]) * 0.5
    }
}

#[derive(Debug, Clone)]
pub(crate) struct EquationOverflow {
    faces: Vec<WeirFace>,
    coefficient: f32,
    submergence_exponent: f32,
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
        let points = sides.map(|cells| point_faces(area, layout, cells));
        let mut faces = Vec::with_capacity(layout.faces.len());
        for (k, &face) in layout.faces.iter().enumerate() {
            let span = [prepared.stations[k], prepared.stations[k + 1]];
            let cells = [layout.headwater_cells[k], layout.tailwater_cells[k]];
            let floor = cells
                .iter()
                .map(|&cell| area.mesh.cells[cell].minimum_elevation)
                .fold(f32::NEG_INFINITY, f32::max);
            let pieces = face_pieces(&prepared.profile, span, floor);
            if !pieces.is_empty() {
                faces.push(WeirFace {
                    face,
                    cells,
                    first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
                    span,
                    points: points
                        .each_ref()
                        .map(|side| [side[k].clone(), side[k + 1].clone()]),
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
        })
    }

    /// The wet pieces of one face with their flow, and the face's flow from head water to tail
    /// water (negative the other way).
    fn face_flow(&self, face: &WeirFace, water: WeirWater) -> (f32, Vec<OgeeFlow>) {
        let lines = [0, 1].map(|side| face.half_lines(side, water));
        let mut total = 0.0_f32;
        let mut wet = Vec::new();
        for piece in &face.pieces {
            let half = usize::from(piece.stations[0] >= face.middle());
            let [head, tail] = lines.map(|line| line[half]);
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
            if let Some(flow) = ogee_piece(
                piece.stations,
                piece.elevations,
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

/// The mesh faces at each face point of the connection that lead from the cell before it to the
/// cell after it on one side, round the point and not across the connection. None at the two ends
/// of the connection, or where no such way exists.
fn point_faces(area: &FlowArea, layout: &SameMeshLayout, cells: &[usize]) -> Vec<Vec<PointFace>> {
    let mesh = &area.mesh;
    (0..layout.face_points.len())
        .map(|j| {
            let mut way = Vec::new();
            if j == 0 || j == cells.len() {
                return way;
            }
            let point = layout.face_points[j];
            let mut around: Vec<usize> = (0..mesh.faces.len())
                .filter(|face| {
                    mesh.faces[*face].points.contains(&point) && !layout.faces.contains(face)
                })
                .collect();
            let mut cell = cells[j - 1];
            while cell != cells[j] {
                let Some(next) = around
                    .iter()
                    .position(|&face| mesh.faces[face].cells.contains(&cell))
                else {
                    return Vec::new();
                };
                let face = &mesh.faces[around.swap_remove(next)];
                way.push(PointFace {
                    cells: face.cells,
                    invert: f64::from(face.minimum_elevation),
                });
                cell = face.cells[usize::from(face.cells[0] == cell)];
                if !mesh.is_physical_cell(cell) {
                    return Vec::new();
                }
            }
            way
        })
        .collect()
}

/// The crest pieces over one face's station span `[start, end]` of the prepared profile, raised
/// to `floor` where they lie below it and cut at the middle of the span, where the water line
/// bends. A piece with an unset end has no crest.
fn face_pieces(profile: &[[f32; 2]], [start, end]: [f32; 2], floor: f32) -> Vec<Piece> {
    let mut pieces: Vec<Piece> = Vec::new();
    let middle = (start + end) * 0.5;
    let mut push = |piece: Piece| {
        let ([x0, x1], [z0, z1]) = (piece.stations, piece.elevations);
        if x0 < middle && middle < x1 {
            let z = z0 + (z1 - z0) * ((middle - x0) / (x1 - x0));
            for (stations, elevations) in [([x0, middle], [z0, z]), ([middle, x1], [z, z1])] {
                pieces.push(Piece {
                    stations,
                    elevations,
                });
            }
        } else {
            pieces.push(piece);
        }
    };
    for pair in profile.windows(2) {
        let ([x0, z0], [x1, z1]) = (pair[0], pair[1]);
        if x0 < start || x1 > end || x1 <= x0 || z0 >= UNSET_CREST || z1 >= UNSET_CREST {
            continue;
        }
        if (z0 - floor) * (z1 - floor) < 0.0 {
            // The piece crosses the floor: split it there.
            let x = x0 + (x1 - x0) * ((floor - z0) / (z1 - z0));
            for (stations, elevations) in [([x0, x], [z0, floor]), ([x, x1], [floor, z1])] {
                push(Piece {
                    stations,
                    elevations: elevations.map(|z| z.max(floor)),
                });
            }
        } else {
            push(Piece {
                stations: [x0, x1],
                elevations: [z0.max(floor), z1.max(floor)],
            });
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::{EquationOverflow, Piece, PointFace, WeirFace, WeirWater, face_pieces};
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
                points: Default::default(),
                pieces: face_pieces(profile, [0.0, length], 0.0),
            }],
            coefficient: 3.0,
            submergence_exponent: 1.0,
        }
    }

    fn level(crest: f32, first_cell_is_headwater: bool) -> EquationOverflow {
        weir(&[[0.0, crest], [4.0, crest]], 4.0, first_cell_is_headwater)
    }

    /// Beds 100 and 100.5 ft, lowered out of the way.
    fn low_beds() -> CellBeds {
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
                vec![PointFace {
                    cells: [cell; 2],
                    invert: 645.0,
                }]
            };
            let mut weir = weir(&[[0.0, 1.0]; 2], 1.0, true);
            weir.coefficient = 2.6;
            weir.faces[0].span = span;
            weir.faces[0].pieces = face_pieces(&crest, span, 0.0);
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
            elevations,
        };
        let profile = [[0.0, 100.0], [5.0, 100.0], [10.0, 100.0], [20.0, 104.0]];
        assert_eq!(
            face_pieces(&profile, [0.0, 20.0], 99.0),
            [
                piece([0.0, 5.0], [100.0; 2]),
                piece([5.0, 10.0], [100.0; 2]),
                piece([10.0, 20.0], [100.0, 104.0]),
            ]
        );
        assert_eq!(
            face_pieces(&profile, [0.0, 20.0], 102.0),
            [
                piece([0.0, 5.0], [102.0; 2]),
                piece([5.0, 10.0], [102.0; 2]),
                piece([10.0, 15.0], [102.0; 2]),
                piece([15.0, 20.0], [102.0, 104.0]),
            ]
        );
        assert_eq!(
            face_pieces(&[[0.0, 1.0], [8.0, 3.0]], [0.0, 8.0], 0.0),
            [piece([0.0, 4.0], [1.0, 2.0]), piece([4.0, 8.0], [2.0, 3.0])]
        );
        assert!(face_pieces(&[[0.0, 1.0e38], [5.0, 1.0e38]], [0.0, 5.0], 0.0).is_empty());
        assert!(face_pieces(&profile, [5.0, 5.0], 0.0).is_empty());
    }
}
