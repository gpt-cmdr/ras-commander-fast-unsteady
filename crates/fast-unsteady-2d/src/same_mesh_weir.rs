//! Weir-equation overflow of a same-mesh SA/2D connection (`Use 2D for Overflow = 0`).
//!
//! Each connection face carries the broad-crested weir flow over its own stretch of the printed
//! crest profile, between the water surfaces of its headwater and tailwater cells, in place of
//! the face's own flux. The crest is taken piece by piece between profile points: over a level
//! piece the flow is `C L H^1.5`; over a sloping piece it is the exact integral of `C h^1.5` over
//! the wet part, `0.4 C L (H_low^2.5 - H_high^2.5) / (z_high - z_low)`. Each piece is reduced by
//! the broad-crested submergence curve at the mean crest of its wet part, raised to the plan's
//! 1D-2D weir submergence decay exponent, and the flow runs from the higher water surface to the
//! lower. A crest below the higher of the face's two cell beds is taken at that bed, so a dry
//! cell passes no water.
//!
//! The `Weir Variables` row follows the two-mesh connection's rule (`mesh_connection`): the wet
//! extent, width and area of every wetted piece, the largest head over the higher of crest and
//! tailwater, the mean depth and the flow-weighted submergence.

pub(crate) mod dw;
mod lines;
pub(crate) use dw::WeirWater;

use crate::dw::{Transfer, TransferMode};
use crate::geometry::FlowArea;
use crate::same_mesh_layout::SameMeshLayout;
use crate::same_mesh_link::{UNSET_CREST, prepare_crest};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_fd1d::weir_submergence::broad_crest_factor;
use lines::{FlowAreaBeds, LinedPiece, WaterLines};

/// One straight piece of crest: its two stations and elevations.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Piece {
    stations: [f32; 2],
    elevations: [f32; 2],
}

/// The wet part of a piece at one pair of water surfaces.
#[derive(Debug, Clone, Copy)]
struct Wet {
    stations: [f32; 2],
    sill: [f32; 2],
    flow: f32,
    /// Lower water over higher water above the mean crest of the wet part, 0 to 1.
    ratio: f32,
}

/// One connection face and the crest over it.
#[derive(Debug, Clone)]
struct WeirFace {
    face: usize,
    /// Its place along the connection.
    interval: usize,
    cells: [usize; 2],
    first_cell_is_headwater: bool,
    pieces: Vec<Piece>,
}

#[derive(Debug, Clone)]
pub(crate) struct EquationOverflow {
    faces: Vec<WeirFace>,
    coefficient: f32,
    submergence_exponent: f32,
    /// The sloping water lines of SWE-ELM; `None` takes the level of each cell.
    lines: Option<(WaterLines, FlowAreaBeds)>,
}

/// Keep each engine's sampling clock when constructing its sloping water lines.
#[derive(Debug, Clone)]
pub(crate) enum Overflow {
    Dw(dw::EquationOverflow),
    Swe(Box<EquationOverflow>),
}

impl Overflow {
    pub(crate) fn read(
        bundle: &Bundle,
        area: &FlowArea,
        layout: &SameMeshLayout,
    ) -> Result<Self, String> {
        fn is_swe(bundle: &Bundle) -> bool {
            use fast_unsteady_bundle::hdf::Value;
            match bundle.summary.plan_parameters.get("2D Equation Set") {
                Some(Value::Texts(sets)) => sets.iter().all(|set| set == "SWE-ELM"),
                Some(value) => value.as_text() == Some("SWE-ELM"),
                None => false,
            }
        }
        if is_swe(bundle) {
            let mut weir = EquationOverflow::read(bundle, area, layout)?;
            weir.follow_water_lines(area, layout);
            Ok(Self::Swe(Box::new(weir)))
        } else {
            dw::EquationOverflow::read(bundle, area, layout).map(Self::Dw)
        }
    }
    pub(crate) fn as_swe(&self) -> Option<&EquationOverflow> {
        match self {
            Self::Swe(w) => Some(w),
            Self::Dw(_) => None,
        }
    }
    pub(crate) fn faces(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        match self {
            Self::Swe(w) => Box::new(w.faces()),
            Self::Dw(w) => Box::new(w.faces()),
        }
    }
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn cells(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        match self {
            Self::Swe(w) => Box::new(w.cells()),
            Self::Dw(w) => Box::new(w.cells()),
        }
    }
    pub(crate) fn face_count(&self) -> usize {
        match self {
            Self::Swe(w) => w.face_count(),
            Self::Dw(w) => w.face_count(),
        }
    }
    pub(crate) fn transfers(&self, water: WeirWater) -> Vec<Transfer> {
        match self {
            Self::Swe(w) => w.transfers(water.stage),
            Self::Dw(w) => w.transfers(water),
        }
    }
    pub(crate) fn velocity_sections(&self, water: WeirWater) -> Vec<(usize, f64)> {
        match self {
            Self::Swe(w) => w.velocity_sections(water.stage),
            Self::Dw(w) => w.velocity_sections(water),
        }
    }
    /// The weir of a diffusion-wave mesh.
    pub(crate) fn as_dw(&self) -> Option<&dw::EquationOverflow> {
        match self {
            Self::Swe(_) => None,
            Self::Dw(w) => Some(w),
        }
    }
    pub(crate) fn sample(&self, water: WeirWater, discharge: f32) -> [f32; 9] {
        match self {
            Self::Swe(w) => w.sample(water.stage, discharge),
            Self::Dw(w) => w.sample(water, discharge),
        }
    }
}

impl EquationOverflow {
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
                    interval: k,
                    cells,
                    first_cell_is_headwater: area.mesh.faces[face].cells[0] == cells[0],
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
            lines: None,
        })
    }

    /// Take the water surfaces along the crest from sloping lines, as SWE-ELM does (`lines`).
    pub(crate) fn follow_water_lines(&mut self, area: &FlowArea, layout: &SameMeshLayout) {
        let stations = prepare_crest(&layout.crest, &layout.stations).stations;
        let crest = self
            .faces
            .iter()
            .map(|face| (face.interval, face.pieces.as_slice()));
        let lines = WaterLines::new(area, layout, &stations, crest);
        let beds = FlowAreaBeds::of(area, &lines);
        self.lines = Some((lines, beds));
    }

    /// The wetted pieces between the water lines at `stage`; `None` without lines.
    fn lined(&self, stage: &[f64]) -> Option<Vec<LinedPiece>> {
        let (lines, beds) = self.lines.as_ref()?;
        Some(lines.wet(beds, stage, self.coefficient, self.submergence_exponent))
    }

    /// The flow of one piece at the higher and lower water surface, with its wet part.
    fn piece(&self, piece: &Piece, high: f32, low: f32) -> Option<Wet> {
        let [x0, x1] = piece.stations;
        let [z0, z1] = piece.elevations;
        let reduce = |ratio: f32| {
            crate::native_pow::pow32(broad_crest_factor(ratio), self.submergence_exponent)
        };
        if z0 == z1 {
            let head = high - z0;
            if head <= 0.0 {
                return None;
            }
            let ratio = (low - z0).max(0.0) / head;
            let flow = ((self.coefficient * (x1 - x0)) * crate::native_pow::pow32(head, 1.5))
                * reduce(ratio);
            return Some(Wet {
                stations: piece.stations,
                sill: piece.elevations,
                flow,
                ratio,
            });
        }
        let (bottom, top) = (z0.min(z1), z0.max(z1));
        let deepest = high - bottom;
        if deepest <= 0.0 {
            return None;
        }
        let shallowest = (high - top).max(0.0);
        // The wet part ends where the crest reaches the water surface.
        let (stations, sill) = if shallowest > 0.0 {
            (piece.stations, piece.elevations)
        } else {
            let edge = x0 + (x1 - x0) * ((high - z0) / (z1 - z0));
            if z0 < z1 {
                ([x0, edge], [z0, high])
            } else {
                ([edge, x1], [high, z1])
            }
        };
        let crest = (sill[0] + sill[1]) * 0.5;
        let ratio = ((low - crest) / (high - crest)).clamp(0.0, 1.0);
        let free = (0.4 * self.coefficient * (x1 - x0))
            * (crate::native_pow::pow32(deepest, 2.5) - crate::native_pow::pow32(shallowest, 2.5))
            / (top - bottom);
        Some(Wet {
            stations,
            sill,
            flow: free * reduce(ratio),
            ratio,
        })
    }

    /// The wet pieces of one face at `[head, tail]`, and the face's flow from head water to
    /// tail water (negative the other way).
    fn face_flow(&self, face: &WeirFace, [head, tail]: [f32; 2]) -> (f32, Vec<Wet>) {
        if head == tail {
            return (0.0, Vec::new());
        }
        let (high, low) = (head.max(tail), head.min(tail));
        let wet: Vec<Wet> = face
            .pieces
            .iter()
            .filter_map(|piece| self.piece(piece, high, low))
            .collect();
        let total = wet.iter().fold(0.0_f32, |sum, w| sum + w.flow);
        (if head < tail { -total } else { total }, wet)
    }

    fn levels(face: &WeirFace, stage: &[f64]) -> [f32; 2] {
        face.cells.map(|cell| stage[cell] as f32)
    }

    /// The connection's weir flow on the first row of a culvert connection with mesh overflow.
    #[cfg(test)]
    pub(crate) fn culvert_start_flow(&self, hour: f32, stage: &[f64]) -> Option<f32> {
        (hour == 0.0).then(|| {
            self.faces.iter().fold(0.0_f32, |sum, face| {
                sum + self.face_flow(face, Self::levels(face, stage)).0
            })
        })
    }

    /// A level 4 ft crest with coefficient 3 over face 0, between cells 0 and 1.
    #[cfg(test)]
    pub(crate) fn level(crest: f32, exponent: f32, first_cell_is_headwater: bool) -> Self {
        Self {
            faces: vec![WeirFace {
                face: 0,
                interval: 0,
                cells: [0, 1],
                first_cell_is_headwater,
                pieces: vec![Piece {
                    stations: [0.0, 4.0],
                    elevations: [crest; 2],
                }],
            }],
            coefficient: 3.0,
            submergence_exponent: exponent,
            lines: None,
        }
    }

    /// The mesh faces whose flux the weir equation replaces.
    pub(crate) fn faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().map(|face| face.face)
    }

    /// The cells whose stages the weir equation reads.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn cells(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().flat_map(|face| face.cells)
    }

    /// One transfer per face that has a crest, in face order, also when it carries no flow.
    pub(crate) fn transfers(&self, stage: &[f64]) -> Vec<Transfer> {
        let lined = self.lined(stage);
        self.faces
            .iter()
            .map(|face| {
                let flow = match &lined {
                    Some(pieces) => pieces
                        .iter()
                        .filter(|piece| piece.interval == face.interval)
                        .fold(0.0_f32, |sum, piece| sum + piece.discharge),
                    None => self.face_flow(face, Self::levels(face, stage)).0,
                };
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

    /// The flow area over each face at `stage`, in face order.
    pub(crate) fn velocity_sections(&self, stage: &[f64]) -> Vec<(usize, f64)> {
        if let Some(pieces) = self.lined(stage) {
            return self
                .faces
                .iter()
                .map(|face| {
                    let area = pieces
                        .iter()
                        .filter(|piece| piece.interval == face.interval)
                        .fold(0.0_f32, |sum, piece| sum + lined_area(piece));
                    (face.face, f64::from(area))
                })
                .collect();
        }
        self.faces
            .iter()
            .map(|face| {
                let [head, tail] = Self::levels(face, stage);
                let high = head.max(tail);
                let area = face.pieces.iter().fold(0.0_f32, |sum, piece| {
                    let [x0, x1] = piece.stations;
                    let [z0, z1] = piece.elevations;
                    if z0 == z1 {
                        return sum + (x1 - x0) * (high - z0).max(0.0);
                    }
                    let (bottom, top) = (z0.min(z1), z0.max(z1));
                    let [deep, shallow] = [(high - bottom).max(0.0), (high - top).max(0.0)];
                    sum + 0.5 * (x1 - x0) * (deep * deep - shallow * shallow) / (top - bottom)
                });
                (face.face, f64::from(area))
            })
            .collect()
    }

    /// The `Weir Variables` row at `stage` for the weir flow `discharge` the step took.
    pub(crate) fn sample(&self, stage: &[f64], discharge: f32) -> [f32; 9] {
        if let Some(pieces) = self.lined(stage) {
            return self.lined_sample(&pieces, discharge);
        }
        let mut wet = Vec::new();
        let mut tails = Vec::new();
        for face in &self.faces {
            let [head, tail] = Self::levels(face, stage);
            let (_, pieces) = self.face_flow(face, [head, tail]);
            for piece in pieces {
                wet.push(piece);
                tails.push([head.max(tail), head.min(tail)]);
            }
        }
        if discharge == 0.0 || wet.is_empty() {
            return crate::coupling::dry_weir_variables(
                discharge,
                fast_unsteady_bundle::ruleset::RuleSet::Hecras70,
            );
        }
        if let ([piece], [[high, low]]) = (wet.as_slice(), tails.as_slice())
            && piece.sill[0] == piece.sill[1]
        {
            // One level piece: its own head and submergence.
            let crest = piece.sill[0];
            let [high, low] = [high - crest, (low - crest).max(0.0)];
            let [start, end] = piece.stations;
            let width = end - start;
            return [
                discharge,
                start,
                end,
                width,
                high - low,
                high,
                width * high,
                self.coefficient,
                low / high,
            ];
        }
        let mut width = 0.0_f32;
        let mut area = 0.0_f32;
        let mut depth = 0.0_f32;
        let mut flow = 0.0_f32;
        let mut submerged = 0.0_f32;
        let [mut start, mut end] = [f32::INFINITY, f32::NEG_INFINITY];
        for (piece, &[high, low]) in wet.iter().zip(&tails) {
            let length = piece.stations[1] - piece.stations[0];
            width += length;
            area += length * (((high - piece.sill[0]) + (high - piece.sill[1])) * 0.5);
            for sill in piece.sill {
                depth = depth.max(high - sill.max(low));
            }
            start = start.min(piece.stations[0]);
            end = end.max(piece.stations[1]);
            flow += piece.flow;
            submerged += piece.flow * piece.ratio;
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

impl EquationOverflow {
    /// [`Self::sample`] between sloping water lines, by the two-mesh connection's rule.
    fn lined_sample(&self, pieces: &[LinedPiece], discharge: f32) -> [f32; 9] {
        if discharge == 0.0 || pieces.is_empty() {
            return crate::coupling::dry_weir_variables(
                discharge,
                fast_unsteady_bundle::ruleset::RuleSet::Hecras70,
            );
        }
        let [mut width, mut area, mut depth, mut flow, mut submerged] = [0.0_f32; 5];
        let [mut start, mut end] = [f32::INFINITY, f32::NEG_INFINITY];
        for piece in pieces {
            let wet = &piece.wet;
            width += wet.stations[1] - wet.stations[0];
            area += lined_area(piece);
            for k in 0..2 {
                depth = depth.max(wet.water[k] - wet.sill[k].max(wet.tail[k]));
            }
            start = start.min(wet.stations[0]);
            end = end.max(wet.stations[1]);
            flow += wet.discharge;
            submerged += wet.discharge * wet.submergence;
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

/// The flow area of a wetted piece, from its two end heads.
fn lined_area(piece: &LinedPiece) -> f32 {
    let wet = &piece.wet;
    (wet.stations[1] - wet.stations[0])
        * (((wet.water[0] - wet.sill[0]) + (wet.water[1] - wet.sill[1])) * 0.5).max(0.0)
}

/// The crest pieces over one face's station span `[start, end]` of the prepared profile, raised
/// to `floor` where they lie below it, with consecutive level pieces at one elevation joined.
/// A piece with an unset end has no crest.
fn face_pieces(profile: &[[f32; 2]], [start, end]: [f32; 2], floor: f32) -> Vec<Piece> {
    let mut pieces: Vec<Piece> = Vec::new();
    let mut push = |piece: Piece| {
        if let Some(last) = pieces.last_mut()
            && last.elevations[0] == last.elevations[1]
            && piece.elevations[0] == piece.elevations[1]
            && last.elevations[1] == piece.elevations[0]
            && last.stations[1] == piece.stations[0]
        {
            last.stations[1] = piece.stations[1];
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
    use super::{EquationOverflow, Piece, WeirFace, face_pieces};

    #[test]
    fn the_culvert_start_row_has_signed_weir_flow() {
        let weir = EquationOverflow::level(100.0, 3.0, false);
        assert_eq!(weir.culvert_start_flow(0.0, &[104.0, 100.0]), Some(96.0));
        assert_eq!(weir.culvert_start_flow(0.0, &[100.0, 104.0]), Some(-96.0));
        assert_eq!(weir.culvert_start_flow(0.0, &[100.0, 100.0]), Some(0.0));
        assert_eq!(weir.culvert_start_flow(0.01, &[104.0, 100.0]), None);
    }

    #[test]
    fn a_level_crest_uses_the_submergence_chart_in_either_direction() {
        let mut weir = EquationOverflow::level(0.0, 1.0, true);
        let flow =
            |weir: &EquationOverflow, levels: [f32; 2]| weir.face_flow(&weir.faces[0], levels).0;
        let free = flow(&weir, [4.0, 0.0]);
        assert_eq!(free, 96.0);
        assert_eq!(flow(&weir, [4.0, 3.6]), free * 0.93);
        assert_eq!(flow(&weir, [3.6, 4.0]), -free * 0.93);
        assert_eq!(flow(&weir, [4.0, 4.0]), 0.0);
        assert_eq!(flow(&weir, [0.0, -1.0]), 0.0);
        weir.submergence_exponent = 3.0;
        let drowned = flow(&weir, [4.0, 3.6]);
        assert!((drowned - free * 0.93_f32.powi(3)).abs() < 0.00001);
    }

    /// A sloping piece carries the integral of `C h^1.5` over its wet part: a 10 ft piece rising
    /// 2 ft under water 1 ft above its low end is wet over 5 ft and carries
    /// `0.4 C 10 (1^2.5 - 0) / 2`.
    #[test]
    fn a_sloping_piece_integrates_the_head_over_its_wet_part() {
        let weir = EquationOverflow {
            faces: vec![WeirFace {
                face: 0,
                interval: 0,
                cells: [0, 1],
                first_cell_is_headwater: true,
                pieces: vec![Piece {
                    stations: [0.0, 10.0],
                    elevations: [100.0, 102.0],
                }],
            }],
            coefficient: 3.0,
            submergence_exponent: 1.0,
            lines: None,
        };
        let (flow, wet) = weir.face_flow(&weir.faces[0], [101.0, 90.0]);
        assert!((flow - 0.4 * 3.0 * 10.0 / 2.0).abs() < 1e-5, "{flow}");
        assert_eq!(wet[0].stations, [0.0, 5.0]);
        assert_eq!(wet[0].sill, [100.0, 101.0]);
        let [(_, area)] = weir.velocity_sections(&[101.0, 90.0])[..] else {
            panic!("one face");
        };
        assert!((area - 2.5).abs() < 1e-6, "{area}");
        let row = weir.sample(&[101.0, 90.0], flow);
        assert_eq!(row[1..5], [0.0, 5.0, 5.0, 1.0]);
        assert_eq!(row[6], 2.5);
        assert_eq!(row[8], 0.0);
    }

    #[test]
    fn face_pieces_join_level_runs_and_raise_the_crest_to_the_cell_beds() {
        let profile = [[0.0, 100.0], [5.0, 100.0], [10.0, 100.0], [20.0, 104.0]];
        assert_eq!(
            face_pieces(&profile, [0.0, 20.0], 99.0),
            [
                Piece {
                    stations: [0.0, 10.0],
                    elevations: [100.0; 2]
                },
                Piece {
                    stations: [10.0, 20.0],
                    elevations: [100.0, 104.0]
                },
            ]
        );
        let raised = face_pieces(&profile, [0.0, 20.0], 102.0);
        assert_eq!(
            raised,
            [
                Piece {
                    stations: [0.0, 15.0],
                    elevations: [102.0; 2]
                },
                Piece {
                    stations: [15.0, 20.0],
                    elevations: [102.0, 104.0]
                },
            ]
        );
        assert!(face_pieces(&[[0.0, 1.0e38], [5.0, 1.0e38]], [0.0, 5.0], 0.0).is_empty());
        assert!(face_pieces(&profile, [5.0, 5.0], 0.0).is_empty());
    }
}
