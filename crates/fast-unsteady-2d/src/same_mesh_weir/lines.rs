//! The sloping water lines of a same-mesh weir equation under SWE-ELM.
//!
//! HEC-RAS 7.0.2 does not take one level per cell along the crest. On derived BaldEagle Sayers
//! Dam under SWE-ELM the head that its flow and velocity of a crest face imply lies 0.015 to
//! 0.028 ft above the head-water cell on the faces beside the end of the notch and at it in the
//! middle; the line through the cell stage at the middle of a face and the mesh's water surface
//! at its two face points gives the section of those faces to 0.04% in the median, the level of
//! the cell to 0.22%. These are the water lines of a two-mesh crest and of an SWE-ELM breach
//! (`mesh_connection`), so the crest pieces, their discharge and the `Weir Variables` row are
//! theirs too, with the broad-crested law.

use super::Piece;
use crate::geometry::FlowArea;
use crate::mesh_connection::{BroadPiece, ConnectionSide, MeshConnection, broad_crested_piece};
use crate::same_mesh_layout::SameMeshLayout;

/// One crest piece within one half of a face interval.
#[derive(Debug, Clone, Copy)]
struct HalfPiece {
    /// The face interval and its half, 0 or 1.
    interval: usize,
    half: usize,
    piece: Piece,
}

/// Head-water and tail-water side of the connection and the crest cut at every face middle.
#[derive(Debug, Clone)]
pub(super) struct WaterLines {
    sides: [ConnectionSide; 2],
    pieces: Vec<HalfPiece>,
}

/// One wetted piece at the present water lines.
#[derive(Debug, Clone, Copy)]
pub(super) struct LinedPiece {
    pub(super) interval: usize,
    /// Positive from head water to tail water.
    pub(super) discharge: f32,
    pub(super) wet: BroadPiece,
}

impl WaterLines {
    /// `stations` are the face-point stations and `faces` the crest pieces of each interval that
    /// has any.
    pub(super) fn new<'a>(
        area: &FlowArea,
        layout: &SameMeshLayout,
        stations: &[f32],
        faces: impl Iterator<Item = (usize, &'a [Piece])>,
    ) -> Self {
        let sides = [&layout.headwater_cells, &layout.tailwater_cells]
            .map(|cells| side(area, layout, stations, cells));
        let mut pieces = Vec::new();
        for (interval, crest) in faces {
            let middle = (stations[interval] + stations[interval + 1]) * 0.5;
            for piece in crest {
                let [x0, x1] = piece.stations;
                if x0 < middle && middle < x1 {
                    let [z0, z1] = piece.elevations;
                    let z = if z0 == z1 {
                        z0
                    } else {
                        z0 + ((z1 - z0) * (middle - x0)) / (x1 - x0)
                    };
                    for (half, stations, elevations) in
                        [(0, [x0, middle], [z0, z]), (1, [middle, x1], [z, z1])]
                    {
                        pieces.push(HalfPiece {
                            interval,
                            half,
                            piece: Piece {
                                stations,
                                elevations,
                            },
                        });
                    }
                } else {
                    pieces.push(HalfPiece {
                        interval,
                        half: usize::from(x0 >= middle),
                        piece: *piece,
                    });
                }
            }
        }
        Self { sides, pieces }
    }

    /// Every wetted crest piece at the cell stages `stage`, in station order.
    pub(super) fn wet(
        &self,
        area: &FlowAreaBeds,
        stage: &[f64],
        coefficient: f32,
        decay: f32,
    ) -> Vec<LinedPiece> {
        let face_stage = |face: usize| area.face_stage(face, stage);
        let [head, tail] = self
            .sides
            .each_ref()
            .map(|side| MeshConnection::sweep_half_lines(side, stage, &face_stage));
        self.pieces
            .iter()
            .filter_map(|part| {
                let Piece {
                    stations,
                    elevations,
                } = part.piece;
                let lines = [&head, &tail].map(|lines| lines[part.interval][part.half]);
                let mean = |[a, b]: [f32; 2]| ((a * stations[0] + b) + (a * stations[1] + b)) * 0.5;
                let reverse = mean(lines[1]) > mean(lines[0]);
                let (high, low) = if reverse {
                    (lines[1], lines[0])
                } else {
                    (lines[0], lines[1])
                };
                let wet = broad_crested_piece(stations, elevations, coefficient, decay, high, low)?;
                Some(LinedPiece {
                    interval: part.interval,
                    discharge: if reverse {
                        -wet.discharge
                    } else {
                        wet.discharge
                    },
                    wet,
                })
            })
            .collect()
    }
}

/// The inverts that the water surface of an interior face needs.
#[derive(Debug, Clone)]
pub(super) struct FlowAreaBeds {
    /// Per point face: its cells, their beds and the face's own invert.
    faces: std::collections::BTreeMap<usize, ([usize; 2], [f64; 2], f64)>,
}

impl FlowAreaBeds {
    pub(super) fn of(area: &FlowArea, lines: &WaterLines) -> Self {
        let mesh = &area.mesh;
        let faces = lines
            .sides
            .iter()
            .flat_map(|side| side.point_faces.iter().copied().flatten())
            .map(|face| {
                let cells = mesh.faces[face].cells;
                let beds = cells.map(|cell| f64::from(mesh.cells[cell].minimum_elevation));
                let invert = f64::from(mesh.faces[face].minimum_elevation);
                (face, (cells, beds, invert))
            })
            .collect();
        Self { faces }
    }

    fn face_stage(&self, face: usize, stage: &[f64]) -> f64 {
        let (cells, beds, invert) = self.faces[&face];
        crate::forcing::swe_interior_face_stage(cells.map(|cell| stage[cell]), beds, invert)
    }
}

/// One side of the connection. The stage of an inner face point is that of the mesh face its two
/// neighbour cells share there; a map end, and a point without such a face, takes the stage of its
/// own cell.
fn side(
    area: &FlowArea,
    layout: &SameMeshLayout,
    stations: &[f32],
    cells: &[usize],
) -> ConnectionSide {
    let mesh = &area.mesh;
    let points = &layout.face_points;
    let bed = |cell: usize| mesh.cells[cell].minimum_elevation;
    let point_faces: Vec<Option<usize>> = (0..points.len())
        .map(|j| {
            if j == 0 || j + 1 == points.len() {
                return None;
            }
            let pair = [cells[j - 1], cells[j]];
            mesh.cell_faces[mesh.cells[pair[0]].faces.clone()]
                .iter()
                .map(|oriented| oriented.face)
                .find(|&face| {
                    let shared = &mesh.faces[face];
                    pair[0] != pair[1]
                        && shared.cells.contains(&pair[1])
                        && shared.points.contains(&points[j])
                })
        })
        .collect();
    let of_face = |face: &Option<usize>| face.map(|face| &mesh.faces[face]);
    ConnectionSide {
        area: layout.area,
        face_points: points.clone(),
        stations: stations.to_vec(),
        faces: layout.faces.clone(),
        cells: cells.to_vec(),
        cell_inverts: cells.iter().map(|&cell| bed(cell)).collect(),
        point_face_cells: point_faces
            .iter()
            .map(|face| of_face(face).map_or(Vec::new(), |face| face.cells.to_vec()))
            .collect(),
        point_face_inverts: point_faces
            .iter()
            .map(|face| of_face(face).map_or(f32::INFINITY, |face| face.minimum_elevation))
            .collect(),
        point_face_cell_inverts: point_faces
            .iter()
            .map(|face| of_face(face).map_or(Vec::new(), |face| face.cells.map(bed).to_vec()))
            .collect(),
        point_faces,
    }
}

#[cfg(test)]
mod tests {
    use super::{FlowAreaBeds, HalfPiece, WaterLines};
    use crate::mesh_connection::ConnectionSide;
    use crate::same_mesh_weir::Piece;
    use std::collections::BTreeMap;

    /// Two 10 ft faces of a level crest at 100 ft: head-water cells 0 and 1, which share mesh face
    /// 7 at the middle face point, and tail-water cells 2 and 3 without a shared face.
    fn weir() -> (WaterLines, FlowAreaBeds) {
        let side = |cells: [usize; 2], shared: Option<usize>| ConnectionSide {
            area: 0,
            face_points: vec![0, 1, 2],
            stations: vec![0.0, 10.0, 20.0],
            faces: vec![0, 1],
            cells: cells.to_vec(),
            cell_inverts: vec![90.0; 2],
            point_faces: vec![None, shared, None],
            point_face_cells: vec![Vec::new(); 3],
            point_face_inverts: vec![90.0; 3],
            point_face_cell_inverts: vec![Vec::new(); 3],
        };
        let half = |interval: usize, half: usize| {
            let x0 = 10.0 * interval as f32 + 5.0 * half as f32;
            HalfPiece {
                interval,
                half,
                piece: Piece {
                    stations: [x0, x0 + 5.0],
                    elevations: [100.0; 2],
                },
            }
        };
        let lines = WaterLines {
            sides: [side([0, 1], Some(7)), side([2, 3], None)],
            pieces: vec![half(0, 0), half(0, 1), half(1, 0), half(1, 1)],
        };
        let faces = BTreeMap::from([(7, ([0, 1], [90.0; 2], 90.0))]);
        (lines, FlowAreaBeds { faces })
    }

    /// With one level on either side every line is level: the broad-crested flow over the length.
    #[test]
    fn level_water_gives_the_level_weir() {
        let (lines, beds) = weir();
        let wet = lines.wet(&beds, &[104.0, 104.0, 95.0, 95.0], 3.0, 1.0);
        let total: f32 = wet.iter().map(|piece| piece.discharge).sum();
        assert_eq!(wet.len(), 4);
        assert!((total - 3.0 * 20.0 * 8.0).abs() < 1e-3, "{total}");
        assert!(wet.iter().all(|piece| piece.wet.submergence == 0.0));
        // The same levels the other way round flow back.
        let back = lines.wet(&beds, &[95.0, 95.0, 104.0, 104.0], 3.0, 1.0);
        let back: f32 = back.iter().map(|piece| piece.discharge).sum();
        assert_eq!(back, -total);
    }

    /// Cells at 104 and 102 ft share a face at 104 ft (the higher cell's stage): the second
    /// interval's water falls from 104 at the face point to 102 at its middle, and is level after it.
    #[test]
    fn the_water_slopes_between_the_face_point_and_the_middle() {
        let (lines, beds) = weir();
        let wet = lines.wet(&beds, &[104.0, 102.0, 95.0, 95.0], 3.0, 1.0);
        let heads: Vec<[f32; 2]> = wet
            .iter()
            .map(|piece| [0, 1].map(|k| piece.wet.water[k] - piece.wet.sill[k]))
            .collect();
        assert_eq!(heads, [[4.0, 4.0], [4.0, 4.0], [4.0, 2.0], [2.0, 2.0]]);
        // The integral of C h^1.5 over the falling half.
        let expected = 0.4 * 3.0 * 5.0 * (4.0_f32.powf(2.5) - 2.0_f32.powf(2.5)) / 2.0;
        assert!((wet[2].discharge - expected).abs() < 1e-3);
        assert!(wet.iter().map(|piece| piece.interval).eq([0, 0, 1, 1]));
    }
}
