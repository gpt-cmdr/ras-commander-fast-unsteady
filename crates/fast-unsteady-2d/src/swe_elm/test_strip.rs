//! A small walled strip of SWE-ELM cells for unit tests.

use super::step::SweElm;
use crate::boundary::BoundaryLine;
use crate::geometry::FlowArea;
use crate::htab::{FaceMemo, HydraulicTables, Tables};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_h5::build::{attr_f32, i32_dataset};
use fast_unsteady_h5::{File, write_new};
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) const CELLS: usize = 6;
const SIDE: f64 = 10.0;
/// Faces: `CELLS - 1` interior ones from low to high x, then bottom, top, west and east.
pub(crate) const FACES: usize = 3 * CELLS + 1;
pub(crate) const WEST: usize = FACES - 2;
pub(crate) const EAST: usize = FACES - 1;

fn ghost(face: usize) -> usize {
    CELLS + face - (CELLS - 1)
}

/// A walled strip of ten-foot square cells at bed zero.
pub(crate) fn strip() -> FlowArea {
    let mut cells: Vec<Cell> = (0..CELLS)
        .map(|i| Cell {
            center: [SIDE * (i as f64 + 0.5), 0.5 * SIDE],
            minimum_elevation: 0.0,
            surface_area: 100.0,
            faces: 4 * i..4 * i + 4,
        })
        .collect();
    cells.extend((CELLS - 1..FACES).map(|_| Cell {
        center: [0.0, 0.0],
        minimum_elevation: 0.0,
        surface_area: 0.0,
        faces: 4 * CELLS..4 * CELLS,
    }));
    // Points: the bottom row, then the top row.
    let top = |i: usize| CELLS + 1 + i;
    let face = |cells, points, unit_normal| Face {
        cells,
        points,
        unit_normal,
        length: SIDE as f32,
        minimum_elevation: 0.0,
    };
    let mut faces: Vec<Face> = (1..CELLS)
        .map(|i| face([i - 1, i], [i, top(i)], [1.0, 0.0]))
        .collect();
    for i in 0..CELLS {
        faces.push(face([i, ghost(faces.len())], [i, i + 1], [0.0, -1.0]));
    }
    for i in 0..CELLS {
        let points = [top(i + 1), top(i)];
        faces.push(face([i, ghost(faces.len())], points, [0.0, 1.0]));
    }
    faces.push(face([0, ghost(WEST)], [top(0), 0], [-1.0, 0.0]));
    let points = [CELLS, top(CELLS)];
    faces.push(face([CELLS - 1, ghost(EAST)], points, [1.0, 0.0]));
    let ring = (0..CELLS)
        .flat_map(|i| {
            let east = if i + 1 < CELLS { i } else { EAST };
            let (west, inward) = if i > 0 { (i - 1, -1) } else { (WEST, 1) };
            [
                (CELLS - 1 + i, 1),
                (east, 1),
                (2 * CELLS - 1 + i, 1),
                (west, inward),
            ]
        })
        .map(|(face, orientation)| OrientedFace { face, orientation })
        .collect();
    let points = [0.0, SIDE]
        .into_iter()
        .flat_map(|y| (0..=CELLS).map(move |i| [SIDE * i as f64, y]))
        .collect();
    FlowArea::new(
        "Strip".into(),
        Mesh::with_edge_vectors(cells, faces, points, CELLS, ring),
        HydraulicTables {
            cell_volume: Arc::new(Tables::from_owned(
                // The device layout wants a range per cell; a ghost cell's is empty.
                (0..=ghost(EAST))
                    .map(|c| if c < CELLS { 2 * c..2 * c + 2 } else { 0..0 })
                    .collect(),
                [[0.0, 0.0], [10.0, 1000.0]].repeat(CELLS),
            )),
            face_area: Arc::new(Tables::from_owned(
                (0..FACES).map(|f| 2 * f..2 * f + 2).collect(),
                [[0.0, 0.0, 10.0, 0.03], [10.0, 100.0, 10.0, 0.03]].repeat(FACES),
            )),
            face_memo: FaceMemo::default(),
        },
    )
}

/// The plan HDF objects the engine reads beside the area: gravity and the face-point fans,
/// each clockwise from the outside of the mesh.
fn write_plan(name: &str) -> PathBuf {
    let (bottom, top) = (|i: usize| CELLS - 1 + i, |i: usize| 2 * CELLS - 1 + i);
    let mut fans: Vec<(Vec<[usize; 2]>, Vec<usize>)> = Vec::new();
    for i in 0..=CELLS {
        let (mut faces, mut cells) = (Vec::new(), Vec::new());
        if i > 0 {
            faces.push([bottom(i - 1), 0]);
            cells.extend([ghost(bottom(i - 1)), i - 1]);
        } else {
            cells.push(ghost(WEST));
        }
        faces.push(match i {
            0 => [WEST, 0],
            CELLS => [EAST, 1],
            _ => [i - 1, 1],
        });
        if i < CELLS {
            faces.push([bottom(i), 1]);
            cells.extend([i, ghost(bottom(i))]);
        } else {
            cells.push(ghost(EAST));
        }
        fans.push((faces, cells));
    }
    for i in 0..=CELLS {
        let (mut faces, mut cells) = (Vec::new(), Vec::new());
        if i < CELLS {
            faces.push([top(i), 0]);
            cells.extend([ghost(top(i)), i]);
        } else {
            cells.push(ghost(EAST));
        }
        faces.push(match i {
            0 => [WEST, 1],
            CELLS => [EAST, 0],
            _ => [i - 1, 0],
        });
        if i > 0 {
            faces.push([top(i - 1), 1]);
            cells.extend([i - 1, ghost(top(i - 1))]);
        } else {
            cells.push(ghost(WEST));
        }
        fans.push((faces, cells));
    }
    let (mut faces, mut face_info) = (Vec::new(), Vec::new());
    let (mut cells, mut cell_info) = (Vec::new(), Vec::new());
    for (fan, around) in &fans {
        face_info.extend([faces.len() as i32 / 2, fan.len() as i32]);
        for &[face, starts] in fan {
            faces.extend([face as i32, if starts == 1 { 1 } else { -1 }]);
        }
        cell_info.extend([cells.len() as i32, around.len() as i32]);
        cells.extend(around.iter().map(|&cell| cell as i32));
    }
    let points = fans.len() as u64;
    let dataset = |name: &str, shape: &[u64], values: &[i32]| {
        let path = format!("Geometry/2D Flow Areas/Strip/FacePoints {name}");
        i32_dataset(&path, shape, values, vec![])
    };
    let image = File {
        group_attrs: vec![(
            "Plan Data/Plan Parameters".into(),
            vec![attr_f32("Gravity", 32.174)],
        )],
        datasets: vec![
            dataset(
                "Face and Orientation Values",
                &[faces.len() as u64 / 2, 2],
                &faces,
            ),
            dataset("Face and Orientation Info", &[points, 2], &face_info),
            dataset("Cell Index Values", &[cells.len() as u64], &cells),
            dataset("Cell Info", &[points, 2], &cell_info),
            dataset("Is Perimeter", &[points], &vec![1; points as usize]),
        ],
        ..File::default()
    };
    let path = std::env::temp_dir().join(format!("swe-{name}-{}.hdf", std::process::id()));
    write_new(&image, &path).expect("write strip HDF");
    path
}

/// The strip's HDF, removed when the test ends.
pub(crate) struct Plan(PathBuf, pub(crate) H5);

impl Plan {
    pub(crate) fn new(name: &str) -> Self {
        let path = write_plan(name);
        let h5 = H5::open(&path).unwrap();
        Self(path, h5)
    }

    /// An engine whose water stands higher in the west.
    pub(crate) fn engine<'a>(&self, area: &'a FlowArea) -> SweElm<'a> {
        self.engine_with(area, &[])
    }

    pub(crate) fn engine_with<'a>(
        &self,
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
    ) -> SweElm<'a> {
        let stage = (0..CELLS).map(|cell| 3.0 - 0.2 * cell as f64).collect();
        SweElm::new_from(
            &self.1,
            area,
            lines,
            crate::dw::faer_solver(),
            crate::dw::faer_solver(),
            Some((stage, vec![0.0; FACES])),
            false,
        )
        .unwrap()
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
