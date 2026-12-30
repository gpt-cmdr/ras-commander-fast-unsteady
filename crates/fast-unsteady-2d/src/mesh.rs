//! Native-indexed topology common to DW and SWE-ELM.

use std::ops::Range;

#[derive(Debug, Clone)]
pub struct Mesh {
    pub cells: Vec<Cell>,
    pub faces: Vec<Face>,
    pub face_points: Vec<[f64; 2]>,
    pub physical_cell_count: usize,
    /// HEC-RAS 6.6 rules: set for a 6.6 geometry (see `docs/rulesets.md`). Covers the
    /// SWE-ELM rules and the 6.6 volume report.
    pub(crate) legacy_swe: bool,
    /// Cells whose bed a connection crest lowered, each once, with the bed they had before.
    pub(crate) own_beds: Vec<(usize, f32)>,
    pub(crate) cell_faces: Vec<OrientedFace>,
    /// Oriented edge vector of each `cell_faces` entry: end minus start point of the face,
    /// negated when the orientation is negative (the SWE characteristic trace's subtraction).
    pub(crate) cell_edge_vectors: Vec<[f64; 2]>,
}

#[derive(Debug, Clone)]
pub struct Cell {
    pub center: [f64; 2],
    pub minimum_elevation: f32,
    pub surface_area: f32,
    pub(crate) faces: Range<usize>,
}

#[derive(Debug, Clone)]
pub struct Face {
    /// Native negative and positive sides, including ghost cells.
    pub cells: [usize; 2],
    pub points: [usize; 2],
    pub unit_normal: [f32; 2],
    pub length: f32,
    pub minimum_elevation: f32,
}

impl Face {
    /// The solver snaps a nearly axial float32 normal before normalizing it.
    pub(crate) fn solver_normal(&self) -> [f64; 2] {
        const AXIS_TOLERANCE: f64 = 1e-6;
        let [x, y] = self.unit_normal.map(f64::from);
        if (x.abs() - 1.0).abs() < AXIS_TOLERANCE {
            return [x.signum(), 0.0];
        }
        if (y.abs() - 1.0).abs() < AXIS_TOLERANCE {
            return [0.0, y.signum()];
        }
        let length = (x * x + y * y).sqrt();
        [x / length, y / length]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientedFace {
    pub face: usize,
    /// +1 when the stored normal points out of the cell, -1 when it points in.
    pub orientation: i32,
}

impl Mesh {
    /// Build a mesh and its precomputed oriented edge vectors.
    #[cfg(test)]
    pub(crate) fn with_edge_vectors(
        cells: Vec<Cell>,
        faces: Vec<Face>,
        face_points: Vec<[f64; 2]>,
        physical_cell_count: usize,
        cell_faces: Vec<OrientedFace>,
    ) -> Self {
        Self::with_edge_vectors_on(
            None,
            cells,
            faces,
            face_points,
            physical_cell_count,
            cell_faces,
        )
    }

    /// [`Self::with_edge_vectors`], the vectors computed on `pool`.
    pub(crate) fn with_edge_vectors_on(
        pool: Option<&rayon::ThreadPool>,
        cells: Vec<Cell>,
        faces: Vec<Face>,
        face_points: Vec<[f64; 2]>,
        physical_cell_count: usize,
        cell_faces: Vec<OrientedFace>,
    ) -> Self {
        let mut mesh = Self {
            cells,
            faces,
            face_points,
            physical_cell_count,
            legacy_swe: false,
            own_beds: Vec::new(),
            cell_faces,
            cell_edge_vectors: Vec::new(),
        };
        let mut vectors = vec![[0.0; 2]; mesh.cell_faces.len()];
        crate::par::each_mut(pool, crate::par::Cost::Light, &mut vectors, |i, vector| {
            *vector = mesh.oriented_edge_vector(&mesh.cell_faces[i]);
        });
        mesh.cell_edge_vectors = vectors;
        mesh
    }

    /// The face normal the SWE-ELM solver uses. HEC-RAS 6.6 widens the stored float32 normal
    /// as supplied; 6.7 and later snap near-axis components and renormalize in double
    /// ([`Face::solver_normal`]).
    pub(crate) fn swe_normal(&self, face: &Face) -> [f64; 2] {
        if self.legacy_swe {
            face.unit_normal.map(f64::from)
        } else {
            face.solver_normal()
        }
    }

    /// The area volume reported in `Computations/Volume`, acre-feet, from the cubic-foot
    /// total. Both releases round the total to float32 first. HEC-RAS 6.6 then multiplies by
    /// the rounded factor 2.2957e-5 in double; 6.7 and later divide by 43,560 in float32.
    pub(crate) fn reported_acre_feet(&self, volume_ft3: f64) -> f32 {
        reported_acre_feet(volume_ft3, self.legacy_swe)
    }

    pub fn is_physical_cell(&self, cell: usize) -> bool {
        cell < self.physical_cell_count
    }

    pub fn cell_faces(&self, cell: usize) -> &[OrientedFace] {
        &self.cell_faces[self.cells[cell].faces.clone()]
    }

    /// The oriented edge vectors of `cell_faces(cell)`, in the same order.
    pub(crate) fn cell_edge_vectors(&self, cell: usize) -> &[[f64; 2]] {
        &self.cell_edge_vectors[self.cells[cell].faces.clone()]
    }

    /// The oriented edge vector of one ring entry, computed from the face points.
    pub(crate) fn oriented_edge_vector(&self, oriented: &OrientedFace) -> [f64; 2] {
        let face = &self.faces[oriented.face];
        let [start, end] = face.points.map(|node| self.face_points[node]);
        let delta = [end[0] - start[0], end[1] - start[1]];
        if oriented.orientation < 0 {
            [-delta[0], -delta[1]]
        } else {
            delta
        }
    }

    pub(crate) fn hydraulic_cell_centers(&self) -> Result<Vec<[f64; 2]>, String> {
        self.cells[..self.physical_cell_count]
            .iter()
            .enumerate()
            .map(|(cell, _)| {
                cell_centroid(self, cell).ok_or_else(|| format!("cell {cell}: invalid polygon"))
            })
            .collect()
    }

    pub(crate) fn hydraulic_face_centers(
        &self,
        face: &Face,
        centers: &[[f64; 2]],
    ) -> [[f64; 2]; 2] {
        // Native ghost centroids use the midpoint of the final face geometry.
        let [[x0, y0], [x1, y1]] = face.points.map(|point| self.face_points[point]);
        let midpoint = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
        let external = face.cells.iter().any(|&cell| !self.is_physical_cell(cell));
        face.cells.map(|cell| {
            if !self.is_physical_cell(cell) {
                midpoint
            } else if external && centers[cell] == midpoint {
                // A two-face cell lies on its own perimeter face, which leaves no distance to
                // the ghost cell: its stored center gives one (an assumption).
                self.cells[cell].center
            } else {
                centers[cell]
            }
        })
    }

    /// Use two centroid-to-face projections to preserve native rounding.
    pub(crate) fn projected_distance(
        &self,
        index: usize,
        centers: &[[f64; 2]],
        [nx, ny]: [f64; 2],
    ) -> Result<f64, String> {
        let face = &self.faces[index];
        let [[ax, ay], [bx, by]] = self.hydraulic_face_centers(face, centers);
        let [[x0, y0], [x1, y1]] = face.points.map(|point| self.face_points[point]);
        let [dx, dy] = [bx - ax, by - ay];
        let [ex, ey] = [x1 - x0, y1 - y0];
        let fraction = ((y0 - ay) * dx - (x0 - ax) * dy) / (ex * dy - dx * ey);
        let [x, y] = [x0 + fraction * ex, y0 + fraction * ey];
        let left = (x - ax) * nx + (y - ay) * ny;
        let right = (bx - x) * nx + (by - y) * ny;
        let distance = (left + right).abs();
        if !distance.is_finite() || distance <= 0.0 {
            return Err(format!("face {index}: zero or invalid normal separation"));
        }
        Ok(distance)
    }

    /// Returns the physical cell and its outward sign for an external face.
    pub fn boundary_cell(&self, face: usize) -> Option<(usize, i32)> {
        let [left, right] = self.faces[face].cells;
        match (self.is_physical_cell(left), self.is_physical_cell(right)) {
            (true, false) => Some((left, 1)),
            (false, true) => Some((right, -1)),
            _ => None,
        }
    }
}

fn cell_centroid(mesh: &Mesh, cell: usize) -> Option<[f64; 2]> {
    let [x, y] = mesh.cells[cell].center;
    let mut double_area = 0.0;
    let mut center = [0.0, 0.0];
    for entry in mesh.cell_faces(cell) {
        let [a, b] = mesh.faces[entry.face].points;
        let [ax, ay] = mesh.face_points[a];
        let [bx, by] = mesh.face_points[b];
        let (ax, ay, bx, by) = (ax - x, ay - y, bx - x, by - y);
        let wedge = (ax * by - bx * ay) * f64::from(entry.orientation);
        double_area += wedge;
        center[0] += (ax + bx) * wedge;
        center[1] += (ay + by) * wedge;
    }
    if !double_area.is_finite() {
        return None;
    }
    if double_area == 0.0 {
        // A collapsed cell: its face ring doubles back on itself and encloses nothing. HEC-RAS
        // 7.0.2 places it at the mean of its face points, on the chord of a two-face cell, not
        // at the stored center (a 300,219-cell rain plan: the three such cells, from their face
        // velocities).
        let ring = mesh.cell_faces(cell);
        let mut sum = [0.0, 0.0];
        for entry in ring {
            let [start, end] = mesh.faces[entry.face].points;
            let point = mesh.face_points[if entry.orientation < 0 { end } else { start }];
            sum = [sum[0] + point[0], sum[1] + point[1]];
        }
        let center = sum.map(|total| total / ring.len() as f64);
        return center.iter().all(|c| c.is_finite()).then_some(center);
    }
    let area_factor = 3.0 * double_area;
    Some([x + center[0] / area_factor, y + center[1] / area_factor])
}

/// See [`Mesh::reported_acre_feet`].
fn reported_acre_feet(volume_ft3: f64, hecras66: bool) -> f32 {
    if hecras66 {
        (f64::from(volume_ft3 as f32) * 2.2957e-5) as f32
    } else {
        volume_ft3 as f32 / 43_560.0
    }
}

#[cfg(test)]
mod tests {
    use super::{Cell, Face, Mesh, OrientedFace, cell_centroid, reported_acre_feet};

    fn ring_mesh(points: Vec<[f64; 2]>, ring: &[(usize, [usize; 2])]) -> Mesh {
        let face = |points: [usize; 2]| Face {
            cells: [0, 1],
            points,
            unit_normal: [1.0, 0.0],
            length: 1.0,
            minimum_elevation: 0.0,
        };
        let cell = Cell {
            center: [10.0, 20.0],
            minimum_elevation: 0.0,
            surface_area: 0.0,
            faces: 0..ring.len(),
        };
        let faces = ring.iter().map(|&(_, nodes)| face(nodes)).collect();
        let entries = ring
            .iter()
            .enumerate()
            .map(|(face, _)| OrientedFace {
                face,
                orientation: 1,
            })
            .collect();
        Mesh::with_edge_vectors(vec![cell], faces, points, 1, entries)
    }

    #[test]
    fn a_collapsed_cell_lies_on_its_chord() {
        // Two faces over the same pair of points, traversed there and back.
        let mesh = ring_mesh(
            vec![[16.0, 30.0], [16.0, 10.0]],
            &[(0, [0, 1]), (1, [1, 0])],
        );
        assert_eq!(cell_centroid(&mesh, 0), Some([16.0, 20.0]));
        // Its perimeter face still has a distance, to the stored center.
        let mut face = mesh.faces[1].clone();
        face.cells = [0, 1];
        assert_eq!(
            mesh.hydraulic_face_centers(&face, &[[16.0, 20.0]]),
            [[10.0, 20.0], [16.0, 20.0]]
        );
    }

    #[test]
    fn a_collapsed_cell_is_half_as_far_from_its_neighbour() {
        // a 300,219-cell rain plan, cell 47852 and its one neighbour 48069 (feet from the stored
        // center).
        let points = vec![
            [-17.164876461960375, -217.16487646201858],
            [231.10237515019253, 31.102375150221633],
        ];
        let mut mesh = ring_mesh(points, &[(0, [0, 1]), (1, [1, 0])]);
        let normal = [
            std::f64::consts::FRAC_1_SQRT_2,
            -std::f64::consts::FRAC_1_SQRT_2,
        ];
        let [x, y] = cell_centroid(&mesh, 0).expect("center");
        let neighbour = [
            x + 101.30714880840269 * normal[0],
            y + 101.30714880840269 * normal[1],
        ];
        mesh.physical_cell_count = 2;
        let distance = mesh
            .projected_distance(0, &[[x, y], neighbour], normal)
            .expect("distance");
        assert!((distance - 101.30714880840269).abs() < 1e-9);
    }

    #[test]
    fn a_square_cell_has_its_centroid() {
        let points = vec![[9.0, 19.0], [11.0, 19.0], [11.0, 21.0], [9.0, 21.0]];
        let ring = [(0, [0, 1]), (1, [1, 2]), (2, [2, 3]), (3, [3, 0])];
        let mesh = ring_mesh(points, &ring);
        let [x, y] = cell_centroid(&mesh, 0).expect("centroid");
        assert!((x - 10.0).abs() < 1e-12 && (y - 20.0).abs() < 1e-12);
    }

    #[test]
    fn a_non_finite_ring_has_no_centroid() {
        let mesh = ring_mesh(
            vec![[f64::NAN, 30.0], [10.0, 10.0]],
            &[(0, [0, 1]), (1, [1, 0])],
        );
        assert_eq!(cell_centroid(&mesh, 0), None);
    }

    #[test]
    fn volume_report_follows_the_release() {
        assert_eq!(reported_acre_feet(43_560_000.0, false), 1_000.0);
        assert_eq!(reported_acre_feet(43_560_000.0, true), 1_000.006_9);
    }
}
