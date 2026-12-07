//! Native-indexed topology common to DW and SWE-ELM.

use std::ops::Range;

#[derive(Debug)]
pub struct Mesh {
    pub cells: Vec<Cell>,
    pub faces: Vec<Face>,
    pub face_points: Vec<[f64; 2]>,
    pub physical_cell_count: usize,
    pub(crate) cell_faces: Vec<OrientedFace>,
    /// Oriented edge vector of each `cell_faces` entry: end minus start point of the face,
    /// negated when the orientation is negative (the SWE characteristic trace's subtraction).
    pub(crate) cell_edge_vectors: Vec<[f64; 2]>,
    /// Precomputed [`Face::solver_normal`] for each face (eliminates `sqrt` + 2 divs per hop).
    pub(crate) face_solver_normals: Vec<[f64; 2]>,
}

#[derive(Debug)]
pub struct Cell {
    pub center: [f64; 2],
    pub minimum_elevation: f32,
    pub surface_area: f32,
    pub(crate) faces: Range<usize>,
}

impl Cell {
    pub fn new(
        center: [f64; 2],
        minimum_elevation: f32,
        surface_area: f32,
        faces: Range<usize>,
    ) -> Self {
        Self {
            center,
            minimum_elevation,
            surface_area,
            faces,
        }
    }
}

#[derive(Debug)]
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
    /// Build a mesh and its precomputed oriented edge vectors and solver normals.
    pub fn new(
        cells: Vec<Cell>,
        faces: Vec<Face>,
        face_points: Vec<[f64; 2]>,
        physical_cell_count: usize,
        cell_faces: Vec<OrientedFace>,
    ) -> Self {
        Self::with_edge_vectors(cells, faces, face_points, physical_cell_count, cell_faces)
    }

    /// Build a mesh and its precomputed oriented edge vectors and solver normals.
    pub(crate) fn with_edge_vectors(
        cells: Vec<Cell>,
        faces: Vec<Face>,
        face_points: Vec<[f64; 2]>,
        physical_cell_count: usize,
        cell_faces: Vec<OrientedFace>,
    ) -> Self {
        let face_solver_normals: Vec<[f64; 2]> = faces.iter().map(Face::solver_normal).collect();
        let mut mesh = Self {
            cells,
            faces,
            face_points,
            physical_cell_count,
            cell_faces,
            cell_edge_vectors: Vec::new(),
            face_solver_normals,
        };
        mesh.cell_edge_vectors = mesh
            .cell_faces
            .iter()
            .map(|oriented| mesh.oriented_edge_vector(oriented))
            .collect();
        mesh
    }

    #[inline]
    pub(crate) fn face_solver_normal(&self, face: usize) -> [f64; 2] {
        self.face_solver_normals[face]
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
        face.cells.map(|cell| {
            if self.is_physical_cell(cell) {
                centers[cell]
            } else {
                // Native ghost centroids use the midpoint of the final face geometry.
                let [[x0, y0], [x1, y1]] = face.points.map(|point| self.face_points[point]);
                [(x0 + x1) * 0.5, (y0 + y1) * 0.5]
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
    if double_area == 0.0 || !double_area.is_finite() {
        return None;
    }
    let area_factor = 3.0 * double_area;
    Some([x + center[0] / area_factor, y + center[1] / area_factor])
}
