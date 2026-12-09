//! Contiguous Structure-of-Arrays (SoA) mesh and hydraulic property table representations.
//!
//! Designed as the shared memory layout for both CPU SIMD/AVX2/AVX-512 hot loops and future
//! zero-reformat GPU VRAM uploads (`P06` L2 DW, `P08` explicit LIA/SWE):
//! - Zero nested `Vec<Vec<_>>` or pointer indirection; every field is a flat `Vec` of primitive
//!   scalars (`f32`, `f64`, `u32`, `u8`).
//! - Bit-packed `u32` cell-face adjacency entries (4 B vs. 16 B `OrientedFace`).
//! - Separate contiguous `f32` elevation arrays in [`HtabSoa`] (16 knots per 64-byte cache line)
//!   paired with per-entity `u8` last-segment hints.

use crate::geometry::FlowArea;
use crate::htab::{FaceHydraulics, HydraulicTables, elev_lookup_hinted, hydraulic_radius};
use crate::mesh::Mesh;
use std::ops::Range;

/// Highest bit of a packed `u32` cell-face entry encodes orientation (`0` = `+1`, `1` = `-1`).
const ORIENTATION_SIGN_BIT: u32 = 1 << 31;
const FACE_INDEX_MASK: u32 = !ORIENTATION_SIGN_BIT;

/// Pack a `(face, orientation)` pair into a single 4-byte `u32`.
#[inline]
pub fn pack_oriented_face(face: usize, orientation: i32) -> Result<u32, String> {
    if face > FACE_INDEX_MASK as usize {
        return Err(format!("face index {face} exceeds 31-bit packed limit"));
    }
    let sign = match orientation {
        1 => 0,
        -1 => ORIENTATION_SIGN_BIT,
        _ => return Err(format!("invalid face orientation {orientation}")),
    };
    Ok((face as u32) | sign)
}

/// Unpack a 4-byte packed cell-face entry into `(face_index, orientation)` (`+1` or `-1`).
#[inline]
pub fn unpack_oriented_face(packed: u32) -> (usize, i32) {
    let face = (packed & FACE_INDEX_MASK) as usize;
    let orientation = if (packed & ORIENTATION_SIGN_BIT) != 0 {
        -1
    } else {
        1
    };
    (face, orientation)
}

/// Contiguous, flat-indexed SoA representation of [`Mesh`].
#[derive(Debug, Clone)]
pub struct MeshSoa {
    pub physical_cell_count: usize,
    pub total_cell_count: usize,
    pub face_count: usize,
    pub node_count: usize,

    // Per-cell arrays (length `total_cell_count`).
    pub cell_center_x: Vec<f64>,
    pub cell_center_y: Vec<f64>,
    pub cell_min_elev: Vec<f32>,
    pub cell_surface_area: Vec<f32>,
    /// CSR offsets into `cell_face_entries`, `cell_edge_dx`, `cell_edge_dy` (length `total_cell_count + 1`).
    pub cell_face_offsets: Vec<u32>,

    // Per-cell-face CSR adjacency (length `cell_faces.len()`).
    pub cell_face_entries: Vec<u32>,
    pub cell_edge_dx: Vec<f64>,
    pub cell_edge_dy: Vec<f64>,

    // Per-face arrays (length `face_count`).
    pub face_cell_a: Vec<u32>,
    pub face_cell_b: Vec<u32>,
    pub face_point_a: Vec<u32>,
    pub face_point_b: Vec<u32>,
    pub face_unit_normal_x: Vec<f32>,
    pub face_unit_normal_y: Vec<f32>,
    pub face_solver_normal_x: Vec<f64>,
    pub face_solver_normal_y: Vec<f64>,
    pub face_length: Vec<f32>,
    pub face_min_elev: Vec<f32>,

    // Per-node arrays (length `node_count`).
    pub node_x: Vec<f64>,
    pub node_y: Vec<f64>,
}

impl MeshSoa {
    /// Convert a [`Mesh`] into its exact flat SoA layout.
    pub fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let total_cell_count = mesh.cells.len();
        let face_count = mesh.faces.len();
        let node_count = mesh.face_points.len();
        let ring_len = mesh.cell_faces.len();

        let to_u32 = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| format!("{what} index {v} exceeds u32"))
        };

        let mut cell_center_x = Vec::with_capacity(total_cell_count);
        let mut cell_center_y = Vec::with_capacity(total_cell_count);
        let mut cell_min_elev = Vec::with_capacity(total_cell_count);
        let mut cell_surface_area = Vec::with_capacity(total_cell_count);
        let mut cell_face_offsets = Vec::with_capacity(total_cell_count + 1);
        let mut cell_face_entries = Vec::with_capacity(ring_len);
        let mut cell_edge_dx = Vec::with_capacity(ring_len);
        let mut cell_edge_dy = Vec::with_capacity(ring_len);

        cell_face_offsets.push(0u32);
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            cell_center_x.push(cell.center[0]);
            cell_center_y.push(cell.center[1]);
            cell_min_elev.push(cell.minimum_elevation);
            cell_surface_area.push(cell.surface_area);
            for (oriented, &[dx, dy]) in mesh
                .cell_faces(cell_idx)
                .iter()
                .zip(mesh.cell_edge_vectors(cell_idx))
            {
                cell_face_entries.push(pack_oriented_face(oriented.face, oriented.orientation)?);
                cell_edge_dx.push(dx);
                cell_edge_dy.push(dy);
            }
            cell_face_offsets.push(to_u32(cell_face_entries.len(), "cell-face offset")?);
        }

        let mut face_cell_a = Vec::with_capacity(face_count);
        let mut face_cell_b = Vec::with_capacity(face_count);
        let mut face_point_a = Vec::with_capacity(face_count);
        let mut face_point_b = Vec::with_capacity(face_count);
        let mut face_unit_normal_x = Vec::with_capacity(face_count);
        let mut face_unit_normal_y = Vec::with_capacity(face_count);
        let mut face_solver_normal_x = Vec::with_capacity(face_count);
        let mut face_solver_normal_y = Vec::with_capacity(face_count);
        let mut face_length = Vec::with_capacity(face_count);
        let mut face_min_elev = Vec::with_capacity(face_count);

        for (i, face) in mesh.faces.iter().enumerate() {
            face_cell_a.push(to_u32(face.cells[0], "face cell")?);
            face_cell_b.push(to_u32(face.cells[1], "face cell")?);
            face_point_a.push(to_u32(face.points[0], "face point")?);
            face_point_b.push(to_u32(face.points[1], "face point")?);
            face_unit_normal_x.push(face.unit_normal[0]);
            face_unit_normal_y.push(face.unit_normal[1]);
            let [snx, sny] = mesh.face_solver_normal(i);
            face_solver_normal_x.push(snx);
            face_solver_normal_y.push(sny);
            face_length.push(face.length);
            face_min_elev.push(face.minimum_elevation);
        }

        let mut node_x = Vec::with_capacity(node_count);
        let mut node_y = Vec::with_capacity(node_count);
        for &[x, y] in &mesh.face_points {
            node_x.push(x);
            node_y.push(y);
        }

        Ok(Self {
            physical_cell_count: mesh.physical_cell_count,
            total_cell_count,
            face_count,
            node_count,
            cell_center_x,
            cell_center_y,
            cell_min_elev,
            cell_surface_area,
            cell_face_offsets,
            cell_face_entries,
            cell_edge_dx,
            cell_edge_dy,
            face_cell_a,
            face_cell_b,
            face_point_a,
            face_point_b,
            face_unit_normal_x,
            face_unit_normal_y,
            face_solver_normal_x,
            face_solver_normal_y,
            face_length,
            face_min_elev,
            node_x,
            node_y,
        })
    }

    #[inline]
    pub fn is_physical_cell(&self, cell: usize) -> bool {
        cell < self.physical_cell_count
    }

    #[inline]
    pub fn cell_face_range(&self, cell: usize) -> Range<usize> {
        self.cell_face_offsets[cell] as usize..self.cell_face_offsets[cell + 1] as usize
    }

    #[inline]
    pub fn cell_faces_packed(&self, cell: usize) -> &[u32] {
        &self.cell_face_entries[self.cell_face_range(cell)]
    }

    #[inline]
    pub fn boundary_cell(&self, face: usize) -> Option<(usize, i32)> {
        let left = self.face_cell_a[face] as usize;
        let right = self.face_cell_b[face] as usize;
        match (self.is_physical_cell(left), self.is_physical_cell(right)) {
            (true, false) => Some((left, 1)),
            (false, true) => Some((right, -1)),
            _ => None,
        }
    }

    /// Approximate total buffer footprint in bytes (for GPU VRAM admission checks).
    pub fn estimated_bytes(&self) -> usize {
        self.cell_center_x.len() * 8
            + self.cell_center_y.len() * 8
            + self.cell_min_elev.len() * 4
            + self.cell_surface_area.len() * 4
            + self.cell_face_offsets.len() * 4
            + self.cell_face_entries.len() * 4
            + self.cell_edge_dx.len() * 8
            + self.cell_edge_dy.len() * 8
            + self.face_cell_a.len() * 4
            + self.face_cell_b.len() * 4
            + self.face_point_a.len() * 4
            + self.face_point_b.len() * 4
            + self.face_unit_normal_x.len() * 4
            + self.face_unit_normal_y.len() * 4
            + self.face_solver_normal_x.len() * 8
            + self.face_solver_normal_y.len() * 8
            + self.face_length.len() * 4
            + self.face_min_elev.len() * 4
            + self.node_x.len() * 8
            + self.node_y.len() * 8
    }
}

/// Contiguous, flat CSR SoA representation of [`HydraulicTables`] with `u8` segment hints.
#[derive(Debug, Clone)]
pub struct HtabSoa {
    // Cell volume-elevation tables.
    pub cell_offsets: Vec<u32>,
    pub cell_elev: Vec<f32>,
    pub cell_volume: Vec<f32>,
    pub cell_seg_hints: Vec<u8>,

    // Face area-perimeter-roughness tables.
    pub face_offsets: Vec<u32>,
    pub face_elev: Vec<f32>,
    pub face_area: Vec<f32>,
    pub face_perimeter: Vec<f32>,
    pub face_manning_n: Vec<f32>,
    pub face_seg_hints: Vec<u8>,
}

impl HtabSoa {
    /// Convert [`HydraulicTables`] into flat SoA CSR arrays.
    pub fn from_tables(tables: &HydraulicTables) -> Result<Self, String> {
        let cell_count = tables.cell_volume.ranges.len();
        let cell_knots = tables.cell_volume.values.len();
        let mut cell_offsets = Vec::with_capacity(cell_count + 1);
        let mut cell_elev = Vec::with_capacity(cell_knots);
        let mut cell_volume = Vec::with_capacity(cell_knots);
        cell_offsets.push(0u32);
        for range in &tables.cell_volume.ranges {
            for &[z, v] in &tables.cell_volume.values[range.clone()] {
                cell_elev.push(z);
                cell_volume.push(v);
            }
            let end =
                u32::try_from(cell_elev.len()).map_err(|_| "cell HTAB knot count exceeds u32")?;
            cell_offsets.push(end);
        }

        let face_count = tables.face_area.ranges.len();
        let face_knots = tables.face_area.values.len();
        let mut face_offsets = Vec::with_capacity(face_count + 1);
        let mut face_elev = Vec::with_capacity(face_knots);
        let mut face_area = Vec::with_capacity(face_knots);
        let mut face_perimeter = Vec::with_capacity(face_knots);
        let mut face_manning_n = Vec::with_capacity(face_knots);
        face_offsets.push(0u32);
        for range in &tables.face_area.ranges {
            for &[z, a, p, n] in &tables.face_area.values[range.clone()] {
                face_elev.push(z);
                face_area.push(a);
                face_perimeter.push(p);
                face_manning_n.push(n);
            }
            let end =
                u32::try_from(face_elev.len()).map_err(|_| "face HTAB knot count exceeds u32")?;
            face_offsets.push(end);
        }

        Ok(Self {
            cell_offsets,
            cell_elev,
            cell_volume,
            cell_seg_hints: vec![0u8; cell_count],
            face_offsets,
            face_elev,
            face_area,
            face_perimeter,
            face_manning_n,
            face_seg_hints: vec![0u8; face_count],
        })
    }

    #[inline]
    pub fn cell_range(&self, cell: usize) -> Range<usize> {
        self.cell_offsets[cell] as usize..self.cell_offsets[cell + 1] as usize
    }

    #[inline]
    pub fn face_range(&self, face: usize) -> Range<usize> {
        self.face_offsets[face] as usize..self.face_offsets[face + 1] as usize
    }

    /// Evaluate cell storage and local wetted area (bitwise identical to [`crate::htab::cell_storage`]).
    #[inline]
    pub fn cell_storage(&self, cell: usize, surface_area: f64, elevation: f64) -> (f64, f64) {
        let range = self.cell_range(cell);
        let elevs = &self.cell_elev[range.clone()];
        let vols = &self.cell_volume[range];
        if elevs.is_empty() || elevation.is_nan() {
            return (0.0, 0.0);
        }
        let upper = elevs.partition_point(|&z| f64::from(z) < elevation).max(1);
        eval_cell_storage(elevs, vols, surface_area, elevation, upper)
    }

    /// Hint-accelerated cell storage lookup (bitwise identical to [`crate::htab::cell_storage`]).
    #[inline]
    pub fn cell_storage_hinted(
        &mut self,
        cell: usize,
        surface_area: f64,
        elevation: f64,
    ) -> (f64, f64) {
        let mut hint = self.cell_seg_hints[cell];
        let out = self.cell_storage_with_hint(cell, surface_area, elevation, &mut hint);
        self.cell_seg_hints[cell] = hint;
        out
    }

    /// Thread-safe hint-accelerated cell storage lookup using a caller-owned `u8` segment hint.
    /// Bitwise identical to [`crate::htab::cell_storage`].
    #[inline]
    pub fn cell_storage_with_hint(
        &self,
        cell: usize,
        surface_area: f64,
        elevation: f64,
        hint: &mut u8,
    ) -> (f64, f64) {
        let range = self.cell_range(cell);
        let elevs = &self.cell_elev[range.clone()];
        let vols = &self.cell_volume[range];
        if elevs.is_empty() || elevation.is_nan() {
            return (0.0, 0.0);
        }
        let upper = elev_lookup_hinted(elevs, elevation, hint).max(1);
        eval_cell_storage(elevs, vols, surface_area, elevation, upper)
    }

    /// Exact piecewise-linear inverse $z = V_i^{-1}(V)$ using a caller-owned `u8` segment hint.
    ///
    /// Satisfies `cell_storage_with_hint(cell, sa, invert_cell_volume_with_hint(cell, sa, v, &mut h), &mut _).0 == v`
    /// to FP64 machine precision for all non-negative volumes `v >= 0.0`.
    #[inline]
    pub fn invert_cell_volume_with_hint(
        &self,
        cell: usize,
        surface_area: f64,
        volume: f64,
        hint: &mut u8,
    ) -> f64 {
        let range = self.cell_range(cell);
        let elevs = &self.cell_elev[range.clone()];
        let vols = &self.cell_volume[range];
        if elevs.is_empty() {
            return 0.0;
        }
        if !volume.is_finite() || volume <= 0.0 {
            *hint = 0;
            return f64::from(elevs[0]);
        }
        let upper = elev_lookup_hinted(vols, volume, hint).max(1);
        let low_v = f64::from(vols[upper - 1]);
        let low_z = f64::from(elevs[upper - 1]);
        if upper < vols.len() {
            let high_v = f64::from(vols[upper]);
            let high_z = f64::from(elevs[upper]);
            let dv = high_v - low_v;
            if dv > 0.0 {
                low_z + (volume - low_v) * ((high_z - low_z) / dv)
            } else {
                low_z
            }
        } else if surface_area > 0.0 {
            low_z + (volume - low_v) / surface_area
        } else {
            low_z
        }
    }

    /// Evaluate face hydraulics and hydraulic radius (bitwise identical to [`crate::htab::face_section`]).
    #[inline]
    pub fn face_section(
        &self,
        face: usize,
        length: f64,
        elevation: f64,
        manning_scale: f64,
    ) -> (FaceHydraulics, f64) {
        let range = self.face_range(face);
        let elevs = &self.face_elev[range.clone()];
        if elevs.is_empty() || elevation.is_nan() {
            return (FaceHydraulics::default(), 0.0);
        }
        let upper = elevs.partition_point(|&z| f64::from(z) < elevation);
        self.eval_face_section(range, length, elevation, manning_scale, upper)
    }

    /// Hint-accelerated face section lookup (bitwise identical to [`crate::htab::face_section`]).
    #[inline]
    pub fn face_section_hinted(
        &mut self,
        face: usize,
        length: f64,
        elevation: f64,
        manning_scale: f64,
    ) -> (FaceHydraulics, f64) {
        let mut hint = self.face_seg_hints[face];
        let out = self.face_section_with_hint(face, length, elevation, manning_scale, &mut hint);
        self.face_seg_hints[face] = hint;
        out
    }

    /// Thread-safe hint-accelerated face section lookup using a caller-owned `u8` segment hint.
    /// Bitwise identical to [`crate::htab::face_section`].
    #[inline]
    pub fn face_section_with_hint(
        &self,
        face: usize,
        length: f64,
        elevation: f64,
        manning_scale: f64,
        hint: &mut u8,
    ) -> (FaceHydraulics, f64) {
        let range = self.face_range(face);
        let elevs = &self.face_elev[range.clone()];
        if elevs.is_empty() || elevation.is_nan() {
            return (FaceHydraulics::default(), 0.0);
        }
        let upper = elev_lookup_hinted(elevs, elevation, hint);
        self.eval_face_section(range, length, elevation, manning_scale, upper)
    }

    #[inline]
    fn eval_face_section(
        &self,
        range: Range<usize>,
        length: f64,
        elevation: f64,
        manning_scale: f64,
        upper: usize,
    ) -> (FaceHydraulics, f64) {
        let elevs = &self.face_elev[range.clone()];
        let areas = &self.face_area[range.clone()];
        let perims = &self.face_perimeter[range.clone()];
        let mannings = &self.face_manning_n[range];
        let roughness = |n: f64| f64::from((n * manning_scale) as f32);
        let knot = |idx: usize| [elevs[idx], areas[idx], perims[idx], mannings[idx]];

        let first = knot(0);
        if elevation <= f64::from(first[0]) {
            let section = FaceHydraulics {
                area: f64::from(first[1]),
                perimeter: f64::from(first[2]),
                manning_n: roughness(f64::from(first[3])),
            };
            return (section, hydraulic_radius(first));
        }

        let low_knot = knot(upper - 1);
        let low = low_knot.map(f64::from);
        let low_radius = hydraulic_radius(low_knot);
        if upper < elevs.len() {
            let high_knot = knot(upper);
            let high = high_knot.map(f64::from);
            let fraction = (high[0] - elevation) / (low[0] - high[0]);
            let high_radius = hydraulic_radius(high_knot);
            let lower_n = roughness(low[3]);
            let upper_n = roughness(high[3]);
            let section = FaceHydraulics {
                area: high[1] + (high[1] - low[1]) * fraction,
                perimeter: high[2] + (high[2] - low[2]) * fraction,
                manning_n: upper_n + (upper_n - lower_n) * fraction,
            };
            return (section, high_radius + (high_radius - low_radius) * fraction);
        }
        let depth_above_table = elevation - low[0];
        let area = low[1] + depth_above_table * length;
        let radius = if low_radius > 0.0 {
            low_radius * area / low[1]
        } else {
            depth_above_table
        };
        let section = FaceHydraulics {
            area,
            perimeter: low[2],
            manning_n: roughness(low[3]),
        };
        (section, radius)
    }

    /// Approximate total buffer footprint in bytes (for GPU VRAM admission checks).
    pub fn estimated_bytes(&self) -> usize {
        self.cell_offsets.len() * 4
            + self.cell_elev.len() * 4
            + self.cell_volume.len() * 4
            + self.cell_seg_hints.len()
            + self.face_offsets.len() * 4
            + self.face_elev.len() * 4
            + self.face_area.len() * 4
            + self.face_perimeter.len() * 4
            + self.face_manning_n.len() * 4
            + self.face_seg_hints.len()
    }
}

#[inline]
fn eval_cell_storage(
    elevs: &[f32],
    vols: &[f32],
    surface_area: f64,
    elevation: f64,
    upper: usize,
) -> (f64, f64) {
    let low_z = elevs[upper - 1];
    let low_v = vols[upper - 1];
    let slope = if upper < elevs.len() {
        (f64::from(vols[upper]) - f64::from(low_v)) / (f64::from(elevs[upper]) - f64::from(low_z))
    } else {
        surface_area
    };
    let volume = if elevation <= f64::from(elevs[0]) {
        0.0
    } else {
        f64::from(low_v) + (elevation - f64::from(low_z)) * slope
    };
    (volume, slope)
}

/// Complete SoA view of a [`FlowArea`], ready for vectorized CPU kernels and direct GPU upload.
#[derive(Debug, Clone)]
pub struct FlowAreaSoa {
    pub name: String,
    pub mesh: MeshSoa,
    pub tables: HtabSoa,
}

impl FlowAreaSoa {
    pub fn from_flow_area(area: &FlowArea) -> Result<Self, String> {
        Ok(Self {
            name: area.name.clone(),
            mesh: MeshSoa::from_mesh(&area.mesh)?,
            tables: HtabSoa::from_tables(&area.tables)?,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.mesh.estimated_bytes() + self.tables.estimated_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcing::MANNING_ENGLISH_SCALE;
    use crate::htab::{FaceMemo, Tables, cell_storage, face_section};
    use crate::mesh::{Cell, Face, OrientedFace};

    fn sample_flow_area() -> FlowArea {
        let cells = vec![
            Cell {
                center: [5.0, 5.0],
                minimum_elevation: 10.0,
                surface_area: 100.0,
                faces: 0..2,
            },
            Cell {
                center: [15.0, 5.0],
                minimum_elevation: 9.5,
                surface_area: 120.0,
                faces: 2..4,
            },
            // Ghost cell
            Cell {
                center: [0.0, 5.0],
                minimum_elevation: 10.0,
                surface_area: 0.0,
                faces: 4..5,
            },
        ];
        let faces = vec![
            Face {
                cells: [0, 1],
                points: [1, 2],
                unit_normal: [0.9999998, 0.0002],
                length: 10.0,
                minimum_elevation: 10.0,
            },
            Face {
                cells: [0, 2],
                points: [0, 1],
                unit_normal: [-1.0, 0.0],
                length: 10.0,
                minimum_elevation: 10.2,
            },
            Face {
                cells: [2, 1],
                points: [2, 3],
                unit_normal: [0.6, 0.8],
                length: 12.5,
                minimum_elevation: 9.75,
            },
        ];
        let face_points = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [20.0, 10.0]];
        let cell_faces = vec![
            OrientedFace {
                face: 0,
                orientation: 1,
            },
            OrientedFace {
                face: 1,
                orientation: 1,
            },
            OrientedFace {
                face: 0,
                orientation: -1,
            },
            OrientedFace {
                face: 2,
                orientation: -1,
            },
            OrientedFace {
                face: 1,
                orientation: -1,
            },
        ];
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, 2, cell_faces);
        let cell_volume = Tables {
            ranges: vec![0..4, 4..7, 7..7],
            values: vec![
                [10.0, 0.0],
                [10.5, 20.0],
                [12.0, 140.0],
                [15.0, 440.0],
                [9.5, 0.0],
                [11.0, 90.0],
                [14.0, 450.0],
            ],
        };
        let face_area = Tables {
            ranges: vec![0..3, 3..5, 5..8],
            values: vec![
                [10.0, 0.0, 0.0, 0.035],
                [11.5, 12.0, 10.5, 0.035],
                [14.0, 40.0, 16.0, 0.030],
                [10.2, 0.0, 0.0, 0.040],
                [13.0, 28.0, 14.0, 0.038],
                [9.75, 0.0, 0.0, 0.025],
                [10.5, 8.0, 9.0, 0.025],
                [12.5, 34.0, 15.0, 0.028],
            ],
        };
        FlowArea {
            name: "Synthetic2D".into(),
            mesh,
            tables: HydraulicTables {
                cell_volume,
                face_memo: FaceMemo::new(3),
                face_area,
            },
        }
    }

    #[test]
    fn flow_area_soa_matches_aos_exactly_one_to_one() {
        let area = sample_flow_area();
        let mut soa = FlowAreaSoa::from_flow_area(&area).unwrap();

        assert_eq!(soa.name, area.name);
        assert_eq!(soa.mesh.physical_cell_count, area.mesh.physical_cell_count);
        assert_eq!(soa.mesh.total_cell_count, area.mesh.cells.len());
        assert_eq!(soa.mesh.face_count, area.mesh.faces.len());
        assert_eq!(soa.mesh.node_count, area.mesh.face_points.len());
        assert!(soa.estimated_bytes() > 0);

        for (c, cell) in area.mesh.cells.iter().enumerate() {
            assert_eq!(
                soa.mesh.cell_center_x[c].to_bits(),
                cell.center[0].to_bits()
            );
            assert_eq!(
                soa.mesh.cell_center_y[c].to_bits(),
                cell.center[1].to_bits()
            );
            assert_eq!(
                soa.mesh.cell_min_elev[c].to_bits(),
                cell.minimum_elevation.to_bits()
            );
            assert_eq!(
                soa.mesh.cell_surface_area[c].to_bits(),
                cell.surface_area.to_bits()
            );
            assert_eq!(soa.mesh.is_physical_cell(c), area.mesh.is_physical_cell(c));

            let ring = area.mesh.cell_faces(c);
            let edges = area.mesh.cell_edge_vectors(c);
            let packed = soa.mesh.cell_faces_packed(c);
            let range = soa.mesh.cell_face_range(c);
            assert_eq!(packed.len(), ring.len());
            for (k, (&p, (orig, &[dx, dy]))) in
                packed.iter().zip(ring.iter().zip(edges)).enumerate()
            {
                let (face, orientation) = unpack_oriented_face(p);
                assert_eq!(face, orig.face);
                assert_eq!(orientation, orig.orientation);
                assert_eq!(
                    soa.mesh.cell_edge_dx[range.start + k].to_bits(),
                    dx.to_bits()
                );
                assert_eq!(
                    soa.mesh.cell_edge_dy[range.start + k].to_bits(),
                    dy.to_bits()
                );
            }
        }

        for (f, face) in area.mesh.faces.iter().enumerate() {
            assert_eq!(soa.mesh.face_cell_a[f] as usize, face.cells[0]);
            assert_eq!(soa.mesh.face_cell_b[f] as usize, face.cells[1]);
            assert_eq!(soa.mesh.face_point_a[f] as usize, face.points[0]);
            assert_eq!(soa.mesh.face_point_b[f] as usize, face.points[1]);
            assert_eq!(
                soa.mesh.face_unit_normal_x[f].to_bits(),
                face.unit_normal[0].to_bits()
            );
            assert_eq!(
                soa.mesh.face_unit_normal_y[f].to_bits(),
                face.unit_normal[1].to_bits()
            );
            let [snx, sny] = area.mesh.face_solver_normal(f);
            assert_eq!(soa.mesh.face_solver_normal_x[f].to_bits(), snx.to_bits());
            assert_eq!(soa.mesh.face_solver_normal_y[f].to_bits(), sny.to_bits());
            assert_eq!(soa.mesh.face_length[f].to_bits(), face.length.to_bits());
            assert_eq!(
                soa.mesh.face_min_elev[f].to_bits(),
                face.minimum_elevation.to_bits()
            );
            assert_eq!(soa.mesh.boundary_cell(f), area.mesh.boundary_cell(f));
        }

        for (p, &[x, y]) in area.mesh.face_points.iter().enumerate() {
            assert_eq!(soa.mesh.node_x[p].to_bits(), x.to_bits());
            assert_eq!(soa.mesh.node_y[p].to_bits(), y.to_bits());
        }

        // Verify bitwise-identical HTAB evaluations (both unhinted and hinted).
        let stages = [
            f64::NEG_INFINITY,
            8.0,
            9.5,
            9.75,
            10.0,
            10.2,
            10.5,
            11.0,
            11.5,
            12.0,
            12.5,
            13.0,
            14.0,
            15.0,
            25.0,
            f64::INFINITY,
            f64::NAN,
        ];
        for c in 0..area.mesh.cells.len() {
            let sa = f64::from(area.mesh.cells[c].surface_area);
            let curve = area.tables.cell_volume.curve(c);
            for &z in &stages {
                let expected = cell_storage(curve, sa, z);
                let unhinted = soa.tables.cell_storage(c, sa, z);
                let hinted = soa.tables.cell_storage_hinted(c, sa, z);
                assert_eq!(unhinted.0.to_bits(), expected.0.to_bits());
                assert_eq!(unhinted.1.to_bits(), expected.1.to_bits());
                assert_eq!(hinted.0.to_bits(), expected.0.to_bits());
                assert_eq!(hinted.1.to_bits(), expected.1.to_bits());
            }
        }
        for f in 0..area.mesh.faces.len() {
            let len = f64::from(area.mesh.faces[f].length);
            let curve = area.tables.face_area.curve(f);
            for &z in &stages {
                let (eh, er) = face_section(curve, len, z, MANNING_ENGLISH_SCALE);
                let (uh, ur) = soa.tables.face_section(f, len, z, MANNING_ENGLISH_SCALE);
                let (hh, hr) = soa
                    .tables
                    .face_section_hinted(f, len, z, MANNING_ENGLISH_SCALE);
                for (h, r) in [(uh, ur), (hh, hr)] {
                    assert_eq!(h.area.to_bits(), eh.area.to_bits());
                    assert_eq!(h.perimeter.to_bits(), eh.perimeter.to_bits());
                    assert_eq!(h.manning_n.to_bits(), eh.manning_n.to_bits());
                    assert_eq!(r.to_bits(), er.to_bits());
                }
            }
        }
    }

    #[test]
    fn invert_cell_volume_round_trips_to_machine_precision() {
        let area = sample_flow_area();
        let soa = FlowAreaSoa::from_flow_area(&area).unwrap();
        for c in 0..soa.mesh.physical_cell_count {
            let sa = f64::from(soa.mesh.cell_surface_area[c]);
            let min_z = f64::from(soa.mesh.cell_min_elev[c]);
            let mut inv_hint = 0u8;
            let mut fwd_hint = 0u8;

            assert_eq!(
                soa.tables
                    .invert_cell_volume_with_hint(c, sa, -10.0, &mut inv_hint),
                min_z
            );
            assert_eq!(
                soa.tables
                    .invert_cell_volume_with_hint(c, sa, 0.0, &mut inv_hint),
                min_z
            );

            for &v in &[0.001, 5.0, 20.0, 75.5, 140.0, 300.0, 440.0, 450.0, 1234.5] {
                let z = soa
                    .tables
                    .invert_cell_volume_with_hint(c, sa, v, &mut inv_hint);
                let (v_back, slope) = soa.tables.cell_storage_with_hint(c, sa, z, &mut fwd_hint);
                let scale = v.abs().max(z.abs() * slope).max(1.0);
                let rel_err = (v_back - v).abs() / scale;
                assert!(
                    rel_err < 1e-14,
                    "cell {c} v={v} -> z={z} -> v_back={v_back} (rel_err={rel_err:.3e})"
                );
            }
        }
    }
}
