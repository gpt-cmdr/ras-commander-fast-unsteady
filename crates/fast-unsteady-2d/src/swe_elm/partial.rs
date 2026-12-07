//! Native cell, face and interpolation masks for selection from the full grid.

use crate::mesh::Mesh;

const HALO_LAYERS: usize = 5;
const MAX_CELL_FRACTION: f64 = 0.3;

pub struct PartialGrid {
    pub cells: Vec<usize>,
    pub faces: Vec<usize>,
    pub nodes: Vec<usize>,
    pub face_mask: Vec<bool>,
    selected_cells: Vec<bool>,
}

impl PartialGrid {
    /// Mark wet physical cells and the ghosts of prescribed boundary lines
    /// for the opening selection of a timestep.
    pub fn from_previous_stage(
        mesh: &Mesh,
        stage: &[f64],
        prescribed_faces: impl IntoIterator<Item = usize>,
    ) -> Result<Option<Self>, String> {
        if stage.len() != mesh.cells.len() {
            return Err("SWE-ELM partial selection needs physical and ghost stages".into());
        }
        let mut marked = vec![false; mesh.cells.len()];
        for (i, flag) in marked[..mesh.physical_cell_count].iter_mut().enumerate() {
            *flag = stage[i] > f64::from(mesh.cells[i].minimum_elevation);
        }
        for face in prescribed_faces {
            let Some((physical, _)) = mesh.faces.get(face).and_then(|_| mesh.boundary_cell(face))
            else {
                return Err(format!("invalid prescribed SWE-ELM face {face}"));
            };
            let cells = mesh.faces[face].cells;
            let ghost = cells[usize::from(cells[0] == physical)];
            marked[ghost] = true;
        }
        let cap = (mesh.cells.len() as f64 * MAX_CELL_FRACTION) as usize;
        Ok(Self::expand(mesh, marked, cap))
    }

    /// Select again from a full-grid iterate. Subtract the rounded stages,
    /// including ghost stages, to get the cell-wise change.
    pub fn from_stage_change(
        mesh: &Mesh,
        before: &[f64],
        after: &[f64],
        tolerance: f64,
    ) -> Result<Option<Self>, String> {
        Self::after_sweep(mesh, before, after, tolerance, None)
    }

    pub(super) fn after_sweep(
        mesh: &Mesh,
        before: &[f64],
        after: &[f64],
        tolerance: f64,
        previous: Option<&Self>,
    ) -> Result<Option<Self>, String> {
        if before.len() != mesh.cells.len()
            || after.len() != before.len()
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err("invalid SWE-ELM partial selection stage or tolerance".into());
        }
        let marked = before
            .iter()
            .zip(after)
            .enumerate()
            .map(|(cell, (&before, &after))| {
                previous.is_none_or(|grid| grid.selected_cells[cell])
                    && (after - before).abs() > tolerance
            })
            .collect();
        let cap = previous.map_or_else(
            || (mesh.cells.len() as f64 * MAX_CELL_FRACTION) as usize,
            |grid| {
                let count = grid.selected_cells.iter().filter(|&&cell| cell).count();
                (count as f64 * MAX_CELL_FRACTION) as usize
            },
        );
        Ok(Self::expand(mesh, marked, cap))
    }

    fn expand(mesh: &Mesh, mut marked: Vec<bool>, cap: usize) -> Option<Self> {
        let mut frontier: Vec<usize> = marked
            .iter()
            .enumerate()
            .filter_map(|(cell, &flag)| flag.then_some(cell))
            .collect();
        let mut marked_count = frontier.len();
        if marked_count == 0 || marked_count > cap {
            return None;
        }

        let mut face_mask = vec![false; mesh.faces.len()];
        let mut faces = Vec::new();
        let mut selected_physical = Vec::new();
        for &cell in &frontier {
            if cell < mesh.physical_cell_count {
                selected_physical.push(cell);
            }
        }
        let mut next_frontier = Vec::new();

        // Adjacency-driven frontier BFS over `mesh.cell_faces(cell)` (replaces 5 full scans of
        // `mesh.faces`). Each layer expands only cells added in the previous layer.
        for _ in 0..HALO_LAYERS {
            next_frontier.clear();
            for &cell in &frontier {
                for entry in mesh.cell_faces(cell) {
                    let face_idx = entry.face;
                    if !face_mask[face_idx] {
                        face_mask[face_idx] = true;
                        faces.push(face_idx);
                    }
                    let [a, b] = mesh.faces[face_idx].cells;
                    let other = if a == cell { b } else { a };
                    if !marked[other] {
                        marked[other] = true;
                        marked_count += 1;
                        if marked_count > cap {
                            return None;
                        }
                        if other < mesh.physical_cell_count {
                            selected_physical.push(other);
                        }
                        next_frontier.push(other);
                    }
                }
            }
            if next_frontier.is_empty() {
                frontier.clear();
                break;
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }

        if selected_physical.is_empty() {
            return None;
        }
        // Boundary faces on the last halo layer also bring their ghost cells.
        for &cell in &frontier {
            if cell < mesh.physical_cell_count {
                for entry in mesh.cell_faces(cell) {
                    let face_idx = entry.face;
                    if let Some((_, sign)) = mesh.boundary_cell(face_idx) {
                        if !face_mask[face_idx] {
                            face_mask[face_idx] = true;
                            faces.push(face_idx);
                        }
                        let ghost = mesh.faces[face_idx].cells[usize::from(sign > 0)];
                        if !marked[ghost] {
                            marked[ghost] = true;
                            marked_count += 1;
                            if marked_count > cap {
                                return None;
                            }
                        }
                    }
                }
            }
        }

        selected_physical.sort_unstable();
        faces.sort_unstable();

        let mut active_nodes = vec![false; mesh.face_points.len()];
        let mut nodes = Vec::new();
        for &face_idx in &faces {
            for node in mesh.faces[face_idx].points {
                if !active_nodes[node] {
                    active_nodes[node] = true;
                    nodes.push(node);
                }
            }
        }
        nodes.sort_unstable();

        Some(Self {
            cells: selected_physical,
            faces,
            nodes,
            face_mask,
            selected_cells: marked,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, OrientedFace};

    /// Reference 5-pass full-face scan implementation used to prove 1:1 exact equivalence.
    fn expand_reference(mesh: &Mesh, mut marked: Vec<bool>, cap: usize) -> Option<PartialGrid> {
        let seed_count = marked.iter().filter(|&&flag| flag).count();
        if seed_count == 0 || seed_count > cap {
            return None;
        }
        let mut face_mask = vec![false; mesh.faces.len()];
        let mut expanded = marked.clone();
        for _ in 0..HALO_LAYERS {
            for (i, face) in mesh.faces.iter().enumerate() {
                let [a, b] = face.cells;
                if marked[a] || marked[b] {
                    face_mask[i] = true;
                    expanded[a] = true;
                    expanded[b] = true;
                }
            }
            if expanded.iter().filter(|&&flag| flag).count() > cap {
                return None;
            }
            if expanded == marked {
                break;
            }
            marked.copy_from_slice(&expanded);
        }
        let cells = marked[..mesh.physical_cell_count]
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i))
            .collect::<Vec<_>>();
        if cells.is_empty() {
            return None;
        }
        let mut faces = Vec::new();
        let mut active_nodes = vec![false; mesh.face_points.len()];
        for (i, face) in mesh.faces.iter().enumerate() {
            if let Some((cell, sign)) = mesh.boundary_cell(i)
                && marked[cell]
            {
                face_mask[i] = true;
                let ghost = face.cells[usize::from(sign > 0)];
                marked[ghost] = true;
            }
            if face_mask[i] {
                faces.push(i);
                for node in face.points {
                    active_nodes[node] = true;
                }
            }
        }
        if marked.iter().filter(|&&cell| cell).count() > cap {
            return None;
        }
        let nodes = active_nodes
            .into_iter()
            .enumerate()
            .filter_map(|(i, flag)| flag.then_some(i))
            .collect();
        Some(PartialGrid {
            cells,
            faces,
            nodes,
            face_mask,
            selected_cells: marked,
        })
    }

    /// Build a `rows x cols` rectangular quad mesh with exterior boundary ghost cells.
    fn quad_grid_mesh(rows: usize, cols: usize) -> Mesh {
        let physical = rows * cols;
        let mut face_points = Vec::with_capacity((rows + 1) * (cols + 1));
        for r in 0..=rows {
            for c in 0..=cols {
                face_points.push([c as f64 * 10.0, r as f64 * 10.0]);
            }
        }
        let pt = |r: usize, c: usize| r * (cols + 1) + c;
        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); physical];
        let mut ghost_centers = Vec::new();
        let mut add_face = |a: usize, b: usize, p0: usize, p1: usize, normal: [f32; 2]| {
            let need = a.max(b) + 1;
            if cell_face_lists.len() < need {
                cell_face_lists.resize_with(need, Vec::new);
            }
            let id = faces.len();
            faces.push(Face {
                cells: [a, b],
                points: [p0, p1],
                unit_normal: normal,
                length: 10.0,
                minimum_elevation: 0.0,
            });
            cell_face_lists[a].push(OrientedFace {
                face: id,
                orientation: 1,
            });
            cell_face_lists[b].push(OrientedFace {
                face: id,
                orientation: -1,
            });
        };

        // Interior vertical faces
        for r in 0..rows {
            for c in 0..cols - 1 {
                let a = r * cols + c;
                let b = r * cols + (c + 1);
                add_face(a, b, pt(r, c + 1), pt(r + 1, c + 1), [1.0, 0.0]);
            }
        }
        // Interior horizontal faces
        for r in 0..rows - 1 {
            for c in 0..cols {
                let a = r * cols + c;
                let b = (r + 1) * cols + c;
                add_face(a, b, pt(r + 1, c), pt(r + 1, c + 1), [0.0, 1.0]);
            }
        }
        // Perimeter boundary faces with one ghost cell per boundary face
        let mut add_boundary = |cell: usize, p0: usize, p1: usize, normal: [f32; 2], flip: bool| {
            let ghost = physical + ghost_centers.len();
            ghost_centers.push([0.0, 0.0]);
            if flip {
                add_face(ghost, cell, p0, p1, normal);
            } else {
                add_face(cell, ghost, p0, p1, normal);
            }
        };
        for r in 0..rows {
            add_boundary(r * cols, pt(r, 0), pt(r + 1, 0), [-1.0, 0.0], true);
            add_boundary(
                r * cols + cols - 1,
                pt(r, cols),
                pt(r + 1, cols),
                [1.0, 0.0],
                false,
            );
        }
        for c in 0..cols {
            add_boundary(c, pt(0, c), pt(0, c + 1), [0.0, -1.0], true);
            add_boundary(
                (rows - 1) * cols + c,
                pt(rows, c),
                pt(rows, c + 1),
                [0.0, 1.0],
                false,
            );
        }

        let mut cells = Vec::with_capacity(cell_face_lists.len());
        let mut cell_faces = Vec::new();
        for (i, list) in cell_face_lists.into_iter().enumerate() {
            let start = cell_faces.len();
            cell_faces.extend(list);
            let end = cell_faces.len();
            let center = if i < physical {
                let r = i / cols;
                let c = i % cols;
                [c as f64 * 10.0 + 5.0, r as f64 * 10.0 + 5.0]
            } else {
                ghost_centers[i - physical]
            };
            cells.push(Cell {
                center,
                minimum_elevation: 0.0,
                surface_area: 100.0,
                faces: start..end,
            });
        }
        Mesh::with_edge_vectors(cells, faces, face_points, physical, cell_faces)
    }

    #[test]
    fn frontier_bfs_matches_full_face_scan_on_multilayer_mesh() {
        let mesh = quad_grid_mesh(24, 24);
        let total = mesh.cells.len();
        let cap = (total as f64 * MAX_CELL_FRACTION) as usize;

        // Test 1: interior seed far from boundary
        let mut s1 = vec![false; total];
        s1[12 * 24 + 12] = true;
        // Test 2: corner seed hitting boundary ghosts on layer 0..5
        let mut s2 = vec![false; total];
        s2[0] = true;
        // Test 3: seed 5 hops from boundary so final halo layer triggers last-layer ghost marking
        let mut s3 = vec![false; total];
        s3[5 * 24 + 5] = true;
        // Test 4: ghost cell seed + physical seed
        let mut s4 = vec![false; total];
        s4[mesh.physical_cell_count] = true;
        s4[2 * 24 + 3] = true;
        // Test 5: large seed set exceeding cap
        let mut s5 = vec![false; total];
        for i in 0..40 {
            s5[i * 10] = true;
        }

        for (idx, seeds) in [s1, s2, s3, s4, s5].into_iter().enumerate() {
            let expected = expand_reference(&mesh, seeds.clone(), cap);
            let actual = PartialGrid::expand(&mesh, seeds, cap);
            match (expected, actual) {
                (None, None) => {}
                (Some(e), Some(a)) => {
                    assert_eq!(a.cells, e.cells, "case {idx}: cells");
                    assert_eq!(a.faces, e.faces, "case {idx}: faces");
                    assert_eq!(a.nodes, e.nodes, "case {idx}: nodes");
                    assert_eq!(a.face_mask, e.face_mask, "case {idx}: face_mask");
                    assert_eq!(
                        a.selected_cells, e.selected_cells,
                        "case {idx}: selected_cells"
                    );
                }
                (e, a) => panic!(
                    "case {idx}: Some/None mismatch: expected={} actual={}",
                    e.is_some(),
                    a.is_some()
                ),
            }
        }
    }
}
