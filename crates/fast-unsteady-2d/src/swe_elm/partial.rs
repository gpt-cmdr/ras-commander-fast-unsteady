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
                // Boundary faces on the last halo layer also bring their ghost cells.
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
        Some(Self {
            cells,
            faces,
            nodes,
            face_mask,
            selected_cells: marked,
        })
    }
}
