//! Native cell, face and interpolation masks for selection from the full grid.

use crate::mesh::Mesh;
use rayon::ThreadPool;
use std::sync::atomic::{AtomicUsize, Ordering};

const HALO_LAYERS: usize = 5;
const MAX_CELL_FRACTION: f64 = 0.3;

pub struct PartialGrid {
    pub cells: Vec<usize>,
    pub faces: Vec<usize>,
    pub nodes: Vec<usize>,
    pub face_mask: Vec<bool>,
    selected_cells: Vec<bool>,
    /// All marked cell indices (physical and ghost) where `selected_cells[c]` is true.
    selected_list: Vec<usize>,
}

/// Reusable scratch buffers for O(|active|) frontier BFS partial-grid expansion.
#[derive(Default)]
pub(super) struct PartialScratch {
    frontier: Vec<usize>,
    next_frontier: Vec<usize>,
    active_nodes: Vec<bool>,
    spare: Option<PartialGrid>,
}

impl PartialScratch {
    /// Return a `PartialGrid` whose masks can be recycled on the next selection.
    pub(super) fn recycle(&mut self, grid: PartialGrid) {
        self.spare = Some(grid);
    }

    fn take_clean_grid(&mut self, mesh: &Mesh) -> PartialGrid {
        match self.spare.take() {
            Some(mut grid)
                if grid.face_mask.len() == mesh.faces.len()
                    && grid.selected_cells.len() == mesh.cells.len() =>
            {
                for &f in &grid.faces {
                    grid.face_mask[f] = false;
                }
                for &c in &grid.selected_list {
                    grid.selected_cells[c] = false;
                }
                grid.cells.clear();
                grid.faces.clear();
                grid.nodes.clear();
                grid.selected_list.clear();
                grid
            }
            _ => PartialGrid {
                cells: Vec::new(),
                faces: Vec::new(),
                nodes: Vec::new(),
                face_mask: vec![false; mesh.faces.len()],
                selected_cells: vec![false; mesh.cells.len()],
                selected_list: Vec::new(),
            },
        }
    }
}

impl PartialGrid {
    /// Mark wet physical cells and the ghosts of prescribed boundary lines
    /// for the opening selection of a timestep.
    pub fn from_previous_stage(
        mesh: &Mesh,
        stage: &[f64],
        prescribed_faces: impl IntoIterator<Item = usize>,
    ) -> Result<Option<Self>, String> {
        let mut scratch = PartialScratch::default();
        Self::from_previous_stage_in(mesh, stage, prescribed_faces, &mut scratch)
    }

    pub(super) fn from_previous_stage_in(
        mesh: &Mesh,
        stage: &[f64],
        prescribed_faces: impl IntoIterator<Item = usize>,
        scratch: &mut PartialScratch,
    ) -> Result<Option<Self>, String> {
        if stage.len() != mesh.cells.len() {
            return Err("SWE-ELM partial selection needs physical and ghost stages".into());
        }
        let cap = (mesh.cells.len() as f64 * MAX_CELL_FRACTION) as usize;
        let mut grid = scratch.take_clean_grid(mesh);
        let mut exceeded = false;
        for (i, (&z, cell)) in stage[..mesh.physical_cell_count]
            .iter()
            .zip(&mesh.cells[..mesh.physical_cell_count])
            .enumerate()
        {
            if z > f64::from(cell.minimum_elevation) {
                grid.selected_cells[i] = true;
                grid.selected_list.push(i);
                if grid.selected_list.len() > cap {
                    exceeded = true;
                    break;
                }
            }
        }
        for face in prescribed_faces {
            let Some((physical, _)) = mesh.faces.get(face).and_then(|_| mesh.boundary_cell(face))
            else {
                scratch.recycle(grid);
                return Err(format!("invalid prescribed SWE-ELM face {face}"));
            };
            if !exceeded {
                let cells = mesh.faces[face].cells;
                let ghost = cells[usize::from(cells[0] == physical)];
                if !grid.selected_cells[ghost] {
                    grid.selected_cells[ghost] = true;
                    grid.selected_list.push(ghost);
                    if grid.selected_list.len() > cap {
                        exceeded = true;
                    }
                }
            }
        }
        if exceeded || grid.selected_list.is_empty() {
            scratch.recycle(grid);
            return Ok(None);
        }
        Ok(Self::expand_into(mesh, grid, cap, scratch))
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
        let mut scratch = PartialScratch::default();
        Self::after_sweep_in(mesh, None, before, after, tolerance, previous, &mut scratch)
    }

    #[allow(clippy::unnecessary_lazy_evaluations)]
    pub(super) fn after_sweep_in(
        mesh: &Mesh,
        workers: Option<&ThreadPool>,
        before: &[f64],
        after: &[f64],
        tolerance: f64,
        previous: Option<&Self>,
        scratch: &mut PartialScratch,
    ) -> Result<Option<Self>, String> {
        if before.len() != mesh.cells.len()
            || after.len() != before.len()
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err("invalid SWE-ELM partial selection stage or tolerance".into());
        }
        let cap = previous.map_or_else(
            || (mesh.cells.len() as f64 * MAX_CELL_FRACTION) as usize,
            |grid| (grid.selected_list.len() as f64 * MAX_CELL_FRACTION) as usize,
        );
        let mut grid = scratch.take_clean_grid(mesh);
        if let Some(prev) = previous {
            for &cell in &prev.selected_list {
                if (after[cell] - before[cell]).abs() > tolerance {
                    grid.selected_cells[cell] = true;
                    grid.selected_list.push(cell);
                    if grid.selected_list.len() > cap {
                        scratch.recycle(grid);
                        return Ok(None);
                    }
                }
            }
        } else if crate::par::pool_for(workers, before.len(), crate::par::Cost::Light).is_some() {
            let chunk_size = 4096usize;
            let n_chunks = before.len().div_ceil(chunk_size);
            let mut per_chunk: Vec<Vec<usize>> = vec![Vec::new(); n_chunks];
            let found = AtomicUsize::new(0);
            let out = crate::par::DisjointSlice::new(&mut per_chunk);
            let next = AtomicUsize::new(0);
            let pool = workers.unwrap();
            let scan = || loop {
                if found.load(Ordering::Relaxed) > cap {
                    break;
                }
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= n_chunks {
                    break;
                }
                let start = c * chunk_size;
                let end = (start + chunk_size).min(before.len());
                let mut local = Vec::new();
                for cell in start..end {
                    if (after[cell] - before[cell]).abs() > tolerance {
                        local.push(cell);
                    }
                }
                if !local.is_empty() {
                    let prev_total = found.fetch_add(local.len(), Ordering::Relaxed);
                    if prev_total + local.len() > cap {
                        break;
                    }
                    // SAFETY: each chunk index `c` is claimed at most once.
                    *unsafe { out.element(c) } = local;
                }
            };
            pool.in_place_scope(|scope| {
                for _ in 0..pool.current_num_threads() {
                    scope.spawn(|_| scan());
                }
                scan();
            });
            let total = found.load(Ordering::Relaxed);
            if total == 0 || total > cap {
                scratch.recycle(grid);
                return Ok(None);
            }
            for chunk in per_chunk {
                for cell in chunk {
                    grid.selected_cells[cell] = true;
                    grid.selected_list.push(cell);
                }
            }
        } else {
            for cell in 0..before.len() {
                if (after[cell] - before[cell]).abs() > tolerance {
                    grid.selected_cells[cell] = true;
                    grid.selected_list.push(cell);
                    if grid.selected_list.len() > cap {
                        scratch.recycle(grid);
                        return Ok(None);
                    }
                }
            }
        }
        if grid.selected_list.is_empty() {
            scratch.recycle(grid);
            return Ok(None);
        }
        Ok(Self::expand_into(mesh, grid, cap, scratch))
    }

    fn expand_into(
        mesh: &Mesh,
        mut grid: PartialGrid,
        cap: usize,
        scratch: &mut PartialScratch,
    ) -> Option<Self> {
        let seed_count = grid.selected_list.len();
        if seed_count == 0 || seed_count > cap {
            scratch.recycle(grid);
            return None;
        }
        // Synthetic unit-test meshes may leave ghost cells with empty `cell_faces`; fall back to
        // the full-face scan only in that case. Every real HDF mesh populates ghost adjacency.
        if mesh.cells[mesh.physical_cell_count..]
            .iter()
            .any(|c| c.faces.is_empty())
        {
            return Self::expand_fallback(mesh, grid, cap, scratch);
        }

        let frontier = &mut scratch.frontier;
        let next_frontier = &mut scratch.next_frontier;
        frontier.clear();
        frontier.extend_from_slice(&grid.selected_list);
        for _ in 0..HALO_LAYERS {
            next_frontier.clear();
            for &cell in frontier.iter() {
                for entry in mesh.cell_faces(cell) {
                    let f = entry.face;
                    if !grid.face_mask[f] {
                        grid.face_mask[f] = true;
                        grid.faces.push(f);
                    }
                    let [a, b] = mesh.faces[f].cells;
                    let other = if a == cell { b } else { a };
                    if !grid.selected_cells[other] {
                        grid.selected_cells[other] = true;
                        grid.selected_list.push(other);
                        if grid.selected_list.len() > cap {
                            scratch.recycle(grid);
                            return None;
                        }
                        next_frontier.push(other);
                    }
                }
            }
            if next_frontier.is_empty() {
                frontier.clear();
                break;
            }
            std::mem::swap(frontier, next_frontier);
        }

        // Boundary faces on the last halo layer also bring their ghost cells.
        for &cell in frontier.iter() {
            if cell < mesh.physical_cell_count {
                for entry in mesh.cell_faces(cell) {
                    let f = entry.face;
                    if let Some((_, sign)) = mesh.boundary_cell(f) {
                        if !grid.face_mask[f] {
                            grid.face_mask[f] = true;
                            grid.faces.push(f);
                        }
                        let ghost = mesh.faces[f].cells[usize::from(sign > 0)];
                        if !grid.selected_cells[ghost] {
                            grid.selected_cells[ghost] = true;
                            grid.selected_list.push(ghost);
                        }
                    }
                }
            }
        }
        if grid.selected_list.len() > cap {
            scratch.recycle(grid);
            return None;
        }

        let physical = mesh.physical_cell_count;
        grid.cells
            .extend(grid.selected_list.iter().copied().filter(|&c| c < physical));
        if grid.cells.is_empty() {
            scratch.recycle(grid);
            return None;
        }
        grid.cells.sort_unstable();
        grid.faces.sort_unstable();

        if scratch.active_nodes.len() != mesh.face_points.len() {
            scratch.active_nodes.clear();
            scratch.active_nodes.resize(mesh.face_points.len(), false);
        }
        for &f in &grid.faces {
            for node in mesh.faces[f].points {
                if !scratch.active_nodes[node] {
                    scratch.active_nodes[node] = true;
                    grid.nodes.push(node);
                }
            }
        }
        for &node in &grid.nodes {
            scratch.active_nodes[node] = false;
        }
        grid.nodes.sort_unstable();
        Some(grid)
    }

    fn expand_fallback(
        mesh: &Mesh,
        mut grid: PartialGrid,
        cap: usize,
        scratch: &mut PartialScratch,
    ) -> Option<Self> {
        let mut expanded = grid.selected_cells.clone();
        for _ in 0..HALO_LAYERS {
            for (i, face) in mesh.faces.iter().enumerate() {
                let [a, b] = face.cells;
                if grid.selected_cells[a] || grid.selected_cells[b] {
                    grid.face_mask[i] = true;
                    expanded[a] = true;
                    expanded[b] = true;
                }
            }
            if expanded.iter().filter(|&&flag| flag).count() > cap {
                return None;
            }
            if expanded == grid.selected_cells {
                break;
            }
            grid.selected_cells.copy_from_slice(&expanded);
        }
        grid.cells = grid.selected_cells[..mesh.physical_cell_count]
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i))
            .collect();
        if grid.cells.is_empty() {
            return None;
        }
        let mut active_nodes = vec![false; mesh.face_points.len()];
        for (i, face) in mesh.faces.iter().enumerate() {
            if let Some((cell, sign)) = mesh.boundary_cell(i)
                && grid.selected_cells[cell]
            {
                grid.face_mask[i] = true;
                let ghost = face.cells[usize::from(sign > 0)];
                grid.selected_cells[ghost] = true;
            }
            if grid.face_mask[i] {
                grid.faces.push(i);
                for node in face.points {
                    active_nodes[node] = true;
                }
            }
        }
        grid.selected_list = grid
            .selected_cells
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i))
            .collect();
        if grid.selected_list.len() > cap {
            scratch.recycle(grid);
            return None;
        }
        grid.nodes = active_nodes
            .into_iter()
            .enumerate()
            .filter_map(|(i, flag)| flag.then_some(i))
            .collect();
        Some(grid)
    }
}

#[cfg(test)]
mod tests {
    use super::{PartialGrid, PartialScratch};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Build an `nx` x `ny` Cartesian grid with ghost cells along all four outer edges
    /// and complete `cell.faces` adjacency lists (including ghost cells), like an HDF mesh.
    fn grid_mesh_with_ghosts(nx: usize, ny: usize) -> Mesh {
        let physical = nx * ny;
        let mut cells: Vec<Cell> = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                cells.push(Cell {
                    center: [x as f64 + 0.5, y as f64 + 0.5],
                    minimum_elevation: 0.0,
                    surface_area: 1.0,
                    faces: 0..0,
                });
            }
        }
        let mut points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                points.push([x as f64, y as f64]);
            }
        }
        let pid = |x: usize, y: usize| y * (nx + 1) + x;
        let cid = |x: usize, y: usize| y * nx + x;
        let mut faces = Vec::new();
        let mut add_ghost = |cx: f64, cy: f64| -> usize {
            let id = cells.len();
            cells.push(Cell {
                center: [cx, cy],
                minimum_elevation: 0.0,
                surface_area: 0.0,
                faces: 0..0,
            });
            id
        };
        // Vertical faces
        for y in 0..ny {
            for x in 0..=nx {
                let (left, right) = if x == 0 {
                    (add_ghost(-0.5, y as f64 + 0.5), cid(0, y))
                } else if x == nx {
                    (cid(nx - 1, y), add_ghost(nx as f64 + 0.5, y as f64 + 0.5))
                } else {
                    (cid(x - 1, y), cid(x, y))
                };
                faces.push(Face {
                    cells: [left, right],
                    points: [pid(x, y), pid(x, y + 1)],
                    unit_normal: [1.0, 0.0],
                    length: 1.0,
                    minimum_elevation: 0.0,
                });
            }
        }
        // Horizontal faces
        for y in 0..=ny {
            for x in 0..nx {
                let (left, right) = if y == 0 {
                    (add_ghost(x as f64 + 0.5, -0.5), cid(x, 0))
                } else if y == ny {
                    (cid(x, ny - 1), add_ghost(x as f64 + 0.5, ny as f64 + 0.5))
                } else {
                    (cid(x, y - 1), cid(x, y))
                };
                faces.push(Face {
                    cells: [left, right],
                    points: [pid(x, y), pid(x + 1, y)],
                    unit_normal: [0.0, 1.0],
                    length: 1.0,
                    minimum_elevation: 0.0,
                });
            }
        }
        let mut adj: Vec<Vec<OrientedFace>> = vec![Vec::new(); cells.len()];
        for (f, face) in faces.iter().enumerate() {
            adj[face.cells[0]].push(OrientedFace {
                face: f,
                orientation: 1,
            });
            adj[face.cells[1]].push(OrientedFace {
                face: f,
                orientation: -1,
            });
        }
        let mut cell_faces = Vec::new();
        for (c, list) in adj.into_iter().enumerate() {
            let start = cell_faces.len();
            cell_faces.extend(list);
            cells[c].faces = start..cell_faces.len();
        }
        Mesh::with_edge_vectors(cells, faces, points, physical, cell_faces)
    }

    fn assert_grids_equal(a: Option<PartialGrid>, b: Option<PartialGrid>) {
        match (a, b) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.cells, b.cells);
                assert_eq!(a.faces, b.faces);
                assert_eq!(a.nodes, b.nodes);
                assert_eq!(a.face_mask, b.face_mask);
                assert_eq!(a.selected_cells, b.selected_cells);
                let mut a_sel = a.selected_list;
                let mut b_sel = b.selected_list;
                a_sel.sort_unstable();
                b_sel.sort_unstable();
                assert_eq!(a_sel, b_sel);
            }
            (a, b) => panic!("grid mismatch: is_some=({}, {})", a.is_some(), b.is_some()),
        }
    }

    #[test]
    fn bfs_partial_expansion_matches_fallback_across_recycling() {
        let mesh = grid_mesh_with_ghosts(24, 24);
        let cap = (mesh.cells.len() as f64 * super::MAX_CELL_FRACTION) as usize;
        let mut scratch = PartialScratch::default();
        // Test interior seed, corner/boundary seed, multi-seed, cap-exceeded, and empty.
        let seed_sets: &[&[usize]] = &[
            &[12 * 24 + 12],
            &[0],
            &[0, 23, 12 * 24 + 12],
            &(0..220).collect::<Vec<_>>(),
            &[],
        ];
        for seeds in seed_sets {
            let mut g_bfs = scratch.take_clean_grid(&mesh);
            for &c in *seeds {
                g_bfs.selected_cells[c] = true;
                g_bfs.selected_list.push(c);
            }
            let mut g_fb = PartialScratch::default().take_clean_grid(&mesh);
            for &c in *seeds {
                g_fb.selected_cells[c] = true;
                g_fb.selected_list.push(c);
            }
            let res_bfs = PartialGrid::expand_into(&mesh, g_bfs, cap, &mut scratch);
            let mut fb_scratch = PartialScratch::default();
            let res_fb = PartialGrid::expand_fallback(&mesh, g_fb, cap, &mut fb_scratch);
            assert_grids_equal(
                res_bfs.as_ref().map(|g| PartialGrid {
                    cells: g.cells.clone(),
                    faces: g.faces.clone(),
                    nodes: g.nodes.clone(),
                    face_mask: g.face_mask.clone(),
                    selected_cells: g.selected_cells.clone(),
                    selected_list: g.selected_list.clone(),
                }),
                res_fb,
            );
            if let Some(grid) = res_bfs {
                scratch.recycle(grid);
            }
        }
    }

    #[test]
    fn parallel_after_sweep_matches_serial_with_and_without_previous() {
        let mesh = grid_mesh_with_ghosts(24, 24);
        let before = vec![0.0; mesh.cells.len()];
        let mut after = vec![0.0; mesh.cells.len()];
        after[5] = 0.05;
        after[12 * 24 + 12] = 0.1;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("pool");

        let prev = PartialGrid::from_previous_stage(&mesh, &after, std::iter::empty())
            .expect("prev")
            .expect("partial");

        crate::par::force_parallel(true);
        let serial_full = PartialGrid::after_sweep_in(
            &mesh,
            None,
            &before,
            &after,
            1e-3,
            None,
            &mut PartialScratch::default(),
        )
        .expect("serial full");
        let par_full = PartialGrid::after_sweep_in(
            &mesh,
            Some(&pool),
            &before,
            &after,
            1e-3,
            None,
            &mut PartialScratch::default(),
        )
        .expect("par full");
        assert_grids_equal(serial_full, par_full);

        let serial_prev = PartialGrid::after_sweep_in(
            &mesh,
            None,
            &before,
            &after,
            1e-3,
            Some(&prev),
            &mut PartialScratch::default(),
        )
        .expect("serial prev");
        let par_prev = PartialGrid::after_sweep_in(
            &mesh,
            Some(&pool),
            &before,
            &after,
            1e-3,
            Some(&prev),
            &mut PartialScratch::default(),
        )
        .expect("par prev");
        crate::par::force_parallel(false);
        assert_grids_equal(serial_prev, par_prev);
    }
}
