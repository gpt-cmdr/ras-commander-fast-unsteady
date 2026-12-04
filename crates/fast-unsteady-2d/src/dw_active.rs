//! Physical cells retained by the initial diffusion-wave active domain.

use crate::dw_partial::variable_pattern_solver;
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;

const WET_HOPS: u8 = 5;
// Native compares the candidate's physical and ghost cells with this fraction of all mesh cells,
// ghosts included. It is qualified against the p19 and active Muncie active-cell series.
const MAX_INITIAL_ACTIVE_FRACTION: f64 = 0.3;

pub(crate) struct ActiveDomain {
    structure: Structure,
    solver: Box<dyn LinearSolver>,
    analyzed: bool,
}

/// Everything `select` derives from the wet set and the boundary cells, plus work arrays.
struct Structure {
    key: Key,
    cells: Vec<usize>,
    /// Physical and ghost cells of the native grid, sorted.
    grid_cells: Vec<usize>,
    entries: Vec<usize>,
    excluded_couplings: Vec<usize>,
    matrix: CsrMatrix,
    rhs: Vec<f64>,
    delta: Vec<f64>,
}

/// What `select` depends on besides the fixed mesh, full pattern and backend: which cells are
/// wet (stage above the cell invert) and the boundary cells.
#[derive(PartialEq, Eq)]
struct Key {
    wet: Vec<u64>,
    boundaries: Vec<usize>,
}

impl Key {
    fn new(mesh: &Mesh, stage: &[f64], boundaries: &[usize]) -> Self {
        let mut wet = vec![0u64; stage.len().div_ceil(64)];
        for (cell, &elevation) in stage.iter().enumerate() {
            if elevation > f64::from(mesh.cells[cell].minimum_elevation) {
                wet[cell / 64] |= 1 << (cell % 64);
            }
        }
        Self {
            wet,
            boundaries: boundaries.to_vec(),
        }
    }
}

/// The last step's active-domain selection, kept for the next step (`tuning::active_reuse`).
/// `select` is a pure function of the key for one mesh, full pattern and backend, so a step whose
/// wet set and boundary cells are unchanged reuses the structure (BFS halo, sub-pattern, entry
/// maps) instead of rebuilding it. The linear solver is still created and dropped exactly where it
/// was before, so the solver call sequence is unchanged.
#[derive(Default)]
pub(crate) struct ActiveCache {
    last: Option<Cached>,
}

enum Cached {
    /// `select` returned no domain (grid over the size limit, or no solver for the backend).
    None(Key),
    /// A structure to lend to the next domain with the same key.
    Ready(Box<Structure>),
}

impl ActiveCache {
    /// Return a domain's structure for reuse; its solver is dropped here.
    pub(crate) fn park(&mut self, domain: Option<ActiveDomain>) {
        if let Some(domain) = domain {
            let ActiveDomain {
                structure, solver, ..
            } = domain;
            drop(solver);
            if crate::tuning::switches().active_reuse {
                self.last = Some(Cached::Ready(Box::new(structure)));
            }
        }
    }
}

impl ActiveDomain {
    /// [`Self::select`], reusing the previous step's structure when its key is unchanged.
    pub(crate) fn select_cached(
        cache: &mut ActiveCache,
        mesh: &Mesh,
        stage: &[f64],
        boundaries: &[usize],
        full: &CsrPattern,
        backend: &str,
    ) -> Option<Self> {
        if !crate::tuning::switches().active_reuse {
            return Self::select(mesh, stage, boundaries, full, backend);
        }
        if boundaries.is_empty() {
            return None;
        }
        let key = Key::new(mesh, stage, boundaries);
        match cache.last.take() {
            Some(Cached::None(last)) if last == key => {
                cache.last = Some(Cached::None(last));
                return None;
            }
            Some(Cached::Ready(mut structure)) if structure.key == key => {
                let solver = variable_pattern_solver(backend)?;
                structure.delta.fill(0.0);
                return Some(Self {
                    structure: *structure,
                    solver,
                    analyzed: false,
                });
            }
            _ => {}
        }
        match Self::select_with_key(mesh, stage, boundaries, full, backend, key) {
            Ok(domain) => Some(domain),
            Err(key) => {
                cache.last = Some(Cached::None(key));
                None
            }
        }
    }

    pub(crate) fn select(
        mesh: &Mesh,
        stage: &[f64],
        boundaries: &[usize],
        full: &CsrPattern,
        backend: &str,
    ) -> Option<Self> {
        if boundaries.is_empty() {
            return None;
        }
        let key = Key {
            wet: Vec::new(),
            boundaries: Vec::new(),
        };
        Self::select_with_key(mesh, stage, boundaries, full, backend, key).ok()
    }

    /// The selection; `Err` gives the key back when there is no domain.
    fn select_with_key(
        mesh: &Mesh,
        stage: &[f64],
        boundaries: &[usize],
        full: &CsrPattern,
        backend: &str,
        key: Key,
    ) -> Result<Self, Key> {
        let n = mesh.physical_cell_count;
        let mut levels = vec![u8::MAX; n];
        let mut queue = VecDeque::new();
        for (cell, &elevation) in stage.iter().enumerate() {
            if elevation > f64::from(mesh.cells[cell].minimum_elevation) {
                levels[cell] = 0;
                queue.push_back(cell);
            }
        }
        for &cell in boundaries {
            if levels[cell] != 0 {
                levels[cell] = 1;
                queue.push_back(cell);
            }
        }
        while let Some(cell) = queue.pop_front() {
            let distance = levels[cell];
            if distance == WET_HOPS {
                break;
            }
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if other < n && levels[other] == u8::MAX {
                    levels[other] = distance + 1;
                    queue.push_back(other);
                }
            }
        }
        let cells: Vec<_> = (0..n).filter(|&cell| levels[cell] != u8::MAX).collect();
        let count = cells.len();
        // Native marks ghost cells too: each one reached from a cell that still expands.
        let mut ghosts: Vec<usize> = cells
            .iter()
            .filter(|&&cell| levels[cell] < WET_HOPS)
            .flat_map(|&cell| {
                mesh.cell_faces(cell).iter().filter_map(move |entry| {
                    let [a, b] = mesh.faces[entry.face].cells;
                    let other = if a == cell { b } else { a };
                    (other >= n).then_some(other)
                })
            })
            .collect();
        ghosts.sort_unstable();
        ghosts.dedup();
        // The native grid also carries the ghosts of fringe cells. They count toward the
        // size limit, and a later local grid may seed them.
        let mut grid_cells = cells.clone();
        grid_cells.extend(cells.iter().flat_map(|&cell| {
            mesh.cell_faces(cell).iter().filter_map(move |entry| {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                (other >= n).then_some(other)
            })
        }));
        grid_cells.sort_unstable();
        grid_cells.dedup();
        let limit = (mesh.cells.len() as f64 * MAX_INITIAL_ACTIVE_FRACTION) as usize;
        if grid_cells.len() > limit {
            return Err(key);
        }
        let Some(solver) = variable_pattern_solver(backend) else {
            return Err(key);
        };
        let mut positions = vec![usize::MAX; n];
        for (position, &cell) in cells.iter().enumerate() {
            positions[cell] = position;
        }
        let mut pattern = CsrPattern {
            n: count,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let mut entries = Vec::new();
        let mut excluded_couplings = Vec::new();
        for cell in 0..n {
            let start = full.row_ptr[cell];
            let columns = &full.col_idx[start..full.row_ptr[cell + 1]];
            for (offset, &column) in columns.iter().enumerate() {
                let entry = start + offset;
                match (positions[cell], positions[column]) {
                    (usize::MAX, usize::MAX) => {}
                    (usize::MAX, _) | (_, usize::MAX) => excluded_couplings.push(entry),
                    (_, position) => {
                        pattern.col_idx.push(position);
                        entries.push(entry);
                    }
                }
            }
            if positions[cell] != usize::MAX {
                pattern.row_ptr.push(entries.len());
            }
        }
        let matrix = CsrMatrix {
            values: vec![0.0; entries.len()],
            pattern,
        };
        Ok(Self {
            structure: Structure {
                key,
                cells,
                grid_cells,
                entries,
                excluded_couplings,
                matrix,
                rhs: vec![0.0; count],
                delta: vec![0.0; count],
            },
            solver,
            analyzed: false,
        })
    }

    /// The physical and ghost cells that a later local grid selection may seed.
    pub(crate) fn grid_cells(&self) -> &[usize] {
        &self.structure.grid_cells
    }

    pub(crate) fn percent(&self, total: usize) -> f32 {
        (100.0 * (self.structure.cells.len() as f64 / total as f64)) as f32
    }

    pub(crate) fn solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        delta: &mut [f64],
    ) -> Result<bool, String> {
        let Self {
            structure: this,
            solver,
            analyzed,
        } = self;
        // Use the full domain if a source or a nonzero coupling reaches beyond the halo.
        if this
            .excluded_couplings
            .iter()
            .any(|&entry| matrix.values[entry] != 0.0)
            || rhs
                .iter()
                .enumerate()
                .any(|(cell, &value)| value != 0.0 && this.cells.binary_search(&cell).is_err())
        {
            return Ok(false);
        }
        if !*analyzed {
            solver
                .analyze(&this.matrix.pattern)
                .map_err(|error| error.to_string())?;
            *analyzed = true;
        }
        for (value, &entry) in this.matrix.values.iter_mut().zip(&this.entries) {
            *value = matrix.values[entry];
        }
        for (value, &cell) in this.rhs.iter_mut().zip(&this.cells) {
            *value = rhs[cell];
        }
        solver
            .factor_solve(&this.matrix, &this.rhs, &mut this.delta)
            .map_err(|error| error.to_string())?;
        delta.fill(0.0);
        for (&cell, &correction) in this.cells.iter().zip(&this.delta) {
            delta[cell] = correction;
        }
        Ok(true)
    }
}
