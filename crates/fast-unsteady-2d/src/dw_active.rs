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
    /// O(1) active-cell membership bitmap (replaces binary_search in `solve`).
    active_mask: Vec<bool>,
    /// Physical and ghost cells of the native grid, sorted.
    grid_cells: Vec<usize>,
    entries: Vec<usize>,
    excluded_couplings: Vec<usize>,
    matrix: CsrMatrix,
    rhs: Vec<f64>,
    delta: Vec<f64>,
}

/// What `select` depends on besides the fixed mesh, full pattern and backend: which cells are
/// wet (stage above the cell invert) or take in water from a source such as rain, the boundary
/// cells and the internal-structure cells.
#[derive(Default, PartialEq, Eq)]
struct Key {
    wet: Vec<u64>,
    boundaries: Vec<usize>,
    structures: Vec<usize>,
}

impl Key {
    /// `beds` holds the bed and `sources` the source rate of each physical cell.
    fn refresh(
        &mut self,
        beds: &[f64],
        stage: &[f64],
        sources: &[f64],
        boundaries: &[usize],
        structures: &[usize],
    ) {
        self.wet.clear();
        self.wet.resize(stage.len().div_ceil(64), 0);
        for ((word, stage), beds) in self
            .wet
            .iter_mut()
            .zip(stage.chunks(64))
            .zip(beds.chunks(64))
        {
            for (bit, (&elevation, &bed)) in stage.iter().zip(beds).enumerate() {
                *word |= u64::from(elevation > bed) << bit;
            }
        }
        for (word, sources) in self.wet.iter_mut().zip(sources.chunks(64)) {
            for (bit, &source) in sources.iter().enumerate() {
                *word |= u64::from(source > 0.0) << bit;
            }
        }
        self.boundaries.clear();
        self.boundaries.extend_from_slice(boundaries);
        self.structures.clear();
        self.structures.extend_from_slice(structures);
    }
}

/// The last step's active-domain selection, kept for the next step (`tuning::active_reuse`).
/// `select` is a pure function of the key for one mesh, full pattern and backend, so a step whose
/// wet set and boundary cells are unchanged reuses the structure (BFS halo, sub-pattern, entry
/// maps) instead of rebuilding it. The analysed linear solver is kept with it: a handle that
/// stays alive carries exactly the state a handle re-adopted from the pattern cache carries, and
/// results do not depend on whether the pattern cache hits (`--spd-cache-mb 0` gives the same
/// bits), so keeping it only removes the park, re-validation and, on large meshes, the oversize
/// re-analysis of every step.
#[derive(Default)]
pub(crate) struct ActiveCache {
    last: Option<Cached>,
    scratch: Key,
}

enum Cached {
    /// `select` returned no domain (grid over the size limit, or no solver for the backend).
    None(Key),
    /// A structure to lend to the next domain with the same key, with its analysed solver.
    Ready(Box<Structure>, Option<Box<dyn LinearSolver>>, bool),
}

impl ActiveCache {
    /// Return a domain's structure and solver for reuse by the next step.
    pub(crate) fn park(&mut self, domain: Option<ActiveDomain>) {
        if let Some(domain) = domain {
            let ActiveDomain {
                structure,
                solver,
                analyzed,
            } = domain;
            if crate::tuning::switches().active_reuse {
                self.last = Some(Cached::Ready(Box::new(structure), Some(solver), analyzed));
            }
        }
    }
}

impl ActiveDomain {
    /// [`Self::select`], reusing the previous step's structure when its key is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_cached(
        cache: &mut ActiveCache,
        mesh: &Mesh,
        beds: &[f64],
        stage: &[f64],
        sources: &[f64],
        boundaries: &[usize],
        structures: &[usize],
        full: &CsrPattern,
        backend: &str,
    ) -> Option<Self> {
        if !crate::tuning::switches().active_reuse {
            return Self::select(
                mesh, beds, stage, sources, boundaries, structures, full, backend,
            );
        }
        cache
            .scratch
            .refresh(beds, stage, sources, boundaries, structures);
        let recycled = match cache.last.take() {
            Some(Cached::None(last)) if last == cache.scratch => {
                cache.last = Some(Cached::None(last));
                return None;
            }
            Some(Cached::Ready(mut structure, kept, analyzed))
                if structure.key == cache.scratch =>
            {
                let (solver, analyzed) = match kept {
                    Some(solver) => (solver, analyzed),
                    None => (variable_pattern_solver(backend)?, false),
                };
                structure.delta.fill(0.0);
                return Some(Self {
                    structure: *structure,
                    solver,
                    analyzed,
                });
            }
            // On a miss recycle the previous key as the next step's scratch.
            Some(Cached::None(last)) => last,
            Some(Cached::Ready(structure, _, _)) => structure.key,
            None => Key::default(),
        };
        let key = std::mem::replace(&mut cache.scratch, recycled);
        match Self::select_with_key(mesh, boundaries, structures, full, backend, key) {
            Ok(domain) => Some(domain),
            Err(key) => {
                cache.last = Some(Cached::None(key));
                None
            }
        }
    }

    /// `beds` holds the bed of each physical cell: a cell is wet when its stage is above it.
    /// `sources` holds the source rate of each physical cell. HEC-RAS 7.0.2 seeds a dry cell that
    /// rain starts to fill like a wet one. Without it the solve would reach beyond the grid.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        mesh: &Mesh,
        beds: &[f64],
        stage: &[f64],
        sources: &[f64],
        boundaries: &[usize],
        structures: &[usize],
        full: &CsrPattern,
        backend: &str,
    ) -> Option<Self> {
        let mut key = Key::default();
        key.refresh(beds, stage, sources, boundaries, structures);
        Self::select_with_key(mesh, boundaries, structures, full, backend, key).ok()
    }

    /// The selection from a refreshed key; `Err` gives the key back when there is no domain.
    fn select_with_key(
        mesh: &Mesh,
        boundaries: &[usize],
        structures: &[usize],
        full: &CsrPattern,
        backend: &str,
        key: Key,
    ) -> Result<Self, Key> {
        let n = mesh.physical_cell_count;
        // The grid holds every cell the search reaches, and ghosts besides. A search that has
        // reached more cells than the size limit can only be refused, so it stops there.
        let limit = (mesh.cells.len() as f64 * MAX_INITIAL_ACTIVE_FRACTION) as usize;
        // The wet cells alone are reached before the search moves; past the limit the search
        // could only be refused.
        let wet: usize = key.wet.iter().map(|word| word.count_ones() as usize).sum();
        if wet > limit {
            return Err(key);
        }
        let mut levels = vec![u8::MAX; n];
        let mut queue = VecDeque::new();
        let mut reached = 0_usize;
        for (cell, level) in levels.iter_mut().enumerate() {
            if key.wet[cell / 64] >> (cell % 64) & 1 != 0 {
                *level = 0;
                queue.push_back(cell);
                reached += 1;
            }
        }
        // Native seeds the headwater and tailwater cells of internal (same-mesh) connections at
        // level 0, like wet cells; boundary-condition cells start one hop out.
        for &cell in structures {
            if levels[cell] != 0 {
                reached += usize::from(levels[cell] == u8::MAX);
                levels[cell] = 0;
                queue.push_back(cell);
            }
        }
        for &cell in boundaries {
            if levels[cell] != 0 {
                reached += usize::from(levels[cell] == u8::MAX);
                levels[cell] = 1;
                queue.push_back(cell);
            }
        }
        // Native keeps the full mesh when the candidate has no seeds (a dry area without
        // boundary-condition lines).
        if queue.is_empty() {
            return Err(key);
        }
        while let Some(cell) = queue.pop_front() {
            if reached > limit {
                return Err(key);
            }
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
                    reached += 1;
                }
            }
        }
        if reached > limit {
            return Err(key);
        }
        let cells: Vec<_> = (0..n).filter(|&cell| levels[cell] != u8::MAX).collect();
        let count = cells.len();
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
        if grid_cells.len() > limit {
            return Err(key);
        }
        let Some(solver) = variable_pattern_solver(backend) else {
            return Err(key);
        };
        let mut positions = vec![usize::MAX; n];
        let mut active_mask = vec![false; n];
        for (position, &cell) in cells.iter().enumerate() {
            positions[cell] = position;
            active_mask[cell] = true;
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
                active_mask,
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
                .zip(&this.active_mask)
                .any(|(&value, &active)| value != 0.0 && !active)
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
            .factor_solve_analyzed(&this.matrix, &this.rhs, &mut this.delta)
            .map_err(|error| error.to_string())?;
        delta.fill(0.0);
        for (&cell, &correction) in this.cells.iter().zip(&this.delta) {
            delta[cell] = correction;
        }
        Ok(true)
    }
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, OrientedFace};

    const BACKEND: &str = "faer-sparse-cholesky";
    /// The level beds of the strip.
    const BEDS: &[f64] = &[0.0; 100];
    /// No cell has a source.
    const NONE: &[f64] = &[0.0; 100];

    #[test]
    fn key_refresh_reuses_storage_and_clears_old_bits() {
        let mut key = Key::default();
        key.refresh(BEDS, &[1.0; 100], NONE, &[1, 2], &[3, 4]);
        assert_eq!(key.wet, [u64::MAX, (1 << 36) - 1]);
        let buffers = (
            key.wet.as_ptr(),
            key.boundaries.as_ptr(),
            key.structures.as_ptr(),
        );
        key.refresh(BEDS, &stage(100, 63..65), NONE, &[7], &[6]);
        assert_eq!(key.wet, [1 << 63, 1]);
        assert_eq!(key.boundaries, [7]);
        assert_eq!(key.structures, [6]);
        assert_eq!(
            buffers,
            (
                key.wet.as_ptr(),
                key.boundaries.as_ptr(),
                key.structures.as_ptr()
            )
        );
    }

    /// A strip of `n` physical cells with one ghost cell at each end. Face `i` joins
    /// cell `i - 1` to cell `i`; ghost `n` sits before cell 0 and ghost `n + 1` after cell `n - 1`.
    fn strip(n: usize) -> (Mesh, CsrPattern) {
        let face_count = n + 1;
        let faces = (0..face_count)
            .map(|i| Face {
                cells: [
                    if i == 0 { n } else { i - 1 },
                    if i == n { n + 1 } else { i },
                ],
                points: [2 * i, 2 * i + 1],
                unit_normal: [1.0, 0.0],
                length: 1.0,
                minimum_elevation: 0.0,
            })
            .collect();
        let face_points = (0..face_count)
            .flat_map(|i| [[i as f64, 0.0], [i as f64, 1.0]])
            .collect();
        let mut cell_faces = Vec::new();
        let mut cells = Vec::new();
        let mut push = |faces: &[(usize, i32)], center: f64| {
            let start = cell_faces.len();
            cell_faces.extend(
                faces
                    .iter()
                    .map(|&(face, orientation)| OrientedFace { face, orientation }),
            );
            cells.push(Cell {
                center: [center, 0.5],
                minimum_elevation: 0.0,
                surface_area: 1.0,
                faces: start..cell_faces.len(),
            });
        };
        for i in 0..n {
            push(&[(i, -1), (i + 1, 1)], i as f64 + 0.5);
        }
        push(&[(0, 1)], -0.5);
        push(&[(n, -1)], n as f64 + 0.5);
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, n, cell_faces);
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        for cell in 0..n {
            col_idx.push(cell);
            if cell + 1 < n {
                col_idx.push(cell + 1);
            }
            row_ptr.push(col_idx.len());
        }
        (
            mesh,
            CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
        )
    }

    fn stage(n: usize, wet: impl IntoIterator<Item = usize>) -> Vec<f64> {
        let mut stage = vec![0.0; n];
        for cell in wet {
            stage[cell] = 1.0;
        }
        stage
    }

    #[test]
    fn wet_cells_seed_the_grid_without_boundary_cells() {
        let (mesh, full) = strip(100);
        let wet = stage(100, [50]);
        let domain = ActiveDomain::select(&mesh, BEDS, &wet, NONE, &[], &[], &full, BACKEND)
            .expect("a small wet set is within the limit");
        assert_eq!(domain.structure.cells, (45..=55).collect::<Vec<_>>());
        assert_eq!(domain.percent(100), 11.0);
    }

    #[test]
    fn boundary_cells_seed_a_dry_area_one_hop_out() {
        let (mesh, full) = strip(100);
        let dry = stage(100, []);
        let domain = ActiveDomain::select(&mesh, BEDS, &dry, NONE, &[0], &[], &full, BACKEND)
            .expect("boundary seeds are within the limit");
        assert_eq!(domain.structure.cells, (0..5).collect::<Vec<_>>());
        // The fringe ghost before cell 0 belongs to the grid and its size.
        assert_eq!(domain.grid_cells(), &[0, 1, 2, 3, 4, 100]);
    }

    #[test]
    fn structure_cells_seed_a_dry_area_like_wet_cells() {
        let (mesh, full) = strip(100);
        // A same-mesh connection cell is a level-0 seed: five hops each way, not four.
        let dry = stage(100, []);
        let domain = ActiveDomain::select(&mesh, BEDS, &dry, NONE, &[], &[50], &full, BACKEND)
            .expect("structure seeds are within the limit");
        assert_eq!(domain.structure.cells, (45..=55).collect::<Vec<_>>());
        // A cell that is both a boundary and a structure cell keeps level 0.
        let both = ActiveDomain::select(&mesh, BEDS, &dry, NONE, &[0], &[0], &full, BACKEND)
            .expect("seeds are within the limit");
        assert_eq!(both.structure.cells, (0..=5).collect::<Vec<_>>());
    }

    #[test]
    fn a_dry_cell_that_rain_fills_seeds_the_grid_like_a_wet_one() {
        let (mesh, full) = strip(100);
        let dry = stage(100, []);
        let mut rain = vec![0.0; 100];
        rain[50] = 1e-9;
        let domain = ActiveDomain::select(&mesh, BEDS, &dry, &rain, &[0], &[], &full, BACKEND)
            .expect("a small grid");
        assert_eq!(
            domain.structure.cells,
            (0..5).chain(45..=55).collect::<Vec<_>>()
        );
        // The set is part of the cache key: rain that spreads chooses a new grid.
        let mut cache = ActiveCache::default();
        let mut cached = |rain: &[f64]| {
            let domain = ActiveDomain::select_cached(
                &mut cache,
                &mesh,
                BEDS,
                &dry,
                rain,
                &[],
                &[],
                &full,
                BACKEND,
            );
            let cells = domain.as_ref().map(|domain| domain.structure.cells.len());
            cache.park(domain);
            cells
        };
        assert_eq!(cached(&rain), Some(11));
        rain[51] = 1e-9;
        assert_eq!(cached(&rain), Some(12));
        assert_eq!(cached(NONE), None);
    }

    #[test]
    fn a_dry_area_without_seeds_keeps_the_full_mesh() {
        let (mesh, full) = strip(100);
        let mut cache = ActiveCache::default();
        let stage = stage(100, []);
        assert!(
            ActiveDomain::select(&mesh, BEDS, &stage, NONE, &[], &[], &full, BACKEND).is_none()
        );
        let cached = ActiveDomain::select_cached(
            &mut cache,
            &mesh,
            BEDS,
            &stage,
            NONE,
            &[],
            &[],
            &full,
            BACKEND,
        );
        assert!(cached.is_none());
    }

    #[test]
    fn a_wet_set_over_the_limit_is_refused_through_the_cache() {
        // 102 cells including ghosts: the limit is 30, and 31 wet cells exceed it before the
        // search moves.
        let (mesh, full) = strip(100);
        let mut cache = ActiveCache::default();
        let mut cached = |wet: &[f64]| {
            ActiveDomain::select_cached(
                &mut cache,
                &mesh,
                BEDS,
                wet,
                NONE,
                &[],
                &[],
                &full,
                BACKEND,
            )
        };
        let wet = stage(100, 0..31);
        assert!(ActiveDomain::select(&mesh, BEDS, &wet, NONE, &[], &[], &full, BACKEND).is_none());
        assert!(cached(&wet).is_none());
        // The same wet set again is the cached refusal.
        assert!(cached(&wet).is_none());
        // Twenty wet cells are within the limit through the cache as without it.
        let within = cached(&stage(100, 0..20));
        assert_eq!(within.map(|domain| domain.grid_cells().len()), Some(26));
    }

    #[test]
    fn the_limit_counts_physical_and_ghost_cells_of_all_mesh_cells() {
        // 102 cells including ghosts: the limit is trunc(0.3 * 102) = 30.
        let (mesh, full) = strip(100);
        // Cells 0..=24 plus the leading ghost: 26 grid cells, accepted.
        let select = |wet: std::ops::Range<usize>| {
            ActiveDomain::select(
                &mesh,
                BEDS,
                &stage(100, wet),
                NONE,
                &[],
                &[],
                &full,
                BACKEND,
            )
        };
        let accepted = select(0..20);
        assert_eq!(accepted.map(|domain| domain.grid_cells().len()), Some(26));
        // Cells 0..=29 plus the leading ghost: 31 grid cells, refused.
        assert!(select(0..25).is_none());
    }
}
