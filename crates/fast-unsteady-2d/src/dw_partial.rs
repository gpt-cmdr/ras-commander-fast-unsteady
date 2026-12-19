//! Local corrections after the full DW solve isolates a persistent stage change.

use crate::dw::{
    FaceTerm, PreparedFaces, RESIDUAL_AREA_FRACTION, StageFace, StepControls, add_late_source,
    update_maximum,
};
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;
use std::ffi::OsStr;
#[cfg(feature = "faer")]
use std::sync::OnceLock;

const FRINGE: u8 = 5;
/// Native `PARTIAL_GRID_FRACTION_DW`, read at run time from the solver controls.
const PARTIAL_FRACTION: f64 = 0.3;
const OUTSIDE: u8 = u8::MAX;
/// Switch for an assumption, off by default: the ghost of a face with an imposed stage never
/// seeds the local re-solve grid.
pub const IMPOSED_GHOSTS_DO_NOT_SEED_ENV: &str = "FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED";
/// Opt-out switch for the one-shot component-split faer local-grid solver (`0` uses the default
/// variable-pattern solver).
#[cfg(feature = "faer")]
const PARTIAL_ONESHOT_ENV: &str = "FAST_UNSTEADY_PARTIAL_ONESHOT";

#[cfg(feature = "faer")]
fn oneshot_partial_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(PARTIAL_ONESHOT_ENV) {
        Err(_) => true,
        Ok(v) => !(v.is_empty() || v == "0" || v.eq_ignore_ascii_case("off")),
    })
}

/// Whether [`IMPOSED_GHOSTS_DO_NOT_SEED_ENV`] turns the assumption on.
pub fn imposed_ghosts_do_not_seed_from_env() -> Result<bool, String> {
    parse_switch(std::env::var_os(IMPOSED_GHOSTS_DO_NOT_SEED_ENV).as_deref())
}

/// Unset, empty or `0` is off and `1` is on; anything else is an error.
fn parse_switch(value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{IMPOSED_GHOSTS_DO_NOT_SEED_ENV} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

#[derive(Clone, Copy)]
struct GhostFace {
    face_idx: usize,
    phys_cell: usize,
    ghost_cell: usize,
    min_elev: f64,
}

/// Reusable workspace for local partial-grid selection and correction solves.
/// Keeps O(n) index/level arrays allocated once per mesh and clears only the visited entries,
/// eliminating per-step full-mesh allocations and full-mesh SpMV scans.
pub(crate) struct PartialWorkspace {
    ghost_faces: Vec<GhostFace>,
    levels: Vec<u8>,
    visited: Vec<usize>,
    queue: VecDeque<usize>,
    positions: Vec<usize>,
    local_stage: Vec<f64>,
    local_before: Vec<f64>,
    local_pressure: Vec<f64>,
    local_pressure_diag: Vec<f64>,
    target: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    stage_face_hits: Vec<(usize, usize)>,
}

impl PartialWorkspace {
    pub(crate) fn new(mesh: &Mesh) -> Self {
        let n = mesh.physical_cell_count;
        let total = mesh.cells.len();
        let mut ghost_faces = Vec::new();
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let [a, b] = face.cells;
            let (phys_cell, ghost_cell) = match (a < n, b < n) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => continue,
            };
            ghost_faces.push(GhostFace {
                face_idx,
                phys_cell,
                ghost_cell,
                min_elev: f64::from(face.minimum_elevation),
            });
        }
        Self {
            ghost_faces,
            levels: vec![OUTSIDE; total],
            visited: Vec::new(),
            queue: VecDeque::new(),
            positions: vec![usize::MAX; n],
            local_stage: Vec::new(),
            local_before: Vec::new(),
            local_pressure: Vec::new(),
            local_pressure_diag: Vec::new(),
            target: Vec::new(),
            rhs: Vec::new(),
            delta: Vec::new(),
            stage_face_hits: Vec::new(),
        }
    }

    fn reset_levels(&mut self) {
        for &cell in &self.visited {
            self.levels[cell] = OUTSIDE;
        }
        self.visited.clear();
    }
}

#[cfg(test)]
pub(crate) struct PartialGrid {
    cells: Vec<usize>,
}

#[inline]
fn keeps_level(levels: &[u8], a: usize, b: usize) -> bool {
    let (a, b) = (levels[a], levels[b]);
    a != OUTSIDE && b != OUTSIDE && (a < FRINGE || b < FRINGE)
}

#[allow(clippy::too_many_arguments)]
fn local_pressure_product(
    full: &CsrMatrix,
    local: &CsrMatrix,
    cells: &[usize],
    positions: &[usize],
    levels: &[u8],
    local_diag: &[f64],
    full_stage: &[f64],
    local_stage: &[f64],
    out: &mut [f64],
) {
    let full_row_ptr = &full.pattern.row_ptr;
    let full_col_idx = &full.pattern.col_idx;
    let full_values = &full.values;
    for (pos, &cell) in cells.iter().enumerate() {
        let start = full_row_ptr[cell];
        let end = full_row_ptr[cell + 1];
        let diag_val = local_diag[pos];
        let product = |index: usize| {
            if index == start {
                diag_val * local_stage[pos]
            } else {
                let col = full_col_idx[index];
                let col_pos = positions[col];
                if col_pos != usize::MAX {
                    let coeff = if keeps_level(levels, cell, col) {
                        full_values[index]
                    } else {
                        0.0
                    };
                    coeff * local_stage[col_pos]
                } else {
                    0.0 * full_stage[col]
                }
            }
        };
        let tail = start + (end - start) / 4 * 4;
        let mut sum = 0.0;
        for i in (start..tail).step_by(4) {
            sum += (product(i) + product(i + 2)) + (product(i + 1) + product(i + 3));
        }
        for i in (tail..end).rev() {
            sum += product(i);
        }
        out[pos] = sum;
    }
    let local_row_ptr = &local.pattern.row_ptr;
    let local_col_idx = &local.pattern.col_idx;
    let local_values = &local.values;
    for (pos, &z) in local_stage.iter().enumerate() {
        for index in local_row_ptr[pos] + 1..local_row_ptr[pos + 1] {
            out[local_col_idx[index]] += local_values[index] * z;
        }
    }
}

enum LocalSolver {
    #[cfg(feature = "faer")]
    OneShot(fast_unsteady_linalg::faer_spd::oneshot::FaerOneShotSolver),
    Generic(Box<dyn LinearSolver>),
}

impl LocalSolver {
    fn factor_solve(
        backend: &str,
        matrix: &CsrMatrix,
        rhs: &[f64],
        delta: &mut [f64],
    ) -> Result<Option<Self>, String> {
        #[cfg(feature = "faer")]
        if backend == "faer-sparse-cholesky" && oneshot_partial_enabled() {
            let solver = fast_unsteady_linalg::faer_spd::oneshot::FaerOneShotSolver::factor_solve(
                matrix, rhs, delta,
            )
            .map_err(|e| e.to_string())?;
            return Ok(Some(Self::OneShot(solver)));
        }
        let Some(mut solver) = variable_pattern_solver(backend) else {
            return Ok(None);
        };
        solver
            .analyze_and_factor_solve(matrix, rhs, delta)
            .map_err(|error| error.to_string())?;
        Ok(Some(Self::Generic(solver)))
    }

    fn solve(&mut self, rhs: &[f64], delta: &mut [f64]) -> Result<(), String> {
        match self {
            #[cfg(feature = "faer")]
            Self::OneShot(s) => s.solve(rhs, delta).map_err(|e| e.to_string()),
            Self::Generic(s) => s.solve(rhs, delta).map_err(|e| e.to_string()),
        }
    }
}

pub(crate) struct PartialStep<'a> {
    pub mesh: &'a Mesh,
    pub face_slots: &'a [Option<usize>],
    pub full: &'a CsrMatrix,
    pub stage_faces: &'a [StageFace],
    pub prepared: PreparedFaces<'a>,
    /// Stored volume plus sources, before any face term (the sources are left out when
    /// `late_sources` carries them).
    pub base_target: &'a [f64],
    /// Cell sources to add after every boundary term
    /// ([`crate::assumed_rules::RAIN_LAST_ENV`]).
    pub late_sources: Option<&'a [f64]>,
    pub face_terms: &'a [FaceTerm],
    pub controls: StepControls,
    /// Solves the step has already made. Each local solve adds one to this total, which the
    /// opt-in `native_iteration_cap` limits.
    pub solves_before: usize,
}

pub(crate) struct PartialCorrection {
    pub stage: Vec<f64>,
    /// Stage before the last local solve: native counts each local solve as an outer
    /// iteration, and the last one starts here.
    pub reference: Vec<f64>,
    /// Local solves, one per native outer iteration.
    pub solves: usize,
    pub maximum_volume_residual: f64,
    pub residual: (f64, i32),
    pub correction: (f64, i32),
    /// The step reached the `native_iteration_cap` limit with a nonzero correction, so it is
    /// reported as not converged.
    pub capped: bool,
}

/// What the local grid does after one of its solves.
#[derive(Debug, PartialEq, Eq)]
enum AfterLocalSolve {
    /// Solve again on the local grid.
    Solve,
    /// Leave the step to the full mesh.
    FullMesh,
    /// Keep the state reached.
    Accept,
}

/// `settled`: every wet cell of the local grid is within both tolerances. `local_solves` counts
/// this grid's solves and `step_solves` all of the step's solves.
///
/// Under `native_iteration_cap` local solves count toward the step's limit, and the local grid
/// keeps its state there. Without it the local grid has its own limit and then gives the step
/// back to the full mesh. Static-confirmed, ungraded.
fn after_local_solve(
    controls: &StepControls,
    settled: bool,
    local_solves: usize,
    step_solves: usize,
) -> AfterLocalSolve {
    let at_limit = if controls.native_iteration_cap {
        step_solves > controls.max_iterations
    } else {
        local_solves == controls.max_iterations
    };
    match (settled, at_limit, controls.native_iteration_cap) {
        (true, _, _) | (false, true, true) => AfterLocalSolve::Accept,
        (false, true, false) => AfterLocalSolve::FullMesh,
        (false, false, _) => AfterLocalSolve::Solve,
    }
}

/// Whether an accepted local-grid step is reported at its solve limit. As on the full mesh, a
/// zero correction is reported first, then the limit.
fn local_step_capped(controls: &StepControls, step_solves: usize, correction: f64) -> bool {
    controls.native_iteration_cap && step_solves > controls.max_iterations && correction != 0.0
}

/// The current solver grid when a later outer iteration selects a local grid.
pub(crate) struct CurrentGrid<'a> {
    /// Physical and ghost cells of a reduced grid, sorted. `None` for the full mesh.
    pub cells: Option<&'a [usize]>,
}

impl CurrentGrid<'_> {
    fn contains(&self, cell: usize) -> bool {
        self.cells
            .is_none_or(|cells| cells.binary_search(&cell).is_ok())
    }
}

impl PartialWorkspace {
    /// Select the local re-solve grid into this workspace's level array.
    ///
    /// Returns the sorted physical cell indices on success (leaving `self.levels` populated until
    /// [`Self::try_correction`] runs and resets it). Returns `None` with `self.levels` clean when
    /// no local grid qualifies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &mut self,
        mesh: &Mesh,
        stage: &[f64],
        outer_stage: &[f64],
        previous_stage: &[f64],
        first_outer: bool,
        tolerance: f64,
        current: &CurrentGrid<'_>,
        imposed: &[StageFace],
        structures: &[usize],
    ) -> Option<Vec<usize>> {
        let n = mesh.physical_cell_count;
        let total = mesh.cells.len();
        self.visited.clear();
        self.queue.clear();

        for (cell, (&current_stage, &previous)) in stage.iter().zip(outer_stage).enumerate() {
            if (current_stage - previous).abs() > tolerance && current.contains(cell) {
                self.levels[cell] = 0;
                self.visited.push(cell);
                self.queue.push_back(cell);
            }
        }
        for &cell in structures {
            if self.levels[cell] == OUTSIDE {
                self.levels[cell] = 0;
                self.visited.push(cell);
                self.queue.push_back(cell);
            }
        }
        // A ghost's outer correction compares the raw stage of its physical cell with the
        // ghost value at the start of the outer iteration. Before the first outer iteration
        // that value is the accepted ghost stage, floored at the face invert.
        for &gf in &self.ghost_faces {
            if !imposed.is_empty()
                && imposed
                    .binary_search_by_key(&gf.face_idx, |face| face.index)
                    .is_ok()
            {
                continue;
            }
            let reference = if first_outer {
                previous_stage[gf.phys_cell].max(gf.min_elev)
            } else {
                outer_stage[gf.phys_cell]
            };
            if (stage[gf.phys_cell] - reference).abs() > tolerance
                && current.contains(gf.ghost_cell)
                && self.levels[gf.ghost_cell] == OUTSIDE
            {
                self.levels[gf.ghost_cell] = 0;
                self.visited.push(gf.ghost_cell);
                self.queue.push_back(gf.ghost_cell);
            }
        }

        let limit =
            (current.cells.map_or(total, <[usize]>::len) as f64 * PARTIAL_FRACTION) as usize;
        if self.queue.is_empty() || self.queue.len() > limit {
            self.reset_levels();
            return None;
        }
        let mut count = self.queue.len();
        while let Some(cell) = self.queue.pop_front() {
            let level = self.levels[cell];
            if level == FRINGE {
                break;
            }
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if self.levels[other] == OUTSIDE {
                    self.levels[other] = level + 1;
                    self.visited.push(other);
                    self.queue.push_back(other);
                    count += 1;
                }
            }
            if count > limit {
                self.reset_levels();
                return None;
            }
        }
        // The fringe does not expand, but native still marks its ghost cells.
        let visited_len = self.visited.len();
        for idx in 0..visited_len {
            let cell = self.visited[idx];
            if cell < n && self.levels[cell] == FRINGE {
                for entry in mesh.cell_faces(cell) {
                    let [a, b] = mesh.faces[entry.face].cells;
                    let other = if a == cell { b } else { a };
                    if other >= n && self.levels[other] == OUTSIDE {
                        self.levels[other] = FRINGE;
                        self.visited.push(other);
                        count += 1;
                    }
                }
            }
        }
        if count > limit {
            self.reset_levels();
            return None;
        }
        let mut cells: Vec<usize> = self
            .visited
            .iter()
            .copied()
            .filter(|&cell| cell < n)
            .collect();
        if cells.is_empty() {
            self.reset_levels();
            return None;
        }
        cells.sort_unstable();
        Some(cells)
    }

    pub(crate) fn try_correction(
        &mut self,
        cells: &[usize],
        step: PartialStep<'_>,
        stage: &[f64],
        storage_at: impl Fn(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<Option<PartialCorrection>, String> {
        let result = self.try_correction_inner(cells, step, stage, storage_at, backend);
        for &cell in cells {
            self.positions[cell] = usize::MAX;
        }
        self.reset_levels();
        result
    }

    fn try_correction_inner(
        &mut self,
        cells: &[usize],
        step: PartialStep<'_>,
        stage: &[f64],
        storage_at: impl Fn(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<Option<PartialCorrection>, String> {
        // Early out if the backend has no variable-pattern solver.
        #[cfg(feature = "faer")]
        let has_oneshot = backend == "faer-sparse-cholesky" && oneshot_partial_enabled();
        #[cfg(not(feature = "faer"))]
        let has_oneshot = false;
        if !has_oneshot
            && !matches!(
                backend,
                "mkl-pardiso" | "faer-sparse-cholesky" | "amg-spd" | "gpu-amg-spd"
            )
        {
            return Ok(None);
        }

        let mesh = step.mesh;
        let len = cells.len();
        for (position, &cell) in cells.iter().enumerate() {
            self.positions[cell] = position;
        }

        // Index only the stage boundary faces belonging to cells in the local grid.
        self.stage_face_hits.clear();
        for (sf_idx, boundary) in step.stage_faces.iter().enumerate() {
            let pos = self.positions[boundary.cell];
            if pos != usize::MAX {
                self.stage_face_hits.push((pos, sf_idx));
            }
        }
        if self.stage_face_hits.len() > 1 {
            self.stage_face_hits.sort_unstable();
        }

        let full = step.full;
        let mut matrix = CsrMatrix {
            pattern: CsrPattern {
                n: len,
                row_ptr: Vec::with_capacity(len + 1),
                col_idx: Vec::with_capacity(len * 4),
            },
            values: Vec::with_capacity(len * 4),
        };
        matrix.pattern.row_ptr.push(0);

        self.local_pressure_diag.clear();
        self.local_pressure_diag.reserve(len);
        self.target.clear();
        self.target.reserve(len);
        self.rhs.clear();
        self.rhs.reserve(len);
        self.local_stage.clear();
        self.local_stage.reserve(len);

        let mut sf_cursor = 0usize;
        let levels = &self.levels;
        let positions = &self.positions;

        for (pos, &cell) in cells.iter().enumerate() {
            let z = stage[cell];
            self.local_stage.push(z);
            let (volume, area) = storage_at(cell, z);
            let mut weights = 0.0;
            let mut balance = step.base_target[cell];
            for entry in mesh.cell_faces(cell) {
                let face = entry.face;
                if let FaceTerm::Flux { discharge } = step.face_terms[face] {
                    if discharge.is_finite() {
                        let sign = match mesh.boundary_cell(face) {
                            Some((_, sign)) => f64::from(sign),
                            None if mesh.faces[face].cells[0] == cell => 1.0,
                            None => -1.0,
                        };
                        balance -= step.controls.seconds * sign * discharge;
                    }
                    continue;
                }
                let Some(slot) = step.face_slots[face] else {
                    continue;
                };
                let [a, b] = mesh.faces[face].cells;
                if keeps_level(levels, a, b) {
                    weights -= full.values[slot];
                } else if full.values[slot] != 0.0 {
                    let discharge = step.prepared.pressure[face].cut_discharge(stage[a], stage[b]);
                    balance -= (discharge * step.controls.seconds) * f64::from(entry.orientation);
                }
            }
            while sf_cursor < self.stage_face_hits.len() && self.stage_face_hits[sf_cursor].0 == pos
            {
                let boundary = &step.stage_faces[self.stage_face_hits[sf_cursor].1];
                let weight = step.prepared.outer_stage_weights[boundary.index];
                weights += weight;
                balance += weight * boundary.elevation;
                sf_cursor += 1;
            }
            balance = add_late_source(balance, step.late_sources, cell, step.controls.seconds);

            self.local_pressure_diag.push(weights);
            self.target.push(balance);
            self.rhs.push(balance - volume);
            matrix.pattern.col_idx.push(pos);
            let diagonal = weights + area;
            matrix.values.push(if diagonal == 0.0 {
                f64::from(mesh.cells[cell].surface_area)
            } else {
                diagonal
            });
            let row = &full.pattern.row_ptr;
            let entries = row[cell] + 1..row[cell + 1];
            for (&col, &full_value) in full.pattern.col_idx[entries.clone()]
                .iter()
                .zip(&full.values[entries])
            {
                let col_pos = positions[col];
                if col_pos != usize::MAX {
                    matrix.pattern.col_idx.push(col_pos);
                    let value = if keeps_level(levels, cell, col) {
                        full_value
                    } else {
                        0.0
                    };
                    matrix.values.push(value);
                }
            }
            matrix.pattern.row_ptr.push(matrix.values.len());
        }

        self.local_pressure.resize(len, 0.0);
        local_pressure_product(
            full,
            &matrix,
            cells,
            positions,
            levels,
            &self.local_pressure_diag,
            stage,
            &self.local_stage,
            &mut self.local_pressure,
        );
        let mut first_residual = (0.0, -1);
        for (pos, (balance, &cell)) in self.rhs.iter_mut().zip(cells).enumerate() {
            *balance -= self.local_pressure[pos];
            if self.local_stage[pos] > f64::from(mesh.cells[cell].minimum_elevation) {
                let area = storage_at(cell, self.local_stage[pos])
                    .1
                    .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                update_maximum(&mut first_residual, balance.abs() / area, cell);
            }
        }

        self.delta.clear();
        self.delta.resize(len, 0.0);
        let Some(mut solver) =
            LocalSolver::factor_solve(backend, &matrix, &self.rhs, &mut self.delta)?
        else {
            return Ok(None);
        };

        // Iterate on the local grid with the matrix of its first solve: each further solve takes
        // the residual at the corrected stage.
        self.local_before.resize(len, 0.0);
        let mut inner = 1;
        let mut before_last = first_residual;
        let (maximum_volume_residual, maximum_depth, maximum_correction) = loop {
            self.local_before.copy_from_slice(&self.local_stage);
            for (pos, (&cell, &correction)) in cells.iter().zip(&self.delta).enumerate() {
                if !correction.is_finite() {
                    return Err(format!(
                        "cell {cell}: non-finite partial DW stage correction"
                    ));
                }
                self.local_stage[pos] += correction;
            }
            local_pressure_product(
                full,
                &matrix,
                cells,
                positions,
                levels,
                &self.local_pressure_diag,
                stage,
                &self.local_stage,
                &mut self.local_pressure,
            );
            let mut maximum_volume_residual: f64 = 0.0;
            let mut maximum_depth = (0.0, -1);
            let mut maximum_correction = (0.0, -1);
            let mut settled = true;
            for (pos, ((&cell, &balance), next)) in cells
                .iter()
                .zip(&self.target)
                .zip(&mut self.rhs)
                .enumerate()
            {
                let geometry = &mesh.cells[cell];
                let elevation = self.local_stage[pos];
                let (volume, area) = storage_at(cell, elevation);
                *next = (balance - volume) - self.local_pressure[pos];
                let residual = next.abs();
                maximum_volume_residual = maximum_volume_residual.max(residual);
                if elevation > f64::from(geometry.minimum_elevation) {
                    let area = area.max(RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area));
                    let increment = (elevation - self.local_before[pos]).abs();
                    update_maximum(&mut maximum_depth, residual / area, cell);
                    update_maximum(&mut maximum_correction, increment, cell);
                    if increment >= step.controls.stage_tolerance
                        || residual / area >= step.controls.volume_tolerance
                    {
                        settled = false;
                    }
                }
            }
            match after_local_solve(&step.controls, settled, inner, step.solves_before + inner) {
                AfterLocalSolve::Accept => {
                    break (maximum_volume_residual, maximum_depth, maximum_correction);
                }
                // The full mesh continues from the prior stage.
                AfterLocalSolve::FullMesh => return Ok(None),
                AfterLocalSolve::Solve => {}
            }
            inner += 1;
            before_last = maximum_depth;
            solver.solve(&self.rhs, &mut self.delta)?;
        };

        let mut corrected = stage.to_vec();
        let mut reference = stage.to_vec();
        for (pos, &cell) in cells.iter().enumerate() {
            corrected[cell] = self.local_stage[pos];
            reference[cell] = self.local_before[pos];
        }
        Ok(Some(PartialCorrection {
            stage: corrected,
            reference,
            solves: inner,
            maximum_volume_residual,
            residual: if inner > 1 {
                before_last
            } else if first_residual.0 < step.controls.volume_tolerance {
                first_residual
            } else {
                maximum_depth
            },
            correction: maximum_correction,
            capped: local_step_capped(
                &step.controls,
                step.solves_before + inner,
                maximum_correction.0,
            ),
        }))
    }
}

#[cfg(test)]
impl PartialGrid {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        mesh: &Mesh,
        stage: &[f64],
        outer_stage: &[f64],
        previous_stage: &[f64],
        first_outer: bool,
        tolerance: f64,
        current: &CurrentGrid<'_>,
        imposed: &[StageFace],
        structures: &[usize],
    ) -> Option<Self> {
        let mut ws = PartialWorkspace::new(mesh);
        let cells = ws.select(
            mesh,
            stage,
            outer_stage,
            previous_stage,
            first_outer,
            tolerance,
            current,
            imposed,
            structures,
        )?;
        Some(Self { cells })
    }
}

pub(crate) fn variable_pattern_solver(backend: &str) -> Option<Box<dyn LinearSolver>> {
    match backend {
        #[cfg(feature = "mkl-link")]
        "mkl-pardiso" => Some(Box::new(
            fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(true),
        )),
        #[cfg(feature = "faer")]
        "faer-sparse-cholesky" => Some(crate::dw::faer_solver()),
        "amg-spd" => Some(crate::dw::amg_solver()),
        #[cfg(feature = "gpu-amg")]
        "gpu-amg-spd" => Some(crate::dw::gpu_amg_solver()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, OrientedFace};

    /// Forty unit cells in a row with a ghost at each end. Face 0, on the first ghost, has its
    /// invert 1 ft above the cell stages.
    fn strip() -> Mesh {
        let n = 40;
        let faces = (0..=n)
            .map(|i| Face {
                cells: [
                    if i == 0 { n } else { i - 1 },
                    if i == n { n + 1 } else { i },
                ],
                points: [2 * i, 2 * i + 1],
                unit_normal: [1.0, 0.0],
                length: 1.0,
                minimum_elevation: if i == 0 { 1.0 } else { 0.0 },
            })
            .collect();
        let face_points = (0..=n)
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
        Mesh::with_edge_vectors(cells, faces, face_points, n, cell_faces)
    }

    #[test]
    fn a_listed_imposed_stage_ghost_does_not_seed() {
        let mesh = strip();
        let stage = vec![0.0; 40];
        let current = CurrentGrid { cells: None };
        let select = |imposed: &[StageFace]| {
            PartialGrid::select(
                &mesh,
                &stage,
                &stage,
                &stage,
                true,
                0.01,
                &current,
                imposed,
                &[],
            )
            .map(|grid| grid.cells)
        };
        // Switch off: the dry face's invert stands for the ghost's earlier value, so it seeds.
        assert_eq!(select(&[]), Some((0..5).collect()));
        // Switch on: the ghost holds its imposed stage, so nothing seeds.
        let listed = [StageFace {
            index: 0,
            cell: 0,
            elevation: 1.0,
        }];
        assert_eq!(select(&listed), None);
    }

    #[test]
    fn a_structure_cell_seeds_a_local_grid_without_a_correction() {
        let mesh = strip();
        // Flat at 2 ft, above both end faces, so no cell and no ghost has a correction.
        let stage = vec![2.0; 40];
        let current = CurrentGrid { cells: None };
        let select = |structures: &[usize]| {
            PartialGrid::select(
                &mesh,
                &stage,
                &stage,
                &stage,
                true,
                0.01,
                &current,
                &[],
                structures,
            )
            .map(|grid| grid.cells)
        };
        assert_eq!(select(&[]), None);
        // The seed and five layers on each side of it.
        assert_eq!(select(&[20]), Some((15..26).collect()));
        // Seeds beyond the fraction cap (12 of 42 cells) leave the step to the full mesh.
        assert_eq!(select(&[10, 30]), None);
    }

    fn capped_controls(native_iteration_cap: bool) -> StepControls {
        StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.01,
            max_iterations: 3,
            native_iteration_cap,
            native_partial_structure_seeds: false,
        }
    }

    #[test]
    fn without_the_cap_the_local_grid_has_its_own_limit() {
        let controls = capped_controls(false);
        let after = |settled, local, step| after_local_solve(&controls, settled, local, step);
        assert_eq!(after(false, 2, 50), AfterLocalSolve::Solve);
        assert_eq!(after(false, 3, 4), AfterLocalSolve::FullMesh);
        assert_eq!(after(true, 3, 4), AfterLocalSolve::Accept);
        assert!(!local_step_capped(&controls, 50, 1.0));
    }

    #[test]
    fn under_the_cap_local_solves_count_toward_the_step_limit() {
        // A limit of 3 + 1 solves in the step.
        let controls = capped_controls(true);
        let after = |settled, local, step| after_local_solve(&controls, settled, local, step);
        assert_eq!(after(false, 1, 3), AfterLocalSolve::Solve);
        assert_eq!(after(false, 1, 4), AfterLocalSolve::Accept);
        assert_eq!(after(false, 3, 3), AfterLocalSolve::Solve);
        assert_eq!(after(true, 1, 2), AfterLocalSolve::Accept);
        // At the limit a step is reported there, unless its correction is zero.
        assert!(local_step_capped(&controls, 4, 1e-9));
        assert!(!local_step_capped(&controls, 4, 0.0));
        assert!(!local_step_capped(&controls, 3, 1.0));
    }

    #[test]
    fn switch_accepts_only_zero_and_one() {
        let parse = |value: &str| parse_switch(Some(OsStr::new(value)));
        assert_eq!(parse_switch(None), Ok(false));
        assert_eq!(
            [parse(""), parse("0"), parse("1")],
            [Ok(false), Ok(false), Ok(true)]
        );
        let error = parse("yes").unwrap_err();
        assert!(error.contains(IMPOSED_GHOSTS_DO_NOT_SEED_ENV), "{error}");
    }
}
