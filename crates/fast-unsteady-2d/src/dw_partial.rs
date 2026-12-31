//! Local corrections after the full DW solve isolates a persistent stage change.

use crate::dw::{
    FaceTerm, InteriorFlux, PreparedFaces, RESIDUAL_AREA_FRACTION, StageFace, StepControls,
    Transfer, TransferMode, add_late_source, update_maximum,
};
use crate::forcing::VolumeLimit;
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;
#[cfg(feature = "faer")]
use std::sync::OnceLock;

const FRINGE: u8 = 5;
/// Native `PARTIAL_GRID_FRACTION_DW`, read at run time from the solver controls.
const PARTIAL_FRACTION: f64 = 0.3;
const OUTSIDE: u8 = u8::MAX;
/// Switch for a rule, on by default (`0` restores the earlier one): the ghost of a face with an
/// imposed stage never seeds the local re-solve grid. HEC-RAS 7.0.2 leaves a still pool behind a
/// stage line out of that grid on every step of a 7.3k-cell plan. With the pool in the grid, 18 of
/// 3,600 steps took another number of iterations and stages moved by up to 0.002 ft.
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

/// Whether the rule of [`IMPOSED_GHOSTS_DO_NOT_SEED_ENV`] is on.
pub fn imposed_ghosts_do_not_seed_from_env() -> Result<bool, String> {
    crate::env_switch_default_on(IMPOSED_GHOSTS_DO_NOT_SEED_ENV)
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
    /// Clean level array and empty list for choosing the next grid while this one is in use.
    next_levels: Vec<u8>,
    next_visited: Vec<usize>,
    /// Ghosts that joined the step with the local grid in use, sorted. Their first outer
    /// iteration is the one that grid has just run.
    fresh_ghosts: Vec<usize>,
    /// The grid the last returned correction ended on.
    last_grid: Vec<usize>,
    /// All ghosts that joined the step with one of its local grids, sorted.
    joined_ghosts: Vec<usize>,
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
    /// The HEC-RAS 6.6 rule ([`Self::set_empty_grid_ends_step`]).
    empty_ends_step: bool,
    /// The last selection found no cell that moved by more than the tolerance.
    empty: bool,
}

impl PartialWorkspace {
    /// HEC-RAS 6.6 ends a diffusion-wave step on an empty local grid: from the third outer
    /// iteration on, when no cell moved by more than the stage tolerance, it accepts the stage
    /// even while a same-mesh gate flow still moves, and reports status 7, no cell and 0 %
    /// active. HEC-RAS 7.0.2 keeps iterating until the flow settles.
    pub(crate) fn set_empty_grid_ends_step(&mut self, on: bool) {
        self.empty_ends_step = on;
    }

    /// Whether the last selection ends the step under that rule.
    pub(crate) fn empty_grid_ends_step(&self) -> bool {
        self.empty_ends_step && self.empty
    }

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
            next_levels: vec![OUTSIDE; total],
            next_visited: Vec::new(),
            fresh_ghosts: Vec::new(),
            last_grid: Vec::new(),
            joined_ghosts: Vec::new(),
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
            empty_ends_step: false,
            empty: false,
        }
    }

    fn reset_levels(&mut self) {
        for &cell in &self.visited {
            self.levels[cell] = OUTSIDE;
        }
        self.visited.clear();
    }

    /// Note the ghosts of the grid just chosen that take part in the step for the first time:
    /// `active` is the step's own grid, and `joined_ghosts` holds those of the earlier local ones.
    fn join_ghosts(&mut self, active: &CurrentGrid<'_>, physical: usize) {
        self.fresh_ghosts.clear();
        for &cell in &self.visited {
            if cell >= physical
                && !active.contains(cell)
                && self.joined_ghosts.binary_search(&cell).is_err()
            {
                self.fresh_ghosts.push(cell);
            }
        }
        self.fresh_ghosts.sort_unstable();
        self.joined_ghosts.extend_from_slice(&self.fresh_ghosts);
        self.joined_ghosts.sort_unstable();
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

/// Whether the local grid solves for the flow of matrix entry `slot` between cells `a` and `b`.
/// `cut` holds the entries that an earlier grid of the step cut, sorted.
#[inline]
fn solves_for(levels: &[u8], cut: &[usize], slot: usize, a: usize, b: usize) -> bool {
    keeps_level(levels, a, b) && (cut.is_empty() || cut.binary_search(&slot).is_err())
}

#[allow(clippy::too_many_arguments)]
fn local_pressure_product(
    full: &CsrMatrix,
    local: &CsrMatrix,
    cells: &[usize],
    positions: &[usize],
    levels: &[u8],
    cut: &[usize],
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
                    let coeff = if solves_for(levels, cut, index, cell, col) {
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

/// The structure transfers of a step, as its local outer iterations carry them on.
///
/// Every local outer iteration after the first evaluates and relaxes them again at the stages
/// reached, and the step does not end while they still move, as on the full mesh. A structure
/// whose cells lie outside the local grid keeps its stages, so only its relaxed flow goes on
/// changing. Stock BaldEagle p06 without its breach (HEC-RAS 7.0.2, one core) shows both: at step
/// 273 a local grid 90 cells from the gate takes five iterations of about 1e-13 ft while the
/// reported gate stages stay those of the second iteration and Gate Flow relaxes toward the law
/// there (0.24690 cfs, reproduced to float32).
pub(crate) struct LocalTransfers<'a> {
    pub interior: &'a dyn InteriorFlux,
    /// The transfers the first local outer iteration applies.
    pub held: &'a [Transfer],
    /// That iteration cannot end the step.
    pub moving: bool,
    /// The step's outer iterations before the local grid.
    pub outers_before: usize,
}

pub(crate) struct PartialStep<'a> {
    pub mesh: &'a Mesh,
    /// The step's active grid, as for `select`.
    pub active: CurrentGrid<'a>,
    /// The bed of each physical cell.
    pub beds: &'a [f64],
    pub face_slots: &'a [Option<usize>],
    pub full: &'a CsrMatrix,
    pub stage_faces: &'a [StageFace],
    pub prepared: PreparedFaces<'a>,
    /// Stage of each physical cell at the start of the step: the explicit share of the face flows
    /// when theta is below 1 (a 1.13M-cell estuary plan, HEC-RAS 7.0.2, theta 0.6).
    pub previous_stage: &'a [f64],
    /// Stored volume plus sources, before any face term (the sources are left out when
    /// `late_sources` carries them).
    pub base_target: &'a [f64],
    /// Cell sources to add after every boundary term
    /// ([`crate::assumed_rules::RAIN_LAST_ENV`]).
    pub late_sources: Option<&'a [f64]>,
    pub face_terms: &'a [FaceTerm],
    /// Withdrawals limited by the volume of their cell, set again after every local solve.
    pub limits: &'a [VolumeLimit],
    /// Same-mesh structure transfers; `None` without a structure.
    pub transfers: Option<LocalTransfers<'a>>,
    /// Stage faces whose ghosts do not seed a grid, and structure cells that do, as for `select`.
    pub imposed: &'a [StageFace],
    pub structures: &'a [usize],
    pub controls: StepControls,
    /// Solves the step has already made. Each local solve adds one to this total, which the
    /// opt-in `native_iteration_cap` limits.
    pub solves_before: usize,
    /// Dry cells count in the volume test (`dw::STRICT_VOLUME_ENV`).
    pub strict_volume: bool,
}

pub(crate) struct PartialCorrection {
    pub stage: Vec<f64>,
    /// The limited withdrawals the last local solve took: face and discharge.
    pub limited: Vec<(usize, f64)>,
    /// The structure transfers the last local outer iteration took.
    pub held: Vec<Transfer>,
    /// Stage at the start of the last local outer iteration.
    pub reference: Vec<f64>,
    /// Local solves.
    pub solves: usize,
    /// Local outer iterations: each has one solve or more.
    pub outers: usize,
    /// Physical cells of the last local grid.
    pub cells: usize,
    pub maximum_volume_residual: f64,
    pub residual: (f64, i32),
    pub correction: (f64, i32),
    /// The step reached the `native_iteration_cap` limit with a nonzero correction, so it is
    /// reported as not converged.
    pub capped: bool,
    /// An empty grid ended the step ([`PartialWorkspace::set_empty_grid_ends_step`]).
    pub empty: bool,
}

/// What the solves on one local grid lead to.
enum LocalRun {
    Done(PartialCorrection),
    /// A smaller grid around the cells that still move takes over, at these stages.
    Next(Vec<usize>),
    /// The full mesh continues from the stages before the local solves.
    FullMesh,
}

/// The local iteration as it passes from one grid to the next.
struct LocalState {
    stage: Vec<f64>,
    /// The flow each limited withdrawal takes in the next solve.
    limited: Vec<(usize, f64)>,
    /// The structure transfers of the next solve, and whether they still move.
    held: Vec<Transfer>,
    moving: bool,
    /// The flow through each face that a grid of the step cut, sorted by face.
    edges: Vec<(usize, f64)>,
    solves: usize,
    outers: usize,
}

/// What the local grid does after one of its outer iterations.
#[derive(Debug, PartialEq, Eq)]
enum AfterLocalSolve {
    /// Solve again on the local grid.
    Solve,
    /// Leave the step to the full mesh.
    FullMesh,
    /// Keep the state reached.
    Accept,
}

/// `settled`: the correction of every wet cell of the local grid is in tolerance. `local_outers`
/// counts this grid's outer iterations and `step_solves` all of the step's solves.
///
/// Under `native_iteration_cap` local solves count toward the step's limit, and the local grid
/// keeps its state there. Without it the local grid has its own limit and then gives the step
/// back to the full mesh. Static-confirmed, ungraded.
fn after_local_solve(
    controls: &StepControls,
    settled: bool,
    local_outers: usize,
    step_solves: usize,
) -> AfterLocalSolve {
    let at_limit = if controls.native_iteration_cap {
        step_solves > controls.max_iterations
    } else {
        local_outers == controls.max_iterations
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

/// The flux of each face whose own flux the transfers replace, openings on one face added up.
pub(crate) fn replaced_fluxes(held: &[Transfer]) -> Vec<(usize, f64)> {
    let mut faces: Vec<(usize, f64)> = Vec::new();
    for t in held {
        if matches!(t.mode, TransferMode::ReplaceFace) {
            let discharge = t.sign * t.discharge;
            match faces.iter_mut().find(|(face, _)| *face == t.face) {
                Some((_, total)) => *total += discharge,
                None => faces.push((t.face, discharge)),
            }
        }
    }
    faces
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
        self.fresh_ghosts.clear();
        self.joined_ghosts.clear();
        let grid = self.grow(
            mesh,
            stage,
            outer_stage,
            previous_stage,
            first_outer,
            tolerance,
            current,
            imposed,
            structures,
            false,
        );
        if grid.is_some() {
            self.join_ghosts(current, mesh.physical_cell_count);
        }
        grid
    }

    /// [`Self::select`], where `inside` lets a structure cell seed the grid only from within the
    /// current one.
    #[allow(clippy::too_many_arguments)]
    fn grow(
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
        inside: bool,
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
            if self.levels[cell] == OUTSIDE && (!inside || current.contains(cell)) {
                self.levels[cell] = 0;
                self.visited.push(cell);
                self.queue.push_back(cell);
            }
        }
        // A ghost's outer correction compares the raw stage of its physical cell with the
        // ghost value at the start of the outer iteration. Before the first outer iteration
        // that value is the accepted ghost stage, floored at the face invert. A ghost outside the
        // step's active grid keeps that value until a local grid takes it in, so it is read once
        // more after that grid's first outer iteration.
        for &gf in &self.ghost_faces {
            if !imposed.is_empty()
                && imposed
                    .binary_search_by_key(&gf.face_idx, |face| face.index)
                    .is_ok()
            {
                continue;
            }
            let reference =
                if first_outer || self.fresh_ghosts.binary_search(&gf.ghost_cell).is_ok() {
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
        self.empty = self.queue.is_empty();
        if self.empty || self.queue.len() > limit {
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

    /// The cells of the grid that the last correction [`Self::try_correction`] returned ended on.
    pub(crate) fn last_grid(&self) -> &[usize] {
        &self.last_grid
    }

    pub(crate) fn try_correction(
        &mut self,
        cells: &[usize],
        step: PartialStep<'_>,
        stage: &[f64],
        storage_at: impl Fn(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<Option<PartialCorrection>, String> {
        let mut state = LocalState {
            stage: stage.to_vec(),
            limited: step
                .limits
                .iter()
                .filter_map(|limit| match step.face_terms[limit.face] {
                    FaceTerm::Flux { discharge } => Some((limit.face, discharge)),
                    _ => None,
                })
                .collect(),
            held: step
                .transfers
                .as_ref()
                .map_or_else(Vec::new, |transfers| transfers.held.to_vec()),
            moving: step.transfers.as_ref().is_some_and(|t| t.moving),
            edges: Vec::new(),
            solves: 0,
            outers: 0,
        };
        let mut next = None;
        let result = loop {
            let grid = next.as_deref().unwrap_or(cells);
            let run = self.solve_grid(grid, &step, &mut state, &storage_at, backend);
            for &cell in grid {
                self.positions[cell] = usize::MAX;
            }
            match run {
                Ok(LocalRun::Next(grid)) => next = Some(grid),
                Ok(LocalRun::Done(correction)) => {
                    self.last_grid.clear();
                    if !correction.empty {
                        self.last_grid.extend_from_slice(grid);
                    }
                    break Ok(Some(correction));
                }
                Ok(LocalRun::FullMesh) => break Ok(None),
                Err(error) => break Err(error),
            }
        };
        self.reset_levels();
        result
    }

    /// Choose a grid for the next local outer iteration from the cells of this one that moved by
    /// more than the tolerance, by the rule of [`Self::select`] with this grid as the current
    /// one. Without one that qualifies the levels stay those of this grid.
    ///
    /// The ghosts that joined the step with this grid are compared with their floored stage of
    /// the step's start once, after the first outer iteration they take part in. Dry cells beside
    /// a higher face then seed the next grid, so at the second local outer iteration it can be
    /// larger than the moving cells ask for, or too large to be taken.
    ///
    /// The new grid may grow past the edge of this one, but a face this one cut stays cut and
    /// keeps its flow (`LocalState::edges`). Solving for such a face would set a moved cell
    /// against a neighbour the local solves never moved: on derived BaldEagle p02 that left
    /// residuals of 0.005 ft where HEC-RAS 7.0.2 has 1e-11, and face velocities above 1,000 ft/s.
    fn select_next(
        &mut self,
        step: &PartialStep<'_>,
        stage: &[f64],
        before: &[f64],
    ) -> Option<Vec<usize>> {
        let mut current = self.visited.clone();
        current.sort_unstable();
        std::mem::swap(&mut self.levels, &mut self.next_levels);
        std::mem::swap(&mut self.visited, &mut self.next_visited);
        let grid = self.grow(
            step.mesh,
            stage,
            before,
            step.previous_stage,
            false,
            step.controls.stage_tolerance,
            &CurrentGrid {
                cells: Some(&current),
            },
            step.imposed,
            step.structures,
            true,
        );
        if grid.is_none() {
            self.fresh_ghosts.clear();
            std::mem::swap(&mut self.levels, &mut self.next_levels);
            std::mem::swap(&mut self.visited, &mut self.next_visited);
        } else {
            self.join_ghosts(&step.active, step.mesh.physical_cell_count);
            for cell in self.next_visited.drain(..) {
                self.next_levels[cell] = OUTSIDE;
            }
        }
        grid
    }

    fn solve_grid(
        &mut self,
        cells: &[usize],
        step: &PartialStep<'_>,
        state: &mut LocalState,
        storage_at: &impl Fn(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<LocalRun, String> {
        // Early out if the backend has no variable-pattern solver.
        #[cfg(feature = "faer")]
        let has_oneshot = backend == "faer-sparse-cholesky" && oneshot_partial_enabled();
        #[cfg(not(feature = "faer"))]
        let has_oneshot = false;
        if !has_oneshot
            && !matches!(
                backend,
                "mkl-pardiso" | "faer-sparse-cholesky" | "amg-spd" | "gpu-amg-spd" | "jacobi-pcg"
            )
        {
            return Ok(LocalRun::FullMesh);
        }

        let mesh = step.mesh;
        let stage = &state.stage;
        let len = cells.len();
        let edges = &state.edges;
        let mut cut: Vec<usize> = edges
            .iter()
            .filter_map(|&(face, _)| step.face_slots[face])
            .collect();
        cut.sort_unstable();
        let mut new_edges = Vec::new();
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
        let theta = step.controls.theta;
        let explicit = (1.0 - theta) * step.controls.seconds;
        let previous = step.previous_stage;
        let levels = &self.levels;
        let positions = &self.positions;
        // A transfer that replaces its face's flux is that face's flux term. One added between
        // two cells is no face term, so it joins the base balance. Neither has a tangent here.
        let replaced = replaced_fluxes(&state.held);

        for (pos, &cell) in cells.iter().enumerate() {
            let z = stage[cell];
            self.local_stage.push(z);
            let (volume, area) = storage_at(cell, z);
            let mut weights = 0.0;
            let mut balance = step.base_target[cell];
            for t in &state.held {
                if let TransferMode::AddBetweenCells { cells: [a, b] } = t.mode {
                    let moved = step.controls.seconds * (t.sign * t.discharge);
                    if cell == a {
                        balance -= moved;
                    } else if cell == b {
                        balance += moved;
                    }
                }
            }
            for entry in mesh.cell_faces(cell) {
                let face = entry.face;
                if let FaceTerm::Flux { discharge } = step.face_terms[face] {
                    let discharge = state
                        .limited
                        .iter()
                        .chain(&replaced)
                        .find_map(|&(set, flow)| (set == face).then_some(flow))
                        .unwrap_or(discharge);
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
                if solves_for(levels, &cut, slot, a, b) {
                    // Faces that join the same two cells share one matrix entry, which already
                    // holds the sum of their weights. The first of them takes it once.
                    let taken = mesh
                        .cell_faces(cell)
                        .iter()
                        .take_while(|earlier| earlier.face != face)
                        .any(|earlier| {
                            step.face_slots[earlier.face] == Some(slot)
                                && !matches!(step.face_terms[earlier.face], FaceTerm::Flux { .. })
                        });
                    if !taken {
                        weights -= full.values[slot];
                    }
                    if theta != 1.0
                        && let FaceTerm::Interior { conductance } = step.face_terms[face]
                    {
                        balance -= explicit
                            * conductance
                            * (previous[a] - previous[b])
                            * f64::from(entry.orientation);
                    }
                } else if full.values[slot] != 0.0 {
                    // A face an earlier grid already cut keeps its flow.
                    let discharge = match edges.binary_search_by_key(&face, |&(face, _)| face) {
                        Ok(index) => edges[index].1,
                        Err(_) => {
                            let pressure = step.prepared.pressure[face];
                            let now = pressure.cut_discharge(stage[a], stage[b]);
                            let flow = if theta == 1.0 {
                                now
                            } else {
                                theta * now
                                    + (1.0 - theta)
                                        * pressure.cut_discharge(previous[a], previous[b])
                            };
                            new_edges.push((face, flow));
                            flow
                        }
                    };
                    balance -= (discharge * step.controls.seconds) * f64::from(entry.orientation);
                }
            }
            while sf_cursor < self.stage_face_hits.len() && self.stage_face_hits[sf_cursor].0 == pos
            {
                let boundary = &step.stage_faces[self.stage_face_hits[sf_cursor].1];
                let weight = step.prepared.outer_stage_weights[boundary.index];
                weights += weight;
                balance += weight * boundary.elevation;
                if theta != 1.0
                    && let FaceTerm::Stage { conductance, .. } = step.face_terms[boundary.index]
                {
                    balance -= explicit * conductance * (previous[cell] - boundary.elevation);
                }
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
            for slot in row[cell] + 1..row[cell + 1] {
                let col = full.pattern.col_idx[slot];
                let col_pos = positions[col];
                if col_pos != usize::MAX {
                    matrix.pattern.col_idx.push(col_pos);
                    let value = if solves_for(levels, &cut, slot, cell, col) {
                        full.values[slot]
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
            &cut,
            &self.local_pressure_diag,
            stage,
            &self.local_stage,
            &mut self.local_pressure,
        );
        let mut first_residual = (0.0, -1);
        for (pos, (balance, &cell)) in self.rhs.iter_mut().zip(cells).enumerate() {
            *balance -= self.local_pressure[pos];
            if self.local_stage[pos] > step.beds[cell] {
                let area = storage_at(cell, self.local_stage[pos])
                    .1
                    .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                update_maximum(&mut first_residual, balance.abs() / area, cell);
            }
        }

        // Each local outer iteration runs as one on the full mesh does: solves with the storage
        // slopes of the stages reached until the volume residual is in tolerance, where the first
        // solve is unconditional and ends the iteration if the residual was in tolerance before
        // it. The flow through the edge of the grid stays fixed.
        self.delta.clear();
        self.delta.resize(len, 0.0);
        self.local_before.resize(len, 0.0);
        let tolerance = step.controls.volume_tolerance;
        let inner_limit =
            step.controls.max_iterations + usize::from(step.controls.native_iteration_cap);
        let mut solver: Option<LocalSolver> = None;
        let mut entry_residual = first_residual;
        // The stages at the start of this outer iteration, over the whole mesh.
        let mut before: Option<Vec<f64>> = None;
        let (maximum_volume_residual, residual, correction) = loop {
            self.local_before.copy_from_slice(&self.local_stage);
            let mut inner = 0;
            let (maximum_volume_residual, residual) = loop {
                match solver.as_mut() {
                    Some(solver) => solver.solve(&self.rhs, &mut self.delta)?,
                    None => {
                        solver = LocalSolver::factor_solve(
                            backend,
                            &matrix,
                            &self.rhs,
                            &mut self.delta,
                        )?;
                        if solver.is_none() {
                            return Ok(LocalRun::FullMesh);
                        }
                    }
                }
                inner += 1;
                state.solves += 1;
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
                    &self.positions,
                    &self.levels,
                    &cut,
                    &self.local_pressure_diag,
                    &state.stage,
                    &self.local_stage,
                    &mut self.local_pressure,
                );
                let mut maximum_volume_residual: f64 = 0.0;
                let mut maximum_depth = (0.0, -1);
                let mut refreshed = false;
                for (pos, ((&cell, &balance), next)) in cells
                    .iter()
                    .zip(&self.target)
                    .zip(&mut self.rhs)
                    .enumerate()
                {
                    let surface = f64::from(mesh.cells[cell].surface_area);
                    let elevation = self.local_stage[pos];
                    let (volume, area) = storage_at(cell, elevation);
                    *next = (balance - volume) - self.local_pressure[pos];
                    let residual = next.abs();
                    maximum_volume_residual = maximum_volume_residual.max(residual);
                    if step.strict_volume || elevation > step.beds[cell] {
                        let area = area.max(RESIDUAL_AREA_FRACTION * surface);
                        update_maximum(&mut maximum_depth, residual / area, cell);
                    }
                    let diagonal = self.local_pressure_diag[pos] + area;
                    let diagonal = if diagonal == 0.0 { surface } else { diagonal };
                    let slot = matrix.pattern.row_ptr[pos];
                    if matrix.values[slot] != diagonal {
                        matrix.values[slot] = diagonal;
                        refreshed = true;
                    }
                }
                if refreshed {
                    solver = None;
                }
                if !step.strict_volume && inner == 1 && entry_residual.0 < tolerance {
                    break (maximum_volume_residual, entry_residual);
                }
                if maximum_depth.0 < tolerance {
                    break (maximum_volume_residual, maximum_depth);
                }
                if inner >= inner_limit {
                    if !step.controls.native_iteration_cap {
                        return Ok(LocalRun::FullMesh);
                    }
                    break (maximum_volume_residual, maximum_depth);
                }
            };
            state.outers += 1;
            let mut correction = (0.0, -1);
            for (pos, &cell) in cells.iter().enumerate() {
                let elevation = self.local_stage[pos];
                if elevation > step.beds[cell] {
                    let increment = (elevation - self.local_before[pos]).abs();
                    update_maximum(&mut correction, increment, cell);
                }
            }
            // Structure flows that still move hold the step open, up to its outer-iteration limit.
            let held_open = state.moving
                && step.transfers.as_ref().is_some_and(|transfers| {
                    transfers.outers_before + state.outers < step.controls.max_iterations
                });
            let settled = correction.0 < step.controls.stage_tolerance && !held_open;
            match after_local_solve(
                &step.controls,
                settled,
                state.outers,
                step.solves_before + state.solves,
            ) {
                AfterLocalSolve::Accept => break (maximum_volume_residual, residual, correction),
                AfterLocalSolve::FullMesh => return Ok(LocalRun::FullMesh),
                AfterLocalSolve::Solve => {}
            }

            let before = before.get_or_insert_with(|| state.stage.clone());
            for (pos, &cell) in cells.iter().enumerate() {
                before[cell] = self.local_before[pos];
                state.stage[cell] = self.local_stage[pos];
            }
            let mut changes = Vec::new();
            for (face, flow) in &mut state.limited {
                let Some(limit) = step.limits.iter().find(|limit| limit.face == *face) else {
                    continue;
                };
                let pos = self.positions[limit.cell];
                if pos == usize::MAX {
                    continue;
                }
                let reached = &state.stage;
                let fresh = limit.discharge(mesh, step.face_terms, |cell| {
                    reached[cell].max(step.beds[cell])
                });
                changes.push((pos, step.controls.seconds * limit.sign * (fresh - *flow)));
                *flow = fresh;
            }
            if let Some(transfers) = &step.transfers {
                let mut fresh = transfers.interior.evaluate(&state.stage)?;
                let entering = transfers.outers_before + state.outers;
                state.moving = transfers
                    .interior
                    .relax(&mut fresh, &state.held, entering)?;
                for (new, old) in fresh.iter().zip(&state.held) {
                    let moved = step.controls.seconds
                        * (new.sign * new.discharge - old.sign * old.discharge);
                    let [a, b] = new.cells(mesh);
                    for (cell, change) in [(a, moved), (b, -moved)] {
                        // A ghost has no position.
                        if let Some(&pos) = self.positions.get(cell)
                            && pos != usize::MAX
                        {
                            changes.push((pos, change));
                        }
                    }
                }
                transfers.interior.applied(&fresh);
                state.held = fresh;
            }
            if let Some(grid) = self.select_next(step, &state.stage, before) {
                // A face between two cells of the rim was cut from both of them.
                state.edges.append(&mut new_edges);
                state.edges.sort_unstable_by_key(|&(face, _)| face);
                state.edges.dedup_by_key(|&mut (face, _)| face);
                return Ok(LocalRun::Next(grid));
            }
            if self.empty_grid_ends_step() {
                // The empty grid counts as one more outer iteration with one solve.
                let stage = std::mem::take(&mut state.stage);
                return Ok(LocalRun::Done(PartialCorrection {
                    reference: stage.clone(),
                    stage,
                    limited: std::mem::take(&mut state.limited),
                    held: std::mem::take(&mut state.held),
                    solves: state.solves + 1,
                    outers: state.outers + 1,
                    maximum_volume_residual,
                    residual: (0.0, -1),
                    correction: (0.0, -1),
                    capped: false,
                    cells: 0,
                    empty: true,
                }));
            }
            for (pos, change) in changes {
                self.target[pos] -= change;
                self.rhs[pos] -= change;
            }
            entry_residual = (0.0, -1);
            for (pos, (&cell, &balance)) in cells.iter().zip(&self.rhs).enumerate() {
                let elevation = self.local_stage[pos];
                if step.strict_volume || elevation > step.beds[cell] {
                    let area = storage_at(cell, elevation)
                        .1
                        .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                    update_maximum(&mut entry_residual, balance.abs() / area, cell);
                }
            }
        };

        let mut reference = before.unwrap_or_else(|| state.stage.clone());
        let mut corrected = std::mem::take(&mut state.stage);
        for (pos, &cell) in cells.iter().enumerate() {
            corrected[cell] = self.local_stage[pos];
            reference[cell] = self.local_before[pos];
        }
        Ok(LocalRun::Done(PartialCorrection {
            stage: corrected,
            limited: std::mem::take(&mut state.limited),
            held: std::mem::take(&mut state.held),
            reference,
            solves: state.solves,
            outers: state.outers,
            cells: len,
            maximum_volume_residual,
            residual,
            correction,
            capped: local_step_capped(
                &step.controls,
                step.solves_before + state.solves,
                correction.0,
            ),
            empty: false,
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
        #[cfg(feature = "faer")]
        "jacobi-pcg" => Some(crate::dw::jacobi_solver()),
        "amg-spd" => Some(crate::dw::amg_solver()),
        #[cfg(feature = "gpu-amg")]
        "gpu-amg-spd" => Some(crate::dw::gpu_amg_solver()),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, OrientedFace};
    use std::cell::RefCell;

    /// Forty unit cells in a row with a ghost at each end. Face 0, on the first ghost, has its
    /// invert 1 ft above the cell stages.
    fn strip() -> Mesh {
        strip_of(40)
    }

    pub(crate) fn strip_of(n: usize) -> Mesh {
        strip_with_twin(n, None)
    }

    /// [`strip_of`] with a second face, the last one, between cells `twin - 1` and `twin`.
    fn strip_with_twin(n: usize, twin: Option<usize>) -> Mesh {
        let mut faces: Vec<Face> = (0..=n)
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
        faces.extend(twin.map(|i| faces[i].clone()));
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
            let mut ring = vec![(i, -1), (i + 1, 1)];
            if twin == Some(i) {
                ring.push((n + 1, -1));
            } else if twin == Some(i + 1) {
                ring.push((n + 1, 1));
            }
            push(&ring, i as f64 + 0.5);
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

    /// A gate from the first cell of `face` to the second, 0.01 cfs per foot above -1 ft, that
    /// moves until the evaluation entering outer iteration 5 (0-based).
    struct HeldGate {
        face: usize,
        applied: RefCell<Vec<usize>>,
    }

    impl InteriorFlux for HeldGate {
        fn evaluate(&self, stage: &[f64]) -> Result<Vec<Transfer>, String> {
            let cell = self.face - 1;
            Ok(vec![Transfer {
                face: self.face,
                cell,
                sign: 1.0,
                toward: 1.0,
                group: 0,
                discharge: 0.01 * (1.0 + stage[cell]),
                slope: 0.0,
                mode: TransferMode::AddBetweenCells {
                    cells: [cell, cell + 1],
                },
                evaluated: 0.0,
                open_area: 0.0,
                submergence: 0.0,
            }])
        }

        fn relax(
            &self,
            _fresh: &mut [Transfer],
            _applied: &[Transfer],
            k: usize,
        ) -> Result<bool, String> {
            self.applied.borrow_mut().push(k);
            Ok(k < 5)
        }
    }

    /// Each cell stores 1 ft³ per foot and trades 0.5 ft³ per foot with its neighbours. Cell 60
    /// gets 1 ft³, which the first solve balances and the second one confirms.
    #[test]
    fn local_outer_iterations_close_the_balance_and_leave_the_workspace_clean() {
        let n = 200;
        let mesh = strip_of(n);
        let mut pattern = CsrPattern {
            n,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let mut values = Vec::new();
        let mut face_slots = vec![None; n + 1];
        for cell in 0..n {
            pattern.col_idx.push(cell);
            values.push(2.0);
            if cell + 1 < n {
                face_slots[cell + 1] = Some(values.len());
                pattern.col_idx.push(cell + 1);
                values.push(-0.5);
            }
            pattern.row_ptr.push(values.len());
        }
        let full = CsrMatrix { pattern, values };
        let mut face_terms = vec![FaceTerm::Interior { conductance: 0.5 }; n + 1];
        face_terms[0] = FaceTerm::Closed;
        face_terms[n] = FaceTerm::Closed;
        let pressure = vec![
            crate::dw::FacePressure {
                factor: 0.5,
                inverse_distance: 1.0,
            };
            n + 1
        ];
        let weights = vec![0.5; n + 1];
        let mut workspace = PartialWorkspace::new(&mesh);
        let (before, mut stage) = (vec![0.0; n], vec![0.0; n]);
        for cell in [30, 60, 90, 120] {
            stage[cell] = 0.02;
        }
        let mut choose = |current: Option<&[usize]>, stage: &[f64]| {
            let current = CurrentGrid { cells: current };
            workspace.select(
                &mesh,
                stage,
                &before,
                &before,
                false,
                0.01,
                &current,
                &[],
                &[],
            )
        };
        let cells = choose(None, &stage).unwrap();
        assert_eq!(cells.len(), 44);
        let mut base_target = vec![0.0; n];
        base_target[60] = 1.0;
        let beds = vec![-10.0; n];
        let step = PartialStep {
            mesh: &mesh,
            active: CurrentGrid { cells: None },
            beds: &beds,
            face_slots: &face_slots,
            full: &full,
            stage_faces: &[],
            prepared: PreparedFaces {
                weights: &weights,
                outer_stage_weights: &weights,
                pressure: &pressure,
            },
            previous_stage: &before,
            base_target: &base_target,
            late_sources: None,
            face_terms: &face_terms,
            limits: &[],
            transfers: None,
            imposed: &[],
            structures: &[],
            controls: capped_controls(false),
            solves_before: 0,
            strict_volume: false,
        };
        let done = workspace
            .try_correction(&cells, step, &stage, |_, z| (z, 1.0), "amg-spd")
            .unwrap()
            .unwrap();
        assert_eq!((done.outers, done.solves), (2, 2));
        assert!(done.held.is_empty());
        let z = &done.stage;
        let left_over = 1.0 - z[60] - 0.5 * (z[60] - z[61]) - 0.5 * (z[60] - z[59]);
        assert!(z[60] > 0.5 && left_over.abs() < 1e-6, "{left_over}");

        // A gate from cell `from` to the next that is held open until the step's fifth outer
        // iteration. Outside the grid (cell 150) no stage changes and only its flow goes on;
        // inside (cell 60) the last solve balances the flow it reports.
        for (from, inside) in [(150, false), (60, true)] {
            let gate = HeldGate {
                face: from + 1,
                applied: RefCell::default(),
            };
            let held = gate.evaluate(&stage).unwrap();
            let whole = CurrentGrid { cells: None };
            let cells = workspace
                .select(
                    &mesh,
                    &stage,
                    &before,
                    &before,
                    false,
                    0.01,
                    &whole,
                    &[],
                    &[],
                )
                .unwrap();
            let step = || PartialStep {
                mesh: &mesh,
                active: CurrentGrid { cells: None },
                beds: &beds,
                face_slots: &face_slots,
                full: &full,
                stage_faces: &[],
                prepared: PreparedFaces {
                    weights: &weights,
                    outer_stage_weights: &weights,
                    pressure: &pressure,
                },
                previous_stage: &before,
                base_target: &base_target,
                late_sources: None,
                face_terms: &face_terms,
                limits: &[],
                transfers: Some(LocalTransfers {
                    interior: &gate,
                    held: &held,
                    moving: true,
                    outers_before: 2,
                }),
                imposed: &[],
                structures: &[],
                controls: StepControls {
                    max_iterations: 20,
                    ..capped_controls(false)
                },
                solves_before: 0,
                strict_volume: false,
            };
            let done = workspace
                .try_correction(&cells, step(), &stage, |_, z| (z, 1.0), "amg-spd")
                .unwrap()
                .unwrap();
            // The step's iterations 3 to 5 are held open, so the sixth ends it.
            assert_eq!(done.outers, 4, "{from}");
            assert_eq!(*gate.applied.borrow(), [3, 4, 5], "{from}");
            let q = done.held[0].discharge;
            let z = &done.stage;
            let gate_out = if inside { q } else { 0.0 };
            let left_over = 1.0 - z[60] - 0.5 * (z[60] - z[61]) - 0.5 * (z[60] - z[59]) - gate_out;
            assert!(left_over.abs() < 1e-6, "{from}: {left_over}");
            assert!(!done.empty);
            if inside {
                assert!((q - 0.01 * (1.0 + z[60])).abs() < 1e-3, "{q}");
            } else {
                assert_eq!([z[150], z[151], q], [0.0, 0.0, 0.01]);
            }

            // The HEC-RAS 6.6 rule: once no cell moves the grid is empty, which ends the step
            // while the gate still moves (BaldEagle p06: status 7, no cell, 0 % active).
            workspace.set_empty_grid_ends_step(true);
            let cells = workspace
                .select(
                    &mesh,
                    &stage,
                    &before,
                    &before,
                    false,
                    0.01,
                    &whole,
                    &[],
                    &[],
                )
                .unwrap();
            gate.applied.borrow_mut().clear();
            let done = workspace
                .try_correction(&cells, step(), &stage, |_, z| (z, 1.0), "amg-spd")
                .unwrap()
                .unwrap();
            workspace.set_empty_grid_ends_step(false);
            assert!(done.empty, "{from}");
            assert!(done.outers < 4, "{from}: {}", done.outers);
            assert_eq!(gate.applied.borrow().len(), done.outers - 1, "{from}");
            assert_eq!((done.residual, done.correction), ((0.0, -1), (0.0, -1)));
            assert_eq!(done.stage, done.reference);
        }
        assert!(workspace.levels.iter().all(|&level| level == OUTSIDE));
        assert!(workspace.next_levels.iter().all(|&level| level == OUTSIDE));
        assert!(workspace.positions.iter().all(|&pos| pos == usize::MAX));
    }

    /// Two faces between cells 59 and 60 share one matrix entry that holds both weights. The
    /// local system takes the entry once, so the balance of both cells closes over two faces.
    #[test]
    fn two_faces_between_the_same_cells_are_counted_once() {
        let (n, twin) = (200, 60);
        let mesh = strip_with_twin(n, Some(twin));
        let faces = mesh.faces.len();
        let (pattern, face_slots) = crate::features::pressure_pattern(&mesh);
        assert_eq!(face_slots[twin], face_slots[n + 1]);
        let mut values = vec![0.0; pattern.col_idx.len()];
        for face in (1..n).chain([n + 1]) {
            values[face_slots[face].unwrap()] -= 0.5;
            for cell in mesh.faces[face].cells {
                values[pattern.row_ptr[cell]] += 0.5;
            }
        }
        for cell in 0..n {
            values[pattern.row_ptr[cell]] += 1.0;
        }
        let full = CsrMatrix { pattern, values };
        let mut face_terms = vec![FaceTerm::Interior { conductance: 0.5 }; faces];
        face_terms[0] = FaceTerm::Closed;
        face_terms[n] = FaceTerm::Closed;
        let pressure = vec![
            crate::dw::FacePressure {
                factor: 0.5,
                inverse_distance: 1.0,
            };
            faces
        ];
        let weights = vec![0.5; faces];
        let (before, mut stage) = (vec![0.0; n], vec![0.0; n]);
        stage[twin] = 0.02;
        let mut workspace = PartialWorkspace::new(&mesh);
        let whole = CurrentGrid { cells: None };
        let cells = workspace
            .select(
                &mesh,
                &stage,
                &before,
                &before,
                false,
                0.01,
                &whole,
                &[],
                &[],
            )
            .unwrap();
        let mut base_target = vec![0.0; n];
        base_target[twin] = 1.0;
        let step = PartialStep {
            mesh: &mesh,
            active: CurrentGrid { cells: None },
            beds: &vec![-10.0; n],
            face_slots: &face_slots,
            full: &full,
            stage_faces: &[],
            prepared: PreparedFaces {
                weights: &weights,
                outer_stage_weights: &weights,
                pressure: &pressure,
            },
            previous_stage: &before,
            base_target: &base_target,
            late_sources: None,
            face_terms: &face_terms,
            limits: &[],
            transfers: None,
            imposed: &[],
            structures: &[],
            controls: capped_controls(false),
            solves_before: 0,
            strict_volume: false,
        };
        let done = workspace
            .try_correction(&cells, step, &stage, |_, z| (z, 1.0), "amg-spd")
            .unwrap()
            .unwrap();
        let z = &done.stage;
        let across = z[twin] - z[twin - 1];
        let kept = 1.0 - z[twin] - across - 0.5 * (z[twin] - z[twin + 1]);
        let passed = across - z[twin - 1] - 0.5 * (z[twin - 1] - z[twin - 2]);
        assert!(z[twin] > 0.4, "{}", z[twin]);
        assert!(kept.abs() < 1e-6 && passed.abs() < 1e-6, "{kept} {passed}");
    }

    /// a 1.13M-cell estuary plan (theta 0.6): HEC-RAS 7.0.2 makes its local solves at every theta.
    #[test]
    fn a_local_grid_takes_the_step_start_share_of_the_flows_when_theta_is_below_one() {
        let (n, theta, conductance) = (200, 0.6, 0.5);
        let mesh = strip_of(n);
        let (pattern, face_slots) = crate::features::pressure_pattern(&mesh);
        let controls = StepControls {
            theta,
            ..capped_controls(false)
        };
        let weight = theta * controls.seconds * conductance;
        let mut values = vec![0.0; pattern.col_idx.len()];
        for face in 1..n {
            values[face_slots[face].unwrap()] -= weight;
        }
        let full = CsrMatrix { pattern, values };
        let elevation = 0.7;
        let mut face_terms = vec![FaceTerm::Interior { conductance }; n + 1];
        face_terms[0] = FaceTerm::Stage {
            conductance,
            elevation,
        };
        face_terms[n] = FaceTerm::Closed;
        let stage_faces = [StageFace {
            index: 0,
            cell: 0,
            elevation,
        }];
        let pressure = vec![
            crate::dw::FacePressure {
                factor: conductance,
                inverse_distance: 1.0,
            };
            n + 1
        ];
        let weights = vec![weight; n + 1];
        let before: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let outer = vec![0.0; n];
        let mut stage = outer.clone();
        stage[2] = 0.02;
        let mut workspace = PartialWorkspace::new(&mesh);
        let whole = CurrentGrid { cells: None };
        let cells = workspace
            .select(
                &mesh,
                &stage,
                &outer,
                &before,
                false,
                0.01,
                &whole,
                &[],
                &[],
            )
            .unwrap();
        let last = *cells.last().unwrap();
        assert_eq!(cells, (0..=last).collect::<Vec<_>>());
        let base_target = vec![0.25; n];
        let step = PartialStep {
            mesh: &mesh,
            beds: &vec![-10.0; n],
            face_slots: &face_slots,
            full: &full,
            stage_faces: &stage_faces,
            prepared: PreparedFaces {
                weights: &weights,
                outer_stage_weights: &weights,
                pressure: &pressure,
            },
            previous_stage: &before,
            active: CurrentGrid { cells: None },
            base_target: &base_target,
            late_sources: None,
            face_terms: &face_terms,
            limits: &[],
            transfers: None,
            imposed: &[],
            structures: &[],
            controls,
            solves_before: 0,
            strict_volume: false,
        };
        let z = workspace
            .try_correction(&cells, step, &stage, |_, z| (z, 1.0), "amg-spd")
            .unwrap()
            .unwrap()
            .stage;
        // The volume through a face: the weighted heads of the end and the start of the step.
        let moved = |now: f64, start: f64| {
            controls.seconds * conductance * (theta * now + (1.0 - theta) * start)
        };
        for cell in 0..=last {
            let below = if cell == 0 {
                moved(elevation - z[0], elevation - before[0])
            } else {
                moved(z[cell - 1] - z[cell], before[cell - 1] - before[cell])
            };
            // The cut face keeps the flow of the stages that entered the local solve.
            let edge = if cell == last { &stage } else { &z };
            let above = moved(edge[cell] - edge[cell + 1], before[cell] - before[cell + 1]);
            let left = base_target[cell] - z[cell] + below - above;
            assert!(left.abs() < 1e-8, "cell {cell}: {left:.3e}");
        }
    }

    #[test]
    fn the_next_grid_must_be_under_the_fraction_of_the_one_in_use() {
        let mesh = strip_of(200);
        let mut workspace = PartialWorkspace::new(&mesh);
        let before = vec![0.0; 200];
        let moved = |cells: &[usize]| {
            let mut stage = before.clone();
            for &cell in cells {
                stage[cell] = 0.02;
            }
            stage
        };
        let (weights, terms) = (vec![0.5; 201], vec![FaceTerm::Closed; 201]);
        let pattern = CsrPattern {
            n: 0,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let full = CsrMatrix {
            pattern,
            values: Vec::new(),
        };
        let step = PartialStep {
            mesh: &mesh,
            active: CurrentGrid { cells: None },
            beds: &before,
            face_slots: &[],
            full: &full,
            stage_faces: &[],
            prepared: PreparedFaces {
                weights: &weights,
                outer_stage_weights: &weights,
                pressure: &[],
            },
            previous_stage: &before,
            base_target: &before,
            late_sources: None,
            face_terms: &terms,
            limits: &[],
            transfers: None,
            imposed: &[],
            structures: &[],
            controls: capped_controls(false),
            solves_before: 0,
            strict_volume: false,
        };
        let current = CurrentGrid { cells: None };
        let seeds = moved(&[30, 60, 90, 120]);
        let first = workspace.select(
            &mesh,
            &seeds,
            &before,
            &before,
            false,
            0.01,
            &current,
            &[],
            &[],
        );
        assert_eq!(first.unwrap().len(), 44);
        // Eleven cells of 44 are under 30 percent; two groups of eleven are not.
        assert_eq!(
            workspace.select_next(&step, &moved(&[60, 90]), &before),
            None
        );
        assert_eq!(workspace.visited.len(), 44);
        assert_eq!(
            workspace.select_next(&step, &moved(&[60]), &before),
            Some((55..66).collect())
        );
        assert_eq!(workspace.visited.len(), 11);
        // A cell outside the grid in use does not seed the next one.
        assert_eq!(workspace.select_next(&step, &moved(&[120]), &before), None);
    }

    /// The grid in use ends at cell 125. One around cell 124 reaches 129, as on the whole mesh.
    #[allow(clippy::needless_range_loop)]
    #[test]
    fn the_next_grid_grows_past_the_edge_of_the_one_in_use() {
        let mesh = strip_of(200);
        let mut workspace = PartialWorkspace::new(&mesh);
        let before = vec![0.0; 200];
        let mut stage = before.clone();
        stage[124] = 0.02;
        let current: Vec<usize> = (81..=125).collect();
        let grid = workspace.grow(
            &mesh,
            &stage,
            &before,
            &before,
            false,
            0.01,
            &CurrentGrid {
                cells: Some(&current),
            },
            &[],
            &[],
            true,
        );
        assert_eq!(grid, Some((119..130).collect()));
    }

    /// The bed-level ghost beside cell 0 lies 1 ft under its face. It is not in the step's active
    /// grid and joins with the first local grid, so it seeds the next choice and no later one.
    #[test]
    fn a_ghost_that_joins_with_a_local_grid_seeds_the_next_choice_once() {
        let n = 400;
        let mesh = strip_of(n);
        let before = vec![0.0; n];
        let moved = |cells: &[usize]| {
            let mut stage = before.clone();
            for &cell in cells {
                stage[cell] = 0.02;
            }
            stage
        };
        let (weights, terms) = (vec![0.5; n + 1], vec![FaceTerm::Closed; n + 1]);
        let full = CsrMatrix {
            pattern: CsrPattern {
                n: 0,
                row_ptr: vec![0],
                col_idx: Vec::new(),
            },
            values: Vec::new(),
        };
        let physical: Vec<usize> = (0..n).collect();
        // With the ghost in the active grid its reference is the stage of the last iteration.
        let with_ghost: Vec<usize> = (0..=n).collect();
        let seeds = moved(&[3, 60, 90, 120, 150, 180]);
        for (active, joins) in [(&physical, true), (&with_ghost, false)] {
            let step = PartialStep {
                mesh: &mesh,
                previous_stage: &before,
                active: CurrentGrid {
                    cells: Some(active),
                },
                beds: &before,
                face_slots: &[],
                full: &full,
                stage_faces: &[],
                prepared: PreparedFaces {
                    weights: &weights,
                    outer_stage_weights: &weights,
                    pressure: &[],
                },
                base_target: &before,
                late_sources: None,
                face_terms: &terms,
                limits: &[],
                transfers: None,
                imposed: &[],
                structures: &[],
                controls: capped_controls(false),
                solves_before: 0,
                strict_volume: false,
            };
            let mut workspace = PartialWorkspace::new(&mesh);
            let first = |workspace: &mut PartialWorkspace| {
                let grid = workspace.select(
                    &mesh,
                    &seeds,
                    &before,
                    &before,
                    false,
                    0.01,
                    &step.active,
                    &[],
                    &[],
                );
                // Cells 0 to 8 and five groups of eleven, with the ghost.
                assert_eq!(grid.unwrap().len(), 64);
                assert_eq!(workspace.visited.len(), 65);
            };
            first(&mut workspace);
            // The ghost and cells 0 to 4 beside the eleven around cell 60: 17 of at most 19.
            let around: Vec<usize> = (55..66).collect();
            let mut expected: Vec<usize> = if joins { (0..5).collect() } else { Vec::new() };
            expected.extend(&around);
            assert_eq!(
                workspace.select_next(&step, &moved(&[60]), &before),
                Some(expected)
            );
            workspace.reset_levels();
            first(&mut workspace);
            // Refused with two groups moving; by the next iteration the ghost has settled.
            assert_eq!(
                workspace.select_next(&step, &moved(&[60, 90]), &before),
                None
            );
            assert_eq!(
                workspace.select_next(&step, &moved(&[60]), &before),
                Some(around)
            );
        }
    }

    #[test]
    fn a_cut_matrix_entry_is_not_solved_again() {
        let levels = [0, 1, FRINGE, FRINGE, OUTSIDE];
        assert!(solves_for(&levels, &[], 7, 0, 1));
        assert!(solves_for(&levels, &[3, 9], 7, 1, 2));
        assert!(!solves_for(&levels, &[3, 7, 9], 7, 1, 2));
        assert!(!solves_for(&levels, &[], 7, 2, 3));
        assert!(!solves_for(&levels, &[], 7, 0, 4));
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

    /// Under `strict_volume`, the local partial-grid solver must NOT break out on the pre-solve
    /// `inner == 1 && entry_residual.0 < tolerance` bypass when pass 0 overshoots a subgrid kink.
    #[test]
    fn strict_volume_partial_grid_rejects_pass0_entry_bypass() {
        let n = 200;
        let mesh = strip_of(n);
        let mut pattern = CsrPattern {
            n,
            row_ptr: vec![0],
            col_idx: Vec::new(),
        };
        let mut values = Vec::new();
        let face_slots = vec![None; n + 1];
        for cell in 0..n {
            pattern.col_idx.push(cell);
            values.push(1.0);
            pattern.row_ptr.push(values.len());
        }
        let full = CsrMatrix { pattern, values };
        let face_terms = vec![FaceTerm::Closed; n + 1];
        let pressure = vec![
            crate::dw::FacePressure {
                factor: 0.0,
                inverse_distance: 1.0,
            };
            n + 1
        ];
        let weights = vec![0.0; n + 1];
        let mut workspace = PartialWorkspace::new(&mesh);
        let before = vec![0.0; n];
        let mut stage = vec![0.0; n];
        stage[60] = 0.02; // seed the local grid around cell 60
        let whole = CurrentGrid { cells: None };
        let cells = workspace
            .select(
                &mesh,
                &stage,
                &before,
                &before,
                true,
                0.01,
                &whole,
                &[],
                &[],
            )
            .unwrap();
        // Reset cell 60 to its dry bed (0.0) with a small inflow 0.0004 ft³ on a 1 ft² cell:
        // pre-solve entry_residual = 0.0004 / max(0.05, 0.1 * 1.0) = 0.004 < volume_tolerance (0.005).
        // Pass-0 step dz = 0.0004 / 0.05 = 0.008 < stage_tolerance (0.01), overshooting the 0.001 ft
        // shelf to V = 0.00705 ft³ with post-solve residual 0.00665 > volume_tolerance (0.005).
        stage[60] = 0.0;
        let mut base_target = vec![0.0; n];
        base_target[60] = 0.0004;
        let beds = vec![0.0; n];
        let storage = |cell: usize, z: f64| -> (f64, f64) {
            if cell == 60 {
                if z <= 0.0 {
                    (0.0, 0.05)
                } else if z <= 0.001 {
                    (0.05 * z, 0.05)
                } else {
                    (0.000_05 + (z - 0.001), 1.0)
                }
            } else if z <= 0.0 {
                (0.0, 1.0)
            } else {
                (z, 1.0)
            }
        };
        let controls = StepControls {
            seconds: 1.0,
            theta: 1.0,
            stage_tolerance: 0.01,
            volume_tolerance: 0.005,
            max_iterations: 20,
            native_iteration_cap: false,
            native_partial_structure_seeds: false,
        };
        let make_step = |strict_volume: bool| PartialStep {
            mesh: &mesh,
            active: CurrentGrid { cells: None },
            beds: &beds,
            face_slots: &face_slots,
            full: &full,
            stage_faces: &[],
            prepared: PreparedFaces {
                weights: &weights,
                outer_stage_weights: &weights,
                pressure: &pressure,
            },
            previous_stage: &before,
            base_target: &base_target,
            late_sources: None,
            face_terms: &face_terms,
            limits: &[],
            transfers: None,
            imposed: &[],
            structures: &[],
            controls,
            solves_before: 0,
            strict_volume,
        };

        // Default reproduces native entry-residual bypass after pass 0.
        let native = workspace
            .try_correction(&cells, make_step(false), &stage, storage, "amg-spd")
            .unwrap()
            .unwrap();
        assert!(
            (native.stage[60] - 0.008).abs() < 1e-6,
            "default should reproduce pass-0 overshoot: z={}",
            native.stage[60]
        );

        // `strict_volume` must reject the pass-0 overshoot and close cell 60's balance.
        let strict = workspace
            .try_correction(&cells, make_step(true), &stage, storage, "amg-spd")
            .unwrap()
            .unwrap();
        let v60 = storage(60, strict.stage[60]).0;
        assert!(
            (v60 - 0.0004).abs() < 1e-9,
            "strict_volume partial grid must close mass balance: V={v60}, z={}",
            strict.stage[60]
        );
    }
}
