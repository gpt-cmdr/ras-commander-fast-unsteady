//! Local corrections after the full DW solve isolates a persistent stage change.

use crate::dw::{
    FaceTerm, PreparedFaces, RESIDUAL_AREA_FRACTION, StageFace, StepControls, add_late_source,
    pressure_product_with, update_maximum,
};
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;
use std::ffi::OsStr;

const FRINGE: u8 = 5;
/// Native `PARTIAL_GRID_FRACTION_DW`, read at run time from the solver controls.
const PARTIAL_FRACTION: f64 = 0.3;
const OUTSIDE: u8 = u8::MAX;
/// Switch for an assumption, off by default: the ghost of a face with an imposed stage never
/// seeds the local re-solve grid. No solve has confirmed it against HEC-RAS results yet.
pub const IMPOSED_GHOSTS_DO_NOT_SEED_ENV: &str = "FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED";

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

pub(crate) struct PartialGrid {
    levels: Vec<u8>,
    cells: Vec<usize>,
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

impl PartialGrid {
    /// Native `evaluateprtnextloop*grid` and `initprtdynamic`. Seed every cell whose
    /// outer correction exceeds the stage tolerance, including ghost cells, and expand
    /// five face hops. The candidate replaces the current grid only if its physical and
    /// ghost cells do not exceed the truncated 0.3 fraction of the current grid's cells.
    ///
    /// `imposed` lists faces whose ghost holds an imposed stage. HEC-RAS reloads that stage
    /// into the ghost after every solve, so the ghost's outer correction is zero and it never
    /// seeds (read by static inspection; unconfirmed by a solve). The list is empty while
    /// [`IMPOSED_GHOSTS_DO_NOT_SEED_ENV`] is off.
    ///
    /// `structures` are cells that seed whatever their correction (opt-in
    /// `dw.native_partial_structure_seeds`; empty otherwise). HEC-RAS also seeds rating-curve
    /// boundary cells; this route admits no 2D rating curve.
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
        let n = mesh.physical_cell_count;
        let total = mesh.cells.len();
        let mut levels = vec![OUTSIDE; total];
        let mut queue = VecDeque::new();
        for (cell, (&current_stage, &previous)) in stage.iter().zip(outer_stage).enumerate() {
            if (current_stage - previous).abs() > tolerance && current.contains(cell) {
                levels[cell] = 0;
            }
        }
        for &cell in structures {
            levels[cell] = 0;
        }
        let mut held = vec![false; mesh.faces.len()];
        for face in imposed {
            held[face.index] = true;
        }
        // A ghost's outer correction compares the raw stage of its physical cell with the
        // ghost value at the start of the outer iteration. Before the first outer iteration
        // that value is the accepted ghost stage, floored at the face invert.
        for (face, &held) in mesh.faces.iter().zip(&held) {
            if held {
                continue;
            }
            let [a, b] = face.cells;
            let (cell, ghost) = match (a < n, b < n) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => continue,
            };
            let reference = if first_outer {
                previous_stage[cell].max(f64::from(face.minimum_elevation))
            } else {
                outer_stage[cell]
            };
            if (stage[cell] - reference).abs() > tolerance && current.contains(ghost) {
                levels[ghost] = 0;
            }
        }
        queue.extend((0..total).filter(|&cell| levels[cell] == 0));
        let limit =
            (current.cells.map_or(total, <[usize]>::len) as f64 * PARTIAL_FRACTION) as usize;
        if queue.is_empty() || queue.len() > limit {
            return None;
        }
        let mut count = queue.len();
        while let Some(cell) = queue.pop_front() {
            let level = levels[cell];
            if level == FRINGE {
                break;
            }
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if levels[other] == OUTSIDE {
                    levels[other] = level + 1;
                    queue.push_back(other);
                    count += 1;
                }
            }
            if count > limit {
                return None;
            }
        }
        // The fringe does not expand, but native still marks its ghost cells.
        for cell in 0..n {
            if levels[cell] == FRINGE {
                for entry in mesh.cell_faces(cell) {
                    let [a, b] = mesh.faces[entry.face].cells;
                    let other = if a == cell { b } else { a };
                    if other >= n && levels[other] == OUTSIDE {
                        levels[other] = FRINGE;
                        count += 1;
                    }
                }
            }
        }
        if count > limit {
            return None;
        }
        levels.truncate(n);
        let cells: Vec<_> = (0..n).filter(|&cell| levels[cell] != OUTSIDE).collect();
        if cells.is_empty() {
            return None;
        }
        Some(Self { levels, cells })
    }

    pub(crate) fn active_percent(&self) -> f32 {
        (100.0 * (self.cells.len() as f64 / self.levels.len() as f64)) as f32
    }

    fn keeps(&self, a: usize, b: usize) -> bool {
        let (a, b) = (self.levels[a], self.levels[b]);
        a != OUTSIDE && b != OUTSIDE && (a < FRINGE || b < FRINGE)
    }

    pub(crate) fn try_correction(
        &self,
        step: PartialStep<'_>,
        stage: &[f64],
        storage_at: impl Fn(usize, f64) -> (f64, f64),
        backend: &str,
    ) -> Result<Option<PartialCorrection>, String> {
        let Some(mut solver) = variable_pattern_solver(backend) else {
            return Ok(None);
        };
        let mesh = step.mesh;
        let len = self.cells.len();
        let mut positions = vec![usize::MAX; mesh.physical_cell_count];
        for (position, &cell) in self.cells.iter().enumerate() {
            positions[cell] = position;
        }
        let full = step.full;
        let mut matrix = CsrMatrix {
            pattern: CsrPattern {
                n: len,
                row_ptr: vec![0],
                col_idx: Vec::new(),
            },
            values: Vec::new(),
        };
        // Keep the zeroed cut entries in the full pressure stencil. They determine
        // the grouping of the remaining products. The system solved is the local CSR.
        let mut pressure_values = vec![0.0; full.values.len()];
        let mut pressure_diagonal = vec![0.0; mesh.physical_cell_count];
        let mut cut_discharges = vec![None; mesh.faces.len()];
        let mut target = Vec::with_capacity(len);
        let mut rhs = Vec::with_capacity(len);
        for &cell in &self.cells {
            let (volume, area) = storage_at(cell, stage[cell]);
            let mut weights = 0.0;
            // Native rebuilds a local cell's balance from its stored volume and takes the
            // boundary-flux and cut-face volumes in the cell's face order (BaldEagle p18 cell
            // 3200 at 29.1 h: two cut faces, then the Dam gate inflow).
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
                if self.keeps(a, b) {
                    weights -= full.values[slot];
                } else if full.values[slot] != 0.0 {
                    let discharge = *cut_discharges[face].get_or_insert_with(|| {
                        step.prepared.pressure[face].cut_discharge(stage[a], stage[b])
                    });
                    balance -= (discharge * step.controls.seconds) * f64::from(entry.orientation);
                }
            }
            for boundary in step.stage_faces.iter().filter(|face| face.cell == cell) {
                let weight = step.prepared.outer_stage_weights[boundary.index];
                weights += weight;
                balance += weight * boundary.elevation;
            }
            balance = add_late_source(balance, step.late_sources, cell, step.controls.seconds);

            pressure_diagonal[cell] = weights;
            target.push(balance);
            rhs.push(balance - volume);
            matrix.pattern.col_idx.push(positions[cell]);
            let diagonal = weights + area;
            matrix.values.push(if diagonal == 0.0 {
                f64::from(mesh.cells[cell].surface_area)
            } else {
                diagonal
            });
            let row = &full.pattern.row_ptr;
            let entries = row[cell] + 1..row[cell + 1];
            for ((&col, &full_value), pressure_value) in full.pattern.col_idx[entries.clone()]
                .iter()
                .zip(&full.values[entries.clone()])
                .zip(&mut pressure_values[entries])
            {
                if positions[col] != usize::MAX {
                    matrix.pattern.col_idx.push(positions[col]);
                    let value = if self.keeps(cell, col) {
                        full_value
                    } else {
                        0.0
                    };
                    matrix.values.push(value);
                    *pressure_value = value;
                }
            }
            matrix.pattern.row_ptr.push(matrix.values.len());
        }

        let mut pressure = vec![0.0; mesh.physical_cell_count];
        pressure_product_with(
            &full.pattern,
            &pressure_values,
            &pressure_diagonal,
            stage,
            &mut pressure,
        );
        let mut first_residual = (0.0, -1);
        for (balance, &cell) in rhs.iter_mut().zip(&self.cells) {
            *balance -= pressure[cell];
            if stage[cell] > f64::from(mesh.cells[cell].minimum_elevation) {
                let area = storage_at(cell, stage[cell])
                    .1
                    .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[cell].surface_area));
                update_maximum(&mut first_residual, balance.abs() / area, cell);
            }
        }
        solver
            .analyze(&matrix.pattern)
            .map_err(|error| error.to_string())?;
        let mut delta = vec![0.0; len];
        solver
            .factor_solve_analyzed(&matrix, &rhs, &mut delta)
            .map_err(|error| error.to_string())?;

        // Native iterates on the local grid with the matrix of its first solve: each further
        // solve takes the residual at the corrected stage (MKL phase 23 on the same values).
        // The correction it tests and reports is the last increment (BaldEagle p18 at
        // 35.04 h: a first local correction of 0.0115 ft, then a second of 1e-13 ft).
        let mut corrected = stage.to_vec();
        let mut inner = 1;
        // Native reports the residual it evaluated before the last solve.
        let mut before_last = first_residual;
        let (maximum_volume_residual, maximum_depth, maximum_correction, reference) = loop {
            let before = corrected.clone();
            for (&cell, &correction) in self.cells.iter().zip(&delta) {
                if !correction.is_finite() {
                    return Err(format!(
                        "cell {cell}: non-finite partial DW stage correction"
                    ));
                }
                corrected[cell] += correction;
            }
            pressure_product_with(
                &full.pattern,
                &pressure_values,
                &pressure_diagonal,
                &corrected,
                &mut pressure,
            );
            let mut maximum_volume_residual: f64 = 0.0;
            let mut maximum_depth = (0.0, -1);
            let mut maximum_correction = (0.0, -1);
            let mut settled = true;
            for ((&cell, &balance), next) in self.cells.iter().zip(&target).zip(&mut rhs) {
                let geometry = &mesh.cells[cell];
                let elevation = corrected[cell];
                let (volume, area) = storage_at(cell, elevation);
                *next = (balance - volume) - pressure[cell];
                let residual = next.abs();
                maximum_volume_residual = maximum_volume_residual.max(residual);
                if elevation > f64::from(geometry.minimum_elevation) {
                    let area = area.max(RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area));
                    let increment = (elevation - before[cell]).abs();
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
                    break (
                        maximum_volume_residual,
                        maximum_depth,
                        maximum_correction,
                        before,
                    );
                }
                // The full mesh continues from the prior stage.
                AfterLocalSolve::FullMesh => return Ok(None),
                AfterLocalSolve::Solve => {}
            }
            inner += 1;
            before_last = maximum_depth;
            solver
                .solve(&rhs, &mut delta)
                .map_err(|error| error.to_string())?;
        };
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
