//! Local corrections after the full DW solve isolates a persistent stage change.

use crate::dw::{
    FaceTerm, PreparedFaces, RESIDUAL_AREA_FRACTION, StageFace, StepControls,
    pressure_product_with, update_maximum,
};
use crate::mesh::Mesh;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::collections::VecDeque;

const FRINGE: u8 = 5;
/// Native `PARTIAL_GRID_FRACTION_DW`, read at run time from the solver controls.
const PARTIAL_FRACTION: f64 = 0.3;
const OUTSIDE: u8 = u8::MAX;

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
    /// Stored volume plus sources, before any face term.
    pub base_target: &'a [f64],
    pub face_terms: &'a [FaceTerm],
    pub controls: StepControls,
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
    pub(crate) fn select(
        mesh: &Mesh,
        stage: &[f64],
        outer_stage: &[f64],
        previous_stage: &[f64],
        first_outer: bool,
        tolerance: f64,
        current: &CurrentGrid<'_>,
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
        // A ghost's outer correction compares the raw stage of its physical cell with the
        // ghost value at the start of the outer iteration. Before the first outer iteration
        // that value is the accepted ghost stage, floored at the face invert.
        for face in &mesh.faces {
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
                    if discharge.is_finite()
                        && let Some((_, sign)) = mesh.boundary_cell(face)
                    {
                        balance -= step.controls.seconds * f64::from(sign) * discharge;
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
            if settled {
                break (
                    maximum_volume_residual,
                    maximum_depth,
                    maximum_correction,
                    before,
                );
            }
            // If the local grid does not settle the balance, continue on the full mesh
            // from the prior stage.
            if inner == step.controls.max_iterations {
                return Ok(None);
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
        _ => None,
    }
}
