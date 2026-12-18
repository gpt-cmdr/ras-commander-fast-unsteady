//! Cell continuity after elimination of internal face velocities.

use crate::grid::{CellTable, Face, Grid};
use crate::momentum::FaceMomentum;
use crate::pool::PoolExchange;
use fast_unsteady_bundle::BundleSummary;
use fast_unsteady_linalg::{CsrMatrix, LinearSolver, SolverError};

#[derive(Debug, Clone, Copy)]
pub struct CellStorage {
    pub previous_volume: f64,
    pub trial_volume: f64,
    pub trial_surface_area: f64,
}

/// Linearized theta-weighted face discharge, positive in the downstream direction.
#[derive(Debug, Clone, Copy)]
pub struct FaceFlux {
    /// Discharge at the trial stages.
    pub discharge: f64,
    /// Coefficient of `upstream_correction - downstream_correction`.
    /// Zero for externally prescribed discharges.
    pub stage_response: f64,
}

/// The fixed SPD sparsity and reusable work arrays for a cell correction solve.
pub struct Continuity {
    slots: Vec<(Face, Option<usize>)>,
    matrix: CsrMatrix,
    rhs: Vec<f64>,
}

impl Continuity {
    pub fn new(grid: &Grid) -> Self {
        let pattern = grid.matrix_pattern();
        let slots = grid
            .faces()
            .iter()
            .copied()
            .chain(grid.pool_river_cells().iter().map(|&cell| Face {
                upstream: Some(cell),
                downstream: Some(0),
            }))
            .map(|face| {
                let entry = face.upstream.zip(face.downstream).map(|(up, down)| {
                    let (row, col) = (up.min(down), up.max(down));
                    let lo = pattern.row_ptr[row];
                    let hi = pattern.row_ptr[row + 1];
                    lo + pattern.col_idx[lo..hi].binary_search(&col).unwrap()
                });
                (face, entry)
            })
            .collect();
        let values = vec![0.0; pattern.nnz()];
        let rhs = vec![0.0; pattern.n];
        Self {
            slots,
            matrix: CsrMatrix { pattern, values },
            rhs,
        }
    }

    pub fn analyze(&self, solver: &mut dyn LinearSolver) -> Result<(), SolverError> {
        solver.analyze(&self.matrix.pattern)
    }

    /// Fills the system from storage, river face fluxes, then any lateral segment fluxes.
    pub fn assemble(
        &mut self,
        dt_seconds: f64,
        storage: &[CellStorage],
        fluxes: &[FaceFlux],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        if storage.len() != self.rhs.len() || fluxes.len() != self.slots.len() {
            return Err(SolverError::DimensionMismatch(
                "Q1D storage or face flux length".into(),
            ));
        }
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(SolverError::Backend(
                "Q1D time step must be finite and positive".into(),
            ));
        }
        let diagonal = &self.matrix.pattern.row_ptr;
        self.matrix.values.fill(0.0);
        self.rhs.fill(0.0);
        for ((face, off_diagonal), flux) in self.slots.iter().zip(fluxes) {
            let coefficient = dt_seconds * flux.stage_response;
            if !flux.discharge.is_finite()
                || !coefficient.is_finite()
                || flux.stage_response < 0.0
                || (off_diagonal.is_none() && flux.stage_response != 0.0)
            {
                return Err(SolverError::Backend(
                    "invalid Q1D face flux or stage response".into(),
                ));
            }
            if let Some(slot) = off_diagonal {
                self.matrix.values[*slot] -= coefficient;
            }
            if let Some(cell) = face.upstream {
                self.matrix.values[diagonal[cell]] += coefficient;
                self.rhs[cell] -= flux.discharge;
            }
            if let Some(cell) = face.downstream {
                self.matrix.values[diagonal[cell]] += coefficient;
                self.rhs[cell] += flux.discharge;
            }
        }
        for (cell, s) in storage.iter().enumerate() {
            if [s.previous_volume, s.trial_volume, s.trial_surface_area]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(SolverError::Backend(format!(
                    "invalid Q1D cell storage at cell {}",
                    cell + 1
                )));
            }
            let diag = self.matrix.values[diagonal[cell]] + s.trial_surface_area;
            let rhs = (s.previous_volume - s.trial_volume) + dt_seconds * self.rhs[cell];
            if !diag.is_finite() || !rhs.is_finite() {
                return Err(SolverError::Backend(format!(
                    "non-finite Q1D system at cell {}",
                    cell + 1
                )));
            }
            self.matrix.values[diagonal[cell]] = diag;
            self.rhs[cell] = rhs;
        }
        Ok((&self.matrix, &self.rhs))
    }

    pub fn solve(
        &mut self,
        solver: &mut dyn LinearSolver,
        dt_seconds: f64,
        storage: &[CellStorage],
        fluxes: &[FaceFlux],
        correction: &mut [f64],
    ) -> Result<(), SolverError> {
        let (matrix, rhs) = self.assemble(dt_seconds, storage, fluxes)?;
        solver.factor_solve(matrix, rhs, correction)
    }
}

/// Continuity system for Newton updates with face momentum held fixed.
pub struct FrozenContinuity {
    pressure: CsrMatrix,
    source: Vec<f64>,
    native_reduction: bool,
    system: CsrMatrix,
    rhs: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct IterationLimits {
    pub tolerance_ft: f64,
    pub max_solves: usize,
}

impl IterationLimits {
    pub fn read(bundle: &BundleSummary) -> Result<Self, String> {
        let parameter = |name: &str| {
            bundle
                .plan_parameters
                .get(name)
                .and_then(|value| value.as_f64())
                .ok_or_else(|| format!("missing Q1D plan parameter {name}"))
        };
        let tolerance_ft = parameter("1D Water Surface Elevation Tolerance")?;
        let max_solves = parameter("1D Maximum Iterations")?;
        if !tolerance_ft.is_finite()
            || tolerance_ft <= 0.0
            || !(1.0..=f64::from(u32::MAX)).contains(&max_solves)
            || max_solves.fract() != 0.0
        {
            return Err("invalid Q1D inner Newton settings".into());
        }
        Ok(Self {
            tolerance_ft,
            max_solves: max_solves as usize,
        })
    }

    /// The first solve is unconditional. Further solves require an above-tolerance residual.
    pub fn continues_inner(self, solves: usize, residual_ft: f64) -> bool {
        solves == 0 || (solves < self.max_solves && residual_ft >= self.tolerance_ft)
    }

    /// After an outer pass, checks the total solves in this step and the maximum stage change.
    pub fn continues_outer(self, total_solves: usize, stage_change_ft: f64) -> bool {
        total_solves < self.max_solves && stage_change_ft >= self.tolerance_ft
    }
}

#[derive(Debug)]
pub struct InnerSolution {
    pub stage_ft: Vec<f64>,
    pub solves: usize,
    pub residual_ft: f64,
}

impl FrozenContinuity {
    /// Assembles the frozen face terms using the supplied traversal order of each cell.
    /// Each face's constant volume is positive in the downstream direction.
    pub fn new(
        grid: &Grid,
        cell_faces: &[Vec<usize>],
        face_terms: &[FaceMomentum],
    ) -> Result<Self, SolverError> {
        Self::with_stage_boundaries(grid, cell_faces, face_terms, &[], false)
    }

    pub(crate) fn with_stage_boundaries(
        grid: &Grid,
        cell_faces: &[Vec<usize>],
        face_terms: &[FaceMomentum],
        downstream_stages_ft: &[Option<f64>],
        native_reduction: bool,
    ) -> Result<Self, SolverError> {
        Self::with_terms(
            grid,
            cell_faces,
            face_terms,
            downstream_stages_ft,
            native_reduction,
            &[],
        )
    }

    /// Assembles each frozen lateral segment between its river row and the pool row.
    pub fn with_pool_exchanges(
        grid: &Grid,
        cell_faces: &[Vec<usize>],
        face_terms: &[FaceMomentum],
        exchanges: &[PoolExchange],
        trial_stage_ft: &[f64],
        dt_s: f64,
    ) -> Result<Self, SolverError> {
        let river = grid.pool_river_cells();
        if trial_stage_ft.len() != grid.cells().len()
            || river.is_empty()
            || river.len() != exchanges.len()
            || dt_s <= 0.0
            || !dt_s.is_finite()
        {
            return Err(SolverError::DimensionMismatch(
                "invalid Q1D lateral pool stages, exchanges or timestep".into(),
            ));
        }
        let pool_terms: Vec<_> = river
            .iter()
            .zip(exchanges)
            .map(|(&cell, exchange)| {
                exchange.linearize(dt_s, trial_stage_ft[cell], trial_stage_ft[0])
            })
            .collect();
        Self::with_terms(grid, cell_faces, face_terms, &[], true, &pool_terms)
    }

    fn with_terms(
        grid: &Grid,
        cell_faces: &[Vec<usize>],
        face_terms: &[FaceMomentum],
        downstream_stages_ft: &[Option<f64>],
        native_reduction: bool,
        pool_terms: &[FaceMomentum],
    ) -> Result<Self, SolverError> {
        let pattern = grid.matrix_pattern();
        if cell_faces.len() != pattern.n
            || face_terms.len() != grid.faces().len()
            || (!downstream_stages_ft.is_empty() && downstream_stages_ft.len() != face_terms.len())
            || pool_terms.len() != grid.pool_river_cells().len()
        {
            return Err(SolverError::DimensionMismatch(
                "Q1D frozen momentum dimensions".into(),
            ));
        }
        let mut pressure = vec![0.0; pattern.nnz()];
        let mut source = vec![0.0; pattern.n];
        for (cell, ordered) in cell_faces.iter().enumerate() {
            let begin = pattern.row_ptr[cell];
            let end = pattern.row_ptr[cell + 1];
            for &index in ordered {
                let face = grid.faces().get(index).ok_or_else(|| {
                    SolverError::DimensionMismatch("Q1D cell face index outside the grid".into())
                })?;
                let term = face_terms[index];
                if !term.constant_ft3.is_finite()
                    || !term.pressure_ft2.is_finite()
                    || term.pressure_ft2 < 0.0
                {
                    return Err(SolverError::Backend("invalid frozen Q1D face term".into()));
                }
                let (adjacent, inflow_sign) = if face.downstream == Some(cell) {
                    (face.upstream, 1.0)
                } else if face.upstream == Some(cell) {
                    (face.downstream, -1.0)
                } else {
                    return Err(SolverError::DimensionMismatch(
                        "Q1D face is not incident to the cell".into(),
                    ));
                };
                source[cell] += inflow_sign * term.constant_ft3;
                if let Some(adjacent) = adjacent {
                    pressure[begin] += term.pressure_ft2;
                    if adjacent > cell {
                        let slot = pattern.col_idx[begin..end]
                            .binary_search(&adjacent)
                            .unwrap();
                        pressure[begin + slot] -= term.pressure_ft2;
                    }
                } else if let Some(stage) = downstream_stages_ft.get(index).copied().flatten() {
                    pressure[begin] += term.pressure_ft2;
                    source[cell] += term.pressure_ft2 * stage;
                } else if term.pressure_ft2 != 0.0 {
                    return Err(SolverError::Backend(
                        "external Q1D face has a pressure coefficient".into(),
                    ));
                }
            }
        }
        for (i, (&cell, term)) in grid.pool_river_cells().iter().zip(pool_terms).enumerate() {
            if !term.pressure_ft2.is_finite()
                || term.pressure_ft2 < 0.0
                || !term.constant_ft3.is_finite()
            {
                return Err(SolverError::Backend("invalid Q1D lateral pool term".into()));
            }
            // The ordered pool links occupy the entire first row after its diagonal.
            pressure[0] += term.pressure_ft2;
            pressure[i + 1] -= term.pressure_ft2;
            pressure[pattern.row_ptr[cell]] += term.pressure_ft2;
            source[0] += term.constant_ft3;
            source[cell] -= term.constant_ft3;
        }
        let pressure = CsrMatrix {
            pattern,
            values: pressure,
        };
        Ok(Self {
            source,
            native_reduction,
            system: pressure.clone(),
            rhs: vec![0.0; pressure.pattern.n],
            pressure,
        })
    }

    pub fn analyze(&self, solver: &mut dyn LinearSolver) -> Result<(), SolverError> {
        solver.analyze(&self.pressure.pattern)
    }

    /// Adds lateral discharges to the physical cell continuity equations. Inflow is positive.
    pub(crate) fn add_cell_inflows(
        &mut self,
        inflows_cfs: &[f64],
        dt_s: f64,
    ) -> Result<(), SolverError> {
        if inflows_cfs.len() != self.source.len() {
            return Err(SolverError::DimensionMismatch(
                "Q1D lateral inflow row count differs from the cell count".into(),
            ));
        }
        for (source, discharge) in self.source.iter_mut().zip(inflows_cfs) {
            let volume = discharge * dt_s;
            if !volume.is_finite() {
                return Err(SolverError::Backend("non-finite Q1D lateral inflow".into()));
            }
            *source += volume;
        }
        Ok(())
    }

    /// Updates the pressure residual and adds the trial stage's storage derivatives.
    pub fn assemble(
        &mut self,
        stage_ft: &[f64],
        storage: &[CellStorage],
    ) -> Result<(&CsrMatrix, &[f64]), SolverError> {
        let pattern = &self.pressure.pattern;
        if stage_ft.len() != pattern.n || storage.len() != pattern.n {
            return Err(SolverError::DimensionMismatch(
                "Q1D frozen continuity stage and storage dimensions".into(),
            ));
        }
        let coefficients = &self.pressure.values;
        self.system.values.copy_from_slice(coefficients);
        // Accumulate each upper row, then add the reflected lower entries in row order.
        for (cell, range) in pattern.row_ptr.windows(2).enumerate() {
            let span = range[0]..range[1];
            let row = &coefficients[span.clone()];
            let columns = &pattern.col_idx[span];
            self.rhs[cell] = if self.native_reduction {
                native_upper_product(row, columns, stage_ft)
            } else {
                row.iter()
                    .zip(columns)
                    .fold(0.0, |value, (&coefficient, &column)| {
                        value + coefficient * stage_ft[column]
                    })
            };
        }
        for (cell, range) in pattern.row_ptr.windows(2).enumerate() {
            let span = range[0] + 1..range[1];
            for (&coefficient, &column) in coefficients[span.clone()]
                .iter()
                .zip(&pattern.col_idx[span])
            {
                self.rhs[column] += coefficient * stage_ft[cell];
            }
        }
        for (cell, s) in storage.iter().enumerate() {
            self.rhs[cell] = if self.native_reduction {
                ((self.source[cell] + s.previous_volume) - s.trial_volume) - self.rhs[cell]
            } else {
                (self.source[cell] - self.rhs[cell]) + (s.previous_volume - s.trial_volume)
            };
            self.system.values[pattern.row_ptr[cell]] += s.trial_surface_area;
            if !self.rhs[cell].is_finite()
                || !self.system.values[pattern.row_ptr[cell]].is_finite()
                || s.trial_surface_area < 0.0
            {
                return Err(SolverError::Backend(format!(
                    "invalid frozen Q1D system at cell {}",
                    cell + 1
                )));
            }
        }
        Ok((&self.system, &self.rhs))
    }

    /// Applies inner Newton corrections with frozen face momentum and previous-step storage.
    /// The caller selects which outer solution to accept, including at the solve limit.
    pub fn solve_stages(
        &mut self,
        solver: &mut dyn LinearSolver,
        cells: &[CellTable],
        previous_volume_ft3: &[f64],
        initial_stage_ft: &[f64],
        iteration: IterationLimits,
    ) -> Result<InnerSolution, SolverError> {
        let n = self.pressure.pattern.n;
        if [
            cells.len(),
            previous_volume_ft3.len(),
            initial_stage_ft.len(),
        ] != [n; 3]
        {
            return Err(SolverError::DimensionMismatch(
                "Q1D inner Newton state dimensions".into(),
            ));
        }
        if !iteration.tolerance_ft.is_finite()
            || iteration.tolerance_ft <= 0.0
            || iteration.max_solves == 0
        {
            return Err(SolverError::Backend(
                "invalid Q1D inner Newton settings".into(),
            ));
        }

        let mut result = InnerSolution {
            stage_ft: initial_stage_ft.to_vec(),
            solves: 0,
            residual_ft: 0.0,
        };
        let mut correction = vec![0.0; n];
        let mut best_stages = Vec::new();
        let mut best_residual = f64::INFINITY;
        let mut storage = vec![
            CellStorage {
                previous_volume: 0.0,
                trial_volume: 0.0,
                trial_surface_area: 0.0,
            };
            n
        ];
        loop {
            for i in 0..n {
                let trial = cells[i]
                    .at_stage(result.stage_ft[i])
                    .map_err(SolverError::Backend)?;
                storage[i] = CellStorage {
                    previous_volume: previous_volume_ft3[i],
                    trial_volume: trial.volume,
                    trial_surface_area: trial.surface_area,
                };
            }
            let (matrix, rhs) = self.assemble(&result.stage_ft, &storage)?;
            result.residual_ft = 0.0;
            for i in 0..n {
                if result.stage_ft[i] > cells[i].rows()[0].elevation {
                    let normalized = rhs[i].abs() / storage[i].trial_surface_area;
                    if !normalized.is_finite() {
                        return Err(SolverError::Backend(format!(
                            "invalid Q1D normalized residual at cell {}",
                            i + 1
                        )));
                    }
                    result.residual_ft = result.residual_ft.max(normalized);
                }
            }
            if !iteration.continues_inner(result.solves, result.residual_ft) {
                return Ok(result);
            }
            solver.factor_solve(matrix, rhs, &mut correction)?;
            for (stage, &change) in result.stage_ft.iter_mut().zip(&correction) {
                *stage += change;
            }
            result.solves += 1;
            // An already-converged initial residual still gets one correction,
            // then native accepts it without evaluating storage at the new stage.
            if result.residual_ft < iteration.tolerance_ft {
                return Ok(result);
            }
            // The native candidate pairs the corrected stage with the residual
            // of the system that produced the correction.
            if result.residual_ft < best_residual {
                best_stages.clone_from(&result.stage_ft);
                best_residual = result.residual_ft;
            }
            if result.solves == iteration.max_solves {
                if best_residual < result.residual_ft {
                    result.stage_ft = best_stages;
                    result.residual_ft = best_residual;
                }
                return Ok(result);
            }
        }
    }
}

fn native_upper_product(coefficients: &[f64], columns: &[usize], stage: &[f64]) -> f64 {
    let (coefficients, tail) = coefficients.as_chunks::<4>();
    let (columns, tail_columns) = columns.as_chunks::<4>();
    let mut sum = 0.0;
    for (a, i) in coefficients.iter().zip(columns) {
        let even = a[0] * stage[i[0]] + a[2] * stage[i[2]];
        let odd = a[1] * stage[i[1]] + a[3] * stage[i[3]];
        sum += even + odd;
    }
    for (&a, &i) in tail.iter().zip(tail_columns).rev() {
        sum += a * stage[i];
    }
    sum
}
