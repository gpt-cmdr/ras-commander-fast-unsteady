//! Fixed-pattern diffusion-wave correction solve with frozen face properties.
//!
//! The caller supplies stages and the face conductances and source rates for a time step.
//! The cell solve follows the documented volume balance and piecewise storage law.

use crate::dw_active::{ActiveCache, ActiveDomain};
use crate::dw_partial::{CurrentGrid, PartialGrid, PartialStep};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use fast_unsteady_results::twod::AreaIteration;

pub(crate) const RESIDUAL_AREA_FRACTION: f64 = 0.1;

/// Face term in the outward direction of native connectivity column zero.
#[derive(Debug, Clone, Copy, Default)]
pub enum FaceTerm {
    #[default]
    Closed,
    /// Water exchanges between the two physical cells.
    Interior { conductance: f64 },
    /// A prescribed stage in the external ghost cell.
    Stage { conductance: f64, elevation: f64 },
    /// Signed flow in the stored face-normal direction.
    Flux { discharge: f64 },
}

#[derive(Clone, Copy)]
pub(crate) struct FacePressure {
    pub factor: f64,
    pub inverse_distance: f64,
}

impl FacePressure {
    pub(crate) fn cut_discharge(self, stage_a: f64, stage_b: f64) -> f64 {
        self.factor * (stage_a * self.inverse_distance - stage_b * self.inverse_distance)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedFaces<'a> {
    pub weights: &'a [f64],
    pub outer_stage_weights: &'a [f64],
    pub pressure: &'a [FacePressure],
}

#[derive(Clone, Copy)]
pub(crate) struct StageFace {
    pub index: usize,
    pub cell: usize,
    pub elevation: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct StepControls {
    pub seconds: f64,
    pub theta: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub max_iterations: usize,
}

#[derive(Debug)]
pub struct Step {
    pub stage: Vec<f64>,
    pub discharge: Vec<f64>,
    pub iterations: usize,
    pub maximum_volume_residual: f64,
}

pub struct DiffusionWave<'a> {
    area: &'a FlowArea,
    solver: Box<dyn LinearSolver>,
    matrix: CsrMatrix,
    face_slots: Vec<Option<usize>>,
    diagnostics: AreaIteration,
    outer_reference: Vec<f64>,
    active_boundaries: Vec<usize>,
    active_cache: ActiveCache,
    /// Per-step work buffers, reused across steps (refilled to their initial contents).
    scratch: DwScratch,
    storage: StorageCache,
}

#[derive(Default)]
struct DwScratch {
    target: Vec<f64>,
    base_target: Vec<f64>,
    conductance_sum: Vec<f64>,
    face_weights: Vec<f64>,
    stage_faces: Vec<StageFace>,
    pressure_diag: Vec<f64>,
    target_with_stage: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    pressure: Vec<f64>,
    residual_area: Vec<f64>,
    outer_stage: Vec<f64>,
}

/// Empty `buffer` and refill it with `len` zeros (the contents of a fresh `vec![0.0; len]`).
fn zeroed(buffer: &mut Vec<f64>, len: usize) -> &mut Vec<f64> {
    buffer.clear();
    buffer.resize(len, 0.0);
    buffer
}

/// Each physical cell's `cell_storage` at the last stage it was evaluated at, kept across
/// iterations and steps (`tuning::storage_cache`). `cell_storage` is a pure function of the
/// cell's fixed curve and surface area and the stage, so a cell whose stage bits are unchanged
/// gets exactly the pair the call would return. Most cells keep their stage between iterations.
struct StorageCache {
    enabled: bool,
    /// Stage bits of each entry. The NaN sentinel never equals a stage the step accepts.
    bits: Vec<u64>,
    values: Vec<(f64, f64)>,
    /// `cell_storage` evaluations (phase-profile builds only).
    evaluations: u64,
}

impl StorageCache {
    const EMPTY: u64 = u64::MAX;

    fn new(cells: usize) -> Self {
        Self {
            enabled: crate::tuning::switches().storage_cache,
            bits: vec![Self::EMPTY; cells],
            values: vec![(0.0, 0.0); cells],
            evaluations: 0,
        }
    }

    /// Make the entry of `cell` current for `stage` and return it.
    #[inline]
    fn refresh(&mut self, area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
        let bits = stage.to_bits();
        if !self.enabled || self.bits[cell] != bits {
            if cfg!(feature = "phase-profile") {
                self.evaluations += 1;
            }
            self.values[cell] = storage(area, cell, stage);
            self.bits[cell] = bits;
        }
        self.values[cell]
    }

    /// The entry of `cell` if it is current for `stage`, else a fresh evaluation.
    #[inline]
    fn get(&self, area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
        if self.enabled && self.bits[cell] == stage.to_bits() {
            self.values[cell]
        } else {
            storage(area, cell, stage)
        }
    }
}

#[inline]
fn storage(area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
    cell_storage(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        stage,
    )
}

impl<'a> DiffusionWave<'a> {
    /// Build upper-triangle CSR in native physical cell order. Each interior face contributes
    /// one symmetric coupling. Its symbolic analysis is shared by all iterations and steps.
    pub fn new(area: &'a FlowArea, mut solver: Box<dyn LinearSolver>) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.physical_cell_count;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(n + mesh.faces.len());
        let mut face_slots = vec![None; mesh.faces.len()];
        let mut columns = Vec::new();
        for cell in 0..n {
            col_idx.push(cell);
            columns.clear();
            for entry in mesh.cell_faces(cell) {
                let [a, b] = mesh.faces[entry.face].cells;
                let other = if a == cell { b } else { a };
                if other > cell && other < n {
                    columns.push((other, entry.face));
                }
            }
            columns.sort_unstable();
            for &(other, face) in &columns {
                if col_idx.last() != Some(&other) {
                    col_idx.push(other);
                }
                face_slots[face] = Some(col_idx.len() - 1);
            }
            row_ptr.push(col_idx.len());
        }
        let pattern = CsrPattern {
            n,
            row_ptr,
            col_idx,
        };
        solver.analyze(&pattern).map_err(|e| e.to_string())?;
        let matrix = CsrMatrix {
            values: vec![0.0; pattern.nnz()],
            pattern,
        };
        Ok(Self {
            area,
            solver,
            matrix,
            face_slots,
            // Native reports the initial condition as a step without a solve: no residual or
            // correction cell, status 0, and the full domain active.
            diagnostics: dw_iteration_record(0, 0, (0.0, -1), (0.0, -1), true, 100.0),
            outer_reference: vec![0.0; n],
            active_boundaries: Vec::new(),
            active_cache: ActiveCache::default(),
            scratch: DwScratch::default(),
            storage: StorageCache::new(n),
        })
    }

    /// The full-mesh symbolic pattern, including rows of inactive cells.
    pub fn pattern(&self) -> &CsrPattern {
        &self.matrix.pattern
    }

    pub(crate) fn set_active_boundary_cells(&mut self, cells: Vec<usize>) {
        self.active_boundaries = cells;
    }

    pub(crate) fn diagnostics(&self) -> AreaIteration {
        self.diagnostics
    }

    pub(crate) fn outer_reference(&self) -> &[f64] {
        &self.outer_reference
    }

    /// Advance the volume balance. Source rates are positive into each physical cell. The
    /// output stage includes only physical cells. Discharge has one value per native face.
    pub fn step(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
    ) -> Result<Step, String> {
        self.step_weighted(previous_stage, face_terms, source_rates, controls, None)
    }

    pub(crate) fn step_weighted(
        &mut self,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
    ) -> Result<Step, String> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.step_weighted_with(
            &mut scratch,
            previous_stage,
            face_terms,
            source_rates,
            controls,
            prepared,
        );
        self.scratch = scratch;
        result
    }

    fn step_weighted_with(
        &mut self,
        scratch: &mut DwScratch,
        previous_stage: &[f64],
        face_terms: &[FaceTerm],
        source_rates: &[f64],
        controls: StepControls,
        prepared: Option<PreparedFaces<'_>>,
    ) -> Result<Step, String> {
        let _p = crate::prof::phase("dw.step");
        let mesh = &self.area.mesh;
        let n = mesh.physical_cell_count;
        if previous_stage.len() != n
            || source_rates.len() != n
            || face_terms.len() != mesh.faces.len()
        {
            return Err("DW step input dimensions disagree with mesh".into());
        }
        if !(controls.seconds.is_finite()
            && controls.seconds > 0.0
            && (0.5..=1.0).contains(&controls.theta)
            && controls.stage_tolerance.is_finite()
            && controls.stage_tolerance > 0.0
            && controls.volume_tolerance.is_finite()
            && controls.volume_tolerance > 0.0
            && controls.max_iterations > 0)
        {
            return Err("invalid DW time-step or convergence controls".into());
        }
        for (i, (&stage, &rate)) in previous_stage.iter().zip(source_rates).enumerate() {
            if !stage.is_finite()
                || stage < f64::from(mesh.cells[i].minimum_elevation)
                || !rate.is_finite()
            {
                return Err(format!("cell {i}: invalid initial stage or source rate"));
            }
        }
        let flow_area = self.area;
        let evaluations_before = self.storage.evaluations;
        let p_assemble = crate::prof::phase("dw.assemble");
        let dt = controls.seconds;
        let implicit = controls.theta * dt;
        let explicit = (1.0 - controls.theta) * dt;
        let diagonal = &self.matrix.pattern.row_ptr[..n];
        let DwScratch {
            target,
            base_target,
            conductance_sum,
            face_weights,
            stage_faces,
            pressure_diag,
            target_with_stage,
            rhs,
            delta,
            pressure,
            residual_area,
            outer_stage,
        } = scratch;
        target.clear();
        // The storage entries now match `previous_stage`, the starting `stage`. Only the stage
        // update below changes a cell's stage, and it refreshes the entry there.
        target.extend((0..n).map(|i| {
            self.storage.refresh(flow_area, i, previous_stage[i]).0 + dt * source_rates[i]
        }));
        base_target.clear();
        base_target.extend_from_slice(target);
        let conductance_sum = zeroed(conductance_sum, n);
        let face_weights = zeroed(face_weights, mesh.faces.len());
        stage_faces.clear();
        self.matrix.values.fill(0.0);
        for (index, (&term, face)) in face_terms.iter().zip(&mesh.faces).enumerate() {
            let [a, b] = face.cells;
            match term {
                FaceTerm::Closed => {}
                FaceTerm::Interior { conductance }
                    if valid_conductance(conductance) && self.face_slots[index].is_some() =>
                {
                    let coeff =
                        prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                    self.matrix.values[self.face_slots[index].unwrap()] -= coeff;
                    face_weights[index] = coeff;
                    let volume = explicit * conductance * (previous_stage[a] - previous_stage[b]);
                    target[a] -= volume;
                    target[b] += volume;
                }
                FaceTerm::Stage {
                    conductance,
                    elevation,
                } if valid_conductance(conductance) && elevation.is_finite() => {
                    let (cell, _) = mesh
                        .boundary_cell(index)
                        .ok_or_else(|| format!("face {index}: stage requires an external face"))?;
                    face_weights[index] =
                        prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                    target[cell] -= explicit * conductance * (previous_stage[cell] - elevation);
                    stage_faces.push(StageFace {
                        index,
                        cell,
                        elevation,
                    });
                }
                FaceTerm::Flux { discharge } if discharge.is_finite() => {
                    let (cell, sign) = mesh.boundary_cell(index).ok_or_else(|| {
                        format!("face {index}: discharge requires an external face")
                    })?;
                    target[cell] -= dt * f64::from(sign) * discharge;
                }
                _ => return Err(format!("face {index}: invalid DW face term")),
            }
        }

        for (cell, sum) in conductance_sum.iter_mut().enumerate() {
            *sum = mesh
                .cell_faces(cell)
                .iter()
                .filter(|entry| matches!(face_terms[entry.face], FaceTerm::Interior { .. }))
                .map(|entry| face_weights[entry.face])
                .sum();
        }
        drop(p_assemble);
        let pressure_diag = zeroed(pressure_diag, n);
        let target_with_stage = zeroed(target_with_stage, n);
        let mut stage = previous_stage.to_vec();
        let rhs = zeroed(rhs, n);
        let delta = zeroed(delta, n);
        let pressure = zeroed(pressure, n);
        let residual_area = zeroed(residual_area, n);
        outer_stage.clear();
        outer_stage.extend_from_slice(previous_stage);
        let mut outer_iterations = 1;
        let mut inner_iterations = 0;
        let mut iterations = 0;
        let mut correction;
        let p_select = crate::prof::phase("dw.active_select");
        let mut active = ActiveDomain::select_cached(
            &mut self.active_cache,
            mesh,
            previous_stage,
            &self.active_boundaries,
            &self.matrix.pattern,
            self.solver.name(),
        );
        drop(p_select);
        let mut accepted_before_correction = None;
        loop {
            let p_rows = crate::prof::phase("dw.rows");
            pressure_diag.copy_from_slice(conductance_sum);
            target_with_stage.copy_from_slice(target);
            for &StageFace {
                index,
                cell,
                elevation,
            } in stage_faces.iter()
            {
                let weight = if outer_iterations > 1 {
                    prepared.map_or(face_weights[index], |p| p.outer_stage_weights[index])
                } else {
                    face_weights[index]
                };
                pressure_diag[cell] += weight;
                target_with_stage[cell] += weight * elevation;
            }
            for (i, &(volume, area)) in self.storage.values.iter().enumerate() {
                rhs[i] = target_with_stage[i] - volume;
                self.matrix.values[diagonal[i]] = area + pressure_diag[i];
                residual_area[i] =
                    area.max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[i].surface_area));
                // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
                if self.matrix.values[diagonal[i]] == 0.0 {
                    self.matrix.values[diagonal[i]] = f64::from(mesh.cells[i].surface_area);
                }
            }
            drop(p_rows);
            let p_product = crate::prof::phase("dw.pressure_product");
            pressure_product(&self.matrix, pressure_diag, &stage, pressure);
            for (b, p) in rhs.iter_mut().zip(pressure.iter()) {
                *b -= p;
            }
            drop(p_product);
            let p_scan = crate::prof::phase("dw.residual_scan");
            let maximum_volume_residual = rhs.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let mut residual_depth = (0.0, -1);
            correction = (0.0, -1);
            for (i, (&current, &outer)) in stage.iter().zip(outer_stage.iter()).enumerate() {
                if current > f64::from(mesh.cells[i].minimum_elevation) {
                    update_maximum(&mut residual_depth, rhs[i].abs() / residual_area[i], i);
                    update_maximum(&mut correction, (current - outer).abs(), i);
                }
            }
            // Native tests the residual evaluated before each solve. When the
            // unconditional first solve of an outer iteration starts within tolerance,
            // the inner loop ends after that solve without a new residual test.
            drop(p_scan);
            let accepted_before = accepted_before_correction.take();
            let reported_residual = accepted_before.unwrap_or(residual_depth);
            // The first native correction is unconditional for a nonzero balance.
            // It can wet a dry cell even when the wet-cell residual is zero.
            if accepted_before.is_some()
                || ((inner_iterations > 0 || maximum_volume_residual == 0.0)
                    && residual_depth.0 < controls.volume_tolerance)
            {
                if correction.0 < controls.stage_tolerance
                    || outer_iterations == controls.max_iterations
                {
                    self.outer_reference.copy_from_slice(outer_stage);
                    self.diagnostics = dw_iteration_record(
                        iterations,
                        outer_iterations - 1,
                        reported_residual,
                        correction,
                        correction.0 < controls.stage_tolerance,
                        // A step that needs no solve reports the step-start grid while any
                        // cell is wet (the correction scan found a cell), else the full domain.
                        active
                            .as_ref()
                            .filter(|_| iterations > 0 || correction.1 >= 0)
                            .map_or(100.0, |grid| grid.percent(n)),
                    );
                    self.active_cache.park(active.take());
                    self.report_storage(evaluations_before);
                    return Ok(self.finish_step(
                        stage,
                        face_terms,
                        iterations,
                        maximum_volume_residual,
                    ));
                }
                // Native evaluates a local grid at the start of every later outer iteration.
                let p_partial = crate::prof::phase("dw.partial");
                if controls.theta == 1.0
                    && let Some(prepared) = prepared
                    && let Some(grid) = PartialGrid::select(
                        mesh,
                        &stage,
                        outer_stage,
                        previous_stage,
                        outer_iterations == 1,
                        controls.stage_tolerance,
                        &CurrentGrid {
                            cells: active.as_ref().map(ActiveDomain::grid_cells),
                        },
                    )
                    && let Some(partial) = grid.try_correction(
                        PartialStep {
                            mesh,
                            face_slots: &self.face_slots,
                            full: &self.matrix,
                            stage_faces,
                            prepared,
                            base_target,
                            face_terms,
                            controls,
                        },
                        &stage,
                        |i, z| self.storage.get(flow_area, i, z),
                        self.solver.name(),
                    )?
                {
                    self.outer_reference.copy_from_slice(&partial.reference);
                    self.diagnostics = dw_iteration_record(
                        iterations + partial.solves,
                        outer_iterations + partial.solves - 1,
                        partial.residual,
                        partial.correction,
                        true,
                        grid.active_percent(),
                    );
                    self.active_cache.park(active.take());
                    self.report_storage(evaluations_before);
                    return Ok(self.finish_step(
                        partial.stage,
                        face_terms,
                        iterations + 1,
                        partial.maximum_volume_residual,
                    ));
                }
                drop(p_partial);
                outer_stage.copy_from_slice(&stage);
                outer_iterations += 1;
                inner_iterations = 0;
                continue;
            }
            if inner_iterations == controls.max_iterations {
                break;
            }
            // The unconditional first solve can start with a residual already in
            // tolerance. Native retains that accepted check in its diagnostics.
            if inner_iterations == 0 && residual_depth.0 < controls.volume_tolerance {
                accepted_before_correction = Some(residual_depth);
            }
            let p_solve = crate::prof::phase("dw.solve");
            let solved_active = if let Some(grid) = active.as_mut() {
                grid.solve(&self.matrix, rhs, delta)?
            } else {
                false
            };
            if !solved_active {
                self.active_cache.park(active.take());
                self.solver
                    .factor_solve_analyzed(&self.matrix, rhs, delta)
                    .map_err(|e| e.to_string())?;
            }
            drop(p_solve);
            for (i, (z, &dz)) in stage.iter_mut().zip(delta.iter()).enumerate() {
                if !dz.is_finite() {
                    return Err(format!("cell {i}: non-finite DW stage correction"));
                }
                *z += dz;
                self.storage.refresh(flow_area, i, *z);
            }
            inner_iterations += 1;
            iterations += 1;
        }
        let (cell, &residual) = rhs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        Err(format!(
            "DW volume balance did not converge: cell {cell}, residual {residual} ft^3, stage {} ft, invert {} ft, max correction {} ft",
            stage[cell], mesh.cells[cell].minimum_elevation, correction.0,
        ))
    }
    /// Phase-profile builds: the step's `cell_storage` evaluations.
    fn report_storage(&self, before: u64) {
        if cfg!(feature = "phase-profile") {
            crate::prof::count("dw.storage_evaluations", self.storage.evaluations - before);
        }
    }

    fn finish_step(
        &self,
        mut stage: Vec<f64>,
        terms: &[FaceTerm],
        iterations: usize,
        maximum_volume_residual: f64,
    ) -> Step {
        let _p = crate::prof::phase("dw.finish");
        let mesh = &self.area.mesh;
        // Every face reports its discharge at the accepted stage, including the faces a local
        // grid cut: native evaluates them again after the local correction (BaldEagle p18
        // BaldEagleCr at 34.83 h).
        let discharge: Vec<f64> = terms
            .iter()
            .enumerate()
            .map(|(face, term)| {
                let [a, b] = mesh.faces[face].cells;
                match *term {
                    FaceTerm::Closed => 0.0,
                    FaceTerm::Interior { conductance } => conductance * (stage[a] - stage[b]),
                    FaceTerm::Stage {
                        conductance,
                        elevation,
                    } => {
                        let (cell, sign) = mesh.boundary_cell(face).unwrap();
                        let flow = conductance * (stage[cell] - elevation);
                        flow * f64::from(sign)
                    }
                    FaceTerm::Flux { discharge } => discharge,
                }
            })
            .collect();
        for (stage, cell) in stage.iter_mut().zip(&mesh.cells) {
            *stage = stage.max(f64::from(cell.minimum_elevation));
        }
        Step {
            stage,
            discharge,
            iterations,
            maximum_volume_residual,
        }
    }
}

// Keep the native groups of four and the reversed tail. Scatter the reflected
// triangle only after completing all stored row products.
pub(crate) fn pressure_product(
    matrix: &CsrMatrix,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    pressure_product_with(&matrix.pattern, &matrix.values, diagonal, stage, out);
}

/// [`pressure_product`] with the stored values apart from their pattern.
pub(crate) fn pressure_product_with(
    pattern: &CsrPattern,
    values: &[f64],
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
) {
    for (row, value) in out.iter_mut().enumerate() {
        let start = pattern.row_ptr[row];
        let end = pattern.row_ptr[row + 1];
        let product = |index| {
            let coefficient = if index == start {
                diagonal[row]
            } else {
                values[index]
            };
            coefficient * stage[pattern.col_idx[index]]
        };
        let tail = start + (end - start) / 4 * 4;
        let mut sum = 0.0;
        for i in (start..tail).step_by(4) {
            sum += (product(i) + product(i + 2)) + (product(i + 1) + product(i + 3));
        }
        for i in (tail..end).rev() {
            sum += product(i);
        }
        *value = sum;
    }
    for (row, &z) in stage.iter().enumerate() {
        for index in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
            out[pattern.col_idx[index]] += values[index] * z;
        }
    }
}
pub(crate) fn update_maximum(maximum: &mut (f64, i32), value: f64, cell: usize) {
    if maximum.1 < 0 || value > maximum.0 {
        *maximum = (value, cell as i32);
    }
}

pub(crate) fn iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let total = solves.saturating_sub(1);
    AreaIteration {
        inner: total.saturating_sub(outer) as i32,
        outer: outer as i32,
        residual: (residual.0 as f32, residual.1),
        correction: (correction.0 as f32, correction.1),
        trimmed_correction: None,
        // Shared with SWE-ELM. DW's zero-correction status 7 is applied by
        // `dw_iteration_record`, so SWE keeps its qualified rule.
        status: if converged {
            i32::from(correction.1 >= 0)
        } else {
            -1
        },
        sampled_status: None,
        percent_active,
    }
}

/// DW iteration record. Native stops the outer loop on an exactly zero correction
/// and reports status 7 for it, whichever solve produced the accepted stage.
fn dw_iteration_record(
    solves: usize,
    outer: usize,
    residual: (f64, i32),
    correction: (f64, i32),
    converged: bool,
    percent_active: f32,
) -> AreaIteration {
    let mut record = iteration_record(
        solves,
        outer,
        residual,
        correction,
        converged,
        percent_active,
    );
    if converged && correction.1 >= 0 && correction.0 == 0.0 {
        record.status = 7;
    }
    record
}

fn valid_conductance(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Default sparse SPD backend.
#[cfg(feature = "faer")]
pub fn faer_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::faer_spd::FaerSpdSolver::default())
}

/// The native-style one-core MKL backend with a fixed symbolic pattern.
#[cfg(feature = "mkl")]
pub fn mkl_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
        false,
    ))
}
