//! Fixed-pattern diffusion-wave correction solve with frozen face properties.
//!
//! The caller supplies stages and the face conductances and source rates for a time step.
//! The cell solve follows the documented volume balance and piecewise storage law.

use crate::dw_active::{ActiveCache, ActiveDomain};
use crate::dw_partial::{CurrentGrid, PartialGrid, PartialStep};
use crate::geometry::FlowArea;
use crate::htab::cell_storage_hinted;
use crate::tuning::{FloatingPointMode, neumaier_add};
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

    pub(crate) fn cut_discharge_with_mode(
        self,
        stage_a: f64,
        stage_b: f64,
        mode: FloatingPointMode,
    ) -> f64 {
        match mode {
            FloatingPointMode::LegacyParity => self.cut_discharge(stage_a, stage_b),
            FloatingPointMode::WellBalanced => {
                self.factor * ((stage_a - stage_b) * self.inverse_distance)
            }
        }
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

/// Exact bit-keyed per-cell memo of `cell_storage` plus cached HTAB segment hint (`u8`).
/// The initial key `u64::MAX` is a NaN payload for which `cell_storage` returns `(0.0, 0.0)`.
type StorageMemo = (u64, f64, f64, u8);
const EMPTY_STORAGE_MEMO: StorageMemo = (u64::MAX, 0.0, 0.0, 0);

#[inline]
fn memo_storage(memo: &mut [StorageMemo], area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
    let entry = &mut memo[cell];
    let bits = stage.to_bits();
    if entry.0 == bits {
        return (entry.1, entry.2);
    }
    let mut hint = entry.3;
    let (volume, surface) = cell_storage_hinted(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        stage,
        &mut hint,
    );
    *entry = (bits, volume, surface, hint);
    (volume, surface)
}

/// Persistent per-step scratch buffers reused across all steps of [`DiffusionWave`],
/// eliminating ~120 MB/step heap allocation churn at $N = 1\text{M}$ cells.
struct DwWorkspace {
    target: Vec<f64>,
    base_target: Vec<f64>,
    conductance_sum: Vec<f64>,
    face_weights: Vec<f64>,
    stage_faces: Vec<StageFace>,
    pressure_diag: Vec<f64>,
    target_with_stage: Vec<f64>,
    stage: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    pressure: Vec<f64>,
    pressure_comp: Vec<f64>,
    stage_terms: Vec<(usize, f64, f64)>,
    residual_area: Vec<f64>,
    outer_stage: Vec<f64>,
    prior_storage_memo: Vec<StorageMemo>,
    storage_memo: Vec<StorageMemo>,
}

impl DwWorkspace {
    fn new(cells: usize, faces: usize) -> Self {
        Self {
            target: vec![0.0; cells],
            base_target: vec![0.0; cells],
            conductance_sum: vec![0.0; cells],
            face_weights: vec![0.0; faces],
            stage_faces: Vec::new(),
            pressure_diag: vec![0.0; cells],
            target_with_stage: vec![0.0; cells],
            stage: vec![0.0; cells],
            rhs: vec![0.0; cells],
            delta: vec![0.0; cells],
            pressure: vec![0.0; cells],
            pressure_comp: vec![0.0; cells],
            stage_terms: Vec::new(),
            residual_area: vec![0.0; cells],
            outer_stage: vec![0.0; cells],
            prior_storage_memo: vec![EMPTY_STORAGE_MEMO; cells],
            storage_memo: vec![EMPTY_STORAGE_MEMO; cells],
        }
    }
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
    fp_mode: FloatingPointMode,
    work: DwWorkspace,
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
            diagnostics: AreaIteration::default(),
            outer_reference: vec![0.0; n],
            active_boundaries: Vec::new(),
            active_cache: ActiveCache::default(),
            fp_mode: FloatingPointMode::from_env(),
            work: DwWorkspace::new(n, mesh.faces.len()),
        })
    }

    /// Override the floating-point evaluation mode for this solver instance.
    pub fn with_fp_mode(mut self, mode: FloatingPointMode) -> Self {
        self.fp_mode = mode;
        self
    }

    /// Update the floating-point evaluation mode for subsequent steps.
    pub fn set_fp_mode(&mut self, mode: FloatingPointMode) {
        self.fp_mode = mode;
    }

    /// Active floating-point evaluation mode.
    pub fn fp_mode(&self) -> FloatingPointMode {
        self.fp_mode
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
        let p_assemble = crate::prof::phase("dw.assemble");
        let area = self.area;
        let dt = controls.seconds;
        let implicit = controls.theta * dt;
        let explicit = (1.0 - controls.theta) * dt;
        let diagonal = &self.matrix.pattern.row_ptr[..n];
        let work = &mut self.work;
        for (i, slot) in work.target.iter_mut().enumerate() {
            *slot = memo_storage(&mut work.prior_storage_memo, area, i, previous_stage[i]).0
                + dt * source_rates[i];
        }
        work.base_target.copy_from_slice(&work.target);
        work.face_weights.fill(0.0);
        work.stage_faces.clear();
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
                    work.face_weights[index] = coeff;
                    let volume = explicit * conductance * (previous_stage[a] - previous_stage[b]);
                    work.target[a] -= volume;
                    work.target[b] += volume;
                }
                FaceTerm::Stage {
                    conductance,
                    elevation,
                } if valid_conductance(conductance) && elevation.is_finite() => {
                    let (cell, _) = mesh
                        .boundary_cell(index)
                        .ok_or_else(|| format!("face {index}: stage requires an external face"))?;
                    work.face_weights[index] =
                        prepared.map_or_else(|| implicit * conductance, |p| p.weights[index]);
                    work.target[cell] -=
                        explicit * conductance * (previous_stage[cell] - elevation);
                    work.stage_faces.push(StageFace {
                        index,
                        cell,
                        elevation,
                    });
                }
                FaceTerm::Flux { discharge } if discharge.is_finite() => {
                    let (cell, sign) = mesh.boundary_cell(index).ok_or_else(|| {
                        format!("face {index}: discharge requires an external face")
                    })?;
                    work.target[cell] -= dt * f64::from(sign) * discharge;
                }
                _ => return Err(format!("face {index}: invalid DW face term")),
            }
        }

        for (cell, sum) in work.conductance_sum.iter_mut().enumerate() {
            *sum = mesh
                .cell_faces(cell)
                .iter()
                .filter(|entry| matches!(face_terms[entry.face], FaceTerm::Interior { .. }))
                .map(|entry| work.face_weights[entry.face])
                .sum();
        }
        drop(p_assemble);
        work.stage.copy_from_slice(previous_stage);
        work.outer_stage.copy_from_slice(previous_stage);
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
            work.pressure_diag.copy_from_slice(&work.conductance_sum);
            match self.fp_mode {
                FloatingPointMode::LegacyParity => {
                    work.target_with_stage.copy_from_slice(&work.target);
                    for &StageFace {
                        index,
                        cell,
                        elevation,
                    } in &work.stage_faces
                    {
                        let weight = if outer_iterations > 1 {
                            prepared
                                .map_or(work.face_weights[index], |p| p.outer_stage_weights[index])
                        } else {
                            work.face_weights[index]
                        };
                        work.pressure_diag[cell] += weight;
                        work.target_with_stage[cell] += weight * elevation;
                    }
                    for (i, &z) in work.stage.iter().enumerate() {
                        let (volume, surface) = memo_storage(&mut work.storage_memo, area, i, z);
                        work.rhs[i] = work.target_with_stage[i] - volume;
                        self.matrix.values[diagonal[i]] = surface + work.pressure_diag[i];
                        work.residual_area[i] = surface
                            .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[i].surface_area));
                        // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
                        if self.matrix.values[diagonal[i]] == 0.0 {
                            self.matrix.values[diagonal[i]] = f64::from(mesh.cells[i].surface_area);
                        }
                    }
                    drop(p_rows);
                    let p_product = crate::prof::phase("dw.pressure_product");
                    pressure_product(
                        &self.matrix,
                        &work.pressure_diag,
                        &work.stage,
                        &mut work.pressure,
                    );
                    for (b, p) in work.rhs.iter_mut().zip(&work.pressure) {
                        *b -= p;
                    }
                    drop(p_product);
                }
                FloatingPointMode::WellBalanced => {
                    work.stage_terms.clear();
                    for &StageFace {
                        index,
                        cell,
                        elevation,
                    } in &work.stage_faces
                    {
                        let weight = if outer_iterations > 1 {
                            prepared
                                .map_or(work.face_weights[index], |p| p.outer_stage_weights[index])
                        } else {
                            work.face_weights[index]
                        };
                        work.pressure_diag[cell] += weight;
                        work.stage_terms.push((cell, weight, elevation));
                    }
                    for (i, &z) in work.stage.iter().enumerate() {
                        let (volume, surface) = memo_storage(&mut work.storage_memo, area, i, z);
                        work.rhs[i] = work.target[i] - volume;
                        self.matrix.values[diagonal[i]] = surface + work.pressure_diag[i];
                        work.residual_area[i] = surface
                            .max(RESIDUAL_AREA_FRACTION * f64::from(mesh.cells[i].surface_area));
                        // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
                        if self.matrix.values[diagonal[i]] == 0.0 {
                            self.matrix.values[diagonal[i]] = f64::from(mesh.cells[i].surface_area);
                        }
                    }
                    drop(p_rows);
                    let p_product = crate::prof::phase("dw.pressure_product");
                    pressure_product_well_balanced(
                        &self.matrix,
                        &work.stage,
                        &work.stage_terms,
                        &mut work.pressure,
                        &mut work.pressure_comp,
                    );
                    for (b, p) in work.rhs.iter_mut().zip(&work.pressure) {
                        *b -= p;
                    }
                    drop(p_product);
                }
            }
            let p_scan = crate::prof::phase("dw.residual_scan");
            let maximum_volume_residual = work.rhs.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let mut residual_depth = (0.0, -1);
            correction = (0.0, -1);
            for (i, (&current, &outer)) in work.stage.iter().zip(&work.outer_stage).enumerate() {
                if current > f64::from(mesh.cells[i].minimum_elevation) {
                    update_maximum(
                        &mut residual_depth,
                        work.rhs[i].abs() / work.residual_area[i],
                        i,
                    );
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
                    let final_stage = work.stage.clone();
                    self.outer_reference.copy_from_slice(&work.outer_stage);
                    self.diagnostics = dw_iteration_record(
                        iterations,
                        outer_iterations - 1,
                        reported_residual,
                        correction,
                        correction.0 < controls.stage_tolerance,
                        // A step that needs no solve reports the full domain.
                        active
                            .as_ref()
                            .filter(|_| iterations > 0)
                            .map_or(100.0, |grid| grid.percent(n)),
                    );
                    self.active_cache.park(active.take());
                    return Ok(self.finish_step(
                        final_stage,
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
                        &work.stage,
                        &work.outer_stage,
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
                            stage_faces: &work.stage_faces,
                            prepared,
                            base_target: &work.base_target,
                            face_terms,
                            controls,
                            fp_mode: self.fp_mode,
                        },
                        &work.stage,
                        |i, z| memo_storage(&mut work.storage_memo, area, i, z),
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
                    return Ok(self.finish_step(
                        partial.stage,
                        face_terms,
                        iterations + 1,
                        partial.maximum_volume_residual,
                    ));
                }
                drop(p_partial);
                work.outer_stage.copy_from_slice(&work.stage);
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
                grid.solve(&self.matrix, &work.rhs, &mut work.delta)?
            } else {
                false
            };
            if !solved_active {
                self.active_cache.park(active.take());
                self.solver
                    .factor_solve(&self.matrix, &work.rhs, &mut work.delta)
                    .map_err(|e| e.to_string())?;
            }
            drop(p_solve);
            for (i, (z, &dz)) in work.stage.iter_mut().zip(&work.delta).enumerate() {
                if !dz.is_finite() {
                    return Err(format!("cell {i}: non-finite DW stage correction"));
                }
                *z += dz;
            }
            inner_iterations += 1;
            iterations += 1;
        }
        let (cell, &residual) = work
            .rhs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        Err(format!(
            "DW volume balance did not converge: cell {cell}, residual {residual} ft^3, stage {} ft, invert {} ft, max correction {} ft",
            work.stage[cell], mesh.cells[cell].minimum_elevation, correction.0,
        ))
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
    let pattern = &matrix.pattern;
    for (row, value) in out.iter_mut().enumerate() {
        let start = pattern.row_ptr[row];
        let end = pattern.row_ptr[row + 1];
        let product = |index| {
            let coefficient = if index == start {
                diagonal[row]
            } else {
                matrix.values[index]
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
            out[pattern.col_idx[index]] += matrix.values[index] * z;
        }
    }
}

/// Evaluate the symmetric Laplacian pressure product in the specified [`FloatingPointMode`].
///
/// In [`FloatingPointMode::LegacyParity`], computes the legacy row-summed absolute-stage
/// product `diagonal[i] * stage[i] + sum_{j != i} A_ij * stage[j]`.
/// In [`FloatingPointMode::WellBalanced`], evaluates edge differences
/// `sum_{j != i} (-A_ij) * (stage[i] - stage[j])` with Neumaier compensated summation,
/// preserving exact `0.0` at lake-at-rest.
pub fn pressure_product_with_mode(
    matrix: &CsrMatrix,
    diagonal: &[f64],
    stage: &[f64],
    out: &mut [f64],
    mode: FloatingPointMode,
) {
    match mode {
        FloatingPointMode::LegacyParity => pressure_product(matrix, diagonal, stage, out),
        FloatingPointMode::WellBalanced => {
            let mut comp = vec![0.0; out.len()];
            pressure_product_well_balanced(matrix, stage, &[], out, &mut comp);
        }
    }
}

/// Well-balanced symmetric Laplacian pressure product using edge differences
/// `sum_j w_ij (z_i - z_j) + sum_b w_b (z_i - z_b)` with Neumaier compensated summation.
pub(crate) fn pressure_product_well_balanced(
    matrix: &CsrMatrix,
    stage: &[f64],
    stage_terms: &[(usize, f64, f64)],
    out: &mut [f64],
    comp: &mut [f64],
) {
    out.fill(0.0);
    comp.fill(0.0);
    let pattern = &matrix.pattern;
    for row in 0..pattern.n {
        let start = pattern.row_ptr[row];
        let end = pattern.row_ptr[row + 1];
        let z_row = stage[row];
        for index in start + 1..end {
            let col = pattern.col_idx[index];
            let weight = -matrix.values[index];
            if weight != 0.0 {
                let flux = weight * (z_row - stage[col]);
                neumaier_add(&mut out[row], &mut comp[row], flux);
                neumaier_add(&mut out[col], &mut comp[col], -flux);
            }
        }
    }
    for &(cell, weight, elevation) in stage_terms {
        if weight != 0.0 {
            let flux = weight * (stage[cell] - elevation);
            neumaier_add(&mut out[cell], &mut comp[cell], flux);
        }
    }
    for (sum, c) in out.iter_mut().zip(comp.iter()) {
        *sum += *c;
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

/// The faer backend for patterns re-analysed per wet set or local grid (AMD under `auto`).
#[cfg(feature = "faer")]
pub fn faer_variable_pattern_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::faer_spd::FaerSpdSolver::for_variable_patterns())
}

/// Opt-in double-pairwise aggregation AMG-FCG backend (`--solver amg`).
/// See `equivalence/cpu-amg.json` for the post-fix per-plan parity records.
pub fn amg_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::amg::AmgSpdSolver::default())
}

/// The native-style one-core MKL backend with a fixed symbolic pattern.
#[cfg(feature = "mkl")]
pub fn mkl_solver() -> Box<dyn LinearSolver> {
    Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
        false,
    ))
}

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Build a synthetic `nx x ny` rectangular 2D flow area with sloping terrain, an incised
    /// central channel, nonlinear subgrid cell-volume curves (narrow bottom + wide overbank),
    /// and ghost cells on the west (inflow) and east (outflow) boundaries.
    fn synthetic_flow_area(nx: usize, ny: usize, dx: f64) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let phys = nx * ny;
        // Ghost cells: `ny` on the west boundary (indices phys..phys+ny), `ny` on east.
        let total_cells = phys + 2 * ny;
        let area_cell = (dx * dx) as f32;

        // Corner face-points on an `(nx + 1) x (ny + 1)` lattice.
        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for y in 0..=ny {
            for x in 0..=nx {
                face_points.push([x as f64 * dx, y as f64 * dx]);
            }
        }
        let pt = |x: usize, y: usize| y * (nx + 1) + x;

        let mut min_elev = vec![0.0f32; total_cells];
        for y in 0..ny {
            let cy = (y as f64 + 0.5) / ny as f64;
            for x in 0..nx {
                let cx = (x as f64 + 0.5) / nx as f64;
                // Gentle slope from west (104 ft) to east (100 ft) + incised central channel.
                let slope = 104.0 - 4.0 * cx;
                let bank = if (cy - 0.5).abs() < 0.15 { 0.0 } else { 3.0 };
                min_elev[y * nx + x] = (slope + bank) as f32;
            }
        }
        for y in 0..ny {
            min_elev[phys + y] = min_elev[y * nx];
            min_elev[phys + ny + y] = min_elev[y * nx + (nx - 1)];
        }

        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
        let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
            let idx = faces.len();
            let z = min_elev[c0].max(min_elev[c1]);
            faces.push(Face {
                cells: [c0, c1],
                points: [p0, p1],
                unit_normal: normal,
                length: dx as f32,
                minimum_elevation: z,
            });
            cell_face_lists[c0].push(OrientedFace {
                face: idx,
                orientation: 1,
            });
            cell_face_lists[c1].push(OrientedFace {
                face: idx,
                orientation: -1,
            });
            idx
        };

        // Interior x-faces and y-faces.
        for y in 0..ny {
            for x in 0..(nx - 1) {
                let a = y * nx + x;
                let b = a + 1;
                push_face(a, b, pt(x + 1, y), pt(x + 1, y + 1), [1.0, 0.0]);
            }
        }
        for y in 0..(ny - 1) {
            for x in 0..nx {
                let a = y * nx + x;
                let b = a + nx;
                push_face(a, b, pt(x, y + 1), pt(x + 1, y + 1), [0.0, 1.0]);
            }
        }
        // West and east external boundary faces.
        let mut west_faces = Vec::with_capacity(ny);
        let mut east_faces = Vec::with_capacity(ny);
        for y in 0..ny {
            let cell_w = y * nx;
            let ghost_w = phys + y;
            west_faces.push(push_face(
                cell_w,
                ghost_w,
                pt(0, y),
                pt(0, y + 1),
                [-1.0, 0.0],
            ));
            let cell_e = y * nx + (nx - 1);
            let ghost_e = phys + ny + y;
            east_faces.push(push_face(
                cell_e,
                ghost_e,
                pt(nx, y),
                pt(nx, y + 1),
                [1.0, 0.0],
            ));
        }

        let mut flat_cell_faces = Vec::new();
        let mut cells = Vec::with_capacity(total_cells);
        for (i, list) in cell_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend(list);
            let end = flat_cell_faces.len();
            let center = if i < phys {
                let x = i % nx;
                let y = i / nx;
                [(x as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            } else if i < phys + ny {
                let y = i - phys;
                [-0.5 * dx, (y as f64 + 0.5) * dx]
            } else {
                let y = i - (phys + ny);
                [(nx as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
            };
            cells.push(Cell {
                center,
                minimum_elevation: min_elev[i],
                surface_area: area_cell,
                faces: start..end,
            });
        }

        // Nonlinear piecewise-linear subgrid cell-volume curves (4 breakpoints: narrow trough -> full cell).
        let mut vol_ranges = Vec::with_capacity(total_cells);
        let mut vol_values = Vec::with_capacity(phys * 4);
        for (i, &z0) in min_elev.iter().enumerate() {
            let start = vol_values.len();
            if i < phys {
                let a = area_cell;
                vol_values.push([z0, 0.0]);
                vol_values.push([z0 + 0.5, 0.15 * a * 0.5]);
                vol_values.push([z0 + 2.0, 0.15 * a * 0.5 + 0.55 * a * 1.5]);
                vol_values.push([z0 + 10.0, 0.15 * a * 0.5 + 0.55 * a * 1.5 + a * 8.0]);
            }
            vol_ranges.push(start..vol_values.len());
        }

        let face_count = faces.len();
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
        let tables = HydraulicTables {
            cell_volume: Tables {
                ranges: vol_ranges,
                values: vol_values,
            },
            face_area: Tables {
                ranges: vec![0..0; face_count],
                values: Vec::new(),
            },
            face_memo: FaceMemo::new(face_count),
        };
        (
            FlowArea {
                name: "Synthetic2D".into(),
                mesh,
                tables,
            },
            west_faces,
            east_faces,
        )
    }

    fn compare_wetting_front(
        reference: Box<dyn LinearSolver>,
        candidate: Box<dyn LinearSolver>,
    ) -> (f64, usize, usize) {
        // The front crosses initially dry upland and an incised channel with stage/flux BCs.
        // Active-domain and partial-grid solves precede later full-mesh solves.
        let (nx, ny) = (30, 30);
        let dx = 50.0;
        let (area, west_faces, east_faces) = synthetic_flow_area(nx, ny, dx);
        let n = area.mesh.physical_cell_count;
        let face_count = area.mesh.faces.len();

        let mut dw_reference = DiffusionWave::new(&area, reference).unwrap();
        let mut dw_candidate = DiffusionWave::new(&area, candidate).unwrap();
        // Register west channel inlet boundary cells so the 5-hop ActiveDomain stays < 30%.
        let boundary_cells: Vec<usize> = (13..17).map(|y| y * nx).collect();
        dw_reference.set_active_boundary_cells(boundary_cells.clone());
        dw_candidate.set_active_boundary_cells(boundary_cells);

        // Start completely dry except a shallow pond at the west channel inlet.
        let mut stage_reference: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 13..17 {
            let c = y * nx;
            stage_reference[c] += 2.5;
        }
        let mut stage_candidate = stage_reference.clone();

        let controls = StepControls {
            seconds: 15.0,
            theta: 1.0,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
        };
        let mut max_wse_diff = 0.0f64;
        let mut wet_dry_differences = 0;
        let mut saw_partial = false;
        let mut saw_full = false;

        for step_idx in 0..12 {
            let build_terms = |stage: &[f64]| {
                let mut terms = vec![FaceTerm::Closed; face_count];
                let mut weights = vec![0.0; face_count];
                let mut outer_stage_weights = vec![0.0; face_count];
                let mut pressure = vec![
                    FacePressure {
                        factor: 0.0,
                        inverse_distance: 1.0 / dx,
                    };
                    face_count
                ];
                for (fi, face) in area.mesh.faces.iter().enumerate() {
                    let [a, b] = face.cells;
                    if a < n && b < n {
                        let depth_a = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                        let depth_b = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                        let h = 0.5 * (depth_a + depth_b);
                        if h > 1e-4 {
                            let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                            terms[fi] = FaceTerm::Interior { conductance: k };
                            weights[fi] = controls.theta * controls.seconds * k;
                            pressure[fi].factor = k * dx;
                        }
                    }
                }
                let inflow_q = 400.0 + 150.0 * (step_idx as f64);
                for &fi in &west_faces[13..17] {
                    terms[fi] = FaceTerm::Flux {
                        discharge: -inflow_q,
                    };
                }
                for &fi in &east_faces[13..17] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    let k = 250.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
                (terms, weights, outer_stage_weights, pressure)
            };

            let mut sources = vec![0.0; n];
            // A remote rainfall patch forces full-mesh solves later in the transient.
            if step_idx >= 5 {
                for y in 2..6 {
                    for x in 22..26 {
                        sources[y * nx + x] = 80.0;
                    }
                }
            }

            let advance = |dw: &mut DiffusionWave<'_>, stage: &[f64]| {
                let (terms, weights, outer_stage_weights, pressure) = build_terms(stage);
                let prepared = PreparedFaces {
                    weights: &weights,
                    outer_stage_weights: &outer_stage_weights,
                    pressure: &pressure,
                };
                dw.step_weighted(stage, &terms, &sources, controls, Some(prepared))
                    .unwrap()
            };
            let res_ref = advance(&mut dw_reference, &stage_reference);
            let res_candidate = advance(&mut dw_candidate, &stage_candidate);

            if dw_candidate.diagnostics().percent_active < 99.9 {
                saw_partial = true;
            } else {
                saw_full = true;
            }
            for (i, (&zr, &zc)) in res_ref.stage.iter().zip(&res_candidate.stage).enumerate() {
                assert!(zr.is_finite() && zc.is_finite());
                max_wse_diff = max_wse_diff.max((zr - zc).abs());
                let wet_stage = f64::from(area.mesh.cells[i].minimum_elevation) + 1e-4;
                wet_dry_differences += usize::from((zr > wet_stage) != (zc > wet_stage));
            }
            stage_reference = res_ref.stage;
            stage_candidate = res_candidate.stage;
        }

        let wet_cells = stage_candidate
            .iter()
            .enumerate()
            .filter(|&(i, &z)| z > f64::from(area.mesh.cells[i].minimum_elevation) + 1e-4)
            .count();
        assert!(
            wet_cells > 30,
            "expected wetting front expansion, got {wet_cells} wet cells"
        );
        assert!(
            saw_partial,
            "expected partial/active subgrid solve to be exercised"
        );
        assert!(saw_full, "expected full-mesh solve to be exercised");
        (max_wse_diff, wet_cells, wet_dry_differences)
    }

    #[test]
    fn dw_amg_matches_faer_across_wetting_drying_and_partial_grids() {
        // 900 cells exceed the AMG coarsest cutoff (256) on the full-mesh steps.
        let (max_wse_diff, wet_cells, _) = compare_wetting_front(faer_solver(), amg_solver());
        eprintln!(
            "2D DW AMG vs faer (30x30, 12 steps, {wet_cells} wet cells): max |WSE_amg - WSE_faer| = {max_wse_diff:.3e} ft"
        );
        assert!(
            max_wse_diff < 1e-5,
            "2D DW WSE parity diff {max_wse_diff:.3e} ft >= 1e-5 ft (L2 gate 0.01 ft)"
        );
    }

    #[test]
    fn dw_mixed_faer_matches_f64_wetting_front_trajectory() {
        use fast_unsteady_linalg::SolverError;
        use fast_unsteady_linalg::faer_spd::{FaerSpdSolver, MixedStats, PrecisionMode};
        use std::cell::Cell as Counter;
        use std::rc::Rc;

        struct ObservedFaer {
            inner: FaerSpdSolver,
            stats: Rc<Counter<MixedStats>>,
        }

        impl LinearSolver for ObservedFaer {
            fn name(&self) -> &'static str {
                self.inner.name()
            }

            fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
                self.inner.analyze(pattern)
            }

            fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
                self.inner.factor(matrix)
            }

            fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
                let result = self.inner.solve(rhs, x);
                self.stats.set(self.inner.mixed_stats());
                result
            }
        }

        let stats = Rc::new(Counter::new(MixedStats::default()));
        let reference = FaerSpdSolver::default().with_precision_mode(PrecisionMode::F64);
        let candidate = ObservedFaer {
            inner: FaerSpdSolver::default().with_precision_mode(PrecisionMode::MixedF32Pcg),
            stats: Rc::clone(&stats),
        };
        let (max_wse_diff, wet_cells, wet_dry_differences) =
            compare_wetting_front(Box::new(reference), Box::new(candidate));
        let stats = stats.get();
        eprintln!(
            "2D DW mixed faer vs f64 (30x30, 12 steps, {wet_cells} wet cells): \
             max |stage delta| = {max_wse_diff:.3e} ft, {wet_dry_differences} wet/dry differences, \
             {stats:?}"
        );
        assert!(stats.mixed_solves > 0 && stats.mixed_total_pcg_iters > 0);
        assert_eq!(stats.mixed_fallbacks, 0);
        assert_eq!(wet_dry_differences, 0);
        assert!(
            max_wse_diff <= 1e-8,
            "peak stage delta = {max_wse_diff:.3e} ft"
        );
    }
}
