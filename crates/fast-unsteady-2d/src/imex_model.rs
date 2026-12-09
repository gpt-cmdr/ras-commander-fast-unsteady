//! Single-area standalone 2D model runner backed by [`SpatialImexSolver`] (`--rust-mode fast-imex`).
//!
//! Bridges HEC-RAS 2D [`Model`] bundles (boundary lines, warmup ramp, optional [`GriddedRain`]
//! precipitation and [`CurveNumberLoss`] infiltration, and native fixed-step [`Output`] /
//! [`AreaOutput`] recording) onto the unified CPU Spatial IMEX solver (`P05-A`).
//!
//! Refuses multi-area plans, coupled 1D+2D plans, storage-area pool connections, two-mesh SA/2D
//! connections, and native Courant-adaptive clocks rather than silently approximating them.

use crate::boundary::{self, BoundaryKind, BoundaryLine};
use crate::forcing::{distribute_flow, sampled_flow, sampled_stage};
use crate::geometry::FlowArea;
use crate::imex::{ImexBoundaryTerm, ImexConfig, SpatialImexSolver};
use crate::infiltration::CurveNumberLoss;
use crate::model::{AreaOutput, Model, Output, boundary_series};
use crate::soa::FlowAreaSoa;
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::VolumeAccounting;
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{AreaComputation, AreaIteration, AreaSummary, Extremum};
use std::sync::Arc;

const FT3_PER_ACRE_FOOT: f64 = 43_560.0;
const MAX_SUBSTEPS_PER_MACRO: usize = 10_000;
const CFL_REFINEMENT_MARGIN: f64 = 1.15;

/// IMEX execution diagnostics returned alongside [`Output`] for CLI `engine_report` JSON.
#[derive(Debug, Clone, Copy)]
pub struct ImexRunStats {
    pub omega_e_cells: usize,
    pub omega_i_cells: usize,
    pub symbolic_analyses: usize,
    pub total_substeps: usize,
    pub max_relative_mass_error: f64,
    pub threads_used: usize,
}

/// Build an [`ImexConfig`] from environment variables and the requested thread count:
/// - `FAST_UNSTEADY_IMEX_SLIVER_FT`: geometric sliver threshold in ft (default `20.0`).
/// - `FAST_UNSTEADY_IMEX_CFL`: explicit gravity-wave CFL target in `(0, 1]` (default `0.5`).
/// - `FAST_UNSTEADY_IMEX_MAX_IMP_FRAC`: max implicit fraction in `[0, 1]` (default `0.50`).
pub fn imex_config_from_env(threads: usize) -> Result<ImexConfig, String> {
    imex_config_from_lookup(threads, |name| std::env::var(name).ok())
}

fn imex_config_from_lookup(
    threads: usize,
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Result<ImexConfig, String> {
    if threads == 0 {
        return Err("IMEX thread count must be at least 1".into());
    }
    let mut config = ImexConfig::default();
    if let Some(raw) = lookup("FAST_UNSTEADY_IMEX_SLIVER_FT") {
        config.sliver_dx_ft = raw
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid FAST_UNSTEADY_IMEX_SLIVER_FT={raw:?}"))?;
    }
    if let Some(raw) = lookup("FAST_UNSTEADY_IMEX_CFL") {
        config.cfl_alpha = raw
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid FAST_UNSTEADY_IMEX_CFL={raw:?}"))?;
    }
    if let Some(raw) = lookup("FAST_UNSTEADY_IMEX_MAX_IMP_FRAC") {
        config.max_implicit_fraction = raw
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid FAST_UNSTEADY_IMEX_MAX_IMP_FRAC={raw:?}"))?;
    }
    if threads > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("IMEX worker pool ({threads} threads): {e}"))?;
        config.workers = Some(Arc::new(pool));
    }
    config.validate()?;
    Ok(config)
}

/// Default `faer` SPD solver factory for the IMEX implicit pocket $\Omega_I$ (AMD for small
/// pockets, Nested Dissection for `n_imp >= 4_000`, single-threaded factorization).
#[cfg(feature = "faer")]
pub fn default_faer_imex_solver(n_imp: usize) -> Result<Box<dyn LinearSolver>, String> {
    use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering};
    let ordering = if n_imp >= 4_000 {
        Ordering::NestedDissection
    } else {
        Ordering::Amd
    };
    let opts = FaerOptions {
        ordering,
        threads: 1,
        ..FaerOptions::default()
    };
    Ok(Box::new(FaerSpdSolver::with_options(opts)))
}

pub(crate) struct ImexBoundaryDriver {
    pub(crate) bc_terms: Vec<ImexBoundaryTerm>,
    flow_stages: Vec<Option<f32>>,
    flow_face_stages: Vec<f32>,
    pub(crate) stage_elevations: Vec<Option<f64>>,
    last_flow_value: Vec<Option<f64>>,
    /// Precomputed `(face, physical_cell, orient)` for every external boundary face.
    pub(crate) boundary_faces: Vec<(usize, usize, i32)>,
}

impl ImexBoundaryDriver {
    pub(crate) fn new(area: &FlowArea, boundaries: &[BoundaryLine]) -> Self {
        let mesh = &area.mesh;
        let f_count = mesh.faces.len();
        let mut bc_terms = vec![ImexBoundaryTerm::Closed; f_count];
        for line in boundaries {
            if let BoundaryKind::NormalDepth { energy_slope } = &line.kind {
                for face in &line.faces {
                    bc_terms[face.index] = ImexBoundaryTerm::NormalDepth {
                        energy_slope: *energy_slope,
                    };
                }
            }
        }
        let flow_face_stages = mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        let mut boundary_faces = Vec::new();
        for f in 0..f_count {
            if let Some((cell, orient)) = mesh.boundary_cell(f) {
                boundary_faces.push((f, cell, orient));
            }
        }
        Self {
            bc_terms,
            flow_stages: vec![None; boundaries.len()],
            flow_face_stages,
            stage_elevations: vec![None; f_count],
            last_flow_value: vec![None; boundaries.len()],
            boundary_faces,
        }
    }

    pub(crate) fn update(
        &mut self,
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        sample_time: f64,
        warmup_ramp: Option<f32>,
    ) -> Result<(), String> {
        let mesh = &area.mesh;
        for (line_index, bc) in boundaries.iter().enumerate() {
            match &bc.kind {
                BoundaryKind::Flow {
                    series,
                    energy_slope,
                } => {
                    let scaled = sampled_flow(series, sample_time, 1.0, warmup_ramp);
                    if self.last_flow_value[line_index] == Some(scaled) {
                        continue;
                    }
                    self.flow_stages[line_index] = distribute_flow(
                        area,
                        bc,
                        scaled,
                        *energy_slope,
                        self.flow_stages[line_index],
                        |face, discharge, _face_area, elevation| {
                            self.bc_terms[face] = ImexBoundaryTerm::Flux { discharge };
                            let invert = f64::from(mesh.faces[face].minimum_elevation);
                            if elevation > invert {
                                self.flow_face_stages[face] = elevation as f32;
                            }
                        },
                    )?;
                    self.last_flow_value[line_index] = Some(scaled);
                }
                BoundaryKind::Stage {
                    series,
                    use_initial_stage,
                } => {
                    let elevation =
                        sampled_stage(series, sample_time, *use_initial_stage, warmup_ramp);
                    for face in &bc.faces {
                        self.bc_terms[face.index] = ImexBoundaryTerm::Stage { elevation };
                        self.stage_elevations[face.index] = Some(elevation);
                    }
                }
                BoundaryKind::NormalDepth { .. } => {
                    // Already populated once in `new` (time-independent energy slope).
                }
            }
        }
        Ok(())
    }

    pub(crate) fn ghost_stage_at_face(&self, area: &FlowArea, face: usize, cell_stage: f64) -> f64 {
        let elevation = self.stage_elevations[face].unwrap_or(cell_stage);
        elevation.max(f64::from(area.mesh.faces[face].minimum_elevation))
    }

    pub(crate) fn boundary_output(
        &self,
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        line_index: usize,
        stage: &[f64],
        discharge: &[f64],
        initial: bool,
    ) -> (f32, Vec<[f32; 2]>) {
        let line = &boundaries[line_index];
        let mesh = &area.mesh;
        let samples: Vec<_> = line
            .faces
            .iter()
            .map(|entry| {
                let face = entry.index;
                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                let outward = discharge[face] * f64::from(sign);
                match &line.kind {
                    BoundaryKind::Stage { .. } => {
                        let elevation = self.stage_elevations[face].unwrap_or(stage[cell]);
                        let flow = if initial { 0.0 } else { outward };
                        [
                            elevation as f32,
                            if flow == 0.0 { 0.0 } else { flow as f32 },
                        ]
                    }
                    BoundaryKind::Flow { .. } => {
                        let flow = if initial {
                            0.0
                        } else if outward == 0.0 {
                            -0.0
                        } else {
                            -outward
                        };
                        [self.flow_face_stages[face], flow as f32]
                    }
                    BoundaryKind::NormalDepth { .. } => {
                        let invert = mesh.faces[face].minimum_elevation;
                        let flow = if initial { 0.0 } else { outward };
                        let elevation = if flow == 0.0 {
                            invert
                        } else {
                            (stage[cell] as f32).max(invert)
                        };
                        [elevation, flow as f32]
                    }
                }
            })
            .collect();
        let line_stage = match &line.kind {
            BoundaryKind::Stage { .. } => samples[0][0],
            BoundaryKind::Flow { .. } => self.flow_stages[line_index]
                .unwrap_or_else(|| samples.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min)),
            BoundaryKind::NormalDepth { .. } => {
                let flow = samples.iter().map(|v| f64::from(v[1].abs())).sum::<f64>();
                if flow > f64::from(1e-5_f32) {
                    let weighted = samples
                        .iter()
                        .map(|&[st, q]| f64::from(st) * f64::from(q.abs()))
                        .sum::<f64>();
                    (weighted / flow) as f32
                } else {
                    samples.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min)
                }
            }
        };
        (line_stage, samples)
    }
}

#[derive(Default)]
struct ImexVolumeTally {
    initial_storage: f64,
    flux_in: f64,
    flux_out: f64,
    source_volume: f64,
    cumulative_net_inflow: f64,
    max_relative_mass_error: f64,
}

impl ImexVolumeTally {
    fn record_substep(
        &mut self,
        dt_sub: f64,
        source_rate_sum: f64,
        boundary_faces: &[(usize, usize, i32)],
        discharge: &[f64],
        net_boundary_inflow_volume: f64,
        total_volume: f64,
    ) {
        for &(face, _cell, orient) in boundary_faces {
            let outward_vol = f64::from(orient) * discharge[face] * dt_sub;
            if outward_vol > 0.0 {
                self.flux_out += outward_vol;
            } else if outward_vol < 0.0 {
                self.flux_in -= outward_vol;
            }
        }
        self.source_volume += source_rate_sum * dt_sub;
        self.cumulative_net_inflow += net_boundary_inflow_volume;
        let expected = self.initial_storage + self.cumulative_net_inflow;
        let rel_err = (total_volume - expected).abs() / expected.abs().max(1.0);
        if rel_err > self.max_relative_mass_error {
            self.max_relative_mass_error = rel_err;
        }
    }

    fn finish(&self, end_volume: f64) -> VolumeAccounting {
        let error = (end_volume - self.initial_storage)
            - ((self.flux_in + self.source_volume) - self.flux_out);
        let denominator = self.initial_storage + self.flux_in + self.source_volume;
        VolumeAccounting {
            error: (error / FT3_PER_ACRE_FOOT) as f32,
            error_percent: if denominator > 0.0 {
                ((error / denominator).abs() * 100.0) as f32
            } else {
                0.0
            },
            flux_in: (self.flux_in / FT3_PER_ACRE_FOOT) as f32,
            flux_out: (self.flux_out / FT3_PER_ACRE_FOOT) as f32,
            volume_start: (self.initial_storage / FT3_PER_ACRE_FOOT) as f32,
            volume_end: (end_volume / FT3_PER_ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
}

struct MacroStepMetrics {
    substeps: usize,
    implicit_iterations: usize,
    max_implicit_depth_residual_ft: f64,
    last_dt_sub: f64,
}

/// Estimate the maximum explicit substep for the current state, also accounting for active
/// `Stage` boundaries wetting explicit boundary cells.
fn effective_explicit_dt(
    solver: &SpatialImexSolver,
    bc_driver: &ImexBoundaryDriver,
    area: &FlowArea,
    config: &ImexConfig,
) -> f64 {
    let mut dt_min = solver.suggested_explicit_dt();
    if solver.partition().explicit_cells == 0 {
        return dt_min;
    }
    let g = config.gravity;
    let alpha = config.cfl_alpha;
    let is_imp = solver.cell_is_implicit();
    let min_dx = solver.cell_min_dx();
    let mesh = &area.mesh;
    for &(face, cell, _) in &bc_driver.boundary_faces {
        if is_imp[cell] {
            continue;
        }
        if let Some(elev) = bc_driver.stage_elevations[face] {
            let depth = elev - f64::from(mesh.cells[cell].minimum_elevation);
            if depth > 1e-6 {
                let dt_c = alpha * min_dx[cell] / (g * depth).sqrt();
                if dt_c < dt_min {
                    dt_min = dt_c;
                }
            }
        }
    }
    dt_min
}

pub(crate) fn choose_substeps(remaining: f64, dt_cfl: f64, cap: usize) -> usize {
    if dt_cfl.is_finite() && dt_cfl > 0.0 && remaining > dt_cfl {
        let raw = (remaining / dt_cfl).ceil();
        if !raw.is_finite() || raw >= cap as f64 {
            cap.max(1)
        } else {
            (raw as usize).max(1)
        }
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_macro_step(
    solver: &mut SpatialImexSolver,
    bc_driver: &mut ImexBoundaryDriver,
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    config: &ImexConfig,
    t_start: f64,
    dt_macro: f64,
    warmup_ramp: Option<f32>,
    sources: &[f64],
    source_rate_sum: f64,
    mut tally: Option<&mut ImexVolumeTally>,
) -> Result<MacroStepMetrics, String> {
    let t_end = t_start + dt_macro;
    let is_warmup = warmup_ramp.is_some();
    let mut t_cur = t_start;
    let mut substeps = 0usize;
    let mut implicit_iterations = 0usize;
    let mut max_implicit_depth_residual_ft = 0.0_f64;
    let mut last_dt_sub = dt_macro;

    // Evaluate boundaries at start of macro-step (or t=0 for warmup) so active Stage BCs enter
    // the initial CFL estimate.
    let initial_bc_time = if is_warmup { 0.0 } else { t_end };
    bc_driver.update(area, boundaries, initial_bc_time, warmup_ramp)?;

    let dt_cfl = effective_explicit_dt(solver, bc_driver, area, config);
    let mut k_rem = choose_substeps(dt_macro, dt_cfl, MAX_SUBSTEPS_PER_MACRO);

    while k_rem > 0 {
        let remaining = t_end - t_cur;
        if remaining <= 0.0 {
            break;
        }
        let (dt_sub, t_next) = if k_rem == 1 {
            (remaining, t_end)
        } else {
            let dt_s = remaining / k_rem as f64;
            (dt_s, t_cur + dt_s)
        };
        let bc_time = if is_warmup { 0.0 } else { t_next };
        bc_driver.update(area, boundaries, bc_time, warmup_ramp)?;

        let report = solver.step(dt_sub, sources, &bc_driver.bc_terms)?;
        substeps += 1;
        implicit_iterations += report.implicit_iterations;
        if report.max_implicit_depth_residual_ft > max_implicit_depth_residual_ft {
            max_implicit_depth_residual_ft = report.max_implicit_depth_residual_ft;
        }
        last_dt_sub = dt_sub;

        if let Some(t) = tally.as_deref_mut() {
            t.record_substep(
                dt_sub,
                source_rate_sum,
                &bc_driver.boundary_faces,
                solver.discharge(),
                report.net_boundary_inflow_volume,
                report.total_volume,
            );
        }

        t_cur = t_next;
        k_rem -= 1;

        // If CFL surged mid-macro-step (e.g. sudden wetting or rising hydrograph), refine the
        // remaining substeps while still snapping cleanly onto `t_end`.
        if k_rem > 0 && report.max_explicit_cfl > config.cfl_alpha * CFL_REFINEMENT_MARGIN {
            let rem_after = t_end - t_cur;
            if rem_after > 0.0 {
                let dt_cfl_now = effective_explicit_dt(solver, bc_driver, area, config);
                let budget = MAX_SUBSTEPS_PER_MACRO.saturating_sub(substeps).max(1);
                let needed = choose_substeps(rem_after, dt_cfl_now, budget);
                if needed > k_rem {
                    k_rem = needed;
                }
            }
        }
    }

    Ok(MacroStepMetrics {
        substeps,
        implicit_iterations,
        max_implicit_depth_residual_ft,
        last_dt_sub,
    })
}

fn record_starting_state(
    summary: &mut AreaSummary,
    area: &FlowArea,
    bc_driver: &ImexBoundaryDriver,
    stage: &[f64],
    velocity: &[f64],
    index: usize,
) {
    let mesh = &area.mesh;
    let stages = &mut summary.starting_stage[index];
    stages.clear();
    stages.extend(stage.iter().map(|&z| z as f32));
    stages.resize(mesh.cells.len(), 0.0);
    let velocities = &mut summary.starting_velocity[index];
    velocities.clear();
    velocities.reserve(mesh.faces.len());
    for (face, geometry) in mesh.faces.iter().enumerate() {
        velocities.push(velocity[face] as f32);
        if let Some((cell, _)) = mesh.boundary_cell(face) {
            let [a, b] = geometry.cells;
            let ghost = if a == cell { b } else { a };
            stages[ghost] = bc_driver.ghost_stage_at_face(area, face, stage[cell]) as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_summary(
    summary: &mut AreaSummary,
    velocity_envelope_started: &mut [bool],
    area: &FlowArea,
    bc_driver: &ImexBoundaryDriver,
    stage: &[f64],
    velocity: &[f64],
    prev_stage: &[f64],
    elapsed_seconds: i64,
    first_main_step: bool,
    has_wet_cell: bool,
) {
    let initial = elapsed_seconds == 0;
    let starting = usize::from(!initial);
    if summary.starting_stage[starting].is_empty() {
        record_starting_state(summary, area, bc_driver, stage, velocity, starting);
    }
    let mesh = &area.mesh;
    let days = ((elapsed_seconds as f64 / 3600.0) as f32) / 24.0;
    if initial {
        summary.minimum_velocity.fill(Extremum {
            value: f64::from(3.4e38_f32),
            days,
        });
    }
    for (cell, &z) in stage.iter().enumerate() {
        let value = f64::from(z as f32);
        if initial || value > summary.maximum_stage[cell].value {
            summary.maximum_stage[cell] = Extremum { value, days };
        }
        if !initial && (first_main_step || value < summary.minimum_stage[cell].value) {
            summary.minimum_stage[cell] = Extremum { value, days };
        }
        if !initial && z > f64::from(mesh.cells[cell].minimum_elevation) {
            let err = f64::from((z - prev_stage[cell]).abs() as f32);
            if err > summary.maximum_error[cell].value {
                summary.maximum_error[cell] = Extremum { value: err, days };
            }
        }
    }
    for (face, &vel) in velocity.iter().enumerate() {
        let value = f64::from(vel as f32);
        if !initial && value != 0.0 {
            if velocity_envelope_started[face] {
                if value.abs() > summary.maximum_velocity[face].value.abs() {
                    summary.maximum_velocity[face] = Extremum { value, days };
                }
            } else {
                velocity_envelope_started[face] = true;
            }
        }
        if !initial && has_wet_cell && value.abs() < summary.minimum_velocity[face].value.abs() {
            summary.minimum_velocity[face] = Extremum { value, days };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_output_row(
    output: &mut AreaOutput,
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    bc_driver: &ImexBoundaryDriver,
    solver: &SpatialImexSolver,
    loss: Option<&crate::infiltration::LossState<'_>>,
    last_step_seconds: f64,
    base: bool,
    dss: bool,
) {
    record_output_row_from_slices(
        output,
        area,
        boundaries,
        bc_driver,
        solver.stage(),
        solver.discharge(),
        solver.velocity(),
        solver.total_volume(),
        loss,
        last_step_seconds,
        base,
        dss,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_output_row_from_slices(
    output: &mut AreaOutput,
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    bc_driver: &ImexBoundaryDriver,
    stage: &[f64],
    discharge: &[f64],
    velocity: &[f64],
    total_volume: f64,
    loss: Option<&crate::infiltration::LossState<'_>>,
    last_step_seconds: f64,
    base: bool,
    dss: bool,
) {
    let mesh = &area.mesh;
    let start = output.water_surface.len();
    let initial = start == 0;

    for (index, line) in output.boundaries.iter_mut().enumerate() {
        let (line_stage, samples) =
            bc_driver.boundary_output(area, boundaries, index, stage, discharge, initial);
        let flow = samples.iter().map(|row| row[1]).sum::<f32>();
        for block in [
            base.then_some(&mut line.base),
            dss.then_some(&mut line.hydrograph),
        ]
        .into_iter()
        .flatten()
        {
            block.total.push([line_stage, flow]);
            block.stages.extend(samples.iter().map(|row| row[0]));
            block.flows.extend(samples.iter().map(|row| row[1]));
        }
    }

    if base {
        output.water_surface.extend(stage.iter().map(|&z| z as f32));
        output.water_surface.resize(start + mesh.cells.len(), 0.0);
        if let Some(loss_state) = loss {
            output
                .cumulative_infiltration_inches
                .extend(loss_state.cumulative_depth_ft().map(|d| (12.0 * d) as f32));
            output
                .cumulative_infiltration_inches
                .resize(start + mesh.cells.len(), 0.0);
        }
    }

    let mut maximum_velocity = (0.0_f32, -1);
    for (face, f) in mesh.faces.iter().enumerate() {
        if base && let Some((cell, _)) = mesh.boundary_cell(face) {
            let ghost = if f.cells[0] == cell {
                f.cells[1]
            } else {
                f.cells[0]
            };
            output.water_surface[start + ghost] =
                bc_driver.ghost_stage_at_face(area, face, stage[cell]) as f32;
        }
        let vel = velocity[face] as f32;
        if base {
            output.face_velocity.push(vel);
        }
        if maximum_velocity.1 < 0 || vel.abs() > maximum_velocity.0 {
            maximum_velocity = (vel.abs(), face as i32);
        }
    }

    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &z) in stage.iter().enumerate() {
        if z > f64::from(mesh.cells[cell].minimum_elevation) {
            if z > maximum.0 {
                maximum = (z, cell as i32);
            }
            if z < minimum.0 {
                minimum = (z, cell as i32);
            }
        }
    }
    if maximum.1 < 0 {
        let lowest_invert = stage.iter().copied().reduce(f64::min).unwrap_or(0.0);
        maximum.0 = lowest_invert;
        minimum.0 = lowest_invert;
    }

    let computation = AreaComputation {
        step_seconds: last_step_seconds as f32,
        volume_acre_feet: total_volume as f32 / FT3_PER_ACRE_FOOT as f32,
        maximum_velocity,
        maximum_stage: (maximum.0 as f32, maximum.1),
        minimum_stage: (minimum.0 as f32, minimum.1),
    };
    if base {
        output.computations.push(computation);
    }
    if dss {
        output.hydrograph_computations.push(computation);
    }
}

impl Model {
    /// Run a single-area standalone 2D model with [`SpatialImexSolver`] (`faer` on $\Omega_I$),
    /// reading `FAST_UNSTEADY_IMEX_*` environment overrides and using `threads` workers.
    #[cfg(feature = "faer")]
    pub fn run_imex(
        &self,
        hydrograph_seconds: i64,
        threads: usize,
    ) -> Result<(Output, ImexRunStats), String> {
        let config = imex_config_from_env(threads)?;
        self.run_imex_with_config(hydrograph_seconds, config)
    }

    /// Run a single-area standalone 2D model with an explicit [`ImexConfig`] (`faer` on $\Omega_I$).
    #[cfg(feature = "faer")]
    pub fn run_imex_with_config(
        &self,
        hydrograph_seconds: i64,
        config: ImexConfig,
    ) -> Result<(Output, ImexRunStats), String> {
        self.run_imex_with_solver_factory(hydrograph_seconds, config, default_faer_imex_solver)
    }

    /// Run a single-area standalone 2D model with [`SpatialImexSolver`] and a custom implicit-pocket
    /// linear-solver factory.
    pub fn run_imex_with_solver_factory<F>(
        &self,
        hydrograph_seconds: i64,
        config: ImexConfig,
        make_solver: F,
    ) -> Result<(Output, ImexRunStats), String>
    where
        F: FnOnce(usize) -> Result<Box<dyn LinearSolver>, String>,
    {
        if self.geometry.areas.len() != 1 {
            return Err(format!(
                "fast-imex supports single-area standalone 2D plans only (found {} 2D flow areas)",
                self.geometry.areas.len()
            ));
        }
        if self.pool_connection.is_some() {
            return Err("fast-imex does not support storage-area pool connections".into());
        }
        if self.mesh_link_count() > 0 {
            return Err("fast-imex does not support two-mesh SA/2D connections".into());
        }
        if self.native_courant.is_some() {
            return Err("fast-imex fixed-step output requires a fixed computation clock".into());
        }
        if self.base_step_seconds <= 0
            || hydrograph_seconds <= 0
            || hydrograph_seconds % self.base_step_seconds != 0
        {
            return Err("DSS hydrograph interval must fall on the computation grid".into());
        }
        if self.output_seconds <= 0 || self.output_seconds % self.base_step_seconds != 0 {
            return Err("base step must divide the output interval".into());
        }
        config.validate()?;

        let threads_used = config
            .workers
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads());

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let n_phys = mesh.physical_cell_count;

        let times = axis(self.start, self.end, self.output_seconds)?;
        let hydrograph_due = |time: i64| time % hydrograph_seconds == 0;

        // Initial water surface (stage BCs with Use Initial Stage + authored Initial Storage Elev).
        let mut init_stage = boundary::initial_stage(mesh, bc);
        if let Some(elevation) = self.initial_elevations[0] {
            for z in &mut init_stage {
                *z = z.max(f64::from(elevation));
            }
        }

        let soa = FlowAreaSoa::from_flow_area(area)?;
        let mut solver = SpatialImexSolver::from_soa_with_solver_factory(
            soa,
            &init_stage,
            config.clone(),
            make_solver,
        )?;
        solver.initialize_manning_equilibrium_velocity();

        let mut bc_driver = ImexBoundaryDriver::new(area, bc);
        bc_driver.update(area, bc, 0.0, None)?;

        let mut total_substeps = 0usize;
        let zero_sources = vec![0.0_f64; n_phys];

        // Warmup ramp (matching `Model::start_area` clock & ramp weight convention).
        let step_hours = (setup.warm_step_seconds / 3600.0) as f32;
        let area_steps = if step_hours > 0.0 {
            (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize
        } else {
            0
        };
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        for step in 1..=area_steps {
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * setup.warm_step_seconds / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            let m = advance_macro_step(
                &mut solver,
                &mut bc_driver,
                area,
                bc,
                &config,
                0.0,
                setup.warm_step_seconds,
                Some(weight),
                &zero_sources,
                0.0,
                None,
            )?;
            total_substeps += m.substeps;
        }

        // Prepare output structures, volume accounting, infiltration state, and time-zero state.
        let mut area_output = AreaOutput::new(mesh, bc, times.len(), true);
        // Ensure boundary series initialized consistently via `boundary_series` helper.
        debug_assert_eq!(area_output.boundaries.len(), bc.len());
        let _ = boundary_series;
        let mut loss = self.infiltration[0].as_ref().map(CurveNumberLoss::state);
        let mut sources = vec![0.0_f64; n_phys];
        let mut prev_stage = solver.stage().to_vec();
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];

        let initial_storage = solver.total_volume();
        let mut tally = ImexVolumeTally {
            initial_storage,
            ..Default::default()
        };

        let wet_count = |stages: &[f64]| -> usize {
            stages
                .iter()
                .enumerate()
                .filter(|&(c, &z)| z > f64::from(mesh.cells[c].minimum_elevation))
                .count()
        };

        let init_wet = wet_count(solver.stage());
        area_output.iterations.push(AreaIteration {
            inner: 0,
            outer: 0,
            residual: (0.0, -1),
            correction: (0.0, -1),
            trimmed_correction: None,
            status: 1,
            sampled_status: None,
            percent_active: if n_phys > 0 {
                (100.0 * init_wet as f64 / n_phys as f64) as f32
            } else {
                0.0
            },
        });
        if let Some(summary) = &mut area_output.summary {
            record_summary(
                summary,
                &mut velocity_envelope_started,
                area,
                &bc_driver,
                solver.stage(),
                solver.velocity(),
                &prev_stage,
                0,
                false,
                init_wet > 0,
            );
        }

        let base = self.base_step_seconds;
        let mut time = 0i64;
        let mut computation_times = vec![self.start];
        let mut step_seconds = Vec::with_capacity(times.len());
        let mut last_substep_dt = base as f64;
        let mut main_step_count = 0usize;

        for &output_time in &times {
            let target = output_time - self.start;
            while time < target {
                let step = base.min(target - time);
                let next = time + step;

                // Evaluate gridded rainfall + SCS Curve Number infiltration over `[time, next]`.
                let source_rate_sum = if let Some(rain) = &self.precipitation {
                    rain.step_depth_ft(0, time as f64, next as f64, &mut sources)?;
                    if let Some(loss_state) = &mut loss {
                        loss_state.route_trial(step as f64, &mut sources)?;
                    }
                    let inv_dt = 1.0 / step as f64;
                    let mut sum = 0.0_f64;
                    let mut comp = 0.0_f64;
                    for (rate, cell) in sources.iter_mut().zip(&mesh.cells) {
                        *rate *= inv_dt;
                        if !rate.is_finite() || *rate < 0.0 {
                            return Err("rainfall requires finite nonnegative rates in ft/s".into());
                        }
                        *rate *= f64::from(cell.surface_area);
                        let y = *rate - comp;
                        let t = sum + y;
                        comp = (t - sum) - y;
                        sum = t;
                    }
                    sum
                } else {
                    0.0
                };

                prev_stage.copy_from_slice(solver.stage());

                let metrics = advance_macro_step(
                    &mut solver,
                    &mut bc_driver,
                    area,
                    bc,
                    &config,
                    time as f64,
                    step as f64,
                    None,
                    &sources,
                    source_rate_sum,
                    Some(&mut tally),
                )?;
                total_substeps += metrics.substeps;
                last_substep_dt = metrics.last_dt_sub;
                main_step_count += 1;

                if let Some(loss_state) = &mut loss {
                    loss_state.accept_trial();
                }

                // Compute per-macro-step diagnostics for `AreaIteration` & `AreaSummary`.
                let mut max_dz = (0.0_f64, -1i32);
                let mut wet_cells = 0usize;
                for (c, (&z_new, &z_old)) in solver.stage().iter().zip(&prev_stage).enumerate() {
                    if z_new > f64::from(mesh.cells[c].minimum_elevation) {
                        wet_cells += 1;
                    }
                    let dz = (z_new - z_old).abs();
                    if dz > max_dz.0 {
                        max_dz = (dz, c as i32);
                    }
                }
                area_output.iterations.push(AreaIteration {
                    inner: metrics.implicit_iterations as i32,
                    outer: metrics.substeps as i32,
                    residual: (metrics.max_implicit_depth_residual_ft as f32, -1),
                    correction: (max_dz.0 as f32, max_dz.1),
                    trimmed_correction: None,
                    status: 1,
                    sampled_status: None,
                    percent_active: if n_phys > 0 {
                        (100.0 * wet_cells as f64 / n_phys as f64) as f32
                    } else {
                        0.0
                    },
                });
                if let Some(summary) = &mut area_output.summary {
                    record_summary(
                        summary,
                        &mut velocity_envelope_started,
                        area,
                        &bc_driver,
                        solver.stage(),
                        solver.velocity(),
                        &prev_stage,
                        next,
                        main_step_count == 1,
                        wet_cells > 0,
                    );
                }

                time = next;
                computation_times.push(self.start + time);

                if time < target && hydrograph_due(time) {
                    record_output_row(
                        &mut area_output,
                        area,
                        bc,
                        &bc_driver,
                        &solver,
                        loss.as_ref(),
                        last_substep_dt,
                        false,
                        true,
                    );
                }
            }

            record_output_row(
                &mut area_output,
                area,
                bc,
                &bc_driver,
                &solver,
                loss.as_ref(),
                last_substep_dt,
                true,
                hydrograph_due(time),
            );
            // Fixed-step native result tree requires macro `base_step_seconds` in `step_seconds`.
            step_seconds.push(base as f32);
        }

        // Guard zero-step runs so `add_area_summary` always sees both starting snapshots.
        if let Some(summary) = &mut area_output.summary
            && summary.starting_stage[1].is_empty()
        {
            summary.starting_stage[1] = summary.starting_stage[0].clone();
            summary.starting_velocity[1] = summary.starting_velocity[0].clone();
        }

        let end_volume = solver.total_volume();
        area_output.volume_accounting = tally.finish(end_volume);
        area_output.split_volume = [
            (tally.flux_in / FT3_PER_ACRE_FOOT) as f32,
            (tally.flux_out / FT3_PER_ACRE_FOOT) as f32,
            0.0,
            0.0,
        ];
        area_output.external_volume = [
            tally.initial_storage,
            end_volume,
            tally.flux_in,
            tally.flux_out,
        ];

        let part = solver.partition();
        let stats = ImexRunStats {
            omega_e_cells: part.explicit_cells,
            omega_i_cells: part.implicit_cells,
            symbolic_analyses: part.symbolic_analyses,
            total_substeps,
            max_relative_mass_error: tally.max_relative_mass_error,
            threads_used,
        };

        let output = Output {
            times,
            computation_times,
            step_seconds,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            pool_results: None,
            areas: vec![area_output],
        };

        Ok((output, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, Hydrograph};
    use crate::dw::StepControls;
    use crate::geometry::Geometry;
    use crate::htab::{HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};
    use crate::model::AreaControls;
    use crate::precipitation::GriddedRain;
    use fast_unsteady_results::time::parse_datetime;

    /// Build a synthetic structured-topology 2D [`FlowArea`] (mirroring `imex.rs` test helper)
    /// with optional breakline slivers and gentle bed slope.
    fn build_test_area(
        name: &str,
        col_widths: &[f64],
        row_height: f64,
        ny: usize,
        bed_slope_x: f64,
        manning_n: f32,
        knots: usize,
    ) -> (FlowArea, Vec<usize>, Vec<usize>) {
        let nx = col_widths.len();
        let n_phys = nx * ny;
        let mut x_nodes = Vec::with_capacity(nx + 1);
        x_nodes.push(0.0_f64);
        for &w in col_widths {
            x_nodes.push(x_nodes.last().unwrap() + w);
        }
        let y_nodes: Vec<f64> = (0..=ny).map(|j| j as f64 * row_height).collect();
        let total_x = *x_nodes.last().unwrap();

        let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
        for &y in &y_nodes {
            for &x in &x_nodes {
                face_points.push([x, y]);
            }
        }
        let pt_id = |i: usize, j: usize| j * (nx + 1) + i;
        let cell_id = |i: usize, j: usize| j * nx + i;

        let mut cell_z_min = vec![0.0_f32; n_phys];
        let mut cell_area = vec![0.0_f32; n_phys];
        let mut cell_center = vec![[0.0_f64; 2]; n_phys];
        for j in 0..ny {
            for i in 0..nx {
                let c = cell_id(i, j);
                let cx = 0.5 * (x_nodes[i] + x_nodes[i + 1]);
                let cy = 0.5 * (y_nodes[j] + y_nodes[j + 1]);
                cell_center[c] = [cx, cy];
                cell_area[c] = (col_widths[i] * row_height) as f32;
                cell_z_min[c] = (100.0 + bed_slope_x * (total_x - cx)) as f32;
            }
        }

        let mut faces = Vec::new();
        let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); n_phys];
        let mut upstream_faces = Vec::new();
        let mut downstream_faces = Vec::new();

        for j in 0..ny {
            for i in 1..nx {
                let ca = cell_id(i - 1, j);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i, j), pt_id(i, j + 1)],
                    unit_normal: [1.0, 0.0],
                    length: row_height as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }

        for j in 1..ny {
            for (i, &width) in col_widths.iter().enumerate() {
                let ca = cell_id(i, j - 1);
                let cb = cell_id(i, j);
                let f = faces.len();
                let f_min = cell_z_min[ca].max(cell_z_min[cb]);
                faces.push(Face {
                    cells: [ca, cb],
                    points: [pt_id(i + 1, j), pt_id(i, j)],
                    unit_normal: [0.0, 1.0],
                    length: width as f32,
                    minimum_elevation: f_min,
                });
                cell_face_lists[ca].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                cell_face_lists[cb].push(OrientedFace {
                    face: f,
                    orientation: -1,
                });
            }
        }

        let mut ghost_centers = Vec::new();
        let mut ghost_z = Vec::new();
        let mut ghost_face_lists: Vec<Vec<OrientedFace>> = Vec::new();
        let mut add_boundary_face =
            |phys: usize, pts: [usize; 2], normal: [f32; 2], len: f32, mid: [f64; 2]| -> usize {
                let ghost = n_phys + ghost_centers.len();
                let f = faces.len();
                let f_min = cell_z_min[phys];
                faces.push(Face {
                    cells: [phys, ghost],
                    points: pts,
                    unit_normal: normal,
                    length: len,
                    minimum_elevation: f_min,
                });
                cell_face_lists[phys].push(OrientedFace {
                    face: f,
                    orientation: 1,
                });
                ghost_centers.push(mid);
                ghost_z.push(f_min);
                ghost_face_lists.push(vec![OrientedFace {
                    face: f,
                    orientation: -1,
                }]);
                f
            };

        for j in 0..ny {
            let c = cell_id(0, j);
            let f = add_boundary_face(
                c,
                [pt_id(0, j + 1), pt_id(0, j)],
                [-1.0, 0.0],
                row_height as f32,
                [0.0, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
            );
            upstream_faces.push(f);
        }
        for j in 0..ny {
            let c = cell_id(nx - 1, j);
            let f = add_boundary_face(
                c,
                [pt_id(nx, j), pt_id(nx, j + 1)],
                [1.0, 0.0],
                row_height as f32,
                [total_x, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
            );
            downstream_faces.push(f);
        }
        for i in 0..nx {
            let c = cell_id(i, 0);
            add_boundary_face(
                c,
                [pt_id(i, 0), pt_id(i + 1, 0)],
                [0.0, -1.0],
                col_widths[i] as f32,
                [0.5 * (x_nodes[i] + x_nodes[i + 1]), 0.0],
            );
        }
        for i in 0..nx {
            let c = cell_id(i, ny - 1);
            add_boundary_face(
                c,
                [pt_id(i + 1, ny), pt_id(i, ny)],
                [0.0, 1.0],
                col_widths[i] as f32,
                [0.5 * (x_nodes[i] + x_nodes[i + 1]), y_nodes[ny]],
            );
        }

        let mut cells = Vec::with_capacity(n_phys + ghost_centers.len());
        let mut flat_cell_faces = Vec::new();
        for c in 0..n_phys {
            let [cx, cy] = cell_center[c];
            cell_face_lists[c].sort_by(|a, b| {
                let mid_angle = |of: &OrientedFace| {
                    let [p0, p1] = faces[of.face].points;
                    let mx = 0.5 * (face_points[p0][0] + face_points[p1][0]) - cx;
                    let my = 0.5 * (face_points[p0][1] + face_points[p1][1]) - cy;
                    my.atan2(mx)
                };
                mid_angle(a).total_cmp(&mid_angle(b))
            });
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&cell_face_lists[c]);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                cell_center[c],
                cell_z_min[c],
                cell_area[c],
                start..end,
            ));
        }
        for (g_idx, list) in ghost_face_lists.into_iter().enumerate() {
            let start = flat_cell_faces.len();
            flat_cell_faces.extend_from_slice(&list);
            let end = flat_cell_faces.len();
            cells.push(Cell::new(
                ghost_centers[g_idx],
                ghost_z[g_idx],
                0.0,
                start..end,
            ));
        }

        let mesh = Mesh::new(cells, faces, face_points, n_phys, flat_cell_faces);
        let n_total = mesh.cells.len();
        let mut cv_ranges = Vec::with_capacity(n_total);
        let mut cv_values = Vec::with_capacity(n_phys * knots);
        let max_depth = 20.0_f32;
        for c in 0..n_total {
            let start = cv_values.len();
            if c < n_phys {
                let z0 = mesh.cells[c].minimum_elevation;
                let area = mesh.cells[c].surface_area;
                for k in 0..knots {
                    let frac = k as f32 / (knots - 1) as f32;
                    let depth = frac * max_depth;
                    cv_values.push([z0 + depth, area * depth]);
                }
            }
            cv_ranges.push(start..cv_values.len());
        }

        let f_count = mesh.faces.len();
        let mut fa_ranges = Vec::with_capacity(f_count);
        let mut fa_values = Vec::with_capacity(f_count * knots);
        for f in 0..f_count {
            let start = fa_values.len();
            let z0 = mesh.faces[f].minimum_elevation;
            let len = mesh.faces[f].length;
            for k in 0..knots {
                let frac = k as f32 / (knots - 1) as f32;
                let depth = frac * max_depth;
                let flow_area = len * depth;
                let perim = if depth > 0.0 { len } else { 0.0 };
                fa_values.push([z0 + depth, flow_area, perim, manning_n]);
            }
            fa_ranges.push(start..fa_values.len());
        }

        let area = FlowArea {
            name: name.into(),
            mesh,
            tables: HydraulicTables::new(
                Tables::new(cv_ranges, cv_values),
                Tables::new(fa_ranges, fa_values),
            ),
        };
        (area, upstream_faces, downstream_faces)
    }

    fn default_controls(base_step: i64, warm_seconds: i64) -> AreaControls {
        AreaControls {
            step: StepControls {
                seconds: base_step as f64,
                theta: 1.0,
                stage_tolerance: 1e-4,
                volume_tolerance: 1e-4,
                max_iterations: 20,
            },
            warm_seconds,
            warm_step_seconds: base_step as f64,
            ramp_fraction: 0.5,
        }
    }

    #[test]
    fn imex_config_env_parsing_and_validation() {
        let cfg = imex_config_from_lookup(1, |k| match k {
            "FAST_UNSTEADY_IMEX_SLIVER_FT" => Some("15.5".into()),
            "FAST_UNSTEADY_IMEX_CFL" => Some("0.45".into()),
            "FAST_UNSTEADY_IMEX_MAX_IMP_FRAC" => Some("0.35".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.sliver_dx_ft, 15.5);
        assert_eq!(cfg.cfl_alpha, 0.45);
        assert_eq!(cfg.max_implicit_fraction, 0.35);
        assert!(cfg.workers.is_none());

        assert!(imex_config_from_lookup(0, |_| None).is_err());
        assert!(
            imex_config_from_lookup(1, |k| (k == "FAST_UNSTEADY_IMEX_CFL")
                .then_some("1.5".into()))
            .is_err()
        );
        assert!(
            imex_config_from_lookup(1, |k| {
                (k == "FAST_UNSTEADY_IMEX_SLIVER_FT").then_some("abc".into())
            })
            .is_err()
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn model_run_imex_still_water_preserves_lake_and_output_layout() {
        let mut widths = vec![100.0; 12];
        widths[5] = 2.5;
        let (area, _, _) = build_test_area("Lake", &widths, 100.0, 4, 0.001, 0.035, 16);
        let n_cells = area.mesh.cells.len();
        let n_faces = area.mesh.faces.len();
        let n_phys = area.mesh.physical_cell_count;

        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let end = start + 120;
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            None,
            vec![None],
            vec![Some(104.0)],
            vec![Vec::new()],
            vec![default_controls(10, 0)],
            start,
            end,
            30,
            10,
        );

        let (out, stats) = model
            .run_imex_with_config(30, ImexConfig::default())
            .unwrap();
        assert_eq!(out.times.len(), 5); // 0, 30, 60, 90, 120
        assert_eq!(out.computation_times.len(), 13); // 0..=120 by 10s
        assert_eq!(out.step_seconds, vec![10.0; 5]);
        assert!(stats.omega_e_cells > 0 && stats.omega_i_cells > 0);
        assert_eq!(stats.symbolic_analyses, 1);
        assert!(stats.total_substeps >= 12);
        assert!(stats.max_relative_mass_error < 1e-12);
        assert_eq!(stats.threads_used, 1);

        let a = &out.areas[0];
        assert_eq!(a.water_surface.len(), 5 * n_cells);
        assert_eq!(a.face_velocity.len(), 5 * n_faces);
        assert_eq!(a.computations.len(), 5);
        assert_eq!(a.hydrograph_computations.len(), 5);
        assert_eq!(a.iterations.len(), 13);
        let summary = a.summary.as_ref().unwrap();
        assert_eq!(summary.starting_stage[0].len(), n_cells);
        assert_eq!(summary.starting_stage[1].len(), n_cells);
        assert_eq!(summary.starting_velocity[0].len(), n_faces);
        assert_eq!(summary.starting_velocity[1].len(), n_faces);

        // Exact lake-at-rest: every physical cell stays at 104.0 ft and velocities are 0.
        for row in 0..5 {
            for c in 0..n_phys {
                assert_eq!(a.water_surface[row * n_cells + c], 104.0_f32);
            }
            for f in 0..n_faces {
                assert_eq!(a.face_velocity[row * n_faces + f], 0.0_f32);
            }
        }
        assert!(a.volume_accounting.error.abs() < 1e-5);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn model_run_imex_flow_normal_depth_substepping_and_dw_agreement() {
        let mut widths = vec![100.0; 20];
        widths[9] = 2.5;
        widths[10] = 2.5;
        let slope = 0.0005_f64;
        let (area, upstream_faces, downstream_faces) =
            build_test_area("Corridor", &widths, 100.0, 5, slope, 0.04, 24);
        let n_phys = area.mesh.physical_cell_count;
        let n_cells = area.mesh.cells.len();

        // Smooth inflow hydrograph (hours) + downstream NormalDepth outflow.
        let flow_hydro = Hydrograph::from_hours(
            0.0,
            vec![0.0, 0.025, 0.05, 0.10],
            vec![400.0, 900.0, 1200.0, 600.0],
        );
        let bcs = vec![
            BoundaryLine {
                name: "US_Flow".into(),
                kind: BoundaryKind::Flow {
                    series: flow_hydro,
                    energy_slope: slope,
                },
                faces: upstream_faces
                    .iter()
                    .map(|&index| BoundaryFace {
                        index,
                        fraction: 1.0 / upstream_faces.len() as f64,
                    })
                    .collect(),
            },
            BoundaryLine {
                name: "DS_NormalDepth".into(),
                kind: BoundaryKind::NormalDepth {
                    energy_slope: slope,
                },
                faces: downstream_faces
                    .iter()
                    .map(|&index| BoundaryFace {
                        index,
                        fraction: 1.0 / downstream_faces.len() as f64,
                    })
                    .collect(),
            },
        ];

        // Start with a uniform pool elevation above all inverts (102.5 ft > max invert ~100.9 ft)
        // plus 60 s warmup ramp, 300 s simulation with 10 s macro-steps (requiring adaptive
        // sub-stepping since 100 ft explicit CFL at ~2-4 ft depth is ~4-6 s < 10 s!).
        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let end = start + 300;
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            None,
            vec![None],
            vec![Some(102.5)],
            vec![bcs],
            vec![default_controls(10, 60)],
            start,
            end,
            30,
            10,
        );

        // Run Spatial IMEX via `Model::run_imex_with_config`.
        let (imex_out, stats) = model
            .run_imex_with_config(30, ImexConfig::default())
            .unwrap();
        // Macro steps: 6 warmup + 30 main = 36; adaptive sub-stepping should subdivide beyond 36.
        assert!(
            stats.total_substeps > 36,
            "expected adaptive sub-stepping (> 36 substeps), got {}",
            stats.total_substeps
        );
        assert!(
            stats.max_relative_mass_error < 1e-12,
            "IMEX mass error {:.3e} exceeds 1e-12",
            stats.max_relative_mass_error
        );
        assert_eq!(stats.symbolic_analyses, 1);

        // Run strict DiffusionWave reference on the exact same `Model`.
        let dw_out = model
            .run_fixed_step_outputs(crate::dw::faer_solver, 30)
            .unwrap();

        let imex_wse = &imex_out.areas[0].water_surface;
        let dw_wse = &dw_out.areas[0].water_surface;
        assert_eq!(imex_wse.len(), dw_wse.len());

        // Compare final output row WSE across all physical cells.
        let last_row = (imex_out.times.len() - 1) * n_cells;
        let max_dwse = (0..n_phys)
            .map(|c| (f64::from(imex_wse[last_row + c]) - f64::from(dw_wse[last_row + c])).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dwse <= 0.10,
            "Model::run_imex vs DiffusionWave max |dWSE| = {max_dwse:.5} ft exceeds 0.10 ft"
        );

        // Verify boundary hydrograph series were populated for both US_Flow and DS_NormalDepth.
        assert_eq!(imex_out.areas[0].boundaries.len(), 2);
        assert_eq!(
            imex_out.areas[0].boundaries[0].base.total.len(),
            imex_out.times.len()
        );
        assert_eq!(
            imex_out.areas[0].boundaries[1].base.total.len(),
            imex_out.times.len()
        );
        assert!(imex_out.areas[0].boundaries[0].base.total.last().unwrap()[1] > 500.0);
        assert!(imex_out.areas[0].boundaries[1].base.total.last().unwrap()[1] > 0.0);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn model_run_imex_rain_on_grid_and_infiltration_conserves_mass() {
        let widths = vec![100.0; 8];
        let slope = 0.001;
        let (area, _, downstream_faces) =
            build_test_area("RainBasin", &widths, 100.0, 4, slope, 0.04, 16);
        let n_phys = area.mesh.physical_cell_count;
        let n_cells = area.mesh.cells.len();

        // 2 inches/hr storm over 10 minutes (0.333 in per 600 s period), CN = 85.
        let rain =
            GriddedRain::uniform_for_test(vec![0.0, 300.0, 600.0], vec![0.0, 0.6, 0.4], n_phys);
        let loss = CurveNumberLoss::uniform_for_test(n_phys, 85.0, 0.2, 0.05, 10.0, 24.0);
        let bcs = vec![BoundaryLine {
            name: "Outlet".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: slope,
            },
            faces: downstream_faces
                .iter()
                .map(|&index| BoundaryFace {
                    index,
                    fraction: 1.0 / downstream_faces.len() as f64,
                })
                .collect(),
        }];

        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let end = start + 300;
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            Some(rain),
            vec![Some(loss)],
            vec![None],
            vec![bcs],
            vec![default_controls(15, 0)],
            start,
            end,
            60,
            15,
        );

        let (out, stats) = model
            .run_imex_with_config(60, ImexConfig::default())
            .unwrap();
        assert!(
            stats.max_relative_mass_error < 1e-12,
            "rain-on-grid mass error {:.3e} exceeds 1e-12",
            stats.max_relative_mass_error
        );
        let a = &out.areas[0];
        assert!(a.volume_accounting.volume_end > 0.0);
        assert!(a.volume_accounting.error.abs() < 1e-5);
        assert_eq!(
            a.cumulative_infiltration_inches.len(),
            out.times.len() * n_cells
        );
        // Cumulative infiltration should be strictly positive after 0.6 in of rain on CN 85.
        let final_inf = a.cumulative_infiltration_inches[(out.times.len() - 1) * n_cells];
        assert!(final_inf > 0.0 && final_inf < 0.6, "final_inf={final_inf}");
    }

    #[cfg(feature = "faer")]
    #[test]
    fn model_run_imex_refuses_multi_area_plans() {
        let (a1, _, _) = build_test_area("Area1", &[100.0; 4], 100.0, 2, 0.001, 0.035, 8);
        let (a2, _, _) = build_test_area("Area2", &[100.0; 4], 100.0, 2, 0.001, 0.035, 8);
        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let model = Model::for_imex_test(
            Geometry {
                areas: vec![a1, a2],
            },
            None,
            vec![None, None],
            vec![None, None],
            vec![Vec::new(), Vec::new()],
            vec![default_controls(10, 0), default_controls(10, 0)],
            start,
            start + 60,
            30,
            10,
        );

        let err = model
            .run_imex_with_config(30, ImexConfig::default())
            .unwrap_err();
        assert!(err.contains("single-area"), "unexpected error: {err}");
    }

    #[cfg(feature = "faer")]
    #[test]
    fn model_run_imex_stage_boundary_and_parallel_matches_serial() {
        let mut widths = vec![100.0; 12];
        widths[5] = 2.5;
        let slope = 0.0005;
        let (area, upstream_faces, downstream_faces) =
            build_test_area("StagePool", &widths, 100.0, 4, slope, 0.035, 16);

        let stage_hydro = Hydrograph::from_hours(0.0, vec![0.0, 0.05], vec![103.0, 104.5]);
        let bcs = vec![
            BoundaryLine {
                name: "US_Stage".into(),
                kind: BoundaryKind::Stage {
                    series: stage_hydro,
                    use_initial_stage: true,
                },
                faces: upstream_faces
                    .iter()
                    .map(|&index| BoundaryFace {
                        index,
                        fraction: 1.0 / upstream_faces.len() as f64,
                    })
                    .collect(),
            },
            BoundaryLine {
                name: "DS_NormalDepth".into(),
                kind: BoundaryKind::NormalDepth {
                    energy_slope: slope,
                },
                faces: downstream_faces
                    .iter()
                    .map(|&index| BoundaryFace {
                        index,
                        fraction: 1.0 / downstream_faces.len() as f64,
                    })
                    .collect(),
            },
        ];

        let start = parse_datetime("01JAN2020 00:00:00").unwrap();
        let model = Model::for_imex_test(
            Geometry { areas: vec![area] },
            None,
            vec![None],
            vec![None],
            vec![bcs],
            vec![default_controls(10, 0)],
            start,
            start + 120,
            30,
            10,
        );

        let serial_cfg = ImexConfig {
            parallel_threshold: 1,
            workers: None,
            ..ImexConfig::default()
        };
        let (out1, stats1) = model.run_imex_with_config(30, serial_cfg).unwrap();
        assert_eq!(stats1.threads_used, 1);
        assert!(stats1.max_relative_mass_error < 1e-12);

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        let par_cfg = ImexConfig {
            parallel_threshold: 1,
            workers: Some(pool),
            ..ImexConfig::default()
        };
        let (out2, stats2) = model.run_imex_with_config(30, par_cfg).unwrap();
        assert_eq!(stats2.threads_used, 2);
        assert!(stats2.max_relative_mass_error < 1e-12);
        assert_eq!(stats1.total_substeps, stats2.total_substeps);
        assert_eq!(out1.areas[0].water_surface, out2.areas[0].water_surface);
        assert_eq!(out1.areas[0].face_velocity, out2.areas[0].face_velocity);
    }
}
