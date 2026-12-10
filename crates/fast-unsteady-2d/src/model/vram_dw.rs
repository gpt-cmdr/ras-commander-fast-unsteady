//! Full VRAM-Resident 2D Diffusion Wave driver for standalone single-area DW plans
//! (`--solver gpu-amg`, `FAST_UNSTEADY_GPU_DW_VRAM != "0"`).

use super::{AreaOutput, Model, Output, VolumeTally};
use crate::boundary::{self, BoundaryKind, BoundaryLine};
use crate::dw::{Step, dw_iteration_record};
use crate::dw_gradient::FaceGradient;
use crate::forcing::{FaceForcing, distribute_flow, sampled_flow, sampled_stage};
use crate::geometry::FlowArea;
use crate::infiltration::CurveNumberLoss;
use crate::soa::{HtabSoa, MeshSoa};
use fast_unsteady_gpu_dw_cuda::{
    CudaDwFluxBc, CudaDwNormalDepthBc, CudaDwStageBc, CudaDwStepOutput, DwVramMeshInput,
    DwVramStepInput, GpuAmgOptions, GpuVramDwSession, options as gpu_amg_options,
    vram_dw_available, vram_dw_env_enabled, vram_dw_env_forced,
};
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{AreaComputation, AreaIteration, Extremum};

/// Build a VRAM-resident 2D DW CUDA session from a [`FlowArea`] and initial physical cell stages.
pub(crate) fn build_vram_session(
    area: &FlowArea,
    initial_stage: &[f64],
    opts: GpuAmgOptions,
) -> Result<GpuVramDwSession, String> {
    let mesh = &area.mesh;
    let n = mesh.physical_cell_count;
    let nf = mesh.faces.len();

    let mut upper_row_ptr = Vec::with_capacity(n + 1);
    let mut upper_col_idx = Vec::with_capacity(n + nf);
    let mut face_upper_slot = vec![-1i32; nf];
    let mut columns: Vec<(usize, usize)> = Vec::new();
    upper_row_ptr.push(0i32);
    for cell in 0..n {
        upper_col_idx.push(cell as i32);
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
            if upper_col_idx.last() != Some(&(other as i32)) {
                upper_col_idx.push(other as i32);
            }
            face_upper_slot[face] = (upper_col_idx.len() - 1) as i32;
        }
        upper_row_ptr.push(upper_col_idx.len() as i32);
    }

    let gradients = FaceGradient::build(mesh)?;
    let mut face_inv_dist = Vec::with_capacity(nf);
    let mut grad_row_ptr = Vec::with_capacity(nf + 1);
    let mut grad_nbr_face = Vec::with_capacity(nf * 4);
    let mut grad_weight = Vec::with_capacity(nf * 4);
    grad_row_ptr.push(0i32);
    for g in &gradients {
        face_inv_dist.push(g.inverse_distance);
        for &(nbr, w) in g.tangent() {
            grad_nbr_face.push(nbr as i32);
            grad_weight.push(w);
        }
        grad_row_ptr.push(grad_nbr_face.len() as i32);
    }

    let mesh_soa = MeshSoa::from_mesh(mesh)?;
    let htab_soa = HtabSoa::from_tables(&area.tables)?;

    let face_cell_a: Vec<i32> = mesh_soa.face_cell_a.iter().map(|&c| c as i32).collect();
    let face_cell_b: Vec<i32> = mesh_soa.face_cell_b.iter().map(|&c| c as i32).collect();
    let mut face_is_boundary = vec![0u8; nf];
    let mut face_boundary_sign = vec![0i8; nf];
    let mut face_type = vec![0u8; nf];
    for f in 0..nf {
        if let Some((_, sign)) = mesh.boundary_cell(f) {
            face_is_boundary[f] = 1;
            face_boundary_sign[f] = sign as i8;
            face_type[f] = 1;
        }
    }

    let cell_face_entries_end = mesh_soa.cell_face_offsets[n] as usize;
    let cell_htab_end = htab_soa.cell_offsets[n] as usize;

    let input = DwVramMeshInput {
        num_cells: n,
        num_faces: nf,
        cell_min_elev: &mesh_soa.cell_min_elev[..n],
        cell_surface_area: &mesh_soa.cell_surface_area[..n],
        initial_stage,
        upper_row_ptr: &upper_row_ptr,
        upper_col_idx: &upper_col_idx,
        face_cell_a: &face_cell_a,
        face_cell_b: &face_cell_b,
        face_length: &mesh_soa.face_length,
        face_min_elev: &mesh_soa.face_min_elev,
        face_inv_dist: &face_inv_dist,
        face_upper_slot: &face_upper_slot,
        face_is_boundary: &face_is_boundary,
        face_boundary_sign: &face_boundary_sign,
        face_type: &face_type,
        cell_face_offsets: &mesh_soa.cell_face_offsets[..=n],
        cell_face_entries: &mesh_soa.cell_face_entries[..cell_face_entries_end],
        grad_row_ptr: &grad_row_ptr,
        grad_nbr_face: &grad_nbr_face,
        grad_weight: &grad_weight,
        cell_htab_offsets: &htab_soa.cell_offsets[..=n],
        cell_htab_elev: &htab_soa.cell_elev[..cell_htab_end],
        cell_htab_vol: &htab_soa.cell_volume[..cell_htab_end],
        face_htab_offsets: &htab_soa.face_offsets,
        face_htab_elev: &htab_soa.face_elev,
        face_htab_area: &htab_soa.face_area,
        face_htab_perim: &htab_soa.face_perimeter,
        face_htab_manning_n: &htab_soa.face_manning_n,
    };

    GpuVramDwSession::new(&input, opts).map_err(|e| e.to_string())
}

/// Evaluate compact per-step boundary face forcing on CPU (tiny O(num_bc_faces) work) for upload
/// into [`GpuVramDwSession::step`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_step_bcs(
    area: &FlowArea,
    boundaries: &[BoundaryLine],
    flow_stages: &mut [Option<f32>],
    time_seconds: f64,
    warmup_ramp: Option<f32>,
    stage_out: &mut Vec<CudaDwStageBc>,
    flux_out: &mut Vec<CudaDwFluxBc>,
    nd_out: &mut Vec<CudaDwNormalDepthBc>,
) -> Result<(), String> {
    stage_out.clear();
    flux_out.clear();
    nd_out.clear();
    let mesh = &area.mesh;
    for (line_idx, bc) in boundaries.iter().enumerate() {
        match &bc.kind {
            BoundaryKind::Flow {
                series,
                energy_slope,
            } => {
                let scaled = sampled_flow(series, time_seconds, 1.0, warmup_ramp);
                let next_stage = distribute_flow(
                    area,
                    bc,
                    scaled,
                    *energy_slope,
                    flow_stages[line_idx],
                    |face, discharge, _area, elevation| {
                        let invert = f64::from(mesh.faces[face].minimum_elevation);
                        flux_out.push(CudaDwFluxBc {
                            face: face as i32,
                            _pad0: 0,
                            discharge,
                            face_stage: if elevation > invert {
                                elevation
                            } else {
                                f64::NAN
                            },
                        });
                    },
                )?;
                flow_stages[line_idx] = next_stage;
            }
            BoundaryKind::Stage {
                series,
                use_initial_stage,
            } => {
                let elevation =
                    sampled_stage(series, time_seconds, *use_initial_stage, warmup_ramp);
                for face in &bc.faces {
                    stage_out.push(CudaDwStageBc {
                        face: face.index as i32,
                        _pad0: 0,
                        elevation,
                        override_conductance: -1.0,
                    });
                }
            }
            BoundaryKind::NormalDepth { energy_slope } => {
                for face in &bc.faces {
                    nd_out.push(CudaDwNormalDepthBc {
                        face: face.index as i32,
                        _pad0: 0,
                        energy_slope: *energy_slope,
                    });
                }
            }
        }
    }
    Ok(())
}

fn iteration_from_vram(out: &CudaDwStepOutput) -> AreaIteration {
    dw_iteration_record(
        out.iterations.max(0) as usize,
        out.outer_iterations.saturating_sub(1).max(0) as usize,
        (out.max_res_depth, out.max_res_cell),
        (out.max_correction, out.max_corr_cell),
        out.converged != 0,
        100.0,
    )
}

impl Model {
    /// Attempt to run a standalone single-area fixed-step 2D DW plan 100% in GPU VRAM.
    ///
    /// Returns `Ok(None)` when the plan does not qualify (multi-area, pool connection, mesh links,
    /// adaptive clock, `FAST_UNSTEADY_GPU_DW_VRAM=0`, plugin lacks `fu_gpu_dw_*`, or mesh smaller
    /// than `min_n` unless forced), allowing the caller to fall back cleanly to the hybrid path.
    pub(crate) fn try_run_fixed_step_vram(
        &self,
        hydrograph_seconds: i64,
    ) -> Result<Option<Output>, String> {
        if self.geometry.areas.len() != 1
            || self.pool_connection.is_some()
            || !self.mesh_links.is_empty()
            || self.native_courant.is_some()
            || !vram_dw_env_enabled()
            || !vram_dw_available()
        {
            return Ok(None);
        }
        if self.base_step_seconds <= 0
            || hydrograph_seconds <= 0
            || hydrograph_seconds % self.base_step_seconds != 0
        {
            return Err("DSS hydrograph interval must fall on the computation grid".into());
        }

        let area = &self.geometry.areas[0];
        let mesh = &area.mesh;
        let opts = *gpu_amg_options();
        if mesh.physical_cell_count < opts.min_n && !vram_dw_env_forced() {
            return Ok(None);
        }

        let setup = &self.areas[0];
        let bc = &self.boundaries[0];
        let mut initial_stage = boundary::initial_stage(mesh, bc);
        if let Some(elevation) = self.initial_elevations[0] {
            for z in &mut initial_stage {
                *z = z.max(f64::from(elevation));
            }
        }

        let mut session = match build_vram_session(area, &initial_stage, opts) {
            Ok(s) => s,
            Err(_) if !vram_dw_env_forced() => return Ok(None),
            Err(e) => return Err(e),
        };
        if crate::dw::volume_audit_env_enabled() {
            // Silence must not read as a clean ledger.
            eprintln!(
                "volume-audit: not collected on the VRAM-resident DW path; \
                 set FAST_UNSTEADY_GPU_DW_VRAM=0 to audit the host step"
            );
        }

        let times = axis(self.start, self.end, self.output_seconds)?;
        let hydrograph_due = |time: i64| time % hydrograph_seconds == 0;
        let base = self.base_step_seconds;

        let mut forcing = FaceForcing::new(area, bc)?;
        let mut flow_stages: Vec<Option<f32>> = vec![None; bc.len()];
        let mut stage_bcs: Vec<CudaDwStageBc> = Vec::new();
        let mut flux_bcs: Vec<CudaDwFluxBc> = Vec::new();
        let mut nd_bcs: Vec<CudaDwNormalDepthBc> = Vec::new();
        let mut sources = vec![0.0; mesh.physical_cell_count];
        let mut loss = self.infiltration[0].as_ref().map(CurveNumberLoss::state);

        let mut state = Step {
            stage: initial_stage,
            discharge: vec![0.0; mesh.faces.len()],
            iterations: 0,
            maximum_volume_residual: 0.0,
        };
        let mut output = AreaOutput::new(mesh, bc, times.len(), true);
        let mut velocity_envelope_started = vec![false; mesh.faces.len()];
        let mut volume = VolumeTally::default();
        let mut last_diag = AreaIteration::default();

        // Warmup steps (100% in VRAM, zero readback during warmup!)
        let step_hours = (setup.warm_step_seconds / 3600.0) as f32;
        let warm_steps = (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize;
        let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
        let mut last_step_seconds = setup.step.seconds;

        for step in 1..=warm_steps {
            last_step_seconds = setup.warm_step_seconds;
            let weight = if ramp_hours > 0.0 {
                let elapsed_hours = step as f64 * setup.warm_step_seconds / 3600.0;
                ((elapsed_hours / f64::from(ramp_hours)) as f32).min(1.0)
            } else {
                1.0
            };
            collect_step_bcs(
                area,
                bc,
                &mut flow_stages,
                0.0,
                Some(weight),
                &mut stage_bcs,
                &mut flux_bcs,
                &mut nd_bcs,
            )?;
            let step_in = DwVramStepInput {
                dt: setup.warm_step_seconds,
                theta: setup.step.theta,
                stage_tolerance: setup.step.stage_tolerance,
                volume_tolerance: setup.step.volume_tolerance,
                max_iterations: setup.step.max_iterations,
                stage_faces: &stage_bcs,
                flux_faces: &flux_bcs,
                normal_depth_faces: &nd_bcs,
                source_rates: None,
            };
            let step_out = session
                .step(&step_in)
                .map_err(|e| format!("{:?} warmup step {step}: {e}", area.name))?;
            last_diag = iteration_from_vram(&step_out);
        }

        if warm_steps > 0 {
            session
                .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                .map_err(|e| format!("{:?} post-warmup readback: {e}", area.name))?;
        }
        forcing.update(&state.stage, 0.0, 1.0)?;
        output.iterations.push(last_diag);
        volume.initial_storage = storage_of(area, &state.stage);
        record_summary_snapshot(
            area,
            &forcing,
            &state,
            last_diag,
            &mut output,
            &mut velocity_envelope_started,
            0,
        );

        let mut time: i64 = 0;
        let mut step_seconds = Vec::with_capacity(times.len());
        let mut computation_times = vec![self.start];
        let mut state_fresh_at_time: i64 = 0;

        for &output_time in &times {
            let target = output_time - self.start;
            while time < target {
                let step = base.min(target - time);
                let next = time + step;

                let has_sources = if let Some(rain) = &self.precipitation {
                    rain.step_depth_ft(0, time as f64, next as f64, &mut sources)?;
                    if let Some(l) = &mut loss {
                        l.route_trial(step as f64, &mut sources)?;
                    }
                    for (rate, cell) in sources.iter_mut().zip(&mesh.cells) {
                        *rate = (*rate / step as f64) * f64::from(cell.surface_area);
                    }
                    true
                } else {
                    false
                };

                collect_step_bcs(
                    area,
                    bc,
                    &mut flow_stages,
                    next as f64,
                    None,
                    &mut stage_bcs,
                    &mut flux_bcs,
                    &mut nd_bcs,
                )?;

                let step_in = DwVramStepInput {
                    dt: step as f64,
                    theta: setup.step.theta,
                    stage_tolerance: setup.step.stage_tolerance,
                    volume_tolerance: setup.step.volume_tolerance,
                    max_iterations: setup.step.max_iterations,
                    stage_faces: &stage_bcs,
                    flux_faces: &flux_bcs,
                    normal_depth_faces: &nd_bcs,
                    source_rates: has_sources.then_some(sources.as_slice()),
                };
                let step_out = session
                    .step(&step_in)
                    .map_err(|e| format!("{:?} at t={next} s: {e}", area.name))?;

                if let Some(l) = &mut loss {
                    l.accept_trial();
                }
                if has_sources {
                    volume.source_volume += sources.iter().sum::<f64>() * step as f64;
                }
                // Tally prescribed Flow BC inflow volume directly on CPU (O(num_flow_lines), zero readback).
                for line in bc {
                    if let BoundaryKind::Flow { series, .. } = &line.kind {
                        let vol_out = -series.at(next as f64) * step as f64;
                        if vol_out > 0.0 {
                            volume.flux_out += vol_out;
                        } else {
                            volume.flux_in -= vol_out;
                        }
                    }
                }

                last_diag = iteration_from_vram(&step_out);
                output.iterations.push(last_diag);
                if let Some(summary) = &mut output.summary
                    && let Ok(cell) = usize::try_from(last_diag.correction.1)
                {
                    summary.last_iteration[cell] += 1;
                    if last_diag.status < 0 {
                        summary.cumulative_iteration[cell] += 1;
                    }
                }

                time = next;
                last_step_seconds = step as f64;
                computation_times.push(self.start + time);

                let need_first_main = output.iterations.len() == 2;
                let need_hydro = time < target && hydrograph_due(time);
                if need_first_main || need_hydro {
                    session
                        .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                        .map_err(|e| format!("{:?} readback at t={time} s: {e}", area.name))?;
                    state_fresh_at_time = time;
                    forcing.update_with_ramp(
                        &state.stage,
                        time as f64,
                        1.0,
                        None,
                        setup.step.theta * last_step_seconds,
                    )?;
                    forcing.accept_flow_stages();
                    if need_first_main {
                        record_summary_snapshot(
                            area,
                            &forcing,
                            &state,
                            last_diag,
                            &mut output,
                            &mut velocity_envelope_started,
                            time,
                        );
                    }
                    if need_hydro {
                        record_output_row(
                            area,
                            &forcing,
                            &state,
                            loss.as_ref(),
                            last_step_seconds,
                            &mut output,
                            false,
                            true,
                        );
                    }
                }
            }

            // Output interval reached: read back from VRAM once (unless already fresh at this time).
            if state_fresh_at_time != time {
                session
                    .read_state(Some(&mut state.stage), Some(&mut state.discharge))
                    .map_err(|e| format!("{:?} readback at t={time} s: {e}", area.name))?;
                state_fresh_at_time = time;
                if time > 0 {
                    forcing.update_with_ramp(
                        &state.stage,
                        time as f64,
                        1.0,
                        None,
                        setup.step.theta * last_step_seconds,
                    )?;
                    forcing.accept_flow_stages();
                    record_summary_snapshot(
                        area,
                        &forcing,
                        &state,
                        last_diag,
                        &mut output,
                        &mut velocity_envelope_started,
                        time,
                    );
                }
            }
            record_output_row(
                area,
                &forcing,
                &state,
                loss.as_ref(),
                last_step_seconds,
                &mut output,
                true,
                hydrograph_due(time),
            );
            step_seconds.push(last_step_seconds as f32);
        }

        let end_storage = storage_of(area, &state.stage);
        output.volume_accounting = volume.finish(end_storage);
        output.split_volume = [
            volume.flux_in,
            volume.flux_out,
            volume.internal_inflow,
            volume.internal_outflow,
        ]
        .map(|v| (v / VolumeTally::FT3_PER_ACRE_FOOT) as f32);
        output.external_volume = [
            volume.initial_storage,
            end_storage,
            volume.flux_in,
            volume.flux_out,
        ];

        Ok(Some(Output {
            times,
            computation_times,
            step_seconds,
            storage_connection: Vec::new(),
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            pool_results: None,
            areas: vec![output],
        }))
    }
}

fn storage_of(area: &FlowArea, stage: &[f64]) -> f64 {
    stage
        .iter()
        .enumerate()
        .map(|(cell, &z)| {
            crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(area.mesh.cells[cell].surface_area),
                z,
            )
            .0
        })
        .sum()
}

fn record_summary_snapshot(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    diagnostic: AreaIteration,
    output: &mut AreaOutput,
    velocity_envelope_started: &mut [bool],
    elapsed_seconds: i64,
) {
    let initial = elapsed_seconds == 0;
    let starting = usize::from(!initial);
    let Some(summary) = &mut output.summary else {
        return;
    };
    let mesh = &area.mesh;
    if summary.starting_stage[starting].is_empty() {
        let stages = &mut summary.starting_stage[starting];
        stages.extend(state.stage.iter().map(|&z| z as f32));
        stages.resize(mesh.cells.len(), 0.0);
        let velocities = &mut summary.starting_velocity[starting];
        velocities.reserve(mesh.faces.len());
        for (face, geom) in mesh.faces.iter().enumerate() {
            velocities.push(forcing.output_velocity(
                face,
                state.discharge[face],
                &state.stage,
                initial,
            ));
            if let Some((cell, _)) = mesh.boundary_cell(face) {
                let [a, b] = geom.cells;
                let ghost = if a == cell { b } else { a };
                stages[ghost] = forcing.ghost_stage_at_face(face, state.stage[cell]) as f32;
            }
        }
    }
    let first_main_step = output.iterations.len() == 2;
    let days = ((elapsed_seconds as f64 / 3600.0) as f32) / 24.0;
    if initial {
        summary.minimum_velocity.fill(Extremum {
            value: f64::from(3.4e38_f32),
            days,
        });
    }
    for (cell, &stage) in state.stage.iter().enumerate() {
        let value = f64::from(stage as f32);
        if initial || value > summary.maximum_stage[cell].value {
            summary.maximum_stage[cell] = Extremum { value, days };
        }
        if !initial && (first_main_step || value < summary.minimum_stage[cell].value) {
            summary.minimum_stage[cell] = Extremum { value, days };
        }
    }
    for (face, started) in velocity_envelope_started
        .iter_mut()
        .enumerate()
        .take(mesh.faces.len())
    {
        let velocity = forcing.output_velocity(face, state.discharge[face], &state.stage, initial);
        let value = f64::from(velocity);
        if !initial && value != 0.0 {
            if *started {
                if value.abs() > summary.maximum_velocity[face].value.abs() {
                    summary.maximum_velocity[face] = Extremum { value, days };
                }
            } else {
                *started = true;
            }
        }
        if !initial
            && diagnostic.correction.1 >= 0
            && value.abs() < summary.minimum_velocity[face].value.abs()
        {
            summary.minimum_velocity[face] = Extremum { value, days };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_output_row(
    area: &FlowArea,
    forcing: &FaceForcing<'_>,
    state: &Step,
    loss: Option<&crate::infiltration::LossState<'_>>,
    last_step_seconds: f64,
    output: &mut AreaOutput,
    base: bool,
    dss: bool,
) {
    let mesh = &area.mesh;
    let start = output.water_surface.len();
    let initial = start == 0;
    for (index, line) in output.boundaries.iter_mut().enumerate() {
        let (stage, samples) =
            forcing.boundary_output(index, &state.stage, &state.discharge, initial);
        let flow = samples.iter().map(|row| row[1]).sum::<f32>();
        for block in [
            base.then_some(&mut line.base),
            dss.then_some(&mut line.hydrograph),
        ]
        .into_iter()
        .flatten()
        {
            block.total.push([stage, flow]);
            block.stages.extend(samples.iter().map(|row| row[0]));
            block.flows.extend(samples.iter().map(|row| row[1]));
        }
    }
    if base {
        output
            .water_surface
            .extend(state.stage.iter().map(|&z| z as f32));
        output.water_surface.resize(start + mesh.cells.len(), 0.0);
        if let Some(loss) = loss {
            output
                .cumulative_infiltration_inches
                .extend(loss.cumulative_depth_ft().map(|d| (12.0 * d) as f32));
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
                forcing.ghost_stage_at_face(face, state.stage[cell]) as f32;
        }
        let velocity = forcing.output_velocity(face, state.discharge[face], &state.stage, initial);
        if base {
            output.face_velocity.push(velocity);
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    let mut vol = 0.0;
    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &stage) in state.stage.iter().enumerate() {
        let geom = &mesh.cells[cell];
        if stage > f64::from(geom.minimum_elevation) {
            if stage > maximum.0 {
                maximum = (stage, cell as i32);
            }
            if stage < minimum.0 {
                minimum = (stage, cell as i32);
            }
            vol += crate::htab::cell_storage(
                area.tables.cell_volume.curve(cell),
                f64::from(geom.surface_area),
                stage,
            )
            .0;
        }
    }
    if maximum.1 < 0 {
        let lowest = state.stage.iter().copied().reduce(f64::min).unwrap_or(0.0);
        maximum.0 = lowest;
        minimum.0 = lowest;
    }
    let computation = AreaComputation {
        step_seconds: last_step_seconds as f32,
        volume_acre_feet: vol as f32 / 43560.0,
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
