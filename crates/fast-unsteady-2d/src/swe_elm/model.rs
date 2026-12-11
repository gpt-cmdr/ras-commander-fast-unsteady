//! Fixed-step SWE-ELM hydraulics and result export.

use super::boundary::Prescription;
use super::step::{StepControls, SweElm};
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::coupling::{PoolConnection, warmup_outflow_fraction};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::model::{AreaOutput, Model, Output};
use crate::telemetry::SweepTally;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::axis;
use fast_unsteady_results::twod::{
    AreaComputation, AreaIteration, AreaSummary, DssIntervals, Extremum, PoolResult, PoolVolume,
};
use fast_unsteady_results::{ResultsTree, VolumeAccounting};

const ACRE_FOOT: f64 = 43_560.0;

/// Run a fixed-step, unit-theta SWE-ELM area and write its native-layout result tree.
pub fn fixed_step_results(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
) -> Result<ResultsTree, String> {
    fixed_step_results_with_threads(bundle, make_solver, 1)
}

/// `fixed_step_results` with `threads` workers for the face, node and cell loops.
/// The result is the one-thread result bit for bit; the solvers keep their own
/// parity configuration.
pub fn fixed_step_results_with_threads(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
) -> Result<ResultsTree, String> {
    fixed_step_results_with_telemetry(bundle, make_solver, threads).map(|(tree, _)| tree)
}

/// `fixed_step_results_with_threads` with the observer-only sweep counters of the run.
pub fn fixed_step_results_with_telemetry(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
) -> Result<(ResultsTree, SweepTally), String> {
    let workers = match threads {
        0 => return Err("SWE-ELM worker count must be positive".into()),
        1 => None,
        n => Some(std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| format!("SWE-ELM worker pool: {e}"))?,
        )),
    };
    let model = Model::read_equation(bundle, "SWE-ELM")?;
    if model.pool_connection.is_none()
        && model
            .boundaries
            .iter()
            .flatten()
            .any(|line| matches!(line.kind, BoundaryKind::NormalDepth { .. }))
    {
        return Err("structure-free SWE-ELM requires flow or stage boundaries".into());
    }
    if model.pool_connection.is_some()
        && bundle
            .h5
            .compound_number("Geometry/Structures/Attributes", "Use Velocity into 2D")?
            != [0.0]
    {
        return Err("SWE-ELM connection momentum transfer is unsupported".into());
    }
    let intervals = DssIntervals::read(bundle, model.base_step_seconds)?;
    let (output, tally) = run_fixed_step(bundle, &model, &intervals, make_solver, workers)?;
    Ok((model.fixed_step_result_tree(bundle, &output)?, tally))
}

fn run_fixed_step(
    bundle: &Bundle,
    model: &Model,
    intervals: &DssIntervals,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> Result<(Output, SweepTally), String> {
    let parameters = &bundle.summary.plan_parameters;
    if model.geometry.areas.len() != 1
        || model.precipitation.is_some()
        || model.native_courant.is_some()
        || model.areas[0].step.theta != 1.0
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one unit-theta area with fixed steps, prescribed boundaries and standard convergence".into());
    }
    let area = &model.geometry.areas[0];
    let boundaries = &model.boundaries[0];
    let setup = &model.areas[0];
    let dt = model.base_step_seconds;
    let times = axis(model.start, model.end, model.output_seconds)?;
    let end = model.end - model.start;
    if end % model.output_seconds != 0 || end % intervals.hydrograph_seconds != 0 {
        return Err("SWE-ELM output intervals must divide the simulation span".into());
    }
    let mut engine = SweElm::new(
        &bundle.h5,
        area,
        boundaries,
        make_solver(false),
        make_solver(true),
    )?;
    engine.set_workers(workers);
    let mut output = AreaOutput::new(&area.mesh, boundaries, times.len(), true);
    let controls = StepControls {
        seconds: dt as f64,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    };
    let warm = StepControls {
        seconds: setup.warm_step_seconds,
        ..controls
    };
    let step_hours = (warm.seconds / 3600.0) as f32;
    let perimeter_faces = model
        .pool_connection
        .as_ref()
        .map_or(&[][..], |pool| pool.segment_faces.as_slice());
    let mut pool = model.pool_connection.as_ref().map(PoolConnection::start);
    let area_warmup = if pool.is_some() {
        (setup.warm_seconds as f64 / 3600.0 / f64::from(step_hours)) as usize
    } else {
        (setup.warm_seconds as f64 / warm.seconds).round() as usize
    };
    let steps = area_warmup + model.connection_warmup_steps;
    let ramp_hours = (setup.warm_seconds as f64 * setup.ramp_fraction / 3600.0) as f32;
    let mut diagnostic = AreaIteration::default();
    if steps == 0
        && let Some(pool) = &mut pool
    {
        pool.accepted = pool.initial_conditions(&engine.state().stage)?;
    }
    let mut connection_starting_profiles = None;
    for step in 1..=steps {
        // Coupled plans record the first connection warmup step in Starting Differences.
        let first_connection_warmup = step == area_warmup + 1 && model.connection_warmup_steps > 0;
        let prior_profile = first_connection_warmup
            .then(|| starting_profile(&engine.state().stage, &engine.state().normal_velocity));
        let weight = if ramp_hours > 0.0 {
            (step as f32 * step_hours / ramp_hours).min(1.0)
        } else {
            1.0
        };
        diagnostic = if let Some(pool) = &mut pool {
            let next = if step <= area_warmup {
                pool.initial_conditions(&engine.state().stage)?
            } else {
                pool.trial(
                    0.0,
                    warm.seconds,
                    &engine.state().stage,
                    warmup_outflow_fraction(steps - step, model.connection_warmup_steps),
                )?
            };
            let result =
                engine.step_coupled(0.0, Some(weight), warm, &next.face_flows, perimeter_faces)?;
            engine.record_connection_velocities(&next);
            pool.accepted = next;
            result.diagnostic
        } else {
            engine.step(0.0, Some(weight), warm)?.diagnostic
        };
        if let Some(prior) = prior_profile {
            let first = starting_profile(&engine.state().stage, engine.output_velocity());
            connection_starting_profiles = Some([prior, first]);
        }
    }

    let mut volume = VolumeTally {
        start: total_storage(area, &engine.state().stage),
        ..VolumeTally::default()
    };
    let mut velocity_started = vec![false; area.mesh.faces.len()];
    let mut storage_connection = Vec::new();
    let mut pool_results =
        model
            .pool_connection
            .as_ref()
            .zip(pool.as_ref())
            .map(|(geometry, pool)| {
                let initial = pool.result_sample();
                let extremes = [[initial.accepted_stage, 0.0]; 2];
                PoolResult {
                    geometry: geometry.output_geometry.clone(),
                    samples: vec![initial],
                    volume: PoolVolume {
                        storage_start: pool.storage_cubic_feet(),
                        ..Default::default()
                    },
                    extremes,
                }
            });
    for k in 0..=end / dt {
        let time = k * dt;
        if k > 0 {
            let result = if let Some((pool, output)) = pool.as_mut().zip(pool_results.as_mut()) {
                let next = pool
                    .trial(time as f64, dt as f64, &engine.state().stage, 1.0)
                    .map_err(|e| format!("SWE-ELM connection at t={time} s: {e}"))?;
                let result = engine
                    .step_coupled(
                        time as f64,
                        None,
                        controls,
                        &next.face_flows,
                        perimeter_faces,
                    )
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
                // Native books the float32 gate and weir totals.
                let transfer = next.sample.gate_cfs + next.sample.weir_cfs;
                volume.internal_inflow += f64::from(transfer) * dt as f64;
                output.volume.external_inflow += f64::from(next.sample.inflow_cfs) * dt as f64;
                engine.record_connection_velocities(&next);
                pool.accepted = next;
                let sample = pool.result_sample();
                let days = (time as f64 / 3600.0) as f32 / 24.0;
                if sample.accepted_stage > output.extremes[0][0] {
                    output.extremes[0] = [sample.accepted_stage, days];
                }
                if sample.accepted_stage < output.extremes[1][0] {
                    output.extremes[1] = [sample.accepted_stage, days];
                }
                output.samples.push(sample);
                result
            } else {
                engine
                    .step(time as f64, None, controls)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?
            };
            diagnostic = result.diagnostic;
            volume.accept(area, boundaries, &engine, time as f64, dt as f64);
        }
        output.iterations.push(diagnostic);
        record_summary(
            output.summary.as_mut().expect("requested area summary"),
            area,
            &engine,
            time,
            diagnostic,
            &mut velocity_started,
        );
        let base = time % model.output_seconds == 0;
        let dss = time % intervals.hydrograph_seconds == 0;
        if base && let Some(pool) = &pool {
            storage_connection.push(pool.accepted.sample);
        }
        if base || dss {
            let seconds = if k == 0 && steps > 0 {
                warm.seconds
            } else {
                dt as f64
            };
            record(
                &mut output,
                area,
                &engine,
                seconds as f32,
                base,
                dss,
                k == 0,
            );
        }
    }
    if let Some(
        [
            (first_stage, first_velocity),
            (second_stage, second_velocity),
        ],
    ) = connection_starting_profiles
    {
        let summary = output.summary.as_mut().expect("requested area summary");
        summary.starting_stage = [first_stage, second_stage];
        summary.starting_velocity = [first_velocity, second_velocity];
    }
    let end_storage = total_storage(area, &engine.state().stage);
    if let Some((result, pool)) = pool_results.as_mut().zip(pool.as_ref()) {
        result.volume.storage_end = pool.storage_cubic_feet();
        result.volume.boundary_inflow = volume.inflow;
        result.volume.boundary_outflow = volume.outflow;
        result.volume.mesh_start = volume.start;
        result.volume.mesh_end = end_storage;
    }
    output.volume_accounting = volume.finish(end_storage);
    Ok((
        Output {
            step_seconds: vec![dt as f32; times.len()],
            computation_times: (0..=end / dt).map(|k| model.start + k * dt).collect(),
            times,
            storage_connection,
            // SWE-ELM does not route two-mesh links.
            mesh_links: Vec::new(),
            mesh_link_steps: Vec::new(),
            pool_results,
            areas: vec![output],
        },
        engine.tally(),
    ))
}

fn record(
    output: &mut AreaOutput,
    area: &FlowArea,
    engine: &SweElm<'_>,
    step_seconds: f32,
    base: bool,
    dss: bool,
    initial: bool,
) {
    let stage = &engine.state().stage;
    let velocities = engine.output_velocity();
    let discharge = engine.output_discharge();
    for (line, (flow_stage, faces)) in output.boundaries.iter_mut().zip(engine.boundary_samples()) {
        let sample = |face: &super::boundary::PrescribedFace| {
            let outward = f64::from(face.outward_sign) * discharge[face.index];
            let flow = match face.prescription {
                Prescription::Flow(_) if initial => 0.0,
                Prescription::Flow(_) if outward == 0.0 => -0.0,
                Prescription::Flow(_) => -outward,
                Prescription::Stage if outward == 0.0 => 0.0,
                Prescription::Stage | Prescription::NormalDepth(_) => outward,
                Prescription::Connection(_) => {
                    unreachable!("connection faces are outside external lines")
                }
            };
            [face.output_elevation, flow as f32]
        };
        let samples: Vec<_> = faces.iter().map(sample).collect();
        let stage = if matches!(faces[0].prescription, Prescription::NormalDepth(_)) {
            normal_depth_line_stage(&samples)
        } else {
            flow_stage.unwrap_or(samples[0][0])
        };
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

    let mut maximum_velocity = (0.0, -1);
    for (face, &velocity) in velocities.iter().enumerate() {
        let velocity = velocity as f32;
        if base {
            output.face_velocity.push(velocity);
        }
        if maximum_velocity.1 < 0 || velocity.abs() > maximum_velocity.0 {
            maximum_velocity = (velocity.abs(), face as i32);
        }
    }
    if base {
        output.water_surface.extend(stage.iter().map(|&z| z as f32));
    }
    let mesh = &area.mesh;
    let mut volume = 0.0;
    let mut maximum = (f64::NEG_INFINITY, -1);
    let mut minimum = (f64::INFINITY, -1);
    for (cell, &z) in stage[..mesh.physical_cell_count].iter().enumerate() {
        if z > f64::from(mesh.cells[cell].minimum_elevation) {
            if z > maximum.0 {
                maximum = (z, cell as i32);
            }
            if z < minimum.0 {
                minimum = (z, cell as i32);
            }
            volume += cell_volume(area, cell, z);
        }
    }
    if maximum.1 < 0 {
        let lowest = stage[..mesh.physical_cell_count]
            .iter()
            .copied()
            .reduce(f64::min)
            .unwrap_or(0.0);
        maximum.0 = lowest;
        minimum.0 = lowest;
    }
    let computation = AreaComputation {
        step_seconds,
        volume_acre_feet: volume as f32 / ACRE_FOOT as f32,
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

fn normal_depth_line_stage(samples: &[[f32; 2]]) -> f32 {
    // The native writer widens each stored face ordinate before weighting by
    // absolute discharge and uses the lowest face stage below the flow cutoff.
    let mut flow = 0.0;
    let mut weighted_stage = 0.0;
    for &[stage, discharge] in samples {
        let weight = f64::from(discharge.abs());
        flow += weight;
        weighted_stage += f64::from(stage) * weight;
    }
    if flow > f64::from(1e-5_f32) {
        (weighted_stage / flow) as f32
    } else {
        // Assumption: this negligible-flow branch is not yet checked against a HEC-RAS result.
        samples
            .iter()
            .map(|row| row[0])
            .fold(f32::INFINITY, f32::min)
    }
}

fn starting_profile(stage: &[f64], velocity: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let stage = stage.iter().map(|&z| z as f32).collect();
    let velocity = velocity.iter().map(|&v| v as f32).collect();
    (stage, velocity)
}

fn record_summary(
    summary: &mut AreaSummary,
    area: &FlowArea,
    engine: &SweElm<'_>,
    elapsed: i64,
    diagnostic: AreaIteration,
    velocity_started: &mut [bool],
) {
    let initial = elapsed == 0;
    let starting = if initial {
        Some(0)
    } else {
        summary.starting_stage[1].is_empty().then_some(1)
    };
    let days = ((elapsed as f64 / 3600.0) as f32) / 24.0;
    let stages = &engine.state().stage;
    let velocities = engine.output_velocity();
    if let Some(index) = starting {
        let (stage, velocity) = starting_profile(stages, velocities);
        summary.starting_stage[index] = stage;
        summary.starting_velocity[index] = velocity;
    }
    for (cell, (&z, geometry)) in stages
        .iter()
        .zip(&area.mesh.cells)
        .take(area.mesh.physical_cell_count)
        .enumerate()
    {
        let value = f64::from(z as f32);
        if initial || value > summary.maximum_stage[cell].value {
            summary.maximum_stage[cell] = Extremum { value, days };
        }
        if !initial && (starting.is_some() || value < summary.minimum_stage[cell].value) {
            summary.minimum_stage[cell] = Extremum { value, days };
        }
        if !initial {
            let previous =
                engine.outer_reference_stage()[cell].max(f64::from(geometry.minimum_elevation));
            let value = (z - previous).abs();
            if value > summary.maximum_error[cell].value {
                summary.maximum_error[cell] = Extremum { value, days };
            }
        }
    }
    for (face, (&v, started)) in velocities.iter().zip(velocity_started).enumerate() {
        let value = f64::from(v as f32);
        if !initial && value != 0.0 {
            if *started && value.abs() > summary.maximum_velocity[face].value.abs() {
                summary.maximum_velocity[face] = Extremum { value, days };
            }
            *started = true;
        }
        if !initial
            && (starting.is_some() || value.abs() < summary.minimum_velocity[face].value.abs())
        {
            summary.minimum_velocity[face] = Extremum { value, days };
        }
    }
    if !initial && let Ok(cell) = usize::try_from(diagnostic.correction.1) {
        summary.last_iteration[cell] += 1;
        if diagnostic.status < 0 {
            summary.cumulative_iteration[cell] += 1;
        }
    }
}

fn cell_volume(area: &FlowArea, cell: usize, stage: f64) -> f64 {
    cell_storage(
        area.tables.cell_volume.curve(cell),
        f64::from(area.mesh.cells[cell].surface_area),
        stage,
    )
    .0
}

fn total_storage(area: &FlowArea, stages: &[f64]) -> f64 {
    stages[..area.mesh.physical_cell_count]
        .iter()
        .enumerate()
        .map(|(cell, &stage)| cell_volume(area, cell, stage))
        .sum()
}

#[derive(Default)]
struct VolumeTally {
    start: f64,
    inflow: f64,
    internal_inflow: f64,
    outflow: f64,
}

impl VolumeTally {
    fn accept(
        &mut self,
        area: &FlowArea,
        boundaries: &[BoundaryLine],
        engine: &SweElm<'_>,
        time: f64,
        seconds: f64,
    ) {
        for line in boundaries {
            if let BoundaryKind::Flow { series, .. } = &line.kind {
                self.add(-series.at(time) * seconds);
            } else {
                for face in &line.faces {
                    let (_, sign) = area.mesh.boundary_cell(face.index).unwrap();
                    self.add(f64::from(sign) * engine.output_discharge()[face.index] * seconds);
                }
            }
        }
    }

    fn add(&mut self, outward: f64) {
        if outward > 0.0 {
            self.outflow += outward;
        } else {
            self.inflow -= outward;
        }
    }

    fn finish(self, end: f64) -> VolumeAccounting {
        let inflow = self.inflow + self.internal_inflow;
        let error = (end - self.start) - (inflow - self.outflow);
        let available = self.start + inflow;
        VolumeAccounting {
            error: (error / ACRE_FOOT) as f32,
            error_percent: if available > 0.0 {
                ((error / available).abs() * 100.0) as f32
            } else {
                0.0
            },
            flux_in: (inflow / ACRE_FOOT) as f32,
            flux_out: (self.outflow / ACRE_FOOT) as f32,
            volume_start: (self.start / ACRE_FOOT) as f32,
            volume_end: (end / ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
}
