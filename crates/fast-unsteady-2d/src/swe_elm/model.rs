//! Fixed-step SWE-ELM hydraulics and result export.

use super::boundary::Prescription;
use super::step::{StepControls, SweElm};
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::coupling::{PoolConnection, warmup_outflow_fraction};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::model::{AreaOutput, Model, Output};
use crate::precipitation::{GriddedRain, RainState};
use crate::route::{has_gridded_rain, swe_rain_refusal};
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
    fixed_step_results_with_rain_option(bundle, make_solver, threads, false)
}

pub(crate) fn fixed_step_results_with_rain_option(
    bundle: &Bundle,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    threads: usize,
    allow_rain: bool,
) -> Result<ResultsTree, String> {
    if let Some(refusal) = swe_rain_refusal(has_gridded_rain(bundle)?, allow_rain) {
        return Err(format!("{}: {}", refusal.key, refusal.detail));
    }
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
    let intervals = preconditions(bundle, &model)?;
    let output = run_fixed_step(bundle, &model, &intervals, make_solver, workers)?;
    model.fixed_step_result_tree(bundle, &output)
}

/// Validate the fixed-step driver before the route is advertised or the solve starts.
pub(crate) fn preconditions(bundle: &Bundle, model: &Model) -> Result<DssIntervals, String> {
    let parameters = &bundle.summary.plan_parameters;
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
    if model.geometry.areas.len() != 1
        || model.native_courant.is_some()
        || model.areas[0].step.theta != 1.0
        || !matches!(parameters.get("2D Advanced Convergence"), Some(Value::Ints(a)) if a == &[0])
        || !matches!(parameters.get("2D Boundary Condition Volume Check"), Some(Value::Texts(a)) if a == &["False"])
    {
        return Err("SWE-ELM output requires one unit-theta area with fixed steps, prescribed boundaries and standard convergence".into());
    }
    if model.precipitation.is_some() {
        let structures = bundle.h5.shape("Geometry/Structures/Attributes")?;
        let storage = bundle.h5.shape("Geometry/Storage Areas/Attributes")?;
        if structures.and_then(|s| s.first().copied()).unwrap_or(0) != 0
            || storage.and_then(|s| s.first().copied()).unwrap_or(0) != 0
            || model.has_infiltration()
            || model.ruleset != fast_unsteady_bundle::ruleset::RuleSet::Hecras70
        {
            return Err("SWE-ELM gridded rainfall requires the 7.0 ruleset and a plan without structures, storage areas or infiltration".into());
        }
    }
    let intervals = DssIntervals::read(bundle, model.base_step_seconds)?;
    let span = model.end - model.start;
    if span % model.output_seconds != 0 || span % intervals.hydrograph_seconds != 0 {
        return Err("SWE-ELM output intervals must divide the simulation span".into());
    }
    if model.precipitation.is_some() && span % model.base_step_seconds != 0 {
        return Err(
            "SWE-ELM gridded rainfall requires whole fixed steps through the simulation end".into(),
        );
    }
    Ok(intervals)
}

pub(crate) fn fixed_step_controls(bundle: &Bundle, model: &Model) -> Result<StepControls, String> {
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
    let setup = &model.areas[0];
    Ok(StepControls {
        seconds: model.base_step_seconds as f64,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    })
}

fn run_fixed_step(
    bundle: &Bundle,
    model: &Model,
    intervals: &DssIntervals,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> Result<Output, String> {
    let area = &model.geometry.areas[0];
    let boundaries = &model.boundaries[0];
    let setup = &model.areas[0];
    let dt = model.base_step_seconds;
    let times = axis(model.start, model.end, model.output_seconds)?;
    let end = model.end - model.start;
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

    let mut rain = model
        .precipitation
        .as_ref()
        .map(|forcing| RainRun::new(area, forcing));
    let mut volume = VolumeTally {
        start: total_storage(area, &engine.state().stage),
        rain_area: rain.as_ref().map(|rain| rain.cell_areas.iter().sum()),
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
                // Native books the float32 gate and weir totals (p4a 286e390).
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
            } else if let Some(rain) = &mut rain {
                rain.sample(controls.seconds)
                    .map_err(|e| format!("SWE-ELM rainfall at t={time} s: {e}"))?;
                let result = engine
                    .step_with_rain(time as f64, controls, &rain.volumes)
                    .map_err(|e| format!("SWE-ELM at t={time} s: {e}"))?;
                volume.rain += rain.accept();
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
        if base {
            if let Some(pool) = &pool {
                storage_connection.push(pool.accepted.sample);
            }
            if let Some(rain) = &rain {
                rain.record(&mut output);
            }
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
    Ok(Output {
        step_seconds: vec![dt as f32; times.len()],
        computation_times: (0..=end / dt).map(|k| model.start + k * dt).collect(),
        times,
        storage_connection,
        // SWE-ELM does not route two-mesh links.
        mesh_links: Vec::new(),
        mesh_link_steps: Vec::new(),
        same_mesh_steps: Vec::new(),
        pool_results,
        areas: vec![output],
        calibration_regions: None,
    })
}

pub(crate) fn record(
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
        let stage = match faces[0].prescription {
            Prescription::NormalDepth(_) => normal_depth_line_stage(&samples),
            Prescription::Flow(_) => crate::forcing::flow_line_stage(&samples),
            _ => flow_stage.unwrap_or(samples[0][0]),
        };
        let flow = crate::forcing::line_total(samples.iter().map(|row| row[1]));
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
        volume_acre_feet: mesh.reported_acre_feet(volume),
        maximum_velocity,
        maximum_stage: (maximum.0 as f32, maximum.1),
        minimum_stage: (minimum.0 as f32, minimum.1),
        courant: None,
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

pub(crate) fn record_summary(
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

pub(crate) fn total_storage(area: &FlowArea, stages: &[f64]) -> f64 {
    stages[..area.mesh.physical_cell_count]
        .iter()
        .enumerate()
        .map(|(cell, &stage)| cell_volume(area, cell, stage))
        .sum()
}

/// Step depths and volumes share one source so the solve and accounting book the same water.
struct RainRun<'a> {
    forcing: &'a GriddedRain,
    state: RainState,
    hours: f64,
    cell_areas: Vec<f64>,
    depths: Vec<f64>,
    totals: Vec<f64>,
    volumes: Vec<f64>,
}

impl<'a> RainRun<'a> {
    fn new(area: &FlowArea, forcing: &'a GriddedRain) -> Self {
        let count = area.mesh.physical_cell_count;
        Self {
            forcing,
            state: forcing.state(0),
            hours: 0.0,
            cell_areas: area.mesh.cells[..count]
                .iter()
                .map(|cell| f64::from(cell.surface_area))
                .collect(),
            depths: vec![0.0; count],
            totals: vec![0.0; count],
            volumes: vec![0.0; count],
        }
    }

    fn sample(&mut self, seconds: f64) -> Result<(), String> {
        let end = self.hours + seconds / 3600.0;
        self.forcing.step_rates(
            0,
            &mut self.state,
            self.hours,
            end,
            seconds,
            &mut self.depths,
        )?;
        let span = (end - self.hours) * 3600.0;
        self.hours = end;
        for ((depth, volume), &area) in self
            .depths
            .iter_mut()
            .zip(&mut self.volumes)
            .zip(&self.cell_areas)
        {
            *depth *= span;
            *volume = *depth * area;
        }
        Ok(())
    }

    fn accept(&mut self) -> f64 {
        for (total, depth) in self.totals.iter_mut().zip(&self.depths) {
            *total += depth;
        }
        self.volumes.iter().sum()
    }

    fn record(&self, output: &mut AreaOutput) {
        let values = &mut output.cumulative_precipitation_inches;
        let end = values.len() + output.cell_count;
        values.extend(self.totals.iter().map(|&depth| depth as f32 * 12.0));
        values.resize(end, 0.0);
    }
}

#[derive(Default)]
pub(crate) struct VolumeTally {
    pub(crate) start: f64,
    pub(crate) inflow: f64,
    pub(crate) internal_inflow: f64,
    pub(crate) outflow: f64,
    rain: f64,
    rain_area: Option<f64>,
}

impl VolumeTally {
    pub(crate) fn accept(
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

    pub(crate) fn finish(self, end: f64) -> VolumeAccounting {
        let mut inflow = self.inflow + self.internal_inflow;
        let precipitation_excess = self.rain_area.map(|area| {
            inflow += self.rain;
            [
                (self.rain / ACRE_FOOT) as f32,
                if area > 0.0 {
                    (12.0 * self.rain / area) as f32
                } else {
                    0.0
                },
            ]
        });
        let error = (end - self.start) - (inflow - self.outflow);
        let available = self.start + inflow;
        VolumeAccounting {
            error: (error / ACRE_FOOT) as f32,
            error_percent: if available > 0.0 {
                ((error / available).abs() * 100.0) as f32
            } else {
                0.0
            },
            precipitation_excess,
            flux_in: (inflow / ACRE_FOOT) as f32,
            flux_out: (self.outflow / ACRE_FOOT) as f32,
            volume_start: (self.start / ACRE_FOOT) as f32,
            volume_end: (end / ACRE_FOOT) as f32,
            ..VolumeAccounting::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rainfall_requires_the_explicit_opt_in() {
        assert!(swe_rain_refusal(false, false).is_none());
        let refused = swe_rain_refusal(true, false).expect("gridded rain must refuse by default");
        assert_eq!(refused.key, crate::route::UNQUALIFIED_RAIN);
        assert!(swe_rain_refusal(true, true).is_none());
    }

    #[cfg(feature = "faer")]
    #[test]
    fn rainfall_wets_a_closed_cell_by_the_exact_source_volume() {
        use crate::htab::{FaceMemo, HydraulicTables, Tables};
        use crate::mesh::{Cell, Face, Mesh, OrientedFace};
        use fast_unsteady_h5::build::{attr_f32, i32_dataset};
        use fast_unsteady_h5::{File, write_new};

        let mut cells = vec![Cell {
            center: [5.0, 5.0],
            minimum_elevation: 10.0,
            surface_area: 100.0,
            faces: 0..4,
        }];
        cells.extend((0..4).map(|_| Cell {
            center: [0.0, 0.0],
            minimum_elevation: 10.0,
            surface_area: 0.0,
            faces: 4..4,
        }));
        let faces = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
            .into_iter()
            .enumerate()
            .map(|(face, unit_normal)| Face {
                cells: [0, face + 1],
                points: [face, (face + 1) % 4],
                unit_normal,
                length: 10.0,
                minimum_elevation: 10.0,
            })
            .collect();
        let area = FlowArea {
            name: "Closed cell".into(),
            mesh: Mesh::with_edge_vectors(
                cells,
                faces,
                vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
                1,
                (0..4)
                    .map(|face| OrientedFace {
                        face,
                        orientation: 1,
                    })
                    .collect(),
            ),
            tables: HydraulicTables {
                cell_volume: Tables {
                    ranges: std::iter::once(0..2).collect(),
                    values: vec![[10.0, 0.0], [11.0, 100.0]],
                },
                face_area: Tables {
                    ranges: vec![0..0; 4],
                    values: Vec::new(),
                },
                face_memo: FaceMemo::default(),
            },
        };
        let dataset = |name: &str, shape: &[u64], values: &[i32]| {
            i32_dataset(
                &format!("Geometry/2D Flow Areas/{}/FacePoints {name}", area.name),
                shape,
                values,
                vec![],
            )
        };
        let image = File {
            group_attrs: vec![(
                "Plan Data/Plan Parameters".into(),
                vec![attr_f32("Gravity", 32.174)],
            )],
            datasets: vec![
                dataset(
                    "Face and Orientation Values",
                    &[8, 2],
                    &[3, -1, 0, 1, 0, -1, 1, 1, 1, -1, 2, 1, 2, -1, 3, 1],
                ),
                dataset(
                    "Face and Orientation Info",
                    &[4, 2],
                    &[0, 2, 2, 2, 4, 2, 6, 2],
                ),
                dataset(
                    "Cell Index Values",
                    &[12],
                    &[4, 0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 4],
                ),
                dataset("Cell Info", &[4, 2], &[0, 3, 3, 3, 6, 3, 9, 3]),
                dataset("Is Perimeter", &[4], &[1, 1, 1, 1]),
            ],
            ..File::default()
        };
        let path =
            std::env::temp_dir().join(format!("swe-rain-closed-cell-{}.hdf", std::process::id()));
        write_new(&image, &path).expect("write closed-cell HDF");
        let h5 = fast_unsteady_bundle::hdf::H5::open(&path).unwrap();
        let mut solver = SweElm::new(
            &h5,
            &area,
            &[],
            crate::dw::faer_solver(),
            crate::dw::faer_solver(),
        )
        .unwrap();
        let controls = StepControls {
            seconds: 20.0,
            stage_tolerance: 1e-8,
            volume_tolerance: 1e-8,
            maximum_sweeps: 5,
        };
        let mut tally = VolumeTally {
            rain_area: Some(100.0),
            ..VolumeTally::default()
        };
        assert_eq!(total_storage(&area, &solver.state().stage), 0.0);
        assert!(solver.step_with_rain(20.0, controls, &[-1.0]).is_err());
        for k in 1..=2 {
            solver
                .step_with_rain(f64::from(k) * 20.0, controls, &[50.0])
                .unwrap();
            tally.rain += 50.0;
            assert_eq!(total_storage(&area, &solver.state().stage), tally.rain);
        }
        let accounting = tally.finish(total_storage(&area, &solver.state().stage));
        assert_eq!(accounting.error, 0.0);
        assert_eq!(accounting.precipitation_excess.unwrap()[1], 12.0);
        drop(h5);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn precipitation_excess_is_booked_once_in_the_water_balance() {
        let volume = VolumeTally {
            start: ACRE_FOOT,
            inflow: ACRE_FOOT / 2.0,
            outflow: ACRE_FOOT / 4.0,
            rain: ACRE_FOOT / 8.0,
            rain_area: Some(ACRE_FOOT),
            ..VolumeTally::default()
        };
        let accounting = volume.finish(ACRE_FOOT * 1.375);
        assert_eq!(accounting.flux_in, 0.625);
        assert_eq!(accounting.error, 0.0);
        assert_eq!(accounting.error_percent, 0.0);
        assert_eq!(accounting.precipitation_excess, Some([0.125, 1.5]));
    }
}
