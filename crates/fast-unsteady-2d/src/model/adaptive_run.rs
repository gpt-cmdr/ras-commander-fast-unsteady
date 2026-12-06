//! Native 7.0.2 Courant stepping for 2D-only diffusion-wave plans.
//!
//! The rules are in docs/2d-rain-adaptive.md ("Courant stepping rules"). Steps run on the integer
//! tick clock of [`NativeStepController`]; the written clock is native's running sum of hour
//! steps, with the exact end time on the last row. A step that crosses a hydrograph instant
//! records the states on both sides in the DSS Adaptive Hydrograph Output block; the fixed DSS
//! Hydrograph Output row takes a step end's row within the snap distance and otherwise
//! interpolates the boundary series between them, with the nearer row's diagnostics. DSS Profile
//! Output follows the same row rule on the instantaneous-profile instants.

use super::{AreaOutput, AreaRun, Model, worker_pool};
use crate::adaptive::NativeStepController;
use crate::dw::StepControls;
use fast_unsteady_bundle::ruleset::RuleSet;
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::{Instant, axis};
use fast_unsteady_results::twod::AreaComputation;

/// Courant number of one accepted step: value, 1-based area pointer (0: none), face (-1: none).
pub type StepCourant = (f32, i32, i32);

#[derive(Debug)]
pub struct CourantOutput {
    /// Base-output instants (on the step grid) with their computation rows and steps.
    pub base_times: Vec<Instant>,
    pub base_rows: Vec<usize>,
    pub base_steps: Vec<f32>,
    /// Computation rows: elapsed seconds (for stamps), days as native writes them, Courant.
    pub computation_seconds: Vec<f64>,
    pub computation_days: Vec<f64>,
    pub courant: Vec<StepCourant>,
    /// Fixed hydrograph instants and the computation row whose diagnostics each takes.
    pub hydrograph_times: Vec<Instant>,
    pub hydrograph_rows: Vec<usize>,
    /// Adaptive hydrograph rows: computation row, elapsed seconds, days, step.
    pub adaptive_rows: Vec<usize>,
    pub adaptive_seconds: Vec<f64>,
    pub adaptive_days: Vec<f64>,
    pub adaptive_steps: Vec<f32>,
    /// DSS Profile Output rows: elapsed seconds, days, step. The same rule as the adaptive rows,
    /// on the instantaneous-profile instants.
    pub profile_seconds: Vec<f64>,
    pub profile_days: Vec<f64>,
    pub profile_steps: Vec<f32>,
    /// Per area: the summary face Courant record (value, then time in days) under native's
    /// update rule.
    pub face_courant: Vec<(Vec<f32>, Vec<f32>)>,
    pub areas: Vec<AreaOutput>,
}

impl Model {
    /// Run a 2D-only plan with native Courant stepping.
    pub fn run_native_courant(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
        profile_interval: i64,
    ) -> Result<CourantOutput, String> {
        let settings = self
            .native_courant
            .ok_or("the plan does not select Courant stepping")?;
        if !self.mesh_links.is_empty() || self.pool_connection.is_some() {
            return Err(
                "Courant stepping is qualified for 2D-only plans without connections".into(),
            );
        }
        // HEC-RAS 6.6 reports, and limits, half the 7.0 face Courant number (Chippewa: 1.663
        // against 3.325 on the same 75 s first step).
        let courant_scale = match self.ruleset {
            RuleSet::Hecras66 => 0.5,
            RuleSet::Hecras70 => 1.0,
        };
        let mut clock =
            NativeStepController::new(settings, self.base_step_seconds, self.output_seconds)?;
        let span = self.end - self.start;
        let end_ticks = clock
            .ticks(span)
            .ok_or("the simulation window is off the Courant step grid")?;
        if hydrograph_seconds <= 0 || span % hydrograph_seconds != 0 {
            return Err("the hydrograph interval must divide the simulation window".into());
        }
        if profile_interval <= 0 || span % profile_interval != 0 {
            return Err(
                "the instantaneous profile interval must divide the simulation window".into(),
            );
        }
        let times = axis(self.start, self.end, self.output_seconds)?;
        let base_ticks = times
            .iter()
            .map(|&t| clock.ticks(t - self.start))
            .collect::<Option<Vec<_>>>()
            .ok_or("base output instants are off the Courant step grid")?;
        let instants: Vec<i64> = (0..=span / hydrograph_seconds)
            .map(|k| k * hydrograph_seconds)
            .collect();
        let profile_instants: Vec<i64> = (0..=span / profile_interval)
            .map(|k| k * profile_interval)
            .collect();

        let workers = worker_pool(1)?;
        let mut runs = Vec::with_capacity(self.geometry.areas.len());
        for i in 0..self.geometry.areas.len() {
            // Native caps the warmup step at the starting step; the first computation row keeps
            // the warmup step.
            let warm_step = self.areas[i].warm_step_seconds.min(clock.next_seconds());
            runs.push(self.start_area_with_warm_step(
                i,
                times.len(),
                make_solver(),
                true,
                workers.clone(),
                None,
                warm_step,
            )?);
        }
        let mut out = CourantOutput {
            base_times: Vec::with_capacity(times.len()),
            base_rows: Vec::with_capacity(times.len()),
            base_steps: Vec::with_capacity(times.len()),
            computation_seconds: vec![0.0],
            computation_days: vec![-0.0],
            courant: vec![(0.0, 0, -1)],
            hydrograph_times: Vec::with_capacity(instants.len()),
            hydrograph_rows: Vec::with_capacity(instants.len()),
            adaptive_rows: Vec::new(),
            adaptive_seconds: Vec::new(),
            adaptive_days: Vec::new(),
            adaptive_steps: Vec::new(),
            profile_seconds: Vec::new(),
            profile_days: Vec::new(),
            profile_steps: Vec::new(),
            face_courant: runs
                .iter()
                .map(|run| {
                    let faces = run.geometry.mesh.faces.len();
                    (vec![0.0; faces], vec![0.0; faces])
                })
                .collect(),
            areas: Vec::new(),
        };
        let mut area_courant = vec![(0.0_f32, 0_i32); runs.len()];
        let mut ticks = 0_i64;
        let mut hours = 0.0_f64;
        let mut row = 0_usize;
        // The accepted step for the top-level step columns (the starting step at time zero).
        let mut accepted_step = clock.next_seconds() as f32;
        let mut next_instant = 0_usize;
        let mut next_profile = 0_usize;

        // Time zero: base, adaptive and fixed hydrograph rows share the initial state.
        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
            record_adaptive(run, courant);
            copy_adaptive_to_fixed(run, 0);
        }
        push_adaptive_row(&mut out, 0, 0.0, -0.0, clock.next_seconds() as f32);
        push_profile_row(&mut out, 0.0, -0.0, clock.next_seconds() as f32);
        out.hydrograph_times.push(self.start);
        out.hydrograph_rows.push(0);
        next_instant += 1;
        next_profile += 1;

        for (&output_time, &target) in times.iter().zip(&base_ticks) {
            while ticks < target {
                let step_ticks = clock.next_ticks();
                let next = ticks + step_ticks;
                if next > target {
                    return Err("a Courant step crosses a base-output instant".into());
                }
                let next_hours = if next == end_ticks {
                    span as f64 / 3600.0
                } else {
                    hours + clock.next_hours()
                };
                // The last step closes the window: its length is what remains of the clock.
                let step_seconds = if next == end_ticks {
                    (next_hours - hours) * 3600.0
                } else {
                    clock.next_seconds()
                };
                let t0 = hours * 3600.0;
                let t1 = next_hours * 3600.0;
                let (inside, on_end) = instants_in_step(&clock, &instants, &mut next_instant, next);
                let (profile_inside, profile_on_end) =
                    instants_in_step(&clock, &profile_instants, &mut next_profile, next);
                // Native keeps the adaptive row at the step start for an instant inside the step,
                // except one more than the snap distance past the start and close to the end.
                let skips_start = |instant: &i64| {
                    let at = *instant as f64;
                    at - t0 > HYDROGRAPH_SNAP_SECONDS && t1 - at <= ADAPTIVE_START_SKIP_SECONDS
                };
                if inside.iter().any(|instant| !skips_start(instant)) {
                    for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                        record_adaptive(run, courant);
                    }
                    push_adaptive_row(&mut out, row, t0, hours / 24.0, accepted_step);
                }
                if profile_inside.iter().any(|instant| !skips_start(instant)) {
                    push_profile_row(&mut out, t0, hours / 24.0, accepted_step);
                }

                let mut accepted = Vec::with_capacity(runs.len());
                let mut step_courant: StepCourant = (0.0, 0, -1);
                for (i, area) in runs.iter_mut().enumerate() {
                    if let Some(rain) = &self.precipitation {
                        area.rain_sources(rain, i, hours, next_hours, step_seconds)?;
                        for (rate, cell) in area.sources.iter_mut().zip(&area.geometry.mesh.cells) {
                            if !rate.is_finite() || *rate < 0.0 {
                                return Err("rainfall requires finite nonnegative rates".into());
                            }
                            *rate *= f64::from(cell.surface_area);
                        }
                    }
                    let state = area.advance(t1, step_seconds, None, &[])?;
                    // Native updates the summary record when the binary32 Courant number
                    // exceeds the stored time of the record in days (not the stored value), in
                    // 6.6 and 7.x alike.
                    let day = (next_hours as f32) / 24.0;
                    let (values, days) = &mut out.face_courant[i];
                    let corrections = self.corrections;
                    let (value, face) = area.forcing.visit_face_courants(
                        step_seconds,
                        &state.discharge,
                        courant_scale,
                        |face, courant| {
                            crate::corrections::update_face_courant(
                                &mut values[face],
                                &mut days[face],
                                courant as f32,
                                day,
                                corrections,
                            );
                        },
                    );
                    area_courant[i] = (value as f32, face.map_or(0, |f| f as i32));
                    if let Some(face) = face
                        && (value as f32 > step_courant.0 || step_courant.2 < 0)
                    {
                        step_courant = (value as f32, i as i32 + 1, face as i32);
                    }
                    accepted.push(state);
                }
                clock.accept(next, f64::from(step_courant.0));
                for (run, state) in runs.iter_mut().zip(accepted) {
                    run.volume.accept(
                        &run.forcing,
                        &run.state,
                        &state,
                        &run.sources,
                        t1,
                        StepControls {
                            seconds: step_seconds,
                            ..run.controls
                        },
                    );
                    run.state = state;
                    run.last_step_seconds = step_seconds;
                    if let Some(depths) = &mut run.rain {
                        for (total, step) in depths.total.iter_mut().zip(&depths.step) {
                            *total += step;
                        }
                    }
                    if let Some(loss) = &mut run.loss {
                        loss.accept_trial();
                    }
                    run.forcing.accept_flow_stages();
                    run.output.iterations.push(run.engine.diagnostics());
                    run.record_summary_seconds(t1);
                }
                ticks = next;
                hours = next_hours;
                accepted_step = step_seconds as f32;
                row += 1;
                out.computation_seconds.push(t1);
                out.computation_days.push(hours / 24.0);
                out.courant.push(step_courant);

                if !inside.is_empty() || on_end.is_some() {
                    for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                        record_adaptive(run, courant);
                    }
                    push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                }
                if !profile_inside.is_empty() || profile_on_end.is_some() {
                    push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                }
                let span_seconds = t1 - t0;
                for &instant in &inside {
                    let at = instant as f64;
                    // Native takes the row of a step end within the snap distance (the earlier
                    // end first) and interpolates only between more distant ends.
                    let source_row = if at - t0 <= HYDROGRAPH_SNAP_SECONDS {
                        for run in &mut runs {
                            copy_adaptive_to_fixed(run, 1);
                        }
                        row - 1
                    } else if t1 - at <= HYDROGRAPH_SNAP_SECONDS {
                        for run in &mut runs {
                            copy_adaptive_to_fixed(run, 0);
                        }
                        row
                    } else {
                        let weight = (at - t0) / span_seconds;
                        for run in &mut runs {
                            interpolate_adaptive_to_fixed(run, weight);
                        }
                        // Diagnostics come from the nearer of the two computation rows.
                        if weight < 0.5 { row - 1 } else { row }
                    };
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(source_row);
                }
                if let Some(instant) = on_end {
                    for run in &mut runs {
                        copy_adaptive_to_fixed(run, 0);
                    }
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(row);
                }
            }
            for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                run.record(true, false);
                if let Some(last) = run.output.computations.last_mut() {
                    last.courant = Some(courant);
                }
            }
            out.base_times.push(output_time);
            out.base_rows.push(row);
            out.base_steps.push(accepted_step);
        }
        out.areas = runs
            .into_iter()
            .map(|mut a| {
                a.output.volume_accounting = a.volume.finish(a.storage());
                a.output
            })
            .collect();
        Ok(out)
    }
}

/// The instants from `instants[*next..]` strictly inside the step ending at tick `end`, and one
/// on its end; advances `next` past them.
fn instants_in_step(
    clock: &NativeStepController,
    instants: &[i64],
    next: &mut usize,
    end: i64,
) -> (Vec<i64>, Option<i64>) {
    let mut inside = Vec::new();
    while let Some(&instant) = instants.get(*next) {
        match clock.position(instant) {
            (floor, true) if floor == end => {
                *next += 1;
                return (inside, Some(instant));
            }
            (floor, _) if floor < end => {
                inside.push(instant);
                *next += 1;
            }
            _ => break,
        }
    }
    (inside, None)
}

fn push_profile_row(out: &mut CourantOutput, seconds: f64, days: f64, step: f32) {
    out.profile_seconds.push(seconds);
    out.profile_days.push(days);
    out.profile_steps.push(step);
}

fn push_adaptive_row(out: &mut CourantOutput, row: usize, seconds: f64, days: f64, step: f32) {
    out.adaptive_rows.push(row);
    out.adaptive_seconds.push(seconds);
    out.adaptive_days.push(days);
    out.adaptive_steps.push(step);
}

/// Record the current state as a DSS Adaptive Hydrograph Output row.
fn record_adaptive(run: &mut AreaRun<'_>, courant: (f32, i32)) {
    run.record(false, true);
    let mut computation = run
        .output
        .hydrograph_computations
        .pop()
        .expect("record pushed a hydrograph row");
    computation.courant = Some(courant);
    run.output.adaptive_computations.push(computation);
    for line in &mut run.output.boundaries {
        let faces = line.face_ids.len();
        let total = line
            .hydrograph
            .total
            .pop()
            .expect("record pushed a boundary row");
        let at = line.hydrograph.stages.len() - faces;
        let stages = line.hydrograph.stages.split_off(at);
        let flows = line.hydrograph.flows.split_off(at);
        line.adaptive.total.push(total);
        line.adaptive.stages.extend(stages);
        line.adaptive.flows.extend(flows);
    }
}

/// How far (seconds) a fixed hydrograph instant may lie from a computation step end and still
/// take that step's row unchanged: 0.002 hours. Native HEC-RAS 7.0.2 Courant runs place the
/// threshold in [6.818, 8.182) s; see docs/2d-rain-adaptive.md.
const HYDROGRAPH_SNAP_SECONDS: f64 = 7.2;

/// An instant more than [`HYDROGRAPH_SNAP_SECONDS`] past a step start and at most this many
/// seconds before the step end gets no adaptive row at the step start: 0.0017 hours. Native
/// 7.0.2 places the threshold in [5.455, 6.818) s; see docs/2d-rain-adaptive.md.
const ADAPTIVE_START_SKIP_SECONDS: f64 = 6.12;

/// The fixed hydrograph row taken unchanged from an adaptive row: the last (`back` 0) or the
/// one before it (`back` 1).
fn copy_adaptive_to_fixed(run: &mut AreaRun<'_>, back: usize) {
    let rows = run.output.adaptive_computations.len();
    assert!(rows > back, "an adaptive row precedes the fixed row");
    let computation = run.output.adaptive_computations[rows - 1 - back];
    run.output.hydrograph_computations.push(computation);
    for line in &mut run.output.boundaries {
        let faces = line.face_ids.len();
        let total = line.adaptive.total[line.adaptive.total.len() - 1 - back];
        let end = line.adaptive.stages.len() - back * faces;
        let at = end - faces;
        line.hydrograph.total.push(total);
        line.hydrograph
            .stages
            .extend_from_slice(&line.adaptive.stages[at..end]);
        line.hydrograph
            .flows
            .extend_from_slice(&line.adaptive.flows[at..end]);
    }
}

/// The fixed hydrograph row inside a step: boundary series interpolated linearly between the
/// last two adaptive rows (double-precision weight, binary32 result), diagnostics of the nearer.
fn interpolate_adaptive_to_fixed(run: &mut AreaRun<'_>, weight: f64) {
    let lerp = |lo: f32, hi: f32| ((1.0 - weight) * f64::from(lo) + weight * f64::from(hi)) as f32;
    let rows = run.output.adaptive_computations.len();
    let computation: AreaComputation =
        run.output.adaptive_computations[if weight < 0.5 { rows - 2 } else { rows - 1 }];
    run.output.hydrograph_computations.push(computation);
    for line in &mut run.output.boundaries {
        let faces = line.face_ids.len();
        let rows = line.adaptive.total.len();
        let [lo, hi] = [line.adaptive.total[rows - 2], line.adaptive.total[rows - 1]];
        line.hydrograph
            .total
            .push([lerp(lo[0], hi[0]), lerp(lo[1], hi[1])]);
        let at = line.adaptive.stages.len() - faces;
        let between = |series: &[f32]| -> Vec<f32> {
            (0..faces)
                .map(|f| lerp(series[at - faces + f], series[at + f]))
                .collect()
        };
        let stages = between(&line.adaptive.stages);
        let flows = between(&line.adaptive.flows);
        line.hydrograph.stages.extend(stages);
        line.hydrograph.flows.extend(flows);
    }
}

impl Model {
    /// Assemble the native-layout result tree of a Courant-stepping run.
    pub fn courant_result_tree(
        &self,
        bundle: &fast_unsteady_bundle::Bundle,
        output: &CourantOutput,
    ) -> Result<fast_unsteady_results::ResultsTree, String> {
        use fast_unsteady_results::twod::{
            AreaIterations, AreaSeries, CourantAxes, DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH,
            add_area_summary, add_base_computations, add_block_computations, add_boundary_lines,
            add_coupled_run_summary, add_courant, add_cumulative_precipitation,
            add_face_courant_summary, add_iterations_at, courant_step_series,
        };
        let areas: Vec<_> = self
            .geometry
            .areas
            .iter()
            .zip(&output.areas)
            .map(|(area, result)| AreaSeries {
                name: &area.name,
                cell_count: result.cell_count,
                face_count: result.face_count,
                water_surface: &result.water_surface,
                face_velocity: &result.face_velocity,
            })
            .collect();
        let base_days: Vec<f64> = output
            .base_rows
            .iter()
            .map(|&row| output.computation_days[row])
            .collect();
        let axes = CourantAxes {
            start: self.start,
            base_times: &output.base_times,
            base_days: &base_days,
            base_steps: &output.base_steps,
            computation_seconds: &output.computation_seconds,
            computation_days: &output.computation_days,
            hydrograph_times: &output.hydrograph_times,
            adaptive_seconds: &output.adaptive_seconds,
            adaptive_days: &output.adaptive_days,
            adaptive_steps: &output.adaptive_steps,
            profile_seconds: &output.profile_seconds,
            profile_days: &output.profile_days,
            profile_steps: &output.profile_steps,
        };
        let mut tree = courant_step_series(&axes, &areas)?;
        for (index, (area, values)) in areas.iter().zip(&output.areas).enumerate() {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries)?;
            let summary = values
                .summary
                .as_ref()
                .ok_or("Courant result tree requires recorded summaries")?;
            add_area_summary(&mut tree, area.name, summary)?;
            add_block_computations(
                &mut tree,
                DSS_HYDROGRAPH,
                area.name,
                &values.hydrograph_computations,
            );
            add_block_computations(
                &mut tree,
                DSS_ADAPTIVE_HYDROGRAPH,
                area.name,
                &values.adaptive_computations,
            );
            let (courant, days) = &output.face_courant[index];
            add_face_courant_summary(&mut tree, area.name, courant, days)?;
            if !values.cumulative_precipitation_inches.is_empty() {
                add_cumulative_precipitation(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.cell_count,
                    &values.cumulative_precipitation_inches,
                )?;
            }
        }
        let cores = bundle
            .summary
            .plan_parameters
            .get("2D Cores (per mesh)")
            .and_then(|value| match value {
                fast_unsteady_bundle::hdf::Value::Ints(values) => values.iter().copied().max(),
                value => value.as_i64(),
            })
            .and_then(|cores| i32::try_from(cores).ok())
            .unwrap_or(1);
        let volume: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| (a.name, v.volume_accounting))
            .collect();
        let max_wsel_error = fast_unsteady_fd1d::placeholder::maximum_placeholder_wsel_error(
            bundle,
            output.computation_days.len().saturating_sub(1),
        )
        .map_err(|error| error.to_string())?
        .unwrap_or(0.0);
        add_coupled_run_summary(&mut tree, cores, &volume, None, max_wsel_error);
        let iterations: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| AreaIterations {
                name: a.name,
                steps: &v.iterations,
            })
            .collect();
        add_iterations_at(
            &mut tree,
            &iterations,
            &output.base_rows,
            &[
                (DSS_HYDROGRAPH, &output.hydrograph_rows),
                (DSS_ADAPTIVE_HYDROGRAPH, &output.adaptive_rows),
            ],
        )?;
        let last: Vec<_> = areas
            .iter()
            .zip(&output.areas)
            .map(|(a, v)| {
                let courant = v
                    .computations
                    .last()
                    .and_then(|c| c.courant)
                    .unwrap_or((0.0, 0));
                (a.name, courant)
            })
            .collect();
        add_courant(&mut tree, &last, &output.courant);
        Ok(tree)
    }
}
