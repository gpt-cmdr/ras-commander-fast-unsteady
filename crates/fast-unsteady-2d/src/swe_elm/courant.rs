//! Courant-controlled stepping of a standalone SWE-ELM area.
//!
//! The step ladder, the tick clock and the output-row rules are the diffusion-wave ones
//! (`model::adaptive_run`, docs/2d-rain-adaptive.md): HEC-RAS 7.0.2 runs of Chippewa_2D p02 with
//! the SWE-ELM equation set take the same steps as the diffusion-wave runs of the same plan
//! (15 s ×6, 30 s ×5, then 60 s with Min/Max Courant 1.5/4; 15 s throughout with 0.45/1; two
//! halvings from 15 s with a Max Courant of 0.1). Only the hydraulic step and the face Courant
//! number belong to SWE-ELM: the number is the face velocity times the step over the face's
//! projected cell-center distance, the representative length of the pressure stencil.
//!
//! The form is the fixed-step SWE-ELM form with the Courant clock: one area, no connections and
//! no calibration regions. Rain may pass through a curve-number layer, and reference lines and
//! points follow the output rows of the face and cell series.

use super::model::{
    LineRules, RainRun, VolumeTally, first_step_theta, record, record_summary_at, total_storage,
    unconnected_warmup,
};
use super::step::{StepControls, SweElm};
use crate::adaptive::NativeStepController;
use crate::model::adaptive_run::{
    AdaptiveSchedule, BaseClock, CourantOutput, FixedSource, HYDROGRAPH_SNAP_SECONDS, StepCourant,
    clock_step, copy_adaptive_row_to_fixed, fixed_source, instants_in_step,
    interpolate_adaptive_rows_to_fixed, keep_written_rows, move_hydrograph_row_to_adaptive,
    output_instants, push_adaptive_row, push_profile_row, short_step_check, writes_start_row,
};
use crate::model::{AreaOutput, Model};
use crate::pieces::Pieces;
use crate::reference_output::Samples;
use crate::volume_balance::VolumeBalance;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::twod::DssIntervals;
use rayon::ThreadPool;
use std::sync::Arc;

/// Refuse the forms the Courant loop does not run.
pub(crate) fn preconditions(model: &Model) -> Result<(), String> {
    if model.pool_connection.is_some() || !model.same_mesh_links.is_empty() {
        return Err(
            "SWE-ELM Courant stepping is qualified for one area without connections".into(),
        );
    }
    if model.calibration.is_some() {
        return Err("SWE-ELM calibration regions are not written under Courant stepping".into());
    }
    if model
        .infiltration
        .iter()
        .flatten()
        .any(|loss| loss.is_deficit_constant() || loss.is_green_ampt())
    {
        return Err("SWE-ELM Courant stepping runs curve-number infiltration only".into());
    }
    Ok(())
}

/// The face Courant numbers of the accepted state: each face's `|velocity| · step / distance`,
/// scaled by `scale`, visited per face; returns the largest and its face.
fn visit_face_courants(
    velocity: &[f64],
    inverse_distance: &[f64],
    seconds: f64,
    scale: f64,
    mut visit: impl FnMut(usize, f64),
) -> (f64, Option<usize>) {
    let mut best = (0.0, None);
    for (face, (&v, &inverse)) in velocity.iter().zip(inverse_distance).enumerate() {
        let courant = v.abs() * seconds * inverse * scale;
        visit(face, courant);
        if courant > best.0 {
            best = (courant, Some(face));
        }
    }
    best
}

/// Record the engine state as a DSS Adaptive Hydrograph Output row.
fn record_adaptive(
    output: &mut AreaOutput,
    model: &Model,
    engine: &SweElm<'_>,
    step_seconds: f32,
    initial: bool,
    courant: (f32, i32),
) -> Result<(), String> {
    record(
        output,
        &model.geometry.areas[0],
        engine,
        model.additional,
        step_seconds,
        false,
        true,
        initial,
        None,
        LineRules::courant(model, initial),
    );
    record_reference(output, model, engine, initial, false, true);
    move_hydrograph_row_to_adaptive(output, courant)
}

/// Sample the reference lines and points beside the row just recorded.
fn record_reference(
    output: &mut AreaOutput,
    model: &Model,
    engine: &SweElm<'_>,
    initial: bool,
    base: bool,
    hydrograph: bool,
) {
    if let Some((locations, samples)) = model
        .reference_locations
        .first()
        .zip(output.reference.as_mut())
    {
        let area = &model.geometry.areas[0];
        samples.record_swe(locations, area, engine, initial, base, hydrograph);
    }
}

/// Run the plan's single SWE-ELM area on the native Courant clock.
pub(crate) fn run(
    bundle: &Bundle,
    model: &Model,
    intervals: &DssIntervals,
    make_solver: impl Fn(bool) -> Box<dyn LinearSolver>,
    workers: Option<Arc<ThreadPool>>,
    switches: crate::route::Switches,
    device: bool,
) -> Result<CourantOutput, String> {
    let settings = model
        .native_courant
        .ok_or("the plan does not select Courant stepping")?;
    preconditions(model)?;
    let accept_native = crate::adaptive::courant_accept_native_from_env()?;
    // As on the diffusion-wave route: the 6.6 rule set halves the reported face number.
    let courant_scale = crate::model::adaptive_run::courant_scale(model.ruleset);
    let mut clock = NativeStepController::with_ladder(
        settings,
        model.base_step_seconds(),
        model.output_seconds,
        model.rules,
        accept_native,
    )?;
    let span = model.end - model.start;
    let base_clock = BaseClock::of(&clock, model.start, model.end, model.output_seconds)?;
    let end_ticks = base_clock.end_ticks;
    let hydrograph_seconds = intervals.hydrograph_seconds;
    let profile_interval = intervals.profile_seconds;
    let instants = output_instants(span, hydrograph_seconds, profile_interval)?;
    let times = &base_clock.times;
    let mut hydrograph_rows = AdaptiveSchedule::new(hydrograph_seconds);
    let mut profile_rows = AdaptiveSchedule::new(profile_interval);

    let area = &model.geometry.areas[0];
    let boundaries = &model.boundaries[0];
    let setup = &model.areas[0];
    let mut engine = SweElm::new_from(
        &bundle.h5,
        area,
        boundaries,
        make_solver(false),
        make_solver(true),
        super::model::starting_state(model)?,
        setup.step.theta != 1.0 || unconnected_warmup(model),
    )?;
    if model.corrections.si_swe_gravity {
        engine.solve_with_plan_gravity();
    }
    engine.set_workers(workers.clone());
    engine.theta = first_step_theta(model);
    if model.additional.needs_swe_face_tracking() {
        engine.track_face_outputs();
    }
    let mut output =
        AreaOutput::for_run(&area.mesh, boundaries, times.len(), switches.envelope_only);
    if let Some(locations) = model.reference_locations.first().filter(|l| !l.is_empty()) {
        output.reference = Some(Samples::new(
            locations,
            &area.mesh,
            model.reference_start(locations.initial_elevation),
        ));
        engine.track_sections(locations.lines.iter().flat_map(|line| line.face_indices()));
    }
    if device {
        super::model::enable_device(&mut engine, model)?;
    }
    let controls = |seconds: f64| StepControls {
        seconds,
        stage_tolerance: setup.step.stage_tolerance,
        volume_tolerance: setup.step.volume_tolerance,
        maximum_sweeps: setup.step.max_iterations + 1,
    };

    // Warmup, as on a fixed step. Rule (assumption, the diffusion-wave one): the warmup step is
    // capped at the starting step. The count is the diffusion-wave one too, which is one step
    // short of the quotient when the step divides the ramp (Kalamazoo River p52, 6 h at 10 s).
    let warm = controls(setup.warm_step_seconds.min(clock.ramp_step_seconds()));
    // The combined warm-up steps follow, under an area rain record, as on a fixed step.
    let area_warmup = crate::model::area_warmup_steps(setup.warm_seconds, warm.seconds);
    let warm_steps = area_warmup + model.connection_warmup_steps;
    let ramp_hours = crate::model::ramp_hours(setup.warm_seconds, setup.ramp_fraction);
    let mut diagnostic = super::model::initial_iteration(model);
    let mut rain = model.precipitation.as_ref().map(|forcing| {
        let mut r = RainRun::new(area, forcing, model.infiltration[0].as_deref());
        r.set_workers(workers.clone());
        r
    });
    let warm_rain = model
        .precipitation
        .as_ref()
        .and_then(crate::precipitation::GriddedRain::warmup_rate);
    let first_warmup =
        crate::step_stats::first_warmup_step(area_warmup, engine.state().stage.len());
    let warmup_guard = (first_warmup <= warm_steps).then(crate::bench_window::enter_warmup);
    for step in first_warmup..=warm_steps {
        let weight = crate::model::ramp_weight(step, warm.seconds, ramp_hours);
        let result = if step > area_warmup
            && let Some((rain, rate)) = rain.as_mut().zip(warm_rain)
        {
            rain.warm_step(rate, warm.seconds)?;
            engine.warm_step_with_rain(weight, warm, &rain.volumes)?
        } else {
            engine.step(0.0, Some(weight), warm)?
        };
        diagnostic = result.diagnostic;
    }
    drop(warmup_guard);
    engine.set_theta(setup.step.theta)?;
    let mut volume = VolumeTally {
        start: total_storage(area, &engine.state().stage),
        rain_area: rain.as_ref().map(|rain| rain.cell_areas.iter().sum()),
        ..VolumeTally::default()
    };
    let mut balance = VolumeBalance::start(&area.name, || volume.start)?;
    let mut velocity_started = vec![false; area.mesh.faces.len()];
    let faces = area.mesh.faces.len();
    let start_day = model.start_day();
    let mut out = CourantOutput {
        base_times: Vec::with_capacity(times.len()),
        base_rows: Vec::with_capacity(times.len()),
        base_steps: Vec::with_capacity(times.len()),
        computation_seconds: vec![0.0],
        computation_days: vec![start_day],
        courant: vec![(0.0, 0, -1)],
        hydrograph_times: Vec::with_capacity(instants.hydrograph.len()),
        hydrograph_rows: Vec::with_capacity(instants.hydrograph.len()),
        adaptive_rows: Vec::new(),
        adaptive_seconds: Vec::new(),
        adaptive_days: Vec::new(),
        adaptive_steps: Vec::new(),
        profile_seconds: Vec::new(),
        profile_days: Vec::new(),
        profile_steps: Vec::new(),
        short_steps: 0,
        face_courant: vec![(vec![0.0; faces], vec![0.0; faces])],
        areas: Vec::new(),
        calibration_regions: None,
        same_mesh_steps: Vec::new(),
    };
    // HEC-RAS 7.0.2 forms the SWE-ELM face Courant number from the mean of the velocities at the
    // two ends of the step (1.1M-cell coastal plan, theta 0.6: exactly half of the new velocity's
    // number on a face that starts from rest; Chippewa_2D p02, theta 1). The unramped area
    // inflow also uses the mean at theta one. Other theta-one plans retain
    // their graded end velocity.
    let mean_velocity = engine.theta != 1.0 || model.unramped_area_flow;
    let mut prior_velocity = vec![0.0; if mean_velocity { faces } else { 0 }];
    let mut area_courant = (0.0_f32, 0_i32);
    let mut ticks = 0_i64;
    let mut hours = 0.0_f64;
    let mut row = 0_usize;
    // The step written beside a row: the warmup step on the first rows of a run that warms up,
    // else the starting step; then the step just taken.
    // On the unramped rain start only the mesh reports the configured interval.
    // The output time axes carry the first interval chosen by the Courant clock.
    let first_interval = clock.next_seconds() as f32;
    let mut accepted_step = if warm_steps > 0 {
        warm.seconds as f32
    } else if model.unramped_area_flow {
        setup.step.seconds as f32
    } else {
        first_interval
    };
    let mut next_instant = 0_usize;
    let mut next_profile = 0_usize;
    let mut adaptive_written = vec![true];
    let mut recorded_at = 0_i64;
    let mut last_adaptive = (0.0_f64, 0_usize);
    let mut taken_hours: Option<f64> = None;

    // Time zero: the initial state is the first computation, adaptive and fixed row.
    output.iterations.push(diagnostic);
    record_summary_at(
        output.summary.as_mut().expect("requested area summary"),
        area,
        &engine,
        0.0,
        diagnostic,
        &mut velocity_started,
    );
    record_adaptive(
        &mut output,
        model,
        &engine,
        accepted_step,
        true,
        area_courant,
    )?;
    copy_adaptive_row_to_fixed(&mut output, 0)?;
    push_adaptive_row(&mut out, 0, 0.0, start_day, first_interval);
    push_profile_row(&mut out, 0.0, start_day, first_interval);
    out.hydrograph_times.push(model.start);
    out.hydrograph_rows.push(0);
    next_instant += 1;
    next_profile += 1;
    let locations = model.reference_locations.first();
    crate::hydro::publish(&area.name, &output, locations)?;

    let mut progress = crate::bench_window::Progress::start(span)?;
    for (output_time, target) in base_clock.targets() {
        while ticks < target {
            if accept_native && let Err(stop) = short_step_check(hours, clock.next_seconds()) {
                if !switches.allow_short_step {
                    return Err(stop);
                }
                out.short_steps += 1;
            }
            let predicted = clock.predicted_hours();
            let step = clock_step(&clock, ticks, hours, target, end_ticks, span);
            let next = step.end;
            if next > target {
                return Err("a Courant step crosses a base-output instant".into());
            }
            let t0 = hours * 3600.0;
            let t1 = step.end_hours * 3600.0;
            let (inside, on_end) =
                instants_in_step(&clock, &instants.hydrograph, &mut next_instant, next);
            let (profile_inside, profile_on_end) =
                instants_in_step(&clock, &instants.profile, &mut next_profile, next);
            if accept_native {
                let needs_start = inside.iter().any(|&instant| {
                    let at = instant as f64;
                    at - t0 <= HYDROGRAPH_SNAP_SECONDS || t1 - at > HYDROGRAPH_SNAP_SECONDS
                });
                if needs_start && recorded_at != ticks {
                    record_adaptive(
                        &mut output,
                        model,
                        &engine,
                        accepted_step,
                        row == 0,
                        area_courant,
                    )?;
                    adaptive_written.push(false);
                    recorded_at = ticks;
                }
            } else {
                let writes_start = |instant: &i64| {
                    writes_start_row(*instant as f64, t0, t1, taken_hours, predicted)
                };
                if inside.iter().any(writes_start) {
                    record_adaptive(
                        &mut output,
                        model,
                        &engine,
                        accepted_step,
                        row == 0,
                        area_courant,
                    )?;
                    push_adaptive_row(&mut out, row, t0, hours / 24.0, accepted_step);
                    last_adaptive = (t0, row);
                }
                if profile_inside.iter().any(writes_start) {
                    push_profile_row(&mut out, t0, hours / 24.0, accepted_step);
                }
            }
            let (lower, lower_row) = if accept_native {
                (t0, row)
            } else {
                last_adaptive
            };

            let mut pieces = Pieces::new(model.redo_halvings);
            let step_courant = loop {
                let span = pieces.span(hours, step.end_hours, step.seconds);
                let t1 = span.end * 3600.0;
                let start = pieces
                    .may_split()
                    .then(|| (engine.step_start(), rain.as_ref().map(RainRun::before_step)));
                // The hydraulic step.
                let step_controls = controls(span.seconds);
                if mean_velocity {
                    prior_velocity.clone_from_slice(engine.output_velocity());
                }
                let result = if let Some(rain) = &mut rain {
                    rain.sample_to(engine.workers(), span.end, span.seconds)
                        .map_err(|e| format!("SWE-ELM rainfall at t={t1} s: {e}"))?;
                    engine
                        .step_with_rain(t1, step_controls, &rain.volumes)
                        .map_err(|e| format!("SWE-ELM at t={t1} s: {e}"))?
                } else {
                    engine
                        .step(t1, None, step_controls)
                        .map_err(|e| format!("SWE-ELM at t={t1} s: {e}"))?
                };
                let converged = pieces.settles(result.converged);
                if let Some((state, rain_start)) = start.filter(|_| !converged) {
                    pieces.split();
                    engine.undo_step(state)?;
                    if let Some((rain, start)) = rain.as_mut().zip(rain_start) {
                        rain.redo_step(start);
                    }
                    continue;
                }
                if let Some(rain) = &mut rain {
                    volume.rain += rain.accept(engine.workers());
                }
                diagnostic = result.diagnostic;
                volume.accept(area, boundaries, &engine, t1, span.seconds);
                if let Some(balance) = &mut balance {
                    let storage = total_storage(area, &engine.state().stage);
                    balance.step(t1, storage, volume.net_in())?;
                }

                // The face Courant numbers of the accepted state, the summary record and the ladder.
                let day = (span.end as f32) / 24.0;
                if mean_velocity {
                    // The new velocity is the sweep's, before the boundary report replaces
                    // the normal-depth velocity by the quotient it carries into the next step.
                    let new_velocity = if model.unramped_area_flow {
                        &engine.state().normal_velocity[..]
                    } else {
                        engine.output_velocity()
                    };
                    for (velocity, &new) in prior_velocity.iter_mut().zip(new_velocity) {
                        *velocity = super::step::mean_velocity(0.5, new, *velocity);
                    }
                }
                let (values, days) = &mut out.face_courant[0];
                let (value, face) = visit_face_courants(
                    if mean_velocity {
                        &prior_velocity
                    } else {
                        engine.output_velocity()
                    },
                    engine.courant_inverse_distance(),
                    span.seconds,
                    courant_scale,
                    |face, courant| {
                        crate::corrections::update_face_courant(
                            &mut values[face],
                            &mut days[face],
                            courant as f32,
                            day,
                            model.corrections,
                        );
                    },
                );
                // The ladder and the row take it over the whole step.
                let value = value as f32 * pieces.count() as f32;
                area_courant = (value, face.map_or(0, |f| f as i32));
                let step_courant: StepCourant = match face {
                    Some(face) => (value, 1, face as i32),
                    None => (0.0, 0, -1),
                };
                pieces.record(&mut output, diagnostic);
                record_summary_at(
                    output.summary.as_mut().expect("requested area summary"),
                    area,
                    &engine,
                    t1,
                    diagnostic,
                    &mut velocity_started,
                );
                if let Some((locations, samples)) = locations.zip(output.reference.as_mut()) {
                    samples.advance(locations, engine.output_discharge(), span.seconds);
                }
                if pieces.accept(converged) {
                    break step_courant;
                }
            };
            clock.accept(step.end, f64::from(step_courant.0));
            pieces.finish(&mut output, step.seconds, step.end_hours);
            ticks = next;
            hours = step.end_hours;
            accepted_step = step.seconds as f32;
            taken_hours = Some(step.hours);
            row += 1;
            progress.step(hours, step.seconds)?;
            out.computation_seconds.push(t1);
            out.computation_days.push(hours / 24.0);
            out.courant.push(step_courant);

            if accept_native {
                let writes_row = hydrograph_rows.writes_row(hours, step.hours, predicted);
                if writes_row || !inside.is_empty() || on_end.is_some() {
                    record_adaptive(
                        &mut output,
                        model,
                        &engine,
                        accepted_step,
                        false,
                        area_courant,
                    )?;
                    adaptive_written.push(writes_row);
                    recorded_at = ticks;
                    if writes_row {
                        push_adaptive_row(&mut out, row, t1, hours / 24.0, accepted_step);
                    }
                }
                if profile_rows.writes_row(hours, step.hours, predicted) {
                    push_profile_row(&mut out, t1, hours / 24.0, accepted_step);
                }
            } else {
                if !inside.is_empty() || on_end.is_some() {
                    record_adaptive(
                        &mut output,
                        model,
                        &engine,
                        accepted_step,
                        false,
                        area_courant,
                    )?;
                    push_adaptive_row(&mut out, row, t1, hours / 24.0, accepted_step);
                    last_adaptive = (t1, row);
                }
                if !profile_inside.is_empty() || profile_on_end.is_some() {
                    push_profile_row(&mut out, t1, hours / 24.0, accepted_step);
                }
            }
            for &instant in &inside {
                let source_row = match fixed_source(instant as f64, lower, t1) {
                    FixedSource::Lower => {
                        copy_adaptive_row_to_fixed(&mut output, 1)?;
                        lower_row
                    }
                    FixedSource::End => {
                        copy_adaptive_row_to_fixed(&mut output, 0)?;
                        row
                    }
                    FixedSource::Between(weight) => {
                        interpolate_adaptive_rows_to_fixed(&mut output, weight)?;
                        if weight < 0.5 { lower_row } else { row }
                    }
                };
                out.hydrograph_times.push(model.start + instant);
                out.hydrograph_rows.push(source_row);
            }
            if let Some(instant) = on_end {
                copy_adaptive_row_to_fixed(&mut output, 0)?;
                out.hydrograph_times.push(model.start + instant);
                out.hydrograph_rows.push(row);
            }
            crate::hydro::publish(&area.name, &output, locations)?;
        }
        let Some(output_time) = output_time else {
            break;
        };
        record(
            &mut output,
            area,
            &engine,
            model.additional,
            accepted_step,
            true,
            false,
            row == 0,
            None,
            LineRules::courant(model, row == 0),
        );
        record_reference(&mut output, model, &engine, row == 0, true, false);
        if let Some(last) = output.computations.last_mut() {
            last.courant = Some(area_courant);
        }
        if let Some(rain) = rain.as_ref().filter(|_| !switches.envelope_only) {
            rain.record(&mut output);
        }
        output.stream_slim(&area.name)?;
        out.base_times.push(output_time);
        out.base_rows.push(row);
        out.base_steps
            .push(if row == 0 && model.unramped_area_flow {
                first_interval
            } else {
                accepted_step
            });
    }
    progress.finish()?;
    if adaptive_written.contains(&false) {
        keep_written_rows(&mut output, &adaptive_written)?;
    }
    instants.push_row_past_window(&mut out, model.start, |weight| {
        interpolate_adaptive_rows_to_fixed(&mut output, weight)
    })?;
    if let Some(balance) = &balance {
        balance.report(0.0);
    }
    output.volume_accounting = volume.finish(total_storage(area, &engine.state().stage));
    out.areas = vec![output];
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::visit_face_courants;

    #[test]
    fn the_face_courant_number_is_speed_times_step_over_distance() {
        let velocity = [4.0, -6.0, 0.0];
        let inverse = [0.01, 0.005, 0.1];
        let mut seen = Vec::new();
        let best = visit_face_courants(&velocity, &inverse, 15.0, 1.0, |f, c| seen.push((f, c)));
        assert_eq!(seen, [(0, 0.6), (1, 0.45), (2, 0.0)]);
        assert_eq!(best, (0.6, Some(0)));
        // The 6.6 rule-set scale halves every number; a still mesh has no face.
        let half = visit_face_courants(&velocity, &inverse, 15.0, 0.5, |_, _| {});
        assert_eq!(half, (0.3, Some(0)));
        assert_eq!(
            visit_face_courants(&[0.0; 3], &inverse, 15.0, 1.0, |_, _| {}),
            (0.0, None)
        );
    }
}
