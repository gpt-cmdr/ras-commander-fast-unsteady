//! Courant stepping for 2D-only diffusion-wave plans, matched to HEC-RAS 7.0.2 results.
//!
//! The rules are our own, in docs/2d-rain-adaptive.md ("Courant stepping rules"); their constants
//! are assumptions checked against HEC-RAS results. Steps run on the integer
//! tick clock of [`NativeStepController`]; the written clock is a running sum of hour
//! steps, with the exact end time on the last row. A step that crosses a hydrograph instant
//! records the states on both sides in the DSS Adaptive Hydrograph Output block; the fixed DSS
//! Hydrograph Output row takes a step end's row within the snap distance and otherwise
//! interpolates the boundary series between them, with the nearer row's diagnostics. DSS Profile
//! Output follows the same row rule on the instantaneous-profile instants.
//!
//! [`COURANT_ACCEPT_NATIVE_ENV`](crate::adaptive::COURANT_ACCEPT_NATIVE_ENV), off by default
//! except on a plan with a same-mesh connection, writes rows by our assumed row rule instead ([`AdaptiveSchedule`]): after every step, a row at
//! or past each hydrograph instant and, before it, the last row within two thirds of the step just
//! taken, and the same for DSS Profile Output on the instantaneous-profile instants. It also lets
//! the ladder climb to the assumed ladder period and stops before a very short step.

use super::regions::{FixedRow, RegionRun, add_region_blocks, fixed_rows};
use super::slab::{Checkpoints, March, Snapshot};
use super::{AreaOutput, AreaRun, Model, RegionOutput, worker_pool};
use crate::adaptive::NativeStepController;
use crate::bench_window::Progress;
use crate::dw::StepControls;
use crate::reference_output::{self, Resample};
use crate::route::UNQUALIFIED_SHORT_STEP;
use fast_unsteady_bundle::ruleset::RuleSet;
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::time::{Instant, axis};
use fast_unsteady_results::twod::{AreaComputation, MeshLinkSample};

/// Courant number of one accepted step: value, 1-based area pointer (0: none), face (-1: none).
pub type StepCourant = (f32, i32, i32);

#[derive(Debug)]
pub struct CourantOutput {
    /// Base-output instants (on the step grid) with their computation rows and steps.
    pub base_times: Vec<Instant>,
    pub base_rows: Vec<usize>,
    pub base_steps: Vec<f32>,
    /// Computation rows: elapsed seconds (for stamps), days as the results hold them, Courant.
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
    /// Steps of 0.288 s or less the run took. Nonzero only under the
    /// [`UNQUALIFIED_SHORT_STEP`] opt-in; without it the run stops before the first one.
    pub short_steps: u64,
    /// Per area: the summary face Courant record (value, then time in days) under our update
    /// rule (see below).
    pub face_courant: Vec<(Vec<f32>, Vec<f32>)>,
    pub areas: Vec<AreaOutput>,
    /// Calibration-region series of the live Base Output and DSS Adaptive Hydrograph Output
    /// blocks (`blocks[0]`, `blocks[1]`); the fixed block is resampled when the tree is built.
    /// Held here, not per area, because the series span the regions of every area.
    pub calibration_regions: Option<RegionOutput>,
    /// Telemetry from the opt-in multirate screening engine (`None` in default parity mode).
    pub multirate_stats: Option<crate::multirate::MultirateStats>,
    /// Rows of every same-mesh connection (area order, as on a fixed step): one at the start
    /// and one after each accepted step, so row `k` is the state of computation row `k`. Empty
    /// without a same-mesh connection; only the diffusion-wave Courant loop steps one.
    pub same_mesh_steps: Vec<Vec<MeshLinkSample>>,
}

impl Model {
    /// Why the Courant loop refuses this model's connections, if it does. `route::two_d_route`
    /// asks the same question, so `capabilities` and `solve` agree. Same-mesh connections are
    /// stepped by the diffusion-wave loop; the multirate screening engine and the
    /// VRAM-resident driver keep refusing them (`courant_connection_refusal_without_same_mesh`).
    pub(crate) fn courant_connection_refusal(&self) -> Result<(), String> {
        courant_connections_refused(self.mesh_links.len(), self.pool_connection.is_some(), 0)
    }

    /// [`Self::courant_connection_refusal`] for the Courant drivers that do not step same-mesh
    /// connections (the multirate screening engine).
    pub(crate) fn courant_connection_refusal_without_same_mesh(&self) -> Result<(), String> {
        courant_connections_refused(
            self.mesh_links.len(),
            self.pool_connection.is_some(),
            self.same_mesh_links.len(),
        )
    }

    /// Run a 2D-only plan with native Courant stepping. Under
    /// [`COURANT_ACCEPT_NATIVE_ENV`](crate::adaptive::COURANT_ACCEPT_NATIVE_ENV) the ladder may
    /// climb one rung above the base step times 2^(maximum doublings) when the base output
    /// interval is not a whole multiple of that product (an assumption, checked against a
    /// HEC-RAS 7.0.2 run that takes that step: docs/2d-rain-adaptive.md, "Largest step"), writes
    /// output rows under our row rule and, without `allow_short_step`, stops before its first
    /// step of 0.288 s or less (see [`UNQUALIFIED_SHORT_STEP`]). With the switch off
    /// `allow_short_step` is not read.
    pub fn run_native_courant(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
    ) -> Result<CourantOutput, String> {
        self.run_native_courant_with(
            make_solver,
            hydrograph_seconds,
            profile_interval,
            allow_short_step,
            &Checkpoints::default(),
        )?
        .ok_or_else(|| "a slab run has no result files".into())
    }

    /// [`Self::run_native_courant`] under the slab checkpoint hooks (`model::slab`); `None`
    /// after a slab run, which writes a state file and no result.
    pub(crate) fn run_native_courant_with(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
        checkpoints: &Checkpoints,
    ) -> Result<Option<CourantOutput>, String> {
        if let Some(config) = self.screening {
            if checkpoints.is_active() {
                return Err("slab checkpoints do not apply to multirate screening".into());
            }
            return self
                .run_native_courant_multirate(
                    make_solver,
                    hydrograph_seconds,
                    profile_interval,
                    allow_short_step,
                    config,
                )
                .map(Some);
        }
        let settings = self
            .native_courant
            .ok_or("the plan does not select Courant stepping")?;
        self.courant_connection_refusal()?;
        let accept_native =
            crate::adaptive::courant_accept_native(!self.same_mesh_links.is_empty())?;
        // Rule (assumption): under the 6.6 rule set the reported and limiting face Courant
        // number is scaled by 0.5. Checked against the Chippewa 6.6 step clock (bitwise).
        let courant_scale = match self.ruleset {
            RuleSet::Hecras66 => 0.5,
            RuleSet::Hecras70 => 1.0,
        };
        let mut clock = NativeStepController::with_ladder(
            settings,
            self.base_step_seconds,
            self.output_seconds,
            self.rules,
            accept_native,
        )?;
        // A restart starts the ladder at its starting step, as HEC-RAS 7.0.2 does: started from
        // a file that records a following step of 20.45 s (225/11 s), the Chippewa_2D rain plan
        // takes 10.227 s (225/22 s) steps, not 20.45 s ones. The saved step is not read.
        let span = self.end - self.start;
        let end_ticks = clock
            .ticks(span)
            .ok_or("the simulation window is off the Courant step grid")?;
        // Restart writes, at ticks on the largest step (`Model::plan_restart_write`).
        let restart_ticks = self
            .restart_targets
            .iter()
            .map(|target| clock.ticks(target.elapsed_seconds))
            .collect::<Option<Vec<_>>>()
            .ok_or("a restart write time is off the Courant step grid")?;
        let mut day_clock = crate::restart_output::DayClock::new(self.start);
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
        // The row schedules of the switch.
        let mut hydrograph_rows = AdaptiveSchedule::new(hydrograph_seconds);
        let mut profile_rows = AdaptiveSchedule::new(profile_interval);

        let workers = worker_pool(self.hydraulic_threads)?;
        let mut runs = Vec::with_capacity(self.geometry.areas.len());
        for i in 0..self.geometry.areas.len() {
            // Rule (assumption): the warmup step is capped at the starting step; the first
            // computation row keeps the warmup step.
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
        // Slot 0 is the Base Output block and slot 1 the DSS Adaptive Hydrograph Output block;
        // one snapshot slot is shared between every block but Base (rule, an assumption).
        let mut region_run = self
            .calibration
            .as_ref()
            .map(|regions| RegionRun::new(regions, &mut runs));
        let mut out = CourantOutput {
            base_times: Vec::with_capacity(times.len()),
            base_rows: Vec::with_capacity(times.len()),
            base_steps: Vec::with_capacity(times.len()),
            computation_seconds: vec![0.0],
            computation_days: vec![self.start_day()],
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
            short_steps: 0,
            face_courant: runs
                .iter()
                .map(|run| {
                    let faces = run.geometry.mesh.faces.len();
                    (vec![0.0; faces], vec![0.0; faces])
                })
                .collect(),
            areas: Vec::new(),
            calibration_regions: None,
            multirate_stats: None,
            same_mesh_steps: Vec::new(),
        };
        // Same-mesh connections: the gates and crest faces run inside `AreaRun::advance` at the
        // step's own length; their rows are taken at the start and after every accepted step,
        // as on a fixed step, and the result tree picks each block's rows from them.
        let same_mesh = !self.same_mesh_links.is_empty();
        if same_mesh {
            out.same_mesh_steps
                .push(super::connections::same_mesh_rows(&runs, 0.0)?);
        }
        let mut area_courant = vec![(0.0_f32, 0_i32); runs.len()];
        let mut ticks = 0_i64;
        let mut hours = 0.0_f64;
        let mut row = 0_usize;
        // The accepted step for the top-level step columns (the starting step at time zero).
        let mut accepted_step = clock.next_seconds() as f32;
        let mut next_instant = 0_usize;
        let mut next_profile = 0_usize;
        // Under the switch, one flag per recorded adaptive state: whether native writes it as an
        // adaptive row. A state recorded only for the fixed rows is dropped from the adaptive
        // block at the end.
        let mut adaptive_written = vec![true];
        // The tick of the last recorded adaptive state.
        let mut recorded_at = 0_i64;
        // With the switch off: the time (seconds) and computation row of the last recorded
        // adaptive row, and the step just taken (hours; none before the first step).
        let mut last_adaptive = (0.0_f64, 0_usize);
        let mut taken_hours: Option<f64> = None;

        // Time zero: base, adaptive and fixed hydrograph rows share the initial state.
        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
            record_adaptive(run, courant)?;
            copy_adaptive_to_fixed(run, 0)?;
            run.hand_on()?;
        }
        if let Some(regions) = &mut region_run {
            // Only the adaptive block is written here. The Base Output rows come from the loop
            // below, whose first output time is the start: writing slot 0 here as well gave the
            // block one row more than its `Time` (a p06 10 h window: 62 against 61).
            regions.write(1, 0.0, &runs);
        }
        let start_day = self.start_day();
        push_adaptive_row(&mut out, 0, 0.0, start_day, clock.next_seconds() as f32);
        push_profile_row(&mut out, 0.0, start_day, clock.next_seconds() as f32);
        out.hydrograph_times.push(self.start);
        out.hydrograph_rows.push(0);
        next_instant += 1;
        next_profile += 1;

        // Slab checkpoint hooks (`model::slab`), all off unless their variables are set.
        if let Some(slab) = &checkpoints.slab {
            if accept_native {
                return Err("slab runs do not take the native-row switch".into());
            }
            let initial = Snapshot::capture(&runs, &clock, 0, 0.0)?;
            let mut march = March {
                model: self,
                runs: &mut runs,
                clock: &mut clock,
                courant_scale,
                base_ticks: &base_ticks,
                end_ticks,
                span,
            };
            march.slab(slab, initial)?;
            return Ok(None);
        }
        let tick_at = |hour: f64| {
            clock
                .ticks((hour * 3600.0).round() as i64)
                .ok_or_else(|| format!("hour {hour} is off the Courant step grid"))
        };
        let mut dumps = Vec::new();
        if let Some((directory, hours_list)) = &checkpoints.dump {
            std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
            for &hour in hours_list {
                let tick = tick_at(hour)?;
                dumps.push((tick, directory.join(format!("state-{tick}.bin"))));
            }
        }
        let mut injections = Vec::new();
        for (hour, path) in &checkpoints.inject {
            injections.push((tick_at(*hour)?, Snapshot::read(path)?));
        }

        let mut progress = Progress::start(span)?;
        for (&output_time, &target) in times.iter().zip(&base_ticks) {
            while ticks < target {
                if let Some(at) = injections.iter().position(|(tick, _)| *tick == ticks) {
                    let (_, state) = injections.remove(at);
                    if state.ticks != ticks {
                        return Err("an injected state is from another time".into());
                    }
                    state.restore(&mut runs, &mut clock)?;
                    hours = state.hours();
                }
                // First in the step: nothing of this step has been recorded when it fires.
                if accept_native && let Err(stop) = short_step_check(hours, clock.next_seconds()) {
                    if !allow_short_step {
                        return Err(stop);
                    }
                    out.short_steps += 1;
                }
                // Read before `accept`: the prediction belongs to the choice of this step. Only
                // the switch's row schedules read it.
                let predicted = clock.predicted_hours();
                let step = clock_step(&clock, ticks, hours, target, end_ticks, span);
                let next = step.end;
                if next > target {
                    return Err("a Courant step crosses a base-output instant".into());
                }
                // The last step closes the window: its length is what remains of the clock
                // (`clock_step`).
                let next_hours = step.end_hours;
                let step_seconds = step.seconds;
                // The step in hours used for the region tally (rule, an assumption).
                let step_hours = step.hours;
                let t0 = hours * 3600.0;
                let t1 = next_hours * 3600.0;
                let (inside, on_end) = instants_in_step(&clock, &instants, &mut next_instant, next);
                let (profile_inside, profile_on_end) =
                    instants_in_step(&clock, &profile_instants, &mut next_profile, next);
                if accept_native {
                    // The fixed rows read the state at the step start for an instant inside the
                    // step that does not take the later end's row. Record it unless the start
                    // already has a recorded state; it is an adaptive row only if our row rule
                    // (an assumption) writes one there.
                    let needs_start = inside.iter().any(|&instant| {
                        let at = instant as f64;
                        at - t0 <= HYDROGRAPH_SNAP_SECONDS || t1 - at > HYDROGRAPH_SNAP_SECONDS
                    });
                    if needs_start && recorded_at != ticks {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        adaptive_written.push(false);
                        recorded_at = ticks;
                    }
                } else {
                    // Rule (assumption): the adaptive row at the step start for an instant inside
                    // the step (`writes_start_row`).
                    let writes_start = |instant: &i64| {
                        writes_start_row(*instant as f64, t0, t1, taken_hours, predicted)
                    };
                    if inside.iter().any(writes_start) {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        if let Some(regions) = &mut region_run {
                            regions.write(1, hours, &runs);
                        }
                        push_adaptive_row(&mut out, row, t0, hours / 24.0, accepted_step);
                        last_adaptive = (t0, row);
                    }
                    if profile_inside.iter().any(writes_start) {
                        push_profile_row(&mut out, t0, hours / 24.0, accepted_step);
                    }
                }
                // The fixed rows of instants inside this step take the last adaptive row before
                // its end as their earlier row. The switch records the step start for them.
                let (lower, lower_row) = if accept_native {
                    (t0, row)
                } else {
                    last_adaptive
                };

                let step_courant = self.courant_step(
                    &mut runs,
                    &mut clock,
                    &step,
                    hours,
                    courant_scale,
                    &mut out.face_courant,
                    &mut area_courant,
                )?;
                if let Some(regions) = &mut region_run {
                    regions.step(&runs, step_hours);
                }
                if same_mesh {
                    out.same_mesh_steps
                        .push(super::connections::same_mesh_rows(&runs, t1)?);
                }
                ticks = next;
                hours = next_hours;
                day_clock.advance(step.hours);
                accepted_step = step_seconds as f32;
                taken_hours = Some(step.hours);
                row += 1;
                progress.step(hours, step_seconds);
                if restart_ticks.contains(&ticks) {
                    // A Courant file records the step the ladder takes next; the window's last
                    // file records none.
                    let following_hours = if ticks == end_ticks {
                        hours
                    } else {
                        hours + clock.next_hours()
                    };
                    let checkpoint = runs[0].checkpoint(crate::restart_output::CheckpointClock {
                        elapsed_hours: hours,
                        following_hours,
                        clock_hours: day_clock.hours(),
                    });
                    runs[0].output.restart_checkpoints.push(checkpoint);
                }
                if let Some(at) = dumps.iter().position(|(tick, _)| *tick == ticks) {
                    let (_, path) = dumps.remove(at);
                    let state = Snapshot::capture(&runs, &clock, ticks, hours)?;
                    super::slab::publish(&path, &state.encode())?;
                }
                out.computation_seconds.push(t1);
                out.computation_days.push(hours / 24.0);
                out.courant.push(step_courant);

                if accept_native {
                    // Assumed rows after the step, judged with the step just taken (matches the
                    // HEC-RAS 7.0.2 rows, see `docs/2d-rain-adaptive.md`). The fixed rows also need the
                    // state at a step end that reaches an instant.
                    let writes_row = hydrograph_rows.writes_row(hours, step.hours, predicted);
                    if writes_row || !inside.is_empty() || on_end.is_some() {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        adaptive_written.push(writes_row);
                        recorded_at = ticks;
                        if writes_row {
                            if let Some(regions) = &mut region_run {
                                regions.write(1, hours, &runs);
                            }
                            push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                        }
                    }
                    if profile_rows.writes_row(hours, step.hours, predicted) {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                } else {
                    if !inside.is_empty() || on_end.is_some() {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        if let Some(regions) = &mut region_run {
                            regions.write(1, hours, &runs);
                        }
                        push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                        last_adaptive = (t1, row);
                    }
                    if !profile_inside.is_empty() || profile_on_end.is_some() {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                }
                for &instant in &inside {
                    // Rule (assumption): take the row within the snap distance (the earlier row
                    // first) and interpolate only between more distant rows (`fixed_source`).
                    let source_row = match fixed_source(instant as f64, lower, t1) {
                        FixedSource::Lower => {
                            for run in &mut runs {
                                copy_adaptive_to_fixed(run, 1)?;
                            }
                            lower_row
                        }
                        FixedSource::End => {
                            for run in &mut runs {
                                copy_adaptive_to_fixed(run, 0)?;
                            }
                            row
                        }
                        FixedSource::Between(weight) => {
                            for run in &mut runs {
                                interpolate_adaptive_to_fixed(run, weight)?;
                            }
                            // Diagnostics come from the nearer of the two rows.
                            if weight < 0.5 { lower_row } else { row }
                        }
                    };
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(source_row);
                }
                if let Some(instant) = on_end {
                    for run in &mut runs {
                        copy_adaptive_to_fixed(run, 0)?;
                    }
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(row);
                }
                for run in &runs {
                    run.hand_on()?;
                }
            }
            for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                run.record(true, false)?;
                if let Some(last) = run.output.computations.last_mut() {
                    last.courant = Some(courant);
                }
            }
            if let Some(regions) = &mut region_run {
                regions.write(0, hours, &runs);
            }
            out.base_times.push(output_time);
            out.base_rows.push(row);
            out.base_steps.push(accepted_step);
        }
        progress.finish();
        if !dumps.is_empty() || !injections.is_empty() {
            return Err("a state dump or injection hour was never reached".into());
        }
        out.calibration_regions = region_run.map(RegionRun::finish);
        if let Some(regions) = &out.calibration_regions {
            check_region_rows(regions, [out.base_times.len(), out.adaptive_days.len()])?;
        }
        if adaptive_written.contains(&false) {
            for run in &mut runs {
                keep_written_adaptive(run, &adaptive_written)?;
            }
        }
        out.areas = runs
            .into_iter()
            .map(|mut a| {
                a.output.volume_accounting = a.volume.finish(a.storage());
                a.output
            })
            .collect();
        Ok(Some(out))
    }

    /// One accepted Courant step of every area from `hours`: rain and losses, the hydraulic
    /// solve, the face Courant numbers, the ladder update and the state acceptance. The time
    /// loop and the slab march (`model::slab`) share it, so both compute the same bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn courant_step(
        &self,
        runs: &mut [AreaRun<'_>],
        clock: &mut NativeStepController,
        step: &ClockStep,
        hours: f64,
        courant_scale: f64,
        face_courant: &mut [(Vec<f32>, Vec<f32>)],
        area_courant: &mut [(f32, i32)],
    ) -> Result<StepCourant, String> {
        let next_hours = step.end_hours;
        let step_seconds = step.seconds;
        let t1 = next_hours * 3600.0;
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
            // Rule (assumption, checked against 6.6 and 7.0.2 summary records): the
            // summary record is updated when the binary32 Courant number exceeds the
            // stored time of the record in days (not the stored value).
            let day = (next_hours as f32) / 24.0;
            let (values, days) = &mut face_courant[i];
            let corrections = self.corrections;
            let (value, face) = area.forcing.update_face_courants(
                step_seconds,
                &state.discharge,
                self.rules.courant_velocity.then_some(&state.stage[..]),
                courant_scale,
                values,
                days,
                |value, face_day, courant| {
                    crate::corrections::update_face_courant(
                        value,
                        face_day,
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
        clock.accept(step.end, f64::from(step_courant.0));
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
            // A same-mesh connection without a gate reports the stage its step started from,
            // as on a fixed step.
            if run.same_mesh.iter().any(|link| link.reports_step_start()) {
                run.step_start_stage.clone_from(&run.state.stage);
            }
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
        Ok(step_courant)
    }

    /// Opt-in `FluxReg-IMR-DW` conservative multirate screening driver (`TM.3` + `TM.4`).
    /// Only invoked when `self.screening` is explicitly enabled via
    /// `--allow-unqualified-feature solver.multirate_screening`.
    fn run_native_courant_multirate(
        &self,
        make_solver: fn() -> Box<dyn LinearSolver>,
        hydrograph_seconds: i64,
        profile_interval: i64,
        allow_short_step: bool,
        config: crate::multirate::ScreeningConfig,
    ) -> Result<CourantOutput, String> {
        let settings = self
            .native_courant
            .ok_or("multirate screening requires a Courant-stepping plan")?;
        if self.restart.is_some() {
            return Err("ic.restart_file: multirate screening does not resume a restart".into());
        }
        if self.internal_lines.iter().any(|lines| !lines.is_empty()) {
            return Err(format!(
                "{}: multirate screening does not step internal boundary-condition lines",
                crate::boundary::INTERNAL_LINE_KEY
            ));
        }
        self.courant_connection_refusal_without_same_mesh()?;
        let accept_native = crate::adaptive::courant_accept_native_from_env()?;
        let courant_scale = match self.ruleset {
            RuleSet::Hecras66 => 0.5,
            RuleSet::Hecras70 => 1.0,
        };
        let mut clock = NativeStepController::with_ladder(
            settings,
            self.base_step_seconds,
            self.output_seconds,
            self.rules,
            accept_native,
        )?;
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
        let mut hydrograph_rows = AdaptiveSchedule::new(hydrograph_seconds);
        let mut profile_rows = AdaptiveSchedule::new(profile_interval);

        let workers = worker_pool(self.hydraulic_threads)?;
        let mut runs = Vec::with_capacity(self.geometry.areas.len());
        let mut workspaces = Vec::with_capacity(self.geometry.areas.len());
        for i in 0..self.geometry.areas.len() {
            let warm_step = self.areas[i].warm_step_seconds.min(clock.next_seconds());
            let run = self.start_area_with_warm_step(
                i,
                times.len(),
                make_solver(),
                true,
                workers.clone(),
                None,
                warm_step,
            )?;
            let ws =
                crate::multirate::MultirateWorkspace::new(run.geometry, &run.forcing, config.ratio);
            runs.push(run);
            workspaces.push(ws);
        }
        let mut region_run = self
            .calibration
            .as_ref()
            .map(|regions| RegionRun::new(regions, &mut runs));
        let mut out = CourantOutput {
            base_times: Vec::with_capacity(times.len()),
            base_rows: Vec::with_capacity(times.len()),
            base_steps: Vec::with_capacity(times.len()),
            computation_seconds: vec![0.0],
            computation_days: vec![self.start_day()],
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
            short_steps: 0,
            face_courant: runs
                .iter()
                .map(|run| {
                    let faces = run.geometry.mesh.faces.len();
                    (vec![0.0; faces], vec![0.0; faces])
                })
                .collect(),
            areas: Vec::new(),
            calibration_regions: None,
            multirate_stats: None,
            same_mesh_steps: Vec::new(),
        };
        let mut area_courant = vec![(0.0_f32, 0_i32); runs.len()];
        let mut ticks = 0_i64;
        let mut hours = 0.0_f64;
        let mut row = 0_usize;
        let mut accepted_step = clock.next_seconds() as f32;
        let mut next_instant = 0_usize;
        let mut next_profile = 0_usize;
        let mut adaptive_written = vec![true];
        let mut recorded_at = 0_i64;

        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
            record_adaptive(run, courant)?;
            copy_adaptive_to_fixed(run, 0)?;
            run.hand_on()?;
        }
        if let Some(regions) = &mut region_run {
            regions.write(1, 0.0, &runs);
        }
        let start_day = self.start_day();
        push_adaptive_row(&mut out, 0, 0.0, start_day, clock.next_seconds() as f32);
        push_profile_row(&mut out, 0.0, start_day, clock.next_seconds() as f32);
        out.hydrograph_times.push(self.start);
        out.hydrograph_rows.push(0);
        next_instant += 1;
        next_profile += 1;

        let tick_seconds = clock.tick_seconds();
        let max_ladder_ticks = clock.max_ladder_ticks();
        let max_courant_setting = clock.settings().maximum;
        let mut progress = Progress::start(span)?;

        for (&output_time, &target) in times.iter().zip(&base_ticks) {
            while ticks < target {
                if accept_native && let Err(stop) = short_step_check(hours, clock.next_seconds()) {
                    if !allow_short_step {
                        return Err(stop);
                    }
                    out.short_steps += 1;
                }
                let predicted = clock.predicted_hours();
                let fine_ticks = clock.next_ticks();
                let remaining = target - ticks;
                let (macro_ticks, substeps) = if let Some(target_dt) = config.macro_dt_seconds {
                    let desired = (target_dt / tick_seconds).round().max(1.0) as i64;
                    let cap = desired.min(remaining);
                    let m = (cap / fine_ticks).max(1);
                    if m * fine_ticks <= remaining {
                        (m * fine_ticks, m as usize)
                    } else {
                        (remaining, 1)
                    }
                } else if config.ratio <= 1 {
                    let mt = fine_ticks.min(remaining);
                    (mt, 1)
                } else {
                    // Multirate macro-step = ratio * fine_ticks, capped at base-output boundary
                    // and 600s (10 min) so rainfall/hydrograph forcing resolution stays sharp.
                    let max_macro_ticks =
                        ((600.0 / tick_seconds).round() as i64).max(max_ladder_ticks);
                    let cap_ticks = max_macro_ticks.min(remaining);
                    let m = ((cap_ticks / fine_ticks).max(1) as usize).min(config.ratio.max(1));
                    let mt = (m as i64) * fine_ticks;
                    if mt <= remaining {
                        (mt, m)
                    } else {
                        (remaining, 1)
                    }
                };
                let next = ticks + macro_ticks;
                let next_hours = if next == end_ticks {
                    span as f64 / 3600.0
                } else {
                    hours + (macro_ticks as f64 * tick_seconds) / 3600.0
                };
                let step_hours = next_hours - hours;
                let step_seconds = step_hours * 3600.0;
                let t0 = hours * 3600.0;
                let t1 = next_hours * 3600.0;

                let (inside, on_end) = instants_in_step(&clock, &instants, &mut next_instant, next);
                let (profile_inside, profile_on_end) =
                    instants_in_step(&clock, &profile_instants, &mut next_profile, next);
                if accept_native {
                    let needs_start = inside.iter().any(|&instant| {
                        let at = instant as f64;
                        at - t0 <= HYDROGRAPH_SNAP_SECONDS || t1 - at > HYDROGRAPH_SNAP_SECONDS
                    });
                    if needs_start && recorded_at != ticks {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        adaptive_written.push(false);
                        recorded_at = ticks;
                    }
                } else {
                    let skips_start = |instant: &i64| {
                        let at = *instant as f64;
                        at - t0 > HYDROGRAPH_SNAP_SECONDS && t1 - at <= ADAPTIVE_START_SKIP_SECONDS
                    };
                    if inside.iter().any(|instant| !skips_start(instant)) {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        if let Some(regions) = &mut region_run {
                            regions.write(1, hours, &runs);
                        }
                        push_adaptive_row(&mut out, row, t0, hours / 24.0, accepted_step);
                    }
                    if profile_inside.iter().any(|instant| !skips_start(instant)) {
                        push_profile_row(&mut out, t0, hours / 24.0, accepted_step);
                    }
                }

                let mut accepted = Vec::with_capacity(runs.len());
                let mut step_courant: StepCourant = (0.0, 0, -1);
                for (i, (area, ws)) in runs.iter_mut().zip(&mut workspaces).enumerate() {
                    if let Some(rain) = &self.precipitation {
                        area.rain_sources(rain, i, hours, next_hours, step_seconds)?;
                        for (rate, cell) in area.sources.iter_mut().zip(&area.geometry.mesh.cells) {
                            if !rate.is_finite() || *rate < 0.0 {
                                return Err("rainfall requires finite nonnegative rates".into());
                            }
                            *rate *= f64::from(cell.surface_area);
                        }
                    }
                    area.stepped = true;
                    let result = ws.step_macro(
                        area.geometry,
                        &mut area.engine,
                        &mut area.forcing,
                        &area.state,
                        &area.sources,
                        t0,
                        t1,
                        step_seconds,
                        substeps,
                        area.controls,
                        max_courant_setting,
                        courant_scale,
                        self.corrections.bc_withdrawal_volume,
                        config,
                    )?;
                    let day = (next_hours as f32) / 24.0;
                    let (values, days) = &mut out.face_courant[i];
                    let corrections = self.corrections;
                    let fine_dt = step_seconds / (substeps as f64);
                    let _ = area.forcing.visit_face_courants(
                        fine_dt,
                        &result.state.discharge,
                        self.rules
                            .courant_velocity
                            .then_some(&result.state.stage[..]),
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
                    let (value, face) = result.fine_courant;
                    area_courant[i] = (value as f32, face.map_or(0, |f| f as i32));
                    if let Some(face) = face
                        && (value as f32 > step_courant.0 || step_courant.2 < 0)
                    {
                        step_courant = (value as f32, i as i32 + 1, face as i32);
                    }
                    accepted.push((result.state, result.boundary_volume));
                }

                clock.accept_multirate(next, substeps, f64::from(step_courant.0));
                for (run, (state, boundary_volume)) in runs.iter_mut().zip(accepted) {
                    run.volume
                        .accept_multirate(boundary_volume, &run.sources, step_seconds);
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
                if let Some(regions) = &mut region_run {
                    regions.step(&runs, step_hours);
                }
                ticks = next;
                hours = next_hours;
                accepted_step = step_seconds as f32;
                row += 1;
                progress.step(hours, step_seconds);
                out.computation_seconds.push(t1);
                out.computation_days.push(hours / 24.0);
                out.courant.push(step_courant);

                if accept_native {
                    let writes_row = hydrograph_rows.writes_row(hours, step_hours, predicted);
                    if writes_row || !inside.is_empty() || on_end.is_some() {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        adaptive_written.push(writes_row);
                        recorded_at = ticks;
                        if writes_row {
                            if let Some(regions) = &mut region_run {
                                regions.write(1, hours, &runs);
                            }
                            push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                        }
                    }
                    if profile_rows.writes_row(hours, step_hours, predicted) {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                } else {
                    if !inside.is_empty() || on_end.is_some() {
                        for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                            record_adaptive(run, courant)?;
                        }
                        if let Some(regions) = &mut region_run {
                            regions.write(1, hours, &runs);
                        }
                        push_adaptive_row(&mut out, row, t1, hours / 24.0, step_seconds as f32);
                    }
                    if !profile_inside.is_empty() || profile_on_end.is_some() {
                        push_profile_row(&mut out, t1, hours / 24.0, step_seconds as f32);
                    }
                }
                let span_seconds = t1 - t0;
                for &instant in &inside {
                    let at = instant as f64;
                    let source_row = if at - t0 <= HYDROGRAPH_SNAP_SECONDS {
                        for run in &mut runs {
                            copy_adaptive_to_fixed(run, 1)?;
                        }
                        row - 1
                    } else if t1 - at <= HYDROGRAPH_SNAP_SECONDS {
                        for run in &mut runs {
                            copy_adaptive_to_fixed(run, 0)?;
                        }
                        row
                    } else {
                        let weight = (at - t0) / span_seconds;
                        for run in &mut runs {
                            interpolate_adaptive_to_fixed(run, weight)?;
                        }
                        if weight < 0.5 { row - 1 } else { row }
                    };
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(source_row);
                }
                if let Some(instant) = on_end {
                    for run in &mut runs {
                        copy_adaptive_to_fixed(run, 0)?;
                    }
                    out.hydrograph_times.push(self.start + instant);
                    out.hydrograph_rows.push(row);
                }
                for run in &runs {
                    run.hand_on()?;
                }
            }
            for (run, &courant) in runs.iter_mut().zip(&area_courant) {
                run.record(true, false)?;
                if let Some(last) = run.output.computations.last_mut() {
                    last.courant = Some(courant);
                }
            }
            if let Some(regions) = &mut region_run {
                regions.write(0, hours, &runs);
            }
            out.base_times.push(output_time);
            out.base_rows.push(row);
            out.base_steps.push(accepted_step);
        }
        progress.finish();
        out.calibration_regions = region_run.map(RegionRun::finish);
        if let Some(regions) = &out.calibration_regions {
            check_region_rows(regions, [out.base_times.len(), out.adaptive_days.len()])?;
        }
        if adaptive_written.contains(&false) {
            for run in &mut runs {
                keep_written_adaptive(run, &adaptive_written)?;
            }
        }
        // Aggregate telemetry across areas (typically 1 area).
        let mut agg = crate::multirate::MultirateStats {
            ratio: config.ratio,
            ..Default::default()
        };
        for ws in &workspaces {
            agg.total_cells += ws.stats.total_cells;
            agg.macro_steps = agg.macro_steps.max(ws.stats.macro_steps);
            agg.multirate_split_steps += ws.stats.multirate_split_steps;
            agg.coarse_only_steps += ws.stats.coarse_only_steps;
            agg.fine_fallback_steps += ws.stats.fine_fallback_steps;
            agg.total_fine_substeps += ws.stats.total_fine_substeps;
            agg.sum_fast_cells += ws.stats.sum_fast_cells;
            agg.sum_buffer_cells += ws.stats.sum_buffer_cells;
            agg.sum_active_cells += ws.stats.sum_active_cells;
            agg.max_active_cells += ws.stats.max_active_cells;
            agg.fine_symbolic_rebuilds += ws.stats.fine_symbolic_rebuilds;
            agg.fine_symbolic_reuses += ws.stats.fine_symbolic_reuses;
            agg.positivity_caps_applied += ws.stats.positivity_caps_applied;
            agg.sum_absorbed_cells += ws.stats.sum_absorbed_cells;
            agg.interface_fallback_steps += ws.stats.interface_fallback_steps;
            agg.interface_retries += ws.stats.interface_retries;
            agg.late_interface_retries += ws.stats.late_interface_retries;
            agg.unsolved_macro_steps += ws.stats.unsolved_macro_steps;
            agg.halved_steps += ws.stats.halved_steps;
            if agg.first_unsolved.is_none() {
                agg.first_unsolved.clone_from(&ws.stats.first_unsolved);
            }
            agg.worst_residual.include(ws.stats.worst_residual);
            agg.max_volume_error_ft3 = agg.max_volume_error_ft3.max(ws.stats.max_volume_error_ft3);
            agg.net_volume_error_ft3 += ws.stats.net_volume_error_ft3;
            agg.factored_rows += ws.stats.factored_rows;
            agg.dropped_rows += ws.stats.dropped_rows;
            agg.back_solved_rows += ws.stats.back_solved_rows;
        }
        eprintln!("{}", agg.summary_line());
        if let Some(reason) = &agg.first_unsolved {
            eprintln!("multirate-screening first unsolved {reason}");
        }
        out.multirate_stats = Some(agg);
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
pub(crate) fn instants_in_step(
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

/// One step of the native clock.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClockStep {
    /// End tick.
    pub(crate) end: i64,
    /// End time: native's running hour sum, or the exact window end on the last step.
    pub(crate) end_hours: f64,
    /// Length in seconds and in hours.
    pub(crate) seconds: f64,
    pub(crate) hours: f64,
}

/// The step `clock` takes from tick `ticks` at `hours` toward the base-output tick `target`.
/// The last step closes the window: its length is what remains of the clock. With the edge
/// rules on, it also takes a remainder of up to a quarter of itself.
pub(crate) fn clock_step(
    clock: &NativeStepController,
    ticks: i64,
    hours: f64,
    target: i64,
    end_ticks: i64,
    span: i64,
) -> ClockStep {
    let mut end = ticks + clock.next_ticks();
    if target == end_ticks && end < end_ticks && clock.closes_window(hours, span as f64 / 3600.0) {
        end = end_ticks;
    }
    if end == end_ticks {
        let end_hours = span as f64 / 3600.0;
        ClockStep {
            end,
            end_hours,
            seconds: (end_hours - hours) * 3600.0,
            hours: end_hours - hours,
        }
    } else {
        ClockStep {
            end,
            end_hours: hours + clock.next_hours(),
            seconds: clock.next_seconds(),
            hours: clock.next_hours(),
        }
    }
}

/// The assumed row schedule for one adaptive output block: DSS Adaptive Hydrograph Output on the
/// hydrograph instants, DSS Profile Output on the instantaneous-profile instants. The rule is our
/// assumption. It matches HEC-RAS 7.0.2 row for row on
/// BaldEagleDamBrk p18c, 6,913 rows, and stock p06, 7,528 rows, at the steps those runs take.
/// All times are double-precision hours.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdaptiveSchedule {
    interval: f64,
    /// The next instant, T: the interval added repeatedly in double precision.
    next: f64,
}

impl AdaptiveSchedule {
    pub(crate) fn new(interval_seconds: i64) -> Self {
        let interval = interval_seconds as f64 / 3600.0;
        Self {
            interval,
            next: interval,
        }
    }

    /// Whether the assumed rule writes a row at `t`, the end of the step just taken, `dt` hours
    /// long. `predicted` is the assumed predicted next step, in binary32 hours.
    ///
    /// - At or past the instant (`t + 1e-6 h >= T`): a row. T then advances by one interval and
    ///   again while it is not above `t`, so instants inside one step share the row.
    /// - Before the instant: the last row before it, when `T - t <= 2 ((t + dt) - T) + 2e-5 h`
    ///   and `t + predicted > T + 2e-5 h` (strict). In seconds, with `a = T - t`:
    ///   `3a <= 2 dt + 0.072 s` and `a < dt - 0.072 s`. `dt` is the step just taken even when the
    ///   next step is halved or doubled.
    ///
    /// Native predicts the step just taken, or twice it when one more low step would complete
    /// the count to double ([`NativeStepController::predicted_hours`]). Above
    /// [`SHORT_STEP_SECONDS`] (four times the tolerance) the first test already gives
    /// `a < dt - 0.072 s`, so the doubled prediction never changes the result. A shorter step
    /// stops the run unless the caller allows it ([`short_step_check`]).
    pub(crate) fn writes_row(&mut self, t: f64, dt: f64, predicted: f32) -> bool {
        if t + 1e-6 >= self.next {
            self.next += self.interval;
            while self.next <= t {
                self.next += self.interval;
            }
            return true;
        }
        row_before_instant(t, dt, self.next, predicted)
    }
}

/// The second part of [`AdaptiveSchedule::writes_row`]: whether the row at `t`, before the
/// instant `instant`, is the last one before it, judged with `dt`, the step just taken, and the
/// predicted step. All in hours.
fn row_before_instant(t: f64, dt: f64, instant: f64, predicted: f32) -> bool {
    instant - t <= 2.0 * ((t + dt) - instant) + ROW_TOLERANCE_HOURS
        && t + f64::from(predicted) > instant + ROW_TOLERANCE_HOURS
}

/// Whether the default rule (switch off) writes the adaptive row at the start of the step from
/// `t0` to `t1` (seconds) for the instant `at` (seconds) inside it. `taken` is the step just taken
/// in hours (`None` before the first step) and `predicted` the predicted step.
///
/// - The instant lies more than [`HYDROGRAPH_SNAP_SECONDS`] past the start and at most
///   [`ADAPTIVE_START_SKIP_SECONDS`] before the end: no row.
/// - The step is longer than the one just taken (the ladder doubled): a row only where the
///   switch's rule writes the last row before the instant ([`row_before_instant`]), judged with the
///   step just taken. HEC-RAS 7.0.2 writes no row at the start of a 240-s step after 120-s steps
///   for an instant 120 s inside it (a 292,677-cell rain-on-grid plan, 0.4667 h), where the earlier
///   rule wrote one.
/// - Otherwise a row.
pub(crate) fn writes_start_row(
    at: f64,
    t0: f64,
    t1: f64,
    taken: Option<f64>,
    predicted: f32,
) -> bool {
    if at - t0 > HYDROGRAPH_SNAP_SECONDS && t1 - at <= ADAPTIVE_START_SKIP_SECONDS {
        return false;
    }
    match taken {
        Some(taken) if (t1 - t0) > 1.5 * taken * 3600.0 => {
            row_before_instant(t0 / 3600.0, taken, at / 3600.0, predicted)
        }
        _ => true,
    }
}

/// How a fixed hydrograph instant inside a step takes its row from the adaptive rows: `lower` is
/// the time (seconds) of the last adaptive row recorded before the step end, the step start or an
/// earlier row when the start has none, and `t1` the step end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FixedSource {
    /// The row at `lower`, within the snap distance after it.
    Lower,
    /// The step end's row, within the snap distance before it.
    End,
    /// Linear in time between the two, with this weight on the end.
    Between(f64),
}

/// The rule of [`FixedSource`], checking the earlier row first. HEC-RAS 7.0.2 interpolates
/// between the adaptive rows it wrote: with no row at the step start, its fixed row at 0.5 h lies
/// between the rows at 0 h and 0.5333 h (weight 0.9375; a region's WSE Max of 1860.0176 ft, not
/// the 1912.125 ft of both step ends).
pub(crate) fn fixed_source(at: f64, lower: f64, t1: f64) -> FixedSource {
    if at - lower <= HYDROGRAPH_SNAP_SECONDS {
        FixedSource::Lower
    } else if t1 - at <= HYDROGRAPH_SNAP_SECONDS {
        FixedSource::End
    } else {
        FixedSource::Between((at - lower) / (t1 - lower))
    }
}

/// Drop the adaptive states recorded only for the fixed hydrograph rows: native writes no
/// adaptive row there. `written` holds one flag per recorded state.
fn keep_written_adaptive(run: &mut AreaRun<'_>, written: &[bool]) -> Result<(), String> {
    keep_written_rows(&mut run.output, written)
}

/// [`keep_written_adaptive`] on one area's output, shared with the SWE-ELM Courant loop.
pub(crate) fn keep_written_rows(output: &mut AreaOutput, written: &[bool]) -> Result<(), String> {
    const MISMATCH: &str = "adaptive states and their row flags differ in count";
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Keep(written))?;
    }
    if output.adaptive_computations.len() != written.len() {
        return Err(MISMATCH.into());
    }
    let mut flags = written.iter();
    output
        .adaptive_computations
        .retain(|_| flags.next().copied().unwrap_or(true));
    for line in &mut output.boundaries {
        let faces = line.face_ids.len();
        let samples = &mut line.adaptive;
        if samples.total.len() != written.len()
            || samples.stages.len() != written.len() * faces
            || samples.flows.len() != written.len() * faces
        {
            return Err(MISMATCH.into());
        }
        let mut flags = written.iter();
        samples
            .total
            .retain(|_| flags.next().copied().unwrap_or(true));
        for series in [&mut samples.stages, &mut samples.flows] {
            *series = series
                .chunks(faces.max(1))
                .zip(written)
                .filter(|(_, written)| **written)
                .flat_map(|(row, _)| row.iter().copied())
                .collect();
        }
    }
    Ok(())
}

/// Refuse every connection a Courant driver does not step: two-mesh links and the storage-area
/// pool always; same-mesh links only for a driver that passes their count. The diffusion-wave
/// loop passes 0: same-mesh gates and crest faces run inside `AreaRun::advance` at each step's
/// own length, and the loop records their rows for the result tree. The multirate screening
/// engine and the VRAM-resident driver record none, so they pass the count and refuse.
fn courant_connections_refused(
    mesh_links: usize,
    pool: bool,
    same_mesh_links: usize,
) -> Result<(), String> {
    let mut found = Vec::new();
    if mesh_links > 0 {
        found.push(format!("{mesh_links} two-mesh connection(s)"));
    }
    if pool {
        found.push("a storage-area connection".to_string());
    }
    if same_mesh_links > 0 {
        found.push(format!("{same_mesh_links} same-mesh connection(s)"));
    }
    if found.is_empty() {
        return Ok(());
    }
    Err(format!(
        "Courant stepping is qualified for 2D-only plans without connections; the plan has {}",
        found.join(", ")
    ))
}

/// The tolerance, in hours, of the row rule in [`AdaptiveSchedule::writes_row`] (0.072 s).
const ROW_TOLERANCE_HOURS: f64 = 2e-5;

/// The longest Courant step, in seconds, the loop stops before without the
/// [`UNQUALIFIED_SHORT_STEP`] opt-in: four times the row rule's tolerance, 0.288 s.
///
/// With `a = T - t` and `e` the tolerance, the first test of the rule's second part is
/// `3a <= 2dt + e` and the second is `a < dt - e`. The first bound is the lower of the two,
/// `(2dt + e) / 3 <= dt - e`, exactly when `dt >= 4e`: above it the first test decides every
/// row alone, and so the doubled prediction cannot change one. At `dt = 4e` the two bounds meet
/// but the second test is strict, so the step at the bound itself still stops the run.
const SHORT_STEP_SECONDS: f64 = 4.0 * ROW_TOLERANCE_HOURS * 3600.0;

/// Stop before a Courant step of [`SHORT_STEP_SECONDS`] or less, keyed
/// [`UNQUALIFIED_SHORT_STEP`] so the CLI reports it as a typed entry. The check runs at the top
/// of the step, so a stopped run has recorded nothing of that step and `solve` writes no output.
/// With the key's opt-in the caller counts the step and runs it instead.
pub(crate) fn short_step_check(hours: f64, step_seconds: f64) -> Result<(), String> {
    if step_seconds <= SHORT_STEP_SECONDS {
        return Err(short_step_stop(hours, step_seconds));
    }
    Ok(())
}

fn short_step_stop(hours: f64, step_seconds: f64) -> String {
    format!(
        "{UNQUALIFIED_SHORT_STEP}: at simulation hour {hours:.4} the Courant ladder would take a \
         {step_seconds:.4} s step, at or below {SHORT_STEP_SECONDS:.3} s. The rule that decides \
         which steps write an output row is our assumption; HEC-RAS results agree with it \
         on BaldEagleDamBrk p18c and stock p06 at the steps those runs take, and no \
         HEC-RAS run held has a step this short, so the engine stops here; \
         --allow-unqualified-feature {UNQUALIFIED_SHORT_STEP} runs it, unqualified"
    )
}

pub(crate) fn push_profile_row(out: &mut CourantOutput, seconds: f64, days: f64, step: f32) {
    out.profile_seconds.push(seconds);
    out.profile_days.push(days);
    out.profile_steps.push(step);
}

pub(crate) fn push_adaptive_row(
    out: &mut CourantOutput,
    row: usize,
    seconds: f64,
    days: f64,
    step: f32,
) {
    out.adaptive_rows.push(row);
    out.adaptive_seconds.push(seconds);
    out.adaptive_days.push(days);
    out.adaptive_steps.push(step);
}

/// Record the current state as a DSS Adaptive Hydrograph Output row.
fn record_adaptive(run: &mut AreaRun<'_>, courant: (f32, i32)) -> Result<(), String> {
    run.record(false, true)?;
    move_hydrograph_row_to_adaptive(&mut run.output, courant)
}

/// Move the hydrograph row just recorded into the DSS Adaptive Hydrograph Output rows, with its
/// Courant number. Shared with the SWE-ELM Courant loop.
pub(crate) fn move_hydrograph_row_to_adaptive(
    output: &mut AreaOutput,
    courant: (f32, i32),
) -> Result<(), String> {
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Move)?;
    }
    let mut computation = output
        .hydrograph_computations
        .pop()
        .expect("record pushed a hydrograph row");
    computation.courant = Some(courant);
    output.adaptive_computations.push(computation);
    for line in &mut output.boundaries {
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
    Ok(())
}

/// How far (seconds) a fixed hydrograph instant may lie from a computation step end and still
/// take that step's row unchanged: 0.002 hours, an assumption. HEC-RAS 7.0.2 Courant results
/// agree with any value in [6.818, 8.182) s; see docs/2d-rain-adaptive.md.
pub(crate) const HYDROGRAPH_SNAP_SECONDS: f64 = 7.2;

/// With the switch off: an instant more than [`HYDROGRAPH_SNAP_SECONDS`] past a step start and at
/// most this many seconds before the step end gets no adaptive row at the step start: 0.0017
/// hours, an assumption. HEC-RAS 7.0.2 results agree with any value in [5.455, 6.818) s; see
/// docs/2d-rain-adaptive.md.
pub(crate) const ADAPTIVE_START_SKIP_SECONDS: f64 = 6.12;

/// The fixed hydrograph row taken unchanged from a recorded state: the last (`back` 0) or the
/// one before it (`back` 1), the step end and the step start.
fn copy_adaptive_to_fixed(run: &mut AreaRun<'_>, back: usize) -> Result<(), String> {
    copy_adaptive_row_to_fixed(&mut run.output, back)
}

/// [`copy_adaptive_to_fixed`] on one area's output, shared with the SWE-ELM Courant loop.
pub(crate) fn copy_adaptive_row_to_fixed(
    output: &mut AreaOutput,
    back: usize,
) -> Result<(), String> {
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Copy(back))?;
    }
    let rows = output.adaptive_computations.len();
    assert!(rows > back, "an adaptive row precedes the fixed row");
    let computation = output.adaptive_computations[rows - 1 - back];
    output.hydrograph_computations.push(computation);
    for line in &mut output.boundaries {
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
    Ok(())
}

/// The fixed hydrograph row inside a step: boundary series interpolated linearly between the
/// last two adaptive rows (double-precision weight, binary32 result), diagnostics of the nearer.
fn interpolate_adaptive_to_fixed(run: &mut AreaRun<'_>, weight: f64) -> Result<(), String> {
    interpolate_adaptive_rows_to_fixed(&mut run.output, weight)
}

/// [`interpolate_adaptive_to_fixed`] on one area's output, shared with the SWE-ELM Courant loop.
pub(crate) fn interpolate_adaptive_rows_to_fixed(
    output: &mut AreaOutput,
    weight: f64,
) -> Result<(), String> {
    if let Some(samples) = &mut output.reference {
        samples.resample(Resample::Between(weight))?;
    }
    let lerp = |lo: f32, hi: f32| ((1.0 - weight) * f64::from(lo) + weight * f64::from(hi)) as f32;
    let rows = output.adaptive_computations.len();
    let computation: AreaComputation =
        output.adaptive_computations[if weight < 0.5 { rows - 2 } else { rows - 1 }];
    output.hydrograph_computations.push(computation);
    for line in &mut output.boundaries {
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
    Ok(())
}

/// The live region blocks hold one row per row of the block they describe (Base Output,
/// DSS Adaptive Hydrograph Output). A different count is a writer defect, never a result.
pub(super) fn check_region_rows(
    regions: &RegionOutput,
    expected: [usize; 2],
) -> Result<(), String> {
    for (slot, (name, want)) in ["Base Output", "DSS Adaptive Hydrograph Output"]
        .into_iter()
        .zip(expected)
        .enumerate()
    {
        let got = regions.rows(slot);
        if got != want {
            return Err(format!(
                "calibration-region series of {name} hold {got} rows for {want} output rows"
            ));
        }
    }
    Ok(())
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
            add_coupled_run_summary, add_courant, add_cumulative_losses,
            add_cumulative_precipitation, add_face_courant_summary, add_iterations_at,
            add_restarted_area_summary, courant_step_series,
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
        if !self.reference_locations.is_empty() {
            reference_output::write(
                &mut tree,
                &self.geometry,
                &self.reference_locations,
                &output.areas,
                output.base_times.len(),
                output.hydrograph_times.len(),
                Some(output.adaptive_days.len()),
            )?;
        }
        for (index, (area, values)) in areas.iter().zip(&output.areas).enumerate() {
            add_base_computations(&mut tree, area.name, &values.computations);
            add_boundary_lines(&mut tree, area.name, &values.boundaries)?;
            let summary = values
                .summary
                .as_ref()
                .ok_or("Courant result tree requires recorded summaries")?;
            if self.restart.is_some() {
                add_restarted_area_summary(&mut tree, area.name, summary)?;
            } else {
                add_area_summary(&mut tree, area.name, summary)?;
            }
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
            if !values.face_flow.is_empty() {
                fast_unsteady_results::twod::add_face_flow(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.face_count,
                    &values.face_flow,
                )?;
            }
            if !values.face_water_surface.is_empty() {
                fast_unsteady_results::twod::add_face_water_surface(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.face_count,
                    &values.face_water_surface,
                )?;
            }
            if !values.face_shear_stress.is_empty() {
                fast_unsteady_results::twod::add_face_shear_stress(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.face_count,
                    &values.face_shear_stress,
                )?;
            }
            if self.additional.face_eddy_viscosity {
                fast_unsteady_results::twod::add_eddy_viscosity_zeros(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.cell_count,
                    values.face_count,
                )?;
            }
            if self.additional.summary_face_shear {
                fast_unsteady_results::twod::add_summary_maximum_face_shear_zeros(
                    &mut tree,
                    area.name,
                    values.face_count,
                )?;
            }
            if !values.cell_velocity_x.is_empty() {
                fast_unsteady_results::twod::add_cell_velocity(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.cell_count,
                    &values.cell_velocity_x,
                    &values.cell_velocity_y,
                )?;
            }
            if !values.cumulative_precipitation_inches.is_empty() {
                add_cumulative_precipitation(
                    &mut tree,
                    area.name,
                    output.base_times.len(),
                    values.cell_count,
                    &values.cumulative_precipitation_inches,
                )?;
            }
            // Curve-number losses: the accepted state of each Courant step, sampled at the base
            // rows as on a fixed step (nothing without an infiltration layer).
            add_cumulative_losses(
                &mut tree,
                area.name,
                output.base_times.len(),
                values.cell_count,
                &values.cumulative_infiltration_inches,
                &values.cumulative_excess_inches,
            )?;
        }
        match (&self.calibration, &output.calibration_regions) {
            (None, None) => {}
            (Some(_), Some(regions)) => {
                let block = |name: &str| {
                    format!(
                        "{}/Output/Output Blocks/{name}/Unsteady Time Series",
                        fast_unsteady_results::UNSTEADY
                    )
                };
                let fixed_days: Vec<f64> = output
                    .hydrograph_times
                    .iter()
                    .map(|&t| (t - self.start) as f64 / 86400.0)
                    .collect();
                let fixed = regions.resample_fixed(&output.adaptive_days, &fixed_days);
                add_region_blocks(
                    &mut tree,
                    &[
                        block("Base Output"),
                        block("DSS Adaptive Hydrograph Output"),
                        block("DSS Hydrograph Output"),
                    ],
                    &[&regions.blocks[0], &regions.blocks[1], &fixed],
                    regions.count,
                )?;
            }
            _ => return Err("calibration-region series are missing from the run".into()),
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
        self.add_courant_same_mesh(&mut tree, output)?;
        Ok(tree)
    }

    /// The same-mesh connection series of a Courant run: each block takes the connection rows
    /// of the computation rows it wrote (`Base Output` the base rows, the DSS adaptive hydrograph
    /// and profile blocks their own rows). The fixed DSS hydrograph block is resampled from the
    /// adaptive rows, as the region series are: HEC-RAS 7.0.2 stock p06 follows that rule bitwise
    /// in all 7,201 rows of its gate, structure and headwater/tailwater cell series, 326 of them
    /// inside a step. Links are numbered in area order, as the rows are.
    fn add_courant_same_mesh(
        &self,
        tree: &mut fast_unsteady_results::ResultsTree,
        output: &CourantOutput,
    ) -> Result<(), String> {
        use fast_unsteady_results::twod::{BlockRows, add_same_mesh_connection};
        if self.same_mesh_links.is_empty() {
            return Ok(());
        }
        if output.same_mesh_steps.len() != output.computation_seconds.len() {
            return Err(format!(
                "same-mesh connection rows: {} for {} computation rows",
                output.same_mesh_steps.len(),
                output.computation_seconds.len()
            ));
        }
        let fixed_days: Vec<f64> = output
            .hydrograph_times
            .iter()
            .map(|&t| (t - self.start) as f64 / 86400.0)
            .collect();
        // A fixed row inside a step has no computation row: its sample follows the computed ones.
        let mut inside = Vec::new();
        let mut hydrograph_rows = Vec::with_capacity(fixed_days.len());
        for source in fixed_rows(&output.adaptive_days, &fixed_days) {
            hydrograph_rows.push(match source {
                FixedRow::Copy(row) => output.adaptive_rows[row],
                FixedRow::Between { .. } => {
                    inside.push(source);
                    output.same_mesh_steps.len() + inside.len() - 1
                }
            });
        }
        let blocks = BlockRows::Rows([
            output.base_rows.clone(),
            hydrograph_rows,
            output.adaptive_rows.clone(),
            profile_computation_rows(&output.profile_seconds, &output.computation_seconds)?,
        ]);
        let mut ordered: Vec<_> = self.same_mesh_links.iter().collect();
        ordered.sort_by_key(|link| link.layout.area);
        for (k, link) in ordered.into_iter().enumerate() {
            let mut samples: Vec<_> = output
                .same_mesh_steps
                .iter()
                .map(|row| row[k].clone())
                .collect();
            let between: Vec<_> = inside
                .iter()
                .map(|source| {
                    connection_row_between(source, |row| &samples[output.adaptive_rows[row]])
                })
                .collect();
            samples.extend(between);
            add_same_mesh_connection(
                tree,
                &self.geometry.areas[link.layout.area].name,
                &link.output_geometry(),
                &samples,
                &blocks,
                self.start,
            )?;
        }
        Ok(())
    }
}

/// The connection sample of a fixed hydrograph row, every series resampled from the adaptive
/// rows' samples (`at`).
fn connection_row_between<'a>(
    source: &FixedRow,
    at: impl Fn(usize) -> &'a MeshLinkSample,
) -> MeshLinkSample {
    let (FixedRow::Copy(like)
    | FixedRow::Between {
        rows: [_, like], ..
    }) = *source;
    let mut sample = at(like).clone();
    let resample = |values: &mut [f32], get: &dyn Fn(&'a MeshLinkSample) -> &'a [f32]| {
        for (i, value) in values.iter_mut().enumerate() {
            *value = source.value(|row| get(at(row))[i]);
        }
    };
    resample(&mut sample.gate, &|s| &s.gate);
    resample(&mut sample.structure, &|s| &s.structure);
    resample(&mut sample.weir, &|s| &s.weir);
    resample(&mut sample.segment_flows, &|s| &s.segment_flows);
    for k in 0..2 {
        resample(&mut sample.cells[k], &|s| &s.cells[k]);
        resample(&mut sample.segment_stages[k], &|s| &s.segment_stages[k]);
    }
    // One `Culvert Groups` row per culvert group.
    if let Some(culvert) = &mut sample.culvert {
        for (group, row) in culvert.iter_mut().enumerate() {
            resample(row, &|s| {
                s.culvert
                    .as_ref()
                    .and_then(|rows| rows.get(group))
                    .map_or(&[0.0; 5][..], |c| &c[..])
            });
        }
    }
    sample
}

/// The computation row of each DSS Profile Output row: the row whose elapsed seconds it was
/// written at (the loop writes a profile row only at a step start or end).
fn profile_computation_rows(profile: &[f64], computation: &[f64]) -> Result<Vec<usize>, String> {
    let mut rows = Vec::with_capacity(profile.len());
    let mut at = 0;
    for &seconds in profile {
        while at < computation.len() && computation[at] != seconds {
            at += 1;
        }
        if at == computation.len() {
            return Err(format!(
                "a profile row at {seconds} s is not on a computation row"
            ));
        }
        rows.push(at);
    }
    Ok(rows)
}

#[cfg(test)]
mod region_rows_tests {
    use super::check_region_rows;
    use crate::model::{RegionBlock, RegionOutput};

    fn regions(base: usize, adaptive: usize, count: usize) -> RegionOutput {
        let block = |rows: usize| RegionBlock {
            series: std::array::from_fn(|_| vec![0.0; rows * count]),
        };
        RegionOutput {
            count,
            blocks: [block(base), block(adaptive)],
        }
    }

    #[test]
    fn region_blocks_hold_one_row_per_output_row() {
        // A 10 h p06 window: 61 base rows, 900 adaptive rows, one region.
        assert!(check_region_rows(&regions(61, 900, 1), [61, 900]).is_ok());
        assert!(check_region_rows(&regions(61, 900, 3), [61, 900]).is_ok());
        let extra = check_region_rows(&regions(62, 900, 1), [61, 900]).unwrap_err();
        assert!(
            extra.contains("Base Output") && extra.contains("62"),
            "{extra}"
        );
        let short = check_region_rows(&regions(61, 899, 1), [61, 900]).unwrap_err();
        assert!(short.contains("DSS Adaptive"), "{short}");
    }
}

#[cfg(test)]
mod default_row_rule_tests {
    use super::{FixedSource, fixed_source, writes_start_row};

    const H: f64 = 3600.0;

    /// HEC-RAS 7.0.2, a 292,677-cell rain-on-grid plan with a 30-min hydrograph interval: 120-s
    /// steps end at 0.4667 h (1,680 s), then the ladder doubles to a 240-s step ending at 0.5333 h.
    /// Native writes adaptive rows at 0 h and 0.5333 h only.
    #[test]
    fn a_doubled_step_writes_no_start_row_for_an_instant_past_two_thirds_of_the_step_taken() {
        let taken = Some(120.0 / H);
        let predicted = (120.0 / H) as f32;
        assert!(!writes_start_row(1800.0, 1680.0, 1920.0, taken, predicted));
        // Within two thirds of the step taken the row before the instant is written.
        assert!(writes_start_row(1740.0, 1680.0, 1920.0, taken, predicted));
        // The same instant after a 240-s step: no doubling, the start row as before.
        assert!(writes_start_row(
            1800.0,
            1680.0,
            1920.0,
            Some(240.0 / H),
            (240.0 / H) as f32
        ));
        // Before the first step there is no step taken to judge with.
        assert!(writes_start_row(1800.0, 1680.0, 1920.0, None, predicted));
    }

    /// The skip band still applies: more than 7.2 s past the start and at most 6.12 s before the
    /// end, no start row, doubled or not.
    #[test]
    fn the_skip_band_writes_no_start_row() {
        for taken in [None, Some(10.0 / H), Some(20.0 / H)] {
            assert!(!writes_start_row(15.0, 0.0, 20.0, taken, (20.0 / H) as f32));
        }
        // 6.82 s before the end the row is kept at a constant step.
        assert!(writes_start_row(
            13.18,
            0.0,
            20.0,
            Some(20.0 / H),
            (20.0 / H) as f32
        ));
    }

    /// The step a restart file records as the ladder's start (`DwPlanFields::step_hours`): the
    /// 20 s base, 30 min mapping, three-doubling ladder starts at 225/22 s, the hours bits of
    /// HEC-RAS 7.0.2's file (0x3f6745d1745d1746).
    #[test]
    fn the_ladder_starting_step_in_hours_has_the_native_bits() {
        use crate::adaptive::{NativeCourantControls, NativeStepController};
        let settings = NativeCourantControls {
            minimum: 0.45,
            maximum: 1.0,
            count_to_double: 4,
            max_doublings: 3,
            max_halvings: 4,
        };
        let clock = NativeStepController::new(settings, 20, 1800).unwrap();
        assert_eq!(clock.next_seconds(), 225.0 / 22.0);
        assert_eq!(clock.next_hours().to_bits(), 0x3f67_45d1_745d_1746);
        assert_eq!(clock.save_state(), (0, 0));
    }

    /// With no start row the fixed row lies between the earlier adaptive row and the step end.
    /// Native's fixed 0.5-h row of the plan above is the 0-h row moved toward the 0.5333-h row
    /// by 0.9375: region WSE Max 1078.4062 and 1912.125 give 1860.0176 ft, WSE Avg 1078.4062 and
    /// 1312.584 give 1297.9479 ft.
    #[test]
    fn the_fixed_row_interpolates_between_the_written_rows() {
        let FixedSource::Between(weight) = fixed_source(1800.0, 0.0, 1920.0) else {
            panic!("an instant 1800 s from the earlier row and 120 s from the end interpolates");
        };
        assert_eq!(weight, 0.9375);
        let lerp = |lo: f64, hi: f64| ((1.0 - weight) * lo + weight * hi) as f32;
        assert!((lerp(1078.4062, 1912.125) - 1860.0176).abs() < 2e-4);
        assert!((lerp(1078.4062, 1312.584) - 1297.9479).abs() < 2e-4);
        // Snapping still checks the earlier row first.
        assert_eq!(fixed_source(1805.0, 1800.0, 1920.0), FixedSource::Lower);
        assert_eq!(fixed_source(1915.0, 1680.0, 1920.0), FixedSource::End);
        assert_eq!(
            fixed_source(1800.0, 1680.0, 1920.0),
            FixedSource::Between(0.5)
        );
    }
}

#[cfg(test)]
mod courant_loop_tests {
    use super::{
        AdaptiveSchedule, SHORT_STEP_SECONDS, UNQUALIFIED_SHORT_STEP, clock_step,
        courant_connections_refused, short_step_check, short_step_stop,
    };
    use crate::adaptive::{NativeCourantControls, NativeStepController};
    use fast_unsteady_bundle::hdf::{H5, Value};
    use fast_unsteady_results::time::parse_interval;
    use std::path::{Path, PathBuf};

    /// 11 h: an instant of both blocks, the 1-min hydrograph and the 1-hour profile.
    const INSTANT: f64 = 39_600.0;

    /// The assumed rule's row at a step end `a` seconds before the next instant, after a step of `dt`
    /// seconds, decided alike by the hydrograph and the profile block.
    fn native_row(a: f64, dt: f64) -> bool {
        let decisions = [60, 3600].map(|interval| {
            let mut block = AdaptiveSchedule {
                next: INSTANT / 3600.0,
                ..AdaptiveSchedule::new(interval)
            };
            let dt = dt / 3600.0;
            block.writes_row((INSTANT - a) / 3600.0, dt, dt as f32)
        });
        assert_eq!(decisions[0], decisions[1], "both blocks decide alike");
        decisions[0]
    }

    /// The rule this replaces: a row at a step start only for an instant strictly inside the
    /// next step (`next` seconds), unless more than 7.2 s past the start and at most 6.12 s
    /// before the end.
    fn former_start_row(a: f64, next: f64) -> bool {
        a > 0.0 && a < next && !(a > 7.2 && next - a <= 6.12)
    }

    /// Stock p06 (BaldEagleDamBrk, HEC-RAS 7.0.2), the row at 39,280 s: the 40-s step is
    /// followed by a 20-s step, and the 1-min instant 39,300 s falls on its end. Native writes
    /// the row; the former rule, judged on the 20-s step, dropped it (7,527 rows, not 7,528).
    #[test]
    fn a_halving_keeps_the_p06_row_before_an_instant_on_the_new_step_end() {
        let mut block = AdaptiveSchedule {
            next: 39_300.0 / 3600.0,
            ..AdaptiveSchedule::new(60)
        };
        let dt = 40.0 / 3600.0;
        assert!(block.writes_row(39_280.0 / 3600.0, dt, dt as f32));
        assert!(!former_start_row(20.0, 20.0));
    }

    /// Halving, case 1: the instant on the end of the halved step, or beyond it up to
    /// (2 dt + 0.072 s)/3 of the step just taken. Native writes the row; the former rule did not.
    #[test]
    fn a_halving_keeps_the_row_for_an_instant_at_or_past_the_new_step_end() {
        for a in [20.0, 25.0, 26.65] {
            assert!(native_row(a, 40.0), "a = {a} s");
            assert!(!former_start_row(a, 20.0), "a = {a} s");
        }
        assert!(!native_row(26.75, 40.0), "past (2 dt + 0.072 s)/3");
    }

    /// Halving, case 2: the instant inside the halved step, in the former skip band (more than
    /// 7.2 s past the start, at most 6.12 s before the end).
    #[test]
    fn a_halving_keeps_the_row_for_an_instant_in_the_former_skip_band() {
        assert!(native_row(15.0, 40.0));
        assert!(!former_start_row(15.0, 20.0));
    }

    /// Doubling: native judges the row with the step just taken, so an instant past two thirds of
    /// it gets no row, although the doubled step contains it.
    #[test]
    fn a_doubling_writes_no_row_for_an_instant_past_two_thirds_of_the_step_taken() {
        assert!(!native_row(30.0, 20.0));
        assert!(
            former_start_row(30.0, 40.0),
            "the former rule wrote an extra row"
        );
    }

    /// Constant steps: the assumed threshold is (2 dt + 0.072 s)/3, not 7.2 s and 6.12 s. Above about
    /// 18.4 s the former rule wrote extra rows; below it, it dropped rows.
    #[test]
    fn constant_steps_follow_native_threshold_not_the_former_band() {
        assert!(!native_row(30.0, 40.0));
        assert!(former_start_row(30.0, 40.0), "extra row at 40-s steps");
        assert!(native_row(9.5, 15.0));
        assert!(!former_start_row(9.5, 15.0), "dropped row at 15-s steps");
        // Where both rules agree.
        for (a, dt) in [(20.0, 40.0), (5.0, 15.0), (12.0, 20.0)] {
            assert_eq!(
                native_row(a, dt),
                former_start_row(a, dt),
                "a = {a} s, dt = {dt} s"
            );
        }
    }

    /// A step end a few ulps short of an instant counts as reached: one row, and the instant
    /// advances by exactly one interval, so the next step end writes no second row.
    #[test]
    fn a_step_end_just_short_of_an_instant_writes_one_row() {
        for interval in [60, 3600] {
            let mut block = AdaptiveSchedule::new(interval);
            let instant = block.next;
            let short = f64::from_bits(instant.to_bits() - 3);
            let dt = 10.0 / 3600.0;
            assert!(block.writes_row(short, dt, dt as f32));
            assert_eq!(block.next, instant + block.interval);
            assert!(!block.writes_row(short + dt, dt, dt as f32));
        }
    }

    /// The hydrograph and instantaneous-profile intervals (seconds) from the `.b##` beside a
    /// native `.p##.hdf`, read as `DssIntervals::read` reads them.
    fn sidecar_intervals(result: &Path) -> (i64, i64) {
        let name = result
            .file_name()
            .and_then(|n| n.to_str())
            .expect("file name");
        let stem = name.strip_suffix(".hdf").expect("a .p##.hdf result");
        let (project, plan) = stem.rsplit_once(".p").expect("a .p## result");
        let sidecar = result.with_file_name(format!("{project}.b{plan}"));
        let text = std::fs::read(&sidecar).expect("the .b## sidecar beside the result");
        let text = String::from_utf8_lossy(&text);
        let read = |key: &str| {
            let value = text
                .lines()
                .filter_map(|line| line.split_once('='))
                .find_map(|(name, value)| (name.trim() == key).then_some(value))
                .expect("interval in the .b## sidecar");
            parse_interval(value).expect("interval")
        };
        (read("Hydrograph Interval"), read("Instantaneous Profile"))
    }

    /// Replay native's own Courant numbers through the engine's controller and clock, checking
    /// every computation row bitwise; then the engine's row schedule against native's DSS
    /// Adaptive Hydrograph Output and DSS Profile Output times. Returns the step count and the
    /// two blocks' row counts.
    fn replay(path: &Path) -> (usize, usize, usize) {
        const BLOCKS: &str = "Results/Unsteady/Output/Output Blocks";
        let h5 = H5::open(path).expect("open the native result");
        let settings = NativeCourantControls::read(&h5)
            .expect("Courant controls")
            .expect("a Courant plan");
        let info = h5.attrs("Plan Data/Plan Information").expect("plan");
        let interval = |name: &str| {
            parse_interval(info.get(name).and_then(Value::as_text).expect("interval"))
                .expect("interval")
        };
        // The ladder the switch runs, up to the assumed ladder period.
        let mut clock = NativeStepController::with_ladder(
            settings,
            interval("Computation Time Step Base"),
            interval("Base Output Interval"),
            crate::assumed_rules::AssumedRules::default(),
            true,
        )
        .expect("native ladder");
        let (_, days) = h5
            .f64_array(&format!("{BLOCKS}/Computation Block/Global/Time"))
            .expect("computation times");
        let (_, courant) = h5
            .f32_array(&format!(
                "{BLOCKS}/Computation Block/2D Global/2D Max Courant"
            ))
            .expect("Courant numbers");
        assert_eq!(days.len(), courant.len());
        assert_eq!(days[0], 0.0, "no warm-up rows");
        let span = (days[days.len() - 1] * 86_400.0).round() as i64;
        let end_ticks = clock.ticks(span).expect("window on the tick grid");
        let (hydrograph, profile) = sidecar_intervals(path);
        let mut blocks = [
            AdaptiveSchedule::new(hydrograph),
            AdaptiveSchedule::new(profile),
        ];
        let mut rows = [vec![0.0_f64], vec![0.0_f64]];
        let (mut ticks, mut hours) = (0_i64, 0.0_f64);
        for (row, (&day, &courant)) in days.iter().zip(&courant).enumerate().skip(1) {
            let predicted = clock.predicted_hours();
            let step = clock_step(&clock, ticks, hours, end_ticks, end_ticks, span);
            let at = step.end_hours / 24.0;
            assert_eq!(at.to_bits(), day.to_bits(), "computation row {row}");
            clock.accept(step.end, f64::from(courant));
            (ticks, hours) = (step.end, step.end_hours);
            for (block, rows) in blocks.iter_mut().zip(&mut rows) {
                if block.writes_row(hours, step.hours, predicted) {
                    rows.push(hours / 24.0);
                }
            }
        }
        assert_eq!(ticks, end_ticks);
        for (name, rows) in ["DSS Adaptive Hydrograph Output", "DSS Profile Output"]
            .iter()
            .zip(&rows)
        {
            let (_, native) = h5
                .f64_array(&format!("{BLOCKS}/{name}/Unsteady Time Series/Time"))
                .expect("block times");
            assert_eq!(rows.len(), native.len(), "{name} rows");
            for (i, (engine, native)) in rows.iter().zip(&native).enumerate() {
                // Equal values; time zero is -0 in the engine's blocks.
                assert!(
                    engine == native,
                    "{name} row {i}: {engine} against {native}"
                );
            }
        }
        (days.len() - 1, rows[0].len(), rows[1].len())
    }

    /// BaldEagleDamBrk p18c, one core, HEC-RAS 7.0.2 (result 91ff7f65…): 24,192 steps of
    /// 75/7 s, 6,913 adaptive hydrograph rows.
    #[test]
    #[ignore = "requires the p18c native result: set FAST_UNSTEADY_P18C_NATIVE"]
    fn p18c_native_clock_and_rows_replay() {
        let path = std::env::var_os("FAST_UNSTEADY_P18C_NATIVE")
            .map(PathBuf::from)
            .expect("set FAST_UNSTEADY_P18C_NATIVE to the p18c .p18.hdf, with its .b18 beside it");
        let (steps, hydrograph, _) = replay(&path);
        assert_eq!((steps, hydrograph), (24_192, 6_913));
    }

    /// Stock BaldEagleDamBrk p06, one core, HEC-RAS 7.0.2 (result 673c9069…): 20,620 steps with
    /// a doubling at 80 s and a halving at 39,280 s, 7,528 adaptive hydrograph rows. The former
    /// rule gave 7,527.
    #[test]
    #[ignore = "requires the stock p06 native result: set FAST_UNSTEADY_P06_NATIVE"]
    fn stock_p06_native_clock_and_rows_replay() {
        let path = std::env::var_os("FAST_UNSTEADY_P06_NATIVE")
            .map(PathBuf::from)
            .expect(
                "set FAST_UNSTEADY_P06_NATIVE to the stock p06 .p06.hdf, with its .b06 beside it",
            );
        let (steps, hydrograph, _) = replay(&path);
        assert_eq!((steps, hydrograph), (20_620, 7_528));
    }

    /// The CLI finds the stop in the engine's own error text, so a rewording that loses the key
    /// prefix fails here. The text says what the engine knows and what no HEC-RAS run held shows.
    #[test]
    fn the_short_step_stop_text_reads_back_as_its_key() {
        let error = short_step_stop(0.0123, 0.25);
        let (key, detail) =
            crate::route::run_time_stop(&error).expect("the stop reads back as a run-time stop");
        assert_eq!(key, UNQUALIFIED_SHORT_STEP);
        let start = "at simulation hour 0.0123 the Courant ladder would take a 0.2500 s step";
        assert!(detail.starts_with(start), "{detail}");
        assert!(detail.contains(", at or below 0.288 s."), "{detail}");
        assert!(detail.contains("is our assumption"), "{detail}");
        assert!(
            detail.contains("no HEC-RAS run held has a step this short"),
            "{detail}"
        );
    }

    /// The bound is derived, not typed: four times the row rule's 2e-5 h tolerance, which is
    /// 0.288 s. The step at the bound itself stops the run; a step a hair above it does not.
    #[test]
    fn a_step_of_0_288_seconds_or_less_stops_the_run() {
        assert!(
            (SHORT_STEP_SECONDS - 0.288).abs() < 1e-12,
            "{SHORT_STEP_SECONDS}"
        );
        for short in [SHORT_STEP_SECONDS, 0.2879, 0.25, 0.125, 0.0] {
            let stop = short_step_check(1.5, short).expect_err("a short step stops the run");
            assert!(stop.starts_with(UNQUALIFIED_SHORT_STEP), "{stop}");
        }
        for long in [SHORT_STEP_SECONDS * (1.0 + 1e-9), 0.2881, 0.5, 1.0, 40.0] {
            assert_eq!(short_step_check(1.5, long), Ok(()), "{long} s");
        }
    }

    /// The bound is where the row rule's doubled prediction stops mattering. With `a = T - t`
    /// the first test admits `a <= (2 dt + e) / 3` and the second `a < dt - e`; a step above
    /// four times `e` has the first below the second, so a prediction of `dt` or `2 dt`
    /// gives one answer at every instant; a step below it has instants where they differ.
    #[test]
    fn the_doubled_prediction_changes_a_row_only_at_or_below_the_bound() {
        const GRID: usize = 40_000;
        // Count the instants, `a` seconds before the schedule's next one T = 10 h, where a
        // prediction of `dt` and one of `2 dt` give different answers. `a` runs over (0, 2 dt]
        // in equal parts; the instants the rule's first test takes (`a <= 1e-6 h`) are skipped.
        let differing = |dt_s: f64| -> usize {
            let dt = dt_s / 3600.0;
            let mut count = 0;
            for i in 0..GRID {
                let a = (i as f64 + 0.5) / GRID as f64 * 2.0 * dt_s / 3600.0;
                let t = 10.0 - a;
                if t + 1e-6 >= 10.0 {
                    continue;
                }
                let row = |predicted: f64| {
                    let mut schedule = AdaptiveSchedule {
                        interval: 10.0,
                        next: 10.0,
                    };
                    schedule.writes_row(t, dt, predicted as f32)
                };
                if row(dt) != row(2.0 * dt) {
                    count += 1;
                }
            }
            count
        };
        for above in [1.1 * SHORT_STEP_SECONDS, 0.5, 1.0, 5.0] {
            assert_eq!(differing(above), 0, "a {above} s step");
        }
        for below in [0.9 * SHORT_STEP_SECONDS, 0.25, 0.1] {
            assert!(differing(below) > 0, "a {below} s step");
        }
    }

    /// The ladder's own clock reaches the stop: a 1 s base step halved twice is 0.25 s, so the
    /// run stops there, and a 5 s base step halved twice (1.25 s) never does.
    #[test]
    fn the_stop_fires_on_the_first_step_the_ladder_halves_to_or_below_0_288_seconds() {
        let controls = NativeCourantControls {
            minimum: 0.3,
            maximum: 1.0,
            count_to_double: 1,
            max_doublings: 0,
            max_halvings: 2,
        };
        let walk = |base: i64| {
            let mut clock = NativeStepController::new(controls, base, 60).expect("a ladder");
            let mut steps = Vec::new();
            loop {
                steps.push(clock.next_seconds());
                if short_step_check(0.0, clock.next_seconds()).is_err() {
                    return (steps, true);
                }
                let before = clock.next_seconds();
                // A Courant number above the maximum halves the next step, down to the limit.
                clock.accept(clock.next_ticks(), 5.0);
                if clock.next_seconds() == before {
                    return (steps, false);
                }
            }
        };
        assert_eq!(walk(1), (vec![1.0, 0.5, 0.25], true));
        assert_eq!(walk(5), (vec![5.0, 2.5, 1.25], false));
    }

    #[test]
    fn courant_loop_admits_only_plans_without_connections() {
        assert_eq!(courant_connections_refused(0, false, 0), Ok(()));
        let prefix = "Courant stepping is qualified for 2D-only plans without connections";
        for (mesh_links, pool, same_mesh, names) in [
            (1, false, 0, "1 two-mesh connection(s)"),
            (0, true, 0, "a storage-area connection"),
            // Only a driver that records no same-mesh rows (multirate screening, the VRAM
            // driver) passes a same-mesh count; the diffusion-wave loop passes 0.
            (0, false, 1, "1 same-mesh connection(s)"),
            (
                2,
                true,
                3,
                "2 two-mesh connection(s), a storage-area connection, 3 same-mesh connection(s)",
            ),
        ] {
            let refused = courant_connections_refused(mesh_links, pool, same_mesh).unwrap_err();
            assert_eq!(refused, format!("{prefix}; the plan has {names}"));
        }
    }

    #[test]
    fn a_connection_row_inside_a_step_is_linear_between_its_adaptive_rows() {
        use super::{FixedRow, MeshLinkSample, connection_row_between, fixed_rows};
        let sample = |v: f32| MeshLinkSample {
            breach: None,
            gate: [v; 6],
            culvert: Some(vec![[v + 1.0; 5], [v + 1.5; 5]]),
            structure: [v + 2.0; 5],
            weir: [v + 3.0; 9],
            segment_flows: vec![v + 4.0],
            cells: [vec![v + 5.0], vec![v + 6.0; 2]],
            segment_stages: [vec![v + 7.0], vec![v + 8.0]],
        };
        let rows = [sample(0.0), sample(8.0)];
        let days = |seconds: &[f64]| -> Vec<f64> { seconds.iter().map(|s| s / 86400.0).collect() };
        // Adaptive rows at 0 and 40 s; a fixed instant on each and one at 20 s, inside the step.
        let sources = fixed_rows(&days(&[0.0, 40.0]), &days(&[0.0, 20.0, 40.0]));
        assert_eq!(sources[0], FixedRow::Copy(0));
        assert_eq!(sources[2], FixedRow::Copy(1));
        let middle = connection_row_between(&sources[1], |row| &rows[row]);
        assert_eq!(middle.gate, [4.0; 6]);
        assert_eq!(middle.culvert, Some(vec![[5.0; 5], [5.5; 5]]));
        assert_eq!(middle.structure, [6.0; 5]);
        assert_eq!(middle.weir, [7.0; 9]);
        assert_eq!(middle.segment_flows, [8.0]);
        assert_eq!(middle.cells, [vec![9.0], vec![10.0; 2]]);
        assert_eq!(middle.segment_stages, [[11.0], [12.0]]);
    }

    #[test]
    fn profile_rows_take_the_computation_row_of_their_time() {
        use super::profile_computation_rows;
        let computation = [0.0, 20.0, 40.0, 80.0, 120.0];
        assert_eq!(
            profile_computation_rows(&[0.0, 0.0, 40.0, 120.0], &computation),
            Ok(vec![0, 0, 2, 4])
        );
        assert!(profile_computation_rows(&[0.0, 60.0], &computation).is_err());
        assert!(profile_computation_rows(&[40.0, 20.0], &computation).is_err());
    }
}
