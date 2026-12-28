//! Checkpoint scheduling and capture for a standalone diffusion-wave area, written as native
//! Windows 7.0.2 DW restart files without a template.

use crate::model::Model;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::restart::{DwPlanFields, DwRestart, encode_dw};
use fast_unsteady_bundle::restart_write::{
    RestartWritten, Timing, WriteRefusal, WriteRequest, file_name,
};
use fast_unsteady_results::time::{Instant, civil_from_days, stamp};

// The compiled request carries decimal hours rounded to the writer's precision.
const TIME_TOLERANCE_SECONDS: f64 = 0.01;

#[derive(Debug)]
pub(crate) struct Target {
    pub elapsed_seconds: i64,
    pub name: String,
    pub outputs: RestartWritten,
}

/// The clock words of a checkpoint, as the solver keeps them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CheckpointClock {
    /// Running sum of the accepted steps, hours.
    pub elapsed_hours: f64,
    /// The elapsed hours after the step that follows the save.
    pub following_hours: f64,
    /// Hour of the day ([`DayClock`]).
    pub clock_hours: f64,
}

#[derive(Debug)]
pub(crate) struct Checkpoint {
    pub clock: CheckpointClock,
    pub state: DwRestart,
}

/// Hour of the day as native keeps it: hours since midnight of the start (24 for a start at
/// midnight), advanced by each accepted step and wrapped once it reaches 24.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DayClock(f64);

impl DayClock {
    pub fn new(start: Instant) -> Self {
        let seconds = start.rem_euclid(86_400);
        Self(if seconds == 0 {
            24.0
        } else {
            seconds as f64 / 3600.0
        })
    }

    pub fn advance(&mut self, hours: f64) {
        self.0 += hours;
        if self.0 >= 24.0 {
            self.0 -= 24.0;
        }
    }

    pub fn hours(self) -> f64 {
        self.0
    }
}

#[derive(Debug, Default)]
pub struct RestartOutput {
    pub request: Option<WriteRequest>,
    pub refusal: Option<WriteRefusal>,
    pub files: Vec<(String, Vec<u8>)>,
    pub written: RestartWritten,
}

/// Plans the writes a plan requests and encodes the captured checkpoints.
pub struct Writer {
    report: RestartOutput,
    plan: Option<DwPlanFields>,
    dimensions: [usize; 3],
}

impl Writer {
    /// `None` when the plan requests no restart output. A request this run cannot honour is kept
    /// as a refusal with no targets, so the solve runs unchanged and reports the omission.
    pub fn prepare(bundle: &Bundle, model: &mut Model) -> Option<Self> {
        let mut report = RestartOutput::default();
        let result = match WriteRequest::read(bundle) {
            Ok(None) => return None,
            Ok(Some(request)) => {
                report.request = Some(request);
                model.plan_restart_write(bundle, request)
            }
            Err(refusal) => Err(refusal),
        };
        let mesh = &model.geometry.areas[0].mesh;
        let dimensions = [mesh.cells.len(), mesh.face_points.len(), mesh.faces.len()];
        let plan = match result {
            Ok(plan) => Some(plan),
            Err(refusal) => {
                model.restart_targets.clear();
                report.refusal = Some(refusal);
                None
            }
        };
        Some(Self {
            report,
            plan,
            dimensions,
        })
    }

    /// What [`Self::prepare`] and a completed solve would report, without solving: the request,
    /// the refusal if any, and in `written` the outputs the writer will produce. `None` when the
    /// plan requests no restart output.
    pub fn planned(bundle: &Bundle, model: &Model) -> Option<RestartOutput> {
        let mut report = RestartOutput::default();
        match WriteRequest::read(bundle) {
            Ok(None) => return None,
            Ok(Some(request)) => {
                report.request = Some(request);
                match model.restart_write_plan(bundle, request) {
                    Ok((_, targets)) => {
                        for target in &targets {
                            report.written.at_time |= target.outputs.at_time;
                            report.written.at_end |= target.outputs.at_end;
                        }
                    }
                    Err(refusal) => report.refusal = Some(refusal),
                }
            }
            Err(refusal) => report.refusal = Some(refusal),
        }
        Some(report)
    }

    /// Give up the planned writes: the driver that runs the plan cannot capture them.
    pub fn refuse(mut self, refusal: WriteRefusal) -> RestartOutput {
        if self.report.refusal.is_none() {
            self.report.refusal = Some(refusal);
        }
        self.report
    }

    /// Encode the checkpoints the solve captured, one per planned write.
    #[cfg_attr(
        not(any(feature = "faer", feature = "mkl-link")),
        expect(dead_code, reason = "only consumed by a compiled-in solve backend")
    )]
    pub(crate) fn finish(
        mut self,
        bundle: &Bundle,
        model: &Model,
        checkpoints: &[Checkpoint],
    ) -> RestartOutput {
        let Some(plan) = self.plan else {
            return self.report;
        };
        if checkpoints.len() != model.restart_targets.len() {
            self.report.refusal = Some(WriteRefusal::new(
                "restart.write_2d_missing_step",
                "the solve did not capture every requested checkpoint",
            ));
            return self.report;
        }
        let start_day = model.start.div_euclid(86400);
        let start_midnight = model.start.rem_euclid(86400) == 0;
        let (year, month, day) = civil_from_days(start_day - i64::from(start_midnight));
        let mut files = Vec::with_capacity(checkpoints.len());
        for (target, checkpoint) in model.restart_targets.iter().zip(checkpoints) {
            let timing = Timing {
                elapsed_hours: checkpoint.clock.elapsed_hours,
                following_hours: checkpoint.clock.following_hours,
                clock_hours: checkpoint.clock.clock_hours,
                date: [year as i32, month as i32, day as i32],
            };
            match encode_dw(
                &bundle.summary.file_version,
                self.dimensions,
                &plan,
                &timing,
                &checkpoint.state,
            ) {
                Ok(file) => files.push((target.name.clone(), file)),
                Err(error) => {
                    self.report.refusal = Some(WriteRefusal::new("restart.write_2d_state", error));
                    return self.report;
                }
            }
            self.report.written.at_time |= target.outputs.at_time;
            self.report.written.at_end |= target.outputs.at_end;
        }
        self.report.files = files;
        self.report
    }
}

fn step_seconds(hours: f64, step: i64, span: i64) -> Result<i64, WriteRefusal> {
    let seconds = hours * 3600.0;
    let aligned = (seconds / step as f64).round() * step as f64;
    if !aligned.is_finite() || (seconds - aligned).abs() > TIME_TOLERANCE_SECONDS {
        return Err(WriteRefusal::new(
            "restart.write_time_unaligned",
            format!("{hours} h is not on a {step} s step boundary"),
        ));
    }
    if aligned < step as f64 || aligned > span as f64 {
        return Err(WriteRefusal::new(
            "restart.write_time_range",
            format!("{hours} h is outside the computation steps in the run window"),
        ));
    }
    Ok(aligned as i64)
}

/// The writes of `request` in a run from `start` to `end`. `step` is the interval every write
/// time must fall on: the base computation interval of a fixed-step plan, the output interval of
/// a Courant-stepped plan (whose steps always end on it).
pub(crate) fn targets(
    request: WriteRequest,
    start: Instant,
    end: Instant,
    step: i64,
    project: &str,
    plan: &str,
) -> Result<Vec<Target>, WriteRefusal> {
    let span = end - start;
    if step <= 0 || span < step || span % step != 0 {
        return Err(WriteRefusal::new(
            "restart.write_time_range",
            "the run window needs complete computation steps",
        ));
    }
    let timed = request
        .fixed_hours
        .map(|hours| step_seconds(hours, step, span))
        .transpose()?;
    let at_end = request.at_end.then_some(span);
    let mut targets: Vec<Target> = Vec::with_capacity(2);
    for elapsed_seconds in timed
        .into_iter()
        .chain(at_end.filter(|end| Some(*end) != timed))
    {
        targets.push(Target {
            elapsed_seconds,
            name: file_name(project, plan, &stamp(start + elapsed_seconds))?,
            outputs: RestartWritten {
                at_time: timed == Some(elapsed_seconds),
                at_end: at_end == Some(elapsed_seconds),
            },
        });
    }
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_results::time::parse_datetime;

    fn target(hours: f64, at_end: bool) -> Result<Vec<Target>, WriteRefusal> {
        let start = parse_datetime("02APR2019 00:00:00").unwrap();
        targets(
            WriteRequest {
                fixed_hours: Some(hours),
                at_end,
            },
            start,
            start + 1200,
            30,
            "Project",
            "02",
        )
    }

    #[test]
    fn a_step_aligned_time_can_also_be_the_end_write() {
        let targets = target(0.333333, true).unwrap();
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].elapsed_seconds, 1200);
        assert_eq!(targets[0].name, "Project.p02.02APR2019 0020.rst");
        assert_eq!(
            targets[0].outputs,
            RestartWritten {
                at_time: true,
                at_end: true
            }
        );
    }

    #[test]
    fn an_off_grid_or_out_of_window_time_is_refused() {
        assert_eq!(
            target(605.0 / 3600.0, false).unwrap_err().key,
            "restart.write_time_unaligned"
        );
        for seconds in [0.0, 1230.0] {
            assert_eq!(
                target(seconds / 3600.0, false).unwrap_err().key,
                "restart.write_time_range"
            );
        }
    }

    #[test]
    fn the_day_clock_starts_at_24_for_midnight_and_wraps() {
        let midnight = parse_datetime("02APR2019 00:00:00").unwrap();
        let mut clock = DayClock::new(midnight);
        assert_eq!(clock.hours(), 24.0);
        let step = 120.0 / 3600.0;
        clock.advance(step);
        // Native's words: (24 + h) - 24, not h.
        assert_eq!(
            clock.hours().to_bits(),
            ((24.0 + step) - 24.0_f64).to_bits()
        );
        for _ in 0..9 {
            clock.advance(step);
        }
        assert!((clock.hours() - 1200.0 / 3600.0).abs() < 1e-12);

        let late = parse_datetime("02APR2019 23:50:00").unwrap();
        let mut clock = DayClock::new(late);
        assert!((clock.hours() - (23.0 + 50.0 / 60.0)).abs() < 1e-12);
        clock.advance(1200.0 / 3600.0);
        assert!((clock.hours() - 10.0 / 60.0).abs() < 1e-12);
    }
}
