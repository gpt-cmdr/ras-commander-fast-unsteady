//! Fixed-step checkpoint scheduling and capture for standalone diffusion wave.

use crate::model::{Model, Output};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::restart::{DwRestart, encode_dw, validate_dw_template};
use fast_unsteady_bundle::restart_write::{
    RestartWritten, Timing, WriteRefusal, WriteRequest, file_name,
};
use fast_unsteady_results::time::{Instant, civil_from_days, stamp};
use std::path::Path;

pub(crate) const TEMPLATE_ENV: &str = "FAST_UNSTEADY_2D_RESTART_TEMPLATE";
// The compiled request carries decimal hours rounded to the writer's precision.
const TIME_TOLERANCE_SECONDS: f64 = 0.01;

#[derive(Debug)]
pub(crate) struct Target {
    pub elapsed_seconds: i64,
    pub name: String,
    pub outputs: RestartWritten,
}

#[derive(Debug)]
pub(crate) struct Checkpoint {
    pub elapsed_hours: f64,
    pub state: DwRestart,
}

#[derive(Debug, Default)]
pub struct RestartOutput {
    pub request: Option<WriteRequest>,
    pub refusal: Option<WriteRefusal>,
    pub files: Vec<(String, Vec<u8>)>,
    pub written: RestartWritten,
}

/// Plans and writes output using a verified layout template.
pub struct Writer {
    report: RestartOutput,
    template: Vec<u8>,
    dimensions: [usize; 3],
}

impl Writer {
    pub fn refused(self) -> RestartOutput {
        self.report
    }

    pub fn prepare(bundle: &Bundle, model: &mut Model, path: &Path) -> Option<Self> {
        let mut report = RestartOutput::default();
        let result = match WriteRequest::read(bundle) {
            Ok(None) => return None,
            Ok(Some(request)) => {
                report.request = Some(request);
                model.plan_restart_write(bundle, request)
            }
            Err(refusal) => Err(refusal),
        };
        let ready = result.and_then(|()| {
            let mesh = &model.geometry.areas[0].mesh;
            let dimensions = [mesh.cells.len(), mesh.face_points.len(), mesh.faces.len()];
            let template = std::fs::read(path).map_err(|error| {
                WriteRefusal::new(
                    "restart.write_2d_template",
                    format!("{}: {error}", path.display()),
                )
            })?;
            validate_dw_template(&template, &bundle.summary.file_version, dimensions)
                .map_err(|error| WriteRefusal::new("restart.write_2d_template", error))?;
            Ok((template, dimensions))
        });
        let (template, dimensions) = match ready {
            Ok(ready) => ready,
            Err(refusal) => {
                model.restart_targets.clear();
                report.refusal = Some(refusal);
                (Vec::new(), [0; 3])
            }
        };
        Some(Self {
            report,
            template,
            dimensions,
        })
    }

    pub fn finish(mut self, bundle: &Bundle, model: &Model, output: &Output) -> RestartOutput {
        if self.report.refusal.is_some() {
            return self.report;
        }
        let checkpoints = &output.areas[0].restart_checkpoints;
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
        for (target, checkpoint) in model.restart_targets.iter().zip(checkpoints) {
            let absolute = model.start + target.elapsed_seconds;
            let timing = Timing {
                elapsed_hours: checkpoint.elapsed_hours,
                following_hours: checkpoint.elapsed_hours + model.base_step_seconds as f64 / 3600.0,
                clock_hours: absolute.rem_euclid(86400) as f64 / 3600.0,
                date: [year as i32, month as i32, day as i32],
            };
            let file = match encode_dw(
                &self.template,
                &bundle.summary.file_version,
                self.dimensions,
                &timing,
                &checkpoint.state,
            ) {
                Ok(file) => file,
                Err(error) => {
                    return RestartOutput {
                        request: self.report.request,
                        refusal: Some(WriteRefusal::new("restart.write_2d_state", error)),
                        ..RestartOutput::default()
                    };
                }
            };
            self.report.files.push((target.name.clone(), file));
            self.report.written.at_time |= target.outputs.at_time;
            self.report.written.at_end |= target.outputs.at_end;
        }
        self.report
    }
}

fn step_seconds(hours: f64, step: i64, span: i64) -> Result<i64, WriteRefusal> {
    let seconds = hours * 3600.0;
    let aligned = (seconds / step as f64).round() * step as f64;
    if !aligned.is_finite() || (seconds - aligned).abs() > TIME_TOLERANCE_SECONDS {
        return Err(WriteRefusal::new(
            "restart.write_time_unaligned",
            format!("{hours} h is not on a {step} s computation step"),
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
            "the run window needs complete fixed computation steps",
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
}
