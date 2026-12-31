//! Uniform benchmark-window truncation and stderr progress reporting across all solver routes.
//!
//! Both switches are off by default and change nothing when unset.
//!
//! `--stop-after-hours` (and the backwards-compatible fallback [`STOP_AFTER_HOURS_ENV`]) ends a
//! simulation cleanly at the first time step reaching or exceeding `t0 + hours * 3600`, so a
//! short window of any route (1D FD, 1D FV, 2D DW, 2D SWE-ELM, coupled 1D/2D) can be timed and
//! compared side by side. A plan whose simulation window is shorter than the requested hours is
//! refused fail-closed ([`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`]). A truncated run is never
//! qualified: it lists [`TRUNCATED_WINDOW_KEY`] among its unqualified features.
//!
//! [`PROGRESS_ENV`] prints a one-line heartbeat to stderr about once a minute;
//! [`request_json_progress`] (`solve --progress`) prints JSON lines ([`PROGRESS_SCHEMA`]) to
//! stderr about once a second instead, keeping stdout clean for the final JSON receipt.

use crate::time::{self, Instant as SimInstant, StepInterval};
use fast_unsteady_bundle::PlanInfo;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Environment fallback for `--stop-after-hours`: a positive finite number of simulated hours.
pub const STOP_AFTER_HOURS_ENV: &str = "FAST_UNSTEADY_STOP_AFTER_HOURS";
/// CLI flag that caps the simulated window to a positive finite number of hours.
pub const STOP_AFTER_HOURS_FLAG: &str = "--stop-after-hours";
/// `1` prints a progress heartbeat line to stderr about once a minute.
pub const PROGRESS_ENV: &str = "FAST_UNSTEADY_PROGRESS";
/// The unqualified-feature key of a run cut short by `--stop-after-hours` /
/// [`STOP_AFTER_HOURS_ENV`].
pub const TRUNCATED_WINDOW_KEY: &str = "run.truncated_window";
/// The refusal key when `--stop-after-hours` / [`STOP_AFTER_HOURS_ENV`] exceeds the plan's
/// simulation duration.
pub const STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY: &str = "run.stop_after_hours_exceeds_window";

/// The schema of each `solve --progress` line on stderr.
pub const PROGRESS_SCHEMA: &str = "fast-unsteady-progress/v1";

const HEARTBEAT: Duration = Duration::from_secs(60);
const JSON_INTERVAL: Duration = Duration::from_secs(1);

static JSON_PROGRESS: AtomicBool = AtomicBool::new(false);

/// `solve --progress`: the time loops of this process print JSON lines ([`PROGRESS_SCHEMA`]),
/// about one a second, to stderr in place of the heartbeat.
pub fn request_json_progress() {
    JSON_PROGRESS.store(true, Ordering::Relaxed);
}

/// Whether `solve --progress` JSON progress lines were requested in this process.
pub fn json_progress_requested() -> bool {
    JSON_PROGRESS.load(Ordering::Relaxed)
}

/// Whether [`PROGRESS_ENV`] is `1`; unset, empty, or `0` is off, and any other value is an error.
pub fn progress_env_enabled() -> Result<bool, String> {
    parse_env_switch(PROGRESS_ENV, std::env::var_os(PROGRESS_ENV).as_deref())
}

fn parse_env_switch(name: &str, value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// Parse and validate a `--stop-after-hours` or [`STOP_AFTER_HOURS_ENV`] string: finite and
/// strictly positive.
pub fn parse_stop_after_hours_str(source: &str, text: &str) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|hours| hours.is_finite() && *hours > 0.0)
        .ok_or_else(|| format!("{source} must be a positive finite number of hours, not {text:?}"))
}

/// The requested stop from [`STOP_AFTER_HOURS_ENV`], in hours; `None` when unset or empty.
pub fn stop_after_hours_from_env() -> Result<Option<f64>, String> {
    parse_stop_after_hours_os(std::env::var_os(STOP_AFTER_HOURS_ENV).as_deref())
}

fn parse_stop_after_hours_os(value: Option<&OsStr>) -> Result<Option<f64>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let text = value.to_str().ok_or_else(|| {
        format!("{STOP_AFTER_HOURS_ENV} must be a positive finite number of hours, not {value:?}")
    })?;
    parse_stop_after_hours_str(STOP_AFTER_HOURS_ENV, text).map(Some)
}

/// Ceiling of a positive `f64` that snaps values within `1e-9` relative tolerance of a whole
/// integer back to that integer (e.g. `0.07 * 3600.0 = 252.00000000000003` -> `252`).
fn snap_ceil(value: f64) -> i64 {
    let nearest = value.round();
    if (value - nearest).abs() <= 1e-9 * value.abs().max(1.0) && nearest >= 1.0 {
        nearest as i64
    } else {
        value.ceil() as i64
    }
}

/// Fail-closed check that the plan window `[start, end]` is at least `hours` long.
pub fn validate_stop_after_window(
    start: SimInstant,
    end: SimInstant,
    hours: f64,
) -> Result<(), String> {
    if !hours.is_finite() || hours <= 0.0 {
        return Err(format!(
            "{STOP_AFTER_HOURS_FLAG} must be a positive finite number of hours, not {hours}"
        ));
    }
    let duration = end - start;
    if duration <= 0 {
        return Err(format!(
            "{STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY}: plan simulation window is empty ({duration} s)"
        ));
    }
    let requested_s = hours * 3600.0;
    if !requested_s.is_finite() || requested_s > duration as f64 + 1e-9 {
        return Err(format!(
            "{STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY}: stop-after-hours {hours} h exceeds the plan \
             simulation duration ({:.4} h)",
            duration as f64 / 3600.0
        ));
    }
    Ok(())
}

/// The stopped end instant for a fixed-step window `start..=end` with computation interval `step`:
/// the first computation step reaching or exceeding `start + hours * 3600` (clamped to `end`).
///
/// Refuses fail-closed with [`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`] when the plan's simulation
/// duration is shorter than `hours`.
pub fn capped_end_step_aligned(
    start: SimInstant,
    end: SimInstant,
    step: StepInterval,
    hours: f64,
) -> Result<SimInstant, String> {
    validate_stop_after_window(start, end, hours)?;
    let duration = end - start;
    let requested_s = hours * 3600.0;
    let capped_s = if let Some(dt_s) = step.whole_seconds() {
        let steps = snap_ceil(requested_s / dt_s as f64).max(1);
        steps.saturating_mul(dt_s).min(duration)
    } else {
        // Fractional step in milliseconds: pick the smallest whole-second duration >= requested_s
        // that is a whole multiple of `step`, clamped to `duration`.
        let min_s = snap_ceil(requested_s).max(1).min(duration);
        let mut s = min_s;
        while s < duration && !step.divides(s) {
            s += 1;
        }
        s.min(duration)
    };
    Ok(start + capped_s)
}

/// The stopped end instant for a Courant-stepped window `start..=end`: the first whole second
/// reaching or exceeding `start + hours * 3600` (clamped to `end`).
///
/// Refuses fail-closed with [`STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY`] when the plan's simulation
/// duration is shorter than `hours`.
pub fn capped_end_courant(
    start: SimInstant,
    end: SimInstant,
    hours: f64,
) -> Result<SimInstant, String> {
    validate_stop_after_window(start, end, hours)?;
    let duration = end - start;
    let capped_s = snap_ceil(hours * 3600.0).max(1).min(duration);
    Ok(start + capped_s)
}

/// Compute the fail-closed step-aligned end instant for a plan from its [`PlanInfo`].
pub fn capped_end_for_plan(plan: &PlanInfo, hours: f64) -> Result<SimInstant, String> {
    let start = time::parse_datetime(&plan.simulation_start)?;
    let end = time::parse_datetime(&plan.simulation_end)?;
    let step = StepInterval::parse(&plan.computation_interval)?;
    capped_end_step_aligned(start, end, step, hours)
}

/// Validate that a plan's simulation window is at least `hours` long (before route dispatch).
pub fn validate_plan_duration(plan: &PlanInfo, hours: f64) -> Result<(), String> {
    let start = time::parse_datetime(&plan.simulation_start)?;
    let end = time::parse_datetime(&plan.simulation_end)?;
    validate_stop_after_window(start, end, hours)
}

/// The heartbeat / JSON progress emitter of one time loop.
///
/// Inert unless [`PROGRESS_ENV`] is `1` or [`request_json_progress`] (`solve --progress`) was
/// called. Always writes to stderr only, never stdout. Also marks [`crate::phases::loop_starts`],
/// [`crate::phases::step`], and [`crate::phases::loop_ends`] on the solving thread's clock.
pub struct Progress {
    on: bool,
    json: bool,
    total_hours: f64,
    started: Instant,
    printed: Instant,
    steps: u64,
    sim_hours: f64,
    step_seconds: f64,
}

impl Progress {
    /// Start the loop clock; call after the warm-up, just before the first modeled step.
    pub fn start(total_seconds: i64) -> Result<Self, String> {
        let on_env = progress_env_enabled()?;
        let json = json_progress_requested();
        crate::phases::loop_starts();
        let now = Instant::now();
        let progress = Self {
            on: on_env || json,
            json,
            total_hours: total_seconds as f64 / 3600.0,
            started: now,
            printed: now,
            steps: 0,
            sim_hours: 0.0,
            step_seconds: 0.0,
        };
        if json {
            eprintln!("{}", progress.json_line(0.0, false));
        } else if progress.on {
            eprintln!(
                "[progress] loop start, window {:.2} h",
                progress.total_hours
            );
        }
        Ok(progress)
    }

    /// Count one accepted step that reached `sim_hours`.
    pub fn step(&mut self, sim_hours: f64, step_seconds: f64) {
        crate::phases::step();
        if !self.on {
            return;
        }
        self.steps += 1;
        self.sim_hours = sim_hours;
        self.step_seconds = step_seconds;
        let interval = if self.json { JSON_INTERVAL } else { HEARTBEAT };
        if self.printed.elapsed() >= interval {
            self.printed = Instant::now();
            let wall_s = self.started.elapsed().as_secs_f64();
            if self.json {
                eprintln!("{}", self.json_line(wall_s, false));
            } else {
                eprintln!("{}", self.line(wall_s));
            }
        }
    }

    /// Print the closing line with the loop totals and close the loop phase.
    pub fn finish(&self) {
        if self.json {
            let wall_s = self.started.elapsed().as_secs_f64();
            eprintln!("{}", self.json_line(wall_s, true));
        } else if self.on && self.steps > 0 {
            eprintln!("{} done", self.line(self.started.elapsed().as_secs_f64()));
        }
        crate::phases::loop_ends();
    }

    /// Every number is finite, so the text is JSON without an encoder.
    fn json_line(&self, wall_s: f64, done: bool) -> String {
        format!(
            "{{\"schema\":\"{PROGRESS_SCHEMA}\",\"sim_hours\":{},\"total_hours\":{},\
             \"steps\":{},\"step_seconds\":{},\"wall_seconds\":{wall_s:.3},\"done\":{done}}}",
            self.sim_hours, self.total_hours, self.steps, self.step_seconds,
        )
    }

    fn line(&self, wall_s: f64) -> String {
        format!(
            "[progress] sim_h={:.2}/{:.2} steps={} dt={}s wall_s={wall_s:.1} ms_per_step={:.1}",
            self.sim_hours,
            self.total_hours,
            self.steps,
            self.step_seconds,
            wall_s * 1000.0 / self.steps.max(1) as f64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_json_line_holds_the_loop_totals() {
        let now = Instant::now();
        let progress = Progress {
            on: true,
            json: true,
            total_hours: 6.0,
            started: now,
            printed: now,
            steps: 90,
            sim_hours: 3.0,
            step_seconds: 120.0,
        };
        assert_eq!(
            progress.json_line(1.5, false),
            "{\"schema\":\"fast-unsteady-progress/v1\",\"sim_hours\":3,\"total_hours\":6,\
             \"steps\":90,\"step_seconds\":120,\"wall_seconds\":1.500,\"done\":false}"
        );
    }

    #[test]
    fn stop_after_hours_is_off_unset_and_refuses_nonpositive_or_nonfinite_values() {
        let parse = |text: &str| parse_stop_after_hours_os(Some(OsStr::new(text)));
        assert_eq!(parse_stop_after_hours_os(None), Ok(None));
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("2.5"), Ok(Some(2.5)));
        for bad in ["0", "-0", "-1", "nan", "NaN", "inf", "-inf", "six"] {
            let error = parse(bad).unwrap_err();
            assert!(error.contains(STOP_AFTER_HOURS_ENV), "{bad}: {error}");
            let flag_err = parse_stop_after_hours_str(STOP_AFTER_HOURS_FLAG, bad).unwrap_err();
            assert!(
                flag_err.contains(STOP_AFTER_HOURS_FLAG),
                "{bad}: {flag_err}"
            );
        }
    }

    #[test]
    fn capped_end_refuses_duration_shorter_than_requested_hours_and_aligns_steps() {
        let step_30 = StepInterval::from(30);
        // Exact multiple of step and output interval:
        assert_eq!(
            capped_end_step_aligned(100, 100 + 86_400, step_30, 6.0),
            Ok(21_700)
        );
        // Exact match with plan duration is allowed (not shorter than requested hours):
        assert_eq!(
            capped_end_step_aligned(100, 100 + 7200, step_30, 2.0),
            Ok(100 + 7200)
        );
        // Non-multiple of step rounds up to the first step reaching/exceeding t0 + hours * 3600:
        // 0.01 h = 36 s -> first 30 s step reaching/exceeding 36 s is 60 s.
        assert_eq!(capped_end_step_aligned(0, 7200, step_30, 0.01), Ok(60));
        // Very small positive hours -> at least 1 step:
        assert_eq!(capped_end_step_aligned(0, 7200, step_30, 1e-9), Ok(30));
        // Float rounding near exact integer second (0.07 * 3600 = 252.00000000000003) stays 252:
        assert_eq!(
            capped_end_step_aligned(0, 7200, StepInterval::from(1), 0.07),
            Ok(252)
        );
        // Fail-closed when plan duration is shorter than requested hours:
        for too_long in [2.001, 3.0, 24.0, 1e300] {
            let err = capped_end_step_aligned(100, 100 + 7200, step_30, too_long).unwrap_err();
            assert!(
                err.contains(STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY),
                "{too_long}: {err}"
            );
            let err_c = capped_end_courant(100, 100 + 7200, too_long).unwrap_err();
            assert!(
                err_c.contains(STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY),
                "{too_long}: {err_c}"
            );
        }
    }

    #[test]
    fn progress_env_switch_rejects_invalid_values() {
        assert_eq!(parse_env_switch(PROGRESS_ENV, None), Ok(false));
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new(""))),
            Ok(false)
        );
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new("0"))),
            Ok(false)
        );
        assert_eq!(
            parse_env_switch(PROGRESS_ENV, Some(OsStr::new("1"))),
            Ok(true)
        );
        let err = parse_env_switch(PROGRESS_ENV, Some(OsStr::new("yes"))).unwrap_err();
        assert!(err.contains(PROGRESS_ENV), "{err}");
    }
}
