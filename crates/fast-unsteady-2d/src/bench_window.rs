//! Opt-in development and benchmark switches for the 2D diffusion-wave time loops.
//!
//! Both are off by default and change nothing when unset.
//!
//! [`STOP_AFTER_HOURS_ENV`] ends the simulation early, so a short window of a large mesh can be
//! timed and compared with the same leading rows of a full reference result. A truncated run is
//! never qualified: it lists [`TRUNCATED_WINDOW_KEY`] among its unqualified features.
//!
//! [`PROGRESS_ENV`] prints a one-line heartbeat to stderr about once a minute;
//! [`request_json_progress`] prints a JSON line about once a second instead.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A positive number of simulated hours after which the 2D diffusion-wave run ends.
pub const STOP_AFTER_HOURS_ENV: &str = "FAST_UNSTEADY_STOP_AFTER_HOURS";
/// `1` prints a progress line to stderr about once a minute.
pub const PROGRESS_ENV: &str = "FAST_UNSTEADY_PROGRESS";
/// The unqualified-feature key of a run that [`STOP_AFTER_HOURS_ENV`] cut short.
pub const TRUNCATED_WINDOW_KEY: &str = "run.truncated_window";

/// The schema of each `solve --progress` line.
pub const PROGRESS_SCHEMA: &str = "fast-unsteady-progress/v1";

const HEARTBEAT: Duration = Duration::from_secs(60);
const JSON_INTERVAL: Duration = Duration::from_secs(1);

static JSON_PROGRESS: AtomicBool = AtomicBool::new(false);

/// `solve --progress`: the time loops of this process print JSON lines, about one a second, in
/// place of the heartbeat.
pub fn request_json_progress() {
    JSON_PROGRESS.store(true, Ordering::Relaxed);
}

/// The requested stop, in hours; `None` when the variable is unset or empty.
pub fn stop_after_hours_from_env() -> Result<Option<f64>, String> {
    parse_stop_after_hours(std::env::var_os(STOP_AFTER_HOURS_ENV).as_deref())
}

fn parse_stop_after_hours(value: Option<&OsStr>) -> Result<Option<f64>, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    value
        .to_str()
        .and_then(|text| text.trim().parse::<f64>().ok())
        .filter(|hours| hours.is_finite() && *hours > 0.0)
        .map(Some)
        .ok_or_else(|| {
            format!(
                "{STOP_AFTER_HOURS_ENV} must be a positive finite number of hours, not {value:?}"
            )
        })
}

/// The end of the window `start..end` (seconds) capped at `hours`, or `None` when the cap does
/// not shorten it. The capped window must hold a whole number of output intervals.
pub(crate) fn capped_end(
    start: i64,
    end: i64,
    output_seconds: i64,
    hours: f64,
) -> Result<Option<i64>, String> {
    let seconds = (hours * 3600.0).round();
    if seconds >= (end - start) as f64 {
        return Ok(None);
    }
    let seconds = seconds as i64;
    if seconds <= 0 || output_seconds <= 0 || seconds % output_seconds != 0 {
        return Err(format!(
            "{STOP_AFTER_HOURS_ENV}={hours} gives a {seconds} s window, not a whole number of \
             {output_seconds} s output intervals"
        ));
    }
    Ok(Some(start + seconds))
}

/// The heartbeat of one time loop. Inert unless [`PROGRESS_ENV`] is `1` or JSON lines were
/// requested.
pub(crate) struct Progress {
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
    pub(crate) fn start(total_seconds: i64) -> Result<Self, String> {
        crate::step_stats::start()?;
        let now = Instant::now();
        let json = JSON_PROGRESS.load(Ordering::Relaxed);
        let progress = Self {
            on: crate::env_switch(PROGRESS_ENV)? || json,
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
    /// The error is [`crate::step_stats`]'s step limit.
    pub(crate) fn step(&mut self, sim_hours: f64, step_seconds: f64) -> Result<(), String> {
        crate::step_stats::accepted(sim_hours, step_seconds)?;
        if !self.on {
            return Ok(());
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
        Ok(())
    }

    /// Print the closing line with the loop totals. The error is that of a probe, which has no
    /// output even at the end of the plan ([`crate::step_stats::finish`]).
    pub(crate) fn finish(&self) -> Result<(), String> {
        if self.json {
            let wall_s = self.started.elapsed().as_secs_f64();
            eprintln!("{}", self.json_line(wall_s, true));
        } else if self.on && self.steps > 0 {
            eprintln!("{} done", self.line(self.started.elapsed().as_secs_f64()));
        }
        crate::step_stats::finish()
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
        let parse = |text: &str| parse_stop_after_hours(Some(OsStr::new(text)));
        assert_eq!(parse_stop_after_hours(None), Ok(None));
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("2.5"), Ok(Some(2.5)));
        for bad in ["0", "-1", "nan", "inf", "six"] {
            let error = parse(bad).unwrap_err();
            assert!(error.contains(STOP_AFTER_HOURS_ENV), "{error}");
        }
    }

    #[test]
    fn the_cap_shortens_only_a_longer_window_and_keeps_whole_output_intervals() {
        assert_eq!(capped_end(100, 100 + 86_400, 3600, 6.0), Ok(Some(21_700)));
        assert_eq!(capped_end(100, 100 + 7200, 3600, 2.0), Ok(None));
        assert_eq!(capped_end(100, 100 + 7200, 3600, 1e300), Ok(None));
        assert!(capped_end(0, 86_400, 3600, 1.5).is_err());
        assert!(capped_end(0, 86_400, 3600, 1e-9).is_err());
    }
}
