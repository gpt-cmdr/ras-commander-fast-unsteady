//! Opt-in development and benchmark switches for the 2D time loops.
//!
//! Backed by [`fast_unsteady_results::bench_window`] so `--stop-after-hours`,
//! [`STOP_AFTER_HOURS_ENV`], `--progress`, and [`PROGRESS_ENV`] behave uniformly across all 1D,
//! 2D, and coupled routes, while [`Progress`] also drives [`crate::step_stats`] for 2D probes.

pub use fast_unsteady_results::bench_window::{
    PROGRESS_ENV, PROGRESS_PHASES, PROGRESS_SCHEMA, ProgressPhase, ProgressSession,
    STOP_AFTER_HOURS_ENV, STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY, STOP_AFTER_HOURS_FLAG,
    TRUNCATED_WINDOW_KEY, WarmupGuard, capped_end_courant, capped_end_for_plan,
    capped_end_step_aligned, enter_warmup, enter_write_phase, parse_stop_after_hours_str,
    progress_env_enabled, request_json_progress, stop_after_hours_from_env, validate_plan_duration,
    validate_stop_after_window,
};

/// The heartbeat / JSON progress emitter of one 2D time loop, combined with [`crate::step_stats`]
/// for probe recording and step limits.
pub(crate) struct Progress {
    inner: fast_unsteady_results::bench_window::Progress,
}

impl Progress {
    /// Start the loop clock; call after the warm-up, just before the first modeled step.
    pub(crate) fn start(total_seconds: i64) -> Result<Self, String> {
        crate::step_stats::start()?;
        let inner = fast_unsteady_results::bench_window::Progress::start(total_seconds)?;
        Ok(Self { inner })
    }

    /// Count one accepted step that reached `sim_hours`.
    /// The error is [`crate::step_stats`]'s step limit.
    pub(crate) fn step(&mut self, sim_hours: f64, step_seconds: f64) -> Result<(), String> {
        crate::step_stats::accepted(sim_hours, step_seconds)?;
        self.inner.step(sim_hours, step_seconds);
        Ok(())
    }

    /// Print the closing line with the loop totals. The error is that of a probe, which has no
    /// output even at the end of the plan ([`crate::step_stats::finish`]).
    pub(crate) fn finish(&self) -> Result<(), String> {
        self.inner.finish();
        crate::step_stats::finish()
    }
}
