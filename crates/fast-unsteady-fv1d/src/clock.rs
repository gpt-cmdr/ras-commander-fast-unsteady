//! Fixed-step Q1D plan clock.

use fast_unsteady_bundle::BundleSummary;
use fast_unsteady_fd1d::libm::powf;
use fast_unsteady_results::time::{Instant, parse_datetime, parse_interval};

#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    dt_hours: f64,
    step_seconds: i64,
    warmup_steps: usize,
    simulation_steps: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct StepTime {
    pub dt_seconds: f64,
    pub elapsed_hours: f64,
    pub warmup: bool,
}

impl Schedule {
    /// Initial-flow weight used to limit increases in structure discharge during warm-up.
    pub fn warmup_rating_weight(&self, step: usize) -> f32 {
        let stages = self.warmup_steps;
        let remaining = stages.saturating_sub(step);
        let split = stages / 3;
        if stages < 10 || remaining < split {
            return 0.0;
        }
        let ratio = powf((remaining - split) as f32, 0.3) / powf((stages - split) as f32, 0.3);
        if ratio >= 0.9 {
            let offset = ratio - 0.9;
            let curved = (powf(ratio, 0.5) * offset) / 0.1;
            let linear = (1.0 - offset / 0.1) * ratio;
            curved + linear
        } else {
            let end = ((remaining - split) as f32 / split as f32).clamp(0.0, 1.0);
            ratio * end
        }
    }

    /// Reads the fixed computation interval and the 1D warm-up count.
    pub fn read(bundle: &BundleSummary) -> Result<Self, String> {
        let plan = &bundle.plan;
        let step_seconds = parse_interval(&plan.computation_interval)?;
        let duration =
            parse_datetime(&plan.simulation_end)? - parse_datetime(&plan.simulation_start)?;
        if duration < 0 || duration % step_seconds != 0 {
            return Err("Q1D simulation window must be a whole number of computation steps".into());
        }
        let simulation_steps = usize::try_from(duration / step_seconds)
            .map_err(|_| "Q1D simulation step count does not fit usize")?;
        let warmup_steps = bundle
            .plan_parameters
            .get("1D-2D Number of Warmup Steps")
            .and_then(|value| value.as_f64())
            .filter(|&value| value >= 0.0 && value <= f64::from(u32::MAX) && value.fract() == 0.0)
            .ok_or("missing or invalid Q1D warm-up step count")?
            as usize;

        Ok(Self {
            dt_hours: step_seconds as f64 / 3600.0,
            step_seconds,
            warmup_steps,
            simulation_steps,
        })
    }

    /// Total modeled simulation span in seconds (excluding warm-up).
    pub fn simulation_seconds(&self) -> i64 {
        (self.simulation_steps as i64).saturating_mul(self.step_seconds)
    }

    /// Shortens the simulation schedule to end at `end` (must lie on the computation step grid and
    /// not exceed the plan's original window).
    pub fn cap_window(&mut self, start: Instant, end: Instant) -> Result<(), String> {
        let duration = end - start;
        if duration < 0 || self.step_seconds <= 0 || duration % self.step_seconds != 0 {
            return Err(
                "capped Q1D simulation window must be a whole number of computation steps".into(),
            );
        }
        let steps = usize::try_from(duration / self.step_seconds)
            .map_err(|_| "Q1D simulation step count does not fit usize")?;
        if steps > self.simulation_steps {
            return Err(format!(
                "{}: capped window ({steps} steps) exceeds plan window ({} steps)",
                fast_unsteady_results::bench_window::STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY,
                self.simulation_steps
            ));
        }
        self.simulation_steps = steps;
        Ok(())
    }

    /// Steps in solve order. Inlet lookup stays at zero hours during warm-up.
    pub fn steps(self) -> impl Iterator<Item = StepTime> {
        let mut elapsed_hours = 0.0;
        (0..self.warmup_steps)
            .map(|_| true)
            .chain((0..self.simulation_steps).map(|_| false))
            .map(move |warmup| {
                if !warmup {
                    elapsed_hours += self.dt_hours;
                }
                StepTime {
                    dt_seconds: 3600.0 * self.dt_hours,
                    elapsed_hours,
                    warmup,
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_schedule(
        step_seconds: i64,
        warmup_steps: usize,
        simulation_steps: usize,
    ) -> Schedule {
        Schedule {
            dt_hours: step_seconds as f64 / 3600.0,
            step_seconds,
            warmup_steps,
            simulation_steps,
        }
    }

    #[test]
    fn cap_window_shortens_simulation_steps_and_preserves_warmup() {
        let start = parse_datetime("01Jan2020 00:00:00").unwrap();
        let mut sched = sample_schedule(300, 3, 24); // 2 h at 5 min
        assert_eq!(sched.simulation_seconds(), 7200);

        // Cap to 0.5 h (1800 s = 6 steps).
        sched.cap_window(start, start + 1800).unwrap();
        assert_eq!(sched.simulation_seconds(), 1800);
        let steps: Vec<_> = sched.steps().collect();
        assert_eq!(steps.len(), 3 + 6);
        assert_eq!(steps.iter().filter(|s| s.warmup).count(), 3);
        assert_eq!(steps.iter().filter(|s| !s.warmup).count(), 6);
        assert!((steps.last().unwrap().elapsed_hours - 0.5).abs() < 1e-12);
    }

    #[test]
    fn cap_window_refuses_exceeding_original_window_or_unaligned_end() {
        let start = parse_datetime("01Jan2020 00:00:00").unwrap();
        let mut sched = sample_schedule(300, 0, 12); // 1 h at 5 min

        let err = sched.cap_window(start, start + 3900).unwrap_err();
        assert!(
            err.starts_with(
                fast_unsteady_results::bench_window::STOP_AFTER_HOURS_EXCEEDS_WINDOW_KEY
            ),
            "{err}"
        );
        // Unchanged on error.
        assert_eq!(sched.simulation_seconds(), 3600);

        assert!(sched.cap_window(start, start + 450).is_err());
        assert!(sched.cap_window(start, start - 300).is_err());
    }
}
