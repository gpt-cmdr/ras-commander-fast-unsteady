//! Where the wall time of one solve goes, for its receipt.
//!
//! Backed by [`fast_unsteady_results::phases`] so every route (1D FD, 1D FV, 2D DW, 2D SWE-ELM,
//! and coupled 1D/2D) shares the same thread-local phase clock.

pub use fast_unsteady_results::phases::{Entered, Phase, Seconds, enter, so_far, take};

#[cfg(test)]
pub(crate) use fast_unsteady_results::phases::{loop_ends, loop_starts, step};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    const TICK: Duration = Duration::from_millis(20);

    #[test]
    fn nested_phases_do_not_overlap_and_add_up_to_no_more_than_the_wall_time() {
        take();
        let started = Instant::now();
        {
            let _model = enter(Phase::Model);
            std::thread::sleep(TICK);
            {
                let _geometry = enter(Phase::Geometry);
                std::thread::sleep(TICK);
            }
        }
        {
            let _run = enter(Phase::Session);
            std::thread::sleep(TICK);
            loop_starts();
            std::thread::sleep(TICK);
            step();
            step();
            loop_ends();
            std::thread::sleep(TICK);
        }
        let wall = started.elapsed().as_secs_f64();
        let seconds = take();
        let parts = [
            seconds.geometry_read,
            seconds.model_build,
            seconds.session,
            seconds.time_loop,
            seconds.teardown,
        ];
        assert!(parts.iter().all(|&s| s >= TICK.as_secs_f64()), "{parts:?}");
        assert!(parts.iter().sum::<f64>() <= wall, "{parts:?} in {wall}");
        assert_eq!(seconds.steps, 2);
        assert!(seconds.loop_timed);
        assert_eq!(take(), Seconds::default());
    }

    #[test]
    fn a_loop_outside_a_session_counts_its_steps_only() {
        take();
        loop_starts();
        step();
        loop_ends();
        assert_eq!(
            take(),
            Seconds {
                steps: 1,
                ..Seconds::default()
            }
        );
    }
}
