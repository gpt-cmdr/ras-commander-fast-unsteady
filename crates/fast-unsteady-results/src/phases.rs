//! Where the wall time of one solve goes, for its receipt.
//!
//! Always compiled: a few clock reads a run, unlike per-step profilers. The clock is the solving
//! thread's own, so concurrent solves in an ensemble keep theirs apart. A phase that runs inside
//! another takes its time out of the outer one, so the phases never overlap and their sum never
//! exceeds the wall time.

use std::cell::RefCell;
use std::time::Instant;

/// The parts of a run that are timed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Reading the geometry (mesh, property tables), or taking it from a cache.
    Geometry,
    /// Everything else that builds the model from the bundle.
    Model,
    /// Setting up the run: solver analysis, device session, initial state and warm-up.
    Session,
    /// The time loop.
    Loop,
    /// From the last step to the engine's return, but for [`Phase::Results`]: final read-back,
    /// tallies, freeing the session.
    Teardown,
    /// Building the result tree.
    Results,
}

const PHASES: usize = 6;

#[derive(Default)]
struct Clock {
    /// Seconds of each phase, without the phases nested in it.
    own: [f64; PHASES],
    /// The open phases, outermost first: its start and the seconds nested phases took.
    open: Vec<(Phase, Instant, f64)>,
    steps: u64,
    /// True once [`loop_starts`] transitioned an active [`Phase::Session`] into [`Phase::Loop`].
    loop_timed: bool,
}

thread_local! {
    static CLOCK: RefCell<Clock> = RefCell::default();
}

impl Clock {
    fn enter(&mut self, phase: Phase) {
        self.open.push((phase, Instant::now(), 0.0));
    }

    fn leave(&mut self) {
        let Some((phase, started, nested)) = self.open.pop() else {
            return;
        };
        let whole = started.elapsed().as_secs_f64();
        self.own[phase as usize] += (whole - nested).max(0.0);
        if let Some(outer) = self.open.last_mut() {
            outer.2 += whole;
        }
    }

    /// End the innermost phase and start `next` in its place, when that phase is `from`.
    fn pass(&mut self, from: Phase, next: Phase) -> bool {
        if self.open.last().is_some_and(|open| open.0 == from) {
            self.leave();
            self.enter(next);
            true
        } else {
            false
        }
    }
}

/// A phase that lasts until this is dropped.
#[must_use = "the phase ends when this is dropped"]
pub struct Entered(());

impl Drop for Entered {
    fn drop(&mut self) {
        CLOCK.with_borrow_mut(Clock::leave);
    }
}

/// Enter `phase` on this thread.
pub fn enter(phase: Phase) -> Entered {
    CLOCK.with_borrow_mut(|clock| clock.enter(phase));
    if phase == Phase::Results {
        crate::bench_window::enter_write_phase();
    }
    Entered(())
}

/// The time loop starts: the session is set up.
pub fn loop_starts() {
    CLOCK.with_borrow_mut(|clock| {
        if clock.pass(Phase::Session, Phase::Loop) {
            clock.loop_timed = true;
        }
    });
}

/// The time loop accepted a step.
pub fn step() {
    CLOCK.with_borrow_mut(|clock| clock.steps += 1);
}

/// The time loop has ended.
pub fn loop_ends() {
    CLOCK.with_borrow_mut(|clock| {
        clock.pass(Phase::Loop, Phase::Teardown);
    });
}

/// The seconds of each phase of one solve.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Seconds {
    pub geometry_read: f64,
    pub model_build: f64,
    pub session: f64,
    pub time_loop: f64,
    pub teardown: f64,
    pub result_tree: f64,
    /// Accepted steps of the time loop.
    pub steps: u64,
    /// Whether the time loop was explicitly timed inside an active session.
    pub loop_timed: bool,
}

/// The phases this thread has timed since the last [`take`], which starts the next solve's.
pub fn take() -> Seconds {
    seconds(&CLOCK.take())
}

/// The phases this thread has timed so far, and goes on timing.
pub fn so_far() -> Seconds {
    CLOCK.with_borrow(seconds)
}

fn seconds(clock: &Clock) -> Seconds {
    let of = |phase: Phase| clock.own[phase as usize];
    Seconds {
        geometry_read: of(Phase::Geometry),
        model_build: of(Phase::Model),
        session: of(Phase::Session),
        time_loop: of(Phase::Loop),
        teardown: of(Phase::Teardown),
        result_tree: of(Phase::Results),
        steps: clock.steps,
        loop_timed: clock.loop_timed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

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
