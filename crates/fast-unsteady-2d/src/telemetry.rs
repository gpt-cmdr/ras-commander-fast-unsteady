//! Observer-only counters for steps the 2D engines accept without a trace in the results.
//!
//! None of these feeds back into a solution: each is read at a point where the engine has
//! already decided, so a run with the counters is bitwise the run without them.

use fast_unsteady_fd1d::engine::EngineTelemetry;

/// 1D/2D lateral coupling sweeps of a coupled run, over its main steps.
///
/// A step's retry loop ends at `retries == maximum` *before* the flow error is evaluated, so a
/// step that spent every retry looks the same in the results as one that converged on its last.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CouplingTally {
    /// Main steps run with retries enabled (`1D-2D Maximum Iterations > 0`).
    pub steps: u64,
    /// Solves a retry discarded, summed over the steps (the native `Last Iteration` excess).
    pub discarded_sweeps: u64,
    /// Steps whose retry loop ended at the maximum.
    pub steps_at_retry_cap: u64,
    /// Of those, steps whose flow error was still above tolerance when the cap ended the loop.
    pub steps_unconverged_at_cap: u64,
}

impl CouplingTally {
    /// Records one main step. `unconverged_at_cap` is the flow-error verdict taken when the
    /// loop ended at the cap (`None` when it did not).
    pub(crate) fn record(&mut self, retries: u32, maximum: u32, unconverged_at_cap: Option<bool>) {
        if maximum == 0 {
            return;
        }
        self.steps += 1;
        self.discarded_sweeps += u64::from(retries);
        if retries == maximum {
            self.steps_at_retry_cap += 1;
            self.steps_unconverged_at_cap += u64::from(unconverged_at_cap == Some(true));
        }
    }
}

/// SWE-ELM outer sweeps: a step that reaches the pressure-solve limit keeps its last iterate
/// whether or not the stage tolerance was met (`StepOutcome::converged` is the only record).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SweepTally {
    /// Steps taken (warm-up included).
    pub steps: u64,
    /// Steps accepted at the sweep cap with the stage tolerance unmet.
    pub sweep_cap_hits: u64,
}

impl SweepTally {
    pub(crate) fn observe(&mut self, converged: bool) {
        self.steps += 1;
        self.sweep_cap_hits += u64::from(!converged);
    }
}

/// What a routed 2D solve reports; a field is `None` on a route that has no such path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolveTelemetry {
    pub coupling: Option<CouplingTally>,
    /// The coupled run's finite-difference reach: its counters and unconverged-step count.
    pub coupled_river: Option<(EngineTelemetry, usize)>,
    pub swe_elm: Option<SweepTally>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupling_tally_counts_steps_that_exhaust_their_retries() {
        let mut t = CouplingTally::default();
        t.record(0, 3, None); // converged at once
        t.record(2, 3, None); // converged on a retry
        t.record(3, 3, Some(true)); // cap ended the loop with the error above tolerance
        t.record(3, 3, Some(false)); // cap coincided with convergence
        t.record(0, 0, None); // retries disabled: not counted
        assert_eq!(
            t,
            CouplingTally {
                steps: 4,
                discarded_sweeps: 8,
                steps_at_retry_cap: 2,
                steps_unconverged_at_cap: 1,
            }
        );
    }

    #[test]
    fn sweep_tally_counts_steps_accepted_at_the_cap() {
        let mut t = SweepTally::default();
        t.observe(true);
        t.observe(false);
        t.observe(false);
        assert_eq!(
            t,
            SweepTally {
                steps: 3,
                sweep_cap_hits: 2
            }
        );
    }
}
