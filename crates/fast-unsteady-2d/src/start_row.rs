//! The first output row of an imposed-flow boundary line.
//!
//! In ten retained HEC-RAS 7.0.2 plan results (five one-area plans without connections, and
//! BaldEagleDamBrk plans 03, 05, 06, 17 and 18) the first output row of a line that carries a
//! hydrograph reports one of two values, set by two plan inputs:
//!
//! * `1D-2D Number of Warmup Steps` above zero, or `2D Initial Conditions Ramp Up Time (hrs)`
//!   equal to zero: the hydrograph's start value, unramped (1000 cfs for a 1000 cfs hydrograph;
//!   499.99997 cfs, the float32 sum of the faces, for a 500 cfs one);
//! * no warmup steps and a ramp above zero: 0 cfs.
//!
//! Row 1 is the plain hydrograph in both cases. A line whose flow is computed from a stage keeps
//! its computed first-row flow; the rule does not apply to it. The dry faces of a line report
//! +0.0 when there are no warmup steps and -0.0 when there are, on the first row only.
//! The first row's `Time` is +0.0 when there are warmup steps and -0.0 when there are none.
//!
//! An area without a connection, no warmup steps and a zero ramp follows the rule too: HEC-RAS
//! 7.0.2 reports the unramped start value on the first row of the m012k benchmark mesh (12,926
//! cells, two inflow lines of 74.98 and 116.77 cfs, rain on grid) on both its diffusion-wave and
//! SWE-ELM runs, with +0.0 on the dry faces.
//!
//! An area without a connection takes the warmup steps and follows the rule like the others
//! (Chippewa_2D derivatives and a rain-on-grid plan, HEC-RAS 7.0.2). No retained result covers two
//! cases: warmup steps beside a 1D reach, which the area does not take here, and a plan that starts
//! from a restart file. By default the first keeps 0 on the first row, with -0.0 in its `Time`;
//! `--experimental-first-row-rule` applies the rule to it as an assumption. A restart start is refused before the run. The routine that sets the first-row
//! values is not identified.

/// What an imposed-flow line reports as its flow on the first output row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartFlows {
    /// 0 on every face.
    Zero,
    /// The discharge the joint warmup left on the faces. The warmup ends at the full hydrograph
    /// value, so this is the start value.
    Warmed,
    /// The hydrograph's start value, split over the faces at the stage of the first row. The
    /// run has no joint warmup that leaves it on the faces.
    Unramped,
}

/// How the first output row reports an imposed-flow line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StartRow {
    pub flows: StartFlows,
    /// A face that carries no flow reports +0.0 instead of -0.0 on the first row.
    pub dry_face_positive: bool,
}

impl StartRow {
    /// The rule for one area.
    ///
    /// `count` is the plan's `1D-2D Number of Warmup Steps`, `ramp_seconds` the area's
    /// initial-conditions ramp, and `warmed` whether the run takes the joint warmup steps in this
    /// area, so its faces carry the full hydrograph value afterwards.
    pub(crate) fn of(count: usize, ramp_seconds: i64, warmed: bool) -> Self {
        let flows = if count == 0 && ramp_seconds > 0 {
            StartFlows::Zero
        } else if warmed && count > 0 {
            StartFlows::Warmed
        } else {
            StartFlows::Unramped
        };
        Self {
            flows,
            dry_face_positive: count == 0,
        }
    }

    /// The rule as a run applies it. `connected` says whether the joint warmup runs in the area.
    /// Where a plan has warmup steps the area does not take, no retained result covers the first
    /// row: it then reports 0 (+0.0) unless `unverified` asks for the rule there too.
    pub(crate) fn of_run(
        count: usize,
        ramp_seconds: i64,
        connected: bool,
        unverified: bool,
    ) -> Self {
        if !connected && !unverified && count > 0 {
            return Self {
                flows: StartFlows::Zero,
                dry_face_positive: true,
            };
        }
        Self::of(count, ramp_seconds, connected)
    }

    /// The rule of a run that starts from a prior water surface: the start value, unramped,
    /// with +0.0 on a dry face (a retained 7.0.2 result, one area without connections).
    pub(crate) fn prior_start() -> Self {
        Self {
            flows: StartFlows::Unramped,
            dry_face_positive: true,
        }
    }

    /// The way the boundary-line writer reports the first row.
    pub(crate) fn first_row(self) -> FlowRow {
        match self.flows {
            StartFlows::Zero => FlowRow::Zero,
            StartFlows::Warmed | StartFlows::Unramped => FlowRow::Start {
                dry_face_positive: self.dry_face_positive,
            },
        }
    }
}

/// How an imposed-flow line is written on one output row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlowRow {
    /// After a solve, a face that carries no flow reports -0.0.
    Later,
    /// A dry, unfed step skipped the solve. A zero-flow line still reports +0.0.
    DryStep,
    /// The first row reports 0 (+0.0) on every face.
    Zero,
    /// The first row reports the face flow as a later row does, except that a dry face reports
    /// +0.0 when `dry_face_positive`.
    Start { dry_face_positive: bool },
}

impl FlowRow {
    /// The host and device writers both have the accepted step's diagnostics.
    pub(crate) fn after_step(step: Option<&fast_unsteady_results::twod::AreaIteration>) -> Self {
        if step.is_some_and(|s| s.outer == 0 && s.status == 0 && s.residual.1 == -1) {
            Self::DryStep
        } else {
            Self::Later
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i64 = 3600;

    /// Each retained result: the plan's count, the area's ramp in seconds, whether the run takes
    /// the joint warmup in the area, and the first row the rule gives.
    #[test]
    fn the_rule_reproduces_the_ten_retained_results() {
        let check = |count, ramp, warmed, flows, dry_face_positive| {
            let row = StartRow::of(count, ramp, warmed);
            assert_eq!(row.flows, flows);
            assert_eq!(row.dry_face_positive, dry_face_positive);
        };
        // Five one-area plans without connections (fixed and Courant steps, with and without
        // rain, a 20 s base) and a direct upstream reach.
        check(0, HOUR, false, StartFlows::Zero, true);
        check(0, 20 * HOUR, false, StartFlows::Zero, true);
        // A same-mesh connection, bridge connections and two linked meshes, each with 20 steps.
        check(20, 20 * HOUR, true, StartFlows::Warmed, false);
        check(20, HOUR, true, StartFlows::Warmed, false);
        // A same-mesh connection with no warmup steps and no ramp.
        check(0, 0, false, StartFlows::Unramped, true);
    }

    #[test]
    fn warmup_steps_or_a_zero_ramp_report_the_start_value() {
        assert_eq!(StartRow::of(20, HOUR, false).flows, StartFlows::Unramped);
        assert_eq!(StartRow::of(0, 0, false).flows, StartFlows::Unramped);
        assert_eq!(StartRow::of(20, 0, true).flows, StartFlows::Warmed);
        assert_eq!(StartRow::of(0, HOUR, false).flows, StartFlows::Zero);
    }

    #[test]
    fn cases_without_a_retained_result_report_zero_unless_asked() {
        for (count, ramp) in [(20, HOUR), (20, 0)] {
            let row = StartRow::of_run(count, ramp, false, false);
            assert_eq!(row.first_row(), FlowRow::Zero, "{count} {ramp}");
            assert!(row.dry_face_positive);
            let asked = StartRow::of_run(count, ramp, false, true);
            assert_eq!(asked, StartRow::of(count, ramp, false), "{count} {ramp}");
        }
        // The cases the retained results cover follow the rule either way.
        for unverified in [false, true] {
            for (count, ramp, connected) in [
                (0, HOUR, false),
                (20, HOUR, true),
                (0, 0, true),
                (0, 0, false),
            ] {
                let row = StartRow::of_run(count, ramp, connected, unverified);
                assert_eq!(row, StartRow::of(count, ramp, connected), "{count} {ramp}");
            }
        }
    }

    #[test]
    fn a_prior_start_reports_the_start_value_with_positive_dry_faces() {
        assert_eq!(
            StartRow::prior_start().first_row(),
            FlowRow::Start {
                dry_face_positive: true
            }
        );
        assert_eq!(StartRow::prior_start().flows, StartFlows::Unramped);
    }

    #[test]
    fn the_writer_reads_the_rule_from_the_first_row() {
        assert_eq!(StartRow::of(0, HOUR, false).first_row(), FlowRow::Zero);
        assert_eq!(
            StartRow::of(0, 0, false).first_row(),
            FlowRow::Start {
                dry_face_positive: true
            }
        );
        assert_eq!(
            StartRow::of(20, HOUR, true).first_row(),
            FlowRow::Start {
                dry_face_positive: false
            }
        );
    }
}
