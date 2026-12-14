//! Critical-boundary time slicing.
//!
//! Native `us_flow_time_` asks `us_time_window_hydro_crit_` for a slice count after the
//! boundary values have been updated to the end of the base step. Each flow hydrograph with a
//! `Critical Flow` threshold compares its end value with the node's current flow; each
//! prescribed lateral hydrograph compares the two ordinates of the interval that holds the end
//! time. A change above the threshold requests `trunc(change / threshold) + 1` slices; the count
//! is the largest request, capped at 100. Two or more slices replace the base step with that
//! many equal steps, each solved, accounted and reported as its own computation row.

use crate::Refusal;
use crate::model::Model;

/// Native upper bound on the boundary-requested slice count.
const MAX_SLICES: u32 = 100;

/// Whether any boundary carries a critical-change threshold.
pub(crate) fn enabled(m: &Model) -> bool {
    m.bc.flow.iter().any(|h| h.critical.is_some())
        || m.lateral_inflow
            .iter()
            .any(crate::lateral_inflow::Inflow::has_critical)
}

/// Slice count for a base step ending at the float32 hour clock `t_end`, from the step-start
/// flows `q`. Values below two mean the base step is solved whole.
pub(crate) fn count(m: &Model, q: &[f32], t_end: f32) -> u32 {
    let flow = m.bc.flow.iter().map(|h| h.slice_request(q[h.node], t_end));
    let lateral = m.lateral_inflow.iter().map(|i| i.slice_request(t_end));
    flow.chain(lateral).max().unwrap_or(0).min(MAX_SLICES)
}

/// Whether the engine's step loop requests two or more slices at any base step.
///
/// Replays the loop's clock: the base step ends at the float32 hour of the double-precision
/// elapsed time, the first step asks only after a warm-up (native skips the first call), and a
/// request above one slice is what the engine turns into a sliced step. `request(previous,
/// t_end)` is the largest boundary request for the step that starts at the float32 hour
/// `previous` and ends at `t_end`.
fn replay(
    steps: usize,
    dt_whole_s: i64,
    warmup_steps: u32,
    request: impl Fn(f32, f32) -> u32,
) -> bool {
    let dt_h = dt_whole_s as f64 / 3600.0;
    let mut t_h = 0.0f64;
    let mut previous = 0.0f32;
    for s in 1..=steps {
        if (s > 1 || warmup_steps > 0) && request(previous, (t_h + dt_h) as f32) > 1 {
            return true;
        }
        t_h += dt_h;
        previous = t_h as f32;
    }
    false
}

/// Refuses at model build the plans that `check_supported` would refuse in the step loop, so
/// `capabilities` and `solve` give one verdict.
///
/// The step loop calls `check_supported` only at the first base step that requests two or more
/// slices. That step is predicted here from the boundary data: each flow hydrograph compares its
/// value at the step end with the node's flow, taken as the hydrograph value at the previous step
/// end (the boundary imposes it); each prescribed lateral hydrograph compares ordinates only. A
/// plan whose boundaries never cross the threshold still solves unsliced, as the native does.
/// The prediction ignores the solved node flow's departure from the imposed value, so a step
/// whose change sits within that departure of the threshold can still be refused in the step
/// loop; that refusal is typed and identical.
pub(crate) fn preflight(m: &Model) -> Result<(), Refusal> {
    if !enabled(m) {
        return Ok(());
    }
    let Err(refusal) = check_supported(m) else {
        return Ok(());
    };
    let p = &m.params;
    let sliced = replay(m.steps, p.dt_whole_s, p.warmup_steps, |previous, t_end| {
        let flow =
            m.bc.flow
                .iter()
                .map(|h| h.slice_request(h.at_hours(previous), t_end));
        let lateral = m.lateral_inflow.iter().map(|i| i.slice_request(t_end));
        flow.chain(lateral).max().unwrap_or(0)
    });
    if sliced { Err(refusal) } else { Ok(()) }
}

/// Slicing is qualified for river reaches with flow, stage, rating and normal-depth boundaries,
/// prescribed lateral inflows and bridges. Other per-step state keeps a typed refusal.
pub(crate) fn check_supported(m: &Model) -> Result<(), Refusal> {
    Unsliceable::of(m).check()
}

/// The per-step state of a plan that a sliced step does not carry.
#[derive(Debug, Default, Clone, Copy)]
struct Unsliceable {
    /// A reach end that drives a 2D flow area. The exchange advances the area by one base step
    /// per call, so a slice would not be a slice for the area.
    direct_interface: bool,
    storage: bool,
    pumps: bool,
    laterals: bool,
    inline: bool,
    rules: bool,
    warmup: bool,
}

impl Unsliceable {
    fn of(m: &Model) -> Self {
        Self {
            direct_interface: m.net.upstream_mesh,
            storage: !m.storage.is_empty(),
            pumps: m.pump.is_some(),
            laterals: m.lateral_weir.is_some() || !m.additional_lateral_weirs.is_empty(),
            inline: !m.inline_overflows.is_empty(),
            rules: m.lateral_rules.is_some(),
            warmup: m.params.warmup_steps > 0,
        }
    }

    fn check(self) -> Result<(), Refusal> {
        let other = [
            (self.direct_interface, "a direct 2D reach-end interface"),
            (self.storage, "storage areas"),
            (self.pumps, "pump stations"),
            (self.laterals, "lateral structures"),
            (self.inline, "inline structures"),
            (self.rules, "operation rules"),
            (self.warmup, "a computed-start warm-up"),
        ];
        match other.iter().find(|(present, _)| *present) {
            Some((_, what)) => Err(Refusal::unsupported(
                "bc.critical_flow",
                format!("critical-boundary time slicing with {what}"),
                "P5",
            )),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::FlowHydrograph;

    /// An hourly flow hydrograph with a critical threshold.
    fn hydrograph(q: &[f32], critical: f32) -> FlowHydrograph {
        FlowHydrograph {
            name: "t".into(),
            node: 0,
            t_days: (0..q.len()).map(|k| k as f32 / 24.0).collect(),
            q: q.to_vec(),
            interval_s: 3600.0,
            critical: Some(critical),
        }
    }

    /// The pre-scan's per-step request for one hydrograph.
    fn requested(h: &FlowHydrograph, steps: usize, dt_s: i64, warmup: u32) -> bool {
        replay(steps, dt_s, warmup, |previous, t_end| {
            h.slice_request(h.at_hours(previous), t_end)
        })
    }

    #[test]
    fn a_jump_above_the_threshold_requests_slices() {
        // The step ending at hour 3 changes the flow by 580 cfs against a 100 cfs threshold.
        let h = hydrograph(&[100.0, 110.0, 120.0, 700.0, 710.0], 100.0);
        assert!(requested(&h, 4, 3600, 0));
    }

    #[test]
    fn changes_below_the_threshold_leave_the_plan_unsliced() {
        // The case of a plan that carries a critical boundary and never slices.
        let h = hydrograph(&[100.0, 110.0, 120.0, 130.0, 140.0], 100.0);
        assert!(!requested(&h, 4, 3600, 0));
    }

    #[test]
    fn the_first_step_asks_only_after_a_warm_up() {
        // The 800 cfs change is in the first hour. Native skips the first request without a
        // warm-up; with one the request is made and the first step slices.
        let h = hydrograph(&[100.0, 900.0, 910.0, 920.0, 930.0], 100.0);
        assert!(!requested(&h, 4, 3600, 0));
        assert!(requested(&h, 4, 3600, 1));
    }

    #[test]
    fn the_base_step_sets_the_change_per_request() {
        // A 400 cfs rise per hour changes by 100 cfs over each 15 minute step.
        let rising = [0.0, 400.0, 800.0, 1200.0];
        assert!(requested(&hydrograph(&rising, 50.0), 8, 900, 0));
        assert!(!requested(&hydrograph(&rising, 150.0), 8, 900, 0));
        // Over the 1 hour step the same series changes by 400 cfs.
        assert!(requested(&hydrograph(&rising, 150.0), 3, 3600, 0));
    }

    #[test]
    fn no_steps_request_nothing() {
        let h = hydrograph(&[0.0, 1000.0], 1.0);
        assert!(!requested(&h, 0, 3600, 1));
    }

    #[test]
    fn a_direct_2d_interface_refuses_a_sliced_step() {
        let direct = Unsliceable {
            direct_interface: true,
            ..Unsliceable::default()
        };
        let refusal = direct.check().expect_err("the direct route does not slice");
        assert_eq!(refusal.feature, "bc.critical_flow");
        assert!(
            refusal.detail.contains("direct 2D reach-end interface"),
            "{}",
            refusal.detail
        );
        assert!(Unsliceable::default().check().is_ok());
    }
}
