//! Critical-boundary time slicing.
//!
//! The slice count is requested before the base step is solved, from the step-start flows and
//! the base-step end time. Each flow hydrograph with a `Critical Flow` threshold compares its
//! value at the end time with the node's current flow; each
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

/// Slicing is qualified for river reaches with flow, stage, rating and normal-depth boundaries,
/// prescribed lateral inflows and bridges. Other per-step state keeps a typed refusal.
pub(crate) fn check_supported(m: &Model) -> Result<(), Refusal> {
    let other = [
        (!m.storage.is_empty(), "storage areas"),
        (m.pump.is_some(), "pump stations"),
        (
            m.lateral_weir.is_some() || !m.additional_lateral_weirs.is_empty(),
            "lateral structures",
        ),
        (!m.inline_overflows.is_empty(), "inline structures"),
        (m.lateral_rules.is_some(), "operation rules"),
        (m.params.warmup_steps > 0, "a computed-start warm-up"),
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
