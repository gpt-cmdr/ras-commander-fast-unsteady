//! Steady headwater iteration for a free, forward inline spillway.

use crate::libm::powf;
use crate::steady::Hyd;
use crate::structure_path::InlineFlow;

pub(crate) enum InitialBracket {
    CrestTrial(f32),
    Radial([f32; 2]),
    /// The starting trials of an inline structure whose only outlets are free gates:
    /// the upstream critical stage, the stage at which the gates alone pass the whole
    /// flow, and the embankment threshold of [`Self::CrestTrial`].
    GateTrials {
        critical: f32,
        direct: f32,
        threshold: f32,
    },
}

pub(crate) fn headwater(
    flow: f32,
    crest: f32,
    gate_sill: f32,
    highest_crest: f32,
    stage_tolerance: f32,
    bracket: Option<InitialBracket>,
    evaluate: impl Fn(f32) -> Option<(Hyd, InlineFlow)>,
) -> Option<Hyd> {
    if flow <= 0.0 {
        return None;
    }
    // The bracketing search uses a relative flow tolerance of 0.0001.
    let flow_tolerance = 0.0001;
    // The embankment flow starts above its minimum crest plus the 0.01 ft cutoff.
    // A gate that can pass water independently supplies its own lower stage.
    let [mut lower, mut upper] = match bracket {
        Some(InitialBracket::Radial(bounds)) => bounds,
        _ => [(crest + 0.01).min(gate_sill), highest_crest],
    };
    // Set when a starting trial already bounds the headwater from above.
    let mut bounded = None;
    if let Some(InitialBracket::GateTrials {
        critical, direct, ..
    }) = bracket
    {
        if critical > lower {
            let (hyd, response) = evaluate(critical)?;
            let discharge = response.total.discharge;
            // A critical stage that already passes the flow is the headwater.
            if discharge > flow || (1.0 - discharge / flow).abs() < flow_tolerance {
                return Some(hyd);
            }
            lower = critical;
        }
        let (hyd, response) = evaluate(direct)?;
        let discharge = response.total.discharge;
        if (1.0 - discharge / flow).abs() < flow_tolerance {
            return Some(hyd);
        }
        if discharge > flow {
            upper = direct;
            bounded = Some(hyd);
        } else {
            lower = lower.max(direct);
        }
    }
    // The top of the range is tried only when no starting trial bounded it.
    let top_hyd = match bounded {
        Some(hyd) => hyd,
        None => {
            let (top_hyd, top_response) = evaluate(upper)?;
            let top = top_response.total.discharge;
            if (1.0 - top / flow).abs() < flow_tolerance {
                return Some(top_hyd);
            }
            if top < flow || upper <= lower {
                return None;
            }
            top_hyd
        }
    };
    let threshold = match bracket {
        Some(InitialBracket::CrestTrial(trial)) => Some(trial),
        Some(InitialBracket::GateTrials { threshold, .. }) => Some(threshold),
        _ => None,
    };
    if let Some(trial) = threshold
        && lower < trial
        && trial < upper
    {
        let (hyd, response) = evaluate(trial)?;
        let discharge = response.total.discharge;
        if (1.0 - discharge / flow).abs() < flow_tolerance {
            return Some(hyd);
        }
        if discharge > flow {
            upper = trial;
        } else {
            lower = trial;
        }
    }
    let mut stage = (lower + upper) * 0.5;
    let mut best = (f32::INFINITY, top_hyd);
    let mut since_midpoint = 0;
    for _ in 0..41 {
        since_midpoint += 1;
        let (hyd, response) = evaluate(stage)?;
        let ratio = response.total.discharge / flow;
        let error = (1.0 - ratio).abs();
        if error < flow_tolerance {
            return Some(hyd);
        }
        if error < best.0 {
            best = (error, hyd);
        }
        if response.total.discharge > flow {
            upper = upper.min(stage);
        } else {
            lower = lower.max(stage);
        }
        if upper - lower <= stage_tolerance {
            return Some(hyd);
        }
        let (q_weir, q_gate) = (response.weir, response.gate);
        let next = if q_weir > q_gate * 2.0 {
            let base = if q_gate >= 0.75 * flow {
                ratio
            } else {
                q_weir / (flow - q_gate)
            };
            (stage - crest) * (1.0 - powf(base, 1.5)) + stage
        } else if q_gate > q_weir * 3.0 {
            let base = if q_weir >= 0.75 * flow {
                ratio
            } else {
                q_gate / (flow - q_weir)
            };
            (stage - gate_sill) * (1.0 - powf(base, 0.6)) + stage
        } else {
            (stage - gate_sill) * (1.0 - ratio) + stage
        };
        stage = if next <= lower || next >= upper || since_midpoint > 2 {
            since_midpoint = 0;
            (upper + lower) * 0.5
        } else {
            next
        };
    }
    Some(best.1)
}
