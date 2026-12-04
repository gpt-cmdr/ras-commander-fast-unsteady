//! Steady headwater iteration for a free, forward inline spillway.

use crate::libm::powf;
use crate::steady::Hyd;
use crate::structure_path::InlineFlow;

pub(crate) enum InitialBracket {
    CrestTrial(f32),
    Radial([f32; 2]),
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
    // the native routine passes a relative flow tolerance of 0.0001 to the native routine.
    let flow_tolerance = 0.0001;
    // The embankment flow starts above its minimum crest plus the 0.01 ft cutoff.
    // A gate that can pass water independently supplies its own lower stage.
    let [mut lower, mut upper] = match bracket {
        Some(InitialBracket::Radial(bounds)) => bounds,
        _ => [(crest + 0.01).min(gate_sill), highest_crest],
    };
    let (top_hyd, top_response) = evaluate(upper)?;
    let top = top_response.total.discharge;
    if (1.0 - top / flow).abs() < flow_tolerance {
        return Some(top_hyd);
    }
    if top < flow || upper <= lower {
        return None;
    }
    if let Some(InitialBracket::CrestTrial(trial)) = bracket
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
