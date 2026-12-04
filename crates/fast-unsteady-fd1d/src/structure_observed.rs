//! Observed inline headwater and flow, with the desired-flow gate allocation.

use crate::Refusal;
use crate::structure_path::{interpolate, unsupported};

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct ObservedInline {
    initial_stage: f32,
    flows: Vec<[f32; 2]>,
}

impl ObservedInline {
    pub(crate) fn read(text: &str, schematic_node: usize) -> Result<Option<Self>, Refusal> {
        let invalid = || Refusal::invalid("malformed internal observed stage/flow block");
        let mut lines = text.lines();
        if lines
            .by_ref()
            .find(|line| line.trim() == "Internal Observed Stage/Flow Boundaries")
            .is_none()
        {
            return Ok(None);
        }
        let counts = lines.next().ok_or_else(invalid)?.trim();
        match counts {
            "0" => return Ok(None),
            "1" => {}
            _ => {
                return Err(unsupported(
                    "multiple internal observed stage/flow boundaries",
                ));
            }
        }
        let mut control = lines.next().ok_or_else(invalid)?.split_whitespace();
        let node = control
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(invalid)?;
        if node.checked_add(1) != Some(schematic_node)
            || control.collect::<Vec<_>>() != ["T", "F", "F"]
        {
            return Err(unsupported(
                "observed boundary must control the upstream inline section",
            ));
        }
        let mut header = lines.next().ok_or_else(invalid)?.split_whitespace();
        let count = header
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(invalid)?;
        if count < 2 || count > text.len() / 24 {
            return Err(invalid());
        }
        let mut flows: Vec<[f32; 2]> = Vec::with_capacity(count);
        let mut initial_stage = 0.0;
        while flows.len() < count {
            let line = lines.next().ok_or_else(invalid)?.as_bytes();
            if line.is_empty() || line.len() % 24 != 0 {
                return Err(invalid());
            }
            for row in line.as_chunks::<24>().0 {
                let number = |bytes| {
                    std::str::from_utf8(bytes)
                        .ok()?
                        .trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                };
                let hour = number(&row[..8]).ok_or_else(invalid)?;
                let stage = number(&row[8..16]).ok_or_else(invalid)?;
                let flow = number(&row[16..]).ok_or_else(invalid)?;
                if flows.is_empty() && hour == 0.0 && stage.abs() < 3e38 {
                    initial_stage = stage;
                } else if flows.last().is_none_or(|&[previous, _]| hour <= previous) || stage < 3e38
                {
                    return Err(unsupported(
                        "observed control requires an initial stage followed by a flow hydrograph",
                    ));
                }
                if !(0.0..3e38).contains(&flow) {
                    return Err(unsupported(
                        "observed control requires positive, finite flow ordinates",
                    ));
                }
                flows.push([hour, flow]);
            }
        }
        if flows.len() != count {
            return Err(invalid());
        }
        Ok(Some(Self {
            initial_stage,
            flows,
        }))
    }

    pub(crate) fn stage_at(&self, hour: f32) -> Option<f32> {
        (hour <= 0.0).then_some(self.initial_stage)
    }

    pub(crate) fn flow_at(&self, hour: f32) -> f32 {
        let right = self
            .flows
            .partition_point(|&[t, _]| t < hour)
            .clamp(1, self.flows.len() - 1);
        let [tl, ql] = self.flows[right - 1];
        let [tr, qr] = self.flows[right];
        interpolate(tl, tr, hour, ql, qr)
    }
}

/// Redistribute the requested discharge through identical-opening gate groups.
/// The input pairs hold the evaluated flow and initial opening of each group.
pub(crate) fn allocate_gate_flow(
    target: f32,
    groups: &mut [[f32; 2]],
    max_opening: impl Fn(usize) -> f32,
    closing_bound: impl Fn(usize, f32) -> f32,
    evaluate: impl Fn(usize, f32) -> f32,
) {
    if target <= 0.0 {
        groups.fill([0.0, 0.0]);
        return;
    }
    fn total(groups: &[[f32; 2]]) -> f32 {
        groups.iter().fold(0.0, |sum, [q, _]| sum + q)
    }
    let mut flow = total(groups);
    let increase = flow <= target;
    for rank in 0..groups.len() {
        let i = if increase {
            rank
        } else {
            groups.len() - rank - 1
        };
        let start = [groups[i][1], flow];
        let limit = if increase { max_opening(i) } else { 0.0 };
        groups[i] = [evaluate(i, limit), limit];
        flow = total(groups);
        if (increase && flow < target) || (!increase && flow > target) {
            continue;
        }
        let end = [limit, flow];
        let (lo, hi) = if increase {
            (start, end)
        } else {
            (end, [closing_bound(i, start[0]), start[1]])
        };
        let _ = fit_opening(target, lo, hi, |opening| {
            groups[i] = [evaluate(i, opening), opening];
            total(groups)
        });
        break;
    }
}

pub(crate) fn fit_opening(
    target: f32,
    mut lo: [f32; 2],
    mut hi: [f32; 2],
    mut sample: impl FnMut(f32) -> f32,
) -> Option<f32> {
    if lo[1] == hi[1] {
        return None;
    }
    let (mut high_count, mut low_count) = (0, 0);
    let (mut high_weight, mut low_weight) = (0.5, 0.5);
    let mut weight = 0.5;
    let mut last = lo[0];
    // Alternate a secant and a bracket step. A persistent bound shifts the bracket step
    // toward the other end to keep it moving through the mixed radial and weir regimes.
    for trial in 0..50 {
        let opening = if trial % 2 == 0 {
            interpolate(hi[1], lo[1], target, hi[0], lo[0])
        } else {
            hi[0] * weight + (1.0 - weight) * lo[0]
        };
        let flow = sample(opening);
        last = opening;
        if (flow - target).abs() / target <= 0.0001 {
            break;
        }
        if flow >= target {
            if opening < hi[0] {
                hi = [opening, flow];
            }
            high_count += 1;
            low_count = 0;
            low_weight = 0.5;
            if high_count > 2 {
                high_weight *= 0.8;
            }
            weight = high_weight;
        } else {
            if opening > lo[0] {
                lo = [opening, flow];
            }
            low_count += 1;
            high_count = 0;
            high_weight = 0.5;
            if low_count > 2 {
                low_weight *= 0.8;
            }
            weight = 1.0 - low_weight;
        }
    }
    Some(last)
}
