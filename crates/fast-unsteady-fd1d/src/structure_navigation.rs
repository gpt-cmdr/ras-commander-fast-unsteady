//! One-group inline navigation control with an upstream hinge point.

use crate::Refusal;
use crate::structure_input::SectionIndex;

const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
const LOCATION: &str = "Navigation Dam Data for:";

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Navigation {
    monitor: usize,
    hinge: usize,
    start_hour: f32,
    normal_hours: f32,
    rapid_hours: f32,
    minimum: f32,
    maximum: f32,
    initial: f32,
    opening_rate: f32,
    closing_rate: f32,
    openings: Option<u32>,
    stages: [f32; 9],
    flow_factors: [f32; 6],
    gate_height: f32,
}

#[derive(Default)]
pub(crate) struct NavigationState {
    pub(crate) steady_opening: Option<f32>,
    last_boundary: Option<u32>,
    normal_at: f32,
    rapid_at: f32,
    previous_hinge: Option<[f32; 2]>,
    travel_in_progress: bool,
    opening: f32,
}

pub(crate) struct NavigationStep<'a> {
    pub(crate) end_hour: f32,
    pub(crate) start: i64,
    pub(crate) dt: f32,
    pub(crate) upstream: usize,
    pub(crate) network: &'a crate::network::Network,
    pub(crate) lateral_inflow: &'a [crate::lateral_inflow::Inflow],
    pub(crate) gate_groups: usize,
    pub(crate) stages: &'a [f32],
    pub(crate) flows: &'a [f32],
}

fn refuse() -> Refusal {
    Refusal::unsupported(
        "bc.navigation_dam",
        "expected one inline navigation dam with a single gate group and one hinge point",
        "P2",
    )
}

fn numbers<const N: usize>(line: Option<&str>) -> Result<[f32; N], Refusal> {
    let mut fields = line.ok_or_else(refuse)?.split_whitespace();
    let mut values = [0.0; N];
    for slot in &mut values {
        *slot = fields
            .next()
            .and_then(|x| x.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .ok_or_else(refuse)?;
    }
    if fields.next().is_some() {
        return Err(refuse());
    }
    Ok(values)
}

impl Navigation {
    pub(crate) fn read(
        text: &str,
        inline_node: usize,
        sections: &SectionIndex,
    ) -> Result<Option<Self>, Refusal> {
        if !text.contains(LOCATION) {
            return Ok(None);
        }
        let mut lines = text.lines();
        lines
            .by_ref()
            .find(|line| line.trim() == HEADER)
            .ok_or_else(refuse)?;
        let counts = lines
            .next()
            .ok_or_else(refuse)?
            .split_whitespace()
            .collect::<Vec<_>>();
        if !matches!(counts.as_slice(), [_, _, _, "1"]) {
            return Err(refuse());
        }
        if lines
            .by_ref()
            .take_while(|line| line.trim() != "Breach Data")
            .find(|line| line.trim_start().starts_with(LOCATION))
            .is_none()
        {
            return Err(refuse());
        }
        // HEC-RAS 6.6 writes the node alone; the openings are then those of the gate itself.
        let (node, openings) = if crate::structure_gate::written_by_6_6(text) {
            (numbers::<1>(lines.next())?[0], None)
        } else {
            let [node, openings] = numbers::<2>(lines.next())?;
            (node, Some(openings))
        };
        if node < 1.0
            || node.fract() != 0.0
            || openings.is_some_and(|count| count <= 0.0 || count.fract() != 0.0)
        {
            return Err(refuse());
        }
        if node != inline_node as f32 {
            return Ok(None);
        }
        let fields: Vec<_> = lines
            .next()
            .ok_or_else(refuse)?
            .split_whitespace()
            .collect();
        let ["1", "0", start, normal, rapid, "T", "T", min, max, initial] = fields.as_slice()
        else {
            return Err(refuse());
        };
        let parsed = [start, normal, rapid, min, max, initial]
            .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()));
        let [
            Some(start),
            Some(normal_hours),
            Some(rapid_hours),
            Some(minimum),
            Some(maximum),
            Some(initial),
        ] = parsed
        else {
            return Err(refuse());
        };
        let hour = (start / 100.0).trunc();
        let minute = start - hour * 100.0;
        if !(0.0..24.0).contains(&hour)
            || !(0.0..60.0).contains(&minute)
            || minute.fract() != 0.0
            || !(normal_hours > rapid_hours && rapid_hours > 0.0)
            || !(0.0 <= minimum && minimum <= initial && initial <= maximum && maximum > 0.0)
        {
            return Err(refuse());
        }
        let section = |line| -> Result<usize, Refusal> {
            let [node] = numbers::<1>(line)?;
            if node < 1.0 || node.fract() != 0.0 {
                return Err(refuse());
            }
            sections.section(node as usize, "navigation dam")
        };
        let monitor = section(lines.next())?;
        let [opening_rate, closing_rate] = numbers(lines.next())?;
        let hinge = section(lines.next())?;
        let stages: [f32; 9] = numbers(lines.next())?;
        let flow_factors: [f32; 6] = numbers(lines.next())?;
        if opening_rate <= 0.0
            || closing_rate <= 0.0
            || stages.windows(2).any(|pair| pair[0] <= pair[1])
            || flow_factors.iter().any(|&value| value <= 0.0)
        {
            return Err(refuse());
        }
        Ok(Some(Self {
            monitor,
            hinge,
            start_hour: hour + minute / 60.0,
            normal_hours,
            rapid_hours,
            minimum,
            maximum,
            initial,
            opening_rate,
            closing_rate,
            openings: openings.map(|count| count as u32),
            stages,
            flow_factors,
            gate_height: 0.0,
        }))
    }

    pub(crate) fn with_gate(mut self, height: f32, count: u32) -> Result<Self, Refusal> {
        if self.maximum > height || self.openings.is_some_and(|openings| openings != count) {
            return Err(refuse());
        }
        self.gate_height = height;
        Ok(self)
    }

    pub(crate) fn initial_opening(self) -> f32 {
        self.initial
    }

    pub(crate) fn initial_stage(self) -> f32 {
        self.stages[4]
    }

    pub(crate) fn maximum_opening(self) -> f32 {
        self.maximum
    }

    pub(crate) fn accepts(self, net: &crate::network::Network, upstream: usize) -> bool {
        let Some(reach) = net
            .reaches
            .iter()
            .position(|r| r.first <= upstream && upstream <= r.last)
        else {
            return false;
        };
        let current = &net.reaches[reach];
        if !(current.first..=upstream).contains(&self.hinge) {
            return false;
        }
        if current.first == self.monitor {
            return true;
        }
        // A split's incoming reach can supply the navigation flow monitor.
        if let crate::network::EndKind::StageEquality { partner } = current.upstream {
            return net.reaches.iter().any(|r| {
                r.last == partner
                    && r.first == self.monitor
                    && r.upstream == crate::network::EndKind::External
            });
        }
        false
    }

    pub(crate) fn advance(
        self,
        state: &mut NavigationState,
        step: NavigationStep,
        evaluate: impl Fn(f32) -> Option<f32>,
    ) -> Option<f32> {
        let NavigationStep {
            end_hour,
            start,
            dt,
            upstream,
            network,
            lateral_inflow,
            gate_groups,
            stages,
            flows,
        } = step;
        let scale = if state.steady_opening.is_some() {
            self.maximum
        } else {
            self.gate_height
        };
        if state.last_boundary == Some(end_hour.to_bits()) {
            return Some(state.opening * scale);
        }
        state.last_boundary = Some(end_hour.to_bits());
        // The controller reads the accepted state at the start of the minute.
        // Keep its clock separate from the rounded seconds used in matrix assembly.
        let elapsed =
            ((f64::from(end_hour) * 3600.0).round() - f64::from(dt.round())) as f32 / 3600.0;
        let start_hour = start.rem_euclid(86_400) as f32 / 3600.0;
        let mut monitor = flows[self.monitor];
        if !lateral_inflow.is_empty() {
            let current = network
                .reaches
                .iter()
                .find(|reach| reach.first <= upstream && upstream <= reach.last)?;
            let mut by_segment = vec![0.0; flows.len()];
            crate::lateral_inflow::evaluate(lateral_inflow, end_hour, &mut by_segment);
            // Each reach's segment sources are summed in node order,
            // starting from zero, and then adds that partial sum to the monitored flow.
            let partial = |range: std::ops::Range<usize>| {
                by_segment
                    .get(range)
                    .map_or(0.0, |values| values.iter().fold(0.0f32, |sum, &q| sum + q))
            };
            if let crate::network::EndKind::StageEquality { partner } = current.upstream
                && self.monitor < current.first
            {
                monitor += partial(self.monitor..partner);
            }
            monitor += partial(self.monitor.max(current.first)..upstream);
        }
        let dam = flows[upstream];
        let hinge = [stages[self.hinge], flows[self.hinge]];
        let [stage, hinge_flow] = hinge;
        let [previous_stage, previous_flow] = state.previous_hinge.unwrap_or_else(|| {
            state.opening = state.steady_opening.unwrap_or(self.initial) / scale;
            state.normal_at = (self.start_hour - start_hour).rem_euclid(24.0);
            if state.normal_at == 0.0 && state.steady_opening.is_some() {
                state.normal_at = self.normal_hours;
            }
            state.rapid_at = state.normal_at + self.rapid_hours;
            hinge
        });
        if end_hour == 0.0 && state.steady_opening.is_some() {
            let bounds = [self.minimum / self.gate_height, gate_groups as f32];
            let evaluate = |opening| evaluate(opening * scale);
            let old_flow = evaluate(state.opening)?;
            let (opening, _) = invert(dam, state.opening, old_flow, bounds, true, evaluate)?;
            state.steady_opening = Some(opening * scale);
            state.opening = opening;
            return state.steady_opening;
        }
        let [
            open_river_stage,
            high,
            maximum,
            upper,
            _,
            lower,
            minimum,
            low,
            close,
        ] = self.stages;
        let [
            open_river,
            maximum_factor,
            high_factor,
            minimum_factor,
            low_factor,
            close_flow,
        ] = self.flow_factors;
        let due = if state.travel_in_progress {
            true
        } else if elapsed >= state.normal_at {
            state.rapid_at = state.normal_at + self.rapid_hours;
            state.normal_at += self.normal_hours;
            true
        } else if elapsed >= state.rapid_at && elapsed <= state.normal_at - 0.5 * self.rapid_hours {
            let left = state.normal_at - elapsed;
            let trend = (self.normal_hours / (self.normal_hours - left)) * (previous_stage - stage);
            let weight = (1.0 - crate::libm::powf(left / self.normal_hours, 2.5)).clamp(0.0, 1.0);
            let projected = stage - trend * weight;
            let due = stage < minimum
                || stage > maximum
                || monitor >= open_river
                || (stage <= self.initial_stage() && projected <= minimum)
                || (stage >= self.initial_stage() && projected >= maximum);
            if due {
                state.rapid_at = elapsed + self.rapid_hours;
            }
            due
        } else {
            false
        };
        if !due {
            return Some(state.opening * scale);
        }
        state.previous_hinge = Some(hinge);
        let target = if (lower..=upper).contains(&stage) {
            0.5 * monitor + 0.5 * dam
        } else if stage > upper {
            let projected = stage - (previous_stage - stage);
            let base = if previous_stage > stage && hinge_flow > monitor {
                if projected <= upper {
                    monitor
                } else if projected > maximum {
                    dam
                } else {
                    interpolate(maximum, upper, projected, dam, monitor)
                }
            } else {
                monitor.max(dam)
            };
            let desired = if projected <= upper {
                base
            } else if stage <= maximum {
                base * high_factor
            } else if stage <= high {
                base * interpolate(high, upper, stage, maximum_factor, high_factor)
            } else if projected <= open_river_stage {
                let limit = base * maximum_factor;
                if open_river > limit {
                    let inner = interpolate(open_river_stage, high, stage, open_river, limit);
                    interpolate(open_river_stage, high, stage, inner, limit)
                } else {
                    limit
                }
            } else {
                f32::MAX
            };
            desired.min(1.2 * previous_flow)
        } else {
            let base = monitor.min(dam);
            if stage >= minimum {
                base * low_factor
            } else if stage >= low {
                (base * 0.5) * (low_factor + minimum_factor)
            } else if stage >= close {
                let limit = base * minimum_factor;
                if limit > close_flow {
                    let inner = interpolate(low, close, stage, limit, close_flow);
                    interpolate(low, close, stage, inner, limit)
                } else {
                    limit
                }
            } else {
                let desired = (minimum_factor * minimum_factor) * base;
                if desired > close_flow {
                    let weight = minimum_factor * minimum_factor * minimum_factor;
                    desired * weight + (1.0 - weight) * close_flow
                } else {
                    desired
                }
            }
        };

        let bounds = [
            (state.opening - (self.closing_rate / scale) * dt / 60.0)
                .max(self.minimum / self.gate_height),
            (state.opening + (self.opening_rate / scale) * dt / 60.0).min(self.maximum / scale),
        ];
        let evaluate = |opening| evaluate(opening * scale);
        let (opening, saturated) = invert(target, state.opening, dam, bounds, false, evaluate)?;
        state.opening = opening;
        state.travel_in_progress = saturated;
        Some(opening * scale)
    }
}

fn interpolate(x0: f32, x1: f32, x: f32, y0: f32, y1: f32) -> f32 {
    (y1 - y0) * (x1 - x) / (x0 - x1) + y1
}

fn invert(
    target: f32,
    old: f32,
    old_flow: f32,
    bounds: [f32; 2],
    warmup: bool,
    evaluate: impl Fn(f32) -> Option<f32>,
) -> Option<(f32, bool)> {
    let [minimum, maximum] = bounds;
    // Start with the accepted opening and discharge from the previous time step.
    // The current hydraulic evaluation can put that opening on the other side of
    // the target, so restore the bracket using actual discharges before iterating.
    let opening_up = target >= old_flow;
    let extreme = if opening_up { maximum } else { minimum };
    let q_extreme = evaluate(extreme)?;
    let beyond = |q| if opening_up { q >= target } else { q <= target };
    if !beyond(q_extreme) {
        return Some((extreme, true));
    }
    let mut outer = [q_extreme, extreme];
    let (inner, mut opening) = if warmup {
        ([old_flow, old], old)
    } else {
        let estimate = interpolate(q_extreme, old_flow, target, extreme, old);
        if !estimate.is_finite() {
            return None;
        }
        let q_estimate = evaluate(estimate)?;
        let inner = if beyond(q_estimate) {
            outer = [q_estimate, estimate];
            let q_old = evaluate(old)?;
            if beyond(q_old) {
                outer = [q_old, old];
                let opposite = if opening_up { minimum } else { maximum };
                let q_opposite = evaluate(opposite)?;
                if beyond(q_opposite) {
                    return Some((opposite, false));
                }
                [q_opposite, opposite]
            } else {
                [q_old, old]
            }
        } else {
            [q_estimate, estimate]
        };
        (inner, estimate)
    };
    let (mut low, mut high) = if opening_up {
        (inner, outer)
    } else {
        (outer, inner)
    };
    for trial in 1..=30 {
        let secant = if warmup {
            let weight = (target - low[0]) / (high[0] - low[0]);
            (high[1] - low[1]) * weight + low[1]
        } else {
            // Opening at the target flow, interpolated between the bracketing discharges and
            // anchored at the low-discharge bracket.
            interpolate(high[0], low[0], target, high[1], low[1])
        };
        let midpoint = (high[1] + low[1]) * 0.5;
        opening = if trial % 2 == 1 {
            0.3 * secant + 0.7 * midpoint
        } else {
            0.9 * secant + 0.1 * midpoint
        };
        let flow = evaluate(opening)?;
        if flow > target {
            high = [flow, opening];
        } else {
            low = [flow, opening];
        }
        let tolerance = if trial >= 20 {
            0.05
        } else if trial >= 10 {
            0.02
        } else {
            0.01
        };
        if (1.0 - target / flow).abs() <= tolerance {
            break;
        }
    }
    Some((opening.clamp(minimum, maximum), false))
}
