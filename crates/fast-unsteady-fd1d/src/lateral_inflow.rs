//! Point and uniform lateral hydrographs in the FD continuity rows.

use crate::Refusal;
use crate::network::Network;
use crate::structure_input::SectionIndex;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::lateral_inflow::LateralInflow;

#[derive(Clone, Debug)]
pub(crate) struct Inflow {
    segments: std::ops::Range<usize>,
    /// Native uniform weighting uses Q / sum(SLGV), then multiplies by each segment length.
    total_length: Option<f32>,
    ordinates: Vec<(f32, f32)>,
    /// Critical-boundary change threshold (cfs) for time slicing.
    critical: Option<f32>,
}

impl Inflow {
    pub(crate) fn has_critical(&self) -> bool {
        self.critical.is_some()
    }

    /// Slice request of native `us_time_window_hydro_crit_` for a prescribed lateral
    /// hydrograph: the ordinate change of the interval that holds the base-step end time `t`.
    pub(crate) fn slice_request(&self, t: f32) -> u32 {
        let Some(critical) = self.critical else {
            return 0;
        };
        let r = right_ordinate(&self.ordinates, t);
        let change = (self.ordinates[r].1 - self.ordinates[r - 1].1).abs();
        // Native scales the comparison by the step ratio, which is one at the base step.
        if change * 1.0 > critical {
            (change / critical) as u32 + 1
        } else {
            0
        }
    }
}

fn right_ordinate(ordinates: &[(f32, f32)], t: f32) -> usize {
    1 + ordinates[1..ordinates.len() - 1].partition_point(|&(hour, _)| hour < t)
}

impl Inflow {
    pub(crate) fn covers_segment(&self, node: usize) -> bool {
        self.segments.contains(&node)
    }
}

pub(crate) fn read(
    inflows: Vec<LateralInflow>,
    node_map: &SectionIndex,
    net: &Network,
    len_ob: &[f32],
) -> Result<Vec<Inflow>, Refusal> {
    let xs = |id: usize| node_map.section(id, "lateral inflow");
    inflows
        .into_iter()
        .map(
            |LateralInflow {
                 first,
                 end,
                 ordinates,
                 critical,
                 ..
             }| {
                let i = xs(first)?;
                let stop = end.map_or(Ok(i + 1), xs)?;
                if i >= stop || !net.reaches.iter().any(|r| r.first <= i && stop <= r.last) {
                    return Err(Refusal::invalid(format!(
                        "lateral inflow endpoints {first}, {end:?} must bound segments of one reach"
                    )));
                }
                let segments = i..stop;
                let total_length = if end.is_some() {
                    let lengths = &len_ob[segments.clone()];
                    let sum: f32 = lengths.iter().copied().sum();
                    if !sum.is_finite() || sum <= 0.0 || lengths.iter().any(|&l| l <= 0.0) {
                        return Err(Refusal::invalid(
                            "uniform lateral inflow has invalid reach lengths",
                        ));
                    }
                    Some(sum)
                } else {
                    None
                };
                Ok(Inflow {
                    segments,
                    total_length,
                    ordinates,
                    critical,
                })
            },
        )
        .collect()
}

pub(crate) fn at_hours(ordinates: &[(f32, f32)], t: f32) -> f32 {
    let r = right_ordinate(ordinates, t);
    let [(tl, ql), (tr, qr)] = [ordinates[r - 1], ordinates[r]];
    ((qr - ql) * (tr - t)) / (tl - tr) + qr
}

/// The native initial profile carries each point input downstream when the
/// reach's initial flow is taken from its upstream hydrograph.
pub(crate) fn add_initial_point_flows(
    bundle: &Bundle,
    sections: &SectionIndex,
    flow: &mut [f32],
) -> Result<(), Refusal> {
    let inflows = fast_unsteady_bundle::lateral_inflow::read(&bundle.summary.boundary_sidecar.path)
        .map_err(|e| Refusal::unsupported("bc.lateral_inflow", e, "P2"))?;
    let points: Vec<_> = inflows
        .iter()
        .filter(|input| input.storage_area.is_none())
        .collect();
    if points.iter().any(|input| input.end.is_some()) {
        return Err(Refusal::unsupported(
            "ic.uniform_lateral_inflow",
            "automatic initial flow with uniform lateral inflow",
            "P2",
        ));
    }
    let mut at_section = vec![0.0; flow.len()];
    for input in points {
        let node = sections.section(input.first, "initial lateral flow")?;
        at_section[node] += at_hours(&input.ordinates, 0.0);
    }
    for node in 1..flow.len() {
        flow[node] = flow[node - 1] + at_section[node - 1];
    }
    Ok(())
}

/// The float32 flow of each hydrograph at hour `t`.
pub(crate) fn flows(inflows: &[Inflow], t: f32) -> Vec<f32> {
    inflows
        .iter()
        .map(|inflow| at_hours(&inflow.ordinates, t))
        .collect()
}

/// Updates the continuity source at each segment and returns the unpartitioned inflow sum.
pub(crate) fn evaluate(inflows: &[Inflow], len_ob: &[f32], t: f32, by_segment: &mut [f32]) -> f64 {
    by_segment.fill(0.0);
    let mut sum64 = 0.0;
    for inflow in inflows {
        let q = at_hours(&inflow.ordinates, t);
        sum64 += f64::from(q);
        let range = inflow.segments.clone();
        if let Some(total) = inflow.total_length {
            let rate = q / total;
            for (segment, length) in by_segment[range.clone()].iter_mut().zip(&len_ob[range]) {
                *segment += rate * length;
            }
        } else {
            by_segment[range.start] += q;
        }
    }
    sum64
}
