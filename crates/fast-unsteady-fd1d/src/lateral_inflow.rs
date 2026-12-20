//! Point and uniform lateral hydrographs in the FD continuity rows.

use crate::Refusal;
use crate::network::Network;
use crate::structure_input::SectionIndex;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::lateral_inflow::LateralInflow;

#[derive(Clone, Debug)]
pub(crate) struct Inflow {
    segments: std::ops::Range<usize>,
    /// Native uniform weighting uses Q / sum(SLGV), then multiplies by each segment length. A
    /// segment spanned by a bridge, culvert or inline structure has no length here: its rows take
    /// no inflow, and the other segments share the whole hydrograph.
    uniform: Option<(f32, Vec<f32>)>,
    /// The spanned segments of a uniform inflow and their lengths, for [`reported`].
    spanned: Vec<(usize, f32)>,
    ordinates: Vec<(f32, f32)>,
    /// Critical-boundary change threshold (cfs) for time slicing.
    critical: Option<f32>,
}

impl Inflow {
    pub(crate) fn has_critical(&self) -> bool {
        self.critical.is_some()
    }

    /// Critical-boundary slice request for a prescribed lateral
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
    structure: impl Fn(usize) -> bool,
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
                let uniform = if end.is_some() {
                    let lengths: Vec<_> = segments
                        .clone()
                        .map(|s| if structure(s) { 0.0 } else { len_ob[s] })
                        .collect();
                    let sum: f32 = lengths.iter().copied().sum();
                    if !sum.is_finite()
                        || sum <= 0.0
                        || segments.clone().any(|s| !structure(s) && len_ob[s] <= 0.0)
                    {
                        return Err(Refusal::invalid(
                            "uniform lateral inflow has invalid reach lengths",
                        ));
                    }
                    Some((sum, lengths))
                } else {
                    None
                };
                let spanned = segments
                    .clone()
                    .filter(|&s| uniform.is_some() && structure(s))
                    .map(|s| (s, len_ob[s]))
                    .collect();
                Ok(Inflow {
                    segments,
                    uniform,
                    spanned,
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
pub(crate) fn evaluate(inflows: &[Inflow], t: f32, by_segment: &mut [f32]) -> f64 {
    by_segment.fill(0.0);
    let mut sum64 = 0.0;
    for inflow in inflows {
        let q = at_hours(&inflow.ordinates, t);
        sum64 += f64::from(q);
        let range = inflow.segments.clone();
        if let Some((total, lengths)) = &inflow.uniform {
            let rate = q / total;
            for (segment, length) in by_segment[range].iter_mut().zip(lengths) {
                *segment += rate * length;
            }
        } else {
            by_segment[range.start] += q;
        }
    }
    sum64
}

/// The `Flow Lateral` row for the source `by_segment` of [`evaluate`]. HEC-RAS 7.0.2 also writes
/// the uniform rate times the length at the section above a bridge, although that segment takes
/// no inflow (all eight bridges of BaldEagleDamBrk p04).
pub(crate) fn reported(inflows: &[Inflow], t: f32, by_segment: &[f32], row: &mut Vec<f32>) {
    row.clear();
    row.extend_from_slice(by_segment);
    for inflow in inflows {
        if let Some((total, _)) = &inflow.uniform {
            let rate = at_hours(&inflow.ordinates, t) / total;
            for &(segment, length) in &inflow.spanned {
                row[segment] += rate * length;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A structure segment takes nothing, and the rest still receive the whole hydrograph.
    #[test]
    fn uniform_inflow_skips_structures_and_keeps_its_volume() {
        let inflow = Inflow {
            segments: 1..4,
            uniform: Some((400.0, vec![100.0, 0.0, 300.0])),
            spanned: vec![(2, 50.0)],
            ordinates: vec![(0.0, 8.0), (1.0, 8.0)],
            critical: None,
        };
        let inflows = [inflow];
        let mut by_segment = [9.0; 5];
        let total = evaluate(&inflows, 0.5, &mut by_segment);
        assert_eq!(by_segment, [0.0, 2.0, 0.0, 6.0, 0.0]);
        assert_eq!(total, 8.0);
        // The output row still shows the structure segment's share.
        let mut row = Vec::new();
        reported(&inflows, 0.5, &by_segment, &mut row);
        assert_eq!(row, [0.0, 2.0, 1.0, 6.0, 0.0]);
    }
}
