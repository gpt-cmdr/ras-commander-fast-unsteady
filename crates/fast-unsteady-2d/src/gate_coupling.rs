//! How the flow of a same-mesh gate is carried from one outer iteration of the diffusion-wave step
//! to the next: each structure's flow is blended with the flow applied before, and a step does not
//! end while a structure's flow still moves. The blend weights and the flow test are assumptions
//! until they are compared with HEC-RAS results.

use crate::dw::Transfer;
use fast_unsteady_bundle::hdf::Value;
use std::collections::BTreeMap;

/// The plan's 1D-2D flow tolerances, assumed to apply to a same-mesh gate as well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlowTolerance {
    /// `1D-2D Flow Tolerance` over 100 (the plan value is a percentage).
    pub(crate) relative: f32,
    /// `1D-2D Minimum Flow Tolerance`, cfs; 0 when the plan leaves it unset.
    pub(crate) minimum: f32,
}

impl FlowTolerance {
    pub(crate) fn read(parameters: &BTreeMap<String, Value>) -> Result<Self, String> {
        let get = |name: &str| {
            parameters
                .get(name)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
        };
        let relative = get("1D-2D Flow Tolerance")
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or("a same-mesh gate needs a positive 1D-2D Flow Tolerance")?
            / 100.0;
        let minimum = match get("1D-2D Minimum Flow Tolerance") {
            None => 0.0,
            Some(v) if v.is_nan() || v > 1e38 => 0.0,
            Some(v) if v.is_finite() && v >= 0.0 => v,
            Some(v) => return Err(format!("invalid 1D-2D Minimum Flow Tolerance: {v}")),
        };
        Ok(Self { relative, minimum })
    }

    /// Both tolerances are exceeded.
    fn exceeded(self, now: f32, before: f32) -> bool {
        let change = (now - before).abs();
        change > self.minimum && change > self.relative * now.abs().max(before.abs())
    }
}

/// Assumption: the weight at `k` = 1.
const SECOND_ITERATION_WEIGHT: f32 = 0.1;
/// Assumption: the weight below [`LATE_FROM`].
const EARLY_WEIGHT: f32 = 0.7;
/// Assumption: the weight from [`LATE_FROM`] on.
const LATE_WEIGHT: f32 = 0.85;
/// Assumption: the iteration index from which the late weight applies.
const LATE_FROM: usize = 10;
/// Assumption: a structure whose total flow, as evaluated, changed by less than this (cfs) since
/// the evaluation before it counts as settled. The two evaluations are compared before relaxation:
/// on the first gated steps of stock BaldEagle p06 (HEC-RAS 7.0.2, one core) that reproduces every
/// reported relaxed flow and area, and the comparison with the applied flow does not.
const SETTLED_CHANGE: f32 = 0.001;
/// Assumption: the weight of a settled flow where `k` is a multiple of 3.
const SETTLED_THIRD_WEIGHT: f32 = 0.6;
/// Assumption: the weight of a settled flow at the other even `k`.
const SETTLED_EVEN_WEIGHT: f32 = 0.5;

/// The weight of the previously applied flow in the evaluation that enters outer iteration `k`
/// (0-based; the step's first iteration, `k` = 0, is not blended), when the structure's total
/// evaluated flow changed by `change` cfs since the evaluation before.
fn previous_weight(k: usize, change: f32) -> f32 {
    if k == 1 {
        return SECOND_ITERATION_WEIGHT;
    }
    if change < SETTLED_CHANGE && (k.is_multiple_of(2) || k.is_multiple_of(3)) {
        return if k.is_multiple_of(3) {
            SETTLED_THIRD_WEIGHT
        } else {
            SETTLED_EVEN_WEIGHT
        };
    }
    if k < LATE_FROM {
        EARLY_WEIGHT
    } else {
        LATE_WEIGHT
    }
}

/// A structure's total flow from head water to tail water, in float32.
pub(crate) fn structure_flow<'a>(transfers: impl IntoIterator<Item = &'a Transfer>) -> f32 {
    transfers
        .into_iter()
        .fold(0.0, |total, t| total + t.headwater_flow())
}

/// The weight of the flow before in every evaluation of an initial-conditions ramp step
/// ([`crate::same_mesh_link::RampFlux`]).
const RAMP_WEIGHT: f32 = 0.85;

/// Blend one transfer with `old` at the weight `r` of the old one.
fn blend(t: &mut Transfer, old: &Transfer, r: f32) {
    let relaxed = (1.0 - r) * t.headwater_flow() + r * old.headwater_flow();
    t.set_headwater_flow(relaxed);
    t.open_area = (1.0 - r) * t.open_area + r * old.open_area;
    t.submergence = (1.0 - r) * t.submergence + r * old.submergence;
}

fn same_opening((a, b): (&Transfer, &Transfer)) -> bool {
    a.group == b.group && a.face == b.face
}

/// Blend an evaluation of a ramp step with the flows `before` it. With none before it (the first
/// step of a ramp) it is blended with no flow.
pub(crate) fn relax_ramp(fresh: &mut [Transfer], before: &[Transfer]) -> Result<(), String> {
    if before.is_empty() {
        for t in fresh {
            let mut none = *t;
            none.set_headwater_flow(0.0);
            blend(t, &none, RAMP_WEIGHT);
        }
        return Ok(());
    }
    if fresh.len() != before.len() || !fresh.iter().zip(before).all(same_opening) {
        return Err(OPENINGS_CHANGED.into());
    }
    for (t, old) in fresh.iter_mut().zip(before) {
        blend(t, old, RAMP_WEIGHT);
    }
    Ok(())
}

const OPENINGS_CHANGED: &str = "the gate openings changed between two evaluations";

/// Blend each new evaluation with the flows applied before it, one structure at a time, and each
/// opening's area and submergence with the same weight. Returns whether some structure's total, before blending,
/// moved by more than both tolerances from the applied one.
pub(crate) fn relax(
    fresh: &mut [Transfer],
    applied: &[Transfer],
    k: usize,
    tolerance: FlowTolerance,
) -> Result<bool, String> {
    relax_with(fresh, applied, k, tolerance, |_, _| ())
}

/// [`relax`] that hands `weighted` each structure's group and the weight its flows before were
/// blended at.
pub(crate) fn relax_with(
    fresh: &mut [Transfer],
    applied: &[Transfer],
    k: usize,
    tolerance: FlowTolerance,
    mut weighted: impl FnMut(usize, f32),
) -> Result<bool, String> {
    if fresh.len() != applied.len() || !fresh.iter().zip(applied).all(same_opening) {
        return Err(OPENINGS_CHANGED.into());
    }
    let mut moving = false;
    let mut start = 0;
    while start < fresh.len() {
        let group = fresh[start].group;
        let count = fresh[start..]
            .iter()
            .take_while(|t| t.group == group)
            .count();
        let end = start + count;
        let now = structure_flow(&fresh[start..end]);
        let before = structure_flow(&applied[start..end]);
        moving |= tolerance.exceeded(now, before);
        let evaluated = |of: &[Transfer]| of.iter().fold(0.0_f32, |total, t| total + t.evaluated);
        let change = (evaluated(&fresh[start..end]) - evaluated(&applied[start..end])).abs();
        let r = previous_weight(k, change);
        weighted(group, r);
        for (t, old) in fresh[start..end].iter_mut().zip(&applied[start..end]) {
            blend(t, old, r);
        }
        start = end;
    }
    Ok(moving)
}

#[cfg(test)]
mod tests {
    use super::{FlowTolerance, previous_weight, relax, relax_ramp, structure_flow};
    use crate::dw::{Transfer, TransferMode};
    use fast_unsteady_bundle::hdf::Value;
    use std::collections::BTreeMap;

    const WIDE: FlowTolerance = FlowTolerance {
        relative: 1.0,
        minimum: 1e9,
    };

    fn transfer(group: usize, face: usize, toward: f64, flow: f32) -> Transfer {
        let mut t = Transfer {
            face,
            cell: 0,
            sign: 1.0,
            toward,
            group,
            discharge: 0.0,
            slope: 2.0,
            mode: TransferMode::ReplaceFace,
            evaluated: flow,
            open_area: flow / 10.0,
            submergence: flow / 1000.0,
        };
        t.set_headwater_flow(flow);
        t
    }

    /// The second gated step of BaldEagle p03's 20 h ramp (HEC-RAS 7.0.2, one core). The step
    /// before ended on an evaluation of 0.22728 cfs; this one evaluates 0.21523 at its start and
    /// 0.57347 at the stage the first iteration leaves. The tail-water cell, dry until then, gains
    /// 0.2775 cfs over the step, where the event's rule gives 0.538 and the flow held at the start
    /// 0.215.
    #[test]
    fn a_ramp_step_follows_the_native_gate_flow() {
        let gate = |flow| [transfer(0, 5, 1.0, flow)];
        let mut first = gate(0.215_235);
        relax_ramp(&mut first, &gate(0.227_277)).unwrap();
        assert!((first[0].headwater_flow() - 0.225_471).abs() < 1e-6);
        let mut second = gate(0.573_47);
        relax_ramp(&mut second, &first).unwrap();
        assert!((second[0].headwater_flow() - 0.277_67).abs() < 2e-4);
        assert!((second[0].open_area - second[0].headwater_flow() / 10.0).abs() < 1e-6);
    }

    /// The first gated step has no flow before it: 0.15 of the evaluation, 0.0341 cfs of 0.22728.
    #[test]
    fn a_ramp_starts_from_no_gate_flow() {
        let mut first = [transfer(0, 5, 1.0, 0.227_277)];
        relax_ramp(&mut first, &[]).unwrap();
        assert!((first[0].headwater_flow() - 0.034_092).abs() < 1e-6);
        assert!(relax_ramp(&mut first, &[transfer(0, 6, 1.0, 1.0)]).is_err());
    }

    fn parameters(pairs: &[(&str, f64)]) -> BTreeMap<String, Value> {
        pairs
            .iter()
            .map(|&(name, v)| (name.to_string(), Value::Float(v)))
            .collect()
    }

    fn read(pairs: &[(&str, f64)]) -> Result<FlowTolerance, String> {
        FlowTolerance::read(&parameters(pairs))
    }

    #[test]
    fn the_plan_tolerances_read_as_a_fraction_and_cfs() {
        let relative = "1D-2D Flow Tolerance";
        let minimum = "1D-2D Minimum Flow Tolerance";
        let both = read(&[(relative, 0.1), (minimum, 1.0)]).unwrap();
        assert_eq!(both.relative, 0.1_f32 / 100.0);
        assert_eq!(both.minimum, 1.0);
        for unset in [
            &[(relative, 0.1)][..],
            &[(relative, 0.1), (minimum, f64::NAN)],
        ] {
            assert_eq!(read(unset).unwrap().minimum, 0.0);
        }
        assert!(read(&[(minimum, 1.0)]).is_err());
        assert!(read(&[(relative, 0.0)]).is_err());
        assert!(read(&[(relative, 0.1), (minimum, -1.0)]).is_err());
    }

    #[test]
    fn the_previous_flow_weight_follows_the_outer_iteration() {
        // Entering the second iteration, whatever the change.
        assert_eq!(previous_weight(1, 0.0), 0.1);
        assert_eq!(previous_weight(1, 500.0), 0.1);
        for k in 2..10 {
            assert_eq!(previous_weight(k, 0.001), 0.7, "{k}");
        }
        assert_eq!(previous_weight(10, 1.0), 0.85);
        assert_eq!(previous_weight(25, 1.0), 0.85);
        // Nearly unchanged flow: 0.6 on every third index, 0.5 on the other even ones.
        assert_eq!(previous_weight(2, 0.0), 0.5);
        assert_eq!(previous_weight(3, 0.0), 0.6);
        assert_eq!(previous_weight(6, 0.0), 0.6);
        assert_eq!(previous_weight(5, 0.0), 0.7);
        assert_eq!(previous_weight(11, 0.0), 0.85);
        assert_eq!(previous_weight(12, 0.0), 0.6);
    }

    #[test]
    fn relaxation_works_per_structure_on_the_head_to_tail_flow() {
        // Structure 0 has two openings on faces of opposite orientation; structure 1 reverses.
        let applied = [
            transfer(0, 3, 1.0, 100.0),
            transfer(0, 4, -1.0, 100.0),
            transfer(1, 9, 1.0, 50.0),
        ];
        let mut fresh = [
            transfer(0, 3, 1.0, 200.0),
            transfer(0, 4, -1.0, 200.0),
            transfer(1, 9, 1.0, -50.0),
        ];
        relax(&mut fresh, &applied, 1, WIDE).unwrap();
        assert_eq!(
            structure_flow(&fresh[..2]),
            2.0 * (0.9 * 200.0 + 0.1 * 100.0)
        );
        assert_eq!(fresh[2].headwater_flow(), 0.9 * -50.0 + 0.1 * 50.0);
        // The face flow keeps the face's orientation and the tangent is left as evaluated.
        assert_eq!(fresh[1].sign * fresh[1].discharge, -190.0);
        assert_eq!(fresh[1].slope, 2.0);
    }

    /// Step 259 of stock BaldEagle p06 (HEC-RAS 7.0.2, one core), entering the fourth iteration:
    /// the evaluation moved by 0.000996 cfs, so the flow is settled (weight 0.6) although it
    /// stands 0.008 cfs from the applied one.
    #[test]
    fn a_flow_settles_on_two_evaluations_not_on_the_applied_flow() {
        let mut applied = [transfer(0, 3, 1.0, 0.099_874)];
        applied[0].evaluated = 0.090_833;
        let mut fresh = [transfer(0, 3, 1.0, 0.091_829)];
        relax(&mut fresh, &applied, 3, WIDE).unwrap();
        let expected = (1.0 - 0.6_f32) * 0.091_829 + 0.6 * 0.099_874;
        assert_eq!(fresh[0].headwater_flow(), expected);
        // The evaluation itself is kept for the next comparison, and the area takes the weight.
        assert_eq!(fresh[0].evaluated, 0.091_829);
        let area = (1.0 - 0.6_f32) * (0.091_829_f32 / 10.0) + 0.6 * (0.099_874_f32 / 10.0);
        assert_eq!(fresh[0].open_area, area);
        let submergence =
            (1.0 - 0.6_f32) * (0.091_829_f32 / 1000.0) + 0.6 * (0.099_874_f32 / 1000.0);
        assert_eq!(fresh[0].submergence, submergence);

        // Two evaluations 0.0012 cfs apart are not settled.
        applied[0].evaluated = 0.090_6;
        let mut fresh = [transfer(0, 3, 1.0, 0.091_829)];
        relax(&mut fresh, &applied, 3, WIDE).unwrap();
        let expected = (1.0 - 0.7_f32) * 0.091_829 + 0.7 * 0.099_874;
        assert_eq!(fresh[0].headwater_flow(), expected);
    }

    #[test]
    fn the_flow_test_needs_both_tolerances_exceeded() {
        let tolerance = FlowTolerance {
            relative: 0.01,
            minimum: 1.0,
        };
        let moving = |before: f32, now: f32| {
            let applied = [transfer(0, 3, 1.0, before)];
            let mut fresh = [transfer(0, 3, 1.0, now)];
            relax(&mut fresh, &applied, 2, tolerance).unwrap()
        };
        assert!(moving(100.0, 110.0));
        // Above the minimum, within the relative tolerance.
        assert!(!moving(10_000.0, 10_050.0));
        // Above the relative tolerance, within the minimum.
        assert!(!moving(2.0, 2.5));
    }

    #[test]
    fn openings_that_change_between_evaluations_are_an_error() {
        let applied = [transfer(0, 3, 1.0, 1.0)];
        let mut other_face = [transfer(0, 4, 1.0, 1.0)];
        assert!(relax(&mut other_face, &applied, 1, WIDE).is_err());
        assert!(relax(&mut [], &applied, 1, WIDE).is_err());
    }
}
