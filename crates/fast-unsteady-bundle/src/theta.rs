//! The 1D theta range the finite-difference route admits.
//!
//! `capabilities` ([`crate::capability::theta_features`]) and the finite-difference model read
//! (`fast-unsteady-fd1d`, `Params::from_plan`) both call [`fd_theta`] and [`fd_theta_warmup`], so
//! the two commands give one verdict and one refusal detail for one plan.
//!
//! The finite-difference route has L1 evidence against HEC-RAS 7.0.2 at `1D Theta` 1 and at 0.6
//! (Ungaged_area p03, 1D ledger row 74). A value strictly between the two is admitted as
//! interpolated between that evidence, not measured. A value below 0.6, above 1 or not finite is
//! refused as unmeasured. The HEC-RAS User's Manual gives 0.6 to 1.0 as the range of the factor.
//!
//! `1D Theta Warmup` is read (`Params::theta_warmup`) and is subject to the same range. The
//! finite-difference warm-up of a 1D-only plan steps with `1D Theta`, not with this value; only
//! the independently solved placeholder reach of an all-2D plan steps with it. The L1 evidence is
//! at warm-up theta 0.8: Ungaged_area p03, 1D ledger row 74, graded input u9e762e612600 (1D Theta
//! 0.6, one warm-up step). Other admitted values are interpolated.
//!
//! A 1D-only plan with more than one warm-up step (`1D-2D Number of Warmup Steps` > 1) and a
//! warm-up theta different from `1D Theta` is admitted: HEC-RAS 7.0.2 steps such a warm-up with
//! `1D Theta` too. Derived one-core Wine natives (2026-12-21) are L1 against the engine:
//! Ungaged_area p03 with 4 warm-up steps at warm-up theta 0.8 and `1D Theta` 0.6 (48 of 48, also
//! with a 0.25 h warm-up time step), and JunctionHydraulics p01 with its 20 warm-up steps at
//! warm-up theta 0.6 and `1D Theta` 1 (57 of 57). Stepping the warm-up with the warm-up theta
//! instead misses L1 on all three (0.0016 ft and 0.018 ft). A plan with 2D areas keeps the refusal
//! under `plan.theta_warmup` ([`MULTI_STEP_WARMUP`]); nothing measures it there.

/// Capability and refusal key for `1D Theta`.
pub const THETA_KEY: &str = "plan.theta";
/// Capability and refusal key for `1D Theta Warmup`.
pub const THETA_WARMUP_KEY: &str = "plan.theta_warmup";
/// Planned phase of a theta refusal on the finite-difference route: no measurement is planned.
pub const UNMEASURED_PHASE: &str = "unknown";

/// The lower end of the admitted range: L1 evidence (Ungaged_area p03).
pub const THETA_MIN: f64 = 0.6;
/// The upper end of the admitted range and the HEC-RAS default.
pub const THETA_MAX: f64 = 1.0;

/// How close a value must be to 0.6 or 1 to count as that end of the range.
///
/// HEC-RAS stores `1D Theta` and `1D Theta Warmup` as float32 and the bundle reads them widened to
/// f64, so 0.6 arrives as 0.6000000238418579, 2.4e-8 above 0.6. One float32 step is 6.0e-8 at 0.6
/// and just below 1, and 1.2e-7 just above 1. A tolerance of 1e-6 covers that rounding at least
/// eight times over and is 10,000 times smaller than the 0.01 that separates 0.59 and 1.01 from
/// the ends.
pub const THETA_TOLERANCE: f64 = 1e-6;

/// Where a theta value falls relative to the finite-difference evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThetaEvidence {
    /// Exactly 1, the HEC-RAS default.
    Default,
    /// Within [`THETA_TOLERANCE`] of 1 but not exactly 1.
    NearOne,
    /// Within [`THETA_TOLERANCE`] of 0.6.
    LowerEnd,
    /// Strictly between the two ends.
    Interpolated,
    /// Below 0.6, above 1 or not finite.
    Unmeasured,
}

/// Classifies one stored theta value (float32 widened to f64).
pub fn classify(theta: f64) -> ThetaEvidence {
    if theta == THETA_MAX {
        ThetaEvidence::Default
    } else if !theta.is_finite() {
        ThetaEvidence::Unmeasured
    } else if (theta - THETA_MAX).abs() <= THETA_TOLERANCE {
        ThetaEvidence::NearOne
    } else if (theta - THETA_MIN).abs() <= THETA_TOLERANCE {
        ThetaEvidence::LowerEnd
    } else if theta > THETA_MIN && theta < THETA_MAX {
        ThetaEvidence::Interpolated
    } else {
        ThetaEvidence::Unmeasured
    }
}

/// The value as stored: float32 values print at float32 precision (0.6, not 0.6000000238418579).
fn shown(v: f64) -> String {
    if (v as f32) as f64 == v {
        format!("{}", v as f32)
    } else {
        format!("{v}")
    }
}

fn refused(name: &str, v: f64) -> String {
    if v.is_finite() {
        format!(
            "{name} = {}: outside 0.6 to 1, the range with finite-difference L1 evidence; unmeasured",
            shown(v)
        )
    } else {
        format!("{name} = {}: not finite; unmeasured", shown(v))
    }
}

/// The finite-difference verdict on `1D Theta`: `Ok(None)` for the default 1, `Ok(Some(detail))`
/// for an admitted value, `Err(detail)` for a refused one (key [`THETA_KEY`]).
pub fn fd_theta(theta: f64) -> Result<Option<String>, String> {
    const NAME: &str = "1D Theta";
    let v = shown(theta);
    match classify(theta) {
        ThetaEvidence::Default => Ok(None),
        ThetaEvidence::NearOne => Ok(Some(format!(
            "{NAME} = {v}: within {THETA_TOLERANCE:e} of 1 (L1 evidence)"
        ))),
        ThetaEvidence::LowerEnd => Ok(Some(format!(
            "{NAME} = {v}: L1 evidence at 0.6 (Ungaged_area p03)"
        ))),
        ThetaEvidence::Interpolated => Ok(Some(format!(
            "{NAME} = {v}: interpolated between the L1 evidence at 0.6 (Ungaged_area p03) and 1, not measured"
        ))),
        ThetaEvidence::Unmeasured => Err(refused(NAME, theta)),
    }
}

/// The start of the refusal detail for a multi-step warm-up whose warm-up theta differs from
/// `1D Theta` on a plan with 2D areas; [`fd_theta_warmup`] appends the two values and the step
/// count.
pub const MULTI_STEP_WARMUP: &str = "multi-step warm-up with warm-up theta ≠ 1D Theta beside 2D areas: \
     engine warm-up uses 1D Theta; unmeasured";

/// The finite-difference verdict on `1D Theta Warmup` (key [`THETA_WARMUP_KEY`]): `Ok(None)` for
/// the default 1 (or, on a 1D-only plan, any value the warm-up does not read), `Ok(Some(detail))`
/// for an admitted value, `Err(detail)` for a refused one.
///
/// In order: a value outside the range of [`fd_theta`] is refused as unmeasured; then, with more
/// than one warm-up step (`warmup_steps` > 1) on a plan that is not `one_d_only`, a warm-up theta
/// that differs from `theta` is refused with [`MULTI_STEP_WARMUP`]. The two are the stored
/// float32 values, compared exactly. Every other in-range value is admitted: the detail gives the
/// value and states that it is read, that a 1D-only warm-up steps with `1D Theta`, and where the
/// L1 evidence is.
pub fn fd_theta_warmup(
    theta_warmup: f64,
    theta: f64,
    warmup_steps: f64,
    one_d_only: bool,
) -> Result<Option<String>, String> {
    const NAME: &str = "1D Theta Warmup";
    let evidence = classify(theta_warmup);
    if evidence == ThetaEvidence::Unmeasured {
        return Err(refused(NAME, theta_warmup));
    }
    let multi_step = warmup_steps > 1.0 && theta_warmup != theta;
    if multi_step && !one_d_only {
        return Err(format!(
            "{MULTI_STEP_WARMUP} ({NAME} = {}, 1D Theta = {}, {warmup_steps} warm-up steps)",
            shown(theta_warmup),
            shown(theta)
        ));
    }
    match evidence {
        ThetaEvidence::Default if !multi_step => Ok(None),
        _ if multi_step => Ok(Some(format!(
            "{NAME} = {}: read; a 1D-only warm-up of {warmup_steps} steps uses 1D Theta = {}; \
             L1 evidence on derived 4-step (Ungaged_area p03) and 20-step (JunctionHydraulics \
             p01) warm-ups",
            shown(theta_warmup),
            shown(theta)
        ))),
        _ => Ok(Some(format!(
            "{NAME} = {}: read; 1D-only warm-up uses 1D Theta; L1 evidence at warm-up 0.8 \
             (row 74, u9e762e612600); interpolated elsewhere in [0.6, 1]",
            shown(theta_warmup)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_value(v: f32) -> f64 {
        f64::from(v)
    }

    #[test]
    fn float32_ends_count_as_the_ends() {
        assert_eq!(f32_value(0.6), 0.6000000238418579);
        assert_eq!(classify(f32_value(0.6)), ThetaEvidence::LowerEnd);
        assert_eq!(classify(0.6), ThetaEvidence::LowerEnd);
        assert_eq!(classify(1.0), ThetaEvidence::Default);
        // The float32 neighbours of 1 are inside the tolerance and still admitted.
        assert_eq!(
            classify(f32_value(1.0_f32.next_down())),
            ThetaEvidence::NearOne
        );
        assert_eq!(
            classify(f32_value(1.0_f32.next_up())),
            ThetaEvidence::NearOne
        );
        assert_eq!(
            classify(f32_value(0.6_f32.next_down())),
            ThetaEvidence::LowerEnd
        );
        // Just beyond the tolerance on the outside of each end.
        assert_eq!(classify(0.6 - 2e-6), ThetaEvidence::Unmeasured);
        assert_eq!(classify(1.0 + 2e-6), ThetaEvidence::Unmeasured);
    }

    #[test]
    fn the_corpus_values_and_the_ends_of_the_range() {
        for (v, want) in [
            (f32_value(0.59), ThetaEvidence::Unmeasured),
            (f32_value(0.6), ThetaEvidence::LowerEnd),
            (f32_value(0.8), ThetaEvidence::Interpolated),
            (f32_value(0.9), ThetaEvidence::Interpolated),
            (1.0, ThetaEvidence::Default),
            (f32_value(1.01), ThetaEvidence::Unmeasured),
            (f64::NAN, ThetaEvidence::Unmeasured),
            (f64::INFINITY, ThetaEvidence::Unmeasured),
            (f64::NEG_INFINITY, ThetaEvidence::Unmeasured),
            (0.0, ThetaEvidence::Unmeasured),
            (0.5, ThetaEvidence::Unmeasured),
        ] {
            assert_eq!(classify(v), want, "{v}");
        }
    }

    #[test]
    fn theta_verdicts_and_details() {
        assert_eq!(fd_theta(1.0), Ok(None));
        assert_eq!(
            fd_theta(f32_value(0.6)),
            Ok(Some(
                "1D Theta = 0.6: L1 evidence at 0.6 (Ungaged_area p03)".to_owned()
            ))
        );
        assert_eq!(
            fd_theta(f32_value(0.8)),
            Ok(Some(
                "1D Theta = 0.8: interpolated between the L1 evidence at 0.6 (Ungaged_area p03) \
                 and 1, not measured"
                    .to_owned()
            ))
        );
        assert_eq!(
            fd_theta(f32_value(0.59)),
            Err(
                "1D Theta = 0.59: outside 0.6 to 1, the range with finite-difference L1 \
                 evidence; unmeasured"
                    .to_owned()
            )
        );
        assert_eq!(
            fd_theta(f32_value(1.01)),
            Err(
                "1D Theta = 1.01: outside 0.6 to 1, the range with finite-difference L1 \
                 evidence; unmeasured"
                    .to_owned()
            )
        );
        assert_eq!(
            fd_theta(f64::NAN),
            Err("1D Theta = NaN: not finite; unmeasured".to_owned())
        );
        let near = fd_theta(f32_value(1.0_f32.next_down())).expect("admitted");
        assert_eq!(
            near.as_deref(),
            Some("1D Theta = 0.99999994: within 1e-6 of 1 (L1 evidence)")
        );
    }

    fn admitted_warmup_detail(v: f32) -> String {
        format!(
            "1D Theta Warmup = {v}: read; 1D-only warm-up uses 1D Theta; L1 evidence at warm-up 0.8 \
             (row 74, u9e762e612600); interpolated elsewhere in [0.6, 1]"
        )
    }

    #[test]
    fn warmup_verdicts_follow_the_same_range() {
        // One warm-up step, 1D Theta 1: only the range decides.
        let one_step = |warmup: f64| fd_theta_warmup(warmup, 1.0, 1.0, false);
        assert_eq!(one_step(1.0), Ok(None));
        for v in [0.6_f32, 0.8, 0.9] {
            assert_eq!(one_step(f32_value(v)), Ok(Some(admitted_warmup_detail(v))));
        }
        assert_eq!(
            one_step(f32_value(0.59)),
            Err(
                "1D Theta Warmup = 0.59: outside 0.6 to 1, the range with finite-difference L1 \
                 evidence; unmeasured"
                    .to_owned()
            )
        );
        assert!(one_step(f32_value(1.01)).is_err());
        assert_eq!(
            one_step(f64::NAN),
            Err("1D Theta Warmup = NaN: not finite; unmeasured".to_owned())
        );
    }

    #[test]
    fn multi_step_warmup_beside_2d_areas_needs_the_warmup_theta_to_equal_1d_theta() {
        let (theta, warmup) = (f32_value(0.6), f32_value(0.8));
        let with_2d = |w: f64, t: f64, steps: f64| fd_theta_warmup(w, t, steps, false);
        // 1 step, unequal (Ungaged_area p03, ledger row 74): the in-range verdict.
        assert_eq!(
            with_2d(warmup, theta, 1.0),
            Ok(Some(admitted_warmup_detail(0.8)))
        );
        // 1 step, equal.
        assert_eq!(
            with_2d(theta, theta, 1.0),
            Ok(Some(admitted_warmup_detail(0.6)))
        );
        // 2 steps, equal.
        assert_eq!(
            with_2d(theta, theta, 2.0),
            Ok(Some(admitted_warmup_detail(0.6)))
        );
        assert_eq!(with_2d(1.0, 1.0, 20.0), Ok(None));
        // 2 steps, unequal: refused, the values and the step count appended.
        assert_eq!(
            with_2d(warmup, theta, 2.0),
            Err(
                "multi-step warm-up with warm-up theta ≠ 1D Theta beside 2D areas: engine \
                 warm-up uses 1D Theta; unmeasured (1D Theta Warmup = 0.8, 1D Theta = 0.6, 2 \
                 warm-up steps)"
                    .to_owned()
            )
        );
        // The default warm-up theta 1 against a 1D Theta of 0.8 over 30 steps.
        assert_eq!(
            with_2d(1.0, f32_value(0.8), 30.0),
            Err(format!(
                "{MULTI_STEP_WARMUP} (1D Theta Warmup = 1, 1D Theta = 0.8, 30 warm-up steps)"
            ))
        );
        // No warm-up steps: nothing to compare.
        assert_eq!(
            with_2d(warmup, theta, 0.0),
            Ok(Some(admitted_warmup_detail(0.8)))
        );
        // Out of range is refused as out of range, whatever the steps.
        assert_eq!(
            with_2d(f32_value(0.59), theta, 2.0),
            with_2d(f32_value(0.59), 1.0, 1.0)
        );
        // Exact comparison: one float32 step apart is different.
        assert!(with_2d(f32_value(1.0_f32.next_down()), 1.0, 2.0).is_err());
    }

    #[test]
    fn a_1d_only_multi_step_warmup_is_admitted_at_any_in_range_warmup_theta() {
        let one_d = |w: f64, t: f64, steps: f64| fd_theta_warmup(w, t, steps, true);
        // Ungaged_area p02 (4 steps at 0.8 against 0.6) and Manning'snCalibra (30 steps at the
        // default 1 against 0.8): admitted, the warm-up stepping with 1D Theta.
        assert_eq!(
            one_d(f32_value(0.8), f32_value(0.6), 4.0),
            Ok(Some(
                "1D Theta Warmup = 0.8: read; a 1D-only warm-up of 4 steps uses 1D Theta = 0.6; \
                 L1 evidence on derived 4-step (Ungaged_area p03) and 20-step \
                 (JunctionHydraulics p01) warm-ups"
                    .to_owned()
            ))
        );
        assert!(one_d(1.0, f32_value(0.8), 30.0).unwrap().is_some());
        // Equal values and single steps give the verdicts of a plan with 2D areas.
        for (w, t, steps) in [(1.0, 1.0, 20.0), (f32_value(0.8), f32_value(0.6), 1.0)] {
            assert_eq!(one_d(w, t, steps), fd_theta_warmup(w, t, steps, false));
        }
        // The range still decides first.
        assert!(one_d(f32_value(0.59), 1.0, 4.0).is_err());
        assert!(one_d(f64::NAN, 1.0, 4.0).is_err());
    }
}
