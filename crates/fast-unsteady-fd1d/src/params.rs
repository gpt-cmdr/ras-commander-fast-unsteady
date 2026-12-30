//! Solver parameters read from the plan HDF (`Plan Data/Plan Parameters` and
//! `Plan Data/Plan Information`), with the defaults and replacements the native solver applies
//! after reading (specs P1-01 section 4, P1-04 sections 2-3).

use crate::Refusal;
use crate::core_switches::CoreSwitches;
use fast_unsteady_bundle::hdf::Value;
use fast_unsteady_bundle::theta as theta_range;
use serde::Serialize;
use std::collections::BTreeMap;

/// `Friction Slope Average Method (XS)` (HEC-RAS Hydraulic Reference Manual, friction slope
/// methods; P1-02 section 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FrictionMethod {
    /// `Program Selects Appropriate Method`: the average friction slope where the downstream
    /// slope is negative or above the upstream one, else the harmonic mean. Admitted only with
    /// `FAST_UNSTEADY_PROGRAM_SELECTS_FRICTION=1` (static-confirmed, ungraded); the start state
    /// keeps the average friction slope, which is an assumption.
    ProgramSelects = 0,
    AverageConveyance = 1,
    AverageFrictionSlope = 2,
    GeometricMean = 3,
    HarmonicMean = 4,
}

#[derive(Debug, Clone, Serialize)]
pub struct Params {
    /// `1D Theta`.
    pub theta: f32,
    /// `1D Theta Warmup`.
    pub theta_warmup: f32,
    /// `1D Maximum Iterations` (MxIter): iteration index runs 0..=max_iter.
    pub max_iter: u32,
    /// `1D Maximum Iterations Without Improvement` (0 disables).
    pub max_iter_without_improvement: u32,
    /// `1D Water Surface Elevation Tolerance` (ZTol).
    pub ztol: f32,
    /// `1D Flow Tolerance` (QTol), after the NaN -> 3.4e38, non-positive -> 3.0e38 rule.
    pub qtol: f32,
    /// `1D Storage Area Elevation Tolerance` (ZSATol).
    pub zsatol: f32,
    /// `1D Maximum Water Surface Error To Abort`, non-positive -> 10.0.
    pub dz_abort: f32,
    /// `1D-2D Number of Warmup Steps` (W).
    pub warmup_steps: u32,
    /// Warm-up step size in seconds: `1D-2D Warmup Time Step (hours)` when inside
    /// (0, 3.4e38), else the computation interval.
    pub warmup_dt_s: f32,
    /// Warm-up step size of a run without 2D areas: the computation interval, except that
    /// HEC-RAS 6.6 takes a shorter entered warm-up step ([`Self::enter_warmup_step`]).
    pub river_warmup_dt_s: f32,
    /// An iteration without a finite solution is followed by one halfway back to the state
    /// the step began with (6.6 rule set). Otherwise the run stops before applying the update.
    pub overflow_steps_back: bool,
    /// Computation interval in seconds (float32, as the native clock).
    pub dt_s: f32,
    /// Computation interval in whole seconds (for the time axis).
    pub dt_whole_s: i64,
    /// Output interval in whole seconds.
    pub output_whole_s: i64,
    /// `Gravity`.
    pub gravity: f32,
    pub friction: FrictionMethod,
    /// `FAST_UNSTEADY_ENERGY_JUNCTION_THETA` (static-confirmed, ungraded).
    #[serde(skip)]
    pub energy_junction_theta: bool,
    /// `FAST_UNSTEADY_STEP_BOUNDARY_VOLUMES` (static-confirmed, ungraded).
    #[serde(skip)]
    pub step_boundary_volumes: bool,
    /// `HDF Write Warmup`.
    pub write_warmup: bool,
    pub pardiso: bool,
    /// `1D Cores` (only PARDISO uses it).
    pub cores: i64,
}

fn f(p: &BTreeMap<String, Value>, k: &str) -> Result<f64, Refusal> {
    p.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| Refusal::invalid(format!("Plan Parameters: missing numeric {k}")))
}

fn t<'a>(p: &'a BTreeMap<String, Value>, k: &str) -> Result<&'a str, Refusal> {
    p.get(k)
        .and_then(Value::as_text)
        .ok_or_else(|| Refusal::invalid(format!("Plan Parameters: missing text {k}")))
}

pub(crate) fn steady_settings(
    p: &BTreeMap<String, Value>,
) -> Result<(f32, FrictionMethod), Refusal> {
    let friction = match t(p, "Friction Slope Average Method (XS)")? {
        "Average Conveyance" => FrictionMethod::AverageConveyance,
        "Average Friction Slope" => FrictionMethod::AverageFrictionSlope,
        "Geometric Mean Friction Slope" => FrictionMethod::GeometricMean,
        "Harmonic Mean Friction Slope" => FrictionMethod::HarmonicMean,
        other => {
            return Err(Refusal::unsupported(
                "plan.friction_slope_method",
                format!("Friction Slope Average Method (XS) = {other}"),
                "P1",
            ));
        }
    };
    Ok((f(p, "Gravity")? as f32, friction))
}

/// [`steady_settings`] for the unsteady finite-difference solver, which with `program_selects`
/// also admits the option the plan file calls program selects (both spellings HEC-RAS holds).
fn solver_settings(
    p: &BTreeMap<String, Value>,
    program_selects: bool,
) -> Result<(f32, FrictionMethod), Refusal> {
    let method = t(p, "Friction Slope Average Method (XS)")?;
    if program_selects
        && matches!(
            method,
            "Program Selects Appropriate Method" | "Program Selects Appropriate method"
        )
    {
        return Ok((f(p, "Gravity")? as f32, FrictionMethod::ProgramSelects));
    }
    steady_settings(p)
}

impl Params {
    /// Applies the HEC-RAS 6.6 rule for the entered warm-up step on a river: it counts when it is
    /// shorter than the computation interval, and a longer one is ignored. HEC-RAS 7.0.2 ignores
    /// both.
    pub(crate) fn enter_warmup_step(&mut self) {
        self.river_warmup_dt_s = self.warmup_dt_s.min(self.dt_s);
    }

    /// Reads and checks the parameters. `computation_interval` and `output_interval` are the
    /// `Plan Information` strings (e.g. `5MIN`, `1HOUR`), already parsed to seconds.
    /// The warm-up theta verdict is the one of a plan with 2D areas; see
    /// [`Self::from_plan_layout`].
    pub fn from_plan(
        p: &BTreeMap<String, Value>,
        computation_interval_s: i64,
        output_interval_s: i64,
    ) -> Result<Self, Refusal> {
        Self::from_plan_layout(p, computation_interval_s, output_interval_s, false)
    }

    /// [`Self::from_plan`] for a reach that is (`one_d_only`) or is not the whole plan: a 1D-only
    /// plan admits a multi-step warm-up whose warm-up theta differs from `1D Theta`, which its
    /// warm-up does not read (`fast_unsteady_bundle::theta`).
    pub fn from_plan_layout(
        p: &BTreeMap<String, Value>,
        computation_interval_s: i64,
        output_interval_s: i64,
        one_d_only: bool,
    ) -> Result<Self, Refusal> {
        let method = t(p, "1D Methodology")?;
        if method != "Finite Difference" {
            return Err(Refusal::unsupported(
                "plan.1d_methodology",
                format!("1D Methodology = {method}; only Finite Difference is P1"),
                "P3",
            ));
        }
        let pardiso = t(p, "Pardiso Solver")? == "True";
        if pardiso && !cfg!(any(feature = "faer", feature = "mkl-link")) {
            return Err(Refusal::unsupported(
                "plan.pardiso_solver",
                "enable the faer or linked oneMKL backend for PARDISO plans",
                "P2",
            ));
        }
        let switches = CoreSwitches::from_env().map_err(Refusal::invalid)?;
        let (gravity, friction) = solver_settings(p, switches.program_selects_friction)?;
        let qtol = f(p, "1D Flow Tolerance")? as f32;
        let qtol = if qtol.is_nan() {
            3.4e38
        } else if qtol <= 0.0 {
            3.0e38
        } else {
            qtol
        };
        let dz_abort = f(p, "1D Maximum Water Surface Error To Abort")? as f32;
        let dz_abort = if dz_abort <= 0.0 { 10.0 } else { dz_abort };
        // The native step clock keeps dt in hours (double) and converts it once to float32
        // seconds: (float)(hours) * 3600.
        let dt_s = ((computation_interval_s as f64 / 3600.0) as f32) * 3600.0;
        let warm_h = f(p, "1D-2D Warmup Time Step (hours)")? as f32;
        let warmup_dt_s = if warm_h > 0.0 && warm_h < 3.4e38 {
            warm_h * 3600.0
        } else {
            dt_s
        };
        // The admitted theta range and the multi-step warm-up rule are the ones `capabilities`
        // applies (`theta_range`), so the two refuse the same plans with the same key and detail.
        let theta_value = f(p, "1D Theta")?;
        let theta_warmup_value = f(p, "1D Theta Warmup")?;
        let warmup_steps_value = f(p, "1D-2D Number of Warmup Steps")?;
        theta_range::fd_theta(theta_value).map_err(|detail| {
            Refusal::unsupported(
                theta_range::THETA_KEY,
                detail,
                theta_range::UNMEASURED_PHASE,
            )
        })?;
        let warmup_verdict = theta_range::fd_theta_warmup(
            theta_warmup_value,
            theta_value,
            warmup_steps_value,
            one_d_only,
        );
        warmup_verdict.map_err(|detail| {
            Refusal::unsupported(
                theta_range::THETA_WARMUP_KEY,
                detail,
                theta_range::UNMEASURED_PHASE,
            )
        })?;
        let theta = theta_value as f32;
        let theta_warmup = theta_warmup_value as f32;
        let max_iter_wo = f(p, "1D Maximum Iterations Without Improvement")?;
        if !max_iter_wo.is_finite() || max_iter_wo < 0.0 {
            return Err(Refusal::unsupported(
                "plan.max_iterations_without_improvement",
                format!("1D Maximum Iterations Without Improvement = {max_iter_wo}"),
                "P1",
            ));
        }
        Ok(Self {
            theta,
            theta_warmup,
            max_iter: f(p, "1D Maximum Iterations")? as u32,
            max_iter_without_improvement: max_iter_wo as u32,
            ztol: f(p, "1D Water Surface Elevation Tolerance")? as f32,
            qtol,
            zsatol: f(p, "1D Storage Area Elevation Tolerance")? as f32,
            dz_abort,
            warmup_steps: warmup_steps_value as u32,
            warmup_dt_s,
            river_warmup_dt_s: dt_s,
            overflow_steps_back: false,
            dt_s,
            dt_whole_s: computation_interval_s,
            output_whole_s: output_interval_s,
            gravity,
            friction,
            energy_junction_theta: switches.energy_junction_theta,
            step_boundary_volumes: switches.step_boundary_volumes,
            write_warmup: t(p, "HDF Write Warmup")? == "True",
            pardiso,
            cores: f(p, "1D Cores")? as i64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{FrictionMethod, Params, solver_settings, steady_settings};
    use fast_unsteady_bundle::capability::{Support, theta_features};
    use fast_unsteady_bundle::hdf::Value;
    use std::collections::BTreeMap;

    fn f32v(v: f32) -> f64 {
        f64::from(v)
    }

    /// A finite-difference plan's Plan Parameters with the given theta settings and warm-up steps.
    fn plan(theta: f64, warmup: f64, warmup_steps: i64) -> BTreeMap<String, Value> {
        let text = |s: &str| Value::Text(s.to_owned());
        BTreeMap::from([
            ("1D Methodology".to_owned(), text("Finite Difference")),
            ("Pardiso Solver".to_owned(), text("False")),
            (
                "Friction Slope Average Method (XS)".to_owned(),
                text("Average Conveyance"),
            ),
            ("Gravity".to_owned(), Value::Float(32.174)),
            ("1D Flow Tolerance".to_owned(), Value::Float(f64::NAN)),
            (
                "1D Maximum Water Surface Error To Abort".to_owned(),
                Value::Float(100.0),
            ),
            (
                "1D-2D Warmup Time Step (hours)".to_owned(),
                Value::Float(0.0),
            ),
            ("1D Theta".to_owned(), Value::Float(theta)),
            ("1D Theta Warmup".to_owned(), Value::Float(warmup)),
            (
                "1D Maximum Iterations Without Improvement".to_owned(),
                Value::Int(0),
            ),
            ("1D Maximum Iterations".to_owned(), Value::Int(20)),
            (
                "1D Water Surface Elevation Tolerance".to_owned(),
                Value::Float(0.02),
            ),
            (
                "1D Storage Area Elevation Tolerance".to_owned(),
                Value::Float(0.05),
            ),
            (
                "1D-2D Number of Warmup Steps".to_owned(),
                Value::Int(warmup_steps),
            ),
            ("HDF Write Warmup".to_owned(), text("False")),
            ("1D Cores".to_owned(), Value::Int(0)),
        ])
    }

    #[test]
    fn program_selects_friction_is_admitted_only_with_its_switch() {
        let mut pp = plan(1.0, 1.0, 0);
        for name in [
            "Program Selects Appropriate Method",
            "Program Selects Appropriate method",
        ] {
            let key = "Friction Slope Average Method (XS)".to_owned();
            pp.insert(key, Value::Text(name.to_owned()));
            let refused = solver_settings(&pp, false).unwrap_err();
            assert_eq!(refused.feature, "plan.friction_slope_method");
            let (_, friction) = solver_settings(&pp, true).unwrap();
            assert_eq!(friction, FrictionMethod::ProgramSelects);
            // The reader of the finite-volume start state is unchanged.
            assert!(steady_settings(&pp).is_err());
        }
    }

    #[test]
    fn iterations_without_improvement_are_read_and_bad_values_refused() {
        let key = "1D Maximum Iterations Without Improvement".to_owned();
        let mut pp = plan(1.0, 1.0, 0);
        for limit in [0, 1, 5] {
            pp.insert(key.clone(), Value::Int(limit));
            let params = Params::from_plan(&pp, 60, 3600).unwrap();
            assert_eq!(i64::from(params.max_iter_without_improvement), limit);
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            pp.insert(key.clone(), Value::Float(bad));
            let refused = Params::from_plan(&pp, 60, 3600).unwrap_err();
            assert_eq!(refused.feature, "plan.max_iterations_without_improvement");
        }
    }

    /// The model read and `capabilities` give one verdict on every pair of theta settings with 0,
    /// 1 or 2 warm-up steps, beside 2D areas and on a 1D-only plan: the read refuses with the
    /// first refusal `capabilities` lists (theta before warm-up theta), same key and detail, and
    /// admits exactly the cases `capabilities` does not refuse.
    #[test]
    fn the_model_read_refuses_exactly_what_capabilities_refuses() {
        // 5 admitted values (0.6, 0.8, 0.9, 1 and the float32 below 1): every in-range pair with 0
        // or 1 warm-up steps (25 each). With 2 steps beside 2D areas only the 5 equal pairs, the
        // other 20 in-range pairs being the multi-step refusals; a 1D-only plan admits all 25.
        for (one_d_only, counts) in [(false, (55, 308, 20)), (true, (75, 288, 0))] {
            assert_eq!(
                read_and_capabilities_agree(one_d_only),
                counts,
                "{one_d_only}"
            );
        }
    }

    /// (admitted, refused, multi-step refusals) over the theta grid.
    fn read_and_capabilities_agree(one_d_only: bool) -> (usize, usize, usize) {
        let values = [
            f32v(0.59),
            f32v(0.6),
            f32v(0.8),
            f32v(0.9),
            1.0,
            f32v(1.0_f32.next_down()),
            f32v(1.01),
            f64::NAN,
            f64::INFINITY,
            0.0,
            0.5,
        ];
        let (mut admitted, mut refused, mut multi_step) = (0, 0, 0);
        for steps in [0, 1, 2] {
            for theta in values {
                for warmup in values {
                    let pp = plan(theta, warmup, steps);
                    let capability_refusals: Vec<(String, String)> =
                        theta_features(&pp, false, one_d_only)
                            .into_iter()
                            .filter(|f| matches!(f.support, Support::Refused { .. }))
                            .map(|f| (f.key, f.detail))
                            .collect();
                    match Params::from_plan_layout(&pp, 60, 3600, one_d_only) {
                        Ok(params) => {
                            admitted += 1;
                            assert!(
                                capability_refusals.is_empty(),
                                "theta {theta}, warm-up {warmup}, {steps} steps: read admitted, \
                                 capabilities refused {capability_refusals:?}"
                            );
                            assert_eq!(params.theta.to_bits(), (theta as f32).to_bits());
                            assert_eq!(params.theta_warmup.to_bits(), (warmup as f32).to_bits());
                            assert_eq!(i64::from(params.warmup_steps), steps);
                        }
                        Err(refusal) => {
                            refused += 1;
                            if refusal.detail.starts_with("multi-step warm-up") {
                                multi_step += 1;
                            }
                            assert!(!refusal.invalid, "{refusal:?}");
                            assert_eq!(refusal.planned_phase, "unknown");
                            assert_eq!(
                                capability_refusals.first(),
                                Some(&(refusal.feature.clone(), refusal.detail.clone())),
                                "theta {theta}, warm-up {warmup}, {steps} steps"
                            );
                        }
                    }
                }
            }
        }
        (admitted, refused, multi_step)
    }
}
