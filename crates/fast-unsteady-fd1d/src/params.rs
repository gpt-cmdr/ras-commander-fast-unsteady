//! Solver parameters read from the plan HDF (`Plan Data/Plan Parameters` and
//! `Plan Data/Plan Information`), with the defaults and replacements the native solver applies
//! after reading.

use crate::Refusal;
use fast_unsteady_bundle::hdf::Value;
use serde::Serialize;
use std::collections::BTreeMap;

/// `Friction Slope Average Method (XS)` (HEC-RAS Hydraulic Reference Manual, friction slope
/// methods).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FrictionMethod {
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
    /// Computation interval in seconds (float32, as the native clock).
    pub dt_s: f32,
    /// Computation interval in whole seconds (for the time axis).
    pub dt_whole_s: i64,
    /// Output interval in whole seconds.
    pub output_whole_s: i64,
    /// `Gravity`.
    pub gravity: f32,
    pub friction: FrictionMethod,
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

impl Params {
    /// Reads and checks the parameters. `computation_interval` and `output_interval` are the
    /// `Plan Information` strings (e.g. `5MIN`, `1HOUR`), already parsed to seconds.
    pub fn from_plan(
        p: &BTreeMap<String, Value>,
        computation_interval_s: i64,
        output_interval_s: i64,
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
        let (gravity, friction) = steady_settings(p)?;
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
        let theta = f(p, "1D Theta")? as f32;
        let theta_warmup = f(p, "1D Theta Warmup")? as f32;
        if !(theta > 0.0 && theta <= 1.0) {
            return Err(Refusal::invalid(format!("1D Theta = {theta}")));
        }
        let max_iter_wo = f(p, "1D Maximum Iterations Without Improvement")?;
        if max_iter_wo != 0.0 {
            return Err(Refusal::unsupported(
                "plan.max_iterations_without_improvement",
                "the no-improvement exit and best-iteration restore are not pinned (spec gap 7)",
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
            warmup_steps: f(p, "1D-2D Number of Warmup Steps")? as u32,
            warmup_dt_s,
            dt_s,
            dt_whole_s: computation_interval_s,
            output_whole_s: output_interval_s,
            gravity,
            friction,
            write_warmup: t(p, "HDF Write Warmup")? == "True",
            pardiso,
            cores: f(p, "1D Cores")? as i64,
        })
    }
}
