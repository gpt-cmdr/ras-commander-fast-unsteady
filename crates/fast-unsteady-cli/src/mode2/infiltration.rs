//! Bind the native 2D layer reader and loss arithmetic at the CLI, which already
//! depends on both engines. No Mode 1 routing, output or solver is called.
use fast_unsteady_2d::infiltration::{
    CURVE_NUMBER_DATASETS, DEFICIT_CONSTANT_DATASETS, GREEN_AMPT_DATASETS, InfiltrationLoss,
    LossState, PERCENT_IMPERVIOUS_DATASETS, cn_loss_mode, cn_rounding_native_from_env,
};
use fast_unsteady_bundle::{hdf::H5, ruleset::RuleSet};
use fast_unsteady_swe_mode2::ras2025::infiltration::{Model, State, Volumes};
use serde_json::{Map, Value, json};
use std::sync::Arc;

const CURVE_NUMBER: &str = "SCS Curve Number";

#[derive(Debug)]
struct Loss(InfiltrationLoss);
struct Trial<'a>(LossState<'a>);

impl Model for Loss {
    fn method(&self) -> &'static str {
        if self.0.is_green_ampt() {
            "Green-Ampt"
        } else if self.0.is_deficit_constant() {
            "Deficit and Constant"
        } else {
            CURVE_NUMBER
        }
    }
    fn start(&self) -> Box<dyn State + '_> {
        Box::new(Trial(self.0.state()))
    }
}

impl State for Trial<'_> {
    fn route_trial(&mut self, dt: f64, rates: &mut [f64]) -> Result<(), String> {
        self.0.route_trial(dt, rates)
    }
    fn accept_trial(&mut self) {
        self.0.accept_trial();
    }
}

// Classifications are optional map metadata. A parameter from a second method,
// an unknown dataset, or a nested group cannot be silently ignored.
fn members(h: &H5, base: &str, name: &str) -> Result<Vec<String>, String> {
    let path = format!("{base}/{name}");
    let (groups, mut sets) = h.members(&path)?;
    if !groups.is_empty() {
        return Err(format!("{path}: unsupported groups {groups:?}"));
    }
    for key in h.attrs(&path)?.keys() {
        if !["Date Last Modified", "File Date", "Filename", "Layername"]
            .iter()
            .any(|suffix| key == &format!("{name} {suffix}"))
        {
            return Err(format!("{path}: unsupported attribute {key}"));
        }
    }
    sets.sort();
    Ok(sets)
}

pub(super) fn read(h: &H5, area: &str, cells: usize) -> Result<Arc<dyn Model>, String> {
    let base = format!("Geometry/2D Flow Areas/{area}");
    let sets = members(h, &base, "Infiltration")?;
    let matches = |allowed: &[&str], props: bool| {
        sets.iter()
            .all(|s| allowed.contains(&s.as_str()) || (props && s == "Properties"))
    };
    let has = |name: &str| sets.iter().any(|s| s == name);
    if !(has("Curve Number") && matches(&CURVE_NUMBER_DATASETS, true)
        || has("Initial Deficit") && matches(&DEFICIT_CONSTANT_DATASETS, false)
        || has("Wetting Front Suction") && matches(&GREEN_AMPT_DATASETS, false))
    {
        return Err(format!(
            "{base}/Infiltration: unknown or mixed loss method {sets:?}"
        ));
    }
    let pi = "Percent Impervious";
    if h.exists(&format!("{base}/{pi}"))? {
        let sets = members(h, &base, pi)?;
        if sets
            .iter()
            .any(|s| !PERCENT_IMPERVIOUS_DATASETS.contains(&s.as_str()))
        {
            return Err(format!("{base}/{pi}: unsupported datasets {sets:?}"));
        }
        let (_, pct) = h.f32_array(&format!("{base}/{pi}/{pi}"))?;
        if pct.iter().any(|&v| v > 100.0) {
            return Err(format!("{base}/{pi}: percent exceeds 100"));
        }
    }
    let loss = InfiltrationLoss::read(h, area, cells, RuleSet::Hecras70)?
        .ok_or_else(|| format!("{base}: missing Infiltration"))?;
    Ok(Arc::new(Loss(loss)))
}

/// Resolve the same switches as the layer reader before any output is written.
/// Rounding also affects pervious fractions. Only Curve Number uses the loss mode.
pub(super) fn settings(
    problem: &fast_unsteady_swe_mode2::ras2025::MultiProblem,
) -> Result<Map<String, Value>, String> {
    let mut methods = problem
        .areas
        .iter()
        .filter_map(|area| area.infiltration.as_ref())
        .map(|layer| layer.method());
    let mut fields = Map::new();
    if methods.clone().any(|method| method != "none") {
        fields.insert(
            "cn_rounding_native".into(),
            json!(cn_rounding_native_from_env()?),
        );
    }
    if methods.any(|method| method == CURVE_NUMBER) {
        let mode = cn_loss_mode()?;
        fields.insert("cn_loss_mode".into(), json!(mode.as_str()));
        fields.insert("cn_loss_divides".into(), json!(mode.divides()));
    }
    Ok(fields)
}

pub(super) fn add_totals(summary: &mut Value, v: Volumes) {
    summary["rain_gross_ft3"] = json!(v.gross);
    summary["infiltration_loss_ft3"] = json!(v.loss);
    summary["rain_excess_ft3"] = json!(v.excess);
}
