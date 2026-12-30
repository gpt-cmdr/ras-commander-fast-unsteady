//! `early-check`: what no solver runs of a plan that HEC-RAS has not prepared yet, as JSON.

use fast_unsteady_2d::route::early::{self, Early};
use fast_unsteady_bundle::ruleset::RuleSet;
use serde_json::{Value, json};
use std::path::Path;

pub const SCHEMA: &str = "fast-unsteady-early-check/v1";

/// The report, and whether it refuses the plan.
pub fn report(plan: &Path, ruleset: Option<RuleSet>) -> Result<(Value, bool), String> {
    let Early {
        refusals,
        not_checked,
        geometry_hdf,
        geometry_edited_since,
        ruleset,
    } = early::check(plan, ruleset)?;
    let refused = !refusals.is_empty();
    let refusals: Vec<Value> = refusals
        .iter()
        .map(|r| json!({"key": r.key, "detail": r.detail, "support": "refused"}))
        .collect();
    let report = json!({
        "schema": SCHEMA,
        "plan": plan,
        // Never "supported": only the prepared plan can be assessed in full.
        "verdict": if refused { "refused" } else { "nothing_found" },
        "ruleset": ruleset.map(RuleSet::name),
        "refusals": refusals,
        "not_checked": not_checked,
        "geometry_hdf": geometry_hdf,
        "geometry_edited_since": geometry_edited_since,
    });
    Ok((report, refused))
}
