//! Area-wide rainfall excess compiled into an unsteady plan.

use crate::{Bundle, hdf::Value, ruleset::RuleSet};

/// Boundary-condition group in the compiled plan.
pub const GROUP: &str = "Precipitation Hydrographs";
const PATH: &str = "Event Conditions/Unsteady/Boundary Conditions/Precipitation Hydrographs";

/// Opt-in capability for one area-wide precipitation hydrograph.
pub const KEY: &str = "bc.2d_precipitation_hydrograph";

/// Refusal for an empty, duplicate, or unsupported area precipitation record.
pub const OUT_OF_SCOPE: &str = "bc.precip_hydrograph_out_of_scope";

/// An area-wide precipitation record in the simulation's time frame.
pub struct AreaPrecipitation {
    pub area: String,
    pub start_date: String,
    /// Each pair is elapsed days and depth in inches for the interval ending at that time.
    pub ordinates: Vec<[f32; 2]>,
}

/// Whether the plan holds an area precipitation hydrograph group.
pub fn present(bundle: &Bundle) -> Result<bool, String> {
    bundle.h5.exists(PATH)
}

/// Read the 7.0 US customary area precipitation record for the one-area reader.
/// A missing group is harmless. A present empty or ambiguous group is a refusal.
pub fn read(bundle: &Bundle) -> Result<Option<AreaPrecipitation>, String> {
    let h = &bundle.h5;
    if !h.exists(PATH)? {
        return Ok(None);
    }
    let (groups, datasets) = h.members(PATH)?;
    let [dataset] = datasets.as_slice() else {
        return Err("expected exactly one precipitation hydrograph on the 2D area".into());
    };
    if !groups.is_empty() {
        return Err("precipitation hydrograph group has unexpected children".into());
    }

    let plan = &bundle.summary.plan_parameters;
    let equation = match plan.get("2D Equation Set") {
        Some(Value::Texts(names)) if names.len() == 1 => Some(names[0].as_str()),
        Some(v) => v.as_text(),
        None => None,
    };
    if bundle.summary.ruleset != Some(RuleSet::Hecras70)
        || bundle.summary.units_system != "US Customary"
        || bundle.summary.cross_sections != 0
        || plan.get("2D Only").and_then(Value::as_text) != Some("True")
        || !matches!(equation, Some("Diffusion Wave" | "SWE-ELM"))
    {
        return Err(
            "precipitation hydrograph requires a US customary 7.0 2D-only diffusion-wave or SWE-ELM plan"
                .into(),
        );
    }

    let path = format!("{PATH}/{dataset}");
    let attrs = h.attrs(&path)?;
    let attr = |key| attrs.get(key).and_then(Value::as_text);
    let area = attr("2D Flow Area").filter(|s| !s.is_empty());
    let Some(area) = area.filter(|area| dataset.strip_prefix("2D: ") == Some(*area)) else {
        return Err("precipitation hydrograph does not name a single 2D area".into());
    };
    if attr("Data Type") != Some("PER-CUM") || attr("Interval") != Some("Days") {
        return Err("expected period depths at elapsed-day ordinates".into());
    }
    if attrs.contains_key("Units") {
        return Err(
            "precipitation hydrograph has an explicit unit outside the qualified format".into(),
        );
    }
    let start_date = attr("Start Date")
        .filter(|s| !s.is_empty())
        .ok_or("precipitation hydrograph is missing its start date")?;

    let (shape, values) = h.f32_array(&path)?;
    if !matches!(shape.as_slice(), [n, 2] if *n >= 2) {
        return Err("expected at least two elapsed-day/depth pairs".into());
    }
    let ordinates = values.as_chunks::<2>().0.to_vec();
    // A native period-end series can start after time zero. Its dry first record keeps
    // cumulative precipitation zero through that endpoint without inventing an initial depth.
    let [first_day, first_depth] = ordinates[0];
    if first_day < 0.0
        || first_depth != 0.0
        || ordinates
            .iter()
            .any(|&[day, depth]| !day.is_finite() || !depth.is_finite() || depth < 0.0)
        || ordinates.windows(2).any(|pair| pair[0][0] >= pair[1][0])
    {
        return Err("precipitation hydrograph requires a dry first ordinate at or after time zero and increasing times with finite nonnegative depths".into());
    }
    Ok(Some(AreaPrecipitation {
        area: area.to_owned(),
        start_date: start_date.to_owned(),
        ordinates,
    }))
}
