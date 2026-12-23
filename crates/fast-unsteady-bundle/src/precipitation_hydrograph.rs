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
    // A native period-end series can start after time zero. HEC-RAS 7.0.2 reads no depth from
    // its first ordinate when the series starts at time zero or one record interval after it:
    // a wet and a dry first ordinate give bitwise the same results there (docs/known-gaps.md).
    // At any later start a wet first ordinate is unverified and stays refused.
    let [first_day, first_depth] = ordinates[0];
    if first_day < 0.0
        || (first_depth != 0.0 && !first_depth_unread(&ordinates))
        || ordinates
            .iter()
            .any(|&[day, depth]| !day.is_finite() || !depth.is_finite() || depth < 0.0)
        || ordinates.windows(2).any(|pair| pair[0][0] >= pair[1][0])
    {
        return Err("precipitation hydrograph requires a first ordinate at time zero, one record interval after it, or a dry one later, and increasing times with finite nonnegative depths".into());
    }
    Ok(Some(AreaPrecipitation {
        area: area.to_owned(),
        start_date: start_date.to_owned(),
        ordinates,
    }))
}

/// Relative tolerance on record times, which are binary32 products of the record interval.
pub const SPACING_TOLERANCE: f32 = 1e-4;

/// Whether the series starts one record interval (the spacing of its first two ordinates)
/// after time zero.
pub fn starts_one_interval_late(ordinates: &[[f32; 2]]) -> bool {
    let [[first, _], [second, _], ..] = *ordinates else {
        return false;
    };
    let interval = second - first;
    (first - interval).abs() <= interval * SPACING_TOLERANCE
}

/// Whether HEC-RAS 7.0.2 reads no depth from the first ordinate: the series starts at time
/// zero, where the first period ends before the simulation, or one record interval after it,
/// where the leading period takes the second ordinate's depth.
pub fn first_depth_unread(ordinates: &[[f32; 2]]) -> bool {
    ordinates.len() >= 2 && (ordinates[0][0] == 0.0 || starts_one_interval_late(ordinates))
}

/// The non-fatal warning for a record whose first ordinate (row 0) holds a depth, `None` for a
/// dry one.
///
/// A `PER-CUM` ordinate is the depth of the period that ends at its time, so a record that starts
/// at the simulation start has no period before its first ordinate inside the run. HEC-RAS 7.0.2
/// reads no depth from the first ordinate in either admitted form ([`first_depth_unread`]), also
/// when the record starts one record interval after the simulation start, and it says nothing:
/// San Gabriel 503 p04 gives bitwise the same native results with row 0 as published, set to
/// 0.5 in and set to 0. The engine drops it the same way, and says so.
pub fn first_ordinate_warning(area: &str, ordinates: &[[f32; 2]]) -> Option<String> {
    let &[day, depth] = ordinates.first()?;
    (depth != 0.0).then(|| {
        let hours = f64::from(day) * 24.0;
        format!(
            "precipitation hydrograph on 2D area {area:?}: the depth of its first ordinate ({depth} in at \
             {hours:.4} h) is not read, as HEC-RAS 7.0.2 does not read it (a PER-CUM depth belongs to \
             the period ending at its time, and the first ordinate has no preceding interval in the \
             run); HEC-RAS 7.0.2 drops it without a warning, also when the record starts one interval \
             late. To have that depth fall inside the run, prepend an ordinate of 0 in at the \
             simulation start"
        )
    })
}

/// The [`first_ordinate_warning`] of the plan's area record. Nothing without a record, and nothing
/// when the record does not read: that refusal is reported by the capability check.
pub fn warnings(bundle: &Bundle) -> Vec<String> {
    match read(bundle) {
        Ok(Some(record)) => first_ordinate_warning(&record.area, &record.ordinates)
            .into_iter()
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_depth_is_unread_at_time_zero_and_one_interval_late() {
        let minute = 1.0 / 1440.0_f32;
        let at = |start: f32| {
            [
                [start, 0.5],
                [start + minute, 0.1],
                [start + 2.0 * minute, 0.2],
            ]
        };
        assert!(first_depth_unread(&at(0.0)));
        assert!(first_depth_unread(&at(minute)));
        // The binary32 record times of a one-minute DSS series (San Gabriel 503).
        assert!(first_depth_unread(&[
            [0.000_694_444_46, 0.001_206],
            [0.001_388_888_9, 0.001_207],
        ]));
        assert!(!first_depth_unread(&at(2.0 * minute)));
        assert!(!first_depth_unread(&at(0.5 * minute)));
        assert!(!first_depth_unread(&[[0.0, 0.5]]));
        assert!(!starts_one_interval_late(&at(0.0)));
    }

    #[test]
    fn a_wet_first_ordinate_warns_and_a_dry_one_does_not() {
        let minute = 1.0 / 1440.0_f32;
        // San Gabriel 503 p04 as published: a wet first ordinate one interval late.
        let late = [[minute, 0.001_206], [2.0 * minute, 0.001_207]];
        let warning = first_ordinate_warning("Area 1", &late).expect("a wet row 0 warns");
        for part in [
            "\"Area 1\"",
            "0.001206 in",
            "0.0167 h",
            "not read",
            "HEC-RAS 7.0.2",
            "PER-CUM",
            "prepend an ordinate of 0 in",
        ] {
            assert!(warning.contains(part), "{part:?} missing in {warning}");
        }
        assert!(first_ordinate_warning("Area 1", &[[0.0, 0.5], [minute, 0.1]]).is_some());
        // A dry row 0 (also negative zero) and an empty record stay silent.
        for dry in [
            [[0.0, 0.0], [minute, 0.1]],
            [[minute, -0.0], [2.0 * minute, 0.1]],
        ] {
            assert_eq!(first_ordinate_warning("Area 1", &dry), None);
        }
        assert_eq!(first_ordinate_warning("Area 1", &[]), None);
    }
}
