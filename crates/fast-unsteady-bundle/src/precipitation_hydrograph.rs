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
    let mut records = read_all(bundle)?;
    if records.len() > 1 {
        return Err("expected exactly one precipitation hydrograph on the 2D area".into());
    }
    Ok(records.pop())
}

/// The plan portion of the disconnected diffusion-wave form. Geometry and
/// controls are checked by the 2D route before a solve can be admitted.
pub fn multi_area_dw(bundle: &Bundle) -> bool {
    let summary = &bundle.summary;
    let plan = &summary.plan_parameters;
    summary.ruleset == Some(RuleSet::Hecras70)
        && summary.written_by == RuleSet::Hecras70
        && summary.units_system == "US Customary"
        && summary.cross_sections == 0
        && plan.get("2D Only").and_then(Value::as_text) == Some("True")
        && matches!(plan.get("2D Equation Set"), Some(Value::Texts(sets))
            if sets.len() > 1 && sets.iter().all(|s| s == "Diffusion Wave"))
}

/// Read every named area record. HDF member order need not be mesh order.
pub fn read_all(bundle: &Bundle) -> Result<Vec<AreaPrecipitation>, String> {
    let h = &bundle.h5;
    if !h.exists(PATH)? {
        return Ok(Vec::new());
    }
    let (groups, datasets) = h.members(PATH)?;
    let multiple = multi_area_dw(bundle);
    if datasets.is_empty() || (!multiple && datasets.len() != 1) {
        return Err("expected exactly one precipitation hydrograph on the 2D area".into());
    }
    if !groups.is_empty() {
        return Err("precipitation hydrograph group has unexpected children".into());
    }

    let plan = &bundle.summary.plan_parameters;
    let equation = match plan.get("2D Equation Set") {
        Some(Value::Texts(names)) if names.len() == 1 => Some(names[0].as_str()),
        Some(v) => v.as_text(),
        None => None,
    };
    // The 6.6 rule set covers the diffusion-wave form only.
    let equation_admitted = match bundle.summary.ruleset {
        Some(RuleSet::Hecras70) => matches!(equation, Some("Diffusion Wave" | "SWE-ELM")),
        Some(RuleSet::Hecras66) => equation == Some("Diffusion Wave"),
        None => false,
    };
    if !(multiple || equation_admitted)
        || bundle.summary.units_system != "US Customary"
        || bundle.summary.cross_sections != 0
        || plan.get("2D Only").and_then(Value::as_text) != Some("True")
    {
        return Err(
            "precipitation hydrograph requires a US customary 2D-only diffusion-wave plan, or a 7.0 SWE-ELM one"
                .into(),
        );
    }

    let mut records = Vec::with_capacity(datasets.len());
    let mut seen = std::collections::BTreeSet::new();
    let nodes = if multiple {
        h.compound_strings(
            "Geometry/GeomPreprocess/Node Info/Node Attributes",
            &["Type", "Name"],
        )?
    } else {
        Vec::new()
    };
    for dataset in datasets {
        let record = read_record(bundle, &dataset, &nodes)?;
        if !seen.insert(record.area.clone()) {
            return Err(format!(
                "duplicate precipitation hydrograph for {:?}",
                record.area
            ));
        }
        if dataset.strip_prefix("2D: ") != Some(&record.area) {
            return Err("precipitation hydrograph does not name a single 2D area".into());
        }
        records.push(record);
    }
    Ok(records)
}

fn read_record(
    bundle: &Bundle,
    dataset: &str,
    nodes: &[Vec<String>],
) -> Result<AreaPrecipitation, String> {
    let h = &bundle.h5;
    let path = format!("{PATH}/{dataset}");
    let attrs = h.attrs(&path)?;
    let attr = |key| attrs.get(key).and_then(Value::as_text);
    let area = attr("2D Flow Area").filter(|s| !s.is_empty());
    let Some(area) = area else {
        return Err("precipitation hydrograph does not name a single 2D area".into());
    };
    if multi_area_dw(bundle) {
        if attrs.contains_key("BC Line") || attr("Data Type") != Some("PER-CUM") {
            return Err(
                "independent areas require an area-wide PER-CUM precipitation record".into(),
            );
        }
        let number = attrs.get("Node Index").and_then(Value::as_f64);
        if !nodes
            .iter()
            .enumerate()
            .any(|(i, node)| node == &["2D Area", area] && number == Some((i + 1) as f64))
        {
            return Err(format!(
                "unknown 2D area or mismatched precipitation Node Index for {area:?}"
            ));
        }
    }
    // In this compiled group native handles both labels as interval depths.
    if !matches!(attr("Data Type"), Some("PER-CUM" | "INST-VAL"))
        || attr("Interval") != Some("Days")
    {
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
    // A regular series can begin late. Its first depth is unread even across a long gap.
    if (multi_area_dw(bundle) || attr("Data Type") == Some("INST-VAL"))
        && regular_interval_hours(ordinates.iter().map(|row| row[0] * 24.0)).is_none()
    {
        return Err("area precipitation requires regular elapsed-day ordinates".into());
    }
    let [first_day, first_depth] = ordinates[0];
    if first_day < 0.0
        || (first_depth != 0.0 && !first_depth_unread(&ordinates))
        || ordinates
            .iter()
            .any(|&[day, depth]| !day.is_finite() || !depth.is_finite() || depth < 0.0)
        || ordinates.windows(2).any(|pair| pair[0][0] >= pair[1][0])
    {
        return Err("precipitation hydrograph requires a regular series or a dry first ordinate for a delayed irregular series, and increasing times with finite nonnegative depths".into());
    }
    Ok(AreaPrecipitation {
        area: area.to_owned(),
        start_date: start_date.to_owned(),
        ordinates,
    })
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

/// Interval in hours for regular period records. Compare the same binary32 hours
/// at admission and during evaluation, including when the first timestamp is late.
pub fn regular_interval_hours(mut hours: impl Iterator<Item = f32>) -> Option<f32> {
    let first = hours.next()?;
    let mut previous = hours.next()?;
    let interval = previous - first;
    if !(interval.is_finite() && interval > 0.0) {
        return None;
    }
    hours
        .all(|time| {
            let delta = time - previous;
            previous = time;
            (delta - interval).abs() <= interval * SPACING_TOLERANCE
        })
        .then_some(interval)
}

/// Regular records take the rate between ordinates 0 and 1 back to time zero.
/// Keep the original admission limits for irregular records.
pub fn first_depth_unread(ordinates: &[[f32; 2]]) -> bool {
    let [[first, _], _, ..] = *ordinates else {
        return false;
    };
    first == 0.0
        || starts_one_interval_late(ordinates)
        || (first > 0.0
            && regular_interval_hours(ordinates.iter().map(|row| row[0] * 24.0)).is_some())
}

/// The non-fatal warning for a record whose first ordinate (row 0) holds a depth, `None` for a
/// dry one.
///
/// A delayed record takes its first rate from the second ordinate. The first
/// ordinate's own depth is ignored even when it is nonzero.
pub fn first_ordinate_warning(area: &str, ordinates: &[[f32; 2]]) -> Option<String> {
    let &[day, depth] = ordinates.first()?;
    (depth != 0.0).then(|| {
        let hours = f64::from(day) * 24.0;
        format!(
            "precipitation hydrograph on 2D area {area:?}: the depth of its first ordinate ({depth} in at \
             {hours:.4} h) is not read by HEC-RAS 7.0.2. The first interval takes its depth from \
             the second ordinate. To use the first depth, prepend an ordinate of 0 in one interval \
             before it and include that period in the simulation"
        )
    })
}

/// The [`first_ordinate_warning`] of the plan's area record. Nothing without a record, and nothing
/// when the record does not read: that refusal is reported by the capability check.
pub fn warnings(bundle: &Bundle) -> Vec<String> {
    read_all(bundle)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|record| first_ordinate_warning(&record.area, &record.ordinates))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_depth_is_unread_on_regular_records() {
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
        assert!(first_depth_unread(&at(2.0 * minute)));
        assert!(first_depth_unread(&at(0.5 * minute)));
        assert!(!first_depth_unread(&[[0.0, 0.5]]));
        assert!(!first_depth_unread(&[[0.5, 0.5], [0.6, 0.1], [0.8, 0.1]]));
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
            "second ordinate",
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
