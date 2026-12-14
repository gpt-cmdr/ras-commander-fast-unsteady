//! Plan inputs that only the boundary sidecar (`.b##`) carries and the solver does not model.
//!
//! The plan HDF records neither the plan-level flow-roughness factors nor an automatic Manning's n
//! calibration. HEC-RAS writes both to the boundary sidecar. The engine reads neither, so a plan
//! that uses them would otherwise be solved as an ordinary run and return different numbers
//! without any refusal. [`capability::assess`](crate::capability::assess) turns what this module
//! finds into typed refusals.
//!
//! Layout, as observed in the retained Manning'snCalibra sidecars:
//!
//! - The third line holds the number of flow-roughness tables and of seasonal tables
//!   (for example `9       0`).
//! - Under the title `Flow and Seasonal Roughness Factors (plan)` each flow-roughness table is a
//!   header `first_node  last_node  pair_count` followed by `pair_count` (flow, factor) pairs,
//!   wrapped at five pairs per line.
//! - A calibration plan ends with a block titled `Manning's n Calibration`, directly after the
//!   `Stage and Flow Boundary and Ungaged Areas` block. Its first line holds the controller
//!   parameters (maximum iterations first) and the region rows follow. The observed stage series
//!   it fits are titled `Observed DSS stage data for Calibration`.
//!
//!   The same title `Manning's n Calibration` also appears as the *project title*
//!   (`Project Title, Plan Title and Plan ShortID`) when the project has that name; the title is
//!   followed by text there, never by the numeric parameter line.

use std::path::Path;

const ROUGHNESS_FACTORS: &str = "Flow and Seasonal Roughness Factors (plan)";
const CALIBRATION: &str = "Manning's n Calibration";
const OBSERVED_SERIES: &str = "Observed DSS stage data for Calibration";
const STAGE_FLOW_BLOCK: &str = "Stage and Flow Boundary and Ungaged Areas";

/// One reach range of the plan-level flow-roughness factor table.
#[derive(Debug, Clone, PartialEq)]
pub struct RoughnessTable {
    pub first_node: i64,
    pub last_node: i64,
    /// (flow, factor) pairs in file order.
    pub pairs: Vec<(f64, f64)>,
}

impl RoughnessTable {
    /// True when any factor differs from exactly 1.
    pub fn is_non_identity(&self) -> bool {
        self.pairs.iter().any(|&(_, factor)| factor != 1.0)
    }
}

/// What the sidecar says about plan-level roughness factors.
#[derive(Debug, Clone, PartialEq)]
pub enum Roughness {
    /// The sidecar has no roughness-factor block.
    Absent,
    /// Every declared flow-roughness table was read.
    Tables {
        tables: Vec<RoughnessTable>,
        /// Number of seasonal tables the header declares (their layout is not modelled).
        seasonal_tables: usize,
    },
    /// The block exists but does not match the observed layout.
    Unreadable(String),
}

/// An automatic Manning's n calibration carried by the plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// The controller's first parameter, when the parameter line was read.
    pub max_iterations: Option<i64>,
    /// Region rows after the parameter line.
    pub regions: usize,
    /// `Observed DSS stage data for Calibration` series.
    pub observed_series: usize,
}

/// The sidecar-only plan inputs the solver does not model.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryPlan {
    pub roughness: Roughness,
    pub calibration: Option<Calibration>,
}

impl BoundaryPlan {
    /// Flow-roughness tables with a factor other than 1, and the tables read.
    pub fn non_identity_tables(&self) -> Option<(usize, usize)> {
        match &self.roughness {
            Roughness::Tables { tables, .. } => Some((
                tables.iter().filter(|t| t.is_non_identity()).count(),
                tables.len(),
            )),
            _ => None,
        }
    }

    /// Smallest and largest factor over every table read.
    pub fn factor_range(&self) -> Option<(f64, f64)> {
        let Roughness::Tables { tables, .. } = &self.roughness else {
            return None;
        };
        tables
            .iter()
            .flat_map(|t| t.pairs.iter().map(|&(_, f)| f))
            .fold(None, |range, f| match range {
                None => Some((f, f)),
                Some((lo, hi)) => Some((lo.min(f), hi.max(f))),
            })
    }
}

/// Reads the sidecar at `path`.
pub fn read(path: &Path) -> Result<BoundaryPlan, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(parse(&String::from_utf8_lossy(&bytes)))
}

/// Parses sidecar text. Never fails: anything outside the observed layout is reported in the
/// result so the capability report can refuse it.
pub fn parse(text: &str) -> BoundaryPlan {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    BoundaryPlan {
        roughness: roughness(&lines),
        calibration: calibration(&lines),
    }
}

fn integers(line: &str) -> Option<Vec<i64>> {
    let parsed: Option<Vec<i64>> = line.split_whitespace().map(|t| t.parse().ok()).collect();
    parsed.filter(|v| !v.is_empty())
}

fn roughness(lines: &[&str]) -> Roughness {
    let Some(title) = lines.iter().position(|l| *l == ROUGHNESS_FACTORS) else {
        return Roughness::Absent;
    };
    let declared = lines.get(2).and_then(|l| integers(l));
    let (flow, seasonal) = match declared.as_deref() {
        Some(&[flow, seasonal]) if flow >= 0 && seasonal >= 0 => (flow as usize, seasonal as usize),
        _ => {
            return Roughness::Unreadable(
                "the third line does not hold the flow and seasonal table counts".into(),
            );
        }
    };
    let mut at = title + 1;
    let mut tables = Vec::with_capacity(flow);
    for index in 0..flow {
        let header = lines.get(at).and_then(|l| integers(l));
        let Some(&[first_node, last_node, count]) = header.as_deref() else {
            return Roughness::Unreadable(format!(
                "table {} of {flow}: expected 'first last count'",
                index + 1
            ));
        };
        if count < 0 {
            return Roughness::Unreadable(format!("table {} has a negative pair count", index + 1));
        }
        at += 1;
        let wanted = 2 * count as usize;
        let mut values = Vec::with_capacity(wanted);
        while values.len() < wanted {
            let Some(line) = lines.get(at) else {
                return Roughness::Unreadable(format!(
                    "table {} ends before its {count} pairs",
                    index + 1
                ));
            };
            for token in line.split_whitespace() {
                match token.parse::<f64>() {
                    Ok(v) if values.len() < wanted => values.push(v),
                    _ => {
                        return Roughness::Unreadable(format!(
                            "table {} holds a non-numeric or surplus token '{token}'",
                            index + 1
                        ));
                    }
                }
            }
            at += 1;
        }
        tables.push(RoughnessTable {
            first_node,
            last_node,
            pairs: values
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0], p[1]))
                .collect(),
        });
    }
    Roughness::Tables {
        tables,
        seasonal_tables: seasonal,
    }
}

fn is_parameter_line(line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    tokens.len() >= 5 && tokens.iter().take(5).all(|t| t.parse::<f64>().is_ok())
}

fn is_region_row(line: &str) -> bool {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    tokens.len() == 3
        && tokens[0].parse::<i64>().is_ok()
        && tokens[1].parse::<i64>().is_ok()
        && matches!(tokens[2], "T" | "F")
}

fn calibration(lines: &[&str]) -> Option<Calibration> {
    let observed_series = lines
        .iter()
        .filter(|l| l.starts_with(OBSERVED_SERIES))
        .count();
    // The block sits two lines below the `Stage and Flow Boundary and Ungaged Areas` title.
    let positional = lines
        .iter()
        .position(|l| *l == STAGE_FLOW_BLOCK)
        .map(|i| i + 2)
        .filter(|&i| lines.get(i) == Some(&CALIBRATION));
    let numeric = lines
        .iter()
        .enumerate()
        .find(|&(i, l)| {
            *l == CALIBRATION && lines.get(i + 1).is_some_and(|next| is_parameter_line(next))
        })
        .map(|(i, _)| i);
    let at = positional.or(numeric);
    if at.is_none() && observed_series == 0 {
        return None;
    }
    let (max_iterations, regions) = match at {
        Some(i) => (
            lines
                .get(i + 1)
                .and_then(|l| l.split_whitespace().next())
                .and_then(|t| t.parse().ok()),
            lines[(i + 2).min(lines.len())..]
                .iter()
                .take_while(|l| is_region_row(l))
                .count(),
        ),
        None => (None, 0),
    };
    Some(Calibration {
        max_iterations,
        regions,
        observed_series,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verbatim line ranges of the retained HEC-RAS 7.0.2 Manning'snCalibra sidecars
    // (Applications Guide Example 24); see tests/fixtures.
    const P01_HEAD: &str = include_str!("../tests/fixtures/mnc_p01_head_roughness.b");
    const P02_HEAD: &str = include_str!("../tests/fixtures/mnc_p02_head_roughness.b");
    const P05_HEAD: &str = include_str!("../tests/fixtures/mnc_p05_head_roughness.b");
    const P01_TITLE: &str = include_str!("../tests/fixtures/mnc_p01_project_title.b");
    const P01_TAIL: &str = include_str!("../tests/fixtures/mnc_p01_tail_calibration.b");
    const P03_TAIL: &str = include_str!("../tests/fixtures/mnc_p03_tail_calibration.b");
    const P04_TAIL: &str = include_str!("../tests/fixtures/mnc_p04_tail_calibration.b");
    const P02_TAIL: &str = include_str!("../tests/fixtures/mnc_p02_tail_plain.b");

    #[test]
    fn identity_factor_tables_are_not_flagged() {
        let p02 = parse(P02_HEAD);
        assert_eq!(p02.non_identity_tables(), Some((0, 6)));
        let p01 = parse(P01_HEAD);
        assert_eq!(p01.non_identity_tables(), Some((0, 9)));
        assert_eq!(p01.factor_range(), Some((1.0, 1.0)));
        assert!(p02.calibration.is_none());
    }

    #[test]
    fn final_model_factors_are_non_identity() {
        let p05 = parse(P05_HEAD);
        assert_eq!(p05.non_identity_tables(), Some((9, 9)));
        assert_eq!(p05.factor_range(), Some((0.83, 1.52)));
        let Roughness::Tables {
            tables,
            seasonal_tables,
        } = &p05.roughness
        else {
            panic!("p05 tables were not read: {:?}", p05.roughness);
        };
        assert_eq!(*seasonal_tables, 0);
        assert_eq!(
            (
                tables[0].first_node,
                tables[0].last_node,
                tables[0].pairs.len()
            ),
            (201, 231, 15)
        );
        assert_eq!(tables[0].pairs[0], (100000.0, 1.05));
        assert_eq!(tables[8].pairs.len(), 14);
    }

    #[test]
    fn calibration_block_is_found_at_the_tail() {
        for tail in [P01_TAIL, P03_TAIL, P04_TAIL] {
            let plan = parse(tail);
            let calibration = plan.calibration.expect("calibration block");
            assert_eq!(calibration.max_iterations, Some(10));
            assert_eq!(calibration.regions, 9);
            assert_eq!(calibration.observed_series, 0, "series are not in the tail");
            assert_eq!(plan.roughness, Roughness::Absent);
        }
    }

    #[test]
    fn plain_plan_and_project_title_are_not_calibration() {
        assert!(parse(P02_TAIL).calibration.is_none());
        // The project is named "Manning's n Calibration"; the title there is followed by text.
        assert!(
            P01_TITLE.lines().any(|l| l.trim() == CALIBRATION),
            "fixture must contain the project title"
        );
        assert!(parse(P01_TITLE).calibration.is_none());
    }

    #[test]
    fn observed_series_alone_count_as_calibration_inputs() {
        let text =
            "HEC-RAS 7.0.2 October 2026\nObserved DSS stage data for Calibration\n  2\n 0 1 6 2\n";
        let plan = parse(text);
        let calibration = plan.calibration.expect("observed series");
        assert_eq!(calibration.observed_series, 1);
        assert_eq!(calibration.max_iterations, None);
    }

    #[test]
    fn a_roughness_block_that_does_not_match_the_layout_is_unreadable() {
        // Declares two tables, supplies one.
        let text = "HEC-RAS 7.0.2 October 2026\n 1 3 1 0\n   2   0\n F\n 1\nFlow and Seasonal Roughness Factors (plan)\n   1   5   2\n 100 1.0 200 1.0\n 342.9\n";
        match parse(text).roughness {
            Roughness::Unreadable(why) => assert!(why.contains("table 2 of 2"), "{why}"),
            other => panic!("expected an unreadable block, got {other:?}"),
        }
        // A surplus token on the last data line.
        let text = "HEC-RAS 7.0.2 October 2026\n 1 3 1 0\n   1   0\n F\n 1\nFlow and Seasonal Roughness Factors (plan)\n   1   5   1\n 100 1.0 200 1.0\n";
        assert!(matches!(parse(text).roughness, Roughness::Unreadable(_)));
    }

    #[test]
    fn a_sidecar_without_the_blocks_has_neither() {
        let plan = parse("HEC-RAS 7.0.2 October 2026\nInitial Conditions Flow Information\n 1\n");
        assert_eq!(plan.roughness, Roughness::Absent);
        assert!(plan.calibration.is_none());
    }
}
