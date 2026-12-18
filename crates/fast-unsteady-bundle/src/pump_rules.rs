//! Pump-station operation rules in the preprocessed boundary sidecar.
//!
//! The 1D pump engine switches each pump on its geometry `WS On` / `WS Off` elevations. A plan can
//! instead drive its pumps from an operation rule set: the `Rules (number of rule sets, ...)`
//! block of the boundary sidecar (`.b##`) then carries rows whose group is `Pump Stations`
//! (`Turn Pump On`, `Station.Pump Flow Maximum`, ...), and the native solver follows those rules
//! rather than the geometry elevations. The plan HDF holds no trace of them, and no engine
//! evaluates them, so a plan with such rows is refused rather than run on the wrong switching
//! logic. Rule sets for inline and lateral structures use other groups and are not read here.

use std::path::Path;

const HEADER: &str = "Rules (number of rule sets, number of lookbacks, number of tables)";
const END: &str = "Extra Commands";
const GROUP: &str = "Pump Stations";
/// Width of the group field that starts every operation line of a rule row.
const GROUP_WIDTH: usize = 64;

/// What the `Rules` block of one boundary sidecar says about pump stations.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PumpRules {
    /// Rule sets declared by the block header.
    pub sets: usize,
    /// Function text of every `Pump Stations` operation, in sidecar order.
    pub operations: Vec<String>,
}

impl PumpRules {
    /// Distinct function names with their counts, in first-seen order, e.g.
    /// `Station.Pump Flow Maximum x1, Turn Pump On x3`.
    pub fn summary(&self) -> String {
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for op in &self.operations {
            match counts.iter_mut().find(|(name, _)| name == op) {
                Some((_, n)) => *n += 1,
                None => counts.push((op, 1)),
            }
        }
        counts
            .iter()
            .map(|(name, n)| format!("{name} x{n}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Read the `Rules` block of the boundary sidecar at `path`.
pub fn read(path: &Path) -> Result<PumpRules, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&String::from_utf8_lossy(&bytes))
}

/// A sidecar without the block, or with an empty one, has no pump rules. A block whose counts
/// line cannot be read is an error: the caller refuses it rather than assume it is empty.
pub fn parse(text: &str) -> Result<PumpRules, String> {
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    if lines.by_ref().find(|l| l.trim() == HEADER).is_none() {
        return Ok(PumpRules::default());
    }
    let counts = lines
        .next()
        .ok_or("operation rules header has no counts line")?
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "operation rules counts are not integers")?;
    let [sets, _lookbacks, _tables] = counts[..] else {
        return Err("operation rules counts line does not have three values".into());
    };
    let mut rules = PumpRules {
        sets,
        operations: Vec::new(),
    };
    if sets == 0 {
        return Ok(rules);
    }
    for line in lines {
        if line.trim() == END {
            break;
        }
        if line.get(..GROUP_WIDTH).map(str::trim_end) == Some(GROUP) {
            let function = line[GROUP_WIDTH..]
                .trim_start()
                .split("  ")
                .next()
                .unwrap_or("")
                .trim();
            rules.operations.push(function.to_owned());
        }
    }
    Ok(rules)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One operation line as the preprocessor writes it: a 64-wide group field, a 64-wide
    /// function field, then the remaining columns.
    fn operation(group: &str, function: &str, tail: &str) -> String {
        format!("{group:<64}{function:<64}{tail}")
    }

    fn block(sets: usize, body: &[String]) -> String {
        let mut text = vec![
            "Project Title".to_owned(),
            HEADER.to_owned(),
            format!("{sets:>8}{:>8}{:>8}", 0, 0),
        ];
        text.extend_from_slice(body);
        text.push("Extra Commands".to_owned());
        text.push(format!("{:>8}", 0));
        text.join("\r\n")
    }

    fn pump_set() -> Vec<String> {
        vec![
            "Pumps".to_owned(),
            format!("{:>8}{:>8}", 2, 4),
            "row:0001       2       2       F       F       T       F       F       F".to_owned(),
            operation("Pump Stations", "Station.Pump Flow Maximum", "0"),
            "Exprsn:        F               F       0       F       0       F               T    1000"
                .to_owned(),
            "row:0002       3       3       F       F       T       F       F       F".to_owned(),
            operation("Pump Stations", "Turn Pump On", "0        Group #1        Pump #1"),
            "row:0003       4       4       F       T       F       F       F       FWSEL".to_owned(),
            operation("Storage Areas", "WS Elevation", "0       1"),
            "row:0004       0       0       F       F       T       F       F       F".to_owned(),
            operation("Pump Stations", "Turn Pump On", "0        Group #1        Pump#2"),
        ]
    }

    #[test]
    fn a_sidecar_without_rules_has_no_pump_rules() {
        let text = "HEC-RAS 7.0.2 October 2026\r\nJob Control Information\r\n";
        assert_eq!(parse(text).unwrap(), PumpRules::default());
    }

    #[test]
    fn an_empty_rules_block_has_no_pump_rules() {
        let rules = parse(&block(0, &[])).unwrap();
        assert_eq!(rules.sets, 0);
        assert!(rules.operations.is_empty());
    }

    #[test]
    fn pump_station_operations_are_listed_in_order() {
        let rules = parse(&block(1, &pump_set())).unwrap();
        assert_eq!(rules.sets, 1);
        assert_eq!(
            rules.operations,
            ["Station.Pump Flow Maximum", "Turn Pump On", "Turn Pump On"]
        );
        assert_eq!(
            rules.summary(),
            "Station.Pump Flow Maximum x1, Turn Pump On x2"
        );
    }

    #[test]
    fn lf_only_sidecars_are_read_the_same_way() {
        let crlf = parse(&block(1, &pump_set())).unwrap();
        let lf = parse(&block(1, &pump_set()).replace("\r\n", "\n")).unwrap();
        assert_eq!(crlf, lf);
    }

    #[test]
    fn structure_and_storage_rules_are_not_pump_rules() {
        let body = vec![
            "Gates".to_owned(),
            format!("{:>8}{:>8}", 5, 2),
            "row:0001       2       2       F       F       T       F       F       F".to_owned(),
            operation("Inline Structures", "Gate Opening", "0        Gate #1"),
            "row:0002       0       0       F       F       T       F       F       F".to_owned(),
            operation("Lateral Structures", "Fixed Flow", "0"),
            operation("Storage Areas", "WS Elevation", "0       1"),
        ];
        let rules = parse(&block(1, &body)).unwrap();
        assert_eq!(rules.sets, 1);
        assert!(rules.operations.is_empty());
    }

    #[test]
    fn rows_after_the_block_are_not_read() {
        let mut text = block(1, &[]);
        text.push_str("\r\n");
        text.push_str(&operation("Pump Stations", "Turn Pump On", "0"));
        assert!(parse(&text).unwrap().operations.is_empty());
    }

    #[test]
    fn a_short_line_that_starts_with_the_group_name_is_not_an_operation() {
        let body = vec!["Pump Stations North".to_owned(), "Pump Stations".to_owned()];
        assert!(parse(&block(1, &body)).unwrap().operations.is_empty());
    }

    #[test]
    fn an_unreadable_counts_line_is_an_error() {
        for counts in [
            "not numbers here",
            "       1       0",
            "       1       0       0       0",
        ] {
            let text = format!("{HEADER}\r\n{counts}\r\nExtra Commands\r\n");
            assert!(parse(&text).is_err(), "{counts:?}");
        }
        assert!(parse(HEADER).is_err());
    }
}
