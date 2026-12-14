//! Classify breach records from the native plan bundle.

use crate::{Bundle, hdf::Result};

const DATA: &str = "Plan Data/Breach Data";
const NAMES: &str = "Plan Data/Breach Data/Names";
const STRUCTURES: &str = "Geometry/Structures/Attributes";

#[derive(Default)]
pub(crate) struct Assessment {
    pub ignored: Vec<String>,
    pub refused: Vec<String>,
}

/// Whether the plan has an active breach or its breach data cannot be safely classified.
pub fn requires_routing(bundle: &Bundle) -> bool {
    !assess(bundle).refused.is_empty()
}

pub(crate) fn assess(bundle: &Bundle) -> Assessment {
    let mut result = Assessment::default();
    if let Err(error) = read(bundle, &mut result) {
        result.refused.push(error);
    }
    result
}

fn read(bundle: &Bundle, result: &mut Assessment) -> Result<()> {
    let h = &bundle.h5;
    if !h.exists(DATA)? {
        return Ok(());
    }
    let names = h
        .dataset(NAMES)?
        .filter(|d| d.shape().len() == 1)
        .ok_or_else(|| format!("missing or invalid {NAMES}"))?
        .read_strings()
        .map_err(|error| format!("cannot read {NAMES}: {error}"))?;
    let structures = match h.shape(STRUCTURES)?.as_deref() {
        None | Some([0]) => Vec::new(),
        Some([_]) => {
            h.compound_strings(STRUCTURES, &["Type", "Connection", "River", "Reach", "RS"])?
        }
        Some(_) => return Err(format!("invalid {STRUCTURES} shape")),
    };

    let boundary = std::fs::read(&bundle.summary.boundary_sidecar.path)
        .map_err(|error| format!("cannot read boundary sidecar breach data: {error}"))?;
    let active = active_count(&String::from_utf8_lossy(&boundary));
    for name in &names {
        match classify(name, &structures, active) {
            Record::Ignored(reason) => result.ignored.push(format!("{name}: {reason}")),
            Record::Refused(reason) => result.refused.push(format!("{name}: {reason}")),
        }
    }
    match active {
        None => Err("missing or invalid Breach Data count in the boundary sidecar".into()),
        Some(count) if count > 0 && result.refused.is_empty() => Err(format!(
            "boundary sidecar declares {count} active breach(es) without a matching record"
        )),
        Some(_) => Ok(()),
    }
}

/// The boundary sidecar counts only breaches the preprocessor activates.
fn active_count(boundary: &str) -> Option<usize> {
    let mut lines = boundary.lines().map(str::trim);
    lines.find(|&line| line == "Breach Data")?;
    let count = lines.next()?.parse().ok()?;
    if count == 0 && lines.next()? != "Hydrograph Data" {
        return None;
    }
    Some(count)
}

#[derive(Debug, PartialEq, Eq)]
enum Record {
    Ignored(&'static str),
    Refused(&'static str),
}

fn classify(name: &str, geometry: &[Vec<String>], active: Option<usize>) -> Record {
    let parts: Vec<_> = name.split('|').map(str::trim).collect();
    if parts.iter().any(|part| part.is_empty()) {
        return Record::Refused("invalid breach identifier");
    }
    let exists = match parts.as_slice() {
        ["UnknownType", ..] => return Record::Ignored("UnknownType structure"),
        ["Connection", name] => geometry
            .iter()
            .any(|row| row[0] == "Connection" && row[1].trim() == *name),
        [
            kind @ ("Inline Structure" | "Lateral Structure"),
            river,
            reach,
            station,
        ] => {
            let geometry_kind = if *kind == "Inline Structure" {
                "Inline"
            } else {
                "Lateral"
            };
            geometry.iter().any(|row| {
                row[0] == geometry_kind
                    && row[2].trim() == *river
                    && row[3].trim() == *reach
                    && row[4].trim() == *station
            })
        }
        _ => return Record::Refused("unrecognised breach identifier"),
    };
    if !exists {
        Record::Ignored("structure absent from plan geometry")
    } else if active == Some(0) {
        Record::Ignored("structure present but breach inactive in the plan")
    } else {
        Record::Refused("active or unresolved breach")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> Vec<Vec<String>> {
        [
            ["Connection", "Sayers Dam", "", "", ""],
            ["Inline", "", "Bald Eagle Cr.", "Lock Haven", "81454"],
            ["Lateral", "", "Bald Eagle Cr.", "Lock Haven", "21200"],
        ]
        .map(|row| row.map(str::to_owned).to_vec())
        .to_vec()
    }

    #[test]
    fn ignores_unknown_type_and_connections_missing_from_geometry() {
        let geometry = geometry();
        assert_eq!(
            classify(
                "UnknownType|Bald Eagle Cr.|Lock Haven|81454",
                &geometry,
                Some(1)
            ),
            Record::Ignored("UnknownType structure")
        );
        assert_eq!(
            classify("Connection|Dam", &geometry, Some(1)),
            Record::Ignored("structure absent from plan geometry")
        );
    }

    #[test]
    fn ignores_inactive_but_refuses_active_structures() {
        let geometry = geometry();
        for name in [
            "Connection|Sayers Dam",
            "Inline Structure|Bald Eagle Cr.|Lock Haven|81454",
            "Lateral Structure|Bald Eagle Cr.|Lock Haven|21200",
        ] {
            assert_eq!(
                classify(name, &geometry, Some(0)),
                Record::Ignored("structure present but breach inactive in the plan")
            );
            assert_eq!(
                classify(name, &geometry, Some(1)),
                Record::Refused("active or unresolved breach")
            );
        }
    }

    #[test]
    fn refuses_ambiguous_breach_data() {
        assert_eq!(
            active_count("title\r\nBreach Data\r\n 0\r\nHydrograph Data"),
            Some(0)
        );
        assert_eq!(active_count("title\nBreach Data\n 2\n"), Some(2));
        for text in ["", "Breach Data\n?", "Breach Data\n0\n123"] {
            assert_eq!(active_count(text), None);
        }
        let geometry = geometry();
        assert!(matches!(
            classify("Connection|Sayers Dam", &geometry, None),
            Record::Refused(_)
        ));
        assert!(matches!(
            classify("Connection|", &geometry, Some(0)),
            Record::Refused(_)
        ));
    }
}
