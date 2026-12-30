//! The 2D flow area a boundary-condition line stands on, by number.
//!
//! The dataset of a 2D boundary-condition line names its area (`2D Flow Area`) and also numbers it
//! (`Node Index`). The number is the row, from 1, of the area in the compiled node table
//! (`Node Info/Node Attributes`), which lists storage areas and 2D flow areas together, then the
//! other nodes. HEC-RAS 7.0.2 goes by the number, not by the name. A line whose number is that of
//! no 2D flow area is left out without a message (native defect ND-5): its faces are closed and it
//! has no output. HEC-RAS interfaces write the right number. A merge of ten models that numbered
//! its 152 lines from 1 to 152 ran with one line.
//!
//! Measured on Muncie, on that merge and on BaldEagle p02, p18 and p19: the number of a storage
//! area, of a connection, of a cross section and of no node. With the number of another 2D flow
//! area HEC-RAS puts the line on that area or stops with an error; such a line is refused. Plans
//! with cross sections were not measured and are not checked.

use crate::BundleError;
use crate::hdf::{H5, Value};
use std::collections::BTreeMap;

/// The refusal key of a line that carries the number of another 2D flow area.
pub const KEY: &str = "bc.2d_node_index";

/// The CLI flag that applies the lines HEC-RAS leaves out (native defect ND-5).
pub const CORRECT_BC_NODE_INDEX: &str = "--correct-bc-node-index";

/// The correction as reports and the result file name it.
pub const CORRECTION: &str = "ND-5 boundary-condition lines applied whatever their Node Index";

const NODES: &str = "Geometry/GeomPreprocess/Node Info/Node Attributes";

/// The lines whose number is not that of their area, by dataset path.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Misnumbered {
    /// The number is that of no 2D flow area.
    pub no_area: Vec<String>,
    /// The number is that of another 2D flow area; the text says which.
    pub other_area: BTreeMap<String, String>,
}

/// What a line's number says of its area.
#[derive(Debug, PartialEq, Eq)]
enum Numbered<'a> {
    Own,
    NoArea,
    Other(&'a str),
}

/// `nodes` are the rows of the node table as (type, name).
fn numbered<'a>(number: f64, area: &str, nodes: &'a [Vec<String>]) -> Numbered<'a> {
    let row = (1..=nodes.len()).find(|&row| row as f64 == number);
    match row.map(|row| nodes[row - 1].as_slice()) {
        Some([kind, name]) if kind == "2D Area" && name == area => Numbered::Own,
        Some([kind, name]) if kind == "2D Area" => Numbered::Other(name),
        _ => Numbered::NoArea,
    }
}

impl Misnumbered {
    /// Reads the lines of `boundary_conditions` under `root`. A plan without a node table is not
    /// checked.
    pub fn read(
        h5: &H5,
        root: &str,
        boundary_conditions: &BTreeMap<String, Vec<String>>,
    ) -> Result<Self, BundleError> {
        let mut found = Self::default();
        if !h5.exists(NODES)? {
            return Ok(found);
        }
        let nodes = h5.compound_strings(NODES, &["Type", "Name"])?;
        for (group, datasets) in boundary_conditions {
            for dataset in datasets {
                let path = format!("{root}/{group}/{dataset}");
                let attrs = h5.attrs(&path)?;
                let (Some(number), Some(area), true) = (
                    attrs.get("Node Index").and_then(Value::as_f64),
                    attrs.get("2D Flow Area").and_then(Value::as_text),
                    attrs.contains_key("BC Line"),
                ) else {
                    continue;
                };
                match numbered(number, area, &nodes) {
                    Numbered::Own => {}
                    Numbered::NoArea => found.no_area.push(path),
                    Numbered::Other(other) => {
                        let text = format!(
                            "{KEY}: Node Index {number} is the number of 2D flow area \
                             {other:?}, not of the line's {area:?}"
                        );
                        found.other_area.insert(path, text);
                    }
                }
            }
        }
        Ok(found)
    }
}

/// The warning of a plan with `lines` that HEC-RAS leaves out; `applied` says whether this run
/// applies them.
pub(crate) fn warning(lines: &[String], applied: bool) -> Option<String> {
    let first = lines.first()?.rsplit("BCLine: ").next()?;
    let count = lines.len();
    let verdict = if applied {
        format!("this run applies them ({CORRECT_BC_NODE_INDEX}), so it differs from HEC-RAS there")
    } else {
        format!(
            "so does this run: no water enters or leaves there. Set Node Index to the row of the \
             line's 2D flow area in {NODES} (1 when it is the only node), or pass \
             {CORRECT_BC_NODE_INDEX} to apply them"
        )
    };
    Some(format!(
        "{count} boundary-condition line(s) carry a Node Index that is the number of no 2D flow \
         area (first: {first:?}); HEC-RAS 7.0.2 leaves them out without a message, {verdict}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_areas_and_2d_areas_are_numbered_together() {
        let nodes = |rows: &[[&str; 2]]| -> Vec<Vec<String>> {
            rows.iter()
                .map(|row| row.iter().map(|s| (*s).to_owned()).collect())
                .collect()
        };
        // Shapes of real plans: the area after storage areas, and before one.
        let after = nodes(&[
            ["Storage Area", "SA1"],
            ["Storage Area", "SA2"],
            ["2D Area", "Base"],
        ]);
        assert_eq!(numbered(3.0, "Base", &after), Numbered::Own);
        assert_eq!(numbered(1.0, "Base", &after), Numbered::NoArea);
        let before = nodes(&[["2D Area", "Creek"], ["Storage Area", "Pool"]]);
        assert_eq!(numbered(1.0, "Creek", &before), Numbered::Own);
        for number in [0.0, -1.0, 1.5, 2.0, 3.0] {
            assert_eq!(numbered(number, "Creek", &before), Numbered::NoArea);
        }
        let two = nodes(&[["2D Area", "A"], ["2D Area", "B"]]);
        assert_eq!(numbered(2.0, "B", &two), Numbered::Own);
        assert_eq!(numbered(2.0, "A", &two), Numbered::Other("B"));
    }

    #[test]
    fn the_warning_says_what_the_run_does() {
        let lines = ["R/Normal Depths/2D: A BCLine: Out".to_owned()];
        assert!(warning(&[], false).is_none());
        let left_out = warning(&lines, false).unwrap();
        assert!(left_out.contains("\"Out\"") && left_out.contains("no water"));
        assert!(warning(&lines, true).unwrap().contains("applies them"));
    }
}
