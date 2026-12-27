//! Bridge and culvert node labels and time series.

use super::{ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::build::f32_dataset;
use serde::Serialize;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CrossingKind {
    Bridge,
    Culvert,
    MultipleOpening,
}

impl CrossingKind {
    fn names(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Bridge => ("Bridges", "Bridge Variables", "BR"),
            Self::Culvert => ("Culverts", "Culvert Variables", "CV"),
            Self::MultipleOpening => ("Multiple Openings", "Multiple Opening Variables", "MO"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CrossingSeries<'a> {
    pub schematic_node: usize,
    pub label: &'a str,
    pub kind: CrossingKind,
    /// Base, DSS hydrograph and DSS profile samples, each with interleaved flow, HW and TW.
    pub blocks: [&'a [f32]; 3],
}

/// Inserts crossing nodes at their schematic positions, replaces the node names and writes
/// the series at the three 1D output cadences. Used by the finite-volume writer.
pub fn write_crossings(
    tree: &mut ResultsTree,
    mut nodes: Vec<String>,
    series: &[CrossingSeries<'_>],
) -> Result<(), String> {
    insert_nodes(&mut nodes, series, std::iter::empty(), &[], 0)?;
    tree.replace_node_info(&nodes);
    write(tree, series, true)
}

pub(super) fn insert_nodes<'a, 'v: 'a>(
    nodes: &mut Vec<String>,
    series: &[CrossingSeries<'_>],
    laterals: impl Iterator<Item = &'a crate::LateralWeirValues<'v>>,
    inline: &[crate::InlineSeries],
    prefix: usize,
) -> Result<(), String> {
    let mut ordered: Vec<_> = series
        .iter()
        .map(|s| (s.schematic_node, s.label, s.kind.names().2))
        .chain(laterals.map(|w| (w.schematic_node, w.name, "LS")))
        .chain(inline.iter().map(|s| (s.schematic_node, s.label, "IS")))
        .collect();
    ordered.sort_unstable_by_key(|&(node, _, _)| node);
    for (node, label, kind) in ordered {
        let index = node
            .checked_sub(prefix)
            .filter(|&index| index <= nodes.len())
            .ok_or_else(|| format!("invalid schematic index for {label}"))?;
        nodes.insert(index, format!("{label} {kind}"));
    }
    Ok(())
}

pub(super) fn write(
    t: &mut ResultsTree,
    series: &[CrossingSeries],
    dss: bool,
) -> Result<(), String> {
    let mut families = BTreeSet::new();
    let names = ["Base Output", "DSS Hydrograph Output", "DSS Profile Output"];
    let count = if dss { names.len() } else { 1 };
    for (block, name) in names[..count].iter().enumerate() {
        for s in series {
            let (group, ds, _) = s.kind.names();
            let data = s.blocks[block];
            if !data.len().is_multiple_of(3) {
                return Err(format!("invalid crossing data shape for {}", s.label));
            }
            let path =
                format!("{UNSTEADY}/Output/Output Blocks/{name}/Unsteady Time Series/{group}");
            if families.insert(path.clone()) {
                t.group(&path, Vec::new());
            }
            let path = format!("{path}/{}", s.label);
            t.group(&path, Vec::new());
            t.datasets.push(f32_dataset(
                &format!("{path}/{ds}"),
                &[data.len() as u64 / 3, 3],
                data,
                vec![variable_unit(&[
                    ("Flow", "cfs"),
                    ("Stage HW", "ft"),
                    ("Stage TW", "ft"),
                ])],
            ));
        }
    }
    Ok(())
}
