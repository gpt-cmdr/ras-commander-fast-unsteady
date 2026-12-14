//! Read-only accounts of the river crossings that the finite-difference reach solves itself.
//!
//! A route that couples the reach to a 2D area must know which of the model's structures the
//! reach already accounts for before it can say that every structure is accounted for.
//! These accessors only read the rated crossings that [`Model`] built from the bundle; they
//! change no arithmetic and no output.

use super::Model;
use crate::Refusal;
use crate::structure_bridge::Bridge;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::CrossingKind;
use std::collections::BTreeMap;

/// One rated river crossing (bridge or culvert) in the finite-difference reach.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossingNode {
    /// Schematic node of the crossing: its index in the preprocessor's node list, which also
    /// places the `"{label} BR"` or `"{label} CV"` row in the written node table.
    pub node: usize,
    /// River, reach and station of the crossing, as the results tree names it.
    pub label: String,
    pub kind: CrossingKind,
}

impl Model {
    /// The reach's rated crossings in upstream-section order (reach order).
    pub fn crossing_nodes(&self) -> Vec<CrossingNode> {
        self.bridges
            .values()
            .map(|b| CrossingNode {
                node: b.schematic_node,
                label: b.label.clone(),
                kind: b.kind,
            })
            .collect()
    }

    /// Number of crossings of kind [`CrossingKind::Bridge`] that the reach solves with its
    /// rating families. Culverts are not counted.
    pub fn fd_bridge_count(&self) -> u64 {
        self.bridges
            .values()
            .filter(|b| b.kind == CrossingKind::Bridge)
            .count() as u64
    }
}

/// In a lateral-coupled layout the mesh reader skips the structure table's `Bridge` rows and the
/// reach rates the crossings. The two must be the same set of schematic nodes, and every
/// crossing must be a bridge: a culvert is not part of the coupled-bridge form.
pub(super) fn check_coupled_crossings(
    bundle: &Bundle,
    bridges: &BTreeMap<usize, Bridge>,
) -> Result<(), Refusal> {
    let skipped = crate::lateral_mesh::bridge_nodes(bundle)?;
    let built: Vec<_> = bridges
        .values()
        .map(|bridge| (bridge.schematic_node, bridge.kind, bridge.label.as_str()))
        .collect();
    compare_crossing_nodes(skipped, &built)
}

fn compare_crossing_nodes(
    mut skipped: Vec<usize>,
    built: &[(usize, CrossingKind, &str)],
) -> Result<(), Refusal> {
    if let Some((_, _, label)) = built
        .iter()
        .find(|(_, kind, _)| *kind != CrossingKind::Bridge)
    {
        return Err(Refusal::unsupported(
            "geometry.coupled_bridges",
            format!("culvert {label} in a lateral-coupled layout"),
            "P4C",
        ));
    }
    skipped.sort_unstable();
    let mut nodes: Vec<_> = built.iter().map(|(node, _, _)| *node).collect();
    nodes.sort_unstable();
    if skipped != nodes {
        return Err(Refusal::invalid(format!(
            "coupled bridge rows {skipped:?} do not match the rated river crossings {nodes:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod coupled_crossing_checks {
    use super::compare_crossing_nodes;
    use fast_unsteady_results::CrossingKind::{Bridge, Culvert};

    #[test]
    fn the_same_nodes_in_any_order_agree() {
        let built = [(18, Bridge, "A"), (30, Bridge, "B"), (37, Bridge, "C")];
        assert!(compare_crossing_nodes(vec![37, 18, 30], &built).is_ok());
        assert!(compare_crossing_nodes(Vec::new(), &[]).is_ok());
    }

    #[test]
    fn a_bridge_row_without_a_rated_crossing_is_invalid() {
        let built = [(18, Bridge, "A")];
        let error = compare_crossing_nodes(vec![18, 30], &built).unwrap_err();
        assert!(error.invalid, "{error:?}");
    }

    #[test]
    fn a_rated_crossing_without_a_bridge_row_is_invalid() {
        let built = [(18, Bridge, "A"), (30, Bridge, "B")];
        let error = compare_crossing_nodes(vec![18], &built).unwrap_err();
        assert!(error.invalid, "{error:?}");
        let error = compare_crossing_nodes(vec![18, 31], &built).unwrap_err();
        assert!(error.invalid, "{error:?}");
    }

    #[test]
    fn a_culvert_is_refused_under_the_coupled_bridge_key() {
        let built = [(18, Bridge, "A"), (30, Culvert, "River Reach 30")];
        let error = compare_crossing_nodes(vec![18, 30], &built).unwrap_err();
        assert_eq!(error.feature, "geometry.coupled_bridges");
        assert!(error.detail.contains("River Reach 30"), "{error:?}");
    }
}

#[cfg(test)]
mod tests {
    use crate::model::Model;
    use fast_unsteady_bundle::Bundle;
    use fast_unsteady_results::CrossingKind;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the retained BE17b bundle (FAST_UNSTEADY_BE17B)"]
    fn be17b_counts_its_six_rated_bridges() {
        let root = PathBuf::from(std::env::var_os("FAST_UNSTEADY_BE17B").expect("BE17b directory"));
        let bundle = Bundle::open(&root.join("BaldEagleDamBrk.p17.tmp.hdf"), None).unwrap();
        let model = Model::from_direct_upstream_mesh_bundle(&bundle).unwrap();
        let nodes = model.crossing_nodes();
        assert_eq!(model.fd_bridge_count(), 6);
        assert_eq!(nodes.len(), 6);
        assert!(nodes.iter().all(|n| n.kind == CrossingKind::Bridge));
        let stations: Vec<_> = nodes
            .iter()
            .map(|n| n.label.rsplit(' ').next().unwrap().to_owned())
            .collect();
        assert_eq!(
            stations,
            ["36737", "23906", "21324", "15127", "12072", "3024"]
        );
        // Reach order: schematic nodes increase from upstream to downstream.
        assert!(nodes.windows(2).all(|w| w[0].node < w[1].node));
    }
}
