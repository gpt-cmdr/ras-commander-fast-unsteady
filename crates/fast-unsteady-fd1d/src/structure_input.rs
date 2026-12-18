//! Input indices that distinguish schematic nodes from finite-difference cross sections.

use crate::Refusal;
use fast_unsteady_bundle::Bundle;

const MAPPING: &str = "Geometry/GeomPreprocess/NODE2ICS";

/// In the preprocessed HDF, cross-section tables use a dense hydraulic index. The event
/// boundary attributes and .b## initial-flow and output locations number all schematic
/// nodes, including structures. A structure's NODE2ICS entry aliases its upstream section,
/// so ICS2NODE, the inverse for cross sections, identifies the true boundary locations.
pub(crate) struct SectionIndex {
    by_node: Vec<Option<usize>>,
}

impl SectionIndex {
    pub(crate) fn read(bundle: &Bundle) -> Result<Self, Refusal> {
        let (_, reverse) = bundle.h5.i32_array(&format!("{MAPPING}/ICS2NODE"))?;
        let (_, forward) = bundle.h5.i32_array(&format!("{MAPPING}/NODE2ICS"))?;
        let count = bundle.summary.cross_sections as usize;
        Self::from_mapping(count, &reverse, &forward)
    }

    pub(crate) fn from_mapping(
        count: usize,
        reverse: &[i32],
        forward: &[i32],
    ) -> Result<Self, Refusal> {
        let invalid = || Refusal::invalid("NODE2ICS: inconsistent cross-section mapping");
        let entries = reverse.get(..count).ok_or_else(invalid)?;
        let mut by_node = vec![None; forward.len()];
        for (section, &node) in entries.iter().enumerate() {
            let node = usize::try_from(node)
                .ok()
                .and_then(|node| node.checked_sub(1))
                .filter(|&node| node < forward.len())
                .ok_or_else(invalid)?;
            if forward[node] != (section + 1) as i32 || by_node[node].replace(section).is_some() {
                return Err(invalid());
            }
        }
        Ok(Self { by_node })
    }

    pub(crate) fn schematic_count(&self) -> usize {
        self.by_node.len()
    }

    pub(crate) fn is_section(&self, index: usize) -> bool {
        self.by_node[index].is_some()
    }

    pub(crate) fn section(&self, node: usize, context: &str) -> Result<usize, Refusal> {
        let section = node
            .checked_sub(1)
            .and_then(|node| self.by_node.get(node).copied())
            .ok_or_else(|| {
                Refusal::invalid(format!("{context}: schematic node {node} out of range"))
            })?;
        section.ok_or_else(|| {
            Refusal::unsupported(
                "network.structure_node_location",
                format!("{context}: schematic node {node} is not a cross section"),
                "P2",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_schematic_indices_skip_the_inline_structure() {
        // Overflow p01 preprocessor maps the inline structure at 9 to its upstream XS 8.
        let reverse = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 0];
        let forward = [1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11];
        let map = SectionIndex::from_mapping(11, &reverse, &forward).unwrap();
        assert_eq!(map.section(8, "upstream").unwrap(), 7);
        assert!(map.section(9, "inline structure").is_err());
        assert_eq!(map.section(10, "downstream").unwrap(), 8);
        assert_eq!(map.section(12, "normal depth").unwrap(), 10);
    }
}
