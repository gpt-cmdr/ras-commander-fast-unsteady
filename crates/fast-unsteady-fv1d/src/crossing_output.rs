//! Base and DSS samples of the rated one-dimensional internal boundaries.

use crate::crossing::Crossing;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::{CrossingKind, CrossingSeries, ResultsTree, write_crossings};

pub(crate) struct CrossingOutput {
    nodes: Vec<String>,
    metadata: Vec<CrossingMetadata>,
}

struct CrossingMetadata {
    schematic_node: usize,
    label: String,
    kind: CrossingKind,
    blocks: [Vec<f32>; 3],
}

impl CrossingOutput {
    pub(crate) fn read(bundle: &Bundle, crossings: &[Crossing]) -> Result<Self, String> {
        let nodes = bundle
            .cross_sections()
            .map_err(|e| e.to_string())?
            .iter()
            .map(|[river, reach, station, _]| format!("{river} {reach} {station} XS"))
            .collect();
        let labels = bundle.h5.compound_strings(
            "Geometry/GeomPreprocess/Node Info/Node Attributes",
            &["River", "Reach", "Station", "Type"],
        )?;
        let metadata = crossings
            .iter()
            .map(|crossing| {
                let node = crossing.schematic_node;
                let entry = labels
                    .get(node)
                    .ok_or("Q1D crossing node is outside the output map")?;
                let kind = match entry[3].as_str() {
                    "Bridge" => CrossingKind::Bridge,
                    "Culvert" => CrossingKind::Culvert,
                    _ => return Err("Q1D crossing node has no bridge or culvert output type"),
                };
                Ok(CrossingMetadata {
                    schematic_node: node,
                    label: entry[..3].join(" "),
                    kind,
                    blocks: Default::default(),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { nodes, metadata })
    }

    pub(crate) fn record(&mut self, values: &[[f32; 3]], cadence: [bool; 3]) {
        for (column, &sample) in self.metadata.iter_mut().zip(values) {
            for (block, should_write) in column.blocks.iter_mut().zip(cadence) {
                if should_write {
                    block.extend(sample);
                }
            }
        }
    }

    pub(crate) fn write(self, tree: &mut ResultsTree) -> Result<(), String> {
        let series = self
            .metadata
            .iter()
            .map(|item| CrossingSeries {
                schematic_node: item.schematic_node,
                label: &item.label,
                kind: item.kind,
                blocks: item.blocks.each_ref().map(Vec::as_slice),
            })
            .collect::<Vec<_>>();
        write_crossings(tree, self.nodes, &series)
    }
}
