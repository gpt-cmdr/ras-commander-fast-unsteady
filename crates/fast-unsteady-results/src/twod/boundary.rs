//! Boundary-line hydrographs in native face order.

use super::{DSS_HYDROGRAPH, ResultsTree, UNSTEADY};
use crate::BASE_TS;
use fast_unsteady_h5::build::{attr_i32_array, attr_str, attr_str_array, f32_dataset};

#[derive(Debug, Default)]
pub struct BoundarySamples {
    pub total: Vec<[f32; 2]>,
    pub stages: Vec<f32>,
    pub flows: Vec<f32>,
}

#[derive(Debug)]
pub struct BoundarySeries {
    pub name: String,
    pub face_ids: Vec<i32>,
    pub stage_ids: Vec<i32>,
    pub flow_cell_ids: Option<Vec<i32>>,
    /// An internal boundary-condition line: its flow is written per cell (`Flow per Cell`,
    /// named by `flow_cell_ids`), and `Stage per Face` names the cells as its faces.
    pub per_cell: bool,
    pub base: BoundarySamples,
    pub hydrograph: BoundarySamples,
    /// Rows of the DSS Adaptive Hydrograph Output block (Courant stepping only).
    pub adaptive: BoundarySamples,
}

/// The three names exported for a line, both locally and in the shared boundary group.
pub fn boundary_dataset_names(name: &str, per_cell: bool) -> [String; 3] {
    let unit = if per_cell { "Cell" } else { "Face" };
    [
        name.to_owned(),
        format!("{name} - Stage per Face"),
        format!("{name} - Flow per {unit}"),
    ]
}

pub fn add_boundary_lines(
    tree: &mut ResultsTree,
    area: &str,
    lines: &[BoundarySeries],
) -> Result<(), String> {
    let dss = format!("{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series");
    for line in lines {
        if line.name.is_empty() || line.name.contains('/') {
            return Err(format!("invalid 2D boundary line name {:?}", line.name));
        }
        write(tree, BASE_TS, area, line, &line.base)?;
        write(tree, &dss, area, line, &line.hydrograph)?;
        if !line.adaptive.total.is_empty() {
            let adaptive = format!(
                "{UNSTEADY}/Output/Output Blocks/{}/Unsteady Time Series",
                super::DSS_ADAPTIVE_HYDROGRAPH
            );
            write(tree, &adaptive, area, line, &line.adaptive)?;
        }
    }
    Ok(())
}

fn write(
    tree: &mut ResultsTree,
    block: &str,
    area: &str,
    line: &BoundarySeries,
    samples: &BoundarySamples,
) -> Result<(), String> {
    let rows = samples.total.len();
    let faces = line.face_ids.len();
    if samples.stages.len() != rows * faces
        || samples.flows.len() != rows * faces
        || line.stage_ids.len() != faces
        || line
            .flow_cell_ids
            .as_ref()
            .is_some_and(|ids| ids.len() != faces)
    {
        return Err(format!(
            "boundary line {:?}: mismatched sample or face counts",
            line.name
        ));
    }
    let [root, stage, flow] = boundary_dataset_names(
        &format!(
            "{block}/2D Flow Areas/{area}/Boundary Conditions/{}",
            line.name
        ),
        line.per_cell,
    );
    tree.datasets.push(f32_dataset(
        &root,
        &[rows as u64, 2],
        samples.total.as_flattened(),
        vec![
            attr_str("2D Area", area),
            attr_str_array("Columns", 16, &[2], &["Stage", "Flow"]),
            attr_str("Flow", "cfs"),
            attr_str("Stage", "ft"),
        ],
    ));
    tree.datasets.push(f32_dataset(
        &stage,
        &[rows as u64, faces as u64],
        &samples.stages,
        vec![
            attr_str("2D Area", area),
            attr_i32_array("Faces", &line.stage_ids),
            attr_str("Units", "ft"),
        ],
    ));
    if line.per_cell {
        let cells = line
            .flow_cell_ids
            .as_ref()
            .ok_or_else(|| format!("internal boundary line {:?}: no cells", line.name))?;
        tree.datasets.push(f32_dataset(
            &flow,
            &[rows as u64, faces as u64],
            &samples.flows,
            vec![
                attr_str("2D Area", area),
                attr_i32_array("Cells", cells),
                attr_str("Units", "cfs"),
            ],
        ));
        return Ok(());
    }
    let mut flow_attrs = vec![
        attr_str("2D Area", area),
        attr_i32_array("Faces", &line.face_ids),
        attr_str("Units", "cfs"),
    ];
    if let Some(cells) = &line.flow_cell_ids {
        flow_attrs.push(attr_i32_array("Cells", cells));
    }
    tree.datasets.push(f32_dataset(
        &flow,
        &[rows as u64, faces as u64],
        &samples.flows,
        flow_attrs,
    ));
    Ok(())
}
