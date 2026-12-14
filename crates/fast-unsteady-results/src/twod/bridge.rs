//! Native-layout time series of mode-32 2D bridges (the opt-in diffusion-wave bridge trial).

use super::{DSS_HYDROGRAPH, DSS_PROFILE};
use crate::{BASE_TS, ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::build::{attr_i32_array, attr_str, f32_dataset, i32_dataset};

/// `Structure Variables` columns, in native order.
pub const BRIDGE_VARIABLES: [(&str, &str); 6] = [
    ("Flow", "cfs"),
    ("Stage HW", "ft"),
    ("Stage TW", "ft"),
    ("Head loss", "ft"),
    ("Drag Factor", "-"),
    ("Error HW", "ft"),
];

/// One saved row of one bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct BridgeSample {
    /// Water surface of the upstream (headwater) sampling cells, in native cell order.
    pub upstream: Vec<f32>,
    /// Water surface of the downstream (tailwater) sampling cells, in native cell order.
    pub downstream: Vec<f32>,
    /// Flow, Stage HW, Stage TW, Head loss, Drag Factor and Error HW.
    pub variables: [f32; 6],
}

/// The saved rows of one bridge on the base and DSS hydrograph clocks.
#[derive(Debug, Clone, Default)]
pub struct BridgeSeries {
    /// The 2D flow area that holds the bridge.
    pub area: String,
    /// The bridge (SA/2D connection) name.
    pub connection: String,
    pub headwater_cells: Vec<i32>,
    pub tailwater_cells: Vec<i32>,
    /// Centerline faces of the `Face Flow` series.
    pub faces: Vec<i32>,
    pub base: Vec<BridgeSample>,
    pub hydrograph: Vec<BridgeSample>,
}

impl BridgeSeries {
    /// Native output group name: the 2D area name, a space and the bridge name.
    pub fn name(&self) -> String {
        format!("{} {}", self.area, self.connection)
    }
}

/// Write every bridge under `2D Bridges` of the Base Output, DSS Hydrograph Output and DSS
/// Profile Output blocks, with the hard links native adds to the same group: `SA 2D Area Conn`
/// in every block and the area's `Bridges` group in the base block. The profile clock takes
/// every `profile_stride`-th base row.
pub fn add_2d_bridges(
    tree: &mut ResultsTree,
    bridges: &[BridgeSeries],
    profile_stride: usize,
) -> Result<(), String> {
    if bridges.is_empty() {
        return Ok(());
    }
    if profile_stride == 0 {
        return Err("2D bridge profile stride must be positive".into());
    }
    let block = |name: &str| format!("{UNSTEADY}/Output/Output Blocks/{name}/Unsteady Time Series");
    for bridge in bridges {
        for part in [&bridge.area, &bridge.connection] {
            if part.is_empty() || part.contains('/') {
                return Err(format!("invalid 2D bridge name {:?}", bridge.name()));
            }
        }
        let profile: Vec<_> = bridge
            .base
            .iter()
            .step_by(profile_stride)
            .cloned()
            .collect();
        let name = bridge.name();
        write(tree, BASE_TS, bridge, &bridge.base)?;
        link(tree, BASE_TS, "SA 2D Area Conn", &name, &name);
        link(
            tree,
            BASE_TS,
            &format!("2D Flow Areas/{}/Bridges", bridge.area),
            &bridge.connection,
            &name,
        );
        for (clock, samples) in [
            (DSS_HYDROGRAPH, &bridge.hydrograph),
            (DSS_PROFILE, &profile),
        ] {
            let block = block(clock);
            write(tree, &block, bridge, samples)?;
            link(tree, &block, "SA 2D Area Conn", &name, &name);
        }
    }
    Ok(())
}

/// A hard link `{block}/{group}/{alias}` to the bridge group `{block}/2D Bridges/{name}`.
fn link(tree: &mut ResultsTree, block: &str, group: &str, alias: &str, name: &str) {
    let parent = format!("{block}/{group}");
    if !tree.groups.iter().any(|(path, _)| *path == parent) {
        tree.groups.push((parent.clone(), Vec::new()));
    }
    tree.hard_links.push((
        format!("{parent}/{alias}"),
        format!("{block}/2D Bridges/{name}"),
    ));
}

fn write(
    tree: &mut ResultsTree,
    block: &str,
    bridge: &BridgeSeries,
    samples: &[BridgeSample],
) -> Result<(), String> {
    let rows = samples.len();
    let [upstream, downstream, faces] = [
        bridge.headwater_cells.len(),
        bridge.tailwater_cells.len(),
        bridge.faces.len(),
    ];
    if samples
        .iter()
        .any(|s| s.upstream.len() != upstream || s.downstream.len() != downstream)
    {
        return Err(format!(
            "2D bridge {:?}: mismatched cell counts",
            bridge.name()
        ));
    }
    let root = format!("{block}/2D Bridges/{}", bridge.name());
    let stages = |pick: fn(&BridgeSample) -> &[f32]| -> Vec<f32> {
        samples
            .iter()
            .flat_map(|s| pick(s).iter().copied())
            .collect()
    };
    tree.datasets.push(f32_dataset(
        &format!("{root}/Cell WS DS"),
        &[rows as u64, downstream as u64],
        &stages(|s| &s.downstream),
        vec![
            attr_i32_array("Cells", &bridge.tailwater_cells),
            attr_str("Units", "ft"),
        ],
    ));
    tree.datasets.push(f32_dataset(
        &format!("{root}/Cell WS US"),
        &[rows as u64, upstream as u64],
        &stages(|s| &s.upstream),
        vec![
            attr_i32_array("Cells", &bridge.headwater_cells),
            attr_str("Units", "ft"),
        ],
    ));
    // Native saves zero face flow for every centerline face of a DW bridge.
    tree.datasets.push(f32_dataset(
        &format!("{root}/Face Flow"),
        &[rows as u64, faces as u64],
        &vec![0.0; rows * faces],
        vec![
            attr_i32_array("Faces", &bridge.faces),
            attr_str("Units", "cfs"),
        ],
    ));
    tree.datasets.push(i32_dataset(
        &format!("{root}/Headwater Cells"),
        &[upstream as u64],
        &bridge.headwater_cells,
        Vec::new(),
    ));
    let variables: Vec<f32> = samples.iter().flat_map(|s| s.variables).collect();
    tree.datasets.push(f32_dataset(
        &format!("{root}/Structure Variables"),
        &[rows as u64, BRIDGE_VARIABLES.len() as u64],
        &variables,
        vec![variable_unit(&BRIDGE_VARIABLES)],
    ));
    tree.datasets.push(i32_dataset(
        &format!("{root}/Tailwater Cells"),
        &[downstream as u64],
        &bridge.tailwater_cells,
        Vec::new(),
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(flow: f32) -> BridgeSample {
        BridgeSample {
            upstream: vec![1.0, 2.0],
            downstream: vec![3.0],
            variables: [flow, 2.0, 3.0, 0.0, 1.0, 0.0],
        }
    }

    #[test]
    fn writes_three_clocks_with_profile_stride() {
        let series = BridgeSeries {
            area: "Area".into(),
            connection: "Bridge".into(),
            headwater_cells: vec![10, 11],
            tailwater_cells: vec![12],
            faces: vec![5, 6, 7],
            base: (0..7).map(|i| sample(i as f32)).collect(),
            hydrograph: (0..13).map(|i| sample(i as f32)).collect(),
        };
        let mut tree = ResultsTree::default();
        add_2d_bridges(&mut tree, &[series], 6).unwrap();
        assert_eq!(tree.datasets.len(), 18);
        let profile = tree
            .datasets
            .iter()
            .find(|d| {
                d.name.contains("DSS Profile Output") && d.name.ends_with("Structure Variables")
            })
            .unwrap();
        assert!(
            profile
                .name
                .ends_with("2D Bridges/Area Bridge/Structure Variables")
        );
        assert_eq!(profile.shape, Some(vec![2, 6]));
        // Base: SA 2D Area Conn and the area's Bridges group; DSS blocks: SA 2D Area Conn.
        assert_eq!(tree.hard_links.len(), 4);
        assert!(tree.hard_links.iter().any(|(alias, target)| {
            alias.ends_with("Base Output/Unsteady Time Series/2D Flow Areas/Area/Bridges/Bridge")
                && target.ends_with("Base Output/Unsteady Time Series/2D Bridges/Area Bridge")
        }));
    }

    #[test]
    fn rejects_mismatched_cells() {
        let mut bad = sample(0.0);
        bad.upstream.pop();
        let series = BridgeSeries {
            area: "Area".into(),
            connection: "Bridge".into(),
            headwater_cells: vec![10, 11],
            tailwater_cells: vec![12],
            faces: vec![5],
            base: vec![bad],
            hydrograph: Vec::new(),
        };
        assert!(add_2d_bridges(&mut ResultsTree::default(), &[series], 1).is_err());
    }
}
