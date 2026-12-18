//! Level-pool results for one XS-to-storage-area lateral connection.

use crate::{BASE_SUMMARY, BASE_TS, LateralWeirValues, ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::build::{attr_str, attr_str_array, f32_dataset, i32_dataset};

/// Stage and flow rows in base, DSS hydrograph and DSS profile output order.
pub struct LateralPoolValues<'a> {
    pub name: &'a str,
    pub schematic_names: &'a [String],
    pub weir: LateralWeirValues<'a>,
    pub assembly: [&'a [[f32; 6]]; 3],
    pub accepted_stage: [&'a [f32]; 3],
    pub minimum: [f32; 2],
    pub maximum: [f32; 2],
    pub last_iteration: i32,
    pub max_iteration: i32,
}

impl LateralPoolValues<'_> {
    pub fn write(&self, tree: &mut ResultsTree) {
        tree.replace_node_info(self.schematic_names);
        let summary = format!("{BASE_SUMMARY}/Storage Areas");
        for (name, values) in [
            ("Maximum Water Surface", self.maximum),
            ("Minimum Water Surface", self.minimum),
        ] {
            tree.datasets.push(f32_dataset(
                &format!("{summary}/{name}"),
                &[2, 1],
                &values,
                vec![
                    attr_str("Row 0:  WSEL", "ft"),
                    attr_str("Row 1:  Time", "days"),
                ],
            ));
        }
        for (name, description, count) in [
            (
                "Last Iteration",
                "Last SA to converge plus maximum iterations",
                self.last_iteration,
            ),
            (
                "Maximum Iteration",
                "Maximum iterations for the given SA",
                self.max_iteration,
            ),
        ] {
            tree.datasets.push(i32_dataset(
                &format!("{summary}/{name}"),
                &[1],
                &[count],
                vec![attr_str("Storage Area", description)],
            ));
        }
        let blocks = format!("{UNSTEADY}/Output/Output Blocks");
        let roots = [
            BASE_TS.to_owned(),
            format!("{blocks}/DSS Hydrograph Output/Unsteady Time Series"),
            format!("{blocks}/DSS Profile Output/Unsteady Time Series"),
        ];
        self.weir.write(tree, &roots);
        for (i, root) in roots.iter().enumerate() {
            let rows = self.assembly[i];
            let n = rows.len() as u64;
            let storage = format!("{root}/Storage Areas");
            let output = format!("{storage}/{}", self.name);
            let flow: Vec<_> = rows.iter().map(|row| row[1]).collect();
            for (name, values, label, unit) in [
                ("Water Surface", self.accepted_stage[i], "Stage", "ft"),
                ("Flow", &flow[..], "Flow", "cfs"),
            ] {
                tree.datasets.push(f32_dataset(
                    &format!("{storage}/{name}"),
                    &[n, 1],
                    values,
                    vec![attr_str(label, unit)],
                ));
            }
            tree.datasets.push(f32_dataset(
                &format!("{output}/Storage Area Variables"),
                &[n, 6],
                rows.as_flattened(),
                vec![variable_unit(&[
                    ("Stage", "ft"),
                    ("Net Inflow", "cfs"),
                    ("Total Inflow", "cfs"),
                    ("Total Outflow", "cfs"),
                    ("Surface Area", "acre"),
                    ("Volume", "acre-ft"),
                ])],
            ));
            let connections: Vec<_> = flow.iter().flat_map(|&flow| [0.0, flow]).collect();
            tree.datasets.push(f32_dataset(
                &format!("{output}/Connections to Storage Area"),
                &[n, 2],
                &connections,
                vec![attr_str_array(
                    "Connections",
                    64,
                    &[2],
                    &["Precip", &format!(" LS {}", self.weir.name)],
                )],
            ));
        }
    }
}
