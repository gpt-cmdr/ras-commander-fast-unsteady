//! Native-layout results for a gated weir connection between two 2D areas.

use super::{DSS_HYDROGRAPH, DSS_PROFILE};
use crate::{BASE_SUMMARY, ResultsTree, UNSTEADY, VolumeAccounting, variable_unit};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, f32_dataset, i32_dataset, string_dataset,
};

#[derive(Debug, Clone)]
pub struct MeshLinkGeometry {
    pub connection_name: String,
    pub gate_name: String,
    pub node_pointer: i32,
    pub starting_station: f32,
    pub reference_station: f32,
    pub face_points: [Vec<i32>; 2],
    pub face_point_stations: [Vec<f32>; 2],
    /// Headwater and tailwater perimeter cells.
    pub cells: [Vec<i32>; 2],
    pub segment_stations: Vec<f32>,
    /// Headwater and tailwater cell of each segment.
    pub segment_cells: [Vec<i32>; 2],
    /// Headwater and tailwater cell of each gate opening centerline.
    pub gate_cells: [Vec<i32>; 2],
    /// HEC-RAS 6.6 gives `Tailwater Cells` the length of `Headwater Cells`, writing
    /// only the first `cells[0].len()` tailwater cells in that 1D
    /// dataset while keeping all tailwater cells in `HW TW Cells/Water Surface TW Cells`.
    pub truncate_tailwater_cells_to_headwater: bool,
}

#[derive(Debug, Clone)]
pub struct MeshLinkSample {
    pub gate: [f32; 6],
    pub structure: [f32; 5],
    pub weir: [f32; 9],
    pub segment_flows: Vec<f32>,
    /// Headwater and tailwater perimeter cell stages.
    pub cells: [Vec<f32>; 2],
    /// Headwater and tailwater water surfaces at the segment stations.
    pub segment_stages: [Vec<f32>; 2],
}

/// Per-area volume accounting attributes that native writes on the summary group of each
/// area of a two-mesh run, with the connection transfer as internal flow.
pub fn add_area_volume_attributes(
    tree: &mut ResultsTree,
    area: &str,
    volume: &VolumeAccounting,
    [external_in, external_out, internal_in, internal_out]: [f32; 4],
) {
    tree.group(
        &format!("{BASE_SUMMARY}/2D Flow Areas/{area}"),
        vec![
            attr_str("Vol Accounting", "Volume Accounting in Acre Feet"),
            attr_f32("Vol Accounting Starting Volume", volume.volume_start),
            attr_f32("Vol Accounting Ending Volume", volume.volume_end),
            attr_f32("Vol Accounting External Inflow", external_in),
            attr_f32("Vol Accounting External Outflow", external_out),
            attr_f32("Vol Accounting Internal Inflow", internal_in),
            attr_f32("Vol Accounting Internal Outflow", internal_out),
            attr_f32("Vol Acct. Inflow from Net Precip", 0.0),
            attr_f32("Vol Accounting Error", volume.error),
            attr_f32("Vol Accounting Error Percentage", volume.error_percent),
        ],
    );
}

/// Write the connection datasets on the three fixed-step output clocks.
pub fn add_mesh_link(
    tree: &mut ResultsTree,
    geometry: &MeshLinkGeometry,
    samples: &[MeshLinkSample],
    strides: [usize; 3],
) -> Result<(), String> {
    let g = geometry;
    let n = g.segment_stations.len();
    if n < 2
        || samples.is_empty()
        || strides.contains(&0)
        || g.segment_cells.iter().any(|cells| cells.len() + 1 != n)
        || (0..2).any(|k| g.face_points[k].len() != g.face_point_stations[k].len())
        || samples.iter().any(|s| {
            s.segment_flows.len() != n
                || s.segment_stages.iter().any(|v| v.len() != n)
                || (0..2).any(|k| s.cells[k].len() != g.cells[k].len())
        })
    {
        return Err(format!(
            "{}: inconsistent connection result dimensions",
            g.connection_name
        ));
    }
    let sides = ["Headwater", "Tailwater"];
    for (block, stride) in ["Base Output", DSS_HYDROGRAPH, DSS_PROFILE]
        .into_iter()
        .zip(strides)
    {
        let root = format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series");
        let conn = format!("{root}/SA 2D Area Conn/{}", g.connection_name);
        let info = format!("{conn}/Geometric Info");
        let segments = format!("{conn}/HW TW Segments");
        let rows: Vec<_> = samples.iter().step_by(stride).collect();
        tree.group(&conn, vec![attr_i32("Node Pointer", g.node_pointer)]);
        tree.group(
            &segments,
            vec![attr_str(
                "HW TW Segments",
                "Structure Segments Between any HW and/or TW Intersection",
            )],
        );
        for (k, side) in sides.into_iter().enumerate() {
            let tag = ["HW", "TW"][k];
            let reported_cells: &[i32] = if k == 1 && g.truncate_tailwater_cells_to_headwater {
                &g.cells[1][..g.cells[1].len().min(g.cells[0].len())]
            } else {
                &g.cells[k]
            };
            for (name, values) in [
                (
                    format!(
                        "{info}/Gates and Culverts/{}/Gate CL Cell {tag}",
                        g.gate_name
                    ),
                    g.gate_cells[k].as_slice(),
                ),
                (
                    format!("{info}/{side} Face Points"),
                    g.face_points[k].as_slice(),
                ),
                (format!("{conn}/{side} Cells"), reported_cells),
            ] {
                tree.datasets
                    .push(i32_dataset(&name, &[values.len() as u64], values, vec![]));
            }
            let stations = &g.face_point_stations[k];
            tree.datasets.push(f32_dataset(
                &format!("{info}/{side} Face Points Stations"),
                &[stations.len() as u64],
                stations,
                vec![],
            ));
            let cells: Vec<_> = g.segment_cells[k]
                .iter()
                .map(|id| format!("{id:>10}"))
                .collect();
            let mut ids = string_dataset(&format!("{segments}/{side} Cells"), 10, &cells, false);
            ids.attrs.push(attr_str(
                &format!("{side} Cells"),
                "The given Segment is inside of this Cell",
            ));
            tree.datasets.push(ids);
        }
        tree.datasets.push(f32_dataset(
            &format!("{segments}/HW TW Station"),
            &[n as u64],
            &g.segment_stations,
            vec![attr_str(
                "HW TW Station",
                "Starting/Ending station for given segment",
            )],
        ));

        let values = |get: &dyn Fn(&MeshLinkSample) -> &[f32]| {
            rows.iter()
                .flat_map(|s| get(s))
                .copied()
                .collect::<Vec<_>>()
        };
        let mut add = |name: String, width: usize, data: Vec<f32>, attrs| {
            tree.datasets.push(f32_dataset(
                &name,
                &[rows.len() as u64, width as u64],
                &data,
                attrs,
            ));
        };
        add(
            format!("{conn}/Gate Groups/{}", g.gate_name),
            6,
            values(&|s| &s.gate),
            vec![variable_unit(&[
                ("Gate Flow", "cfs"),
                ("Gate Opening", "ft"),
                ("Stage HW", "ft"),
                ("Stage TW", "ft"),
                ("Gate Area", "ft^2"),
                ("Gate Submergence", ""),
            ])],
        );
        add(
            format!("{conn}/Structure Variables"),
            5,
            values(&|s| &s.structure),
            vec![
                attr_f32("Starting Weir Sta", g.starting_station),
                attr_f32("Weir Sta for WS HW", g.reference_station),
                attr_f32("Weir Sta for WS TW", g.reference_station),
                variable_unit(&[
                    ("Total Flow", "cfs"),
                    ("Weir Flow", "cfs"),
                    ("Stage HW", "ft"),
                    ("Stage TW", "ft"),
                    ("Total Gate Flow", "cfs"),
                ]),
            ],
        );
        add(
            format!("{conn}/Weir Variables"),
            9,
            values(&|s| &s.weir),
            vec![variable_unit(&[
                ("Weir Flow", "cfs"),
                ("Weir Sta US", "ft"),
                ("Weir Sta DS", "ft"),
                ("Weir Top Width", "ft"),
                ("Weir Max Depth", "ft"),
                ("Weir Avg Depth", "ft"),
                ("Weir Flow Area", "ft^2"),
                ("Weir Coef", ""),
                ("Weir Submergence", ""),
            ])],
        );
        for (k, tag) in ["HW", "TW"].into_iter().enumerate() {
            add(
                format!("{conn}/HW TW Cells/Water Surface {tag} Cells"),
                g.cells[k].len(),
                values(&|s| &s.cells[k]),
                vec![],
            );
            add(
                format!("{segments}/Water Surface {tag}"),
                n,
                values(&|s| &s.segment_stages[k]),
                vec![
                    attr_str("Units", "ft"),
                    attr_str(
                        &format!("Water Surface {tag}"),
                        &format!("WSEL on {tag} side for given Station Location and Time Step"),
                    ),
                ],
            );
        }
        add(
            format!("{segments}/Flow"),
            n,
            values(&|s| &s.segment_flows),
            vec![
                attr_str("Flow", "Flow Across the given Segment for the Time Step"),
                attr_str("Units", "cfs"),
            ],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MeshLinkGeometry, MeshLinkSample, add_mesh_link};
    use crate::ResultsTree;

    fn sample_geometry(truncate: bool) -> MeshLinkGeometry {
        MeshLinkGeometry {
            connection_name: "Dam".into(),
            gate_name: "Gate #1".into(),
            node_pointer: 1,
            starting_station: 0.0,
            reference_station: 50.0,
            face_points: [vec![0, 1], vec![10, 11, 12]],
            face_point_stations: [vec![0.0, 100.0], vec![0.0, 50.0, 100.0]],
            cells: [vec![100], vec![200, 201]],
            segment_stations: vec![0.0, 50.0, 100.0],
            segment_cells: [vec![100, 100], vec![200, 201]],
            gate_cells: [vec![100], vec![201]],
            truncate_tailwater_cells_to_headwater: truncate,
        }
    }

    fn sample_row() -> MeshLinkSample {
        MeshLinkSample {
            gate: [0.0; 6],
            structure: [0.0; 5],
            weir: [0.0; 9],
            segment_flows: vec![0.0; 3],
            cells: [vec![650.0], vec![640.0, 641.0]],
            segment_stages: [vec![650.0; 3], vec![640.0; 3]],
        }
    }

    #[test]
    fn hecras66_tailwater_cells_truncation_preserves_ws_matrix_width() {
        let mut t66 = ResultsTree::default();
        add_mesh_link(&mut t66, &sample_geometry(true), &[sample_row()], [1, 1, 1]).unwrap();
        let tw_cells = t66
            .datasets
            .iter()
            .find(|d| {
                d.name.ends_with(
                    "Base Output/Unsteady Time Series/SA 2D Area Conn/Dam/Tailwater Cells",
                )
            })
            .unwrap();
        assert_eq!(tw_cells.shape, Some(vec![1]));
        let ws_tw = t66
            .datasets
            .iter()
            .find(|d| {
                d.name.ends_with(
                    "Base Output/Unsteady Time Series/SA 2D Area Conn/Dam/HW TW Cells/Water Surface TW Cells",
                )
            })
            .unwrap();
        assert_eq!(ws_tw.shape, Some(vec![1, 2]));

        let mut t70 = ResultsTree::default();
        add_mesh_link(
            &mut t70,
            &sample_geometry(false),
            &[sample_row()],
            [1, 1, 1],
        )
        .unwrap();
        let tw_cells_70 = t70
            .datasets
            .iter()
            .find(|d| {
                d.name.ends_with(
                    "Base Output/Unsteady Time Series/SA 2D Area Conn/Dam/Tailwater Cells",
                )
            })
            .unwrap();
        assert_eq!(tw_cells_70.shape, Some(vec![2]));
    }
}
