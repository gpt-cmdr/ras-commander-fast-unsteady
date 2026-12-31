//! Native-layout results for a gated weir connection between two 2D areas.

use super::BlockRows;
use crate::{BASE_SUMMARY, ResultsTree, UNSTEADY, VolumeAccounting, variable_unit};
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, f32_dataset, i32_dataset, string_dataset,
};

#[derive(Debug, Clone)]
pub struct MeshLinkGeometry {
    pub connection_name: String,
    /// The connection's gate group, empty for a connection without gates: then no gate
    /// datasets are written, and `Structure Variables` only with a finite `reference_station`
    /// (see `add_connection`).
    pub gate_name: String,
    /// The connection's culvert groups, if any: each group's name and the headwater and
    /// tailwater cell of each of its barrels.
    pub culvert: Option<Vec<(String, [Vec<i32>; 2])>>,
    /// The 6.6 same-mesh rows end at the two stages. Later rows add two velocities.
    pub culvert_velocities: bool,
    pub equation_weir: bool,
    /// The connection has an outlet rating curve beside its gate group: `Structure Variables`
    /// then ends with its flow.
    pub outlet_curve: bool,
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
    /// HEC-RAS 6.6 reuses the `Headwater Cells` dataspace when creating
    /// `Tailwater Cells`, writing only the first `cells[0].len()` tailwater cells in that 1D
    /// dataset while keeping all tailwater cells in `HW TW Cells/Water Surface TW Cells`.
    pub truncate_tailwater_cells_to_headwater: bool,
    /// Station of the connection's breach. Set, the connection writes `Breaching Variables`,
    /// also while the breach has not started.
    pub breach_station: Option<f32>,
}

/// One row of a connection's `Breaching Variables`, in column order.
#[derive(Debug, Clone, Copy)]
pub struct BreachRow {
    pub values: [f32; 10],
    /// When the breach started, seconds after the simulation start.
    pub started_at: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MeshLinkSample {
    pub breach: Option<BreachRow>,
    pub gate: [f32; 6],
    /// One `Culvert Groups` row per culvert group of the geometry, in its order.
    pub culvert: Option<Vec<[f32; 5]>>,
    /// Total and weir flow, head-water and tail-water stage, gate (or culvert) flow and outlet
    /// rating curve flow. A connection writes as many of them as it has columns.
    pub structure: [f32; 6],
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
    let mut attrs = vec![
        attr_str("Vol Accounting", "Volume Accounting in Acre Feet"),
        attr_f32("Vol Accounting Starting Volume", volume.volume_start),
        attr_f32("Vol Accounting Ending Volume", volume.volume_end),
        attr_f32("Vol Accounting External Inflow", external_in),
        attr_f32("Vol Accounting External Outflow", external_out),
        attr_f32("Vol Accounting Internal Inflow", internal_in),
        attr_f32("Vol Accounting Internal Outflow", internal_out),
        attr_f32(
            "Vol Acct. Inflow from Net Precip",
            volume.precipitation_excess.map_or(0.0, |v| v[0]),
        ),
        attr_f32("Vol Accounting Error", volume.error),
        attr_f32("Vol Accounting Error Percentage", volume.error_percent),
    ];
    if let Some([_, inches]) = volume.precipitation_excess {
        attrs.push(attr_f32("Cum Net Precip Inches", inches));
    }
    tree.group(&format!("{BASE_SUMMARY}/2D Flow Areas/{area}"), attrs);
}

/// Write the connection datasets on the three fixed-step output clocks. `start` is the
/// simulation start.
pub fn add_mesh_link(
    tree: &mut ResultsTree,
    geometry: &MeshLinkGeometry,
    samples: &[MeshLinkSample],
    blocks: &BlockRows,
    start: crate::time::Instant,
) -> Result<(), String> {
    let name = &geometry.connection_name;
    add_connection(
        tree,
        geometry,
        samples,
        blocks,
        [
            format!("SA 2D Area Conn/{name}"),
            format!("SA 2D Area Conn/{name}"),
        ],
        true,
        start,
    )
}

/// Write a same-mesh SA/2D connection (design C): the two-mesh layout without `Weir
/// Variables`, under `2D Flow Areas/<area>/2D Hyd Conn/<name>` in the base block and
/// `SA 2D Area Conn/<area> <name>` in the DSS blocks. The base-block group is also hard-linked
/// as `SA 2D Area Conn/<area> <name>`: one object under two names, as native writes it
/// (BaldEagle N1, p03 and p06 natives, HEC-RAS 7.0.2).
pub fn add_same_mesh_connection(
    tree: &mut ResultsTree,
    area: &str,
    geometry: &MeshLinkGeometry,
    samples: &[MeshLinkSample],
    blocks: &BlockRows,
    start: crate::time::Instant,
) -> Result<(), String> {
    let name = &geometry.connection_name;
    let own = format!("2D Flow Areas/{area}/2D Hyd Conn/{name}");
    let alias = format!("SA 2D Area Conn/{area} {name}");
    add_connection(
        tree,
        geometry,
        samples,
        blocks,
        [own.clone(), alias.clone()],
        geometry.equation_weir,
        start,
    )?;
    let base = format!("{UNSTEADY}/Output/Output Blocks/Base Output/Unsteady Time Series");
    let parent = format!("{base}/SA 2D Area Conn");
    if !tree.groups.iter().any(|(path, _)| *path == parent) {
        tree.groups.push((parent, Vec::new()));
    }
    tree.hard_links
        .push((format!("{base}/{alias}"), format!("{base}/{own}")));
    Ok(())
}

/// `paths` are the connection group below the base and the DSS time-series roots.
fn add_connection(
    tree: &mut ResultsTree,
    geometry: &MeshLinkGeometry,
    samples: &[MeshLinkSample],
    blocks: &BlockRows,
    paths: [String; 2],
    weir_variables: bool,
    start: crate::time::Instant,
) -> Result<(), String> {
    let g = geometry;
    let n = g.segment_stations.len();
    if n < 2
        || samples.is_empty()
        || !blocks.is_valid()
        || !blocks.fits(samples.len())
        || g.segment_cells.iter().any(|cells| cells.len() + 1 != n)
        || (0..2).any(|k| g.face_points[k].len() != g.face_point_stations[k].len())
        || samples.iter().any(|s| {
            s.segment_flows.len() != n
                || s.culvert.as_ref().map(Vec::len) != g.culvert.as_ref().map(Vec::len)
                || s.breach.is_some() != g.breach_station.is_some()
                || s.segment_stages.iter().any(|v| v.len() != n)
                || (0..2).any(|k| s.cells[k].len() != g.cells[k].len())
        })
    {
        return Err(format!(
            "{}: inconsistent connection result dimensions",
            g.connection_name
        ));
    }
    // Native writes no gate datasets for a connection without gates (BaldEagle N1). Its
    // `Structure Variables` then has four columns, with stages reported at the low point of the
    // weir profile (`reference_station`); without that station the dataset is omitted and the
    // CLI reports the omission.
    let gated = !g.gate_name.is_empty();
    let sides = ["Headwater", "Tailwater"];
    for (index, &block) in blocks.blocks().iter().enumerate() {
        let root = format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series");
        let conn = format!("{root}/{}", paths[usize::from(block != "Base Output")]);
        let info = format!("{conn}/Geometric Info");
        let segments = format!("{conn}/HW TW Segments");
        let rows = blocks.select(index, samples);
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
            let gate_cells = gated.then(|| {
                (
                    format!(
                        "{info}/Gates and Culverts/{}/Gate CL Cell {tag}",
                        g.gate_name
                    ),
                    g.gate_cells[k].as_slice(),
                )
            });
            let culvert_cells = g.culvert.iter().flatten().map(|(name, cells)| {
                (
                    format!("{info}/Gates and Culverts/{name}/Culvert CL Cell {tag}"),
                    cells[k].as_slice(),
                )
            });
            for (name, values) in gate_cells.into_iter().chain(culvert_cells).chain([
                (
                    format!("{info}/{side} Face Points"),
                    g.face_points[k].as_slice(),
                ),
                (format!("{conn}/{side} Cells"), reported_cells),
            ]) {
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
                &[(data.len() / width.max(1)) as u64, width as u64],
                &data,
                attrs,
            ));
        };
        // The segment series of a block that writes them as one row of zeros.
        let zero_segments = blocks.zero_segment_row(index);
        let segment_values = |get: &dyn Fn(&MeshLinkSample) -> &[f32]| {
            if zero_segments {
                vec![0.0; n]
            } else {
                values(get)
            }
        };
        if gated {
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
        }
        for (group, (name, _)) in g.culvert.iter().flatten().enumerate() {
            let columns = [
                ("Culvert Flow", "cfs"),
                ("Stage HW", "ft"),
                ("Stage TW", "ft"),
                ("Velocity HW", "ft/s"),
                ("Velocity TW", "ft/s"),
            ];
            let width = if g.culvert_velocities { 5 } else { 3 };
            add(
                format!("{conn}/Culvert Groups/{name}"),
                width,
                values(&|s| {
                    s.culvert
                        .as_ref()
                        .map_or(&[][..], |rows| &rows[group][..width])
                }),
                vec![variable_unit(&columns[..width])],
            );
        }
        if gated || g.culvert.is_some() || g.equation_weir || g.reference_station.is_finite() {
            let mut structure_columns = vec![
                ("Total Flow", "cfs"),
                ("Weir Flow", "cfs"),
                ("Stage HW", "ft"),
                ("Stage TW", "ft"),
            ];
            if gated {
                structure_columns.push(("Total Gate Flow", "cfs"));
            } else if g.culvert.is_some() {
                structure_columns.push(("Total Culvert Flow", "cfs"));
            }
            // HEC-RAS 7.0.2 on a gated connection with a curve: the sixth column, after the gate flow.
            if g.outlet_curve {
                structure_columns.push(("Rating Curve Flow", "cfs"));
            }
            let width = structure_columns.len();
            add(
                format!("{conn}/Structure Variables"),
                width,
                values(&|s| &s.structure[..width]),
                vec![
                    attr_f32("Starting Weir Sta", g.starting_station),
                    attr_f32("Weir Sta for WS HW", g.reference_station),
                    attr_f32("Weir Sta for WS TW", g.reference_station),
                    variable_unit(&structure_columns),
                ],
            );
        }
        if weir_variables {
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
        }
        if let Some(station) = g.breach_station {
            let started_at = samples
                .last()
                .and_then(|s| s.breach)
                .and_then(|breach| breach.started_at);
            add(
                format!("{conn}/Breaching Variables"),
                10,
                values(&|s| {
                    s.breach
                        .as_ref()
                        .map_or(&[][..], |breach| &breach.values[..])
                }),
                super::connection::breaching_attributes(station, started_at, start),
            );
        }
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
                segment_values(&|s| &s.segment_stages[k]),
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
            segment_values(&|s| &s.segment_flows),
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
    use super::{BlockRows, MeshLinkGeometry, MeshLinkSample, add_mesh_link};
    use crate::ResultsTree;

    fn sample_geometry(truncate: bool) -> MeshLinkGeometry {
        MeshLinkGeometry {
            connection_name: "Dam".into(),
            gate_name: "Gate #1".into(),
            culvert: None,
            culvert_velocities: true,
            equation_weir: false,
            outlet_curve: false,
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
            breach_station: None,
        }
    }

    fn sample_row() -> MeshLinkSample {
        MeshLinkSample {
            breach: None,
            gate: [0.0; 6],
            culvert: None,
            structure: [0.0; 6],
            weir: [0.0; 9],
            segment_flows: vec![0.0; 3],
            cells: [vec![650.0], vec![640.0, 641.0]],
            segment_stages: [vec![650.0; 3], vec![640.0; 3]],
        }
    }

    #[test]
    fn hecras66_tailwater_cells_truncation_preserves_ws_matrix_width() {
        let mut t66 = ResultsTree::default();
        add_mesh_link(
            &mut t66,
            &sample_geometry(true),
            &[sample_row()],
            &BlockRows::Stride([1, 1, 1]),
            0,
        )
        .unwrap();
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
            &BlockRows::Stride([1, 1, 1]),
            0,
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

/// The layout of a connection without gates and the gated layouts it
/// must leave unchanged.
#[cfg(test)]
mod same_mesh_layout_tests {
    use super::{
        BlockRows, BreachRow, MeshLinkGeometry, MeshLinkSample, add_mesh_link,
        add_same_mesh_connection,
    };
    use crate::ResultsTree;

    const BASE: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
    const ONE: &BlockRows = &BlockRows::Stride([1, 1, 1]);

    fn geometry(gate_name: &str) -> MeshLinkGeometry {
        MeshLinkGeometry {
            connection_name: "Dam".into(),
            gate_name: gate_name.into(),
            culvert: None,
            culvert_velocities: true,
            equation_weir: false,
            outlet_curve: false,
            node_pointer: 1,
            starting_station: 0.0,
            reference_station: 50.0,
            face_points: [vec![0, 1, 2], vec![0, 1, 2]],
            face_point_stations: [vec![0.0, 50.0, 100.0], vec![0.0, 50.0, 100.0]],
            cells: [vec![100, 101], vec![200, 201]],
            segment_stations: vec![0.0, 50.0, 100.0],
            segment_cells: [vec![100, 101], vec![200, 201]],
            gate_cells: if gate_name.is_empty() {
                [vec![], vec![]]
            } else {
                [vec![100], vec![201]]
            },
            truncate_tailwater_cells_to_headwater: false,
            breach_station: None,
        }
    }

    fn row() -> MeshLinkSample {
        MeshLinkSample {
            breach: None,
            gate: [1.0; 6],
            culvert: None,
            structure: [2.0; 6],
            weir: [3.0; 9],
            segment_flows: vec![4.0; 3],
            cells: [vec![650.0, 651.0], vec![640.0, 641.0]],
            segment_stages: [vec![650.0; 3], vec![640.0; 3]],
        }
    }

    /// Dataset names under `root` in write order, with `root/` removed, and their shapes.
    fn under(tree: &ResultsTree, root: &str) -> Vec<(String, Vec<u64>)> {
        tree.datasets
            .iter()
            .filter_map(|d| {
                let rest = d.name.strip_prefix(&format!("{root}/"))?;
                Some((rest.to_owned(), d.shape.clone().unwrap_or_default()))
            })
            .collect()
    }

    fn same_mesh(gate_name: &str) -> ResultsTree {
        let mut tree = ResultsTree::default();
        add_same_mesh_connection(&mut tree, "Area", &geometry(gate_name), &[row()], ONE, 0)
            .unwrap();
        tree
    }

    #[test]
    fn same_mesh_culverts_write_flow_and_stages_with_velocities_only_in_70() {
        for (velocities, width) in [(false, 3), (true, 5)] {
            let mut link = geometry("");
            link.culvert = Some(vec![("Pipes".into(), [vec![100], vec![201]])]);
            link.culvert_velocities = velocities;
            let mut sample = row();
            let group = [11.0_f32, 12.0, 13.0, 14.0, 15.0];
            sample.culvert = Some(vec![group]);
            let mut tree = ResultsTree::default();
            add_same_mesh_connection(&mut tree, "Area", &link, &[sample], ONE, 0).unwrap();
            let written: Vec<_> = tree
                .datasets
                .iter()
                .filter(|d| d.name.ends_with("/Culvert Groups/Pipes"))
                .collect();
            assert_eq!(written.len(), 3);
            for dataset in written {
                assert_eq!(dataset.shape.as_deref(), Some(&[1, width as u64][..]));
                let expected: Vec<_> = group[..width]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                assert_eq!(dataset.data, expected);
            }
        }
    }

    /// Derived BaldEagle p03, p04 and p18 (HEC-RAS 7.0.2): an armed breach writes ten columns on
    /// every block, with the two time attributes only once it has started.
    #[test]
    fn an_armed_breach_writes_its_variables_and_the_start_time_once_it_starts() {
        let mut armed = geometry("Gate #1");
        armed.breach_station = Some(50.0);
        let written = |started_at| {
            let mut sample = row();
            sample.breach = Some(BreachRow {
                values: [5.0; 10],
                started_at,
            });
            let mut tree = ResultsTree::default();
            add_mesh_link(&mut tree, &armed, &[sample], ONE, 0).unwrap();
            let found: Vec<_> = tree
                .datasets
                .iter()
                .filter(|d| d.name.ends_with("SA 2D Area Conn/Dam/Breaching Variables"))
                .map(|d| {
                    let names: Vec<String> = d.attrs.iter().map(|a| a.name.clone()).collect();
                    (d.shape.clone(), names)
                })
                .collect();
            assert_eq!(found.len(), 3, "base, hydrograph and profile blocks");
            assert!(found.iter().all(|block| *block == found[0]));
            assert_eq!(found[0].0, Some(vec![1, 10]));
            found[0].1.clone()
        };
        assert_eq!(written(None), ["Centerline Breach", "Variable_Unit"]);
        assert_eq!(
            written(Some(3600.0))[2..],
            ["Breach at Time (Days)", "Breach at"]
        );
        // A sample without the row does not fit an armed connection.
        let mut tree = ResultsTree::default();
        assert!(add_mesh_link(&mut tree, &armed, &[row()], ONE, 0).is_err());
    }

    fn names(list: &[(String, Vec<u64>)]) -> Vec<&str> {
        list.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// The gated layout (BaldEagle p03, and every two-mesh link) in write order.
    fn gated_layout(weir_variables: bool) -> Vec<(&'static str, Vec<u64>)> {
        let mut out = vec![
            (
                "Geometric Info/Gates and Culverts/Gate #1/Gate CL Cell HW",
                vec![1],
            ),
            ("Geometric Info/Headwater Face Points", vec![3]),
            ("Headwater Cells", vec![2]),
            ("Geometric Info/Headwater Face Points Stations", vec![3]),
            ("HW TW Segments/Headwater Cells", vec![2]),
            (
                "Geometric Info/Gates and Culverts/Gate #1/Gate CL Cell TW",
                vec![1],
            ),
            ("Geometric Info/Tailwater Face Points", vec![3]),
            ("Tailwater Cells", vec![2]),
            ("Geometric Info/Tailwater Face Points Stations", vec![3]),
            ("HW TW Segments/Tailwater Cells", vec![2]),
            ("HW TW Segments/HW TW Station", vec![3]),
            ("Gate Groups/Gate #1", vec![1, 6]),
            ("Structure Variables", vec![1, 5]),
        ];
        if weir_variables {
            out.push(("Weir Variables", vec![1, 9]));
        }
        out.extend([
            ("HW TW Cells/Water Surface HW Cells", vec![1, 2]),
            ("HW TW Segments/Water Surface HW", vec![1, 3]),
            ("HW TW Cells/Water Surface TW Cells", vec![1, 2]),
            ("HW TW Segments/Water Surface TW", vec![1, 3]),
            ("HW TW Segments/Flow", vec![1, 3]),
        ]);
        out
    }

    fn owned(list: Vec<(&'static str, Vec<u64>)>) -> Vec<(String, Vec<u64>)> {
        list.into_iter().map(|(n, s)| (n.to_owned(), s)).collect()
    }

    #[test]
    fn gated_same_mesh_layout_is_unchanged() {
        let tree = same_mesh("Gate #1");
        let conn = format!("{BASE}/2D Flow Areas/Area/2D Hyd Conn/Dam");
        assert_eq!(under(&tree, &conn), owned(gated_layout(false)));
        let structure = tree
            .datasets
            .iter()
            .find(|d| d.name == format!("{conn}/Structure Variables"))
            .unwrap();
        assert_eq!(structure.data.len(), 5 * 4);
    }

    #[test]
    fn two_mesh_layout_is_unchanged() {
        let mut tree = ResultsTree::default();
        add_mesh_link(&mut tree, &geometry("Gate #1"), &[row()], ONE, 0).unwrap();
        let conn = format!("{BASE}/SA 2D Area Conn/Dam");
        assert_eq!(under(&tree, &conn), owned(gated_layout(true)));
    }

    /// BaldEagle N1 (Sayers Dam without its gate group): native writes no `Gates and Culverts`
    /// and no `Gate Groups`. `Structure Variables` has the four weir columns and the station
    /// attributes at the reference station; without a reference station it is left out.
    #[test]
    fn connection_without_gates_writes_no_gate_datasets() {
        let tree = same_mesh("");
        for d in &tree.datasets {
            assert!(
                !d.name.split('/').any(str::is_empty),
                "empty path component in {:?}",
                d.name
            );
            for word in ["Gates and Culverts", "Gate Groups"] {
                assert!(!d.name.contains(word), "{word} written: {}", d.name);
            }
        }
        let conn = format!("{BASE}/2D Flow Areas/Area/2D Hyd Conn/Dam");
        let expected: Vec<_> = gated_layout(false)
            .into_iter()
            .filter(|(n, _)| !n.contains("Gates and Culverts") && !n.starts_with("Gate Groups"))
            .map(|(n, shape)| {
                let shape = if n == "Structure Variables" {
                    vec![1, 4]
                } else {
                    shape
                };
                (n.to_owned(), shape)
            })
            .collect();
        assert_eq!(under(&tree, &conn), expected);
        let structure = tree
            .datasets
            .iter()
            .find(|d| d.name == format!("{conn}/Structure Variables"))
            .unwrap();
        assert_eq!(structure.data.len(), 4 * 4);
        // The DSS blocks follow the base block.
        let expected_names: Vec<&str> = expected.iter().map(|(n, _)| n.as_str()).collect();
        for block in ["DSS Hydrograph Output", "DSS Profile Output"] {
            let root = format!(
                "Results/Unsteady/Output/Output Blocks/{block}/Unsteady Time Series/SA 2D Area Conn/Area Dam"
            );
            assert_eq!(names(&under(&tree, &root)), expected_names, "{block}");
        }

        // No reference station: the dataset is left out.
        let mut unplaced = geometry("");
        unplaced.reference_station = f32::NAN;
        let mut tree = ResultsTree::default();
        add_same_mesh_connection(&mut tree, "Area", &unplaced, &[row()], ONE, 0).unwrap();
        assert!(
            !tree
                .datasets
                .iter()
                .any(|d| d.name.contains("Structure Variables"))
        );
    }

    /// BaldEagle N1, p03 and p06 natives: in the base block, `SA 2D Area Conn/<area> <name>`
    /// and `2D Flow Areas/<area>/2D Hyd Conn/<name>` are one group (reference count 2). The
    /// DSS blocks hold only `SA 2D Area Conn/<area> <name>`. compare.py does not report a
    /// missing link, so this writes the file and reads it back.
    #[test]
    fn same_mesh_base_group_is_one_object_under_both_names() {
        let own = format!("{BASE}/2D Flow Areas/Area/2D Hyd Conn/Dam");
        let alias = format!("{BASE}/SA 2D Area Conn/Area Dam");
        for gate in ["Gate #1", ""] {
            let tree = same_mesh(gate);
            assert_eq!(
                tree.hard_links,
                vec![(alias.clone(), own.clone())],
                "{gate:?}"
            );
            assert!(!tree.datasets.iter().any(|d| d.name.starts_with(&alias)));
            let mut image = fast_unsteady_h5::File::default();
            tree.apply(&mut image);
            let path = std::env::temp_dir().join(format!(
                "fun-s1-same-mesh-link-{}-{}.hdf",
                std::process::id(),
                gate.is_empty()
            ));
            std::fs::write(&path, fast_unsteady_h5::writer::encode(&image)).unwrap();
            let read = fast_unsteady_h5::image::read_image(&path);
            std::fs::remove_file(&path).unwrap();
            let read = read.unwrap();
            // The reader records each object once; a second path to it comes back as a link.
            let pair = |(a, b): &(String, String)| {
                (a == &alias && b == &own) || (a == &own && b == &alias)
            };
            assert_eq!(
                read.hard_links.iter().filter(|l| pair(l)).count(),
                1,
                "{gate:?}"
            );
            assert_eq!(read.hard_links.len(), 1, "{gate:?}");
            for block in ["DSS Hydrograph Output", "DSS Profile Output"] {
                let dss = format!(
                    "Results/Unsteady/Output/Output Blocks/{block}/Unsteady Time Series/SA 2D Area Conn/Area Dam"
                );
                assert!(
                    read.datasets.iter().any(|d| d.name.starts_with(&dss)),
                    "{block}"
                );
            }
        }
    }

    /// A two-mesh link writes its base group once, under `SA 2D Area Conn` only.
    #[test]
    fn two_mesh_link_adds_no_hard_link() {
        let mut tree = ResultsTree::default();
        add_mesh_link(&mut tree, &geometry("Gate #1"), &[row()], ONE, 0).unwrap();
        assert!(tree.hard_links.is_empty());
    }
}
