//! Native-layout results for a single storage pool and its gated connection to a 2D area.

use super::BlockRows;
use crate::{BASE_SUMMARY, ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::Attr;
use fast_unsteady_h5::build::{
    attr_f32, attr_i32, attr_str, attr_str_array, f32_dataset, i32_dataset, string_dataset,
};

#[derive(Debug, Clone)]
pub struct PoolGeometry {
    pub pool_name: String,
    pub connection_name: String,
    pub gate_name: String,
    pub node_pointer: i32,
    pub reference_station: f32,
    pub breach_station: Option<f32>,
    pub tailwater_face_points: Vec<i32>,
    pub tailwater_face_point_stations: Vec<f32>,
    pub segment_stations: Vec<f32>,
    pub tailwater_cells: Vec<i32>,
    pub gate_cells: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct PoolSample {
    pub accepted_stage: f32,
    pub pool: [f32; 6],
    pub gate: [f32; 6],
    pub structure: [f32; 5],
    pub weir: [f32; 9],
    pub segment_flows: Vec<f32>,
    pub tailwater_cells: Vec<f32>,
    pub tailwater_points: Vec<f32>,
    pub breach: Option<[f32; 10]>,
    pub breach_started_at: Option<f64>,
}

/// Volumes in cubic feet. The connection transfer is internal to the model.
#[derive(Debug, Clone, Default)]
pub struct PoolVolume {
    pub storage_start: f64,
    pub storage_end: f64,
    pub external_inflow: f64,
    pub boundary_inflow: f64,
    pub boundary_outflow: f64,
    pub mesh_start: f64,
    pub mesh_end: f64,
    /// Report the start and end totals as the sum of the separately rounded storage and mesh
    /// volumes (DW) instead of one rounding of the system volume (SWE-ELM).
    pub sum_rounded_parts: bool,
}

#[derive(Debug)]
pub struct PoolResult {
    pub geometry: PoolGeometry,
    pub samples: Vec<PoolSample>,
    pub volume: PoolVolume,
    pub extremes: [[f32; 2]; 2],
}

/// Attributes of a connection's `Breaching Variables`: the breach station, the ten columns and,
/// once the breach has started, when it did (`started_at`, seconds after `start`).
pub(super) fn breaching_attributes(
    station: f32,
    started_at: Option<f64>,
    start: crate::time::Instant,
) -> Vec<Attr> {
    let mut attrs = vec![
        attr_f32("Centerline Breach", station),
        variable_unit(&[
            ("Stage HW", "ft"),
            ("Stage TW", "ft"),
            ("Bottom-Width", "ft"),
            ("Bottom-Elevation", "ft"),
            ("Left Side Slope", "feet/feet"),
            ("Right Side Slope", "feet/feet"),
            ("Breach Flow", "cfs"),
            ("Breach Velocity", "ft/s"),
            ("Breach Flow Area", "ft^2"),
            ("Top-Elevation", "ft"),
        ]),
    ];
    if let Some(seconds) = started_at {
        attrs.push(attr_f32(
            "Breach at Time (Days)",
            (seconds / 86_400.0) as f32,
        ));
        attrs.push(attr_str(
            "Breach at",
            &crate::time::stamp(start + seconds as i64),
        ));
    }
    attrs
}

/// Write ordinary storage and connection datasets on the three fixed-step output clocks.
pub fn add_pool_connection(
    tree: &mut ResultsTree,
    result: &PoolResult,
    blocks: &BlockRows,
    start: crate::time::Instant,
) -> Result<(), String> {
    let g = &result.geometry;
    let m = g.tailwater_cells.len();
    let n = m + 1;
    if m == 0
        || result.samples.is_empty()
        || g.segment_stations.len() != n
        || g.tailwater_face_points.len() != g.tailwater_face_point_stations.len()
        || !blocks.is_valid()
        || result.samples.iter().any(|s| {
            s.segment_flows.len() != n
                || s.tailwater_cells.len() != m
                || s.tailwater_points.len() != n
                || s.breach.is_some() != g.breach_station.is_some()
        })
    {
        return Err("inconsistent storage connection result dimensions".into());
    }
    for (index, &block) in blocks.blocks().iter().enumerate() {
        let root = format!("{UNSTEADY}/Output/Output Blocks/{block}/Unsteady Time Series");
        let conn = format!("{root}/SA 2D Area Conn/{}", g.connection_name);
        let pool = format!("{root}/Storage Areas");
        let area = format!("{pool}/{}", g.pool_name);
        let info = format!("{conn}/Geometric Info");
        let segments = format!("{conn}/HW TW Segments");
        let rows = blocks.select(index, &result.samples);
        tree.group(&conn, vec![attr_i32("Node Pointer", g.node_pointer)]);
        tree.group(
            &segments,
            vec![attr_str(
                "HW TW Segments",
                "Structure Segments Between any HW and/or TW Intersection",
            )],
        );
        for (name, values) in [
            (
                format!("{info}/Gates and Culverts/{}/Gate CL Cell TW", g.gate_name),
                &g.gate_cells,
            ),
            (
                format!("{info}/Tailwater Face Points"),
                &g.tailwater_face_points,
            ),
        ] {
            tree.datasets
                .push(i32_dataset(&name, &[values.len() as u64], values, vec![]));
        }
        for (name, values, attrs) in [
            (
                format!("{info}/Tailwater Face Points Stations"),
                &g.tailwater_face_point_stations,
                vec![],
            ),
            (
                format!("{segments}/HW TW Station"),
                &g.segment_stations,
                vec![attr_str(
                    "HW TW Station",
                    "Starting/Ending station for given segment",
                )],
            ),
        ] {
            tree.datasets
                .push(f32_dataset(&name, &[values.len() as u64], values, attrs));
        }
        let cells: Vec<_> = g
            .tailwater_cells
            .iter()
            .map(|id| format!("{id:>10}"))
            .collect();
        let mut cell_ids =
            string_dataset(&format!("{segments}/Tailwater Cells"), 10, &cells, false);
        cell_ids.attrs.push(attr_str(
            "Tailwater Cells",
            "The given Segment is inside of this Cell",
        ));
        tree.datasets.push(cell_ids);

        let scalar = |get: fn(&PoolSample) -> f32| rows.iter().map(|s| get(s)).collect::<Vec<_>>();
        let values = |get: fn(&PoolSample) -> &[f32]| {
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
            format!("{pool}/Water Surface"),
            1,
            scalar(|s| s.accepted_stage),
            vec![attr_str("Stage", "ft")],
        );
        add(
            format!("{pool}/Flow"),
            1,
            scalar(|s| s.pool[1]),
            vec![attr_str("Flow", "cfs")],
        );
        add(
            format!("{area}/Connections to Storage Area"),
            3,
            rows.iter()
                .flat_map(|s| [0.0, s.pool[3], s.pool[2]])
                .collect(),
            vec![attr_str_array(
                "Connections",
                64,
                &[3],
                &[
                    "Precip",
                    &format!(" LS{}", g.connection_name),
                    "Lateral Inflow Hydrograph",
                ],
            )],
        );
        add(
            format!("{area}/Storage Area Variables"),
            6,
            values(|s| &s.pool),
            vec![variable_unit(&[
                ("Stage", "ft"),
                ("Net Inflow", "cfs"),
                ("Total Inflow", "cfs"),
                ("Total Outflow", "cfs"),
                ("Surface Area", "acre"),
                ("Volume", "acre-ft"),
            ])],
        );
        add(
            format!("{conn}/Gate Groups/{}", g.gate_name),
            6,
            values(|s| &s.gate),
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
            values(|s| &s.structure),
            vec![
                attr_f32("Starting Weir Sta", g.segment_stations[0]),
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
            values(|s| &s.weir),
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
        if let Some(station) = g.breach_station {
            let started_at = result.samples.last().and_then(|s| s.breach_started_at);
            add(
                format!("{conn}/Breaching Variables"),
                10,
                rows.iter().flat_map(|s| s.breach.unwrap()).collect(),
                breaching_attributes(station, started_at, start),
            );
        }
        add(
            format!("{conn}/HW TW Cells/Water Surface TW Cells"),
            m,
            values(|s| &s.tailwater_cells),
            vec![],
        );
        add(
            format!("{segments}/Flow"),
            n,
            values(|s| &s.segment_flows),
            vec![
                attr_str("Flow", "Flow Across the given Segment for the Time Step"),
                attr_str("Units", "cfs"),
            ],
        );
        add(
            format!("{segments}/Water Surface HW"),
            n,
            rows.iter()
                .flat_map(|s| std::iter::repeat_n(s.structure[2], n))
                .collect(),
            vec![
                attr_str("Units", "ft"),
                attr_str(
                    "Water Surface HW",
                    "WSEL on HW side for given Station Location and Time Step",
                ),
            ],
        );
        add(
            format!("{segments}/Water Surface TW"),
            n,
            values(|s| &s.tailwater_points),
            vec![
                attr_str("Units", "ft"),
                attr_str(
                    "Water Surface TW",
                    "WSEL on TW side for given Station Location and Time Step",
                ),
            ],
        );
    }
    let path = format!("{BASE_SUMMARY}/Storage Areas");
    for (index, kind) in ["Maximum", "Minimum"].into_iter().enumerate() {
        tree.datasets.push(f32_dataset(
            &format!("{path}/{kind} Water Surface"),
            &[2, 1],
            &result.extremes[index],
            vec![
                attr_str("Row 0:  WSEL", "ft"),
                attr_str("Row 1:  Time", "days"),
            ],
        ));
    }
    for (name, label) in [
        (
            "Last Iteration",
            "Last SA to converge plus maximum iterations",
        ),
        ("Maximum Iteration", "Maximum iterations for the given SA"),
    ] {
        tree.datasets.push(i32_dataset(
            &format!("{path}/{name}"),
            &[1],
            &[0],
            vec![attr_str("Storage Area", label)],
        ));
    }
    Ok(())
}
