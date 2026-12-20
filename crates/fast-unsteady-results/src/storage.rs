//! Storage-area and pool connection output blocks.

use crate::{BASE_SUMMARY, BASE_TS, ResultsTree, UNSTEADY, variable_unit};
use fast_unsteady_h5::build::*;

#[derive(Debug, Clone)]
pub struct StorageValues<'a> {
    pub name: &'a str,
    pub has_inflow: bool,
    pub base: &'a [[f32; 6]],
    pub hydrograph: &'a [[f32; 6]],
    pub profile: &'a [[f32; 6]],

    /// Read-only results for the final step state. The six-column pool rows keep
    /// the stage used in the final matrix assembly.
    pub end_stage: [&'a [f32]; 3],
    pub hydrograph_inflow: [&'a [f32]; 3],
    pub dry_gate_out: Option<usize>,
    pub connections: Vec<PoolConnectionValues<'a>>,
    pub reach_connections: Vec<ReachConnectionValues<'a>>,
    /// The lateral structures that empty into the pool, in geometry order.
    pub lateral_connections: Vec<ReachConnectionValues<'a>>,
    pub last_iteration: i32,
    pub max_iteration: i32,

    pub minimum: (f32, f32),
    pub maximum: (f32, f32),
}

#[derive(Debug, Clone)]
pub struct PoolConnectionValues<'a> {
    pub name: String,
    /// The direct transfer series and this pool's side of the connection.
    pub direct: Option<(ConnectionSamples<'a>, PoolSide)>,
}

/// Which end of a connection a pool is at, and so the sign its column gives the flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolSide {
    /// The geometry's upstream pool: the column holds the flow into it.
    Upstream,
    /// The geometry's upstream pool of a one-way connection: always an outflow.
    UpstreamOneWay,
    Downstream,
}

impl PoolSide {
    fn into_pool(self, q: f32) -> f32 {
        match self {
            Self::Upstream => -q,
            Self::UpstreamOneWay => -q.abs(),
            Self::Downstream => q,
        }
    }
}

/// The flow into a pool from a reach end or a lateral structure.
#[derive(Debug, Clone)]
pub struct ReachConnectionValues<'a> {
    pub name: String,
    pub samples: [&'a [f32]; 3],
}

type ConnectionSamples<'a> = [&'a [[f32; 6]]; 3];

#[derive(Debug, Clone)]
pub struct StorageConnectionValues<'a> {
    pub name: &'a str,
    pub samples: ConnectionSamples<'a>,
    pub culvert: Option<&'a str>,
    pub gate_name: Option<&'a str>,
    pub gate_samples: [&'a [[f32; 2]]; 3],
    pub gate_total: [&'a [f32]; 3],
}

#[derive(Debug, Clone)]
pub struct PumpStationValues<'a> {
    pub name: &'a str,
    pub group: &'a str,
    /// Empty for a pump that draws from a cross section.
    pub inlet_pool: &'a str,
    pub samples: [&'a [[f32; 5]]; 3],
    /// The station's operation-rule trace, when rules drive it.
    pub rules: Option<crate::RuleSeries<'a>>,
}

fn write_station(tree: &mut ResultsTree, group: &str, pump: &PumpStationValues<'_>, index: usize) {
    let samples = pump.samples[index];
    tree.datasets.push(f32_dataset(
        &format!("{group}/Pumping Stations/{}/Structure Variables", pump.name),
        &[samples.len() as u64, 5],
        samples.as_flattened(),
        vec![variable_unit(&[
            ("Flow", "cfs"),
            ("Stage HW", "ft"),
            ("Stage TW", "ft"),
            (pump.group, "cfs"),
            (pump.group, "Pumps on"),
        ])],
    ));
}

fn output_blocks() -> [String; 3] {
    let blocks = format!("{UNSTEADY}/Output/Output Blocks");
    [
        BASE_TS.to_owned(),
        format!("{blocks}/DSS Hydrograph Output/Unsteady Time Series"),
        format!("{blocks}/DSS Profile Output/Unsteady Time Series"),
    ]
}

pub(super) fn write(
    tree: &mut ResultsTree,
    pools: &[StorageValues<'_>],
    connections: &[StorageConnectionValues<'_>],
    pump: Option<&PumpStationValues<'_>>,
) {
    if pools.is_empty() {
        // A pump between cross sections has a station block without any storage area.
        if let Some(pump) = pump.filter(|pump| pump.inlet_pool.is_empty()) {
            for (index, group) in output_blocks().iter().enumerate() {
                write_station(tree, group, pump, index);
            }
        }
        return;
    }
    let n = pools.len() as u64;
    let summary = format!("{BASE_SUMMARY}/Storage Areas");
    for (name, data) in [
        ("Maximum Water Surface", true),
        ("Minimum Water Surface", false),
    ] {
        let extrema = |p: &StorageValues<'_>| if data { p.maximum } else { p.minimum };
        let values: Vec<f32> = pools
            .iter()
            .map(|p| extrema(p).0)
            .chain(pools.iter().map(|p| extrema(p).1))
            .collect();
        tree.datasets.push(f32_dataset(
            &format!("{summary}/{name}"),
            &[2, n],
            &values,
            vec![
                attr_str("Row 0:  WSEL", "ft"),
                attr_str("Row 1:  Time", "days"),
            ],
        ));
    }
    for (name, desc, values) in [
        (
            "Last Iteration",
            "Last SA to converge plus maximum iterations",
            pools.iter().map(|p| p.last_iteration).collect::<Vec<_>>(),
        ),
        (
            "Maximum Iteration",
            "Maximum iterations for the given SA",
            pools.iter().map(|p| p.max_iteration).collect(),
        ),
    ] {
        tree.datasets.push(i32_dataset(
            &format!("{summary}/{name}"),
            &[n],
            &values,
            vec![attr_str("Storage Area", desc)],
        ));
    }
    for (index, group) in output_blocks().iter().enumerate() {
        write_series(tree, group, pools, pump, index);
        if let Some(pump) = pump {
            write_station(tree, group, pump, index);
        }
        for c in connections {
            let data = c.samples[index];
            let path = format!("{group}/SA 2D Area Conn/{}", c.name);
            let mut units = vec![
                ("Total Flow", "cfs"),
                ("Stage HW", "ft"),
                ("Stage TW", "ft"),
                ("Weir Flow", "cfs"),
            ];
            if let Some(group_name) = c.culvert {
                units.push(("Total Culvert Flow", "cfs"));
                let group_flow: Vec<_> = data.iter().map(|row| row[5]).collect();
                tree.datasets.push(f32_dataset(
                    &format!("{path}/Culvert Groups/{group_name}"),
                    &[data.len() as u64, 1],
                    &group_flow,
                    vec![variable_unit(&[("Culvert Flow", "cfs")])],
                ));
            }
            let values: Vec<_> = if let Some(gate) = c.gate_name {
                let samples = c.gate_samples[index];
                tree.datasets.push(f32_dataset(
                    &format!("{path}/Gate Groups/{gate}"),
                    &[samples.len() as u64, 2],
                    samples.as_flattened(),
                    vec![variable_unit(&[
                        ("Gate Flow", "cfs"),
                        ("Gate Opening", "ft"),
                    ])],
                ));
                units.push(("Total Gate Flow", "cfs"));
                data.iter()
                    .zip(c.gate_total[index])
                    .flat_map(|(row, &total)| [row[0], row[1], row[2], row[3], total])
                    .collect()
            } else {
                data.iter()
                    .flat_map(|row| row[..units.len()].iter().copied())
                    .collect()
            };
            tree.datasets.push(f32_dataset(
                &format!("{path}/Structure Variables"),
                &[data.len() as u64, units.len() as u64],
                &values,
                vec![variable_unit(&units)],
            ));
        }
    }
}

fn samples<'a>(p: &StorageValues<'a>, index: usize) -> &'a [[f32; 6]] {
    [p.base, p.hydrograph, p.profile][index]
}

fn write_series<'a>(
    tree: &mut ResultsTree,
    group: &str,
    pools: &'a [StorageValues<'a>],
    pump: Option<&PumpStationValues<'a>>,
    index: usize,
) {
    let root = format!("{group}/Storage Areas");
    let rows = samples(&pools[0], index).len();
    for (name, col, label, units) in [
        ("Water Surface", 0, "Stage", "ft"),
        ("Flow", 1, "Flow", "cfs"),
    ] {
        let mut values = Vec::with_capacity(rows * pools.len());
        for i in 0..rows {
            values.extend(pools.iter().map(|p| {
                if col == 0 && !p.end_stage[index].is_empty() {
                    p.end_stage[index][i]
                } else {
                    samples(p, index)[i][col]
                }
            }));
        }
        tree.datasets.push(f32_dataset(
            &format!("{root}/{name}"),
            &[rows as u64, pools.len() as u64],
            &values,
            vec![attr_str(label, units)],
        ));
    }
    for p in pools {
        let output = format!("{root}/{}", p.name);
        let data = samples(p, index).as_flattened();
        tree.datasets.push(f32_dataset(
            &format!("{output}/Storage Area Variables"),
            &[rows as u64, 6],
            data,
            vec![variable_unit(&[
                ("Stage", "ft"),
                ("Net Inflow", "cfs"),
                ("Total Inflow", "cfs"),
                ("Total Outflow", "cfs"),
                ("Surface Area", "acre"),
                ("Volume", "acre-ft"),
            ])],
        ));
        let mut names = vec!["Precip"];
        names.extend(
            p.connections
                .iter()
                .map(|connection| connection.name.as_str()),
        );
        names.extend(
            p.reach_connections
                .iter()
                .map(|connection| connection.name.as_str()),
        );
        let pump = pump.filter(|pump| pump.inlet_pool == p.name);
        let pump_name = pump.map(|pump| format!(" PU{}", pump.name));
        let pump_col = pump_name.as_deref().map(|name| {
            names.push(name);
            names.len() - 1
        });
        let first_lateral = names.len();
        names.extend(
            p.lateral_connections
                .iter()
                .map(|connection| connection.name.as_str()),
        );
        if p.has_inflow {
            names.push("Lateral Inflow Hydrograph");
        }
        let groups = names.len();
        let mut station_flows = vec![0.0; rows * groups];
        if let Some((pump, col)) = pump.zip(pump_col) {
            for (row, sample) in station_flows
                .chunks_exact_mut(groups)
                .zip(pump.samples[index])
            {
                row[col] = sample[0];
            }
        }
        for (row, &flow) in station_flows
            .chunks_exact_mut(groups)
            .zip(p.hydrograph_inflow[index])
        {
            row[groups - 1] = flow;
        }
        if let Some(index) = p.dry_gate_out {
            for row in station_flows.chunks_exact_mut(groups) {
                row[index + 1] = -0.0;
            }
        }
        for (column, connection) in (1..).zip(&p.connections) {
            if let Some((samples, side)) = connection.direct {
                for (row, sample) in station_flows.chunks_exact_mut(groups).zip(samples[index]) {
                    row[column] = side.into_pool(sample[0]);
                }
            }
        }
        for (column, connection) in (1 + p.connections.len()..)
            .zip(&p.reach_connections)
            .chain((first_lateral..).zip(&p.lateral_connections))
        {
            for (row, &flow) in station_flows
                .chunks_exact_mut(groups)
                .zip(connection.samples[index])
            {
                row[column] = flow;
            }
        }
        tree.datasets.push(f32_dataset(
            &format!("{output}/Connections to Storage Area"),
            &[rows as u64, groups as u64],
            &station_flows,
            vec![attr_str_array("Connections", 64, &[groups as u64], &names)],
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::PoolSide::{Downstream, Upstream, UpstreamOneWay};

    #[test]
    fn each_side_of_a_connection_signs_its_inflow() {
        assert_eq!(
            (Upstream.into_pool(5.0), Upstream.into_pool(-5.0)),
            (-5.0, 5.0)
        );
        assert_eq!(
            (Downstream.into_pool(5.0), Downstream.into_pool(-5.0)),
            (5.0, -5.0)
        );
        // A one-way connection prints an outflow whatever the sign of its series.
        assert_eq!(
            UpstreamOneWay.into_pool(-5.0),
            UpstreamOneWay.into_pool(5.0)
        );
        assert_eq!(UpstreamOneWay.into_pool(5.0), -5.0);
    }
}
