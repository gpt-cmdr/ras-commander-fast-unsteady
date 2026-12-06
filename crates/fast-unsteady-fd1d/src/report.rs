//! Conversion of an engine [`Output`] into the results writer's [`Values1d`].

use crate::engine::Output;
use crate::initial::IcSource;
use crate::model::Model;
use fast_unsteady_results::{DssBlocks, PRODUCER, Values1d, VolumeAccounting};

/// Time of an envelope extreme in days: the float32 running hour clock of its computation row
/// divided by 24 in float32 (the results time axis instead divides the double clock; the two
/// differ in the last bit for some steps).
fn envelope_days(out: &Output, row: usize) -> f32 {
    (out.row_hours[row] as f32) / 24.0
}

pub fn values<'a>(m: &'a Model, out: &'a Output, wall_s: f64) -> Values1d<'a> {
    let env = |e: &[(f32, f32, usize)]| -> Vec<(f32, f32, f32)> {
        e.iter()
            .map(|&(a, b, s)| (a, b, envelope_days(out, s)))
            .collect()
    };
    let vel = |e: &[(f32, f32, f32, usize)]| -> Vec<(f32, f32, f32, f32)> {
        e.iter()
            .map(|&(v, z, q, s)| (v, z, q, envelope_days(out, s)))
            .collect()
    };
    let ic = match m.ic.source {
        IcSource::NativeOracle if m.lateral_weir.is_some() => {
            "initial stages and flows from a native results HDF (test oracle)"
        }
        IcSource::NativeOracle => "initial stages from a native results HDF (test oracle)",
        IcSource::Computed => "steady backwater profile computed from the bundle",
        IcSource::RestartFile => "section state read from the native restart file",
    };
    let messages = format!(
        "{PRODUCER}\r\n\
         1D Unsteady Finite Difference Numerical Solution (fast-unsteady fd1d, {})\r\n\
         Number of cross sections: {}\r\n\
         Number of warm up time steps: {}\r\n\
         Computation steps: {}; linear solves: {}; non-converged steps: {}\r\n\
         Initial conditions: {ic}\r\n\
         Engine wall time (s): {wall_s:.6}\r\n",
        m.linear_solver(),
        m.net.nodes,
        out.warmup_steps,
        out.steps,
        out.solves,
        out.nonconverged_steps
    );
    Values1d {
        wse: &out.wse,
        flow: &out.flow,
        flow_volume: &out.flow_volume,
        flow_lateral: &out.flow_lateral,
        iterations: &out.iterations,
        iteration_error: &out.iteration_error,
        row_hours: &out.row_hours,
        base_rows: &out.base_rows,
        row_step_s: &out.row_step_s,
        start_wse: [&out.start_wse[0], &out.start_wse[1]],
        start_q: [&out.start_q[0], &out.start_q[1]],
        max_ws: env(&out.max_ws),
        min_ws: env(&out.min_ws),
        max_q: env(&out.max_q),
        min_q: env(&out.min_q),
        vch: &out.vch,
        vtot: &out.vtot,
        max_vel: vel(&out.max_vel),
        min_vel: vel(&out.min_vel),
        fd_max: &out.fd_max,
        fd_min: &out.fd_min,
        last_iteration: &out.last_iteration,
        max_iteration: &out.max_iteration,
        max_wsel_error: out.max_zerr,
        volume: volume_accounting(out),
        storage: m
            .storage
            .iter()
            .zip(&out.pools)
            .enumerate()
            .map(|(i, (pool, result))| fast_unsteady_results::StorageValues {
                name: &pool.name,
                has_inflow: !pool.inflows.is_empty(),
                base: &result.base,
                hydrograph: &result.hydrograph,
                profile: &result.profile,
                end_stage: std::array::from_fn(|index| result.end_stage[index].as_slice()),
                hydrograph_inflow: std::array::from_fn(|index| {
                    result.hydrograph_inflow[index].as_slice()
                }),
                dry_gate_out: m
                    .storage_weirs
                    .iter()
                    .filter(|w| w.pools.contains(&i))
                    .position(|w| w.gate().is_some() && w.pools[0] == i),
                connections: m
                    .storage_weirs
                    .iter()
                    .zip(&out.storage_connections)
                    .filter(|(w, _)| w.pools.contains(&i))
                    .map(|(w, samples)| fast_unsteady_results::PoolConnectionValues {
                        name: format!(" SC{}", w.name),
                        direct: w.is_direct().then(|| {
                            (
                                std::array::from_fn(|j| samples.samples[j].as_slice()),
                                w.pools[0] == i,
                            )
                        }),
                    })
                    .collect(),
                reach_connections: m
                    .net
                    .storage_attachments
                    .get(i)
                    .into_iter()
                    .flatten()
                    .zip(&result.reach_flows)
                    .map(|(&node, samples)| {
                        let [river, reach, station, _] = &m.xs[node];
                        fast_unsteady_results::ReachConnectionValues {
                            name: format!(" XS {river} {reach} {station}"),
                            samples: std::array::from_fn(|j| samples[j].as_slice()),
                        }
                    })
                    .collect(),
                last_iteration: out.pool_last_iteration[i],
                max_iteration: out.pool_max_iteration[i],
                lateral_connection: m
                    .lateral_weirs()
                    .find(|weir| weir.pool_index() == Some(i))
                    .map(|weir| format!(" LS {}", weir.name)),
                lateral_flow: std::array::from_fn(|index| result.lateral_flow[index].as_slice()),
                minimum: (result.minimum.0, envelope_days(out, result.minimum.1)),
                maximum: (result.maximum.0, envelope_days(out, result.maximum.1)),
            })
            .collect(),
        storage_connections: m
            .storage_weirs
            .iter()
            .zip(&out.storage_connections)
            .map(
                |(weir, result)| fast_unsteady_results::StorageConnectionValues {
                    name: &weir.name,
                    culvert: weir.culvert_output().map(|(name, _)| name),
                    samples: std::array::from_fn(|index| result.samples[index].as_slice()),
                    gate_name: weir.gate().map(|gate| gate.name.as_str()),
                    gate_samples: std::array::from_fn(|index| result.gate[index].as_slice()),
                    gate_total: std::array::from_fn(|index| result.gate_total[index].as_slice()),
                },
            )
            .collect(),
        lateral_weir: m.lateral_weir.as_ref().map(|w| {
            let mut series = w.result(&out.lateral_weirs[0]);
            series.rules =
                m.lateral_rules
                    .as_ref()
                    .map(|rules| fast_unsteady_results::RuleSeries {
                        descriptions: &rules.descriptions,
                        samples: &out.lateral_rule_samples,
                    });
            series
        }),
        additional_lateral_weirs: m
            .additional_lateral_weirs
            .iter()
            .zip(out.lateral_weirs.iter().skip(1))
            .map(|(weir, samples)| weir.result(samples))
            .collect(),
        pump: m
            .pump
            .as_ref()
            .map(|pump| fast_unsteady_results::PumpStationValues {
                name: &pump.station.name,
                group: &pump.station.group_name,
                inlet_pool: &m.storage[pump.pool].name,
                samples: std::array::from_fn(|i| out.pump[i].as_slice()),
            }),
        dss: Some(DssBlocks {
            hydro_pointers: &m.outputs.hydro_pointers,
            hydro_sections: &m.outputs.hydro_sections,
            hydro_stride: m.outputs.hydro_stride,
            hydro_wse: &out.hydro_wse,
            hydro_flow: &out.hydro_flow,
            hydro_volume: &out.hydro_volume,
            profile_stride: m.outputs.profile_stride,
            profile_wse: &out.profile_wse,
            profile_flow: &out.profile_flow,
        }),
        crossings: m
            .bridges
            .values()
            .zip(&out.crossings)
            .map(|(bridge, values)| fast_unsteady_results::CrossingSeries {
                schematic_node: bridge.schematic_node,
                label: &bridge.label,
                kind: bridge.kind,
                blocks: [&values[0], &values[1], &values[2]],
            })
            .collect(),
        inline: out
            .inline_output
            .iter()
            .zip(&m.inline_overflows)
            .map(|(out, s)| out.series(s))
            .collect(),
        warmup_steps: out.warmup_steps,
        restart_start: m.ic.source == crate::initial::IcSource::RestartFile,
        solution: "Unsteady Finished Successfully".into(),
        messages,
    }
}

/// The `Summary/Volume Accounting` attributes from the engine's volume totals and
/// float32-per-step boundary volumes summed in double.
///
/// Error and percent follow native term by term, with the terms this
/// engine refuses (groundwater inflows, other internal flows, 2D
/// areas) at their zero values, in the native order of additions:
/// `error = ((SA_end + end) - (SA_start + start)) - (((in + lat + gw + q2 + other) - out) + d2d)`
/// and `percent = |error / (lat + in + gw + q2 + v2d + start + s2d + sa)| * 100`, where `in` and
/// `out` are the boundary accumulators also written as reported fluxes.
/// The denominator includes positive drawdown from storage areas.
pub fn volume_accounting(out: &Output) -> VolumeAccounting {
    volume_accounting_with_storage(out, None)
}

/// Volume accounting with explicit level-pool starting and ending volumes (acre-ft).
pub fn volume_accounting_with_storage(
    out: &Output,
    storage_acre_ft: Option<[f64; 2]>,
) -> VolumeAccounting {
    // The finite-volume writer supplies its level-pool volumes in place of the FD storage areas.
    let (sa_start, sa_end) = storage_acre_ft.map_or((out.sa_start, out.sa_end), |[s, e]| (s, e));
    let start = out.volume_start;
    let end = out.volume_end;
    let (vin, vout) = (out.bc_in_af, out.bc_out_af + out.diversion_af);
    let lat = out.lateral_report_ft3 / 43560.0;
    let sa_hydro = out.sa_hydro_ft3 / 43560.0;
    let z = 0.0f64;
    let error = ((sa_end + end) - (sa_start + start))
        - ((((((vin + lat) + z) + z) + z - vout) + z) + sa_hydro);
    let denom = (((((lat + vin) + z) + z) + z + start) + z) + sa_hydro + out.sa_released_volume;
    let percent = if 0.0 < denom {
        (error / denom) * 100.0
    } else {
        0.0
    };
    VolumeAccounting {
        error: error as f32,
        error_percent: percent.abs() as f32,
        flux_in: (out.flux_in + lat + sa_hydro) as f32,
        flow_us_in: out.flux_in as f32,
        hydro_lat: lat as f32,
        flux_out: (out.flux_out + out.diversion_af) as f32,
        flow_ds_out: out.flux_out as f32,
        diversions: if out.diversion_af == 0.0 {
            -0.0
        } else {
            out.diversion_af as f32
        },
        volume_start: (start + sa_start) as f32,
        volume_end: (end + sa_end) as f32,
        hydro_sa: sa_hydro as f32,
        reach_start: start as f32,
        reach_end: end as f32,
        sa_start: sa_start as f32,
        sa_end: sa_end as f32,
        precipitation_excess: None,
    }
}

/// Volumes of the 2D flow areas coupled to this river, in acre-ft (float64), as native
/// the native routine sums them over its areas: starting and ending storage and the
/// external boundary inflow and outflow. Internal 1D–2D exchange is not a system flux.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoupledAreaVolumes {
    pub start: f64,
    pub end: f64,
    pub boundary_in: f64,
    pub boundary_out: f64,
}

/// System `Summary/Volume Accounting` error and percent for a river coupled to 2D areas.
///
/// Native forms the system balance in float64 from the 1D terms
/// (boundary accumulators, hydrograph inflows, reach and storage volumes) and the summed 2D
/// area volumes and external boundary fluxes. The 1D–2D exchange cancels, so it does not appear:
/// `error = (reach_end + ((a_end + SA_end) + 0)) - (reach_start + ((a_start + SA_start) + 0))
///   - (((((in + (lat + sa_hydro)) + gw) + other) + q2) - out) + (a_in - a_out))`
/// and `percent = |error / (in + (lat + sa_hydro) + gw + other + a_in + 0 + reach_start
/// + a_start + 0 + 0)| * 100`, with the refused terms at zero.
pub fn coupled_volume_error(out: &Output, areas: CoupledAreaVolumes) -> (f32, f32) {
    let z = 0.0f64;
    let acre_feet = |ft3: f64| ft3 / 43560.0;
    let (area_start, area_end) = (acre_feet(areas.start), acre_feet(areas.end));
    let area_in = acre_feet(areas.boundary_in);
    // Native accumulates each area's net external flux in cubic feet, then converts.
    let area_net = acre_feet((z + areas.boundary_in) - areas.boundary_out);
    let hydro = out.lateral_report_ft3 / 43560.0 + out.sa_hydro_ft3 / 43560.0;
    let (vin, vout) = (out.bc_in_af, out.bc_out_af + out.diversion_af);
    let ends = out.volume_end + ((area_end + out.sa_end) + z);
    let starts = out.volume_start + ((area_start + out.sa_start) + z);
    let net = (((((vin + hydro) + z) + z) + z) - vout) + area_net;
    let error = ((ends - starts) - (net + z)) + z;
    let denom =
        ((((((((vin + hydro) + z) + z) + area_in) + z) + out.volume_start) + area_start) + z) + z;
    let percent = if 0.0 < denom {
        (error / denom) * 100.0
    } else {
        0.0
    };
    (error as f32, percent.abs() as f32)
}
