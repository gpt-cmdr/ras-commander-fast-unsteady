//! Conversion of an engine [`Output`] into the results writer's [`Values1d`].

use crate::core_switches::CoreSwitches;
use crate::engine::Output;
use crate::initial::IcSource;
use crate::model::Model;
use fast_unsteady_results::{BreachStart, DssBlocks, PRODUCER, Values1d, VolumeAccounting};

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
    let breach_start = |lateral: usize| {
        let seconds = out.lateral_breach_starts.get(lateral).copied().flatten()?;
        Some(BreachStart::new(m.sim_start, seconds))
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
        node_names: &m.outputs.node_names,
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
                            use fast_unsteady_results::PoolSide;
                            let side = match (w.pools[0] == i, w.reports_reverse_flow()) {
                                (false, _) => PoolSide::Downstream,
                                (true, false) => PoolSide::UpstreamOneWay,
                                (true, true) => PoolSide::Upstream,
                            };
                            (std::array::from_fn(|j| samples.samples[j].as_slice()), side)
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
                    .map(|(end, samples)| {
                        let [river, reach, station, _] = &m.xs[end.node];
                        fast_unsteady_results::ReachConnectionValues {
                            name: format!(" XS {river} {reach} {station}"),
                            samples: std::array::from_fn(|j| samples[j].as_slice()),
                        }
                    })
                    .collect(),
                last_iteration: out.pool_last_iteration[i],
                max_iteration: out.pool_max_iteration[i],
                lateral_connections: m
                    .lateral_weirs()
                    .filter(|weir| weir.pool_index() == Some(i))
                    .zip(&result.lateral_flows)
                    .map(
                        |(weir, samples)| fast_unsteady_results::ReachConnectionValues {
                            name: format!(" LS {}", weir.name),
                            samples: std::array::from_fn(|j| samples[j].as_slice()),
                        },
                    )
                    .collect(),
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
            series.breach_start = breach_start(0);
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
            .zip(out.lateral_weirs.iter().enumerate().skip(1))
            .map(|(weir, (index, samples))| {
                let mut series = weir.result(samples);
                series.breach_start = breach_start(index);
                series
            })
            .collect(),
        pump: m
            .pump
            .as_ref()
            .map(|pump| fast_unsteady_results::PumpStationValues {
                name: &pump.station.name,
                group: &pump.station.group_name,
                inlet_pool: match pump.source {
                    crate::structure_pump::Source::Pool { pool, .. } => &m.storage[pool].name,
                    crate::structure_pump::Source::Section(_) => "",
                },
                samples: std::array::from_fn(|i| out.pump[i].as_slice()),
                rules: m
                    .pump_rules
                    .as_ref()
                    .map(|rules| fast_unsteady_results::RuleSeries {
                        descriptions: &rules.descriptions,
                        samples: &out.pump_rule_samples,
                    }),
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
            .map(|(out, s)| out.series(s, m.sim_start))
            .collect(),
        warmup_steps: out.warmup_steps,
        restart_start: m.ic.source == crate::initial::IcSource::RestartFile,
        solution: "Unsteady Finished Successfully".into(),
        messages,
    }
}

/// `x` when it is positive, else +0.0 (also for -0.0 and NaN).
fn positive(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// `FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER`. The command line refuses a value the switch does
/// not accept before anything runs; here such a value leaves the default order.
fn term_order_from_env() -> bool {
    CoreSwitches::from_env().is_ok_and(|switches| switches.volume_error_term_order)
}

/// The `Summary/Volume Accounting` attributes from the engine's volume totals and
/// float32-per-step boundary volumes summed in double.
///
/// The two system totals are split by sign. Lateral and storage-area hydrographs are netted
/// into one signed volume first. A boundary or netted volume counts toward flux in when it
/// adds water to the system and toward flux out when it takes water away; diversions count
/// toward flux out. A withdrawing lateral therefore counts as flux out and a reversed outlet
/// as flux in (checked against a stored HEC-RAS 7.0.2 result with a reversed outlet).
///
/// The error is the gain in stored water, in the reaches and storage areas, that the net
/// volume entering the system does not account for. The percent is its size relative to the
/// water there was to account for: what was stored at the start, what flowed in, and any
/// storage-area drawdown. Flows this engine refuses contribute nothing. The additions are
/// written out in the code because their order affects rounding.
/// `FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER=1` selects an alternate order that remains an
/// assumption pending validation against a reference run.
pub fn volume_accounting(out: &Output) -> VolumeAccounting {
    volume_accounting_with_storage(out, None)
}

/// Volume accounting with explicit level-pool starting and ending volumes (acre-ft).
pub fn volume_accounting_with_storage(
    out: &Output,
    storage_acre_ft: Option<[f64; 2]>,
) -> VolumeAccounting {
    accounting(out, storage_acre_ft, term_order_from_env())
}

fn accounting(
    out: &Output,
    storage_acre_ft: Option<[f64; 2]>,
    term_order: bool,
) -> VolumeAccounting {
    // The finite-volume writer supplies its level-pool volumes in place of the FD storage areas.
    let (sa_start, sa_end) = storage_acre_ft.map_or((out.sa_start, out.sa_end), |[s, e]| (s, e));
    let start = out.volume_start;
    let end = out.volume_end;
    let (vin, vout) = (out.bc_in_af, out.bc_out_af + out.diversion_af);
    let lat = out.lateral_report_ft3 / 43560.0;
    let sa_hydro = out.sa_hydro_ft3 / 43560.0;
    let z = 0.0f64;
    // Storage-area hydrographs and laterals as one signed total.
    let lateral = sa_hydro + lat;
    let change = (sa_end + end) - (sa_start + start);
    let (error, denom) = if term_order {
        (
            change - ((((vin + lateral) + z) + z) - out.diversion_af - out.bc_out_af),
            (((((lateral + vin) + z) + z) + start) + z) + out.sa_released_volume,
        )
    } else {
        (
            change - ((((((vin + lat) + z) + z) + z - vout) + z) + sa_hydro),
            (((((lat + vin) + z) + z) + z + start) + z) + sa_hydro + out.sa_released_volume,
        )
    };
    let percent = if 0.0 < denom {
        (error / denom) * 100.0
    } else {
        0.0
    };
    VolumeAccounting {
        error: error as f32,
        error_percent: percent.abs() as f32,
        flux_in: (positive(out.flux_in) + positive(lateral) + positive(-out.flux_out)) as f32,
        flow_us_in: out.flux_in as f32,
        hydro_lat: lat as f32,
        flux_out: (positive(out.flux_out)
            + out.diversion_af.abs()
            + positive(-out.flux_in)
            + positive(-lateral)) as f32,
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

/// Volumes of the 2D flow areas coupled to this river, in acre-ft (float64), as HEC-RAS
/// sums them over its areas: starting and ending storage and the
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
/// The balance is the 1D one with the summed 2D areas added, in float64: their stored water
/// joins the stored water and their external boundary volumes join what entered and left.
/// The 1D–2D exchange cancels, so it does not appear. Positive storage-area drawdown counts
/// in the percent as it does in the 1D one. `FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER=1`
/// selects an alternate order of addition that remains an assumption pending validation
/// against a reference run.
pub fn coupled_volume_error(out: &Output, areas: CoupledAreaVolumes) -> (f32, f32) {
    coupled(out, areas, term_order_from_env())
}

fn coupled(out: &Output, areas: CoupledAreaVolumes, term_order: bool) -> (f32, f32) {
    let z = 0.0f64;
    let acre_feet = |ft3: f64| ft3 / 43560.0;
    let (area_start, area_end) = (acre_feet(areas.start), acre_feet(areas.end));
    let area_in = acre_feet(areas.boundary_in);
    // Each area's net external flux is taken in cubic feet, then converted.
    let area_net = acre_feet((z + areas.boundary_in) - areas.boundary_out);
    let hydro = out.lateral_report_ft3 / 43560.0 + out.sa_hydro_ft3 / 43560.0;
    let (vin, vout) = (out.bc_in_af, out.bc_out_af + out.diversion_af);
    let ends = out.volume_end + ((area_end + out.sa_end) + z);
    let starts = out.volume_start + ((area_start + out.sa_start) + z);
    let net = if term_order {
        ((((vin + hydro) + z) + z) - out.diversion_af - out.bc_out_af) + area_net
    } else {
        (((((vin + hydro) + z) + z) + z) - vout) + area_net
    };
    let error = ((ends - starts) - (net + z)) + z;
    let denom = ((((((((vin + hydro) + z) + z) + area_in) + z) + out.volume_start) + area_start)
        + z)
        + out.sa_released_volume;
    let percent = if 0.0 < denom {
        (error / denom) * 100.0
    } else {
        0.0
    };
    (error as f32, percent.abs() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    const AF: f64 = 43560.0;

    /// The stored parts of HEC example `OrleansEx` plan 02 (HEC-RAS 7.0.2): a reversed outlet
    /// counts as flux in.
    #[test]
    fn flux_totals_are_split_by_sign() {
        let out = Output {
            flux_in: 2603.305908203125,
            flux_out: -5174.76953125,
            sa_hydro_ft3: 13551.677734375 * AF,
            ..Output::default()
        };
        let va = accounting(&out, None, false);
        assert_eq!(va.flux_in, 21329.754);
        assert_eq!(va.flux_out.to_bits(), 0.0f32.to_bits());
        assert_eq!(va.flow_ds_out, -5174.7695);
    }

    #[test]
    fn a_withdrawing_lateral_counts_as_flux_out() {
        let out = Output {
            flux_in: 100.0,
            flux_out: 60.0,
            diversion_af: 5.0,
            lateral_report_ft3: -30.0 * AF,
            ..Output::default()
        };
        let va = accounting(&out, None, false);
        assert_eq!((va.flux_in, va.flux_out), (100.0, 95.0));
        assert_eq!(va.hydro_lat, -30.0);
    }

    /// The drawdown enters the coupled denominator as it does the 1D one.
    #[test]
    fn the_coupled_percent_includes_storage_drawdown() {
        let mut out = Output {
            bc_in_af: 60.0,
            volume_end: 1.0,
            ..Output::default()
        };
        let areas = CoupledAreaVolumes {
            end: 59.0 * AF,
            ..CoupledAreaVolumes::default()
        };
        assert_eq!(coupled(&out, areas, false), (0.0, 0.0));
        out.volume_end = 2.0;
        assert_eq!(coupled(&out, areas, false), (1.0, (100.0f64 / 60.0) as f32));
        out.sa_released_volume = 40.0;
        assert_eq!(coupled(&out, areas, false), (1.0, 1.0));
        assert_eq!(coupled(&out, areas, true), (1.0, 1.0));
    }

    /// Terms large enough that the two orders round differently.
    #[test]
    fn the_term_order_switch_changes_only_the_rounding() {
        let big = 9_007_199_254_740_992.0f64; // 2^53
        let out = Output {
            bc_in_af: big,
            bc_out_af: big,
            sa_hydro_ft3: AF,
            ..Output::default()
        };
        assert_eq!(accounting(&out, None, false).error, -1.0);
        assert_eq!(accounting(&out, None, true).error, 0.0);
    }
}
