//! One variable-head pump group, from a level pool or a cross section to a cross section.

use crate::Refusal;
use crate::structure_rules::PumpOrder;
use fast_unsteady_bundle::capability::Forms;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use std::collections::BTreeMap;

const GEOMETRY: &str = "Geometry/Pump Stations";
const ATTR: &str = "Geometry/Pump Stations/Attributes";
const GROUP: &str = "Geometry/Pump Stations/Pump Groups/Attributes";
const CURVE_INFO: &str = "Geometry/Pump Stations/Pump Groups/Efficiency Curves Info";
const CURVE_VALUES: &str = "Geometry/Pump Stations/Pump Groups/Efficiency Curves Values";
const PUMPS: &str = "Geometry/Pump Stations/Pump Groups/Pumps/Attributes";
const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";

#[derive(Debug, Clone)]
pub(crate) struct Station {
    pub(crate) name: String,
    pub(crate) group_name: String,
    inlet: Inlet,
    /// Zero-based cross-section index from the plan HDF's one-based NLSCON.
    /// The execution sidecar counts schematic nodes, including non-section nodes.
    pub(crate) outlet_connection: usize,
    line_high_point: f32,
    /// Pump names, read only for a station that rules may drive.
    pub(crate) pump_names: Vec<String>,
    levels: Vec<[f32; 2]>,
    /// Minutes from off to full flow and from full flow to off; `None` switches at once.
    start_up: Option<f32>,
    shut_down: Option<f32>,
    curve: Vec<[f32; 2]>,
}

#[derive(Debug, Clone)]
enum Inlet {
    Pool(String),
    /// Zero-based cross-section index.
    Section(usize),
}

/// Where a bound pump draws its water.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Source {
    Pool { pool: usize, row: usize },
    Section(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct Connection {
    pub(crate) station: Station,
    pub(crate) source: Source,
}

#[derive(Debug, Clone)]
pub(crate) struct State {
    accepted: Vec<bool>,
    candidate: Vec<bool>,
    /// Each pump's share of its full flow, 0 or 1 without a ramp time.
    accepted_fraction: Vec<f32>,
    fraction: Vec<f32>,
}

impl State {
    pub(crate) fn accept(&mut self) {
        self.accepted.copy_from_slice(&self.candidate);
        self.accepted_fraction.copy_from_slice(&self.fraction);
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Flow {
    /// Instantaneous transfer used in both endpoint equations.
    pub(crate) discharge: f32,
    /// Pumps on; fractional while a pump ramps.
    pub(crate) active: f32,
    report_stage: [f32; 2],
}

impl Flow {
    pub(crate) fn variables(self) -> [f32; 5] {
        let [headwater, tailwater] = self.report_stage;
        [
            self.discharge,
            headwater,
            tailwater,
            self.discharge,
            self.active,
        ]
    }
}

impl Station {
    pub(crate) fn bind(
        self,
        pools: &[crate::storage::Pool],
        lateral_pool: Option<usize>,
        net: &crate::network::Network,
    ) -> Result<Connection, Refusal> {
        let inlet_pool = match &self.inlet {
            Inlet::Pool(name) => name,
            &Inlet::Section(inlet) => {
                let outlet = self.outlet_connection;
                if !net
                    .reaches
                    .iter()
                    .any(|r| r.first <= inlet && inlet < outlet && outlet < r.last)
                {
                    return Err(unsupported(
                        "pump between cross sections needs both inside one reach, inlet upstream",
                    ));
                }
                return Ok(Connection {
                    station: self,
                    source: Source::Section(inlet),
                });
            }
        };
        let Some(pool) = lateral_pool.filter(|&i| pools[i].name == *inlet_pool) else {
            return Err(unsupported(
                "pump inlet must be the pool served by the lateral structure",
            ));
        };
        let source = &pools[pool];
        if !net.reaches.iter().any(|reach| {
            reach.first <= self.outlet_connection && self.outlet_connection < reach.last
        }) || !self.inactive_at(source.initial)
        {
            return Err(unsupported(
                "pump needs an internal outlet segment and an inactive steady startup",
            ));
        }
        let row = source
            .row
            .ok_or_else(|| Refusal::invalid("pump inlet lacks a coupled pool row"))?;
        Ok(Connection {
            station: self,
            source: Source::Pool { pool, row },
        })
    }

    /// Whether every pump is off by its geometry levels at this inlet stage.
    pub(crate) fn inactive_at(&self, stage: f32) -> bool {
        !self.levels.iter().any(|&[on, _]| stage >= on)
    }

    /// Flow of every pump together at zero head.
    pub(crate) fn capacity(&self) -> f32 {
        self.levels.len() as f32 * self.curve[0][1]
    }

    pub(crate) fn has_ramps(&self) -> bool {
        self.start_up.is_some() || self.shut_down.is_some()
    }

    pub(crate) fn state(&self) -> State {
        State {
            accepted: vec![false; self.levels.len()],
            candidate: vec![false; self.levels.len()],
            accepted_fraction: vec![0.0; self.levels.len()],
            fraction: vec![0.0; self.levels.len()],
        }
    }

    /// Choose the pumps that are on, from the last accepted statuses, any rule order and the
    /// headwater. Repeated choices for one time step do not commit a transition.
    pub(crate) fn switch(
        &self,
        state: &mut State,
        orders: &BTreeMap<String, PumpOrder>,
        headwater: f32,
    ) {
        for (i, &[on, off]) in self.levels.iter().enumerate() {
            let order = self.pump_names.get(i).and_then(|name| orders.get(name));
            let order = order.copied().unwrap_or_default();
            let candidate = match order.forced {
                Some(forced) => forced,
                None if state.accepted[i] => headwater > off,
                None => headwater >= order.on_level.unwrap_or(on),
            };
            state.candidate[i] = candidate;
            state.fraction[i] = if candidate { 1.0 } else { 0.0 };
        }
    }

    /// Move each pump's share of flow toward the status [`Station::switch`] chose, by the step
    /// length over its ramp time. Call once per step.
    pub(crate) fn ramp(&self, state: &mut State, minutes: f32) {
        let pumps = state.candidate.iter().zip(&state.accepted_fraction);
        for ((&on, &before), fraction) in pumps.zip(&mut state.fraction) {
            let next = if on {
                self.start_up
                    .map_or(1.0, |time| (before + minutes / time).min(1.0))
            } else {
                self.shut_down
                    .map_or(0.0, |time| (before - minutes / time).max(0.0))
            };
            // Repeated single-precision steps down leave a residue near 3e-8.
            *fraction = if next < 1.0e-5 { 0.0 } else { next };
        }
    }

    /// Station flow at these stages for the pumps chosen.
    pub(crate) fn flow(&self, state: &State, headwater: f32, tailwater: f32) -> Flow {
        let head = (tailwater.max(self.line_high_point) - headwater).max(0.0);
        let unit = self.unit_flow(head);
        let mut discharge = 0.0_f32;
        let mut weight = [0.0_f64; 2];
        let mut active = 0.0_f32;
        let hw = f64::from(headwater);
        let tw = f64::from(tailwater);
        for &fraction in &state.fraction {
            if fraction > 0.0 {
                // Exactly `unit` for a pump at full share.
                let q = fraction * unit;
                active += fraction;
                discharge += q;
                weight[0] += f64::from(q) * hw;
                weight[1] += f64::from(q) * tw;
            }
        }
        // The denominator retains the single-precision discharge sum used in the solve.
        let report_stage = if discharge > 0.0 {
            weight.map(|weighted| (weighted / f64::from(discharge)) as f32)
        } else {
            [headwater, tailwater]
        };
        Flow {
            discharge,
            active,
            report_stage,
        }
    }

    fn unit_flow(&self, head: f32) -> f32 {
        let upper = self.curve.partition_point(|point| point[0] < head).max(1);
        let Some(&[h2, q2]) = self.curve.get(upper) else {
            return 0.0;
        };
        let [h1, q1] = self.curve[upper - 1];
        (q2 - q1) * (h2 - head) / (h1 - h2) + q2
    }
}

fn unsupported(detail: &str) -> Refusal {
    Refusal::unsupported("structure.pump_station", detail, "P2")
}

pub(crate) fn read(b: &Bundle, forms: Forms) -> Result<Option<Station>, Refusal> {
    let h = &b.h5;
    if !h.exists(GEOMETRY)? {
        return Ok(None);
    }
    let stations = h.compound_strings(
        ATTR,
        &[
            "Name",
            "Inlet River",
            "Inlet Reach",
            "Inlet RS",
            "Inlet SA/2D",
            "Inlet Pipe Node",
            "Outlet River",
            "Outlet Reach",
            "Outlet RS",
            "Outlet SA/2D",
            "Outlet Pipe Node",
            "Reference River",
            "Reference Reach",
            "Reference RS",
            "Reference SA/2D",
            "Reference Point",
            "Reference Pipe Node",
        ],
    )?;
    let [station] = stations.as_slice() else {
        return Err(unsupported("expected one pump station"));
    };
    let [
        name,
        in_river,
        in_reach,
        in_rs,
        inlet_pool,
        in_pipe,
        out_river,
        out_reach,
        out_rs,
        out_pool,
        out_pipe,
        ref_river,
        ref_reach,
        ref_rs,
        reference_pool,
        reference_point,
        ref_pipe,
    ] = station.as_slice()
    else {
        return Err(Refusal::invalid("pump station attributes"));
    };
    // A pump from a cross section, admitted only when the caller opted in.
    let section_inlet = forms.reach_pump
        && [
            name, in_river, in_reach, in_rs, out_river, out_reach, out_rs,
        ]
        .iter()
        .all(|s| !s.is_empty())
        && [
            inlet_pool,
            in_pipe,
            out_pool,
            out_pipe,
            ref_river,
            ref_reach,
            ref_rs,
            reference_pool,
            reference_point,
            ref_pipe,
        ]
        .iter()
        .all(|s| s.is_empty())
        && h.compound_number(ATTR, "Outlet RS Distance")?
            .iter()
            .all(|d| d.is_nan() || *d == 0.0);
    if !section_inlet
        && ([name, inlet_pool, out_river, out_reach, out_rs]
            .iter()
            .any(|s| s.is_empty())
            || [
                in_river,
                in_reach,
                in_rs,
                in_pipe,
                out_pool,
                out_pipe,
                ref_river,
                ref_reach,
                ref_rs,
                reference_point,
                ref_pipe,
            ]
            .iter()
            .any(|s| !s.is_empty())
            || inlet_pool != reference_pool
            || h.compound_number(ATTR, "Outlet RS Distance")? != [0.0])
    {
        return Err(unsupported(
            "expected a common inlet and reference pool and a cross-section outlet",
        ));
    }
    let high = h.compound_f32(ATTR, "Highest Pump Line Elevation")?;
    let [line_high_point] = high.as_slice() else {
        return Err(Refusal::invalid("expected one highest pump line elevation"));
    };
    // Between cross sections a blank high point leaves the head at the tailwater.
    if !section_inlet && !line_high_point.is_finite() {
        return Err(unsupported("pump line needs a finite high point"));
    }
    let groups = h.compound_strings(GROUP, &["Name"])?;
    let [group] = groups.as_slice() else {
        return Err(unsupported("expected one pump group"));
    };
    let group_name = &group[0];
    if group_name.is_empty()
        || h.compound_number(ATTR, "Pump Groups")? != [1.0]
        || h.compound_number(GROUP, "Pump Station ID")? != [0.0]
        || h.compound_number(GROUP, "Bias On")? != [0.0]
        || !h
            .compound_f32(GROUP, "Width")?
            .iter()
            .all(|width| width.is_nan())
    {
        return Err(unsupported(
            "expected one unbiased variable-head pump group",
        ));
    }
    let mut ramps = [None, None];
    for (field, ramp) in ["Start Up Time", "Shut Down Time"]
        .into_iter()
        .zip(&mut ramps)
    {
        let times = h.compound_f32(GROUP, field)?;
        if times.iter().any(|&t| !t.is_nan() && t != 0.0) {
            match times.as_slice() {
                &[t] if t.is_finite() && t > 0.0 => *ramp = Some(t),
                _ => {
                    return Err(unsupported(
                        "expected one positive pump startup and shutdown time",
                    ));
                }
            }
        }
    }
    let [start_up, shut_down] = ramps;
    let on = h.compound_f32(PUMPS, "WS On")?;
    let off = h.compound_f32(PUMPS, "WS Off")?;
    let ids = h.compound_number(PUMPS, "Pump Group ID")?;
    if on.is_empty()
        || on.len() != off.len()
        || ids.len() != on.len()
        || ids.iter().any(|&id| id != 0.0)
        || h.compound_number(GROUP, "Pumps")? != [on.len() as f64]
        || on
            .iter()
            .zip(&off)
            .any(|(on, off)| !on.is_finite() || !off.is_finite() || on <= off)
    {
        return Err(Refusal::invalid(
            "pump count, grouping, or operating elevations",
        ));
    }
    // Only a rule names a pump. With names that are missing or not unique the list stays empty,
    // and a rule that names one is refused (`InlineRules::check_pumps`).
    let mut pump_names: Vec<String> = h
        .compound_strings(PUMPS, &["Name"])?
        .into_iter()
        .map(|row| row[0].clone())
        .collect();
    if pump_names.len() != on.len()
        || pump_names
            .iter()
            .enumerate()
            .any(|(i, name)| name.is_empty() || pump_names[..i].contains(name))
    {
        pump_names.clear();
    }
    let levels = on.into_iter().zip(off).map(|(on, off)| [on, off]).collect();
    let (info_shape, info) = h.i32_array(CURVE_INFO)?;
    let (value_shape, values) = h.f32_array(CURVE_VALUES)?;
    let rows = values.as_chunks::<2>().0;
    if info_shape != [1, 2]
        || !matches!(value_shape.as_slice(), [_, 2])
        || rows.len() < 2
        || info != [0, rows.len() as i32]
        || rows[0][0] != 0.0
        || rows[rows.len() - 1][1] != 0.0
        || rows.iter().flatten().any(|x| !x.is_finite())
        || rows
            .windows(2)
            .any(|w| w[0][0] >= w[1][0] || w[0][1] < w[1][1])
    {
        return Err(unsupported(
            "expected a monotone head-flow curve ending at zero flow",
        ));
    }
    let outlet = [out_river.clone(), out_reach.clone(), out_rs.clone()];
    let outlet_connection = outlet_connection(h, &outlet, section_inlet)?;
    let inlet = if section_inlet {
        let inlet = [in_river.clone(), in_reach.clone(), in_rs.clone()];
        let section = cross_sections(h)?
            .iter()
            .position(|row| row.as_slice() == inlet.as_slice())
            .ok_or_else(|| Refusal::invalid("pump inlet names no cross section"))?;
        Inlet::Section(section)
    } else {
        Inlet::Pool(inlet_pool.clone())
    };
    Ok(Some(Station {
        name: name.clone(),
        group_name: group_name.clone(),
        inlet,
        outlet_connection,
        line_high_point: *line_high_point,
        pump_names,
        levels,
        start_up,
        shut_down,
        curve: rows.to_vec(),
    }))
}

fn cross_sections(h: &H5) -> Result<Vec<Vec<String>>, Refusal> {
    Ok(h.compound_strings(
        "Geometry/Cross Sections/Attributes",
        &["River", "Reach", "RS"],
    )?)
}

fn outlet_connection(h: &H5, outlet: &[String; 3], section_inlet: bool) -> Result<usize, Refusal> {
    let (shape, kind) = h.i32_array(&format!("{IBC}/IBCTYP"))?;
    let (index_shape, index) = h.i32_array(&format!("{IBC}/IBCIX"))?;
    let (connection_shape, connection) = h.i32_array(&format!("{IBC}/NLSCON"))?;
    if shape != [kind.len() as u64] || index_shape != shape || connection_shape != shape {
        return Err(Refusal::invalid("pump connection table shape"));
    }
    let mut pumps = kind.iter().enumerate().filter(|&(_, &kind)| kind == 7);
    let Some((row, _)) = pumps.next() else {
        return Err(Refusal::invalid("missing pump connection"));
    };
    // Beside the pump: the lateral weir of its inlet pool, or one inline structure.
    let other = if section_inlet { 2 } else { 3 };
    if pumps.next().is_some() || kind != [7, other] || index[row] != 1 || connection[row] < 1 {
        return Err(unsupported(
            "expected one pump connection to a cross section",
        ));
    }
    let outlet_connection = connection[row] as usize - 1;
    let sections = cross_sections(h)?;
    if sections.get(outlet_connection).map(Vec::as_slice) != Some(outlet.as_slice()) {
        return Err(Refusal::invalid(
            "pump outlet does not match its preprocessed cross section",
        ));
    }
    Ok(outlet_connection)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn station(names: &[&str], ramp: Option<f32>) -> Station {
        Station {
            name: "PS".into(),
            group_name: "Group #1".into(),
            inlet: Inlet::Section(1),
            outlet_connection: 3,
            line_high_point: f32::NAN,
            pump_names: names.iter().map(|&n| n.into()).collect(),
            levels: vec![[10.0, 8.0], [11.0, 9.0]],
            start_up: ramp,
            shut_down: ramp,
            curve: vec![[0.0, 100.0], [50.0, 0.0]],
        }
    }

    #[test]
    fn geometry_levels_switch_with_hysteresis() {
        let station = station(&[], None);
        let mut state = station.state();
        let orders = BTreeMap::new();
        for (headwater, on) in [(9.5, 0.0), (10.0, 1.0), (8.5, 1.0), (8.0, 0.0)] {
            station.switch(&mut state, &orders, headwater);
            assert_eq!(station.flow(&state, headwater, headwater).active, on);
            state.accept();
        }
    }

    #[test]
    fn an_order_holds_and_an_ordered_level_replaces_the_on_level() {
        let station = station(&["a", "b"], None);
        let mut state = station.state();
        let mut orders = BTreeMap::new();
        orders.insert(
            "a".into(),
            PumpOrder {
                forced: Some(true),
                on_level: None,
            },
        );
        orders.insert(
            "b".into(),
            PumpOrder {
                forced: None,
                on_level: Some(5.0),
            },
        );
        // Both pumps are far below their geometry levels.
        station.switch(&mut state, &orders, 6.0);
        assert_eq!(state.candidate, [true, true]);
        state.accept();
        // The ordered pump stays on below its off level; the other follows it.
        station.switch(&mut state, &orders, 6.0);
        assert_eq!(state.candidate, [true, false]);
    }

    #[test]
    fn a_ramp_moves_by_the_step_over_its_time_and_ends_at_zero() {
        let station = station(&[], Some(5.0));
        let mut state = station.state();
        let orders = BTreeMap::new();
        let step = |state: &mut State, headwater| {
            station.switch(state, &orders, headwater);
            station.ramp(state, 1.0);
            let flow = station.flow(state, headwater, headwater);
            state.accept();
            flow
        };
        let first = step(&mut state, 10.0);
        assert_eq!((first.active, first.discharge), (0.2, 20.0));
        for _ in 0..4 {
            step(&mut state, 10.0);
        }
        assert_eq!(state.accepted_fraction, [1.0, 0.0]);
        for _ in 0..5 {
            step(&mut state, 7.0);
        }
        assert_eq!(state.accepted_fraction, [0.0, 0.0]);
    }
}
