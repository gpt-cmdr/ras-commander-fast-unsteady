//! One variable-head pump group from a level pool to a cross section.

use crate::Refusal;
use fast_unsteady_bundle::{Bundle, hdf::H5};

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
    inlet_pool: String,
    /// Zero-based cross-section index from the plan HDF's one-based NLSCON.
    /// The execution sidecar counts schematic nodes, including non-section nodes.
    pub(crate) outlet_connection: usize,
    line_high_point: f32,
    levels: Vec<[f32; 2]>,
    curve: Vec<[f32; 2]>,
}

#[derive(Debug, Clone)]
pub(crate) struct Connection {
    pub(crate) station: Station,
    pub(crate) pool: usize,
    pub(crate) pool_row: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct State {
    accepted: Vec<bool>,
    candidate: Vec<bool>,
}

impl State {
    pub(crate) fn accept(&mut self) {
        self.accepted.copy_from_slice(&self.candidate);
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Flow {
    /// Instantaneous transfer used in both endpoint equations.
    pub(crate) discharge: f32,
    pub(crate) active: usize,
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
            self.active as f32,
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
        let Some(pool) = lateral_pool.filter(|&i| pools[i].name == self.inlet_pool) else {
            return Err(unsupported(
                "pump inlet must be the pool served by the lateral structure",
            ));
        };
        let source = &pools[pool];
        if !net.reaches.iter().any(|reach| {
            reach.first <= self.outlet_connection && self.outlet_connection < reach.last
        }) || self.levels.iter().any(|&[on, _]| source.initial >= on)
        {
            return Err(unsupported(
                "pump needs an internal outlet segment and an inactive steady startup",
            ));
        }
        let pool_row = source
            .row
            .ok_or_else(|| Refusal::invalid("pump inlet lacks a coupled pool row"))?;
        Ok(Connection {
            station: self,
            pool,
            pool_row,
        })
    }

    pub(crate) fn state(&self) -> State {
        State {
            accepted: vec![false; self.levels.len()],
            candidate: vec![false; self.levels.len()],
        }
    }

    /// Evaluate from the last accepted pump statuses. Repeated candidate evaluations
    /// for one time step do not commit a transition.
    pub(crate) fn evaluate(&self, state: &mut State, headwater: f32, tailwater: f32) -> Flow {
        let head = (tailwater.max(self.line_high_point) - headwater).max(0.0);
        let unit = self.unit_flow(head);
        let mut discharge = 0.0_f32;
        let mut weight = [0.0_f64; 2];
        let mut active = 0;
        let hw = f64::from(headwater);
        let tw = f64::from(tailwater);
        for ((candidate, &accepted), &[on, off]) in state
            .candidate
            .iter_mut()
            .zip(&state.accepted)
            .zip(&self.levels)
        {
            *candidate = if accepted {
                headwater > off
            } else {
                headwater >= on
            };
            if *candidate {
                active += 1;
                discharge += unit;
                weight[0] += f64::from(unit) * hw;
                weight[1] += f64::from(unit) * tw;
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

pub(crate) fn read(b: &Bundle) -> Result<Option<Station>, Refusal> {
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
    if [name, inlet_pool, out_river, out_reach, out_rs]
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
        || h.compound_number(ATTR, "Outlet RS Distance")? != [0.0]
    {
        return Err(unsupported(
            "expected a common inlet and reference pool and a cross-section outlet",
        ));
    }
    let high = h.compound_f32(ATTR, "Highest Pump Line Elevation")?;
    let [line_high_point] = high.as_slice() else {
        return Err(Refusal::invalid("expected one highest pump line elevation"));
    };
    if !line_high_point.is_finite() {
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
    for field in ["Start Up Time", "Shut Down Time"] {
        let times = h.compound_f32(GROUP, field)?;
        if times.iter().any(|&t| !t.is_nan() && t != 0.0) {
            return Err(unsupported(
                "pump startup and shutdown ramps are unsupported",
            ));
        }
    }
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
    let outlet_connection = outlet_connection(h, &outlet)?;
    Ok(Some(Station {
        name: name.clone(),
        group_name: group_name.clone(),
        inlet_pool: inlet_pool.clone(),
        outlet_connection,
        line_high_point: *line_high_point,
        levels,
        curve: rows.to_vec(),
    }))
}

fn outlet_connection(h: &H5, outlet: &[String; 3]) -> Result<usize, Refusal> {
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
    if pumps.next().is_some() || kind != [7, 3] || index[row] != 1 || connection[row] < 1 {
        return Err(unsupported(
            "expected one pump connection to a cross section",
        ));
    }
    let outlet_connection = connection[row] as usize - 1;
    let sections = h.compound_strings(
        "Geometry/Cross Sections/Attributes",
        &["River", "Reach", "RS"],
    )?;
    if sections.get(outlet_connection).map(Vec::as_slice) != Some(outlet.as_slice()) {
        return Err(Refusal::invalid(
            "pump outlet does not match its preprocessed cross section",
        ));
    }
    Ok(outlet_connection)
}
