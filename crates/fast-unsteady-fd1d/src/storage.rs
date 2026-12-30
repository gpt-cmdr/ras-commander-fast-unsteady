//! Storage areas. Coupled pools use a separate skyline row.

use crate::Refusal;
use crate::network::Network;
use fast_unsteady_bundle::{
    Bundle,
    hdf::{Value, decode},
    lateral_inflow::LateralInflow,
};
use fast_unsteady_linalg::hec_skyline::SkylineSystem;

const GEOM: &str = "Geometry/Storage Areas/Attributes";
const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";

#[derive(Debug, Clone)]
pub(crate) struct Pool {
    pub(crate) name: String,
    pub(crate) row: Option<usize>,
    shape: Shape,
    pub(crate) minimum: f32,
    pub(crate) initial: f32,
    /// The plan gives no starting level and the start profile sets it (`UnsetLevel::River`).
    pub(crate) unset: bool,
    pub(crate) inflows: Vec<Vec<(f32, f32)>>,
}

#[derive(Debug, Clone)]
enum Shape {
    Constant(f32),
    /// Ordered (volume in acre-ft, elevation in ft, area below this point in acres).
    Table(Vec<[f32; 3]>),
}

impl Shape {
    fn bracket(table: &[[f32; 3]], value: f32, column: usize) -> [[f32; 3]; 2] {
        let hi = table
            .partition_point(|row| row[column] < value)
            .clamp(1, table.len() - 1);
        [table[hi - 1], table[hi]]
    }

    fn evaluate(&self, stage: f32, minimum: f32) -> (f32, f32) {
        match self {
            Self::Constant(area) => ((stage - minimum) * area, *area),
            Self::Table(table) => {
                let [[v_lo, z_lo, _], [v_hi, z_hi, area]] = Self::bracket(table, stage, 1);
                // The interpolation starts from the upper point, so it can leave a rounding residue
                // at the lower one. An empty pool holds exactly zero (BaldEagleDamBrk 1D p04).
                let volume = if stage == minimum {
                    0.0
                } else {
                    crate::steady::hydpar::line_interp(z_lo, z_hi, stage, v_lo, v_hi)
                };
                (volume, area)
            }
        }
    }

    fn stage_at_volume(&self, volume: f32) -> Option<(f32, f32)> {
        match self {
            Self::Constant(_) => None,
            Self::Table(table) => {
                let [[v_lo, z_lo, _], [v_hi, z_hi, area]] = Self::bracket(table, volume, 0);
                let stage = crate::steady::hydpar::line_interp(v_lo, v_hi, volume, z_lo, z_hi);
                Some((stage, area))
            }
        }
    }
}

fn read_tables(
    h: &fast_unsteady_bundle::hdf::H5,
    count: usize,
) -> Result<Vec<Vec<[f32; 2]>>, Refusal> {
    let (info_shape, info) = h.i32_array("Geometry/Storage Areas/Volume Elevation Info")?;
    let (value_shape, values) = h.f32_array("Geometry/Storage Areas/Volume Elevation Values")?;
    if info_shape != [count as u64, 2] || !matches!(value_shape.as_slice(), [_, 2]) {
        return Err(Refusal::invalid(
            "invalid elevation-volume table dimensions",
        ));
    }
    let (values, _) = values.as_chunks::<2>();
    info.as_chunks::<2>()
        .0
        .iter()
        .map(|&[start, n]| {
            let start = usize::try_from(start)
                .map_err(|_| Refusal::invalid("negative storage curve index"))?;
            let n =
                usize::try_from(n).map_err(|_| Refusal::invalid("negative storage curve size"))?;
            let pairs = values
                .get(start..start.saturating_add(n))
                .ok_or_else(|| Refusal::invalid("storage curve outside its value table"))?;
            Ok(pairs.to_vec())
        })
        .collect()
}

fn initial_indices(
    h: &fast_unsteady_bundle::hdf::H5,
    pools: &[Vec<String>],
    count: usize,
    allow_unset: bool,
) -> Result<Vec<Option<usize>>, Refusal> {
    let Some(names) = h.dataset(&format!("{INITIAL}/Storage Area Names"))? else {
        // Older solver bundles can omit names when the records are in geometry order.
        if count != pools.len() {
            return Err(Refusal::invalid(
                "sparse storage initial levels require pool names",
            ));
        }
        return Ok((0..count).map(Some).collect());
    };
    if names.shape() != [count as u64] {
        return Err(Refusal::invalid("inconsistent Storage Area Names count"));
    }
    let datatype = names
        .raw_datatype()
        .map_err(|e| Refusal::invalid(e.to_string()))?;
    let width = datatype
        .get(4..8)
        .and_then(|v| v.try_into().ok())
        .map(u32::from_le_bytes)
        .unwrap_or_default() as usize;
    let raw = names
        .read_raw_bytes()
        .map_err(|e| Refusal::invalid(e.to_string()))?;
    if width == 0 || count.checked_mul(width) != Some(raw.len()) {
        return Err(Refusal::invalid("invalid Storage Area Names payload"));
    }
    let Value::Texts(names) = decode(&datatype, &raw, count, false) else {
        return Err(Refusal::invalid(
            "Storage Area Names must be fixed-width strings",
        ));
    };
    let mut indices = vec![None; pools.len()];
    for (index, name) in names.iter().enumerate() {
        let mut matching = pools.iter().enumerate().filter(|(_, row)| &row[0] == name);
        let (pool, _) = matching
            .next()
            .ok_or_else(|| Refusal::invalid(format!("initial level for unknown pool {name:?}")))?;
        if matching.next().is_some() || indices[pool].replace(index).is_some() {
            return Err(Refusal::invalid(format!(
                "duplicate storage area name {name:?}"
            )));
        }
    }
    if !allow_unset && let Some(pool) = indices.iter().position(Option::is_none) {
        return Err(Refusal::invalid(format!(
            "no starting level for pool {:?}",
            pools[pool][0]
        )));
    }
    Ok(indices)
}

/// The starting level of a pool the plan HDF lists no level for.
#[derive(Clone, Copy)]
pub(crate) enum UnsetLevel<'a> {
    Refuse,
    /// The pool begins empty at its hydraulic minimum.
    Empty,
    /// The boundary sidecar lists a level for every pool, in geometry order.
    Listed(&'a [f32]),
    /// The river's start stage at the lateral structures sets the level (6.6 rule set).
    River,
}

pub(crate) fn read(
    b: &Bundle,
    rows: &[i32],
    inflows: Vec<LateralInflow>,
    coupled_inflow: bool,
    unset: UnsetLevel,
) -> Result<Vec<Pool>, Refusal> {
    let allow_unset = !matches!(unset, UnsetLevel::Refuse);
    if rows.is_empty() {
        if inflows.iter().any(|inflow| inflow.storage_area.is_some()) {
            return Err(Refusal::invalid("storage inflow without storage geometry"));
        }
        return Ok(Vec::new());
    }
    let h = &b.h5;
    let data = h.compound_strings(GEOM, &["Name", "Mode"])?;
    let areas = h.compound_f32(GEOM, "Avg Area")?;
    let minimums = h.compound_f32(GEOM, "Min Elev")?;
    let levels = format!("{INITIAL}/Storage Area Elevations");
    let none_listed = matches!(unset, UnsetLevel::River) && h.dataset(&levels)?.is_none();
    let (shape, initial, fixed) = if none_listed {
        // A plan that sets no level at all has none of the three datasets.
        (vec![0], Vec::new(), Vec::new())
    } else {
        let (shape, initial) = h.f32_array(&levels)?;
        let fixed = h
            .dataset(&format!("{INITIAL}/Storage Area Fixed"))?
            .ok_or_else(|| Refusal::invalid("missing Storage Area Fixed flags"))?
            .read_raw_bytes()
            .map_err(|e| Refusal::invalid(e.to_string()))?;
        (shape, initial, fixed)
    };
    let n = rows.len();
    if [data.len(), areas.len(), minimums.len()]
        .iter()
        .any(|&i| i != n)
        || shape != [initial.len() as u64]
        || fixed.len() != initial.len()
        || (!allow_unset && initial.len() != n)
    {
        return Err(Refusal::invalid(
            "inconsistent storage-area geometry or initial conditions",
        ));
    }
    let initial_indices = if none_listed {
        vec![None; n]
    } else {
        initial_indices(h, &data, initial.len(), allow_unset)?
    };
    let mut tables = if data.iter().any(|r| r[1] == "Elev Vol RC") {
        read_tables(h, n)?
    } else {
        vec![Vec::new(); n]
    };
    let mut pools = Vec::with_capacity(n);
    for (i, row) in data.into_iter().enumerate() {
        let name = &row[0];
        let initial_index = initial_indices[i];
        if initial_index.is_some_and(|index| fixed[index] != 0) {
            return Err(Refusal::unsupported(
                "geometry.storage_area_mode",
                format!("pool {name:?} uses a fixed stage"),
                "P2",
            ));
        }
        let (shape, minimum) = if row[1] == "Simple Area" {
            if !areas[i].is_finite() || areas[i] <= 0.0 {
                return Err(Refusal::invalid(format!("invalid area for pool {name:?}")));
            }
            (Shape::Constant(areas[i]), minimums[i])
        } else if row[1] == "Elev Vol RC" {
            let rows = std::mem::take(&mut tables[i]);
            if rows.len() < 2
                || rows.iter().flatten().any(|v| !v.is_finite())
                || rows[0][0] != 0.0
                || rows
                    .windows(2)
                    .any(|w| w[0][0] >= w[1][0] || w[0][1] >= w[1][1])
            {
                return Err(Refusal::unsupported(
                    "geometry.storage_curve",
                    format!(
                        "pool {name:?} needs increasing volume and stage, starting at zero volume"
                    ),
                    "P2",
                ));
            }
            let [_, minimum] = rows[0];
            let mut curve = Vec::with_capacity(rows.len());
            curve.push([0.0, minimum, 0.0]);
            for interval in rows.windows(2) {
                let [v_lo, z_lo] = interval[0];
                let [v_hi, z_hi] = interval[1];
                let area = (v_hi - v_lo) / (z_hi - z_lo);
                if !area.is_finite() || area <= 0.0 {
                    return Err(Refusal::invalid(format!(
                        "invalid curve area for pool {name:?}"
                    )));
                }
                curve.push([v_hi, z_hi, area]);
            }
            (Shape::Table(curve), minimum)
        } else {
            return Err(Refusal::unsupported(
                "geometry.storage_area_mode",
                format!("pool {name:?} mode {:?}", row[1]),
                "P2",
            ));
        };
        let initial = match (initial_index, unset) {
            (Some(index), _) => initial[index],
            (None, UnsetLevel::Listed(levels)) => *levels
                .get(i)
                .ok_or_else(|| Refusal::invalid(format!("no starting level for pool {name:?}")))?,
            (None, _) => minimum,
        };
        if !minimum.is_finite() || !initial.is_finite() || initial < minimum {
            return Err(Refusal::invalid(format!(
                "invalid area or elevation for pool {name:?}"
            )));
        }
        pools.push(Pool {
            name: name.clone(),
            row: (rows[i] > 0).then_some(rows[i] as usize),
            shape,
            minimum,
            initial,
            unset: initial_index.is_none() && matches!(unset, UnsetLevel::River),
            inflows: Vec::new(),
        });
    }
    for inflow in inflows {
        if let Some(name) = inflow.storage_area {
            let pool = pools.iter_mut().find(|p| p.name == name).ok_or_else(|| {
                Refusal::invalid(format!("lateral inflow to unknown storage area {name:?}"))
            })?;
            if pool.row.is_some() && !coupled_inflow {
                return Err(Refusal::unsupported(
                    "storage.coupled_inflow",
                    format!("prescribed inflow to coupled pool {name:?}"),
                    "P2",
                ));
            }
            pool.inflows.push(inflow.ordinates);
        }
    }
    Ok(pools)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolState {
    pub(crate) stage: f32,
    stage_iter: f32,
    precise_stage: f64,
    dz: f32,
    start_volume: f32,
    pub(crate) volume: f32,
    area: f32,
    pub(crate) net: f32,
    pub(crate) inflow: f32,
    pub(crate) outflow: f32,
    hydrograph: f32,
    pub(crate) minimum: (f32, usize),
    pub(crate) maximum: (f32, usize),
}

impl Pool {
    /// A coupled pool of constant area (acres) that starts empty.
    #[cfg(test)]
    pub(crate) fn level(area: f32, minimum: f32) -> Self {
        Self {
            name: "pool".into(),
            row: Some(1),
            shape: Shape::Constant(area),
            minimum,
            initial: minimum,
            unset: false,
            inflows: Vec::new(),
        }
    }

    /// Starts the pool at `level`, or empty when that lies below its bottom.
    pub(crate) fn start_at(&mut self, level: f32) {
        self.initial = level.max(self.minimum);
    }

    pub(crate) fn initial_state(&self) -> PoolState {
        let (volume, area) = self.shape.evaluate(self.initial, self.minimum);
        let net = if self.row.is_some() {
            self.inflow_at(0.0)
        } else {
            0.0
        };
        PoolState {
            stage: self.initial,
            stage_iter: self.initial,
            precise_stage: f64::from(self.initial),
            dz: 0.0,
            start_volume: volume,
            volume,
            area,
            net,
            inflow: net.max(0.0),
            outflow: if net < 0.0 { -net } else { 0.0 },
            hydrograph: 0.0,
            minimum: (self.initial, 0),
            maximum: (self.initial, 0),
        }
    }

    pub(crate) fn inflow_at(&self, hour: f32) -> f32 {
        self.inflows.iter().fold(0.0, |total, series| {
            total + crate::lateral_inflow::at_hours(series, hour)
        })
    }

    pub(crate) fn volume_at(&self, stage: f32) -> f32 {
        self.shape.evaluate(stage, self.minimum).0
    }

    fn accounting_volume_at(&self, stage: f32) -> f32 {
        match (&self.shape, self.row) {
            (Shape::Constant(area), Some(_)) => {
                // The summary volume is formed in cubic feet before conversion.
                let volume_ft3 = (stage - self.minimum) * (area * 43560.0);
                volume_ft3 / 43560.0
            }
            _ => self.volume_at(stage),
        }
    }

    /// Advance the isolated-pool balance and return its unpartitioned inflow in cfs.
    pub(crate) fn step(&self, state: &mut PoolState, t: f32, dt_s: f64) -> f64 {
        state.inflow = 0.0;
        state.outflow = 0.0;
        let mut total = 0.0;
        for series in &self.inflows {
            let q = crate::lateral_inflow::at_hours(series, t);
            total += f64::from(q);
            if q >= 0.0 {
                state.inflow += q;
            } else {
                state.outflow -= q;
            }
        }
        state.net = state.inflow - state.outflow;
        let dv = (dt_s * f64::from(state.net / 43560.0)) as f32;
        state.volume = (state.volume + dv).max(0.0);
        if state.volume <= 0.0 {
            state.stage = self.minimum;
        } else if let Some((stage, area)) = self.shape.stage_at_volume(state.volume) {
            state.stage = stage;
            state.volume = self.volume_at(stage);
            state.area = area;
        } else {
            state.stage += dv / state.area;
        }
        total
    }

    pub(crate) fn snapshot(&self, state: &PoolState) -> [f32; 6] {
        [
            if self.row.is_some() {
                state.stage_iter
            } else {
                state.stage
            },
            state.net,
            state.inflow,
            state.outflow,
            state.area,
            state.volume,
        ]
    }
}

impl PoolState {
    /// The stage after `change`, before the floor at the pool's bottom, which hides a NaN.
    fn stage_after(&self, change: f32) -> f32 {
        (self.precise_stage + f64::from(change)) as f32
    }

    /// Book a flow into the pool; a negative one leaves it.
    fn add_flow(&mut self, flow: f32) {
        if flow >= 0.0 {
            self.inflow += flow;
        } else {
            self.outflow -= flow;
        }
        self.net = self.inflow - self.outflow;
    }

    pub(crate) fn update_extrema(&mut self, step: usize) {
        if self.stage < self.minimum.0 {
            self.minimum = (self.stage, step);
        }
        if self.stage > self.maximum.0 {
            self.maximum = (self.stage, step);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PoolOutput {
    pub(crate) base: Vec<[f32; 6]>,
    pub(crate) hydrograph: Vec<[f32; 6]>,
    pub(crate) profile: Vec<[f32; 6]>,
    pub(crate) end_stage: [Vec<f32>; 3],
    /// One entry per lateral structure into the pool, in geometry order, with three output
    /// cadences.
    pub(crate) lateral_flows: Vec<[Vec<f32>; 3]>,
    pub(crate) hydrograph_inflow: [Vec<f32>; 3],
    /// One entry per direct reach attachment, in native NSACON order, with three output cadences.
    pub(crate) reach_flows: Vec<[Vec<f32>; 3]>,
    pub(crate) minimum: (f32, usize),
    pub(crate) maximum: (f32, usize),
}

#[derive(Debug, Clone, Default, serde::Serialize)]
#[serde(transparent)]
pub(crate) struct ConnectionSeries {
    pub(crate) samples: [Vec<[f32; 6]>; 3],
    #[serde(skip)]
    pub(crate) gate: [Vec<[f32; 2]>; 3],
    #[serde(skip)]
    pub(crate) gate_total: [Vec<f32>; 3],
}

#[derive(Clone)]
pub(crate) struct PoolRun<'a> {
    models: &'a [Pool],
    states: Vec<PoolState>,
    best_states: Vec<PoolState>,
    coupled_rows: Vec<(usize, usize)>,
    weirs: &'a [crate::storage_connection::Weir],
    connection_values: Vec<[f32; 6]>,
    best_connections: Vec<[f32; 6]>,
    reach_values: Vec<Vec<f32>>,
    best_reach_values: Vec<Vec<f32>>,
    /// Flow into each pool from each of its lateral structures.
    lateral_values: Vec<Vec<f32>>,
    best_lateral_values: Vec<Vec<f32>>,
}

impl<'a> PoolRun<'a> {
    pub(crate) fn new_with_network(
        models: &'a [Pool],
        weirs: &'a [crate::storage_connection::Weir],
        net: &Network,
        lateral_pools: impl Iterator<Item = usize>,
    ) -> Self {
        let mut lateral_values = vec![Vec::new(); models.len()];
        for pool in lateral_pools {
            lateral_values[pool].push(0.0);
        }
        let states: Vec<_> = models.iter().map(Pool::initial_state).collect();
        let connection_values: Vec<_> = weirs
            .iter()
            .map(|weir| {
                let stages = weir.pools.map(|i| states[i].stage);
                let q = weir.direct_flow(stages);
                let initial_culvert = weir.culvert_output().map_or(0.0, |(_, q)| q);
                [
                    q + initial_culvert,
                    stages[0],
                    stages[1],
                    q,
                    initial_culvert,
                    initial_culvert,
                ]
            })
            .collect();
        let coupled_rows: Vec<_> = models
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.row.map(|row| (i, row)))
            .collect();
        let reach_values: Vec<_> = net
            .storage_attachments
            .iter()
            .map(|ends| vec![0.0; ends.len()])
            .collect();
        Self {
            models,
            best_states: if coupled_rows.is_empty() {
                Vec::new()
            } else {
                states.clone()
            },
            coupled_rows,
            states,
            weirs,
            best_connections: connection_values.clone(),
            connection_values,
            best_reach_values: reach_values.clone(),
            reach_values,
            best_lateral_values: lateral_values.clone(),
            lateral_values,
        }
    }

    /// Draw the starting flow of every reach headed by a pool from that pool. A reach that ends
    /// in a pool reports no flow before the first solve.
    pub(crate) fn seed_reach_heads(&mut self, net: &Network, q: &[f32]) {
        for (pool, ends) in net.storage_attachments.iter().enumerate() {
            for (slot, end) in ends.iter().enumerate().filter(|(_, end)| end.upstream) {
                let flow = end.into_pool(q[end.node]);
                self.reach_values[pool][slot] = flow;
                self.states[pool].add_flow(flow);
            }
        }
    }

    pub(crate) fn begin_solve(&mut self) {
        for &(i, _) in &self.coupled_rows {
            self.states[i].dz = 0.0;
        }
    }

    pub(crate) fn prepare_iteration(&mut self, theta: f32, hour: f32) {
        for &(i, _) in &self.coupled_rows {
            let pool = &self.models[i];
            let state = &mut self.states[i];
            state.stage_iter = theta * state.dz + state.stage;
            (state.volume, state.area) = pool.shape.evaluate(state.stage_iter, pool.minimum);
            state.hydrograph = pool.inflow_at(hour);
            state.inflow = state.hydrograph.max(0.0);
            state.outflow = if state.hydrograph < 0.0 {
                -state.hydrograph
            } else {
                0.0
            };
            state.net = state.hydrograph;
            self.lateral_values[i].fill(0.0);
        }
    }

    pub(crate) fn assemble_hydrographs(
        &self,
        sys: &mut fast_unsteady_linalg::hec_skyline::SkylineSystem,
    ) {
        for &(index, row) in &self.coupled_rows {
            if !self.models[index].inflows.is_empty() {
                sys.rhs[row - 1] += self.states[index].hydrograph;
            }
        }
    }

    pub(crate) fn assemble_storage(
        &self,
        sys: &mut fast_unsteady_linalg::hec_skyline::SkylineSystem,
        dt: f32,
    ) {
        for &(i, row) in &self.coupled_rows {
            let state = &self.states[i];
            let area_ft2 = state.area * 43560.0;
            let slot = sys.at(row, row);
            sys.a[slot] += area_ft2 / dt;
            sys.rhs[row - 1] -= (state.dz * area_ft2) / dt;
        }
    }

    pub(crate) fn assemble_connections(
        &mut self,
        sys: &mut fast_unsteady_linalg::hec_skyline::SkylineSystem,
        theta: f32,
    ) -> Result<(), Refusal> {
        for (weir, value) in self.weirs.iter().zip(&mut self.connection_values) {
            let [up, down] = weir.pools;
            let stages = [self.states[up].stage_iter, self.states[down].stage_iter];
            let transfer = weir.flow(stages)?;
            let q = transfer.discharge;
            let derivatives = transfer.slopes;
            let [weir_flow, culverts, group] = transfer
                .components
                .unwrap_or([value[3], value[4], value[5]]);
            // Native reports a reverse signed zero when rounded stages tie on a rated connection.
            let reported_flow = if q == 0.0
                && stages[0] == stages[1]
                && transfer.components.is_none()
                && weir.culvert_output().is_some()
            {
                -0.0
            } else {
                q
            };
            *value = [
                reported_flow,
                stages[0],
                stages[1],
                weir_flow,
                culverts,
                group,
            ];
            for (index, pool) in weir.pools.into_iter().enumerate() {
                let row = weir.rows[index];
                let sign = if index == 0 { 1.0 } else { -1.0 };
                sys.rhs[row - 1] -= sign * q;
                for (slot, derivative) in weir.slots[index].into_iter().zip(derivatives) {
                    sys.a[slot] += sign * (derivative * theta);
                }
                let state = &mut self.states[pool];
                let into_pool = -sign * q;
                if into_pool >= 0.0 {
                    state.inflow += into_pool;
                } else {
                    state.outflow -= into_pool;
                }
                state.net = state.inflow - state.outflow;
            }
        }
        Ok(())
    }

    pub(crate) fn assemble_reach_attachments(
        &mut self,
        net: &Network,
        q_iter: &[f32],
        sys: &mut SkylineSystem,
        theta: f32,
    ) -> Result<(), Refusal> {
        for (pool, (ends, values)) in net
            .storage_attachments
            .iter()
            .zip(&mut self.reach_values)
            .enumerate()
            .filter(|(_, (ends, _))| !ends.is_empty())
        {
            let row = self.models[pool]
                .row
                .ok_or_else(|| Refusal::invalid("storage reach attachment has no pool row"))?;
            let state = &mut self.states[pool];
            let mut discharge = 0.0_f32;
            for (&end, value) in ends.iter().zip(values) {
                let col = net.col_q(end.node);
                let slot = sys.profile().index(row, col).ok_or_else(|| {
                    Refusal::invalid(format!(
                        "missing storage reach skyline entry ({row}, {col})"
                    ))
                })?;
                let q = q_iter[end.node];
                let into_pool = end.into_pool(q);
                sys.a[slot] = -end.into_pool(theta);
                discharge += into_pool;
                // Native reports the section's own flow for either end.
                *value = q;
                state.add_flow(into_pool);
            }
            // Native forms a separate NSACON subtotal before adding it to the pool row.
            sys.rhs[row - 1] += discharge;
        }
        Ok(())
    }

    pub(crate) fn assembly_stage(&self, pool: usize) -> f32 {
        self.states[pool].stage_iter
    }

    /// The stage accepted at the end of the last step.
    pub(crate) fn accepted_stage(&self, pool: usize) -> f32 {
        self.states[pool].stage
    }

    /// Add the flow of the pool's lateral structure number `lateral`.
    pub(crate) fn add_lateral_flow(&mut self, pool: usize, lateral: usize, flow: f32) {
        self.lateral_values[pool][lateral] += flow;
        self.states[pool].add_flow(flow);
    }

    pub(crate) fn add_pump_outflow(&mut self, pool: usize, discharge: f32) {
        let state = &mut self.states[pool];
        state.outflow += discharge;
        state.net = state.inflow - state.outflow;
    }

    pub(crate) fn update_deltas(&mut self, x: &[f32], first: bool) -> (f32, Option<usize>) {
        let mut error = 0.0_f32;
        let mut index = None;
        for &(i, row) in &self.coupled_rows {
            let state = &mut self.states[i];
            let dz = x[row - 1];
            if first {
                state.dz = dz;
            } else {
                state.dz += crate::engine::RELAX * dz;
            }
            if dz.abs() > error {
                error = dz.abs();
                index = Some(i);
            }
        }
        (error, index)
    }

    /// Halve the stage change of every coupled pool.
    pub(crate) fn halve_changes(&mut self) {
        for &(i, _) in &self.coupled_rows {
            self.states[i].dz *= 0.5;
        }
    }

    /// Whether the stages stay finite when [`Self::update_deltas`] applies `x`.
    pub(crate) fn update_is_finite(&self, x: &[f32], first: bool) -> bool {
        self.coupled_rows.iter().all(|&(i, row)| {
            let state = &self.states[i];
            let dz = x[row - 1];
            let change = if first {
                dz
            } else {
                state.dz + crate::engine::RELAX * dz
            };
            dz.is_finite() && state.stage_after(change).is_finite()
        })
    }

    /// Whether [`Self::commit_coupled_stages`] would accept finite stages.
    pub(crate) fn changes_are_finite(&self) -> bool {
        let mut states = self.coupled_rows.iter().map(|&(i, _)| &self.states[i]);
        states.all(|state| state.stage_after(state.dz).is_finite())
    }

    pub(crate) fn save(&mut self) {
        if !self.coupled_rows.is_empty() {
            self.best_states.copy_from_slice(&self.states);
            self.best_connections
                .copy_from_slice(&self.connection_values);
            for (best, current) in self.best_reach_values.iter_mut().zip(&self.reach_values) {
                best.copy_from_slice(current);
            }
            for (best, current) in self
                .best_lateral_values
                .iter_mut()
                .zip(&self.lateral_values)
            {
                best.copy_from_slice(current);
            }
        }
    }

    pub(crate) fn restore(&mut self) {
        if !self.coupled_rows.is_empty() {
            self.states.copy_from_slice(&self.best_states);
            self.connection_values
                .copy_from_slice(&self.best_connections);
            for (current, best) in self.reach_values.iter_mut().zip(&self.best_reach_values) {
                current.copy_from_slice(best);
            }
            for (current, best) in self
                .lateral_values
                .iter_mut()
                .zip(&self.best_lateral_values)
            {
                current.copy_from_slice(best);
            }
        }
    }

    pub(crate) fn commit_coupled_stages(&mut self) {
        for &(i, _) in &self.coupled_rows {
            let pool = &self.models[i];
            let state = &mut self.states[i];
            state.precise_stage =
                (state.precise_stage + f64::from(state.dz)).max(f64::from(pool.minimum));
            state.stage = state.precise_stage as f32;
        }
    }

    pub(crate) fn step(&mut self, t: f32, dt_s: f64, time: Option<usize>) -> f64 {
        let mut total = 0.0;
        for (model, state) in self.models.iter().zip(&mut self.states) {
            if model.row.is_none() {
                total += model.step(state, t, dt_s);
            } else if !model.inflows.is_empty() {
                total += f64::from(state.hydrograph);
            }
            if let Some(n) = time {
                state.update_extrema(n);
            }
        }
        total
    }

    pub(crate) fn starting_volume(&mut self) -> f64 {
        self.models
            .iter()
            .zip(&mut self.states)
            .map(|(model, state)| {
                state.start_volume = model.accounting_volume_at(state.stage);
                f64::from(state.start_volume)
            })
            .reduce(|total, volume| total + volume)
            .unwrap_or(0.0)
    }

    pub(crate) fn released_volume(&self) -> f64 {
        let mut released = 0.0;
        for (pool, state) in self.models.iter().zip(&self.states) {
            let final_volume = pool.accounting_volume_at(state.stage);
            if state.start_volume > final_volume {
                released += f64::from(state.start_volume);
                released -= f64::from(final_volume);
            }
        }
        released
    }

    pub(crate) fn total_volume(&self) -> f64 {
        self.models
            .iter()
            .zip(&self.states)
            .map(|(model, state)| f64::from(model.accounting_volume_at(state.stage)))
            .reduce(|total, volume| total + volume)
            .unwrap_or(0.0)
    }

    pub(crate) fn reset_coupled_extrema(&mut self, include_start: bool) {
        for (pool, state) in self.models.iter().zip(&mut self.states) {
            if pool.row.is_some() {
                let (min, max) = if include_start {
                    (state.stage, state.stage)
                } else {
                    (f32::INFINITY, f32::NEG_INFINITY)
                };
                state.minimum = (min, 0);
                state.maximum = (max, 0);
            }
        }
    }

    pub(crate) fn record(
        &self,
        results: &mut [PoolOutput],
        connections: &mut [ConnectionSeries],
        cadences: [bool; 3],
        hour: f32,
    ) {
        if !cadences.iter().any(|&active| active) {
            return;
        }
        for (pool, ((model, state), out)) in self
            .models
            .iter()
            .zip(&self.states)
            .zip(results)
            .enumerate()
        {
            let row = model.snapshot(state);
            for (values, flows) in [
                (self.reach_values.get(pool), &mut out.reach_flows),
                (self.lateral_values.get(pool), &mut out.lateral_flows),
            ] {
                let Some(values) = values else { continue };
                flows.resize_with(values.len(), Default::default);
                for (flow, series) in values.iter().zip(flows) {
                    for (active, samples) in cadences.into_iter().zip(series) {
                        if active {
                            samples.push(*flow);
                        }
                    }
                }
            }
            for (index, (active, series)) in cadences
                .into_iter()
                .zip([&mut out.base, &mut out.hydrograph, &mut out.profile])
                .enumerate()
            {
                if active {
                    series.push(row);
                    if model.row.is_some() {
                        out.end_stage[index].push(state.stage);
                        if !model.inflows.is_empty() {
                            out.hydrograph_inflow[index].push(state.hydrograph);
                        }
                    }
                }
            }
        }
        for ((weir, value), series) in self
            .weirs
            .iter()
            .zip(&self.connection_values)
            .zip(connections)
        {
            for (i, active) in cadences.into_iter().enumerate() {
                if active {
                    series.samples[i].push(*value);
                    if let Some(gate) = weir.gate() {
                        let opening = gate.schedule.opening_at(hour);
                        series.gate[i].push([0.0, opening]);
                        // Native Structure Variables report the receiving area for a closed,
                        // dry gate between level pools. The physical gate group flow is zero.
                        let total = if opening == 0.0 {
                            self.states[weir.pools[1]].area
                        } else {
                            0.0
                        };
                        series.gate_total[i].push(total);
                    }
                }
            }
        }
    }

    pub(crate) fn finalize(&self, results: &mut [PoolOutput]) {
        for (state, out) in self.states.iter().zip(results) {
            out.minimum = state.minimum;
            out.maximum = state.maximum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_that_heads_a_reach_starts_by_feeding_it() {
        let net = Network::new_with_storage(
            2,
            5,
            &[2, 4],
            &[1],
            &[2],
            &[5],
            &[0],
            &[1],
            &[0],
            &[1],
            &[0],
            &[0.0],
            &[0.0],
            1,
            &[5],
            &[1],
            &[-1],
        )
        .unwrap();
        let mut pool = Pool::level(10.0, 600.0);
        pool.inflows = vec![vec![(0.0, 1068.5), (1.0, 1068.5)]];
        let pools = [pool];
        let mut run = PoolRun::new_with_network(&pools, &[], &net, std::iter::empty());
        run.seed_reach_heads(&net, &[1068.0, 1000.0]);
        let state = run.states[0];
        assert_eq!(
            (state.inflow, state.outflow, state.net),
            (1068.5, 1068.0, 0.5)
        );
        assert_eq!(run.reach_values, [[-1068.0]]);
    }

    #[test]
    fn stepping_back_halves_the_change_of_a_coupled_pool() {
        let net = Network::new_with_storage(
            2,
            5,
            &[2, 4],
            &[1],
            &[2],
            &[5],
            &[0],
            &[1],
            &[0],
            &[1],
            &[0],
            &[0.0],
            &[0.0],
            1,
            &[5],
            &[1],
            &[-1],
        )
        .unwrap();
        let mut pool = Pool::level(10.0, 600.0);
        pool.row = Some(5);
        let pools = [pool];
        let mut run = PoolRun::new_with_network(&pools, &[], &net, std::iter::empty());
        run.update_deltas(&[0.0, 0.0, 0.0, 0.0, 6.0], true);
        run.halve_changes();
        run.halve_changes();
        assert_eq!(run.states[0].dz, 1.5);
    }
}
