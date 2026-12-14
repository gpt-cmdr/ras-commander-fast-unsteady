//! Prescribed, stage-referenced sluice gates between a reach and a level pool.

use crate::{Refusal, libm::powf, structure_gate::GateSchedule, structure_path::interpolate};
use fast_unsteady_bundle::Bundle;

const ATTR: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";

#[derive(Debug, Clone)]
struct Opening {
    station: f32,
    segment: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct Group {
    pub name: String,
    width: f32,
    height: f32,
    invert: f32,
    sluice: f32,
    orifice: f32,
    schedule: GateSchedule,
    openings: Vec<Opening>,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Transfer {
    pub discharge: f32,
    pub river_slope: f32,
    pub pool_slope: f32,
}

impl Transfer {
    pub(crate) fn add(&mut self, other: Self) {
        self.discharge += other.discharge;
        self.river_slope += other.river_slope;
        self.pool_slope += other.pool_slope;
    }
}

impl Group {
    pub(crate) fn stations(&self) -> impl Iterator<Item = f32> + '_ {
        self.openings.iter().map(|opening| opening.station)
    }

    /// Return the group output and offer each opening's signed continuity terms in source order.
    pub(crate) fn evaluate(
        &self,
        hour: f32,
        tailwater: f32,
        gravity: f32,
        river_stage: impl Fn(usize, f32) -> f32,
        mut apply: impl FnMut(usize, Transfer),
    ) -> Result<[f32; 6], Refusal> {
        let opening = self.schedule.opening_at(hour).min(self.height);
        let mut signed_total = 0.0;
        let mut absolute_total = 0.0;
        let mut weighted_submergence = 0.0;
        let mut last_stage = 0.0;
        let mut total_area = 0.0;
        for p in &self.openings {
            last_stage = river_stage(p.segment, p.station);
            let (response, submergence) =
                self.discharge(opening, last_stage, tailwater, gravity)?;
            apply(p.segment, response);
            let magnitude = response.discharge.abs();
            signed_total += response.discharge;
            absolute_total += magnitude;
            weighted_submergence += submergence * magnitude;
            if magnitude > 0.0 {
                let water = last_stage.max(tailwater);
                total_area +=
                    ((self.invert + opening).min(water) - self.invert).max(0.0) * self.width;
            }
        }
        let submergence = if absolute_total > 0.0 {
            weighted_submergence / absolute_total
        } else {
            0.0
        };
        Ok([
            signed_total,
            opening,
            last_stage,
            tailwater,
            total_area / self.openings.len() as f32,
            submergence,
        ])
    }

    fn discharge(
        &self,
        opening: f32,
        river: f32,
        pool: f32,
        gravity: f32,
    ) -> Result<(Transfer, f32), Refusal> {
        let reverse = river < pool;
        let (high, low) = if reverse {
            (pool, river)
        } else {
            (river, pool)
        };
        let head = high - self.invert;
        if opening == 0.0 || head <= 0.0 {
            return Ok((Transfer::default(), 0.0));
        }
        if head < opening * 1.25 {
            return Err(Refusal::unsupported(
                "structure.lateral_gate_weir_transition",
                format!("gate {:?} entered the shallow open-gate regime", self.name),
                "P2",
            ));
        }
        let gravity2 = gravity + gravity;
        let sub = (low - self.invert).max(0.0) / head;
        let mut free = (0.0, 0.0);
        let mut orifice = (0.0, 0.0);
        if sub < 0.8 {
            let (coef, h) = if sub >= 0.67 {
                (powf(3.0, 0.5), high - low)
            } else {
                (1.0, head)
            };
            if h > 0.001 {
                let q =
                    coef * powf(gravity2, 0.5) * self.sluice * self.width * opening * powf(h, 0.5);
                free = (q, (q * 0.5) / h);
            }
        }
        if sub > 0.67 {
            let mut h = high - low;
            if sub > 0.95 {
                let fraction = interpolate(0.95, 1.0, sub, 0.0, 1.0).clamp(0.0, 1.0);
                h = h * (1.0 - fraction) + h * fraction;
            }
            if h > 0.001 {
                let q = self.orifice * (self.width * opening) * powf(h * gravity2, 0.5);
                orifice = (q, (q * 0.5) / h);
            }
        }
        let (q, up, down) = match (free.0 > 0.0, orifice.0 > 0.0) {
            (true, true) => {
                let q = interpolate(0.67, 0.8, sub, free.0, orifice.0);
                let slope = interpolate(0.67, 0.8, sub, free.1, orifice.1);
                (q, slope, -slope)
            }
            (true, false) => (free.0, free.1, 0.0),
            _ => (orifice.0, orifice.1, -orifice.1),
        };
        let terms = if reverse {
            Transfer {
                discharge: -q,
                river_slope: -down,
                pool_slope: -up,
            }
        } else {
            Transfer {
                discharge: q,
                river_slope: up,
                pool_slope: down,
            }
        };
        Ok((terms, sub))
    }
}

/// Weight of the initial flow during native US_FLOW_GET_TIME_DELTA warm-up.
pub(crate) fn warmup_initial_ratio(steps: u32, elapsed: u32) -> f32 {
    if steps < 10 {
        return 0.0;
    }
    let split = steps / 3;
    let remaining = steps - elapsed - 1;
    if remaining < split {
        return 0.0;
    }
    let ratio = powf((remaining - split) as f32, 0.3) / powf((steps - split) as f32, 0.3);
    if ratio >= 0.9 {
        let excess = ratio - 0.9;
        (powf(ratio, 0.5) * excess) / 0.1 + (1.0 - excess / 0.1) * ratio
    } else {
        ratio * (((remaining - split) as f32) / split as f32).min(1.0)
    }
}

pub(crate) fn read(
    bundle: &Bundle,
    stations: &[f32],
    structure_id: usize,
) -> Result<Vec<Group>, Refusal> {
    let h = &bundle.h5;
    let root = "Geometry/Structures/Attributes";
    let n = h.compound_number(root, "Gate Groups")?[structure_id] as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    let invalid = |problem: &str| Refusal::invalid(format!("lateral gates: {problem}"));
    let name = h.compound_strings(ATTR, &["Name", "Spillway Shape", "User Curve Set"])?;
    let members = ["Width", "Height", "Invert", "Sluice Coef", "Orifice Coef"]
        .map(|k| h.compound_f32(ATTR, k))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let controls = [
        "Structure ID",
        "Method",
        "Use Momentum",
        "Head Reference",
        "Openings",
    ]
    .map(|k| h.compound_number(ATTR, k))
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    if members.iter().any(|a| a.len() != name.len())
        || controls.iter().any(|a| a.len() != name.len())
    {
        return Err(invalid("inconsistent gate group attributes"));
    }
    let group_rows: Vec<_> = controls[0]
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == structure_id as f64).then_some(i))
        .collect();
    if group_rows.len() != n {
        return Err(invalid("gate group count does not match the geometry"));
    }
    let group_ids = h.compound_number(OPENINGS, "Gate Group ID")?;
    let structure_ids = h.compound_number(OPENINGS, "Structure ID")?;
    let offsets = h.compound_f32(OPENINGS, "Station")?;
    if group_ids.len() != offsets.len() || group_ids.len() != structure_ids.len() {
        return Err(invalid("inconsistent opening attributes"));
    }
    let sidecar = std::fs::read_to_string(&bundle.summary.boundary_sidecar.path)
        .map_err(|error| Refusal::invalid(error.to_string()))?;
    let mut schedules = crate::structure_gate::read_gate_schedules(&sidecar)?;
    let schematic = h.compound_number(root, "SNN ID")?[structure_id] as usize;
    let mut schedules = schedules
        .remove(&schematic)
        .ok_or_else(|| invalid("missing gate schedules"))?;
    if schedules.len() != n {
        return Err(invalid("missing prescribed openings"));
    }
    let mut groups = Vec::with_capacity(n);
    for i in group_rows {
        if name[i][1] != "Broad Crested"
            || !name[i][2].is_empty()
            || controls[1..4].iter().any(|field| field[i] != 0.0)
        {
            return Err(Refusal::unsupported(
                "structure.lateral_gate_type",
                format!(
                    "gate {:?} requires a standard stage-referenced sluice",
                    name[i][0]
                ),
                "P2",
            ));
        }
        let [width, height, invert, sluice, orifice] = std::array::from_fn(|j| members[j][i]);
        if !invert.is_finite()
            || [width, height, sluice, orifice]
                .into_iter()
                .any(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(invalid("invalid dimensions or coefficients"));
        }
        let mut openings = Vec::new();
        for (j, &station) in offsets.iter().enumerate() {
            if group_ids[j] != i as f64 || structure_ids[j] != structure_id as f64 {
                continue;
            }
            if !station.is_finite()
                || station < stations[0]
                || station >= stations[stations.len() - 1]
            {
                return Err(invalid("gate station is outside the lateral structure"));
            }
            let segment = stations.partition_point(|&x| x <= station) - 1;
            openings.push(Opening { station, segment });
        }
        if openings.is_empty() || openings.len() as f64 != controls[4][i] {
            return Err(invalid("gate opening count does not match the geometry"));
        }
        let label = name[i][0].clone();
        let schedule = schedules
            .remove(&label)
            .ok_or_else(|| invalid("unknown gate schedule"))?;
        groups.push(Group {
            name: label,
            width,
            height,
            invert,
            sluice,
            orifice,
            schedule,
            openings,
        });
    }
    Ok(groups)
}
