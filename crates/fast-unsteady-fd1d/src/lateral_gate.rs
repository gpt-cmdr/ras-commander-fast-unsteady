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

    /// The crest span `[station - width / 2, station + width / 2]` of each opening, in source
    /// order. Into a 2D area HEC-RAS 7.0.2 shares an opening between the tailwater cells its
    /// span crosses: on Muncie RS 7300 an 8 ft opening at 3600 or 3603 feeds cells 538 and 591
    /// across the 3599.85 face point, one at 3605 feeds cell 591 alone.
    pub(crate) fn opening_spans(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        let half = 0.5 * self.width;
        self.openings
            .iter()
            .map(move |opening| [opening.station - half, opening.station + half])
    }

    /// The gate invert elevation.
    pub(crate) fn invert(&self) -> f32 {
        self.invert
    }

    /// The number of openings of the group.
    pub(crate) fn opening_count(&self) -> usize {
        self.openings.len()
    }

    /// The saved segment holding each opening, in source order.
    pub(crate) fn segments(&self) -> impl Iterator<Item = usize> + '_ {
        self.openings.iter().map(|opening| opening.segment)
    }

    /// The mean opening station: HEC-RAS 7.0.2 reports a gated lateral's structure stages there
    /// (`Weir Sta for WS HW` 3300 for openings at 3000 and 3600).
    pub(crate) fn mean_station(&self) -> f32 {
        self.stations().sum::<f32>() / self.openings.len() as f32
    }

    /// The prescribed opening at `hour`, limited to the gate height.
    pub(crate) fn opening_at(&self, hour: f32) -> f32 {
        self.schedule.opening_at(hour).min(self.height)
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
        self.evaluate_openings(
            hour,
            gravity,
            |_| tailwater,
            river_stage,
            |_, segment, response| apply(segment, response),
        )
    }

    /// [`Self::evaluate`] with a tailwater stage of its own for each opening (by index in source
    /// order), as for a lateral into a 2D area, where each opening discharges into the cell
    /// beside it. `apply` receives the opening index, its segment and its continuity terms. The
    /// reported tailwater is the last opening's, like the reported headwater.
    pub(crate) fn evaluate_openings(
        &self,
        hour: f32,
        gravity: f32,
        tailwater: impl Fn(usize) -> f32,
        river_stage: impl Fn(usize, f32) -> f32,
        mut apply: impl FnMut(usize, usize, Transfer),
    ) -> Result<[f32; 6], Refusal> {
        let opening = self.opening_at(hour);
        let mut signed_total = 0.0;
        let mut absolute_total = 0.0;
        let mut weighted_submergence = 0.0;
        let mut last_stage = 0.0;
        let mut last_tailwater = 0.0;
        let mut total_area = 0.0;
        for (i, p) in self.openings.iter().enumerate() {
            last_stage = river_stage(p.segment, p.station);
            last_tailwater = tailwater(i);
            let (response, submergence) =
                self.discharge(opening, last_stage, last_tailwater, gravity)?;
            apply(i, p.segment, response);
            let magnitude = response.discharge.abs();
            signed_total += response.discharge;
            absolute_total += magnitude;
            weighted_submergence += submergence * magnitude;
            if magnitude > 0.0 {
                let water = last_stage.max(last_tailwater);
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
            last_tailwater,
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

/// The 6.6 weight raises *integer step counts* to the binary32 power 0.3.
/// A sweep of 0..=4096 through the 6.6 math runtime vs binary64 pow rounded
/// to binary32 gives six one-ulp differences. Keep these results local to
/// this ramp. Other exponents, releases and explicitly selected math
/// libraries retain their own rounding. See docs/libm.md.
fn ramp_power(count: u32, hecras_6_6: bool) -> f32 {
    if hecras_6_6 && matches!(crate::libm::source(), crate::libm::PowfSource::Rust) {
        let bits = match count {
            25 => 0x4028_1909,
            650 => 0x40df_5e9d,
            782 => 0x40ec_1bd6,
            1220 => 0x4106_e7ad,
            1903 => 0x411a_2724,
            3848 => 0x413e_690d,
            _ => return powf(count as f32, 0.3),
        };
        return f32::from_bits(bits);
    }
    powf(count as f32, 0.3)
}

/// Weight of the initial flow during the warm-up period.
pub(crate) fn warmup_initial_ratio(steps: u32, elapsed: u32, hecras_6_6: bool) -> f32 {
    if steps < 10 {
        return 0.0;
    }
    let split = steps / 3;
    let remaining = steps - elapsed - 1;
    if remaining < split {
        return 0.0;
    }
    let ratio = ramp_power(remaining - split, hecras_6_6) / ramp_power(steps - split, hecras_6_6);
    if ratio >= 0.9 {
        let excess = ratio - 0.9;
        (powf(ratio, 0.5) * excess) / 0.1 + (1.0 - excess / 0.1) * ratio
    } else {
        ratio * (((remaining - split) as f32) / split as f32).min(1.0)
    }
}

#[cfg(test)]
mod warmup_tests {
    use super::*;

    #[test]
    fn native_integer_powers_enter_both_sides_of_the_warmup_ratio() {
        // Synthetic schedules. The first exercises the denominator, the
        // second the numerator. No hydraulic fixture is needed.
        if matches!(crate::libm::source(), crate::libm::PowfSource::Rust) {
            assert_eq!(warmup_initial_ratio(37, 9, true).to_bits(), 0x3f5b_a075);
            assert_eq!(warmup_initial_ratio(57, 12, true).to_bits(), 0x3f61_c7df);
            assert_eq!(warmup_initial_ratio(37, 9, false).to_bits(), 0x3f5b_a076);
            assert_eq!(warmup_initial_ratio(57, 12, false).to_bits(), 0x3f61_c7dd);
        }
        assert_eq!(warmup_initial_ratio(9, 0, true), 0.0);
        assert_eq!(warmup_initial_ratio(37, 36, true), 0.0);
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
    let controls = ["Structure ID", "Method", "Head Reference", "Openings"]
        .map(|k| h.compound_number(ATTR, k))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let momentum = h.momentum_option(ATTR)?;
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
            || controls[1..3].iter().any(|field| field[i] != 0.0)
            || momentum.get(i) != Some(&0.0)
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
        if openings.is_empty() || openings.len() as f64 != controls[3][i] {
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

#[cfg(test)]
mod opening_tests {
    use super::{Group, Opening};
    use crate::structure_gate::GateSchedule;

    const GRAVITY: f32 = 32.174;

    /// The Muncie RS 7300 fixture gate: 8 ft by 6 ft, invert 929.5, sluice 0.65, orifice 0.8.
    fn group(stations: &[f32], opening: f32) -> Group {
        Group {
            name: "Gate #1".into(),
            width: 8.0,
            height: 6.0,
            invert: 929.5,
            sluice: 0.65,
            orifice: 0.8,
            schedule: GateSchedule::constant(opening),
            openings: stations
                .iter()
                .enumerate()
                .map(|(segment, &station)| Opening { station, segment })
                .collect(),
        }
    }

    /// With one tailwater for every opening, the per-opening form is the pool form bit for bit.
    #[test]
    fn one_tailwater_for_every_opening_is_the_pool_form() {
        let gates = group(&[3000.0, 3600.0], 4.0);
        let stage = |segment: usize, _| 938.0 + 0.5 * segment as f32;
        let (mut pool, mut each) = (Vec::new(), Vec::new());
        let a = gates
            .evaluate(1.0, 936.0, GRAVITY, stage, |segment, t| {
                pool.push((segment, t.discharge, t.river_slope, t.pool_slope));
            })
            .unwrap();
        let b = gates
            .evaluate_openings(
                1.0,
                GRAVITY,
                |_| 936.0,
                stage,
                |_, segment, t| {
                    each.push((segment, t.discharge, t.river_slope, t.pool_slope));
                },
            )
            .unwrap();
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        assert_eq!(pool, each);
    }

    /// Each opening discharges against the cell beside it (lat-gate2-2d, row 288: one opening
    /// still flows into the area while the other flows back). The reported stages are the last
    /// opening's and the submergence is weighted by each opening's flow.
    #[test]
    fn each_opening_discharges_against_its_own_tailwater() {
        let gates = group(&[3000.0, 3600.0], 4.0);
        let tailwater = [931.0_f32, 941.2];
        let mut flows = [0.0_f32; 2];
        let values = gates
            .evaluate_openings(
                10.0,
                GRAVITY,
                |i| tailwater[i],
                |_, _| 940.5,
                |i, _, t| flows[i] = t.discharge,
            )
            .unwrap();
        let area = 8.0_f32 * 4.0;
        let free = 0.65 * area * (2.0 * GRAVITY * (940.5_f32 - 929.5)).sqrt();
        let back = 0.8 * area * (2.0 * GRAVITY * (941.2_f32 - 940.5)).sqrt();
        assert!((flows[0] - free).abs() <= 1e-4 * free, "{flows:?} {free}");
        assert!((flows[1] + back).abs() <= 1e-4 * back, "{flows:?} {back}");
        assert_eq!(values[0], flows[0] + flows[1]);
        assert_eq!(values[1], 4.0);
        assert_eq!([values[2], values[3]], [940.5, 941.2]);
        assert_eq!(values[4], area);
        let submergence = [(931.0_f32 - 929.5) / 11.0, 11.0 / 11.7];
        let weighted = (submergence[0] * flows[0].abs() + submergence[1] * flows[1].abs())
            / (flows[0].abs() + flows[1].abs());
        assert!((values[5] - weighted).abs() < 1e-4, "{values:?} {weighted}");
    }

    /// A closed gate passes nothing, and the report station is the mean opening station.
    #[test]
    fn a_closed_gate_passes_nothing() {
        let gates = group(&[3000.0, 3600.0], 0.0);
        assert_eq!(gates.mean_station(), 3300.0);
        assert_eq!(
            gates.opening_spans().collect::<Vec<_>>(),
            [[2996.0, 3004.0], [3596.0, 3604.0]]
        );
        let mut flows = [f32::NAN; 2];
        let values = gates
            .evaluate_openings(
                0.5,
                GRAVITY,
                |_| 935.0,
                |_, _| 940.0,
                |i, _, t| {
                    flows[i] = t.discharge;
                },
            )
            .unwrap();
        assert_eq!(flows, [0.0; 2]);
        assert_eq!([values[0], values[1], values[4], values[5]], [0.0; 4]);
    }
}
