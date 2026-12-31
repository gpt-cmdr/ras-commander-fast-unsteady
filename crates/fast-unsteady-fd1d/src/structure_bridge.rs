//! River-crossing row assembly from preprocessor rating families.

use crate::Refusal;
use crate::assemble::{Assembler, Iterate, NodeQ};
use crate::htab::XsProps;
use crate::model::Model;
use crate::network::Network;
use crate::structure_rating::{
    LowTailwaterGap, OutsideRating, RatingFamily, read_families, read_river_boundaries,
};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;
use serde::Serialize;
use std::cell::Cell;
use std::collections::BTreeMap;

/// One count per out-of-range lookup. The four cause counts can overlap.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct RatingCounts {
    pub trials: u64,
    pub accepted: u64,
    pub high_tailwater: u64,
    pub low_tailwater: u64,
    pub free_flow: u64,
    pub submerged_flow: u64,
}

impl RatingCounts {
    fn record(counter: &Cell<Self>, outside: OutsideRating, trial: bool) {
        if outside == OutsideRating::default() {
            return;
        }
        let mut tally = counter.get();
        tally.trials += u64::from(trial);
        tally.accepted += u64::from(!trial);
        tally.high_tailwater += u64::from(outside.high_tailwater);
        tally.low_tailwater += u64::from(outside.low_tailwater);
        tally.free_flow += u64::from(outside.free_flow);
        tally.submerged_flow += u64::from(outside.submerged_flow);
        counter.set(tally);
    }
}

impl Bridge {
    pub(crate) fn rating_counts(&self, state: &Assembler) -> RatingCounts {
        state.rating_counts[self.upstream].get()
    }

    fn record_range(&self, state: &Assembler, flows: [f32; 2], tailwater: f32, trial: bool) {
        let index = &state.curve_index[self.upstream];
        let outside = self.family.outside_rating(
            flows,
            tailwater,
            (index.get() != 0).then_some(index),
            self.low_tailwater_lookup,
        );
        RatingCounts::record(&state.rating_counts[self.upstream], outside, trial);
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct Bridge {
    pub(crate) upstream: usize,
    pub(crate) downstream: usize,
    pub(crate) schematic_node: usize,
    pub(crate) label: String,
    #[serde(skip)]
    river: String,
    #[serde(skip)]
    reach: String,
    #[serde(skip)]
    station: String,
    pub(crate) kind: fast_unsteady_results::CrossingKind,
    #[serde(skip)]
    family: RatingFamily,
    /// [`LOW_TAILWATER_LOOKUP_ENV`] as it was when the crossing was read.
    #[serde(skip)]
    low_tailwater_lookup: bool,
    /// HEC-RAS 6.6 rules: a reversed trial flow may stand on the free-flow curve.
    hecras_6_6: bool,
}

/// Assumption switch, on by default: below the lowest submerged curve of its rating family a
/// crossing takes the free-flow row or the headwater extrapolated from the two lowest curves, and
/// the run-time stop `structure.bridge_family_gap_state` does not apply. `0` restores the stop.
/// No solve has confirmed it against HEC-RAS results.
pub const LOW_TAILWATER_LOOKUP_ENV: &str = "FAST_UNSTEADY_LOW_TAILWATER_LOOKUP";

/// Whether [`LOW_TAILWATER_LOOKUP_ENV`] leaves the assumption on. The solve receipt records the
/// answer.
pub fn low_tailwater_lookup_from_env() -> Result<bool, String> {
    parse_low_tailwater_lookup(std::env::var_os(LOW_TAILWATER_LOOKUP_ENV).as_deref())
}

/// Unset, empty or `1` is on and `0` is off; anything else is an error.
fn parse_low_tailwater_lookup(value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value.map(|v| v.to_str()) {
        None | Some(Some("" | "1")) => Ok(true),
        Some(Some("0")) => Ok(false),
        Some(_) => Err(format!(
            "{LOW_TAILWATER_LOOKUP_ENV} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// Whether the internal boundary types (`IBCTYP`) of a plan with rated crossings are ones the
/// reach can solve: river crossings (5) with inline structures (2), or crossings beside the
/// types the caller has already validated.
fn crossing_types_supported(types: &[i32], validated: &[i32]) -> bool {
    types.iter().all(|&v| matches!(v, 2 | 5))
        || types.iter().all(|v| *v == 5 || validated.contains(v))
}

/// The boundary types a layout validates when it reads its lateral weirs.
pub(crate) const VALIDATED_LATERALS: &[i32] = &[3];
/// The boundary types of a storage-area network: inline structures, lateral weirs and
/// linear-routing connections between storage areas.
pub(crate) const VALIDATED_NETWORK: &[i32] = &[2, 3, 8];
/// The same for the HEC-RAS 6.6 structure network, which adds rated connections between
/// storage areas.
pub(crate) const VALIDATED_NETWORK_66: &[i32] = &[2, 3, 8, 9];

impl Bridge {
    pub(crate) fn read(bundle: &Bundle, net: &Network) -> Result<BTreeMap<usize, Self>, Refusal> {
        Self::read_beside(bundle, net, &[])
    }

    /// Read the crossings of a plan whose other internal boundaries are of the `validated`
    /// types.
    pub(crate) fn read_beside(
        bundle: &Bundle,
        net: &Network,
        validated: &[i32],
    ) -> Result<BTreeMap<usize, Self>, Refusal> {
        let connections = read_river_boundaries(bundle)?;
        let mut out = BTreeMap::new();
        if connections.is_empty() {
            return Ok(out);
        }
        let h = &bundle.h5;
        let types = h.i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")?.1;
        if !crossing_types_supported(&types, validated)
            && !fast_unsteady_bundle::storage_connection::compound_river_storage_supported(h)?
        {
            return Err(Refusal::unsupported(
                "geometry.internal_boundary",
                "mixed river crossing and other structure types",
                "P2",
            ));
        }
        let ibc = h.i32_array("Geometry/GeomPreprocess/NODE2ICS/NODE2IBC")?.1;
        let nrc = h.i32_array("Geometry/GeomPreprocess/NODE2ICS/NODE2NRC")?.1;
        let rated = types.iter().filter(|&&kind| matches!(kind, 5 | 9)).count();
        if ibc.len() != nrc.len()
            || ibc.iter().filter(|&&v| v != 0).count() != types.len()
            || nrc.iter().filter(|&&v| v != 0).count() != rated
            || connections
                .iter()
                .any(|c| ibc.get(c.schematic_node) != Some(&(c.boundary_index as i32 + 1)))
        {
            return Err(Refusal::invalid("inconsistent river crossing lookups"));
        }
        let mut families = read_families(bundle)?;
        let low_tailwater_lookup = low_tailwater_lookup_from_env().map_err(Refusal::invalid)?;
        let nodes = bundle.h5.compound_strings(
            "Geometry/GeomPreprocess/Node Info/Node Attributes",
            &["River", "Reach", "Station", "Type"],
        )?;
        for c in connections {
            if !net
                .reaches
                .iter()
                .any(|r| r.first <= c.upstream && c.downstream <= r.last)
            {
                return Err(Refusal::unsupported(
                    "geometry.internal_boundary",
                    "bridge crosses a reach boundary",
                    "P2",
                ));
            }
            let family = families
                .remove(&c.family_number)
                .ok_or_else(|| Refusal::invalid(format!("missing family {}", c.family_number)))?;
            let info = nodes
                .get(c.schematic_node)
                .ok_or_else(|| Refusal::invalid("missing crossing node"))?;
            let kind = match info[3].as_str() {
                "Bridge" => fast_unsteady_results::CrossingKind::Bridge,
                "Culvert" => fast_unsteady_results::CrossingKind::Culvert,
                "Multiple Opening" => fast_unsteady_results::CrossingKind::MultipleOpening,
                _ => {
                    return Err(Refusal::unsupported(
                        "geometry.internal_boundary",
                        &info[3],
                        "P2",
                    ));
                }
            };
            let bridge = Self {
                upstream: c.upstream,
                downstream: c.downstream,
                schematic_node: c.schematic_node,
                label: info[..3].join(" "),
                river: info[0].clone(),
                reach: info[1].clone(),
                station: info[2].clone(),
                kind,
                family,
                low_tailwater_lookup,
                hecras_6_6: bundle.summary.ruleset
                    == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66),
            };
            if out.insert(bridge.upstream, bridge).is_some() {
                return Err(Refusal::invalid("multiple structure rows for a section"));
            }
        }
        Ok(out)
    }

    pub(crate) fn initial_headwater(&self, flow: f32, tailwater: f32) -> Option<f32> {
        self.family
            .initial_headwater(flow, tailwater, self.low_tailwater_lookup)
    }

    /// The stored curve index the initial condition leaves at this crossing, from the stage of
    /// the hydraulically downstream section. `stages` are upstream first, as `flows`.
    pub(crate) fn seed_curve_index(&self, flow: f32, stages: [f32; 2]) -> u32 {
        let tailwater = if flow < 0.0 { stages[0] } else { stages[1] };
        self.family.seed_curve_index(tailwater)
    }

    /// The gap state of this crossing at the given section flows and stages (upstream first),
    /// read as `momentum` reads them: the free-flow curve at the upstream section's magnitude
    /// and the tailwater at the hydraulically downstream section.
    fn low_tailwater_gap(&self, flows: [f32; 2], stages: [f32; 2]) -> Option<LowTailwaterGap> {
        // With the assumption on, the state takes the extrapolated headwater instead.
        if self.low_tailwater_lookup {
            return None;
        }
        let reverse = flows[0] < 0.0;
        if reverse != (flows[1] < 0.0) {
            return None;
        }
        let tailwater = if reverse { stages[0] } else { stages[1] };
        let flow = flows[0].abs().max(0.001);
        self.family.low_tailwater_gap(flow, tailwater)
    }

    fn gap_refusal(&self, found: LowTailwaterGap, flow: f32, hour: Option<f32>) -> Refusal {
        let when = match hour {
            Some(hour) => format!("time step to simulation hour {hour:.4}"),
            None => "IC (initial condition)".to_owned(),
        };
        Refusal::unsupported(
            "structure.bridge_family_gap_state",
            format!(
                "crossing river \"{river}\", reach \"{reach}\", RS {station}, {when}: tailwater \
                 (TW) {tailwater} ft is above the free-flow headwater (HW) {free} ft at {flow} \
                 cfs and below the first submerged curve's TW {lowest} ft; the preprocessor \
                 table has no entry for this state and the free-flow curve is not valid in it; \
                 result not produced",
                river = self.river,
                reach = self.reach,
                station = self.station,
                tailwater = found.tailwater,
                lowest = found.lowest_curve,
                free = found.free_headwater,
            ),
            "P2",
        )
    }

    pub(crate) fn assemble(
        &self,
        m: &Model,
        state: &Assembler,
        it: &Iterate,
        slots: [u32; 8],
        sys: &mut SkylineSystem,
    ) -> bool {
        let i = self.upstream;
        let j = self.downstream;
        let q = [state.q[i], state.q[j]];
        let z = [state.z[i], state.z[j]];
        let Some((coefficients, rhs)) = self.momentum(m, state, q, z, it.theta) else {
            return false;
        };
        let row = m.net.col_z(i);
        let [qu, _, qd, _, mu, zu, md, zd] = slots.map(|x| x as usize);
        sys.a[qu] = -it.theta;
        sys.a[qd] = it.theta;
        sys.rhs[row - 1] = q[0] - q[1];
        for (slot, coef) in [mu, zu, md, zd].into_iter().zip(coefficients) {
            sys.a[slot] = coef;
        }
        sys.rhs[row] = rhs;
        true
    }

    fn momentum(
        &self,
        m: &Model,
        state: &Assembler,
        q: [f32; 2],
        z: [f32; 2],
        theta: f32,
    ) -> Option<([f32; 4], f32)> {
        let reverse = q[0] < 0.0;
        if reverse != (q[1] < 0.0) {
            return None;
        }
        let ([i, j], [qin, qout], [zu, zd]) = if reverse {
            (
                [self.downstream, self.upstream],
                [-q[1], -q[0]],
                [z[1], z[0]],
            )
        } else {
            ([self.upstream, self.downstream], q, z)
        };
        let length = m.len_ch[self.upstream];
        let gravity = m.params.gravity;
        // Native rows read the free-flow curve and the momentum flux at the geometric upstream
        // section's |Q| and the submerged family at the downstream section's |Q|, in either
        // direction of flow.
        let (qu, qd) = if reverse {
            (qout.max(0.001), qin.max(0.001))
        } else {
            (qin.max(0.001), qout.max(0.001))
        };
        self.record_range(state, [qu, qd], zd, true);
        let (free, free_slope) = self.family.free_headwater(qu);
        let curve_index = m
            .bridge_curve_memory
            .then(|| &state.curve_index[self.upstream]);
        let submerged = self.family.crossing_submerged_headwater(
            qd,
            zd,
            free,
            curve_index,
            self.low_tailwater_lookup,
        );
        let Some(s) = submerged.filter(|s| s.elevation > free) else {
            return if !reverse {
                Some(([free_slope, -1.0, 0.0, 0.0], zu - free))
            } else {
                // The free-flow curve gives the stage of the section the flow comes from.
                self.hecras_6_6
                    .then_some(([-free_slope, 0.0, 0.0, -1.0], zu - free))
            };
        };
        if length <= 0.0 {
            return None;
        }
        let section = |i: usize, q| CrossingSection::new(&state.props[i], &state.node[i], q);
        let [u, d] = [section(i, qin), section(j, qout)];
        let inv = 1.0 / length;
        let weighted = theta * inv;
        let area = (u.area + d.area) * 0.5;
        let headloss = s.elevation - zd;
        let delta = zd - zu;
        let u_q = -(u.velocity * weighted * u.beta);
        let d_q = d.velocity * weighted * d.beta + weighted * gravity * area * s.flow_slope;
        let u_z = -(gravity * area * weighted)
            + 0.5 * gravity * delta * u.width * weighted
            + 0.5 * weighted * gravity * u.width * headloss;
        let d_z = gravity * area * weighted
            + 0.5 * gravity * delta * d.width * weighted
            + 0.5 * weighted * gravity * d.width * headloss
            + weighted * gravity * area * 0.5 * s.tailwater_slope;
        let rhs = -((d.velocity * d.beta * qu - u.velocity * u.beta * qu) * inv
            + gravity * area * delta * inv
            + gravity * area * headloss * inv);
        // Restore the fixed geometric column order and the reach's momentum orientation.
        Some(if reverse {
            ([d_q, -d_z, u_q, -u_z], -rhs)
        } else {
            ([u_q, u_z, d_q, d_z], rhs)
        })
    }
}

/// Ends the solve when an accepted crossing state falls in the gap of its rating table (see
/// [`LowTailwaterGap`]): there the table has no submerged entry and the free-flow curve is not
/// the control. [`LOW_TAILWATER_LOOKUP_ENV`] turns the stop off. `stages` are the accepted upstream and
/// downstream stages of each crossing in map order, `flow` the accepted discharge at a section,
/// and `hour` the step's simulation hour, or None for the initial condition.
pub(crate) fn check_accepted_crossings(
    bridges: &BTreeMap<usize, Bridge>,
    stages: &[[f32; 2]],
    state: &Assembler,
    flow: impl Fn(usize) -> f32,
    hour: Option<f32>,
) -> Result<(), Refusal> {
    for (bridge, &pair) in bridges.values().zip(stages) {
        let flows = [flow(bridge.upstream), flow(bridge.downstream)];
        let reverse = flows[0] < 0.0;
        if reverse == (flows[1] < 0.0) {
            let tailwater = if reverse { pair[0] } else { pair[1] };
            let magnitudes = flows.map(|q| q.abs().max(0.001));
            bridge.record_range(state, magnitudes, tailwater, false);
        }
        if let Some(found) = bridge.low_tailwater_gap(flows, pair) {
            return Err(bridge.gap_refusal(found, flows[0].abs(), hour));
        }
    }
    Ok(())
}

struct CrossingSection {
    area: f32,
    width: f32,
    velocity: f32,
    beta: f32,
}

impl CrossingSection {
    fn new(p: &XsProps, node: &NodeQ, q: f32) -> Self {
        if q >= 0.001 && node.k != 0.0 && p.a1 != 0.0 {
            // The crossing and regular segment use the same two-zone quantities in this regime.
            return Self {
                area: node.a,
                width: node.b,
                velocity: node.v.abs(),
                beta: node.beta,
            };
        }
        let q = q.max(0.001);
        let k = p.k1 + p.k2;
        let f = if k == 0.0 { 1.0 } else { p.k1 / k };
        let area = p.a2 + p.a1;
        let ob = (1.0 - f) * q;
        let channel = f * q;
        let beta = if p.a1 == 0.0 {
            0.0
        } else {
            ((ob * ob) / p.a2 + (channel * channel) / p.a1) / ((q * q) / area)
        };
        Self {
            area,
            width: p.b1 + p.b2,
            velocity: q / area,
            beta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One crossing between sections 3 and 4 on the example family: at 2,000 cfs the free-flow
    /// headwater is about 547.2 ft and the lowest submerged curve starts at 548 ft.
    fn check_with(
        low_tailwater_lookup: bool,
        stages: [f32; 2],
        flows: [f32; 2],
        hour: Option<f32>,
    ) -> Result<(), Refusal> {
        let bridge = Bridge {
            upstream: 3,
            downstream: 4,
            schematic_node: 7,
            label: "Bald Eagle Loc Hav 23828".to_owned(),
            river: "Bald Eagle".to_owned(),
            reach: "Loc Hav".to_owned(),
            station: "23828".to_owned(),
            kind: fast_unsteady_results::CrossingKind::Bridge,
            family: RatingFamily::gap_example(),
            low_tailwater_lookup,
            hecras_6_6: false,
        };
        let bridges = BTreeMap::from([(3, bridge)]);
        check_accepted_crossings(
            &bridges,
            &[stages],
            &Assembler::new(5),
            |i| flows[i - 3],
            hour,
        )
    }

    fn check(stages: [f32; 2], flows: [f32; 2], hour: Option<f32>) -> Result<(), Refusal> {
        check_with(false, stages, flows, hour)
    }

    #[test]
    fn the_low_tailwater_lookup_turns_the_stop_off() {
        assert!(check_with(true, [547.0, 547.9], [2000.0, 2000.0], Some(1.5)).is_ok());
        assert!(check_with(true, [547.0, 547.9], [2000.0, 2000.0], None).is_ok());
    }

    #[test]
    fn the_low_tailwater_switch_is_on_unless_set_to_zero() {
        use std::ffi::OsStr;
        for value in [None, Some(OsStr::new("")), Some(OsStr::new("1"))] {
            assert_eq!(parse_low_tailwater_lookup(value), Ok(true));
        }
        assert_eq!(parse_low_tailwater_lookup(Some(OsStr::new("0"))), Ok(false));
        assert!(parse_low_tailwater_lookup(Some(OsStr::new("yes"))).is_err());
    }

    /// The full refusal text for the example crossing at 547.9 ft tailwater and 2,000 cfs; the
    /// free-flow headwater is read from the family, not typed in.
    fn expected_detail(when: &str) -> String {
        let free = RatingFamily::gap_example().free_headwater(2000.0).0;
        format!(
            "crossing river \"Bald Eagle\", reach \"Loc Hav\", RS 23828, {when}: tailwater (TW) \
             547.9 ft is above the free-flow headwater (HW) {free} ft at 2000 cfs and below the \
             first submerged curve's TW 548 ft; the preprocessor table has no entry for this \
             state and the free-flow curve is not valid in it; result not produced"
        )
    }

    #[test]
    fn an_accepted_gap_state_ends_the_solve_with_the_typed_failure() {
        let found = check([547.0, 547.9], [2000.0, 2000.0], Some(1.5));
        let refusal = found.expect_err("gap state");
        assert_eq!(refusal.feature, "structure.bridge_family_gap_state");
        assert!(!refusal.invalid);
        assert_eq!(
            refusal.detail,
            expected_detail("time step to simulation hour 1.5000")
        );
    }

    #[test]
    fn the_initial_condition_failure_names_the_initial_condition() {
        let found = check([547.0, 547.9], [2000.0, 2000.0], None);
        let refusal = found.expect_err("gap state");
        assert_eq!(refusal.feature, "structure.bridge_family_gap_state");
        assert_eq!(refusal.detail, expected_detail("IC (initial condition)"));
    }

    #[test]
    fn covered_states_pass_the_accepted_state_check() {
        // Free flow controls: the free headwater (547.84 ft at 2,400 cfs) is above the tailwater.
        assert!(check([548.0, 547.5], [2400.0, 2400.0], Some(1.0)).is_ok());
        // The tailwater is on the lowest submerged curve.
        assert!(check([549.0, 548.0], [2000.0, 2000.0], Some(1.0)).is_ok());
        // Sections that disagree on the direction of flow are not read.
        assert!(check([547.0, 547.9], [2000.0, -2000.0], Some(1.0)).is_ok());
    }

    #[test]
    fn reverse_flow_reads_the_tailwater_at_the_geometric_upstream_section() {
        let stages = [547.9, 546.0];
        assert!(check(stages, [2000.0, 2000.0], Some(1.0)).is_ok());
        let found = check(stages, [-2000.0, -2000.0], Some(1.0));
        let refusal = found.expect_err("reverse gap");
        assert_eq!(refusal.feature, "structure.bridge_family_gap_state");
    }
}

#[cfg(test)]
mod coupled_layout_types {
    use super::{VALIDATED_LATERALS, VALIDATED_NETWORK, crossing_types_supported};

    // IBCTYP rows of retained plans.
    const BE17B: [i32; 13] = [5, 3, 5, 3, 5, 3, 5, 3, 5, 3, 3, 5, 3];
    const BE13B2: [i32; 21] = [
        3, 3, 5, 3, 2, 3, 3, 5, 5, 3, 5, 3, 5, 3, 5, 3, 5, 3, 3, 5, 3,
    ];

    #[test]
    fn rated_crossings_beside_validated_laterals_are_accepted() {
        assert!(crossing_types_supported(&BE17B, VALIDATED_LATERALS));
        assert!(crossing_types_supported(&[3, 5], VALIDATED_LATERALS));
        // BE13b2 also carries an inline structure (type 2): still outside the coupled form.
        assert!(!crossing_types_supported(&BE13B2, VALIDATED_LATERALS));
        let without_inline: Vec<i32> = BE13B2.iter().copied().filter(|&v| v != 2).collect();
        assert!(crossing_types_supported(
            &without_inline,
            VALIDATED_LATERALS
        ));
    }

    #[test]
    fn a_storage_area_network_adds_inline_structures_and_pool_links() {
        assert!(crossing_types_supported(&BE13B2, VALIDATED_NETWORK));
        assert!(crossing_types_supported(
            &[8, 8, 3, 5, 3, 2, 3],
            VALIDATED_NETWORK
        ));
        // Pumps and rated pool connections are not part of it.
        assert!(!crossing_types_supported(&[7, 3, 5], VALIDATED_NETWORK));
        assert!(!crossing_types_supported(&[9, 3, 5], VALIDATED_NETWORK));
    }

    #[test]
    fn laterals_beside_crossings_stay_refused_unless_validated() {
        assert!(!crossing_types_supported(&BE17B, &[]));
        assert!(!crossing_types_supported(&[3, 5], &[]));
    }

    #[test]
    fn the_standalone_and_other_mixes_are_unchanged() {
        for validated in [&[][..], VALIDATED_LATERALS] {
            assert!(crossing_types_supported(&[5, 5], validated));
            assert!(crossing_types_supported(&[2, 5], validated));
            assert!(crossing_types_supported(&[2, 2, 5], validated));
            // An inline structure beside a lateral, or a pool connection beside a crossing.
            assert!(!crossing_types_supported(&[2, 3, 5], validated));
            assert!(!crossing_types_supported(&[9, 5], validated));
            assert!(!crossing_types_supported(&[3, 9, 5], validated));
        }
    }
}
