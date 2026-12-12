//! Creek and river structure closures for the finite-difference system.

use crate::Refusal;
use crate::assemble::Iterate;
use crate::htab::XsProps;
use crate::libm::powf;
use crate::model::Model;
use crate::network::Network;
use crate::structure_gate::{
    ElevationControl, GateSchedule, read_elevation_controls, read_gate_schedules,
};
use crate::structure_inline::{
    GateFlow, OpenAirOverflow, SharpCrestCoefficient, closed_top_free_flow,
};
use crate::structure_input::SectionIndex;
use crate::structure_navigation::{Navigation, NavigationStep};
use crate::structure_observed::{ObservedInline, allocate_gate_flow};
use crate::structure_radial::{Ogee, RadialExponents, RadialGate};
use crate::structure_rules::InlineRules;
use crate::structure_user_gate::UserGateCurve;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_linalg::hec_skyline::SkylineSystem;

const IBC: &str = "Geometry/GeomPreprocess/IBC_CON";
const STRUCTURES: &str = "Geometry/Structures/Attributes";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";

/// An inline spillway with prescribed gate openings.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct InlineOverflow {
    pub(crate) upstream: usize,
    pub(crate) downstream: usize,
    pub(crate) schematic_node: usize,
    pub(crate) label: String,
    pub(crate) gate_names: Vec<String>,
    gates: Vec<(OpenAirOverflow, GateSchedule, GateMode)>,
    user_curves: Vec<UserGateCurve>,
    elevation_controls: Option<Vec<ElevationControl>>,
    pub(crate) rules: Option<InlineRules>,
    pub(crate) rule_initial_stage: Option<f32>,
    pub(crate) navigation: Option<Navigation>,
    pub(crate) navigation_initial_stage: Option<f32>,
    embankment: Vec<[[f32; 2]; 2]>,
    banks: [f32; 2],
    weir_coefficient: f32,
    crest_floor: f32,
    ogee: Option<Ogee>,
    pub(crate) observed: Option<ObservedInline>,
}

#[derive(Default)]
pub(crate) struct InlineState {
    pub(crate) flow: Option<InlineFlow>,
    pub(crate) gates: Vec<[f32; 2]>,
    pub(crate) openings: Vec<f32>,
    pub(crate) observed_flow: Option<f32>,
    pub(crate) rules: crate::structure_rules::RuleState,
    pub(crate) navigation: crate::structure_navigation::NavigationState,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum GateMode {
    OpenAir(SharpCrestCoefficient),
    OpenAirOgee(Ogee),
    ClosedTop { sluice: f32 },
    SluiceOgee(RadialGate),
    ClosedSluice,
    Radial(RadialGate),
    UserCurve(usize),
}

pub(crate) fn unsupported(detail: &str) -> Refusal {
    Refusal::unsupported("geometry.inline_structure", detail, "P2")
}

impl InlineOverflow {
    pub(crate) fn read(
        bundle: &Bundle,
        net: &Network,
        sections: &SectionIndex,
    ) -> Result<Vec<Self>, Refusal> {
        let h = &bundle.h5;
        if !h.exists(&format!("{IBC}/IBCTYP"))? {
            return Ok(Vec::new());
        }
        let types = h.i32_array(&format!("{IBC}/IBCTYP"))?.1;
        let with_lateral = types == [3, 2] && fast_unsteady_bundle::lateral_weir::supported(h)?;
        let compound = types.contains(&5) && types.iter().all(|&kind| matches!(kind, 2 | 5));
        if types.contains(&2)
            && types != [2]
            && !with_lateral
            && !compound
            && !fast_unsteady_bundle::storage_connection::inline_with_gated_pair(h)?
        {
            return Err(unsupported(
                "unsupported inline and lateral or storage combination",
            ));
        }
        types
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == 2)
            .map(|(ibc, _)| Self::read_at(bundle, net, sections, &types, ibc, with_lateral))
            .collect()
    }

    fn read_at(
        bundle: &Bundle,
        net: &Network,
        sections: &SectionIndex,
        types: &[i32],
        ibc: usize,
        with_lateral: bool,
    ) -> Result<Self, Refusal> {
        let h = &bundle.h5;
        let xs = |field| -> Result<usize, Refusal> {
            let ids = h.i32_array(&format!("{IBC}/{field}"))?.1;
            match ids.get(ibc).filter(|_| ids.len() == types.len()) {
                Some(i) if *i > 0 && (*i as usize) <= net.nodes => Ok(*i as usize - 1),
                _ => Err(Refusal::invalid(format!("{IBC}/{field}: invalid section"))),
            }
        };
        let upstream = xs("N1IBC")?;
        let downstream = xs("N2IBC")?;
        if downstream != upstream + 1
            || !net
                .reaches
                .iter()
                .any(|r| r.first <= upstream && downstream <= r.last)
        {
            return Err(unsupported(
                "inline connection does not join adjacent sections in one reach",
            ));
        }
        let (_, rib) = h.i32_array(&format!("{IBC}/snet_node_pt"))?;
        let node = match rib.get(ibc).filter(|_| rib.len() == types.len()) {
            Some(n) if *n > 0 => *n as usize,
            _ => {
                return Err(Refusal::invalid(
                    "invalid schematic inline structure location",
                ));
            }
        };
        let (_, lookup) = h.i32_array("Geometry/GeomPreprocess/NODE2ICS/NODE2IBC")?;
        if lookup.get(node - 1).copied() != Some((ibc + 1) as i32)
            || lookup.iter().enumerate().any(|(i, &value)| {
                value != 0 && rib.get(value.wrapping_sub(1) as usize).copied() != Some(i as i32 + 1)
            })
        {
            return Err(unsupported("unexpected inline structure lookup"));
        }
        let keys =
            h.compound_strings(STRUCTURES, &["Type", "Reach", "RS", "Weir Shape", "River"])?;
        let schematic = h.compound_number(STRUCTURES, "SNN ID")?;
        let Some((structure_id, row)) = keys
            .iter()
            .enumerate()
            .find(|(id, row)| row[0] == "Inline" && schematic[*id] == node as f64)
            .filter(|_| keys.len() == types.len())
        else {
            return Err(unsupported("missing inline spillway at the schematic node"));
        };
        let (reach, station) = (&row[1], &row[2]);
        let label = format!("{} {} {}", row[4], reach, station);
        let ogee = match row[3].as_str() {
            "Broad Crested" => None,
            "Ogee" => {
                let design_head = h.compound_f32(STRUCTURES, "Weir Design EG Head")?[structure_id];
                if !design_head.is_finite() || design_head < 0.01 {
                    return Err(unsupported("missing ogee design head"));
                }
                Some(Ogee { design_head })
            }
            _ => return Err(unsupported("unqualified inline spillway crest")),
        };
        if h.compound_number(STRUCTURES, "Culvert Groups")?[structure_id] != 0.0
            || h.compound_number(STRUCTURES, "Pilot Flow")?[structure_id] != 0.0
        {
            return Err(unsupported(
                "spillway contains culvert groups or pilot flow",
            ));
        }
        let weir_coefficient = h.compound_f32(STRUCTURES, "Weir Coef")?[structure_id];
        if !weir_coefficient.is_finite() || weir_coefficient <= 0.0 {
            return Err(Refusal::invalid("invalid embankment weir coefficient"));
        }
        let t = std::fs::read_to_string(&bundle.summary.boundary_sidecar.path)
            .map_err(|err| Refusal::invalid(format!("boundary sidecar: {err}")))?;
        let observed = ObservedInline::read(&t, node)?;
        let mut navigation = Navigation::read(&t, node, sections)?;
        let controls = read_elevation_controls(&t, node)?;
        let mut rules = if navigation.is_some() {
            None
        } else {
            InlineRules::read(&t, node, sections)?
        };
        let all_names = h.compound_strings(GATES, &["Name", "Spillway Shape"])?;
        let owners = h.compound_number(GATES, "Structure ID")?;
        let group_ids: Vec<_> = owners
            .iter()
            .enumerate()
            .filter_map(|(i, &owner)| (owner == structure_id as f64).then_some(i))
            .collect();
        let names: Vec<_> = group_ids.iter().map(|&i| &all_names[i]).collect();
        let numbers = |field: &str| -> Result<Vec<f64>, Refusal> {
            let values = h.compound_number(GATES, field)?;
            Ok(group_ids.iter().map(|&i| values[i]).collect())
        };
        let floats = |field: &str| -> Result<Vec<f32>, Refusal> {
            let values = h.compound_f32(GATES, field)?;
            Ok(group_ids.iter().map(|&i| values[i]).collect())
        };
        let mut at_node = if let Some(nav) = navigation {
            if names.is_empty() || !nav.accepts(net, upstream) || observed.is_some() {
                return Err(unsupported(
                    "unsupported navigation flow-monitor attachment",
                ));
            }
            names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    (
                        name[0].clone(),
                        GateSchedule::constant(if i == 0 { nav.initial_opening() } else { 0.0 }),
                    )
                })
                .collect()
        } else if let Some(rules) = &rules {
            if observed.is_some() {
                return Err(unsupported(
                    "inline rules and observed inline operation overlap",
                ));
            }
            rules
                .schedule_inputs()
                .map(|(name, initial)| (name.to_owned(), GateSchedule::constant(initial)))
                .collect()
        } else if let Some(controls) = &controls {
            if observed.is_some() {
                return Err(unsupported(
                    "elevation control and observed inline operation overlap",
                ));
            }
            controls
                .iter()
                .map(|(name, control)| (name.clone(), GateSchedule::constant(control.initial)))
                .collect()
        } else {
            let mut schedules = read_gate_schedules(&t)?;
            let at_node = schedules
                .remove(&node)
                .ok_or_else(|| unsupported("inline structure has no gate opening schedule"))?;
            if !schedules.is_empty() {
                return Err(unsupported("additional gate opening locations"));
            }
            at_node
        };

        let gate_count = names.len();
        let count = h.compound_number(STRUCTURES, "Gate Groups")?;
        if gate_count == 0 || count.get(structure_id) != Some(&(gate_count as f64)) {
            return Err(Refusal::invalid(
                "wrong gate group count for inline structure",
            ));
        }
        for (field, value) in [("Use Momentum", 0.0), ("Head Reference", 0.0)] {
            if numbers(field)?.iter().any(|&v| v != value) {
                return Err(unsupported(
                    "gate method requires a different flow equation",
                ));
            }
        }
        let gate_methods = numbers("Method")?;
        let user_sets = if gate_methods.contains(&4.0) {
            let names = h.compound_strings(GATES, &["User Curve Set"])?;
            group_ids
                .iter()
                .map(|&i| names[i][0].clone())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut user_curves = Vec::new();
        let sluice = floats("Sluice Coef")?;
        let radial = if gate_methods.contains(&1.0) {
            Some((
                floats("Radial Coef")?,
                floats("Orifice Coef")?,
                floats("Design Head")?,
                floats("Trunion Height")?,
                floats("Trunion Exponent")?,
                floats("Open Exponent")?,
                floats("Head Exponent")?,
            ))
        } else {
            None
        };
        let rehbock = numbers("Use Rehbok")?;
        let kindsvater_carter = numbers("Use Kindsvater Carter")?;
        let kc_method = numbers("Kindsvater Carter Method")?;
        let design_heights = floats("Design Height")?;
        let ogee_gate_heads = floats("Design Head")?;
        let widths = floats("Width")?;
        let heights = floats("Height")?;
        let inverts = floats("Invert")?;
        let coefficients = floats("Weir Coef")?;
        let counts = numbers("Openings")?;
        let stations = h.compound_f32(OPENINGS, "Station")?;
        let opening_groups = h.compound_number(OPENINGS, "Gate Group ID")?;
        let mut gates = Vec::with_capacity(gate_count);
        let mut blocked = Vec::new();
        for (i, name) in names.iter().enumerate() {
            if [widths[i], heights[i], coefficients[i]]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
                || !inverts[i].is_finite()
            {
                return Err(Refusal::invalid(
                    "invalid overflow gate dimension or coefficient",
                ));
            }
            let schedule = at_node.remove(&name[0]).ok_or_else(|| {
                Refusal::invalid(format!("no opening schedule for gate {}", name[0]))
            })?;
            let before = blocked.len();
            let half_width = widths[i] * 0.5;
            for (&station, &group) in stations.iter().zip(&opening_groups) {
                if group == group_ids[i] as f64 {
                    if !station.is_finite() {
                        return Err(Refusal::invalid("invalid gate station"));
                    }
                    blocked.push([station - half_width, station + half_width]);
                }
            }
            let n = blocked.len() - before;
            if n == 0 || n as f64 != counts[i] {
                return Err(Refusal::invalid(
                    "gate centerline count differs from openings",
                ));
            }
            let gate = OpenAirOverflow {
                width: widths[i],
                height: heights[i],
                invert: inverts[i],
                count: n as u32,
                coefficient: coefficients[i],
            };
            let design_height = design_heights[i];
            let design_height_valid = design_height.is_finite() && design_height > 0.0;
            let method = match (rehbock[i], kindsvater_carter[i], kc_method[i]) {
                (0.0, 0.0, _) => SharpCrestCoefficient::Specified,
                (1.0, 0.0, _) if design_height_valid => {
                    SharpCrestCoefficient::Rehbock { design_height }
                }
                (0.0, 1.0, 8.0) if design_height_valid => {
                    SharpCrestCoefficient::KindsvaterCarter { design_height }
                }
                _ => return Err(unsupported("non-qualified sharp-crested gate coefficient")),
            };
            let mode = match gate_methods[i] {
                0.0 if name[1] == "Ogee"
                    && rules
                        .as_ref()
                        .is_some_and(|r| r.gate_stays_closed(&name[0])) =>
                {
                    GateMode::ClosedSluice
                }
                0.0 if (with_lateral || types.contains(&5))
                    && name[1] == "Ogee"
                    && method == SharpCrestCoefficient::Specified
                    && sluice[i].is_finite()
                    && sluice[i] > 0.0
                    && ogee_gate_heads[i] >= 0.01
                    && ogee_gate_heads[i].is_finite() =>
                {
                    let orifice = floats("Orifice Coef")?[i];
                    if !orifice.is_finite() || orifice <= 0.0 {
                        return Err(Refusal::invalid("invalid sluice orifice coefficient"));
                    }
                    GateMode::SluiceOgee(RadialGate {
                        radial: sluice[i],
                        orifice,
                        sill: Ogee {
                            design_head: ogee_gate_heads[i],
                        },
                        exponents: None,
                    })
                }
                1.0 if name[1] == "Ogee" && method == SharpCrestCoefficient::Specified => {
                    let (radial, orifice, design_head, height, trunnion, opening, head) =
                        radial.as_ref().unwrap();
                    let design_head = design_head[i];
                    if [radial[i], orifice[i], design_head]
                        .iter()
                        .any(|&v| !v.is_finite() || v <= 0.0)
                        || design_head < 0.01
                    {
                        return Err(Refusal::invalid(
                            "invalid radial gate coefficient or design head",
                        ));
                    }
                    let powers = [trunnion[i], opening[i], head[i]];
                    let exponents = if powers == [0.0, 1.0, 0.5] {
                        None
                    } else if navigation.is_some()
                        && types.contains(&5)
                        && height[i].is_finite()
                        && height[i] > 0.0
                        && powers.iter().all(|v| v.is_finite())
                        && opening[i] > 0.0
                        && head[i] > 0.0
                    {
                        Some(RadialExponents {
                            trunnion_height: height[i],
                            trunnion: trunnion[i],
                            opening: opening[i],
                            head: head[i],
                        })
                    } else {
                        return Err(unsupported("radial gate requires a different exponent"));
                    };
                    GateMode::Radial(RadialGate {
                        radial: radial[i],
                        orifice: orifice[i],
                        sill: Ogee { design_head },
                        exponents,
                    })
                }
                3.0 if name[1] == "Sharp Crested" => GateMode::OpenAir(method),
                3.0 if name[1] == "Ogee"
                    && method == SharpCrestCoefficient::Specified
                    && ogee_gate_heads[i].is_finite()
                    && ogee_gate_heads[i] >= 0.01 =>
                {
                    GateMode::OpenAirOgee(Ogee {
                        design_head: ogee_gate_heads[i],
                    })
                }
                2.0 if name[1] == "Sharp Crested"
                    && method == SharpCrestCoefficient::Specified
                    && sluice[i].is_finite()
                    && sluice[i] > 0.0 =>
                {
                    GateMode::ClosedTop { sluice: sluice[i] }
                }
                4.0 => {
                    let curve = UserGateCurve::read(h, structure_id, &user_sets[i])?;
                    user_curves.push(curve);
                    GateMode::UserCurve(user_curves.len() - 1)
                }
                _ => {
                    return Err(unsupported(&format!(
                        "{} gate {} has unsupported method {} with {} spillway",
                        label, name[0], gate_methods[i], name[1]
                    )));
                }
            };
            // Radial and closed-top gate bays leave the embankment width intact.
            if !matches!(mode, GateMode::OpenAir(_) | GateMode::OpenAirOgee(_)) {
                blocked.truncate(before);
            }
            gates.push((gate, schedule, mode));
        }
        if !user_curves.is_empty()
            && (user_curves.len() != gates.len()
                || ogee.is_some()
                || observed.is_some()
                || rules.is_some()
                || navigation.is_some()
                || controls.is_some())
        {
            // Qualified on Rio Toro Negro Upper p05 (TU05) only: every gate group is a
            // headwater-only user curve on a broad-crested embankment with prescribed openings.
            return Err(unsupported(
                "user-curve gates are qualified only as all-user-curve groups with prescribed \
                 openings on a broad-crested crest",
            ));
        }
        if observed.is_some()
            && (ogee.is_none()
                || gates
                    .iter()
                    .any(|(_, _, mode)| !matches!(mode, GateMode::Radial(_))))
        {
            return Err(unsupported(
                "observed inline stage/flow control requires radial gates and an ogee crest",
            ));
        }
        if !at_node.is_empty() {
            return Err(Refusal::invalid(
                "opening schedule names an unknown gate group",
            ));
        }
        let path = &bundle.summary.execution_sidecar.path;
        let text = std::fs::read_to_string(path)
            .map_err(|err| Refusal::invalid(format!("execution sidecar: {err}")))?;
        let profile = weir_profile(&text, reach, station, gate_count)?;
        let embankment = remove_gate_widths(&profile.points, &blocked)?;
        let crest_floor = embankment
            .iter()
            .flat_map(|seg| seg.iter().map(|p| p[1]))
            .fold(f32::INFINITY, f32::min);
        let elevation_controls =
            controls.map(|controls| names.iter().map(|name| controls[&name[0]]).collect());
        let gate_names: Vec<_> = names.into_iter().map(|n| n[0].clone()).collect();
        let rule_initial_stage = if rules.is_some() {
            crate::structure_rules::initial_stage(&t, sections, upstream)?
        } else {
            None
        };
        let navigation_initial_stage = if navigation.is_some() {
            crate::structure_rules::initial_stage(&t, sections, upstream)?
        } else {
            None
        };
        if let Some(rules) = &mut rules {
            rules.reorder_gates(&gate_names)?;
        }
        if let Some(nav) = navigation {
            let Some((gate, _, mode)) = gates.first() else {
                return Err(unsupported("navigation dam has no gate group"));
            };
            let qualified = matches!(mode, GateMode::OpenAir(SharpCrestCoefficient::Specified))
                && gates.len() == 1
                || matches!(mode, GateMode::Radial(_))
                    && types.contains(&5)
                    && gates
                        .iter()
                        .all(|entry| matches!(entry.2, GateMode::Radial(_)));
            if !qualified {
                return Err(unsupported("navigation gate hydraulic mode"));
            }
            navigation = Some(nav.with_gate(gate.height, gate.count)?);
        }
        Ok(Self {
            upstream,
            downstream,
            schematic_node: node - 1,
            label,
            gate_names,
            gates,
            user_curves,
            elevation_controls,
            rules,
            rule_initial_stage,
            navigation,
            navigation_initial_stage,
            embankment,
            banks: profile.banks,
            weir_coefficient,
            crest_floor,
            ogee,
            observed,
        })
    }

    pub(crate) fn writes_total_gate(&self) -> bool {
        self.navigation.is_none()
            && self
                .gates
                .iter()
                .any(|(_, _, mode)| !matches!(mode, GateMode::ClosedTop { .. }))
    }

    pub(crate) fn navigation_start_opening(&self, model: &Model) -> Option<f32> {
        let stage = self.navigation_initial_stage?;
        let navigation = self.navigation?;
        let (gate, _, GateMode::Radial(radial)) = self.gates[0] else {
            return None;
        };
        radial.exponents?;
        let target = model.ic.q[self.upstream];
        let props = model.tables[self.upstream].eval(stage)?;
        let headwater = Self::energy(model, self.upstream, stage, target, &props);
        let tailwater = model.ic.z[self.downstream];
        if target <= 0.0 || headwater <= gate.invert || tailwater > gate.invert {
            return None;
        }
        let evaluate = |opening| {
            radial
                .evaluate(
                    gate,
                    opening,
                    headwater,
                    tailwater,
                    tailwater,
                    model.params.gravity,
                )
                .discharge
        };
        let mut low = [0.0, 0.0];
        let mut high = [navigation.maximum_opening().min(gate.height), 0.0];
        high[1] = evaluate(high[0]);
        if high[1] < target {
            return None;
        }
        // The steady navigation start alternates interpolation in discharge with
        // bisection in physical opening. It stops on relative bracket width.
        let mut opening = high[0];
        for trial in 0..100 {
            opening = if trial % 2 == 0 {
                (high[0] - low[0]) * (high[1] - target) / (low[1] - high[1]) + high[0]
            } else {
                (high[0] + low[0]) * 0.5
            };
            let flow = evaluate(opening);
            if flow >= target {
                high = [opening, flow];
            } else {
                low = [opening, flow];
            }
            if (high[1] - low[1]) / target < 0.0001 {
                break;
            }
        }
        (opening > 0.0 && opening <= gate.height).then_some(opening)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble(
        &self,
        m: &Model,
        [z, q]: [&[f32]; 2],
        props: &[XsProps],
        state: &mut InlineState,
        it: &Iterate,
        slots: [u32; 8],
        sys: &mut SkylineSystem,
    ) -> bool {
        let i = self.upstream;
        let j = self.downstream;
        let theta = it.theta;
        let g = m.params.gravity;
        let row = m.net.col_z(i);
        let [cq, _, dq, _, mq, mz, mqj, mt] = slots.map(|x| x as usize);
        sys.a[cq] = -theta;
        sys.a[dq] = theta;
        sys.rhs[row - 1] = q[i] - q[j];
        if let Some(observed) = &self.observed {
            if let Some(stage) = observed.stage_at(it.t_bc) {
                sys.a[mz] = 1.0;
                sys.rhs[row] = (stage - z[i]) * theta;
            } else {
                sys.a[mq] = theta;
                sys.a[mz] = -0.0;
                sys.a[mt] = -0.0;
                sys.rhs[row] = state
                    .observed_flow
                    .expect("observed flow cached for this time")
                    - q[i];
            }
            return true;
        }
        let energy = Self::energy(m, i, z[i], q[i], &props[i]);
        // The all-user-curve form (TU05) takes the true downstream energy on forward rows
        // (native solve 359, the first forward row where the 0.95 energy-ratio blend applies).
        let tail_energy = if m.lateral_rules.is_some() || self.user_curve_only() {
            Self::energy(m, j, z[j], q[j], &props[j])
        } else {
            z[j] + Self::velocity_head(m, i, z[i], q[j], &props[i])
        };
        if let Some(flow) = state.rules.fixed_flow() {
            if self.gates.len() != 1 || energy > self.crest_floor {
                return false;
            }
            state.gates.clear();
            state.gates.push([flow, state.openings[0]]);
            state.flow = Some(InlineFlow {
                total: GateFlow {
                    discharge: flow,
                    upstream_slope: 0.0,
                },
                downstream_slope: 0.0,
                needs_difference: false,
                gradient_head: 0.0,
                weir: 0.0,
                gate: flow,
            });
            sys.a[mq] = theta;
            sys.a[mz] = -0.0;
            sys.a[mt] = -0.0;
            sys.rhs[row] = flow - q[i];
            return true;
        }
        if let Some(navigation) = self.navigation {
            let Some(opening) = navigation.advance(
                &mut state.navigation,
                NavigationStep {
                    end_hour: it.t_bc,
                    start: m.sim_start,
                    dt: it.dt,
                    upstream: i,
                    network: &m.net,
                    lateral_inflow: &m.lateral_inflow,
                    gate_groups: self.gates.len(),
                    stages: it.zold,
                    flows: it.qold,
                    len_ob: &m.len_ob,
                },
                |opening| {
                    let maximum = navigation.maximum_opening();
                    let openings = self.gates.iter().enumerate().map(|(group, (gate, _, _))| {
                        if group == 0 {
                            opening.min(maximum)
                        } else if opening > maximum {
                            ((opening / maximum - group as f32).clamp(0.0, 1.0) * maximum)
                                .min(gate.height)
                        } else {
                            state.openings[group]
                        }
                    });
                    self.evaluate_openings(openings, energy, z[j], tail_energy, g, |_, _| {})
                        .map(|flow| flow.total.discharge)
                },
            ) else {
                return false;
            };
            state.openings[0] = opening;
        }
        if self.user_curve_only() && z[j] >= z[i] {
            return self.assemble_reversed(
                m,
                [z, q],
                props,
                state,
                energy,
                theta,
                [mqj, mq, mz, mt],
                sys,
            );
        }
        state.gates.clear();
        let Some(mut result) = self.evaluate_openings(
            state.openings.iter().copied(),
            energy,
            z[j],
            tail_energy,
            g,
            |q, opening| state.gates.push([q, opening]),
        ) else {
            return false;
        };
        // Native takes central differences for a rule-operated structure on every
        // evaluation, even with every gate closed (Canal p01 Diversion Canal). Prescribed openings keep their analytic slopes (Overflow
        // p02 through the weir and transition regimes).
        if result.needs_difference || self.rules.is_some() {
            let head_step = (result.gradient_head / 10.0).clamp(0.01, 0.25);
            let sample = |shift_up: f32, shift_down: f32| {
                let up = z[i] + shift_up;
                let down = z[j] + shift_down;
                let up_energy = if shift_up != 0.0 {
                    Self::energy(m, i, up, q[i], &m.tables[i].eval(up)?)
                } else {
                    energy
                };
                let down_energy = if shift_down != 0.0 {
                    Self::energy(m, j, down, q[j], &m.tables[j].eval(down)?)
                } else {
                    tail_energy
                };
                Some(
                    self.evaluate_openings(
                        state.openings.iter().copied(),
                        up_energy,
                        down,
                        down_energy,
                        g,
                        |_, _| {},
                    )?
                    .total
                    .discharge,
                )
            };
            let (Some(up_hi), Some(up_lo), Some(down_hi), Some(down_lo)) = (
                sample(head_step, 0.0),
                sample(-head_step, 0.0),
                sample(0.0, head_step),
                sample(0.0, -head_step),
            ) else {
                return false;
            };
            result.total.upstream_slope = (up_hi - up_lo) / (head_step + head_step);
            result.downstream_slope = (down_hi - down_lo) / (head_step + head_step);
        }
        if let Some(flow) = state.rules.fixed_structure_flow() {
            // The fixed-flow action replaces the direct discharge. The derivative and subtotals
            // from the gate and weir hydraulics are retained.
            result.total.discharge = flow;
        }
        state.flow = Some(result);
        let total = result.total;
        sys.a[mq] = theta;
        sys.a[mz] = -(theta * total.upstream_slope);
        sys.a[mt] = -(theta * result.downstream_slope);
        sys.rhs[row] = total.discharge - q[i];
        true
    }

    /// Every gate group is a tabulated user curve (TU05's qualified form).
    fn user_curve_only(&self) -> bool {
        !self.user_curves.is_empty() && self.user_curves.len() == self.gates.len()
    }

    /// When every gate group is a user curve and the downstream stage is at or above the
    /// upstream stage, the two sides are swapped before evaluation: the structure is
    /// evaluated from downstream, the discharge is
    /// negated and the unit coefficient moves to the downstream flow (Rio Toro Negro Upper
    /// p05, native 7.0.2 solves 0 and 2). The swapped headwater is the downstream energy, the
    /// tailwater is the upstream stage with the upstream energy. Central differences shift
    /// each side's stage and recompute its energy there with that side's own flow, as on
    /// the forward row.
    #[allow(clippy::too_many_arguments)]
    fn assemble_reversed(
        &self,
        m: &Model,
        [z, q]: [&[f32]; 2],
        props: &[XsProps],
        state: &mut InlineState,
        tail_energy: f32,
        theta: f32,
        [mqj, mq, mz, mt]: [usize; 4],
        sys: &mut SkylineSystem,
    ) -> bool {
        let i = self.upstream;
        let j = self.downstream;
        let g = m.params.gravity;
        let row = m.net.col_z(i);
        let head = Self::energy(m, j, z[j], q[j], &props[j]);
        state.gates.clear();
        let Some(mut result) = self.evaluate_openings(
            state.openings.iter().copied(),
            head,
            z[i],
            tail_energy,
            g,
            |flow, opening| state.gates.push([flow, opening]),
        ) else {
            return false;
        };
        if result.needs_difference {
            let step = (result.gradient_head / 10.0).clamp(0.01, 0.25);
            let shifted = |section: usize, flow: f32, shift: f32| {
                let stage = z[section] + shift;
                Some((
                    stage,
                    Self::energy(m, section, stage, flow, &m.tables[section].eval(stage)?),
                ))
            };
            let (Some((_, head_hi)), Some((_, head_lo)), Some(tail_hi), Some(tail_lo)) = (
                shifted(j, q[j], step),
                shifted(j, q[j], -step),
                shifted(i, q[i], step),
                shifted(i, q[i], -step),
            ) else {
                return false;
            };
            let sample = |head: f32, tail: f32, tail_energy: f32| {
                Some(
                    self.evaluate_openings(
                        state.openings.iter().copied(),
                        head,
                        tail,
                        tail_energy,
                        g,
                        |_, _| {},
                    )?
                    .total
                    .discharge,
                )
            };
            let (Some(up_hi), Some(up_lo), Some(down_hi), Some(down_lo)) = (
                sample(head_hi, z[i], tail_energy),
                sample(head_lo, z[i], tail_energy),
                sample(head, tail_hi.0, tail_hi.1),
                sample(head, tail_lo.0, tail_lo.1),
            ) else {
                return false;
            };
            result.total.upstream_slope = (up_hi - up_lo) / (step + step);
            result.downstream_slope = (down_hi - down_lo) / (step + step);
        }
        state.flow = Some(result);
        sys.a[mq] = 0.0;
        sys.a[mqj] = theta;
        sys.a[mz] = theta * result.downstream_slope;
        sys.a[mt] = theta * result.total.upstream_slope;
        // The residual keeps the upstream flow although the unit coefficient moved to the
        // downstream flow (TU05 solve 6: -Q - q_i, one ulp from -Q - q_j).
        sys.rhs[row] = -result.total.discharge - q[i];
        true
    }

    pub(crate) fn desired_opening(
        &self,
        m: &Model,
        index: usize,
        discharge: f32,
        [stages, flows]: [&[f32]; 2],
        previous: f32,
        [minimum, maximum]: [f32; 2],
    ) -> Option<f32> {
        let (gate, _, mode) = self.gates[index];
        let GateMode::SluiceOgee(sluice) = mode else {
            return None;
        };
        let i = self.upstream;
        let j = self.downstream;
        let head = Self::energy(m, i, stages[i], flows[i], &m.tables[i].eval(stages[i])?);
        let tail = Self::energy(m, j, stages[j], flows[j], &m.tables[j].eval(stages[j])?);
        let evaluate = |opening| {
            sluice
                .evaluate(gate, opening, head, stages[j], tail, m.params.gravity)
                .discharge
        };
        let mut high = [maximum, evaluate(maximum)];
        if discharge >= high[1] {
            return Some(gate.height.min((head - gate.invert) + 1.0));
        }
        let mut low = [minimum, evaluate(minimum)];
        let prior = [previous, evaluate(previous)];
        if low[1] >= discharge {
            return Some(previous);
        }
        if prior[1] < discharge {
            if prior[0] > low[0] {
                low = prior;
            }
        } else if prior[0] < high[0] {
            high = prior;
        }
        crate::structure_observed::fit_opening(discharge, low, high, evaluate)
    }

    pub(crate) fn energy(
        m: &Model,
        section: usize,
        stage: f32,
        flow: f32,
        props: &crate::htab::XsProps,
    ) -> f32 {
        Self::velocity_head(m, section, stage, flow, props) + stage
    }

    fn velocity_head(
        m: &Model,
        section: usize,
        stage: f32,
        flow: f32,
        props: &crate::htab::XsProps,
    ) -> f32 {
        let overbank = if stage > m.tables[section].s.elv {
            props.a2 - 0.001
        } else {
            0.0
        };
        let v = flow / (props.a1 + overbank);
        let g = m.params.gravity;
        (v * v) / (g + g)
    }

    pub(crate) fn initial_hydraulics(
        &self,
        context: &crate::steady::SteadyCtx,
        state: &mut crate::steady::SteadyState,
        xs: &crate::steady::XsSteady,
        flow: f32,
        down: &crate::steady::Hyd,
    ) -> Option<crate::steady::Hyd> {
        if let Some(stage) = self
            .rule_initial_stage
            .or(self.navigation_initial_stage)
            .or_else(|| self.navigation.map(Navigation::initial_stage))
        {
            let _ = context.critical(state, xs, flow);
            return (stage > xs.zmin01).then(|| context.hyd(xs, stage, flow));
        }
        if let Some(stage) = self
            .observed
            .as_ref()
            .and_then(|control| control.stage_at(0.0))
        {
            let _ = context.critical(state, xs, flow);
            return Some(context.hyd(xs, stage, flow));
        }
        if down.ws >= self.crest_floor {
            if self.user_curve_only() {
                // A drowned all-user-curve structure carries the tailwater upstream in the
                // native steady initial profile (TU05).
                let _ = context.critical(state, xs, flow);
                return Some(context.hyd(xs, down.ws, flow));
            }
            return None;
        }
        self.initial_free_headwater(
            context,
            state,
            xs,
            flow,
            down,
            self.elevation_controls.is_some(),
        )
    }

    /// The steady inline calculation fills the gate subtotal before the prescribed
    /// rule stage replaces the computed headwater in the initial profile.
    pub(crate) fn initial_rule_gate_flow(
        &self,
        context: &crate::steady::SteadyCtx,
        mut state: crate::steady::SteadyState,
        xs: &crate::steady::XsSteady,
        initial_flow: f32,
        down: &crate::steady::Hyd,
    ) -> Option<f32> {
        let hw = self.initial_free_headwater(context, &mut state, xs, initial_flow, down, true)?;
        self.evaluate(0.0, hw.eg, down.ws, down.eg, context.g, |_, _| {})
            .map(|flow| flow.gate)
    }

    fn initial_free_headwater(
        &self,
        context: &crate::steady::SteadyCtx,
        state: &mut crate::steady::SteadyState,
        xs: &crate::steady::XsSteady,
        flow: f32,
        down: &crate::steady::Hyd,
        crest_trial: bool,
    ) -> Option<crate::steady::Hyd> {
        let gate_sill = self
            .gates
            .iter()
            .filter_map(|(gate, schedule, mode)| {
                let opening = schedule.opening_at(0.0);
                (opening > 0.0 || matches!(mode, GateMode::OpenAir(_) | GateMode::OpenAirOgee(_)))
                    .then_some(match mode {
                        GateMode::Radial(_) => gate.invert,
                        _ => (gate.invert + gate.height) - opening,
                    })
            })
            .fold(f32::INFINITY, f32::min);
        let highest_crest = self
            .embankment
            .iter()
            .flatten()
            .map(|point| point[1])
            .fold(f32::NEG_INFINITY, f32::max);
        use crate::structure_initial::InitialBracket;
        let radial = self.ogee.is_some()
            && self
                .gates
                .iter()
                .all(|entry| matches!(entry.2, GateMode::Radial(_)));
        let bracket = if radial {
            if flow <= 0.0 || down.eg >= gate_sill {
                return None;
            }
            // The requested flow is divided equally among the groups, and the highest initial
            // free gate head is taken as the floor.
            let flow_per_group = flow / self.gates.len() as f32;
            let root_gravity = powf(context.g + context.g, 0.5);
            let mut lower = f32::NEG_INFINITY;
            for (gate, schedule, mode) in &self.gates {
                let GateMode::Radial(radial) = mode else {
                    return None;
                };
                let opening = schedule.opening_at(0.0);
                if opening <= 0.0 {
                    return None;
                }
                let radial_coefficient = root_gravity * radial.radial * gate.width * opening;
                let root_head = (flow_per_group / gate.count as f32) / radial_coefficient;
                lower = lower.max(gate.invert + (root_head * root_head));
            }
            let (_, critical, _) = context.critical(state, xs, flow).ok()?;
            // The upper limit is below overtopping at the critical velocity head.
            let upper = (self.crest_floor + 0.01) - (critical.eg - critical.ws);
            Some(InitialBracket::Radial([lower, upper]))
        } else if crest_trial && gate_sill < self.crest_floor {
            // The crest trial is the embankment energy threshold, from the upstream
            // critical-section velocity head. The search evaluates it only when it lies strictly
            // inside the bracket, and it narrows the bracket before the combined flow is bisected.
            let (_, critical, _) = context.critical(state, xs, flow).ok()?;
            Some(InitialBracket::CrestTrial(
                (self.crest_floor + 0.01) - (critical.eg - critical.ws),
            ))
        } else {
            let _ = context.critical(state, xs, flow);
            None
        };
        crate::structure_initial::headwater(
            flow,
            self.crest_floor,
            gate_sill,
            highest_crest,
            context.tol,
            bracket,
            |stage| {
                let h = context.hyd(xs, stage, flow);
                self.evaluate(0.0, h.eg, down.ws, down.eg, context.g, |_, _| {})
                    .map(|response| (h, response))
            },
        )
    }

    pub(crate) fn openings_at(&self, hour: f32) -> impl Iterator<Item = f32> + '_ {
        self.gates
            .iter()
            .map(move |(_, schedule, _)| schedule.opening_at(hour))
    }

    pub(crate) fn fixed_during_warmup(&self, stage: f32, dt: f32) -> bool {
        self.elevation_controls.as_ref().is_none_or(|controls| {
            controls.iter().all(|control| {
                control.advance(control.initial, stage, dt / 3600.0) == control.initial
            })
        })
    }

    pub(crate) fn update_openings(&self, openings: &mut Vec<f32>, hour: f32, dt: f32, stage: f32) {
        if let Some(controls) = &self.elevation_controls {
            if openings.is_empty() {
                openings.extend(self.openings_at(0.0));
            }
            if hour > 0.0 {
                for (opening, control) in openings.iter_mut().zip(controls) {
                    *opening = control.advance(*opening, stage, dt / 3600.0);
                }
            }
        } else {
            openings.clear();
            openings.extend(self.openings_at(hour));
        }
    }

    pub(crate) fn evaluate(
        &self,
        hour: f32,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
        gate_output: impl FnMut(f32, f32),
    ) -> Option<InlineFlow> {
        self.evaluate_openings(
            self.openings_at(hour),
            headwater,
            tailwater,
            tail_energy,
            gravity,
            gate_output,
        )
    }

    pub(crate) fn evaluate_observed(
        &self,
        stages: [f32; 2],
        flows: [f32; 2],
        gravity: f32,
        openings: &mut [[f32; 2]],
        gate_sample: &mut Vec<[f32; 2]>,
    ) -> Option<InlineFlow> {
        let [headwater, tailwater] = stages;
        let [target, initial_flow] = flows;
        let zero_openings = std::iter::repeat_n(0.0, self.gates.len());
        let mut flow = self.evaluate_openings(
            zero_openings,
            headwater,
            tailwater,
            tailwater,
            gravity,
            |_, _| {},
        )?;
        let evaluate = |i, opening| {
            let (gate, _, mode) = &self.gates[i];
            match mode {
                GateMode::Radial(radial) => {
                    radial
                        .evaluate(*gate, opening, headwater, tailwater, tailwater, gravity)
                        .discharge
                }
                _ => unreachable!("observed control requires radial gates"),
            }
        };
        gate_sample.clear();
        for (i, &[initial, _]) in openings.iter().enumerate() {
            gate_sample.push([evaluate(i, initial), initial]);
        }
        allocate_gate_flow(
            target - flow.weir,
            gate_sample,
            |i| self.gates[i].0.height,
            |i, opening| {
                let invert = self.gates[i].0.invert;
                let limit = (headwater - invert) * 1.2;
                if limit > 0.0 && invert + limit < invert + openings[i][1] {
                    limit.min(self.gates[i].0.height)
                } else {
                    opening
                }
            },
            evaluate,
        );
        for ([_, prior], &[_flow, opening]) in openings.iter_mut().zip(&*gate_sample) {
            *prior = opening;
        }
        flow.total.discharge = target;
        // The reported structure subtotal comes from steady initialization. The gate-group
        // series above uses the openings and individual discharges of the last assembly.
        flow.gate = initial_flow;
        Some(flow)
    }

    fn evaluate_openings(
        &self,
        openings: impl Iterator<Item = f32>,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
        mut gate_output: impl FnMut(f32, f32),
    ) -> Option<InlineFlow> {
        let user_curves = self.user_curve_only();
        if !user_curves
            && (headwater <= tailwater || (self.ogee.is_none() && tailwater >= self.crest_floor))
        {
            return None;
        }
        let mut flows = [0.0; 3];
        let mut width = 0.0;
        let mut wet_area = 0.0;
        let mut weighted_submergence = 0.0;
        let mut weighted_head = 0.0;
        let wet_crest = if headwater <= tailwater || headwater - self.crest_floor <= 0.01 {
            &[][..]
        } else {
            self.embankment.as_slice()
        };
        for &[[x0, z0], [x1, z1]] in wet_crest {
            let invert = z0.min(z1);
            if headwater <= invert {
                continue;
            }
            let wet_edge = |x, z, left_dry: bool| {
                if z <= headwater {
                    x
                } else if self.ogee.is_some() || (self.user_curve_only() && left_dry) {
                    // Interpolation anchored at x1. On the all-user-curve form the wet edge is
                    // anchored at the segment's wet end: x1 for a dry left end, x0 for a
                    // dry right end (TU05; the other anchor is one ulp off, 18.306221
                    // against 18.306223).
                    interpolate(z0, z1, headwater, x0, x1)
                } else {
                    (x1 - x0) * (headwater - z0) / (z1 - z0) + x0
                }
            };
            let xl = wet_edge(x0, z0, true);
            let xr = wet_edge(x1, z1, false);
            let zl = interpolate(x0, x1, xl, z0, z1);
            let zr = interpolate(x0, x1, xr, z0, z1);
            let head = headwater - (zl + zr) * 0.5;
            if head <= 0.0 {
                continue;
            }
            let w = xr - xl;
            let mid = (xl + xr) * 0.5;
            let zone = if mid < self.banks[0] {
                0
            } else if mid <= self.banks[1] {
                1
            } else {
                2
            };
            let power = powf(head, 1.5);
            flows[zone] += if let Some(ogee) = self.ogee {
                let crest = (zl + zr) * 0.5;
                let (submergence_factor, submergence) =
                    ogee.submergence(crest, head, headwater, tailwater, tail_energy);
                let q =
                    submergence_factor * self.weir_coefficient * ogee.correction(head) * w * power;
                weighted_submergence += submergence * q;
                weighted_head += head.min(headwater - tailwater) * q;
                q
            } else if user_curves {
                // Native forms ((factor * C) * 1) * width * head^1.5 for every
                // broad-crested segment and accumulates the discharge-weighted submergence and
                // head that the inline-structure solve uses for its differencing test and step.
                let crest = (zl + zr) * 0.5;
                let submergence =
                    crate::weir_submergence::blended_ratio(crest, head, tailwater, tail_energy);
                let factor = crate::weir_submergence::broad_crest_factor(submergence);
                let q = ((factor * self.weir_coefficient) * w) * power;
                weighted_submergence += submergence * q;
                weighted_head += head.min(headwater - tailwater) * q;
                q
            } else {
                self.weir_coefficient * w * power
            };
            width += w;
            wet_area += w * head;
        }
        let q_weir = (flows[0] + flows[1]) + flows[2];
        if user_curves && q_weir <= 0.001 {
            // Native forms the weighted values only above 0.001 cfs; below it the
            // submergence is 1 and the head 0, so a trickle is differenced with the minimum
            // step (TU05 native solve 458: 0.00018 cfs, step 0.01).
            weighted_submergence = q_weir;
            weighted_head = 0.0;
        }
        let mut needs_difference = q_weir > 0.0 && weighted_submergence / q_weir > 0.75;
        let mut gradient_head = if q_weir > 0.0 {
            weighted_head / q_weir
        } else {
            0.0
        };
        let weir_slope = if width > 0.0 {
            (q_weir * 1.5) / (wet_area / width).max(0.001)
        } else {
            0.0
        };
        let mut upstream_slope = weir_slope;
        let mut downstream_slope = 0.0;
        let mut total_gate = 0.0;
        for (&(gate, _, mode), opening) in self.gates.iter().zip(openings) {
            if opening > gate.height {
                return None;
            }
            if matches!(mode, GateMode::ClosedSluice) {
                if opening != 0.0 {
                    return None;
                }
                gate_output(0.0, opening);
                continue;
            }
            let (q, dz) = if let GateMode::UserCurve(index) = mode {
                // The analytic row takes no headwater slope from a user curve: native writes
                // -0 at TU05 solves 828 and 829, where the curve slope is 1797.49 cfs/ft and
                // the weir is dry.
                let flow = self.user_curves[index].evaluate(gate.count, opening, headwater);
                (flow.discharge, 0.0)
            } else if let GateMode::Radial(radial) | GateMode::SluiceOgee(radial) = mode {
                let flow =
                    radial.evaluate(gate, opening, headwater, tailwater, tail_energy, gravity);
                downstream_slope += flow.downstream_slope;
                needs_difference |= flow.needs_difference;
                if flow.discharge > 0.0 {
                    needs_difference |= matches!(mode, GateMode::SluiceOgee(_));
                    gradient_head = gradient_head.max(headwater - tailwater.max(gate.invert));
                }
                (flow.discharge, flow.upstream_slope)
            } else {
                let sill = (gate.invert + gate.height) - opening;
                if tailwater >= sill {
                    return None;
                }
                let flow = match mode {
                    GateMode::OpenAir(method) => gate.free_flow_with(opening, headwater, method),
                    GateMode::OpenAirOgee(ogee) => {
                        let head = headwater - sill;
                        if head <= 0.0 {
                            GateFlow {
                                discharge: 0.0,
                                upstream_slope: 0.0,
                            }
                        } else {
                            needs_difference = true;
                            gradient_head = gradient_head.max(head);
                            let q = gate.coefficient
                                * ogee.correction(head)
                                * gate.width
                                * powf(head, 1.5);
                            let slope = (q * 1.5) / head.max(0.001);
                            GateFlow {
                                discharge: gate.count as f32 * q,
                                upstream_slope: gate.count as f32 * slope,
                            }
                        }
                    }
                    GateMode::ClosedTop { sluice } => {
                        let flow =
                            closed_top_free_flow(gate, opening, headwater, sill, sluice, gravity);
                        // A flowing closed-top gate contributes its head over the sill to the
                        // central-difference step (Canal p01, Diversion Canal gate #1, native
                        // solve 50: step 0.1407 ft for a head of 1.407 ft). The gate itself
                        // keeps its analytic slopes: Overflow p02 stays analytic through the
                        // weir and transition regimes.
                        if flow.discharge > 0.0 {
                            gradient_head = gradient_head.max(headwater - sill);
                        }
                        flow
                    }
                    GateMode::Radial(_)
                    | GateMode::SluiceOgee(_)
                    | GateMode::ClosedSluice
                    | GateMode::UserCurve(_) => {
                        unreachable!()
                    }
                };
                (flow.discharge, flow.upstream_slope)
            };
            total_gate += q;
            gate_output(q, opening);
            upstream_slope += dz;
        }
        Some(InlineFlow {
            total: GateFlow {
                discharge: q_weir + total_gate,
                upstream_slope,
            },
            downstream_slope,
            needs_difference,
            gradient_head,
            weir: q_weir,
            gate: total_gate,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct InlineFlow {
    pub total: GateFlow,
    pub downstream_slope: f32,
    needs_difference: bool,
    gradient_head: f32,
    pub weir: f32,
    pub gate: f32,
}

struct WeirProfile {
    points: Vec<[f32; 2]>,
    banks: [f32; 2],
}

fn weir_profile(
    text: &str,
    reach: &str,
    station: &str,
    groups: usize,
) -> Result<WeirProfile, Refusal> {
    let mut lines = text.split(['\r', '\n']).filter(|l| !l.is_empty());
    lines
        .by_ref()
        .find(|line| {
            line.starts_with("NODE")
                && line.get(4..8).is_some_and(|s| s.trim() == "5")
                && line.get(8..24).is_some_and(|s| s.trim() == reach)
                && line.get(24..37).is_some_and(|s| s.trim() == station)
        })
        .ok_or_else(|| Refusal::invalid("inline weir NODE missing in execution sidecar"))?;
    let mut lines = lines.take_while(|line| !line.starts_with("NODE"));
    let invalid = || Refusal::invalid("inline weir crest in execution sidecar");
    for _ in 0..groups {
        lines
            .by_ref()
            .find(|line| line.starts_with("Section - Gate Centerline Data"))
            .ok_or_else(invalid)?;
        let count = lines
            .next()
            .and_then(|line| line.trim().parse::<usize>().ok())
            .ok_or_else(invalid)?;
        let mut read = 0;
        while read < count {
            read += lines.next().ok_or_else(invalid)?.len().div_ceil(8);
        }
        if read != count {
            return Err(invalid());
        }
    }
    let control = lines.next().ok_or_else(invalid)?;
    if control.split_whitespace().collect::<Vec<_>>() != ["1", "F"] {
        return Err(unsupported(
            "inline weir profiles other than one fixed crest",
        ));
    }
    let n = lines
        .next()
        .and_then(|line| line.trim().parse::<usize>().ok())
        .ok_or_else(invalid)?;
    if n < 2 || n > text.len() / 16 {
        return Err(invalid());
    }
    let mut profile = Vec::new();
    while profile.len() < n {
        let bytes = lines.next().ok_or_else(invalid)?.as_bytes();
        if bytes.is_empty() || bytes.len() % 16 != 0 {
            return Err(invalid());
        }
        for pair in bytes.as_chunks::<16>().0 {
            let number = |v| {
                std::str::from_utf8(v)
                    .ok()
                    .and_then(|x| x.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or_else(invalid)
            };
            let xy = [number(&pair[..8])?, number(&pair[8..])?];
            profile.push(xy);
        }
    }
    // Vertical crest edges (repeated stations, TU05) carry no width and are dropped when the
    // gate widths are removed.
    if profile.len() != n
        || profile.windows(2).any(|w| w[0][0] > w[1][0])
        || profile[0][0] == profile[n - 1][0]
    {
        return Err(unsupported("expected an ordered crest with positive width"));
    }
    if !lines
        .next()
        .is_some_and(|line| line.starts_with("Section - XS Manning"))
    {
        return Err(invalid());
    }
    let roughness_count = lines
        .next()
        .and_then(|line| line.split_whitespace().next())
        .and_then(|count| count.parse::<usize>().ok())
        .ok_or_else(invalid)?;
    let field_count = roughness_count.checked_mul(2).ok_or_else(invalid)?;
    let mut read = 0;
    while read < field_count {
        read += lines.next().ok_or_else(invalid)?.len().div_ceil(8);
    }
    if read != field_count {
        return Err(invalid());
    }
    let bank_line = lines.next().ok_or_else(invalid)?;
    let fields: Vec<_> = bank_line.split_whitespace().collect();
    let bank = |index| {
        fields
            .get(index)
            .and_then(|s: &&str| s.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .ok_or_else(invalid)
    };
    let banks = [bank(2)?, bank(3)?];
    if banks[0] >= banks[1] {
        return Err(invalid());
    }
    Ok(WeirProfile {
        points: profile,
        banks,
    })
}

pub(crate) fn interpolate(xl: f32, xr: f32, x: f32, yl: f32, yr: f32) -> f32 {
    (yr - yl) * (xr - x) / (xl - xr) + yr
}

fn remove_gate_widths(
    profile: &[[f32; 2]],
    blocked: &[[f32; 2]],
) -> Result<Vec<[[f32; 2]; 2]>, Refusal> {
    let mut sections = Vec::new();
    for edge in profile.windows(2) {
        let [left, right] = [edge[0], edge[1]];
        let [xl, zl] = left;
        let [xr, zr] = right;
        let mut cuts = vec![xl, xr];
        for &[a, b] in blocked {
            if xl < a && a < xr {
                cuts.push(a);
            }
            if xl < b && b < xr {
                cuts.push(b);
            }
        }
        cuts.sort_by(f32::total_cmp);
        cuts.dedup();
        for pair in cuts.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            if blocked.iter().any(|&[l, r]| l <= a && b <= r) {
                continue;
            }
            sections.push([
                [a, interpolate(xl, xr, a, zl, zr)],
                [b, interpolate(xl, xr, b, zl, zr)],
            ]);
        }
    }
    if sections.is_empty() {
        return Err(unsupported("no exposed weir crest after placing the gates"));
    }
    Ok(sections)
}
