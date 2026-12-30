//! Creek and river structure closures for the finite-difference system.

use crate::Refusal;
use crate::assemble::Iterate;
use crate::breach::{Growth, Opening, Progress, Record, crest_at, cut_crest, pipe_discharge};
use crate::htab::XsProps;
use crate::lateral_culvert::{InlineCulvert, InlineStages};
use crate::libm::powf;
use crate::model::InlineOptIns;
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
use crate::structure_radial::{
    CenterlineSluice, Ogee, RadialExponents, RadialGate, SluiceBroad, standard_gravity_root,
};
use crate::structure_rules::InlineRules;
use crate::structure_user_gate::UserGateCurve;
use fast_unsteady_bundle::{Bundle, capability::Forms};
use fast_unsteady_linalg::hec_skyline::SkylineSystem;
use std::cell::Cell;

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
    /// The authored starting headwater of a structure with rules, or with scheduled gates in a
    /// storage-area network. It replaces the steady headwater in the initial profile.
    pub(crate) prescribed_start_stage: Option<f32>,
    pub(crate) navigation: Option<Navigation>,
    pub(crate) navigation_initial_stage: Option<f32>,
    embankment: Vec<[[f32; 2]; 2]>,
    banks: [f32; 2],
    weir_coefficient: f32,
    crest_floor: f32,
    ogee: Option<Ogee>,
    pub(crate) observed: Option<ObservedInline>,
    /// Opt-in: the critical-stage and gates-only starting trials, with standard gravity in
    /// the gate law.
    gate_trials: bool,
    /// Gates that cannot pass the flow below the top of the embankment start the headwater search
    /// from their sill, without the trial at the crest (6.6 rule set).
    #[serde(skip)]
    sill_start: bool,
    /// Partly and fully submerged flow over a broad crest (6.6 rule set).
    #[serde(skip)]
    submerged: Option<SubmergedCrest>,
    /// The plan's inline structure stability factor: scales the slopes of the structure row and
    /// leaves its discharge alone (6.6 rule set).
    stability: f32,
    #[serde(skip)]
    culverts: Vec<InlineCulvert>,
    pub(crate) breach: Option<InlineBreach>,
}

/// A broad-crested embankment that HEC-RAS 6.6 may run submerged.
#[derive(Debug, Clone)]
struct SubmergedCrest {
    /// The plan's weir submergence decay exponent, a power on each piece's submergence factor.
    exponent: f32,
    /// For each embankment piece, the elevation up to which the upstream section's ineffective
    /// flow area keeps it out of the weir (infinite for a permanent area, negative infinity
    /// outside every area).
    blocked_to: Vec<f32>,
}

/// The plan's weir and gate submergence decay exponents under the 6.6 rule set. HEC-RAS 6.6
/// applies both to 1D structures, whatever the parameter names say.
pub(crate) fn decay_exponents(bundle: &Bundle) -> Result<[f32; 2], Refusal> {
    if bundle.summary.ruleset != Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66) {
        return Ok([1.0; 2]);
    }
    let read = |name: &str| match bundle.summary.plan_parameters.get(name) {
        None => Ok(1.0),
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| (1.0..=3.0).contains(value))
            .ok_or_else(|| Refusal::invalid(format!("invalid {name}"))),
    };
    Ok([
        read("1D-2D Weir Flow Submergence Decay Exponent")?,
        read("1D-2D Gate Flow Submergence Decay Exponent")?,
    ])
}

/// Splits the embankment at the ineffective areas of the upstream section and gives each piece
/// the elevation up to which it passes no weir flow.
fn split_at_ineffective(
    embankment: &[[[f32; 2]; 2]],
    areas: &[crate::steady::xgeom::Ineffective],
) -> (Vec<[[f32; 2]; 2]>, Vec<f32>) {
    let mut pieces = Vec::with_capacity(embankment.len());
    let mut blocked_to = Vec::with_capacity(embankment.len());
    for &[start, end] in embankment {
        let mut from = start;
        let mut cuts: Vec<f32> = areas
            .iter()
            .flat_map(|area| [area.x_left, area.x_right])
            .filter(|&x| start[0] < x && x < end[0])
            .collect();
        cuts.sort_unstable_by(f32::total_cmp);
        cuts.dedup();
        let ends = cuts
            .into_iter()
            .map(|x| [x, interpolate(start[0], end[0], x, start[1], end[1])])
            .chain([end]);
        for to in ends {
            let mid = (from[0] + to[0]) * 0.5;
            let blocked = areas
                .iter()
                .filter(|area| area.x_left <= mid && mid <= area.x_right)
                .map(|area| {
                    if area.permanent {
                        f32::INFINITY
                    } else {
                        area.elev
                    }
                })
                .fold(f32::NEG_INFINITY, f32::max);
            pieces.push([from, to]);
            blocked_to.push(blocked);
            from = to;
        }
    }
    (pieces, blocked_to)
}

/// A breach of the embankment beside the gates.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct InlineBreach {
    growth: Growth,
    station: f32,
    pipe_coefficient: f32,
    weir_coefficient: f32,
}

impl InlineBreach {
    pub(crate) fn is_piping(&self) -> bool {
        self.growth.is_piping()
    }
}

#[derive(Default)]
pub(crate) struct InlineState {
    pub(crate) breach: Progress,
    pub(crate) flow: Option<InlineFlow>,
    pub(crate) gates: Vec<[f32; 2]>,
    /// Discharge of each culvert group at the last evaluation, in table order.
    pub(crate) culverts: Vec<f32>,
    pub(crate) openings: Vec<f32>,
    pub(crate) observed_flow: Option<f32>,
    pub(crate) rules: crate::structure_rules::RuleState,
    pub(crate) navigation: crate::structure_navigation::NavigationState,
    /// Why the last assembly of this structure was refused: the structure, gate, failed
    /// free-flow test and state of a broad-crested sluice outside its qualified regime.
    pub(crate) stop: Option<String>,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
enum GateMode {
    OpenAir(SharpCrestCoefficient),
    OpenAirOgee(Ogee),
    ClosedTop { sluice: f32 },
    SluiceOgee(RadialGate),
    SluiceBroad(SluiceBroad),
    CenterlineSluice(CenterlineSluice),
    ClosedSluice,
    Radial(RadialGate),
    UserCurve(usize),
}

pub(crate) fn unsupported(detail: &str) -> Refusal {
    Refusal::unsupported("geometry.inline_structure", detail, "P2")
}

impl InlineOverflow {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read(
        bundle: &Bundle,
        net: &Network,
        sections: &SectionIndex,
        allow_centerline_sluice: bool,
        forms: Forms,
        pump_station: Option<&str>,
        opt_ins: InlineOptIns,
        gravity: f32,
    ) -> Result<Vec<Self>, Refusal> {
        let h = &bundle.h5;
        if !h.exists(&format!("{IBC}/IBCTYP"))? {
            return Ok(Vec::new());
        }
        let types = h.i32_array(&format!("{IBC}/IBCTYP"))?.1;
        let with_lateral = types == [3, 2] && fast_unsteady_bundle::lateral_weir::supported(h)?;
        let compound = types.contains(&5) && types.iter().all(|&kind| matches!(kind, 2 | 5));
        // A pump between cross sections beside one inline structure, when the caller opted in.
        let with_pump = forms.reach_pump && types == [7, 2];
        // Beside the crossings, pool laterals and pool links of an opted-in storage-area network.
        let in_network = fast_unsteady_bundle::lateral_weir::network(
            h,
            bundle.summary.ruleset,
            forms.pool_network,
        )?
        .is_some();
        if types.contains(&2)
            && types != [2]
            && !with_lateral
            && !with_pump
            && !compound
            && !in_network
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
            .map(|(ibc, _)| {
                Self::read_at(
                    bundle,
                    net,
                    sections,
                    &types,
                    ibc,
                    with_lateral,
                    with_pump,
                    in_network,
                    allow_centerline_sluice,
                    pump_station,
                    opt_ins,
                    gravity,
                )
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn read_at(
        bundle: &Bundle,
        net: &Network,
        sections: &SectionIndex,
        types: &[i32],
        ibc: usize,
        with_lateral: bool,
        with_pump: bool,
        in_network: bool,
        allow_centerline_sluice: bool,
        pump_station: Option<&str>,
        opt_ins: InlineOptIns,
        gravity: f32,
    ) -> Result<Self, Refusal> {
        let h = &bundle.h5;
        let hecras_6_6 =
            bundle.summary.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66);
        let [weir_exponent, gate_exponent] = decay_exponents(bundle)?;
        let stability = if hecras_6_6 {
            bundle
                .summary
                .plan_parameters
                .get("1D-2D IS Stablity Factor")
                .map_or(Some(1.0), |value| value.as_f64())
                .map(|value| value as f32)
                .filter(|value| (1.0..=3.0).contains(value))
                .ok_or_else(|| Refusal::invalid("invalid inline structure stability factor"))?
        } else {
            1.0
        };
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
            // A pump station has a connection row but no structure row.
            .filter(|_| keys.len() + usize::from(with_pump) == types.len())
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
        let culvert_groups = h.compound_number(STRUCTURES, "Culvert Groups")?[structure_id];
        if h.compound_number(STRUCTURES, "Pilot Flow")?[structure_id] != 0.0 {
            return Err(unsupported("spillway contains pilot flow"));
        }
        let culverts = if culvert_groups != 0.0 {
            crate::lateral_culvert::read_inline(h, structure_id, gravity)?
        } else {
            Vec::new()
        };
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
            InlineRules::read(&t, node, sections, pump_station)?
        };
        let plain = types == [2]
            && observed.is_none()
            && navigation.is_none()
            && controls.is_none()
            && rules.is_none();
        if !culverts.is_empty() && !plain {
            return Err(unsupported(
                "inline culverts are implemented for one inline structure without rules, \
                 elevation controls, navigation or observed operation",
            ));
        }
        // No gate groups: a plain weir, with or without culverts, is admitted (L2 against HEC-RAS
        // 7.0.2 on derived ContExp p01 fixtures with the gate removed or replaced by culverts);
        // one under rules, elevation controls, navigation or observed operation is not.
        let gateless = h
            .compound_number(STRUCTURES, "Gate Groups")?
            .get(structure_id)
            == Some(&0.0);
        if !gateless && !culverts.is_empty() {
            return Err(unsupported(
                "inline culverts beside gate groups have no HEC-RAS comparison",
            ));
        }
        if gateless && culverts.is_empty() && !plain {
            return Err(Refusal::unsupported(
                "structure.inline_weir_only",
                format!("{label}: an operated inline weir without gate groups or culverts"),
                "P2",
            ));
        }
        let bare = plain && gateless;
        let all_names = if bare {
            Vec::new()
        } else {
            h.compound_strings(GATES, &["Name", "Spillway Shape"])?
        };
        let owners = if bare {
            Vec::new()
        } else {
            h.compound_number(GATES, "Structure ID")?
        };
        let group_ids: Vec<_> = owners
            .iter()
            .enumerate()
            .filter_map(|(i, &owner)| (owner == structure_id as f64).then_some(i))
            .collect();
        let names: Vec<_> = group_ids.iter().map(|&i| &all_names[i]).collect();
        let numbers = |field: &str| -> Result<Vec<f64>, Refusal> {
            if group_ids.is_empty() {
                return Ok(Vec::new());
            }
            let values = h.compound_number(GATES, field)?;
            Ok(group_ids.iter().map(|&i| values[i]).collect())
        };
        let floats = |field: &str| -> Result<Vec<f32>, Refusal> {
            if group_ids.is_empty() {
                return Ok(Vec::new());
            }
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
            let at_node = match schedules.remove(&node) {
                Some(at_node) => at_node,
                None if bare => Default::default(),
                None => return Err(unsupported("inline structure has no gate opening schedule")),
            };
            if !schedules.is_empty() {
                return Err(unsupported("additional gate opening locations"));
            }
            at_node
        };

        let gate_count = names.len();
        let count = h.compound_number(STRUCTURES, "Gate Groups")?;
        if (gate_count == 0 && !bare) || count.get(structure_id) != Some(&(gate_count as f64)) {
            return Err(Refusal::invalid(
                "wrong gate group count for inline structure",
            ));
        }
        let momentum: Vec<f64> = if bare {
            Vec::new()
        } else {
            let options = h.momentum_option(GATES)?;
            group_ids.iter().map(|&i| options[i]).collect()
        };
        let head_references = numbers("Head Reference")?;
        if momentum.iter().any(|&value| value != 0.0)
            || head_references.iter().any(|&reference| {
                reference != 0.0 && !(allow_centerline_sluice && reference == 1.0)
            })
        {
            return Err(unsupported(
                "gate method requires a different flow equation",
            ));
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
        let stations = if bare {
            Vec::new()
        } else {
            h.compound_f32(OPENINGS, "Station")?
        };
        let opening_groups = if bare {
            Vec::new()
        } else {
            h.compound_number(OPENINGS, "Gate Group ID")?
        };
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
                0.0 if head_references[i] == 1.0
                    && name[1] == "Broad Crested"
                    && method == SharpCrestCoefficient::Specified
                    && rules.is_none()
                    && controls.is_none()
                    && navigation.is_none()
                    && observed.is_none() =>
                {
                    let orifice = floats("Orifice Coef")?[i];
                    if [sluice[i], orifice]
                        .iter()
                        .any(|&value| !value.is_finite() || value <= 0.0)
                    {
                        return Err(Refusal::invalid("invalid centerline sluice coefficient"));
                    }
                    GateMode::CenterlineSluice(CenterlineSluice {
                        free_coefficient: sluice[i],
                        submerged_coefficient: orifice,
                        energy_tail: hecras_6_6,
                    })
                }
                _ if head_references[i] != 0.0 => {
                    return Err(unsupported(
                        "centerline head requires a prescribed broad-crested sluice",
                    ));
                }
                // Prescribed openings; openings set by an operation rule set (the rule set only
                // moves the opening, the sluice law is the same) are read under the unqualified
                // regime opt-in, since no rule-operated sluice of this form has been graded.
                0.0 if name[1] == "Broad Crested"
                    && method == SharpCrestCoefficient::Specified
                    && (rules.is_none() || opt_ins.gate_regimes)
                    && (gate_exponent == 1.0 || hecras_6_6)
                    && controls.is_none()
                    && navigation.is_none()
                    && observed.is_none() =>
                {
                    if !sluice[i].is_finite() || sluice[i] <= 0.0 {
                        return Err(Refusal::invalid("invalid broad sluice coefficient"));
                    }
                    // The regime laws also take the orifice coefficient of the group.
                    let regimes = opt_ins.gate_regimes || hecras_6_6;
                    let orifice_coefficient = if regimes {
                        let orifice = floats("Orifice Coef")?[i];
                        if !orifice.is_finite() || orifice <= 0.0 {
                            return Err(Refusal::invalid(
                                "invalid broad sluice orifice coefficient",
                            ));
                        }
                        orifice
                    } else {
                        0.0
                    };
                    GateMode::SluiceBroad(SluiceBroad {
                        free_coefficient: sluice[i],
                        standard_gravity: false,
                        orifice_coefficient,
                        regimes,
                        decay: gate_exponent,
                        energy_tail: hecras_6_6,
                    })
                }
                _ if gate_exponent != 1.0 => {
                    return Err(Refusal::unsupported(
                        "plan.gate_submergence_decay_exponent",
                        format!(
                            "{label} gate {}: only a broad-crested sluice takes a gate submergence decay exponent of {gate_exponent}",
                            name[0]
                        ),
                        "P2",
                    ));
                }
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
                        energy_tail: hecras_6_6,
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
                        energy_tail: hecras_6_6,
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
        let mut embankment = remove_gate_widths(&profile.points, &blocked)?;
        let submerged = if hecras_6_6 && ogee.is_none() && user_curves.is_empty() {
            let areas = crate::steady::xgeom::ineffective_areas(&text, upstream)?;
            let (pieces, blocked_to) = split_at_ineffective(&embankment, &areas);
            embankment = pieces;
            Some(SubmergedCrest {
                exponent: weir_exponent,
                blocked_to,
            })
        } else if weir_exponent != 1.0 {
            return Err(Refusal::unsupported(
                "plan.weir_submergence_decay_exponent",
                format!(
                    "{label}: only a broad-crested inline weir takes a weir submergence decay exponent of {weir_exponent}"
                ),
                "P2",
            ));
        } else {
            None
        };
        let crest_floor = embankment
            .iter()
            .flat_map(|seg| seg.iter().map(|p| p[1]))
            .fold(f32::INFINITY, f32::min);
        let controls_absent = controls.is_none();
        let elevation_controls =
            controls.map(|controls| names.iter().map(|name| controls[&name[0]]).collect());
        let gate_names: Vec<_> = names.into_iter().map(|n| n[0].clone()).collect();
        let scheduled =
            controls_absent && navigation.is_none() && observed.is_none() && rules.is_none();
        let prescribed_start_stage = if rules.is_some() || (in_network && scheduled) {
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
            prescribed_start_stage,
            navigation,
            navigation_initial_stage,
            embankment,
            banks: profile.banks,
            weir_coefficient,
            crest_floor,
            ogee,
            observed,
            gate_trials: false,
            sill_start: false,
            submerged,
            stability,
            culverts,
            breach: None,
        })
    }

    /// Attach the breach of a sidecar record to this structure.
    pub(crate) fn bind_breach(&mut self, record: &Record) -> Result<(), Refusal> {
        let refusal = |detail: &str| {
            Refusal::unsupported(
                crate::breach::KEY,
                format!("inline structure {}: {detail}", self.label),
                "P2",
            )
        };
        if self.breach.is_some() {
            return Err(refusal("more than one breach record"));
        }
        if record.lateral || record.second_flag {
            return Err(refusal("the record has the controls of another structure"));
        }
        if self.ogee.is_none()
            || self.observed.is_some()
            || self.rules.is_some()
            || self.navigation.is_some()
            || self.elevation_controls.is_some()
            || !self.culverts.is_empty()
            || !self.user_curves.is_empty()
        {
            return Err(refusal(
                "a breach needs an ogee crest and gates with prescribed openings",
            ));
        }
        let crest = crest_at(&self.embankment, record.station)
            .filter(|&crest| crest > record.final_invert)
            .filter(|&crest| record.pipe_center.is_none_or(|center| crest > center))
            .ok_or_else(|| refusal("the breach does not cut the crest"))?;
        let last = Opening {
            width: record.final_width,
            bottom: record.final_invert,
            left_slope: record.left_slope,
            right_slope: record.right_slope,
            top: None,
        };
        if cut_crest(&self.embankment, record.station, last).is_none() {
            return Err(refusal(
                "the final breach extends past the crest or over a gate bay",
            ));
        }
        self.breach = Some(InlineBreach {
            growth: record.growth(crest),
            station: record.station,
            pipe_coefficient: record.pipe_coefficient,
            weir_coefficient: record.weir_coefficient,
        });
        Ok(())
    }

    /// Use the gate starting trials and standard gravity for this structure.
    pub(crate) fn use_gate_trials(&mut self) {
        self.gate_trials = true;
        for (_, _, mode) in &mut self.gates {
            if let GateMode::SluiceBroad(sluice) = mode {
                sluice.standard_gravity = true;
            }
        }
    }

    /// Start the headwater search from the gate sill when the gates alone fall short.
    pub(crate) fn use_sill_start(&mut self) {
        self.sill_start = true;
    }

    /// Whether every gate group is a free broad-crested sluice and all of them together pass less
    /// than `flow` at the stage `top`.
    fn gates_fall_short(&self, flow: f32, top: f32) -> bool {
        let root = standard_gravity_root();
        let mut capacity = 0.0_f32;
        for (gate, schedule, mode) in &self.gates {
            let opening = schedule.opening_at(0.0);
            let (coefficient, datum) = match mode {
                GateMode::SluiceBroad(sluice) => (sluice.free_coefficient, gate.invert),
                GateMode::CenterlineSluice(sluice) => {
                    (sluice.free_coefficient, gate.invert + opening * 0.5)
                }
                _ => return false,
            };
            if opening.is_nan() || opening <= 0.0 || top <= datum {
                return false;
            }
            capacity += gate.count as f32
                * (coefficient * gate.width * opening * root)
                * (top - datum).sqrt();
        }
        !self.gates.is_empty() && capacity < flow
    }

    /// The stage at which the free gates alone pass `flow`, when every gate group is an
    /// open broad-crested sluice on one invert.
    fn direct_gate_stage(&self, flow: f32) -> Option<f32> {
        let root = standard_gravity_root();
        let mut invert = None;
        let mut scale = 0.0_f32;
        for (gate, schedule, mode) in &self.gates {
            let GateMode::SluiceBroad(sluice) = mode else {
                return None;
            };
            let opening = schedule.opening_at(0.0);
            if opening.is_nan() || opening <= 0.0 || invert.is_some_and(|z| z != gate.invert) {
                return None;
            }
            invert = Some(gate.invert);
            scale += gate.count as f32 * (sluice.free_coefficient * gate.width * opening * root);
        }
        let root_head = flow / scale;
        invert.map(|z| z + root_head * root_head)
    }

    pub(crate) fn has_culverts(&self) -> bool {
        !self.culverts.is_empty()
    }

    /// An inline weir with neither gates nor culverts.
    pub(crate) fn is_bare_weir(&self) -> bool {
        self.gates.is_empty() && self.culverts.is_empty()
    }

    /// The names of the culvert groups, in table order.
    pub(crate) fn culvert_names(&self) -> impl Iterator<Item = &str> {
        self.culverts.iter().map(|culvert| culvert.name.as_str())
    }

    /// Adds the culvert groups to a weir and gate evaluation made at the same stages. `record`
    /// receives the discharge of each group in table order.
    pub(crate) fn with_culverts(
        &self,
        mut flow: InlineFlow,
        stages: InlineStages,
        stop: &Cell<Option<String>>,
        mut record: impl FnMut(f32),
    ) -> Option<InlineFlow> {
        if self.culverts.is_empty() {
            return Some(flow);
        }
        let mut total = [0.0_f32; 3];
        for culvert in &self.culverts {
            match culvert.evaluate(stages) {
                Ok(group) => {
                    record(group[0]);
                    for (sum, value) in total.iter_mut().zip(group) {
                        *sum += value;
                    }
                }
                Err(reason) => {
                    stop.set(Some(format!(
                        "inline structure {}: {reason} (upstream energy {} ft, downstream stage \
                         {} ft); result not produced",
                        self.label, stages.up_energy, stages.down_stage
                    )));
                    return None;
                }
            }
        }
        // The culvert groups are summed first and then added to the weir and gate total.
        let [discharge, upstream_slope, downstream_slope] = total;
        flow.total.discharge += discharge;
        flow.total.upstream_slope += upstream_slope;
        flow.downstream_slope += downstream_slope;
        Some(flow)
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
        state.stop = None;
        let stop = Cell::new(None::<String>);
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
        // The tailwater energy uses the velocity head of the downstream section. It matters once the
        // energy ratio passes 0.95: BaldEagleDamBrk p03 and p11 after the breach, and TU05 from
        // native solve 359.
        let tail_energy = Self::energy(m, j, z[j], q[j], &props[j]);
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
                breach: None,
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
        let mirrored =
            self.submerged.is_some() && self.breach.is_none() && self.culverts.is_empty();
        if (self.user_curve_only() && z[j] >= z[i]) || (mirrored && tail_energy >= energy) {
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
        state.culverts.clear();
        let stages = InlineStages {
            up_energy: energy,
            up_stage: z[i],
            down_stage: z[j],
        };
        let opening = self.breach.as_ref().and_then(|breach| {
            breach
                .growth
                .advance(&mut state.breach, it.t_bc, it.dt, z[i])
        });
        let Some(mut result) = self
            .evaluate_openings_noting(
                opening,
                state.openings.iter().copied(),
                energy,
                z[j],
                tail_energy,
                g,
                |q, opening| state.gates.push([q, opening]),
                &stop,
            )
            .and_then(|flow| self.with_culverts(flow, stages, &stop, |q| state.culverts.push(q)))
        else {
            state.stop = stop.take();
            return false;
        };
        // Assumption, checked against native results: a rule-operated structure takes central
        // differences on every evaluation, even with every gate closed (Canal p01 Diversion
        // Canal, every solve of the native 7.0.2 run). Prescribed openings keep their analytic
        // slopes (Overflow p02 through the weir and transition regimes).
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
                if mirrored && down_energy >= up_energy {
                    // A sample beyond the reversal takes the mirrored law with its sign.
                    let flow = self.evaluate_openings(
                        state.openings.iter().copied(),
                        down_energy,
                        up,
                        up_energy,
                        g,
                        |_, _| {},
                    )?;
                    return Some(-flow.total.discharge);
                }
                let flow = self.evaluate_openings_noting(
                    opening,
                    state.openings.iter().copied(),
                    up_energy,
                    down,
                    down_energy,
                    g,
                    |_, _| {},
                    &stop,
                )?;
                let stages = InlineStages {
                    up_energy,
                    up_stage: up,
                    down_stage: down,
                };
                Some(
                    self.with_culverts(flow, stages, &stop, |_| {})?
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
                state.stop = stop.take();
                return false;
            };
            result.total.upstream_slope = (up_hi - up_lo) / (head_step + head_step);
            result.downstream_slope = (down_hi - down_lo) / (head_step + head_step);
        }
        if let Some(flow) = state.rules.fixed_structure_flow() {
            // The fixed-flow action replaces the direct discharge. The derivative and
            // subtotals from the gate and weir hydraulics are retained.
            result.total.discharge = flow;
        }
        state.flow = Some(result);
        let total = result.total;
        sys.a[mq] = theta;
        sys.a[mz] = -(theta * (total.upstream_slope * self.stability));
        sys.a[mt] = -(theta * (result.downstream_slope * self.stability));
        sys.rhs[row] = total.discharge - q[i];
        true
    }

    /// Every gate group is a tabulated user curve (TU05's qualified form).
    fn user_curve_only(&self) -> bool {
        !self.user_curves.is_empty() && self.user_curves.len() == self.gates.len()
    }

    /// With the downstream energy at or above the upstream energy the two sides swap: the
    /// structure is evaluated from downstream, the discharge is negated and the unit
    /// coefficient moves to the downstream flow (Rio Toro Negro Upper p05, native 7.0.2 solves
    /// 0 and 2). The swapped headwater is the downstream energy, the tailwater is the upstream
    /// stage with the upstream energy. Central differences shift each side's stage and
    /// recompute its energy there with that side's own flow, as on the forward row (checked
    /// against native TU05 results at solves 2, 6, 28, 86 and 128).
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
                let table = m.tables[section].eval(stage)?;
                Some([stage, Self::energy(m, section, stage, flow, &table)])
            };
            let (Some(head_hi), Some(head_lo), Some(tail_hi), Some(tail_lo)) = (
                shifted(j, q[j], step),
                shifted(j, q[j], -step),
                shifted(i, q[i], step),
                shifted(i, q[i], -step),
            ) else {
                return false;
            };
            // A user curve has no flow against its direction; the other laws are mirrored for a
            // sample beyond the reversal.
            let signed = self.submerged.is_some();
            let sample = |[head_stage, head]: [f32; 2], [tail, tail_energy]: [f32; 2]| {
                if signed && tail_energy > head {
                    let flow = self.evaluate_openings(
                        state.openings.iter().copied(),
                        tail_energy,
                        head_stage,
                        head,
                        g,
                        |_, _| {},
                    )?;
                    return Some(-flow.total.discharge);
                }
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
                sample(head_hi, [z[i], tail_energy]),
                sample(head_lo, [z[i], tail_energy]),
                sample([z[j], head], tail_hi),
                sample([z[j], head], tail_lo),
            ) else {
                return false;
            };
            result.total.upstream_slope = (up_hi - up_lo) / (step + step);
            result.downstream_slope = (down_hi - down_lo) / (step + step);
        }
        state.flow = Some(result);
        sys.a[mq] = 0.0;
        sys.a[mqj] = theta;
        sys.a[mz] = theta * (result.downstream_slope * self.stability);
        sys.a[mt] = theta * (result.total.upstream_slope * self.stability);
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
            .prescribed_start_stage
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

    /// The steady inline calculation fills the structure's flows before the prescribed
    /// stage replaces the computed headwater in the initial profile.
    pub(crate) fn steady_start(
        &self,
        context: &crate::steady::SteadyCtx,
        mut state: crate::steady::SteadyState,
        xs: &crate::steady::XsSteady,
        initial_flow: f32,
        down: &crate::steady::Hyd,
    ) -> Option<InlineStart> {
        let hw = self.initial_free_headwater(context, &mut state, xs, initial_flow, down, true)?;
        let mut gates = Vec::with_capacity(self.gates.len());
        let flow = self.evaluate(0.0, hw.eg, down.ws, down.eg, context.g, |q, opening| {
            gates.push([q, opening]);
        })?;
        Some(InlineStart {
            upstream: self.upstream,
            flow,
            gates,
        })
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
                        GateMode::Radial(_)
                        | GateMode::CenterlineSluice(_)
                        | GateMode::SluiceBroad(_) => gate.invert,
                        _ => (gate.invert + gate.height) - opening,
                    })
            })
            .fold(f32::INFINITY, f32::min);
        // The search starts no higher than the lowest culvert invert, and not below the
        // downstream water surface.
        let gate_sill = self
            .culverts
            .iter()
            .map(|culvert| culvert.lowest_invert().max(down.ws))
            .fold(gate_sill, f32::min);
        let highest_crest = self
            .embankment
            .iter()
            .flatten()
            .map(|point| point[1])
            .fold(f32::NEG_INFINITY, f32::max);
        use crate::structure_initial::InitialBracket;
        let radial = self.ogee.is_some()
            && !self.gates.is_empty()
            && self.culverts.is_empty()
            && self
                .gates
                .iter()
                .all(|entry| matches!(entry.2, GateMode::Radial(_)));
        let bracket = if radial {
            if flow <= 0.0 || down.eg >= gate_sill {
                return None;
            }
            // The initial bracket divides the requested flow equally among the groups
            // and takes the highest initial free gate head as its floor.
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
        } else if self.gate_trials
            && let Some(direct) = self.direct_gate_stage(flow)
            && direct < self.crest_floor
        {
            // The critical stage and the gates-only stage are tried first.
            let (_, critical, _) = context.critical(state, xs, flow).ok()?;
            Some(InitialBracket::GateTrials {
                critical: critical.ws,
                direct,
                threshold: (self.crest_floor + 0.01) - (critical.eg - critical.ws),
            })
        } else if self.sill_start && self.gates_fall_short(flow, highest_crest) {
            let _ = context.critical(state, xs, flow);
            None
        } else if crest_trial && gate_sill < self.crest_floor {
            // The first trial is the embankment energy threshold using the upstream
            // critical-section velocity head before bracketing the combined flow.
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
                let response = self.evaluate(0.0, h.eg, down.ws, down.eg, context.g, |_, _| {})?;
                let stages = InlineStages {
                    up_energy: h.eg,
                    up_stage: h.ws,
                    down_stage: down.ws,
                };
                let response = self.with_culverts(response, stages, &Cell::new(None), |_| {})?;
                Some((h, response))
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

    /// Whether any gate of the structure uses the free-flow broad-crested sluice equation.
    pub(crate) fn has_broad_sluice(&self) -> bool {
        self.gates
            .iter()
            .any(|(_, _, mode)| matches!(mode, GateMode::SluiceBroad(_)))
    }

    /// The `structure.gate_regime_unqualified` detail for a broad-crested sluice group whose
    /// state (opening, headwater, tailwater) failed a free-flow test. The engine adds the step.
    fn unqualified_detail(&self, group: usize, state: [f32; 3], reason: &str) -> String {
        let [opening, headwater, tailwater] = state;
        let gate = match self.gate_names.get(group) {
            Some(name) => name.as_str(),
            None => "(unnamed)",
        };
        format!(
            "inline structure {}, gate {}: {} (opening {} ft, headwater {} ft, tailwater {} ft); \
             the broad-crested sluice is qualified for free flow only; result not produced",
            self.label, gate, reason, opening, headwater, tailwater
        )
    }

    fn evaluate_openings(
        &self,
        openings: impl Iterator<Item = f32>,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
        gate_output: impl FnMut(f32, f32),
    ) -> Option<InlineFlow> {
        self.evaluate_openings_noting(
            None,
            openings,
            headwater,
            tailwater,
            tail_energy,
            gravity,
            gate_output,
            &Cell::new(None),
        )
    }

    /// [`Self::evaluate_openings`] that also leaves in `stop` the reason a broad-crested sluice
    /// state fell outside the free-flow regime: the structure, gate, failed test and state.
    /// `breach` is the breach opening of the current step. An open breach joins the weir flow; a
    /// pipe adds to the total only.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_openings_noting(
        &self,
        breach: Option<Opening>,
        openings: impl Iterator<Item = f32>,
        headwater: f32,
        tailwater: f32,
        tail_energy: f32,
        gravity: f32,
        mut gate_output: impl FnMut(f32, f32),
        stop: &Cell<Option<String>>,
    ) -> Option<InlineFlow> {
        // The laws with a submergence factor on each broad-crested piece.
        let user_curves = self.user_curve_only() || self.submerged.is_some();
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
        let active = self.breach.as_ref().zip(breach);
        let cut = match active {
            Some((data, opening)) if opening.top.is_none() => {
                let cut = cut_crest(&self.embankment, data.station, opening)?;
                Some((cut, opening.bottom, data.weir_coefficient))
            }
            _ => None,
        };
        let (crest, crest_floor, in_breach, breach_coefficient) = match &cut {
            Some((cut, bottom, coefficient)) => (
                cut.spans.as_slice(),
                self.crest_floor.min(*bottom),
                cut.breach.clone(),
                *coefficient,
            ),
            None => (self.embankment.as_slice(), self.crest_floor, 0..0, 0.0),
        };
        // The least head is added to the crest in float32: at BaldEagleDamBrk p04 step 173 a
        // headwater of 657.01001 ft over a 657 ft crest is still dry in HEC-RAS 7.0.2.
        let wet_crest = if headwater <= tailwater || headwater <= crest_floor + 0.01 {
            &[][..]
        } else {
            crest
        };
        let mut breach_flow = active.map(|_| BreachFlow {
            weir_runs: !wet_crest.is_empty(),
            ..BreachFlow::default()
        });
        for (piece, &[[x0, z0], [x1, z1]]) in wet_crest.iter().enumerate() {
            let invert = z0.min(z1);
            if headwater <= invert {
                continue;
            }
            if cut.is_none()
                && let Some(crest) = &self.submerged
                && headwater <= crest.blocked_to[piece]
            {
                continue;
            }
            let wet_edge = |x, z, left_dry: bool| {
                if z <= headwater {
                    x
                } else if self.ogee.is_some() || (user_curves && left_dry) {
                    // Interpolation anchored at x1. On the all-user-curve form, and on every
                    // broad crest of HEC-RAS 6.6, the wet edge is anchored at the segment's
                    // wet end: x1 for a dry left end, x0 for a dry right end (TU05 native results at solves 28 and 136; the other
                    // anchor is one ulp off, 18.306221 against 18.306223 at solve 28).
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
                let coefficient = if in_breach.contains(&piece) {
                    breach_coefficient
                } else {
                    self.weir_coefficient
                };
                let q = submergence_factor * coefficient * ogee.correction(head) * w * power;
                if let Some(sum) = breach_flow.as_mut().filter(|_| in_breach.contains(&piece)) {
                    sum.discharge += q;
                    sum.area += w * head;
                }
                weighted_submergence += submergence * q;
                weighted_head += head.min(headwater - tailwater) * q;
                q
            } else if user_curves {
                // Each broad-crested segment gives ((factor * C) * 1) * width * head^1.5, and
                // the discharge-weighted submergence and head drive the differencing test and
                // step (checked against native TU05 results at solve 2).
                let crest = (zl + zr) * 0.5;
                let submergence =
                    crate::weir_submergence::blended_ratio(crest, head, tailwater, tail_energy);
                let mut factor = crate::weir_submergence::broad_crest_factor(submergence);
                if let Some(crest) = &self.submerged
                    && crest.exponent != 1.0
                {
                    factor = powf(factor, crest.exponent);
                }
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
            // The weighted values are formed only above 0.001 cfs; below it the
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
        for (group, (&(gate, _, mode), opening)) in self.gates.iter().zip(openings).enumerate() {
            // A rule set may target an opening above the gate height (PumpRule RS 2.5 asks for
            // 10 ft of a 5 ft gate); the gate then passes flow through its full height. The
            // HEC-RAS 7.0.2 first-row gate flow there is the orifice flow of the full gate.
            let opening = if self.rules.is_some() {
                opening.min(gate.height)
            } else {
                opening
            };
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
            } else if let GateMode::CenterlineSluice(sluice) = mode {
                let flow =
                    sluice.evaluate(gate, opening, headwater, tailwater, tail_energy, gravity);
                downstream_slope += flow.downstream_slope;
                needs_difference |= flow.needs_difference;
                if flow.discharge > 0.0 {
                    gradient_head = gradient_head.max(headwater - tailwater.max(gate.invert));
                }
                (flow.discharge, flow.upstream_slope)
            } else if let GateMode::SluiceBroad(sluice) = mode {
                // Only the free regime is qualified: a closed gate, a head below 1.25
                // openings or a tailwater fraction of 0.67 or more fails the solve with the
                // typed `structure.gate_regime_unqualified` refusal. The detail names the
                // structure, the gate and the failed test; the engine adds the step.
                if let Some(test) = sluice.failed_test(gate, opening, headwater, tailwater) {
                    let state = [opening, headwater, tailwater];
                    let reason = test.describe();
                    stop.set(Some(self.unqualified_detail(group, state, reason)));
                    return None;
                }
                let flow = if sluice.regimes {
                    sluice.evaluate_regimes(
                        gate,
                        opening,
                        headwater,
                        tailwater,
                        tail_energy,
                        gravity,
                    )
                } else {
                    sluice.evaluate(gate, opening, headwater, tailwater, gravity)?
                };
                downstream_slope += flow.downstream_slope;
                needs_difference |= flow.needs_difference;
                if flow.discharge > 0.0 {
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
                    | GateMode::SluiceBroad(_)
                    | GateMode::CenterlineSluice(_)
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
        let mut discharge = q_weir + total_gate;
        if let (Some((data, opening)), Some(ogee), Some(sum)) =
            (active, self.ogee, breach_flow.as_mut())
            && let Some(top) = opening.top
        {
            let (q, area, [dz, orifice_dz]) = pipe_discharge(
                opening,
                top,
                headwater,
                tailwater,
                [data.pipe_coefficient, data.weir_coefficient],
                gravity + gravity,
                powf,
                |depth, _| {
                    let bottom = opening.bottom;
                    ogee.correction(depth)
                        * ogee
                            .submergence(bottom, depth, headwater, tailwater, tail_energy)
                            .0
                },
            );
            discharge += q;
            // A flowing pipe keeps analytic slopes, and its orifice part takes the opposite slope
            // on the tailwater, even when it is free. The solved flows of BaldEagleDamBrk p02
            // show it: at the steps HEC-RAS 7.0.2 solves without iteration for the orifice, and
            // in the weir blend (steps 15 to 17).
            upstream_slope += dz;
            downstream_slope -= orifice_dz;
            sum.discharge = q;
            sum.area = area;
        }
        Some(InlineFlow {
            total: GateFlow {
                discharge,
                upstream_slope,
            },
            downstream_slope,
            needs_difference,
            gradient_head,
            weir: q_weir,
            gate: total_gate,
            breach: breach_flow,
        })
    }
}

/// The steady solution at an inline structure whose starting headwater is prescribed.
#[derive(Debug, Clone)]
pub(crate) struct InlineStart {
    pub(crate) upstream: usize,
    pub(crate) flow: InlineFlow,
    /// Discharge and opening of each gate group.
    pub(crate) gates: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct InlineFlow {
    pub total: GateFlow,
    pub downstream_slope: f32,
    needs_difference: bool,
    gradient_head: f32,
    pub weir: f32,
    pub gate: f32,
    /// Flow through the breach. An open breach is also part of `weir`.
    pub breach: Option<BreachFlow>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BreachFlow {
    pub(crate) discharge: f32,
    pub(crate) area: f32,
    /// Whether the headwater stands above the lowest point of the crest or of the open breach.
    pub(crate) weir_runs: bool,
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
    // A structure without gate groups keeps the empty gate section header before its crest.
    if groups == 0 {
        lines
            .by_ref()
            .find(|line| line.trim_end() == "Section - Gate Data")
            .ok_or_else(invalid)?;
    }
    let mut control = lines.next().ok_or_else(invalid)?;
    // Culvert groups (read from the geometry HDF) come before the crest control line; the crest
    // records that follow are checked field by field below.
    if control.trim_end() == "Inline Structure Culverts" {
        control = lines
            .by_ref()
            .find(|line| line.split_whitespace().eq(["1", "F"]))
            .ok_or_else(invalid)?;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// One two-bay broad-crested sluice group, invert 590 ft, labelled as the geometry does.
    fn sluice_structure() -> InlineOverflow {
        InlineOverflow {
            upstream: 3,
            downstream: 4,
            schematic_node: 7,
            label: "Bald Eagle Loc Hav 81500".to_owned(),
            gate_names: vec!["Gate #1".to_owned()],
            gates: vec![(
                OpenAirOverflow {
                    width: 7.0,
                    height: 15.0,
                    invert: 590.0,
                    count: 2,
                    coefficient: 3.0,
                },
                GateSchedule::constant(4.0),
                GateMode::SluiceBroad(SluiceBroad {
                    free_coefficient: 0.65,
                    standard_gravity: false,
                    orifice_coefficient: 0.8,
                    regimes: false,
                    decay: 1.0,
                    energy_tail: false,
                }),
            )],
            user_curves: Vec::new(),
            elevation_controls: None,
            rules: None,
            prescribed_start_stage: None,
            navigation: None,
            navigation_initial_stage: None,
            embankment: Vec::new(),
            banks: [0.0, 0.0],
            weir_coefficient: 0.0,
            crest_floor: 640.0,
            ogee: None,
            observed: None,
            gate_trials: false,
            sill_start: false,
            submerged: None,
            stability: 1.0,
            culverts: Vec::new(),
            breach: None,
        }
    }

    /// The sluice structure under a level ogee crest at 683 ft, with a piping breach at 5250.
    fn breached_dam() -> InlineOverflow {
        let mut inline = sluice_structure();
        inline.ogee = Some(Ogee { design_head: 20.0 });
        inline.weir_coefficient = 3.82;
        inline.embankment = vec![[[0.0, 683.0], [6980.0, 683.0]]];
        inline.crest_floor = 683.0;
        inline.bind_breach(&breach_record(BREACH)).unwrap();
        inline
    }

    fn breach_record(text: &str) -> Record {
        crate::breach::read_records(text).unwrap()[0]
    }

    const BREACH: &str = "Breach Data\n       1\n\
        \x20    100    5250      .5       T       F                             2.6       0       T       T               0\n\
        \x20    446     585              .9      .9       T       F       1\n\
        \x20    658      0.     3.2     620       T       F       F                       F       F\n\
        \x20      2\n       0       0       1       1\nHydrograph Data\n";

    fn breach_flow(inline: &InlineOverflow, opening: Option<Opening>, up: f32) -> InlineFlow {
        inline
            .evaluate_openings_noting(
                opening,
                [4.0].into_iter(),
                up,
                590.0,
                590.0,
                32.174,
                |_, _| {},
                &Cell::new(None),
            )
            .unwrap()
    }

    #[test]
    fn a_pipe_adds_to_the_total_and_an_open_breach_to_the_weir() {
        let inline = breached_dam();
        let closed = breach_flow(&inline, None, 660.0);
        assert!(closed.breach.is_none() && closed.weir == 0.0);

        let pipe = Opening {
            width: 10.0,
            bottom: 615.0,
            left_slope: 0.0,
            right_slope: 0.0,
            top: Some(625.0),
        };
        let flow = breach_flow(&inline, Some(pipe), 660.0);
        let breach = flow.breach.unwrap();
        // Full orifice flow at coefficient 0.5 under 40 ft of head over the pipe center.
        let orifice = 0.5 * 100.0 * (64.348_f32 * 40.0).sqrt();
        assert!((breach.discharge - orifice).abs() < 0.01);
        assert_eq!((breach.area, flow.weir), (100.0, 0.0));
        assert_eq!(flow.total.discharge, flow.gate + breach.discharge);
        // Analytic slopes: half the flow over the head, with the opposite sign on the tailwater.
        assert!(!flow.needs_difference);
        assert!((flow.downstream_slope + orifice / 80.0).abs() < 1e-3);
        let gates_alone = closed.total.upstream_slope;
        assert!((flow.total.upstream_slope - gates_alone + flow.downstream_slope).abs() < 1e-3);

        let open = Opening {
            width: 40.0,
            bottom: 640.0,
            left_slope: 0.5,
            right_slope: 0.5,
            top: None,
        };
        let flow = breach_flow(&inline, Some(open), 660.0);
        let breach = flow.breach.unwrap();
        // Bottom at the design head, each side at its mean head of 10 ft.
        let bottom = 2.6 * 40.0 * 20.0_f32.powf(1.5);
        let side = 2.6 * Ogee { design_head: 20.0 }.correction(10.0) * 10.0 * 10.0_f32.powf(1.5);
        assert!((breach.discharge - (bottom + 2.0 * side)).abs() < 0.1);
        assert!((breach.area - (800.0 + 200.0)).abs() < 1e-3);
        assert_eq!(flow.weir, breach.discharge);
        assert_eq!(flow.total.discharge, flow.weir + flow.gate);

        // Over the crest the cut replaces its part of the embankment.
        let over = breach_flow(&inline, Some(open), 684.0);
        let whole = breach_flow(&inline, None, 684.0);
        let replaced = whole.weir * (40.0 + 43.0) / 6980.0;
        let rest = over.weir - over.breach.unwrap().discharge;
        assert!((rest - (whole.weir - replaced)).abs() < 1.0);
    }

    #[test]
    fn breaches_outside_the_inline_form_are_refused() {
        let refused = |change: fn(&mut InlineOverflow), record: &str| {
            let mut inline = breached_dam();
            inline.breach = None;
            change(&mut inline);
            inline
                .bind_breach(&breach_record(record))
                .unwrap_err()
                .feature
        };
        for change in [
            (|s| s.ogee = None) as fn(&mut InlineOverflow),
            |s| s.elevation_controls = Some(Vec::new()),
            |s| s.embankment = vec![[[0.0, 683.0], [5300.0, 683.0]]],
            |s| s.embankment = vec![[[0.0, 619.0], [6980.0, 619.0]]],
        ] {
            assert_eq!(refused(change, BREACH), "plan.breach");
        }
        let lateral = BREACH.replace("T       F       1\n", "T       T       1\n");
        assert_ne!(lateral, BREACH);
        assert_eq!(refused(|_| {}, &lateral), "plan.breach");
        let mut twice = breached_dam();
        let second = twice.bind_breach(&breach_record(BREACH));
        assert_eq!(second.unwrap_err().feature, "plan.breach");
    }

    /// The switch is off on a structure as read, and turning it on marks every sluice group.
    #[test]
    fn upstream_ineffective_areas_split_and_block_the_embankment() {
        let area = |x_left, x_right, elev, permanent| crate::steady::xgeom::Ineffective {
            x_left,
            x_right,
            elev,
            permanent,
        };
        let areas = [area(0.0, 40.0, 12.0, false), area(90.0, 200.0, 11.0, true)];
        let (pieces, blocked) = split_at_ineffective(&[[[0.0, 10.0], [100.0, 20.0]]], &areas);
        let ends: Vec<_> = pieces.iter().map(|piece| piece[1]).collect();
        assert_eq!(ends, [[40.0, 14.0], [90.0, 19.0], [100.0, 20.0]]);
        assert_eq!(blocked, [12.0, f32::NEG_INFINITY, f32::INFINITY]);
    }

    #[test]
    fn the_gate_trials_are_off_until_asked() {
        let standard = |inline: &InlineOverflow| match inline.gates[0].2 {
            GateMode::SluiceBroad(sluice) => sluice.standard_gravity,
            _ => unreachable!("the helper builds a broad-crested sluice"),
        };
        let mut inline = sluice_structure();
        assert!(!inline.gate_trials && !standard(&inline));
        inline.use_gate_trials();
        assert!(inline.gate_trials && standard(&inline));
        // A closed gate has no stage at which the gates alone pass the flow.
        inline.gates[0].1 = GateSchedule::constant(0.0);
        assert_eq!(inline.direct_gate_stage(2000.0), None);
    }

    /// The order of the starting stages, on a structure that passes 100 cfs per foot above
    /// 590 ft, so that 2,000 cfs passes at 610 ft.
    #[test]
    fn the_gate_trials_run_first_and_a_bounded_search_skips_the_top() {
        use crate::steady::Hyd;
        use crate::structure_initial::{InitialBracket, headwater};
        use std::cell::RefCell;

        let run = |bracket: Option<InitialBracket>| {
            let stages = RefCell::new(Vec::new());
            let found = headwater(2000.0, 640.0, 590.0, 693.0, 0.01, bracket, |stage| {
                stages.borrow_mut().push(stage);
                let discharge = (stage - 590.0) * 100.0;
                let flow = InlineFlow {
                    total: GateFlow {
                        discharge,
                        upstream_slope: 100.0,
                    },
                    downstream_slope: 0.0,
                    needs_difference: false,
                    gradient_head: 0.0,
                    weir: 0.0,
                    gate: discharge,
                    breach: None,
                };
                let hyd = Hyd {
                    ws: stage,
                    ..Hyd::default()
                };
                Some((hyd, flow))
            });
            (found.map(|hyd| hyd.ws), stages.into_inner())
        };
        let trials = |critical, direct| {
            Some(InitialBracket::GateTrials {
                critical,
                direct,
                threshold: 641.0,
            })
        };

        // Without the trials the top of the range is evaluated first.
        let (found, stages) = run(None);
        assert_eq!(stages[0], 693.0);
        assert!((found.unwrap() - 610.0).abs() < 0.01);

        // Critical stage, then gates-only stage, then their midpoint. The gates-only stage
        // passes more than the flow, so neither the top nor the threshold is evaluated.
        let (found, stages) = run(trials(595.0, 610.5));
        assert_eq!(&stages[..3], &[595.0, 610.5, 602.75]);
        assert!(!stages.contains(&693.0) && !stages.contains(&641.0));
        assert!((found.unwrap() - 610.0).abs() < 0.01);

        // A critical stage that already passes the flow is the headwater.
        let (found, stages) = run(trials(611.0, 612.0));
        assert_eq!((found, stages), (Some(611.0), vec![611.0]));

        // A gates-only stage below the flow leaves the top to be tried.
        let (_, stages) = run(trials(595.0, 600.0));
        assert_eq!(&stages[..3], &[595.0, 600.0, 693.0]);
    }

    /// The gates-only starting stage of the retained Bald Eagle inline structure.
    #[test]
    fn the_direct_gate_stage_is_where_the_gates_alone_pass_the_flow() {
        let mut inline = sluice_structure();
        inline.gates[0].1 = GateSchedule::constant(6.0);
        inline.use_gate_trials();
        assert_eq!(inline.direct_gate_stage(2000.0), Some(610.851_56));
    }

    /// BaldEagleDamBrk p04 passes 1,000 cfs with its gates open 1 ft, less than the gates take
    /// even at the top of the dam. Its 6.6 start row holds the search from the sill.
    #[test]
    fn gates_that_fall_short_at_the_top_are_told_from_gates_that_do_not() {
        let mut inline = sluice_structure();
        inline.gates[0].1 = GateSchedule::constant(6.0);
        // These gates pass 2,000 cfs at 610.85 ft.
        assert!(inline.gates_fall_short(2000.0, 610.8));
        assert!(!inline.gates_fall_short(2000.0, 610.9));
        inline.gates[0].1 = GateSchedule::constant(0.0);
        assert!(!inline.gates_fall_short(2000.0, 610.8));
        inline.gates.clear();
        assert!(!inline.gates_fall_short(2000.0, 610.8));
    }

    /// An out-of-domain evaluation records the structure, the gate and the failed test, and
    /// the engine adds the step: together they are the `structure.gate_regime_unqualified`
    /// detail.
    #[test]
    fn a_sluice_outside_free_flow_names_structure_gate_test_and_step() {
        let inline = sluice_structure();
        let stop = Cell::new(None::<String>);
        // A head of 3 ft over the invert with a 4 ft opening is below 1.25 openings.
        let flow = inline.evaluate_openings_noting(
            None,
            [4.0].into_iter(),
            593.0,
            589.0,
            589.0,
            32.174,
            |_, _| {},
            &stop,
        );
        assert!(flow.is_none());
        let detail = stop.take().expect("the failed test is recorded");
        let detail = crate::engine::at_step(&detail, 12, 480, 3.0);
        for part in [
            "Bald Eagle Loc Hav 81500",
            "gate Gate #1",
            "the head is below 1.25 gate openings",
            "opening 4 ft",
            "headwater 593 ft",
            "tailwater 589 ft",
            "result not produced",
            "(step 12 of 480, simulation hour 3.0000)",
        ] {
            assert!(detail.contains(part), "{part}: {detail}");
        }
    }

    /// The stop ends the solve under `structure.gate_regime_unqualified`; the dated detail is
    /// exactly the structure, the gate, the failed test, the state and the step.
    #[test]
    fn the_unqualified_gate_regime_stop_is_typed_and_its_text_is_pinned() {
        let inline = sluice_structure();
        let stop = Cell::new(None::<String>);
        let flow = inline.evaluate_openings_noting(
            None,
            [4.0].into_iter(),
            593.0,
            589.0,
            589.0,
            32.174,
            |_, _| {},
            &stop,
        );
        assert!(flow.is_none());
        let refusal = crate::engine::structure_flow_refusal(stop.take());
        let refusal = crate::engine::date_stop(refusal, 12, 480, 3.0);
        assert_eq!(refusal.feature, "structure.gate_regime_unqualified");
        assert_eq!(refusal.planned_phase, "P2");
        assert!(!refusal.invalid);
        assert_eq!(
            refusal.detail,
            "inline structure Bald Eagle Loc Hav 81500, gate Gate #1: the head is below 1.25 \
             gate openings (broad-crested sill regime) (opening 4 ft, headwater 593 ft, \
             tailwater 589 ft); the broad-crested sluice is qualified for free flow only; \
             result not produced (step 12 of 480, simulation hour 3.0000)"
        );
    }

    /// A step without a finite solution is reported with the step and hour it happened at.
    #[test]
    fn a_step_without_a_finite_solution_is_dated() {
        let refusal = crate::Refusal::unsupported("engine.nonfinite_solution", "no solution", "P1");
        let refusal = crate::engine::date_stop(refusal, 3, 10, 0.5);
        assert_eq!(
            refusal.detail,
            "no solution (step 3 of 10, simulation hour 0.5000)"
        );
    }

    /// A structure that cannot be assembled without a recorded gate stop keeps the generic key.
    #[test]
    fn a_structure_stop_without_a_gate_test_keeps_the_generic_key() {
        let refusal = crate::engine::structure_flow_refusal(None);
        let refusal = crate::engine::date_stop(refusal, 3, 10, 0.5);
        assert_eq!(refusal.feature, "engine.structure_flow");
        assert_eq!(
            refusal.detail,
            "structure flow is outside the implemented hydraulic regime \
             (step 3 of 10, simulation hour 0.5000)"
        );
    }

    #[test]
    fn a_qualified_sluice_state_records_no_stop() {
        let inline = sluice_structure();
        let stop = Cell::new(None::<String>);
        let flow = inline.evaluate_openings_noting(
            None,
            [4.0].into_iter(),
            610.0,
            589.0,
            589.0,
            32.174,
            |_, _| {},
            &stop,
        );
        assert!(flow.is_some());
        assert!(stop.take().is_none());
    }

    /// An execution sidecar NODE 5 block for one inline weir, laid out as HEC-RAS 7.0.2 writes
    /// it; `gates` is the text between the structure's two option lines and the crest control.
    fn weir_sidecar(gates: &str) -> String {
        format!(
            "NODE{:>4}{:<16}{:<13}\r\n       F    3.82     .95       T\r\n       F       0     \
             322\r\n{gates}       1       F\r\n       2\r\n       0     657     100     657\r\n\
             Section - XS Manning\r\n       1\r\n       0     .04\r\n       0       0      10      \
             90\r\nNODE{:>4}\r\n",
            5, "Reach", "81500", 1
        )
    }

    /// A weir without gate groups keeps the empty gate section header before its crest; culvert
    /// groups, when present, sit between the two.
    #[test]
    fn a_gateless_weir_reads_its_crest_after_the_empty_gate_header() {
        let text = weir_sidecar("Section - Gate Data\r\n");
        let profile = weir_profile(&text, "Reach", "81500", 0).expect("the crest is read");
        assert_eq!(profile.points, vec![[0.0, 657.0], [100.0, 657.0]]);
        assert_eq!(profile.banks, [10.0, 90.0]);
        let culverts = weir_sidecar(
            "Section - Gate Data\r\nInline Structure Culverts\r\n       1       F       F\r\n       \
             2       2Culvert #1             F       0       0       F    .013\r\n       8       \
             1      20       0\r\n    .013      .5       1      10      10      80     590     \
             589     .01    .001     322       F\r\n    3860    3860    3880    3880\r\n",
        );
        let with = weir_profile(&culverts, "Reach", "81500", 0).expect("crest after culverts");
        assert_eq!(with.points, profile.points);
        // Without the gate section header the block is not one HEC-RAS writes.
        assert!(weir_profile(&weir_sidecar(""), "Reach", "81500", 0).is_err());
        // A gated structure needs its gate centerline sections.
        assert!(weir_profile(&text, "Reach", "81500", 1).is_err());
    }

    #[test]
    fn a_structure_with_a_broad_sluice_gate_says_so() {
        // Q-019: the capability report names the feature, and the CLI caps the tier at L2.
        assert!(sluice_structure().has_broad_sluice());
        let mut other = sluice_structure();
        other.gates[0].2 = GateMode::ClosedSluice;
        assert!(!other.has_broad_sluice());
    }
}
