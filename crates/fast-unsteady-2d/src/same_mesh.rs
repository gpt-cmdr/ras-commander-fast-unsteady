//! Scope guard for SA/2D connections whose two sides are the same 2D flow area (design C).
//!
//! HEC-RAS models a weir or embankment across the interior of one mesh as a "Connection" with
//! the same 2D area upstream and downstream. The original experimental route admits this form:
//!
//! - routing type 1 (`Mode = Weir/Gate/Culverts`), no rating-curve family: `Use RC Family` may be
//!   set only where the structure's rating-curve count (`RC (Count)`) is 0;
//! - overflow through the 2D equations (`Use 2D for Overflow = 1`), with a broad-crested or
//!   ogee crest (the crest enters only as the per-face crest elevation);
//! - at most one gate group, and that group a conventional sluice gate (method 0, head
//!   reference 0) with what stock BaldEagle p06 uses: a broad-crested gate spillway shape, no
//!   momentum, Rehbok, Kindsvater-Carter or user-curve option, and a prescribed opening that stays
//!   constant, open and within the gate height for the whole run ([`gate_disqualifiers`]);
//! - with a gate, the water surface as the weir reference (`Use WS for Weir Reference = 1`), or on
//!   a diffusion-wave plan the energy grade (`= 0`) behind the opt-in ([`ENERGY_REFERENCE`]);
//! - beside one sluice gate group on a HEC-RAS 7.0 diffusion-wave plan, one outlet rating curve
//!   against the head-water stage, behind the opt-in ([`OUTLET_CURVE`], `same_mesh_outlet`);
//! - without gates, weir-equation overflow (`Use 2D for Overflow = 0`) over a broad crest with the
//!   water surface as the weir reference (`same_mesh_weir`), and culvert groups beside either
//!   overflow, in the barrel forms the 1D culvert implements (`same_mesh_culvert`);
//! - no override HW/TW connectivity, no velocity transfer into 2D;
//! - a 2D-only diffusion-wave plan, or a 2D-only SWE-ELM plan whose connections have neither
//!   gates nor culverts and overflow through the 2D equations.
//!
//! A breach of such a connection has its own refusal key, `plan.breach` (`same_mesh_breach`),
//! which the graded form needs no opt-in for (`crate::route::breach_by_default`). Mode-32 bridges have their own (`crate::bridge`) and may stand beside
//! these connections.
//!
//! The form with a gate group runs by default ([`GATED_QUALIFIED`]). So does a connection without
//! gates and culverts that overflows through the mesh or by the weir equation, in the plan form of
//! `crate::route::connection_plan_gap` ([`UNGATED_QUALIFIED`]). Any other needs the opt-in [`UNQUALIFIED_KEY`].
//!
//! Default-off switches extend this route to prescribed user gate curves with weir-equation
//! overflow. Other forms are refused with [`REFUSAL_KEY`] and a detail for each disqualifier.

use crate::same_mesh_outlet::CurveRecord;
use fast_unsteady_bundle::{
    Bundle,
    hdf::{H5, Value},
    ruleset::RuleSet,
};
use std::collections::BTreeMap;

/// Stable refusal key for same-mesh connections.
pub const REFUSAL_KEY: &str = "geometry.same_mesh_connection";

const STRUCTURES: &str = "Geometry/Structures/Attributes";
/// Per-structure table counts, in the row order of [`STRUCTURES`].
const TABLES: &str = "Geometry/Structures/Table Info";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
/// The gravity the culvert-table check builds its barrels with; the check reads the tables only.
const CHECK_GRAVITY: f32 = 32.174;

/// Refusal and opt-in key for the experimental connection form: a connection that fits the form
/// and is not admitted by default ([`default_admitted`]).
pub const UNQUALIFIED_KEY: &str = "geometry.same_mesh_experimental";

/// Stable key of the run-time stop when a step would read a stepped crest face's table above its
/// last knot (`same_mesh_link`). The detail opens with the key; the solve writes no results.
pub const CREST_ABOVE_LAST_KNOT_KEY: &str = "geometry.same_mesh_crest_above_last_knot";

/// Stable key of the run-time stop when a connection's gate leaves the range its law covers:
/// free flow (a submerged weir or sluice state) or an opening above the gate height. The detail
/// opens with the key; the solve writes no results.
pub const GATE_RANGE_KEY: &str = "geometry.same_mesh_gate_range";

/// The stable keys a 2D run-time stop opens its detail with. `solve` reports such a stop under
/// its key instead of the generic `route.solve_rejected`.
pub const STOP_KEYS: [&str; 2] = [CREST_ABOVE_LAST_KNOT_KEY, GATE_RANGE_KEY];

/// The capability key of a connection without gates that runs without the opt-in. It has its own
/// key because no accuracy-tier row counts one.
pub const OVERFLOW_KEY: &str = "geometry.same_mesh_overflow";

/// Whether a connection without gates that fits the experimental form can be admitted without the
/// opt-in. On without culverts in the graded plan form ([`ungated_reason`]), for overflow through
/// the mesh and by the weir equation: docs/same-mesh-connections.md, "Connections without gates".
/// A run that drowns a weir-equation crest is marked with [`UNQUALIFIED_KEY`] when it ends.
pub const UNGATED_QUALIFIED: bool = true;

/// Whether a connection with one sluice gate group that fits the experimental form is admitted
/// without the opt-in. On: stock BaldEagle p06 (120 h) and seven derived p03 plans, four of them
/// with the gate submerged, are L2 against their one-core HEC-RAS 7.0.2 natives
/// (docs/same-mesh-connections.md, "Parity"). A run that leaves the graded gate range or reads a
/// crest face above its last knot still stops ([`STOP_KEYS`]).
pub const GATED_QUALIFIED: bool = true;

/// Whether a connection that fits the experimental form needs no opt-in, by its form.
pub const fn default_admitted(gated: bool) -> bool {
    if gated {
        GATED_QUALIFIED
    } else {
        UNGATED_QUALIFIED
    }
}

/// The `Geometry/Structures/Attributes` fields the guard reads for one connection row.
/// A numeric field is `None` when the bundle has no such column.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionRow {
    pub name: String,
    pub mode: String,
    pub weir_shape: String,
    pub use_2d_for_overflow: Option<f64>,
    pub use_rc_family: Option<f64>,
    /// `RC (Count)` of the structure's `Table Info` row.
    pub rc_count: Option<f64>,
    pub culvert_groups: Option<f64>,
    pub gate_groups: Option<f64>,
    pub override_hw: Option<f64>,
    pub override_tw: Option<f64>,
    pub use_velocity_into_2d: Option<f64>,
    pub use_ws_for_weir_reference: Option<f64>,
}

impl ConnectionRow {
    fn is_internal_flow_boundary(&self) -> bool {
        self.mode == "Weir/Gate/Culverts"
            && (self.use_2d_for_overflow == Some(0.0)
                || self.gate_groups.is_some_and(|n| n > 0.0)
                || self.culvert_groups.is_some_and(|n| n > 0.0))
    }

    /// Whether the rating-curve flag is set on a structure that has no rating curve.
    fn has_empty_rc_family(&self) -> bool {
        self.use_rc_family.is_some_and(|v| v != 0.0) && self.rc_count == Some(0.0)
    }

    /// Neither gates nor culverts: the connection passes water over its crest alone, through the
    /// mesh faces or by the weir equation.
    fn is_overflow_only(&self) -> bool {
        self.gate_groups == Some(0.0) && self.culvert_groups == Some(0.0)
    }
}

/// One `Gate Groups/Attributes` row that belongs to the connection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateRow {
    pub method: f64,
    pub head_reference: f64,
}

/// Plan-level restrictions on the experimental form.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanContext {
    /// Distinct `2D Equation Set` values of the plan.
    pub equation_sets: Vec<String>,
    pub two_d_only: bool,
    /// The plan's HEC-RAS rule set. The experimental route uses the 7.0 rule set.
    pub ruleset: RuleSet,
}

/// One same-mesh connection and its disqualifiers for the experimental form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Classified {
    pub name: String,
    pub area: String,
    pub disqualifiers: Vec<String>,
    /// Why a connection that fits the form still needs the opt-in, when its form alone would not.
    pub opt_in_reason: Option<&'static str>,
}

impl Classified {
    /// Whether this connection fits the form implemented by the experimental route.
    pub fn is_qualified(&self) -> bool {
        self.disqualifiers.is_empty()
    }

    /// The refusal key: [`UNQUALIFIED_KEY`] for the experimental form, else [`REFUSAL_KEY`].
    pub fn key(&self) -> &'static str {
        if self.is_qualified() {
            UNQUALIFIED_KEY
        } else {
            REFUSAL_KEY
        }
    }

    /// The refusal detail; it is pinned by tests and reported by the CLI.
    pub fn detail(&self) -> String {
        if self.is_qualified() {
            let reason = self
                .opt_in_reason
                .map_or_else(String::new, |reason| format!("{reason}; "));
            format!(
                "{} (same-mesh in {}): {reason}experimental routing requires --allow-unqualified-feature {UNQUALIFIED_KEY}",
                self.name, self.area
            )
        } else {
            format!(
                "{} (same-mesh in {}): {}",
                self.name,
                self.area,
                self.disqualifiers.join("; ")
            )
        }
    }
}

fn flag(value: Option<f64>, column: &str, set: &str, out: &mut Vec<String>) {
    match value {
        None => out.push(format!("no '{column}' column")),
        Some(v) if v != 0.0 => out.push(set.to_owned()),
        Some(_) => {}
    }
}

/// The gated form cut to what stock BaldEagle p06 uses: a connection gate group's options beyond its
/// method and head reference, and its prescribed opening schedule. A numeric or text field is
/// `None` when the bundle has no such column.
#[derive(Debug, Clone, PartialEq)]
pub struct GateDetail {
    pub name: String,
    pub height: Option<f64>,
    pub use_momentum: Option<f64>,
    pub use_rehbok: Option<f64>,
    pub use_kindsvater_carter: Option<f64>,
    pub spillway_shape: Option<String>,
    pub user_curve_set: Option<String>,
    /// The prescribed opening ordinates in ft, or why they could not be read.
    pub openings: Result<Vec<f32>, String>,
}

/// The disqualifiers of one gate group beyond method and head reference: what stock BaldEagle
/// p06 and the gated BaldEagle p03 base plan do not use (both have one Method 0 group, no options,
/// a broad-crested gate spillway shape and a constant 2 ft opening). The gate law has been
/// compared with HEC-RAS only there, so any other option or a schedule that closes the gate,
/// changes it or opens it beyond the gate height is refused before the run.
pub fn gate_disqualifiers(gate: &GateDetail) -> Vec<String> {
    scheduled_gate_disqualifiers(gate, false)
}

fn scheduled_gate_disqualifiers(gate: &GateDetail, uses_curve: bool) -> Vec<String> {
    let mut out = gate_option_disqualifiers(gate, uses_curve);
    out.extend(opening_disqualifiers(gate, uses_curve));
    gate_reasons(gate, out)
}

/// `reasons` with the gate group they are about.
fn gate_reasons(gate: &GateDetail, reasons: Vec<String>) -> Vec<String> {
    let named = |reason| format!("gate group {:?}: {reason}", gate.name);
    reasons.into_iter().map(named).collect()
}

/// What the group's options leave outside the gate law. The geometry alone tells it.
fn gate_option_disqualifiers(gate: &GateDetail, uses_curve: bool) -> Vec<String> {
    let mut out = Vec::new();
    for (value, column, set) in [
        (gate.use_momentum, "Use Momentum", "momentum option"),
        (gate.use_rehbok, "Use Rehbok", "Rehbok weir coefficient"),
        (
            gate.use_kindsvater_carter,
            "Use Kindsvater Carter",
            "Kindsvater-Carter weir coefficient",
        ),
    ] {
        flag(value, column, set, &mut out);
    }
    if uses_curve {
        if gate.user_curve_set.as_deref().is_none_or(str::is_empty) {
            out.push("no user curve set".into());
        }
    } else {
        match gate.spillway_shape.as_deref() {
            Some("Broad Crested") => {}
            Some(shape) => out.push(format!(
                "gate spillway shape {shape:?} (broad crested only)"
            )),
            None => out.push("no 'Spillway Shape' column".into()),
        }
        match gate.user_curve_set.as_deref() {
            Some("") => {}
            Some(set) => out.push(format!("user curve set {set:?}")),
            None => out.push("no 'User Curve Set' column".into()),
        }
    }
    out
}

fn opening_disqualifiers(gate: &GateDetail, uses_curve: bool) -> Vec<String> {
    let mut out = Vec::new();
    match &gate.openings {
        Err(reason) => out.push(reason.clone()),
        Ok(values) if values.is_empty() => out.push("the opening schedule has no ordinates".into()),
        Ok(values) => {
            let low = values.iter().copied().fold(f32::INFINITY, f32::min);
            let high = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if low <= 0.0 && !uses_curve {
                out.push(format!(
                    "the opening schedule closes the gate ({low} ft; an open gate only)"
                ));
            } else if low < 0.0 {
                out.push(format!("negative gate opening ({low} ft)"));
            }
            match gate.height {
                Some(height) if f64::from(high) > height => out.push(format!(
                    "the opening schedule reaches {high} ft, above the gate height {height} ft"
                )),
                Some(_) => {}
                None => out.push("no 'Height' column".into()),
            }
            if low != high && !uses_curve {
                out.push(format!(
                    "the opening schedule changes from {low} to {high} ft (a constant opening only)"
                ));
            }
        }
    }
    out
}

/// The prescribed opening ordinates of gate group `name` at structure node `node` in the
/// execution boundary file, in the layout `coupling::Series::gate` reads (HEC-RAS 7.0): each
/// `Time Series of Gate Opening Data for:` block, its control line (node, then `1 T F F` for a
/// prescribed time series), `Gate: <name>`, the ordinate count and 16-column (hour, opening)
/// pairs. Only the admission check reads it; the run reads the schedule with `Series::gate`.
fn prescribed_openings(sidecar: &str, node: f64, name: &str) -> Result<Vec<f32>, String> {
    const HEADER: &str = "Number of Gate Groups and Internal Boundaries with Gates";
    const BLOCK: &str = "Time Series of Gate Opening Data for:";
    let lines: Vec<&str> = sidecar.lines().collect();
    let Some(start) = lines.iter().position(|line| line.trim() == HEADER) else {
        return Err("no prescribed opening schedule in the boundary file".into());
    };
    let mut k = start + 2;
    while lines.get(k).is_some_and(|line| line.starts_with(BLOCK)) {
        let control: Vec<&str> = lines
            .get(k + 1)
            .map(|line| line.split_whitespace().collect())
            .unwrap_or_default();
        let gate = lines
            .get(k + 2)
            .and_then(|line| line.strip_prefix("Gate:"))
            .map(str::trim);
        let count = lines
            .get(k + 3)
            .and_then(|line| line.trim().parse::<usize>().ok())
            .ok_or("the opening schedule has no valid ordinate count")?;
        let mut values = Vec::with_capacity(count);
        k += 4;
        while values.len() < count {
            let line = lines.get(k).ok_or("the opening schedule ends early")?;
            let (pairs, rest) = line.as_bytes().as_chunks::<16>();
            if pairs.is_empty() || !rest.is_empty() || values.len() + pairs.len() > count {
                return Err("the opening schedule is not fixed-width (hour, opening) pairs".into());
            }
            for pair in pairs {
                let value = std::str::from_utf8(&pair[8..])
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or("the opening schedule has an invalid opening")?;
                values.push(value);
            }
            k += 1;
        }
        if control.first().and_then(|c| c.parse::<f64>().ok()) == Some(node) && gate == Some(name) {
            return if control.get(1..) == Some(&["1", "T", "F", "F"][..]) {
                Ok(values)
            } else {
                Err(format!(
                    "the opening is not a prescribed time series (control {:?})",
                    control.get(1..).unwrap_or_default().join(" ")
                ))
            };
        }
    }
    Err("no prescribed opening schedule for the gate group".into())
}

/// The disqualifiers of one same-mesh connection row, in a fixed order.
pub fn disqualifiers(row: &ConnectionRow, gates: &[GateRow], plan: &PlanContext) -> Vec<String> {
    connection_disqualifiers(row, gates, plan, crate::RuleSwitches::default())
}

fn curve_form(row: &ConnectionRow, gates: &[GateRow], switches: crate::RuleSwitches) -> bool {
    switches.same_mesh_weir_equation
        && switches.same_mesh_user_gate
        && row.use_2d_for_overflow == Some(0.0)
        && matches!(row.use_ws_for_weir_reference, Some(0.0 | 1.0))
        && row.gate_groups == Some(1.0)
        && matches!(
            gates,
            [GateRow {
                method: 4.0,
                head_reference: 0.0
            }]
        )
}

fn connection_disqualifiers(
    row: &ConnectionRow,
    gates: &[GateRow],
    plan: &PlanContext,
    switches: crate::RuleSwitches,
) -> Vec<String> {
    let mut out = Vec::new();
    let curve = curve_form(row, gates, switches);
    // A diffusion-wave mesh has no velocity head: 7.0.2 takes the same weir and gate heads for
    // either weir reference ([`ENERGY_REFERENCE`]).
    let diffusion_wave = matches!(plan.equation_sets.as_slice(), [e] if e == "Diffusion Wave");
    match row.mode.as_str() {
        "Weir/Gate/Culverts" => {}
        "Bridge Opening" => out.push("bridge mode (routing type 32)".into()),
        other => out.push(format!("routing mode {other:?} (routing type 1 only)")),
    }
    if !row.has_empty_rc_family() {
        flag(
            row.use_rc_family,
            "Use RC Family",
            "rating-curve family",
            &mut out,
        );
    }
    match row.use_2d_for_overflow {
        None => out.push("no 'Use 2D for Overflow' column".into()),
        Some(1.0) => {}
        Some(0.0)
            if row.weir_shape == "Broad Crested" && (row.gate_groups == Some(0.0) || curve) =>
        {
            // The weir heads are the cell water surfaces.
            match row.use_ws_for_weir_reference {
                Some(1.0) => {}
                Some(0.0) if diffusion_wave => {}
                None => out.push("no 'Use WS for Weir Reference' column".into()),
                Some(_) if curve => {}
                Some(_) => out.push(
                    "weir-equation heads from the energy grade (Use WS for Weir Reference = 0), \
                     not implemented"
                        .into(),
                ),
            }
        }
        Some(0.0) if row.weir_shape != "Broad Crested" => out.push(format!(
            "weir-equation overflow over a {:?} crest (broad crested only)",
            row.weir_shape
        )),
        Some(_) => out.push(
            "gated weir-equation overflow (Use 2D for Overflow = 0 with gates; design C3)".into(),
        ),
    }
    if !matches!(row.weir_shape.as_str(), "Broad Crested" | "Ogee") {
        out.push(format!("weir shape {:?}", row.weir_shape));
    }
    match row.culvert_groups {
        None => out.push("no 'Culvert Groups' column".into()),
        // The barrel forms are checked against the culvert tables by `connections`.
        Some(n) if n != 0.0 && row.gate_groups != Some(0.0) => {
            out.push(format!("{n} culvert group(s) beside gates"));
        }
        Some(_) => {}
    }
    match row.gate_groups {
        None => out.push("no 'Gate Groups' column".into()),
        Some(0.0) => {}
        Some(1.0) => {
            if gates.len() != 1 {
                out.push(format!(
                    "gate group count 1 but {} gate group row(s)",
                    gates.len()
                ));
            } else if !curve && (gates[0].method != 0.0 || gates[0].head_reference != 0.0) {
                out.push(format!(
                    "non-sluice gate (method {}, head reference {})",
                    gates[0].method, gates[0].head_reference
                ));
            }
        }
        Some(n) => out.push(format!("{n} gate groups (at most one sluice group)")),
    }
    // The gate law takes its heads from the cell water surfaces. With the weir reference off the
    // plan is taken to ask for energy-grade heads (assumption), which are not implemented.
    if row.gate_groups.is_some_and(|groups| groups > 0.0) && !curve {
        match row.use_ws_for_weir_reference {
            Some(1.0) => {}
            Some(0.0) if diffusion_wave => {}
            None => out.push("no 'Use WS for Weir Reference' column".into()),
            Some(_) => out.push(
                "gate heads from the energy grade (Use WS for Weir Reference = 0), not implemented"
                    .into(),
            ),
        }
    }
    flag(
        row.override_hw,
        "Use Override HW Connectivity",
        "override HW connectivity",
        &mut out,
    );
    flag(
        row.override_tw,
        "Use Override TW Connectivity",
        "override TW connectivity",
        &mut out,
    );
    flag(
        row.use_velocity_into_2d,
        "Use Velocity into 2D",
        "velocity transfer into 2D",
        &mut out,
    );
    if !plan.two_d_only {
        out.push("1D reaches in the plan (2D-only plans only)".into());
    }
    match plan.equation_sets.as_slice() {
        [e] if e == "Diffusion Wave" => {}
        // The crest sections replace the face tables, which the SWE-ELM face equations read too.
        [e] if e == "SWE-ELM" && row.is_overflow_only() && plan.ruleset == RuleSet::Hecras70 => {}
        [e] if e == "SWE-ELM" && row.is_overflow_only() => out.push(
            "2D Equation Set SWE-ELM under the HEC-RAS 6.6 rule set (diffusion wave only)".into(),
        ),
        sets => out.push(format!("2D Equation Set {sets:?} (diffusion wave only)")),
    }
    out
}

/// The disqualifiers of the outlet rating curves `own` of one connection: HEC-RAS results cover
/// one curve beside one sluice gate group with overflow through the 2D equations, on a HEC-RAS 7.0
/// diffusion-wave plan (`same_mesh_outlet`).
fn outlet_disqualifiers(
    row: &ConnectionRow,
    gates: &[GateRow],
    plan: &PlanContext,
    own: &[&CurveRecord],
) -> Vec<String> {
    let mut out: Vec<String> = own.iter().flat_map(|r| r.disqualifiers()).collect();
    if own.len() > 1 {
        out.push(format!("{} outlet rating curves (one only)", own.len()));
    }
    let sluice = matches!(gates, [gate] if gate.method == 0.0);
    let compared = sluice
        && row.gate_groups == Some(1.0)
        && row.culvert_groups == Some(0.0)
        && row.use_2d_for_overflow == Some(1.0)
        && plan.ruleset == RuleSet::Hecras70;
    if !own.is_empty() && !compared {
        out.push(
            "an outlet rating curve outside a HEC-RAS 7.0 connection with one sluice gate group, \
             no culverts and overflow through the 2D equations"
                .into(),
        );
    }
    out
}

fn texts(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Texts(v)) => v.clone(),
        Some(Value::Text(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// Classify every same-mesh connection in the bundle, in structure-table order. A connection
/// that fits a form admitted by default raises no refusal and is left out.
pub fn classify(bundle: &Bundle) -> Result<Vec<Classified>, String> {
    Ok(connections(bundle)?
        .into_iter()
        .filter(|c| !c.admitted_by_default())
        .map(|c| c.classified)
        .collect())
}

/// A form refusal stops model construction. In that case, check the other
/// layouts and all readable culvert groups here so placement errors survive too.
/// Keep experimental admissions separate from hard refusals.
pub(crate) fn precheck(bundle: &Bundle) -> Result<Vec<(&'static str, String)>, String> {
    let mut all = connections(bundle)?;
    if all.iter().any(|c| !c.classified.is_qualified())
        && let Ok(geometry) = crate::geometry::Geometry::from_bundle(bundle)
        && let Ok(layouts) = crate::same_mesh_layout::SameMeshLayout::read_each(bundle, &geometry)
    {
        // Both readers select the same non-bridge rows in structure-table order.
        for (connection, layout) in all.iter_mut().zip(layouts) {
            let reasons = &mut connection.classified.disqualifiers;
            match layout {
                Err(why) => reasons.push(why),
                Ok(layout) => reasons.extend(crate::same_mesh_culvert::Culvert::placement_errors(
                    connection.groups.drain(..),
                    &geometry.areas[layout.area],
                    &layout,
                )),
            }
        }
    }
    let mut out = Vec::new();
    let results = all.iter().map(|c| {
        if !c.classified.is_qualified() {
            Err(c.classified.detail())
        } else {
            if !c.admitted_by_default() {
                out.push((UNQUALIFIED_KEY, c.classified.detail()));
            }
            Ok(())
        }
    });
    if let Err(why) = collect_reads("same-mesh connections", results) {
        out.push((REFUSAL_KEY, why));
    }
    Ok(out)
}

/// Collect independent reads in table order. Keep the original detail for one refusal.
pub(crate) fn collect_reads<T>(
    kind: &str,
    reads: impl ExactSizeIterator<Item = Result<T, String>>,
) -> Result<Vec<T>, String> {
    let total = reads.len();
    let mut valid = Vec::with_capacity(total);
    let mut failures = Vec::new();
    for read in reads {
        match read {
            Ok(value) => valid.push(value),
            Err(why) => failures.push(why),
        }
    }
    match failures.len() {
        0 => Ok(valid),
        1 => Err(failures.pop().unwrap()),
        count => Err(format!(
            "{count} of {total} {kind} cannot run:\n- {}",
            failures.join("\n- ")
        )),
    }
}

/// Whether the plan has a same-mesh connection, admitted or not.
pub fn present(bundle: &Bundle) -> Result<bool, String> {
    Ok(!connections(bundle)?.is_empty())
}

/// The names of the same-mesh connections admitted by default, in structure-table order.
pub fn admitted_by_default(bundle: &Bundle) -> Result<Vec<String>, String> {
    Ok(connections(bundle)?
        .into_iter()
        .filter(Connection::admitted_by_default)
        .map(|c| c.classified.name)
        .collect())
}

/// The names of the connections without gates admitted by default ([`OVERFLOW_KEY`]), in
/// structure-table order.
pub fn overflow_by_default(bundle: &Bundle) -> Result<Vec<String>, String> {
    Ok(connections(bundle)?
        .into_iter()
        .filter(|c| !c.gated && c.admitted_by_default())
        .map(|c| c.classified.name)
        .collect())
}

/// For each connection that needs the opt-in and whose form a comparison showed to differ from
/// HEC-RAS, its name and what differed. The other forms were compared and match, or were never
/// compared.
pub fn recorded_mismatches(bundle: &Bundle) -> Result<Vec<String>, String> {
    Ok(connections(bundle)?
        .into_iter()
        .filter(|c| c.classified.is_qualified() && !c.admitted_by_default())
        .filter_map(|c| {
            c.mismatch
                .map(|what| format!("{}: {what}", c.classified.name))
        })
        .collect())
}

/// Whether the plan has a same-mesh connection with gates, admitted or not.
pub fn has_gated_connection(bundle: &Bundle) -> Result<bool, String> {
    Ok(connections(bundle)?.iter().any(|c| c.gated))
}

/// Whether the plan has at least one same-mesh connection and none of them has gates.
pub fn has_only_ungated_connections(bundle: &Bundle) -> Result<bool, String> {
    let all = connections(bundle)?;
    Ok(!all.is_empty() && all.iter().all(|c| !c.gated))
}

/// One same-mesh connection as [`connections`] reads it.
struct Connection {
    classified: Classified,
    groups: Vec<fast_unsteady_fd1d::ConnectionCulvertGroup>,
    gated: bool,
    /// The form runs only with the opt-in, whatever [`default_admitted`] says for it.
    opt_in_only: bool,
    /// What a comparison with HEC-RAS showed to differ for the form ([`mismatch`]).
    mismatch: Option<&'static str>,
}

impl Connection {
    fn admitted_by_default(&self) -> bool {
        self.classified.is_qualified() && default_admitted(self.gated) && !self.opt_in_only
    }
}

/// Why a gated connection needs the opt-in on a Courant plan that starts with an initial-condition
/// ramp-up ([`initial_ramp`]). The ramp itself is reproduced: after ramps of 0.5 to 20 h the start
/// and the first output rows are those of HEC-RAS 7.0.2. Over 72 h, derived BaldEagle p03 with
/// stock p06's Courant controls is still 0.017 ft off on two of 18,066 cells, near hours 37 and 49
/// (docs/same-mesh-connections.md).
pub const COURANT_AFTER_RAMP: &str = "a gated connection under Courant stepping after an initial-condition ramp-up is not graded at L2";

/// Why a diffusion-wave connection whose weir or gate heads are set to the energy grade
/// (`Use WS for Weir Reference = 0`, every HEC-RAS 6.x compile) needs the opt-in. HEC-RAS 7.0.2
/// takes the same heads either way on a diffusion-wave mesh, which carries no velocity head. With
/// the setting 0 on every structure, one-core 7.0.2 runs of derived BaldEagle p05 write results
/// bitwise identical to the same plans with 1: the gated Sayers Dam beside seven bridges and three
/// weir-equation levees, the gate passing up to 1,234 cfs (280 of 280 datasets), and Sayers Dam
/// ungated, overflowing by the weir equation at up to 16,053 cfs (196 of 196). This engine runs
/// the water-surface heads for both settings. The setting is written only by 6.x compiles, so the
/// opt-in keeps such a plan from running by default on that evidence alone.
pub const ENERGY_REFERENCE: &str = "weir and gate heads from the energy grade (Use WS for Weir Reference = 0) run as water-surface heads, which HEC-RAS 7.0.2 takes for both settings on a diffusion-wave mesh";

/// Why a gated connection of a HEC-RAS 6.6 plan that starts with an initial-condition ramp-up needs
/// the opt-in, on a fixed step too: BaldEagle p03, the one such plan compared with HEC-RAS 6.6, is
/// at L2 with the faer solver and 0.0126 ft off on one cell below the gate with oneMKL
/// (docs/rulesets.md).
pub const HECRAS_66_AFTER_RAMP: &str = "a gated connection of a HEC-RAS 6.6 plan after an initial-condition ramp-up is not at L2 against HEC-RAS 6.6 with every solver";

/// Why a gated connection with an outlet rating curve needs the opt-in: one model is the only
/// plan of HEC-RAS origin compared with it, and its flow misses L2 there ([`mismatch`];
/// docs/same-mesh-connections.md, "Outlet rating curve").
pub const OUTLET_CURVE: &str =
    "an outlet rating curve beside the gates is compared with HEC-RAS on one model";

/// Why a connection that fits the form still needs the opt-in, if it does. `energy_reference`: its
/// weir or gate heads are set to the energy grade ([`ENERGY_REFERENCE`]).
///
/// Every HEC-RAS 6.6 compile writes `Use WS for Weir Reference = 0`, and on a diffusion-wave mesh
/// its results are those of the water-surface heads: BaldEagle p06 under the 6.6 rule set is L2
/// against HEC-RAS 6.6 (0.00012 ft). So the setting alone holds back no gated 6.6 connection.
fn opt_in_reason(
    ruleset: RuleSet,
    gated: bool,
    energy_reference: bool,
    ramp: bool,
    courant: bool,
) -> Option<&'static str> {
    let hecras66 = ruleset == RuleSet::Hecras66;
    if gated && ramp && hecras66 {
        return Some(HECRAS_66_AFTER_RAMP);
    }
    if gated && ramp && courant {
        return Some(COURANT_AFTER_RAMP);
    }
    (energy_reference && !(gated && hecras66)).then_some(ENERGY_REFERENCE)
}

/// Why a connection without gates needs the opt-in, or `None` for the form that runs without it:
/// overflow over the crest alone, through the mesh or by the weir equation, in a plan without
/// `plan_gap` (`crate::route::connection_plan_gap`) and without a gated same-mesh connection
/// (`gate_beside`). `at_perimeter`: a weir-equation crest reaches the area's perimeter, where the
/// face point at its end has no mesh face beyond it; no comparison has one. `decay_changed`: the
/// plan's 1D-2D weir submergence decay exponent is not 1, which overflow through the mesh never
/// reads.
fn ungated_reason(
    row: &ConnectionRow,
    plan_gap: Option<&'static str>,
    gate_beside: bool,
    at_perimeter: bool,
    decay_changed: bool,
) -> Option<&'static str> {
    if row.use_2d_for_overflow.is_none() {
        Some("with an unknown overflow method")
    } else if !row.is_overflow_only() {
        Some("with culverts")
    } else if gate_beside {
        Some("beside a gated connection in the same mesh")
    } else if at_perimeter {
        Some("overflow by the weir equation up to the area's perimeter")
    } else if decay_changed && row.use_2d_for_overflow == Some(0.0) {
        Some("overflow by the weir equation with a changed submergence decay exponent")
    } else {
        plan_gap
    }
}

/// What a comparison with HEC-RAS showed to differ for a form behind the opt-in, or `None`
/// (docs/same-mesh-connections.md, docs/2d-breach.md). `reason` is its [`opt_in_reason`], and
/// `pool_beside` says that the plan also joins a storage area to a 2D area. `outlet_curve` counts
/// whatever the reason is, because another one (the energy grade) can come first.
fn mismatch(
    row: &ConnectionRow,
    swe_elm: bool,
    pool_beside: bool,
    outlet_curve: bool,
    reason: Option<&'static str>,
) -> Option<&'static str> {
    let weir_equation = row.use_2d_for_overflow == Some(0.0);
    if reason == Some(COURANT_AFTER_RAMP) {
        Some(
            "a gated connection under Courant stepping after an initial ramp-up is up to \
             0.017 ft off on two cells",
        )
    } else if reason == Some(HECRAS_66_AFTER_RAMP) {
        Some(
            "a gated connection of a HEC-RAS 6.6 plan after an initial ramp-up is up to \
             0.0126 ft off on one cell beside the gate",
        )
    } else if outlet_curve {
        Some(
            "with an outlet rating curve beside the gates, flow is up to 0.64 % off, against a \
             limit of 0.1 %",
        )
    } else if row.culvert_groups.is_some_and(|groups| groups > 0.0) {
        Some("with culverts, up to 1.9 ft off in a few cells beside the connection")
    } else if weir_equation && swe_elm {
        Some("overflow by the weir equation on SWE-ELM is up to 5.4 ft off")
    } else if swe_elm && pool_beside {
        Some("beside a storage-area connection on SWE-ELM, up to 7.4 ft off")
    } else {
        None
    }
}

/// Whether some 2D area of the plan starts with an initial-condition ramp-up
/// (`2D Initial Conditions Ramp Up Time (hrs)` above 0).
fn initial_ramp(parameters: &BTreeMap<String, Value>) -> bool {
    match parameters.get("2D Initial Conditions Ramp Up Time (hrs)") {
        Some(Value::Floats(hours)) => hours.iter().any(|&h| h > 0.0),
        Some(value) => value.as_f64().is_some_and(|h| h > 0.0),
        None => false,
    }
}

/// `Use Momentum` of a gate group whose table lacks the column: 0 in a file from before HEC-RAS 7.0,
/// unknown in one from 7.0, where every compile writes it.
fn absent_momentum(written_by: RuleSet) -> Option<f64> {
    match written_by {
        RuleSet::Hecras66 => Some(0.0),
        RuleSet::Hecras70 => None,
    }
}

/// Whether either end of a connection is a face point on the perimeter of its 2D area.
fn ends_on_perimeter(
    bundle: &Bundle,
    structure: usize,
    name: &str,
    area: &str,
) -> Result<bool, String> {
    let points = crate::weir_connectivity::WeirConnectivityTable::read(bundle)?
        .side(structure, name, "HW")?;
    let path = format!("Geometry/2D Flow Areas/{area}/FacePoints Is Perimeter");
    let (_, perimeter) = bundle.h5.i32_array(&path)?;
    Ok([points.first(), points.last()]
        .into_iter()
        .flatten()
        .any(|&(point, _)| perimeter.get(point) != Some(&0)))
}

/// The structure rows of a geometry, as far as the guard reads them.
struct StructureTable {
    /// `Type`, `Mode`, `US Type`, `US SA/2D`, `DS Type`, `DS SA/2D`, `Weir Shape`, `Connection`.
    fields: Vec<Vec<String>>,
    /// Columns by name; `None` for one the table lacks.
    columns: BTreeMap<&'static str, Option<Vec<f64>>>,
    rc_counts: Option<Vec<f64>>,
}

impl StructureTable {
    /// Without rows when the geometry has no structures.
    fn read(h: &H5) -> Result<Self, String> {
        let count = h
            .shape(STRUCTURES)?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
        if count == 0 {
            return Ok(Self {
                fields: Vec::new(),
                columns: BTreeMap::new(),
                rc_counts: None,
            });
        }
        let fields = h.compound_strings(
            STRUCTURES,
            &[
                "Type",
                "Mode",
                "US Type",
                "US SA/2D",
                "DS Type",
                "DS SA/2D",
                "Weir Shape",
                "Connection",
            ],
        )?;
        let columns = [
            "Use RC Family",
            "Use 2D for Overflow",
            "Culvert Groups",
            "Gate Groups",
            "Use Override HW Connectivity",
            "Use Override TW Connectivity",
            "Use Velocity into 2D",
            "Use WS for Weir Reference",
        ];
        Ok(Self {
            fields,
            columns: columns
                .map(|name| (name, h.compound_number(STRUCTURES, name).ok()))
                .into(),
            rc_counts: h.compound_number(TABLES, "RC (Count)").ok(),
        })
    }

    fn number(&self, column: &str, i: usize) -> Option<f64> {
        at(self.columns.get(column)?, i)
    }

    /// Whether a row is a connection with one 2D area on both sides. A mode-32 bridge has its own
    /// refusal and opt-in (`crate::bridge::KEY`).
    fn is_same_mesh(item: &[String]) -> bool {
        item[0] == "Connection"
            && item[2] == "2D"
            && item[4] == "2D"
            && item[3] == item[5]
            && item[1] != crate::bridge::MODE
    }

    fn row(&self, i: usize) -> ConnectionRow {
        let item = &self.fields[i];
        ConnectionRow {
            name: item[7].clone(),
            mode: item[1].clone(),
            weir_shape: item[6].clone(),
            use_2d_for_overflow: self.number("Use 2D for Overflow", i),
            use_rc_family: self.number("Use RC Family", i),
            rc_count: at(&self.rc_counts, i),
            culvert_groups: self.number("Culvert Groups", i),
            gate_groups: self.number("Gate Groups", i),
            override_hw: self.number("Use Override HW Connectivity", i),
            override_tw: self.number("Use Override TW Connectivity", i),
            use_velocity_into_2d: self.number("Use Velocity into 2D", i),
            use_ws_for_weir_reference: self.number("Use WS for Weir Reference", i),
        }
    }
}

/// Only the tested internal-flow forms. A rating curve alone is not a gate or a culvert.
pub(crate) fn internal_flow_connections(h: &H5) -> Result<Vec<(usize, String, String)>, String> {
    let table = StructureTable::read(h)?;
    Ok(table
        .fields
        .iter()
        .enumerate()
        .filter(|(_, item)| StructureTable::is_same_mesh(item))
        .map(|(id, item)| (id, item[3].clone(), table.row(id)))
        .filter(|(_, _, row)| row.is_internal_flow_boundary())
        .map(|(id, area, row)| (id, area, row.name))
        .collect())
}

fn at(values: &Option<Vec<f64>>, i: usize) -> Option<f64> {
    values.as_ref().and_then(|v| v.get(i).copied())
}

/// The gate groups of a geometry.
#[derive(Default)]
struct GateTable {
    /// The structure of each group, and what decides its law.
    rows: Vec<(f64, GateRow)>,
    names: Vec<Vec<String>>,
    /// `Height`, `Use Momentum`, `Use Rehbok`, `Use Kindsvater Carter`.
    numbers: [Option<Vec<f64>>; 4],
    /// `Spillway Shape`, `User Curve Set`.
    texts: [Option<Vec<String>>; 2],
}

impl GateTable {
    fn read(h: &H5) -> Result<Self, String> {
        if !h.exists(GATES)? {
            return Ok(Self::default());
        }
        let ids = h.compound_number(GATES, "Structure ID")?;
        let methods = h.compound_number(GATES, "Method")?;
        let references = h.compound_number(GATES, "Head Reference")?;
        let number = |field: &str| h.compound_number(GATES, field).ok();
        let text = |field: &str| {
            h.compound_strings(GATES, &[field]).ok().map(|rows| {
                rows.into_iter()
                    .map(|mut r| r.remove(0))
                    .collect::<Vec<_>>()
            })
        };
        Ok(Self {
            rows: ids
                .into_iter()
                .zip(methods.into_iter().zip(references))
                .map(|(id, (method, head_reference))| {
                    (
                        id,
                        GateRow {
                            method,
                            head_reference,
                        },
                    )
                })
                .collect(),
            names: h.compound_strings(GATES, &["Name"])?,
            numbers: [
                "Height",
                "Use Momentum",
                "Use Rehbok",
                "Use Kindsvater Carter",
            ]
            .map(number),
            texts: ["Spillway Shape", "User Curve Set"].map(text),
        })
    }

    fn of(&self, structure: usize) -> Vec<GateRow> {
        self.rows
            .iter()
            .filter(|(id, _)| *id == structure as f64)
            .map(|&(_, g)| g)
            .collect()
    }

    /// The options of a structure's gate groups, with the openings `openings` finds by name.
    fn details(
        &self,
        structure: usize,
        mut openings: impl FnMut(&str) -> Result<Vec<f32>, String>,
    ) -> Vec<GateDetail> {
        let [height, momentum, rehbok, kindsvater] = &self.numbers;
        let [shape, curves] = &self.texts;
        let text = |values: &Option<Vec<String>>, g: usize| {
            values.as_ref().and_then(|v| v.get(g).cloned())
        };
        let own = self.rows.iter().enumerate();
        own.filter(|(_, (id, _))| *id == structure as f64)
            .map(|(g, _)| {
                let name = self.names[g][0].clone();
                GateDetail {
                    openings: openings(&name),
                    name,
                    height: at(height, g),
                    use_momentum: at(momentum, g),
                    use_rehbok: at(rehbok, g),
                    use_kindsvater_carter: at(kindsvater, g),
                    spillway_shape: text(shape, g),
                    user_curve_set: text(curves, g),
                }
            })
            .collect()
    }
}

/// The same-mesh connections of a geometry HEC-RAS has not prepared yet that no permission admits,
/// whatever the preparation adds. `written_by` is the release that wrote the geometry HDF, when it
/// is one with a rule set.
///
/// What the preparation can still change counts in the plan's favour: a column the file lacks
/// because it is newer than the file, the weir reference (every 6.x compile writes 0), the culvert
/// barrels and the gate openings. So does an outlet rating curve that cannot be read; the second
/// value says why it could not be.
pub(crate) fn refused_before_preparation(
    h: &H5,
    plan: &PlanContext,
    written_by: Option<RuleSet>,
) -> Result<(Vec<Classified>, Option<String>), String> {
    let table = StructureTable::read(h)?;
    let gates = GateTable::read(h)?;
    let (outlets, unread) = match CurveRecord::read_all(h) {
        Ok(outlets) => (outlets, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let switches = crate::rule_switches::switches();
    let mut out = Vec::new();
    for (i, item) in table.fields.iter().enumerate() {
        if !StructureTable::is_same_mesh(item) {
            continue;
        }
        let read = table.row(i);
        let row = ConnectionRow {
            weir_shape: if read.weir_shape.is_empty() {
                "Broad Crested".into()
            } else {
                read.weir_shape
            },
            use_2d_for_overflow: read.use_2d_for_overflow.or(Some(1.0)),
            use_rc_family: read.use_rc_family.or(Some(0.0)),
            rc_count: read.rc_count.or(Some(0.0)),
            culvert_groups: read.culvert_groups.or(Some(0.0)),
            gate_groups: read.gate_groups.or(Some(0.0)),
            override_hw: read.override_hw.or(Some(0.0)),
            override_tw: read.override_tw.or(Some(0.0)),
            use_velocity_into_2d: read.use_velocity_into_2d.or(Some(0.0)),
            use_ws_for_weir_reference: match (plan.ruleset, written_by) {
                (RuleSet::Hecras66, _) => Some(0.0),
                (RuleSet::Hecras70, Some(RuleSet::Hecras70)) => {
                    read.use_ws_for_weir_reference.or(Some(1.0))
                }
                (RuleSet::Hecras70, _) => Some(1.0),
            },
            ..read
        };
        let own = gates.of(i);
        let curve = curve_form(&row, &own, switches);
        let mut reasons = connection_disqualifiers(&row, &own, plan, switches);
        let curves: Vec<_> = outlets.iter().filter(|r| r.structure == i).collect();
        reasons.extend(outlet_disqualifiers(&row, &own, plan, &curves));
        for gate in gates.details(i, |_| Ok(Vec::new())) {
            let gate = GateDetail {
                use_momentum: gate.use_momentum.or(Some(0.0)),
                use_rehbok: gate.use_rehbok.or(Some(0.0)),
                use_kindsvater_carter: gate.use_kindsvater_carter.or(Some(0.0)),
                spillway_shape: gate.spillway_shape.or(Some("Broad Crested".into())),
                user_curve_set: gate.user_curve_set.or(Some(String::new())),
                ..gate
            };
            reasons.extend(gate_reasons(&gate, gate_option_disqualifiers(&gate, curve)));
        }
        if !reasons.is_empty() {
            out.push(Classified {
                name: row.name,
                area: item[3].clone(),
                disqualifiers: reasons,
                opt_in_reason: None,
            });
        }
    }
    Ok((out, unread))
}

/// Every same-mesh connection with its disqualifiers.
fn connections(bundle: &Bundle) -> Result<Vec<Connection>, String> {
    let h = &bundle.h5;
    let table = StructureTable::read(h)?;
    if table.fields.is_empty() {
        return Ok(Vec::new());
    }
    // The gate options and opening schedule of each gate group (`gate_disqualifiers`).
    let gates = GateTable::read(h)?;
    let nodes = if gates.rows.is_empty() {
        None
    } else {
        h.compound_number(STRUCTURES, "SNN ID").ok()
    };
    let outlets = CurveRecord::read_all(h);
    let mut sidecar: Option<Result<String, String>> = None;
    let parameters = &bundle.summary.plan_parameters;
    let mut equation_sets = texts(parameters.get("2D Equation Set"));
    equation_sets.sort();
    equation_sets.dedup();
    let plan = PlanContext {
        equation_sets,
        two_d_only: parameters.get("2D Only").and_then(Value::as_text) == Some("True"),
        ruleset: bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70),
    };
    let courant = crate::adaptive::NativeCourantControls::read(h)?.is_some();
    let ramp = initial_ramp(parameters);
    let plan_gap = crate::route::connection_plan_gap(bundle, ramp)?;
    let swe_elm = plan.equation_sets.iter().any(|set| set == "SWE-ELM");
    let gate_beside = table.fields.iter().enumerate().any(|(i, item)| {
        StructureTable::is_same_mesh(item)
            && table
                .number("Gate Groups", i)
                .is_some_and(|groups| groups > 0.0)
    });
    let decay_changed = crate::mesh_connection::weir_decay_exponent(bundle)? != 1.0;
    let pool_beside = table
        .fields
        .iter()
        .any(|item| item[0] == "Connection" && (item[2] == "SA") != (item[4] == "SA"));
    let mut out = Vec::new();
    for (i, item) in table.fields.iter().enumerate() {
        if !StructureTable::is_same_mesh(item) {
            continue;
        }
        let row = table.row(i);
        let own = gates.of(i);
        let switches = crate::rule_switches::switches();
        let curve = curve_form(&row, &own, switches);
        let mut reasons = connection_disqualifiers(&row, &own, &plan, switches);
        let mut outlet_curve = false;
        match &outlets {
            Ok(records) => {
                let curves: Vec<_> = records.iter().filter(|r| r.structure == i).collect();
                outlet_curve = !curves.is_empty();
                reasons.extend(outlet_disqualifiers(&row, &own, &plan, &curves));
            }
            Err(error) => reasons.push(format!(
                "the outlet rating curves are not readable: {error}"
            )),
        }
        let mut groups = Vec::new();
        if row.culvert_groups.is_some_and(|groups| groups > 0.0) {
            match fast_unsteady_fd1d::ConnectionCulvertGroup::read_each(h, i, CHECK_GRAVITY) {
                Ok(read) => {
                    for group in read {
                        match group {
                            Ok(group) => groups.push(group),
                            Err(error) => reasons.push(error.detail),
                        }
                    }
                }
                Err(refusal) => reasons.push(refusal.detail),
            }
        }
        let details = gates.details(i, |name| {
            let text = sidecar.get_or_insert_with(|| {
                std::fs::read(&bundle.summary.boundary_sidecar.path)
                    .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                    .map_err(|e| format!("the boundary file is not readable ({e})"))
            });
            match (&*text, at(&nodes, i)) {
                (Err(e), _) => Err(e.clone()),
                (Ok(_), None) => Err("no 'SNN ID' column".into()),
                (Ok(text), Some(node)) => prescribed_openings(text, node, name),
            }
        });
        for detail in details {
            let detail = GateDetail {
                // Rule: a 6.6 plan HDF has no such column, because the option is newer
                // than HEC-RAS 6.6; its gates never use it.
                use_momentum: detail
                    .use_momentum
                    .or(absent_momentum(bundle.summary.written_by)),
                ..detail
            };
            reasons.extend(scheduled_gate_disqualifiers(&detail, curve));
            if curve
                && let Some(name) = detail
                    .user_curve_set
                    .as_deref()
                    .filter(|name| !name.is_empty())
                && let Err(error) =
                    fast_unsteady_fd1d::structure_user_gate::UserGateCurve::read_connection(
                        h, i, name,
                    )
            {
                reasons.push(error.to_string());
            }
        }
        let gated = row.gate_groups.is_some_and(|groups| groups > 0.0);
        // A tabulated user-curve gate fits the form only through its rule switches; no HEC-RAS
        // result admits it by default.
        // An energy-grade weir reference matters to weir-equation and gate heads only.
        let energy_reference = !curve
            && row.use_ws_for_weir_reference == Some(0.0)
            && (gated || row.use_2d_for_overflow == Some(0.0));
        let mut opt_in_reason = opt_in_reason(plan.ruleset, gated, energy_reference, ramp, courant);
        if !gated {
            let at_perimeter = row.use_2d_for_overflow == Some(0.0)
                && reasons.is_empty()
                && ends_on_perimeter(bundle, i, &row.name, &item[3]).unwrap_or_else(|error| {
                    // A bad sidecar disqualifies this connection even with the opt-in.
                    // Keep the refusal in the capability report with the other reasons.
                    reasons.push(error);
                    false
                });
            opt_in_reason = opt_in_reason.or(ungated_reason(
                &row,
                plan_gap,
                gate_beside,
                at_perimeter,
                decay_changed,
            ));
        }
        if outlet_curve {
            opt_in_reason = opt_in_reason.or(Some(OUTLET_CURVE));
        }
        // Every graded BaldEagle levee has the rating-curve flag set with no curve; no graded gate
        // has.
        let opt_in_only = (gated && row.has_empty_rc_family()) || curve || opt_in_reason.is_some();
        let mismatch = mismatch(&row, swe_elm, pool_beside, outlet_curve, opt_in_reason);
        let classified = Classified {
            disqualifiers: reasons,
            name: row.name,
            area: item[3].clone(),
            opt_in_reason,
        };
        out.push(Connection {
            classified,
            groups,
            gated,
            opt_in_only,
            mismatch,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qualified_row() -> ConnectionRow {
        ConnectionRow {
            name: "Sayers Dam".into(),
            mode: "Weir/Gate/Culverts".into(),
            weir_shape: "Ogee".into(),
            use_2d_for_overflow: Some(1.0),
            use_rc_family: Some(0.0),
            rc_count: Some(0.0),
            culvert_groups: Some(0.0),
            gate_groups: Some(1.0),
            override_hw: Some(0.0),
            override_tw: Some(0.0),
            use_velocity_into_2d: Some(0.0),
            use_ws_for_weir_reference: Some(1.0),
        }
    }

    #[test]
    fn only_weir_overflow_gates_or_culverts_mark_both_sides() {
        let mut row = qualified_row();
        assert!(row.is_internal_flow_boundary());
        row.gate_groups = Some(0.0);
        assert!(!row.is_internal_flow_boundary());
        row.rc_count = Some(1.0);
        assert!(!row.is_internal_flow_boundary());
        row.culvert_groups = Some(1.0);
        assert!(row.is_internal_flow_boundary());
        row.culvert_groups = Some(0.0);
        row.use_2d_for_overflow = Some(0.0);
        assert!(row.is_internal_flow_boundary());
        row.mode = crate::bridge::MODE.into();
        assert!(!row.is_internal_flow_boundary());
    }

    fn dw_plan() -> PlanContext {
        PlanContext {
            equation_sets: vec!["Diffusion Wave".into()],
            two_d_only: true,
            ruleset: RuleSet::Hecras70,
        }
    }

    /// An outlet rating curve fits beside one sluice gate group with 2D overflow only.
    #[test]
    fn an_outlet_rating_curve_fits_only_beside_one_sluice_group() {
        let curve = CurveRecord {
            structure: 0,
            station: 53.5,
            by_flow: false,
            curve: vec![[521.5, 0.0], [522.5, 2600.0]],
        };
        let gate = GateRow {
            method: 0.0,
            head_reference: 0.0,
        };
        let refused = |row: &ConnectionRow, gates: &[GateRow], plan: &PlanContext| {
            outlet_disqualifiers(row, gates, plan, &[&curve])
        };
        let row = qualified_row();
        assert!(refused(&row, &[gate], &dw_plan()).is_empty());
        assert!(outlet_disqualifiers(&row, &[gate], &dw_plan(), &[]).is_empty());
        let hecras66 = PlanContext {
            ruleset: RuleSet::Hecras66,
            ..dw_plan()
        };
        let ungated = ConnectionRow {
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        let weir_equation = ConnectionRow {
            use_2d_for_overflow: Some(0.0),
            ..qualified_row()
        };
        let radial = GateRow {
            method: 1.0,
            head_reference: 0.0,
        };
        for reasons in [
            refused(&row, &[gate], &hecras66),
            refused(&ungated, &[], &dw_plan()),
            refused(&weir_equation, &[gate], &dw_plan()),
            refused(&row, &[radial], &dw_plan()),
        ] {
            assert_eq!(reasons.len(), 1, "{reasons:?}");
            assert!(reasons[0].starts_with("an outlet rating curve outside"));
        }
        let two = outlet_disqualifiers(&row, &[gate], &dw_plan(), &[&curve, &curve]);
        assert_eq!(two, ["2 outlet rating curves (one only)"]);
    }

    /// What was compared and differs is told apart from what matched or was never compared.
    #[test]
    fn a_recorded_difference_belongs_to_the_form_it_was_seen_in() {
        let gated = qualified_row();
        let levee = ConnectionRow {
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        let weir = ConnectionRow {
            use_2d_for_overflow: Some(0.0),
            ..levee.clone()
        };
        let culvert = ConnectionRow {
            culvert_groups: Some(1.0),
            ..levee.clone()
        };
        let says = |row, swe, reason, text: &str| {
            let found = mismatch(row, swe, false, false, reason);
            assert!(found.is_some_and(|f| f.contains(text)), "{found:?}, {text}");
        };
        says(&gated, false, Some(COURANT_AFTER_RAMP), "Courant");
        says(&gated, false, Some(HECRAS_66_AFTER_RAMP), "6.6");
        says(&culvert, false, None, "culverts");
        assert_eq!(mismatch(&weir, false, false, false, None), None);
        says(&weir, true, None, "SWE-ELM");
        let beside = mismatch(&levee, true, true, false, None);
        assert!(beside.is_some_and(|what| what.contains("storage-area")));
        assert_eq!(mismatch(&levee, false, true, false, None), None);
        // An outlet rating curve is told whatever reason comes first.
        for reason in [OUTLET_CURVE, ENERGY_REFERENCE] {
            let found = mismatch(&gated, false, false, true, Some(reason));
            assert!(
                found.is_some_and(|what| what.contains("0.64 %")),
                "{reason}"
            );
        }
        // The energy reference matches, 1D elements were never compared, and SWE-ELM matches
        // after time zero.
        for (row, swe, reason) in [
            (&gated, false, Some(ENERGY_REFERENCE)),
            (&levee, false, Some("with 1D elements")),
            (&levee, true, None),
        ] {
            assert_eq!(mismatch(row, swe, false, false, reason), None);
        }
    }

    const SLUICE: GateRow = GateRow {
        method: 0.0,
        head_reference: 0.0,
    };

    fn classified(row: &ConnectionRow, gates: &[GateRow], plan: &PlanContext) -> Classified {
        Classified {
            name: row.name.clone(),
            area: "BaldEagleCr".into(),
            disqualifiers: disqualifiers(row, gates, plan),
            opt_in_reason: None,
        }
    }

    #[test]
    fn a_courant_plan_with_an_initial_ramp_needs_the_opt_in_for_a_gate() {
        let ramp = |value: Value| {
            BTreeMap::from([("2D Initial Conditions Ramp Up Time (hrs)".to_owned(), value)])
        };
        assert!(initial_ramp(&ramp(Value::Floats(vec![0.0, 20.0]))));
        assert!(initial_ramp(&ramp(Value::Float(0.5))));
        assert!(!initial_ramp(&ramp(Value::Floats(vec![0.0]))));
        assert!(!initial_ramp(&BTreeMap::new()));
        let mut c = classified(&qualified_row(), &[SLUICE], &dw_plan());
        c.opt_in_reason = Some(COURANT_AFTER_RAMP);
        assert_eq!(c.key(), UNQUALIFIED_KEY);
        assert_eq!(
            c.detail(),
            format!(
                "Sayers Dam (same-mesh in BaldEagleCr): {COURANT_AFTER_RAMP}; experimental routing requires --allow-unqualified-feature {UNQUALIFIED_KEY}"
            )
        );
        let connection = Connection {
            groups: Vec::new(),
            classified: c,
            gated: true,
            opt_in_only: true,
            mismatch: None,
        };
        assert!(!connection.admitted_by_default());
    }

    /// An energy-grade weir reference fits the form on a diffusion-wave plan (7.0.2 takes the
    /// same heads, `ENERGY_REFERENCE`) and is refused elsewhere.
    #[test]
    fn an_energy_grade_reference_fits_only_on_diffusion_wave() {
        let gated = ConnectionRow {
            use_ws_for_weir_reference: Some(0.0),
            ..qualified_row()
        };
        let weir = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            use_2d_for_overflow: Some(0.0),
            gate_groups: Some(0.0),
            use_ws_for_weir_reference: Some(0.0),
            ..qualified_row()
        };
        assert!(disqualifiers(&gated, &[SLUICE], &dw_plan()).is_empty());
        assert!(disqualifiers(&weir, &[], &dw_plan()).is_empty());
        let swe = PlanContext {
            equation_sets: vec!["SWE-ELM".into()],
            ..dw_plan()
        };
        let gate_heads =
            "gate heads from the energy grade (Use WS for Weir Reference = 0), not implemented";
        let weir_heads = "weir-equation heads from the energy grade (Use WS for Weir Reference = 0), \
                          not implemented";
        assert!(disqualifiers(&gated, &[SLUICE], &swe).contains(&gate_heads.to_owned()));
        assert!(disqualifiers(&weir, &[], &swe).contains(&weir_heads.to_owned()));
        let mut c = classified(&gated, &[SLUICE], &dw_plan());
        c.opt_in_reason = Some(ENERGY_REFERENCE);
        assert_eq!(c.key(), UNQUALIFIED_KEY);
        assert!(c.detail().contains("Use WS for Weir Reference = 0"));
    }

    #[test]
    fn a_gated_hecras66_connection_needs_the_opt_in_only_after_a_ramp() {
        let reason =
            |ruleset, gated, ramp, courant| opt_in_reason(ruleset, gated, true, ramp, courant);
        let (h66, h70) = (RuleSet::Hecras66, RuleSet::Hecras70);
        // BaldEagle p06 (Courant stepping, no ramp-up) and p03 (20 h ramp-up, fixed step).
        assert_eq!(reason(h66, true, false, true), None);
        assert_eq!(reason(h66, true, true, false), Some(HECRAS_66_AFTER_RAMP));
        // Without a gate, and under the 7.0 rules, the setting keeps its opt-in.
        assert_eq!(reason(h66, false, false, false), Some(ENERGY_REFERENCE));
        assert_eq!(reason(h70, true, false, true), Some(ENERGY_REFERENCE));
        assert_eq!(reason(h70, true, true, false), Some(ENERGY_REFERENCE));
        assert_eq!(reason(h70, true, true, true), Some(COURANT_AFTER_RAMP));
        assert_eq!(opt_in_reason(h70, true, false, true, false), None);
    }

    #[test]
    fn independent_refusals_keep_the_single_detail_and_count_only_failures() {
        let reads = [Ok(1), Err("North".to_string()), Ok(3)];
        assert_eq!(
            super::collect_reads("connections", reads.into_iter()).unwrap_err(),
            "North"
        );
        let reads = [Err("North".into()), Ok(2), Err("South".into())];
        assert_eq!(
            super::collect_reads("connections", reads.into_iter()).unwrap_err(),
            "2 of 3 connections cannot run:\n- North\n- South"
        );
    }

    #[test]
    fn refusal_key_is_stable() {
        assert_eq!(REFUSAL_KEY, "geometry.same_mesh_connection");
        assert_eq!(UNQUALIFIED_KEY, "geometry.same_mesh_experimental");
        assert_eq!(
            CREST_ABOVE_LAST_KNOT_KEY,
            "geometry.same_mesh_crest_above_last_knot"
        );
        assert_eq!(GATE_RANGE_KEY, "geometry.same_mesh_gate_range");
        assert_eq!(STOP_KEYS, [CREST_ABOVE_LAST_KNOT_KEY, GATE_RANGE_KEY]);
    }

    /// Flipping either constant changes what runs by default: that needs a HEC-RAS comparison, so
    /// the flip must change this test with it.
    #[test]
    fn both_forms_can_be_admitted_by_default() {
        let both = [default_admitted(false), default_admitted(true)];
        assert_eq!(both, [true, true]);
        let connection = |gated, opt_in_only| Connection {
            groups: Vec::new(),
            classified: classified(&qualified_row(), &[SLUICE], &dw_plan()),
            gated,
            opt_in_only,
            mismatch: None,
        };
        assert!(connection(true, false).admitted_by_default());
        assert!(!connection(true, true).admitted_by_default());
        assert!(connection(false, false).admitted_by_default());
        assert!(!connection(false, true).admitted_by_default());
    }

    /// Without gates, only overflow over the crest alone runs by default, in the graded plan form,
    /// away from a gate and, by the weir equation, from the area's perimeter.
    #[test]
    fn an_ungated_connection_runs_by_default_only_in_the_graded_form() {
        let levee = ConnectionRow {
            gate_groups: Some(0.0),
            use_rc_family: Some(1.0),
            ..qualified_row()
        };
        let gap = Some("with precipitation");
        for overflow in [Some(1.0), Some(0.0)] {
            let weir = ConnectionRow {
                use_2d_for_overflow: overflow,
                ..levee.clone()
            };
            assert_eq!(ungated_reason(&weir, None, false, false, false), None);
            assert_eq!(ungated_reason(&weir, gap, false, false, false), gap);
            assert!(ungated_reason(&weir, None, true, false, false).is_some());
            assert!(ungated_reason(&weir, None, false, true, false).is_some());
            // Overflow through the mesh has no submergence factor to raise to the exponent.
            let changed = ungated_reason(&weir, None, false, false, true);
            assert_eq!(changed.is_some(), overflow == Some(0.0));
        }
        let unknown = ConnectionRow {
            use_2d_for_overflow: None,
            ..levee.clone()
        };
        assert!(ungated_reason(&unknown, None, false, false, false).is_some());
        for culverts in [Some(1.0), None] {
            let culvert = ConnectionRow {
                culvert_groups: culverts,
                ..levee.clone()
            };
            assert!(ungated_reason(&culvert, None, false, false, false).is_some());
        }
    }

    /// BaldEagle p03 (no breach): ogee crest, 2D overflow, one sluice group.
    #[test]
    fn ogee_with_one_sluice_group_and_2d_overflow_fits_experimental_form() {
        let c = classified(&qualified_row(), &[SLUICE], &dw_plan());
        assert!(c.is_qualified(), "{:?}", c.disqualifiers);
        assert_eq!(c.key(), UNQUALIFIED_KEY);
        assert_eq!(
            c.detail(),
            "Sayers Dam (same-mesh in BaldEagleCr): experimental routing requires --allow-unqualified-feature geometry.same_mesh_experimental"
        );
    }

    /// A set rating-curve flag with no curve fits the experimental form. With a gate it is refused
    /// without the opt-in even where the form would be admitted by default.
    #[test]
    fn an_empty_rating_curve_family_runs_only_with_the_opt_in() {
        let row = ConnectionRow {
            use_rc_family: Some(1.0),
            rc_count: Some(0.0),
            ..qualified_row()
        };
        assert!(row.has_empty_rc_family());
        let c = classified(&row, &[SLUICE], &dw_plan());
        assert!(c.is_qualified(), "{:?}", c.disqualifiers);
        assert_eq!(c.key(), UNQUALIFIED_KEY);
        let connection = Connection {
            groups: Vec::new(),
            classified: c,
            gated: true,
            opt_in_only: row.has_empty_rc_family(),
            mismatch: None,
        };
        assert!(!connection.admitted_by_default());
        assert!(!qualified_row().has_empty_rc_family());
        let with_curves = ConnectionRow {
            rc_count: Some(1.0),
            ..row
        };
        assert!(!with_curves.has_empty_rc_family());
        assert_eq!(
            classified(&with_curves, &[SLUICE], &dw_plan()).key(),
            REFUSAL_KEY
        );
    }

    /// The regional benchmark structure targets: broad-crested, 2D overflow, no gates.
    #[test]
    fn broad_crested_without_gates_fits_experimental_form() {
        let row = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        assert!(classified(&row, &[], &dw_plan()).is_qualified());
    }

    /// Without gates, weir-equation overflow over a broad crest and culvert groups fit the
    /// experimental form on diffusion wave, with no rule switch; the barrel forms are checked
    /// against the culvert tables by `connections`.
    #[test]
    fn ungated_weir_equation_overflow_and_culverts_fit_without_switches() {
        let ungated = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        for (overflow, culverts) in [(0.0, 0.0), (0.0, 3.0), (1.0, 2.0)] {
            let row = ConnectionRow {
                use_2d_for_overflow: Some(overflow),
                culvert_groups: Some(culverts),
                ..ungated.clone()
            };
            let c = classified(&row, &[], &dw_plan());
            assert!(
                c.is_qualified(),
                "{overflow} {culverts}: {:?}",
                c.disqualifiers
            );
            assert_eq!(c.key(), UNQUALIFIED_KEY);
        }
    }

    /// SWE-ELM takes a connection without gates and culverts, with either overflow method; gates
    /// and culverts stay diffusion wave only, and so do weir heads from the energy grade.
    #[test]
    fn swe_elm_fits_only_without_outlets() {
        let plan = PlanContext {
            equation_sets: vec!["SWE-ELM".into()],
            ..dw_plan()
        };
        let overflow = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        assert!(classified(&overflow, &[], &plan).is_qualified());
        assert!(!classified(&qualified_row(), &[SLUICE], &plan).is_qualified());
        let equation = ConnectionRow {
            use_2d_for_overflow: Some(0.0),
            ..overflow.clone()
        };
        let weir = classified(&equation, &[], &plan);
        assert!(weir.is_qualified(), "{:?}", weir.disqualifiers);
        assert_eq!(weir.key(), UNQUALIFIED_KEY);
        let energy = ConnectionRow {
            use_ws_for_weir_reference: Some(0.0),
            ..equation
        };
        let refused = classified(&energy, &[], &plan);
        assert_eq!(
            refused.disqualifiers.len(),
            1,
            "{:?}",
            refused.disqualifiers
        );
        assert!(refused.disqualifiers[0].contains("energy grade"));
        for row in [
            ConnectionRow {
                culvert_groups: Some(1.0),
                ..overflow.clone()
            },
            ConnectionRow {
                gate_groups: None,
                ..overflow
            },
        ] {
            let every_switch = crate::RuleSwitches {
                same_mesh_culvert: true,
                same_mesh_weir_equation: true,
                same_mesh_user_gate: true,
                ..Default::default()
            };
            let reasons = connection_disqualifiers(&row, &[], &plan, every_switch);
            assert!(
                reasons.iter().any(|r| r.contains("diffusion wave only")),
                "{reasons:?}"
            );
        }
    }

    #[test]
    fn every_other_form_has_a_pinned_detail() {
        let plan = dw_plan();
        let cases: Vec<(ConnectionRow, Vec<GateRow>, PlanContext, &str)> = vec![
            (
                ConnectionRow {
                    mode: "Bridge Opening".into(),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "bridge mode (routing type 32)",
            ),
            (
                ConnectionRow {
                    mode: "Linear Routing".into(),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "routing mode \"Linear Routing\" (routing type 1 only)",
            ),
            (
                ConnectionRow {
                    use_rc_family: Some(1.0),
                    rc_count: Some(2.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "rating-curve family",
            ),
            (
                ConnectionRow {
                    use_rc_family: Some(1.0),
                    rc_count: None,
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "rating-curve family",
            ),
            (
                ConnectionRow {
                    use_2d_for_overflow: Some(0.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "weir-equation overflow over a \"Ogee\" crest (broad crested only)",
            ),
            (
                ConnectionRow {
                    weir_shape: "Broad Crested".into(),
                    use_2d_for_overflow: Some(0.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "gated weir-equation overflow (Use 2D for Overflow = 0 with gates; design C3)",
            ),
            (
                ConnectionRow {
                    weir_shape: "Hager".into(),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "weir shape \"Hager\"",
            ),
            (
                ConnectionRow {
                    culvert_groups: Some(2.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "2 culvert group(s) beside gates",
            ),
            (
                ConnectionRow {
                    gate_groups: Some(2.0),
                    ..qualified_row()
                },
                vec![SLUICE, SLUICE],
                plan.clone(),
                "2 gate groups (at most one sluice group)",
            ),
            (
                qualified_row(),
                vec![GateRow {
                    method: 1.0,
                    head_reference: 0.0,
                }],
                plan.clone(),
                "non-sluice gate (method 1, head reference 0)",
            ),
            (
                qualified_row(),
                vec![GateRow {
                    method: 0.0,
                    head_reference: 1.0,
                }],
                plan.clone(),
                "non-sluice gate (method 0, head reference 1)",
            ),
            (
                qualified_row(),
                vec![],
                plan.clone(),
                "gate group count 1 but 0 gate group row(s)",
            ),
            (
                ConnectionRow {
                    override_hw: Some(1.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "override HW connectivity",
            ),
            (
                ConnectionRow {
                    override_tw: Some(1.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "override TW connectivity",
            ),
            (
                ConnectionRow {
                    use_velocity_into_2d: Some(1.0),
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "velocity transfer into 2D",
            ),
            (
                ConnectionRow {
                    use_2d_for_overflow: None,
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "no 'Use 2D for Overflow' column",
            ),
            (
                ConnectionRow {
                    use_ws_for_weir_reference: None,
                    ..qualified_row()
                },
                vec![SLUICE],
                plan.clone(),
                "no 'Use WS for Weir Reference' column",
            ),
            (
                qualified_row(),
                vec![SLUICE],
                PlanContext {
                    two_d_only: false,
                    ..plan.clone()
                },
                "1D reaches in the plan (2D-only plans only)",
            ),
            (
                qualified_row(),
                vec![SLUICE],
                PlanContext {
                    equation_sets: vec!["SWE-ELM".into()],
                    ..plan.clone()
                },
                "2D Equation Set [\"SWE-ELM\"] (diffusion wave only)",
            ),
        ];
        for (row, gates, plan, expected) in cases {
            let c = classified(&row, &gates, &plan);
            assert_eq!(c.disqualifiers, [expected], "{row:?} {gates:?} {plan:?}");
            assert_eq!(c.key(), REFUSAL_KEY);
            assert_eq!(
                c.detail(),
                format!("{} (same-mesh in BaldEagleCr): {expected}", row.name)
            );
        }
    }

    /// A HEC-RAS 6.6 gate table has no `Use Momentum` column; a 7.0 one without it stays refused.
    #[test]
    fn a_missing_use_momentum_column_reads_as_off_only_under_hecras66() {
        assert_eq!(absent_momentum(RuleSet::Hecras66), Some(0.0));
        assert_eq!(absent_momentum(RuleSet::Hecras70), None);
    }

    /// The 6.6 rule set takes the same connection forms as 7.0.
    #[test]
    fn the_qualified_row_fits_under_hecras66() {
        let plan = PlanContext {
            ruleset: RuleSet::Hecras66,
            ..dw_plan()
        };
        assert!(disqualifiers(&qualified_row(), &[SLUICE], &plan).is_empty());
        // SWE-ELM overflow is graded under the 7.0 rule set only.
        let overflow = ConnectionRow {
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        let swe = |ruleset| PlanContext {
            equation_sets: vec!["SWE-ELM".into()],
            ruleset,
            ..dw_plan()
        };
        assert!(disqualifiers(&overflow, &[], &swe(RuleSet::Hecras70)).is_empty());
        assert_eq!(
            disqualifiers(&overflow, &[], &swe(RuleSet::Hecras66)),
            ["2D Equation Set SWE-ELM under the HEC-RAS 6.6 rule set (diffusion wave only)"]
        );
    }

    #[test]
    fn user_curve_requires_both_switches_and_the_compiled_reference_settings() {
        let plan = dw_plan();
        let row = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            use_2d_for_overflow: Some(0.0),
            use_ws_for_weir_reference: Some(0.0),
            ..qualified_row()
        };
        let gate = GateRow {
            method: 4.0,
            head_reference: 0.0,
        };
        let switches = crate::RuleSwitches {
            same_mesh_weir_equation: true,
            same_mesh_user_gate: true,
            ..Default::default()
        };
        assert!(connection_disqualifiers(&row, &[gate], &plan, switches).is_empty());
        let water_surface = ConnectionRow {
            use_ws_for_weir_reference: Some(1.0),
            ..row.clone()
        };
        assert!(connection_disqualifiers(&water_surface, &[gate], &plan, switches).is_empty());
        for toggle in [
            crate::RuleSwitches {
                same_mesh_user_gate: false,
                ..switches
            },
            crate::RuleSwitches {
                same_mesh_weir_equation: false,
                ..switches
            },
        ] {
            assert!(!connection_disqualifiers(&row, &[gate], &plan, toggle).is_empty());
        }
        let no_reference = ConnectionRow {
            use_ws_for_weir_reference: None,
            ..row.clone()
        };
        assert!(!connection_disqualifiers(&no_reference, &[gate], &plan, switches).is_empty());
        assert!(
            !connection_disqualifiers(
                &row,
                &[GateRow {
                    head_reference: 1.0,
                    ..gate
                }],
                &plan,
                switches
            )
            .is_empty()
        );
    }

    /// A missing or disabled 2D overflow setting refuses the original crest-table route.
    #[test]
    fn crest_tables_need_the_2d_overflow_method() {
        let plan = dw_plan();
        for (gate_groups, gates) in [(Some(1.0), vec![SLUICE]), (Some(0.0), Vec::new())] {
            let row = ConnectionRow {
                gate_groups,
                ..qualified_row()
            };
            assert!(classified(&row, &gates, &plan).is_qualified());
            for (setting, detail) in [
                (
                    Some(0.0),
                    "weir-equation overflow over a \"Ogee\" crest (broad crested only)",
                ),
                (None, "no 'Use 2D for Overflow' column"),
            ] {
                let row = ConnectionRow {
                    use_2d_for_overflow: setting,
                    ..row.clone()
                };
                let refused = classified(&row, &gates, &plan);
                assert!(!refused.is_qualified());
                assert_eq!(refused.key(), REFUSAL_KEY);
                assert_eq!(refused.disqualifiers, [detail], "{gate_groups:?}");
            }
        }
    }

    /// BaldEagle g02 (Dam: ogee, weir-equation overflow, gated) lists each disqualifier once.
    #[test]
    fn several_disqualifiers_are_joined_in_order() {
        let row = ConnectionRow {
            use_2d_for_overflow: Some(0.0),
            culvert_groups: Some(1.0),
            ..qualified_row()
        };
        let plan = PlanContext {
            two_d_only: false,
            ..dw_plan()
        };
        assert_eq!(
            classified(&row, &[SLUICE], &plan).detail(),
            "Sayers Dam (same-mesh in BaldEagleCr): weir-equation overflow over a \"Ogee\" crest (broad crested only); 1 culvert group(s) beside gates; 1D reaches in the plan (2D-only plans only)"
        );
    }
}

#[cfg(test)]
mod p06_gate_form_tests {
    use super::*;

    /// Stock BaldEagle p06's execution boundary file, gate section (BaldEagleDamBrk.b06 of the
    /// HEC-RAS 7.0.2 one-core run): Sayers Dam at node 2, Gate #1, 21 ordinates of 2 ft.
    const P06_GATES: &str = "Number of Gate Groups and Internal Boundaries with Gates\r
       1      21       1       0\r
Time Series of Gate Opening Data for:Sayers Dam      \r
       2       1       T       F       F\r
Gate:Gate #1     \r
      21\r
       0       2       6       2      12       2      18       2      24       2\r
      30       2      36       2      42       2      48       2      54       2\r
      60       2      66       2      72       2      78       2      84       2\r
      90       2      96       2     102       2     108       2     114       2\r
     120       2\r
";

    /// The gate group of stock p06 and the gated BaldEagle p03 base plan.
    fn p06_gate() -> GateDetail {
        GateDetail {
            name: "Gate #1".into(),
            height: Some(15.0),
            use_momentum: Some(0.0),
            use_rehbok: Some(0.0),
            use_kindsvater_carter: Some(0.0),
            spillway_shape: Some("Broad Crested".into()),
            user_curve_set: Some(String::new()),
            openings: prescribed_openings(P06_GATES, 2.0, "Gate #1"),
        }
    }

    #[test]
    fn p06_schedule_reads_21_openings_of_2_ft() {
        assert_eq!(
            prescribed_openings(P06_GATES, 2.0, "Gate #1"),
            Ok(vec![2.0; 21])
        );
    }

    #[test]
    fn p06_and_be_p03r2_gate_groups_are_not_refused() {
        assert_eq!(gate_disqualifiers(&p06_gate()), Vec::<String>::new());
    }

    #[test]
    fn every_other_gate_option_has_a_pinned_detail() {
        let cases: Vec<(GateDetail, &str)> = vec![
            (
                GateDetail {
                    use_momentum: Some(1.0),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": momentum option",
            ),
            (
                GateDetail {
                    use_rehbok: Some(1.0),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": Rehbok weir coefficient",
            ),
            (
                GateDetail {
                    use_kindsvater_carter: Some(1.0),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": Kindsvater-Carter weir coefficient",
            ),
            (
                GateDetail {
                    use_momentum: None,
                    ..p06_gate()
                },
                "gate group \"Gate #1\": no 'Use Momentum' column",
            ),
            (
                GateDetail {
                    spillway_shape: Some("Ogee".into()),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": gate spillway shape \"Ogee\" (broad crested only)",
            ),
            (
                GateDetail {
                    user_curve_set: Some("Curves A".into()),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": user curve set \"Curves A\"",
            ),
            (
                GateDetail {
                    openings: Ok(vec![2.0, 2.0, 0.0]),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": the opening schedule closes the gate (0 ft; an open gate only); \
                 gate group \"Gate #1\": the opening schedule changes from 0 to 2 ft (a constant opening only)",
            ),
            (
                GateDetail {
                    openings: Ok(vec![16.0]),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": the opening schedule reaches 16 ft, above the gate height 15 ft",
            ),
            (
                GateDetail {
                    openings: Ok(vec![2.0, 3.5]),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": the opening schedule changes from 2 to 3.5 ft (a constant opening only)",
            ),
            (
                GateDetail {
                    openings: Ok(Vec::new()),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": the opening schedule has no ordinates",
            ),
            (
                GateDetail {
                    openings: prescribed_openings(P06_GATES, 3.0, "Gate #1"),
                    ..p06_gate()
                },
                "gate group \"Gate #1\": no prescribed opening schedule for the gate group",
            ),
        ];
        for (gate, expected) in cases {
            assert_eq!(gate_disqualifiers(&gate).join("; "), expected);
        }
    }

    #[test]
    fn a_gate_opening_that_is_not_a_prescribed_time_series_is_refused() {
        let elevation = P06_GATES.replace(
            "2       1       T       F       F",
            "2       2       T       F       F",
        );
        assert_eq!(
            prescribed_openings(&elevation, 2.0, "Gate #1"),
            Err("the opening is not a prescribed time series (control \"2 T F F\")".into())
        );
        assert_eq!(
            prescribed_openings("no gates here\r\n", 2.0, "Gate #1"),
            Err("no prescribed opening schedule in the boundary file".into())
        );
        let short = P06_GATES.replace("     120       2\r\n", "");
        assert_eq!(
            prescribed_openings(&short, 2.0, "Gate #1"),
            Err("the opening schedule ends early".into())
        );
    }
}
