//! Scope guard for SA/2D connections whose two sides are the same 2D flow area.
//!
//! HEC-RAS models a weir or embankment across the interior of one mesh as a "Connection" with
//! the same 2D area upstream and downstream. Only one form is qualified:
//!
//! - routing type 1 (`Mode = Weir/Gate/Culverts`), no rating-curve family;
//! - overflow through the 2D equations (`Use 2D for Overflow = 1`), with a broad-crested or
//!   ogee crest (the crest enters only as the per-face crest elevation);
//! - at most one gate group, and that group a conventional sluice gate (method 0, head
//!   reference 0);
//! - no culverts, no breach, no override HW/TW connectivity, no velocity transfer into 2D;
//! - a 2D-only diffusion-wave plan.
//!
//! Every other form is refused before any model is built, with the stable key
//! [`REFUSAL_KEY`] and one detail per connection that names every disqualifier. Weir-equation
//! overflow (`Use 2D for Overflow = 0`) is a separate, later scope.

use fast_unsteady_bundle::{Bundle, hdf::Value};

/// Stable refusal key for same-mesh connections.
pub const REFUSAL_KEY: &str = "geometry.same_mesh_connection";

const STRUCTURES: &str = "Geometry/Structures/Attributes";
const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
const BREACH: &str = "Plan Data/Breach Data";

/// Whether the qualified form is admitted to the solve. It is admitted once it
/// reaches whole-file parity; until then the qualified form is refused too.
pub const QUALIFIED_FORM_ADMITTED: bool = false;

/// The `Geometry/Structures/Attributes` fields the guard reads for one connection row.
/// A numeric field is `None` when the bundle has no such column.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionRow {
    pub name: String,
    pub mode: String,
    pub weir_shape: String,
    pub use_2d_for_overflow: Option<f64>,
    pub use_rc_family: Option<f64>,
    pub culvert_groups: Option<f64>,
    pub gate_groups: Option<f64>,
    pub override_hw: Option<f64>,
    pub override_tw: Option<f64>,
    pub use_velocity_into_2d: Option<f64>,
}

/// One `Gate Groups/Attributes` row that belongs to the connection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateRow {
    pub method: f64,
    pub head_reference: f64,
}

/// Plan-level facts the qualified form depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanContext {
    /// Distinct `2D Equation Set` values of the plan.
    pub equation_sets: Vec<String>,
    pub two_d_only: bool,
    /// `Plan Data/Breach Data` is present (an active breach).
    pub breach: bool,
}

/// One same-mesh connection and why it is outside the qualified form (empty: qualified).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Classified {
    pub name: String,
    pub area: String,
    pub disqualifiers: Vec<String>,
}

impl Classified {
    pub fn is_qualified(&self) -> bool {
        self.disqualifiers.is_empty()
    }

    /// The refusal detail; it is pinned by tests and reported by the CLI.
    pub fn detail(&self) -> String {
        if self.is_qualified() {
            format!(
                "{} (same-mesh in {}): qualified weir form; admission is pending qualification",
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

/// The disqualifiers of one same-mesh connection row, in a fixed order.
pub fn disqualifiers(row: &ConnectionRow, gates: &[GateRow], plan: &PlanContext) -> Vec<String> {
    let mut out = Vec::new();
    match row.mode.as_str() {
        "Weir/Gate/Culverts" => {}
        "Bridge Opening" => out.push("bridge mode (routing type 32)".into()),
        other => out.push(format!("routing mode {other:?} (routing type 1 only)")),
    }
    flag(
        row.use_rc_family,
        "Use RC Family",
        "rating-curve family",
        &mut out,
    );
    match row.use_2d_for_overflow {
        None => out.push("no 'Use 2D for Overflow' column".into()),
        Some(1.0) => {}
        Some(_) => out.push("weir-equation overflow (Use 2D for Overflow = 0)".into()),
    }
    if !matches!(row.weir_shape.as_str(), "Broad Crested" | "Ogee") {
        out.push(format!("weir shape {:?}", row.weir_shape));
    }
    match row.culvert_groups {
        None => out.push("no 'Culvert Groups' column".into()),
        Some(n) if n != 0.0 => out.push(format!("{n} culvert group(s)")),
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
            } else if gates[0].method != 0.0 || gates[0].head_reference != 0.0 {
                out.push(format!(
                    "non-sluice gate (method {}, head reference {})",
                    gates[0].method, gates[0].head_reference
                ));
            }
        }
        Some(n) => out.push(format!("{n} gate groups (at most one sluice group)")),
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
    if plan.breach {
        out.push("breach (Plan Data/Breach Data)".into());
    }
    if !plan.two_d_only {
        out.push("1D reaches in the plan (2D-only plans only)".into());
    }
    match plan.equation_sets.as_slice() {
        [e] if e == "Diffusion Wave" => {}
        sets => out.push(format!("2D Equation Set {sets:?} (diffusion wave only)")),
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

/// Classify every same-mesh connection in the bundle, in structure-table order.
pub fn classify(bundle: &Bundle) -> Result<Vec<Classified>, String> {
    let h = &bundle.h5;
    let count = h
        .shape(STRUCTURES)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    if count == 0 {
        return Ok(Vec::new());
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
    let column = |name: &str| h.compound_number(STRUCTURES, name).ok();
    let [rc, overflow, culverts, gates, hw, tw, velocity] = [
        "Use RC Family",
        "Use 2D for Overflow",
        "Culvert Groups",
        "Gate Groups",
        "Use Override HW Connectivity",
        "Use Override TW Connectivity",
        "Use Velocity into 2D",
    ]
    .map(column);
    let at = |values: &Option<Vec<f64>>, i: usize| values.as_ref().and_then(|v| v.get(i).copied());
    let gate_rows: Vec<(f64, GateRow)> = if h.exists(GATES)? {
        let ids = h.compound_number(GATES, "Structure ID")?;
        let methods = h.compound_number(GATES, "Method")?;
        let references = h.compound_number(GATES, "Head Reference")?;
        ids.into_iter()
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
            .collect()
    } else {
        Vec::new()
    };
    let parameters = &bundle.summary.plan_parameters;
    let mut equation_sets = texts(parameters.get("2D Equation Set"));
    equation_sets.sort();
    equation_sets.dedup();
    let plan = PlanContext {
        equation_sets,
        two_d_only: parameters.get("2D Only").and_then(Value::as_text) == Some("True"),
        breach: h.exists(BREACH)?,
    };
    let mut out = Vec::new();
    for (i, item) in fields.iter().enumerate() {
        let same_mesh =
            item[0] == "Connection" && item[2] == "2D" && item[4] == "2D" && item[3] == item[5];
        if !same_mesh {
            continue;
        }
        let row = ConnectionRow {
            name: item[7].clone(),
            mode: item[1].clone(),
            weir_shape: item[6].clone(),
            use_2d_for_overflow: at(&overflow, i),
            use_rc_family: at(&rc, i),
            culvert_groups: at(&culverts, i),
            gate_groups: at(&gates, i),
            override_hw: at(&hw, i),
            override_tw: at(&tw, i),
            use_velocity_into_2d: at(&velocity, i),
        };
        let own: Vec<GateRow> = gate_rows
            .iter()
            .filter(|(id, _)| *id == i as f64)
            .map(|&(_, g)| g)
            .collect();
        out.push(Classified {
            disqualifiers: disqualifiers(&row, &own, &plan),
            name: row.name,
            area: item[3].clone(),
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
            culvert_groups: Some(0.0),
            gate_groups: Some(1.0),
            override_hw: Some(0.0),
            override_tw: Some(0.0),
            use_velocity_into_2d: Some(0.0),
        }
    }

    fn dw_plan() -> PlanContext {
        PlanContext {
            equation_sets: vec!["Diffusion Wave".into()],
            two_d_only: true,
            breach: false,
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
        }
    }

    #[test]
    fn refusal_key_is_stable() {
        assert_eq!(REFUSAL_KEY, "geometry.same_mesh_connection");
    }

    /// BaldEagle p03 (no breach): ogee crest, 2D overflow, one sluice group.
    #[test]
    fn ogee_with_one_sluice_group_and_2d_overflow_is_qualified() {
        let c = classified(&qualified_row(), &[SLUICE], &dw_plan());
        assert!(c.is_qualified(), "{:?}", c.disqualifiers);
        assert_eq!(
            c.detail(),
            "Sayers Dam (same-mesh in BaldEagleCr): qualified weir form; admission is pending qualification"
        );
    }

    /// The eBFE targets DMF3, DMF4 and Tickfaw g05: broad-crested, 2D overflow, no gates.
    #[test]
    fn broad_crested_without_gates_is_qualified() {
        let row = ConnectionRow {
            weir_shape: "Broad Crested".into(),
            gate_groups: Some(0.0),
            ..qualified_row()
        };
        assert!(classified(&row, &[], &dw_plan()).is_qualified());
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
                "weir-equation overflow (Use 2D for Overflow = 0)",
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
                "2 culvert group(s)",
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
                qualified_row(),
                vec![SLUICE],
                PlanContext {
                    breach: true,
                    ..plan.clone()
                },
                "breach (Plan Data/Breach Data)",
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
            assert_eq!(
                c.detail(),
                format!("{} (same-mesh in BaldEagleCr): {expected}", row.name)
            );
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
            breach: true,
            ..dw_plan()
        };
        assert_eq!(
            classified(&row, &[SLUICE], &plan).detail(),
            "Sayers Dam (same-mesh in BaldEagleCr): weir-equation overflow (Use 2D for Overflow = 0); 1 culvert group(s); breach (Plan Data/Breach Data)"
        );
    }
}
