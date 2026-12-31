//! The refusal framework.
//!
//! Every plan feature the bundle exhibits is classified before anything is written. The policy is
//! default-deny: a feature, group or boundary-condition type that is not explicitly recognised as
//! supported is refused. A plan with any refusal produces a [`CapabilityReport`] with verdict
//! `refused`, and the solver writes no output.

use crate::boundary_plan::{BoundaryPlan, Roughness};
use crate::hdf::{H5, Result, Value};
use crate::omitted_outputs::OmittedOutputs;
use crate::ruleset::RuleSet;
use crate::units::UnitSystem;
use crate::{Bundle, RUN_PRODUCT_GROUPS, SiblingExecutionSidecar};
use serde::Serialize;
use std::collections::BTreeMap;

/// What the solver does with a detected feature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "support", rename_all = "snake_case")]
pub enum Support {
    /// Handled by the current build.
    Supported,
    /// Not implemented; the phase that is planned to add it (ASSESSMENT §5), or "out of scope".
    Refused { planned: String },
}

#[derive(Debug, Clone, Serialize)]
pub struct Feature {
    /// Stable key, e.g. `geometry.storage_areas`.
    pub key: String,
    pub detail: String,
    #[serde(flatten)]
    pub support: Support,
}

#[derive(Debug, Clone, Serialize)]
pub struct CapabilityReport {
    pub schema: &'static str,
    /// `supported` or `refused`.
    pub verdict: &'static str,
    /// The HEC-RAS rule set the plan is assessed and solved under.
    pub ruleset: Option<RuleSet>,
    /// Experimental features the available route would use under explicit opt-in.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unqualified_features_used: Vec<&'static str>,
    /// Sibling execution sidecar provenance when `--x-from-sibling-plan` admitted a sibling `.x##`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sibling_execution_sidecar: Option<SiblingExecutionSidecar>,
    pub features: Vec<Feature>,
    /// Outputs the plan requests and the engine does not produce. A run is not blocked by them;
    /// the CLI reports them and exits with the warning code.
    pub omitted_outputs: OmittedOutputs,
}

impl CapabilityReport {
    /// Record a feature key used by the selected experimental route.
    pub fn record_unqualified_feature_used(&mut self, key: &'static str) {
        if !self.unqualified_features_used.contains(&key) {
            self.unqualified_features_used.push(key);
        }
    }

    pub fn refusals(&self) -> impl Iterator<Item = &Feature> {
        self.features
            .iter()
            .filter(|f| matches!(f.support, Support::Refused { .. }))
    }

    pub fn is_supported(&self) -> bool {
        self.refusals().next().is_none()
    }
}

/// Pump-station operation rules switch pumps on rule logic, not on the geometry `WS On` /
/// `WS Off` elevations. The plan HDF does not show them. The 1D pump engine applies the operations
/// [`pump_rules_admissible`] lists for an admitted station; a plan with any other is refused.
fn pump_rule_refusal(rules: &crate::pump_rules::PumpRules) -> Option<Feature> {
    if rules.operations.is_empty() {
        return None;
    }
    Some(refuse(
        "bc.operation_rules",
        format!(
            "{} pump-station operation(s) in {} rule set(s): {}; the 1D pump engine applies \
             on, off, WSEL On and station-maximum operations of one admitted pump station only",
            rules.operations.len(),
            rules.sets,
            rules.summary()
        ),
        "P2",
    ))
}

/// Whether every pump-station operation is one the 1D pump engine applies.
fn pump_rules_admissible(rules: &crate::pump_rules::PumpRules) -> bool {
    !rules.operations.is_empty()
        && rules.operations.iter().all(|function| {
            matches!(
                function.as_str(),
                "Station.Pump Flow Maximum" | "Turn Pump On" | "Turn Pump Off" | "WSEL On"
            )
        })
}

/// Whether the pump group sets a start-up or shut-down time.
fn pump_ramps(h: &H5) -> Result<bool> {
    const GROUPS: &str = "Geometry/Pump Stations/Pump Groups/Attributes";
    for field in ["Start Up Time", "Shut Down Time"] {
        if h.compound_f32(GROUPS, field)?
            .iter()
            .any(|&t| !t.is_nan() && t != 0.0)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A hydrologic routing reach (Modified Puls) replaces dynamic routing in its reach. The plan
/// HDF does not show it: the preprocessor writes it to the execution sidecar as its own
/// `Section - Modified Puls Routing`, absent from geometries that do not route. No engine
/// evaluates the routing tables, so a plan whose sidecar carries such a section is refused.
/// Only the Modified Puls title has been observed; a title naming routing, Puls or Muskingum is
/// refused alike rather than risk a silent dynamic solve of a routed reach.
fn routing_reach_refusal(sections: &[String]) -> Option<Feature> {
    let routed: Vec<&str> = sections
        .iter()
        .map(String::as_str)
        .filter(|title| {
            let title = title.to_ascii_lowercase();
            ["routing", "puls", "muskingum"]
                .iter()
                .any(|word| title.contains(word))
        })
        .collect();
    if routed.is_empty() {
        return None;
    }
    Some(refuse(
        "geometry.routing_reach",
        format!(
            "execution sidecar section '{}': a hydrologic routing reach; the engine solves \
             every reach dynamically and does not evaluate routing tables",
            routed.join("', '")
        ),
        "P2",
    ))
}

fn ok(key: &str, detail: impl Into<String>) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Supported,
    }
}

fn refuse(key: &str, detail: impl Into<String>, planned: &str) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Refused {
            planned: planned.into(),
        },
    }
}

/// Plan group HEC-RAS writes when a plan carries encroachment inputs (the unsteady 1D encroachment
/// table and options, or a 2D floodway analysis).
pub const ENCROACHMENT_PLAN_GROUP: &str = "Plan Data/Encroachments";
/// Dataset the native preprocessor adds beside the cross-section property tables when it has
/// rebuilt them with encroachment stations applied (left and right station per section).
pub const ENCROACHMENT_TABLE_MARKER: &str =
    "Geometry/Cross Sections/Property Tables/Encroachment_L_R";
/// Typed key for encroachment inputs in the plan.
pub const ENCROACHMENT_PLAN_KEY: &str = "plan.encroachments";
/// Typed key for property tables that were built with encroachment applied.
pub const ENCROACHMENT_TABLE_KEY: &str = "geometry.encroachment_tables";

/// Whether `key` names one of the encroachment capability keys.
pub fn is_encroachment_key(key: &str) -> bool {
    matches!(key, ENCROACHMENT_PLAN_KEY | ENCROACHMENT_TABLE_KEY)
}

/// Encroachment inputs the bundle carries, as the finite-volume and 2D readers see them: refused.
/// Those solvers read the preprocessed property tables as they are and never read
/// `Plan Data/Encroachments`, so a plan with either marker would otherwise run without the solver
/// knowing what the tables were built from. The 1D finite-difference route uses
/// [`encroachment_features_with`].
///
/// Both markers are checked independently. A plan group without the table marker means the
/// preprocessor has not applied the stations; a table marker without the plan group means the
/// tables were built for a different plan than the one being solved.
pub fn encroachment_features(h: &H5) -> Result<Vec<Feature>> {
    encroachment_features_with(h, false)
}

/// [`encroachment_features`], admitting the 1D finite-difference form when `admit` is set: the
/// plan group and the encroached property tables together, the tables being what the
/// finite-difference solver reads. Either marker alone still refuses.
pub fn encroachment_features_with(h: &H5, admit: bool) -> Result<Vec<Feature>> {
    let plan = h.exists(ENCROACHMENT_PLAN_GROUP)?;
    let tables = h.exists(ENCROACHMENT_TABLE_MARKER)?;
    if admit && plan && tables {
        return Ok(vec![
            ok(
                ENCROACHMENT_PLAN_KEY,
                format!(
                    "'{ENCROACHMENT_PLAN_GROUP}': encroachment stations applied through the \
                     preprocessed property tables (FD 1D)"
                ),
            ),
            ok(
                ENCROACHMENT_TABLE_KEY,
                format!("'{ENCROACHMENT_TABLE_MARKER}': encroached property tables read as stored"),
            ),
        ]);
    }
    let mut features = Vec::new();
    if plan {
        features.push(refuse(
            ENCROACHMENT_PLAN_KEY,
            format!(
                "'{ENCROACHMENT_PLAN_GROUP}' is present: encroachment stations change the cross-section property tables"
            ),
            "unsteady encroachment qualification",
        ));
    }
    if tables {
        features.push(refuse(
            ENCROACHMENT_TABLE_KEY,
            format!(
                "'{ENCROACHMENT_TABLE_MARKER}' is present: the property tables were preprocessed with encroachment stations"
            ),
            "unsteady encroachment qualification",
        ));
    }
    Ok(features)
}

/// Boundary-condition groups under `Event Conditions/Unsteady/Boundary Conditions` the 1D
/// finite-difference core handles (ASSESSMENT §5, P1).
const SUPPORTED_BC: &[&str] = &[
    "Flow Hydrographs",
    "Stage Hydrographs",
    "Normal Depths",
    "Rating Curves",
];

/// Geometry groups that describe 1D cross-section networks and display data.
const GEOMETRY_1D: &[&str] = &[
    "Cross Sections",
    "Cross Section Interpolation Surfaces",
    "GeomPreprocess",
    "Junctions",
    "Land Cover (Manning's n)",
    "Pump Stations",
    "River Bank Lines",
    "River Centerlines",
    "River Edge Lines",
    "River Flow Paths",
    "Structures",
    "Storage Areas",
];

/// Geometry groups with a known later phase.
const GEOMETRY_PLANNED: &[(&str, &str, &str)] = &[
    ("2D Flow Areas", "geometry.2d_flow_areas", "P4"),
    ("SA 2D Area Conn", "geometry.sa_2d_connections", "P4b"),
    ("Boundary Condition Lines", "geometry.bc_lines", "P4"),
    // 2D inputs and 2D output locations seen alongside 2D flow areas in the regional benchmark
    // corpus. They stay refused; the entries only give them a typed key. The mesh-authoring
    // groups (break lines, refinement regions) are classified by `authoring_feature`.
    ("Connections", "geometry.sa_2d_connections", "P4b"),
    ("IC Points", "geometry.2d_ic_points", "P4"),
    ("Infiltration", "geometry.2d_infiltration", "P4"),
    ("Percent Impervious", "geometry.2d_percent_impervious", "P4"),
    (
        "Ineffective Flow Areas",
        "geometry.2d_ineffective_areas",
        "P4",
    ),
    ("Reference Lines", "geometry.2d_reference_output", "P4"),
    ("Reference Points", "geometry.2d_reference_output", "P4"),
    ("Pipe Networks", "geometry.pipe_networks", "out of scope"),
    ("Pipe Conduits", "geometry.pipe_networks", "out of scope"),
    ("Pipe Nodes", "geometry.pipe_networks", "out of scope"),
];

/// An SI plan (`Units System = SI Units`). The bundle report refuses it; the standalone 2D
/// diffusion-wave and SWE-ELM routes account for it, inside the features graded in SI.
pub const SI_UNITS_KEY: &str = "units.si";

/// Capability key for 2D mesh-authoring inputs (break lines, refinement regions).
pub const MESH_AUTHORING: &str = "geometry.2d_mesh_authoring";
/// Refusal key when authoring groups are present but the built mesh is not in the HDF.
pub const MESH_AUTHORING_UNBUILT: &str = "geometry.2d_mesh_authoring_unbuilt";

/// Geometry groups that hold mesh-authoring inputs. HEC-RAS reads them only while it generates
/// the mesh (cell centres, faces, face points). The preprocessed mesh in
/// `Geometry/2D Flow Areas/<area>` is the only mesh data the solver reads, so a bundle whose
/// mesh is built solves identically with the groups present, changed or removed.
const MESH_AUTHORING_GROUPS: &[&str] = &[
    "2D Flow Area Break Lines",
    "2D Flow Area Refinement Regions",
];

/// What the bundle shows about one mesh-authoring group.
struct AuthoringFacts {
    /// Authored features (rows of the group's `Attributes` table); zero for an empty group.
    features: u64,
    /// The geometry has 2D flow areas.
    two_d_geometry: bool,
    /// Every 2D flow area stores its built mesh (cells, faces and face points).
    mesh_built: bool,
}

/// Classifies a mesh-authoring group. Admitted only when the built mesh is in the HDF, because
/// otherwise the mesh would have to be regenerated from the authoring inputs.
fn authoring_feature(group: &str, facts: &AuthoringFacts) -> Feature {
    if !facts.two_d_geometry {
        return refuse(
            MESH_AUTHORING,
            format!("Geometry/{group} without 2D flow areas"),
            "P4",
        );
    }
    if !facts.mesh_built {
        return refuse(
            MESH_AUTHORING_UNBUILT,
            format!(
                "Geometry/{group}: the built 2D mesh is not stored in the geometry, so the solver would have to regenerate it from the authoring inputs"
            ),
            "P4",
        );
    }
    let count = match facts.features {
        0 => "empty".to_owned(),
        n => format!("{n} authored feature(s)"),
    };
    ok(
        MESH_AUTHORING,
        format!(
            "Geometry/{group}: {count}; mesh-authoring input only, the solver reads the built mesh; admission assumes the bundle's mesh was built by HEC-RAS from the same geometry"
        ),
    )
}

/// Whether every 2D flow area stores the mesh datasets the solver reads.
fn two_d_mesh_built(h: &H5) -> Result<bool> {
    const AREAS: &str = "Geometry/2D Flow Areas";
    const DATASETS: [&str; 3] = [
        "Cells Center Coordinate",
        "Faces FacePoint Indexes",
        "Faces Cell Indexes",
    ];
    let (areas, _) = h.members(AREAS)?;
    if areas.is_empty() {
        return Ok(false);
    }
    for area in areas {
        for dataset in DATASETS {
            let rows = h
                .shape(&format!("{AREAS}/{area}/{dataset}"))?
                .and_then(|s| s.first().copied())
                .unwrap_or(0);
            if rows == 0 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether any 2D flow area carries per-cell infiltration or impervious parameters.
fn active_2d_infiltration(h: &H5) -> Result<bool> {
    const AREAS: &str = "Geometry/2D Flow Areas";
    let (areas, _) = h.members(AREAS)?;
    for area in areas {
        let (groups, sets) = h.members(&format!("{AREAS}/{area}"))?;
        if groups
            .iter()
            .chain(&sets)
            .any(|g| matches!(g.as_str(), "Infiltration" | "Percent Impervious"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Datasets HEC-RAS 7.0 writes in `Geometry/Infiltration` for a layer with override regions.
const OVERRIDE_REGION_DATASETS: [&str; 5] = [
    "Attributes",
    "Base Overrides",
    "Polygon Info",
    "Polygon Parts",
    "Polygon Points",
];

/// The curve-number parameters: one dataset each under `Variables` (a row per override region),
/// and one per-cell dataset each in a 2D area's compiled `Infiltration` group.
const CURVE_NUMBER_VARIABLES: [&str; 3] = [
    "Abstraction Ratio",
    "Curve Number",
    "Minimum Infiltration Rate",
];

/// Whether `found` holds exactly the `expected` names, in any order.
fn exactly(found: &[String], expected: &[&str]) -> bool {
    found.len() == expected.len() && expected.iter().all(|e| found.iter().any(|f| f == e))
}

/// Whether the members of a top-level `Geometry/Infiltration` group are only layer parameters
/// edited in the geometry, in a form checked against the HEC-RAS version of the rule set.
/// `variables` holds the groups and datasets of its `Variables` group.
///
/// HEC-RAS compiles these into the per-cell datasets of each 2D area, which are what the solver
/// reads, so the layer itself changes nothing. The forms are `Base Overrides` alone (one row per
/// land-cover and soil class) under 6.6 and 7.0, and under 7.0 also the complete curve-number
/// override-region layer: `Base Overrides`, the region names and polygons, and the region values in
/// `Variables`. A missing or additional member refuses.
fn compiled_infiltration_overrides(
    ruleset: Option<RuleSet>,
    (groups, sets): (&[String], &[String]),
    variables: (&[String], &[String]),
) -> bool {
    let base_overrides = groups.is_empty() && exactly(sets, &["Base Overrides"]);
    match ruleset {
        Some(RuleSet::Hecras66) => base_overrides,
        Some(RuleSet::Hecras70) => {
            base_overrides
                || exactly(groups, &["Variables"])
                    && exactly(sets, &OVERRIDE_REGION_DATASETS)
                    && variables.0.is_empty()
                    && exactly(variables.1, &CURVE_NUMBER_VARIABLES)
        }
        _ => false,
    }
}

/// Whether every 2D flow area holds the per-cell curve-number datasets HEC-RAS compiles.
fn curve_numbers_compiled(h: &H5) -> Result<bool> {
    const AREAS: &str = "Geometry/2D Flow Areas";
    let (areas, _) = h.members(AREAS)?;
    for area in &areas {
        if !h
            .members(&format!("{AREAS}/{area}"))?
            .0
            .iter()
            .any(|g| g == "Infiltration")
        {
            return Ok(false);
        }
        let (_, sets) = h.members(&format!("{AREAS}/{area}/Infiltration"))?;
        if !CURVE_NUMBER_VARIABLES
            .iter()
            .all(|v| sets.iter().any(|s| s == v))
        {
            return Ok(false);
        }
    }
    Ok(!areas.is_empty())
}

/// The supported feature of a top-level `Geometry/Infiltration` group that HEC-RAS has already
/// compiled into the 2D areas, or `None` where the group keeps its refusal.
fn infiltration_overrides(h: &H5, ruleset: Option<RuleSet>) -> Result<Option<Feature>> {
    const LAYER: &str = "Geometry/Infiltration";
    let (groups, sets) = h.members(LAYER)?;
    let variables = if groups.iter().any(|g| g == "Variables") {
        h.members(&format!("{LAYER}/Variables"))?
    } else {
        Default::default()
    };
    if !compiled_infiltration_overrides(ruleset, (&groups, &sets), (&variables.0, &variables.1)) {
        return Ok(None);
    }
    // The 7.0 layer was checked only beside per-cell curve numbers in every 2D area.
    if ruleset == Some(RuleSet::Hecras70) && !curve_numbers_compiled(h)? {
        return Ok(None);
    }
    let detail = if groups.is_empty() {
        "layer parameters edited in the geometry; HEC-RAS compiled them into the 2D areas' per-cell datasets"
    } else {
        "layer parameters and override regions edited in the geometry; HEC-RAS compiled them into the 2D areas' per-cell datasets"
    };
    Ok(Some(ok("geometry.infiltration_base_overrides", detail)))
}

/// A group with no members whose attributes are all `True`/`False` text flags.
fn is_flag_metadata(h: &H5, group: &str) -> Result<bool> {
    let path = format!("Geometry/{group}");
    let (groups, sets) = h.members(&path)?;
    if !groups.is_empty() || !sets.is_empty() {
        return Ok(false);
    }
    Ok(h.attrs(&path)?
        .values()
        .all(|v| matches!(v.as_text(), Some("True" | "False"))))
}

/// A group with no members whose attributes are all the text `False`.
fn every_flag_off(h: &H5, group: &str) -> Result<bool> {
    let attrs = h.attrs(&format!("Geometry/{group}"))?;
    Ok(is_flag_metadata(h, group)? && attrs.values().all(|v| v.as_text() == Some("False")))
}

enum Meteorology {
    Disabled,
    GriddedPrecipitation,
    /// Gridded precipitation with an `Evapotranspiration` record beside it. The 2D route decides
    /// whether the record and the plan are in the supported form.
    PrecipitationAndEvapotranspiration,
    /// Wind forcing alone: the `Wind` record with its `Wind Speed`/`Wind Direction` (or velocity)
    /// inputs and the air density. The 2D route decides whether its form is supported.
    Wind,
    Other(String),
}

/// Members of `Event Conditions/Meteorology` that belong to a wind record.
const WIND_GROUPS: [&str; 6] = [
    "Wind",
    "Wind Speed",
    "Wind Direction",
    "Wind Velocity X",
    "Wind Velocity Y",
    "Air Density",
];

/// Classifies `Event Conditions/Meteorology`. Period-cumulative gridded precipitation in inches
/// (the native solver's materialized product), the same with evapotranspiration, and wind alone
/// are recognised.
fn meteorology(h: &H5) -> Result<Meteorology> {
    const MET: &str = "Event Conditions/Meteorology";
    const PRECIP: &str = "Event Conditions/Meteorology/Precipitation";
    let (mut groups, sets) = h.members(MET)?;
    let named = groups.len();
    groups.retain(|g| g != "Evapotranspiration");
    let evapotranspiration = groups.len() < named;
    if evapotranspiration && groups != ["Precipitation"] {
        return Ok(Meteorology::Other(format!(
            "evapotranspiration beside meteorology groups {groups:?}; only beside gridded \
             precipitation alone is it supported"
        )));
    }
    if groups.iter().any(|g| g == "Wind")
        && groups.iter().all(|g| WIND_GROUPS.contains(&g.as_str()))
        && sets.iter().all(|s| s == "Attributes")
    {
        return Ok(Meteorology::Wind);
    }
    if groups.iter().any(|g| g != "Precipitation") || sets.iter().any(|s| s != "Attributes") {
        return Ok(Meteorology::Other(format!(
            "meteorology groups {groups:?}, datasets {sets:?}"
        )));
    }
    if !groups.iter().any(|g| g == "Precipitation") {
        return Ok(Meteorology::Other(
            "meteorology without precipitation".into(),
        ));
    }
    let attrs = h.attrs(PRECIP)?;
    let text = |k: &str| attrs.get(k).and_then(|v| v.as_text()).unwrap_or_default();
    Ok(match text("Mode") {
        "None" if evapotranspiration => {
            Meteorology::Other("evapotranspiration without gridded precipitation".into())
        }
        "None" => Meteorology::Disabled,
        "Gridded"
            if text("Data Type").eq_ignore_ascii_case("per-cum")
                && text("Units") == "in"
                && h.exists(&format!("{PRECIP}/Values"))? =>
        {
            if evapotranspiration {
                Meteorology::PrecipitationAndEvapotranspiration
            } else {
                Meteorology::GriddedPrecipitation
            }
        }
        mode => Meteorology::Other(format!(
            "precipitation Mode = {mode}, Data Type = {}, Units = {}",
            text("Data Type"),
            text("Units")
        )),
    })
}

/// Land-cover calibration regions (`LCMann Region` blocks in the geometry text). HEC-RAS writes a
/// `Calibration Regions` group of unsteady time series for them (volume, WSE statistics, perimeter
/// and internal flows, roughness factor). The coupled 1D + 2D diffusion-wave path (for a dry
/// mesh) and the 2D-only diffusion-wave path write it; the SWE-ELM path does under its opt-in.
/// The bundle report refuses regions and the dispatcher converts the refusal on a route that
/// writes them, so a plan whose route is refused for another reason still lists it. The regional
/// Manning's n itself reaches the solver through the preprocessed cell and face values.
const LAND_COVER_REGIONS: &str = "Geometry/Land Cover (Manning's n)/Attributes";

fn calibration_region_refusal(regions: u64) -> Option<Feature> {
    (regions > 0).then(|| {
        refuse(
            "geometry.calibration_region_output",
            format!(
                "{regions} land-cover calibration region(s); their 'Calibration Regions' output is written once the plan takes a diffusion-wave 2D route (this route was not built)"
            ),
            "P4",
        )
    })
}

/// Constant high-water marks are observations associated with the geometry for display.
fn is_high_water_mark_metadata(h: &H5) -> Result<bool> {
    const OBSERVED: &str = "Event Conditions/Observed Data";
    const HIGH_WATER_MARK: &str = "Event Conditions/Observed Data/High Water Mark";
    let (groups, sets) = h.members(OBSERVED)?;
    if groups != ["High Water Mark"] || !sets.is_empty() {
        return Ok(false);
    }
    let (groups, sets) = h.members(HIGH_WATER_MARK)?;
    if !groups.is_empty() || sets != ["Attributes"] {
        return Ok(false);
    }
    let attrs = h.attrs(HIGH_WATER_MARK)?;
    Ok(attrs.get("Data Type").and_then(|v| v.as_text()) == Some("Constant"))
}

fn fv_lateral_pool(h: &crate::hdf::H5) -> Result<bool> {
    const STRUCTURES: &str = "Geometry/Structures/Attributes";
    const POOL: &str = "Geometry/Storage Areas/Attributes";
    if h.shape(STRUCTURES)?.as_deref() != Some(&[1]) || h.shape(POOL)?.as_deref() != Some(&[1]) {
        return Ok(false);
    }
    let structure =
        h.compound_strings(STRUCTURES, &["Type", "US Type", "DS Type", "Weir Shape"])?;
    if structure[0] != ["Lateral", "XS", "SA", "Broad Crested"]
        || h.compound_strings(POOL, &["Mode"])?[0] != ["Simple Area"]
        || h.shape("Geometry/Structures/Profile Data")?.as_deref() != Some(&[2, 2])
        || h.shape("Geometry/Structures/Default Weir Connectivity")?
            .as_deref()
            != Some(&[3])
    {
        return Ok(false);
    }
    for (field, expected) in [
        ("Gate Groups", 0.0),
        ("Culvert Groups", 0.0),
        ("Use Override HW Connectivity", 0.0),
        ("Use Override TW Connectivity", 0.0),
        ("Use WS for Weir Reference", 1.0),
        ("Weir Max Submergence", f64::from(0.98_f32)),
    ] {
        if h.compound_number(STRUCTURES, field)?.as_slice() != [expected] {
            return Ok(false);
        }
    }
    Ok(h.compound_number(STRUCTURES, "Hagers Height")?[0] > 0.0)
}

fn river_crossings_only(b: &Bundle, structures: u64) -> Result<bool> {
    let path = "Geometry/GeomPreprocess/IBC_CON/IBCTYP";
    if !b.h5.exists(path)? {
        return Ok(false);
    }
    let (_, kinds) = b.h5.i32_array(path)?;
    Ok(kinds.len() as u64 == structures && kinds.iter().all(|&kind| kind == 5))
}

/// The capability key of the storage-area network layout: rated river crossings beside several
/// lateral weirs into storage areas, with any inline structures and linear-routing connections
/// between storage areas (see [`crate::lateral_weir::pool_network`]).
pub const POOL_NETWORK_KEY: &str = "geometry.pool_network";

/// The capability key of one lateral structure that carries both gates and a culvert.
pub const GATE_AND_CULVERT_KEY: &str = "geometry.lateral_gate_and_culvert";

/// The capability key of pump-station operation rules. Admitted by default for an admitted
/// station (L2 against HEC-RAS 7.0.2).
pub const PUMP_RULES_KEY: &str = "bc.pump_rules";

/// The capability key of pump start-up and shut-down times. Admitted by default for an admitted
/// station (L2 against HEC-RAS 7.0.2).
pub const PUMP_RAMPS_KEY: &str = "geometry.pump_ramps";

/// The capability key of a pump from a cross section to a cross section.
pub const REACH_PUMP_KEY: &str = "geometry.reach_pump";

/// The capability key of an inline gate whose head is measured from the opening centerline.
pub const CENTERLINE_GATE_KEY: &str = "structure.inline_gate_centerline";

/// Forms that are not qualified yet. Each is off unless the caller asks for it, and
/// with every field off the report is the same as [`assess`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Forms {
    /// Admit [`POOL_NETWORK_KEY`].
    pub pool_network: bool,
    /// Admit [`GATE_AND_CULVERT_KEY`].
    pub lateral_gate_and_culvert: bool,
    /// Admit [`REACH_PUMP_KEY`].
    pub reach_pump: bool,
    /// Admit active breaches (`plan.breach`) of 1D inline and lateral structures. The model reader
    /// binds each breach record and refuses the forms it does not implement.
    pub breach: bool,
    /// Admit [`CENTERLINE_GATE_KEY`].
    pub centerline_gate: bool,
}

/// Classifies every feature of the bundle.
pub fn assess(b: &Bundle) -> Result<CapabilityReport> {
    assess_with(b, Forms::default())
}

/// [`assess`], admitting the layouts the caller opted in to.
pub fn assess_with(b: &Bundle, forms: Forms) -> Result<CapabilityReport> {
    assess_admitting(b, forms, Admissions::default())
}

/// Inputs that change the solve, admitted only when the caller opts in
/// (`--allow-unqualified-feature`). With none set, [`assess_admitting`] is [`assess_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Admissions {
    /// Per-cell levels of initial-condition points (2D-only diffusion wave).
    pub ic_point_levels: bool,
    /// One area-wide precipitation record in a 2D-only diffusion-wave plan.
    pub precipitation_hydrograph: bool,
    /// The experimental same-mesh SA/2D connection form (`geometry.same_mesh_experimental`;
    /// 2D-only diffusion wave).
    pub same_mesh_connections: bool,
    /// Read stepped same-mesh crest faces above their last table knot
    /// (`geometry.same_mesh_crest_above_last_knot`; on connections the route admits).
    pub same_mesh_above_last_knot: bool,
    /// Solve a plan with "2D Advanced Convergence" on with the standard water-surface test only
    /// (`plan.2d_advanced_convergence`; 2D-only diffusion wave).
    pub advanced_convergence: bool,
    /// Uniform Eulerian 2D wind forcing on one 2D-only SWE-ELM area without structures
    /// (`event.wind`).
    pub wind: bool,
    /// Flow hydrographs on internal 2D boundary-condition lines (`bc.2d_internal_line`;
    /// 2D-only diffusion wave).
    pub internal_lines: bool,
}

/// Feature key of the `Geometry/Connections` authoring lines of opted-in same-mesh connections.
pub const SAME_MESH_CONNECTION_LINES: &str = "geometry.same_mesh_connection_lines";

/// The datasets of `Geometry/Connections` in its authoring-only form, in member-name order.
const CONNECTION_LINE_DATASETS: [&str; 4] = [
    "Names",
    "Polyline Info",
    "Polyline Parts",
    "Polyline Points",
];

/// Whether `Geometry/Connections` holds only the authoring names and polylines of same-mesh
/// connections: exactly [`CONNECTION_LINE_DATASETS`], and its names are those of the structure
/// rows, every row a connection with the same 2D area on both sides. Any other member, a name
/// without such a row or a row without such a name is not this form.
fn same_mesh_connection_lines(h: &H5) -> Result<bool> {
    const LINES: &str = "Geometry/Connections";
    const ROWS: &str = "Geometry/Structures/Attributes";
    let (groups, mut sets) = h.members(LINES)?;
    sets.sort_unstable();
    if !groups.is_empty() || sets != CONNECTION_LINE_DATASETS || !h.exists(ROWS)? {
        return Ok(false);
    }
    let Some(names) = h.dataset(&format!("{LINES}/Names"))? else {
        return Ok(false);
    };
    let mut names = names.read_strings().map_err(|e| e.to_string())?;
    let rows = h.compound_strings(
        ROWS,
        &[
            "Type",
            "US Type",
            "US SA/2D",
            "DS Type",
            "DS SA/2D",
            "Connection",
        ],
    )?;
    let same_mesh = rows.iter().all(|row| {
        row[0] == "Connection"
            && row[1] == "2D"
            && row[3] == "2D"
            && !row[2].is_empty()
            && row[2] == row[4]
    });
    let mut connections: Vec<&str> = rows.iter().map(|row| row[5].as_str()).collect();
    connections.sort_unstable();
    for name in &mut names {
        name.truncate(name.trim_end_matches(['\0', ' ']).len());
    }
    names.sort_unstable();
    Ok(same_mesh && !names.is_empty() && names.iter().map(String::as_str).eq(connections))
}

/// Feature key of an `Observed Data` group other than the high-water-mark table.
pub const OBSERVED_DATA: &str = "event.observed_data";
/// Feature key of reference line and reference point groups.
pub const REFERENCE_OUTPUT: &str = "geometry.2d_reference_output";
/// Feature key of the 2D ineffective-area polygon layer.
pub const INEFFECTIVE_AREAS: &str = "geometry.2d_ineffective_areas";
/// Refusal and opt-in key for initial-condition points.
pub const IC_POINTS: &str = "geometry.2d_ic_points";

/// Whether a reference line is a solve input rather than an output sampling location.
///
/// HEC-RAS reference lines are output-sampling geometries; flow-curvature/secondary-current
/// physics are governed by plan/area parameters (checked separately) rather than by a line's
/// user-chosen name (previously refused on a `"centerline"` name substring, which falsely
/// blocked ordinary gage/channel reference lines). Pump stations and operation rules cannot read
/// a reference item here, because their readers refuse any source they do not know. Genuine
/// geometry limitations (missing/invalid `Internal Faces`, non-2D area assignment) are checked
/// when the reference locations are read.
fn reference_line_is_solve_input(_h: &H5) -> Result<bool> {
    Ok(false)
}

/// The supported feature of an admitted geometry group, or `None` when the group is left to the
/// refusals. Reference groups and the ineffective polygons are admitted on 2D geometry only.
fn admitted_group(
    h: &H5,
    group: &str,
    two_d_geometry: bool,
    admit: Admissions,
) -> Result<Option<Feature>> {
    Ok(match group {
        "Reference Lines" | "Reference Points"
            if two_d_geometry && !reference_line_is_solve_input(h)? =>
        {
            Some(ok(
                REFERENCE_OUTPUT,
                format!(
                    "Geometry/{group}: output sampling locations; written by default on \
                     supported 2D routes (and listed as omitted only if not written or opted out)"
                ),
            ))
        }
        "Ineffective Flow Areas" if two_d_geometry => Some(ok(
            INEFFECTIVE_AREAS,
            "polygon layer; the solver reads the stored mesh and cross section tables, not this \
             group (assumed, ungraded)",
        )),
        "IC Points" if admit.ic_point_levels => Some(ok(
            IC_POINTS,
            "point locations, admitted unqualified; their levels come from Initial Conditions",
        )),
        "Connections"
            if two_d_geometry && admit.same_mesh_connections && same_mesh_connection_lines(h)? =>
        {
            Some(ok(
                SAME_MESH_CONNECTION_LINES,
                "Geometry/Connections: names and polylines only; each line is a same-mesh \
                 connection of this geometry, routed by the same-mesh form",
            ))
        }
        _ => None,
    })
}

/// The input groups are expected, the groups of an earlier run are ignored and reported, and any
/// other group is refused.
fn root_group_features(root_groups: &[String]) -> Vec<Feature> {
    let mut run_products = Vec::new();
    let mut f = Vec::new();
    for g in root_groups {
        match g.as_str() {
            "Plan Data" | "Geometry" | "Event Conditions" => {}
            g if RUN_PRODUCT_GROUPS.contains(&g) => run_products.push(g),
            other => f.push(refuse(
                "input.unknown_root_group",
                format!("unrecognised root group '{other}'"),
                "unknown",
            )),
        }
    }
    if !run_products.is_empty() {
        f.push(ok(
            "input.results_present",
            format!(
                "input already holds {}; they are discarded and rewritten",
                run_products.join(", ")
            ),
        ));
    }
    f
}

#[cfg(test)]
mod root_group_tests {
    use super::{Support, root_group_features};

    fn groups(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn groups_of_an_earlier_run_are_ignored_and_named() {
        let inputs = ["Event Conditions", "Geometry", "Plan Data"];
        assert!(root_group_features(&groups(&inputs)).is_empty());
        let completed = [&inputs[..], crate::RUN_PRODUCT_GROUPS].concat();
        let features = root_group_features(&groups(&completed));
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].key, "input.results_present");
        assert!(matches!(features[0].support, Support::Supported));
        for g in crate::RUN_PRODUCT_GROUPS {
            assert!(features[0].detail.contains(g), "{}", features[0].detail);
        }
    }

    #[test]
    fn any_other_group_is_still_refused() {
        // The groups of a sediment run are not on the list.
        for name in [
            "Sediment",
            "Bed Time Series",
            "Transport Time Series",
            "Other",
        ] {
            let features = root_group_features(&groups(&["Results", name]));
            let refused: Vec<_> = features
                .iter()
                .filter(|f| matches!(f.support, Support::Refused { .. }))
                .collect();
            assert_eq!(refused.len(), 1, "{name}");
            assert_eq!(refused[0].key, "input.unknown_root_group");
        }
    }
}

/// Refusal key for a structure outlet that no route applies ([`structure_outlet_refusal`]).
pub const STRUCTURE_OUTLETS_KEY: &str = "geometry.structure_outlets";

/// Outlets of a structure given as a rating curve or a time series that no route applies.
///
/// Lateral structures have their own rule (`structure.lateral_diversion_curve`), and so do the
/// rating curves of a connection within one 2D area (`geometry.same_mesh_connection`). Anywhere
/// else the curve would be left out of the run without a word, as it was for a same-mesh connection of a
/// reference plan, where that moved the highest water surface by up to 3.6 ft.
fn structure_outlet_refusal(h: &H5) -> Result<Option<Feature>> {
    const STRUCTURES: &str = "Geometry/Structures/Attributes";
    let mut found = Vec::new();
    for (group, label) in [
        ("Outlet Rating Curves", "rating curve"),
        ("Outlet Time Series", "time series"),
    ] {
        let table = format!("Geometry/Structures/{group}/Attributes");
        if h.shape(&table)?.is_none_or(|s| s.first() == Some(&0)) {
            continue;
        }
        let owners = h.compound_number(&table, "Structure ID")?;
        let fields = ["Type", "US Type", "DS Type", "US SA/2D", "DS SA/2D", "Mode"];
        let rows = h.compound_strings(STRUCTURES, &fields)?;
        for owner in owners {
            let applied = rows.get(owner as usize).is_some_and(|row| {
                let within_one_area = row[0] == "Connection"
                    && row[1] == "2D"
                    && row[2] == "2D"
                    && row[3] == row[4]
                    && row[5] != "Bridge Opening";
                row[0] == "Lateral" || (within_one_area && label == "rating curve")
            });
            if !applied {
                found.push(format!("{label} outlet of structure {owner}"));
            }
        }
    }
    Ok((!found.is_empty()).then(|| {
        refuse(
            STRUCTURE_OUTLETS_KEY,
            format!("{}: not implemented", found.join(", ")),
            "unknown",
        )
    }))
}

#[cfg(test)]
mod structure_outlet_tests {
    use super::{STRUCTURE_OUTLETS_KEY, structure_outlet_refusal};
    use crate::hdf::H5;
    use fast_unsteady_h5::build::{I32, compound_strings_dataset, compound_type, contiguous};
    use fast_unsteady_h5::{File, write_new};

    const FIELDS: [(&str, u32); 6] = [
        ("Type", 16),
        ("US Type", 8),
        ("DS Type", 8),
        ("US SA/2D", 16),
        ("DS SA/2D", 16),
        ("Mode", 24),
    ];
    const SAME_MESH: [&str; 6] = ["Connection", "2D", "2D", "Area", "Area", ""];
    const TWO_AREAS: [&str; 6] = ["Connection", "2D", "2D", "Area", "Other", ""];
    const BRIDGE: [&str; 6] = ["Connection", "2D", "2D", "Area", "Area", "Bridge Opening"];
    const INLINE: [&str; 6] = ["Inline", "XS", "XS", "", "", ""];
    const LATERAL: [&str; 6] = ["Lateral", "XS", "2D", "", "Area", ""];

    /// The refusal for a plan with `rows` as its structures and one outlet in `group` on each
    /// structure of `owners`.
    fn refusal(name: &str, rows: &[[&str; 6]], group: &str, owners: &[i32]) -> Option<String> {
        let mut file = File::default();
        let table = format!("Geometry/Structures/{group}");
        for path in ["Geometry", "Geometry/Structures", &table] {
            file.group_attrs.push((path.into(), Vec::new()));
        }
        let rows: Vec<Vec<String>> = rows.iter().map(|r| r.map(str::to_owned).into()).collect();
        file.datasets.push(compound_strings_dataset(
            "Geometry/Structures/Attributes",
            &FIELDS,
            &rows,
        ));
        file.datasets.push(contiguous(
            &format!("{table}/Attributes"),
            compound_type(&[("Structure ID", I32)]),
            &[owners.len() as u64],
            owners.iter().flat_map(|id| id.to_le_bytes()).collect(),
        ));
        let path =
            std::env::temp_dir().join(format!("fu-outlet-{}-{name}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        write_new(&file, &path).expect("write scratch HDF");
        let found = structure_outlet_refusal(&H5::open(&path).expect("open scratch HDF"));
        let _ = std::fs::remove_file(&path);
        found.unwrap().map(|feature| {
            assert_eq!(feature.key, STRUCTURE_OUTLETS_KEY);
            feature.detail
        })
    }

    #[test]
    fn an_outlet_no_route_applies_is_refused_with_its_structure() {
        const CURVES: &str = "Outlet Rating Curves";
        const SERIES: &str = "Outlet Time Series";
        let applied = [SAME_MESH, LATERAL];
        assert_eq!(refusal("applied", &applied, CURVES, &[0, 1]), None);
        assert_eq!(refusal("none", &[TWO_AREAS], CURVES, &[]), None);
        for (name, row) in [("areas", TWO_AREAS), ("bridge", BRIDGE), ("inline", INLINE)] {
            let detail = refusal(name, &[SAME_MESH, row], CURVES, &[0, 1]).expect(name);
            assert_eq!(
                detail,
                "rating curve outlet of structure 1: not implemented"
            );
        }
        let detail = refusal("series", &[SAME_MESH], SERIES, &[0]).expect("time series");
        assert_eq!(detail, "time series outlet of structure 0: not implemented");
    }
}

/// [`assess_with`], also admitting the inputs the caller opted in to.
pub fn assess_admitting(b: &Bundle, forms: Forms, admit: Admissions) -> Result<CapabilityReport> {
    let h = &b.h5;
    let mut f = Vec::new();

    // Rule set. The bundle report is 1D-centric: 6.6 is admitted here for the finite-difference
    // engine on river-only plans. The 2D route admits it for qualified equation sets, or for
    // qualification runs when the caller opts in.
    let river_66 = b.summary.ruleset == Some(RuleSet::Hecras66)
        && h.attrs("Plan Data/Plan Parameters")?
            .get("1D Methodology")
            .and_then(|v| v.as_text())
            == Some("Finite Difference")
        && b.summary.cross_sections > 0
        && !h
            .members("Geometry")?
            .0
            .iter()
            .any(|g| g == "2D Flow Areas");
    match b.summary.ruleset {
        Some(RuleSet::Hecras66) if river_66 => f.push(ok(
            "ruleset.hecras_6_6",
            format!("{} (1D finite difference)", b.summary.release()),
        )),
        Some(RuleSet::Hecras70) => f.push(ok("ruleset.hecras_7_0", b.summary.release())),
        Some(RuleSet::Hecras66) => f.push(refuse(
            "ruleset.hecras_6_6",
            format!(
                "{}: the 6.6 rule set covers 1D finite-difference and 2D-only plans",
                b.summary.release()
            ),
            "2D 6.6 qualification",
        )),
        None => f.push(refuse(
            "ruleset.unsupported",
            b.summary.release(),
            "out of scope",
        )),
    }

    // Root groups.
    f.extend(root_group_features(&b.summary.root_groups));

    // Units. An SI plan is read in US Customary units ([`crate::units`]); the standalone 2D
    // routes that were graded in SI account for this refusal, every other route keeps it.
    match UnitSystem::of(&b.summary.units_system) {
        Some(UnitSystem::UsCustomary) => f.push(ok("units.us_customary", "US Customary")),
        Some(UnitSystem::Si) => f.push(refuse(
            SI_UNITS_KEY,
            "units system 'SI Units': solved on 2D-only diffusion-wave and SWE-ELM plans",
            "1D and coupled SI plans",
        )),
        None => f.push(refuse(
            "units.other",
            format!("units system '{}'", b.summary.units_system),
            "out of scope",
        )),
    }

    // Plan parameters.
    let pp = h.attrs("Plan Data/Plan Parameters")?;
    let methodology = pp.get("1D Methodology").and_then(|v| v.as_text());
    let finite_volume = methodology == Some("Finite Volume");
    match methodology {
        Some("Finite Difference") => f.push(ok(
            "plan.1d_finite_difference",
            "1D Methodology = Finite Difference",
        )),
        Some("Finite Volume") => f.push(ok(
            "plan.1d_finite_volume",
            "1D Methodology = Finite Volume",
        )),
        Some(m) => f.push(refuse(
            "plan.1d_methodology",
            format!("1D Methodology = {m}"),
            "P3",
        )),
        None => f.push(refuse(
            "plan.1d_methodology_missing",
            "Plan Parameters has no '1D Methodology'",
            "unknown",
        )),
    }
    if !finite_volume && pp.get("Pardiso Solver").and_then(|v| v.as_text()) == Some("True") {
        f.push(if cfg!(feature = "pardiso") {
            ok(
                "plan.1d_pardiso_solver",
                "1D finite-difference sparse solve",
            )
        } else {
            refuse(
                "plan.1d_pardiso_solver",
                "requires a sparse solver backend",
                "P2",
            )
        });
    }
    if pp.get("2D Only").and_then(|v| v.as_text()) == Some("True") {
        f.push(refuse("plan.2d_only", "2D Only = True", "P4"));
    }
    let one_d_only = !h
        .members("Geometry")?
        .0
        .iter()
        .any(|g| g == "2D Flow Areas");
    f.extend(theta_features(&pp, finite_volume, one_d_only));
    if finite_volume && pp.get("HDF Write Warmup").and_then(|v| v.as_text()) == Some("True") {
        f.push(refuse(
            "plan.hdf_write_warmup",
            "HDF Write Warmup = True",
            "P3",
        ));
    }

    // The slice limits act on 1D/2D coupling only: on a 1D finite-difference plan without 2D
    // flow areas they change nothing (HEC-RAS 7.0.2, critical-boundary slicing measured).
    let areas = "Geometry/2D Flow Areas";
    let two_d = h.exists(areas)? && !h.members(areas)?.0.is_empty();
    let limits_inert = !finite_volume && !two_d;
    f.extend(unread_plan_key_refusals_with(&pp, limits_inert));

    // Plan Data children.
    let (pd_groups, pd_sets) = h.members("Plan Data")?;
    for g in pd_groups.iter().chain(&pd_sets) {
        // `Encroachments` is classified by `encroachment_features` below, with its own keys.
        if !matches!(
            g.as_str(),
            "Breach Data" | "Encroachments" | "Plan Information" | "Plan Parameters"
        ) {
            f.push(refuse(
                "plan.unknown_group",
                format!("unrecognised 'Plan Data/{g}'"),
                "unknown",
            ));
        }
    }
    f.extend(encroachment_features_with(h, !finite_volume && !two_d)?);
    let breach = crate::breach::assess(b);
    f.extend(
        breach
            .ignored
            .into_iter()
            .map(|detail| ok("plan.breach_ignored", detail)),
    );
    // Geometry.
    let (geo_groups, _) = h.members("Geometry")?;
    let two_d_geometry = geo_groups.iter().any(|g| g == "2D Flow Areas");
    let river_breach = forms.breach && !finite_volume && !two_d_geometry;
    f.extend(breach.refused.into_iter().map(|detail| {
        if river_breach {
            let detail = format!("{detail} (admitted unqualified on the 1D path)");
            ok("plan.breach", detail)
        } else {
            refuse("plan.breach", detail, "P3")
        }
    }));

    let compound = crate::storage_connection::compound_river_storage_supported(h)?;
    let pool_weirs = crate::storage_connection::supported(h)?;
    let gated_pool_pair = crate::storage_connection::inline_with_gated_pair(h)?;
    let plain_lateral_weir = crate::lateral_weir::supported(h)?;
    let fv_pool = finite_volume && fv_lateral_pool(h).unwrap_or(false);
    if fv_pool {
        f.push(ok(
            "geometry.fv_lateral_pool",
            "straight broad-crested Hager weir and single level pool",
        ));
    }
    let pool_network_value = if !finite_volume && !two_d_geometry {
        crate::lateral_weir::network(h, b.summary.ruleset, forms.pool_network)?
    } else {
        None
    };
    let pool_network = pool_network_value.is_some();
    let submergeable_pool_network = pool_network_value
        .as_ref()
        .map(|net| crate::lateral_weir::has_submergeable_pool_network(h, net))
        .transpose()?
        .unwrap_or(false);
    let gate_and_culvert = forms.lateral_gate_and_culvert
        && !plain_lateral_weir
        && !finite_volume
        && !two_d_geometry
        && crate::lateral_weir::supported_gate_and_culvert(h)?;
    let lateral_weir = plain_lateral_weir || gate_and_culvert;
    // One pump between cross sections beside one inline structure, only when opted in.
    let reach_pump = forms.reach_pump
        && !finite_volume
        && !two_d_geometry
        && geo_groups.iter().any(|g| g == "Pump Stations")
        && h.shape("Geometry/Pump Stations/Attributes")?.as_deref() == Some(&[1])
        && h.i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")?.1 == [7, 2];
    // Set with the `Pump Stations` group: a pump station the 1D engine solves.
    let mut admitted_pump = false;
    let no_cross_sections = !geo_groups.iter().any(|g| g == "Cross Sections")
        || h.shape("Geometry/Cross Sections/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0)
            == 0;
    for g in &geo_groups {
        if fv_pool && matches!(g.as_str(), "Storage Areas" | "Structures") {
            continue;
        }
        if matches!(g.as_str(), "Infiltration" | "Percent Impervious")
            && two_d_geometry
            && !active_2d_infiltration(h)?
        {
            // The layer is associated with the geometry, but no 2D area carries per-cell
            // infiltration parameters, so the solver applies no losses.
            f.push(ok(
                "geometry.infiltration_layer_unused",
                format!("Geometry/{g} present; no 2D area has infiltration parameters"),
            ));
            continue;
        }
        if g == "Infiltration"
            && two_d_geometry
            && let Some(feature) =
                infiltration_overrides(h, b.summary.ruleset.map(|_| b.summary.written_by))?
        {
            f.push(feature);
            continue;
        }
        if g == "AutoUpdateParameters" && no_cross_sections && is_flag_metadata(h, g)? {
            f.push(ok(
                "geometry.auto_update_parameters",
                "cross-section auto-update flags (no cross sections in this geometry)",
            ));
            continue;
        }
        if g == "AutoUpdateParameters" && river_66 && every_flag_off(h, g)? {
            f.push(ok(
                "geometry.auto_update_parameters",
                "RAS Mapper auto-update flags, all off",
            ));
            continue;
        }
        if MESH_AUTHORING_GROUPS.contains(&g.as_str()) {
            let features = h
                .shape(&format!("Geometry/{g}/Attributes"))?
                .and_then(|s| s.first().copied())
                .unwrap_or(0);
            f.push(authoring_feature(
                g,
                &AuthoringFacts {
                    features,
                    two_d_geometry,
                    mesh_built: two_d_geometry && two_d_mesh_built(h)?,
                },
            ));
            continue;
        }
        if let Some(feature) = admitted_group(h, g, two_d_geometry, admit)? {
            f.push(feature);
            continue;
        }
        if let Some((_, key, phase)) = GEOMETRY_PLANNED.iter().find(|(n, _, _)| n == g) {
            f.push(refuse(key, format!("Geometry/{g}"), phase));
        } else if GEOMETRY_1D.contains(&g.as_str()) {
            match g.as_str() {
                "Storage Areas" => {
                    let zero_rows = h.i32_array("Geometry/GeomPreprocess/Skyline/IROWZSA")?.1;
                    let modes =
                        h.compound_strings("Geometry/Storage Areas/Attributes", &["Mode"])?;
                    if zero_rows.len() == modes.len()
                        && (compound
                            || pool_weirs
                            || gated_pool_pair
                            || lateral_weir
                            || pool_network
                            || zero_rows.iter().all(|&r| r == 0))
                        && modes
                            .iter()
                            .all(|r| matches!(r[0].as_str(), "Simple Area" | "Elev Vol RC"))
                    {
                        f.push(ok(
                            "geometry.storage_areas",
                            format!("{} level pool(s)", modes.len()),
                        ));
                    } else {
                        f.push(refuse(
                            "geometry.storage_areas",
                            "coupled or unsupported storage-area mode",
                            "P2",
                        ));
                    }
                }
                "Junctions" => {
                    let n = h
                        .shape("Geometry/Junctions/Attributes")?
                        .and_then(|s| s.first().copied())
                        .unwrap_or(0);
                    let detail = format!("{n} junction(s)");
                    f.push(if finite_volume && n > 1 {
                        refuse("geometry.junctions", detail, "P3")
                    } else {
                        ok("geometry.junctions", detail)
                    });
                }
                "Structures" => {
                    let n = h
                        .shape("Geometry/Structures/Attributes")?
                        .and_then(|s| s.first().copied())
                        .unwrap_or(0);
                    if !finite_volume && n > 0 && has_centerline_inline_gate(h)? {
                        f.push(if forms.centerline_gate && !two_d_geometry {
                            ok(
                                CENTERLINE_GATE_KEY,
                                "inline gate with opening-centerline head (admitted unqualified)",
                            )
                        } else {
                            refuse(
                                "geometry.inline_structure",
                                "inline gate with opening-centerline head is unqualified for complete plans",
                                "P2",
                            )
                        });
                    }
                    if n > 0 && river_crossings_only(b, n)? {
                        f.push(ok(
                            "geometry.river_crossings",
                            format!("{n} standard bridge or culvert crossing(s)"),
                        ));
                    } else if inline_and_river_crossings(h, n)? {
                        f.push(ok(
                            "geometry.inline_and_crossings",
                            "inline weirs with standard river crossings",
                        ));
                    } else if pool_network {
                        if submergeable_pool_network {
                            f.push(ok(
                                POOL_NETWORK_KEY,
                                "river crossings beside lateral weirs into storage areas, with any \
                                 inline structures and linear-routing storage-area connections",
                            ));
                        } else {
                            f.push(ok(
                                "geometry.lateral_weir",
                                "river crossings beside out-of-system lateral structures (and any \
                                 inline structures)",
                            ));
                        }
                    } else if compound {
                        f.push(ok(
                            "geometry.compound_river_storage",
                            "river crossings and laterals coupled to rated level-pool connections",
                        ));
                    } else if pool_weirs {
                        f.push(ok(
                            "geometry.storage_weirs",
                            "coupled level-pool connections",
                        ));
                    } else if gated_pool_pair {
                        f.push(ok(
                            "geometry.inline_and_gated_pool",
                            "inline structure with a gated pool connection",
                        ));
                    } else if n == 1 && reach_pump {
                        f.push(ok(
                            "geometry.inline_and_pump",
                            "one inline structure and one pump",
                        ));
                    } else if lateral_weir
                        && (n == 1
                            || (n == 2
                                && h.compound_strings(
                                    "Geometry/Structures/Attributes",
                                    &["Type"],
                                )?[1][0]
                                    == "Inline"))
                    {
                        f.push(ok("geometry.lateral_weir", "standard lateral structure"));
                        if gate_and_culvert {
                            f.push(ok(
                                GATE_AND_CULVERT_KEY,
                                "gates and a culvert on one lateral structure",
                            ));
                        }
                    } else if n > 0 {
                        f.push(refuse(
                            "geometry.structures",
                            format!("{n} structure(s) (bridges, culverts, inline/lateral)"),
                            "P2",
                        ));
                    }
                }
                "Cross Sections" => {
                    let n = h
                        .shape("Geometry/Cross Sections/Attributes")?
                        .and_then(|s| s.first().copied())
                        .unwrap_or(0);
                    if n > 0 {
                        f.push(ok(
                            "geometry.cross_sections",
                            format!("{n} cross section(s)"),
                        ));
                        if let Some(detail) = xs_minor_loss_refusal(h)? {
                            f.push(refuse(XS_MINOR_LOSS_KEY, detail, "unowned"));
                        }
                    } else {
                        f.push(refuse(
                            "geometry.no_cross_sections",
                            "no 1D cross sections (2D-only geometry)",
                            "P4",
                        ));
                    }
                }
                "Land Cover (Manning's n)" => {
                    let regions = h
                        .shape(LAND_COVER_REGIONS)?
                        .and_then(|s| s.first().copied())
                        .unwrap_or(0);
                    f.extend(calibration_region_refusal(regions));
                }
                "Pump Stations" => {
                    let types = h.i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")?.1;
                    let pool_pump = lateral_weir
                        && types == [7, 3]
                        && h.shape("Geometry/Pump Stations/Attributes")?.as_deref() == Some(&[1]);
                    admitted_pump = pool_pump || reach_pump;
                    if pool_pump {
                        f.push(ok(
                            "geometry.pump_station",
                            "one pool-to-reach pump station",
                        ));
                    } else if reach_pump {
                        f.push(ok(
                            REACH_PUMP_KEY,
                            "one pump between cross sections beside an inline structure",
                        ));
                    } else {
                        f.push(refuse(
                            "geometry.pump_station",
                            "unsupported pump station topology",
                            "P2",
                        ));
                    }
                    if admitted_pump && pump_ramps(h)? {
                        f.push(ok(
                            PUMP_RAMPS_KEY,
                            "pump start-up and shut-down times ramp each pump's flow",
                        ));
                    }
                }
                _ => {}
            }
        } else {
            f.push(refuse(
                "geometry.unknown_group",
                format!("unrecognised 'Geometry/{g}'"),
                "unknown",
            ));
        }
    }

    // Read the structure rows only when a decay exponent is set away from its default; a plan
    // that keeps both defaults is not affected and its geometry is not touched here.
    if (changed_decay_exponent(&pp, GATE_DECAY_EXPONENT).is_some()
        || changed_decay_exponent(&pp, WEIR_DECAY_EXPONENT).is_some())
        && h.shape("Geometry/Structures/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0)
            > 0
    {
        let gate_groups = h.compound_number("Geometry/Structures/Attributes", "Gate Groups")?;
        let mut types: Vec<String> = h
            .compound_strings("Geometry/Structures/Attributes", &["Type"])?
            .into_iter()
            .map(|row| row[0].clone())
            .collect();
        let mut gate_groups = gate_groups;
        if river_66 {
            let culverts = h.compound_number("Geometry/Structures/Attributes", "Culvert Groups")?;
            skip_applied_exponents(&mut types, &mut gate_groups, &culverts);
        }
        f.extend(decay_exponent_refusals(&pp, &gate_groups, &types));
    }

    if !geo_groups.iter().any(|g| g == "Cross Sections") {
        f.push(refuse(
            "geometry.no_cross_sections",
            "no Geometry/Cross Sections group (2D-only geometry)",
            "P4",
        ));
    }

    f.extend(structure_outlet_refusal(h)?);
    f.extend(routing_reach_refusal(&b.summary.execution_sidecar.sections));

    match crate::lateral_inflow::read(&b.summary.boundary_sidecar.path) {
        Ok(inflows) if !inflows.is_empty() => f.push(ok(
            "bc.lateral_inflow",
            format!(
                "{} lateral inflow hydrograph(s) from the boundary sidecar",
                inflows.len()
            ),
        )),
        Err(detail) => f.push(refuse("bc.lateral_inflow", detail, "P2")),
        _ => {}
    }
    // A sidecar that cannot be read is already refused above by the lateral-inflow read.
    if let Ok(bytes) = std::fs::read(&b.summary.boundary_sidecar.path) {
        let sidecar = String::from_utf8_lossy(&bytes);
        f.extend(unread_sidecar_refusals(&sidecar));
        let diffusion_wave_70 = b.summary.ruleset == Some(RuleSet::Hecras70)
            && every_area_diffusion_wave(&b.summary.plan_parameters);
        f.extend(extra_command_refusals(&sidecar, diffusion_wave_70));
    }

    match crate::pump_rules::read(&b.summary.boundary_sidecar.path) {
        Ok(rules) if admitted_pump && !finite_volume && pump_rules_admissible(&rules) => {
            f.push(ok(PUMP_RULES_KEY, rules.summary()))
        }
        Ok(rules) => f.extend(pump_rule_refusal(&rules)),
        Err(detail) => f.push(refuse("bc.operation_rules", detail, "P2")),
    }

    // Event conditions.
    let (ev_groups, ev_sets) = h.members("Event Conditions")?;
    for g in ev_groups.iter().chain(&ev_sets) {
        match g.as_str() {
            "Unsteady" => {}
            "Observed Data" if is_high_water_mark_metadata(h)? => f.push(ok(
                "event.observed_high_water_marks",
                "Constant high-water-mark observations",
            )),
            "Observed Data" => f.push(ok(
                OBSERVED_DATA,
                "observations; the unsteady solver does not read them (assumed, ungraded)",
            )),
            "Meteorology" => f.push(match meteorology(h)? {
                Meteorology::Disabled => {
                    ok("event.meteorology_disabled", "precipitation Mode = None")
                }
                Meteorology::GriddedPrecipitation if two_d_geometry => ok(
                    "event.gridded_precipitation",
                    "gridded period-cumulative precipitation in inches",
                ),
                Meteorology::PrecipitationAndEvapotranspiration if two_d_geometry => ok(
                    "event.gridded_precipitation",
                    "gridded period-cumulative precipitation in inches, with evapotranspiration; \
                     the 2D route checks its form (constant in/hr, fixed-step diffusion wave)",
                ),
                Meteorology::GriddedPrecipitation
                | Meteorology::PrecipitationAndEvapotranspiration => refuse(
                    "event.meteorology",
                    "gridded precipitation without 2D flow areas",
                    "unknown",
                ),
                Meteorology::Wind if two_d_geometry => ok(
                    "event.wind",
                    "wind forcing; the 2D route checks its form (uniform, Eulerian, SWE-ELM)",
                ),
                Meteorology::Wind => refuse(
                    "event.meteorology",
                    "wind forcing without 2D flow areas",
                    "P4",
                ),
                Meteorology::Other(detail) => refuse("event.meteorology", detail, "P4"),
            }),
            other => f.push(refuse(
                "event.unknown_group",
                format!("unrecognised 'Event Conditions/{other}'"),
                "unknown",
            )),
        }
    }
    let (un_groups, un_sets) = h.members("Event Conditions/Unsteady")?;
    for g in un_groups.iter().chain(&un_sets) {
        match g.as_str() {
            "Boundary Conditions" | "Initial Conditions" => {}
            other => f.push(refuse(
                "event.unknown_unsteady_group",
                format!("unrecognised 'Event Conditions/Unsteady/{other}'"),
                "unknown",
            )),
        }
    }
    let (bc_groups, bc_sets) = h.members("Event Conditions/Unsteady/Boundary Conditions")?;
    for g in &bc_groups {
        let (_, sets) = h.members(&format!(
            "Event Conditions/Unsteady/Boundary Conditions/{g}"
        ))?;
        if finite_volume
            && !["Flow Hydrographs", "Normal Depths", "Stage Hydrographs"].contains(&g.as_str())
        {
            f.push(refuse(
                "bc.unsupported_type",
                format!(
                    "{} finite-volume boundary condition(s) of type '{g}'",
                    sets.len()
                ),
                "P3",
            ));
        } else if g == crate::precipitation_hydrograph::GROUP && admit.precipitation_hydrograph {
            use crate::precipitation_hydrograph::{KEY, OUT_OF_SCOPE, read_all};
            f.push(match read_all(b) {
                Ok(records) if !records.is_empty() => ok(
                    KEY,
                    format!("{} area precipitation hydrograph(s)", records.len()),
                ),
                Ok(_) => refuse(OUT_OF_SCOPE, "missing precipitation hydrograph", "P4"),
                Err(detail) => refuse(OUT_OF_SCOPE, detail, "P4"),
            });
        } else if g == crate::precipitation_hydrograph::GROUP
            && matches!(crate::precipitation_hydrograph::read(b), Ok(Some(_)))
        {
            let key = crate::precipitation_hydrograph::KEY;
            f.push(refuse("bc.unsupported_type",format!("{} boundary condition(s) of type '{g}' require --allow-unqualified-feature {key}",sets.len()),"P4"));
        } else if SUPPORTED_BC.contains(&g.as_str()) {
            f.push(ok(
                &format!("bc.{}", g.to_lowercase().replace(' ', "_")),
                format!("{} boundary condition(s): {}", sets.len(), g),
            ));
        } else {
            let phase = match g.as_str() {
                "Gate Openings" | "Elevation Controlled Gates" | "Rules" | "Navigation Dams" => {
                    "P2"
                }
                "Lateral Inflow Hydrographs" | "Uniform Lateral Inflow Hydrographs" => "P2",
                _ => "unknown",
            };
            f.push(refuse(
                "bc.unsupported_type",
                format!("{} boundary condition(s) of type '{g}'", sets.len()),
                phase,
            ));
        }
    }
    for d in &bc_sets {
        f.push(refuse(
            "bc.unknown_dataset",
            format!("unrecognised dataset 'Boundary Conditions/{d}'"),
            "unknown",
        ));
    }
    let ic = h.attrs("Event Conditions/Unsteady/Initial Conditions")?;
    match ic.get("Startup Mode").and_then(|v| v.as_text()) {
        Some("Computed") => f.push(ok("ic.computed", "Startup Mode = Computed")),
        Some("Restart File") => match crate::restart::input_path(b, &ic) {
            Ok(path) => f.push(ok(
                "ic.restart_file",
                format!("Restart File: {}", path.display()),
            )),
            Err(e) => f.push(refuse("ic.restart_file", e, "P5")),
        },
        // The 2D routes take the prior-run water surface (and SWE-ELM face velocities) that the
        // preprocessor stores per area; this report has no 2D route, so it refuses by its key.
        Some(PRIOR_WS_MODE) => f.push(refuse(
            PRIOR_WS_KEY,
            "Startup Mode = Prior WS (per-cell water surface from a prior run)",
            "P5",
        )),
        Some(m) => f.push(refuse(
            "ic.startup_mode",
            format!("Startup Mode = {m}"),
            if m.contains("Restart") { "P5" } else { "P1" },
        )),
        None => f.push(refuse(
            "ic.startup_mode_missing",
            "Initial Conditions has no 'Startup Mode'",
            "unknown",
        )),
    }

    // Initial Conditions members beyond the Startup Mode attribute: the engine applies none of the
    // per-cell values and reads no member it does not know, so either one is refused by key.
    let mut members = initial_conditions_members(h)?;
    members.levels_admitted = admit.ic_point_levels;
    if let Some(detail) = members.shared_refusal() {
        f.push(refuse(INITIAL_CONDITIONS_KEY, detail, "P5"));
    }

    sidecar_only_inputs(b, &mut f)?;

    let mut omitted_outputs = crate::omitted_outputs::detect(b);
    if two_d_geometry {
        crate::omitted_outputs::add_reference_outputs(&mut omitted_outputs, b);
    }
    let mut unqualified_features_used = Vec::new();
    // No grade covers a plan solved as another release than the one that wrote it.
    if b.summary.ruleset_requested {
        unqualified_features_used.push(NAMED_RULESET_KEY);
    }
    // No grade covers a plan solved with another plan's `.x##` execution sidecar.
    if let Some(sibling) = &b.summary.sibling_execution_sidecar {
        let file = b
            .summary
            .execution_sidecar
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        f.push(ok(
            SIBLING_EXECUTION_SIDECAR_KEY,
            format!(
                "execution sidecar {file} (short ID {:?}) reused for plan short ID {:?} via \
                 --x-from-sibling-plan after geometry and schematic validation (unqualified)",
                sibling.sidecar_short_id, sibling.plan_short_id,
            ),
        ));
        unqualified_features_used.push(SIBLING_EXECUTION_SIDECAR_KEY);
    }
    let supported = f.iter().all(|x| matches!(x.support, Support::Supported));
    Ok(CapabilityReport {
        schema: "fast-unsteady-capabilities/v1",
        verdict: if supported { "supported" } else { "refused" },
        ruleset: b.summary.ruleset,
        unqualified_features_used,
        sibling_execution_sidecar: b.summary.sibling_execution_sidecar.clone(),
        features: f,
        omitted_outputs,
    })
}

/// Marks a plan solved under rules named with `--ruleset` that are not those of its own release.
pub const NAMED_RULESET_KEY: &str = "ruleset.named";

/// Marks a plan opened with `--x-from-sibling-plan` using an `.x##` execution sidecar written by
/// a sibling plan on the same geometry.
pub const SIBLING_EXECUTION_SIDECAR_KEY: &str = "execution_sidecar.sibling_plan";

/// Refusal key for a cross section `Minor Loss` the engine does not apply.
pub const XS_MINOR_LOSS_KEY: &str = "geometry.xs_minor_loss";
const XS_ATTRIBUTES: &str = "Geometry/Cross Sections/Attributes";

/// Indices of the cross sections whose `Minor Loss` is set and not zero. HEC-RAS stores NaN for a
/// cross section with no minor loss entered; an entered zero adds nothing.
fn nonzero_minor_losses(values: &[f32]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan() && **v != 0.0)
        .map(|(i, _)| i)
        .collect()
}

/// The refusal detail when any cross section carries a non-zero `Minor Loss`, which no engine
/// applies (the 1D finite-difference and finite-volume assemblies and the coupled routes read only
/// the contraction and expansion coefficients). `None` when the column is absent, NaN or zero.
///
/// Implementing minor loss is a separate item; until then the plan is refused rather than solved
/// without the loss.
pub fn xs_minor_loss_refusal(h: &H5) -> Result<Option<String>> {
    if !h.has_compound_member(XS_ATTRIBUTES, "Minor Loss")? {
        return Ok(None);
    }
    let values = h.compound_f32(XS_ATTRIBUTES, "Minor Loss")?;
    let hits = nonzero_minor_losses(&values);
    let Some(&first) = hits.first() else {
        return Ok(None);
    };
    let largest = hits
        .iter()
        .map(|&i| values[i])
        .fold(0.0_f32, |a, v| if v.abs() > a.abs() { v } else { a });
    let station = h
        .compound_strings(XS_ATTRIBUTES, &["RS"])
        .ok()
        .and_then(|rows| rows.get(first).and_then(|row| row.first().cloned()))
        .filter(|rs| !rs.is_empty())
        .map_or_else(|| format!("row {first}"), |rs| format!("RS {rs}"));
    Ok(Some(format!(
        "{} of {} cross section(s) carry a non-zero Minor Loss (largest {largest}; first at {station}); the engine does not apply cross section minor loss",
        hits.len(),
        values.len()
    )))
}

/// Refusal key for `Initial Conditions` content the engine does not apply or does not know.
pub const INITIAL_CONDITIONS_KEY: &str = "ic.2d_initial_conditions";
const INITIAL_CONDITIONS: &str = "Event Conditions/Unsteady/Initial Conditions";
/// The group HEC-RAS writes for per-cell 2D initial water surface (one float dataset per area,
/// NaN where no value is set).
const IC_AREAS_GROUP: &str = "2D Flow Areas";
const IC_STORAGE_AREA_DATASETS: [&str; 3] = [
    "Storage Area Elevations",
    "Storage Area Fixed",
    "Storage Area Names",
];
const IC_POINT_DATASETS: [&str; 2] = ["IC Point Elevations", "IC Point Names"];
/// Refusal key of `Startup Mode = Prior WS` outside a route that applies it.
pub const PRIOR_WS_KEY: &str = "ic.prior_ws";
/// The `Startup Mode` of a prior-run water surface.
pub const PRIOR_WS_MODE: &str = "Prior WS";
/// Members of `Initial Conditions/2D Flow Areas/<area>` in the prior water-surface form.
pub const PRIOR_WS_DATASETS: [&str; 2] = ["Face Velocity", "Water Surface"];

/// What `Event Conditions/Unsteady/Initial Conditions` holds beyond its attributes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InitialConditionsMembers {
    /// `2D Flow Areas/<area>` datasets with at least one finite value: area, finite values, cells.
    pub finite_cells: Vec<(String, usize, usize)>,
    /// `2D Flow Areas/<area>` datasets that could not be read as floats.
    pub unreadable_areas: Vec<String>,
    /// Members no reader knows (anything but the storage-area triple, the IC point pair and the
    /// `2D Flow Areas` group).
    pub unknown: Vec<String>,
    /// A `2D Flow Areas` group is present, whatever its values.
    pub area_group: bool,
    /// `IC Point Elevations` or `IC Point Names` is present.
    pub ic_points: bool,
    /// The caller opted in to applying IC point levels ([`Admissions::ic_point_levels`]).
    pub levels_admitted: bool,
    /// `2D Flow Areas/<area>` groups holding exactly [`PRIOR_WS_DATASETS`]: the prior-run water
    /// surface a `Prior WS` startup applies.
    pub prior_areas: Vec<String>,
}

/// Stored beside the point datasets in 7.x plan files. A nonzero value is refused (assumption: it
/// changes the warm-up, which no route implements).
pub const IC_POINT_FIXED: &str = "IC Point Fixed";

impl InitialConditionsMembers {
    /// Sorts the member names of `Initial Conditions` into known and unknown ones.
    pub fn classify(groups: &[String], datasets: &[String]) -> Self {
        let mut m = Self::default();
        for g in groups {
            if g == IC_AREAS_GROUP {
                m.area_group = true;
            } else {
                m.unknown.push(g.clone());
            }
        }
        for d in datasets {
            if IC_POINT_DATASETS.contains(&d.as_str()) {
                m.ic_points = true;
            } else if !IC_STORAGE_AREA_DATASETS.contains(&d.as_str()) {
                m.unknown.push(d.clone());
            }
        }
        m
    }

    /// The prior water-surface form: the `2D Flow Areas` group holds only per-area groups of
    /// [`PRIOR_WS_DATASETS`] (whether a route applies them is the route's decision).
    pub fn prior_form(&self) -> bool {
        self.area_group
            && !self.prior_areas.is_empty()
            && self.finite_cells.is_empty()
            && self.unreadable_areas.is_empty()
    }

    /// The admitted IC point form: the caller opted in, and the plan holds both the point
    /// datasets and the per-cell group.
    pub fn point_levels(&self) -> bool {
        self.levels_admitted && self.ic_points && self.area_group
    }

    /// The refusal every route shares: per-cell values the engine never applies, or a member no
    /// reader knows. An all-NaN `2D Flow Areas` group, the storage-area triple and the IC point
    /// pair are not refused here (see [`Self::two_d_refusal`]).
    pub fn shared_refusal(&self) -> Option<String> {
        let mut parts = Vec::new();
        // With admitted IC points the per-cell values are the points' flooded regions.
        let point_levels = self.point_levels();
        for (area, finite, cells) in self.finite_cells.iter().filter(|_| !point_levels) {
            parts.push(format!(
                "Initial Conditions/{IC_AREAS_GROUP}/{area}: {finite} finite per-cell initial WSE of {cells} cells (prior water surface or per-cell initial conditions); no route applies them"
            ));
        }
        for area in &self.unreadable_areas {
            parts.push(format!(
                "Initial Conditions/{IC_AREAS_GROUP}/{area}: per-cell dataset is not readable as floats"
            ));
        }
        let unknown: Vec<&str> = self
            .unknown
            .iter()
            .map(String::as_str)
            .filter(|&name| !(point_levels && name == IC_POINT_FIXED))
            .collect();
        if !unknown.is_empty() {
            parts.push(format!(
                "unrecognised Initial Conditions member(s): {}",
                unknown.join(", ")
            ));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// What the 2D model read refuses beyond [`Self::shared_refusal`]: any `2D Flow Areas` group
    /// (even all NaN) and the IC point datasets. The 1D routes read the IC points and ignore an
    /// all-NaN group, so these are refused on 2D plans only.
    pub fn two_d_refusal(&self) -> Option<String> {
        if self.point_levels() {
            return None;
        }
        let mut parts = Vec::new();
        if self.area_group && !self.prior_form() {
            parts.push(format!(
                "Initial Conditions/{IC_AREAS_GROUP} is present (every value NaN); the 2D routes require computed initial conditions without per-cell data"
            ));
        }
        if self.ic_points {
            parts.push(
                "Initial Conditions holds IC Point datasets; the 2D routes require computed initial conditions without point data"
                    .to_owned(),
            );
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

/// Reads the members of `Initial Conditions` and counts the finite per-cell values.
pub fn initial_conditions_members(h: &H5) -> Result<InitialConditionsMembers> {
    if !h.exists(INITIAL_CONDITIONS)? {
        return Ok(InitialConditionsMembers::default());
    }
    let (groups, datasets) = h.members(INITIAL_CONDITIONS)?;
    let mut m = InitialConditionsMembers::classify(&groups, &datasets);
    if m.area_group {
        let path = format!("{INITIAL_CONDITIONS}/{IC_AREAS_GROUP}");
        let (sub_groups, areas) = h.members(&path)?;
        for g in sub_groups {
            let (inner_groups, mut sets) = h.members(&format!("{path}/{g}"))?;
            sets.sort();
            if inner_groups.is_empty() && sets.iter().map(String::as_str).eq(PRIOR_WS_DATASETS) {
                m.prior_areas.push(g);
            } else {
                m.unknown.push(format!("{IC_AREAS_GROUP}/{g}"));
            }
        }
        for area in areas {
            let dataset = format!("{path}/{area}");
            let counts = h
                .f32_array(&dataset)
                .map(|(_, v)| (v.iter().filter(|x| x.is_finite()).count(), v.len()))
                .or_else(|_| {
                    h.f64_array(&dataset)
                        .map(|(_, v)| (v.iter().filter(|x| x.is_finite()).count(), v.len()))
                });
            match counts {
                Ok((finite, cells)) if finite > 0 => m.finite_cells.push((area, finite, cells)),
                Ok(_) => {}
                Err(_) => m.unreadable_areas.push(area),
            }
        }
    }
    Ok(m)
}

#[cfg(test)]
mod prior_form_tests {
    use super::InitialConditionsMembers;

    #[test]
    fn prior_water_surface_groups_are_known_and_left_to_the_route() {
        let prior = InitialConditionsMembers {
            area_group: true,
            prior_areas: vec!["Perimeter 1".into()],
            ..Default::default()
        };
        assert!(prior.prior_form());
        assert_eq!(prior.shared_refusal(), None);
        assert_eq!(prior.two_d_refusal(), None);
        // Beside finite per-cell values, or without the group, it is not the prior form.
        let mixed = InitialConditionsMembers {
            finite_cells: vec![("Perimeter 1".into(), 3, 4)],
            ..prior.clone()
        };
        assert!(!mixed.prior_form());
        assert!(mixed.shared_refusal().is_some());
        let empty = InitialConditionsMembers {
            area_group: true,
            ..Default::default()
        };
        assert!(!empty.prior_form());
        assert!(empty.two_d_refusal().is_some());
    }
}

/// Numbers held by a plan-parameter attribute, whether it is a scalar or a per-area array.
fn attribute_numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Float(v) => vec![*v],
        Value::Floats(v) => v.clone(),
        Value::Int(v) => vec![*v as f64],
        Value::Ints(v) => v.iter().map(|&i| i as f64).collect(),
        _ => Vec::new(),
    }
}

/// The `plan.theta` and `plan.theta_warmup` features of one plan's `Plan Parameters`.
///
/// Finite volume keeps refusing a `1D Theta` other than 1 (P3) and refuses a `1D Theta Warmup`
/// other than 1, which the finite-volume solver does not read. Every other plan gets the
/// finite-difference verdicts of [`crate::theta`], the ones the finite-difference model read
/// applies, so `capabilities` refuses exactly what that read refuses. The warm-up verdict also
/// takes `1D Theta` and `1D-2D Number of Warmup Steps` (a multi-step warm-up beside 2D areas needs
/// the two thetas equal; `one_d_only` is a geometry without `2D Flow Areas`). A missing step count
/// counts as no warm-up steps and a missing `1D Theta` as the default 1; the model read refuses a
/// plan without them as an invalid bundle.
pub fn theta_features(
    pp: &BTreeMap<String, Value>,
    finite_volume: bool,
    one_d_only: bool,
) -> Vec<Feature> {
    use crate::theta::{THETA_KEY, THETA_WARMUP_KEY, UNMEASURED_PHASE, fd_theta, fd_theta_warmup};
    let theta = pp.get("1D Theta").and_then(Value::as_f64);
    let warmup = pp.get("1D Theta Warmup").and_then(Value::as_f64);
    let warmup_steps = pp
        .get("1D-2D Number of Warmup Steps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let mut f = Vec::new();
    if finite_volume {
        if let Some(theta) = theta
            && theta != 1.0
        {
            f.push(refuse(
                THETA_KEY,
                format!("1D Theta = {theta} (non-default)"),
                "P3",
            ));
        }
        if let Some(warmup) = warmup
            && warmup != 1.0
        {
            f.push(refuse(
                THETA_WARMUP_KEY,
                format!("1D Theta Warmup = {warmup}: not read by the finite-volume solver"),
                "P3",
            ));
        }
        return f;
    }
    let mut push = |key: &str, verdict: std::result::Result<Option<String>, String>| match verdict {
        Ok(None) => {}
        Ok(Some(detail)) => f.push(ok(key, detail)),
        Err(detail) => f.push(refuse(key, detail, UNMEASURED_PHASE)),
    };
    if let Some(theta) = theta {
        push(THETA_KEY, fd_theta(theta));
    }
    if let Some(warmup) = warmup {
        push(
            THETA_WARMUP_KEY,
            fd_theta_warmup(warmup, theta.unwrap_or(1.0), warmup_steps, one_d_only),
        );
    }
    f
}

/// Plan Parameters the solve never reads.
///
/// Q-006 audit (I6-20261209). Each key here is absent from every `fast-unsteady-*` reader, and
/// each carries one value in all 654 distinct plan configurations of the retained corpus. That
/// value is the HEC-RAS default, so a different value is a request for behaviour the solve
/// cannot honour. Refusing it keeps every corpus plan admitted and stops a changed setting from
/// being dropped without a word.
#[cfg(test)]
pub(crate) fn unread_plan_key_refusals(pp: &BTreeMap<String, Value>) -> Vec<Feature> {
    unread_plan_key_refusals_with(pp, false)
}

/// [`unread_plan_key_refusals`]; with `limits_inert` (a 1D finite-difference plan without 2D
/// flow areas) a changed `1D-2D Maximum Number of Time Slices` or `1D-2D Minimum Time Step for
/// Slicing(hours)` is admitted. HEC-RAS 7.0.2 wrote bitwise the same result with 5, 20 and 50
/// slices and with a 0.005 or 0.01 hour minimum on derived 3ReachUnsteady p02 fixtures, with
/// critical-boundary slicing (up to 28 slices a step) and without it; neither caps the
/// critical-boundary slice count.
pub(crate) fn unread_plan_key_refusals_with(
    pp: &BTreeMap<String, Value>,
    limits_inert: bool,
) -> Vec<Feature> {
    let mut f = Vec::new();

    let mut slicing = Vec::new();
    let mut inert = Vec::new();
    if let Some(n) = pp
        .get("1D-2D Maximum Number of Time Slices")
        .and_then(Value::as_f64)
        && n != 20.0
    {
        inert.push(format!("1D-2D Maximum Number of Time Slices = {n}"));
    }
    if let Some(h) = pp
        .get("1D-2D Minimum Time Step for Slicing(hours)")
        .and_then(Value::as_f64)
        && h != 0.0
    {
        inert.push(format!("1D-2D Minimum Time Step for Slicing(hours) = {h}"));
    }
    if !limits_inert {
        slicing.append(&mut inert);
    }
    if pp.get("HDF Write Time Slices").and_then(Value::as_text) == Some("True") {
        slicing.push("HDF Write Time Slices = True".to_owned());
    }
    if !slicing.is_empty() {
        f.push(refuse("plan.time_slicing", slicing.join("; "), "unknown"));
    } else if !inert.is_empty() {
        f.push(ok(
            "plan.time_slicing",
            format!(
                "{}: no effect on a 1D finite-difference plan (HEC-RAS 7.0.2 measured)",
                inert.join("; ")
            ),
        ));
    }

    // The WS max, RMS and stalling tolerances are read only by the advanced convergence test:
    // with "2D Advanced Convergence" off (or absent) HEC-RAS 7.0.2 writes the same result
    // whatever they hold (bitwise on a derived 2D fixture), so only an enabled test refuses them.
    let advanced_on = pp.get("2D Advanced Convergence").is_some_and(|value| {
        let flags = attribute_numbers(value);
        flags.is_empty() || flags.iter().any(|&flag| flag != 0.0)
    });
    let tolerance_keys: &[&str] = if advanced_on {
        &[
            "2D WS Max Tolerance",
            "2D WS RMS Tolerance",
            "2D WS Stalling Tolerance",
        ]
    } else {
        &[]
    };
    for &key in tolerance_keys {
        let set: Vec<f64> = pp
            .get(key)
            .map(attribute_numbers)
            .unwrap_or_default()
            .into_iter()
            .filter(|v| *v != 0.0)
            .collect();
        if !set.is_empty() {
            f.push(refuse(
                "plan.2d_ws_convergence_tolerance",
                format!("{key} = {set:?} (the solve applies only the 2D Water Surface Tolerance)"),
                "unknown",
            ));
        }
    }

    if let Some(method) = pp
        .get("Friction Slope Average Method (BR)")
        .and_then(Value::as_text)
        && method != "Average Conveyance"
    {
        f.push(refuse(
            "plan.friction_slope_method_br",
            format!("Friction Slope Average Method (BR) = {method}"),
            "unknown",
        ));
    }
    f
}

/// Boundary-sidecar (`.b##`) sections the solve never reads. Each section holds one value in all
/// 169 distinct sidecars of the retained corpus (the HEC-RAS default); a different value is
/// refused rather than dropped.
pub(crate) fn unread_sidecar_refusals(text: &str) -> Vec<Feature> {
    // (section header, refusal key, the section's default value)
    const SECTIONS: [(&str, &str, &[&str]); 4] = [
        ("Time Slicing Parameters", "plan.time_slicing", &["F"]),
        ("Old River Diversions", "bc.old_river_diversion", &["F"]),
        (
            "Ground Water Interflows",
            "bc.ground_water_interflow",
            &["0"],
        ),
        (
            "Stage and Flow Boundary and Ungaged Areas",
            "bc.stage_flow_ungaged",
            &["0", "0"],
        ),
    ];
    let lines: Vec<&str> = text.lines().collect();
    let mut f = Vec::new();
    for (header, key, default) in SECTIONS {
        for (i, line) in lines.iter().enumerate() {
            if line.trim() != header {
                continue;
            }
            let value: Vec<&str> = lines
                .get(i + 1)
                .map(|l| l.split_whitespace().collect())
                .unwrap_or_default();
            if value != default {
                f.push(refuse(
                    key,
                    format!("boundary sidecar '{header}' = {}", value.join(" ")),
                    "unknown",
                ));
            }
        }
    }
    f
}

const GATE_DECAY_EXPONENT: &str = "1D-2D Gate Flow Submergence Decay Exponent";
const WEIR_DECAY_EXPONENT: &str = "1D-2D Weir Flow Submergence Decay Exponent";

/// The HEC-RAS default of both decay exponents, and the only value held by every corpus plan
/// that carries a structure the solve cannot honour a different value for.
const DEFAULT_DECAY_EXPONENT: f64 = 1.0;

/// A non-default value of a decay-exponent plan parameter, when the plan sets one.
pub(crate) fn changed_decay_exponent(pp: &BTreeMap<String, Value>, key: &str) -> Option<f64> {
    pp.get(key)
        .map(attribute_numbers)
        .unwrap_or_default()
        .into_iter()
        .find(|v| *v != DEFAULT_DECAY_EXPONENT)
}

/// Leaves out the structures whose exponents the 6.6 river solver takes into account: it applies
/// both on inline structures, and a connection with culverts takes its whole flow from the rating
/// table HEC-RAS built with them.
fn skip_applied_exponents(types: &mut [String], gate_groups: &mut [f64], culverts: &[f64]) {
    for ((kind, gates), &culverts) in types.iter_mut().zip(gate_groups).zip(culverts) {
        if kind == "Inline" {
            *gates = 0.0;
        } else if kind == "Connection" && culverts > 0.0 && *gates == 0.0 {
            kind.clear();
        }
    }
}

/// The 1D-2D submergence decay exponents (Q-007, I7-20261209).
///
/// - Gate flow: no `fast-unsteady-*` reader consumes `1D-2D Gate Flow Submergence Decay
///   Exponent`. In the 381 distinct pre-solve bundles of the retained corpus the value is 3.0 in
///   eight. The four admitted ones (Chippewa_2D p02) have no structures; the others are already
///   refused. Of the 123 bundles that carry a gate group, 122 hold the default exponent (76
///   admitted) and the one that does not (OrleansEx p02) is already refused. The 2D dispatcher
///   accepts the refusal when every gate runs only the free sluice law (the level-pool storage
///   connection, or a two-mesh connection without its crest-law switch): BaldEagle p18 and p19
///   with the gate exponent at 3 are bitwise identical to their default HEC-RAS 7.0.2 runs.
/// - Weir flow: HEC-RAS 7.0.2 applies `1D-2D Weir Flow Submergence Decay Exponent` to
///   `Connection` crests and breach openings too. BaldEagle p18 (2D to 2D) and p19 (storage
///   area to 2D) run with it at 3 part from their default runs once the crest or breach
///   submergence factor falls below 1, while the gate exponent at 3 leaves both bitwise
///   unchanged. The direct-coupled lateral weir, the lateral weir into a diffusion-wave area,
///   the same-mesh weir, the two-mesh crest and the level-pool breach opening read it; the refusal stays, and the 2D dispatcher admits it
///   under its opt-in. Every corpus plan with a `Connection` and a value of 3.0 is already
///   refused; all 44 admitted plans with a `Connection` carry the default.
///
/// `gate_groups` is the `Gate Groups` count and `types` the `Type` of each structure row.
pub(crate) fn decay_exponent_refusals(
    pp: &BTreeMap<String, Value>,
    gate_groups: &[f64],
    types: &[String],
) -> Vec<Feature> {
    let mut f = Vec::new();
    if let Some(value) = changed_decay_exponent(pp, GATE_DECAY_EXPONENT)
        && gate_groups.iter().any(|&g| g > 0.0)
    {
        f.push(refuse(
            "plan.gate_submergence_decay_exponent",
            format!(
                "{GATE_DECAY_EXPONENT} = {value} with {} gate group(s); the solve applies the default {DEFAULT_DECAY_EXPONENT}",
                gate_groups.iter().filter(|&&g| g > 0.0).count()
            ),
            "unknown",
        ));
    }
    if let Some(value) = changed_decay_exponent(pp, WEIR_DECAY_EXPONENT) {
        let connections = types.iter().filter(|t| t.as_str() == "Connection").count();
        if connections > 0 {
            f.push(refuse(
                "plan.weir_submergence_decay_exponent",
                format!(
                    "{WEIR_DECAY_EXPONENT} = {value} with {connections} connection structure(s); not every connection weir law reads it"
                ),
                "unknown",
            ));
        }
    }
    f
}

/// `.b##` Extra Commands the solve has measured: `SOFT_LINK` is carried by every admitted
/// Chippewa_2D p02 sidecar, whose standalone 2D restart window is L1 (82 of 82 datasets).
const QUALIFIED_EXTRA_COMMANDS: &[&str] = &["SOFT_LINK"];

/// The 1D-to-2D velocity command. HEC-RAS 7.0.2 results of BaldEagleDamBrk p15 (a 1D reach
/// joined to a diffusion-wave 2D area by a direct interface and a lateral structure) are
/// bitwise identical with and without it, with the breach on and off: the diffusion-wave 2D
/// equations carry no momentum for a 1D velocity to enter. It is admitted as a no-op on HEC-RAS
/// 7.0 plans whose every 2D area runs diffusion wave, and refused otherwise.
const DW_NO_OP_EXTRA_COMMAND: &str = "1D_Q2D_VEL";

/// Whether every 2D area of the plan runs the diffusion-wave equations (true without 2D areas).
fn every_area_diffusion_wave(pp: &BTreeMap<String, Value>) -> bool {
    const DW: &str = "Diffusion Wave";
    match pp.get("2D Equation Set") {
        None => true,
        Some(Value::Text(set)) => set == DW,
        Some(Value::Texts(sets)) => sets.iter().all(|set| set == DW),
        Some(_) => false,
    }
}

/// Extra Commands of the boundary sidecar (`Extra Commands`, a count, then one command per
/// line). No `fast-unsteady-*` reader consumes them, so a command outside
/// [`QUALIFIED_EXTRA_COMMANDS`] is refused rather than dropped, except
/// [`DW_NO_OP_EXTRA_COMMAND`] when `diffusion_wave_70` (HEC-RAS 7.0 ruleset, every 2D area on
/// diffusion wave). In the 381 distinct corpus sidecars the count is 0 in 369, absent in six
/// and 1 in six: `SOFT_LINK` in five (Chippewa_2D p02) and `1D_Q2D_VEL` in one
/// (BaldEagleDamBrk p15).
pub(crate) fn extra_command_refusals(text: &str, diffusion_wave_70: bool) -> Vec<Feature> {
    let lines: Vec<&str> = text.lines().collect();
    let mut f = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() != "Extra Commands" {
            continue;
        }
        let Some(count) = lines
            .get(i + 1)
            .and_then(|l| l.trim().parse::<usize>().ok())
        else {
            f.push(refuse(
                "plan.extra_commands",
                "boundary sidecar 'Extra Commands' has no readable command count",
                "unknown",
            ));
            continue;
        };
        let commands: Vec<&str> = lines
            .iter()
            .skip(i + 2)
            .take(count)
            .map(|l| l.trim())
            .collect();
        let unqualified: Vec<&str> = if commands.len() < count {
            vec!["(truncated list)"]
        } else {
            commands
                .iter()
                .copied()
                .filter(|c| !QUALIFIED_EXTRA_COMMANDS.contains(c))
                .filter(|&c| !(diffusion_wave_70 && c == DW_NO_OP_EXTRA_COMMAND))
                .collect()
        };
        if !unqualified.is_empty() {
            f.push(refuse(
                "plan.extra_commands",
                format!(
                    "boundary sidecar Extra Commands: {}",
                    unqualified.join(", ")
                ),
                "unknown",
            ));
        }
    }
    f
}

/// Plan inputs the solver does not model and the plan HDF alone does not reveal: the
/// calibration and plan-level roughness factors in the boundary sidecar, and forced-stage
/// internal boundaries. Each is refused rather than solved as an ordinary run.
fn sidecar_only_inputs(b: &Bundle, f: &mut Vec<Feature>) -> Result<()> {
    match crate::boundary_plan::read(&b.summary.boundary_sidecar.path) {
        Ok(plan) => f.extend(boundary_plan_refusals(&plan)),
        Err(e) => f.push(refuse("input.boundary_sidecar_unreadable", e, "unknown")),
    }
    f.extend(forced_stage_refusal(&b.h5)?);
    Ok(())
}

fn boundary_plan_refusals(plan: &BoundaryPlan) -> Vec<Feature> {
    let mut found = Vec::new();
    if let Some(c) = &plan.calibration {
        let iterations = c.max_iterations.map_or_else(
            || "controller parameters not read".to_owned(),
            |n| format!("up to {n} iterations"),
        );
        found.push(refuse(
            "plan.auto_calibration",
            format!(
                "the boundary sidecar carries a Manning's n calibration ({iterations}, {} region row(s), {} observed stage series); the engine would solve one uncalibrated run",
                c.regions, c.observed_series
            ),
            "unknown",
        ));
    }
    match &plan.roughness {
        Roughness::Absent => {}
        Roughness::Tables {
            tables,
            seasonal_tables,
        } => {
            if let (Some((changed, total)), Some((low, high))) =
                (plan.non_identity_tables(), plan.factor_range())
                && changed > 0
            {
                found.push(refuse(
                    "plan.flow_roughness_factors",
                    format!(
                        "{changed} of {total} plan-level flow-roughness tables carry factors other than 1 (range {low} to {high}); the engine does not apply them"
                    ),
                    "unknown",
                ));
            }
            if *seasonal_tables > 0 {
                found.push(refuse(
                    "plan.flow_roughness_factors",
                    format!(
                        "{seasonal_tables} seasonal roughness table(s) declared beside {} flow table(s); their layout is not modelled",
                        tables.len()
                    ),
                    "unknown",
                ));
            }
        }
        Roughness::Unreadable(why) => found.push(refuse(
            "plan.flow_roughness_factors",
            format!("the roughness-factor block does not match the observed layout: {why}"),
            "unknown",
        )),
    }
    found
}

/// Internal boundaries of class `UF` (`IBCTYP` 10). The solver has no model for them, and the
/// preprocessor adds nodes for them that its network reader does not expect.
fn forced_stage_refusal(h: &H5) -> Result<Option<Feature>> {
    const IBC_TYPES: &str = "Geometry/GeomPreprocess/IBC_CON/IBCTYP";
    if !h.exists(IBC_TYPES)? {
        return Ok(None);
    }
    let forced = h
        .i32_array(IBC_TYPES)?
        .1
        .iter()
        .filter(|&&k| k == 10)
        .count();
    Ok((forced > 0).then(|| {
        refuse(
            "bc.forced_stage_internal",
            format!("{forced} internal boundary(ies) of class IBCTYP 10 (UF, forced stage)"),
            "unknown",
        )
    }))
}

fn has_centerline_inline_gate(h: &H5) -> Result<bool> {
    const GATES: &str = "Geometry/Structures/Gate Groups/Attributes";
    let Some(dataset) = h.dataset(GATES)? else {
        return Ok(false);
    };
    let datatype = dataset.raw_datatype().map_err(|err| err.to_string())?;
    if !crate::hdf::compound_members(&datatype)?
        .iter()
        .any(|member| member.name == "Head Reference")
    {
        return Ok(false);
    }
    let references = h.compound_number(GATES, "Head Reference")?;
    if !references.contains(&1.0) {
        return Ok(false);
    }
    let owners = h.compound_number(GATES, "Structure ID")?;
    let structures = h.compound_strings("Geometry/Structures/Attributes", &["Type"])?;
    Ok(structures.iter().enumerate().any(|(index, structure)| {
        structure[0] == "Inline"
            && owners
                .iter()
                .zip(&references)
                .any(|(&owner, &reference)| owner == index as f64 && reference == 1.0)
    }))
}

fn inline_and_river_crossings(h: &crate::hdf::H5, count: u64) -> Result<bool> {
    let path = "Geometry/GeomPreprocess/IBC_CON/IBCTYP";
    if count < 2 || !h.exists(path)? {
        return Ok(false);
    }
    let types = h.i32_array(path)?.1;
    Ok(types.len() as u64 == count
        && types.contains(&2)
        && types.contains(&5)
        && types.iter().all(|&kind| matches!(kind, 2 | 5)))
}

#[cfg(test)]
mod tests {
    use super::{
        Admissions, AuthoringFacts, CURVE_NUMBER_VARIABLES, ENCROACHMENT_PLAN_GROUP,
        ENCROACHMENT_PLAN_KEY, ENCROACHMENT_TABLE_KEY, ENCROACHMENT_TABLE_MARKER, GEOMETRY_PLANNED,
        IC_POINT_FIXED, IC_POINTS, INEFFECTIVE_AREAS, InitialConditionsMembers, MESH_AUTHORING,
        MESH_AUTHORING_GROUPS, MESH_AUTHORING_UNBUILT, OVERRIDE_REGION_DATASETS, REFERENCE_OUTPUT,
        SAME_MESH_CONNECTION_LINES, Support, admitted_group, authoring_feature,
        boundary_plan_refusals, calibration_region_refusal, compiled_infiltration_overrides,
        decay_exponent_refusals, encroachment_features, encroachment_features_with,
        extra_command_refusals, infiltration_overrides, is_encroachment_key, nonzero_minor_losses,
        pump_rule_refusal, pump_rules_admissible, theta_features, unread_plan_key_refusals,
        unread_plan_key_refusals_with, unread_sidecar_refusals,
    };
    use crate::boundary_plan::parse;
    use crate::hdf::{H5, Value};
    use crate::pump_rules::PumpRules;
    use crate::ruleset::RuleSet;
    use fast_unsteady_h5::build::{
        attr_str, compound_strings_dataset, f32_dataset, string_dataset,
    };
    use fast_unsteady_h5::{File, write_new};
    use std::collections::BTreeMap;

    #[test]
    fn pump_station_rules_are_refused_with_their_operations_named() {
        let rules = PumpRules {
            sets: 1,
            operations: vec![
                "Station.Pump Flow Maximum".into(),
                "Turn Pump On".into(),
                "Turn Pump On".into(),
                "Turn Pump On".into(),
            ],
        };
        let feature = pump_rule_refusal(&rules).expect("pump rules must refuse");
        assert_eq!(feature.key, "bc.operation_rules");
        assert!(
            feature
                .detail
                .starts_with("4 pump-station operation(s) in 1 rule set(s)"),
            "{}",
            feature.detail
        );
        assert!(
            feature.detail.contains("Turn Pump On x3"),
            "{}",
            feature.detail
        );
        assert_eq!(
            feature.support,
            Support::Refused {
                planned: "P2".into()
            }
        );
    }

    #[test]
    fn a_plan_without_pump_rules_is_not_refused_for_them() {
        assert!(pump_rule_refusal(&PumpRules::default()).is_none());
        let structure_rules_only = PumpRules {
            sets: 2,
            operations: Vec::new(),
        };
        assert!(pump_rule_refusal(&structure_rules_only).is_none());
    }

    #[test]
    fn pump_rules_admit_only_the_operations_the_engine_applies() {
        let rules = |operations: &[&str]| PumpRules {
            sets: 1,
            operations: operations.iter().map(|&s| s.into()).collect(),
        };
        assert!(pump_rules_admissible(&rules(&[
            "Turn Pump On",
            "Turn Pump Off",
            "WSEL On",
            "Station.Pump Flow Maximum",
        ])));
        assert!(!pump_rules_admissible(&rules(&[])));
        assert!(!pump_rules_admissible(&rules(&[
            "Turn Pump On",
            "Station.Pump Flow Minimum"
        ])));
    }

    /// Plan Parameters exactly as every retained corpus configuration carries them.
    fn default_plan_parameters() -> BTreeMap<String, Value> {
        BTreeMap::from([
            (
                "1D-2D Maximum Number of Time Slices".to_owned(),
                Value::Int(20),
            ),
            (
                "1D-2D Minimum Time Step for Slicing(hours)".to_owned(),
                Value::Float(0.0),
            ),
            (
                "HDF Write Time Slices".to_owned(),
                Value::Text("False".into()),
            ),
            (
                "2D WS Max Tolerance".to_owned(),
                Value::Floats(vec![0.0, 0.0]),
            ),
            ("2D WS RMS Tolerance".to_owned(), Value::Floats(vec![0.0])),
            (
                "2D WS Stalling Tolerance".to_owned(),
                Value::Floats(vec![0.0]),
            ),
            (
                "Friction Slope Average Method (BR)".to_owned(),
                Value::Text("Average Conveyance".into()),
            ),
        ])
    }

    fn keys(features: &[super::Feature]) -> Vec<&str> {
        features.iter().map(|f| f.key.as_str()).collect()
    }

    #[test]
    fn corpus_default_plan_parameters_stay_admitted() {
        assert!(unread_plan_key_refusals(&default_plan_parameters()).is_empty());
        // A plan HDF without these keys (older rule set) has nothing to refuse.
        assert!(unread_plan_key_refusals(&BTreeMap::new()).is_empty());
    }

    #[test]
    fn changed_unread_plan_parameters_are_typed_refusals() {
        let cases: [(&str, Value, &str); 6] = [
            (
                "1D-2D Maximum Number of Time Slices",
                Value::Int(5),
                "plan.time_slicing",
            ),
            (
                "1D-2D Minimum Time Step for Slicing(hours)",
                Value::Float(0.25),
                "plan.time_slicing",
            ),
            (
                "HDF Write Time Slices",
                Value::Text("True".into()),
                "plan.time_slicing",
            ),
            (
                "2D WS Max Tolerance",
                Value::Floats(vec![0.0, 0.05]),
                "plan.2d_ws_convergence_tolerance",
            ),
            (
                "2D WS Stalling Tolerance",
                Value::Floats(vec![0.001]),
                "plan.2d_ws_convergence_tolerance",
            ),
            (
                "Friction Slope Average Method (BR)",
                Value::Text("Harmonic Mean Friction Slope".into()),
                "plan.friction_slope_method_br",
            ),
        ];
        for (name, value, key) in cases {
            let mut pp = default_plan_parameters();
            // The WS tolerances are read only with the advanced convergence test on.
            pp.insert("2D Advanced Convergence".to_owned(), Value::Ints(vec![-1]));
            pp.insert(name.to_owned(), value);
            let features = unread_plan_key_refusals(&pp);
            assert_eq!(keys(&features), [key], "{name}");
            assert!(
                matches!(features[0].support, Support::Refused { .. }),
                "{name}"
            );
            assert!(
                features[0]
                    .detail
                    .contains(name.split(" (").next().unwrap()),
                "{name}"
            );
        }
    }

    #[test]
    fn ws_tolerances_are_admitted_while_advanced_convergence_is_off() {
        for advanced in [None, Some(Value::Ints(vec![0])), Some(Value::Int(0))] {
            let mut pp = default_plan_parameters();
            if let Some(flag) = advanced.clone() {
                pp.insert("2D Advanced Convergence".to_owned(), flag);
            }
            pp.insert("2D WS Max Tolerance".into(), Value::Floats(vec![0.15]));
            pp.insert("2D WS RMS Tolerance".into(), Value::Floats(vec![0.002]));
            pp.insert("2D WS Stalling Tolerance".into(), Value::Floats(vec![1.0]));
            assert!(unread_plan_key_refusals(&pp).is_empty(), "{advanced:?}");
        }
        // Any other flag, or one in an unknown form, keeps the refusal.
        for flag in [Value::Ints(vec![0, -1]), Value::Text("on".into())] {
            let mut pp = default_plan_parameters();
            pp.insert("2D Advanced Convergence".to_owned(), flag.clone());
            pp.insert("2D WS Max Tolerance".into(), Value::Floats(vec![0.15]));
            assert_eq!(
                keys(&unread_plan_key_refusals(&pp)),
                ["plan.2d_ws_convergence_tolerance"],
                "{flag:?}"
            );
        }
    }

    /// On a 1D finite-difference plan the slice limits are admitted; the HDF slice output is not.
    #[test]
    fn slice_limits_are_inert_on_a_1d_finite_difference_plan() {
        let mut pp = default_plan_parameters();
        pp.insert("1D-2D Maximum Number of Time Slices".into(), Value::Int(5));
        pp.insert(
            "1D-2D Minimum Time Step for Slicing(hours)".into(),
            Value::Float(0.01),
        );
        let features = unread_plan_key_refusals_with(&pp, true);
        assert_eq!(keys(&features), ["plan.time_slicing"]);
        assert_eq!(features[0].support, Support::Supported, "{features:?}");
        assert!(features[0].detail.contains("= 5"), "{}", features[0].detail);
        // Elsewhere they keep the refusal.
        let refused = unread_plan_key_refusals_with(&pp, false);
        assert!(matches!(refused[0].support, Support::Refused { .. }));
        // HDF slice output refuses on every route, and takes the limits with it.
        pp.insert("HDF Write Time Slices".into(), Value::Text("True".into()));
        let features = unread_plan_key_refusals_with(&pp, true);
        assert_eq!(keys(&features), ["plan.time_slicing"]);
        assert!(matches!(features[0].support, Support::Refused { .. }));
        assert!(
            !features[0].detail.contains("= 5"),
            "{}",
            features[0].detail
        );
        // Defaults report nothing.
        assert!(unread_plan_key_refusals_with(&default_plan_parameters(), true).is_empty());
    }

    #[test]
    fn several_changed_time_slicing_parameters_share_one_refusal() {
        let mut pp = default_plan_parameters();
        pp.insert("HDF Write Time Slices".into(), Value::Text("True".into()));
        pp.insert("1D-2D Maximum Number of Time Slices".into(), Value::Int(40));
        let features = unread_plan_key_refusals(&pp);
        assert_eq!(keys(&features), ["plan.time_slicing"]);
        assert!(features[0].detail.contains("= 40"));
        assert!(features[0].detail.contains("HDF Write Time Slices = True"));
    }

    const DEFAULT_SIDECAR: &str = "Time Slicing Parameters
       F
Old River Diversions
F
Ground Water Interflows
       0
Stage and Flow Boundary and Ungaged Areas
       0       0
";

    #[test]
    fn corpus_default_sidecar_sections_stay_admitted() {
        assert!(unread_sidecar_refusals(DEFAULT_SIDECAR).is_empty());
        assert!(unread_sidecar_refusals("").is_empty());
    }

    #[test]
    fn changed_sidecar_sections_are_typed_refusals() {
        for (from, to, key) in [
            (
                "Time Slicing Parameters\n       F",
                "Time Slicing Parameters\n       T",
                "plan.time_slicing",
            ),
            (
                "Old River Diversions\nF",
                "Old River Diversions\nT",
                "bc.old_river_diversion",
            ),
            (
                "Ground Water Interflows\n       0",
                "Ground Water Interflows\n       2",
                "bc.ground_water_interflow",
            ),
            (
                "Ungaged Areas\n       0       0",
                "Ungaged Areas\n       0       3",
                "bc.stage_flow_ungaged",
            ),
        ] {
            let text = DEFAULT_SIDECAR.replace(from, to);
            assert_ne!(
                text, DEFAULT_SIDECAR,
                "{key}: the section header was not found"
            );
            let features = unread_sidecar_refusals(&text);
            assert_eq!(keys(&features), [key]);
        }
    }

    fn facts(features: u64, two_d_geometry: bool, mesh_built: bool) -> AuthoringFacts {
        AuthoringFacts {
            features,
            two_d_geometry,
            mesh_built,
        }
    }

    #[test]
    fn mesh_authoring_groups_are_admitted_only_beside_a_built_mesh() {
        for group in MESH_AUTHORING_GROUPS {
            // A built mesh: the authoring inputs have no solver effect, whatever they hold.
            for features in [0, 1, 40] {
                let f = authoring_feature(group, &facts(features, true, true));
                assert_eq!(f.key, MESH_AUTHORING);
                assert_eq!(f.support, Support::Supported, "{group} with {features}");
                assert!(f.detail.contains(group), "{}", f.detail);
            }
            assert!(
                authoring_feature(group, &facts(0, true, true))
                    .detail
                    .contains("empty")
            );
            assert!(
                authoring_feature(group, &facts(3, true, true))
                    .detail
                    .contains("3 authored feature(s)")
            );
            // The mesh would have to be regenerated: a distinct refusal key that no route
            // converts to supported.
            let f = authoring_feature(group, &facts(2, true, false));
            assert_eq!(f.key, MESH_AUTHORING_UNBUILT);
            assert!(matches!(f.support, Support::Refused { .. }));
            // Without 2D flow areas the group means nothing; stay refused.
            let f = authoring_feature(group, &facts(2, false, false));
            assert_eq!(f.key, MESH_AUTHORING);
            assert!(matches!(f.support, Support::Refused { .. }));
        }
    }

    #[test]
    fn mesh_authoring_groups_have_no_planned_refusal_entry() {
        for group in MESH_AUTHORING_GROUPS {
            assert!(
                GEOMETRY_PLANNED.iter().all(|(name, _, _)| name != group),
                "{group} is classified by authoring_feature"
            );
        }
    }

    fn exponent_plan(gate: f64, weir: f64) -> BTreeMap<String, Value> {
        BTreeMap::from([
            (
                "1D-2D Gate Flow Submergence Decay Exponent".to_owned(),
                Value::Float(gate),
            ),
            (
                "1D-2D Weir Flow Submergence Decay Exponent".to_owned(),
                Value::Float(weir),
            ),
        ])
    }

    fn types(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[test]
    fn default_decay_exponents_stay_admitted_with_any_structures() {
        let pp = exponent_plan(1.0, 1.0);
        assert!(
            decay_exponent_refusals(&pp, &[3.0, 0.0], &types(&["Inline", "Connection"])).is_empty()
        );
        // An older plan HDF that does not carry the keys has nothing to refuse.
        assert!(
            decay_exponent_refusals(&BTreeMap::new(), &[1.0], &types(&["Connection"])).is_empty()
        );
    }

    #[test]
    fn corpus_plans_with_a_changed_exponent_and_no_affected_structure_stay_admitted() {
        // Chippewa_2D p02: both exponents 3.0, no structures.
        let pp = exponent_plan(3.0, 3.0);
        assert!(decay_exponent_refusals(&pp, &[], &[]).is_empty());
        // Muncie p03 and p04: weir exponent 3.0 with two lateral structures, no gates.
        let pp = exponent_plan(1.0, 3.0);
        assert!(
            decay_exponent_refusals(&pp, &[0.0, 0.0], &types(&["Lateral", "Lateral"])).is_empty()
        );
    }

    #[test]
    fn a_changed_gate_exponent_with_a_gate_group_is_a_typed_refusal() {
        let pp = exponent_plan(3.0, 1.0);
        let features = decay_exponent_refusals(&pp, &[0.0, 2.0], &types(&["Lateral", "Inline"]));
        assert_eq!(keys(&features), ["plan.gate_submergence_decay_exponent"]);
        assert!(matches!(features[0].support, Support::Refused { .. }));
        assert!(features[0].detail.contains("= 3 with 1 gate group"));
    }

    #[test]
    fn a_changed_weir_exponent_with_a_connection_is_a_typed_refusal() {
        let pp = exponent_plan(1.0, 3.0);
        let features =
            decay_exponent_refusals(&pp, &[0.0, 0.0], &types(&["Lateral", "Connection"]));
        assert_eq!(keys(&features), ["plan.weir_submergence_decay_exponent"]);
        assert!(features[0].detail.contains("1 connection structure"));
        // Both exponents changed on a gated connection: two refusals, one per key.
        let pp = exponent_plan(2.0, 3.0);
        let features = decay_exponent_refusals(&pp, &[1.0], &types(&["Connection"]));
        assert_eq!(
            keys(&features),
            [
                "plan.gate_submergence_decay_exponent",
                "plan.weir_submergence_decay_exponent"
            ]
        );
    }

    #[test]
    fn a_river_plan_of_6_6_keeps_only_the_structures_that_ignore_the_exponents() {
        let pp = exponent_plan(3.0, 3.0);
        let left = |kinds: &[&str], gates: &[f64], culverts: &[f64]| {
            let (mut kinds, mut gates) = (types(kinds), gates.to_vec());
            super::skip_applied_exponents(&mut kinds, &mut gates, culverts);
            keys(&decay_exponent_refusals(&pp, &gates, &kinds)).len()
        };
        assert_eq!(left(&["Inline", "Connection"], &[2.0, 0.0], &[0.0, 1.0]), 0);
        // A gated lateral, and a connection with a crest alone.
        assert_eq!(left(&["Lateral", "Connection"], &[1.0, 0.0], &[0.0; 2]), 2);
    }

    #[test]
    fn a_per_area_array_exponent_counts_when_any_element_changes() {
        let mut pp = exponent_plan(1.0, 1.0);
        pp.insert(
            "1D-2D Gate Flow Submergence Decay Exponent".to_owned(),
            Value::Floats(vec![1.0, 3.0]),
        );
        assert_eq!(
            keys(&decay_exponent_refusals(&pp, &[1.0], &types(&["Inline"]))),
            ["plan.gate_submergence_decay_exponent"]
        );
    }

    const EXTRA_COMMANDS_NONE: &str =
        "Rules (number of rule sets, number of lookbacks, number of tables)
       0       0       0
Extra Commands
       0
";

    #[test]
    fn corpus_extra_commands_stay_admitted() {
        for dw in [false, true] {
            assert!(extra_command_refusals(EXTRA_COMMANDS_NONE, dw).is_empty());
            assert!(extra_command_refusals("", dw).is_empty());
            // Chippewa_2D p02: the measured command, followed by the next card.
            let soft_link = "Extra Commands\n       1\nSOFT_LINK\n      10       0       1     .02     .02       0       0\n";
            assert!(extra_command_refusals(soft_link, dw).is_empty());
        }
    }

    #[test]
    fn unmeasured_extra_commands_are_typed_refusals() {
        // BaldEagleDamBrk p15 carries 1D_Q2D_VEL: a no-op only for diffusion-wave 2D areas.
        let text = "Extra Commands\n       1\n1D_Q2D_VEL\n";
        assert!(extra_command_refusals(text, true).is_empty());
        let features = extra_command_refusals(text, false);
        assert_eq!(keys(&features), ["plan.extra_commands"]);
        assert!(matches!(features[0].support, Support::Refused { .. }));
        assert!(features[0].detail.contains("1D_Q2D_VEL"));
        // A qualified command does not excuse an unqualified one beside it.
        let text = "Extra Commands\n       3\nSOFT_LINK\n1D_Q2D_VEL\nOTHER\n";
        let features = extra_command_refusals(text, true);
        assert_eq!(keys(&features), ["plan.extra_commands"]);
        assert!(features[0].detail.ends_with(": OTHER"));
    }

    #[test]
    fn the_velocity_command_is_a_no_op_only_on_diffusion_wave_areas() {
        use super::{BTreeMap, Value, every_area_diffusion_wave as all_dw};
        const DW: &str = "Diffusion Wave";
        let set = |sets: &[&str]| {
            BTreeMap::from([(
                "2D Equation Set".to_owned(),
                Value::Texts(sets.iter().map(|s| (*s).to_owned()).collect()),
            )])
        };
        assert!(all_dw(&BTreeMap::new()));
        assert!(all_dw(&set(&[DW])));
        assert!(all_dw(&set(&[DW, DW])));
        assert!(!all_dw(&set(&[DW, "SWE-ELM"])));
        assert!(!all_dw(&set(&["SWE-EM"])));
    }

    #[test]
    fn a_malformed_extra_commands_section_is_refused() {
        for text in [
            "Extra Commands\n",
            "Extra Commands\n  many\n",
            "Extra Commands\n       2\nSOFT_LINK\n",
        ] {
            assert_eq!(
                keys(&extra_command_refusals(text, true)),
                ["plan.extra_commands"]
            );
        }
    }

    /// A scratch HDF that is deleted after the reader is closed.
    struct Scratch {
        h5: Option<H5>,
        path: std::path::PathBuf,
    }

    impl std::ops::Deref for Scratch {
        type Target = H5;
        fn deref(&self) -> &H5 {
            self.h5.as_ref().expect("scratch HDF is open")
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            self.h5.take();
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// A tiny HDF holding the named empty groups and (optionally) the encroachment table marker.
    fn scratch_hdf(name: &str, groups: &[&str], table_marker: bool) -> Scratch {
        let path =
            std::env::temp_dir().join(format!("fu-encroachment-{}-{name}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut file = File {
            attrs: vec![attr_str("File Type", "HEC-RAS Results")],
            ..Default::default()
        };
        for group in groups {
            file.group_attrs.push(((*group).into(), Vec::new()));
        }
        if table_marker {
            for group in [
                "Geometry",
                "Geometry/Cross Sections",
                "Geometry/Cross Sections/Property Tables",
            ] {
                file.group_attrs.push((group.into(), Vec::new()));
            }
            file.datasets.push(f32_dataset(
                ENCROACHMENT_TABLE_MARKER,
                &[2, 3],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                Vec::new(),
            ));
        }
        write_new(&file, &path).expect("write scratch HDF");
        let h5 = H5::open(&path).expect("open scratch HDF");
        Scratch { h5: Some(h5), path }
    }

    #[test]
    fn admitted_ic_points_take_their_per_cell_values_and_fixed_flag() {
        let mut m = InitialConditionsMembers::classify(
            &names(&["2D Flow Areas"]),
            &names(&["IC Point Elevations", "IC Point Names", IC_POINT_FIXED]),
        );
        m.finite_cells.push(("Area".to_owned(), 4, 10));
        assert!(!m.point_levels());
        assert!(m.shared_refusal().is_some() && m.two_d_refusal().is_some());
        m.levels_admitted = true;
        assert!(m.point_levels());
        assert_eq!(m.shared_refusal(), None);
        assert_eq!(m.two_d_refusal(), None);
        // Per-cell values that no point wrote stay refused.
        m.ic_points = false;
        assert!(m.shared_refusal().unwrap().contains("4 finite per-cell"));
    }

    const WITH_POINT_LEVELS: Admissions = Admissions {
        ic_point_levels: true,
        precipitation_hydrograph: false,
        same_mesh_connections: false,
        same_mesh_above_last_knot: false,
        advanced_convergence: false,
        wind: false,
        internal_lines: false,
    };

    /// A two-connection geometry with authoring lines. `rows` are (US area, DS area, name);
    /// `extra` adds an unlisted dataset to `Geometry/Connections`.
    fn connection_lines_hdf(
        tag: &str,
        names: &[&str],
        rows: &[(&str, &str, &str)],
        extra: bool,
    ) -> Scratch {
        let path = std::env::temp_dir().join(format!("fu-lines-{}-{tag}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut file = File {
            attrs: vec![attr_str("File Type", "HEC-RAS Results")],
            ..Default::default()
        };
        for group in ["Geometry", "Geometry/Connections", "Geometry/Structures"] {
            file.group_attrs.push((group.into(), Vec::new()));
        }
        let names: Vec<String> = names.iter().map(|s| (*s).to_owned()).collect();
        file.datasets.push(string_dataset(
            "Geometry/Connections/Names",
            16,
            &names,
            false,
        ));
        for set in ["Polyline Info", "Polyline Parts", "Polyline Points"] {
            file.datasets.push(f32_dataset(
                &format!("Geometry/Connections/{set}"),
                &[1, 2],
                &[1.0, 2.0],
                Vec::new(),
            ));
        }
        if extra {
            file.datasets.push(f32_dataset(
                "Geometry/Connections/Weir Coef",
                &[1, 1],
                &[3.0],
                Vec::new(),
            ));
        }
        let rows: Vec<Vec<String>> = rows
            .iter()
            .map(|&(us, ds, name)| {
                ["Connection", "2D", us, "2D", ds, name]
                    .map(str::to_owned)
                    .to_vec()
            })
            .collect();
        file.datasets.push(compound_strings_dataset(
            "Geometry/Structures/Attributes",
            &[
                ("Type", 16),
                ("US Type", 8),
                ("US SA/2D", 16),
                ("DS Type", 8),
                ("DS SA/2D", 16),
                ("Connection", 16),
            ],
            &rows,
        ));
        write_new(&file, &path).expect("write scratch HDF");
        let h5 = H5::open(&path).expect("open scratch HDF");
        Scratch { h5: Some(h5), path }
    }

    #[test]
    fn connection_lines_are_admitted_only_for_opted_in_same_mesh_connections() {
        let opted = Admissions {
            same_mesh_connections: true,
            ..Admissions::default()
        };
        let admitted = |h: &H5, admit| admitted_group(h, "Connections", true, admit).unwrap();
        let both = [("A", "A", "Gage No. 0737900"), ("A", "A", "Dam")];
        let names = ["Dam", "Gage No. 0737900"];
        let h = connection_lines_hdf("ok", &names, &both, false);
        assert!(admitted(&h, Admissions::default()).is_none(), "default off");
        let feature = admitted(&h, opted).expect("opted in");
        assert_eq!(feature.key, SAME_MESH_CONNECTION_LINES);
        assert_eq!(feature.support, Support::Supported);
        assert!(
            admitted_group(&h, "Connections", false, opted)
                .unwrap()
                .is_none()
        );
        // Another dataset, a line without a structure, a structure without a line, or a
        // connection between two areas keeps the refusal.
        let extra = connection_lines_hdf("extra", &names, &both, true);
        assert!(admitted(&extra, opted).is_none());
        let unnamed = connection_lines_hdf("unnamed", &["Dam", "Other"], &both, false);
        assert!(admitted(&unnamed, opted).is_none());
        let short = connection_lines_hdf("short", &["Dam"], &both, false);
        assert!(admitted(&short, opted).is_none());
        let two_areas = [("A", "B", "Gage No. 0737900"), ("A", "A", "Dam")];
        let mesh_link = connection_lines_hdf("link", &names, &two_areas, false);
        assert!(admitted(&mesh_link, opted).is_none());
    }

    #[test]
    fn reference_and_ineffective_groups_are_admitted_on_2d_geometry() {
        let h = scratch_hdf("admissions", &["Geometry"], false);
        for (group, key) in [
            ("Reference Lines", REFERENCE_OUTPUT),
            ("Reference Points", REFERENCE_OUTPUT),
            ("Ineffective Flow Areas", INEFFECTIVE_AREAS),
        ] {
            let feature = admitted_group(&h, group, true, Admissions::default())
                .unwrap()
                .expect(group);
            assert_eq!(feature.key, key);
            assert_eq!(feature.support, Support::Supported);
            assert!(
                admitted_group(&h, group, false, WITH_POINT_LEVELS)
                    .unwrap()
                    .is_none(),
                "{group}"
            );
        }
        assert!(
            admitted_group(&h, "IC Points", true, Admissions::default())
                .unwrap()
                .is_none()
        );
        let points = admitted_group(&h, "IC Points", true, WITH_POINT_LEVELS)
            .unwrap()
            .expect("opted in");
        assert_eq!(points.key, IC_POINTS);
        assert!(
            admitted_group(&h, "Pump Stations", true, WITH_POINT_LEVELS)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_reference_line_named_as_a_centerline_is_admitted() {
        let path = std::env::temp_dir().join(format!("fu-refline-{}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut file = File {
            attrs: vec![attr_str("File Type", "HEC-RAS Results")],
            ..Default::default()
        };
        for group in ["Geometry", "Geometry/Reference Lines"] {
            file.group_attrs.push((group.into(), Vec::new()));
        }
        file.datasets.push(compound_strings_dataset(
            "Geometry/Reference Lines/Attributes",
            &[("Name", 32)],
            &[vec!["Main Centerline".to_owned()]],
        ));
        write_new(&file, &path).expect("write scratch HDF");
        let h5 = H5::open(&path).expect("open scratch HDF");
        let h = Scratch { h5: Some(h5), path };
        let feature = admitted_group(&h, "Reference Lines", true, Admissions::default())
            .unwrap()
            .expect("reference line named Main Centerline is admitted on 2D geometry");
        assert_eq!(feature.key, REFERENCE_OUTPUT);
    }

    #[test]
    fn encroachment_keys_are_typed_and_stable() {
        assert_eq!(ENCROACHMENT_PLAN_KEY, "plan.encroachments");
        assert_eq!(ENCROACHMENT_TABLE_KEY, "geometry.encroachment_tables");
        assert!(is_encroachment_key(ENCROACHMENT_PLAN_KEY));
        assert!(is_encroachment_key(ENCROACHMENT_TABLE_KEY));
        assert!(!is_encroachment_key("plan.unknown_group"));
        assert!(!is_encroachment_key("geometry.structures"));
    }

    #[test]
    fn plan_without_encroachment_inputs_reports_nothing() {
        let h5 = scratch_hdf("none", &["Plan Data", "Plan Data/Plan Parameters"], false);
        assert!(encroachment_features(&h5).unwrap().is_empty());
    }

    #[test]
    fn plan_group_alone_is_refused_with_its_own_key() {
        let h5 = scratch_hdf("group", &["Plan Data", ENCROACHMENT_PLAN_GROUP], false);
        let features = encroachment_features(&h5).unwrap();
        assert_eq!(features.len(), 1, "{features:?}");
        assert_eq!(features[0].key, ENCROACHMENT_PLAN_KEY);
        assert!(
            matches!(features[0].support, Support::Refused { .. }),
            "{features:?}"
        );
        assert!(features[0].detail.contains(ENCROACHMENT_PLAN_GROUP));
    }

    #[test]
    fn encroached_property_tables_without_the_plan_group_are_refused() {
        let h5 = scratch_hdf("table", &["Plan Data"], true);
        let features = encroachment_features(&h5).unwrap();
        assert_eq!(features.len(), 1, "{features:?}");
        assert_eq!(features[0].key, ENCROACHMENT_TABLE_KEY);
        assert!(
            matches!(features[0].support, Support::Refused { .. }),
            "{features:?}"
        );
        assert!(features[0].detail.contains("Encroachment_L_R"));
    }

    #[test]
    fn both_markers_report_both_keys() {
        let h5 = scratch_hdf("both", &["Plan Data", ENCROACHMENT_PLAN_GROUP], true);
        let keys: Vec<_> = encroachment_features(&h5)
            .unwrap()
            .into_iter()
            .map(|f| f.key)
            .collect();
        assert_eq!(keys, [ENCROACHMENT_PLAN_KEY, ENCROACHMENT_TABLE_KEY]);
    }

    /// The FD 1D form admits the plan group with its encroached tables, and nothing less.
    #[test]
    fn admitting_needs_both_markers() {
        let both = scratch_hdf("admit-both", &["Plan Data", ENCROACHMENT_PLAN_GROUP], true);
        let features = encroachment_features_with(&both, true).unwrap();
        assert_eq!(features.len(), 2, "{features:?}");
        assert!(
            features
                .iter()
                .all(|f| matches!(f.support, Support::Supported)),
            "{features:?}"
        );
        let group = scratch_hdf(
            "admit-group",
            &["Plan Data", ENCROACHMENT_PLAN_GROUP],
            false,
        );
        let tables = scratch_hdf("admit-table", &["Plan Data"], true);
        for h5 in [group, tables] {
            let features = encroachment_features_with(&h5, true).unwrap();
            assert_eq!(features.len(), 1, "{features:?}");
            assert!(
                matches!(features[0].support, Support::Refused { .. }),
                "{features:?}"
            );
        }
        let none = scratch_hdf("admit-none", &["Plan Data"], false);
        assert!(encroachment_features_with(&none, true).unwrap().is_empty());
    }

    // Verbatim excerpts of the retained Manning'snCalibra sidecars (tests/fixtures).
    const P01_HEAD: &str = include_str!("../tests/fixtures/mnc_p01_head_roughness.b");
    const P02_HEAD: &str = include_str!("../tests/fixtures/mnc_p02_head_roughness.b");
    const P05_HEAD: &str = include_str!("../tests/fixtures/mnc_p05_head_roughness.b");
    const P01_TAIL: &str = include_str!("../tests/fixtures/mnc_p01_tail_calibration.b");
    const P03_TAIL: &str = include_str!("../tests/fixtures/mnc_p03_tail_calibration.b");
    const P04_TAIL: &str = include_str!("../tests/fixtures/mnc_p04_tail_calibration.b");
    const P02_TAIL: &str = include_str!("../tests/fixtures/mnc_p02_tail_plain.b");

    fn refusal_keys(sidecar: &str) -> Vec<String> {
        let refusals = boundary_plan_refusals(&parse(sidecar));
        assert!(
            refusals
                .iter()
                .all(|f| matches!(f.support, Support::Refused { .. })),
            "sidecar-only inputs are only ever refused"
        );
        refusals.into_iter().map(|f| f.key).collect()
    }

    #[test]
    fn sidecar_only_plan_inputs_are_refused_with_typed_keys() {
        assert_eq!(refusal_keys(P05_HEAD), ["plan.flow_roughness_factors"]);
        for tail in [P01_TAIL, P03_TAIL, P04_TAIL] {
            assert_eq!(refusal_keys(tail), ["plan.auto_calibration"]);
        }
        // Identity factors and a plain plan are not refused: p02 and p01's factor tables are all 1.
        for plain in [P01_HEAD, P02_HEAD, P02_TAIL] {
            assert!(refusal_keys(plain).is_empty(), "{plain:.40}");
        }
        let detail = &boundary_plan_refusals(&parse(P05_HEAD))[0].detail;
        assert!(
            detail.starts_with("9 of 9 plan-level flow-roughness tables"),
            "{detail}"
        );
        assert!(detail.contains("range 0.83 to 1.52"), "{detail}");
    }

    #[test]
    fn calibration_regions_are_refused_until_their_output_is_written() {
        assert!(calibration_region_refusal(0).is_none());
        for regions in [1, 3] {
            let feature = calibration_region_refusal(regions).expect("regions must refuse");
            assert_eq!(feature.key, "geometry.calibration_region_output");
            assert!(
                feature.detail.starts_with(&format!("{regions} land-cover")),
                "{}",
                feature.detail
            );
            assert_eq!(
                feature.support,
                Support::Refused {
                    planned: "P4".into()
                }
            );
        }
    }

    #[test]
    fn two_d_companion_groups_have_typed_planned_refusals() {
        for group in [
            "Connections",
            "IC Points",
            "Infiltration",
            "Percent Impervious",
            "Ineffective Flow Areas",
            "Reference Lines",
            "Reference Points",
        ] {
            let (_, key, phase) = GEOMETRY_PLANNED
                .iter()
                .find(|(name, _, _)| *name == group)
                .unwrap_or_else(|| panic!("{group} has no planned entry"));
            assert!(key.starts_with("geometry."), "{group}: {key}");
            assert!(*phase == "P4" || *phase == "P4b", "{group}: {phase}");
        }
    }

    #[test]
    fn minor_loss_counts_only_set_non_zero_values() {
        // NaN is "not entered" and 0.0 is an entered zero: neither adds a loss.
        assert!(nonzero_minor_losses(&[]).is_empty());
        assert!(nonzero_minor_losses(&[f32::NAN, 0.0, -0.0, f32::NAN]).is_empty());
        assert_eq!(
            nonzero_minor_losses(&[f32::NAN, 0.3, 0.0, 0.0033, f32::NAN]),
            vec![1, 3]
        );
        // A negative or infinite entry is still a request for a loss the engine does not apply.
        assert_eq!(nonzero_minor_losses(&[-0.1, f32::INFINITY]), vec![0, 1]);
    }

    #[test]
    fn an_infiltration_override_table_alone_is_already_compiled() {
        let admit = |ruleset, groups: &[&str], sets: &[&str]| {
            compiled_infiltration_overrides(ruleset, (&names(groups), &names(sets)), (&[], &[]))
        };
        let table = ["Base Overrides"];
        assert!(!admit(None, &[], &table));
        for ruleset in [Some(RuleSet::Hecras66), Some(RuleSet::Hecras70)] {
            assert!(admit(ruleset, &[], &table));
            // Every other member refuses, and so does an empty group.
            assert!(!admit(ruleset, &["Regions"], &table));
            assert!(!admit(ruleset, &["Variables"], &table));
            assert!(!admit(ruleset, &[], &[]));
            assert!(!admit(ruleset, &[], &["Region Overrides"]));
            assert!(!admit(
                ruleset,
                &[],
                &["Base Overrides", "Region Overrides"]
            ));
            assert!(!admit(ruleset, &[], &["Base Overrides", "Attributes"]));
        }
    }

    const OVERRIDE_LAYER: &str = "Geometry/Infiltration";
    const OVERRIDE_CELLS: &str = "Geometry/2D Flow Areas/Area/Infiltration";

    /// A geometry with the 7.0 override-region layer. `skip` leaves one dataset out and `extra`
    /// adds datasets; both are full paths.
    fn override_region_hdf(tag: &str, skip: &str, extra: &[&str]) -> Scratch {
        let mut paths: Vec<String> = OVERRIDE_REGION_DATASETS
            .iter()
            .map(|set| format!("{OVERRIDE_LAYER}/{set}"))
            .chain(CURVE_NUMBER_VARIABLES.iter().flat_map(|v| {
                [
                    format!("{OVERRIDE_LAYER}/Variables/{v}"),
                    format!("{OVERRIDE_CELLS}/{v}"),
                ]
            }))
            .filter(|p| p != skip)
            .collect();
        paths.extend(names(extra));
        overrides_hdf(tag, &paths)
    }

    /// A geometry with `Base Overrides` alone and one 2D area holding the per-cell `variables`.
    /// `extra` adds datasets by full path.
    fn base_overrides_hdf(tag: &str, variables: &[&str], extra: &[&str]) -> Scratch {
        let mut paths = vec![
            format!("{OVERRIDE_LAYER}/Base Overrides"),
            "Geometry/2D Flow Areas/Area/Cells Center Coordinate".to_owned(),
        ];
        paths.extend(variables.iter().map(|v| format!("{OVERRIDE_CELLS}/{v}")));
        paths.extend(names(extra));
        overrides_hdf(tag, &paths)
    }

    /// A scratch HDF with one dataset at each of `paths`.
    fn overrides_hdf(tag: &str, paths: &[String]) -> Scratch {
        let path =
            std::env::temp_dir().join(format!("fu-overrides-{}-{tag}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut file = File {
            attrs: vec![attr_str("File Type", "HEC-RAS Results")],
            ..Default::default()
        };
        let mut groups = std::collections::BTreeSet::new();
        for p in paths {
            groups.extend(p.match_indices('/').map(|(end, _)| p[..end].to_owned()));
        }
        for group in groups {
            file.group_attrs.push((group, Vec::new()));
        }
        for p in paths {
            file.datasets.push(f32_dataset(p, &[1], &[1.0], Vec::new()));
        }
        write_new(&file, &path).expect("write scratch HDF");
        let h5 = H5::open(&path).expect("open scratch HDF");
        Scratch { h5: Some(h5), path }
    }

    #[test]
    fn a_hecras70_override_region_layer_is_already_compiled() {
        let h = override_region_hdf("complete", "", &[]);
        let feature = infiltration_overrides(&h, Some(RuleSet::Hecras70))
            .unwrap()
            .expect("the complete layer is admitted");
        assert_eq!(feature.key, "geometry.infiltration_base_overrides");
        assert_eq!(feature.support, Support::Supported);
        // Only HEC-RAS 7.0 was checked with regions.
        for ruleset in [Some(RuleSet::Hecras66), None] {
            assert!(infiltration_overrides(&h, ruleset).unwrap().is_none());
        }
    }

    #[test]
    fn a_hecras70_base_override_table_needs_curve_numbers_in_every_area() {
        let admitted = |tag: &str, ruleset, variables: &[&str], extra: &[&str]| {
            infiltration_overrides(&base_overrides_hdf(tag, variables, extra), Some(ruleset))
                .unwrap()
        };
        let all = &CURVE_NUMBER_VARIABLES;
        let feature = admitted("base", RuleSet::Hecras70, all, &[]).expect("admitted");
        assert_eq!(feature.key, "geometry.infiltration_base_overrides");
        assert_eq!(feature.support, Support::Supported);
        // One per-cell dataset short, or another loss method's cells.
        assert!(admitted("base-short", RuleSet::Hecras70, &all[..2], &[]).is_none());
        assert!(admitted("base-loss", RuleSet::Hecras70, &["Maximum Deficit"], &[]).is_none());
        // A second 2D area without per-cell parameters.
        let other = ["Geometry/2D Flow Areas/Other/Cells Center Coordinate"];
        assert!(admitted("base-area", RuleSet::Hecras70, all, &other).is_none());
        // Part of the override-region layer is neither form.
        for (i, extra) in [
            "Geometry/Infiltration/Attributes",
            "Geometry/Infiltration/Region Overrides",
            "Geometry/Infiltration/Variables/Curve Number",
        ]
        .into_iter()
        .enumerate()
        {
            let tag = format!("base-extra{i}");
            assert!(
                admitted(&tag, RuleSet::Hecras70, all, &[extra]).is_none(),
                "{extra}"
            );
        }
        // The 6.6 rule is unchanged: the table alone is enough.
        assert!(admitted("base-66", RuleSet::Hecras66, &all[..2], &[]).is_some());
    }

    #[test]
    fn any_other_hecras70_infiltration_member_is_refused() {
        let refused = |tag: &str, skip: &str, extra: &[&str]| {
            let h = override_region_hdf(tag, skip, extra);
            infiltration_overrides(&h, Some(RuleSet::Hecras70))
                .unwrap()
                .is_none()
        };
        for (i, extra) in [
            "Geometry/Infiltration/Region Overrides",
            "Geometry/Infiltration/Regions/Curve Number",
            "Geometry/Infiltration/Variables/Wetting Front Suction",
            "Geometry/Infiltration/Variables/Seasonal/Curve Number",
        ]
        .into_iter()
        .enumerate()
        {
            assert!(refused(&format!("extra{i}"), "", &[extra]), "{extra}");
        }
        for (i, skip) in [
            "Geometry/Infiltration/Attributes",
            "Geometry/Infiltration/Base Overrides",
            "Geometry/Infiltration/Polygon Info",
            "Geometry/Infiltration/Polygon Parts",
            "Geometry/Infiltration/Polygon Points",
            "Geometry/Infiltration/Variables/Curve Number",
            // Not compiled into the cells: nothing carries the edited values to the solver.
            "Geometry/2D Flow Areas/Area/Infiltration/Curve Number",
        ]
        .into_iter()
        .enumerate()
        {
            assert!(refused(&format!("skip{i}"), skip, &[]), "{skip}");
        }
        // A second 2D area without per-cell parameters.
        assert!(refused(
            "area",
            "",
            &["Geometry/2D Flow Areas/Other/Cells Center Coordinate"]
        ));
        // The refused group reports the planned key.
        assert!(
            GEOMETRY_PLANNED
                .iter()
                .any(|(g, key, _)| *g == "Infiltration" && *key == "geometry.2d_infiltration")
        );
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn initial_conditions_known_members_are_not_refused_by_the_shared_rule() {
        let m = InitialConditionsMembers::classify(
            &names(&[]),
            &names(&[
                "Storage Area Elevations",
                "Storage Area Fixed",
                "Storage Area Names",
                "IC Point Elevations",
                "IC Point Names",
            ]),
        );
        assert!(m.unknown.is_empty());
        assert!(m.ic_points && !m.area_group);
        assert_eq!(m.shared_refusal(), None);
        // The 2D model read refuses IC points, so the 2D-only rule names them.
        assert!(m.two_d_refusal().unwrap().contains("IC Point datasets"));
    }

    #[test]
    fn initial_conditions_unknown_members_are_refused() {
        let m = InitialConditionsMembers::classify(&names(&["Prior WS"]), &names(&["Foo"]));
        assert_eq!(m.unknown, names(&["Prior WS", "Foo"]));
        let detail = m.shared_refusal().unwrap();
        assert!(detail.contains("unrecognised Initial Conditions member(s): Prior WS, Foo"));
    }

    #[test]
    fn initial_conditions_finite_per_cell_values_are_refused_and_all_nan_is_a_2d_only_refusal() {
        let mut m = InitialConditionsMembers::classify(&names(&["2D Flow Areas"]), &names(&[]));
        assert!(m.area_group && m.unknown.is_empty());
        // An all-NaN group is the form HEC-RAS writes when no per-cell value is set: the 1D
        // routes ignore it and the 2D model read refuses it.
        assert_eq!(m.shared_refusal(), None);
        assert!(m.two_d_refusal().unwrap().contains("every value NaN"));
        m.finite_cells
            .push(("Johnsburg_Chute".to_owned(), 10, 13691));
        let detail = m.shared_refusal().unwrap();
        assert!(
            detail.contains("Initial Conditions/2D Flow Areas/Johnsburg_Chute: 10 finite per-cell initial WSE of 13691 cells"),
            "{detail}"
        );
        m.unreadable_areas.push("Other".to_owned());
        assert!(
            m.shared_refusal()
                .unwrap()
                .contains("Other: per-cell dataset is not readable")
        );
    }

    fn titles(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn a_modified_puls_routing_section_is_refused() {
        use super::routing_reach_refusal;
        // Section order of a routed geometry's execution sidecar; the routing section sits
        // between the expansion/contraction coefficients and the job control.
        let routed = titles(&[
            "Arrays Sizes",
            "Expansion and Contraction Coefficients",
            "Modified Puls Routing",
            "Job Control",
            "XS Manning's/Roughness Data",
        ]);
        let feature = routing_reach_refusal(&routed).expect("routing must refuse");
        assert_eq!(feature.key, "geometry.routing_reach");
        assert!(
            feature.detail.contains("'Modified Puls Routing'"),
            "{}",
            feature.detail
        );
        assert_eq!(
            feature.support,
            Support::Refused {
                planned: "P2".into()
            }
        );
    }

    #[test]
    fn other_routing_titles_fail_closed_and_dynamic_geometries_are_not_refused() {
        use super::routing_reach_refusal;
        for title in [
            "Muskingum Cunge Routing",
            "Muskingum-Cunge Reach",
            "Routing",
        ] {
            assert!(
                routing_reach_refusal(&titles(&["Arrays Sizes", title])).is_some(),
                "{title}"
            );
        }
        let dynamic = titles(&[
            "Arrays Sizes",
            "Expansion and Contraction Coefficients",
            "Job Control",
            "Junction Information",
            "Reach Boundaries",
            "Encroachment Data",
            "Observed Water Surface Data",
            "Roughness Change Factors",
            "Breach Data",
            "Storage Area Data",
            "Storage Area Connection Data",
            "Pump Station Data",
            "River Reach Data",
            "XS Manning's/Roughness Data",
        ]);
        assert!(routing_reach_refusal(&dynamic).is_none());
        assert!(routing_reach_refusal(&[]).is_none());
    }

    fn f32v(v: f32) -> f64 {
        f64::from(v)
    }

    fn thetas(theta: f64, warmup: f64) -> BTreeMap<String, Value> {
        BTreeMap::from([
            ("1D Theta".to_owned(), Value::Float(theta)),
            ("1D Theta Warmup".to_owned(), Value::Float(warmup)),
        ])
    }

    fn thetas_with_steps(theta: f64, warmup: f64, steps: i64) -> BTreeMap<String, Value> {
        let mut pp = thetas(theta, warmup);
        pp.insert("1D-2D Number of Warmup Steps".to_owned(), Value::Int(steps));
        pp
    }

    /// (key, refused, detail) of each theta feature of a plan with 2D areas.
    fn theta_rows(
        pp: &BTreeMap<String, Value>,
        finite_volume: bool,
    ) -> Vec<(String, bool, String)> {
        theta_rows_with(pp, finite_volume, false)
    }

    fn theta_rows_with(
        pp: &BTreeMap<String, Value>,
        finite_volume: bool,
        one_d_only: bool,
    ) -> Vec<(String, bool, String)> {
        theta_features(pp, finite_volume, one_d_only)
            .into_iter()
            .map(|f| {
                let refused = matches!(f.support, Support::Refused { .. });
                (f.key, refused, f.detail)
            })
            .collect()
    }

    #[test]
    fn finite_difference_theta_is_admitted_from_0_6_to_1() {
        // Defaults report nothing; a plan HDF without the attributes reports nothing.
        assert!(theta_rows(&thetas(1.0, 1.0), false).is_empty());
        assert!(theta_rows(&BTreeMap::new(), false).is_empty());
        for (theta, refused, detail_start) in [
            (f32v(0.59), true, "1D Theta = 0.59: outside 0.6 to 1"),
            (f32v(0.6), false, "1D Theta = 0.6: L1 evidence at 0.6"),
            (f32v(0.8), false, "1D Theta = 0.8: interpolated between"),
            (f32v(0.9), false, "1D Theta = 0.9: interpolated between"),
            (f32v(1.01), true, "1D Theta = 1.01: outside 0.6 to 1"),
            (f64::NAN, true, "1D Theta = NaN: not finite"),
        ] {
            let rows = theta_rows(&thetas(theta, 1.0), false);
            assert_eq!(rows.len(), 1, "{theta}: {rows:?}");
            let (key, is_refused, detail) = &rows[0];
            assert_eq!(key, "plan.theta", "{theta}");
            assert_eq!(*is_refused, refused, "{theta}: {detail}");
            assert!(detail.starts_with(detail_start), "{theta}: {detail}");
        }
        let refusal = theta_features(&thetas(f32v(0.59), 1.0), false, true).remove(0);
        assert_eq!(
            refusal.support,
            Support::Refused {
                planned: "unknown".into()
            }
        );
    }

    #[test]
    fn finite_difference_warmup_theta_follows_the_same_range() {
        // Ungaged_area p03 (theta 0.6, warm-up 0.8): both admitted.
        let rows = theta_rows(&thetas(f32v(0.6), f32v(0.8)), false);
        assert_eq!(
            rows.iter()
                .map(|(k, r, _)| (k.as_str(), *r))
                .collect::<Vec<_>>(),
            [("plan.theta", false), ("plan.theta_warmup", false)]
        );
        assert_eq!(
            rows[1].2,
            "1D Theta Warmup = 0.8: read; 1D-only warm-up uses 1D Theta; L1 evidence at warm-up \
             0.8 (row 74, u9e762e612600); interpolated elsewhere in [0.6, 1]"
        );
        for warmup in [f32v(0.59), f32v(1.01), f64::NAN] {
            let rows = theta_rows(&thetas(1.0, warmup), false);
            assert_eq!(rows.len(), 1, "{warmup}");
            assert_eq!(rows[0].0, "plan.theta_warmup");
            assert!(rows[0].1, "{warmup}: {}", rows[0].2);
        }
    }

    #[test]
    fn finite_difference_multi_step_warmup_needs_equal_thetas() {
        let (theta, warmup) = (f32v(0.6), f32v(0.8));
        let warmup_row = |pp: &BTreeMap<String, Value>| {
            theta_rows(pp, false)
                .into_iter()
                .find(|(key, _, _)| key == "plan.theta_warmup")
        };
        // Steps 1 or 2, crossed with warm-up theta equal to 1D Theta or not.
        for (steps, warmup_theta, refused) in [
            (1, warmup, false),
            (1, theta, false),
            (2, theta, false),
            (2, warmup, true),
        ] {
            let (_, is_refused, detail) =
                warmup_row(&thetas_with_steps(theta, warmup_theta, steps)).expect("a row");
            assert_eq!(
                is_refused, refused,
                "{steps} steps, {warmup_theta}: {detail}"
            );
            let multi_step = detail.starts_with(
                "multi-step warm-up with warm-up theta ≠ 1D Theta beside 2D areas: engine \
                 warm-up uses 1D Theta; unmeasured",
            );
            assert_eq!(multi_step, refused, "{detail}");
        }
        let refusal = theta_features(&thetas_with_steps(theta, warmup, 2), false, false)
            .into_iter()
            .find(|f| f.key == "plan.theta_warmup")
            .expect("a refusal");
        assert_eq!(
            refusal.support,
            Support::Refused {
                planned: "unknown".into()
            }
        );
        // A default warm-up theta against 1D Theta 0.8 over 30 steps is refused; with equal
        // defaults nothing is reported.
        let (_, is_refused, detail) =
            warmup_row(&thetas_with_steps(f32v(0.8), 1.0, 30)).expect("a row");
        assert!(is_refused, "{detail}");
        assert!(theta_rows(&thetas_with_steps(1.0, 1.0, 20), false).is_empty());
    }

    #[test]
    fn a_1d_only_multi_step_warmup_is_admitted() {
        // Ungaged_area p02 (4 steps, warm-up 0.8 against 0.6) and Manning'snCalibra (30 steps,
        // warm-up 1 against 0.8) on a geometry without 2D areas: admitted, not refused.
        for (theta, warmup, steps) in [(f32v(0.6), f32v(0.8), 4), (f32v(0.8), 1.0, 30)] {
            let rows = theta_rows_with(&thetas_with_steps(theta, warmup, steps), false, true);
            let (_, refused, detail) = rows
                .iter()
                .find(|(key, _, _)| key == "plan.theta_warmup")
                .expect("a warm-up row");
            assert!(!refused, "{detail}");
            assert!(detail.contains("1D-only warm-up of"), "{detail}");
        }
        // Equal defaults still report nothing.
        assert!(theta_rows_with(&thetas_with_steps(1.0, 1.0, 20), false, true).is_empty());
    }

    #[test]
    fn finite_volume_refuses_any_non_default_theta() {
        assert!(theta_rows(&thetas(1.0, 1.0), true).is_empty());
        // Unchanged: the finite-volume solver is qualified at theta 1 only.
        assert_eq!(
            theta_rows(&thetas(f32v(0.8), 1.0), true),
            [(
                "plan.theta".to_owned(),
                true,
                "1D Theta = 0.800000011920929 (non-default)".to_owned()
            )]
        );
        // Not read by the finite-volume solver.
        assert_eq!(
            theta_rows(&thetas(1.0, f32v(0.8)), true),
            [(
                "plan.theta_warmup".to_owned(),
                true,
                "1D Theta Warmup = 0.800000011920929: not read by the finite-volume solver"
                    .to_owned()
            )]
        );
    }
}
