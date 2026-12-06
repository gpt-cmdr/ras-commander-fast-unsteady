//! The refusal framework.
//!
//! Every plan feature the bundle exhibits is classified before anything is written. The policy is
//! default-deny: a feature, group or boundary-condition type that is not explicitly recognised as
//! supported is refused. A plan with any refusal produces a [`CapabilityReport`] with verdict
//! `refused`, and the solver writes no output.

use crate::Bundle;
use crate::hdf::{H5, Result};
use crate::ruleset::RuleSet;
use serde::Serialize;

/// What the solver does with a detected feature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "support", rename_all = "snake_case")]
pub enum Support {
    /// Handled by the current build.
    Supported,
    /// Not implemented; the phase that is planned to add it, or "out of scope".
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
    pub features: Vec<Feature>,
}

impl CapabilityReport {
    pub fn refusals(&self) -> impl Iterator<Item = &Feature> {
        self.features
            .iter()
            .filter(|f| matches!(f.support, Support::Refused { .. }))
    }

    pub fn is_supported(&self) -> bool {
        self.refusals().next().is_none()
    }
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

/// Boundary-condition groups under `Event Conditions/Unsteady/Boundary Conditions` the 1D
/// finite-difference core handles.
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
    // 2D mesh authoring, 2D inputs and 2D output locations seen alongside 2D flow areas in the
    // LWI/eBFE corpus (corpus-10). They stay refused; the entries only give them a typed key.
    (
        "2D Flow Area Break Lines",
        "geometry.2d_mesh_authoring",
        "P4",
    ),
    (
        "2D Flow Area Refinement Regions",
        "geometry.2d_mesh_authoring",
        "P4",
    ),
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

enum Meteorology {
    Disabled,
    GriddedPrecipitation,
    Other(String),
}

/// Classifies `Event Conditions/Meteorology`. Only period-cumulative gridded precipitation in
/// inches (the native solver's materialized product) is recognised.
fn meteorology(h: &H5) -> Result<Meteorology> {
    const MET: &str = "Event Conditions/Meteorology";
    const PRECIP: &str = "Event Conditions/Meteorology/Precipitation";
    let (groups, sets) = h.members(MET)?;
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
        "None" => Meteorology::Disabled,
        "Gridded"
            if text("Data Type").eq_ignore_ascii_case("per-cum")
                && text("Units") == "in"
                && h.exists(&format!("{PRECIP}/Values"))? =>
        {
            Meteorology::GriddedPrecipitation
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
/// and internal flows, roughness factor). Only the coupled 1D + 2D diffusion-wave path writes it
/// (for a dry mesh), so the bundle report refuses regions and the dispatcher converts the refusal
/// on that path. The regional Manning's n itself reaches the solver through the preprocessed cell
/// and face values.
const LAND_COVER_REGIONS: &str = "Geometry/Land Cover (Manning's n)/Attributes";

fn calibration_region_refusal(regions: u64) -> Option<Feature> {
    (regions > 0).then(|| {
        refuse(
            "geometry.calibration_region_output",
            format!(
                "{regions} land-cover calibration region(s); only the coupled 1D + 2D path writes their 'Calibration Regions' output"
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

/// Classifies every feature of the bundle.
pub fn assess(b: &Bundle) -> Result<CapabilityReport> {
    let h = &b.h5;
    let mut f = Vec::new();

    // Rule set. The bundle report is 1D-centric, so 6.6 is refused here; the 2D route admits it
    // for qualified equation sets, or for qualification runs when the caller opts in.
    match b.summary.ruleset {
        Some(RuleSet::Hecras70) => f.push(ok("ruleset.hecras_7_0", b.summary.file_version.clone())),
        Some(RuleSet::Hecras66) => f.push(refuse(
            "ruleset.hecras_6_6",
            format!(
                "{}: the 6.6 rule set covers 2D-only plans",
                b.summary.file_version
            ),
            "2D 6.6 qualification",
        )),
        None => f.push(refuse(
            "ruleset.unsupported",
            b.summary.file_version.clone(),
            "out of scope",
        )),
    }

    // Root groups.
    for g in &b.summary.root_groups {
        match g.as_str() {
            "Plan Data" | "Geometry" | "Event Conditions" => {}
            "Results" => f.push(ok(
                "input.results_present",
                "input already holds Results; they are discarded and rewritten",
            )),
            other => f.push(refuse(
                "input.unknown_root_group",
                format!("unrecognised root group '{other}'"),
                "unknown",
            )),
        }
    }

    // Units.
    match b.summary.units_system.as_str() {
        "US Customary" => f.push(ok("units.us_customary", "US Customary")),
        other => f.push(refuse(
            "units.other",
            format!("units system '{other}'"),
            "P1",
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
    if let Some(theta) = pp.get("1D Theta").and_then(|v| v.as_f64())
        && theta != 1.0
    {
        let detail = format!("1D Theta = {theta} (non-default)");
        f.push(if finite_volume {
            refuse("plan.theta", detail, "P3")
        } else {
            ok("plan.theta", detail)
        });
    }
    if finite_volume && pp.get("HDF Write Warmup").and_then(|v| v.as_text()) == Some("True") {
        f.push(refuse(
            "plan.hdf_write_warmup",
            "HDF Write Warmup = True",
            "P3",
        ));
    }

    // Plan Data children.
    let (pd_groups, pd_sets) = h.members("Plan Data")?;
    for g in pd_groups.iter().chain(&pd_sets) {
        if g == "Breach Data" {
            f.push(refuse(
                "plan.breach",
                "dam or levee breach (Plan Data/Breach Data)",
                "P3",
            ));
        } else if g != "Plan Information" && g != "Plan Parameters" {
            f.push(refuse(
                "plan.unknown_group",
                format!("unrecognised 'Plan Data/{g}'"),
                "unknown",
            ));
        }
    }

    // Geometry.
    let (geo_groups, _) = h.members("Geometry")?;
    let compound = crate::storage_connection::compound_river_storage_supported(h)?;
    let pool_weirs = crate::storage_connection::supported(h)?;
    let gated_pool_pair = crate::storage_connection::inline_with_gated_pair(h)?;
    let lateral_weir = crate::lateral_weir::supported(h)?;
    let fv_pool = finite_volume && fv_lateral_pool(h).unwrap_or(false);
    if fv_pool {
        f.push(ok(
            "geometry.fv_lateral_pool",
            "straight broad-crested Hager weir and single level pool",
        ));
    }
    let two_d_geometry = geo_groups.iter().any(|g| g == "2D Flow Areas");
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
        if g == "AutoUpdateParameters" && no_cross_sections && is_flag_metadata(h, g)? {
            f.push(ok(
                "geometry.auto_update_parameters",
                "cross-section auto-update flags (no cross sections in this geometry)",
            ));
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
                    if lateral_weir
                        && types == [7, 3]
                        && h.shape("Geometry/Pump Stations/Attributes")?.as_deref() == Some(&[1])
                    {
                        f.push(ok(
                            "geometry.pump_station",
                            "one pool-to-reach pump station",
                        ));
                    } else {
                        f.push(refuse(
                            "geometry.pump_station",
                            "unsupported pump station topology",
                            "P2",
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

    if !geo_groups.iter().any(|g| g == "Cross Sections") {
        f.push(refuse(
            "geometry.no_cross_sections",
            "no Geometry/Cross Sections group (2D-only geometry)",
            "P4",
        ));
    }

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

    // Event conditions.
    let (ev_groups, ev_sets) = h.members("Event Conditions")?;
    for g in ev_groups.iter().chain(&ev_sets) {
        match g.as_str() {
            "Unsteady" => {}
            "Observed Data" if is_high_water_mark_metadata(h)? => f.push(ok(
                "event.observed_high_water_marks",
                "Constant high-water-mark observations",
            )),
            "Meteorology" => f.push(match meteorology(h)? {
                Meteorology::Disabled => {
                    ok("event.meteorology_disabled", "precipitation Mode = None")
                }
                Meteorology::GriddedPrecipitation if two_d_geometry => ok(
                    "event.gridded_precipitation",
                    "gridded period-cumulative precipitation in inches",
                ),
                Meteorology::GriddedPrecipitation => refuse(
                    "event.meteorology",
                    "gridded precipitation without 2D flow areas",
                    "unknown",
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

    let supported = f.iter().all(|x| matches!(x.support, Support::Supported));
    Ok(CapabilityReport {
        schema: "fast-unsteady-capabilities/v1",
        verdict: if supported { "supported" } else { "refused" },
        ruleset: b.summary.ruleset,
        features: f,
    })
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
    use super::{GEOMETRY_PLANNED, Support, calibration_region_refusal};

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
            "2D Flow Area Break Lines",
            "2D Flow Area Refinement Regions",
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
}
