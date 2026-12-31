//! The pre-solve bundle: what the unsteady solver reads.
//!
//! Native HEC-RAS runs `RasUnsteady <project>.p##.tmp.hdf x##`: it reads the pre-solve plan HDF
//! and the boundary (`.b##`, plan number) and execution (`.x##`, geometry number) sidecars beside
//! it, and writes `Results` into the plan HDF (ASSESSMENT §1; pre-compute SPECIFICATION §3).
//!
//! [`Bundle::open`] finds the three files, reads the HDF groups and attributes the solver needs,
//! validates them ([`Bundle::validation`]) and identifies the sidecars. [`capability::assess`]
//! then classifies every plan feature as supported or refused.
//!
//! A completed native plan HDF (`<project>.p##.hdf`) is also accepted as input: its pre-solve
//! groups are the same, and the groups its run wrote ([`RUN_PRODUCT_GROUPS`]) are ignored. This is how P0 tests against native
//! baselines that kept no `.tmp.hdf`. The input kind is reported.

pub mod boundary_plan;
pub mod breach;
pub mod capability;
pub mod dss_request;
pub mod execution_nodes;
pub mod hdf;
pub mod lateral_inflow;
pub mod lateral_weir;
pub mod node_index;
pub mod omitted_outputs;
pub mod pool;
pub mod precipitation_hydrograph;
pub mod pump_rules;
pub mod restart;
pub mod restart_write;
pub mod ruleset;
pub mod sibling_x;
pub mod sidecar;
pub mod storage_connection;
pub mod theta;
pub mod units;

/// The top-level groups a native run writes into the plan HDF: the result tree and the run's own
/// time series and compute bookkeeping. HEC-RAS 7.0.2 moves the last three under `Results` in some
/// completed files and leaves them at the root in others. The engine reads none of them as input
/// and never copies them into its own result.
pub const RUN_PRODUCT_GROUPS: &[&str] = &[
    "Results",
    "Computation Block",
    "DSS Time Series",
    "Unsteady Time Series",
];

use hdf::{H5, Value};
use ruleset::RuleSet;
use serde::Serialize;
use sidecar::{SidecarInfo, SidecarKind};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Errors that make a bundle unusable (as opposed to unsupported features, which are refusals).
#[derive(Debug, Clone)]
pub enum BundleError {
    /// The path does not name a plan HDF.
    Name(String),
    /// A file of the bundle is missing.
    Missing(PathBuf),
    /// A file could not be read or parsed.
    Read(String),
    /// Required objects are missing or inconsistent; see the validation report.
    Invalid(Vec<Check>),
}

const EXECUTION_SHORT_ID_CHECK: &str = "execution sidecar: plan short ID matches";

impl std::fmt::Display for BundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(m) => write!(f, "not a plan HDF name: {m}"),
            Self::Missing(p) => write!(f, "missing bundle file: {}", p.display()),
            Self::Read(m) => write!(f, "read error: {m}"),
            Self::Invalid(c) => {
                let failed: Vec<_> = c
                    .iter()
                    .filter(|c| !c.ok)
                    .map(|c| {
                        if c.item == EXECUTION_SHORT_ID_CHECK && !c.detail.is_empty() {
                            c.detail.as_str()
                        } else {
                            c.item.as_str()
                        }
                    })
                    .collect();
                write!(f, "invalid bundle; failed checks: {}", failed.join(", "))
            }
        }
    }
}

impl std::error::Error for BundleError {}

impl From<String> for BundleError {
    fn from(m: String) -> Self {
        Self::Read(m)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    /// `<project>.p##.tmp.hdf`, the native solver handoff.
    PreSolve,
    /// `<project>.p##.hdf`, a completed plan HDF used as a pre-solve source (Results ignored).
    CompletedPlan,
}

/// Options controlling bundle opening and sidecar validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OpenOptions {
    /// Admit an `.x##` execution sidecar written by a sibling plan on the same geometry
    /// (`--x-from-sibling-plan`), relaxing only the execution sidecar's Line 3 plan short-ID match
    /// while enforcing strict geometry and schematic invariants ([`sibling_x::validate`]).
    pub allow_sibling_execution_sidecar: bool,
}

/// Provenance recorded when `--x-from-sibling-plan` admits an `.x##` execution sidecar written by
/// a sibling plan on the same geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SiblingExecutionSidecar {
    /// The target plan's `Plan ShortID` from the plan HDF.
    pub plan_short_id: String,
    /// The sibling plan's `Short Identifier` recorded on Line 3 of the `.x##` sidecar.
    pub sidecar_short_id: String,
    /// Two-digit geometry number from the plan HDF's `Geometry Filename` (e.g. `"04"`).
    pub plan_geometry_number: String,
    /// Two-digit geometry number of the opened `.x##` sidecar (e.g. `"04"`).
    pub sidecar_geometry_number: String,
}

/// One validation check.
#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub item: String,
    pub ok: bool,
    pub detail: String,
}

/// Plan identity and time window, from `Plan Data/Plan Information`.
#[derive(Debug, Clone, Serialize)]
pub struct PlanInfo {
    pub plan_name: String,
    pub plan_short_id: String,
    pub plan_title: String,
    pub project_title: String,
    pub project_filename: String,
    pub geometry_filename: String,
    pub flow_filename: String,
    pub simulation_start: String,
    pub simulation_end: String,
    pub computation_interval: String,
    pub output_interval: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BundleSummary {
    pub hdf: PathBuf,
    pub input_kind: InputKind,
    pub project_stem: String,
    pub plan_number: String,
    pub geometry_number: String,
    pub file_type: String,
    pub file_version: String,
    /// The HEC-RAS release whose solver rules apply ([`ruleset`]).
    pub ruleset: Option<RuleSet>,
    /// Whether the caller named a rule set other than the file's own ([`ruleset::request`]).
    pub ruleset_requested: bool,
    /// The release whose layout the file's tables have ([`ruleset::written_by`]).
    #[serde(skip)]
    pub written_by: RuleSet,
    pub units_system: String,
    pub root_groups: Vec<String>,
    pub plan: PlanInfo,
    pub plan_parameters: BTreeMap<String, Value>,
    pub cross_sections: u64,
    pub boundary_conditions: BTreeMap<String, Vec<String>>,
    pub boundary_sidecar: SidecarInfo,
    pub execution_sidecar: SidecarInfo,
    /// Present when `--x-from-sibling-plan` admitted an execution sidecar written by a sibling
    /// plan (different `Short Identifier`, or geometry suffix overridden via `--x`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sibling_execution_sidecar: Option<SiblingExecutionSidecar>,
    /// Boundary-condition lines whose `Node Index` is that of no 2D flow area ([`node_index`]).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unloaded_boundary_lines: Vec<String>,
    /// Intervals on which the plan HDF and the `.b##` disagree. HEC-RAS reads the `.b##`, and so
    /// does [`PlanInfo`]; each entry says so for one interval.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub interval_notes: Vec<String>,
    pub validation: Vec<Check>,
}

/// An open, validated bundle.
pub struct Bundle {
    pub h5: H5,
    pub summary: BundleSummary,
    /// Apply [`BundleSummary::unloaded_boundary_lines`] as well (native defect ND-5).
    every_boundary_line: bool,
    /// Boundary-condition lines numbered for another 2D flow area, by path, with the refusal.
    other_area: BTreeMap<String, String>,
    /// Process-unique identity of this open (see [`Bundle::instance`]).
    instance: u64,
    /// The values shared with the other users of a pooled bundle ([`pool`]).
    slots: Option<pool::Slots>,
    /// The values shared with the pooled bundles whose `Geometry` group is identical to this
    /// one's ([`Bundle::shared_geometry`]); only in a pool that shares geometry.
    geometry_slots: Option<std::sync::Arc<pool::Slots>>,
    geometry_id: u64,
    topology_slots: Option<std::sync::Arc<pool::Slots>>,
}

/// Splits `<stem>.p##.tmp.hdf` or `<stem>.p##.hdf` into (stem, plan number, kind).
pub fn parse_plan_hdf_name(name: &str) -> Result<(String, String, InputKind), BundleError> {
    let lower = name.to_ascii_lowercase();
    let (base, kind) = if let Some(b) = lower.strip_suffix(".tmp.hdf") {
        (&name[..b.len()], InputKind::PreSolve)
    } else if let Some(b) = lower.strip_suffix(".hdf") {
        (&name[..b.len()], InputKind::CompletedPlan)
    } else {
        return Err(BundleError::Name(name.into()));
    };
    let (stem, ext) = base
        .rsplit_once('.')
        .ok_or_else(|| BundleError::Name(name.into()))?;
    let num = ext
        .strip_prefix('p')
        .or_else(|| ext.strip_prefix('P'))
        .filter(|n| n.len() == 2 && n.bytes().all(|c| c.is_ascii_digit()))
        .ok_or_else(|| BundleError::Name(name.into()))?;
    Ok((stem.to_owned(), num.to_owned(), kind))
}

fn text(attrs: &BTreeMap<String, Value>, key: &str) -> String {
    attrs
        .get(key)
        .and_then(|v| v.as_text())
        .unwrap_or_default()
        .to_owned()
}

/// Finds `<dir>/<stem>.<ext>` with case-insensitive matching on the extension only (native
/// staging has produced lowercase basenames; pre-compute SPECIFICATION §2).
fn sidecar_path(dir: &Path, stem: &str, ext: &str) -> Result<PathBuf, BundleError> {
    let exact = dir.join(format!("{stem}.{ext}"));
    if exact.is_file() {
        return Ok(exact);
    }
    let want = format!("{stem}.{ext}").to_ascii_lowercase();
    let mut hits = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().to_ascii_lowercase() == want {
                hits.push(e.path());
            }
        }
    }
    match hits.len() {
        1 => Ok(hits.remove(0)),
        0 => Err(BundleError::Missing(exact)),
        _ => Err(BundleError::Read(format!(
            "ambiguous case-folded sidecar name {want} in {}",
            dir.display()
        ))),
    }
}

impl BundleSummary {
    /// The release that wrote the file, and the rules it is solved under when the caller named them.
    pub fn release(&self) -> String {
        match self.ruleset {
            Some(rules) if self.ruleset_requested => format!(
                "{}, solved under the {} rules as asked with --ruleset",
                self.file_version,
                rules.label()
            ),
            _ => self.file_version.clone(),
        }
    }
}

/// Take the computation and mapping intervals from the `.b##`, as HEC-RAS 7.0.2 does: a run whose
/// plan HDF says otherwise follows the `.b##`. Interfaces write both alike; tools that edit or
/// merge plans may not. The attributes of the plan HDF count only when the `.b##` has no such
/// record. Returns one note for each interval that differs.
fn intervals_from_sidecar(
    plan: &mut PlanInfo,
    sidecar: &SidecarInfo,
) -> Result<Vec<String>, BundleError> {
    let file = sidecar
        .path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if sidecar.mapping_interval.as_deref() == Some("") {
        return Err(BundleError::Read(format!(
            "{file}: the mapping interval (last field under 'Computation Level Output') is blank; \
             HEC-RAS then writes every computation step, which is not supported"
        )));
    }
    let mut notes = Vec::new();
    for (name, attribute, ours, theirs) in [
        (
            "computation interval",
            "Computation Time Step Base",
            &mut plan.computation_interval,
            &sidecar.computation_interval,
        ),
        (
            "mapping interval",
            "Base Output Interval",
            &mut plan.output_interval,
            &sidecar.mapping_interval,
        ),
    ] {
        let Some(theirs) = theirs else { continue };
        if !ours.is_empty() && !ours.trim().eq_ignore_ascii_case(theirs) {
            notes.push(format!(
                "the {name} is {theirs} in {file} and {ours} in the plan HDF ({attribute}); \
                 HEC-RAS reads {file}, so this run uses {theirs}"
            ));
            theirs.clone_into(ours);
        }
    }
    Ok(notes)
}

impl Bundle {
    /// Opens the bundle around a plan HDF. `geometry_token` is the solver's `x##` argument
    /// (`x03` or `03`); when `None`, it comes from `Plan Information/Geometry Filename`.
    pub fn open(hdf: &Path, geometry_token: Option<&str>) -> Result<Self, BundleError> {
        Self::open_with_options(hdf, geometry_token, OpenOptions::default())
    }

    /// As [`Bundle::open`], with caller-supplied [`OpenOptions`].
    pub fn open_with_options(
        hdf: &Path,
        geometry_token: Option<&str>,
        options: OpenOptions,
    ) -> Result<Self, BundleError> {
        Self::open_with_mode(hdf, geometry_token, false, options)
    }

    /// As [`Bundle::open`], reading the plan HDF fully into memory so no file handle or mapping
    /// remains open on `hdf` (used by `--in-place` so `hdf` can be atomically replaced on Windows).
    pub fn open_in_memory(hdf: &Path, geometry_token: Option<&str>) -> Result<Self, BundleError> {
        Self::open_in_memory_with_options(hdf, geometry_token, OpenOptions::default())
    }

    /// As [`Bundle::open_in_memory`], with caller-supplied [`OpenOptions`].
    pub fn open_in_memory_with_options(
        hdf: &Path,
        geometry_token: Option<&str>,
        options: OpenOptions,
    ) -> Result<Self, BundleError> {
        Self::open_with_mode(hdf, geometry_token, true, options)
    }

    fn open_with_mode(
        hdf: &Path,
        geometry_token: Option<&str>,
        in_memory: bool,
        options: OpenOptions,
    ) -> Result<Self, BundleError> {
        if !hdf.is_file() {
            return Err(BundleError::Missing(hdf.to_owned()));
        }
        let name = hdf
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (stem, plan_number, input_kind) = parse_plan_hdf_name(&name)?;
        let dir = hdf.parent().unwrap_or(Path::new("."));
        let mut h5 = if in_memory {
            H5::open_in_memory(hdf)?
        } else {
            H5::open(hdf)?
        };

        let root = h5.attrs("")?;
        // HEC-RAS computes an SI plan in US Customary units; every read below and by the engines
        // sees the plan as HEC-RAS does after it converts it ([`units`]).
        if text(&root, "Units System") == units::SI {
            h5.present_si_as_us_customary();
        }
        let (root_groups, _) = h5.members("")?;
        let info = h5.attrs("Plan Data/Plan Information")?;
        let plan_parameters = h5.attrs("Plan Data/Plan Parameters")?;
        let geometry_attrs = h5.attrs("Geometry")?;
        let event_attrs = h5.attrs("Event Conditions")?;

        let mut plan = PlanInfo {
            plan_name: text(&info, "Plan Name"),
            plan_short_id: text(&info, "Plan ShortID"),
            plan_title: text(&info, "Plan Title"),
            project_title: text(&info, "Project Title"),
            project_filename: text(&info, "Project Filename"),
            geometry_filename: text(&info, "Geometry Filename"),
            flow_filename: text(&info, "Flow Filename"),
            simulation_start: text(&info, "Simulation Start Time"),
            simulation_end: text(&info, "Simulation End Time"),
            computation_interval: text(&info, "Computation Time Step Base"),
            output_interval: text(&info, "Base Output Interval"),
        };

        let plan_geometry_number = plan
            .geometry_filename
            .rsplit_once('.')
            .map(|(_, e)| e.trim_start_matches(['g', 'G']).to_owned())
            .filter(|n| n.len() == 2 && n.bytes().all(|c| c.is_ascii_digit()));
        let geometry_number = match geometry_token {
            Some(t) => t.trim_start_matches(['x', 'X']).to_owned(),
            None => plan_geometry_number.clone().unwrap_or_default(),
        };
        if geometry_number.len() != 2 || !geometry_number.bytes().all(|c| c.is_ascii_digit()) {
            return Err(BundleError::Read(format!(
                "cannot determine the geometry number (token {geometry_token:?}, Geometry Filename {:?})",
                plan.geometry_filename
            )));
        }

        let b_path = sidecar_path(dir, &stem, &format!("b{plan_number}"))?;
        let x_path = sidecar_path(dir, &stem, &format!("x{geometry_number}"))?;
        let boundary_sidecar = sidecar::identify(&b_path, SidecarKind::Boundary)?;
        let execution_sidecar = sidecar::identify(&x_path, SidecarKind::Execution)?;
        let interval_notes = intervals_from_sidecar(&mut plan, &boundary_sidecar)?;

        let cross_sections = h5
            .shape("Geometry/Cross Sections/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
        let mut boundary_conditions = BTreeMap::new();
        let bc_root = "Event Conditions/Unsteady/Boundary Conditions";
        let (bc_groups, _) = h5.members(bc_root)?;
        for g in bc_groups {
            let (_, sets) = h5.members(&format!("{bc_root}/{g}"))?;
            boundary_conditions.insert(g, sets);
        }
        // Only plans without cross sections were compared with HEC-RAS on this.
        let node_index::Misnumbered {
            no_area: unloaded_boundary_lines,
            other_area,
        } = if cross_sections == 0 {
            node_index::Misnumbered::read(&h5, bc_root, &boundary_conditions)?
        } else {
            Default::default()
        };

        let file_version = text(&root, "File Version");
        let mut checks = Vec::new();
        let mut check = |item: &str, ok: bool, detail: String| {
            checks.push(Check {
                item: item.into(),
                ok,
                detail,
            })
        };
        let file_type = text(&root, "File Type");
        check(
            "root: File Type = HEC-RAS Results",
            file_type == "HEC-RAS Results",
            file_type.clone(),
        );
        let ruleset = ruleset::of_file(&file_version);
        check(
            "root: File Version has a rule set (HEC-RAS 7.0.x or 6.6)",
            ruleset.is_some(),
            if ruleset.is_some() {
                file_version.clone()
            } else {
                format!(
                    "{file_version}; name the rules to solve it under with --ruleset 6.6 or \
                     --ruleset 7.0"
                )
            },
        );
        let units_system = text(&root, "Units System");
        check(
            "root: Units System present",
            !units_system.is_empty(),
            units_system.clone(),
        );
        for g in ["Plan Data", "Geometry", "Event Conditions"] {
            check(
                &format!("group: {g}"),
                root_groups.iter().any(|r| r == g),
                String::new(),
            );
        }
        for (k, v) in [
            ("Simulation Start Time", &plan.simulation_start),
            ("Simulation End Time", &plan.simulation_end),
            ("Computation Time Step Base", &plan.computation_interval),
            ("Base Output Interval", &plan.output_interval),
            ("Plan ShortID", &plan.plan_short_id),
            ("Geometry Filename", &plan.geometry_filename),
        ] {
            check(&format!("Plan Information: {k}"), !v.is_empty(), v.clone());
        }
        for k in ["1D Methodology", "1D Theta", "1D Cores"] {
            check(
                &format!("Plan Parameters: {k}"),
                plan_parameters.contains_key(k),
                String::new(),
            );
        }
        let complete = text(&geometry_attrs, "Complete Geometry");
        check(
            "Geometry: Complete Geometry = True",
            complete == "True",
            complete,
        );
        check(
            "Geometry: GeomPreprocess (hydraulic tables)",
            h5.exists("Geometry/GeomPreprocess")?,
            String::new(),
        );
        let done = text(&event_attrs, "Completed Successfully");
        check(
            "Event Conditions: Completed Successfully = True",
            done == "True",
            done,
        );
        check(
            "Event Conditions: Unsteady/Boundary Conditions",
            h5.exists(bc_root)?,
            String::new(),
        );
        check(
            "Event Conditions: Unsteady/Initial Conditions",
            h5.exists("Event Conditions/Unsteady/Initial Conditions")?,
            String::new(),
        );
        let written_by = ruleset::written_by(&file_version);
        let execution_short_id_matches =
            execution_sidecar.short_id.as_deref() == Some(plan.plan_short_id.as_str());
        let geometry_suffix_matches =
            plan_geometry_number.as_deref() == Some(geometry_number.as_str());
        let use_sibling_execution = options.allow_sibling_execution_sidecar
            && (!execution_short_id_matches || !geometry_suffix_matches);

        // Boundary sidecar checks are always strictly enforced (never relaxed).
        check(
            "boundary sidecar: release header matches HDF File Version",
            boundary_sidecar.release_header == file_version,
            boundary_sidecar.release_header.clone(),
        );
        check(
            "boundary sidecar: plan short ID matches",
            boundary_sidecar.short_id.as_deref() == Some(plan.plan_short_id.as_str()),
            boundary_sidecar.short_id.clone().unwrap_or_default(),
        );
        // Execution sidecar release header is always strictly enforced.
        check(
            "execution sidecar: release header matches HDF File Version",
            execution_sidecar.release_header == file_version,
            execution_sidecar.release_header.clone(),
        );
        let sibling_execution_sidecar = if use_sibling_execution {
            let sibling_checks = sibling_x::validate(
                &h5,
                &plan,
                &boundary_sidecar,
                &execution_sidecar,
                plan_geometry_number.as_deref(),
                &geometry_number,
                geometry_token.is_some(),
                written_by,
            )?;
            checks.extend(sibling_checks);
            Some(SiblingExecutionSidecar {
                plan_short_id: plan.plan_short_id.clone(),
                sidecar_short_id: execution_sidecar
                    .short_id
                    .clone()
                    .unwrap_or_default()
                    .trim()
                    .to_owned(),
                plan_geometry_number: plan_geometry_number.unwrap_or_default(),
                sidecar_geometry_number: geometry_number.clone(),
            })
        } else {
            let id = execution_sidecar.short_id.as_deref().unwrap_or_default();
            let detail = if !execution_short_id_matches
                && !id.is_empty()
                && !plan.plan_short_id.is_empty()
            {
                let file = x_path.file_name().unwrap_or_default().to_string_lossy();
                let hint = match plan_geometry_number.as_deref() {
                    Some(n) if !geometry_suffix_matches => {
                        format!("This plan uses .g{n}. Remove --x or pass --x {n} to select .x{n}.")
                    }
                    Some(_) => format!(
                        "Preparing plan {id:?} in HEC-RAS likely overwrote the shared file for \
                         this geometry. Re-prepare this plan in HEC-RAS to replace {file}."
                    ),
                    None => "Check --x and the plan's geometry filename.".to_owned(),
                };
                format!(
                    "{file} has short ID {id:?}, but this plan's short ID is {:?}. \
                     {hint} Use --x-from-sibling-plan only for a sibling plan on the same geometry \
                     and only if the geometry and schematic checks pass. Any such run is unqualified.",
                    plan.plan_short_id
                )
            } else {
                id.to_owned()
            };
            check(EXECUTION_SHORT_ID_CHECK, execution_short_id_matches, detail);
            None
        };

        let summary = BundleSummary {
            hdf: hdf.to_owned(),
            input_kind,
            project_stem: stem,
            plan_number,
            geometry_number,
            file_type,
            ruleset_requested: ruleset != RuleSet::from_file_version(&file_version),
            written_by,
            file_version,
            ruleset,
            units_system,
            root_groups,
            plan,
            plan_parameters,
            cross_sections,
            boundary_conditions,
            boundary_sidecar,
            execution_sidecar,
            sibling_execution_sidecar,
            unloaded_boundary_lines,
            interval_notes,
            validation: checks,
        };
        if summary.validation.iter().any(|c| !c.ok) {
            return Err(BundleError::Invalid(summary.validation));
        }
        static NEXT_INSTANCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let instance = NEXT_INSTANCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        h5.verify_source()?;
        Ok(Self {
            h5,
            summary,
            every_boundary_line: false,
            other_area,
            instance,
            slots: None,
            geometry_slots: None,
            geometry_id: instance,
            topology_slots: None,
        })
    }

    /// A process-unique identity for this open bundle. Every [`Bundle::open`] gets a new value,
    /// even for the same path, so state derived from one open (for example a model read while
    /// routing) is never reused for another open whose files may have changed.
    pub fn instance(&self) -> u64 {
        self.instance
    }

    /// Apply every boundary-condition line, also those HEC-RAS leaves out (native defect ND-5).
    /// Call it before anything reads the boundary conditions.
    pub fn apply_every_boundary_line(&mut self) {
        self.every_boundary_line = true;
    }

    /// Whether a run leaves out the boundary-condition line at `path`, as HEC-RAS does
    /// ([`node_index`]).
    pub fn leaves_out(&self, path: &str) -> bool {
        !self.every_boundary_line
            && self
                .summary
                .unloaded_boundary_lines
                .iter()
                .any(|line| line == path)
    }

    /// Refuses a boundary-condition line at `path` that is numbered for another 2D flow area.
    pub fn check_line_number(&self, path: &str) -> Result<(), String> {
        self.other_area
            .get(path)
            .map_or(Ok(()), |text| Err(format!("{path}: {text}")))
    }

    /// The warning of a plan with boundary-condition lines a run leaves out.
    pub fn boundary_line_warning(&self) -> Option<String> {
        node_index::warning(
            &self.summary.unloaded_boundary_lines,
            self.every_boundary_line,
        )
    }

    /// Cross-section identities (River, Reach, RS, Name) in geometry order.
    pub fn cross_sections(&self) -> Result<Vec<[String; 4]>, BundleError> {
        let rows = self.h5.compound_strings(
            "Geometry/Cross Sections/Attributes",
            &["River", "Reach", "RS", "Name"],
        )?;
        Ok(rows
            .into_iter()
            .map(|r| [r[0].clone(), r[1].clone(), r[2].clone(), r[3].clone()])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plan_hdf_names() {
        let (s, p, k) = parse_plan_hdf_name("JunctionHydraulics.p04.tmp.hdf").unwrap();
        assert_eq!(
            (s.as_str(), p.as_str(), k),
            ("JunctionHydraulics", "04", InputKind::PreSolve)
        );
        let (s, p, k) = parse_plan_hdf_name("My.Project.p12.hdf").unwrap();
        assert_eq!(
            (s.as_str(), p.as_str(), k),
            ("My.Project", "12", InputKind::CompletedPlan)
        );
        assert!(parse_plan_hdf_name("x.g01.hdf").is_err());
        assert!(parse_plan_hdf_name("x.p1.hdf").is_err());
        assert!(parse_plan_hdf_name("x.p01").is_err());
    }
}
