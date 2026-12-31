//! The `Results/Unsteady` writer.
//!
//! The layout follows the groups, datasets, datatypes, shapes and attributes HEC-RAS 7.0.2 writes
//! for a 1D finite-difference plan, as inventoried from our own native baseline run
//! (JunctionHydraulics p04, baseline `JH_p04\c1a`) with h5py; see
//! `docs/results-schema.md`. Nothing here comes from the native binary.
//!
//! P0 has no hydraulics. [`placeholder_1d`] builds the full 1D cross-section layout with the
//! correct shapes and time axes, and fills every hydraulic value with NaN (integers with -1).
//! The file is marked as a placeholder in three places, so no reader can mistake it for results:
//! `Results/Unsteady` attributes [`PLACEHOLDER_ATTR`] and [`PRODUCER_ATTR`], the
//! `Results/Unsteady/Summary` `Solution` text, and the compute-messages text.

mod crossings;
mod inline_structure;
mod lateral_pool;
mod lateral_weir;
mod storage;
pub use lateral_pool::LateralPoolValues;
pub use lateral_weir::{LateralWeirSeries, LateralWeirValues};
pub mod bench_window;
pub mod dss_records;
pub mod phases;
pub mod si;
pub mod time;
pub mod twod;
pub use crossings::{CrossingKind, CrossingSeries, write_crossings};
pub use inline_structure::{BreachStart, InlineBreachSeries, InlineSeries, RuleSeries};
pub use storage::{
    PoolConnectionValues, PoolSide, PumpStationValues, ReachConnectionValues,
    StorageConnectionValues, StorageValues,
};

use fast_unsteady_bundle::BundleSummary;
use fast_unsteady_h5::H5Type;
use fast_unsteady_h5::build::*;
use fast_unsteady_h5::{Attr, Dataset, File};

/// Present (value `TRUE`) on `Results/Unsteady` when the values are not computed hydraulics.
pub const PLACEHOLDER_ATTR: &str = "Fast Unsteady Placeholder";
/// Producer identity on `Results/Unsteady`.
pub const PRODUCER_ATTR: &str = "Fast Unsteady Producer";
/// Attribute on `Results/Unsteady` listing the applied native-defect corrections.
pub const CORRECTIONS_ATTR: &str = "Fast Unsteady Corrections";
/// The steps that did not converge and were taken in smaller pieces.
pub const REDONE_STEPS_ATTR: &str = "Fast Unsteady Redone Steps";
/// Attribute on `Results/Unsteady/Summary` listing experimental features used under opt-in.
pub const UNQUALIFIED_FEATURES_ATTR: &str = "Fast Unsteady Unqualified Features Used";
/// Attribute on `Results/Unsteady/Summary` listing the assumption switches the run read, which are
/// among its unqualified features too.
pub const ASSUMPTION_SWITCHES_ATTR: &str = "Fast Unsteady Assumption Switches";
/// Attribute on `Results/Unsteady/Summary`: the factor on the 2D rain, when it was not 1.
pub const RAIN_SCALE_ATTR: &str = "Fast Unsteady Rain Scale";
/// Attribute on `Results/Unsteady/Summary` naming the physics, when it was not HEC-RAS 7.0.2.
pub const PHYSICS_ATTR: &str = "Fast Unsteady Physics";
/// Permanent attribute on `Results/Unsteady`: the solver that ran (every computed run).
pub const SOLVER_ATTR: &str = "Fast Unsteady Solver";
/// Permanent attribute on `Results/Unsteady`: where the run stepped (`host`/`cuda-resident`).
pub const EXECUTION_TARGET_ATTR: &str = "Fast Unsteady Execution Target";
/// Permanent attribute on `Results/Unsteady`: the accuracy tier (`L1`/`L2`/`unqualified`).
pub const ACCURACY_TIER_ATTR: &str = "Fast Unsteady Accuracy Tier";
/// Permanent attribute on `Results/Unsteady`: compact key-sorted JSON provenance of the run.
pub const PROVENANCE_ATTR: &str = "Fast Unsteady Provenance";
/// Path of the compute-messages text dataset.
pub const COMPUTE_MESSAGES: &str = "Results/Summary/Compute Messages (text)";
/// Path of the RTF twin the HEC-RAS GUI runtime-messages viewer reads.
pub const COMPUTE_MESSAGES_RTF: &str = "Results/Summary/Compute Messages (rtf)";
/// Path of the compound compute-process table RAS Commander reads for runtime data.
pub const COMPUTE_PROCESSES: &str = "Results/Summary/Compute Processes";
/// Opening of the standard one-line tag that heads the compute messages of a computed
/// run: `[ras-commander-fast-unsteady <version> | solver=.. | target=.. | physics=.. |
/// tier=..]`, the same tag RAS Commander writes into a plan description.
pub const BANNER_PREFIX: &str = "[ras-commander-fast-unsteady ";
pub const PRODUCER: &str = concat!("ras-commander-fast-unsteady ", env!("CARGO_PKG_VERSION"));
pub const PLACEHOLDER_SOLUTION: &str =
    "PLACEHOLDER - fast-unsteady P0 skeleton, no hydraulics computed";

pub const UNSTEADY: &str = "Results/Unsteady";
pub const BASE_OUTPUT: &str = "Results/Unsteady/Output/Output Blocks/Base Output";
pub const BASE_TS: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series";
pub const BASE_SUMMARY: &str = "Results/Unsteady/Output/Output Blocks/Base Output/Summary Output";
pub const COMPUTATION_GLOBAL: &str =
    "Results/Unsteady/Output/Output Blocks/Computation Block/Global";

/// The groups (with attributes) and datasets of a `Results` tree.
#[derive(Debug, Default)]
pub struct ResultsTree {
    pub groups: Vec<(String, Vec<Attr>)>,
    pub datasets: Vec<Dataset>,
    pub hard_links: Vec<(String, String)>,
    /// The datasets whose rows were streamed to the HDF stage and are not in `datasets`' values
    /// ([`twod::SeriesValues::Streamed`]). Hand them to [`fast_unsteady_h5::stage::Stage::finish`];
    /// [`Self::apply`] drops them, and a file written without its stage is refused.
    pub streamed: Vec<fast_unsteady_h5::stage::Streamed>,
}

/// What [`ResultsTree::record_run_marks`] writes.
#[derive(Debug, Default)]
pub struct RunMarks<'a> {
    /// Every unqualified feature used, the assumption switches included.
    pub unqualified_features: &'a [String],
    pub assumption_switches: &'a [String],
    /// The factor on the 2D rain, when it was not 1.
    pub rain_scale: Option<f64>,
    /// The physics, when it was not HEC-RAS 7.0.2.
    pub physics: Option<&'a str>,
    /// The solver that ran, for the permanent `Results/Unsteady` attributes and banner.
    pub solver: &'a str,
    /// Where the run stepped: `host` or `cuda-resident`.
    pub execution_target: &'a str,
    /// `L1`, `L2` or `unqualified`.
    pub accuracy_tier: &'a str,
    /// Compact, deterministic, key-sorted JSON provenance.
    pub provenance_json: &'a str,
    /// The native-defect corrections the run applied (for the banner).
    pub corrections: &'a [String],
    /// The physics name, always (for the one-line tag); `physics` above stays conditional.
    pub physics_name: &'a str,
}

impl ResultsTree {
    fn group(&mut self, path: &str, attrs: Vec<Attr>) {
        self.groups.push((path.into(), attrs));
    }

    fn replace_node_info(&mut self, names: &[String]) {
        let path = format!("{UNSTEADY}/Geometry Info/Node Info");
        self.datasets.retain(|dataset| dataset.name != path);
        self.datasets.push(string_dataset(&path, 132, names, false));
    }

    /// Record the applied native-defect corrections on `Results/Unsteady`
    /// (`Fast Unsteady Corrections`, semicolon separated). Nothing is written without any.
    pub fn record_corrections(&mut self, applied: &[&str]) {
        if applied.is_empty() {
            return;
        }
        self.set_unsteady_attr(attr_str(CORRECTIONS_ATTR, &applied.join("; ")));
    }

    /// Record on `Results/Unsteady` that steps that did not converge were taken in smaller
    /// pieces (`Fast Unsteady Redone Steps`).
    pub fn record_redone_steps(&mut self, summary: &str) {
        self.set_unsteady_attr(attr_str(REDONE_STEPS_ATTR, summary));
    }

    fn set_unsteady_attr(&mut self, attr: Attr) {
        match self.groups.iter_mut().find(|(path, _)| path == UNSTEADY) {
            Some((_, attrs)) => {
                attrs.retain(|a| a.name != attr.name);
                attrs.push(attr);
            }
            None => self.group(UNSTEADY, vec![attr]),
        }
    }

    /// Mark in the unsteady summary what of this run no HEC-RAS result qualifies. A run without
    /// any mark gets no attribute.
    pub fn record_run_marks(&mut self, marks: &RunMarks) {
        self.record_solver_provenance(marks);
        self.prepend_compute_banner(marks);
        let join = |list: &[String]| (!list.is_empty()).then(|| list.join("; "));
        let attrs: Vec<Attr> = [
            (UNQUALIFIED_FEATURES_ATTR, join(marks.unqualified_features)),
            (ASSUMPTION_SWITCHES_ATTR, join(marks.assumption_switches)),
            // As text, in the shortest form that reads back as the same number.
            (RAIN_SCALE_ATTR, marks.rain_scale.map(|x| format!("{x:?}"))),
            (PHYSICS_ATTR, marks.physics.map(str::to_owned)),
        ]
        .into_iter()
        .filter_map(|(name, value)| Some(attr_str(name, &value?)))
        .collect();
        if attrs.is_empty() {
            return;
        }
        let summary = format!("{UNSTEADY}/Summary");
        match self.groups.iter_mut().find(|(path, _)| path == &summary) {
            Some((_, present)) => {
                present.retain(|a| attrs.iter().all(|new| new.name != a.name));
                present.extend(attrs);
            }
            None => self.group(&summary, attrs),
        }
    }

    /// The four permanent provenance attributes on `Results/Unsteady`, written for every
    /// computed run. Values are deterministic: no times, durations or generated ids.
    fn record_solver_provenance(&mut self, marks: &RunMarks) {
        let permanent = [
            attr_str(SOLVER_ATTR, marks.solver),
            attr_str(EXECUTION_TARGET_ATTR, marks.execution_target),
            attr_str(ACCURACY_TIER_ATTR, marks.accuracy_tier),
            attr_str(PROVENANCE_ATTR, marks.provenance_json),
        ];
        match self.groups.iter_mut().find(|(path, _)| path == UNSTEADY) {
            Some((_, present)) => {
                present.retain(|a| permanent.iter().all(|new| new.name != a.name));
                present.extend(permanent);
            }
            None => self.group(UNSTEADY, permanent.to_vec()),
        }
    }

    /// Prepend the deterministic banner to the compute messages, creating the dataset when a
    /// tree has none. Idempotent: a text already opening with the banner is left alone.
    fn prepend_compute_banner(&mut self, marks: &RunMarks) {
        let version = PRODUCER
            .strip_prefix("ras-commander-fast-unsteady ")
            .unwrap_or(PRODUCER);
        let experimental = marks.accuracy_tier == "unqualified"
            || !marks.unqualified_features.is_empty()
            || !marks.corrections.is_empty();
        let mut banner = format!(
            "{BANNER_PREFIX}{version} | solver={} | target={} | physics={} | tier={}{}]\r\n",
            marks.solver,
            marks.execution_target,
            marks.physics_name,
            marks.accuracy_tier,
            if experimental { " (EXPERIMENTAL)" } else { "" }
        );
        if experimental {
            banner.push_str(&format!(
                "*** EXPERIMENTAL / UNQUALIFIED RUN *** (unqualified=[{}], corrections=[{}])\r\n",
                marks.unqualified_features.join(", "),
                marks.corrections.join(", ")
            ));
        }
        let existing = self
            .datasets
            .iter()
            .position(|d| d.name == COMPUTE_MESSAGES)
            .map(|idx| {
                let ds = self.datasets.remove(idx);
                let end = ds
                    .data
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(ds.data.len());
                String::from_utf8_lossy(&ds.data[..end]).into_owned()
            });
        let text = match existing {
            Some(text) if text.starts_with(BANNER_PREFIX) => text,
            Some(text) => format!("{banner}{text}"),
            None => banner,
        };
        if !self
            .groups
            .iter()
            .any(|(path, _)| path == "Results/Summary")
        {
            self.group("Results/Summary", Vec::new());
        }
        self.datasets.push(string_dataset(
            COMPUTE_MESSAGES,
            text.len().max(1) as u32,
            std::slice::from_ref(&text),
            true,
        ));
        // The GUI reads only the RTF twin; RAS Commander reads the process table. Both are
        // pure functions of the same deterministic text and record, so repeats stay identical.
        let rtf = rtf_of(&text);
        self.datasets
            .retain(|d| d.name != COMPUTE_MESSAGES_RTF && d.name != COMPUTE_PROCESSES);
        self.datasets.push(string_dataset(
            COMPUTE_MESSAGES_RTF,
            rtf.len().max(1) as u32,
            std::slice::from_ref(&rtf),
            true,
        ));
        self.datasets.push(compute_processes_dataset());
    }

    /// The standard identity attributes of `Results/Unsteady`, as the 1D writer records
    /// them, added where a tree (a standalone 2D tree) lacks them; existing values stand.
    /// The stale prototype `Fast Unsteady Not Computed` mark is removed: a tree that
    /// reaches a written result has its summaries, BC lines and volume accounting.
    pub fn record_plan_identity(&mut self, b: &BundleSummary) {
        for (_, attrs) in self.groups.iter_mut().filter(|(path, _)| path == UNSTEADY) {
            attrs.retain(|a| a.name != NOT_COMPUTED_ATTR);
        }
        let p = &b.plan;
        let mut identity = vec![
            attr_str("Plan Title", &p.plan_title),
            attr_str("Program Name", "ras-commander-fast-unsteady"),
            attr_str("Program Version", PRODUCER),
            attr_str("Project File Name", &p.project_filename),
            attr_str("Project Title", &p.project_title),
            attr_str("Short ID", &p.plan_short_id),
        ];
        if let (Ok(start), Ok(end)) = (
            time::parse_datetime(&p.simulation_start),
            time::parse_datetime(&p.simulation_end),
        ) {
            identity.push(attr_str(
                "Simulation Time Window",
                &format!(
                    "{} to {}",
                    time::hec_window_time(start),
                    time::hec_window_time(end)
                ),
            ));
        }
        identity.push(attr_str("Type of Run", "Unsteady Flow Analysis"));
        identity.push(attr_str(PRODUCER_ATTR, PRODUCER));
        match self.groups.iter_mut().find(|(path, _)| path == UNSTEADY) {
            Some((_, present)) => {
                for attr in identity {
                    if present.iter().all(|a| a.name != attr.name) {
                        present.push(attr);
                    }
                }
            }
            None => self.group(UNSTEADY, identity),
        }
    }

    /// Replaces any `Results` tree in `image` with this one.
    pub fn apply(self, image: &mut File) {
        fast_unsteady_h5::image::remove_subtree(image, "Results");
        image.group_attrs.extend(self.groups);
        image.datasets.extend(self.datasets);
        image.hard_links.extend(self.hard_links);
    }
}

/// Columns of the velocity flow-distribution envelopes in the native layout.
const VELOCITY_SLICES: u64 = 19;

const XS_ATTR_FIELDS: &[(&str, u32)] =
    &[("River", 16), ("Reach", 16), ("Station", 8), ("Name", 16)];

fn xs_only(xs: &[[String; 4]]) -> Vec<String> {
    xs.iter()
        .map(|[river, reach, rs, _]| format!("{river:<16} {reach:<16} {rs}"))
        .collect()
}

/// The node labels of HEC-RAS 6.6 results: the node's name follows its station without a space, and
/// the label is filled with spaces to 64 characters.
fn named_nodes(labels: &mut [String], names: &[[String; 4]]) {
    for label in labels {
        if let Some((place, kind)) = label.rsplit_once(' ')
            && let Some([.., name]) = names.iter().find(|[river, reach, station, name]| {
                !name.is_empty()
                    && !river.is_empty()
                    && place == format!("{river} {reach} {station}")
            })
        {
            *label = format!("{place}{name} {kind}");
        }
        *label = format!("{label:<64}");
    }
}

fn node_info(xs: &[[String; 4]]) -> Vec<String> {
    xs.iter()
        .map(|[river, reach, rs, _]| format!("{river} {reach} {rs} XS"))
        .collect()
}

fn xs_attrs(xs: &[[String; 4]]) -> Vec<Vec<String>> {
    xs.iter()
        .map(|[river, reach, rs, name]| {
            vec![river.clone(), reach.clone(), rs.clone(), name.clone()]
        })
        .collect()
}

fn variable_unit(rows: &[(&str, &str)]) -> Attr {
    let flat: Vec<&str> = rows.iter().flat_map(|(a, b)| [*a, *b]).collect();
    attr_str_array("Variable_Unit", 32, &[rows.len() as u64, 2], &flat)
}

/// Minimal valid RTF wrapping `text` line by line, in the native layout (Tahoma heading
/// font aside, a monospace body): every line escaped and closed with `\par`. A pure
/// function of the text, so a repeated run writes the same bytes.
pub fn rtf_of(text: &str) -> String {
    fn escaped(line: &str, out: &mut String) {
        for c in line.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '{' => out.push_str("\\{"),
                '}' => out.push_str("\\}"),
                '\t' => out.push_str("\\tab "),
                c if (c as u32) < 0x80 => out.push(c),
                c if (c as u32) <= 0x7fff => out.push_str(&format!("\\u{}?", c as u32)),
                _ => out.push('?'),
            }
        }
    }
    let mut rtf = String::from(
        "{\\rtf1\\ansi\\ansicpg1252\\deff0\\deflang1033{\\fonttbl{\\f0\\fnil\\fcharset0 Courier New;}}\r\n\\viewkind4\\uc1\\pard\\f0\\fs18 ",
    );
    for line in text.split("\r\n").flat_map(|l| l.split('\n')) {
        escaped(line, &mut rtf);
        rtf.push_str("\\par\r\n");
    }
    rtf.push('}');
    rtf
}

fn fixed_bytes(s: &str, width: usize) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    b.truncate(width);
    b.resize(width, 0);
    b
}

/// The one-row `Compute Processes` table in the native compound schema
/// (`Process` S34, `Filename` S64, `File Date` S21, `File Size` i4, `File Version` S7,
/// `Arguments` S213, `Compute Time` S12, `Compute Time (ms)` i4). Times are zero: a real
/// duration would differ between repeated runs, and only the presence and shape of the
/// table are read back (RAS Commander `get_runtime_data`).
fn compute_processes_dataset() -> Dataset {
    let version = PRODUCER
        .strip_prefix("ras-commander-fast-unsteady ")
        .unwrap_or(PRODUCER);
    let mut fields: Vec<(&str, H5Type)> = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    // Native member order interleaves the two integers among the strings.
    let order: [(&str, H5Type, Option<&str>); 8] = [
        (
            "Process",
            H5Type::Str { len: 34 },
            Some("ras-commander-fast-unsteady"),
        ),
        ("Filename", H5Type::Str { len: 64 }, Some("fast-unsteady")),
        ("File Date", H5Type::Str { len: 21 }, Some("")),
        ("File Size", I32, None),
        ("File Version", H5Type::Str { len: 7 }, Some(version)),
        ("Arguments", H5Type::Str { len: 213 }, Some("")),
        (
            "Compute Time",
            H5Type::Str { len: 12 },
            Some("00:00:00.000"),
        ),
        ("Compute Time (ms)", I32, None),
    ];
    for (name, ty, value) in &order {
        fields.push((name, ty.clone()));
        match value {
            Some(s) => data.extend(fixed_bytes(s, ty.size() as usize)),
            None => data.extend(0i32.to_le_bytes()),
        }
    }
    contiguous(COMPUTE_PROCESSES, compound_type(&fields), &[1], data)
}

/// Present on `Results/Unsteady` of computed (non-placeholder) results: the datasets that are
/// still NaN or -1 because the engine does not compute them yet.
pub const NOT_COMPUTED_ATTR: &str = "Fast Unsteady Not Computed";

/// Computed values for a 1D cross-section plan (all node-major within a row).
#[derive(Debug, Clone)]
pub struct Values1d<'a> {
    /// Output rows x nodes.
    pub wse: &'a [f32],
    pub flow: &'a [f32],
    /// Cumulative flow volume (ft^3) per output row and node.
    pub flow_volume: &'a [f64],
    /// Per-node lateral inflow (cfs). An empty slice writes zeros.
    pub flow_lateral: &'a [f32],
    /// Computation steps (row 0 = simulation start) x 2.
    pub iterations: &'a [[i32; 2]],
    pub iteration_error: &'a [[f32; 2]],
    /// Elapsed double-precision hours of each computation row. Rows beyond the base steps come
    /// from critical-boundary time slicing; empty for the plain base-step clock.
    pub row_hours: &'a [f64],
    /// Computation row that ends each base step (index 0 = simulation start).
    pub base_rows: &'a [usize],
    /// Step length (seconds, float32) of each computation row; row 0 holds the base interval.
    pub row_step_s: &'a [f32],
    /// River, reach, station and name of every schematic node, for the node labels of HEC-RAS 6.6
    /// results. Empty for other releases, whose labels have no name.
    pub node_names: &'a [[String; 4]],
    /// Initial backwater and first computed step.
    pub start_wse: [&'a [f32]; 2],
    pub start_q: [&'a [f32]; 2],
    /// Envelopes per node: (value, companion, time in days).
    pub max_ws: Vec<(f32, f32, f32)>,
    pub min_ws: Vec<(f32, f32, f32)>,
    pub max_q: Vec<(f32, f32, f32)>,
    pub min_q: Vec<(f32, f32, f32)>,
    /// Channel and total velocity per output row (node-major).
    pub vch: &'a [f32],
    pub vtot: &'a [f32],
    /// Channel-velocity envelopes per node: (velocity, stage, flow, time in days).
    pub max_vel: Vec<(f32, f32, f32, f32)>,
    pub min_vel: Vec<(f32, f32, f32, f32)>,
    /// Velocity flow-distribution envelopes, nodes x slices (empty: not written).
    pub fd_max: &'a [f32],
    pub fd_min: &'a [f32],
    /// Per node iteration summaries (`Last Iteration`, `Maximum Iteration`).
    pub last_iteration: &'a [i32],
    pub max_iteration: &'a [i32],
    /// `Summary@Maximum WSEL Error`.
    pub max_wsel_error: f32,
    pub volume: VolumeAccounting,
    pub storage: Vec<StorageValues<'a>>,
    pub storage_connections: Vec<StorageConnectionValues<'a>>,
    pub pump: Option<PumpStationValues<'a>>,
    pub lateral_weir: Option<LateralWeirValues<'a>>,
    pub additional_lateral_weirs: Vec<LateralWeirValues<'a>>,
    /// DSS output blocks (`None`: not written).
    pub dss: Option<DssBlocks<'a>>,
    pub crossings: Vec<CrossingSeries<'a>>,
    pub inline: Vec<InlineSeries<'a>>,
    /// Warm-up steps run before the simulation start. Without warm-up native's clock starts at
    /// -0.0 (written as the first time value); with warm-up it reaches +0.0.
    pub warmup_steps: usize,
    pub restart_start: bool,
    /// Text for `Summary@Solution`.
    pub solution: String,
    /// Compute-messages text.
    pub messages: String,
}

/// `Summary/Volume Accounting` values (acre-ft, float32 as native writes them).
#[derive(Debug, Clone, Copy, Default)]
pub struct VolumeAccounting {
    pub error: f32,
    pub error_percent: f32,
    pub flux_in: f32,
    pub flow_us_in: f32,
    pub hydro_lat: f32,
    pub hydro_sa: f32,
    pub reach_start: f32,
    pub reach_end: f32,
    pub sa_start: f32,
    pub sa_end: f32,
    pub flux_out: f32,
    pub flow_ds_out: f32,
    pub diversions: f32,
    pub volume_start: f32,
    pub volume_end: f32,
    /// 2D precipitation excess `[acre-feet, inches over the physical cell area]`, when the plan
    /// carries rainfall. Native books the excess into the inflow as well.
    pub precipitation_excess: Option<[f32; 2]>,
}

/// The `DSS Hydrograph Output` and `DSS Profile Output` blocks: the stored series at the
/// `.b##` hydrograph and instantaneous-profile intervals.
#[derive(Debug, Clone)]
pub struct DssBlocks<'a> {
    /// Hydrograph nodes (zero-based) and their rows (nodes-major within a row).
    pub hydro_pointers: &'a [i32],
    pub hydro_sections: &'a [[String; 4]],
    pub hydro_stride: usize,
    pub hydro_wse: &'a [f32],
    pub hydro_flow: &'a [f32],
    pub hydro_volume: &'a [f64],
    /// Profile rows (all nodes).
    pub profile_stride: usize,
    pub profile_wse: &'a [f32],
    pub profile_flow: &'a [f32],
}

/// Builds the placeholder `Results` tree for a 1D cross-section plan.
///
/// `xs` holds (River, Reach, RS, Name) per cross section in geometry order.
pub fn placeholder_1d(b: &BundleSummary, xs: &[[String; 4]]) -> Result<ResultsTree, String> {
    build_1d(b, xs, None, None, None)
}

/// [`placeholder_1d`] capped at `truncated_end` when `--stop-after-hours` truncated the window.
pub fn placeholder_1d_through(
    b: &BundleSummary,
    xs: &[[String; 4]],
    truncated_end: Option<time::Instant>,
) -> Result<ResultsTree, String> {
    build_1d(b, xs, None, None, truncated_end)
}

/// Builds the `Results` tree for a 1D cross-section plan from computed values. Datasets the
/// engine does not compute stay NaN (integers -1) and are listed in [`NOT_COMPUTED_ATTR`].
pub fn computed_1d(
    b: &BundleSummary,
    xs: &[[String; 4]],
    v: &Values1d,
) -> Result<ResultsTree, String> {
    build_1d(b, xs, Some(v), None, None)
}

/// [`computed_1d`] capped at `truncated_end` when `--stop-after-hours` truncated the window.
pub fn computed_1d_through(
    b: &BundleSummary,
    xs: &[[String; 4]],
    v: &Values1d,
    truncated_end: Option<time::Instant>,
) -> Result<ResultsTree, String> {
    build_1d(b, xs, Some(v), None, truncated_end)
}

/// Computed cell stages in feet, one row per computation step including the initial state.
/// Within each row, ghost cells follow the real cells in native output order.
#[derive(Debug, Clone, Copy)]
pub struct CellStages<'a> {
    pub cells_per_row: usize,
    pub stages: &'a [f32],
}

/// Builds the cross-section results, adding the cell stages to the selected output blocks.
pub fn computed_fv1d(
    b: &BundleSummary,
    xs: &[[String; 4]],
    v: &Values1d,
    cells: CellStages<'_>,
) -> Result<ResultsTree, String> {
    computed_fv1d_through(b, xs, v, cells, None)
}

/// [`computed_fv1d`] capped at `truncated_end` when `--stop-after-hours` truncated the window.
pub fn computed_fv1d_through(
    b: &BundleSummary,
    xs: &[[String; 4]],
    v: &Values1d,
    cells: CellStages<'_>,
    truncated_end: Option<time::Instant>,
) -> Result<ResultsTree, String> {
    let mut tree = build_1d(b, xs, Some(v), Some(cells), truncated_end)?;
    tree.hard_links.push((
        format!("{COMPUTATION_GLOBAL}/Cross Section Only"),
        format!("{UNSTEADY}/Geometry Info/Cross Section Only"),
    ));
    if v.dss.is_some() {
        tree.hard_links.push((
            format!("{UNSTEADY}/Output/Output Blocks/DSS Hydrograph Output/Summary Output"),
            BASE_SUMMARY.into(),
        ));
    }
    Ok(tree)
}

fn write_cell_stages(
    tree: &mut ResultsTree,
    time_series: &str,
    cells: CellStages<'_>,
    stride: usize,
    rows: u64,
) {
    let stages: Vec<f32> = cells
        .stages
        .chunks_exact(cells.cells_per_row)
        .step_by(stride)
        .flatten()
        .copied()
        .collect();
    tree.datasets.push(f32_dataset(
        &format!("{time_series}/Cross Sections/Cells"),
        &[rows, cells.cells_per_row as u64],
        &stages,
        Vec::new(),
    ));
}

/// Datasets a computed result still leaves NaN or -1.
pub const NOT_COMPUTED: &[&str] = &[];

fn build_1d(
    b: &BundleSummary,
    xs: &[[String; 4]],
    vals: Option<&Values1d>,
    cells: Option<CellStages<'_>>,
    truncated_end: Option<time::Instant>,
) -> Result<ResultsTree, String> {
    let p = &b.plan;
    let start = time::parse_datetime(&p.simulation_start)?;
    let end = match truncated_end {
        Some(cap_end) => cap_end,
        None => time::parse_datetime(&p.simulation_end)?,
    };
    let out_step = time::parse_interval(&p.output_interval)?;
    let comp_step = time::parse_interval(&p.computation_interval)?;
    let out_axis = if truncated_end.is_some()
        || b.ruleset == Some(fast_unsteady_bundle::ruleset::RuleSet::Hecras66)
    {
        time::axis_within(start, end, out_step)?
    } else {
        time::axis(start, end, out_step)?
    };
    let comp_axis = time::axis(start, end, comp_step)?;
    let n = xs.len() as u64;
    let nt = out_axis.len() as u64;
    // Critical-boundary slices add computation rows between base steps.
    let sliced = vals.filter(|v| v.row_hours.len() > comp_axis.len());
    let nc = sliced.map_or(comp_axis.len(), |v| v.row_hours.len()) as u64;
    if let Some(cells) = cells
        && (sliced.is_some()
            || cells.cells_per_row == 0
            || comp_axis.len().checked_mul(cells.cells_per_row) != Some(cells.stages.len()))
    {
        return Err(format!(
            "finite-volume cell stages have {} values, expected {nc} rows of {}",
            cells.stages.len(),
            cells.cells_per_row
        ));
    }
    // Elapsed time in days. On JH p04 the native values equal a running sum of the computation
    // step in hours, divided by 24, and the output-interval axis samples that series; this
    // reproduces both native axes bit for bit. Simple products (k x step / 86400) differ in the
    // last bits. An output interval that is not a whole number of computation steps is refused
    // until its native behaviour is observed.
    if out_step % comp_step != 0 {
        return Err(format!(
            "output interval {out_step} s is not a multiple of the computation interval {comp_step} s"
        ));
    }
    let initial_clock = if vals.is_some_and(|x| x.warmup_steps == 0) {
        -0.0
    } else {
        0.0
    };
    let comp_days = time::fixed_step_days(comp_axis.len(), comp_step as f64, initial_clock);
    // Each computation row carries its own clock; base steps sample the row that ends them.
    type Clock = (Vec<f64>, Vec<f64>, Vec<String>, Vec<f32>);
    let (base_days, row_days, row_stamps, base_step_s): Clock = match sliced {
        None => (
            comp_days.clone(),
            comp_days,
            comp_axis.iter().map(|&x| time::stamp_ms(x)).collect(),
            {
                // Row 0 ends the warm-up, whose step can be shorter than the computation step.
                let mut steps = vec![comp_step as f32; comp_axis.len()];
                if let (Some(first), Some(&s)) =
                    (steps.first_mut(), vals.and_then(|v| v.row_step_s.first()))
                {
                    *first = s;
                }
                steps
            },
        ),
        Some(v) => {
            if v.base_rows.len() != comp_axis.len() {
                return Err(format!(
                    "{} base-step rows for {} base steps",
                    v.base_rows.len(),
                    comp_axis.len()
                ));
            }
            let mut days: Vec<f64> = v.row_hours.iter().map(|h| h / 24.0).collect();
            if v.warmup_steps == 0 {
                days[0] = -0.0;
            }
            let stamps = v
                .row_hours
                .iter()
                .map(|h| time::stamp_ms_at(start, (h * 3_600_000.0).round() as i64))
                .collect();
            if v.row_step_s.len() != v.row_hours.len() {
                return Err("computation rows and step lengths differ in count".into());
            }
            (
                v.base_rows.iter().map(|&r| days[r]).collect(),
                days,
                stamps,
                v.base_rows.iter().map(|&r| v.row_step_s[r]).collect(),
            )
        }
    };
    let comp_days = base_days;
    let stride = (out_step / comp_step) as usize;
    let out_days: Vec<f64> = comp_days.iter().step_by(stride).copied().collect();
    debug_assert_eq!(out_days.len(), out_axis.len());
    let nan32 = |len: u64| vec![f32::NAN; len as usize];
    let mut t = ResultsTree::default();

    t.group("Results", Vec::new());
    t.group(
        UNSTEADY,
        vec![
            attr_str("Plan Title", &p.plan_title),
            attr_str("Program Name", "ras-commander-fast-unsteady"),
            attr_str("Program Version", PRODUCER),
            attr_str("Project File Name", &p.project_filename),
            attr_str("Project Title", &p.project_title),
            attr_str("Short ID", &p.plan_short_id),
            attr_str(
                "Simulation Time Window",
                &format!(
                    "{} to {}",
                    time::hec_window_time(start),
                    time::hec_window_time(end)
                ),
            ),
            attr_str("Type of Run", "Unsteady Flow Analysis"),
            attr_str(PRODUCER_ATTR, PRODUCER),
        ],
    );
    if vals.is_none() {
        t.groups[1].1.push(attr_str(PLACEHOLDER_ATTR, "TRUE"));
    } else if !NOT_COMPUTED.is_empty() {
        t.groups[1]
            .1
            .push(attr_str(NOT_COMPUTED_ATTR, &NOT_COMPUTED.join(", ")));
    }

    // Geometry Info.
    let gi = format!("{UNSTEADY}/Geometry Info");
    t.group(&gi, Vec::new());
    t.datasets.push(compound_strings_dataset(
        &format!("{gi}/Cross Section Attributes"),
        XS_ATTR_FIELDS,
        &xs_attrs(xs),
    ));
    t.datasets.push(string_dataset(
        &format!("{gi}/Cross Section Only"),
        42,
        &xs_only(xs),
        false,
    ));
    let mut reach_nodes = node_info(xs);
    if let Some(v) = vals {
        let prefix = v.storage.len() + v.storage_connections.len() + usize::from(v.pump.is_some());
        if v.additional_lateral_weirs.is_empty()
            && let Some(weir) = &v.lateral_weir
        {
            reach_nodes.insert(weir.after_node + 1, format!("{} LS", weir.name));
        }
        crossings::insert_nodes(
            &mut reach_nodes,
            &v.crossings,
            v.lateral_weir
                .iter()
                .chain(&v.additional_lateral_weirs)
                .filter(|_| !v.additional_lateral_weirs.is_empty()),
            &v.inline,
            prefix,
        )?;
        crossings::write(&mut t, &v.crossings, v.dss.is_some())?;
        for s in &v.inline {
            inline_structure::write(&mut t, s, v.dss.is_some())?;
        }
    }
    let mut nodes = vals
        .into_iter()
        .flat_map(|v| v.storage.iter())
        .map(|p| format!("{} SA", p.name))
        .chain(
            vals.into_iter()
                .flat_map(|v| v.storage_connections.iter())
                .map(|p| format!("{} SC", p.name)),
        )
        .chain(vals.into_iter().filter_map(|v| v.pump.as_ref()).map(|p| {
            // A pump between cross sections is listed by its name alone.
            if p.inlet_pool.is_empty() {
                p.name.to_owned()
            } else {
                format!("{} SA", p.name)
            }
        }))
        .chain(reach_nodes)
        .collect::<Vec<_>>();
    if let Some(v) = vals.filter(|v| !v.node_names.is_empty()) {
        named_nodes(&mut nodes, v.node_names);
    }
    t.datasets.push(string_dataset(
        &format!("{gi}/Node Info"),
        132,
        &nodes,
        false,
    ));

    // Base Output: time axis and cross-section time series.
    t.group(&format!("{UNSTEADY}/Output"), Vec::new());
    t.group(&format!("{UNSTEADY}/Output/Output Blocks"), Vec::new());
    t.group(
        BASE_OUTPUT,
        vec![attr_str_array(
            "Output Block Name",
            32,
            &[1],
            &["Base Output"],
        )],
    );
    t.group(BASE_TS, Vec::new());
    let mut time_attrs = vec![attr_i32_array("Number of actual Time Steps", &[nt as i32])];
    time_attrs.push(attr_str("Time", "days"));
    t.datasets.push(f64_dataset(
        &format!("{BASE_TS}/Time"),
        &[nt],
        &out_days,
        time_attrs,
    ));
    t.datasets.push(string_dataset(
        &format!("{BASE_TS}/Time Date Stamp"),
        19,
        &out_axis.iter().map(|&x| time::stamp(x)).collect::<Vec<_>>(),
        true,
    ));
    t.datasets.push(string_dataset(
        &format!("{BASE_TS}/Time Date Stamp (ms)"),
        22,
        &out_axis
            .iter()
            .map(|&x| time::stamp_ms(x))
            .collect::<Vec<_>>(),
        true,
    ));
    // The length of the computation step that ends each output time (seconds).
    let out_step_s: Vec<f32> = base_step_s.iter().step_by(stride).copied().collect();
    t.datasets.push(f32_dataset(
        &format!("{BASE_TS}/Time Step"),
        &[nt],
        &out_step_s,
        vec![attr_str("Time Step", "Seconds")],
    ));

    let xs_ts = format!("{BASE_TS}/Cross Sections");
    let pointers: Vec<i32> = (1..=n as i32).collect();
    t.group(&xs_ts, vec![attr_i32_array("Node Pointers", &pointers)]);
    t.datasets.push(compound_strings_dataset(
        &format!("{xs_ts}/Cross Section Attributes"),
        XS_ATTR_FIELDS,
        &xs_attrs(xs),
    ));
    t.datasets.push(string_dataset(
        &format!("{xs_ts}/Cross Section Only"),
        42,
        &xs_only(xs),
        false,
    ));
    let series = |name: &str, units: &str| -> Vec<Attr> {
        vec![
            attr_f32("Maximum Value of Data Set", f32::NAN),
            attr_f32("Minimum Value of Data Set", f32::NAN),
            attr_str_array("Variable", 32, &[2], &[name, units]),
            attr_str("Variable Name", name),
            attr_str("Variable Units", units),
        ]
    };
    let shape = [nt, n];
    let filled = |d: Option<&[f32]>| -> Result<Vec<f32>, String> {
        match d {
            Some(d) => {
                if d.len() as u64 != nt * n {
                    return Err(format!(
                        "computed series has {} values, expected {nt} x {n}",
                        d.len()
                    ));
                }
                Ok(d.to_vec())
            }
            None => Ok(nan32(nt * n)),
        }
    };
    let wse = filled(vals.map(|v| v.wse))?;
    let flow = filled(vals.map(|v| v.flow))?;
    let with_range = |name: &str, units: &str, d: &[f32]| -> Vec<Attr> {
        let mut a = series(name, units);
        if vals.is_some() {
            let (lo, hi) = d
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &x| {
                    (l.min(x), h.max(x))
                });
            a[0] = attr_f32("Maximum Value of Data Set", hi);
            a[1] = attr_f32("Minimum Value of Data Set", lo);
        }
        a
    };
    t.datasets.push(f32_dataset(
        &format!("{xs_ts}/Water Surface"),
        &shape,
        &wse,
        with_range("Stage", "Feet", &wse),
    ));
    t.datasets.push(f32_dataset(
        &format!("{xs_ts}/Flow"),
        &shape,
        &flow,
        with_range("Flow", "cfs", &flow),
    ));
    t.datasets.push(f32_dataset(
        &format!("{xs_ts}/Flow Lateral"),
        &shape,
        &match vals {
            Some(v) if v.flow_lateral.len() as u64 == nt * n => v.flow_lateral.to_vec(),
            Some(_) => vec![0.0; (nt * n) as usize],
            None => nan32(nt * n),
        },
        vec![attr_str("Lateral Flow", "cfs")],
    ));
    t.datasets.push(f64_dataset(
        &format!("{xs_ts}/Flow Volume Cumulative"),
        &shape,
        &match vals {
            Some(v) if v.flow_volume.len() as u64 == nt * n => v.flow_volume.to_vec(),
            Some(_) => return Err("flow volume has the wrong length".into()),
            None => vec![f64::NAN; (nt * n) as usize],
        },
        vec![attr_str("Cumulative Volumetric Flow", "Feet^3")],
    ));
    let vch = filled(vals.map(|v| v.vch))?;
    let vtot = filled(vals.map(|v| v.vtot))?;
    t.datasets.push(f32_dataset(
        &format!("{xs_ts}/Velocity Channel"),
        &shape,
        &vch,
        vec![attr_str("Velocity", "ft/s")],
    ));
    t.datasets.push(f32_dataset(
        &format!("{xs_ts}/Velocity Total"),
        &shape,
        &vtot,
        vec![attr_str("Velocity", "ft/s")],
    ));

    // Summary Output (envelopes).
    t.group(BASE_SUMMARY, Vec::new());
    let xs_sum = format!("{BASE_SUMMARY}/Cross Sections");
    t.group(&xs_sum, Vec::new());
    for (name, rows) in [
        (
            "Maximum Water Surface",
            &[
                ("Max WSEL", "ft"),
                ("Flow at Max WSEL", "cfs"),
                ("Time at Max WSEL", "days"),
            ][..],
        ),
        (
            "Minimum Water Surface",
            &[
                ("Min WSEL", "ft"),
                ("Flow at Min WSEL", "cfs"),
                ("Time at Min WSEL", "days"),
            ][..],
        ),
        (
            "Maximum Flow",
            &[
                ("Max Flow", "cfs"),
                ("WSEL at Max Flow", "ft"),
                ("Time at Max Flow", "days"),
            ][..],
        ),
        (
            "Minimum Flow",
            &[
                ("Min Flow", "cfs"),
                ("WSEL at Min Flow", "ft"),
                ("Time at Min Flow", "days"),
            ][..],
        ),
        (
            "Maximum Channel Velocity",
            &[
                ("Max Velocity", "ft/s"),
                ("Stage at Max Vel", "ft"),
                ("Flow at Max Vel", "cfs"),
                ("Time at Max Vel", "days"),
            ][..],
        ),
        (
            "Minimum Channel Velocity",
            &[
                ("Min Velocity", "ft/s"),
                ("Stage at Min Vel", "ft"),
                ("Flow at Min Vel", "cfs"),
                ("Time at Min Vel", "days"),
            ][..],
        ),
    ] {
        let r = rows.len() as u64;
        let env = vals.and_then(|v| match name {
            "Maximum Water Surface" => Some(&v.max_ws),
            "Minimum Water Surface" => Some(&v.min_ws),
            "Maximum Flow" => Some(&v.max_q),
            "Minimum Flow" => Some(&v.min_q),
            _ => None,
        });
        let vel = vals.and_then(|v| match name {
            "Maximum Channel Velocity" => Some(&v.max_vel),
            "Minimum Channel Velocity" => Some(&v.min_vel),
            _ => None,
        });
        let data = match (env, vel) {
            (Some(e), _) => {
                let mut d = Vec::with_capacity(3 * e.len());
                d.extend(e.iter().map(|x| x.0));
                d.extend(e.iter().map(|x| x.1));
                d.extend(e.iter().map(|x| x.2));
                d
            }
            (None, Some(e)) => {
                let mut d = Vec::with_capacity(4 * e.len());
                d.extend(e.iter().map(|x| x.0));
                d.extend(e.iter().map(|x| x.1));
                d.extend(e.iter().map(|x| x.2));
                d.extend(e.iter().map(|x| x.3));
                d
            }
            (None, None) => nan32(r * n),
        };
        t.datasets.push(f32_dataset(
            &format!("{xs_sum}/{name}"),
            &[r, n],
            &data,
            vec![variable_unit(rows)],
        ));
    }
    // Velocity distribution across the 19 conveyance slices of each section, per native layout.
    for (name, label) in [
        ("Maximum Velocity Flow Distribution", "Max Velocity"),
        ("Minimum Velocity Flow Distribution", "Min Velocity"),
    ] {
        let d = vals.map(|v| {
            if name.starts_with("Max") {
                v.fd_max
            } else {
                v.fd_min
            }
        });
        let (slices, data) = match d {
            Some(d) if !d.is_empty() => (d.len() as u64 / n.max(1), d.to_vec()),
            _ => (VELOCITY_SLICES, nan32(n * VELOCITY_SLICES)),
        };
        t.datasets.push(f32_dataset(
            &format!("{xs_sum}/{name}"),
            &[n, slices],
            &data,
            vec![variable_unit(&[(label, "ft/s")])],
        ));
    }
    for (name, what, units) in [
        ("Starting Differences WSE", "WSE", "ft"),
        ("Starting Differences Q", "Flow", "cfs"),
    ] {
        if vals.is_some_and(|v| v.restart_start) {
            break;
        }
        let data = match vals {
            Some(v) => {
                let (r0, r1) = if what == "WSE" {
                    (v.start_wse[0], v.start_wse[1])
                } else {
                    (v.start_q[0], v.start_q[1])
                };
                let mut d = Vec::with_capacity(3 * r0.len());
                d.extend_from_slice(r0);
                d.extend_from_slice(r1);
                d.extend(r1.iter().zip(r0).map(|(a, b)| a - b));
                d
            }
            None => nan32(3 * n),
        };
        t.datasets.push(f32_dataset(
            &format!("{xs_sum}/{name}"),
            &[3, n],
            &data,
            vec![
                attr_str("Row0", &format!("Initial Backwater {what}")),
                attr_str("Row1", &format!("First Time Step {what}")),
                attr_str("Row2", "Difference"),
                attr_str("Units", units),
            ],
        ));
    }
    let per_node = |d: Option<&[i32]>| -> Vec<i32> {
        match d {
            Some(d) if d.len() as u64 == n => d.to_vec(),
            _ => vec![-1; n as usize],
        }
    };
    t.datasets.push(i32_dataset(
        &format!("{xs_sum}/Maximum Iteration"),
        &[n],
        &per_node(vals.map(|v| v.max_iteration)),
        vec![attr_str(
            "Cross Section",
            "Maximum iterations for the given XS",
        )],
    ));
    t.datasets.push(i32_dataset(
        &format!("{xs_sum}/Last Iteration"),
        &[n],
        &per_node(vals.map(|v| v.last_iteration)),
        vec![attr_str(
            "Cross Section",
            "Last XS to converge plus maximum iterations",
        )],
    ));

    // Computation block (per computation step).
    t.group(
        &format!("{UNSTEADY}/Output/Output Blocks/Computation Block"),
        Vec::new(),
    );
    t.group(COMPUTATION_GLOBAL, Vec::new());
    t.datasets.push(f64_dataset(
        &format!("{COMPUTATION_GLOBAL}/Time"),
        &[nc],
        &row_days,
        Vec::new(),
    ));
    t.datasets.push(string_dataset(
        &format!("{COMPUTATION_GLOBAL}/Time Date Stamp (ms)"),
        22,
        &row_stamps,
        true,
    ));
    if let Some(v) = vals
        && (v.iterations.len() as u64 != nc || v.iteration_error.len() as u64 != nc)
    {
        return Err(format!(
            "computation block has {} rows, expected {nc}",
            v.iterations.len()
        ));
    }
    t.datasets.push(f32_dataset(
        &format!("{COMPUTATION_GLOBAL}/1D Iteration Error"),
        &[nc, 2],
        &vals.map_or_else(
            || nan32(nc * 2),
            |v| v.iteration_error.iter().flatten().copied().collect(),
        ),
        vec![attr_str_array(
            "Variables",
            32,
            &[2],
            &["1D Iteration Error ft", "1D Iteration Error cfs"],
        )],
    ));
    t.datasets.push(i32_dataset(
        &format!("{COMPUTATION_GLOBAL}/1D Iterations"),
        &[nc, 2],
        &vals.map_or_else(
            || vec![-1; (nc * 2) as usize],
            |v| v.iterations.iter().flatten().copied().collect(),
        ),
        vec![attr_str_array(
            "Variables",
            32,
            &[2],
            &["Number of Iterations", "Cross Section pointer"],
        )],
    ));

    // Summary and volume accounting.
    let cores = b
        .plan_parameters
        .get("1D Cores")
        .and_then(|v| v.as_i64())
        .unwrap_or(1) as i32;
    t.group(
        &format!("{UNSTEADY}/Summary"),
        vec![
            attr_str("Computation Time DSS", "00:00:00"),
            attr_str("Computation Time Total", "00:00:00"),
            attr_f32(
                "Maximum WSEL Error",
                vals.map_or(f32::NAN, |v| v.max_wsel_error),
            ),
            attr_i32("Maximum number of cores", cores.max(1)),
            attr_str("Run Time Window", "not recorded (placeholder)"),
            attr_str(
                "Solution",
                vals.map_or(PLACEHOLDER_SOLUTION, |v| v.solution.as_str()),
            ),
            attr_f32("Time Solution Went Unstable", f32::NAN),
            attr_str("Time Stamp Solution Went Unstable", "Not Applicable"),
        ],
    );
    let va = format!("{UNSTEADY}/Summary/Volume Accounting");
    let vacc = vals.map(|v| v.volume);
    let vf = |f: fn(&VolumeAccounting) -> f32| vacc.as_ref().map_or(f32::NAN, f);
    let mut va_attrs: Vec<Attr> = vec![
        attr_f32("Error", vf(|v| v.error)),
        attr_f32("Error Percent", vf(|v| v.error_percent)),
        attr_f32("Total Boundary Flux of Water In", vf(|v| v.flux_in)),
        attr_f32("Total Boundary Flux of Water Out", vf(|v| v.flux_out)),
        attr_f32("Volume Ending", vf(|v| v.volume_end)),
        attr_f32("Volume Starting", vf(|v| v.volume_start)),
    ];
    va_attrs.push(attr_str("Vol Accounting in", "Acre Feet"));
    t.group(&va, va_attrs);
    // Native writes negative zero for unused diversion and groundwater terms.
    let z = |x: f32| if vacc.is_some() { x } else { f32::NAN };
    let mut va1: Vec<Attr> = vec![
        attr_f32("Diversions", vacc.map_or(-0.0, |v| v.diversions)),
        attr_f32("Flow DS Out", vf(|v| v.flow_ds_out)),
        attr_f32("Flow US In", vf(|v| v.flow_us_in)),
        attr_f32("Groundwater", z(-0.0)),
        attr_f32("Hydro Lat", vf(|v| v.hydro_lat)),
        attr_f32("Hydro SA", vf(|v| v.hydro_sa)),
        attr_f32("Precip Excess (acre feet)", z(0.0)),
        attr_f32("Reach Final 1D", vf(|v| v.reach_end)),
        attr_f32("Reach Start 1D", vf(|v| v.reach_start)),
        attr_f32("SA Final", vf(|v| v.sa_end)),
        attr_f32("SA Starting", vf(|v| v.sa_start)),
    ];
    va1.push(attr_str("Vol Accounting in", "Acre Feet"));
    t.group(&format!("{va}/Volume Accounting 1D"), va1);

    if let Some(cells) = cells {
        write_cell_stages(&mut t, BASE_TS, cells, stride, nt);
    }
    if let Some(d) = vals.and_then(|v| v.dss.as_ref()) {
        dss_blocks(&mut t, xs, d, &comp_days, &comp_axis, &base_step_s, cells)?;
    }

    if let Some(v) = vals {
        storage::write(&mut t, &v.storage, &v.storage_connections, v.pump.as_ref());
        if let Some(pump) = &v.pump
            && let Some(rules) = &pump.rules
        {
            inline_structure::write_rules(&mut t, pump.name, rules, pump.samples[0].len())?;
        }
        for weir in v.lateral_weir.iter().chain(&v.additional_lateral_weirs) {
            weir.write(
                &mut t,
                &[
                    BASE_TS.into(),
                    format!(
                        "{UNSTEADY}/Output/Output Blocks/DSS Hydrograph Output/Unsteady Time Series"
                    ),
                    format!(
                        "{UNSTEADY}/Output/Output Blocks/DSS Profile Output/Unsteady Time Series"
                    ),
                ],
            );
            if let Some(rules) = &weir.rules {
                inline_structure::write_rules(
                    &mut t,
                    weir.name,
                    rules,
                    weir.cadences[0].structure.len(),
                )?;
            }
        }
    }

    // Compute messages (native writes these from the run log).
    t.group("Results/Summary", Vec::new());
    let msg = match vals {
        Some(v) => v.messages.clone(),
        None => format!(
            "{PRODUCER}\r\n{PLACEHOLDER_SOLUTION}\r\nPlan: {} ({})\r\nNo hydraulic computation was performed; every result value is NaN.\r\n",
            p.plan_name, p.plan_short_id
        ),
    };
    t.datasets.push(string_dataset(
        "Results/Summary/Compute Messages (text)",
        msg.len() as u32,
        std::slice::from_ref(&msg),
        true,
    ));
    Ok(t)
}

/// Writes the `DSS Hydrograph Output` and `DSS Profile Output` blocks (native layout: the same
/// time-series groups as `Base Output`, the data-set range attributes left NaN).
fn dss_blocks(
    t: &mut ResultsTree,
    xs: &[[String; 4]],
    d: &DssBlocks,
    comp_days: &[f64],
    comp_axis: &[time::Instant],
    base_step_s: &[f32],
    cells: Option<CellStages<'_>>,
) -> Result<(), String> {
    let all: Vec<i32> = (1..=xs.len() as i32).collect();
    for (block, stride, pointers, sections, wse, flow, vol) in [
        (
            "DSS Hydrograph Output",
            d.hydro_stride,
            d.hydro_pointers,
            d.hydro_sections,
            d.hydro_wse,
            d.hydro_flow,
            Some(d.hydro_volume),
        ),
        (
            "DSS Profile Output",
            d.profile_stride,
            &all[..],
            xs,
            d.profile_wse,
            d.profile_flow,
            None,
        ),
    ] {
        if stride == 0 {
            return Err(format!("{block}: output stride must be positive"));
        }
        let nt = comp_days.len().div_ceil(stride) as u64;
        let nn = sections.len() as u64;
        if wse.len() as u64 != nt * nn || flow.len() as u64 != nt * nn {
            return Err(format!(
                "{block}: {} values, expected {nt} x {nn}",
                wse.len()
            ));
        }
        let root = format!("{UNSTEADY}/Output/Output Blocks/{block}");
        t.group(
            &root,
            vec![attr_str_array("Output Block Name", 32, &[1], &[block])],
        );
        let ts = format!("{root}/Unsteady Time Series");
        t.group(&ts, Vec::new());
        if let Some(cells) = cells {
            write_cell_stages(t, &ts, cells, stride, nt);
        }
        let days: Vec<f64> = comp_days.iter().step_by(stride).copied().collect();
        let axis: Vec<time::Instant> = comp_axis.iter().step_by(stride).copied().collect();
        t.datasets.push(f64_dataset(
            &format!("{ts}/Time"),
            &[nt],
            &days,
            vec![
                attr_i32_array("Number of actual Time Steps", &[nt as i32]),
                attr_str("Time", "days"),
            ],
        ));
        t.datasets.push(string_dataset(
            &format!("{ts}/Time Date Stamp"),
            19,
            &axis.iter().map(|&x| time::stamp(x)).collect::<Vec<_>>(),
            true,
        ));
        t.datasets.push(string_dataset(
            &format!("{ts}/Time Date Stamp (ms)"),
            22,
            &axis.iter().map(|&x| time::stamp_ms(x)).collect::<Vec<_>>(),
            true,
        ));
        t.datasets.push(f32_dataset(
            &format!("{ts}/Time Step"),
            &[nt],
            &base_step_s
                .iter()
                .step_by(stride)
                .copied()
                .collect::<Vec<_>>(),
            vec![attr_str("Time Step", "Seconds")],
        ));
        let xsg = format!("{ts}/Cross Sections");
        t.group(&xsg, vec![attr_i32_array("Node Pointers", pointers)]);
        t.datasets.push(compound_strings_dataset(
            &format!("{xsg}/Cross Section Attributes"),
            XS_ATTR_FIELDS,
            &xs_attrs(sections),
        ));
        t.datasets.push(string_dataset(
            &format!("{xsg}/Cross Section Only"),
            42,
            &xs_only(sections),
            false,
        ));
        let series = |name: &str, units: &str| -> Vec<Attr> {
            vec![
                attr_f32("Maximum Value of Data Set", f32::NAN),
                attr_f32("Minimum Value of Data Set", f32::NAN),
                attr_str_array("Variable", 32, &[2], &[name, units]),
                attr_str("Variable Name", name),
                attr_str("Variable Units", units),
            ]
        };
        t.datasets.push(f32_dataset(
            &format!("{xsg}/Flow"),
            &[nt, nn],
            flow,
            series("Flow", "cfs"),
        ));
        if let Some(vol) = vol {
            t.datasets.push(f64_dataset(
                &format!("{xsg}/Flow Volume Cumulative"),
                &[nt, nn],
                vol,
                vec![attr_str("Cumulative Volumetric Flow", "Feet^3")],
            ));
        }
        t.datasets.push(f32_dataset(
            &format!("{xsg}/Water Surface"),
            &[nt, nn],
            wse,
            series("Stage", "Feet"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::named_nodes;

    /// The labels of BaldEagleDamBrk p04 in HEC-RAS 6.6 results.
    #[test]
    fn node_labels_of_6_6_hold_the_node_name() {
        let names = [
            ["", "", "", "190"],
            ["Bald Eagle Cr.", "Lock Haven", "136948", "Low Water Bridge"],
            ["Bald Eagle Cr.", "Lock Haven", "136000", ""],
        ]
        .map(|row| row.map(String::from));
        let mut labels = [
            "190 SA",
            "Bald Eagle Cr. Lock Haven 136948 XS",
            "Bald Eagle Cr. Lock Haven 136000 XS",
        ]
        .map(String::from);
        named_nodes(&mut labels, &names);
        let expected = [
            "190 SA",
            "Bald Eagle Cr. Lock Haven 136948Low Water Bridge XS",
            "Bald Eagle Cr. Lock Haven 136000 XS",
        ];
        for (label, expected) in labels.iter().zip(expected) {
            assert_eq!(label.len(), 64);
            assert_eq!(label.trim_end(), expected);
        }
    }
}
