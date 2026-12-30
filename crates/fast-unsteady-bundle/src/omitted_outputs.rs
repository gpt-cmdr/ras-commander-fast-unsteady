//! Outputs a plan requests that fast-unsteady does not produce.
//!
//! The engine never reads plan text. It reads the pre-solve plan HDF, the `.b##` boundary
//! sidecar and the `.x##` execution sidecar, and writes the results HDF. Five families of plan
//! outputs lie outside that contract, and two families of results-HDF datasets are left out. The
//! engine neither writes them nor refuses the plan, so without this module the omission is
//! silent:
//!
//! | family | what the plan asks for | where the request is visible |
//! |---|---|---|
//! | `restart_write` | a restart / initial-conditions file | `.b##` `Write Restart File`; plan text `Write IC File*` |
//! | `dss_output` | the project `.dss` output file, or the part of it that has no writer | `.b##` `Write DSS File` |
//! | `write_detailed` | detailed computation output | plan text `Write Detailed` |
//! | `computation_level_output` | computation-level output | plan text `Computation Level Output *` |
//! | `hdf_additional_output` | extra 2D result variables | plan HDF `Plan Parameters` `HDF Additional Output Variables` |
//! | `connection_output` | `Structure Variables` of a same-mesh connection without gates or centerline profile | plan HDF `Geometry/Structures/Attributes` |
//! | `encroachment_output` | the unsteady encroachment analysis results (`Results/Unsteady/Unsteady Encroachment*`) | plan HDF `Plan Data/Encroachments` |
//!
//! The plan HDF carries only the last three of these requests: its `Plan Parameters` and
//! `Plan Information` attributes otherwise hold solver and identity settings. The `.b##` Job
//! Control block is part of the bundle and always present. The plan text `<stem>.p##` is not
//! part of the bundle, so it is read only when it sits beside the plan HDF. When it is absent the
//! two plan-text families cannot be checked, and the record says so in `unchecked` rather than
//! reporting nothing.
//!
//! [`detect`] returns the record. A run with a non-empty `entries` list still runs; the CLI
//! writes the record and warns on stderr for every entry. It exits with [`WARNING_EXIT_CODE`]
//! when any entry is present, whatever its family ([`OmittedOutputs::exit_code`]); a `dss_output`
//! entry alone also exits with it. Parity credit is limited to the results HDF
//! ([`PARITY_SCOPE`]).

use crate::Bundle;
use crate::hdf::Value;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Version of the record layout. A change to a field name or meaning bumps the number.
pub const SCHEMA: &str = "fast-unsteady-omitted-outputs/v1";

/// Process exit code of a run that completed with omitted outputs. It is distinct from the
/// codes 0 (success), 1 (I/O or runtime error), 2 (invalid input) and 3 (refused).
pub const WARNING_EXIT_CODE: u8 = 4;

/// What parity claims cover on a run with omitted outputs.
pub const PARITY_SCOPE: &str = "results_hdf_only";

/// File-name suffix of the sidecar record the CLI writes beside `--out`.
pub const SIDECAR_SUFFIX: &str = ".omitted_outputs.json";

pub const FAMILY_RESTART_WRITE: &str = "restart_write";
pub const FAMILY_DSS_OUTPUT: &str = "dss_output";
pub const FAMILY_WRITE_DETAILED: &str = "write_detailed";
pub const FAMILY_COMPUTATION_LEVEL_OUTPUT: &str = "computation_level_output";
pub const FAMILY_HDF_ADDITIONAL_OUTPUT: &str = "hdf_additional_output";
pub const FAMILY_CONNECTION_OUTPUT: &str = "connection_output";
pub const FAMILY_ENCROACHMENT_OUTPUT: &str = "encroachment_output";

// HEC-RAS 7.0.2 writes `Results/Unsteady/Unsteady Encroachment` (`Base Input`, `Conv Max Water
// Surface`, `Results`) and `Unsteady Encroachment Trials` (eight datasets) for a plan with
// encroachment inputs (UnsteadyEncroachment p03).
const REASON_ENCROACHMENT_OUTPUT: &str = "fast-unsteady does not write the unsteady encroachment \
analysis results (`Results/Unsteady/Unsteady Encroachment` and `Unsteady Encroachment Trials`) \
of this plan. The encroached run itself is solved and written; the other datasets in the \
results HDF are not affected.";

/// Reference line and reference point series. Listed only for a plan admitted with them.
pub const FAMILY_REFERENCE_OUTPUT: &str = "reference_output";

/// The `output` names of [`FAMILY_REFERENCE_OUTPUT`].
pub const REFERENCE_LINES_OUTPUT: &str = "reference_lines";
pub const REFERENCE_POINTS_OUTPUT: &str = "reference_points";
const REASON_REFERENCE_OUTPUT: &str = "this run does not write the reference line or reference \
point series the plan requests: its route has no writer for them, or \
FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT is 0. The other datasets in the results HDF are not affected.";

const SOURCE_BOUNDARY_SIDECAR: &str = "boundary_sidecar";
const SOURCE_PLAN_TEXT: &str = "plan_text";
const SOURCE_PLAN_HDF: &str = "plan_hdf";

/// The plan HDF `Plan Parameters` attribute that names extra 2D result variables.
const HDF_ADDITIONAL_OUTPUT_KEY: &str = "HDF Additional Output Variables";

/// The plan HDF structure table read for same-mesh connections without gates.
const STRUCTURES: &str = "Geometry/Structures/Attributes";
const GATE_GROUPS: &str = "Geometry/Structures/Gate Groups/Attributes";
const TABLES: &str = "Geometry/Structures/Table Info";
const PROFILE_COUNT: &str = "Centerline Profile (Count)";

const REASON_RESTART_WRITE: &str = "fast-unsteady did not write the restart or initial-conditions \
file this plan requests (only the qualified 1D finite-difference form has a writer; the \
`restart_write` block of the solve receipt carries a typed refusal when the writer declined). \
The file is not produced, so a later plan that starts from it will not find it. The results HDF \
is not affected.";

/// Outputs of the `restart_write` family the timed (fixed date-time) restart file satisfies.
const TIMED_RESTART_OUTPUTS: &[&str] = &["restart_file_at_time", "restart_file_at_fixed_datetime"];
/// Outputs of the `restart_write` family the end-of-simulation restart file satisfies.
const END_RESTART_OUTPUTS: &[&str] = &["restart_file_at_sim_end"];

/// The restart files a writer produced for one plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RestartWritten {
    /// The file at the plan's fixed date-time (`Write Restart File` first flag).
    pub at_time: bool,
    /// The file at the end of the simulation (`Write Restart File` second flag).
    pub at_end: bool,
}
const REASON_DSS_OUTPUT: &str = "fast-unsteady did not write every record of the project DSS \
output file this plan requests; `detail` names what is missing. The results HDF is not affected.";
const REASON_WRITE_DETAILED: &str = "fast-unsteady does not produce the detailed computation \
output this plan requests. The results HDF is not affected.";
const REASON_COMPUTATION_LEVEL_OUTPUT: &str = "fast-unsteady does not produce the \
computation-level output this plan requests. The results HDF is not affected.";
const REASON_HDF_ADDITIONAL_OUTPUT: &str = "fast-unsteady does not write the additional output \
variables listed for this plan: the name has no writer, or this plan's route does not write it. \
The datasets the results HDF does contain are not affected.";
// HEC-RAS 7.0.2 writes four columns for a connection without gates (BaldEagle N1), with stages
// at the low point of the centerline profile; a connection without a profile has no such point.
const REASON_CONNECTION_OUTPUT: &str = "fast-unsteady does not write `Structure Variables` or \
its station attributes for a same-mesh SA/2D connection without gates and without a centerline \
profile: the station HEC-RAS reports its stages at is the low point of that profile. The dataset \
is left out rather than filled. The connection's other datasets and the rest of the results HDF \
are not affected.";

/// One place a request was read from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Request {
    /// `boundary_sidecar` (`.b##`), `plan_text` (`.p##`) or `plan_hdf` (the plan HDF).
    pub source: &'static str,
    /// File name only; no directory.
    pub file: String,
    /// The key exactly as the file spells it.
    pub plan_key: String,
    /// The value exactly as the file holds it, with surrounding space trimmed and inner runs of
    /// space collapsed.
    pub value: String,
}

/// One output the plan requests and the engine does not produce.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OmittedOutput {
    pub family: &'static str,
    /// The specific output within the family, for example `restart_file_at_sim_end`.
    pub output: &'static str,
    /// Every key that requests this output. The first is the primary one.
    pub requests: Vec<Request>,
    /// Extra values that qualify the request, as `name: value` text.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub detail: Vec<String>,
    pub reason: &'static str,
}

/// A family the engine could not check, so its absence from `entries` proves nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Unchecked {
    pub family: &'static str,
    pub reason: String,
}

/// The files the detection read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Inspected {
    /// File name of the `.b##` sidecar, when it was read.
    pub boundary_sidecar: Option<String>,
    /// File name of the plan text, when it was found beside the plan HDF.
    pub plan_text: Option<String>,
    /// File name of the plan HDF, when it carries `HDF Additional Output Variables` or a
    /// same-mesh connection without gates. The plan HDF is always read; the field is left out of
    /// the record otherwise, so a record without either is unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_hdf: Option<String>,
}

/// The record: every omitted output of one plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OmittedOutputs {
    pub schema: &'static str,
    /// Always [`PARITY_SCOPE`]: parity credit covers the results HDF only.
    pub parity_scope: &'static str,
    /// The process exit code of a run with at least one entry, whatever its family.
    pub warning_exit_code: u8,
    pub entries: Vec<OmittedOutput>,
    pub unchecked: Vec<Unchecked>,
    pub inspected: Inspected,
}

impl OmittedOutputs {
    /// A record with nothing omitted and nothing inspected.
    pub fn empty() -> Self {
        Self {
            schema: SCHEMA,
            parity_scope: PARITY_SCOPE,
            warning_exit_code: WARNING_EXIT_CODE,
            entries: Vec::new(),
            unchecked: Vec::new(),
            inspected: Inspected {
                boundary_sidecar: None,
                plan_text: None,
                plan_hdf: None,
            },
        }
    }

    /// Whether the plan requests nothing the engine omits.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops the `restart_write` entries a writer satisfied. An output the writer did not
    /// produce stays listed, so a refused or withheld restart is still reported and still sets
    /// the warning exit code. The timed file satisfies `restart_file_at_time` and
    /// `restart_file_at_fixed_datetime`; the end file satisfies `restart_file_at_sim_end`.
    /// An entry that also carries a `Write IC File Reoccurance` value asks for repeated writes
    /// and stays listed: a single file does not satisfy it.
    /// `unchecked` notes are kept: they describe what could not be read, not what was written.
    pub fn without_restart_written(mut self, written: RestartWritten) -> Self {
        self.entries.retain(|e| {
            if e.family != FAMILY_RESTART_WRITE {
                return true;
            }
            let recurring = e
                .detail
                .iter()
                .any(|d| d.starts_with("Write IC File Reoccurance:"));
            let satisfied = (written.at_time && TIMED_RESTART_OUTPUTS.contains(&e.output))
                || (written.at_end && END_RESTART_OUTPUTS.contains(&e.output));
            !satisfied || recurring
        });
        self
    }

    /// Settles the `dss_output` entry with what a DSS writer left out: with nothing `missing` the
    /// entry goes, otherwise it stays, with one more detail line for each. Without such an entry
    /// (the plan asks for no DSS file) nothing changes.
    pub fn settle_dss_output(&mut self, missing: &[String]) {
        if missing.is_empty() {
            self.entries.retain(|e| e.family != FAMILY_DSS_OUTPUT);
            return;
        }
        for entry in &mut self.entries {
            if entry.family == FAMILY_DSS_OUTPUT {
                let lines = missing.iter().map(|m| format!("not written: {m}"));
                entry.detail.extend(lines);
            }
        }
    }

    /// Whether the record sets the warning exit code: any entry, whatever its family. A plan
    /// whose only omitted output is the DSS file exits with it too, so the exit code does not
    /// depend on whether the plan text sat beside the plan HDF.
    pub fn affects_exit_code(&self) -> bool {
        !self.entries.is_empty()
    }

    /// The process exit code of a completed run: [`WARNING_EXIT_CODE`] when
    /// [`Self::affects_exit_code`], otherwise 0.
    pub fn exit_code(&self) -> u8 {
        if self.affects_exit_code() {
            WARNING_EXIT_CODE
        } else {
            0
        }
    }

    /// One-line stderr warning per omitted output.
    pub fn warning_lines(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|e| {
                let key = e
                    .requests
                    .first()
                    .map(|r| format!("{} = {}", r.plan_key, r.value))
                    .unwrap_or_default();
                let effect = match e.family {
                    FAMILY_HDF_ADDITIONAL_OUTPUT => {
                        "the standard datasets in the results HDF are unaffected"
                    }
                    FAMILY_CONNECTION_OUTPUT | FAMILY_ENCROACHMENT_OUTPUT => {
                        "the other datasets in the results HDF are unaffected"
                    }
                    _ => "the results HDF is unaffected",
                };
                format!(
                    "fast-unsteady: warning: omitted output {}/{} ({key}): not produced; {effect}",
                    e.family, e.output
                )
            })
            .collect()
    }
}

/// Collapses runs of whitespace to one space and trims the ends.
fn squash(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `key = value` lines of a text file, as `(trimmed key, squashed value)`. Lines without `=`
/// are skipped. The first occurrence of a key wins.
fn key_values(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() || out.iter().any(|(k, _)| k == key) {
            continue;
        }
        out.push((key.to_owned(), squash(value)));
    }
    out
}

fn lookup<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// A `.b##` flag: `T` or `F`.
fn flag(token: &str) -> Option<bool> {
    match token {
        "T" | "t" => Some(true),
        "F" | "f" => Some(false),
        _ => None,
    }
}

/// A plan-text switch: a non-zero integer or `True` is on; `0`, `False` and empty are off.
/// `None` for anything else.
fn switch(value: &str) -> Option<bool> {
    let v = value.trim();
    if v.is_empty() || v.eq_ignore_ascii_case("false") || v == "0" {
        return Some(false);
    }
    if v.eq_ignore_ascii_case("true") {
        return Some(true);
    }
    v.parse::<i64>().ok().map(|n| n != 0)
}

fn request(source: &'static str, file: &str, key: &str, value: &str) -> Request {
    Request {
        source,
        file: file.to_owned(),
        plan_key: key.to_owned(),
        value: value.to_owned(),
    }
}

/// Reads the `.b##` Job Control lines into `entries`. `unchecked` receives a note for a line
/// whose value is not understood.
fn from_boundary_sidecar(
    text: &str,
    file: &str,
    entries: &mut Vec<OmittedOutput>,
    unchecked: &mut Vec<Unchecked>,
) {
    let pairs = key_values(text);

    if let Some(value) = lookup(&pairs, "Write Restart File") {
        let flags: Vec<Option<bool>> = value.split(' ').map(flag).collect();
        if flags.len() == 2 && flags.iter().all(Option::is_some) {
            let (at_time, at_end) = (flags[0] == Some(true), flags[1] == Some(true));
            if at_time {
                let mut detail = Vec::new();
                let mut requests = vec![request(
                    SOURCE_BOUNDARY_SIDECAR,
                    file,
                    "Write Restart File",
                    value,
                )];
                if let Some(t) = lookup(&pairs, "Time to write IC") {
                    detail.push(format!("Time to write IC: {t}"));
                    requests.push(request(
                        SOURCE_BOUNDARY_SIDECAR,
                        file,
                        "Time to write IC",
                        t,
                    ));
                }
                entries.push(OmittedOutput {
                    family: FAMILY_RESTART_WRITE,
                    output: "restart_file_at_time",
                    requests,
                    detail,
                    reason: REASON_RESTART_WRITE,
                });
            }
            if at_end {
                entries.push(OmittedOutput {
                    family: FAMILY_RESTART_WRITE,
                    output: "restart_file_at_sim_end",
                    requests: vec![request(
                        SOURCE_BOUNDARY_SIDECAR,
                        file,
                        "Write Restart File",
                        value,
                    )],
                    detail: Vec::new(),
                    reason: REASON_RESTART_WRITE,
                });
            }
        } else {
            unchecked.push(Unchecked {
                family: FAMILY_RESTART_WRITE,
                reason: format!("{file}: 'Write Restart File' is not two T/F flags: {value:?}"),
            });
        }
    }

    match lookup(&pairs, "Write DSS File").map(flag) {
        Some(Some(true)) => entries.push(OmittedOutput {
            family: FAMILY_DSS_OUTPUT,
            output: "dss_file",
            requests: vec![request(
                SOURCE_BOUNDARY_SIDECAR,
                file,
                "Write DSS File",
                "T",
            )],
            detail: vec![format!(
                "file: {}",
                crate::dss_request::dss_file(text).unwrap_or("none named")
            )],
            reason: REASON_DSS_OUTPUT,
        }),
        Some(Some(false)) => {}
        Some(None) => unchecked.push(Unchecked {
            family: FAMILY_DSS_OUTPUT,
            reason: format!(
                "{file}: 'Write DSS File' is not T or F: {:?}",
                lookup(&pairs, "Write DSS File").unwrap_or_default()
            ),
        }),
        None => unchecked.push(Unchecked {
            family: FAMILY_DSS_OUTPUT,
            reason: format!("{file}: no 'Write DSS File' line in the Job Control block"),
        }),
    }
}

/// Reads the plan text keys into `entries`.
fn from_plan_text(
    text: &str,
    file: &str,
    entries: &mut Vec<OmittedOutput>,
    unchecked: &mut Vec<Unchecked>,
) {
    let pairs = key_values(text);

    // Merges a plan-text request into an entry the sidecar already produced, or adds one.
    fn add(entries: &mut Vec<OmittedOutput>, new: OmittedOutput) {
        if let Some(existing) = entries
            .iter_mut()
            .find(|e| e.family == new.family && e.output == new.output)
        {
            existing.requests.extend(new.requests);
            for d in new.detail {
                if !existing.detail.contains(&d) {
                    existing.detail.push(d);
                }
            }
        } else {
            entries.push(new);
        }
    }

    let mut restart = |key: &str, output: &'static str, extra: &[&str]| {
        let Some(value) = lookup(&pairs, key) else {
            return;
        };
        match switch(value) {
            Some(true) => {
                let mut detail = Vec::new();
                for name in extra {
                    if let Some(v) = lookup(&pairs, name).filter(|v| !v.is_empty()) {
                        detail.push(format!("{name}: {v}"));
                    }
                }
                add(
                    entries,
                    OmittedOutput {
                        family: FAMILY_RESTART_WRITE,
                        output,
                        requests: vec![request(SOURCE_PLAN_TEXT, file, key, value)],
                        detail,
                        reason: REASON_RESTART_WRITE,
                    },
                );
            }
            Some(false) => {}
            None => unchecked.push(Unchecked {
                family: FAMILY_RESTART_WRITE,
                reason: format!("{file}: '{key}' is not a switch: {value:?}"),
            }),
        }
    };
    restart("Write IC File", "restart_file_at_time", &["IC Time"]);
    restart("Write IC File at Sim End", "restart_file_at_sim_end", &[]);
    restart(
        "Write IC File at Fixed DateTime",
        "restart_file_at_fixed_datetime",
        &["IC Time", "Write IC File Reoccurance"],
    );

    match lookup(&pairs, "Write Detailed").map(|v| (v, switch(v))) {
        Some((value, Some(true))) => entries.push(OmittedOutput {
            family: FAMILY_WRITE_DETAILED,
            output: "detailed_output",
            requests: vec![request(SOURCE_PLAN_TEXT, file, "Write Detailed", value)],
            detail: Vec::new(),
            reason: REASON_WRITE_DETAILED,
        }),
        Some((_, Some(false))) => {}
        Some((value, None)) => unchecked.push(Unchecked {
            family: FAMILY_WRITE_DETAILED,
            reason: format!("{file}: 'Write Detailed' is not a switch: {value:?}"),
        }),
        None => {}
    }

    let mut clo = Vec::new();
    for (key, value) in &pairs {
        if !key.starts_with("Computation Level Output") {
            continue;
        }
        match switch(value) {
            Some(true) => clo.push(request(SOURCE_PLAN_TEXT, file, key, value)),
            Some(false) => {}
            None => unchecked.push(Unchecked {
                family: FAMILY_COMPUTATION_LEVEL_OUTPUT,
                reason: format!("{file}: '{key}' is not a switch: {value:?}"),
            }),
        }
    }
    if !clo.is_empty() {
        entries.push(OmittedOutput {
            family: FAMILY_COMPUTATION_LEVEL_OUTPUT,
            output: "computation_level_output",
            requests: clo,
            detail: Vec::new(),
            reason: REASON_COMPUTATION_LEVEL_OUTPUT,
        });
    }
}

/// The names the plan HDF lists in `HDF Additional Output Variables` (whitespace squashed,
/// blank names dropped). Empty when the attribute is absent or unreadable.
pub fn requested_additional_outputs(params: &BTreeMap<String, Value>) -> Vec<String> {
    let raw: Vec<&str> = match params.get(HDF_ADDITIONAL_OUTPUT_KEY) {
        Some(Value::Text(s)) => vec![s.as_str()],
        Some(Value::Texts(v)) => v.iter().map(String::as_str).collect(),
        _ => return Vec::new(),
    };
    raw.into_iter()
        .map(squash)
        .filter(|n| !n.is_empty())
        .collect()
}

/// Adds one entry for each reference group the plan's geometry holds. The caller calls it for 2D
/// geometry, where the groups are admitted and their series are not written.
pub fn add_reference_outputs(record: &mut OmittedOutputs, bundle: &Bundle) {
    let file = file_name(&bundle.summary.hdf);
    for (group, output) in [
        (
            "Geometry/Reference Lines/Attributes",
            REFERENCE_LINES_OUTPUT,
        ),
        (
            "Geometry/Reference Points/Attributes",
            REFERENCE_POINTS_OUTPUT,
        ),
    ] {
        // A group that cannot be measured is listed: its series are not written either.
        let rows = match bundle.h5.shape(group) {
            Ok(None) => continue,
            Ok(Some(shape)) => match shape.first() {
                Some(&0) => continue,
                Some(rows) => rows.to_string(),
                None => "unknown".to_owned(),
            },
            Err(_) => "unknown".to_owned(),
        };
        record.inspected.plan_hdf = Some(file.clone());
        record.entries.push(OmittedOutput {
            family: FAMILY_REFERENCE_OUTPUT,
            output,
            requests: vec![request(SOURCE_PLAN_HDF, &file, group, &rows)],
            detail: Vec::new(),
            reason: REASON_REFERENCE_OUTPUT,
        });
    }
}

/// Adds the plan HDF request for additional output variables to `record`.
///
/// `HDF Additional Output Variables` is a `Plan Data/Plan Parameters` attribute of the plan HDF.
/// An absent attribute means nothing is requested (the 80 solve rows of the R-0 gate carry none).
/// A present attribute is text or a list of text; names that are blank after trimming are
/// ignored, and any other name makes one `hdf_additional_output` entry whose request lists the
/// names. A value of another type cannot be read, so it is recorded in `unchecked` instead of
/// being guessed. `inspected.plan_hdf` names the file whenever the attribute is present.
pub fn add_plan_hdf(record: &mut OmittedOutputs, file: &str, params: &BTreeMap<String, Value>) {
    let Some(value) = params.get(HDF_ADDITIONAL_OUTPUT_KEY) else {
        return;
    };
    record.inspected.plan_hdf = Some(file.to_owned());
    let raw: Vec<&str> = match value {
        Value::Text(s) => vec![s.as_str()],
        Value::Texts(v) => v.iter().map(String::as_str).collect(),
        other => {
            record.unchecked.push(Unchecked {
                family: FAMILY_HDF_ADDITIONAL_OUTPUT,
                reason: format!(
                    "{file}: '{HDF_ADDITIONAL_OUTPUT_KEY}' has an unreadable value {other:?}"
                ),
            });
            return;
        }
    };
    let names: Vec<String> = raw
        .into_iter()
        .map(squash)
        .filter(|n| !n.is_empty())
        .collect();
    if names.is_empty() {
        return;
    }
    record.entries.push(OmittedOutput {
        family: FAMILY_HDF_ADDITIONAL_OUTPUT,
        output: "additional_output_variables",
        requests: vec![request(
            SOURCE_PLAN_HDF,
            file,
            HDF_ADDITIONAL_OUTPUT_KEY,
            &names.join(", "),
        )],
        detail: Vec::new(),
        reason: REASON_HDF_ADDITIONAL_OUTPUT,
    });
}

/// Narrows the `hdf_additional_output` entry of `record` to the names `written` rejects, and drops
/// the entry once every name was written. Returns the names cleared.
pub fn clear_written_additional_outputs(
    record: &mut OmittedOutputs,
    written: impl Fn(&str) -> bool,
) -> Vec<String> {
    let mut cleared = Vec::new();
    record.entries.retain_mut(|entry| {
        if entry.family != FAMILY_HDF_ADDITIONAL_OUTPUT {
            return true;
        }
        let Some(first) = entry.requests.first_mut() else {
            return true;
        };
        let (done, left): (Vec<String>, Vec<String>) = first
            .value
            .split(", ")
            .map(str::to_owned)
            .partition(|name| written(name));
        cleared.extend(done);
        first.value = left.join(", ");
        !left.is_empty()
    });
    cleared
}

/// One `Geometry/Structures/Attributes` row, as [`add_connection_outputs`] reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct StructureRow {
    pub kind: String,
    pub us_type: String,
    pub us_area: String,
    pub ds_type: String,
    pub ds_area: String,
    pub name: String,
    /// `Gate Groups`; `None` when the table has no such column.
    pub gate_groups: Option<f64>,
    /// Rows of `Geometry/Structures/Gate Groups/Attributes` whose `Structure ID` is this row's
    /// index (0 without that table). The results writer takes a same-mesh connection's gate from
    /// these rows, so they, not the `Gate Groups` column, decide whether it writes
    /// `Structure Variables`.
    pub gate_rows: usize,
    /// Points of the row's centerline profile (`Table Info` `Centerline Profile (Count)`, 0
    /// without that table). A connection without gates reports its stages at the profile's low
    /// point, so the writer needs at least one.
    pub profile_points: usize,
}

impl StructureRow {
    /// Whether the row is a connection whose two sides are the same 2D flow area.
    fn is_same_mesh(&self) -> bool {
        self.kind == "Connection"
            && self.us_type == "2D"
            && self.ds_type == "2D"
            && self.us_area == self.ds_area
    }
}

/// Reads the rows of the plan HDF structure table. An absent or empty table, or one without the
/// columns that identify an SA/2D connection, gives no rows.
pub fn structure_rows(h5: &crate::hdf::H5) -> crate::hdf::Result<Vec<StructureRow>> {
    const NAMES: [&str; 6] = [
        "Type",
        "US Type",
        "US SA/2D",
        "DS Type",
        "DS SA/2D",
        "Connection",
    ];
    let count = h5
        .shape(STRUCTURES)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    if count == 0 {
        return Ok(Vec::new());
    }
    for name in NAMES {
        if !h5.has_compound_member(STRUCTURES, name)? {
            return Ok(Vec::new());
        }
    }
    let fields = h5.compound_strings(STRUCTURES, &NAMES)?;
    let gates = h5.compound_number(STRUCTURES, "Gate Groups").ok();
    let gate_rows = h5
        .shape(GATE_GROUPS)?
        .and_then(|s| s.first().copied())
        .unwrap_or(0);
    let gate_ids = if gate_rows > 0 {
        h5.compound_number(GATE_GROUPS, "Structure ID")?
    } else {
        Vec::new()
    };
    let profile_counts = if h5.exists(TABLES)? && h5.has_compound_member(TABLES, PROFILE_COUNT)? {
        h5.compound_number(TABLES, PROFILE_COUNT)?
    } else {
        Vec::new()
    };
    Ok(fields
        .into_iter()
        .enumerate()
        .map(|(i, f)| {
            let [kind, us_type, us_area, ds_type, ds_area, name]: [String; 6] =
                f.try_into().unwrap_or_default();
            StructureRow {
                kind,
                us_type,
                us_area,
                ds_type,
                ds_area,
                name,
                gate_groups: gates.as_ref().and_then(|g| g.get(i).copied()),
                gate_rows: gate_ids.iter().filter(|&&id| id == i as f64).count(),
                profile_points: profile_counts
                    .get(i)
                    .filter(|&&n| n >= 1.0)
                    .map_or(0, |&n| n as usize),
            }
        })
        .collect())
}

/// Adds one `connection_output` entry per same-mesh SA/2D connection without gates and without a
/// centerline profile.
///
/// The results writer reports such a connection's `Structure Variables` stages at the low point
/// of its centerline profile. Without a profile there is no such station, so the writer leaves
/// out `Structure Variables` and its station attributes (`fast-unsteady-results` `mesh_link.rs`
/// `add_connection`), and each such connection is named here. A same-mesh row is `Type`
/// `Connection` with `US Type` and `DS Type` `2D` and the same `US SA/2D` and `DS SA/2D`. It has
/// no gate when no `Gate Groups/Attributes` row names it ([`StructureRow::gate_rows`]), the test
/// the writer applies; the `Gate Groups` column, or its absence, is reported as detail. So every
/// omitted `Structure Variables` is an entry (exit 4), with or without that column.
/// `inspected.plan_hdf` names the file when an entry is added.
pub fn add_connection_outputs(record: &mut OmittedOutputs, file: &str, rows: &[StructureRow]) {
    for row in rows
        .iter()
        .filter(|r| r.is_same_mesh() && r.gate_rows == 0 && r.profile_points == 0)
    {
        let column = match row.gate_groups {
            Some(n) => format!("Gate Groups: {n}"),
            None => "no 'Gate Groups' column; no gate group row".to_owned(),
        };
        record.inspected.plan_hdf = Some(file.to_owned());
        record.entries.push(OmittedOutput {
            family: FAMILY_CONNECTION_OUTPUT,
            output: "structure_variables",
            requests: vec![request(SOURCE_PLAN_HDF, file, "Connection", &row.name)],
            detail: vec![format!("2D flow area: {}", squash(&row.us_area)), column],
            reason: REASON_CONNECTION_OUTPUT,
        });
    }
}

/// Adds the `encroachment_output` entry when the plan HDF carries encroachment inputs
/// (`present`: the `Plan Data/Encroachments` group exists). The engine solves the encroached run
/// from the preprocessed property tables but writes none of the encroachment analysis results.
pub fn add_encroachment_output(record: &mut OmittedOutputs, file: &str, present: bool) {
    if !present {
        return;
    }
    record.inspected.plan_hdf = Some(file.to_owned());
    record.entries.push(OmittedOutput {
        family: FAMILY_ENCROACHMENT_OUTPUT,
        output: "unsteady_encroachment_results",
        requests: vec![request(
            SOURCE_PLAN_HDF,
            file,
            crate::capability::ENCROACHMENT_PLAN_GROUP,
            "present",
        )],
        detail: Vec::new(),
        reason: REASON_ENCROACHMENT_OUTPUT,
    });
}

/// Builds the record from the text of the `.b##` sidecar and of the plan text. Either may be
/// absent: an absent `.b##` leaves the restart and DSS families unchecked, and an absent plan
/// text leaves the restart-at-time/at-end/fixed, write-detailed and computation-level families
/// unchecked. Pure; used by [`detect`] and by tests.
pub fn detect_from_text(
    boundary_sidecar: Option<(&str, &str)>,
    plan_text: Option<(&str, &str)>,
) -> OmittedOutputs {
    let mut record = OmittedOutputs::empty();
    match boundary_sidecar {
        Some((file, text)) => {
            record.inspected.boundary_sidecar = Some(file.to_owned());
            from_boundary_sidecar(text, file, &mut record.entries, &mut record.unchecked);
        }
        None => {
            for family in [FAMILY_RESTART_WRITE, FAMILY_DSS_OUTPUT] {
                record.unchecked.push(Unchecked {
                    family,
                    reason: "the .b## sidecar could not be read".to_owned(),
                });
            }
        }
    }
    match plan_text {
        Some((file, text)) => {
            record.inspected.plan_text = Some(file.to_owned());
            from_plan_text(text, file, &mut record.entries, &mut record.unchecked);
        }
        None => {
            for family in [
                FAMILY_WRITE_DETAILED,
                FAMILY_COMPUTATION_LEVEL_OUTPUT,
                FAMILY_RESTART_WRITE,
            ] {
                record.unchecked.push(Unchecked {
                    family,
                    reason: match family {
                        FAMILY_RESTART_WRITE => {
                            "no plan text beside the plan HDF: the fixed-date and recurring \
                             restart requests are not visible in the bundle"
                        }
                        _ => "no plan text beside the plan HDF: the key is not in the bundle",
                    }
                    .to_owned(),
                });
            }
        }
    }
    record
}

/// Finds `<stem>.p<NN>` in `dir`, matching the extension case-insensitively. A directory read
/// failure or an ambiguous match gives `None`.
fn find_plan_text(dir: &Path, stem: &str, plan_number: &str) -> Option<std::path::PathBuf> {
    let want = format!("{stem}.p{plan_number}").to_ascii_lowercase();
    let mut hits = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        if entry.file_name().to_string_lossy().to_ascii_lowercase() == want {
            hits.push(entry.path());
        }
    }
    (hits.len() == 1).then(|| hits.remove(0))
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The text of the run's `.b##` sidecar, `.x##` sidecar and plan text (the plan text only when
/// it sits beside the plan HDF), for keyword scans. A file that cannot be read is left out.
pub fn run_texts(bundle: &Bundle) -> Vec<String> {
    let mut paths = vec![
        bundle.summary.boundary_sidecar.path.clone(),
        bundle.summary.execution_sidecar.path.clone(),
    ];
    if let Some(dir) = bundle.summary.hdf.parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        paths.extend(find_plan_text(
            dir,
            &bundle.summary.project_stem,
            &bundle.summary.plan_number,
        ));
    }
    paths
        .iter()
        .filter_map(|path| std::fs::read(path).ok())
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .collect()
}

/// Detects every requested output the engine omits for this bundle.
///
/// Reads the `.b##` sidecar of the bundle, the plan HDF `Plan Parameters` already loaded with
/// it, the plan HDF structure table and, when it sits beside the plan HDF, the plan text.
/// Never fails: a file that cannot be read leaves its families in `unchecked`.
pub fn detect(bundle: &Bundle) -> OmittedOutputs {
    let sidecar_path = &bundle.summary.boundary_sidecar.path;
    let sidecar = std::fs::read(sidecar_path).ok().map(|bytes| {
        (
            file_name(sidecar_path),
            String::from_utf8_lossy(&bytes).into_owned(),
        )
    });

    let plan_text = bundle
        .summary
        .hdf
        .parent()
        .and_then(|dir| {
            // A bare file name has an empty parent; read_dir needs ".".
            let dir = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            find_plan_text(
                dir,
                &bundle.summary.project_stem,
                &bundle.summary.plan_number,
            )
        })
        .and_then(|path| {
            let bytes = std::fs::read(&path).ok()?;
            Some((
                file_name(&path),
                String::from_utf8_lossy(&bytes).into_owned(),
            ))
        });

    let mut record = detect_from_text(
        sidecar.as_ref().map(|(f, t)| (f.as_str(), t.as_str())),
        plan_text.as_ref().map(|(f, t)| (f.as_str(), t.as_str())),
    );
    let plan_hdf = file_name(&bundle.summary.hdf);
    add_plan_hdf(&mut record, &plan_hdf, &bundle.summary.plan_parameters);
    match structure_rows(&bundle.h5) {
        Ok(rows) => add_connection_outputs(&mut record, &plan_hdf, &rows),
        Err(e) => record.unchecked.push(Unchecked {
            family: FAMILY_CONNECTION_OUTPUT,
            reason: format!("{plan_hdf}: '{STRUCTURES}' could not be read: {e}"),
        }),
    }
    match bundle.h5.exists(crate::capability::ENCROACHMENT_PLAN_GROUP) {
        Ok(present) => add_encroachment_output(&mut record, &plan_hdf, present),
        Err(e) => record.unchecked.push(Unchecked {
            family: FAMILY_ENCROACHMENT_OUTPUT,
            reason: format!(
                "{plan_hdf}: '{}' could not be read: {e}",
                crate::capability::ENCROACHMENT_PLAN_GROUP
            ),
        }),
    }
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A `.b##` Job Control block in the layout HEC-RAS 7.0.2 writes.
    fn b_text(restart: &str, time_ic: Option<&str>, dss: &str) -> String {
        let mut s = String::from(
            "HEC-RAS 7.0.2 October 2026\r\nJob Control Information\r\n  Computation Interval  = 15SEC\r\n  Hydrograph Interval   = 6MIN\r\n",
        );
        s.push_str(&format!("  Write Restart File    =        {restart}\r\n"));
        if let Some(t) = time_ic {
            s.push_str(&format!("  Time to write IC      =      {t}\r\n"));
        }
        s.push_str("  Echo Input TS         =        F\r\n  Write HDF5 File       =        T\r\n");
        s.push_str(&format!(
            "  Write DSS File        =        {dss}\r\nProject.dss\r\n"
        ));
        s
    }

    fn outputs(record: &OmittedOutputs) -> Vec<&'static str> {
        record.entries.iter().map(|e| e.output).collect()
    }

    #[test]
    fn no_restart_flags_is_no_restart_entry() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       F", None, "F"))), None);
        assert!(r.entries.is_empty(), "{r:?}");
        assert!(r.is_empty());
    }

    #[test]
    fn restart_at_sim_end_is_one_entry_with_its_key_and_value() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       T", None, "F"))), None);
        assert_eq!(outputs(&r), ["restart_file_at_sim_end"]);
        let e = &r.entries[0];
        assert_eq!(e.family, "restart_write");
        assert_eq!(
            e.requests,
            [Request {
                source: "boundary_sidecar",
                file: "P.b01".into(),
                plan_key: "Write Restart File".into(),
                value: "F T".into(),
            }]
        );
        assert!(e.reason.contains("restart"));
    }

    #[test]
    fn restart_at_time_and_sim_end_are_two_entries_and_carry_the_time() {
        let r = detect_from_text(
            Some(("P.b05", &b_text("T       T", Some("42.       0"), "F"))),
            None,
        );
        assert_eq!(
            outputs(&r),
            ["restart_file_at_time", "restart_file_at_sim_end"]
        );
        let at_time = &r.entries[0];
        assert_eq!(at_time.detail, ["Time to write IC: 42. 0"]);
        assert_eq!(at_time.requests[1].plan_key, "Time to write IC");
        assert_eq!(at_time.requests[1].value, "42. 0");
    }

    #[test]
    fn malformed_restart_line_is_unchecked_not_silent() {
        let r = detect_from_text(Some(("P.b01", &b_text("T", None, "F"))), None);
        assert!(r.entries.is_empty());
        assert!(
            r.unchecked
                .iter()
                .any(|u| u.family == "restart_write" && u.reason.contains("two T/F flags")),
            "{r:?}"
        );
    }

    #[test]
    fn dss_output_follows_write_dss_file_not_the_dss_name_line() {
        let on = detect_from_text(Some(("P.b01", &b_text("F       F", None, "T"))), None);
        assert_eq!(outputs(&on), ["dss_file"]);
        assert_eq!(on.entries[0].requests[0].plan_key, "Write DSS File");
        assert_eq!(on.entries[0].requests[0].value, "T");
        // The line that names the file ("Project.dss") is present in both; only the flag counts.
        let off = detect_from_text(Some(("P.b01", &b_text("F       F", None, "F"))), None);
        assert!(off.entries.is_empty(), "{off:?}");
    }

    #[test]
    fn a_written_dss_file_leaves_the_record_and_a_partial_one_says_what_is_missing() {
        let record = || detect_from_text(Some(("P.b01", &b_text("F F", None, "T"))), None);
        let mut written = record();
        written.settle_dss_output(&[]);
        assert!(written.is_empty());
        assert_eq!(written.exit_code(), 0);

        let mut partial = record();
        partial.settle_dss_output(&["pump station \"P\"".to_owned()]);
        assert_eq!(
            partial.entries[0].detail,
            ["file: Project.dss", "not written: pump station \"P\""]
        );
        assert_eq!(partial.exit_code(), WARNING_EXIT_CODE);

        // A plan that asks for no DSS file has nothing to settle.
        let mut off = detect_from_text(Some(("P.b01", &b_text("F F", None, "F"))), None);
        off.settle_dss_output(&["anything".to_owned()]);
        assert!(off.is_empty());
    }

    #[test]
    fn missing_dss_flag_is_unchecked() {
        let text = "HEC-RAS 7.0.2\r\n  Write Restart File    =        F       F\r\n";
        let r = detect_from_text(Some(("P.b01", text)), None);
        assert!(r.entries.is_empty());
        assert!(r.unchecked.iter().any(|u| u.family == "dss_output"));
    }

    #[test]
    fn plan_text_write_ic_keys_are_requests_only_when_non_zero() {
        let off = "Plan Title=x\r\nWrite IC File= 0\r\nWrite IC File at Fixed DateTime=0\r\nWrite IC File at Sim End=0\r\nWrite IC File Reoccurance=720\r\nWrite Detailed= 0\r\n";
        let r = detect_from_text(None, Some(("P.p01", off)));
        // A recurrence value alone is not a request: the switches that enable it are off.
        assert!(r.entries.is_empty(), "{r:?}");

        let on = "Plan Title=x\r\nWrite IC File= 1\r\nIC Time=,,42\r\nWrite IC File at Fixed DateTime=-1\r\nWrite IC File Reoccurance=24\r\nWrite IC File at Sim End=-1\r\n";
        let r = detect_from_text(None, Some(("P.p01", on)));
        assert_eq!(
            outputs(&r),
            [
                "restart_file_at_time",
                "restart_file_at_sim_end",
                "restart_file_at_fixed_datetime"
            ]
        );
        let fixed = &r.entries[2];
        assert_eq!(
            fixed.requests[0].plan_key,
            "Write IC File at Fixed DateTime"
        );
        assert_eq!(fixed.requests[0].value, "-1");
        assert_eq!(
            fixed.detail,
            ["IC Time: ,,42", "Write IC File Reoccurance: 24"]
        );
    }

    #[test]
    fn sidecar_and_plan_text_requests_for_one_output_merge() {
        let r = detect_from_text(
            Some(("P.b01", &b_text("F       T", None, "F"))),
            Some(("P.p01", "Write IC File at Sim End=-1\r\n")),
        );
        assert_eq!(outputs(&r), ["restart_file_at_sim_end"]);
        let sources: Vec<_> = r.entries[0].requests.iter().map(|q| q.source).collect();
        assert_eq!(sources, ["boundary_sidecar", "plan_text"]);
    }

    #[test]
    fn write_detailed_is_a_request_only_when_on() {
        let on = detect_from_text(None, Some(("P.p01", "Write Detailed= 1\r\n")));
        assert_eq!(outputs(&on), ["detailed_output"]);
        assert_eq!(on.entries[0].family, "write_detailed");
        assert_eq!(on.entries[0].requests[0].plan_key, "Write Detailed");
        assert_eq!(on.entries[0].requests[0].value, "1");
        let off = detect_from_text(None, Some(("P.p01", "Write Detailed= 0\r\n")));
        assert!(off.entries.is_empty());
    }

    #[test]
    fn computation_level_output_collects_the_flags_that_are_on() {
        let text = "Computation Level Output Courant Ch=True\r\nComputation Level Output FlowErr=False\r\nComputation Level Output WSErr=True\r\n";
        let r = detect_from_text(None, Some(("P.p01", text)));
        assert_eq!(outputs(&r), ["computation_level_output"]);
        let keys: Vec<_> = r.entries[0]
            .requests
            .iter()
            .map(|q| q.plan_key.as_str())
            .collect();
        assert_eq!(
            keys,
            [
                "Computation Level Output Courant Ch",
                "Computation Level Output WSErr"
            ]
        );
        let off = detect_from_text(
            None,
            Some(("P.p01", "Computation Level Output WSErr=False\r\n")),
        );
        assert!(off.entries.is_empty());
    }

    #[test]
    fn a_dss_file_key_in_plan_text_is_not_a_dss_request() {
        // `DSS File=` names a file; it is present in nearly every plan and says nothing about
        // whether the plan asks for DSS output.
        let r = detect_from_text(
            None,
            Some(("P.p01", "DSS File=dss\r\nUNET DSS MLevel= 4\r\n")),
        );
        assert!(r.entries.is_empty(), "{r:?}");
    }

    #[test]
    fn absent_plan_text_marks_its_families_unchecked() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       F", None, "F"))), None);
        let families: Vec<_> = r.unchecked.iter().map(|u| u.family).collect();
        assert!(families.contains(&"write_detailed"));
        assert!(families.contains(&"computation_level_output"));
        assert!(families.contains(&"restart_write"));
        assert_eq!(r.inspected.plan_text, None);
        assert_eq!(r.inspected.boundary_sidecar.as_deref(), Some("P.b01"));
    }

    #[test]
    fn present_plan_text_leaves_nothing_unchecked() {
        let r = detect_from_text(
            Some(("P.b01", &b_text("F       F", None, "F"))),
            Some(("P.p01", "Write Detailed= 0\r\n")),
        );
        assert!(r.unchecked.is_empty(), "{r:?}");
        assert_eq!(r.inspected.plan_text.as_deref(), Some("P.p01"));
    }

    #[test]
    fn first_occurrence_of_a_key_wins() {
        let text = "Write Detailed= 1\r\nWrite Detailed= 0\r\n";
        let r = detect_from_text(None, Some(("P.p01", text)));
        assert_eq!(outputs(&r), ["detailed_output"]);
    }

    #[test]
    fn record_serializes_with_a_versioned_schema_and_the_documented_fields() {
        let r = detect_from_text(
            Some(("P.b05", &b_text("T       T", Some("42.       0"), "T"))),
            Some(("P.p05", "Write Detailed= 1\r\n")),
        );
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["schema"], "fast-unsteady-omitted-outputs/v1");
        assert_eq!(v["parity_scope"], "results_hdf_only");
        assert_eq!(v["warning_exit_code"], 4);
        let first = &v["entries"][0];
        for field in ["family", "output", "requests", "reason"] {
            assert!(first.get(field).is_some(), "{field}: {first}");
        }
        for field in ["source", "file", "plan_key", "value"] {
            assert!(first["requests"][0].get(field).is_some(), "{field}");
        }
        assert!(v["inspected"]["plan_text"] == "P.p05");
        assert!(v["unchecked"].as_array().unwrap().is_empty());
        // An entry with no qualifiers omits `detail`.
        let dss = v["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["family"] == "dss_output")
            .unwrap();
        assert_eq!(dss["detail"], serde_json::json!(["file: Project.dss"]));
    }

    #[test]
    fn warning_exit_code_is_distinct_from_the_existing_codes() {
        assert!(![0u8, 1, 2, 3].contains(&WARNING_EXIT_CODE));
        assert_eq!(WARNING_EXIT_CODE, 4);
    }

    #[test]
    fn dss_output_alone_is_recorded_warned_and_exits_with_the_warning_code() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       F", None, "T"))), None);
        assert_eq!(outputs(&r), ["dss_file"]);
        assert_eq!(r.entries[0].family, FAMILY_DSS_OUTPUT);
        assert!(!r.is_empty());
        assert_eq!(r.warning_lines().len(), 1);
        assert!(r.affects_exit_code());
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        assert_eq!(r.warning_exit_code, WARNING_EXIT_CODE);
    }

    #[test]
    fn an_entry_of_any_family_exits_with_the_warning_code_and_no_entry_exits_zero() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       T", None, "T"))), None);
        assert_eq!(outputs(&r), ["restart_file_at_sim_end", "dss_file"]);
        assert!(r.affects_exit_code());
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        let restart_only = detect_from_text(Some(("P.b01", &b_text("F       T", None, "F"))), None);
        assert_eq!(restart_only.exit_code(), WARNING_EXIT_CODE);
        let none = detect_from_text(Some(("P.b01", &b_text("F       F", None, "F"))), None);
        assert!(!none.affects_exit_code());
        assert_eq!(none.exit_code(), 0);
    }

    #[test]
    fn warning_lines_name_the_family_output_key_and_value() {
        let r = detect_from_text(Some(("P.b01", &b_text("F       T", None, "F"))), None);
        let lines = r.warning_lines();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with(
            "fast-unsteady: warning: omitted output restart_write/restart_file_at_sim_end"
        ));
        assert!(
            lines[0].contains("Write Restart File = F T"),
            "{}",
            lines[0]
        );
        assert!(!lines[0].contains('\n'));
    }

    /// The compiled and plan-text shapes of TN01 as HEC-RAS 7.0.2 writes them for a fixed
    /// date-time write at 21 h (`Write IC File= 1`, `Fixed DateTime=-1`) and for the stock
    /// end-of-simulation write (`Write IC File= 0`, `at Sim End=-1`).
    const TN01_TIMED_PLAN: &str = "Write IC File= 1\r\nWrite IC File at Fixed DateTime=-1\r\nIC Time=,15AUG1998,2100\r\nWrite IC File Reoccurance=\r\nWrite IC File at Sim End=0\r\n";
    const TN01_END_PLAN: &str = "Write IC File= 0\r\nIC Time=,,\r\nWrite IC File Reoccurance=\r\nWrite IC File at Sim End=-1\r\n";

    fn restart_entries(r: &OmittedOutputs) -> Vec<&'static str> {
        r.entries
            .iter()
            .filter(|e| e.family == FAMILY_RESTART_WRITE)
            .map(|e| e.output)
            .collect()
    }

    #[test]
    fn a_written_timed_restart_removes_every_timed_entry_and_the_exit_code() {
        let b = b_text("T       F", Some("21.       0"), "F");
        let r = detect_from_text(Some(("P.b01", &b)), Some(("P.p01", TN01_TIMED_PLAN)));
        assert_eq!(
            restart_entries(&r),
            ["restart_file_at_time", "restart_file_at_fixed_datetime"]
        );
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        let r = r.without_restart_written(RestartWritten {
            at_time: true,
            at_end: false,
        });
        assert!(r.entries.is_empty(), "{r:?}");
        assert!(r.is_empty());
        assert_eq!(r.exit_code(), 0);
        assert!(r.warning_lines().is_empty());
    }

    #[test]
    fn a_written_end_restart_removes_the_end_entry_and_the_exit_code() {
        let b = b_text("F       T", None, "F");
        let r = detect_from_text(Some(("P.b01", &b)), Some(("P.p01", TN01_END_PLAN)));
        assert_eq!(restart_entries(&r), ["restart_file_at_sim_end"]);
        let r = r.without_restart_written(RestartWritten {
            at_time: false,
            at_end: true,
        });
        assert!(r.entries.is_empty(), "{r:?}");
        assert_eq!(r.exit_code(), 0);
    }

    /// A restart the writer refused, skipped or withheld is still reported: the entry and the
    /// warning exit code stay, whatever else was written.
    #[test]
    fn an_unwritten_restart_is_still_reported() {
        let b = b_text("T       T", Some("21.       0"), "F");
        let r = detect_from_text(Some(("P.b01", &b)), None);
        assert_eq!(
            restart_entries(&r),
            ["restart_file_at_time", "restart_file_at_sim_end"]
        );
        // Nothing written (refused, placeholder, other route): both stay.
        let kept = r.clone().without_restart_written(RestartWritten::default());
        assert_eq!(kept, r);
        assert_eq!(kept.exit_code(), WARNING_EXIT_CODE);
        // Only the timed file written (the end write was withheld): the end entry stays.
        let partial = r.clone().without_restart_written(RestartWritten {
            at_time: true,
            at_end: false,
        });
        assert_eq!(restart_entries(&partial), ["restart_file_at_sim_end"]);
        assert_eq!(partial.exit_code(), WARNING_EXIT_CODE);
        // Only the end file written: the timed entry stays.
        let partial = r.without_restart_written(RestartWritten {
            at_time: false,
            at_end: true,
        });
        assert_eq!(restart_entries(&partial), ["restart_file_at_time"]);
        assert_eq!(partial.exit_code(), WARNING_EXIT_CODE);
    }

    #[test]
    fn a_recurring_request_is_not_satisfied_by_one_file() {
        let b = b_text("T       F", Some("21.       0"), "F");
        let plan = "Write IC File= 1\r\nWrite IC File at Fixed DateTime=-1\r\nIC Time=,15AUG1998,2100\r\nWrite IC File Reoccurance=24\r\nWrite IC File at Sim End=0\r\n";
        let r = detect_from_text(Some(("P.b01", &b)), Some(("P.p01", plan)));
        let r = r.without_restart_written(RestartWritten {
            at_time: true,
            at_end: false,
        });
        // `restart_file_at_time` merges the sidecar and the `Write IC File` key (no recurrence
        // detail); the fixed-datetime entry carries the recurrence and stays.
        assert_eq!(restart_entries(&r), ["restart_file_at_fixed_datetime"]);
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
    }

    #[test]
    fn written_restarts_do_not_touch_other_families_or_unchecked_notes() {
        let b = b_text("F       T", None, "T");
        let r = detect_from_text(Some(("P.b01", &b)), None);
        let unchecked = r.unchecked.clone();
        let r = r.without_restart_written(RestartWritten {
            at_time: true,
            at_end: true,
        });
        assert_eq!(outputs(&r), ["dss_file"]);
        assert_eq!(r.unchecked, unchecked);
        // dss_output alone still sets the warning exit code.
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
    }

    #[test]
    fn plan_text_is_found_beside_the_hdf_case_insensitively() {
        let dir = std::env::temp_dir().join(format!("fu-omitted-find-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Proj.P03"), "Plan Title=x\r\n").unwrap();
        std::fs::write(dir.join("Proj.p04"), "Plan Title=y\r\n").unwrap();
        let found = find_plan_text(&dir, "Proj", "03").expect("found");
        assert_eq!(file_name(&found), "Proj.P03");
        assert!(find_plan_text(&dir, "Proj", "05").is_none());
        assert!(find_plan_text(&dir.join("missing"), "Proj", "03").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// BaldEagle p06 (diffusion wave) stores five additional output variables, `|S19` each.
    const P06_VARIABLES: [&str; 5] = [
        "Cell Velocity",
        "Face Eddy Viscosity",
        "Face Flow",
        "Face Water Surface",
        "Face Shear Stress",
    ];

    fn hdf_params(value: Value) -> BTreeMap<String, Value> {
        BTreeMap::from([(HDF_ADDITIONAL_OUTPUT_KEY.to_owned(), value)])
    }

    fn p06_params() -> BTreeMap<String, Value> {
        hdf_params(Value::Texts(P06_VARIABLES.map(String::from).to_vec()))
    }

    #[test]
    fn written_additional_outputs_leave_the_record() {
        let mut r = OmittedOutputs::empty();
        add_plan_hdf(&mut r, "BaldEagle.p06.hdf", &p06_params());
        let cleared = clear_written_additional_outputs(&mut r, |name| name.starts_with("Face"));
        assert_eq!(cleared.len(), 4);
        assert_eq!(r.entries[0].requests[0].value, "Cell Velocity");
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        let cleared = clear_written_additional_outputs(&mut r, |_| true);
        assert_eq!(cleared, ["Cell Velocity"]);
        assert!(r.entries.is_empty());
        assert!(!r.affects_exit_code());
        assert!(clear_written_additional_outputs(&mut r, |_| true).is_empty());
    }

    #[test]
    fn additional_output_variables_are_one_plan_hdf_entry_that_sets_the_warning_exit_code() {
        let mut r = OmittedOutputs::empty();
        add_plan_hdf(&mut r, "BaldEagle.p06.hdf", &p06_params());
        assert_eq!(outputs(&r), ["additional_output_variables"]);
        let e = &r.entries[0];
        assert_eq!(e.family, "hdf_additional_output");
        assert_eq!(
            e.requests,
            [Request {
                source: "plan_hdf",
                file: "BaldEagle.p06.hdf".into(),
                plan_key: "HDF Additional Output Variables".into(),
                value: P06_VARIABLES.join(", "),
            }]
        );
        assert!(e.detail.is_empty());
        assert!(e.reason.contains("additional output variables"));
        assert_eq!(r.inspected.plan_hdf.as_deref(), Some("BaldEagle.p06.hdf"));
        assert!(r.affects_exit_code());
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        let lines = r.warning_lines();
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("hdf_additional_output/additional_output_variables")
                && lines[0].contains("HDF Additional Output Variables = Cell Velocity,"),
            "{lines:?}"
        );
        // The requested variables are missing from the results HDF, so the line must not say the
        // whole file is unaffected, as it does for the other families.
        assert!(
            lines[0].ends_with("the standard datasets in the results HDF are unaffected"),
            "{lines:?}"
        );
    }

    #[test]
    fn one_variable_stored_as_scalar_text_is_an_entry() {
        let mut r = OmittedOutputs::empty();
        add_plan_hdf(
            &mut r,
            "P.p01.hdf",
            &hdf_params(Value::Text(" Face Flow ".into())),
        );
        assert_eq!(r.entries.len(), 1);
        assert_eq!(r.entries[0].requests[0].value, "Face Flow");
    }

    #[test]
    fn an_absent_or_blank_attribute_requests_nothing() {
        let mut absent = OmittedOutputs::empty();
        add_plan_hdf(&mut absent, "P.p01.hdf", &BTreeMap::new());
        assert!(absent.entries.is_empty() && absent.unchecked.is_empty());
        assert_eq!(absent.inspected.plan_hdf, None);
        assert_eq!(absent.exit_code(), 0);

        let mut blank = OmittedOutputs::empty();
        let names = Value::Texts(vec![String::new(), "  ".into()]);
        add_plan_hdf(&mut blank, "P.p01.hdf", &hdf_params(names));
        assert!(blank.entries.is_empty() && blank.unchecked.is_empty());
        assert_eq!(blank.exit_code(), 0);
    }

    #[test]
    fn an_unreadable_attribute_is_unchecked_not_silent() {
        for value in [
            Value::Int(1),
            Value::Floats(vec![1.0]),
            Value::Other("x".into()),
        ] {
            let mut r = OmittedOutputs::empty();
            add_plan_hdf(&mut r, "P.p01.hdf", &hdf_params(value));
            assert!(r.entries.is_empty());
            assert_eq!(r.unchecked.len(), 1);
            assert_eq!(r.unchecked[0].family, "hdf_additional_output");
            assert!(
                r.unchecked[0].reason.contains("unreadable"),
                "{:?}",
                r.unchecked
            );
            assert_eq!(
                r.exit_code(),
                0,
                "an unchecked note does not set the exit code"
            );
        }
    }

    #[test]
    fn the_plan_hdf_field_is_serialized_only_when_the_attribute_is_present() {
        let without = serde_json::to_value(OmittedOutputs::empty()).unwrap();
        assert!(without["inspected"].get("plan_hdf").is_none(), "{without}");
        let mut r = OmittedOutputs::empty();
        add_plan_hdf(&mut r, "P.p06.hdf", &p06_params());
        let with = serde_json::to_value(&r).unwrap();
        assert_eq!(with["inspected"]["plan_hdf"], "P.p06.hdf");
        assert_eq!(with["entries"][0]["requests"][0]["source"], "plan_hdf");
    }

    /// Every request names a known source, and `inspected` lists the file that source read.
    #[test]
    fn every_request_names_a_known_source_that_inspected_lists() {
        const SOURCES: [&str; 3] = [SOURCE_BOUNDARY_SIDECAR, SOURCE_PLAN_TEXT, SOURCE_PLAN_HDF];
        let plan = concat!(
            "Write Detailed= 1\r\n",
            "Write IC File at Sim End=-1\r\n",
            "Computation Level Output Flow=True\r\n"
        );
        let mut r = detect_from_text(
            Some(("P.b06", &b_text("T       T", Some("42.       0"), "T"))),
            Some(("P.p06", plan)),
        );
        add_plan_hdf(&mut r, "P.p06.hdf", &p06_params());
        let families: BTreeSet<&str> = r.entries.iter().map(|e| e.family).collect();
        assert_eq!(
            families,
            BTreeSet::from([
                FAMILY_RESTART_WRITE,
                FAMILY_DSS_OUTPUT,
                FAMILY_WRITE_DETAILED,
                FAMILY_COMPUTATION_LEVEL_OUTPUT,
                FAMILY_HDF_ADDITIONAL_OUTPUT,
            ])
        );
        let mut seen = BTreeSet::new();
        for request in r.entries.iter().flat_map(|e| &e.requests) {
            assert!(SOURCES.contains(&request.source), "{request:?}");
            let inspected = match request.source {
                SOURCE_BOUNDARY_SIDECAR => &r.inspected.boundary_sidecar,
                SOURCE_PLAN_TEXT => &r.inspected.plan_text,
                _ => &r.inspected.plan_hdf,
            };
            assert_eq!(
                inspected.as_deref(),
                Some(request.file.as_str()),
                "{request:?}"
            );
            seen.insert(request.source);
        }
        assert_eq!(seen, BTreeSet::from(SOURCES));
    }
}

#[cfg(test)]
mod encroachment_omission_tests {
    use super::*;

    #[test]
    fn encroachment_inputs_list_the_analysis_results_and_exit_4() {
        let mut r = OmittedOutputs::empty();
        add_encroachment_output(&mut r, "P.p03.hdf", false);
        assert_eq!(r, OmittedOutputs::empty());

        add_encroachment_output(&mut r, "P.p03.hdf", true);
        assert_eq!(r.entries.len(), 1, "{r:?}");
        let e = &r.entries[0];
        assert_eq!(
            (e.family, e.output),
            (FAMILY_ENCROACHMENT_OUTPUT, "unsteady_encroachment_results")
        );
        assert_eq!(e.requests[0].plan_key, "Plan Data/Encroachments");
        assert_eq!(r.inspected.plan_hdf.as_deref(), Some("P.p03.hdf"));
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        assert!(r.warning_lines()[0].contains("the other datasets in the results HDF"));
    }
}

#[cfg(test)]
mod same_mesh_omission_tests {
    use super::*;

    /// A row whose gate group rows agree with its `Gate Groups` column (none without it).
    fn row(name: &str, us: &str, ds: &str, gate_groups: Option<f64>) -> StructureRow {
        StructureRow {
            kind: "Connection".into(),
            us_type: "2D".into(),
            us_area: us.into(),
            ds_type: "2D".into(),
            ds_area: ds.into(),
            name: name.into(),
            gate_groups,
            gate_rows: gate_groups.map_or(0, |n| n as usize),
            profile_points: 0,
        }
    }

    #[test]
    fn connection_with_a_centerline_profile_adds_nothing() {
        let mut with_profile = row("Sayers Dam", "BaldEagleCr", "BaldEagleCr", Some(0.0));
        with_profile.profile_points = 60;
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(&mut r, "P.p03.hdf", &[with_profile]);
        assert_eq!(r, OmittedOutputs::empty());
        assert_eq!(r.exit_code(), 0);
    }

    #[test]
    fn same_mesh_connection_without_gates_is_listed_by_name() {
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(
            &mut r,
            "P.p03.hdf",
            &[row("Sayers Dam", "BaldEagleCr", "BaldEagleCr", Some(0.0))],
        );
        assert_eq!(r.entries.len(), 1, "{r:?}");
        let e = &r.entries[0];
        assert_eq!(
            (e.family, e.output),
            (FAMILY_CONNECTION_OUTPUT, "structure_variables")
        );
        assert_eq!(
            e.requests,
            vec![request(
                SOURCE_PLAN_HDF,
                "P.p03.hdf",
                "Connection",
                "Sayers Dam"
            )]
        );
        assert_eq!(e.detail, ["2D flow area: BaldEagleCr", "Gate Groups: 0"]);
        assert_eq!(r.inspected.plan_hdf.as_deref(), Some("P.p03.hdf"));
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
        assert_eq!(
            r.warning_lines(),
            [
                "fast-unsteady: warning: omitted output connection_output/structure_variables \
                 (Connection = Sayers Dam): not produced; the other datasets in the results HDF \
                 are unaffected"
            ]
        );
    }

    #[test]
    fn gated_two_mesh_and_other_structures_add_nothing() {
        let mut r = OmittedOutputs::empty();
        let mut lateral = row("Levee", "2D", "2D", Some(0.0));
        lateral.kind = "Lateral".into();
        let mut sa = row("Pond", "A", "A", Some(0.0));
        sa.us_type = "SA".into();
        add_connection_outputs(
            &mut r,
            "P.p03.hdf",
            &[
                row("Sayers Dam", "BaldEagleCr", "BaldEagleCr", Some(1.0)),
                row("Dam", "Upper", "Lower", Some(0.0)),
                lateral,
                sa,
            ],
        );
        assert_eq!(r, OmittedOutputs::empty());
        assert_eq!(r.exit_code(), 0);
    }

    #[test]
    fn table_without_gate_column_omits_by_the_gate_rows_and_exits_4() {
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(&mut r, "P.p03.hdf", &[row("Sayers Dam", "A", "A", None)]);
        assert!(r.unchecked.is_empty(), "{r:?}");
        assert_eq!(r.entries.len(), 1, "{r:?}");
        assert_eq!(
            r.entries[0].detail,
            [
                "2D flow area: A",
                "no 'Gate Groups' column; no gate group row"
            ]
        );
        assert_eq!(r.inspected.plan_hdf.as_deref(), Some("P.p03.hdf"));
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);

        // A gate group row names the connection: the writer writes Structure Variables.
        let mut gated = row("Sayers Dam", "A", "A", None);
        gated.gate_rows = 1;
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(&mut r, "P.p03.hdf", &[gated]);
        assert_eq!(r, OmittedOutputs::empty());
        assert_eq!(r.exit_code(), 0);
    }

    #[test]
    fn gate_rows_decide_over_the_gate_column() {
        let mut listed = row("Sayers Dam", "A", "A", Some(0.0));
        listed.gate_rows = 1;
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(&mut r, "P.p03.hdf", &[listed]);
        assert_eq!(r, OmittedOutputs::empty());

        let mut unlisted = row("Sayers Dam", "A", "A", Some(1.0));
        unlisted.gate_rows = 0;
        let mut r = OmittedOutputs::empty();
        add_connection_outputs(&mut r, "P.p03.hdf", &[unlisted]);
        assert_eq!(r.entries.len(), 1, "{r:?}");
        assert_eq!(r.entries[0].detail[1], "Gate Groups: 1");
        assert_eq!(r.exit_code(), WARNING_EXIT_CODE);
    }
}
