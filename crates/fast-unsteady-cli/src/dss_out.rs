//! The project DSS output file of a solve (`Write DSS File = T` in the `.b##`).
//!
//! [`plan`] decides before the solve what can be written, from the bundle alone, so
//! `capabilities` and `solve` agree. [`write`] stores the records of the finished results tree.
//! What is not written stays in the omitted-outputs record as `dss_output`, and the run then
//! exits 4: a DSS problem never discards a results HDF. `docs/dss-output.md` has the records and
//! the native files they were compared with.

use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::dss_request::{self, DssRequest};
use fast_unsteady_bundle::omitted_outputs::{
    FAMILY_CONNECTION_OUTPUT, FAMILY_DSS_OUTPUT, FAMILY_REFERENCE_OUTPUT, OmittedOutputs,
};
use fast_unsteady_bundle::units;
use fast_unsteady_results::dss_records::{self, DssRecords};
use fast_unsteady_results::{ResultsTree, time};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// How a run is started, as far as the DSS file is concerned.
#[derive(Debug, Clone, Copy, Default)]
pub struct Run {
    /// `--no-dss`.
    pub declined: bool,
    /// One solve of a batch.
    pub batch: bool,
    /// `--placeholder`.
    pub placeholder: bool,
}

/// What the run will do about the DSS file the plan asks for.
#[derive(Debug, Clone)]
pub enum Plan {
    /// The plan asks for none.
    NotRequested,
    /// Nothing will be written, and why.
    Blocked(String),
    Write(Writable),
}

#[derive(Debug, Clone)]
pub struct Writable {
    request: DssRequest,
    /// Seconds between rows.
    interval: i64,
    /// What the plan asks for that will not be written.
    missing: Vec<String>,
}

impl Plan {
    /// What is known before the solve not to be written; empty when all of it will be.
    pub fn missing(&self) -> Vec<String> {
        match self {
            Self::NotRequested => Vec::new(),
            Self::Blocked(why) => vec![format!("any record: {why}")],
            Self::Write(plan) => plan.missing.clone(),
        }
    }
}

/// Reads what `b` asks for and what of it can be written.
pub fn plan(b: &Bundle, omitted: &OmittedOutputs, run: Run) -> Plan {
    let lists = |family| omitted.entries.iter().any(|e| e.family == family);
    if !lists(FAMILY_DSS_OUTPUT) {
        return Plan::NotRequested;
    }
    let blocked = |why: &str| Plan::Blocked(why.to_owned());
    if !cfg!(feature = "dss") {
        return blocked("this build has no DSS writer (cargo feature `dss`)");
    }
    if run.declined {
        return blocked("--no-dss was given");
    }
    if run.placeholder {
        return blocked("placeholder results hold no values");
    }
    if run.batch {
        return blocked(
            "the solves of an ensemble share an output folder, and the plan names one DSS file",
        );
    }
    if b.summary.units_system == units::SI {
        return blocked("the unit labels HEC-RAS stores for an SI Units plan are not known");
    }
    let mut request = dss_request::read(b);
    if request.file.is_none() {
        return blocked("the .b## names no .dss file after `Write DSS File`");
    }
    let interval = match request.interval.as_deref().map(interval) {
        Some(Ok(seconds)) => seconds,
        Some(Err(e)) => return Plan::Blocked(e),
        None => return blocked("the .b## has no Hydrograph Interval"),
    };
    let mut missing = std::mem::take(&mut request.unsupported);
    if lists(FAMILY_REFERENCE_OUTPUT) {
        missing.push("reference lines or points without a series in the results HDF".to_owned());
    }
    if lists(FAMILY_CONNECTION_OUTPUT) {
        missing.push("connections without `Structure Variables` in the results HDF".to_owned());
    }
    Plan::Write(Writable {
        request,
        interval,
        missing,
    })
}

/// The seconds of a `.b##` output interval that HEC-DSS has a regular interval for.
fn interval(text: &str) -> Result<i64, String> {
    let seconds = time::parse_interval(text)?;
    match e_part(seconds) {
        Some(_) => Ok(seconds),
        None => Err(format!(
            "HEC-DSS has no regular interval of {seconds} s ({text})"
        )),
    }
}

/// The DSS 7 E part of a regular interval of up to one day.
fn e_part(seconds: i64) -> Option<String> {
    let (count, unit) = match seconds {
        86_400 => (1, "Day"),
        s if s >= 3_600 && s % 3_600 == 0 => (s / 3_600, "Hour"),
        s if s >= 60 && s % 60 == 0 => (s / 60, "Minute"),
        s => (s, "Second"),
    };
    // A longer or shorter interval than these does not divide its day, hour or minute.
    let divides = match unit {
        "Day" => true,
        "Hour" => matches!(count, 1 | 2 | 3 | 4 | 6 | 8 | 12),
        "Minute" => matches!(count, 1 | 2 | 3 | 4 | 5 | 6 | 10 | 12 | 15 | 20 | 30),
        _ => matches!(count, 1 | 2 | 3 | 4 | 5 | 6 | 10 | 15 | 20 | 30),
    };
    divides.then(|| format!("{count}{unit}"))
}

/// The records of a solve, taken before its tree is written out.
pub struct Prepared {
    plan: Writable,
    records: Result<DssRecords, String>,
}

/// Takes the plan's DSS series from `tree`. `None` when the plan writes no DSS file.
pub fn prepare(plan: &Plan, b: &Bundle, tree: &ResultsTree) -> Option<Prepared> {
    let Plan::Write(plan) = plan else {
        return None;
    };
    let lowest = |area: &str, faces: &[i32]| lowest_face(b, area, faces);
    let records = dss_records::extract(tree, plan.interval, &lowest)
        .and_then(|records| records.ok_or("the solve kept no DSS Hydrograph Output rows".into()));
    Some(Prepared {
        plan: plan.clone(),
        records,
    })
}

/// The position in `faces` of the face with the lowest minimum elevation, the first of equals.
fn lowest_face(b: &Bundle, area: &str, faces: &[i32]) -> Result<usize, String> {
    let path = format!("Geometry/2D Flow Areas/{area}/Faces Minimum Elevation");
    let (_, minimum) = b.h5.f32_array(&path).map_err(|e| e.to_string())?;
    let mut lowest = None;
    for (at, &face) in faces.iter().enumerate() {
        let bed = usize::try_from(face)
            .ok()
            .and_then(|face| minimum.get(face))
            .ok_or_else(|| format!("{path}: no face {face}"))?;
        if lowest.is_none_or(|(_, least)| *bed < least) {
            lowest = Some((at, *bed));
        }
    }
    lowest
        .map(|(at, _)| at)
        .ok_or_else(|| format!("{path}: a boundary line without faces"))
}

/// What a run did about the DSS file.
pub struct Outcome {
    /// What was not written, for the omitted-outputs record.
    pub missing: Vec<String>,
    /// The `dss_output` block of the solve receipt.
    pub report: Value,
}

/// Stores the records beside `out`.
pub fn write(plan: &Plan, prepared: Option<Prepared>, out: &Path) -> Outcome {
    let Some(Prepared { plan, records }) = prepared else {
        let missing = plan.missing();
        let report = match plan {
            Plan::NotRequested => Value::Null,
            _ => json!({"verdict": "not_written", "missing": missing}),
        };
        return Outcome { missing, report };
    };
    let started = std::time::Instant::now();
    let mut missing = plan.missing.clone();
    let mut stored = None;
    let result = records.and_then(|records| {
        missing.extend(unwritten(&plan.request, &records));
        if records.records.is_empty() {
            return Ok(());
        }
        let name = plan.request.file.as_deref().unwrap_or_default();
        let path = target(name, out)?;
        let replaced = store(&path, &records, &plan)?;
        stored = Some((path, records.records.len(), records.rows, replaced));
        Ok(())
    });
    if let Err(e) = result {
        missing.push(format!("any record: {e}"));
    }
    let mut seen = BTreeSet::new();
    missing.retain(|line| seen.insert(line.clone()));
    let mut report = json!({
        "verdict": match (&stored, missing.is_empty()) {
            (None, _) => "not_written",
            (Some(_), true) => "written",
            (Some(_), false) => "partial",
        },
        "missing": missing,
        "seconds": started.elapsed().as_secs_f64(),
    });
    if let Some((path, records, rows, existing)) = stored {
        report["file"] = json!(path);
        report["records"] = json!(records);
        report["rows"] = json!(rows);
        report["updated_existing_file"] = json!(existing);
        report["bytes"] = json!(std::fs::metadata(&path).map(|m| m.len()).ok());
    }
    Outcome { missing, report }
}

/// The series and places the plan asks for that `records` does not hold.
fn unwritten(request: &DssRequest, records: &DssRecords) -> Vec<String> {
    let held: BTreeSet<(&str, &str)> = records
        .records
        .iter()
        .map(|r| (r.kind, r.location.as_str()))
        .collect();
    request
        .locations
        .iter()
        .filter(|(kind, location)| !held.contains(&(*kind, location.as_str())))
        .map(|(kind, location)| format!("/{kind}/{location}/: the solve has no series for it"))
        .chain(records.unsupported.iter().cloned())
        .collect()
}

/// The DSS file `name` of a `.b##`. HEC-RAS runs in the plan folder and resolves the name there;
/// the results folder, that of `out`, takes its place.
fn target(name: &str, out: &Path) -> Result<PathBuf, String> {
    let bytes = name.as_bytes();
    let windows = name.starts_with(['\\', '/']) || bytes.get(1) == Some(&b':');
    if cfg!(not(windows)) && windows && !name.starts_with('/') {
        return Err(format!("{name:?} is a Windows path"));
    }
    let name = if cfg!(windows) {
        name.to_owned()
    } else {
        name.replace('\\', "/")
    };
    let path = out.parent().unwrap_or(Path::new("")).join(name);
    let folder = path.parent().unwrap_or(Path::new(""));
    if !folder.as_os_str().is_empty() && !folder.is_dir() {
        return Err(format!("no folder {}", folder.display()));
    }
    Ok(path)
}

#[cfg(not(feature = "dss"))]
fn store(_: &Path, _: &DssRecords, _: &Writable) -> Result<bool, String> {
    Err("this build has no DSS writer (cargo feature `dss`)".to_owned())
}

/// Writes `records` to the DSS 7 file at `path` through a temporary file beside it: `path`
/// holds the old file or the complete new one, never a part of it. Returns whether it existed.
///
/// A project's DSS file can hold its input. As HEC-RAS does, only the plan's own records are
/// replaced (whole blocks), and every other record is kept.
#[cfg(feature = "dss")]
fn store(path: &Path, records: &DssRecords, plan: &Writable) -> Result<bool, String> {
    use dss_core::dss7::write::{
        BatchItem, RtsInput, RtsValues, SyncMode, WriteOptions, create_dss7_with, write_batch,
    };
    use fast_unsteady_h5::clone::{publish_file, reflink_or_copy};
    use std::sync::{Mutex, PoisonError};

    /// Two solves of one process may name one file; the second reads what the first wrote.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    struct Temporary(PathBuf);
    impl Drop for Temporary {
        fn drop(&mut self) {
            // Gone already when it was published.
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let e = e_part(plan.interval).ok_or("no regular interval")?;
    let names: Vec<String> = records
        .records
        .iter()
        .map(|r| {
            let f = &plan.request.f_part;
            format!("/{}/{}/{}//{e}/{f}/", r.kind, r.location, r.parameter)
        })
        .collect();
    let items: Vec<BatchItem<'_>> = records
        .records
        .iter()
        .zip(&names)
        .map(|(record, name)| {
            let mut input = RtsInput::new(
                name.as_bytes(),
                dss_seconds(records.start),
                RtsValues::F32(&record.values),
                record.units.as_bytes(),
                b"INST-VAL",
            );
            input.replace = true;
            BatchItem::Rts(input)
        })
        .collect();

    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    // A link is followed, so the file it names is replaced and not the link.
    let existing = match std::fs::canonicalize(path) {
        Ok(found) => Some(found),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(at(&e)),
    };
    let destination = existing.as_deref().unwrap_or(path);
    let mut name = std::ffi::OsString::from(".");
    name.push(destination.file_name().unwrap_or_default());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    name.push(format!(".{}.{nanos}.tmp", std::process::id()));
    let temporary = Temporary(destination.with_file_name(name));

    let state = |path: &Path| {
        let meta = std::fs::metadata(path)?;
        Ok::<_, std::io::Error>((meta.len(), meta.modified()?, meta.permissions()))
    };
    let before = match &existing {
        None => {
            create_dss7_with(&temporary.0, SyncMode::None).map_err(|e| at(&e))?;
            None
        }
        Some(found) => {
            require_dss7(found)?;
            let before = state(found).map_err(|e| at(&e))?;
            if before.2.readonly() {
                return Err(at(&"the file is read-only"));
            }
            reflink_or_copy(found, &temporary.0).map_err(|e| at(&e))?;
            Some(before)
        }
    };
    let report = write_batch(&temporary.0, &items, &WriteOptions::default()).map_err(|e| at(&e))?;
    if let Some((index, e)) = report.failed {
        return Err(at(&format!("{}: {e}", names[index])));
    }
    if let Some((len, modified, permissions)) = before {
        let now = state(destination).map_err(|e| at(&e))?;
        if (now.0, now.1) != (len, modified) {
            return Err(at(&"another program changed the file meanwhile"));
        }
        std::fs::set_permissions(&temporary.0, permissions).map_err(|e| at(&e))?;
    }
    publish_file(&temporary.0, destination, existing.is_some()).map_err(|e| at(&e))?;
    Ok(existing.is_some())
}

/// Refuses an existing file this writer cannot add to.
#[cfg(feature = "dss")]
fn require_dss7(path: &Path) -> Result<(), String> {
    use std::io::Read;
    let mut head = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(4096).read_to_end(&mut head))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    match dss_core::FileSignature::from_bytes(&head) {
        Ok(signature) if signature.version == dss_core::DssVersion::V7 => Ok(()),
        Ok(_) => Err(format!(
            "{} is a DSS 6 file, which this writer leaves as it is; convert it to DSS 7 or move it",
            path.display()
        )),
        Err(e) => Err(format!("{} is not a DSS file: {e}", path.display())),
    }
}

/// HEC-DSS time: seconds since 1899-12-31 00:00.
#[cfg(any(feature = "dss", test))]
fn dss_seconds(t: time::Instant) -> i64 {
    /// 1970-01-01 in HEC days.
    const UNIX_EPOCH_DAY: i64 = 25_568;
    t + UNIX_EPOCH_DAY * 86_400
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_intervals_have_the_dss_7_names() {
        for (text, name) in [
            ("1MIN", "1Minute"),
            ("5MIN", "5Minute"),
            ("15MIN", "15Minute"),
            ("1HOUR", "1Hour"),
            ("12HOUR", "12Hour"),
            ("1DAY", "1Day"),
            ("10SEC", "10Second"),
        ] {
            assert_eq!(e_part(interval(text).unwrap()).unwrap(), name, "{text}");
        }
        assert_eq!(e_part(7 * 60), None);
        assert_eq!(e_part(90), None);
        assert_eq!(e_part(5 * 3_600), None);
        assert_eq!(e_part(172_800), None);
    }

    #[cfg(feature = "dss")]
    #[test]
    fn the_writer_knows_every_interval_name() {
        for seconds in 1..=86_400 {
            if let Some(name) = e_part(seconds) {
                let known = dss_core::dss7::write::regular_e_part(name.as_bytes());
                assert_eq!(known.map(|(s, n)| (s, n.to_owned())), Some((seconds, name)));
            }
        }
    }

    #[test]
    fn dss_time_starts_at_the_end_of_1899() {
        let start = time::parse_datetime("01JAN1900 00:00:00").unwrap();
        assert_eq!(dss_seconds(start), 86_400);
        let start = time::parse_datetime("31DEC1999 24:00:00").unwrap();
        assert_eq!(dss_seconds(start), 36_525 * 86_400);
    }

    #[test]
    fn the_file_goes_beside_the_results() {
        let folder = std::env::temp_dir();
        let out = folder.join("run.hdf");
        assert_eq!(target("P.dss", &out).unwrap(), folder.join("P.dss"));
        assert_eq!(
            target("P.dss", Path::new("run.hdf")).unwrap(),
            Path::new("P.dss")
        );
        assert!(target("no such folder\\P.dss", &out).is_err());
        let elsewhere = r"C:\Users\someone\P.dss";
        if cfg!(windows) {
            assert!(target(elsewhere, &out).unwrap_err().contains("no folder"));
        } else {
            assert!(target(elsewhere, &out).unwrap_err().contains("Windows"));
        }
    }
}
