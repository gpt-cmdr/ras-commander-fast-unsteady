//! What a plan asks to have written into its DSS output file.
//!
//! The `.b##` sidecar names the file, the F part (the plan Short Identifier) and the interval;
//! the plan HDF geometry names the places. A writer compares what it wrote with
//! [`DssRequest::locations`] and keeps everything in [`DssRequest::unsupported`] in the
//! omitted-outputs record. The families and pathnames are those of native HEC-RAS 7.0.2 DSS
//! files (`docs/dss-output.md`).

use crate::Bundle;
use crate::boundary_plan::{self, Roughness};
use crate::hdf::{H5, Value};
use std::collections::BTreeSet;

const CROSS_SECTIONS: &str = "Geometry/Cross Sections/Attributes";
const STRUCTURES: &str = "Geometry/Structures/Attributes";
const BOUNDARY_LINES: &str = "Geometry/Boundary Condition Lines/Attributes";
const STORAGE_AREAS: &str = "Geometry/Storage Areas/Attributes";
const PUMP_STATIONS: &str = "Geometry/Pump Stations/Attributes";
const REFERENCE_LINES: &str = "Geometry/Reference Lines/Attributes";
const REFERENCE_POINTS: &str = "Geometry/Reference Points/Attributes";

/// A part of the 2D boundary-line records.
pub const A_BOUNDARY_LINE: &str = "BCLINE";
/// A part of the storage-area records.
pub const A_STORAGE_AREA: &str = "STORAGE AREA";
/// A part of the SA/2D-connection records.
pub const A_CONNECTION: &str = "SA CONNECTION";
/// A part of the 2D reference-line records.
pub const A_REFERENCE_LINE: &str = "REFERENCE LINES";
/// A part of the 2D reference-point records.
pub const A_REFERENCE_POINT: &str = "REFERENCE POINTS";

/// The B part of a location inside a 2D flow area.
pub fn area_location(area: &str, name: &str) -> String {
    format!("{area}: {name}")
}

/// What the plan asks for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DssRequest {
    /// The DSS file the `.b##` names after `Write DSS File = T`, as spelled there.
    pub file: Option<String>,
    /// The plan Short Identifier, the F part of every record. Empty when the plan has none.
    pub f_part: String,
    /// The `.b##` `Hydrograph Interval`, as spelled there.
    pub interval: Option<String>,
    /// The (A part, B part) of every place whose records have a known native form.
    pub locations: Vec<(&'static str, String)>,
    /// What the plan asks for that has no writer, or could not be read; one line each.
    pub unsupported: Vec<String>,
}

/// The trimmed line `ahead` lines after the line `title`.
fn after<'a>(lines: &[&'a str], title: &str, ahead: usize) -> Option<&'a str> {
    let at = lines.iter().position(|l| l.trim() == title)?;
    lines.get(at + ahead).map(|l| l.trim())
}

/// The DSS file name of a `.b##`: the line that follows `Write DSS File = T`. `None` when the
/// flag is off or the line names no `.dss` file.
pub fn dss_file(text: &str) -> Option<&str> {
    let mut lines = text.lines();
    lines.find(|l| {
        l.split_once('=').is_some_and(|(k, v)| {
            k.trim() == "Write DSS File" && v.trim().eq_ignore_ascii_case("T")
        })
    })?;
    let name = lines.next()?.trim();
    let stem = name.len().checked_sub(4)?;
    let ends = name
        .get(stem..)
        .is_some_and(|end| end.eq_ignore_ascii_case(".dss"));
    (stem > 0 && ends).then_some(name)
}

/// The request of a `.b##` text alone: file, F part, interval and calibrated roughness.
pub fn from_sidecar(text: &str) -> DssRequest {
    let lines: Vec<&str> = text.lines().collect();
    let mut request = DssRequest {
        file: dss_file(text).map(str::to_owned),
        f_part: after(&lines, "Project Title, Plan Title and Plan ShortID", 3)
            .unwrap_or_default()
            .to_owned(),
        interval: lines.iter().find_map(|l| {
            let (key, value) = l.split_once('=')?;
            (key.trim() == "Hydrograph Interval").then(|| value.trim().to_owned())
        }),
        ..DssRequest::default()
    };
    let plan = boundary_plan::parse(text);
    let tables = match &plan.roughness {
        Roughness::Absent => false,
        Roughness::Tables {
            tables,
            seasonal_tables,
        } => !tables.is_empty() || *seasonal_tables > 0,
        Roughness::Unreadable(why) => {
            request
                .unsupported
                .push(format!("roughness-factor records: {why}"));
            false
        }
    };
    if tables || plan.calibration.is_some() {
        request
            .unsupported
            .push("roughness-factor and Manning's n calibration records".to_owned());
    }
    request
}

/// The rows of `fields` of a compound dataset; empty when the dataset is absent or has no row.
fn rows(h5: &H5, path: &str, fields: &[&str]) -> Result<Vec<Vec<String>>, String> {
    match h5.shape(path).map_err(|e| e.to_string())?.as_deref() {
        None | Some([0]) => Ok(Vec::new()),
        Some(_) => h5.compound_strings(path, fields).map_err(|e| e.to_string()),
    }
}

/// The (2D area, line) of every boundary line with a condition that HEC-RAS applies. It writes
/// no record for another line of the geometry: one without a condition, or one it leaves out for
/// its `Node Index` ([`Bundle::leaves_out`]).
fn applied_lines(bundle: &Bundle) -> Result<BTreeSet<(String, String)>, String> {
    let mut lines = BTreeSet::new();
    for (group, datasets) in &bundle.summary.boundary_conditions {
        for dataset in datasets {
            let path = format!("Event Conditions/Unsteady/Boundary Conditions/{group}/{dataset}");
            let attrs = bundle.h5.attrs(&path).map_err(|e| e.to_string())?;
            let text = |name| attrs.get(name).and_then(Value::as_text);
            if let (Some(area), Some(line)) = (text("2D Flow Area"), text("BC Line"))
                && !bundle.leaves_out(&path)
            {
                lines.insert((area.to_owned(), line.to_owned()));
            }
        }
    }
    Ok(lines)
}

/// Adds the geometry's places to `request`.
fn add_geometry(bundle: &Bundle, request: &mut DssRequest) -> Result<(), String> {
    let h5 = &bundle.h5;
    if !rows(h5, CROSS_SECTIONS, &["River"])?.is_empty() {
        request.unsupported.push(
            "1D cross-section hydrographs (STAGE, FLOW, FLOW-CUM) and profiles (LOCATION-*)"
                .to_owned(),
        );
    }
    let applied = applied_lines(bundle)?;
    for row in rows(h5, BOUNDARY_LINES, &["Name", "SA-2D", "Type"])? {
        if !applied.contains(&(row[1].clone(), row[0].clone())) {
            continue;
        }
        if row[2] == "Internal" {
            request.unsupported.push(format!(
                "internal 2D boundary line {:?}: the native form of its records is not known",
                row[0]
            ));
        } else {
            request
                .locations
                .push((A_BOUNDARY_LINE, area_location(&row[1], &row[0])));
        }
    }
    for row in rows(h5, STORAGE_AREAS, &["Name"])? {
        request.locations.push((A_STORAGE_AREA, row[0].clone()));
    }
    for row in rows(h5, PUMP_STATIONS, &["Name"])? {
        request
            .unsupported
            .push(format!("pump station {:?}", row[0]));
    }
    let structures = rows(h5, STRUCTURES, &["Type", "Connection", "River", "RS"])?;
    if !structures.is_empty() {
        let culverts = h5
            .compound_number(STRUCTURES, "Culvert Groups")
            .map_err(|e| e.to_string())?;
        for (row, culverts) in structures.iter().zip(culverts) {
            if row[0] != "Connection" {
                request.unsupported.push(format!(
                    "{} structure at {} {}",
                    row[0].to_lowercase(),
                    row[2],
                    row[3]
                ));
                continue;
            }
            request.locations.push((A_CONNECTION, row[1].clone()));
            if culverts > 0.0 {
                request.unsupported.push(format!(
                    "culvert groups of connection {:?}: the native stage and velocity records are \
                     not known",
                    row[1]
                ));
            }
        }
    }
    for row in rows(h5, REFERENCE_LINES, &["Name", "SA-2D"])? {
        request
            .locations
            .push((A_REFERENCE_LINE, area_location(&row[1], &row[0])));
    }
    let points = rows(h5, REFERENCE_POINTS, &["Name", "SA/2D"])
        .or_else(|_| rows(h5, REFERENCE_POINTS, &["Name", "SA-2D"]))?;
    // HEC-RAS 7.0.2 leaves a point outside every 2D area out of its output.
    for row in points.iter().filter(|row| !row[1].is_empty()) {
        request
            .locations
            .push((A_REFERENCE_POINT, area_location(&row[1], &row[0])));
    }
    Ok(())
}

/// The DSS request of a bundle. Never fails: what cannot be read is in
/// [`DssRequest::unsupported`].
pub fn read(bundle: &Bundle) -> DssRequest {
    let mut request = match std::fs::read(&bundle.summary.boundary_sidecar.path) {
        Ok(bytes) => from_sidecar(&String::from_utf8_lossy(&bytes)),
        Err(e) => DssRequest {
            unsupported: vec![format!("the .b## sidecar could not be read: {e}")],
            ..DssRequest::default()
        },
    };
    if let Err(e) = add_geometry(bundle, &mut request) {
        request
            .unsupported
            .push(format!("the plan geometry could not be read: {e}"));
    }
    request
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDECAR: &str = "HEC-RAS 7.0.2 October 2026\r\n\
        Project Title, Plan Title and Plan ShortID\r\nProject\r\nA plan\r\nShort ID     \r\n\
        Job Control Information\r\n  Hydrograph Interval   = 5MIN\r\n\
        \x20 Write DSS File        =        T\r\nOut put.DSS   \r\nComputational Time Window\r\n";

    #[test]
    fn the_sidecar_names_the_file_the_f_part_and_the_interval() {
        let request = from_sidecar(SIDECAR);
        assert_eq!(request.file.as_deref(), Some("Out put.DSS"));
        assert_eq!(request.f_part, "Short ID");
        assert_eq!(request.interval.as_deref(), Some("5MIN"));
        assert!(request.unsupported.is_empty(), "{request:?}");
    }

    #[test]
    fn a_plan_that_asks_for_no_file_or_names_none_has_no_file() {
        assert_eq!(dss_file(&SIDECAR.replace("=        T", "=        F")), None);
        assert_eq!(dss_file(&SIDECAR.replace("Out put.DSS", "")), None);
        assert_eq!(dss_file(&SIDECAR.replace("Out put.DSS", ".dss")), None);
        assert_eq!(dss_file(&SIDECAR.replace("Out put.DSS", "Out")), None);
        // A name of several bytes per letter is not cut inside a letter.
        assert_eq!(dss_file("Write DSS File=T\né€s"), None);
        assert_eq!(dss_file("Write DSS File=T\n..\\é.dss"), Some("..\\é.dss"));
        assert_eq!(dss_file("Write DSS File = T"), None);
    }
}
