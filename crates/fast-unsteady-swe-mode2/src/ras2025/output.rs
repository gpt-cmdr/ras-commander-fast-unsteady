//! Writes the saved rows of a run to an HDF file of their own, under the Mode 2 group with its
//! provenance. The file is not a HEC-RAS result file.

use std::path::Path;

use fast_unsteady_h5::build::{f32_dataset, f64_dataset, string_dataset};
use fast_unsteady_h5::{Attr, File, H5Type};

use super::load::REFERENCE_VERSION;
use super::problem::Problem;
use super::run::Report;
use crate::output::FILE_TYPE;
use crate::quarantine::{HDF_GROUP, Mode2Error, Mode2Provenance, PhysicsMode};

pub(super) fn number(name: &str, value: f64) -> Attr {
    let bytes = value.to_le_bytes().to_vec();
    Attr::numbers(name, H5Type::Float { size: 8 }, 1, bytes)
}

/// Additional attributes only for opted-in runs. Keep the original Rain attribute
/// as the water actually received by the mesh.
pub(super) fn rain_attrs(attrs: &mut Vec<Attr>, v: super::infiltration::Volumes) {
    attrs.push(Attr::text("InfiltrationFeature", super::infiltration::KEY));
    attrs.push(number("Rain Gross", v.gross));
    attrs.push(number("Infiltration Loss", v.loss));
    attrs.push(number("Rain Excess", v.excess));
}

/// The engines of this physics, by the names they give themselves.
pub(super) const ENGINES: [&str; 2] = ["cpu", "gpu"];

/// Writes a run. Refused before anything is written when the file exists, when the provenance is not
/// that of a `ras2025-explicit` run on the CPU or the GPU, or when the report does not fit the problem or holds
/// a value that is not a finite number.
pub fn write(
    path: &Path,
    p: &Problem,
    report: &Report,
    provenance: &Mode2Provenance,
) -> Result<(), Mode2Error> {
    provenance.admit(path, &[PhysicsMode::Ras2025Explicit], &ENGINES)?;
    p.check()?;
    report.check(p)?;
    let datasets = area_datasets(HDF_GROUP, p, report)?;
    let mut attrs = provenance.hdf_attrs();
    attrs.push(Attr::text("ReferenceSolverVersion", REFERENCE_VERSION));
    attrs.push(Attr::text("Flow Area", &p.area));
    attrs.push(Attr::text("Units", "US Customary"));
    for (name, value) in [
        ("Start Volume", report.start_volume),
        ("End Volume", report.end_volume),
        ("Boundary Inflow", report.ledger.inflow),
        ("Boundary Outflow", report.ledger.outflow),
        ("Internal Sources", report.ledger.sources),
        ("Inflow Not Entered", report.ledger.not_entered),
        ("Volume Error", report.volume_error()),
        ("Steps", report.steps as f64),
        ("Warm-up Steps", report.warm_up_steps as f64),
    ] {
        attrs.push(number(name, value));
    }
    if p.rain.is_some() {
        attrs.push(number("Rain", report.ledger.rain));
        attrs.push(number("Rain Not Taken", report.ledger.rain_missed));
    }
    if let (Some(layer), Some(cells)) = (&p.infiltration, &report.rain_by_cell) {
        attrs.push(Attr::text("Infiltration Method", layer.method()));
        rain_attrs(&mut attrs, cells.iter().copied().sum());
    }
    let file = File {
        attrs: vec![Attr::text("File Type", FILE_TYPE)],
        datasets,
        group_attrs: vec![(HDF_GROUP.to_string(), attrs)],
        ..File::default()
    };
    fast_unsteady_h5::write_new(&file, path)
        .map_err(|e| Mode2Error::Input(format!("{}: {e}", path.display())))
}

pub(super) fn area_datasets(
    group: &str,
    p: &Problem,
    report: &Report,
) -> Result<Vec<fast_unsteady_h5::Dataset>, Mode2Error> {
    let rows = &report.rows;
    let times = rows.time.len() as u64;
    let table = |name: &str, data: &[Vec<f32>], width: usize| {
        let values: Vec<f32> = data.iter().flatten().copied().collect();
        f32_dataset(
            &format!("{group}/{name}"),
            &[times, width as u64],
            &values,
            vec![],
        )
    };
    let bottom: Vec<f64> = (0..p.mesh.nc).map(|c| p.mesh.cell.bottom(c)).collect();
    let stage: Vec<Vec<f32>> = rows
        .depth
        .iter()
        .map(|row| {
            let above = |(d, z): (&f32, &f64)| d + *z as f32;
            row.iter().zip(&bottom).map(above).collect()
        })
        .collect();
    if stage.iter().flatten().any(|z| !z.is_finite()) {
        return Err(Mode2Error::Solver(
            "the result is not sound: a water surface is too large to save".into(),
        ));
    }
    let mut datasets = vec![
        f64_dataset(&format!("{group}/Time"), &[times], &rows.time, vec![]),
        table("Cell Depth", &rows.depth, p.mesh.nc),
        table("Water Surface", &stage, p.mesh.nc),
        table("Face Velocity", &rows.velocity, p.mesh.nf),
        table("Face Flow", &rows.flow, p.mesh.nf),
    ];
    if let Some(cells) = &report.rain_by_cell {
        let values = |name: &str, field: fn(&super::infiltration::Volumes) -> f64| {
            let v: Vec<_> = cells.iter().map(field).collect();
            f64_dataset(
                &format!("{group}/Cell {name}"),
                &[p.mesh.nc as u64],
                &v,
                vec![Attr::text("Units", "ft3")],
            )
        };
        datasets.extend([
            values("Rain Gross", |v| v.gross),
            values("Infiltration Loss", |v| v.loss),
            values("Rain Excess", |v| v.excess),
            values("Rain Not Taken", |v| v.missed),
        ]);
    }
    if !p.culverts.is_empty() {
        let n = p.culverts.len();
        let names: Vec<String> = p.culverts.iter().map(|b| b.name.clone()).collect();
        let width = names.iter().map(String::len).max().unwrap_or(0).max(1) as u32;
        let path = format!("{group}/Culvert Names");
        datasets.extend([
            string_dataset(&path, width, &names, false),
            table("Culvert Flow", &rows.culvert_flow, n),
            table("Culvert Velocity", &rows.culvert_velocity, n),
            table("Culvert Outside Depth", &rows.culvert_depth, 2 * n),
        ]);
    }
    Ok(datasets)
}
