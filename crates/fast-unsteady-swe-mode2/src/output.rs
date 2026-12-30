//! Writes a Mode 2 result to an HDF file of its own and reads its provenance back.
//!
//! A Mode 2 result never goes into a HEC-RAS result file's native series: it lives under
//! [`HDF_GROUP`], and that group says in its attributes that the values are not parity qualified
//! ([`Mode2Provenance::hdf_attrs`]).

use std::collections::BTreeMap;
use std::path::Path;

use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_h5::build::contiguous;
use fast_unsteady_h5::{Attr, File, H5Type};

use crate::config::State;
use crate::mesh::Mesh;
use crate::quarantine::{HDF_GROUP, Mode2Error, Mode2Provenance, PhysicsMode};

/// The root attribute that names the file for what it is.
pub const FILE_TYPE: &str =
    "RAS Commander fast-unsteady Mode 2 result (not a HEC-RAS result, not regulatory)";

/// The physics whose state a [`State`] is. `ras2025-explicit` has its own writer.
const PHYSICS: [PhysicsMode; 2] = [PhysicsMode::SweHllTsg, PhysicsMode::SweSx];
/// The names their engines give themselves.
const ENGINES: [&str; 6] = [
    "cpu",
    "cpu-lts",
    "cuda",
    "cuda-lts",
    "cuda-host-reference",
    "cuda-lts-host-reference",
];

fn doubles(name: &str, values: &[f64]) -> fast_unsteady_h5::Dataset {
    let mut data = Vec::with_capacity(values.len() * 8);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    contiguous(
        &format!("{HDF_GROUP}/{name}"),
        H5Type::Float { size: 8 },
        &[values.len() as u64],
        data,
    )
}

fn indexes(name: &str, values: &[u32]) -> fast_unsteady_h5::Dataset {
    let mut data = Vec::with_capacity(values.len() * 4);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let dtype = H5Type::Int {
        size: 4,
        signed: false,
    };
    contiguous(
        &format!("{HDF_GROUP}/{name}"),
        dtype,
        &[values.len() as u64],
        data,
    )
}

/// Writes the state of a run with its provenance. Refused before anything is written when the file
/// exists, or when the provenance is that of `ras2025-explicit` or names an engine Mode 2 does not
/// have.
pub fn write_results(
    path: &Path,
    mesh: &Mesh,
    st: &State,
    provenance: &Mode2Provenance,
) -> Result<(), Mode2Error> {
    write_results_with_root_attrs(path, mesh, st, provenance, &[])
}

/// As [`write_results`], also preserving input root HDF5 attributes (such as `Projection`,
/// `Units System`, `File Version`) byte-for-byte while keeping Mode 2's quarantine `File Type`.
pub fn write_results_with_root_attrs(
    path: &Path,
    mesh: &Mesh,
    st: &State,
    provenance: &Mode2Provenance,
    root_attrs: &[Attr],
) -> Result<(), Mode2Error> {
    provenance.admit(path, &PHYSICS, &ENGINES)?;
    if st.vol.len() != mesh.nc || st.u.len() != mesh.nf {
        return Err(Mode2Error::Input("the state does not fit the mesh".into()));
    }
    let mut attrs = provenance.hdf_attrs();
    attrs.push(Attr::numbers(
        "Time",
        H5Type::Float { size: 8 },
        1,
        st.time.to_le_bytes().to_vec(),
    ));
    attrs.push(Attr::numbers(
        "Steps",
        H5Type::Int {
            size: 8,
            signed: false,
        },
        1,
        st.step.to_le_bytes().to_vec(),
    ));
    let mut file_attrs = vec![Attr::text("File Type", FILE_TYPE)];
    for attr in root_attrs {
        // Keep Mode 2's explicit non-regulatory `File Type` quarantine marker.
        if attr.name == "File Type" {
            continue;
        }
        file_attrs.retain(|a| a.name != attr.name);
        file_attrs.push(attr.clone());
    }
    let file = File {
        attrs: file_attrs,
        datasets: vec![
            doubles("Water Surface", &st.eta),
            doubles("Cell Volume", &st.vol),
            doubles("Face Velocity", &st.u),
            doubles("Face Flow", &st.qlag),
            indexes("Face Index", &mesh.face_of_input),
        ],
        group_attrs: vec![(HDF_GROUP.to_string(), attrs)],
        ..File::default()
    };
    fast_unsteady_h5::write_new(&file, path)
        .map_err(|e| Mode2Error::Input(format!("{}: {e}", path.display())))
}

/// The provenance attributes of a result file, as text (numbers in decimal).
pub fn read_provenance(path: &Path) -> Result<BTreeMap<String, String>, Mode2Error> {
    let h = H5::open(path).map_err(Mode2Error::Input)?;
    let attrs = h.attrs(HDF_GROUP).map_err(Mode2Error::Input)?;
    h.verify_source().map_err(Mode2Error::Input)?;
    let list = |parts: Vec<String>| parts.join(",");
    Ok(attrs
        .iter()
        .map(|(name, value)| {
            let text = match value {
                Value::Text(t) | Value::Other(t) => t.clone(),
                Value::Texts(t) => list(t.clone()),
                Value::Int(i) => i.to_string(),
                Value::Ints(v) => list(v.iter().map(|i| i.to_string()).collect()),
                Value::Float(x) => x.to_string(),
                Value::Floats(v) => list(v.iter().map(|x| x.to_string()).collect()),
            };
            (name.clone(), text)
        })
        .collect())
}

/// The stages of a result file.
pub fn read_stage(path: &Path) -> Result<Vec<f64>, Mode2Error> {
    let h = H5::open(path).map_err(Mode2Error::Input)?;
    let (_, stages) = h
        .f64_array(&format!("{HDF_GROUP}/Water Surface"))
        .map_err(Mode2Error::Input)?;
    h.verify_source().map_err(Mode2Error::Input)?;
    Ok(stages)
}
