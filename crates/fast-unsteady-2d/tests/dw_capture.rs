//! Compare the Rust solver interface with the SPD systems captured from native HEC-RAS.

#![cfg(any(feature = "faer", feature = "mkl-link"))]

use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_i32(path: &Path, origin: i32) -> Vec<usize> {
    let raw = fs::read(path).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&b| (i32::from_le_bytes(b) - origin) as usize)
        .collect()
}

fn read_f64(path: &Path) -> Vec<f64> {
    decode_f64(&fs::read(path).unwrap())
}

fn decode_f64(raw: &[u8]) -> Vec<f64> {
    assert_eq!(raw.len() % 8, 0);
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|&b| f64::from_le_bytes(b))
        .collect()
}

struct Instance {
    solver: Box<dyn LinearSolver>,
    pattern: Option<CsrPattern>,
    fingerprint: String,
}

fn replay(capture_env: &str, make_solver: impl Fn(&Value) -> Box<dyn LinearSolver>, bitwise: bool) {
    let Some(dir) = std::env::var_os(capture_env) else {
        eprintln!("skipping capture replay: {capture_env} unset");
        return;
    };
    let dir = PathBuf::from(dir);
    let log = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let mut instances = HashMap::<String, Instance>::new();
    let packed_path = dir.join("pressure.f64");
    let mut packed = packed_path
        .exists()
        .then(|| File::open(packed_path).unwrap());
    let mut durations = Vec::new();
    let mut largest_difference: f64 = 0.0;
    for line in log.lines() {
        let event: Value = serde_json::from_str(line).unwrap();
        let (Some(name), Some(instance), Some(stem), Some(n)) = (
            event["pattern"].as_str(),
            event["inst"].as_str(),
            event["stem"].as_str(),
            event["n"].as_u64(),
        ) else {
            continue;
        };
        assert_eq!(event["mtype"], 2);
        assert_eq!(event["prec"], 8);
        assert_eq!(event["nrhs"], 1);
        let n = n as usize;
        let state = instances
            .entry(instance.to_owned())
            .or_insert_with(|| Instance {
                solver: make_solver(&event),
                pattern: None,
                fingerprint: String::new(),
            });
        if name != state.fingerprint || event["phase"] == 13 {
            let row_ptr = read_i32(&dir.join(format!("patterns/{name}.ia.i32")), 1);
            let col_idx = read_i32(&dir.join(format!("patterns/{name}.ja.i32")), 1);
            let current = CsrPattern {
                n,
                row_ptr,
                col_idx,
            };
            state.solver.analyze(&current).unwrap();
            state.pattern = Some(current);
            name.clone_into(&mut state.fingerprint);
        }
        let mut input = |field: &str, count: usize| {
            if let Some(offset) = event[format!("offset_{field}")].as_u64() {
                let file = packed.as_mut().expect("missing packed pressure data");
                let mut buf = vec![0; 8 * count];
                file.seek(SeekFrom::Start(offset)).unwrap();
                file.read_exact(&mut buf).unwrap();
                decode_f64(&buf)
            } else {
                read_f64(&dir.join(instance).join(format!("{stem}.{field}.f64")))
            }
        };
        let pattern = state.pattern.clone().unwrap();
        let matrix = CsrMatrix {
            values: input("a", pattern.nnz()),
            pattern,
        };
        let rhs = input("b", n);
        let expected = input("x", n);
        assert_eq!(rhs.len(), n);
        assert_eq!(expected.len(), n);
        let mut actual = vec![0.0; n];
        let start = Instant::now();
        state
            .solver
            .factor_solve(&matrix, &rhs, &mut actual)
            .unwrap();
        durations.push(start.elapsed().as_secs_f64());
        for (i, (&have, &want)) in actual.iter().zip(&expected).enumerate() {
            let difference = (have - want).abs();
            largest_difference = largest_difference.max(difference);
            if bitwise {
                assert_eq!(have.to_bits(), want.to_bits(), "{stem}, row {i}");
            } else {
                assert!(difference <= 1e-12, "{stem}, row {i}, delta {difference}");
            }
        }
    }
    assert!(!durations.is_empty(), "no SPD calls replayed");
    durations.sort_by(f64::total_cmp);
    eprintln!(
        "{} replay: {} calls across {} instances, max delta {largest_difference:e}, median {:.3} us, sum {:.6} s",
        instances.values().next().unwrap().solver.name(),
        durations.len(),
        instances.len(),
        1e6 * durations[durations.len() / 2],
        durations.iter().sum::<f64>()
    );
}

#[cfg(feature = "faer")]
#[test]
fn faer_spd_matches_native_vectors() {
    replay(
        "FAST_UNSTEADY_DW_CAPTURE",
        |_| fast_unsteady_2d::dw::faer_solver(),
        false,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
fn one_mkl_spd_matches_native_vectors_bitwise() {
    replay(
        "FAST_UNSTEADY_DW_CAPTURE",
        |_| fast_unsteady_2d::dw::mkl_solver(),
        true,
    );
}

#[cfg(feature = "faer")]
#[test]
fn faer_swe_spd_matches_native_vectors() {
    replay(
        "FAST_UNSTEADY_SWE_CAPTURE",
        |_| fast_unsteady_2d::dw::faer_solver(),
        false,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
fn one_mkl_swe_spd_matches_native_vectors_bitwise() {
    use fast_unsteady_linalg::pardiso::PardisoSolver;
    replay(
        "FAST_UNSTEADY_SWE_CAPTURE",
        |_| Box::new(PardisoSolver::native_spd(true)),
        true,
    );
}

#[test]
fn swe_initial_pressure_matches_native_matrix() {
    use fast_unsteady_2d::geometry::Geometry;
    use fast_unsteady_2d::htab::cell_storage;
    use fast_unsteady_2d::swe_elm::{
        FaceContinuityFlux,
        pressure::{ActivePressure, ContinuityRow},
    };

    let (Some(dir), Some(hdf), Some(ids)) = (
        std::env::var_os("FAST_UNSTEADY_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_SWE_HDF"),
        std::env::var_os("FAST_UNSTEADY_SWE_ACTIVE_CELLS"),
    ) else {
        eprintln!("skipping initial SWE pressure oracle: capture, HDF or cell map unset");
        return;
    };
    let dir = PathBuf::from(dir);
    let log = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let event = log
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|record| record["kind"] == "in" && record["phase"] == 13)
        .expect("missing first native pressure system");
    let pattern = event["pattern"].as_str().unwrap();
    let instance = event["inst"].as_str().unwrap();
    let stem = event["stem"].as_str().unwrap();
    let expected_ptr = read_i32(&dir.join(format!("patterns/{pattern}.ia.i32")), 1);
    let expected_cols = read_i32(&dir.join(format!("patterns/{pattern}.ja.i32")), 1);
    let expected_values = read_f64(&dir.join(instance).join(format!("{stem}.a.f64")));
    let native_sources = read_f64(&dir.join(instance).join(format!("{stem}.b.f64")));

    let geometry = Geometry::open(Path::new(&hdf)).unwrap();
    let [area] = geometry.areas.as_slice() else {
        panic!("expected one flow area");
    };
    let mesh = &area.mesh;
    let cells = read_i32(Path::new(&ids), 0);
    assert_eq!(cells.len(), expected_ptr.len() - 1);
    assert_eq!(cells.len(), native_sources.len());
    let mut pressure = ActivePressure::new(mesh, &cells).unwrap();
    let rows = cells
        .iter()
        .zip(&native_sources)
        .map(|(&cell, &source)| {
            let stage = f64::from(mesh.cells[cell].minimum_elevation);
            let area_full = f64::from(mesh.cells[cell].surface_area);
            let (volume, derivative) =
                cell_storage(area.tables.cell_volume.curve(cell), area_full, stage);
            ContinuityRow {
                stage,
                storage_derivative: derivative,
                volume_residual: source - volume,
            }
        })
        .collect::<Vec<_>>();
    let fluxes = vec![
        FaceContinuityFlux {
            known_volume: 0.0,
            pressure_weight: 0.0,
        };
        mesh.faces.len()
    ];
    let (matrix, rhs) = pressure.assemble(&rows, &fluxes).unwrap();
    assert_eq!(matrix.pattern.row_ptr, expected_ptr);
    assert_eq!(matrix.pattern.col_idx, expected_cols);
    for (i, (&have, &want)) in matrix.values.iter().zip(&expected_values).enumerate() {
        assert_eq!(have.to_bits(), want.to_bits(), "pressure matrix entry {i}");
    }
    assert_eq!(rhs, native_sources);
    eprintln!(
        "SWE initial pressure: {} rows, {} stored entries bitwise with captured source volume",
        matrix.pattern.n,
        matrix.pattern.nnz()
    );

    let linked_row = expected_cols[1];
    assert!(expected_ptr[1] > 1);
    let linked_cells = [cells[0], cells[linked_row]];
    let mut fluxes = fluxes;
    let (face_index, face) = mesh
        .cell_faces(linked_cells[0])
        .iter()
        .find(|face| mesh.faces[face.face].cells.contains(&linked_cells[1]))
        .map(|face| (face.face, &mesh.faces[face.face]))
        .expect("expected the first neighbor to share a face");
    fluxes[face_index] = FaceContinuityFlux {
        known_volume: 2.0,
        pressure_weight: 3.0,
    };
    let (matrix, rhs) = pressure.assemble(&rows, &fluxes).unwrap();
    let [row0, row1] = if face.cells[0] == linked_cells[0] {
        [0, linked_row]
    } else {
        [linked_row, 0]
    };
    let transported = 2.0 + 3.0 * (rows[row0].stage - rows[row1].stage);
    assert_eq!(matrix.values[1], -3.0);
    for row in [row0, row1] {
        assert_eq!(
            matrix.values[expected_ptr[row]],
            expected_values[expected_ptr[row]] + 3.0
        );
    }
    assert_eq!(rhs[row0], native_sources[row0] - transported);
    assert_eq!(rhs[row1], native_sources[row1] + transported);
}

#[cfg(feature = "faer")]
#[test]
fn faer_swe_sls_spd_matches_native_vectors() {
    replay(
        "FAST_UNSTEADY_SWE_SLS_CAPTURE",
        |_| fast_unsteady_2d::dw::faer_solver(),
        false,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
fn one_mkl_swe_sls_spd_matches_native_vectors_bitwise() {
    use fast_unsteady_linalg::pardiso::PardisoSolver;
    replay(
        "FAST_UNSTEADY_SWE_SLS_CAPTURE",
        |_| Box::new(PardisoSolver::native_sls_spd()),
        true,
    );
}

#[cfg(feature = "faer")]
#[test]
fn faer_chippewa_swe_pressure_replay() {
    replay(
        "FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE",
        |_| fast_unsteady_2d::dw::faer_solver(),
        false,
    );
}

#[cfg(feature = "mkl-link")]
#[test]
fn one_mkl_chippewa_swe_pressure_replay() {
    use fast_unsteady_linalg::pardiso::PardisoSolver;
    replay(
        "FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE",
        |event| Box::new(PardisoSolver::native_spd(event["iparm_in"][1] == 3)),
        true,
    );
}
