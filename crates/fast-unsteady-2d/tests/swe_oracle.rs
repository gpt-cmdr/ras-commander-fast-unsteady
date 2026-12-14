//! Held-state checks for the one-core Windows HEC-RAS 7.0.2 Chippewa SWE-ELM run.

use fast_unsteady_2d::geometry::Geometry;
use fast_unsteady_2d::swe_elm::pressure::{FrozenFaceMomentum, apply_correction, manning_gamma};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

fn read_records<const N: usize>(path: &Path) -> Vec<[f64; N]> {
    let raw = fs::read(path).unwrap();
    let (words, trailing) = raw.as_chunks::<8>();
    assert!(trailing.is_empty());
    let (records, trailing) = words.as_chunks::<N>();
    assert!(trailing.is_empty());
    assert!(!records.is_empty());
    records
        .iter()
        .map(|row| row.map(f64::from_le_bytes))
        .collect()
}

fn read_i32(path: &Path) -> Vec<i32> {
    let raw = fs::read(path).unwrap();
    let (words, trailing) = raw.as_chunks::<4>();
    assert!(trailing.is_empty());
    words.iter().map(|&word| i32::from_le_bytes(word)).collect()
}

#[test]
fn level_dry_face_retains_the_departure_zero_sign() {
    let momentum = FrozenFaceMomentum {
        b: -0.0,
        inverse_distance: 0.01,
        gamma: 0.0,
    };
    let velocity = momentum.velocity([555.09375, 555.09375], 32.17405 * 20.0);
    assert_eq!(velocity.to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn chippewa_swe_frozen_face_terms_match_native_bitwise() {
    let Some(path) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_FACE_ORACLE") else {
        eprintln!(
            "skipping Chippewa SWE face oracle: FAST_UNSTEADY_CHIPPEWA_SWE_FACE_ORACLE unset"
        );
        return;
    };
    let path = PathBuf::from(path);
    let rows = read_records::<12>(&path.join("full-grid-pressure-face.f64"));
    for (i, row) in rows.iter().enumerate() {
        let [
            power,
            roughness,
            speed,
            gamma,
            gravity_step,
            inverse_distance,
            b,
            area,
            pressure_scale,
            implicit_step,
            weight,
            volume,
        ] = *row;
        let have = manning_gamma(power, roughness, speed, gravity_step);
        assert_eq!(have.to_bits(), gamma.to_bits(), "friction record {i}");
        let momentum = FrozenFaceMomentum {
            inverse_distance,
            b,
            gamma: have,
        };
        let have = momentum.pressure_weight(area, pressure_scale);
        assert_eq!(
            have.to_bits(),
            weight.to_bits(),
            "pressure weight record {i}"
        );
        let have = momentum.known_volume(area, implicit_step);
        assert_eq!(have.to_bits(), volume.to_bits(), "known volume record {i}");
    }
    let velocities = read_records::<7>(&path.join("full-grid-velocity-face.f64"));
    for (i, &[z0, z1, inverse_distance, b, gamma, gravity_step, want]) in
        velocities.iter().enumerate()
    {
        let momentum = FrozenFaceMomentum {
            inverse_distance,
            b,
            gamma,
        };
        let have = momentum.velocity([z0, z1], gravity_step);
        assert_eq!(have.to_bits(), want.to_bits(), "velocity record {i}");
    }
    eprintln!(
        "{} wet-face coefficients and {} velocity updates bitwise",
        rows.len(),
        velocities.len()
    );
}

fn events(path: &Path) -> impl Iterator<Item = Value> + use<> {
    let log = fs::read_to_string(path).unwrap();
    log.lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect::<Vec<_>>()
        .into_iter()
}

fn number(event: &Value, key: &str) -> usize {
    usize::try_from(event[key].as_u64().unwrap()).unwrap()
}

fn stage(reader: &mut impl Read, record: &mut [u8], stage: &mut [f64]) {
    reader.read_exact(record).unwrap();
    // Six 64-bit clock fields precede the cell WSE array.
    for (z, bytes) in stage.iter_mut().zip(record[48..].as_chunks::<8>().0) {
        *z = f64::from_le_bytes(*bytes);
    }
}

#[test]
fn chippewa_swe_rolls_forward_native_corrections_bitwise() {
    let (Some(capture), Some(rows)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_ROWS"),
    ) else {
        eprintln!("skipping Chippewa SWE stage oracle: capture or row-map capture unset");
        return;
    };
    let capture = PathBuf::from(capture);
    let rows = PathBuf::from(rows);
    let geometry = Geometry::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf")).unwrap();
    let mesh = &geometry.areas[0].mesh;
    let cell_count = mesh.physical_cell_count;
    let all_cells: Vec<_> = (0..cell_count).collect();
    let mut maps = HashMap::new();
    for event in events(&rows.join("events.jsonl")).filter(|event| event["kind"] == "row_map") {
        let key = (
            number(&event, "step"),
            number(&event, "k"),
            number(&event, "phase"),
        );
        let ids: Vec<_> = event["cell_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| usize::try_from(id.as_u64().unwrap() - 1).unwrap())
            .collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ids.len(), number(&event, "n"));
        assert!(maps.insert(key, ids).is_none());
    }
    assert!(!maps.is_empty(), "missing native partial grid row maps");
    let mut step_solves = BTreeMap::<usize, Vec<Value>>::new();
    for event in events(&capture.join("events.jsonl")).filter(|event| event["kind"] == "in") {
        step_solves
            .entry(number(&event, "step"))
            .or_default()
            .push(event);
    }
    let mut before = BufReader::new(File::open(capture.join("before.bin")).unwrap());
    let mut after = BufReader::new(File::open(capture.join("after.bin")).unwrap());
    let mut pressure = BufReader::new(File::open(capture.join("pressure.f64")).unwrap());
    let mut record = vec![0; 8 * (6 + mesh.cells.len() + mesh.faces.len())];
    let mut bytes = vec![0; 8 * cell_count];
    let mut correction = vec![0.0; cell_count];
    let mut z = vec![0.0; cell_count];
    let mut want = vec![0.0; cell_count];
    let mut partial_steps = 0;
    for (index, (step, solves)) in step_solves.iter().enumerate() {
        assert_eq!(*step, index + 1);
        stage(&mut before, &mut record, &mut z);
        stage(&mut after, &mut record, &mut want);
        let mut has_partial_solve = false;
        for event in solves {
            let n = number(event, "n");
            let ids = if n == cell_count {
                all_cells.as_slice()
            } else {
                has_partial_solve = true;
                &maps[&(*step, number(event, "k"), number(event, "phase"))]
            };
            assert_eq!(n, ids.len());
            pressure
                .seek(SeekFrom::Start(event["offset_x"].as_u64().unwrap()))
                .unwrap();
            pressure.read_exact(&mut bytes[..8 * n]).unwrap();
            for (x, bytes) in correction[..n].iter_mut().zip(bytes.as_chunks::<8>().0) {
                *x = f64::from_le_bytes(*bytes);
            }
            apply_correction(&mut z, ids, &correction[..n]).unwrap();
        }
        partial_steps += usize::from(has_partial_solve);
        for (i, (&got, &expected)) in z.iter().zip(&want).enumerate() {
            let got = got.max(f64::from(mesh.cells[i].minimum_elevation));
            assert_eq!(got.to_bits(), expected.to_bits(), "step {step}, cell {i}");
        }
    }
    assert_eq!(before.read(&mut record).unwrap(), 0);
    assert_eq!(after.read(&mut record).unwrap(), 0);
    eprintln!(
        "{} held correction steps bitwise, including {partial_steps} partial steps",
        step_solves.len()
    );
}

#[test]
fn chippewa_swe_initial_stages_match_the_native_seed() {
    use fast_unsteady_2d::boundary;
    use fast_unsteady_bundle::Bundle;

    let Some(capture) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE") else {
        eprintln!("skipping Chippewa SWE initial-stage oracle: capture unset");
        return;
    };
    let capture = PathBuf::from(capture);
    let bundle = Bundle::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf"), None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let lines = boundary::read(&bundle, &geometry).unwrap();
    let mesh = &geometry.areas[0].mesh;
    let mut before = BufReader::new(File::open(capture.join("before.bin")).unwrap());
    let mut record = vec![0; 8 * (6 + mesh.cells.len() + mesh.faces.len())];
    let mut expected = vec![0.0; mesh.physical_cell_count];
    stage(&mut before, &mut record, &mut expected);
    let initial_stage = boundary::initial_stage(mesh, &lines[0]);
    for (i, (&got, &want)) in initial_stage.iter().zip(&expected).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "Chippewa initial stage, cell {i}"
        );
    }
    eprintln!("{} physical initial stages bitwise", initial_stage.len());
}

#[test]
fn chippewa_swe_departure_speed_gate_matches_native() {
    use fast_unsteady_2d::swe_elm::advection::skips_trace;

    let Some(path) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_DEPARTURES") else {
        eprintln!("skipping Chippewa SWE advection oracle: departures unset");
        return;
    };
    let records = read_records::<19>(&PathBuf::from(path));
    let mut skipped = 0;
    for (i, record) in records.iter().enumerate() {
        let skipped_native = record[6] == 0.0;
        assert_eq!(
            skips_trace([record[4], record[5]]),
            skipped_native,
            "departure trace record {i}"
        );
        skipped += usize::from(skipped_native);
    }
    eprintln!(
        "{} native departure speed gates match, including {skipped} stationary calls",
        records.len()
    );
}

#[test]
fn chippewa_swe_face_table_and_matrix_match_native() {
    use fast_unsteady_2d::boundary::{self, BoundaryKind};
    use fast_unsteady_2d::swe_elm::pressure::{
        ActivePressure, FixedContinuityRow, interior_face_hydraulics,
    };
    use fast_unsteady_bundle::Bundle;

    let (Some(capture), Some(oracle)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_FACE_ORACLE"),
    ) else {
        eprintln!("skipping Chippewa SWE matrix oracle: capture or face oracle unset");
        return;
    };
    let capture = PathBuf::from(capture);
    let oracle = PathBuf::from(oracle);
    let bundle = Bundle::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf"), None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let lines = boundary::read(&bundle, &geometry).unwrap();
    let [area] = geometry.areas.as_slice() else {
        panic!("expected one flow area")
    };
    let mesh = &area.mesh;

    let states = read_records::<9>(&oracle.join("face-lookups.f64"));
    for (
        i,
        &[
            id,
            old0,
            old1,
            z0,
            z1,
            expected_stage,
            expected_area,
            expected_radius,
            expected_n,
        ],
    ) in states.iter().enumerate()
    {
        let (stage, section, radius) =
            interior_face_hydraulics(area, id as usize, [old0, old1], [z0, z1], 0.5);
        assert_eq!(
            stage.to_bits(),
            expected_stage.to_bits(),
            "face stage record {i}"
        );
        assert_eq!(
            section.area.to_bits(),
            expected_area.to_bits(),
            "face area record {i}"
        );
        assert_eq!(
            radius.to_bits(),
            expected_radius.to_bits(),
            "face radius record {i}"
        );
        assert_eq!(
            section.manning_n.to_bits(),
            expected_n.to_bits(),
            "face roughness record {i}"
        );
    }

    const CELLS: usize = 354;
    const FACES: usize = 814;
    const NNZ: usize = 1089;
    let stage_faces: Vec<_> = lines[0]
        .iter()
        .filter(|line| matches!(line.kind, BoundaryKind::Stage { .. }))
        .flat_map(|line| line.faces.iter().map(|face| face.index))
        .collect();
    let cells: Vec<_> = (0..mesh.physical_cell_count).collect();
    let mut pressure = ActivePressure::new(mesh, &cells).unwrap();
    let fixed = events(&capture.join("events.jsonl"))
        .find(|event| event["kind"] == "in" && event["n"] == CELLS)
        .unwrap();
    let name = fixed["pattern"].as_str().unwrap();
    for (ext, have) in [
        ("ia", &pressure.pattern().row_ptr),
        ("ja", &pressure.pattern().col_idx),
    ] {
        let raw = fs::read(capture.join(format!("patterns/{name}.{ext}.i32"))).unwrap();
        let want: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| (i32::from_le_bytes(bytes) - 1) as usize)
            .collect();
        assert_eq!(*have, want);
    }
    let systems = read_records::<{ 5 * CELLS + FACES + NNZ }>(&oracle.join("fixed-systems.f64"));
    let mut rows = vec![
        FixedContinuityRow {
            stage: 0.0,
            storage: 0.0,
            storage_derivative: 0.0,
            target: 0.0,
        };
        CELLS
    ];
    for (i, system) in systems.iter().enumerate() {
        let (columns, rest) = system.split_at(4 * CELLS);
        for (i, row) in rows.iter_mut().enumerate() {
            *row = FixedContinuityRow {
                stage: columns[i],
                storage: columns[CELLS + i],
                storage_derivative: columns[2 * CELLS + i],
                target: columns[3 * CELLS + i],
            };
        }
        let (weights, expected) = rest.split_at(FACES);
        let (expected_matrix, expected_rhs) = expected.split_at(NNZ);
        let (actual, rhs) = pressure
            .assemble_fixed(mesh, &rows, weights, &stage_faces)
            .unwrap();
        for (j, (&got, &want)) in actual.values.iter().zip(expected_matrix).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "system {i}, matrix entry {j}"
            );
        }
        for (j, (&got, &want)) in rhs.iter().zip(expected_rhs).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "system {i}, RHS row {j}");
        }
    }
    eprintln!(
        "{} subgrid face lookups and {} fixed-grid matrices and right-hand sides bitwise",
        states.len(),
        systems.len()
    );
}

#[test]
fn chippewa_swe_face_paths_match_native_with_held_velocity() {
    use fast_unsteady_2d::swe_elm::advection::{
        FaceDeparture, FacePoint, TracePoint, trace_from_face,
    };

    let (Some(capture), Some(departures)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_DEPARTURES"),
    ) else {
        eprintln!("skipping Chippewa SWE path oracle: capture or departure trace unset");
        return;
    };
    let capture = PathBuf::from(capture);
    let records = read_records::<19>(&PathBuf::from(departures));
    let geometry = Geometry::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf")).unwrap();
    let mesh = &geometry.areas[0].mesh;
    // Native writes each record on return. Reverse order therefore visits
    // the root first and then the continuation calls for its trajectory.
    let mut native = records.iter().enumerate().rev().peekable();
    let point = |face: f64, fraction| FacePoint {
        face: face as usize - 1,
        fraction,
    };
    let mut roots = 0;
    let mut continuations = 0;
    while let Some(&(i, root)) = native.peek() {
        let mut segments = 0;
        let departure = trace_from_face(
            mesh,
            point(root[1], root[2]),
            root[3],
            |entry| {
                let TracePoint::Face(entry) = entry else {
                    panic!("unexpected node transition in warmup record {i}");
                };
                let (j, segment) = native.next().expect("trace continued beyond capture");
                assert_eq!(entry.face, point(segment[1], segment[2]).face, "record {j}");
                assert_eq!(entry.fraction.to_bits(), segment[2].to_bits(), "record {j}");
                assert_eq!(segment[6], root[6], "record {j}, root {i}");
                assert_eq!(&segment[9..16], &root[9..16], "record {j}, root {i}");
                segments += 1;
                [segment[4], segment[5]]
            },
            |_, _| None,
        )
        .unwrap_or_else(|error| panic!("record {i}: {error:?}"));
        let expected = (root[6] != 0.0).then(|| FaceDeparture {
            cell: root[6] as usize - 1,
            entry: TracePoint::Face(point(root[11], root[13])),
            exit: TracePoint::Face(point(root[12], root[14])),
            travel_fraction: root[15],
        });
        assert_eq!(departure, expected, "record {i}");
        roots += 1;
        continuations += segments - 1;
    }
    assert_eq!((roots, continuations), (122_742, 9_071));
    eprintln!("{roots} native trajectories with {continuations} edge continuations matched");
}

#[test]
fn chippewa_swe_traces_all_warmup_paths_from_the_node_field() {
    use fast_unsteady_2d::swe_elm::advection::{
        FaceDeparture, FacePoint, TracePoint, backward_face_velocity, trace_from_face,
    };

    let (Some(capture), Some(trace)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_TRACE"),
    ) else {
        eprintln!("skipping Chippewa SWE node-field trace oracle: capture or trace unset");
        return;
    };
    let capture = PathBuf::from(capture);
    let trace = PathBuf::from(trace);
    let geometry = Geometry::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf")).unwrap();
    let mesh = &geometry.areas[0].mesh;
    const NODE_COUNT: usize = 461;
    assert_eq!(mesh.face_points.len(), NODE_COUNT);
    let fields = read_records::<{ 2 + 2 * NODE_COUNT }>(&trace.join("nodes.f64"));
    let records = read_records::<18>(&trace.join("paths.f64"));
    assert_eq!(fields.len(), 166);
    assert_eq!(records.len(), 131_813);

    let mut native = records.iter().rev().peekable();
    let point = |face: f64, fraction| FacePoint {
        face: face as usize - 1,
        fraction,
    };
    let mut roots = 0;
    let mut continuations = 0;
    let mut ghosts = 0;
    let mut stationary = 0;
    let mut field_id = 0;
    let mut nodes = [[0.0; 2]; NODE_COUNT];
    while let Some(&root) = native.peek() {
        assert_eq!(root[2], 0.0, "trace call {}", root[3]);
        let sweep = root[1] as usize;
        if field_id != sweep {
            field_id = sweep;
            let field = &fields[field_id - 1];
            assert_eq!(&field[..2], &root[..2]);
            nodes.copy_from_slice(field[2..].as_chunks::<2>().0);
        }
        let mut depth = 0;
        let result = trace_from_face(
            mesh,
            point(root[4], root[5]),
            root[6],
            |entry| {
                let TracePoint::Face(entry) = entry else {
                    panic!("unexpected node transition in warmup trace {}", root[3]);
                };
                let record = native.next().expect("trace continued beyond capture");
                assert_eq!(record[2] as usize, depth, "trace call {}", record[3]);
                assert_eq!(entry.face, point(record[4], record[5]).face);
                assert_eq!(entry.fraction.to_bits(), record[5].to_bits());
                let velocity = backward_face_velocity(mesh, entry, &nodes);
                assert_eq!(
                    velocity.map(f64::to_bits),
                    [record[7].to_bits(), record[8].to_bits()],
                    "trace call {}",
                    record[3]
                );
                depth += 1;
                velocity
            },
            |_, _| None,
        )
        .unwrap_or_else(|error| panic!("trace call {}: {error:?}", root[3]));
        let expected = (root[9] != 0.0).then(|| FaceDeparture {
            cell: root[9] as usize - 1,
            entry: TracePoint::Face(point(root[12], root[14])),
            exit: TracePoint::Face(point(root[13], root[15])),
            travel_fraction: root[16],
        });
        assert_eq!(result, expected, "trace call {}", root[3]);
        roots += 1;
        continuations += depth - 1;
        ghosts += usize::from(result.is_some_and(|hit| !mesh.is_physical_cell(hit.cell)));
        stationary += usize::from(result.is_none());
    }
    assert_eq!(
        (roots, continuations, ghosts, stationary),
        (122_742, 9_071, 981, 20_977)
    );
    eprintln!(
        "{roots} trajectories with {continuations} edge continuations, {ghosts} ghost stops and {stationary} stationary starts matched from captured node fields"
    );
}

#[test]
fn chippewa_swe_main_trace_matches_native_vertex_departure() {
    use fast_unsteady_2d::swe_elm::{
        advection::{FaceDeparture, FacePoint, TracePoint},
        terminal::TerminalVelocityFit,
    };
    use fast_unsteady_bundle::hdf::H5;

    let (Some(capture), Some(trace)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_MAIN_TRACE"),
    ) else {
        eprintln!("skipping Chippewa SWE main-step trace: native capture unset");
        return;
    };
    let path = PathBuf::from(capture).join("bundle/Chippewa_2D.p02.tmp.hdf");
    let h5 = H5::open(&path).unwrap();
    let geometry = Geometry::read(&h5).unwrap();
    let area = &geometry.areas[0];
    let fit = TerminalVelocityFit::read(&h5, area).unwrap();
    const NODE_COUNT: usize = 461;
    for trace in std::env::split_paths(&trace) {
        let fields = read_records::<{ 2 + 2 * NODE_COUNT }>(&trace.join("nodes.f64"));
        let paths = read_records::<18>(&trace.join("paths.f64"));
        let mut roots = 0;
        let mut vertices = 0;
        for record in paths.iter().filter(|rec| rec[2] == 0.0) {
            let field = &fields[record[1] as usize - 1];
            assert_eq!(&field[..2], &record[..2]);
            let nodes = field[2..].as_chunks::<2>().0;
            let point = |face: f64, fraction| FacePoint {
                face: face as usize - 1,
                fraction,
            };
            let endpoint = |node: f64, face, fraction| {
                if node == 0.0 {
                    TracePoint::Face(point(face, fraction))
                } else {
                    TracePoint::Node(node as usize - 1)
                }
            };
            let expected = (record[9] != 0.0).then(|| FaceDeparture {
                cell: record[9] as usize - 1,
                entry: endpoint(record[10], record[12], record[14]),
                exit: endpoint(record[11], record[13], record[15]),
                travel_fraction: record[16],
            });
            let actual = fit
                .trace_departure(&area.mesh, point(record[4], record[5]), record[6], nodes)
                .unwrap();
            assert_eq!(actual, expected, "step {}, face {}", record[0], record[4]);
            roots += 1;
            vertices += usize::from(record[10] != 0.0 || record[11] != 0.0);
        }
        assert_eq!(vertices, 1, "{}", trace.display());
        eprintln!("{roots} main trajectories including {vertices} node departure");
    }
}

#[test]
fn chippewa_swe_reconstructs_trace_node_velocities() {
    use fast_unsteady_2d::swe_elm::velocity::NodeVelocityFit;
    use fast_unsteady_bundle::hdf::H5;

    let (Some(capture), Some(reconstruction)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_RECONSTRUCTION"),
    ) else {
        eprintln!("skipping Chippewa SWE velocity fit oracle: capture or reconstruction unset");
        return;
    };
    let path = PathBuf::from(capture).join("bundle/Chippewa_2D.p02.tmp.hdf");
    let h5 = H5::open(&path).unwrap();
    let geometry = Geometry::read(&h5).unwrap();
    let area = &geometry.areas[0];
    let fit = NodeVelocityFit::read(&h5, area).unwrap();
    const FACE_COUNT: usize = 814;
    const NODE_COUNT: usize = 461;
    const FIT_INPUT_END: usize = 4 + FACE_COUNT;
    let records = read_records::<{ FIT_INPUT_END + 2 * NODE_COUNT }>(
        &PathBuf::from(reconstruction).join("fit.f64"),
    );
    let mut partial = HashMap::new();
    if let Some(path) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_PARTIAL_NODES") {
        let words = read_i32(Path::new(&path));
        let mut rest = words.as_slice();
        while let [step, sweep, count, tail @ ..] = rest {
            let (nodes, next) = tail.split_at(*count as usize);
            assert!(
                partial
                    .insert(
                        *sweep as usize,
                        (*step, nodes.iter().map(|&n| n as usize).collect::<Vec<_>>())
                    )
                    .is_none()
            );
            rest = next;
        }
        assert!(rest.is_empty());
        assert_eq!(partial.len(), 2);
    }
    let mut nodes = [[0.0; 2]; NODE_COUNT];
    let mut full_count = 0;
    let mut partial_count = 0;
    for row in records {
        let active = if row[3] == 0.0 {
            full_count += NODE_COUNT;
            None
        } else {
            let Some((step, active)) = partial.remove(&(row[1] as usize)) else {
                continue;
            };
            assert_eq!(row[0], f64::from(step));
            partial_count += NODE_COUNT;
            Some(active)
        };
        fit.refresh(&row[4..FIT_INPUT_END], &mut nodes, active.as_deref())
            .unwrap();
        let expected = row[FIT_INPUT_END..].as_chunks::<2>().0;
        for (node, (&have, &want)) in nodes.iter().zip(expected).enumerate() {
            assert_eq!(
                have.map(f64::to_bits),
                want.map(f64::to_bits),
                "sweep {}, node {node}",
                row[1]
            );
        }
    }
    assert_eq!(full_count, 75_604);
    assert!(partial.is_empty());
    eprintln!(
        "{full_count} full-grid and {partial_count} partial-grid node velocity vectors bitwise"
    );
}

#[test]
fn chippewa_swe_reconstructs_terminal_fields_across_partial_sweeps() {
    use fast_unsteady_2d::swe_elm::advection::FacePoint;
    use fast_unsteady_2d::swe_elm::terminal::{ActiveTerminalStencils, TerminalVelocityFit};
    use fast_unsteady_bundle::hdf::H5;

    let (Some(capture), Some(reconstruction), Some(facecalc), Some(partial_geometry)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_RECONSTRUCTION"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_FACECALC"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_PARTIAL_GEOMETRY"),
    ) else {
        eprintln!("skipping Chippewa SWE terminal fields oracle: reconstruction fixtures unset");
        return;
    };
    let path = PathBuf::from(capture).join("bundle/Chippewa_2D.p02.tmp.hdf");
    let h5 = H5::open(&path).unwrap();
    let geometry = Geometry::read(&h5).unwrap();
    let area = &geometry.areas[0];
    let mesh = &area.mesh;
    const FACE_COUNT: usize = 814;
    const MIDPOINT_START: usize = 3 + 3 * FACE_COUNT;
    assert_eq!(mesh.faces.len(), FACE_COUNT);
    let sweeps = read_records::<{ 3 + 7 * FACE_COUNT }>(&PathBuf::from(facecalc));
    let reconstruction = PathBuf::from(reconstruction);
    let samples = read_records::<12>(&reconstruction.join("terminal.f64"));
    let mut samples = samples.iter().peekable();
    let mut partial = HashMap::new();
    let words = read_i32(Path::new(&partial_geometry));
    let mut rest = words.as_slice();
    while let [step, sweep, face_count, node_count, tail @ ..] = rest {
        let (faces, tail) = tail.split_at(*face_count as usize);
        let (nodes, next) = tail.split_at(*node_count as usize);
        let faces: Vec<_> = faces.iter().map(|&id| id as usize).collect();
        let nodes: Vec<_> = nodes.iter().map(|&id| id as usize).collect();
        assert!(
            partial
                .insert(*sweep as usize, (*step, faces, nodes))
                .is_none()
        );
        rest = next;
    }
    assert!(rest.is_empty());
    assert_eq!(partial.len(), 2);
    let fit = TerminalVelocityFit::read(&h5, area).unwrap();
    let mut fields = fit.empty_fields();
    let initial_area = read_records::<FACE_COUNT>(&reconstruction.join("initial-area.f64"));
    assert_eq!(initial_area.len(), 1);
    fit.refresh(&[0.0; FACE_COUNT], &initial_area[0], &mut fields, None)
        .unwrap();
    let start = std::time::Instant::now();
    let mut step = 0.0;
    let mut count = 0;
    for (index, row) in sweeps.iter().enumerate() {
        let sweep = index + 1;
        if step != row[0] {
            step = row[0];
            while let Some(sample) = samples.next_if(|sample| sample[0] == step) {
                let face = sample[3] as usize - 1;
                let cell = sample[2] as usize - 1;
                let point = FacePoint {
                    face,
                    fraction: sample[4],
                };
                let got = fit.sample(mesh, &fields, cell, point);
                assert_eq!(
                    got.map(f64::to_bits),
                    [sample[10].to_bits(), sample[11].to_bits()],
                    "step {step}, terminal sample {count}, face {face}, host {cell}"
                );
                count += 1;
            }
        }
        let active = partial.remove(&sweep);
        assert_eq!(active.is_some(), row[1] != 0.0, "sweep {sweep}");
        let active = active.as_ref().map(|(step, faces, nodes)| {
            assert_eq!(row[0], f64::from(*step));
            ActiveTerminalStencils { faces, nodes }
        });
        fit.refresh(
            &row[3..3 + FACE_COUNT],
            &row[3 + FACE_COUNT..3 + 2 * FACE_COUNT],
            &mut fields,
            active,
        )
        .unwrap();
        for (face, values) in row[MIDPOINT_START..].as_chunks::<4>().0.iter().enumerate() {
            let point = FacePoint {
                face,
                fraction: 0.5,
            };
            for (side, &cell) in mesh.faces[face].cells.iter().enumerate() {
                let computed = fit.sample(mesh, &fields, cell, point);
                let expected = [values[2 * side], values[2 * side + 1]];
                assert_eq!(
                    computed.map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "sweep {sweep}, face {face}, side {side}"
                );
            }
        }
    }
    assert!(samples.next().is_none());
    assert!(partial.is_empty());
    assert_eq!(sweeps.len(), 166);
    assert_eq!(count, 203_530);
    eprintln!(
        "{} sided midpoint vectors and {count} terminal samples bitwise in {:.03} s",
        2 * FACE_COUNT * sweeps.len(),
        start.elapsed().as_secs_f64()
    );
}

#[test]
fn chippewa_swe_interpolates_terminal_face_velocity_bitwise() {
    use fast_unsteady_2d::swe_elm::velocity::terminal_face_velocity;

    let Some(reconstruction) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_RECONSTRUCTION") else {
        eprintln!("skipping Chippewa SWE terminal velocity oracle: reconstruction unset");
        return;
    };
    let rows = read_records::<12>(&PathBuf::from(reconstruction).join("terminal.f64"));
    assert_eq!(rows.len(), 203_530);
    for (i, row) in rows.iter().enumerate() {
        let endpoint = (row[7] != 0.0).then_some([row[8], row[9]]);
        let velocity = terminal_face_velocity(row[4], [row[5], row[6]], endpoint);
        assert_eq!(
            velocity.map(f64::to_bits),
            [row[10].to_bits(), row[11].to_bits()],
            "terminal sample {i}"
        );
    }
    eprintln!(
        "{} terminal face velocities bitwise with held face and endpoint fields",
        rows.len()
    );
}

#[test]
fn chippewa_swe_reads_prescribed_boundary_terms_from_the_bundle() {
    use fast_unsteady_2d::boundary;
    use fast_unsteady_2d::swe_elm::FaceContinuityFlux;
    use fast_unsteady_2d::swe_elm::boundary::{PrescribedBoundaries, Prescription};
    use fast_unsteady_2d::swe_elm::pressure::projected_inverse_distances;
    use fast_unsteady_bundle::Bundle;

    let (Some(capture), Some(oracle)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_BOUNDARY"),
    ) else {
        eprintln!("skipping Chippewa SWE boundary oracle: capture or boundary oracle unset");
        return;
    };
    let path = PathBuf::from(capture).join("bundle/Chippewa_2D.p02.tmp.hdf");
    let bundle = Bundle::open(&path, None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let lines = boundary::read(&bundle, &geometry).unwrap();
    let mut forcing = PrescribedBoundaries::new(&geometry.areas[0], &lines[0]).unwrap();
    let (step_hours, ramp_hours) = chippewa_swe_warmup(&bundle);
    let seconds = 3600.0 * step_hours;
    let inverse = projected_inverse_distances(&geometry.areas[0].mesh).unwrap();
    let oracle = PathBuf::from(oracle);
    let geometry_dump = fs::read(oracle.join("geometry.bin")).unwrap();
    for (face, (&have, want)) in inverse
        .iter()
        .zip(geometry_dump.as_chunks::<8>().0)
        .enumerate()
    {
        assert_eq!(have.to_le_bytes(), *want, "inverse distance, face {face}");
    }
    assert_eq!(inverse.len(), 814);
    let rows = read_records::<16>(&oracle.join("oracle/boundary.f64"));
    let gravity = f64::from(32.174_f32);
    let mut wet_stage_count = 0;
    let mut flow_count = 0;
    let mut stage_count = 0;
    let mut faces = &[][..];
    let mut previous_step = 0.0;
    for [
        step,
        solve,
        face,
        flow,
        elevation,
        area,
        radius,
        roughness,
        target,
        known,
        weight,
        want,
        power,
        speed,
        b,
        native_gamma,
    ] in rows
    {
        if step != previous_step {
            let ramp = (step as f32 * step_hours as f32 / ramp_hours).min(1.0);
            faces = forcing.update(0.0, Some(ramp)).unwrap();
            previous_step = step;
        }
        let face = face as usize;
        let term = faces.iter().find(|term| term.index == face).unwrap();
        let label = || format!("step {step}, solve {solve}, face {face}");
        assert_eq!(
            term.elevation.to_bits(),
            elevation.to_bits(),
            "elevation, {}",
            label()
        );
        assert_eq!(
            term.section.area.to_bits(),
            area.to_bits(),
            "area, {}",
            label()
        );
        assert_eq!(
            term.radius.to_bits(),
            radius.to_bits(),
            "radius, {}",
            label()
        );
        assert_eq!(
            term.section.manning_n.to_bits(),
            roughness.to_bits(),
            "roughness, {}",
            label()
        );
        match term.prescription {
            Prescription::Flow(discharge) => {
                assert_eq!((-discharge).to_bits(), flow.to_bits(), "flow, {}", label());
                flow_count += 1;
            }
            Prescription::Stage => stage_count += 1,
            _ => panic!("unexpected Chippewa boundary prescription"),
        }
        let pressure = if matches!(term.prescription, Prescription::Stage) && weight > 0.0 {
            let gamma = manning_gamma(power, term.section.manning_n, speed, gravity * seconds);
            let momentum = FrozenFaceMomentum {
                b,
                inverse_distance: inverse[face],
                gamma,
            };
            let pressure_weight =
                momentum.pressure_weight(term.section.area, gravity * (seconds * seconds));
            let known_volume = momentum.known_volume(term.section.area, seconds);
            assert_eq!(
                gamma.to_bits(),
                native_gamma.to_bits(),
                "gamma, {}",
                label()
            );
            assert_eq!(
                pressure_weight.to_bits(),
                weight.to_bits(),
                "weight, {}",
                label()
            );
            assert_eq!(
                known_volume.to_bits(),
                known.to_bits(),
                "known volume, {}",
                label()
            );
            wet_stage_count += 1;
            FaceContinuityFlux {
                known_volume,
                pressure_weight,
            }
        } else {
            FaceContinuityFlux {
                known_volume: 0.0,
                pressure_weight: 0.0,
            }
        };
        assert_eq!(
            term.add_to_target(target, seconds, pressure).to_bits(),
            want.to_bits(),
            "target volume, {}",
            label()
        );
    }
    assert_eq!((flow_count, stage_count, wet_stage_count), (820, 1312, 820));
    eprintln!(
        "{flow_count} prescribed flows and {stage_count} prescribed stages matched native boundary targets bitwise"
    );
    eprintln!(
        "{} inverse distances and {wet_stage_count} wet stage coefficients bitwise",
        inverse.len()
    );
}

fn chippewa_swe_warmup(bundle: &fast_unsteady_bundle::Bundle) -> (f64, f32) {
    use fast_unsteady_bundle::hdf::Value as HdfValue;

    let parameters = &bundle.summary.plan_parameters;
    let step_hours = parameters["1D-2D Warmup Time Step (hours)"]
        .as_f64()
        .unwrap();
    let area_value = |key: &str| match &parameters[key] {
        HdfValue::Floats(v) => v[0] as f32,
        value => value.as_f64().unwrap() as f32,
    };
    let ramp_hours = area_value("2D Initial Conditions Ramp Up Time (hrs)")
        * area_value("2D Boundary Condition Ramp Up Fraction");
    (step_hours, ramp_hours)
}

#[test]
fn chippewa_swe_assembles_both_warmup_partial_systems() {
    use fast_unsteady_2d::boundary;
    use fast_unsteady_2d::swe_elm::FaceContinuityFlux;
    use fast_unsteady_2d::swe_elm::boundary::{PrescribedBoundaries, Prescription};
    use fast_unsteady_2d::swe_elm::partial::PartialGrid;
    use fast_unsteady_2d::swe_elm::pressure::{
        ActivePressure, FixedContinuityRow, PartialTransport, interior_continuity_target,
        projected_inverse_distances,
    };
    use fast_unsteady_bundle::Bundle;

    let (Some(capture), Some(boundary), Some(row_capture), Some(partial_geometry)) = (
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_BOUNDARY"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_ROWS"),
        std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_PARTIAL_GEOMETRY"),
    ) else {
        eprintln!("skipping Chippewa SWE partial pressure oracle: partial-grid fixtures unset");
        return;
    };
    const FACES: usize = 814;
    const CELLS: usize = 354;
    const WITH_GHOSTS: usize = 433;
    const PARTIAL: usize = 21;
    const NONZERO_SLOTS: usize = 53;
    let oracle = PathBuf::from(boundary).join("oracle");
    let row_capture = PathBuf::from(row_capture);
    let path = PathBuf::from(capture).join("bundle/Chippewa_2D.p02.tmp.hdf");
    let bundle = Bundle::open(&path, None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let area = &geometry.areas[0];
    let mesh = &area.mesh;
    let lines = boundary::read(&bundle, &geometry).unwrap();
    let mut forcing = PrescribedBoundaries::new(area, &lines[0]).unwrap();
    let (step_hours, ramp_hours) = chippewa_swe_warmup(&bundle);
    let seconds = 3600.0 * step_hours;
    let gravity_step = seconds * f64::from(32.174_f32);
    let inverse = projected_inverse_distances(mesh).unwrap();

    let rowmaps = events(&row_capture.join("events.jsonl"))
        .filter(|e| e["kind"] == "row_map" && matches!(number(e, "step"), 53 | 54))
        .map(|e| {
            let cells: Vec<_> = e["cell_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize - 1)
                .collect();
            (number(&e, "step"), cells)
        })
        .collect::<HashMap<_, _>>();
    let mask_data = read_i32(Path::new(&partial_geometry));
    let pattern_data = read_i32(&oracle.join("partial-pattern.i32"));
    let records = read_records::<
        { 1 + WITH_GHOSTS + 4 * CELLS + 6 * FACES + NONZERO_SLOTS + PARTIAL },
    >(&oracle.join("partial-systems.f64"));
    let selection = read_records::<{ 4 + 2 * WITH_GHOSTS }>(&oracle.join("partial-decision.f64"));
    assert_eq!(selection.len(), 166);
    let mut selected = HashMap::new();
    for record in selection {
        let [step, outer, tolerance, is_partial] = record[..4].try_into().unwrap();
        let step = step as usize;
        let (before, after) = record[4..].split_at(WITH_GHOSTS);
        let grid = if outer == 1.0 {
            let prescribed = lines[0]
                .iter()
                .flat_map(|line| line.faces.iter().map(|face| face.index));
            PartialGrid::from_previous_stage(mesh, before, prescribed)
        } else {
            PartialGrid::from_stage_change(mesh, before, after, tolerance)
        }
        .unwrap();
        assert_eq!(
            grid.is_some(),
            is_partial != 0.0,
            "step {step}, outer {outer}"
        );
        if let Some(grid) = grid {
            assert!(selected.insert(step, grid).is_none());
        }
    }
    eprintln!(
        "166 geometry-derived full/partial decisions match, including both transitions to partial grids"
    );
    let mut masks = mask_data.as_slice();
    let mut patterns = pattern_data.as_slice();
    let mut last_step = 0;
    let mut checked_frozen = 0;
    assert_eq!((records.len(), rowmaps.len()), (2, 2));
    for record in records {
        let step = record[0] as usize;
        let [id, _, face_count, node_count, rest @ ..] = masks else {
            panic!("missing partial mask")
        };
        assert_eq!(*id as usize, step);
        let face_count = *face_count as usize;
        let node_count = *node_count as usize;
        let grid = selected.remove(&step).unwrap();
        let active_faces = grid.face_mask;
        assert!(
            grid.faces
                .iter()
                .copied()
                .eq(rest[..face_count].iter().map(|&id| id as usize))
        );
        assert!(
            grid.nodes
                .iter()
                .copied()
                .eq(rest[face_count..face_count + node_count]
                    .iter()
                    .map(|&id| id as usize))
        );
        masks = &rest[face_count + node_count..];

        let (stage, items) = record[1..].split_at(WITH_GHOSTS);
        let (previous_volume, items) = items.split_at(CELLS);
        let (volume, items) = items.split_at(CELLS);
        let (derivative, items) = items.split_at(CELLS);
        let (weights, items) = items.split_at(FACES);
        let (known, items) = items.split_at(FACES);
        let (old_b, items) = items.split_at(FACES);
        let (old_gamma, items) = items.split_at(FACES);
        let (old_area, items) = items.split_at(FACES);
        let (native_discharge, items) = items.split_at(FACES);
        let (native_target, items) = items.split_at(CELLS);
        let (values, rhs) = items.split_at(NONZERO_SLOTS);
        let cells = &grid.cells;
        assert_eq!(cells, &rowmaps[&step]);
        let (ptr, tail) = patterns.split_at(PARTIAL + 1);
        let (cols, tail) = tail.split_at(NONZERO_SLOTS);
        patterns = tail;
        let active_cells = |cell| cells.binary_search(&cell).is_ok();
        let mut frozen_discharge = [0.0; FACES];
        for (face, geom) in mesh.faces.iter().enumerate() {
            if active_faces[face]
                || mesh.boundary_cell(face).is_some()
                || !geom.cells.iter().copied().any(active_cells)
            {
                continue;
            }
            let momentum = FrozenFaceMomentum {
                b: old_b[face],
                gamma: old_gamma[face],
                inverse_distance: inverse[face],
            };
            let discharge = if old_area[face] > 0.0 {
                momentum.discharge(geom.cells.map(|c| stage[c]), gravity_step, old_area[face])
            } else {
                0.0
            };
            assert_eq!(
                discharge.to_bits(),
                native_discharge[face].to_bits(),
                "step {step}, frozen face {face}"
            );
            checked_frozen += 1;
            frozen_discharge[face] = discharge;
        }
        let partial = Some(PartialTransport {
            active_faces: &active_faces,
            frozen_discharge: &frozen_discharge,
            seconds,
        });
        let mut target: Vec<_> = cells
            .iter()
            .map(|&cell| {
                interior_continuity_target(mesh, cell, previous_volume[cell], known, partial)
            })
            .collect();
        let mut schedule = &[][..];
        for k in last_step + 1..=step {
            let ramp = (k as f32 * step_hours as f32 / ramp_hours).min(1.0);
            schedule = forcing.update(0.0, Some(ramp)).unwrap();
        }
        last_step = step;
        let mut stage_faces = Vec::new();
        for &term in schedule {
            if !active_faces[term.index] {
                continue;
            }
            let row = cells.binary_search(&term.cell).unwrap();
            if matches!(term.prescription, Prescription::Stage) {
                stage_faces.push(term.index);
            }
            let pressure = FaceContinuityFlux {
                known_volume: known[term.index],
                pressure_weight: weights[term.index],
            };
            target[row] = term.add_to_target(target[row], seconds, pressure);
        }
        let rows: Vec<_> = cells
            .iter()
            .zip(target)
            .map(|(&cell, target)| {
                assert_eq!(
                    target.to_bits(),
                    native_target[cell].to_bits(),
                    "step {step}, cell {cell}"
                );
                FixedContinuityRow {
                    stage: stage[cell],
                    storage: volume[cell],
                    storage_derivative: derivative[cell],
                    target,
                }
            })
            .collect();
        let mut pressure = ActivePressure::new(mesh, cells).unwrap();
        let (matrix, got_rhs) = pressure
            .assemble_partial(mesh, &rows, weights, &stage_faces, &active_faces)
            .unwrap();
        assert!(
            matrix
                .pattern
                .row_ptr
                .iter()
                .copied()
                .eq(ptr.iter().map(|&entry| entry as usize))
        );
        assert!(
            matrix
                .pattern
                .col_idx
                .iter()
                .copied()
                .eq(cols.iter().map(|&entry| entry as usize))
        );
        for (i, (&have, &want)) in matrix.values.iter().zip(values).enumerate() {
            assert_eq!(have.to_bits(), want.to_bits(), "step {step}, entry {i}");
        }
        for (i, (&have, &want)) in got_rhs.iter().zip(rhs).enumerate() {
            assert_eq!(have.to_bits(), want.to_bits(), "step {step}, RHS row {i}");
        }
    }
    assert!(masks.is_empty() && patterns.is_empty() && selected.is_empty());
    assert_eq!(checked_frozen, 24);
    eprintln!(
        "{checked_frozen} frozen discharges, both partial matrices and all 42 RHS rows bitwise"
    );
}

#[cfg(feature = "mkl-link")]
#[test]
fn chippewa_swe_advances_the_complete_plan_from_its_own_state() {
    use fast_unsteady_2d::{
        boundary,
        swe_elm::step::{StepControls, SweElm},
    };
    use fast_unsteady_bundle::Bundle;
    use fast_unsteady_linalg::{
        CsrMatrix, CsrPattern, LinearSolver, SolverError, pardiso::PardisoSolver,
    };
    use fast_unsteady_results::time::parse_interval;
    use std::{cell::RefCell, rc::Rc};

    const WARMUP_STEPS: usize = 100;
    const CHECKED_STEPS: usize = 24_580;
    let Some(capture) = std::env::var_os("FAST_UNSTEADY_CHIPPEWA_SWE_CAPTURE") else {
        eprintln!("skipping Chippewa SWE independent steps: native capture unset");
        return;
    };
    if std::env::var_os("FAST_UNSTEADY_INTEL_LIBM").is_none() {
        eprintln!("skipping Chippewa SWE independent steps: Intel libm unset");
        return;
    }
    struct NativeSweep {
        log: std::vec::IntoIter<Value>,
        packed: File,
        count: usize,
    }
    struct ComparedSolver {
        backend: PardisoSolver,
        oracle: Rc<RefCell<NativeSweep>>,
    }
    impl LinearSolver for ComparedSolver {
        fn name(&self) -> &'static str {
            self.backend.name()
        }
        fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
            self.backend.analyze(pattern)
        }
        fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
            self.backend.factor(matrix)
        }
        fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
            self.backend.solve(rhs, x)
        }
        fn factor_solve(
            &mut self,
            matrix: &CsrMatrix,
            rhs: &[f64],
            x: &mut [f64],
        ) -> Result<(), SolverError> {
            let mut oracle = self.oracle.borrow_mut();
            let event = oracle.log.next().expect("extra SWE pressure sweep");
            oracle.count += 1;
            let id = oracle.count;
            let step = number(&event, "step");
            assert_eq!(
                matrix.pattern.n,
                number(&event, "n"),
                "step {step}, sweep {id}"
            );
            let mut check = |kind: &str, have: &[f64]| {
                let offset = event[format!("offset_{kind}")].as_u64().unwrap();
                oracle.packed.seek(SeekFrom::Start(offset)).unwrap();
                let mut raw = vec![0; 8 * have.len()];
                oracle.packed.read_exact(&mut raw).unwrap();
                for (i, (&have, &bytes)) in have.iter().zip(raw.as_chunks::<8>().0).enumerate() {
                    let want = f64::from_le_bytes(bytes);
                    assert_eq!(
                        have.to_bits(),
                        want.to_bits(),
                        "step {step}, sweep {id}, {kind} entry {i}, have {have:.17e}, want {want:.17e}"
                    );
                }
            };
            check("a", &matrix.values);
            check("b", rhs);
            self.backend.factor_solve(matrix, rhs, x)?;
            check("x", x);
            Ok(())
        }
    }

    let capture = PathBuf::from(capture);
    let bundle = Bundle::open(&capture.join("bundle/Chippewa_2D.p02.tmp.hdf"), None).unwrap();
    let geometry = Geometry::from_bundle(&bundle).unwrap();
    let boundaries = boundary::read(&bundle, &geometry).unwrap();
    let area = &geometry.areas[0];
    let mesh = &area.mesh;
    let log: Vec<_> = events(&capture.join("events.jsonl"))
        .filter(|event| event["kind"] == "in")
        .collect();
    let count = log.len();
    assert_eq!(count, 35_422);
    let oracle = Rc::new(RefCell::new(NativeSweep {
        log: log.into_iter(),
        packed: File::open(capture.join("pressure.f64")).unwrap(),
        count: 0,
    }));
    let solver = |partial| {
        Box::new(ComparedSolver {
            backend: PardisoSolver::native_spd(partial),
            oracle: Rc::clone(&oracle),
        })
    };
    let mut engine = SweElm::new(
        &bundle.h5,
        area,
        &boundaries[0],
        solver(false),
        solver(true),
    )
    .unwrap();
    let (step_hours, ramp_hours) = chippewa_swe_warmup(&bundle);
    let controls = StepControls {
        seconds: step_hours * 3600.0,
        stage_tolerance: f64::from(0.01_f32),
        volume_tolerance: f64::from(0.01_f32),
        maximum_sweeps: 21,
    };
    let main_seconds = parse_interval(&bundle.summary.plan.computation_interval).unwrap() as f64;
    let main_controls = StepControls {
        seconds: main_seconds,
        ..controls
    };
    let mut after = BufReader::new(File::open(capture.join("after.bin")).unwrap());
    let mut expected = vec![0.0; mesh.cells.len() + mesh.faces.len()];
    let mut record = vec![0; 8 * (6 + expected.len())];
    let start = std::time::Instant::now();
    for k in 1..=CHECKED_STEPS {
        let result = if k <= WARMUP_STEPS {
            let ramp = (k as f32 * step_hours as f32 / ramp_hours).min(1.0);
            engine.step(0.0, Some(ramp), controls)
        } else {
            let sample = (k - WARMUP_STEPS) as f64 * main_seconds;
            engine.step(sample, None, main_controls)
        };
        let outcome = result.unwrap_or_else(|e| panic!("step {k}: {e}"));
        if k == 4_613 {
            assert_eq!(outcome.sweeps, main_controls.maximum_sweeps);
            assert_eq!(outcome.pressure_solves, main_controls.maximum_sweeps);
            assert!(!outcome.converged);
            assert!(outcome.maximum_stage_change >= main_controls.stage_tolerance);
        }
        if k == 4_649 {
            assert_eq!(outcome.sweeps, 7);
            assert!(outcome.converged);
            assert_eq!(
                outcome.maximum_stage_change.to_bits(),
                0.005135782662591737_f64.to_bits()
            );
        }
        if k == 4_717 {
            assert_eq!(outcome.sweeps, 1);
            assert_eq!(outcome.pressure_solves, 2);
            assert!(outcome.converged);
        }
        if k == 5_119 {
            assert_eq!(outcome.sweeps, 12);
            assert_eq!(outcome.pressure_solves, main_controls.maximum_sweeps);
            assert!(!outcome.converged);
        }
        if k == 5_123 {
            assert_eq!(outcome.sweeps, 6);
            assert_eq!(outcome.pressure_solves, 22);
            assert!(!outcome.converged);
        }
        stage(&mut after, &mut record, &mut expected);
        let got = engine.state();
        for (i, (&have, &want)) in got
            .stage
            .iter()
            .chain(&got.normal_velocity)
            .zip(&expected)
            .enumerate()
        {
            assert_eq!(
                have.to_bits(),
                want.to_bits(),
                "step {k}, field entry {i}, have {have:.17e}, want {want:.17e}"
            );
        }
    }
    assert_eq!(oracle.borrow().count, count);
    eprintln!(
        "{CHECKED_STEPS} timesteps and {count} pressure systems bitwise from Rust state in {:.03} s",
        start.elapsed().as_secs_f64()
    );
}
