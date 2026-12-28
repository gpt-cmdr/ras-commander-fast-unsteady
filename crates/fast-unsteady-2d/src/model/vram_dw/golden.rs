//! Golden vectors for the plugin's C++ test (`cuda/test_dw_vram.cpp`).
//!
//! The header `cuda/dw_golden_vectors.h` holds a small mesh in the layout a device session takes,
//! the boundary rows of a few steps, and what this crate's own engine and tables give for them. The
//! C++ test compares both its host reference and the device step with these numbers, so neither can
//! drift from the Rust engine unseen. A change of the diffusion-wave rules changes the vectors; the
//! test here then fails until they are written again:
//!
//! ```text
//! FAST_UNSTEADY_WRITE_DW_GOLDEN=1 cargo test -p ras-commander-fast-unsteady-2d \
//!     --features gpu-amg --lib golden
//! ```

use super::*;
use crate::boundary::{BoundaryFace, Hydrograph};
use crate::dw::{DiffusionWave, StepControls};
use crate::forcing::{MANNING_ENGLISH_SCALE, interior_face_stage};
use crate::htab::{FaceMemo, HydraulicTables, Tables, cell_storage, face_section};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use fast_unsteady_linalg::skyline::SkylineSolver;
use std::fmt::Write as _;
use std::path::Path;

const NX: usize = 5;
const NY: usize = 4;
const DX: f64 = 50.0;
const STEPS: usize = 8;
const SECONDS: f64 = 15.0;

/// A valley that falls to the east, with two channel rows two feet below the banks.
fn bed(cell: usize) -> f32 {
    let (x, y) = (cell % NX, cell / NX);
    let bank = if y == 1 || y == 2 { 0.0 } else { 2.0 };
    104.0 - 0.375 * x as f32 + bank + 0.0625 * y as f32
}

/// The mesh of `NX` by `NY` square cells, every outer face with its ghost cell.
fn valley() -> FlowArea {
    let cells = NX * NY;
    let node = |x: usize, y: usize| y * (NX + 1) + x;
    let mut faces: Vec<Face> = Vec::new();
    let mut rings: Vec<[Option<OrientedFace>; 4]> = vec![[None; 4]; cells];
    // Sides in ring order: south, east, north, west. The points run counter-clockwise around the
    // face's first cell.
    let side = |cell: usize, side: usize| {
        let (x, y) = (cell % NX, cell / NX);
        match side {
            0 => ([node(x, y), node(x + 1, y)], [0.0, -1.0]),
            1 => ([node(x + 1, y), node(x + 1, y + 1)], [1.0, 0.0]),
            2 => ([node(x + 1, y + 1), node(x, y + 1)], [0.0, 1.0]),
            _ => ([node(x, y + 1), node(x, y)], [-1.0, 0.0]),
        }
    };
    let mut ghosts = 0;
    let mut add = |cell: usize, at: usize, other: Option<usize>| {
        let (points, unit_normal) = side(cell, at);
        let face = faces.len();
        rings[cell][at] = Some(OrientedFace {
            face,
            orientation: 1,
        });
        let second = other.unwrap_or_else(|| {
            ghosts += 1;
            cells + ghosts - 1
        });
        if let Some(other) = other {
            rings[other][(at + 2) % 4] = Some(OrientedFace {
                face,
                orientation: -1,
            });
        }
        faces.push(Face {
            cells: [cell, second],
            points,
            unit_normal,
            length: DX as f32,
            minimum_elevation: other.map_or(bed(cell), |other| bed(cell).max(bed(other))),
        });
    };
    for cell in 0..cells {
        let (x, y) = (cell % NX, cell / NX);
        if x + 1 < NX {
            add(cell, 1, Some(cell + 1));
        }
        if y + 1 < NY {
            add(cell, 2, Some(cell + NX));
        }
    }
    for y in 0..NY {
        add(y * NX, 3, None);
        add(y * NX + NX - 1, 1, None);
    }
    for x in 0..NX {
        add(x, 0, None);
        add((NY - 1) * NX + x, 2, None);
    }

    let mut cell_faces = Vec::new();
    let mut all: Vec<Cell> = Vec::new();
    for (cell, ring) in rings.iter().enumerate() {
        let start = cell_faces.len();
        cell_faces.extend(ring.map(|face| face.expect("every side has a face")));
        all.push(Cell {
            center: [
                (0.5 + (cell % NX) as f64) * DX,
                (0.5 + (cell / NX) as f64) * DX,
            ],
            minimum_elevation: bed(cell),
            surface_area: (DX * DX) as f32,
            faces: start..cell_faces.len(),
        });
    }
    for face in faces.iter().filter(|face| face.cells[1] >= cells) {
        let inside = &all[face.cells[0]];
        all.push(Cell {
            center: [0, 1].map(|k| inside.center[k] + DX * f64::from(face.unit_normal[k])),
            minimum_elevation: inside.minimum_elevation,
            surface_area: 0.0,
            faces: cell_faces.len()..cell_faces.len(),
        });
    }
    let points = (0..=NY)
        .flat_map(|y| (0..=NX).map(move |x| [x as f64 * DX, y as f64 * DX]))
        .collect();

    // Depth, wetted part of the cell volume; depth, flow area, perimeter, Manning's n.
    let cell_rows =
        |z: f32| [[0.0, 0.0], [0.5, 350.0], [1.5, 2100.0], [3.0, 5700.0]].map(|[d, v]| [z + d, v]);
    let face_rows = |z: f32| {
        [
            [0.0, 0.0, 0.0, 0.035],
            [0.5, 7.0, 29.0, 0.035],
            [1.5, 42.0, 45.0, 0.04],
            [3.0, 114.0, 53.0, 0.05],
        ]
        .map(|[d, a, p, n]| [z + d, a, p, n])
    };
    let tables = HydraulicTables {
        cell_volume: Arc::new(Tables::from_owned(
            (0..all.len())
                .map(|c| {
                    if c < cells {
                        4 * c..4 * c + 4
                    } else {
                        4 * cells..4 * cells
                    }
                })
                .collect(),
            (0..cells).flat_map(|c| cell_rows(bed(c))).collect(),
        )),
        face_area: Arc::new(Tables::from_owned(
            (0..faces.len()).map(|f| 4 * f..4 * f + 4).collect(),
            faces
                .iter()
                .flat_map(|face| face_rows(face.minimum_elevation))
                .collect(),
        )),
        face_memo: FaceMemo::new(faces.len()),
    };
    let mesh = Mesh::with_edge_vectors(all, faces, points, cells, cell_faces);
    FlowArea::new("valley".into(), mesh, tables)
}

/// Inflow on the two west channel faces, a normal-depth and a stage face at the east end.
fn boundaries(area: &FlowArea) -> Vec<BoundaryLine> {
    let outer = |cell: usize, normal: f32| {
        let index = (area.mesh.faces.iter())
            .position(|face| {
                face.cells[0] == cell && face.cells[1] >= NX * NY && face.unit_normal[0] == normal
            })
            .expect("an outer face");
        BoundaryFace {
            index,
            fraction: 1.0,
        }
    };
    let line = |name: &str, kind, faces| BoundaryLine {
        name: name.into(),
        kind,
        faces,
    };
    let end = 1.0;
    vec![
        line(
            "In",
            BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, end], vec![60.0, 6000.0]),
                energy_slope: 0.002,
            },
            vec![outer(NX, -1.0), outer(2 * NX, -1.0)],
        ),
        line(
            "Out",
            BoundaryKind::NormalDepth {
                energy_slope: 0.003,
            },
            vec![outer(2 * NX - 1, 1.0)],
        ),
        line(
            "Lake",
            BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, end], vec![103.25, 108.0]),
                use_initial_stage: false,
            },
            vec![outer(3 * NX - 1, 1.0)],
        ),
    ]
}

fn array(out: &mut String, kind: &str, name: &str, values: impl Iterator<Item = String>) {
    let values: Vec<String> = values.collect();
    writeln!(out, "static const {kind} {name}[{}] = {{", values.len()).unwrap();
    for row in values.chunks(6) {
        writeln!(out, "    {},", row.join(", ")).unwrap();
    }
    writeln!(out, "}};").unwrap();
}

fn doubles<'a>(out: &mut String, name: &str, values: impl IntoIterator<Item = &'a f64>) {
    let bits = |v: &f64| format!("0x{:016x}ULL", v.to_bits());
    array(out, "uint64_t", name, values.into_iter().map(bits));
}

fn floats(out: &mut String, name: &str, values: &[f32]) {
    let bits = |v: &f32| format!("0x{:08x}u", v.to_bits());
    array(out, "uint32_t", name, values.iter().map(bits));
}

fn integers<T: Copy + Into<i64>>(out: &mut String, kind: &str, name: &str, values: &[T]) {
    let text = |v: &T| (*v).into().to_string();
    array(out, kind, name, values.iter().map(text));
}

/// The table and face-stage rules at elevations in, between, on and beyond the knots.
fn rules(out: &mut String, area: &FlowArea) {
    let cell = area.tables.cell_volume.curve(0);
    let face = area.tables.face_area.curve(0);
    let base = f64::from(cell[0][0]);
    let mut rows: Vec<[f64; 6]> = Vec::new();
    for depth in [
        -1.0,
        0.0,
        1e-9,
        0.1,
        0.5,
        0.7,
        1.5,
        2.3,
        3.0,
        3.000_000_1,
        9.75,
    ] {
        let z = base + depth;
        let (volume, slope) = cell_storage(cell, DX * DX, z);
        let (section, radius) = face_section(face, DX, z, MANNING_ENGLISH_SCALE);
        rows.push([z, volume, slope, section.area, section.manning_n, radius]);
    }
    writeln!(
        out,
        "// elevation, then cell 0: volume, wetted area; face 0: flow area, scaled n, radius"
    )
    .unwrap();
    doubles(out, "RULE_SECTION", rows.iter().flatten());
    let mut stages: Vec<[f64; 6]> = Vec::new();
    for (stage, invert, face_invert) in [
        ([101.0, 101.0], [100.0, 99.0], 100.0),
        ([101.0, 100.5], [100.0, 100.0], 100.0),
        ([100.4, 99.2], [100.0, 99.0], 100.0),
        ([99.2, 100.4], [99.0, 100.0], 100.0),
        ([101.3, 99.7], [100.0, 99.0], 100.0),
        ([101.3, 100.9], [100.0, 99.0], 100.25),
        ([102.0, 99.7], [100.0, 99.0], 100.0),
        ([100.1, 99.7], [100.0, 99.0], 100.25),
    ] {
        let z = interior_face_stage(stage, invert, face_invert);
        stages.push([stage[0], stage[1], invert[0], invert[1], face_invert, z]);
    }
    writeln!(
        out,
        "// stages a and b, beds a and b, face bed; the face water surface"
    )
    .unwrap();
    doubles(out, "RULE_FACE_STAGE", stages.iter().flatten());
}

fn header() -> String {
    let area = valley();
    let lines = boundaries(&area);
    let n = area.mesh.physical_cell_count;
    let nf = area.mesh.faces.len();
    let fixed = build_static_upload(&area).unwrap();
    assert!(fixed.hilbert.is_none(), "device order is mesh order");

    let mut out = String::from(
        "// MIT License — generated by crates/fast-unsteady-2d/src/model/vram_dw/golden.rs from the\n\
         // Rust diffusion-wave engine. Do not edit; that file says how to write it again.\n\
         // Floating-point values are bit patterns.\n\
         #ifndef FAST_UNSTEADY_DW_GOLDEN_VECTORS_H\n\
         #define FAST_UNSTEADY_DW_GOLDEN_VECTORS_H\n\n\
         #include <cstdint>\n\n\
         namespace dw_golden {\n\n",
    );
    writeln!(out, "constexpr int32_t CELLS = {n};").unwrap();
    writeln!(out, "constexpr int32_t FACES = {nf};").unwrap();
    writeln!(out, "constexpr int32_t STEPS = {STEPS};").unwrap();
    writeln!(out, "constexpr double SECONDS = {SECONDS:?};\n").unwrap();

    rules(&mut out, &area);
    let mut stage: Vec<f64> = (0..n).map(|c| f64::from(bed(c))).collect();
    for cell in [NX, 2 * NX, NX + 1] {
        stage[cell] += 1.25;
    }
    let (o, f) = (&mut out, &fixed);
    writeln!(o, "\n// The mesh, as `FuGpuDwMeshDesc` takes it").unwrap();
    doubles(o, "INITIAL_STAGE", &stage);
    floats(o, "CELL_MIN_ELEV", &f.cell_min_elev);
    floats(o, "CELL_SURFACE_AREA", &f.cell_surface_area);
    integers(o, "int32_t", "UPPER_ROW_PTR", &f.upper_row_ptr);
    integers(o, "int32_t", "UPPER_COL_IDX", &f.upper_col_idx);
    integers(o, "int32_t", "FACE_CELL_A", &f.face_cell_a);
    integers(o, "int32_t", "FACE_CELL_B", &f.face_cell_b);
    floats(o, "FACE_LENGTH", &f.face_length);
    floats(o, "FACE_MIN_ELEV", &f.face_min_elev);
    doubles(o, "FACE_INV_DIST", &f.face_inv_dist);
    doubles(o, "FACE_OUTPUT_INV_DIST", &f.face_output_inv_dist);
    integers(o, "int32_t", "FACE_UPPER_SLOT", &f.face_upper_slot);
    integers(o, "uint8_t", "FACE_IS_BOUNDARY", &f.face_is_boundary);
    integers(o, "int8_t", "FACE_BOUNDARY_SIGN", &f.face_boundary_sign);
    integers(o, "uint8_t", "FACE_TYPE", &f.face_type);
    integers(o, "uint32_t", "CELL_FACE_OFFSETS", &f.cell_face_offsets);
    integers(o, "uint32_t", "CELL_FACE_ENTRIES", &f.cell_face_entries);
    integers(o, "int32_t", "GRAD_ROW_PTR", &f.grad_row_ptr);
    integers(o, "int32_t", "GRAD_NBR_FACE", &f.grad_nbr_face);
    doubles(o, "GRAD_WEIGHT", &f.grad_weight);
    integers(o, "uint32_t", "CELL_HTAB_OFFSETS", &f.cell_htab_offsets);
    floats(o, "CELL_HTAB_ELEV", &f.cell_htab_elev);
    floats(o, "CELL_HTAB_VOL", &f.cell_htab_vol);
    integers(o, "uint32_t", "FACE_HTAB_OFFSETS", &f.face_htab_offsets);
    floats(o, "FACE_HTAB_ELEV", &f.face_htab_elev);
    floats(o, "FACE_HTAB_AREA", &f.face_htab_area);
    floats(o, "FACE_HTAB_PERIM", &f.face_htab_perim);
    floats(o, "FACE_HTAB_MANNING_N", &f.face_htab_manning_n);

    // The steps, converged well below the tolerance the C++ test compares with.
    let controls = StepControls {
        seconds: SECONDS,
        theta: 1.0,
        stage_tolerance: 1e-9,
        volume_tolerance: 1e-9,
        max_iterations: 60,
        native_iteration_cap: false,
        native_partial_structure_seeds: false,
    };
    let mut engine = DiffusionWave::new(&area, Box::new(SkylineSolver::new())).unwrap();
    let mut forcing = FaceForcing::new(&area, &lines).unwrap();
    let mut line_stages = vec![None; lines.len()];
    let mut face_stages: Vec<f32> = (area.mesh.faces.iter())
        .map(|f| f.minimum_elevation)
        .collect();
    // Rain on three bank cells in the second half.
    let mut rain = vec![0.0; n];
    for cell in [2, 3, 3 * NX + 2] {
        rain[cell] = 4.0;
    }
    let (mut stage_rows, mut flux_rows, mut depth_rows) = (Vec::new(), Vec::new(), Vec::new());
    let (mut fluxes, mut levels, mut slopes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut stages, mut discharges) = (Vec::new(), Vec::new());
    for step in 0..STEPS {
        let time = SECONDS * (step + 1) as f64;
        collect_step_bcs(
            &area,
            &lines,
            &mut line_stages,
            &mut face_stages,
            &stage,
            time,
            None,
            &mut stage_rows,
            &mut flux_rows,
            &mut depth_rows,
        )
        .unwrap();
        for row in &flux_rows {
            fluxes.extend([
                f64::from(row.face),
                row.discharge,
                row.face_stage,
                row.face_area,
            ]);
        }
        for row in &stage_rows {
            levels.extend([f64::from(row.face), row.elevation]);
        }
        for row in &depth_rows {
            slopes.extend([f64::from(row.face), row.energy_slope]);
        }
        forcing
            .update_with_ramp(&stage, time, 1.0, None, SECONDS, &[])
            .unwrap();
        let (terms, prepared) = forcing.prepared_terms();
        let dry = vec![0.0; n];
        let sources = if step < STEPS / 2 { &dry } else { &rain };
        let done = engine
            .step_weighted(&stage, terms, sources, controls, Some(prepared), None)
            .unwrap();
        forcing.accept_flow_stages();
        stage = done.stage;
        stages.extend_from_slice(&stage);
        discharges.extend(done.discharge);
    }
    writeln!(
        o,
        "\n// Rows of every step, face numbers as doubles. RAIN holds from step STEPS / 2."
    )
    .unwrap();
    writeln!(o, "// face, discharge, face stage, face area").unwrap();
    doubles(o, "FLUX_ROWS", &fluxes);
    writeln!(o, "// face, elevation").unwrap();
    doubles(o, "STAGE_ROWS", &levels);
    writeln!(o, "// face, energy slope").unwrap();
    doubles(o, "NORMAL_DEPTH_ROWS", &slopes);
    doubles(o, "RAIN", &rain);
    writeln!(o, "\n// The result of every step").unwrap();
    doubles(o, "STAGE", &stages);
    doubles(o, "DISCHARGE", &discharges);
    out.push_str("\n}  // namespace dw_golden\n\n#endif  // FAST_UNSTEADY_DW_GOLDEN_VECTORS_H\n");

    // The case is worth comparing: water moves along the channel, over a bank and out.
    let wet = (0..n)
        .filter(|&c| stage[c] > f64::from(bed(c)) + 0.01)
        .count();
    let last = &discharges[discharges.len() - nf..];
    assert!(wet > n / 2 && wet < n, "{wet} of {n} cells are wet");
    assert!(last.iter().filter(|q| q.abs() > 1.0).count() > 8);
    out
}

/// The doubles of a line of `doubles`, or `None` for any other line.
fn line_values(line: &str) -> Option<Vec<f64>> {
    (line.trim().trim_end_matches(',').split(", "))
        .map(|word| {
            let digits = word.strip_prefix("0x")?.strip_suffix("ULL")?;
            u64::from_str_radix(digits, 16).ok().map(f64::from_bits)
        })
        .collect()
}

/// The header in the plugin's folder is what this crate gives now. The last bits may depend on
/// the platform's `pow`; anything more is a change of the engine.
#[test]
fn the_golden_vectors_of_the_plugin_are_current() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../fast-unsteady-gpu-dw-cuda/cuda/dw_golden_vectors.h");
    let fresh = header();
    if std::env::var_os("FAST_UNSTEADY_WRITE_DW_GOLDEN").is_some() {
        std::fs::write(&path, &fresh).unwrap();
    }
    let kept = std::fs::read_to_string(&path).unwrap();
    assert_eq!(fresh.lines().count(), kept.lines().count());
    for (number, (now, then)) in fresh.lines().zip(kept.lines()).enumerate() {
        if now == then {
            continue;
        }
        let near = match (line_values(now), line_values(then)) {
            (Some(a), Some(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(&b)
                        .all(|(a, b)| (a - b).abs() <= 1e-9 * a.abs().max(1.0))
            }
            _ => false,
        };
        assert!(
            near,
            "line {}: the engine gives\n{now}\nand the file has\n{then}",
            number + 1
        );
    }
}
