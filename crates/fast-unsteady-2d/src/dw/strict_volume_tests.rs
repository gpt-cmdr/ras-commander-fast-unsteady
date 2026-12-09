use super::*;
use crate::htab::{
    FaceMemo, HydraulicTables, Tables, cell_storage, cell_storage_hinted_zero_subinvert,
    cell_storage_zero_subinvert,
};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use crate::soa::HtabSoa;

const TWO_CELL_AREA: f64 = 1e4;

fn make_solver() -> Box<dyn LinearSolver> {
    #[cfg(feature = "faer")]
    {
        faer_solver()
    }
    #[cfg(not(feature = "faer"))]
    {
        amg_solver()
    }
}

/// Build two square physical cells joined by one interior face with `V = A * max(z - bed, 0)`.
fn two_cell_area(beds: [f32; 2]) -> FlowArea {
    let area_f32 = TWO_CELL_AREA as f32;
    let face_points = vec![
        [0.0, 0.0],
        [100.0, 0.0],
        [200.0, 0.0],
        [0.0, 100.0],
        [100.0, 100.0],
        [200.0, 100.0],
    ];
    let faces = vec![Face {
        cells: [0, 1],
        points: [1, 4],
        unit_normal: [1.0, 0.0],
        length: 100.0,
        minimum_elevation: beds[0].max(beds[1]),
    }];
    let cell_faces = vec![
        OrientedFace {
            face: 0,
            orientation: 1,
        },
        OrientedFace {
            face: 0,
            orientation: -1,
        },
    ];
    let cells = beds
        .iter()
        .enumerate()
        .map(|(i, &bed)| Cell {
            center: [50.0 + 100.0 * i as f64, 50.0],
            minimum_elevation: bed,
            surface_area: area_f32,
            faces: i..i + 1,
        })
        .collect();
    let mesh = Mesh::with_edge_vectors(cells, faces, face_points, 2, cell_faces);
    let mut vol_ranges = Vec::with_capacity(2);
    let mut vol_values = Vec::with_capacity(4);
    for &bed in &beds {
        let start = vol_values.len();
        vol_values.push([bed, 0.0]);
        vol_values.push([bed + 20.0, area_f32 * 20.0]);
        vol_ranges.push(start..vol_values.len());
    }
    let tables = HydraulicTables {
        cell_volume: Tables {
            ranges: vol_ranges,
            values: vol_values,
        },
        face_area: Tables {
            ranges: vec![0..0; 1],
            values: Vec::new(),
        },
        face_memo: FaceMemo::new(1),
    };
    FlowArea {
        name: "TwoCellDry".into(),
        mesh,
        tables,
    }
}

fn total_stored_volume(area: &FlowArea, stage: &[f64]) -> f64 {
    stage
        .iter()
        .enumerate()
        .map(|(i, &z)| {
            cell_storage(
                area.tables.cell_volume.curve(i),
                f64::from(area.mesh.cells[i].surface_area),
                z,
            )
            .0
        })
        .sum()
}

/// Build a synthetic `nx x ny` rectangular 2D flow area with sloping terrain, incised channel,
/// nonlinear subgrid volume curves, and west/east ghost cells.
fn synthetic_grid(nx: usize, ny: usize, dx: f64) -> (FlowArea, Vec<usize>, Vec<usize>) {
    let phys = nx * ny;
    let total_cells = phys + 2 * ny;
    let area_cell = (dx * dx) as f32;

    let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
    for y in 0..=ny {
        for x in 0..=nx {
            face_points.push([x as f64 * dx, y as f64 * dx]);
        }
    }
    let pt = |x: usize, y: usize| y * (nx + 1) + x;

    let mut min_elev = vec![0.0f32; total_cells];
    for y in 0..ny {
        let cy = (y as f64 + 0.5) / ny as f64;
        for x in 0..nx {
            let cx = (x as f64 + 0.5) / nx as f64;
            let slope = 104.0 - 4.0 * cx;
            let bank = if (cy - 0.5).abs() < 0.15 { 0.0 } else { 3.0 };
            min_elev[y * nx + x] = (slope + bank) as f32;
        }
    }
    for y in 0..ny {
        min_elev[phys + y] = min_elev[y * nx];
        min_elev[phys + ny + y] = min_elev[y * nx + (nx - 1)];
    }

    let mut faces = Vec::new();
    let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
    let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
        let idx = faces.len();
        let z = min_elev[c0].max(min_elev[c1]);
        faces.push(Face {
            cells: [c0, c1],
            points: [p0, p1],
            unit_normal: normal,
            length: dx as f32,
            minimum_elevation: z,
        });
        cell_face_lists[c0].push(OrientedFace {
            face: idx,
            orientation: 1,
        });
        cell_face_lists[c1].push(OrientedFace {
            face: idx,
            orientation: -1,
        });
        idx
    };

    for y in 0..ny {
        for x in 0..(nx - 1) {
            let a = y * nx + x;
            let b = a + 1;
            push_face(a, b, pt(x + 1, y), pt(x + 1, y + 1), [1.0, 0.0]);
        }
    }
    for y in 0..(ny - 1) {
        for x in 0..nx {
            let a = y * nx + x;
            let b = a + nx;
            push_face(a, b, pt(x, y + 1), pt(x + 1, y + 1), [0.0, 1.0]);
        }
    }
    let mut west_faces = Vec::with_capacity(ny);
    let mut east_faces = Vec::with_capacity(ny);
    for y in 0..ny {
        let cell_w = y * nx;
        let ghost_w = phys + y;
        west_faces.push(push_face(
            cell_w,
            ghost_w,
            pt(0, y),
            pt(0, y + 1),
            [-1.0, 0.0],
        ));
        let cell_e = y * nx + (nx - 1);
        let ghost_e = phys + ny + y;
        east_faces.push(push_face(
            cell_e,
            ghost_e,
            pt(nx, y),
            pt(nx, y + 1),
            [1.0, 0.0],
        ));
    }

    let mut flat_cell_faces = Vec::new();
    let mut cells = Vec::with_capacity(total_cells);
    for (i, list) in cell_face_lists.into_iter().enumerate() {
        let start = flat_cell_faces.len();
        flat_cell_faces.extend(list);
        let end = flat_cell_faces.len();
        let center = if i < phys {
            let x = i % nx;
            let y = i / nx;
            [(x as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
        } else if i < phys + ny {
            let y = i - phys;
            [-0.5 * dx, (y as f64 + 0.5) * dx]
        } else {
            let y = i - (phys + ny);
            [(nx as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
        };
        cells.push(Cell {
            center,
            minimum_elevation: min_elev[i],
            surface_area: area_cell,
            faces: start..end,
        });
    }

    let mut vol_ranges = Vec::with_capacity(total_cells);
    let mut vol_values = Vec::with_capacity(phys * 4);
    for (i, &z0) in min_elev.iter().enumerate() {
        let start = vol_values.len();
        if i < phys {
            let a = area_cell;
            vol_values.push([z0, 0.0]);
            vol_values.push([z0 + 0.5, 0.15 * a * 0.5]);
            vol_values.push([z0 + 2.0, 0.15 * a * 0.5 + 0.55 * a * 1.5]);
            vol_values.push([z0 + 10.0, 0.15 * a * 0.5 + 0.55 * a * 1.5 + a * 8.0]);
        }
        vol_ranges.push(start..vol_values.len());
    }

    let face_count = faces.len();
    let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
    let tables = HydraulicTables {
        cell_volume: Tables {
            ranges: vol_ranges,
            values: vol_values,
        },
        face_area: Tables {
            ranges: vec![0..0; face_count],
            values: Vec::new(),
        },
        face_memo: FaceMemo::new(face_count),
    };
    (
        FlowArea {
            name: "StrictVolSynthetic".into(),
            mesh,
            tables,
        },
        west_faces,
        east_faces,
    )
}

#[test]
fn strict_volume_env_parsing_requires_exact_one() {
    assert!(parse_strict_volume_env(Some("1")));
    assert!(parse_strict_volume_env(Some(" 1 ")));
    assert!(!parse_strict_volume_env(None));
    assert!(!parse_strict_volume_env(Some("")));
    assert!(!parse_strict_volume_env(Some("0")));
    assert!(!parse_strict_volume_env(Some("true")));
    assert!(!parse_strict_volume_env(Some("yes")));
    assert!(!parse_strict_volume_env(Some("2")));
}

#[test]
fn zero_subinvert_storage_matches_htab_and_soa_bitwise() {
    let area = two_cell_area([10.0, 0.0]);
    let mut soa = HtabSoa::from_tables(&area.tables).unwrap();
    let probes = [
        f64::NEG_INFINITY,
        -5.0,
        9.999_999,
        10.0,
        10.000_001,
        15.0,
        30.0,
        50.0,
        f64::INFINITY,
        f64::NAN,
    ];
    for cell in 0..2 {
        let curve = area.tables.cell_volume.curve(cell);
        let sa = f64::from(area.mesh.cells[cell].surface_area);
        let invert = f64::from(curve[0][0]);
        let mut hint = 1u8;
        for &z in &probes {
            let unhinted = cell_storage_zero_subinvert(curve, sa, z);
            let hinted = cell_storage_hinted_zero_subinvert(curve, sa, z, &mut hint);
            let soa_unhinted = soa.cell_storage_zero_subinvert(cell, sa, z);
            let soa_hinted = soa.cell_storage_hinted_zero_subinvert(cell, sa, z);
            for got in [hinted, soa_unhinted, soa_hinted] {
                assert_eq!(got.0.to_bits(), unhinted.0.to_bits(), "cell={cell} z={z}");
                assert_eq!(got.1.to_bits(), unhinted.1.to_bits(), "cell={cell} z={z}");
            }
            if z.is_nan() || z <= invert {
                assert_eq!(unhinted, (0.0, 0.0), "cell={cell} z={z}");
                if !z.is_nan() {
                    let default = cell_storage(curve, sa, z);
                    assert_eq!(default.0, 0.0);
                    assert!(
                        default.1 > 0.0,
                        "default cell_storage must keep positive first_slope"
                    );
                }
            } else {
                let default = cell_storage(curve, sa, z);
                assert_eq!(unhinted.0.to_bits(), default.0.to_bits());
                assert_eq!(unhinted.1.to_bits(), default.1.to_bits());
            }
        }
    }
}

/// Reproduce the exact PR #19 two-cell drying case:
/// - Default OFF (HEC-RAS 7.0.2 parity): creates +1,026.654 ft³ at w=1000 (+375.518 ft³ at w=3000).
/// - Opt-in `FAST_UNSTEADY_STRICT_VOLUME=1`: drops volume error to < 1e-6 ft³ with rapid monotone
///   `T7` convergence (no `max_iterations` stall).
#[test]
fn two_cell_drying_strict_volume_eliminates_mass_creation() {
    let beds = [10.0, 0.0];
    let initial = [10.5, 1.0];
    let initial_vol = 15_000.0;
    let area = two_cell_area(beds);
    let controls = StepControls {
        seconds: 1.0,
        theta: 1.0,
        stage_tolerance: 0.01,
        volume_tolerance: 0.01,
        max_iterations: 20,
    };

    for (weight, expected_default_creation) in [(100.0, 0.0), (1000.0, 1026.654), (3000.0, 375.518)]
    {
        let terms = [FaceTerm::Interior {
            conductance: weight,
        }];

        // Default mode (strict_volume = false): exact HEC-RAS 7.0.2 parity baseline.
        let mut dw_default = DiffusionWave::new(&area, make_solver()).unwrap();
        dw_default.set_strict_volume(false);
        let step_default = dw_default
            .step(&initial, &terms, &[0.0; 2], controls)
            .unwrap();
        let default_err = total_stored_volume(&area, &step_default.stage) - initial_vol;
        assert!(
            (default_err - expected_default_creation).abs() < 1e-3,
            "w={weight}: expected default creation {expected_default_creation} ft^3, got {default_err} ft^3"
        );

        // Opt-in strict volume mode (FAST_UNSTEADY_STRICT_VOLUME=1): T3 + T7 exact conservation.
        let mut dw_strict = DiffusionWave::new(&area, make_solver()).unwrap();
        dw_strict.set_strict_volume(true);
        let step_strict = dw_strict
            .step(&initial, &terms, &[0.0; 2], controls)
            .unwrap();
        let strict_err = total_stored_volume(&area, &step_strict.stage) - initial_vol;
        eprintln!(
            "two-cell drying w={weight}: default_err={default_err:+.6} ft^3 (iters={}), \
             strict_err={strict_err:+.3e} ft^3 (iters={}, max_res={:.3e} ft^3)",
            step_default.iterations, step_strict.iterations, step_strict.maximum_volume_residual
        );
        assert!(
            strict_err.abs() < 1e-6,
            "w={weight}: strict volume error {strict_err:.3e} ft^3 >= 1e-6 ft^3"
        );
        assert!(
            step_strict.maximum_volume_residual < 1e-6,
            "w={weight}: strict max volume residual {:.3e} >= 1e-6",
            step_strict.maximum_volume_residual
        );
        assert!(
            step_strict.iterations < controls.max_iterations,
            "w={weight}: strict mode stalled at {} iterations",
            step_strict.iterations
        );
        assert!(
            step_strict.iterations <= 4,
            "w={weight}: expected rapid T7 convergence (<= 4 solves), got {}",
            step_strict.iterations
        );
        if expected_default_creation > 0.0 {
            assert_eq!(step_strict.stage[0], 10.0, "upper cell clamped to bed");
            assert!(
                (step_strict.stage[1] - 1.5).abs() < 1e-10,
                "w={weight}: lower cell should hold all 15,000 ft^3 (z=1.5), got {}",
                step_strict.stage[1]
            );
        }
    }
}

/// Verify that with `strict_volume = false` (default OFF), multi-step DW runs across wetting,
/// drying, stage/flux BCs, sources, `ActiveDomain`, and `PartialGrid` remain 100% bit-identical,
/// and that `strict_volume = true` converges cleanly on the same multi-step problem (both full
/// and partial grids).
#[test]
fn multi_step_default_off_bit_identical_and_strict_on_conserves_mass() {
    let (nx, ny) = (24, 24);
    let dx = 50.0;
    let (area, west_faces, east_faces) = synthetic_grid(nx, ny, dx);
    let n = area.mesh.physical_cell_count;
    let face_count = area.mesh.faces.len();
    let boundary_cells: Vec<usize> = (10..14).map(|y| y * nx).collect();

    let run_multi_step = |toggle_strict: bool, strict_on: bool, theta: f64| {
        let mut dw = DiffusionWave::new(&area, make_solver()).unwrap();
        if toggle_strict {
            // Exercise dynamic toggle + storage_memo invalidation.
            dw.set_strict_volume(!strict_on);
        }
        dw.set_strict_volume(strict_on);
        dw.set_active_boundary_cells(boundary_cells.clone());

        let mut stage: Vec<f64> = (0..n)
            .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
            .collect();
        for y in 10..14 {
            stage[y * nx] += 2.5;
        }
        let controls = StepControls {
            seconds: 15.0,
            theta,
            stage_tolerance: 0.005,
            volume_tolerance: 0.005,
            max_iterations: 20,
        };
        let mut last_discharge = Vec::new();
        let mut saw_partial = false;
        let mut max_step_defect = 0.0f64;

        for step_idx in 0..8 {
            let mut terms = vec![FaceTerm::Closed; face_count];
            let mut weights = vec![0.0; face_count];
            let mut outer_stage_weights = vec![0.0; face_count];
            let mut pressure = vec![
                FacePressure {
                    factor: 0.0,
                    inverse_distance: 1.0 / dx,
                };
                face_count
            ];
            for (fi, face) in area.mesh.faces.iter().enumerate() {
                let [a, b] = face.cells;
                if a < n && b < n {
                    let da = (stage[a] - f64::from(face.minimum_elevation)).max(0.0);
                    let db = (stage[b] - f64::from(face.minimum_elevation)).max(0.0);
                    let h = 0.5 * (da + db);
                    if h > 1e-4 {
                        let k = 80.0 * h.powf(5.0 / 3.0) + 1e-3;
                        terms[fi] = FaceTerm::Interior { conductance: k };
                        weights[fi] = controls.theta * controls.seconds * k;
                        pressure[fi].factor = k * dx;
                    }
                }
            }
            // Closed west/east flux-only steps on steps 0..4, then drying with zero inflow on 4..8.
            let inflow_q = if step_idx < 4 {
                300.0 + 100.0 * (step_idx as f64)
            } else {
                0.0
            };
            for &fi in &west_faces[10..14] {
                terms[fi] = FaceTerm::Flux {
                    discharge: -inflow_q,
                };
            }
            if step_idx >= 5 {
                for &fi in &east_faces[10..14] {
                    let cell = area.mesh.faces[fi].cells[0];
                    let elev = f64::from(area.mesh.cells[cell].minimum_elevation) + 0.5;
                    let k = 200.0;
                    terms[fi] = FaceTerm::Stage {
                        conductance: k,
                        elevation: elev,
                    };
                    weights[fi] = controls.theta * controls.seconds * k;
                    outer_stage_weights[fi] = weights[fi];
                }
            }

            let mut sources = vec![0.0; n];
            if step_idx == 2 {
                for y in 2..5 {
                    for x in 18..21 {
                        sources[y * nx + x] = 50.0;
                    }
                }
            }

            let vol_before = total_stored_volume(&area, &stage);
            let res = dw
                .step_weighted(
                    &stage,
                    &terms,
                    &sources,
                    controls,
                    Some(PreparedFaces {
                        weights: &weights,
                        outer_stage_weights: &outer_stage_weights,
                        pressure: &pressure,
                    }),
                )
                .unwrap();
            if dw.diagnostics().percent_active < 99.9 {
                saw_partial = true;
            }
            // Check closed/flux mass balance on steps without stage BCs (steps 0..5).
            if step_idx < 5 {
                let vol_after = total_stored_volume(&area, &res.stage);
                let flux_in = controls.seconds * inflow_q * 4.0;
                let src_in: f64 = sources.iter().map(|&q| controls.seconds * q).sum();
                let defect = ((vol_after - vol_before) - (flux_in + src_in)).abs();
                max_step_defect = max_step_defect.max(defect);
            }
            stage = res.stage;
            last_discharge = res.discharge;
        }
        (stage, last_discharge, saw_partial, max_step_defect)
    };

    for theta in [1.0, 0.6] {
        // Default OFF must be bit-identical whether left untouched or toggled true->false.
        let (s_plain, q_plain, _, _) = run_multi_step(false, false, theta);
        let (s_toggled, q_toggled, _, _) = run_multi_step(true, false, theta);
        assert_eq!(
            s_plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s_toggled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "theta={theta}: default OFF stage must be bit-identical"
        );
        assert_eq!(
            q_plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_toggled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "theta={theta}: default OFF discharge must be bit-identical"
        );

        // Strict ON must converge cleanly and conserve mass tightly across wetting & drying.
        let (s_strict, _, saw_partial, max_defect) = run_multi_step(false, true, theta);
        assert!(s_strict.iter().all(|z| z.is_finite()));
        assert!(
            max_defect < 1.0,
            "theta={theta}: strict mode closed/flux mass defect {max_defect:.3e} ft^3 too large"
        );
        if theta == 1.0 {
            assert!(
                saw_partial,
                "expected active/partial subgrid path to be exercised"
            );
        }
    }
}

/// Test isolated completely-dry cells and multi-cell disconnected dry components under
/// `FAST_UNSTEADY_STRICT_VOLUME=1`: confirm SPD matrix remains invertible (no zero-pivot / NaN),
/// dry cells with zero RHS stay at bed (`dz = 0`), and dry cells with rainfall wet cleanly.
#[test]
fn isolated_and_disconnected_dry_components_stay_spd_no_nan() {
    // Build 5 physical cells:
    // - Cells 0 & 1: draining wet pair (beds 10.0 & 0.0), joined by face 0 (w = 1000).
    // - Cell 2: isolated single dry cell (bed 5.0), closed faces only (diag == 0 before guard).
    // - Cells 3 & 4: disconnected two-cell dry component (beds 8.0 & 8.0), joined by face 1
    //   with positive conductance (w = 500), disconnected from wet cells and stage BCs.
    let area_f32 = TWO_CELL_AREA as f32;
    let beds = [10.0f32, 0.0, 5.0, 8.0, 8.0];
    let face_points = vec![
        [0.0, 0.0],
        [100.0, 0.0],
        [100.0, 100.0],
        [300.0, 0.0],
        [300.0, 100.0],
    ];
    let faces = vec![
        Face {
            cells: [0, 1],
            points: [1, 2],
            unit_normal: [1.0, 0.0],
            length: 100.0,
            minimum_elevation: 10.0,
        },
        Face {
            cells: [3, 4],
            points: [3, 4],
            unit_normal: [1.0, 0.0],
            length: 100.0,
            minimum_elevation: 8.0,
        },
    ];
    let cell_faces = vec![
        OrientedFace {
            face: 0,
            orientation: 1,
        },
        OrientedFace {
            face: 0,
            orientation: -1,
        },
        OrientedFace {
            face: 1,
            orientation: 1,
        },
        OrientedFace {
            face: 1,
            orientation: -1,
        },
    ];
    let cells = vec![
        Cell {
            center: [50.0, 50.0],
            minimum_elevation: beds[0],
            surface_area: area_f32,
            faces: 0..1,
        },
        Cell {
            center: [150.0, 50.0],
            minimum_elevation: beds[1],
            surface_area: area_f32,
            faces: 1..2,
        },
        Cell {
            center: [250.0, 50.0],
            minimum_elevation: beds[2],
            surface_area: area_f32,
            faces: 2..2,
        },
        Cell {
            center: [350.0, 50.0],
            minimum_elevation: beds[3],
            surface_area: area_f32,
            faces: 2..3,
        },
        Cell {
            center: [450.0, 50.0],
            minimum_elevation: beds[4],
            surface_area: area_f32,
            faces: 3..4,
        },
    ];
    let mesh = Mesh::with_edge_vectors(cells, faces, face_points, 5, cell_faces);
    let mut vol_ranges = Vec::with_capacity(5);
    let mut vol_values = Vec::with_capacity(10);
    for &bed in &beds {
        let start = vol_values.len();
        vol_values.push([bed, 0.0]);
        vol_values.push([bed + 20.0, area_f32 * 20.0]);
        vol_ranges.push(start..vol_values.len());
    }
    let tables = HydraulicTables {
        cell_volume: Tables {
            ranges: vol_ranges,
            values: vol_values,
        },
        face_area: Tables {
            ranges: vec![0..0, 0..0],
            values: Vec::new(),
        },
        face_memo: FaceMemo::new(2),
    };
    let area = FlowArea {
        name: "DisconnectedDry".into(),
        mesh,
        tables,
    };

    let controls = StepControls {
        seconds: 1.0,
        theta: 1.0,
        stage_tolerance: 0.01,
        volume_tolerance: 0.01,
        max_iterations: 20,
    };
    let terms = [
        FaceTerm::Interior {
            conductance: 1000.0,
        },
        FaceTerm::Interior { conductance: 500.0 },
    ];
    let initial = [10.5, 1.0, 5.0, 8.0, 8.0];

    let mut dw = DiffusionWave::new(&area, make_solver()).unwrap();
    dw.set_strict_volume(true);

    // Case A: zero sources on isolated cell 2 and disconnected dry pair {3, 4}.
    let step_zero = dw.step(&initial, &terms, &[0.0; 5], controls).unwrap();
    assert!(step_zero.stage.iter().all(|z| z.is_finite()));
    assert_eq!(step_zero.stage[0], 10.0);
    assert!((step_zero.stage[1] - 1.5).abs() < 1e-10);
    assert_eq!(
        step_zero.stage[2], 5.0,
        "isolated dry cell stays at bed (dz=0)"
    );
    assert_eq!(
        step_zero.stage[3], 8.0,
        "disconnected dry component cell 3 stays at bed (dz=0)"
    );
    assert_eq!(
        step_zero.stage[4], 8.0,
        "disconnected dry component cell 4 stays at bed (dz=0)"
    );
    let err_zero = (total_stored_volume(&area, &step_zero.stage) - 15_000.0).abs();
    assert!(err_zero < 1e-6, "volume error {err_zero:.3e} ft^3 >= 1e-6");

    // Case B: positive rainfall on both isolated cell 2 (+2000 ft^3) and disconnected dry
    // component cell 3 (+3000 ft^3) — both must wet cleanly and conserve total volume!
    let sources = [0.0, 0.0, 2000.0, 3000.0, 0.0];
    let step_rain = dw.step(&initial, &terms, &sources, controls).unwrap();
    assert!(step_rain.stage.iter().all(|z| z.is_finite()));
    assert!(
        (step_rain.stage[2] - 5.2).abs() < 1e-10,
        "isolated cell 2 should wet to 5.2 ft, got {}",
        step_rain.stage[2]
    );
    assert!(
        step_rain.stage[3] > 8.0 && step_rain.stage[4] > 8.0,
        "disconnected dry pair should wet cleanly from rainfall: {:?}",
        &step_rain.stage[3..5]
    );
    let expected_vol = 15_000.0 + 2000.0 + 3000.0;
    let err_rain = (total_stored_volume(&area, &step_rain.stage) - expected_vol).abs();
    assert!(
        err_rain < 1e-6,
        "rainfall strict volume error {err_rain:.3e} ft^3 >= 1e-6"
    );
}

/// Verify that the multi-threaded (`> DW_PAR_THRESHOLD`) parallel DW assembly and residual-scan
/// path under `FAST_UNSTEADY_STRICT_VOLUME=1` matches the single-threaded strict path bit-for-bit
/// and conserves closed-domain volume across drying cells.
#[test]
fn strict_volume_parallel_matches_serial_bitwise_and_conserves_mass() {
    let (nx, ny) = (65, 65);
    let dx = 50.0;
    let (area, _, _) = synthetic_grid(nx, ny, dx);
    let n = area.mesh.physical_cell_count;
    let face_count = area.mesh.faces.len();

    let mut initial: Vec<f64> = (0..n)
        .map(|i| f64::from(area.mesh.cells[i].minimum_elevation))
        .collect();
    // Shallow upland water on the west edge draining into dry/wet downstream cells.
    for y in 20..45 {
        for x in 0..8 {
            initial[y * nx + x] += 0.25;
        }
        for x in 8..20 {
            initial[y * nx + x] += 1.0;
        }
    }
    let initial_vol = total_stored_volume(&area, &initial);
    let controls = StepControls {
        seconds: 10.0,
        theta: 1.0,
        stage_tolerance: 0.005,
        volume_tolerance: 0.005,
        max_iterations: 20,
    };
    let mut terms = vec![FaceTerm::Closed; face_count];
    for (fi, face) in area.mesh.faces.iter().enumerate() {
        let [a, b] = face.cells;
        if a < n && b < n {
            let da = (initial[a] - f64::from(face.minimum_elevation)).max(0.0);
            let db = (initial[b] - f64::from(face.minimum_elevation)).max(0.0);
            let h = 0.5 * (da + db);
            if h > 1e-4 {
                terms[fi] = FaceTerm::Interior {
                    conductance: 120.0 * h.powf(5.0 / 3.0) + 1e-2,
                };
            }
        }
    }
    let sources = vec![0.0; n];

    let mut dw_serial = DiffusionWave::new(&area, make_solver()).unwrap();
    dw_serial.set_strict_volume(true);
    let res_serial = dw_serial
        .step(&initial, &terms, &sources, controls)
        .unwrap();

    let pool4 = crate::model::worker_pool(4).unwrap();
    let mut dw_par = DiffusionWave::new(&area, make_solver()).unwrap();
    dw_par.set_strict_volume(true);
    dw_par.set_workers(pool4);
    let res_par = dw_par.step(&initial, &terms, &sources, controls).unwrap();

    assert_eq!(
        res_par
            .stage
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        res_serial
            .stage
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "strict_volume parallel stage must match serial bit-for-bit"
    );
    assert_eq!(
        res_par
            .discharge
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        res_serial
            .discharge
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "strict_volume parallel discharge must match serial bit-for-bit"
    );
    let err = (total_stored_volume(&area, &res_serial.stage) - initial_vol).abs();
    assert!(
        err < 1e-3,
        "closed-domain 65x65 strict volume error {err:.3e} ft^3 >= 1e-3"
    );
}
