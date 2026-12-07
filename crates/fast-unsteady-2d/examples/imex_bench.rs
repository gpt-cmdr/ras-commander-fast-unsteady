//! CLB08 Scaling & Speedup Benchmark: Stage 2 Spatial IMEX (`P05-A`) vs. Stage 1 DiffusionWave.
//!
//! Builds synthetic 2D subgrid meshes with a realistic 2% breakline sliver corridor (2.5 ft
//! slivers embedded inside a 100 ft floodplain, 30-knot subgrid volume & face HTAB curves) at
//! `N = 10k`, `50k`, `100k`, and `500k` cells.
//!
//! Benchmarks:
//! - Stage 1 `DiffusionWave` (`faer` AMD & Nested Dissection, 1 thread)
//! - Stage 2 `SpatialImexSolver` (1 thread & 8 threads)
//!
//! Usage:
//!   cargo run --release -p ras-commander-fast-unsteady-2d --features faer --example imex_bench
//!   cargo run --release -p ras-commander-fast-unsteady-2d --features faer --example imex_bench -- 10000 50000

#![cfg(feature = "faer")]

use fast_unsteady_2d::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
use fast_unsteady_2d::dw::{DiffusionWave, StepControls};
use fast_unsteady_2d::forcing::FaceForcing;
use fast_unsteady_2d::geometry::FlowArea;
use fast_unsteady_2d::htab::{HydraulicTables, Tables};
use fast_unsteady_2d::imex::{ImexBoundaryTerm, ImexConfig, SpatialImexSolver};
use fast_unsteady_2d::mesh::{Cell, Face, Mesh, OrientedFace};
use fast_unsteady_2d::soa::FlowAreaSoa;
use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering};
use std::sync::Arc;
use std::time::Instant;

const SLOPE_X: f64 = 0.0005;
const MANNING_N: f32 = 0.04;
const HTAB_KNOTS: usize = 30;
const DT_SECONDS: f64 = 2.0;

struct BenchRow {
    target_n: usize,
    actual_n: usize,
    imp_cells: usize,
    dw_amd_ms: f64,
    dw_nd_ms: f64,
    imex_1t_ms: f64,
    imex_8t_ms: f64,
    imex_mass_err: f64,
    max_dwse_ft: Option<f64>,
    dwse_steps: usize,
}

fn build_sliver_floodplain(target_n: usize) -> (FlowArea, Vec<usize>, usize, usize) {
    let nx = (target_n as f64).sqrt().round().max(10.0) as usize;
    let ny = (target_n as f64 / nx as f64).round().max(4.0) as usize;
    let n_phys = nx * ny;

    // 2% breakline sliver corridor (2.5 ft columns) centered inside 100 ft floodplain.
    let sliver_cols = ((nx as f64 * 0.02).round() as usize).max(1);
    let mid_start = (nx - sliver_cols) / 2;
    let mut col_widths = vec![100.0_f64; nx];
    for w in &mut col_widths[mid_start..mid_start + sliver_cols] {
        *w = 2.5;
    }
    let row_height = 100.0_f64;

    let mut x_nodes = Vec::with_capacity(nx + 1);
    x_nodes.push(0.0_f64);
    for &w in &col_widths {
        x_nodes.push(x_nodes.last().unwrap() + w);
    }
    let total_x = *x_nodes.last().unwrap();
    let y_nodes: Vec<f64> = (0..=ny).map(|j| j as f64 * row_height).collect();

    let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
    for &y in &y_nodes {
        for &x in &x_nodes {
            face_points.push([x, y]);
        }
    }
    let pt_id = |i: usize, j: usize| j * (nx + 1) + i;
    let cell_id = |i: usize, j: usize| j * nx + i;

    let mut cell_z_min = vec![0.0_f32; n_phys];
    let mut cell_area = vec![0.0_f32; n_phys];
    let mut cell_center = vec![[0.0_f64; 2]; n_phys];
    for j in 0..ny {
        let cy = 0.5 * (y_nodes[j] + y_nodes[j + 1]);
        for i in 0..nx {
            let c = cell_id(i, j);
            let cx = 0.5 * (x_nodes[i] + x_nodes[i + 1]);
            cell_center[c] = [cx, cy];
            cell_area[c] = (col_widths[i] * row_height) as f32;
            cell_z_min[c] = (100.0 + SLOPE_X * (total_x - cx)) as f32;
        }
    }

    let est_faces = (nx - 1) * ny + nx * (ny - 1) + 2 * (nx + ny);
    let mut faces = Vec::with_capacity(est_faces);
    // Each physical cell has exactly 4 faces (stored in CCW order: bottom, right, top, left).
    let mut cell_faces_4: Vec<[OrientedFace; 4]> = vec![
        [OrientedFace {
            face: 0,
            orientation: 1
        }; 4];
        n_phys
    ];
    let mut downstream_faces = Vec::with_capacity(ny);

    // Interior vertical faces: (i-1, j) -> (i, j), normal +x.
    // Right face (slot 1) of (i-1, j) with +1; left face (slot 3) of (i, j) with -1.
    for j in 0..ny {
        for i in 1..nx {
            let ca = cell_id(i - 1, j);
            let cb = cell_id(i, j);
            let f = faces.len();
            let f_min = cell_z_min[ca].max(cell_z_min[cb]);
            faces.push(Face {
                cells: [ca, cb],
                points: [pt_id(i, j), pt_id(i, j + 1)],
                unit_normal: [1.0, 0.0],
                length: row_height as f32,
                minimum_elevation: f_min,
            });
            cell_faces_4[ca][1] = OrientedFace {
                face: f,
                orientation: 1,
            };
            cell_faces_4[cb][3] = OrientedFace {
                face: f,
                orientation: -1,
            };
        }
    }

    // Interior horizontal faces: (i, j-1) -> (i, j), normal +y.
    // Top face (slot 2) of (i, j-1) with +1; bottom face (slot 0) of (i, j) with -1.
    for j in 1..ny {
        for (i, &width) in col_widths.iter().enumerate() {
            let ca = cell_id(i, j - 1);
            let cb = cell_id(i, j);
            let f = faces.len();
            let f_min = cell_z_min[ca].max(cell_z_min[cb]);
            faces.push(Face {
                cells: [ca, cb],
                points: [pt_id(i + 1, j), pt_id(i, j)],
                unit_normal: [0.0, 1.0],
                length: width as f32,
                minimum_elevation: f_min,
            });
            cell_faces_4[ca][2] = OrientedFace {
                face: f,
                orientation: 1,
            };
            cell_faces_4[cb][0] = OrientedFace {
                face: f,
                orientation: -1,
            };
        }
    }

    let n_ghosts = 2 * (nx + ny);
    let mut ghost_centers = Vec::with_capacity(n_ghosts);
    let mut ghost_z = Vec::with_capacity(n_ghosts);
    let mut ghost_face = Vec::with_capacity(n_ghosts);

    let mut add_bc = |phys: usize,
                      slot: usize,
                      pts: [usize; 2],
                      normal: [f32; 2],
                      len: f32,
                      mid: [f64; 2]|
     -> usize {
        let ghost = n_phys + ghost_centers.len();
        let f = faces.len();
        let f_min = cell_z_min[phys];
        faces.push(Face {
            cells: [phys, ghost],
            points: pts,
            unit_normal: normal,
            length: len,
            minimum_elevation: f_min,
        });
        cell_faces_4[phys][slot] = OrientedFace {
            face: f,
            orientation: 1,
        };
        ghost_centers.push(mid);
        ghost_z.push(f_min);
        ghost_face.push(OrientedFace {
            face: f,
            orientation: -1,
        });
        f
    };

    // Left boundary (slot 3).
    for j in 0..ny {
        let c = cell_id(0, j);
        add_bc(
            c,
            3,
            [pt_id(0, j + 1), pt_id(0, j)],
            [-1.0, 0.0],
            row_height as f32,
            [0.0, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
        );
    }
    // Right boundary (slot 1, NormalDepth outflow).
    for j in 0..ny {
        let c = cell_id(nx - 1, j);
        let f = add_bc(
            c,
            1,
            [pt_id(nx, j), pt_id(nx, j + 1)],
            [1.0, 0.0],
            row_height as f32,
            [total_x, 0.5 * (y_nodes[j] + y_nodes[j + 1])],
        );
        downstream_faces.push(f);
    }
    // Bottom boundary (slot 0).
    for i in 0..nx {
        let c = cell_id(i, 0);
        add_bc(
            c,
            0,
            [pt_id(i, 0), pt_id(i + 1, 0)],
            [0.0, -1.0],
            col_widths[i] as f32,
            [0.5 * (x_nodes[i] + x_nodes[i + 1]), 0.0],
        );
    }
    // Top boundary (slot 2).
    for i in 0..nx {
        let c = cell_id(i, ny - 1);
        add_bc(
            c,
            2,
            [pt_id(i + 1, ny), pt_id(i, ny)],
            [0.0, 1.0],
            col_widths[i] as f32,
            [0.5 * (x_nodes[i] + x_nodes[i + 1]), y_nodes[ny]],
        );
    }

    let n_total = n_phys + ghost_centers.len();
    let mut cells = Vec::with_capacity(n_total);
    let mut flat_cell_faces = Vec::with_capacity(n_phys * 4 + ghost_centers.len());
    for c in 0..n_phys {
        let start = flat_cell_faces.len();
        flat_cell_faces.extend_from_slice(&cell_faces_4[c]);
        let end = flat_cell_faces.len();
        cells.push(Cell::new(
            cell_center[c],
            cell_z_min[c],
            cell_area[c],
            start..end,
        ));
    }
    for (g_idx, of) in ghost_face.into_iter().enumerate() {
        let start = flat_cell_faces.len();
        flat_cell_faces.push(of);
        cells.push(Cell::new(
            ghost_centers[g_idx],
            ghost_z[g_idx],
            0.0,
            start..start + 1,
        ));
    }

    let mesh = Mesh::new(cells, faces, face_points, n_phys, flat_cell_faces);

    // 30-knot subgrid cell volume and face area/perimeter/roughness curves.
    let mut cv_ranges = Vec::with_capacity(n_total);
    let mut cv_values = Vec::with_capacity(n_phys * HTAB_KNOTS);
    let max_depth = 20.0_f32;
    for c in 0..n_total {
        let start = cv_values.len();
        if c < n_phys {
            let z0 = mesh.cells[c].minimum_elevation;
            let area = mesh.cells[c].surface_area;
            for k in 0..HTAB_KNOTS {
                let depth = (k as f32 / (HTAB_KNOTS - 1) as f32) * max_depth;
                cv_values.push([z0 + depth, area * depth]);
            }
        }
        cv_ranges.push(start..cv_values.len());
    }

    let f_count = mesh.faces.len();
    let mut fa_ranges = Vec::with_capacity(f_count);
    let mut fa_values = Vec::with_capacity(f_count * HTAB_KNOTS);
    for f in 0..f_count {
        let start = fa_values.len();
        let z0 = mesh.faces[f].minimum_elevation;
        let len = mesh.faces[f].length;
        for k in 0..HTAB_KNOTS {
            let depth = (k as f32 / (HTAB_KNOTS - 1) as f32) * max_depth;
            let flow_area = len * depth;
            let perim = if depth > 0.0 { len } else { 0.0 };
            fa_values.push([z0 + depth, flow_area, perim, MANNING_N]);
        }
        fa_ranges.push(start..fa_values.len());
    }

    let area = FlowArea {
        name: format!("SliverFloodplain_{n_phys}"),
        mesh,
        tables: HydraulicTables::new(
            Tables::new(cv_ranges, cv_values),
            Tables::new(fa_ranges, fa_values),
        ),
    };
    (area, downstream_faces, nx, ny)
}

fn fill_storm_sources(sources: &mut [f64], nx: usize, ny: usize, step: usize, total_steps: usize) {
    // Smooth mild-slope rain-on-grid + upstream floodplain hydrograph (ramping smoothly from 0).
    let t_frac = ((step + 1) as f64) / (total_steps.max(1) as f64);
    let wave = (std::f64::consts::PI * t_frac).sin().powi(2);
    // Rain-on-grid (~1 in/hr over 100x100 ft cell ≈ 0.23 cfs) + gradual upstream inflow wave.
    let rain_cfs = 0.05 + 0.20 * wave;
    let q_upstream = 80.0 * wave;
    sources.fill(rain_cfs);
    for j in 0..ny {
        sources[j * nx] += q_upstream;
    }
}

struct ImexBenchSpec<'a> {
    downstream_faces: &'a [usize],
    init_stage: &'a [f64],
    nx: usize,
    ny: usize,
    steps: usize,
    accuracy_steps: usize,
    threads: usize,
}

fn bench_dw(
    area: &FlowArea,
    downstream_faces: &[usize],
    init_stage: &[f64],
    nx: usize,
    ny: usize,
    steps: usize,
    ordering: Ordering,
) -> (f64, Vec<f64>) {
    let dw_bcs = vec![BoundaryLine {
        name: "DS_NormalDepth".into(),
        kind: BoundaryKind::NormalDepth {
            energy_slope: SLOPE_X,
        },
        faces: downstream_faces
            .iter()
            .map(|&index| BoundaryFace {
                index,
                fraction: 1.0 / downstream_faces.len() as f64,
            })
            .collect(),
    }];
    let mut forcing = FaceForcing::new(area, &dw_bcs).unwrap();
    let solver = Box::new(FaerSpdSolver::with_options(FaerOptions {
        ordering,
        threads: 1,
        ..FaerOptions::default()
    }));
    let mut dw = DiffusionWave::new(area, solver).unwrap();
    let controls = StepControls {
        seconds: DT_SECONDS,
        theta: 1.0,
        stage_tolerance: 1e-4,
        volume_tolerance: 1e-4,
        max_iterations: 20,
    };

    let n = area.mesh.physical_cell_count;
    let mut stage = init_stage.to_vec();
    let mut sources = vec![0.0_f64; n];

    // Warmup 1 step if running > 1 step, or include in window if measuring accuracy.
    let mut total_step_secs = 0.0_f64;
    let mut timed_steps = 0usize;
    for step in 0..steps {
        fill_storm_sources(&mut sources, nx, ny, step, steps);
        let t0 = Instant::now();
        let terms = forcing
            .update(&stage, (step + 1) as f64 * DT_SECONDS, 1.0)
            .unwrap()
            .to_vec();
        let out = dw.step(&stage, &terms, &sources, controls).unwrap();
        let elapsed = t0.elapsed().as_secs_f64();
        stage = out.stage;
        if step > 0 || steps == 1 {
            total_step_secs += elapsed;
            timed_steps += 1;
        }
    }
    let ms_per_step = 1e3 * total_step_secs / (timed_steps.max(1) as f64);
    (ms_per_step, stage)
}

fn bench_imex(soa: FlowAreaSoa, spec: &ImexBenchSpec<'_>) -> (f64, usize, f64, Vec<f64>) {
    let n = soa.mesh.physical_cell_count;
    let f_count = soa.mesh.face_count;
    let workers = if spec.threads > 1 {
        Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(spec.threads)
                .build()
                .unwrap(),
        ))
    } else {
        None
    };
    let config = ImexConfig {
        sliver_dx_ft: 20.0,
        ring_buffer: 1,
        theta_imp: 1.0,
        parallel_threshold: 10_000,
        workers,
        ..ImexConfig::default()
    };
    let mut solver = SpatialImexSolver::from_soa(soa, spec.init_stage, config).unwrap();
    solver.initialize_manning_equilibrium_velocity();
    let imp_cells = solver.partition().implicit_cells;
    assert_eq!(solver.partition().symbolic_analyses, 1);

    let mut bcs = vec![ImexBoundaryTerm::Closed; f_count];
    for &f in spec.downstream_faces {
        bcs[f] = ImexBoundaryTerm::NormalDepth {
            energy_slope: SLOPE_X,
        };
    }

    let mut sources = vec![0.0_f64; n];
    let init_vol = solver.total_volume();
    let mut cum_inflow = 0.0_f64;
    let mut cum_comp = 0.0_f64;
    let mut total_step_secs = 0.0_f64;
    let mut timed_steps = 0usize;
    let mut snapshot_stage = Vec::new();

    for step in 0..spec.steps {
        fill_storm_sources(&mut sources, spec.nx, spec.ny, step, spec.accuracy_steps);
        let t0 = Instant::now();
        let rep = solver.step(DT_SECONDS, &sources, &bcs).unwrap();
        let elapsed = t0.elapsed().as_secs_f64();
        let y = rep.net_boundary_inflow_volume - cum_comp;
        let t = cum_inflow + y;
        cum_comp = (t - cum_inflow) - y;
        cum_inflow = t;
        if step > 0 || spec.steps == 1 {
            total_step_secs += elapsed;
            timed_steps += 1;
        }
        if step + 1 == spec.accuracy_steps {
            snapshot_stage = solver.stage().to_vec();
        }
    }

    let expected_vol = init_vol + cum_inflow;
    let mass_err = (solver.total_volume() - expected_vol).abs() / expected_vol.abs().max(1.0);
    let ms_per_step = 1e3 * total_step_secs / (timed_steps.max(1) as f64);
    (ms_per_step, imp_cells, mass_err, snapshot_stage)
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("cell count"))
        .collect();
    let sizes = if args.is_empty() {
        vec![10_000, 50_000, 100_000, 500_000]
    } else {
        args
    };

    println!(
        "=== Stage 2 Workstream 2B (P05-A): CPU Spatial IMEX vs. Stage 1 DiffusionWave ==="
    );
    println!(
        "Mesh: 100 ft floodplain + 2% breakline sliver corridor (2.5 ft), 30-knot HTABs, dt = {DT_SECONDS:.1} s, S0 = {SLOPE_X}, n = {MANNING_N}"
    );
    println!();

    let mut rows = Vec::new();
    for &target_n in &sizes {
        let (dw_steps, imex_steps, check_accuracy) = match target_n {
            0..=20_000 => (60, 60, true),
            20_001..=60_000 => (60, 60, true),
            60_001..=150_000 => (8, 25, false),
            _ => (3, 15, false),
        };

        eprintln!("Building N~{target_n} synthetic sliver mesh...");
        let t_build = Instant::now();
        let (area, downstream_faces, nx, ny) = build_sliver_floodplain(target_n);
        let actual_n = area.mesh.physical_cell_count;
        let init_stage: Vec<f64> = (0..actual_n)
            .map(|c| f64::from(area.mesh.cells[c].minimum_elevation) + 2.0)
            .collect();
        let soa = FlowAreaSoa::from_flow_area(&area).unwrap();
        eprintln!(
            "  Built {nx}x{ny} = {actual_n} cells, {} faces in {:.2}s (SoA {:.1} MB)",
            area.mesh.faces.len(),
            t_build.elapsed().as_secs_f64(),
            soa.estimated_bytes() as f64 / (1024.0 * 1024.0)
        );

        eprintln!("  Running DiffusionWave (faer AMD, {dw_steps} steps)...");
        let (dw_amd_ms, dw_ref_stage) = bench_dw(
            &area,
            &downstream_faces,
            &init_stage,
            nx,
            ny,
            dw_steps,
            Ordering::Amd,
        );

        eprintln!("  Running DiffusionWave (faer ND, {dw_steps} steps)...");
        let (dw_nd_ms, _) = bench_dw(
            &area,
            &downstream_faces,
            &init_stage,
            nx,
            ny,
            dw_steps,
            Ordering::NestedDissection,
        );

        eprintln!("  Running Spatial IMEX (1 thread, {imex_steps} steps)...");
        let (imex_1t_ms, imp_cells, mass_err_1t, imex_stage_1t) = bench_imex(
            soa.clone(),
            &ImexBenchSpec {
                downstream_faces: &downstream_faces,
                init_stage: &init_stage,
                nx,
                ny,
                steps: imex_steps,
                accuracy_steps: dw_steps,
                threads: 1,
            },
        );

        eprintln!("  Running Spatial IMEX (8 threads, {imex_steps} steps)...");
        let (imex_8t_ms, _, mass_err_8t, imex_stage_8t) = bench_imex(
            soa,
            &ImexBenchSpec {
                downstream_faces: &downstream_faces,
                init_stage: &init_stage,
                nx,
                ny,
                steps: imex_steps,
                accuracy_steps: dw_steps,
                threads: 8,
            },
        );

        // Verify 1t vs 8t bitwise equivalence on the snapshot stage.
        if !imex_stage_1t.is_empty() && !imex_stage_8t.is_empty() {
            let max_par_diff = imex_stage_1t
                .iter()
                .zip(&imex_stage_8t)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert_eq!(
                max_par_diff, 0.0,
                "1t vs 8t IMEX stage mismatch: {max_par_diff:e}"
            );
        }

        let max_dwse_ft = if check_accuracy && !imex_stage_1t.is_empty() {
            let err = imex_stage_1t
                .iter()
                .zip(&dw_ref_stage)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            Some(err)
        } else {
            None
        };

        rows.push(BenchRow {
            target_n,
            actual_n,
            imp_cells,
            dw_amd_ms,
            dw_nd_ms,
            imex_1t_ms,
            imex_8t_ms,
            imex_mass_err: mass_err_1t.max(mass_err_8t),
            max_dwse_ft,
            dwse_steps: dw_steps,
        });
    }

    println!(
        "{:<8} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>14} {:>14} {:>11} {:>14}",
        "Target",
        "Cells",
        "Omega_I",
        "DW-AMD ms",
        "DW-ND ms",
        "IMEX-1t",
        "IMEX-8t",
        "Spd vs AMD",
        "Spd vs ND",
        "Mass Err",
        "Max |dWSE|"
    );
    println!("{}", "-".repeat(132));
    for r in &rows {
        let imp_pct = 100.0 * r.imp_cells as f64 / r.actual_n as f64;
        let spd_amd_1t = r.dw_amd_ms / r.imex_1t_ms;
        let spd_amd_8t = r.dw_amd_ms / r.imex_8t_ms;
        let spd_nd_1t = r.dw_nd_ms / r.imex_1t_ms;
        let spd_nd_8t = r.dw_nd_ms / r.imex_8t_ms;
        let dwse_str = match r.max_dwse_ft {
            Some(v) => format!("{v:.4} ft ({}s)", r.dwse_steps * DT_SECONDS as usize),
            None => "-".into(),
        };
        println!(
            "{:<8} {:>8} {:>5} ({:>3.1}%) {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>5.1}x / {:>5.1}x {:>5.1}x / {:>5.1}x {:>11.2e} {:>14}",
            format!("{}k", r.target_n / 1000),
            r.actual_n,
            r.imp_cells,
            imp_pct,
            r.dw_amd_ms,
            r.dw_nd_ms,
            r.imex_1t_ms,
            r.imex_8t_ms,
            spd_amd_1t,
            spd_amd_8t,
            spd_nd_1t,
            spd_nd_8t,
            r.imex_mass_err,
            dwse_str
        );
    }
}
