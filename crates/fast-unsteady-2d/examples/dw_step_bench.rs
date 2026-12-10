//! Live 500k-cell 2D Diffusion-Wave benchmark:
//!   - Step B: 1-thread vs 8-thread Rayon 2D DW non-solve time (`FaceForcing` + DW assembly,
//!     rows, atomic-free `pressure_product_parallel`, residual/correction scans, stage update,
//!     and finish discharge).
//!   - Step A1 + B: End-to-end 10-step 500k-cell 2D DW + `AmgSpdSolver` comparing frozen-P
//!     Galerkin value refresh (`freeze_steps = 20`) vs full re-aggregation (`freeze_steps = 0`)
//!     on both 1 thread and 8 threads.
//!
//! Usage:
//!   cargo run --release -p ras-commander-fast-unsteady-2d --example dw_step_bench

use fast_unsteady_2d::dw::{DiffusionWave, StepControls};
use fast_unsteady_2d::forcing::FaceForcing;
use fast_unsteady_2d::geometry::FlowArea;
use fast_unsteady_2d::htab::{HydraulicTables, Tables};
use fast_unsteady_2d::mesh::{Cell, Face, Mesh, OrientedFace};
use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError};
use std::cell::Cell as StdCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

struct SolverTelemetry {
    solve_s: StdCell<f64>,
    calls: StdCell<usize>,
    full_rebuilds: StdCell<u64>,
    galerkin_refreshes: StdCell<u64>,
    diag_refreshes: StdCell<u64>,
    total_iters: StdCell<usize>,
}

impl SolverTelemetry {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            solve_s: StdCell::new(0.0),
            calls: StdCell::new(0),
            full_rebuilds: StdCell::new(0),
            galerkin_refreshes: StdCell::new(0),
            diag_refreshes: StdCell::new(0),
            total_iters: StdCell::new(0),
        })
    }

    fn reset_step(&self) {
        self.solve_s.set(0.0);
        self.calls.set(0);
    }
}

struct TimedAmg {
    inner: AmgSpdSolver,
    telemetry: Rc<SolverTelemetry>,
}

impl TimedAmg {
    fn sync_counters(&self) {
        self.telemetry.full_rebuilds.set(self.inner.full_rebuilds());
        self.telemetry
            .galerkin_refreshes
            .set(self.inner.galerkin_refreshes());
        self.telemetry
            .diag_refreshes
            .set(self.inner.diag_refreshes());
    }
}

impl LinearSolver for TimedAmg {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        self.inner.analyze(pattern)
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        let t = Instant::now();
        let res = self.inner.factor(matrix);
        self.telemetry
            .solve_s
            .set(self.telemetry.solve_s.get() + t.elapsed().as_secs_f64());
        self.sync_counters();
        res
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let t = Instant::now();
        let res = self.inner.solve(rhs, x);
        self.telemetry
            .solve_s
            .set(self.telemetry.solve_s.get() + t.elapsed().as_secs_f64());
        self.telemetry.calls.set(self.telemetry.calls.get() + 1);
        self.telemetry
            .total_iters
            .set(self.telemetry.total_iters.get() + self.inner.last_iterations());
        self.sync_counters();
        res
    }

    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        let t = Instant::now();
        let res = self.inner.factor_solve(matrix, rhs, x);
        self.telemetry
            .solve_s
            .set(self.telemetry.solve_s.get() + t.elapsed().as_secs_f64());
        self.telemetry.calls.set(self.telemetry.calls.get() + 1);
        self.telemetry
            .total_iters
            .set(self.telemetry.total_iters.get() + self.inner.last_iterations());
        self.sync_counters();
        res
    }
}

/// Build an `nx x ny` rectangular 2D flow area with sloping terrain, an incised sinuous channel,
/// nonlinear subgrid cell-volume curves, and nonlinear hydraulic face property curves (all 4
/// boundary sides closed with CCW cell rings so `FaceGradient::build` computes exact normals &
/// tangential gradients).
fn build_synthetic_area(nx: usize, ny: usize, dx: f64) -> FlowArea {
    let phys = nx * ny;
    let total_cells = phys + 2 * ny + 2 * nx;
    let area_cell = (dx * dx) as f32;
    let face_len = dx as f32;

    let mut face_points = Vec::with_capacity((nx + 1) * (ny + 1));
    for y in 0..=ny {
        for x in 0..=nx {
            face_points.push([x as f64 * dx, y as f64 * dx]);
        }
    }
    let pt = |x: usize, y: usize| y * (nx + 1) + x;
    let ghost_w = |y: usize| phys + y;
    let ghost_e = |y: usize| phys + ny + y;
    let ghost_s = |x: usize| phys + 2 * ny + x;
    let ghost_n = |x: usize| phys + 2 * ny + nx + x;

    let mut min_elev = vec![0.0f32; total_cells];
    for y in 0..ny {
        let yn = (y as f64 + 0.5) / ny as f64;
        for x in 0..nx {
            let xn = (x as f64 + 0.5) / nx as f64;
            let slope = 110.0 - 10.0 * xn;
            let chan_c = 0.50 + 0.12 * (2.0 * std::f64::consts::PI * xn * 1.5).sin();
            let bank = if (yn - chan_c).abs() < 0.05 { 0.0 } else { 3.5 };
            min_elev[y * nx + x] = (slope + bank) as f32;
        }
    }
    for y in 0..ny {
        min_elev[ghost_w(y)] = min_elev[y * nx];
        min_elev[ghost_e(y)] = min_elev[y * nx + (nx - 1)];
    }
    for x in 0..nx {
        min_elev[ghost_s(x)] = min_elev[x];
        min_elev[ghost_n(x)] = min_elev[(ny - 1) * nx + x];
    }

    let expected_faces = (ny + 1) * nx + ny * (nx + 1);
    let mut faces = Vec::with_capacity(expected_faces);
    let mut cell_face_lists: Vec<Vec<OrientedFace>> = vec![Vec::new(); total_cells];
    let mut push_face = |c0: usize, c1: usize, p0: usize, p1: usize, normal: [f32; 2]| {
        let idx = faces.len();
        let z = min_elev[c0].max(min_elev[c1]);
        faces.push(Face {
            cells: [c0, c1],
            points: [p0, p1],
            unit_normal: normal,
            length: face_len,
            minimum_elevation: z,
        });
        if c1 >= phys {
            cell_face_lists[c1].push(OrientedFace {
                face: idx,
                orientation: -1,
            });
        }
        idx
    };

    let mut h_face = vec![0usize; (ny + 1) * nx];
    let mut v_face = vec![0usize; ny * (nx + 1)];
    for y in 0..=ny {
        for x in 0..nx {
            let idx = if y == 0 {
                push_face(x, ghost_s(x), pt(x, 0), pt(x + 1, 0), [0.0, -1.0])
            } else if y == ny {
                push_face(
                    (ny - 1) * nx + x,
                    ghost_n(x),
                    pt(x + 1, ny),
                    pt(x, ny),
                    [0.0, 1.0],
                )
            } else {
                push_face(
                    (y - 1) * nx + x,
                    y * nx + x,
                    pt(x + 1, y),
                    pt(x, y),
                    [0.0, 1.0],
                )
            };
            h_face[y * nx + x] = idx;
        }
    }
    for y in 0..ny {
        for x in 0..=nx {
            let idx = if x == 0 {
                push_face(y * nx, ghost_w(y), pt(0, y + 1), pt(0, y), [-1.0, 0.0])
            } else if x == nx {
                push_face(
                    y * nx + (nx - 1),
                    ghost_e(y),
                    pt(nx, y),
                    pt(nx, y + 1),
                    [1.0, 0.0],
                )
            } else {
                push_face(
                    y * nx + (x - 1),
                    y * nx + x,
                    pt(x, y),
                    pt(x, y + 1),
                    [1.0, 0.0],
                )
            };
            v_face[y * (nx + 1) + x] = idx;
        }
    }

    // Populate physical cells in strict CCW ring order: [south, east, north, west].
    for y in 0..ny {
        for x in 0..nx {
            let c = y * nx + x;
            cell_face_lists[c] = vec![
                OrientedFace {
                    face: h_face[y * nx + x],
                    orientation: if y == 0 { 1 } else { -1 },
                },
                OrientedFace {
                    face: v_face[y * (nx + 1) + (x + 1)],
                    orientation: 1,
                },
                OrientedFace {
                    face: h_face[(y + 1) * nx + x],
                    orientation: 1,
                },
                OrientedFace {
                    face: v_face[y * (nx + 1) + x],
                    orientation: if x == 0 { 1 } else { -1 },
                },
            ];
        }
    }

    let mut flat_cell_faces = Vec::with_capacity(expected_faces * 2);
    let mut cells = Vec::with_capacity(total_cells);
    for (i, list) in cell_face_lists.into_iter().enumerate() {
        let start = flat_cell_faces.len();
        flat_cell_faces.extend(list);
        let end = flat_cell_faces.len();
        let center = if i < phys {
            let x = i % nx;
            let y = i / nx;
            [(x as f64 + 0.5) * dx, (y as f64 + 0.5) * dx]
        } else {
            [0.0, 0.0]
        };
        cells.push(Cell::new(center, min_elev[i], area_cell, start..end));
    }

    let mut vol_ranges = Vec::with_capacity(total_cells);
    let mut vol_values = Vec::with_capacity(phys * 4);
    for (i, &z0) in min_elev.iter().enumerate() {
        let start = vol_values.len();
        if i < phys {
            vol_values.push([z0, 0.0]);
            vol_values.push([z0 + 0.5, 0.2 * area_cell * 0.5]);
            vol_values.push([z0 + 2.5, 0.2 * area_cell * 0.5 + 0.65 * area_cell * 2.0]);
            vol_values.push([
                z0 + 15.0,
                0.2 * area_cell * 0.5 + 0.65 * area_cell * 2.0 + area_cell * 12.5,
            ]);
        }
        vol_ranges.push(start..vol_values.len());
    }

    let face_count = faces.len();
    let mut fa_ranges = Vec::with_capacity(face_count);
    let mut fa_values = Vec::with_capacity(face_count * 4);
    for f in &faces {
        let start = fa_values.len();
        let z0 = f.minimum_elevation;
        fa_values.push([z0, 0.0, 0.0, 0.035]);
        fa_values.push([z0 + 1.0, face_len * 0.8, face_len + 2.0, 0.035]);
        fa_values.push([z0 + 4.0, face_len * 3.8, face_len + 8.0, 0.040]);
        fa_values.push([z0 + 15.0, face_len * 14.8, face_len + 30.0, 0.045]);
        fa_ranges.push(start..fa_values.len());
    }

    let mesh = Mesh::with_edge_vectors(cells, faces, face_points, phys, flat_cell_faces);
    let tables = HydraulicTables::from_parts(
        Tables::from_parts(vol_ranges, vol_values),
        Tables::from_parts(fa_ranges, fa_values),
    );
    FlowArea {
        name: "Bench500k".into(),
        mesh,
        tables,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run_bench(
    label: &str,
    area: &FlowArea,
    dw_threads: usize,
    amg_threads: usize,
    freeze_steps: usize,
    steps: usize,
) -> (Vec<f64>, f64, f64, f64) {
    let n = area.mesh.physical_cell_count;
    let pool = if dw_threads > 1 {
        Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(dw_threads)
                .build()
                .unwrap(),
        ))
    } else {
        None
    };

    let telemetry = SolverTelemetry::new();
    let solver = Box::new(TimedAmg {
        inner: AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-10,
            max_iters: 100,
            threads: amg_threads,
            freeze_steps,
            ..AmgOptions::default()
        }),
        telemetry: Rc::clone(&telemetry),
    });

    let mut dw = DiffusionWave::new(area, solver).unwrap();
    dw.set_workers(pool.clone());
    let mut forcing = FaceForcing::new(area, &[]).unwrap();
    forcing.set_workers(pool);

    // Wetted initial stage with smooth wave gradient + dry upland fringe.
    let mut stage: Vec<f64> = (0..n)
        .map(|i| {
            let z0 = f64::from(area.mesh.cells[i].minimum_elevation);
            let y = i / 800;
            let yn = y as f64 / 625.0;
            if (0.05..=0.95).contains(&yn) {
                z0 + 2.2 + 0.4 * ((i as f64) * 0.0017).sin()
            } else {
                z0
            }
        })
        .collect();
    let mut sources = vec![0.0f64; n];
    for (i, s) in sources.iter_mut().enumerate() {
        let y = i / 800;
        let x = i % 800;
        if (200..425).contains(&y) && (50..150).contains(&x) {
            *s = 12.0; // distributed rainfall/inflow forcing
        }
    }

    let controls = StepControls {
        seconds: 10.0,
        theta: 1.0,
        stage_tolerance: 0.005,
        volume_tolerance: 0.005,
        max_iterations: 15,
    };

    let mut forcing_ms = Vec::with_capacity(steps);
    let mut nonsolve_ms = Vec::with_capacity(steps);
    let mut solver_ms = Vec::with_capacity(steps);
    let mut total_ms = Vec::with_capacity(steps);
    let mut cold_total_ms = 0.0;
    let mut cold_solver_ms = 0.0;
    let mut total_casulli_iters = 0usize;

    for step in 0..steps {
        let t_f = Instant::now();
        let terms = forcing
            .update(&stage, (step as f64) * controls.seconds, 1.0)
            .unwrap();
        let f_ms = 1e3 * t_f.elapsed().as_secs_f64();

        telemetry.reset_step();
        let t_dw = Instant::now();
        let out = dw.step(&stage, terms, &sources, controls).unwrap();
        let dw_ms = 1e3 * t_dw.elapsed().as_secs_f64();
        let s_ms = 1e3 * telemetry.solve_s.get();
        let ns_ms = (dw_ms - s_ms).max(0.0);

        stage = out.stage;
        total_casulli_iters += out.iterations;

        if step == 0 {
            cold_total_ms = f_ms + dw_ms;
            cold_solver_ms = s_ms;
        } else {
            forcing_ms.push(f_ms);
            nonsolve_ms.push(ns_ms);
            solver_ms.push(s_ms);
            total_ms.push(f_ms + dw_ms);
        }
    }

    let med_f = median(forcing_ms);
    let med_ns = median(nonsolve_ms);
    let med_s = median(solver_ms);
    let med_tot = median(total_ms);
    println!(
        "  {label:<24} | cold={cold_total_ms:>6.1}ms (amg={cold_solver_ms:>5.1}ms) | steps 1..{}: med forcing={med_f:>5.2}ms dw_nonsolve={med_ns:>5.2}ms (total_nonsolve={:>5.2}ms) amg={med_s:>6.2}ms | STEP={med_tot:>6.2}ms | casulli_it={total_casulli_iters} reb={} gal_ref={} diag_ref={} amg_it={}",
        steps - 1,
        med_f + med_ns,
        telemetry.full_rebuilds.get(),
        telemetry.galerkin_refreshes.get(),
        telemetry.diag_refreshes.get(),
        telemetry.total_iters.get(),
    );
    (stage, med_f + med_ns, med_s, med_tot)
}

fn main() {
    let (nx, ny) = (800, 625); // 500,000 physical cells, ~1,000,000 faces
    let t_build = Instant::now();
    let area = build_synthetic_area(nx, ny, 50.0);
    println!(
        "=== Workstation CPU 500k-Cell 2D DW Step Benchmark ({nx}x{ny} = {} cells, {} faces, built in {:.2}s) ===",
        area.mesh.physical_cell_count,
        area.mesh.faces.len(),
        t_build.elapsed().as_secs_f64()
    );

    let steps = 11; // step 0 cold + 10 consecutive warm timesteps
    let (s_1t_no_fp, ns_1t, _, tot_1t_no_fp) =
        run_bench("dw-1t + amg-1t freeze=0", &area, 1, 1, 0, steps);
    let (s_1t_fp, _, _, tot_1t_fp) = run_bench("dw-1t + amg-1t freeze=20", &area, 1, 1, 20, steps);
    let (_, _, _, tot_8t_no_fp) = run_bench("dw-8t + amg-8t freeze=0", &area, 8, 8, 0, steps);
    let (s_8t_fp, ns_8t, _, tot_8t_fp) =
        run_bench("dw-8t + amg-8t freeze=20", &area, 8, 8, 20, steps);

    let diff_1t_fp = s_1t_fp
        .iter()
        .zip(&s_1t_no_fp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let diff_8t_1t = s_8t_fp
        .iter()
        .zip(&s_1t_no_fp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    println!();
    println!(
        "  Non-solve speedup (1t -> 8t):        {ns_1t:.2} ms -> {ns_8t:.2} ms ({:.2}x)",
        ns_1t / ns_8t
    );
    println!(
        "  Full step speedup (1t f=0 -> 1t f=20): {tot_1t_no_fp:.2} ms -> {tot_1t_fp:.2} ms ({:.2}x)",
        tot_1t_no_fp / tot_1t_fp
    );
    println!(
        "  Full step speedup (8t f=0 -> 8t f=20): {tot_8t_no_fp:.2} ms -> {tot_8t_fp:.2} ms ({:.2}x)",
        tot_8t_no_fp / tot_8t_fp
    );
    println!(
        "  Combined speedup  (1t f=0 -> 8t f=20): {tot_1t_no_fp:.2} ms -> {tot_8t_fp:.2} ms ({:.2}x)",
        tot_1t_no_fp / tot_8t_fp
    );
    println!(
        "  WSE parity: max|1t_f20 - 1t_f0|={diff_1t_fp:.2e} ft | max|8t_f20 - 1t_f0|={diff_8t_1t:.2e} ft"
    );
}
