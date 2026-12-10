//! Live scaling & R02 kill-test benchmark for `AmgSpdSolver` vs `FaerSpdSolver` (AMD & ND).
//!
//! 1. Benchmarks `AmgSpdSolver` (1t & 8t: full setup+solve AND O(N) inner-sweep diagonal-only
//!    refresh+solve) against `FaerSpdSolver` (AMD & Nested Dissection) at
//!    `N = 10k, 50k, 100k, 250k, 500k` cells on the `spd_scaling` 2D DW pressure system.
//! 2. Benchmarks `AmgSpdSolver` (1t & 8t) directly on the 500k (800 x 625) $\kappa \approx 10^{11}$
//!    eBFE stress matrix ($10^{10}\times$ conductance contrast + 1000:1 breakline slivers +
//!    10% isolated dry cells + Casulli inner-sweep diagonal refresh, matching
//!    `working/kill-tests/kt0b-amgx-dw/gen_dw_matrix.py`).
//!
//! Usage:
//!   cargo run --release -p ras-commander-fast-unsteady-linalg --features faer --example amg_scaling

use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// Perturbed 2D quadrilateral DW pressure matrix (matching `examples/spd_scaling.rs`).
fn dw_grid_system(cells: usize, seed: u64) -> (CsrMatrix, Vec<f64>) {
    let side = (cells as f64).sqrt().round() as usize;
    let n = side * side;
    let mut rng = Rng(seed);
    let mut order: Vec<usize> = (0..n).collect();
    let mut prng = Rng(7);
    for i in (1..n).rev() {
        let j = (prng.next_f64() * (i + 1) as f64) as usize;
        order.swap(i, j);
    }
    let id = |r: usize, c: usize| order[r * side + c];
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut diag = vec![0.0; n];
    for r in 0..side {
        for c in 0..side {
            let a = id(r, c);
            diag[a] += 1.0e4 * (0.5 + rng.next_f64());
            let mut link = |b: usize| {
                let k = 50.0 + 500.0 * rng.next_f64();
                diag[a] += k;
                diag[b] += k;
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                rows[lo].push((hi, -k));
            };
            if c + 1 < side {
                link(id(r, c + 1));
            }
            if r + 1 < side {
                link(id(r + 1, c));
            }
        }
    }
    let mut row_ptr = vec![0];
    let mut col_idx = Vec::with_capacity(3 * n);
    let mut values = Vec::with_capacity(3 * n);
    for (i, mut row) in rows.into_iter().enumerate() {
        row.sort_by_key(|e| e.0);
        col_idx.push(i);
        values.push(diag[i]);
        for (j, v) in row {
            col_idx.push(j);
            values.push(v);
        }
        row_ptr.push(col_idx.len());
    }
    let b = (0..n).map(|_| rng.next_f64() - 0.5).collect();
    (
        CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        },
        b,
    )
}

/// Clone `a` and perturb only diagonal entries (simulating Casulli inner volume-balance sweep).
fn perturb_diagonals(a: &CsrMatrix, seed: u64) -> CsrMatrix {
    let mut out = a.clone();
    let mut rng = Rng(seed);
    for i in 0..out.pattern.n {
        if rng.next_f64() < 0.15 {
            let slot = out.pattern.row_ptr[i];
            out.values[slot] += 1.0e3 * (0.5 + rng.next_f64());
        }
    }
    out
}

fn sym_upper_mul(a: &CsrMatrix, x: &[f64]) -> Vec<f64> {
    let p = &a.pattern;
    let mut y = vec![0.0; p.n];
    for i in 0..p.n {
        for k in p.row_ptr[i]..p.row_ptr[i + 1] {
            let j = p.col_idx[k];
            let v = a.values[k];
            y[i] += v * x[j];
            if j != i {
                y[j] += v * x[i];
            }
        }
    }
    y
}

fn rel_residual(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
    let ax = sym_upper_mul(a, x);
    let r_norm = ax
        .iter()
        .zip(b)
        .map(|(ai, bi)| (ai - bi) * (ai - bi))
        .sum::<f64>()
        .sqrt();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    r_norm / b_norm.max(1e-30)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn bench_faer(
    label: &str,
    ordering: Ordering,
    a1: &CsrMatrix,
    a2: &CsrMatrix,
    b: &[f64],
    reps: usize,
) {
    let n = a1.pattern.n;
    let mut x = vec![0.0; n];
    let mut solver = FaerSpdSolver::with_options(FaerOptions {
        ordering,
        threads: 1,
        ..FaerOptions::default()
    });
    let t = Instant::now();
    solver.analyze(&a1.pattern).unwrap();
    let analyze_ms = 1e3 * t.elapsed().as_secs_f64();

    let t = Instant::now();
    solver.factor_solve(a1, b, &mut x).unwrap();
    let first_ms = 1e3 * t.elapsed().as_secs_f64();

    let mut times = Vec::with_capacity(reps);
    for r in 0..reps {
        let m = if r % 2 == 0 { a2 } else { a1 };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        times.push(1e3 * t.elapsed().as_secs_f64());
    }
    let last = if reps % 2 == 1 { a2 } else { a1 };
    let res = rel_residual(last, &x, b);
    let fill = fast_unsteady_linalg::faer_spd::last_len_val().unwrap_or(0);
    println!(
        "  {label:<10} | analyze={analyze_ms:>8.2} ms | first={first_ms:>8.2} ms | refactor+solve={:>8.2} ms | L_nnz={fill:>10} | rel_res={res:.2e}",
        median(times)
    );
}

fn bench_amg(
    label: &str,
    threads: usize,
    a1: &CsrMatrix,
    a_diag: &CsrMatrix,
    a_full: &CsrMatrix,
    b: &[f64],
    reps: usize,
) {
    let n = a1.pattern.n;
    let mut x = vec![0.0; n];
    let mut solver = AmgSpdSolver::with_options(AmgOptions {
        tol: 1e-10,
        max_iters: 100,
        threads,
        ..AmgOptions::default()
    });
    let t = Instant::now();
    solver.analyze(&a1.pattern).unwrap();
    let analyze_ms = 1e3 * t.elapsed().as_secs_f64();

    let t = Instant::now();
    solver.factor_solve(a1, b, &mut x).unwrap();
    let first_ms = 1e3 * t.elapsed().as_secs_f64();
    let c_op = solver.operator_complexity();
    let lvls = solver.num_levels();
    let first_iters = solver.last_iterations();

    // Inner-sweep diagonal-only refresh + solve (alternating a_diag and a1, identical off-diagonals).
    let mut diag_times = Vec::with_capacity(reps);
    let mut diag_iters = 0;
    for r in 0..reps {
        let m = if r % 2 == 0 { a_diag } else { a1 };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        diag_times.push(1e3 * t.elapsed().as_secs_f64());
        diag_iters = solver.last_iterations();
    }
    let last_diag = if reps % 2 == 1 { a_diag } else { a1 };
    let res_diag = rel_residual(last_diag, &x, b);

    // Cross-step off-diagonal change (frozen-P Galerkin value refresh) + solve.
    let mut full_times = Vec::with_capacity(reps);
    for r in 0..reps {
        let m = if r % 2 == 0 { a_full } else { a1 };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        full_times.push(1e3 * t.elapsed().as_secs_f64());
    }
    let last_full = if reps % 2 == 1 { a_full } else { a1 };
    let res_full = rel_residual(last_full, &x, b);

    println!(
        "  {label:<10} | analyze={analyze_ms:>8.2} ms | first={first_ms:>8.2} ms | galerkin_ref+solve={:>8.2} ms | diag_refresh+solve={:>8.2} ms | lvls={lvls} C_op={c_op:.3} iters={first_iters}/{diag_iters} | res={res_diag:.2e}/{res_full:.2e}",
        median(full_times),
        median(diag_times)
    );
}

/// Synthetic 500k (800 x 625) $\kappa \approx 10^{11}$ eBFE DW SPD matrix matching
/// `working/kill-tests/kt0b-amgx-dw/gen_dw_matrix.py`.
fn generate_kt0b_500k(
    nx: usize,
    ny: usize,
    seed: u64,
) -> (CsrMatrix, CsrMatrix, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = nx * ny;
    let mut rng = Rng(seed);
    let mut is_channel = vec![false; n];
    let mut is_sliver_h = vec![false; n];
    let mut is_sliver_v = vec![false; n];
    let mut is_dry = vec![false; n];
    let mut is_fringe = vec![false; n];
    let mut cell_area = vec![2500.0f64; n];
    let mut dry_count = 0usize;

    for y in 0..ny {
        let yn = y as f64 / ny as f64;
        for x in 0..nx {
            let xn = x as f64 / nx as f64;
            let idx = y * nx + x;
            let chan_c = 0.50 + 0.14 * (2.0 * std::f64::consts::PI * xn * 1.5).sin();
            let ch = (yn - chan_c).abs() < 0.025;
            let sh = (yn - 0.30).abs() < 0.008;
            let sv = (xn - 0.60).abs() < 0.008;
            let dry = !(0.05..=0.95).contains(&yn);
            let fringe = !dry && !(0.12..=0.88).contains(&yn);
            is_channel[idx] = ch;
            is_sliver_h[idx] = sh;
            is_sliver_v[idx] = sv;
            is_dry[idx] = dry;
            is_fringe[idx] = fringe;
            if dry {
                dry_count += 1;
            }

            let mut area = 2500.0 * (0.75 + 0.5 * rng.next_f64());
            if sh || sv {
                area = 25.0 * rng.uniform(0.5, 2.0);
            }
            if ch {
                area = 1200.0 * rng.uniform(0.8, 1.5);
            }
            if fringe {
                area = 10.0f64.powf(rng.uniform(-3.0, 1.0));
            }
            if dry {
                area = 2500.0;
            }
            cell_area[idx] = area;
        }
    }

    let mut diag = cell_area.clone();
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0f64;
    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::with_capacity(3 * n);
    let mut values = Vec::with_capacity(3 * n);

    // Precompute horizontal and vertical conductances in row-major order.
    let mut wx = vec![0.0f64; ny * (nx - 1)];
    let mut wy = vec![0.0f64; (ny - 1) * nx];
    for y in 0..ny {
        for x in 0..(nx - 1) {
            let a = y * nx + x;
            let b = a + 1;
            let w = if is_dry[a] || is_dry[b] {
                0.0
            } else if is_fringe[a] || is_fringe[b] {
                10.0f64.powf(rng.uniform(-3.0, -1.0))
            } else if is_sliver_v[a] || is_sliver_v[b] {
                10.0f64.powf(rng.uniform(6.8, 7.8))
            } else if is_channel[a] && is_channel[b] {
                10.0f64.powf(rng.uniform(6.0, 7.2))
            } else {
                10.0f64.powf(rng.uniform(1.5, 3.5))
            };
            wx[y * (nx - 1) + x] = w;
            if w > 0.0 {
                diag[a] += w;
                diag[b] += w;
                w_min = w_min.min(w);
                w_max = w_max.max(w);
            }
        }
    }
    for y in 0..(ny - 1) {
        for x in 0..nx {
            let a = y * nx + x;
            let b = a + nx;
            let w = if is_dry[a] || is_dry[b] {
                0.0
            } else if is_fringe[a] || is_fringe[b] {
                10.0f64.powf(rng.uniform(-3.0, -1.0))
            } else if is_sliver_h[a] || is_sliver_h[b] {
                10.0f64.powf(rng.uniform(6.8, 7.8))
            } else if is_channel[a] && is_channel[b] {
                10.0f64.powf(rng.uniform(6.0, 7.2))
            } else {
                10.0f64.powf(rng.uniform(1.5, 3.5))
            };
            wy[y * nx + x] = w;
            if w > 0.0 {
                diag[a] += w;
                diag[b] += w;
                w_min = w_min.min(w);
                w_max = w_max.max(w);
            }
        }
    }

    for y in 0..ny {
        for x in 0..nx {
            let a = y * nx + x;
            col_idx.push(a);
            values.push(diag[a]);
            if x + 1 < nx {
                let w = wx[y * (nx - 1) + x];
                if w > 0.0 {
                    col_idx.push(a + 1);
                    values.push(-w);
                }
            }
            if y + 1 < ny {
                let w = wy[y * nx + x];
                if w > 0.0 {
                    col_idx.push(a + nx);
                    values.push(-w);
                }
            }
            row_ptr[a + 1] = col_idx.len();
        }
    }

    let mat1 = CsrMatrix {
        pattern: CsrPattern {
            n,
            row_ptr,
            col_idx,
        },
        values,
    };

    // Secondary diagonal update on ~5% wet cells (Casulli inner sweep).
    let mut mat2 = mat1.clone();
    for i in 0..n {
        if !is_dry[i] && rng.next_f64() < 0.05 {
            let slot = mat2.pattern.row_ptr[i];
            mat2.values[slot] += cell_area[i] * rng.uniform(0.5, 4.0);
        }
    }

    let mut x_true = vec![0.0; n];
    for y in 0..ny {
        let yn = y as f64 / ny as f64;
        for x in 0..nx {
            let xn = x as f64 / nx as f64;
            let idx = y * nx + x;
            if !is_dry[idx] {
                x_true[idx] = 0.15
                    * (2.0 * std::f64::consts::PI * xn).sin()
                    * (std::f64::consts::PI * yn).cos()
                    + 0.05 * (rng.next_f64() - 0.5);
            }
        }
    }
    let rhs1 = sym_upper_mul(&mat1, &x_true);
    let rhs2 = sym_upper_mul(&mat2, &x_true);

    let d_min = diag.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = diag.iter().copied().fold(0.0, f64::max);
    println!("=== R02 / KT-0B 500k High-Contrast Kill-Test Matrix ({nx} x {ny} = {n} cells) ===");
    println!(
        "  upper_nnz={} | dry_cells={} ({:.1}%) | w=[{w_min:.2e}, {w_max:.2e}] (contrast={:.2e}x) | diag=[{d_min:.2e}, {d_max:.2e}]",
        mat1.pattern.nnz(),
        dry_count,
        100.0 * dry_count as f64 / n as f64,
        w_max / w_min
    );
    (mat1, mat2, rhs1, rhs2, x_true)
}

fn run_kt0b_bench(
    label: &str,
    threads: usize,
    mat1: &CsrMatrix,
    mat2: &CsrMatrix,
    rhs1: &[f64],
    rhs2: &[f64],
    x_true: &[f64],
) {
    let n = mat1.pattern.n;
    let mut x = vec![0.0; n];
    let mut solver = AmgSpdSolver::with_options(AmgOptions {
        tol: 1e-10,
        max_iters: 150,
        threads,
        ..AmgOptions::default()
    });

    solver.analyze(&mat1.pattern).unwrap();
    let t_setup = Instant::now();
    solver.factor(mat1).unwrap();
    let setup_ms = 1e3 * t_setup.elapsed().as_secs_f64();

    let t_solve = Instant::now();
    solver.solve(rhs1, &mut x).unwrap();
    let solve_ms = 1e3 * t_solve.elapsed().as_secs_f64();

    let res1 = rel_residual(mat1, &x, rhs1);
    let max_err1 = x
        .iter()
        .zip(x_true)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let l2_err1 = (x
        .iter()
        .zip(x_true)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let iters1 = solver.last_iterations();
    let lvls = solver.num_levels();
    let c_op = solver.operator_complexity();

    // Inner-sweep O(N) diagonal refresh + solve.
    let t_ref = Instant::now();
    solver.factor(mat2).unwrap();
    let ref_ms = 1e3 * t_ref.elapsed().as_secs_f64();

    let t_solve2 = Instant::now();
    solver.solve(rhs2, &mut x).unwrap();
    let solve2_ms = 1e3 * t_solve2.elapsed().as_secs_f64();
    let res2 = rel_residual(mat2, &x, rhs2);
    let max_err2 = x
        .iter()
        .zip(x_true)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let iters2 = solver.last_iterations();

    println!(
        "  {label:<8} | lvls={lvls} C_op={c_op:.3} | full: setup={setup_ms:>7.1} ms solve={solve_ms:>7.1} ms iters={iters1:>3} res={res1:.2e} max_err={max_err1:.2e} ft L2={l2_err1:.2e} ft"
    );
    println!(
        "           | diag_refreshes={} | inner: diag_refresh={ref_ms:>6.2} ms solve={solve2_ms:>7.1} ms iters={iters2:>3} res={res2:.2e} max_err={max_err2:.2e} ft",
        solver.diag_refreshes()
    );
}

/// Perturb off-diagonals smoothly across timesteps (simulating changing face conductances
/// between outer DW timesteps) while preserving exact M-matrix mass balance.
fn perturb_off_diagonals(base: &CsrMatrix, step: usize) -> CsrMatrix {
    let p = &base.pattern;
    let n = p.n;
    let mut mat = base.clone();
    let mut mass = vec![0.0; n];
    for i in 0..n {
        let s = p.row_ptr[i];
        let e = p.row_ptr[i + 1];
        mass[i] += base.values[s];
        for k in (s + 1)..e {
            let j = p.col_idx[k];
            let v = base.values[k];
            mass[i] += v;
            mass[j] += v;
        }
    }
    let mut new_diag = mass;
    let drift = 0.05 * (step as f64);
    for i in 0..n {
        let s = p.row_ptr[i];
        let e = p.row_ptr[i + 1];
        for k in (s + 1)..e {
            let j = p.col_idx[k];
            let mult = 1.0 + drift * (0.4 + 0.6 * (((i ^ j) & 15) as f64 / 15.0));
            let v = base.values[k] * mult;
            mat.values[k] = v;
            new_diag[i] -= v;
            new_diag[j] -= v;
        }
    }
    for (&row_start, &d) in p.row_ptr[..n].iter().zip(&new_diag) {
        mat.values[row_start] = d;
    }
    mat
}

fn bench_frozen_p_10steps(
    label: &str,
    threads: usize,
    freeze_steps: usize,
    base: &CsrMatrix,
    b: &[f64],
) {
    let n = base.pattern.n;
    let mut x = vec![0.0; n];
    let mut solver = AmgSpdSolver::with_options(AmgOptions {
        tol: 1e-10,
        max_iters: 100,
        threads,
        freeze_steps,
        ..AmgOptions::default()
    });
    solver.analyze(&base.pattern).unwrap();

    // Step 0 (cold)
    let t0 = Instant::now();
    solver.factor(base).unwrap();
    let cold_setup_ms = 1e3 * t0.elapsed().as_secs_f64();
    let ts0 = Instant::now();
    solver.solve(b, &mut x).unwrap();
    let cold_solve_ms = 1e3 * ts0.elapsed().as_secs_f64();
    let base_iters = solver.last_iterations();

    let mut step_setup_ms = Vec::with_capacity(10);
    let mut step_solve_ms = Vec::with_capacity(10);
    let mut total_iters = 0usize;
    let mut max_res = 0.0f64;

    for step in 1..=10 {
        let m = perturb_off_diagonals(base, step);
        let tf = Instant::now();
        solver.factor(&m).unwrap();
        step_setup_ms.push(1e3 * tf.elapsed().as_secs_f64());

        let ts = Instant::now();
        solver.solve(b, &mut x).unwrap();
        step_solve_ms.push(1e3 * ts.elapsed().as_secs_f64());

        total_iters += solver.last_iterations();
        max_res = max_res.max(rel_residual(&m, &x, b));
    }

    let med_setup = median(step_setup_ms.clone());
    let med_solve = median(step_solve_ms.clone());
    let sum_10 = step_setup_ms.iter().sum::<f64>() + step_solve_ms.iter().sum::<f64>();
    println!(
        "  {label:<18} | cold={cold_setup_ms:>6.1}+{cold_solve_ms:>5.1}ms (it={base_iters:>2}) | 10-step med: setup={med_setup:>6.2}ms solve={med_solve:>5.2}ms total={:>6.2}ms | 10-step sum={sum_10:>7.1}ms | rebuilds={} gal_ref={} avg_it={:.1} max_res={max_res:.2e}",
        med_setup + med_solve,
        solver.full_rebuilds(),
        solver.galerkin_refreshes(),
        total_iters as f64 / 10.0,
    );
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("cell count"))
        .collect();
    let sizes = if args.is_empty() {
        vec![10_000, 50_000, 100_000, 250_000, 500_000]
    } else {
        args
    };

    println!(
        "=== Workstation CPU SPD Scaling: AmgSpdSolver (1t & 8t) vs FaerSpdSolver (AMD & ND) ==="
    );
    for &cells in &sizes {
        let (a1, b) = dw_grid_system(cells, 1);
        let a_diag = perturb_diagonals(&a1, 42);
        let (a_full, _) = dw_grid_system(cells, 99);
        let n = a1.pattern.n;
        let reps = if n >= 250_000 { 3 } else { 5 };
        println!("\n--- N = {n} cells (upper nnz = {}) ---", a1.pattern.nnz());
        bench_faer("faer-amd", Ordering::Amd, &a1, &a_full, &b, reps);
        bench_faer(
            "faer-nd",
            Ordering::NestedDissection,
            &a1,
            &a_full,
            &b,
            reps,
        );
        bench_amg("amg-1t", 1, &a1, &a_diag, &a_full, &b, reps);
        bench_amg("amg-8t", 8, &a1, &a_diag, &a_full, &b, reps);
    }

    println!(
        "\n=== Step A1: 10-Step Changing Off-Diagonals (Frozen-P Galerkin Refresh vs Full Rebuild) ==="
    );
    for &cells in &[100_000usize, 500_000] {
        let (base, b) = dw_grid_system(cells, 1);
        println!(
            "\n--- 10-Step Perturbed Off-Diagonals: N = {} cells (upper nnz = {}) ---",
            base.pattern.n,
            base.pattern.nnz()
        );
        bench_frozen_p_10steps("amg-1t full-reb", 1, 0, &base, &b);
        bench_frozen_p_10steps("amg-1t frozen-P", 1, 20, &base, &b);
        bench_frozen_p_10steps("amg-8t full-reb", 8, 0, &base, &b);
        bench_frozen_p_10steps("amg-8t frozen-P", 8, 20, &base, &b);
    }

    println!();
    let (mat1, mat2, rhs1, rhs2, x_true) = generate_kt0b_500k(800, 625, 42);
    run_kt0b_bench("amg-1t", 1, &mat1, &mat2, &rhs1, &rhs2, &x_true);
    run_kt0b_bench("amg-8t", 8, &mat1, &mat2, &rhs1, &rhs2, &x_true);
}
