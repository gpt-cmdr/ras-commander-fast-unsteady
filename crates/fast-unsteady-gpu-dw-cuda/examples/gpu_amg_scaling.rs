//! Scaling & WSE parity benchmark: `GpuAmgSpdSolver` vs CPU `AmgSpdSolver` & `FaerSpdSolver`.
//!
//! Benchmarks `10k, 50k, 100k, 500k` 2D diffusion-wave SPD pressure systems (full setup + solve
//! AND Casulli inner-sweep $O(N)$ diagonal refresh + solve) and verifies 2D DW stage parity
//! (`max |WSE_gpu - WSE_faer| << 0.01 ft`).
//!
//! Usage:
//!   cargo run --release -p ras-commander-fast-unsteady-gpu-dw-cuda --features faer --example gpu_amg_scaling

use fast_unsteady_gpu_dw_cuda::{GpuAmgOptions, GpuAmgSpdSolver, probe_device};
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

/// Realistic 2D DW SPD pressure matrix (channel + floodplain + dry fringe, 10^4x contrast).
fn dw_2d_system(cells: usize, seed: u64) -> (CsrMatrix, CsrMatrix, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nx = (cells as f64).sqrt().round() as usize;
    let ny = cells.div_ceil(nx);
    let n = nx * ny;
    let mut rng = Rng(seed);

    let mut is_dry = vec![false; n];
    let mut is_chan = vec![false; n];
    let mut area = vec![2500.0; n];
    for y in 0..ny {
        let yn = y as f64 / ny as f64;
        for x in 0..nx {
            let xn = x as f64 / nx as f64;
            let id = y * nx + x;
            let chan_c = 0.50 + 0.12 * (2.0 * std::f64::consts::PI * xn * 1.5).sin();
            if !(0.03..=0.97).contains(&yn) {
                is_dry[id] = true;
            } else if (yn - chan_c).abs() < 0.03 {
                is_chan[id] = true;
                area[id] = 1500.0 * rng.uniform(0.8, 1.2);
            } else {
                area[id] = 2500.0 * rng.uniform(0.7, 1.3);
            }
        }
    }

    let mut wx = vec![0.0; ny * (nx - 1)];
    let mut wy = vec![0.0; (ny - 1) * nx];
    for y in 0..ny {
        for x in 0..(nx - 1) {
            let (a, b) = (y * nx + x, y * nx + x + 1);
            if !is_dry[a] && !is_dry[b] {
                let logw = if is_chan[a] && is_chan[b] {
                    rng.uniform(5.0, 6.2)
                } else {
                    rng.uniform(2.0, 3.5)
                };
                wx[y * (nx - 1) + x] = 10.0f64.powf(logw);
            }
        }
    }
    for y in 0..(ny - 1) {
        for x in 0..nx {
            let (a, b) = (y * nx + x, (y + 1) * nx + x);
            if !is_dry[a] && !is_dry[b] {
                let logw = if is_chan[a] && is_chan[b] {
                    rng.uniform(5.0, 6.2)
                } else {
                    rng.uniform(2.0, 3.5)
                };
                wy[y * nx + x] = 10.0f64.powf(logw);
            }
        }
    }

    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::with_capacity(3 * n);
    let mut values = Vec::with_capacity(3 * n);
    let mut values_diag = Vec::with_capacity(3 * n);
    for y in 0..ny {
        for x in 0..nx {
            let id = y * nx + x;
            let w_up = if y > 0 { wy[(y - 1) * nx + x] } else { 0.0 };
            let w_left = if x > 0 { wx[y * (nx - 1) + x - 1] } else { 0.0 };
            let w_right = if x + 1 < nx {
                wx[y * (nx - 1) + x]
            } else {
                0.0
            };
            let w_down = if y + 1 < ny { wy[y * nx + x] } else { 0.0 };
            let diag = area[id] + w_up + w_left + w_right + w_down;
            let diag2 = if !is_dry[id] && rng.next_f64() < 0.05 {
                diag + area[id] * rng.uniform(0.5, 4.0)
            } else {
                diag
            };
            col_idx.push(id);
            values.push(diag);
            values_diag.push(diag2);
            if w_right > 0.0 {
                col_idx.push(id + 1);
                values.push(-w_right);
                values_diag.push(-w_right);
            }
            if w_down > 0.0 {
                col_idx.push(id + nx);
                values.push(-w_down);
                values_diag.push(-w_down);
            }
            row_ptr[id + 1] = col_idx.len();
        }
    }

    let pat = CsrPattern {
        n,
        row_ptr,
        col_idx,
    };
    let a1 = CsrMatrix {
        pattern: pat.clone(),
        values,
    };
    let a2 = CsrMatrix {
        pattern: pat,
        values: values_diag,
    };

    let mut x_true = vec![0.0; n];
    for y in 0..ny {
        let yn = y as f64 / ny as f64;
        for x in 0..nx {
            let xn = x as f64 / nx as f64;
            let id = y * nx + x;
            if !is_dry[id] {
                x_true[id] = 0.15
                    * (2.0 * std::f64::consts::PI * xn).sin()
                    * (std::f64::consts::PI * yn).cos()
                    + 0.05 * (rng.next_f64() - 0.5);
            }
        }
    }
    let rhs1 = sym_upper_mul(&a1, &x_true);
    let rhs2 = sym_upper_mul(&a2, &x_true);
    (a1, a2, rhs1, rhs2, x_true)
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

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max)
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

    let gpu_available = match probe_device() {
        Ok(dev) => {
            println!(
                "=== GPU Detected: {} ({:.0} MiB VRAM, bw={:?} GB/s) ===",
                dev.name,
                dev.vram_bytes as f64 / (1024.0 * 1024.0),
                dev.bandwidth_gb_s
            );
            true
        }
        Err(e) => {
            println!("=== GPU Plugin Unavailable ({e}) — running CPU baselines only ===");
            false
        }
    };

    for &cells in &sizes {
        let (a1, a2, rhs1, rhs2, x_true) = dw_2d_system(cells, 42);
        let n = a1.pattern.n;
        println!("\n--- N = {n} cells (upper nnz = {}) ---", a1.pattern.nnz());

        // 1. faer SPD baseline (direct Cholesky)
        let mut x_faer = vec![0.0; n];
        if n <= 100_000 {
            let mut faer = FaerSpdSolver::with_options(FaerOptions {
                ordering: Ordering::Amd,
                threads: 1,
                ..FaerOptions::default()
            });
            let t0 = Instant::now();
            faer.analyze(&a1.pattern).unwrap();
            let an_ms = 1e3 * t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            faer.factor_solve(&a1, &rhs1, &mut x_faer).unwrap();
            let fs1_ms = 1e3 * t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            faer.factor_solve(&a2, &rhs2, &mut x_faer).unwrap();
            let fs2_ms = 1e3 * t2.elapsed().as_secs_f64();
            println!(
                "  faer-amd    | analyze={an_ms:>7.2} ms | cold={fs1_ms:>7.2} ms | diag_step={fs2_ms:>7.2} ms | max|dx-dx*|={:.2e} ft",
                max_diff(&x_faer, &x_true)
            );
        }

        // 2. CPU AmgSpdSolver baseline
        let mut x_cpu = vec![0.0; n];
        let mut cpu = AmgSpdSolver::with_options(AmgOptions {
            tol: 1e-9,
            max_iters: 100,
            threads: 1,
            ..AmgOptions::default()
        });
        cpu.analyze(&a1.pattern).unwrap();
        let t1 = Instant::now();
        cpu.factor_solve(&a1, &rhs1, &mut x_cpu).unwrap();
        let cpu1_ms = 1e3 * t1.elapsed().as_secs_f64();
        let cpu_it1 = cpu.last_iterations();
        let t2 = Instant::now();
        cpu.factor_solve(&a2, &rhs2, &mut x_cpu).unwrap();
        let cpu2_ms = 1e3 * t2.elapsed().as_secs_f64();
        let cpu_it2 = cpu.last_iterations();
        println!(
            "  cpu-amg-1t  | cold={cpu1_ms:>7.2} ms (it={cpu_it1:>2}) | diag_refresh+solve={cpu2_ms:>7.2} ms (it={cpu_it2:>2}) | max|dx-dx*|={:.2e} ft",
            max_diff(&x_cpu, &x_true)
        );

        // 3. GPU GpuAmgSpdSolver
        if gpu_available {
            let mut x_gpu = vec![0.0; n];
            let mut gpu = GpuAmgSpdSolver::with_options(GpuAmgOptions {
                tol: 1e-9,
                max_iters: 100,
                min_n: 0,
                ..GpuAmgOptions::default()
            });
            gpu.analyze(&a1.pattern).unwrap();
            let t1 = Instant::now();
            gpu.factor_solve(&a1, &rhs1, &mut x_gpu).unwrap();
            let gpu1_ms = 1e3 * t1.elapsed().as_secs_f64();
            let info1 = gpu.last_gpu_info().unwrap();
            let t2 = Instant::now();
            gpu.factor_solve(&a2, &rhs2, &mut x_gpu).unwrap();
            let gpu2_ms = 1e3 * t2.elapsed().as_secs_f64();
            let info2 = gpu.last_gpu_info().unwrap();
            let wse_vs_cpu = max_diff(&x_gpu, &x_cpu);
            let wse_vs_true = max_diff(&x_gpu, &x_true);
            println!(
                "  gpu-amg     | cold={gpu1_ms:>7.2} ms (setup={:.1}ms solve={:.2}ms it={:>2}) | diag_refresh+solve={gpu2_ms:>7.2} ms (ref={:.2}ms solve={:.2}ms it={:>2}) | max|gpu-cpu|={wse_vs_cpu:.2e} ft | max|dx-dx*|={wse_vs_true:.2e} ft",
                info1.setup_ms,
                info1.solve_ms,
                info1.iters,
                info2.setup_ms,
                info2.solve_ms,
                info2.iters
            );
            assert!(
                wse_vs_cpu < 1e-4,
                "GPU vs CPU WSE parity exceeded 1e-4 ft: {wse_vs_cpu:.3e}"
            );
        }
    }
}
