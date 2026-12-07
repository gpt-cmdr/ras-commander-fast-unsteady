//! SPD solver scaling on synthetic 2D-mesh pressure systems.
//!
//! Builds the upper CSR triangle of a diffusion-wave-like pressure matrix on a perturbed
//! quadrilateral mesh (`diag = storage area + sum of face conductances`, `off = -conductance`,
//! about 3 stored entries per row like HEC-RAS meshes), shuffled by a fixed random cell
//! numbering (native meshes are not banded), and times:
//! - analysis + first factor + solve (MKL phase 13 with the native fixed-instance iparm; faer
//!   symbolic + numeric + solve), and
//! - refactor + solve on new values (MKL phase 23; faer numeric + solve), median of repeats.
//!
//! Usage: `spd_scaling <cells> [<cells> ...]` (cell counts are rounded to a square grid).
//! Build with `--features faer` and optionally `mkl-link`.

use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn system(cells: usize, seed: u64) -> (CsrMatrix, Vec<f64>) {
    let side = (cells as f64).sqrt().round() as usize;
    let n = side * side;
    let mut rng = Rng(seed);
    // Fixed random numbering (seed 7 for every value set, so the pattern is the same).
    let mut order: Vec<usize> = (0..n).collect();
    let mut prng = Rng(7);
    for i in (1..n).rev() {
        let j = (prng.next() * (i + 1) as f64) as usize;
        order.swap(i, j);
    }
    let id = |r: usize, c: usize| order[r * side + c];
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut diag = vec![0.0; n];
    for r in 0..side {
        for c in 0..side {
            let a = id(r, c);
            diag[a] += 1.0e4 * (0.5 + rng.next());
            let mut link = |b: usize| {
                let k = 50.0 + 500.0 * rng.next();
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
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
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
    let b = (0..n).map(|_| rng.next() - 0.5).collect();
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Symmetric matrix-vector product `y = A * x` for an upper-triangular CSR matrix.
fn sym_upper_mul_vec(a: &CsrMatrix, x: &[f64]) -> Vec<f64> {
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

fn bench(name: &str, mut solver: Box<dyn LinearSolver>, a: &CsrMatrix, b: &[f64]) {
    let n = a.pattern.n;
    let mut x = vec![0.0; n];
    // A different value set with the same pattern for the refactor timing.
    let (a2, _) = system(n, 99);
    let t = Instant::now();
    solver.analyze(&a.pattern).unwrap();
    let analyze = t.elapsed().as_secs_f64();
    let t = Instant::now();
    solver.factor_solve(a, b, &mut x).unwrap();
    let first = t.elapsed().as_secs_f64();
    let mut times = Vec::new();
    let budget = Instant::now();
    while times.len() < 5 || (budget.elapsed().as_secs_f64() < 2.0 && times.len() < 200) {
        let m = if times.len() % 2 == 0 { &a2 } else { a };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        times.push(t.elapsed().as_secs_f64());
    }
    // Relative residual of the last solve (system `a` or `a2`).
    let last = if times.len() % 2 == 1 { &a2 } else { a };
    let r = sym_upper_mul_vec(last, &x)
        .iter()
        .zip(b)
        .map(|(ax, bi)| (ax - bi) * (ax - bi))
        .sum::<f64>()
        .sqrt()
        / b.iter().map(|v| v * v).sum::<f64>().sqrt();
    #[cfg(feature = "faer")]
    let kind = fast_unsteady_linalg::faer_spd::last_kind().unwrap_or("-");
    #[cfg(feature = "faer")]
    let fill = fast_unsteady_linalg::faer_spd::last_len_val().unwrap_or(0);
    #[cfg(not(feature = "faer"))]
    let (kind, fill) = ("-", 0usize);
    println!("{name:<10} relative_residual={r:.2e} faer_kind={kind} L_nnz={fill}");
    println!(
        "{name:<10} n={n:>7} nnz={:>8} analyze_call={:>9.3} ms first_factor_solve={:>9.3} ms refactor_solve_median={:>9.3} ms reps={}",
        a.pattern.nnz(),
        1e3 * analyze,
        1e3 * first,
        1e3 * median(times.clone()),
        times.len()
    );
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("cell count"))
        .collect();
    for &cells in &sizes {
        let (a, b) = system(cells, 1);
        #[cfg(feature = "mkl-link")]
        {
            bench(
                "mkl-fixed",
                Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
                    false,
                )),
                &a,
                &b,
            );
            bench(
                "mkl-var",
                Box::new(fast_unsteady_linalg::pardiso::PardisoSolver::native_spd(
                    true,
                )),
                &a,
                &b,
            );
        }
        #[cfg(feature = "faer")]
        bench(
            "faer",
            Box::new(fast_unsteady_linalg::faer_spd::FaerSpdSolver::default()),
            &a,
            &b,
        );
        let _ = (&a, &b);
    }
}
