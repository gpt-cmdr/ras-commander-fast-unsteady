//! faer Sprint 1 benchmark harness: min / median / max over `reps` samples, plus solution-bit
//! digests for cross-build bitwise parity checks.
//!
//! Matrices are the randomly numbered perturbed 5-point DW pressure systems of
//! `examples/amg_scaling.rs` (same generator and seeds), so numbers are comparable.
//!
//! Usage (single thread throughout; faer is `Par::Seq` without `faer-rayon`):
//!
//! ```text
//! faer_sprint1_bench scaling  <reps> <cells>...   # faer AMD / ND / default options, AMG 1t
//! faer_sprint1_bench pattern  <reps> <cells>...   # cost of each O(nnz) pass in FaerSpdSolver::factor
//! faer_sprint1_bench smallrhs <reps> <cells>...   # FAST_UNSTEADY_FAER_SMALL_RHS on vs off (solve only)
//! ```
//!
//! `SPRINT1_DUMP_DIR=<dir>` writes each final solution vector as raw little-endian f64 bits
//! (`<label>_<n>.bin`) so separate builds can be compared with SHA-256.

use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
use fast_unsteady_linalg::faer_spd::{FaerOptions, FaerSpdSolver, Ordering};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::hint::black_box;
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
}

/// The `amg_scaling` generator, unchanged.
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

/// The `amg_scaling` diagonal-only perturbation (Casulli inner sweep), unchanged.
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

fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[0], v[v.len() / 2], v[v.len() - 1])
}

fn fnv(x: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn dump(label: &str, x: &[f64]) {
    if let Some(dir) = std::env::var_os("SPRINT1_DUMP_DIR") {
        let mut bytes = Vec::with_capacity(8 * x.len());
        for v in x {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let path = std::path::Path::new(&dir).join(format!("{label}_{}.bin", x.len()));
        std::fs::write(path, bytes).expect("write dump");
    }
}

fn report(label: &str, n: usize, stage: &str, samples: Vec<f64>) {
    let reps = samples.len();
    let (lo, med, hi) = stats(samples);
    println!("RESULT,{label},{n},{stage},{lo:.4},{med:.4},{hi:.4},{reps}");
}

fn ms(t: Instant) -> f64 {
    1e3 * t.elapsed().as_secs_f64()
}

/// faer: analysis once, then `reps` alternating (a_full, a1) refactor + solve samples.
fn bench_faer(
    label: &str,
    mut solver: FaerSpdSolver,
    a1: &CsrMatrix,
    a_full: &CsrMatrix,
    b: &[f64],
    reps: usize,
) {
    let n = a1.pattern.n;
    let mut x = vec![0.0; n];
    let t = Instant::now();
    solver.analyze(&a1.pattern).unwrap();
    let analyze = ms(t);
    let fill = fast_unsteady_linalg::faer_spd::last_len_val().unwrap_or(0);
    let kind = fast_unsteady_linalg::faer_spd::last_kind().unwrap_or("?");
    solver.factor_solve(a1, b, &mut x).unwrap();
    let (mut fac, mut sol, mut both) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..reps {
        let m = if r % 2 == 0 { a_full } else { a1 };
        let t = Instant::now();
        solver.factor(m).unwrap();
        let f = ms(t);
        let t = Instant::now();
        solver.solve(b, &mut x).unwrap();
        let s = ms(t);
        fac.push(f);
        sol.push(s);
        both.push(f + s);
    }
    // Final deterministic solve on a1 for the bit digest (a_full was factored last iff reps is odd).
    solver.factor_solve(a1, b, &mut x).unwrap();
    println!("RESULT,{label},{n},analyze,{analyze:.4},{analyze:.4},{analyze:.4},1");
    report(label, n, "factor", fac);
    report(label, n, "solve", sol);
    report(label, n, "refactor+solve", both);
    println!(
        "INFO,{label},{n},L_nnz={fill},kind={kind},digest={:016x}",
        fnv(&x)
    );
    dump(label, &x);
}

fn bench_amg(
    label: &str,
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
        threads: 1,
        ..AmgOptions::default()
    });
    let t = Instant::now();
    solver.analyze(&a1.pattern).unwrap();
    let analyze = ms(t);
    solver.factor_solve(a1, b, &mut x).unwrap();
    let mut diag = Vec::new();
    for r in 0..reps {
        let m = if r % 2 == 0 { a_diag } else { a1 };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        diag.push(ms(t));
    }
    let diag_iters = solver.last_iterations();
    let mut full = Vec::new();
    for r in 0..reps {
        let m = if r % 2 == 0 { a_full } else { a1 };
        let t = Instant::now();
        solver.factor_solve(m, b, &mut x).unwrap();
        full.push(ms(t));
    }
    println!("RESULT,{label},{n},analyze,{analyze:.4},{analyze:.4},{analyze:.4},1");
    report(label, n, "diag_refresh+solve", diag);
    report(label, n, "full_rebuild+solve", full);
    println!("INFO,{label},{n},iters_diag={diag_iters}");
}

fn scaling(reps: usize, sizes: &[usize]) {
    let one = |ordering| {
        FaerSpdSolver::with_options(FaerOptions {
            ordering,
            threads: 1,
            ..FaerOptions::default()
        })
    };
    println!(
        "INFO,default_options,0,{:?}",
        fast_unsteady_linalg::faer_spd::options()
    );
    for &cells in sizes {
        let (a1, b) = dw_grid_system(cells, 1);
        let a_diag = perturb_diagonals(&a1, 42);
        let (a_full, _) = dw_grid_system(cells, 99);
        bench_faer("faer-amd", one(Ordering::Amd), &a1, &a_full, &b, reps);
        bench_faer(
            "faer-nd",
            one(Ordering::NestedDissection),
            &a1,
            &a_full,
            &b,
            reps,
        );
        // The process-default options (environment), i.e. what the engines get.
        bench_faer(
            "faer-default",
            FaerSpdSolver::default(),
            &a1,
            &a_full,
            &b,
            reps,
        );
        bench_amg("amg-1t", &a1, &a_diag, &a_full, &b, reps);
    }
}

/// Times each O(nnz) pass that `FaerSpdSolver::factor` makes besides the numeric kernel.
fn pattern(reps: usize, sizes: &[usize]) {
    for &cells in sizes {
        let (a1, _) = dw_grid_system(cells, 1);
        let values_copy = a1.values.clone();
        let copy = a1.pattern.clone();
        let n = a1.pattern.n;
        let inner = (2_000_000 / n).max(3);
        let sample = |f: &mut dyn FnMut() -> bool| {
            let mut v = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                for _ in 0..inner {
                    black_box(f());
                }
                v.push(ms(t) / inner as f64);
            }
            v
        };
        report(
            "pattern_eq",
            n,
            "per_call",
            sample(&mut || black_box(&a1.pattern) == black_box(&copy)),
        );
        report(
            "values_bitwise_eq_worstcase",
            n,
            "per_call",
            sample(&mut || {
                black_box(&a1.values)
                    .iter()
                    .zip(black_box(&values_copy))
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            }),
        );
        report(
            "finite_scan",
            n,
            "per_call",
            sample(&mut || black_box(&a1.values).iter().any(|v| !v.is_finite())),
        );
        let mut input: Vec<f64> = Vec::with_capacity(a1.values.len());
        report(
            "input_copy",
            n,
            "per_call",
            sample(&mut || {
                input.clear();
                input.extend_from_slice(black_box(&a1.values));
                input.is_empty()
            }),
        );
    }
}

/// Solve-only time with the fork's small-RHS fast path switched off and on.
fn smallrhs(reps: usize, sizes: &[usize]) {
    use faer::sparse::linalg::cholesky::set_small_rhs_fast_path;
    for &cells in sizes {
        let (a1, b) = dw_grid_system(cells, 1);
        for ordering in [Ordering::Amd, Ordering::NestedDissection] {
            let mut solver = FaerSpdSolver::with_options(FaerOptions {
                ordering,
                threads: 1,
                ..FaerOptions::default()
            });
            solver.analyze(&a1.pattern).unwrap();
            let kind = fast_unsteady_linalg::faer_spd::last_kind().unwrap_or("?");
            solver.factor(&a1).unwrap();
            let n = a1.pattern.n;
            let mut digests = Vec::new();
            for fast in [false, true, false, true] {
                set_small_rhs_fast_path(fast);
                let mut x = vec![0.0; n];
                let mut v = Vec::new();
                for _ in 0..reps {
                    let t = Instant::now();
                    solver.solve(&b, &mut x).unwrap();
                    v.push(ms(t));
                }
                let label = format!("solve-{ordering:?}-smallrhs{}", u8::from(fast));
                report(&label, n, kind, v);
                digests.push(fnv(&x));
            }
            set_small_rhs_fast_path(false);
            println!(
                "INFO,smallrhs-{ordering:?},{n},kind={kind},digest_off={:016x},digest_on={:016x},bitwise={}",
                digests[0],
                digests[1],
                digests[0] == digests[1] && digests[2] == digests[3]
            );
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().expect("mode");
    let reps: usize = args.next().expect("reps").parse().expect("reps");
    let sizes: Vec<usize> = args.map(|s| s.parse().expect("cells")).collect();
    match mode.as_str() {
        "scaling" => scaling(reps, &sizes),
        "pattern" => pattern(reps, &sizes),
        "smallrhs" => smallrhs(reps, &sizes),
        other => panic!("unknown mode {other}"),
    }
}
