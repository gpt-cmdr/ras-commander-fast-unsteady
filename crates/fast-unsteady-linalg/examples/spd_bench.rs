//! faer backend variants on one captured system.
//!
//! Capture with a `phase-profile` build: `FAST_UNSTEADY_SPD_DUMP=<file>` (see `faer_spd`).
//! Then: `spd_bench <file> <threads>`.
//!
//! Each variant analyses once, then times repeated numeric factorizations and solves (medians),
//! counts heap allocations of a warm factor + solve, and compares the factor and the solution
//! bit for bit with the 1-thread default.

use fast_unsteady_linalg::faer_spd::{
    self, CompSplitMode, FaerOptions, FaerSpdSolver, NdParams, Ordering, Supernodal,
};
use fast_unsteady_linalg::spd_reuse::bitwise_equal;
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size() as u64, Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn read(path: &str) -> (CsrMatrix, Vec<f64>) {
    let bytes = std::fs::read(path).expect("dump file");
    let mut words = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c));
    let mut next = || words.next().expect("truncated dump");
    let (n, nnz) = (next() as usize, next() as usize);
    let row_ptr = (0..=n).map(|_| next() as usize).collect();
    let col_idx = (0..nnz).map(|_| next() as usize).collect();
    let values = (0..nnz).map(|_| f64::from_bits(next())).collect();
    let rhs = (0..n).map(|_| f64::from_bits(next())).collect();
    (
        CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        },
        rhs,
    )
}

#[allow(clippy::needless_range_loop)]
fn residual(matrix: &CsrMatrix, x: &[f64], rhs: &[f64]) -> f64 {
    let p = &matrix.pattern;
    let mut r = rhs.to_vec();
    for i in 0..p.n {
        for k in p.row_ptr[i]..p.row_ptr[i + 1] {
            let (j, v) = (p.col_idx[k], matrix.values[k]);
            r[i] -= v * x[j];
            if j != i {
                r[j] -= v * x[i];
            }
        }
    }
    let norm = |v: &[f64]| v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    norm(&r) / norm(rhs)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Reference {
    l: Vec<f64>,
    x: Vec<f64>,
}

fn subnormals(values: &[f64]) -> usize {
    values.iter().filter(|v| v.is_subnormal()).count()
}

/// Times one option set; returns the median (factor, solve) milliseconds.
fn variant(
    name: &str,
    options: FaerOptions,
    matrix: &CsrMatrix,
    rhs: &[f64],
    reference: &mut Option<Reference>,
) -> (f64, f64) {
    faer::sparse::linalg::cholesky::set_small_rhs_fast_path(options.small_rhs);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut solver = FaerSpdSolver::with_options(options);
        let t = Instant::now();
        solver.analyze(&matrix.pattern).expect("analyze");
        let analyze = t.elapsed().as_secs_f64();
        let mut x = vec![0.0; rhs.len()];
        let mut factor = Vec::new();
        let mut solve = Vec::new();
        // Values alternate by one ulp so the factor skip never applies.
        let mut other = matrix.clone();
        other.values[0] = f64::from_bits(other.values[0].to_bits() + 1);
        for i in 0..6 {
            let m = if i % 2 == 0 { &other } else { matrix };
            let t = Instant::now();
            solver.factor(m).expect("factor");
            factor.push(t.elapsed().as_secs_f64());
        }
        for _ in 0..30 {
            let t = Instant::now();
            solver.solve(rhs, &mut x).expect("solve");
            solve.push(t.elapsed().as_secs_f64());
        }
        solver.factor(&other).expect("factor");
        let (count, bytes) = (ALLOCATIONS.load(Relaxed), BYTES.load(Relaxed));
        solver.factor(matrix).expect("factor");
        let factor_allocs = (
            ALLOCATIONS.load(Relaxed) - count,
            BYTES.load(Relaxed) - bytes,
        );
        let count = ALLOCATIONS.load(Relaxed);
        solver.solve(rhs, &mut x).expect("solve");
        let solve_allocs = ALLOCATIONS.load(Relaxed) - count;
        let shape = solver.factor_shape().expect("shape");
        let l = solver.factor_values_slice().expect("factor");
        let (l_bits, x_bits, dx) = match reference {
            Some(r) => {
                let scale = r.x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                let dx = r
                    .x
                    .iter()
                    .zip(&x)
                    .fold(0.0f64, |a, (p, q)| a.max((p - q).abs()))
                    / scale;
                (bitwise_equal(&r.l, l), bitwise_equal(&r.x, &x), dx)
            }
            None => (true, true, 0.0),
        };
        let (factor_ms, solve_ms) = (1e3 * median(factor), 1e3 * median(solve));
        println!(
            "{name:<24} analyze {analyze:7.3} s  factor {factor_ms:8.2} ms  solve {solve_ms:7.2} ms  Lbits {l_bits:<5} xbits {x_bits:<5} dx {dx:8.1e} res {:8.1e} alloc factor {}/{} B solve {} subnormal L {}  {}",
            residual(matrix, &x, rhs),
            factor_allocs.0,
            factor_allocs.1,
            solve_allocs,
            subnormals(l),
            match shape.subtree {
                Some((tasks, top, share)) => format!(
                    "tasks {tasks} top {top} share {share:.2}"
                ),
                None => format!(
                    "{} nnzL {} sn {} Gflop {:.2}",
                    if shape.supernodal { "supernodal" } else { "simplicial" },
                    shape.len_val,
                    shape.supernodes,
                    shape.flops / 1e9
                ),
            }
        );
        if reference.is_none() {
            *reference = Some(Reference {
                l: l.to_vec(),
                x: x.clone(),
            });
        }
        (factor_ms, solve_ms)
    })
}

/// Wave-4 Phase 1: stage profile of the zero-pruned factorization and the storage-scaled
/// compensated BLR (`SS-CBLR`) kill test on the top three separator levels.
fn w4(matrix: &CsrMatrix, rhs: &[f64], threads: usize) {
    let base_par = FaerOptions {
        threads,
        top_parallel: true,
        flush_subnormals: true,
        ..FaerOptions::default()
    };
    let zp = FaerOptions {
        zero_prune: true,
        par_top_solve: true,
        ..base_par
    };
    let mut reference = None;
    let r = &mut reference;
    let (base_fac, base_solve) = variant("Nt base (96bfd42)", base_par, matrix, rhs, r);
    let (fac, solve) = variant("Nt zero_prune+par_top", zp, matrix, rhs, r);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut solver = FaerSpdSolver::with_options(zp);
        solver.analyze(&matrix.pattern).expect("analyze");
        let mut other = matrix.clone();
        other.values[0] = f64::from_bits(other.values[0].to_bits() + 1);
        solver.factor(&other).expect("factor");
        for (label, on) in [("profile", true)] {
            faer_spd::set_factor_profile(on);
            for i in 0..6 {
                let m = if i % 2 == 0 { &other } else { matrix };
                solver.factor(m).expect("factor");
            }
            let p = faer_spd::take_factor_profile();
            faer_spd::set_factor_profile(false);
            let Some(p) = p else {
                println!("[{label}] no profile collected");
                return;
            };
            print!("{}", p.report);
            let top3: f64 = p.level_time.iter().take(3).sum();
            println!(
                "[{label}] per factorization: subtree {:.2} ms + top {:.2} ms = {:.2} ms (timed median {fac:.2} ms); top levels 0-2 {:.2} ms ({:.1}% of median)",
                1e3 * p.subtree_wall,
                1e3 * p.top_wall,
                1e3 * (p.subtree_wall + p.top_wall),
                1e3 * top3,
                100.0 * 1e3 * top3 / fac,
            );
            let deltas = [0.02, 0.05, 0.15, 0.25];
            let t = std::time::Instant::now();
            let Some(a) = solver.ss_cblr_audit(&deltas, 64, 2) else {
                println!("[audit] unavailable");
                return;
            };
            print!("{}", a.report);
            let shape = solver.factor_shape().expect("shape");
            println!(
                "[audit] {} supernodes, dense flops {:.3} GF = {:.1}% of all {:.3} GF; audit {:.1} s",
                a.supernodes,
                a.dense_flops / 1e9,
                100.0 * a.dense_flops / shape.flops,
                shape.flops / 1e9,
                t.elapsed().as_secs_f64(),
            );
            // Kill-test projection against the measured zero-prune factor + one solve. The
            // compressed top-3 time scales with the modelled flop ratio (optimistic: same flop
            // rate as the dense kernels) and every PCG iteration costs one preconditioner solve
            // (optimistic: SpMV and vector updates free). Iterations bound kappa <= 1 + 2 delta.
            let baseline = fac + solve;
            let tol: f64 = 1e-11;
            println!(
                "[kill] baseline (96bfd42 {base_fac:.2}+{base_solve:.2}) zero_prune total = fac {fac:.2} + solve {solve:.2} = {baseline:.2} ms; PASS needs <= {:.2} ms",
                0.7 * baseline
            );
            for (delta, blr) in deltas.iter().zip(&a.blr_flops) {
                let ratio = blr / a.dense_flops.max(1.0);
                let kappa = 1.0 + 2.0 * delta;
                let rho = (kappa.sqrt() - 1.0) / (kappa.sqrt() + 1.0);
                let iters = ((2.0 / tol).ln() / (1.0 / rho).ln()).ceil().max(1.0);
                let fac_new = fac - 1e3 * top3 * (1.0 - ratio);
                let total = fac_new + iters * solve;
                let floor = fac - 1e3 * top3 + iters * solve;
                println!(
                    "[kill] delta {delta:<5} flop ratio {ratio:.3} kappa<={kappa:.2} pcg iters {iters:.0} | fac {fac_new:.2} + {iters:.0} x solve {solve:.2} = {total:.2} ms ({:+.1}%) | top3=0 floor {floor:.2} ms | {}",
                    100.0 * (total / baseline - 1.0),
                    if total <= 0.7 * baseline { "PASS" } else { "KILL" },
                );
            }
        }
    });
}

/// Stage profile of six alternating factorizations with `opts` (timer overhead included).
fn profile(label: &str, opts: FaerOptions, matrix: &CsrMatrix, threads: usize, fac: f64) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    pool.install(|| {
        let mut solver = FaerSpdSolver::with_options(opts);
        solver.analyze(&matrix.pattern).expect("analyze");
        let mut other = matrix.clone();
        other.values[0] = f64::from_bits(other.values[0].to_bits() + 1);
        solver.factor(&other).expect("factor");
        faer_spd::set_factor_profile(true);
        for i in 0..6 {
            solver
                .factor(if i % 2 == 0 { &other } else { matrix })
                .expect("factor");
        }
        let p = faer_spd::take_factor_profile();
        faer_spd::set_factor_profile(false);
        let Some(p) = p else {
            println!("[{label}] no profile collected");
            return;
        };
        print!("{}", p.report);
        println!(
            "[{label}] per factorization: subtree {:.2} ms + top {:.2} ms = {:.2} ms (timed median {fac:.2} ms)",
            1e3 * p.subtree_wall,
            1e3 * p.top_wall,
            1e3 * (p.subtree_wall + p.top_wall),
        );
    });
}

/// Wave-4 Phase 2: column-chunked top-supernode descendant updates (`top_chunked`) and
/// direct small updates (`small_update`) against the GEMM-per-descendant factorization.
fn w4_chunked(matrix: &CsrMatrix, rhs: &[f64], threads: usize) {
    let base = FaerOptions {
        threads,
        top_parallel: true,
        flush_subnormals: true,
        ..FaerOptions::default()
    };
    let opt = |zero_prune: bool, top_chunked: bool, small_update: usize| FaerOptions {
        zero_prune,
        par_top_solve: zero_prune,
        top_chunked,
        small_update,
        ..base
    };
    let variants = [
        ("base (96bfd42)", opt(false, false, 0)),
        ("base+top_chunked", opt(false, true, 0)),
        ("base+small_update=1024", opt(false, false, 1024)),
        ("base+chunked+small=512", opt(false, true, 512)),
        ("base+chunked+small=1024", opt(false, true, 1024)),
        ("base+chunked+small=2048", opt(false, true, 2048)),
        ("zero_prune+par_top (efee26e)", opt(true, false, 0)),
        ("zero_prune+chunked+small=1024", opt(true, true, 1024)),
    ];
    let mut reference = None;
    let mut rows = Vec::new();
    for (label, o) in variants {
        let (f, s) = variant(&format!("Nt {label}"), o, matrix, rhs, &mut reference);
        rows.push((label, f, s));
    }
    let (base_fac, base_solve) = (rows[0].1, rows[0].2);
    for &(label, f, s) in &rows {
        println!(
            "[w4c] {label:<30} fac {f:8.2} ms ({:+.1}%) solve {s:7.2} ms total {:8.2} ms ({:+.1}% vs base)",
            100.0 * (f / base_fac - 1.0),
            f + s,
            100.0 * ((f + s) / (base_fac + base_solve) - 1.0)
        );
    }
    profile("base", base, matrix, threads, base_fac);
    profile(
        "base+chunked+small=1024",
        opt(false, true, 1024),
        matrix,
        threads,
        rows[4].1,
    );
}

/// Read a little-endian `u32` permutation file of `n` entries and return `(fwd, inv)`;
/// `inverse` means the file holds `inv` (`inv[old] = new`) instead of `fwd` (`fwd[new] = old`).
fn read_perm(path: &str, n: usize, inverse: bool) -> (Vec<u32>, Vec<u32>) {
    let bytes = std::fs::read(path).expect("permutation file");
    let p: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert_eq!(p.len(), n, "permutation length");
    let mut q = vec![u32::MAX; n];
    for (i, &v) in p.iter().enumerate() {
        assert!(
            (v as usize) < n && q[v as usize] == u32::MAX,
            "not a permutation"
        );
        q[v as usize] = i as u32;
    }
    if inverse { (q, p) } else { (p, q) }
}

/// Fill-reducing ordering sweep. Each spec is `amd`, `nd` (the default MLND parameters),
/// `nd:<overrides>` (`NdParams::with_overrides`, e.g. `nd:v2,leaf=256`), or `perm:<file>` /
/// `permi:<file>` / `permp:<file>` (a supplied `u32` forward / inverse / forward then
/// elimination-tree postordered permutation, symbolic only). A `sym:`
/// prefix skips the numeric timing. Prints the ordering and symbolic statistics (1- and N-thread
/// ordering time), then for timed specs the 1- and N-thread medians of the production defaults.
fn ordering_sweep(matrix: &CsrMatrix, rhs: &[f64], threads: usize, specs: &[String]) {
    let n = matrix.pattern.n;
    for spec in specs {
        let (timed, body) = match spec.strip_prefix("sym:") {
            Some(b) => (false, b),
            None => (true, spec.as_str()),
        };
        let mut options = FaerOptions::default();
        let mut custom = None;
        if body == "amd" {
            options.ordering = Ordering::Amd;
        } else if body == "nd" {
            options.ordering = Ordering::NestedDissection { min_rows: 0 };
        } else if let Some(o) = body.strip_prefix("nd:") {
            options.ordering = Ordering::NestedDissection { min_rows: 0 };
            options.nd = NdParams::default()
                .with_overrides(o)
                .unwrap_or_else(|| panic!("bad nd spec {o:?}"));
        } else if let Some(f) = body.strip_prefix("perm:") {
            custom = Some(read_perm(f, n, false));
        } else if let Some(f) = body.strip_prefix("permi:") {
            custom = Some(read_perm(f, n, true));
        } else if let Some(f) = body.strip_prefix("permp:") {
            let (fwd, _) = read_perm(f, n, false);
            custom = Some(faer_spd::postordered(&matrix.pattern, &fwd));
        } else {
            panic!("bad ordering spec {spec:?}");
        }
        let stats_at = |t: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .expect("pool");
            pool.install(|| {
                let o = FaerOptions {
                    threads: t,
                    ..options
                };
                let c = custom.as_ref().map(|(f, i)| (f.as_slice(), i.as_slice()));
                faer_spd::ordering_stats(&matrix.pattern, &o, c).expect("ordering stats")
            })
        };
        let s1 = stats_at(1);
        let sn = stats_at(threads);
        assert_eq!(
            (s1.nnz_l, s1.supernodes, s1.root_cols),
            (sn.nnz_l, sn.supernodes, sn.root_cols),
            "ordering depends on the thread count"
        );
        println!(
            "[ord] {spec:<44} ord {:6.3}/{:6.3} s sym {:6.3} s nnzL {:>11} ({:7.1} MB) sn {:>7} Gflop {:8.3} root {:>5} maxcols {:>5} | exact nnzL {:>11} Gflop {:8.3}",
            s1.ordering_s,
            sn.ordering_s,
            s1.symbolic_s,
            s1.nnz_l,
            8.0 * s1.nnz_l as f64 / 1e6,
            s1.supernodes,
            s1.flops / 1e9,
            s1.root_cols,
            s1.max_cols,
            s1.nnz_l_exact,
            s1.flops_exact / 1e9,
        );
        if !timed || custom.is_some() {
            continue;
        }
        let mut reference = None;
        let one = FaerOptions {
            threads: 1,
            ..options
        };
        let par = FaerOptions { threads, ..options };
        let (f1, v1) = variant(&format!("1t {spec}"), one, matrix, rhs, &mut reference);
        let (fnt, vnt) = variant(
            &format!("{threads}t {spec}"),
            par,
            matrix,
            rhs,
            &mut reference,
        );
        println!(
            "[ordt] {spec:<44} 1t fac {f1:8.2} solve {v1:7.2} ms | {threads}t fac {fnt:8.2} solve {vnt:7.2} ms"
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let [_, path, threads, flag, specs @ ..] = args.as_slice()
        && flag == "--ordering"
    {
        let (matrix, rhs) = read(path);
        let threads = threads.parse::<usize>().expect("threads");
        println!(
            "system n {} nnz {} threads {threads}",
            matrix.pattern.n,
            matrix.pattern.nnz()
        );
        ordering_sweep(&matrix, &rhs, threads, specs);
        return;
    }
    let (path, threads, tile_ic_only) = match args.as_slice() {
        [_, path, threads] => (
            path.as_str(),
            threads.parse::<usize>().expect("threads"),
            false,
        ),
        [_, path, threads, flag] if flag == "--tile-ic" => (
            path.as_str(),
            threads.parse::<usize>().expect("threads"),
            true,
        ),
        [_, path, threads, flag] if flag == "--w4" || flag == "--w4c" => {
            let (matrix, rhs) = read(path);
            let threads = threads.parse::<usize>().expect("threads");
            println!(
                "system n {} nnz {} threads {threads}",
                matrix.pattern.n,
                matrix.pattern.nnz()
            );
            if flag == "--w4" {
                w4(&matrix, &rhs, threads);
            } else {
                w4_chunked(&matrix, &rhs, threads);
            }
            return;
        }
        _ => {
            eprintln!("usage: spd_bench <dump> <threads> [--tile-ic|--w4|--w4c]");
            std::process::exit(2);
        }
    };
    let (matrix, rhs) = read(path);
    println!(
        "system n {} nnz {} threads {threads} subnormal A {} rhs {}",
        matrix.pattern.n,
        matrix.pattern.nnz(),
        subnormals(&matrix.values),
        subnormals(&rhs)
    );
    if tile_ic_only {
        let base_par = FaerOptions {
            threads,
            top_parallel: true,
            flush_subnormals: true,
            zero_prune: false,
            block_sparse: false,
            par_top_solve: false,
            comp_split: CompSplitMode::Off,
            ..FaerOptions::default()
        };
        let mut reference = None;
        let r = &mut reference;
        variant("Nt base (96bfd42)", base_par, &matrix, &rhs, r);
        let zp = FaerOptions {
            zero_prune: true,
            par_top_solve: true,
            ..base_par
        };
        variant("Nt zp+par_top", zp, &matrix, &rhs, r);
        let bsp = FaerOptions {
            zero_prune: true,
            block_sparse: true,
            par_top_solve: true,
            ..base_par
        };
        variant("Nt block_sparse+pt", bsp, &matrix, &rhs, r);
        for (delta, tol) in [
            (1e-10, 1e-10),
            (1e-8, 1e-10),
            (1e-6, 1e-8),
            (1e-5, 1e-7),
            (1e-4, 1e-6),
            (1e-3, 1e-8),
            (1e-2, 1e-8),
            (0.05, 1e-10),
            (0.05, 1e-8),
            (0.10, 1e-10),
            (0.10, 1e-8),
        ] {
            let ic = FaerOptions {
                zero_prune: true,
                block_sparse: true,
                par_top_solve: true,
                tile_ic_delta: delta,
                tile_ic_tol: tol,
                ..base_par
            };
            variant(
                &format!("Nt ic d={delta:.0e} t={tol:.0e}"),
                ic,
                &matrix,
                &rhs,
                r,
            );
        }
        return;
    }
    // The 1-thread default, with the top supernodes' threading and the subnormal flush off
    // unless a variant asks.
    let base = FaerOptions {
        top_parallel: false,
        flush_subnormals: false,
        zero_prune: false,
        block_sparse: false,
        par_top_solve: false,
        comp_split: CompSplitMode::Off,
        ..FaerOptions::default()
    };
    let par = FaerOptions { threads, ..base };
    let mut reference = None;
    let r = &mut reference;
    variant("1t default", base, &matrix, &rhs, r);
    let dense = FaerOptions {
        fast_1rhs_solve: false,
        ..base
    };
    variant("1t faer-solve small=0", dense, &matrix, &rhs, r);
    let small = FaerOptions {
        small_rhs: true,
        ..base
    };
    variant("1t faer-solve small=1", small, &matrix, &rhs, r);
    let subtree = FaerOptions {
        subtree: false,
        ..par
    };
    variant("Nt faer-rayon", subtree, &matrix, &rhs, r);
    for t in [2, 4, threads] {
        let o = FaerOptions { threads: t, ..base };
        variant(&format!("{t}t subtree"), o, &matrix, &rhs, r);
    }
    for t in [2, 4] {
        let o = FaerOptions {
            threads: t,
            top_parallel: true,
            ..base
        };
        variant(&format!("{t}t subtree+top-par"), o, &matrix, &rhs, r);
    }
    let top = FaerOptions {
        top_parallel: true,
        ..par
    };
    variant("Nt subtree+top-par", top, &matrix, &rhs, r);
    // Subnormal arithmetic is slow: the same runs with flush-to-zero.
    let flush = FaerOptions {
        flush_subnormals: true,
        ..base
    };
    variant("1t flush-to-zero", flush, &matrix, &rhs, r);
    let flush_top = FaerOptions {
        flush_subnormals: true,
        ..top
    };
    variant("Nt top-par flush", flush_top, &matrix, &rhs, r);
    // The same parallel setup with another ordering, relaxation or factorization kind.
    let amd_top = FaerOptions {
        ordering: Ordering::Amd,
        ..top
    };
    variant("Nt subtree+top amd", amd_top, &matrix, &rhs, r);
    let relax_top = FaerOptions {
        tuned_relax: false,
        ..top
    };
    variant("Nt subtree+top relax", relax_top, &matrix, &rhs, r);
    let forced_top = FaerOptions {
        supernodal: Supernodal::Supernodal,
        ..top
    };
    variant("Nt subtree+top forced", forced_top, &matrix, &rhs, r);
    let forced_amd_top = FaerOptions {
        supernodal: Supernodal::Supernodal,
        ..amd_top
    };
    variant("Nt top forced amd", forced_amd_top, &matrix, &rhs, r);
    let amd = FaerOptions {
        ordering: Ordering::Amd,
        ..base
    };
    variant("1t ordering=amd", amd, &matrix, &rhs, r);
    let relax = FaerOptions {
        tuned_relax: false,
        ..base
    };
    variant("1t relax=faer", relax, &matrix, &rhs, r);
    let ratio = FaerOptions {
        supernodal: Supernodal::Supernodal,
        ..base
    };
    variant("1t supernodal=forced", ratio, &matrix, &rhs, r);
    let simplicial = FaerOptions {
        supernodal: Supernodal::Simplicial,
        ..base
    };
    variant("1t simplicial", simplicial, &matrix, &rhs, r);
}
