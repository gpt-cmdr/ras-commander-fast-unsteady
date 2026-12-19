//! Bounded-Kron-32 sliver-condensation kill-test and CUDA-graph ablation (opt-in research bench).
//!
//! Loads one captured diffusion-wave system `A x = b` (an SDD M-matrix `A = D + T`: storage `D`
//! plus a graph Laplacian `T`) and measures, with the GPU AGMG plugin:
//!
//! * the full system with the preconditioner CUDA graph on (the default) and off, the
//!   launch-overhead ablation of the captured V/K-cycle;
//! * for each `(tau, dmax)`: an exact Schur-complement (Kron) elimination of the isolated sliver
//!   cells, those with Fourier number `Fo_i = T_ii / D_i > tau` and at most `dmax` neighbours,
//!   grown into clusters of at most `cap` cells whose remaining candidate neighbours are kept
//!   (separators), so the eliminated block is block diagonal with blocks of at most `cap`;
//!   the condensed system `S_F x_F = b_F - A_FS A_SS^-1 b_S` is solved on the GPU and the sliver
//!   values recovered by back-substitution `x_S = A_SS^-1 (b_S - A_SF x_F)`.
//!
//! Every solve starts from zero on a fresh handle (cold: hierarchy build plus solve), then
//! repeats on the same handle with the right-hand side negated (warm: the per-Newton-iteration
//! cost, where the previous solution cannot seed the new one). The condensed run reports the
//! true relative residual of the full system and `max |x_kron - x_full|`. The condensation is a
//! single-thread host pass here; its time is an upper bound for a device pass and is reported
//! separately, since the values, and so the condensation, change every Newton iteration.
//!
//! usage: `kron_sliver_bench <system> [taus] [dmaxes] [cap] [tol] [max_iters] [warm_repeats]`,
//! e.g. `kron_sliver_bench mesh.spd 1e2,1e3,1e4 4,6 32 1e-9 200 3`. A file that starts with
//! `KT0B` is the C ABI test system (full CSR); anything else is the `FAST_UNSTEADY_SPD_DUMP`
//! layout (u64 n, nnz, upper row_ptr, col_idx; f64 values, rhs). Environment:
//! `FAST_UNSTEADY_GPU_AMG_LIB` (plugin path).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use fast_unsteady_gpu_dw_cuda::{AgmgLibrary, CudaSolveConfig, CudaSolveInfo};
use std::time::Instant;

/// One linear system in upper-triangle CSR form (diagonal first in every row, columns rising).
struct System {
    name: String,
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    rhs: Vec<f64>,
}

fn read_i32(bytes: &[u8], at: &mut usize) -> i32 {
    let v = i32::from_le_bytes(bytes[*at..*at + 4].try_into().expect("4 bytes"));
    *at += 4;
    v
}

fn read_f64(bytes: &[u8], at: &mut usize) -> f64 {
    let v = f64::from_le_bytes(bytes[*at..*at + 8].try_into().expect("8 bytes"));
    *at += 8;
    v
}

/// Upper CSR from `(row, col, value)` triplets with `row <= col`: sorted, duplicates summed.
fn upper_from_triplets(
    n: usize,
    mut t: Vec<(u32, u32, f64)>,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    t.sort_unstable_by_key(|&(r, c, _)| (r, c));
    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::with_capacity(t.len());
    let mut values: Vec<f64> = Vec::with_capacity(t.len());
    let mut last: Option<(u32, u32)> = None;
    for (r, c, v) in t {
        if last == Some((r, c)) {
            *values.last_mut().expect("merged entry") += v;
            continue;
        }
        last = Some((r, c));
        row_ptr[r as usize + 1] += 1;
        col_idx.push(c as usize);
        values.push(v);
    }
    for i in 0..n {
        row_ptr[i + 1] += row_ptr[i];
    }
    (row_ptr, col_idx, values)
}

impl System {
    fn load(path: &str) -> Self {
        let bytes = std::fs::read(path).expect("system file");
        let name = std::path::Path::new(path)
            .file_name()
            .map_or("system".into(), |f| f.to_string_lossy().into_owned());
        if bytes.starts_with(b"KT0B") {
            Self::from_kt0b(name, &bytes)
        } else {
            Self::from_spd(name, &bytes)
        }
    }

    fn from_kt0b(name: String, bytes: &[u8]) -> Self {
        let mut at = 4;
        let n = read_i32(bytes, &mut at) as usize;
        let nnz = read_i32(bytes, &mut at) as usize;
        let rp: Vec<usize> = (0..=n).map(|_| read_i32(bytes, &mut at) as usize).collect();
        let ci: Vec<usize> = (0..nnz)
            .map(|_| read_i32(bytes, &mut at) as usize)
            .collect();
        let val: Vec<f64> = (0..nnz).map(|_| read_f64(bytes, &mut at)).collect();
        let rhs: Vec<f64> = (0..n).map(|_| read_f64(bytes, &mut at)).collect();
        let mut t = Vec::with_capacity(nnz / 2 + n);
        for i in 0..n {
            for e in rp[i]..rp[i + 1] {
                if ci[e] >= i {
                    t.push((i as u32, ci[e] as u32, val[e]));
                }
            }
        }
        let (row_ptr, col_idx, values) = upper_from_triplets(n, t);
        Self {
            name,
            n,
            row_ptr,
            col_idx,
            values,
            rhs,
        }
    }

    fn from_spd(name: String, bytes: &[u8]) -> Self {
        let words: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let (n, nnz) = (words[0] as usize, words[1] as usize);
        let mut at = 2;
        let rp: Vec<usize> = words[at..at + n + 1].iter().map(|&w| w as usize).collect();
        at += n + 1;
        let ci: Vec<usize> = words[at..at + nnz].iter().map(|&w| w as usize).collect();
        at += nnz;
        let val: Vec<f64> = words[at..at + nnz]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        at += nnz;
        assert!(words.len() >= at + n, "the dump has no right-hand side");
        let rhs = words[at..at + n]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        let mut t = Vec::with_capacity(nnz);
        for i in 0..n {
            for e in rp[i]..rp[i + 1] {
                assert!(ci[e] >= i, "the dump must be an upper-triangle CSR");
                t.push((i as u32, ci[e] as u32, val[e]));
            }
        }
        let (row_ptr, col_idx, values) = upper_from_triplets(n, t);
        Self {
            name,
            n,
            row_ptr,
            col_idx,
            values,
            rhs,
        }
    }

    /// `y = A x` with the symmetric matrix stored as its upper triangle.
    fn spmv(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for i in 0..self.n {
            for e in self.row_ptr[i]..self.row_ptr[i + 1] {
                let (j, v) = (self.col_idx[e], self.values[e]);
                y[i] += v * x[j];
                if j != i {
                    y[j] += v * x[i];
                }
            }
        }
        y
    }

    fn rel_residual(&self, x: &[f64], b: &[f64]) -> f64 {
        let ax = self.spmv(x);
        let r2: f64 = ax.iter().zip(b).map(|(a, b)| (b - a) * (b - a)).sum();
        let b2: f64 = b.iter().map(|v| v * v).sum();
        (r2 / b2.max(f64::MIN_POSITIVE)).sqrt()
    }
}

/// The full symmetric neighbour lists with the coupling values `a_ij` (negative), and the
/// diagonal.
struct Adjacency {
    start: Vec<usize>,
    nbr: Vec<u32>,
    w: Vec<f64>,
    diag: Vec<f64>,
}

impl Adjacency {
    fn new(s: &System) -> Self {
        let mut deg = vec![0usize; s.n + 1];
        let mut diag = vec![0.0; s.n];
        for i in 0..s.n {
            for e in s.row_ptr[i]..s.row_ptr[i + 1] {
                let j = s.col_idx[e];
                if j == i {
                    diag[i] = s.values[e];
                } else {
                    deg[i + 1] += 1;
                    deg[j + 1] += 1;
                }
            }
        }
        for i in 0..s.n {
            deg[i + 1] += deg[i];
        }
        let start = deg.clone();
        let mut fill = deg;
        let mut nbr = vec![0u32; start[s.n]];
        let mut w = vec![0.0; start[s.n]];
        for i in 0..s.n {
            for e in s.row_ptr[i]..s.row_ptr[i + 1] {
                let j = s.col_idx[e];
                if j != i {
                    nbr[fill[i]] = j as u32;
                    w[fill[i]] = s.values[e];
                    fill[i] += 1;
                    nbr[fill[j]] = i as u32;
                    w[fill[j]] = s.values[e];
                    fill[j] += 1;
                }
            }
        }
        Self {
            start,
            nbr,
            w,
            diag,
        }
    }

    fn degree(&self, i: usize) -> usize {
        self.start[i + 1] - self.start[i]
    }

    /// `Fo_i = T_ii / D_i`: off-diagonal weight over the row sum (infinite on a zero-storage row).
    fn fourier(&self, i: usize) -> f64 {
        let t: f64 = self.w[self.start[i]..self.start[i + 1]]
            .iter()
            .map(|v| v.abs())
            .sum();
        let d = self.diag[i] - t;
        if d > 0.0 { t / d } else { f64::INFINITY }
    }
}

/// In-place dense Cholesky `A = L L^T` (row-major, lower triangle kept). False if not SPD.
fn cholesky(a: &mut [f64], m: usize) -> bool {
    for j in 0..m {
        let mut d = a[j * m + j];
        for k in 0..j {
            d -= a[j * m + k] * a[j * m + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * m + j] = d;
        for i in j + 1..m {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= a[i * m + k] * a[j * m + k];
            }
            a[i * m + j] = s / d;
        }
    }
    true
}

fn cholesky_solve(l: &[f64], m: usize, x: &mut [f64]) {
    for i in 0..m {
        let mut s = x[i];
        for k in 0..i {
            s -= l[i * m + k] * x[k];
        }
        x[i] = s / l[i * m + i];
    }
    for i in (0..m).rev() {
        let mut s = x[i];
        for k in i + 1..m {
            s -= l[k * m + i] * x[k];
        }
        x[i] = s / l[i * m + i];
    }
}

/// One eliminated cluster: its cells, its kept (F) neighbours, the Cholesky factor of `A_KK`
/// and the coupling block `A_KB` (row-major, `members x boundary`).
struct Cluster {
    members: Vec<u32>,
    boundary: Vec<u32>,
    chol: Vec<f64>,
    akb: Vec<f64>,
}

struct Condensed {
    keep: Vec<u32>,
    clusters: Vec<Cluster>,
    system: System,
    candidates: usize,
    promoted: usize,
    eliminated: usize,
    fill: usize,
    size_hist: [usize; 5],
    build_ms: f64,
}

const OUTSIDE: u32 = u32::MAX;

fn condense(
    s: &System,
    adj: &Adjacency,
    fo: &[f64],
    tau: f64,
    dmax: usize,
    cap: usize,
) -> Condensed {
    let t0 = Instant::now();
    let n = s.n;
    // 0 = kept, 1 = candidate, 2 = eliminated, 3 = candidate kept as a separator.
    let mut state: Vec<u8> = (0..n)
        .map(|i| u8::from(fo[i] > tau && adj.degree(i) <= dmax))
        .collect();
    let candidates = state.iter().filter(|&&v| v == 1).count();
    let mut cluster_of = vec![OUTSIDE; n];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    for seed in 0..n {
        if state[seed] != 1 {
            continue;
        }
        let id = groups.len() as u32;
        let mut members = vec![seed as u32];
        state[seed] = 2;
        cluster_of[seed] = id;
        let mut head = 0;
        while head < members.len() && members.len() < cap {
            let u = members[head] as usize;
            head += 1;
            for e in adj.start[u]..adj.start[u + 1] {
                let v = adj.nbr[e] as usize;
                if state[v] == 1 && members.len() < cap {
                    state[v] = 2;
                    cluster_of[v] = id;
                    members.push(v as u32);
                }
            }
        }
        // Any candidate still touching the closed cluster becomes a kept separator.
        for &u in &members {
            let u = u as usize;
            for e in adj.start[u]..adj.start[u + 1] {
                let v = adj.nbr[e] as usize;
                if state[v] == 1 {
                    state[v] = 3;
                }
            }
        }
        groups.push(members);
    }
    let promoted = state.iter().filter(|&&v| v == 3).count();
    let eliminated = state.iter().filter(|&&v| v == 2).count();
    let mut new_index = vec![OUTSIDE; n];
    let mut keep = Vec::with_capacity(n - eliminated);
    for i in 0..n {
        if state[i] != 2 {
            new_index[i] = keep.len() as u32;
            keep.push(i as u32);
        }
    }
    let nf = keep.len();
    let mut rhs_f: Vec<f64> = keep.iter().map(|&i| s.rhs[i as usize]).collect();
    let mut t: Vec<(u32, u32, f64)> = Vec::with_capacity(s.values.len());
    for i in 0..n {
        if state[i] == 2 {
            continue;
        }
        for e in s.row_ptr[i]..s.row_ptr[i + 1] {
            let j = s.col_idx[e];
            if state[j] != 2 {
                t.push((new_index[i], new_index[j], s.values[e]));
            }
        }
    }
    let base_entries = t.len();
    let mut size_hist = [0usize; 5];
    let mut clusters = Vec::with_capacity(groups.len());
    let mut local = vec![OUTSIDE; n];
    for (id, members) in groups.into_iter().enumerate() {
        let m = members.len();
        size_hist[match m {
            1 => 0,
            2..=4 => 1,
            5..=8 => 2,
            9..=16 => 3,
            _ => 4,
        }] += 1;
        for (k, &u) in members.iter().enumerate() {
            local[u as usize] = k as u32;
        }
        let mut boundary: Vec<u32> = Vec::new();
        for &u in &members {
            let u = u as usize;
            for e in adj.start[u]..adj.start[u + 1] {
                let v = adj.nbr[e];
                if cluster_of[v as usize] != id as u32 {
                    boundary.push(v);
                }
            }
        }
        boundary.sort_unstable();
        boundary.dedup();
        let p = boundary.len();
        let mut akk = vec![0.0; m * m];
        let mut akb = vec![0.0; m * p];
        for (k, &u) in members.iter().enumerate() {
            let u = u as usize;
            akk[k * m + k] = adj.diag[u];
            for e in adj.start[u]..adj.start[u + 1] {
                let v = adj.nbr[e] as usize;
                if cluster_of[v] == id as u32 {
                    akk[k * m + local[v] as usize] = adj.w[e];
                } else {
                    let b = boundary.binary_search(&(v as u32)).expect("boundary cell");
                    akb[k * p + b] += adj.w[e];
                }
            }
        }
        assert!(cholesky(&mut akk, m), "an eliminated block is not SPD");
        // W = A_KK^-1 A_KB, column by column; S_BB -= A_KB^T W; b_B -= A_KB^T A_KK^-1 b_K.
        let mut wcol = vec![0.0; m];
        let mut wmat = vec![0.0; m * p];
        for c in 0..p {
            for k in 0..m {
                wcol[k] = akb[k * p + c];
            }
            cholesky_solve(&akk, m, &mut wcol);
            for k in 0..m {
                wmat[k * p + c] = wcol[k];
            }
        }
        let mut y: Vec<f64> = members.iter().map(|&u| s.rhs[u as usize]).collect();
        cholesky_solve(&akk, m, &mut y);
        for a in 0..p {
            let fa = new_index[boundary[a] as usize];
            let mut rb = 0.0;
            for k in 0..m {
                rb += akb[k * p + a] * y[k];
            }
            rhs_f[fa as usize] -= rb;
            for c in a..p {
                let fc = new_index[boundary[c] as usize];
                let mut sc = 0.0;
                for k in 0..m {
                    sc += akb[k * p + a] * wmat[k * p + c];
                }
                let (r, cc) = if fa <= fc { (fa, fc) } else { (fc, fa) };
                t.push((r, cc, -sc));
            }
        }
        for &u in &members {
            local[u as usize] = OUTSIDE;
        }
        clusters.push(Cluster {
            members,
            boundary,
            chol: akk,
            akb,
        });
    }
    let (row_ptr, col_idx, values) = upper_from_triplets(nf, t);
    // The kept couplings are distinct entries, so every merged entry past them is fill-in.
    let fill = col_idx.len().saturating_sub(base_entries);
    Condensed {
        keep,
        clusters,
        system: System {
            name: format!("{}-kron", s.name),
            n: nf,
            row_ptr,
            col_idx,
            values,
            rhs: rhs_f,
        },
        candidates,
        promoted,
        eliminated,
        fill,
        size_hist,
        build_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

/// `x` on the full mesh from the condensed solution `x_f`.
fn back_substitute(s: &System, c: &Condensed, x_f: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; s.n];
    for (k, &i) in c.keep.iter().enumerate() {
        x[i as usize] = x_f[k];
    }
    for cl in &c.clusters {
        let (m, p) = (cl.members.len(), cl.boundary.len());
        let mut r: Vec<f64> = cl.members.iter().map(|&u| s.rhs[u as usize]).collect();
        for k in 0..m {
            for b in 0..p {
                r[k] -= cl.akb[k * p + b] * x[cl.boundary[b] as usize];
            }
        }
        cholesky_solve(&cl.chol, m, &mut r);
        for (k, &u) in cl.members.iter().enumerate() {
            x[u as usize] = r[k];
        }
    }
    x
}

struct Run {
    x: Vec<f64>,
    cold: CudaSolveInfo,
    cold_ms: f64,
    warm: CudaSolveInfo,
    warm_ms: f64,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Cold solve on a fresh handle, then `repeats` warm solves with the sign of `b` alternating.
fn gpu_run(lib: &'static AgmgLibrary, cfg: &CudaSolveConfig, s: &System, repeats: usize) -> Run {
    let rp: Vec<i32> = s.row_ptr.iter().map(|&v| v as i32).collect();
    let ci: Vec<i32> = s.col_idx.iter().map(|&v| v as i32).collect();
    let mut h = lib.create(cfg).expect("create GPU handle");
    let t0 = Instant::now();
    h.analyze(s.n as i32, &rp, &ci).expect("analyze");
    let mut x = vec![0.0; s.n];
    let cold = h
        .factor_solve(&s.values, &s.rhs, &mut x)
        .expect("cold solve");
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut warm = cold;
    let mut times = Vec::with_capacity(repeats);
    let neg: Vec<f64> = s.rhs.iter().map(|v| -v).collect();
    for r in 0..repeats.max(1) {
        let b = if r % 2 == 0 { &neg } else { &s.rhs };
        let mut xr = vec![0.0; s.n];
        let t = Instant::now();
        warm = h.factor_solve(&s.values, b, &mut xr).expect("warm solve");
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Run {
        x,
        cold,
        cold_ms,
        warm,
        warm_ms: median(times),
    }
}

fn list<T: std::str::FromStr>(arg: Option<&String>, default: &str) -> Vec<T> {
    arg.map_or(default, String::as_str)
        .split(',')
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{v} is not a valid list value"))
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!(
            "usage: kron_sliver_bench <system> [taus] [dmaxes] [cap] [tol] [max_iters] [warm_repeats]"
        );
        std::process::exit(2);
    };
    let taus: Vec<f64> = list(args.get(1), "1e2,1e3,1e4");
    let dmaxes: Vec<usize> = list(args.get(2), "4,6");
    let cap: usize = args.get(3).map_or(32, |v| v.parse().expect("cap"));
    let tol: f64 = args.get(4).map_or(1e-9, |v| v.parse().expect("tol"));
    let max_iters: i32 = args.get(5).map_or(200, |v| v.parse().expect("max_iters"));
    let repeats: usize = args.get(6).map_or(3, |v| v.parse().expect("warm_repeats"));

    let lib = AgmgLibrary::global().expect("GPU AGMG plugin");
    let t0 = Instant::now();
    let s = System::load(path);
    let adj = Adjacency::new(&s);
    let fo: Vec<f64> = (0..s.n).map(|i| adj.fourier(i)).collect();
    println!(
        "system name={} n={} upper_nnz={} load_ms={:.0}",
        s.name,
        s.n,
        s.col_idx.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let over = |t: f64| fo.iter().filter(|&&f| f > t).count();
    let mut deg_hist = [0usize; 9];
    for i in 0..s.n {
        if fo[i] > 1e3 {
            deg_hist[adj.degree(i).min(8)] += 1;
        }
    }
    println!(
        "fourier n_gt_1e1={} n_gt_1e2={} n_gt_1e3={} n_gt_1e4={} n_inf={} deg_hist_fo_gt_1e3={:?}",
        over(1e1),
        over(1e2),
        over(1e3),
        over(1e4),
        fo.iter().filter(|f| f.is_infinite()).count(),
        deg_hist
    );

    let base = CudaSolveConfig {
        tol,
        max_iters,
        ..CudaSolveConfig::default()
    };
    let mut full = None;
    for graph in [1, 0] {
        let cfg = CudaSolveConfig {
            use_cuda_graph: graph,
            ..base
        };
        let r = gpu_run(lib, &cfg, &s, repeats);
        println!(
            "full graph={graph} levels={} oc={:.3} cold_ms={:.1} cold_iters={} cold_setup_ms={:.1} \
             warm_ms={:.2} warm_iters={} warm_setup_ms={:.2} warm_solve_ms={:.2} relres={:.3e} conv={}",
            r.cold.num_levels,
            r.cold.operator_complexity,
            r.cold_ms,
            r.cold.iters,
            r.cold.setup_ms,
            r.warm_ms,
            r.warm.iters,
            r.warm.setup_ms,
            r.warm.solve_ms,
            s.rel_residual(&r.x, &s.rhs),
            r.warm.converged
        );
        if graph == 1 {
            full = Some(r);
        }
    }
    let full = full.expect("graph-on run");

    for &tau in &taus {
        for &dmax in &dmaxes {
            let c = condense(&s, &adj, &fo, tau, dmax, cap);
            let r = gpu_run(lib, &base, &c.system, repeats);
            let tb = Instant::now();
            let x = back_substitute(&s, &c, &r.x);
            let backsub_ms = tb.elapsed().as_secs_f64() * 1e3;
            let dx = x
                .iter()
                .zip(&full.x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let per_iter = r.warm_ms + c.build_ms + backsub_ms;
            println!(
                "kron tau={tau:e} dmax={dmax} cap={cap} candidates={} eliminated={} ({:.3}%) \
                 clusters={} size_hist[1,2-4,5-8,9-16,17+]={:?} separators={} n_f={} nnz_f={} \
                 fill={} build_ms={:.1} backsub_ms={:.1} levels={} cold_ms={:.1} cold_iters={} \
                 warm_ms={:.2} warm_iters={} relres_full={:.3e} dx_inf={:.3e} \
                 solve_speedup={:.3} per_iter_speedup={:.3}",
                c.candidates,
                c.eliminated,
                100.0 * c.eliminated as f64 / s.n as f64,
                c.clusters.len(),
                c.size_hist,
                c.promoted,
                c.system.n,
                c.system.col_idx.len(),
                c.fill,
                c.build_ms,
                backsub_ms,
                r.cold.num_levels,
                r.cold_ms,
                r.cold.iters,
                r.warm_ms,
                r.warm.iters,
                s.rel_residual(&x, &s.rhs),
                dx,
                full.warm_ms / r.warm_ms,
                full.warm_ms / per_iter
            );
        }
    }
}
