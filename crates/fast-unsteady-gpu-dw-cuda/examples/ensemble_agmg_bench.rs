//! GPU multi-storm `Ensemble-AGMG-B` benchmark.
//!
//! Eight storms on one mesh: storm 7 is the captured system itself (the wettest, "500-year"
//! envelope storm), storms 1..=6 a Loewner-monotone return-period chain below it (storm `s`
//! scales every storage and conductance by `R^-((1 - t_s) u)`, `t_s = (s - 1) / 6`, `u` in
//! `[0.25, 1]` per entry), and storm 0 an 80 %-dry storm (dry cell blocks keep 2 % storage and
//! lose every coupling between two dry cells; wet cells scale like storm 1). Every storm is
//! solved to a true relative residual of `1e-12` three ways, all eight storms each time:
//!
//! * `B=1`: one storm at a time, each with its own hierarchy (the single-storm baseline);
//! * `B=4`: two batches of four storms, each batch on one shared envelope hierarchy;
//! * `B=8`: one batch of eight storms on one shared envelope hierarchy;
//!
//! in the interleaved (`il`, `[nnz][B]`) and blocked (`bl`, `[B][nnz]`) device layouts. Each
//! batched solution is also compared bitwise with `B=1` solves on the same envelope hierarchy,
//! and with the own-hierarchy `B=1` solutions. Times are the median of `repeats` solves after
//! one warm-up solve; the hierarchy stays frozen across them as it does across time steps.
//!
//! usage: `ensemble_agmg_bench (dump <file> | synthetic <cells> | selftest) [ratios] [batches]
//! [layouts] [repeats]`, e.g. `ensemble_agmg_bench dump mesh.spd 2,10,100 1,4,8 il,bl 3`.
//! Environment: `FAST_UNSTEADY_GPU_AMG_LIB` (plugin path), `ENS_GRAPH=0` (no CUDA graphs),
//! `ENS_COARSEST`, `ENS_MAX_ITERS`.

#![allow(clippy::needless_range_loop)]

use fast_unsteady_gpu_dw_cuda::{
    AgmgLibrary, CudaEnsConfig, CudaEnsSolveInfo, EnsLayout, EnsembleSolver,
};
use std::time::Instant;

const STORMS: usize = 8;
const TOL: f64 = 1e-12;
const SEED: u64 = 0x5EED_2026;

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A deterministic uniform number in `[0, 1)` per `(seed, a, b)`.
fn unit(seed: u64, a: u64, b: u64) -> f64 {
    (mix(seed ^ mix(a.wrapping_mul(0x0001_0000_0001) ^ mix(b))) >> 11) as f64 / (1u64 << 53) as f64
}

/// The storm-independent system: upper CSR pattern, storage per row, conductance per stored
/// coupling (zero on the diagonal) and, for a dump, the captured right-hand side.
struct Base {
    name: String,
    n: usize,
    row_ptr: Vec<i32>,
    col_idx: Vec<i32>,
    diag: Vec<usize>,
    storage: Vec<f64>,
    conductance: Vec<f64>,
    rhs: Option<Vec<f64>>,
}

impl Base {
    fn new(
        name: String,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: &[f64],
        rhs: Option<Vec<f64>>,
    ) -> Self {
        let n = row_ptr.len() - 1;
        let nnz = col_idx.len();
        let mut diag = vec![usize::MAX; n];
        let mut conductance = vec![0.0; nnz];
        let mut sums = vec![0.0; n];
        let mut diag_value = vec![0.0; n];
        for i in 0..n {
            for e in row_ptr[i]..row_ptr[i + 1] {
                let j = col_idx[e];
                assert!(j >= i && j < n, "the dump must be an upper-triangle CSR");
                if j == i {
                    diag[i] = e;
                    diag_value[i] = values[e];
                } else {
                    let w = (-values[e]).max(0.0);
                    conductance[e] = w;
                    sums[i] += w;
                    sums[j] += w;
                }
            }
        }
        assert!(
            diag.iter().all(|&d| d != usize::MAX),
            "a row without diagonal"
        );
        let storage = diag_value
            .iter()
            .zip(&sums)
            .map(|(&d, &s)| (d - s).max(1e-9 * d))
            .collect();
        Self {
            name,
            n,
            row_ptr: row_ptr.iter().map(|&v| v as i32).collect(),
            col_idx: col_idx.iter().map(|&v| v as i32).collect(),
            diag,
            storage,
            conductance,
            rhs,
        }
    }

    /// `FAST_UNSTEADY_SPD_DUMP` layout: u64 n, nnz, row_ptr, col_idx; f64 values, rhs.
    fn from_dump(path: &str) -> Self {
        let bytes = std::fs::read(path).expect("dump file");
        let words: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let (n, nnz) = (words[0] as usize, words[1] as usize);
        let mut at = 2;
        let row_ptr: Vec<usize> = words[at..at + n + 1].iter().map(|&w| w as usize).collect();
        at += n + 1;
        let col_idx: Vec<usize> = words[at..at + nnz].iter().map(|&w| w as usize).collect();
        at += nnz;
        let values: Vec<f64> = words[at..at + nnz]
            .iter()
            .map(|&w| f64::from_bits(w))
            .collect();
        at += nnz;
        let rhs = (words.len() >= at + n).then(|| {
            words[at..at + n]
                .iter()
                .map(|&w| f64::from_bits(w))
                .collect()
        });
        let name = std::path::Path::new(path)
            .file_name()
            .map_or("dump".into(), |f| f.to_string_lossy().into_owned());
        Self::new(format!("dump-{name}"), row_ptr, col_idx, &values, rhs)
    }

    /// A subgrid diffusion-wave grid: sinuous incised channel, ponds, dry upland with a 2 %
    /// storage floor, 1 % sliver cells, a quarter of the cells with a diagonal face.
    fn synthetic(cells: usize) -> Self {
        let nx = ((cells as f64 * 1.6).sqrt().round() as usize).max(2);
        let ny = cells.div_ceil(nx).max(2);
        let n = nx * ny;
        let weight = 15.0 * 150.0;
        let depth: Vec<f64> = (0..n)
            .map(|i| {
                let (fx, fy) = ((i % nx) as f64 / nx as f64, (i / nx) as f64 / ny as f64);
                let centre = 0.5 + 0.22 * (std::f64::consts::TAU * 1.5 * fx).sin();
                let channel = 9.0 * (-((fy - centre) / 0.06).powi(2)).exp();
                let ponds = 1.6 * (37.0 * fx).sin() * (23.0 * fy).sin();
                (channel + ponds - 0.9 + 0.4 * (unit(SEED, i as u64, 1) - 0.5)).max(0.0)
            })
            .collect();
        let face = |i: usize, j: usize, length: f64| {
            if depth[i] > 0.0 || depth[j] > 0.0 {
                weight * length * (0.5 * (depth[i] + depth[j])).powf(5.0 / 3.0)
            } else {
                0.0
            }
        };
        let mut row_ptr = vec![0usize];
        let mut col_idx = Vec::with_capacity(n * 4);
        let mut w = Vec::with_capacity(n * 4);
        for i in 0..n {
            let (x, y) = (i % nx, i / nx);
            col_idx.push(i);
            w.push(0.0);
            if x + 1 < nx {
                col_idx.push(i + 1);
                w.push(face(i, i + 1, 1.0));
            }
            if y + 1 < ny {
                col_idx.push(i + nx);
                w.push(face(i, i + nx, 1.0));
            }
            if x + 1 < nx && y + 1 < ny && unit(SEED, i as u64, 4) < 0.25 {
                col_idx.push(i + nx + 1);
                w.push(face(i, i + nx + 1, 0.5));
            }
            row_ptr.push(col_idx.len());
        }
        let mut values: Vec<f64> = w.iter().map(|v| -v).collect();
        let mut sums = vec![0.0; n];
        for i in 0..n {
            for e in row_ptr[i]..row_ptr[i + 1] {
                if col_idx[e] != i {
                    sums[i] += w[e];
                    sums[col_idx[e]] += w[e];
                }
            }
        }
        for i in 0..n {
            let mut area = 1.0e4 * (0.7 + 0.6 * unit(SEED, i as u64, 2));
            if unit(SEED, i as u64, 3) < 0.01 {
                area *= 0.01;
            }
            let wetted = if depth[i] > 0.0 {
                0.15 + 0.85 * (depth[i] / 2.0).min(1.0)
            } else {
                0.02
            };
            values[row_ptr[i]] = area * wetted + sums[i];
        }
        Self::new(
            format!("synthetic-{nx}x{ny}"),
            row_ptr,
            col_idx,
            &values,
            None,
        )
    }

    fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Upper CSR values of `D + T` for per-row storage `d` and per-entry conductance `w`.
    fn values(&self, d: &[f64], w: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = w.iter().map(|x| -x).collect();
        let mut sums = vec![0.0; self.n];
        for i in 0..self.n {
            for e in self.row_ptr[i] as usize..self.row_ptr[i + 1] as usize {
                let j = self.col_idx[e] as usize;
                if j != i {
                    sums[i] += w[e];
                    sums[j] += w[e];
                }
            }
        }
        for i in 0..self.n {
            v[self.diag[i]] = d[i] + sums[i];
        }
        v
    }

    /// `y = A x` for the upper CSR values `v`.
    fn product(&self, v: &[f64], x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for i in 0..self.n {
            let mut acc = 0.0;
            for e in self.row_ptr[i] as usize..self.row_ptr[i + 1] as usize {
                let j = self.col_idx[e] as usize;
                acc += v[e] * x[j];
                if j != i {
                    y[j] += v[e] * x[i];
                }
            }
            y[i] += acc;
        }
    }

    /// True relative residual `|b - A x| / |b|`.
    fn residual(&self, v: &[f64], x: &[f64], b: &[f64]) -> f64 {
        let mut ax = vec![0.0; self.n];
        self.product(v, x, &mut ax);
        let num: f64 = ax.iter().zip(b).map(|(a, c)| (c - a) * (c - a)).sum();
        let den: f64 = b.iter().map(|c| c * c).sum();
        (num / den).sqrt()
    }
}

/// The eight storms' upper values (storm-major), right-hand sides, and the dry storm's dry
/// cell fraction.
struct Ensemble {
    values: Vec<f64>,
    rhs: Vec<f64>,
    dry_fraction: f64,
}

fn ensemble(base: &Base, ratio: f64) -> Ensemble {
    let (n, nnz) = (base.n, base.nnz());
    let log_r = ratio.ln();
    let u_row = |i: usize| 0.25 + 0.75 * unit(SEED, i as u64, 10);
    let u_entry = |e: usize| 0.25 + 0.75 * unit(SEED, e as u64, 11);
    let dry: Vec<bool> = (0..n)
        .map(|i| unit(SEED, (i / 1024) as u64, 31) < 0.8)
        .collect();
    let mut values = Vec::with_capacity(STORMS * nnz);
    for s in 0..STORMS {
        let lift = if s == 0 {
            0.0
        } else {
            (s - 1) as f64 / (STORMS - 2) as f64
        };
        let factor = |u: f64| (-(1.0 - lift) * u * log_r).exp();
        let d: Vec<f64> = (0..n)
            .map(|i| {
                if s == 0 && dry[i] {
                    0.02 * base.storage[i]
                } else {
                    base.storage[i] * factor(u_row(i))
                }
            })
            .collect();
        let mut w: Vec<f64> = (0..nnz)
            .map(|e| base.conductance[e] * factor(u_entry(e)))
            .collect();
        if s == 0 {
            for i in 0..n {
                for e in base.row_ptr[i] as usize..base.row_ptr[i + 1] as usize {
                    if dry[i] && dry[base.col_idx[e] as usize] {
                        w[e] = 0.0;
                    }
                }
            }
        }
        values.extend(base.values(&d, &w));
    }
    let mut rhs = vec![0.0; STORMS * n];
    for s in 0..STORMS {
        let out = &mut rhs[s * n..(s + 1) * n];
        match &base.rhs {
            // The captured Newton residual, modulated per storm.
            Some(r) => {
                for i in 0..n {
                    out[i] = r[i] * (0.5 + unit(SEED, i as u64, 40 + s as u64));
                }
            }
            // The image of a smooth field with local detail.
            None => {
                let truth: Vec<f64> = (0..n)
                    .map(|i| {
                        (i as f64 * 1e-3 * (s as f64 + 1.0)).sin()
                            + 0.1 * (unit(SEED, i as u64, 20 + s as u64) - 0.5)
                    })
                    .collect();
                base.product(&values[s * nnz..(s + 1) * nnz], &truth, out);
            }
        }
    }
    let dry_fraction = dry.iter().filter(|&&d| d).count() as f64 / n as f64;
    Ensemble {
        values,
        rhs,
        dry_fraction,
    }
}

struct Settings {
    repeats: usize,
    graph: bool,
    coarsest: i32,
    max_iters: i32,
}

fn config(batch: usize, layout: EnsLayout, set: &Settings) -> CudaEnsConfig {
    CudaEnsConfig {
        tol: TOL,
        coarsest_max: set.coarsest,
        max_iters: set.max_iters,
        use_cuda_graph: i32::from(set.graph),
        ..CudaEnsConfig::new(batch, layout)
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One configuration's results over all eight storms.
#[derive(Default)]
struct Outcome {
    solve_ms: f64,
    gpu_ms: f64,
    update_ms: f64,
    setup_ms: f64,
    iters: Vec<i32>,
    rel_res: Vec<f64>,
    x: Vec<f64>,
    vram_bytes: u64,
    device_used: u64,
    levels: i32,
    coarsest: i32,
    oc: f64,
    kernels: i64,
    launches: i64,
    converged: bool,
}

/// Solve every storm of the ensemble in groups of `batch` (group `g` = storms
/// `g*batch..(g+1)*batch`), each group on the hierarchy of its own envelope. With `batch == 1`
/// this is the own-hierarchy single-storm baseline.
fn run_groups(
    lib: &AgmgLibrary,
    base: &Base,
    ens: &Ensemble,
    batch: usize,
    layout: EnsLayout,
    set: &Settings,
) -> Result<Outcome, String> {
    let (n, nnz) = (base.n, base.nnz());
    let mut solver =
        EnsembleSolver::new(lib, &config(batch, layout, set)).map_err(|e| format!("{e:?}"))?;
    let mut out = Outcome {
        x: vec![0.0; STORMS * n],
        converged: true,
        ..Outcome::default()
    };
    for g in 0..STORMS / batch {
        let storms = g * batch..(g + 1) * batch;
        let values = &ens.values[storms.start * nnz..storms.end * nnz];
        let rhs = &ens.rhs[storms.start * n..storms.end * n];
        let info = solver
            .setup(&base.row_ptr, &base.col_idx, values)
            .map_err(|e| format!("setup: {e:?}"))?;
        out.setup_ms += info.setup_ms;
        out.levels = out.levels.max(info.num_levels);
        out.coarsest = out.coarsest.max(info.coarsest_n);
        out.oc = out.oc.max(info.operator_complexity);
        out.update_ms += solver
            .update(values)
            .map_err(|e| format!("update: {e:?}"))?;
        let x = &mut out.x[storms.start * n..storms.end * n];
        let warm = solver.solve(rhs, x).map_err(|e| format!("solve: {e:?}"))?;
        let mut walls = Vec::new();
        let mut gpus = Vec::new();
        let mut last: CudaEnsSolveInfo = warm;
        for _ in 0..set.repeats {
            last = solver.solve(rhs, x).map_err(|e| format!("solve: {e:?}"))?;
            walls.push(last.solve_ms);
            gpus.push(last.gpu_ms);
        }
        out.solve_ms += median(walls);
        out.gpu_ms += median(gpus);
        out.converged &= last.all_converged == 1;
        out.kernels += last.kernels;
        out.launches += last.launches;
        out.vram_bytes = out.vram_bytes.max(last.vram_bytes);
        out.device_used = out.device_used.max(last.device_used_bytes);
        for k in 0..batch {
            out.iters.push(last.iters[k]);
            out.rel_res.push(last.rel_residual[k]);
        }
    }
    Ok(out)
}

/// `B=1` solves of every storm on its batch's shared envelope hierarchy, compared bitwise with
/// the batched solutions: (differing entries, max |difference|, iterations all equal).
fn bitwise_check(
    lib: &AgmgLibrary,
    base: &Base,
    ens: &Ensemble,
    batch: usize,
    batched: &Outcome,
    set: &Settings,
) -> Result<(usize, f64, bool), String> {
    let (n, nnz) = (base.n, base.nnz());
    let mut one = EnsembleSolver::new(lib, &config(1, EnsLayout::Interleaved, set))
        .map_err(|e| format!("{e:?}"))?;
    let (mut differ, mut worst, mut same_iters) = (0usize, 0.0f64, true);
    let mut x1 = vec![0.0; n];
    for g in 0..STORMS / batch {
        let storms = g * batch..(g + 1) * batch;
        one.setup(
            &base.row_ptr,
            &base.col_idx,
            &ens.values[storms.start * nnz..storms.end * nnz],
        )
        .map_err(|e| format!("setup: {e:?}"))?;
        for s in storms {
            one.update(&ens.values[s * nnz..(s + 1) * nnz])
                .map_err(|e| format!("update: {e:?}"))?;
            let info = one
                .solve(&ens.rhs[s * n..(s + 1) * n], &mut x1)
                .map_err(|e| format!("solve: {e:?}"))?;
            same_iters &= info.iters[0] == batched.iters[s];
            for (a, b) in batched.x[s * n..(s + 1) * n].iter().zip(&x1) {
                if a.to_bits() != b.to_bits() {
                    differ += 1;
                    worst = worst.max((a - b).abs());
                }
            }
        }
    }
    Ok((differ, worst, same_iters))
}

fn host_residual(base: &Base, ens: &Ensemble, x: &[f64]) -> f64 {
    let (n, nnz) = (base.n, base.nnz());
    (0..STORMS)
        .map(|s| {
            base.residual(
                &ens.values[s * nnz..(s + 1) * nnz],
                &x[s * n..(s + 1) * n],
                &ens.rhs[s * n..(s + 1) * n],
            )
        })
        .fold(0.0, f64::max)
}

fn stats(iters: &[i32]) -> (i32, f64, i32) {
    let min = iters.iter().copied().min().unwrap_or(0);
    let max = iters.iter().copied().max().unwrap_or(0);
    let mean = iters.iter().map(|&v| f64::from(v)).sum::<f64>() / iters.len().max(1) as f64;
    (min, mean, max)
}

fn list<T: std::str::FromStr>(text: Option<&String>, default: &str) -> Vec<T> {
    text.map_or(default, String::as_str)
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|_| panic!("list entry {v}"))
        })
        .collect()
}

const MIB: f64 = 1024.0 * 1024.0;

/// Runs every configuration of one ratio; returns false when a check fails.
fn run_ratio(
    lib: &AgmgLibrary,
    base: &Base,
    ratio: f64,
    batches: &[usize],
    layouts: &[EnsLayout],
    set: &Settings,
) -> bool {
    let n = base.n;
    let t = Instant::now();
    let ens = ensemble(base, ratio);
    eprintln!(
        "ensemble R={ratio} built in {:.1} s",
        t.elapsed().as_secs_f64()
    );
    let seq = match run_groups(lib, base, &ens, 1, EnsLayout::Interleaved, set) {
        Ok(o) => o,
        Err(e) => {
            println!("FAIL src={} R={ratio} B=1: {e}", base.name);
            return false;
        }
    };
    let seq_res = host_residual(base, &ens, &seq.x);
    let (smin, smean, smax) = stats(&seq.iters);
    let scale = seq.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    println!(
        "RESULT src={} n={n} R={ratio} B=1 layout=own groups={STORMS} levels={} coarsest={} oc={:.3} \
         solve_ms={:.2} gpu_ms={:.2} ms_per_storm={:.2} speedup=1.000 update_ms={:.1} setup_ms={:.1} \
         it_min={smin} it_mean={smean:.1} it_max={smax} it_inflation=0.0% res_max={:.2e} host_res_max={seq_res:.2e} \
         dx_bit=- dx_own=0 vram_mib={:.1} vram8_mib={:.1} dev_used_mib={:.1} kernels={} launches={} converged={} dry_frac={:.3}",
        base.name,
        seq.levels,
        seq.coarsest,
        seq.oc,
        seq.solve_ms,
        seq.gpu_ms,
        seq.solve_ms / STORMS as f64,
        seq.update_ms,
        seq.setup_ms,
        seq.rel_res.iter().copied().fold(0.0, f64::max),
        seq.vram_bytes as f64 / MIB,
        STORMS as f64 * seq.vram_bytes as f64 / MIB,
        seq.device_used as f64 / MIB,
        seq.kernels,
        seq.launches,
        seq.converged,
        ens.dry_fraction,
    );
    println!("ITERS src={} R={ratio} B=1 own {:?}", base.name, seq.iters);
    let mut ok = seq.converged && seq_res < 1e-10;
    for &batch in batches.iter().filter(|&&b| b > 1) {
        if !STORMS.is_multiple_of(batch) {
            println!("SKIP B={batch}: does not divide {STORMS} storms");
            continue;
        }
        for &layout in layouts {
            let out = match run_groups(lib, base, &ens, batch, layout, set) {
                Ok(o) => o,
                Err(e) => {
                    println!(
                        "FAIL src={} R={ratio} B={batch} {}: {e}",
                        base.name,
                        layout.label()
                    );
                    ok = false;
                    continue;
                }
            };
            let (differ, worst, same_iters) = match bitwise_check(lib, base, &ens, batch, &out, set)
            {
                Ok(v) => v,
                Err(e) => {
                    println!("FAIL bitwise src={} R={ratio} B={batch}: {e}", base.name);
                    ok = false;
                    continue;
                }
            };
            let res = host_residual(base, &ens, &out.x);
            let dx_abs = out
                .x
                .iter()
                .zip(&seq.x)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            let (bmin, bmean, bmax) = stats(&out.iters);
            println!(
                "RESULT src={} n={n} R={ratio} B={batch} layout={} groups={} levels={} coarsest={} oc={:.3} \
                 solve_ms={:.2} gpu_ms={:.2} ms_per_storm={:.2} speedup={:.3} update_ms={:.1} setup_ms={:.1} \
                 it_min={bmin} it_mean={bmean:.1} it_max={bmax} it_inflation={:.1}% res_max={:.2e} host_res_max={res:.2e} \
                 dx_bit={worst:.1e} bit_differ={differ} bit_iters_equal={same_iters} dx_own={:.2e} dx_own_rel={:.2e} \
                 vram_mib={:.1} dev_used_mib={:.1} kernels={} launches={} converged={}",
                base.name,
                layout.label(),
                STORMS / batch,
                out.levels,
                out.coarsest,
                out.oc,
                out.solve_ms,
                out.gpu_ms,
                out.solve_ms / STORMS as f64,
                seq.solve_ms / out.solve_ms,
                out.update_ms,
                out.setup_ms,
                100.0 * (bmean - smean) / smean,
                out.rel_res.iter().copied().fold(0.0, f64::max),
                dx_abs,
                dx_abs / scale.max(f64::MIN_POSITIVE),
                out.vram_bytes as f64 / MIB,
                out.device_used as f64 / MIB,
                out.kernels,
                out.launches,
                out.converged,
            );
            println!(
                "ITERS src={} R={ratio} B={batch} {} {:?}",
                base.name,
                layout.label(),
                out.iters
            );
            ok &= out.converged && res < 1e-10 && differ == 0 && same_iters;
        }
    }
    ok
}

fn env_number<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: ensemble_agmg_bench (dump <file> | synthetic <cells> | selftest) [ratios] [batches] [layouts] [repeats]"
        );
        std::process::exit(2);
    }
    let selftest = args[1] == "selftest";
    let rest = if selftest { 2 } else { 3 };
    let ratios: Vec<f64> = list(args.get(rest), if selftest { "100" } else { "2,10,100" });
    let batches: Vec<usize> = list(args.get(rest + 1), "1,4,8");
    let layouts: Vec<EnsLayout> = args
        .get(rest + 2)
        .map_or("il,bl", String::as_str)
        .split(',')
        .map(|l| EnsLayout::parse(l).unwrap_or_else(|| panic!("layout {l}")))
        .collect();
    let set = Settings {
        repeats: args
            .get(rest + 3)
            .map_or(if selftest { 1 } else { 3 }, |v| {
                v.parse().expect("repeats")
            }),
        graph: std::env::var("ENS_GRAPH").as_deref() != Ok("0"),
        coarsest: env_number("ENS_COARSEST", 128),
        max_iters: env_number("ENS_MAX_ITERS", 500),
    };
    let lib = match AgmgLibrary::global() {
        Ok(lib) => lib,
        Err(e) => {
            eprintln!("plugin unavailable: {e}");
            std::process::exit(3);
        }
    };
    if !lib.has_ensemble() {
        eprintln!("plugin {} lacks fu_gpu_ens_*", lib.loaded_path());
        std::process::exit(3);
    }
    match lib.probe(0) {
        Ok(d) => println!(
            "DEVICE name=\"{}\" sm={}.{} sms={} vram_mib={:.0} free_mib={:.0} bw_gb_s={:.0} graph={} coarsest_max={} repeats={}",
            d.name_string(),
            d.sm_major,
            d.sm_minor,
            d.multiprocessor_count,
            d.total_vram_bytes as f64 / MIB,
            d.free_vram_bytes as f64 / MIB,
            d.peak_bandwidth_gb_s,
            set.graph,
            set.coarsest,
            set.repeats,
        ),
        Err(e) => {
            eprintln!("no CUDA device: {e}");
            std::process::exit(3);
        }
    }
    let t = Instant::now();
    let base = match args[1].as_str() {
        "selftest" => Base::synthetic(30_000),
        "synthetic" => Base::synthetic(args[2].parse().expect("cells")),
        "dump" => Base::from_dump(&args[2]),
        other => panic!("source {other}"),
    };
    let wet_faces = base.conductance.iter().filter(|&&w| w > 0.0).count();
    println!(
        "SYSTEM src={} n={} upper_nnz={} wet_couplings={wet_faces} rhs={} load_s={:.2}",
        base.name,
        base.n,
        base.nnz(),
        if base.rhs.is_some() {
            "captured"
        } else {
            "smooth"
        },
        t.elapsed().as_secs_f64()
    );
    let mut ok = true;
    for &ratio in &ratios {
        ok &= run_ratio(lib, &base, ratio, &batches, &layouts, &set);
    }
    println!("CHECKS {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
