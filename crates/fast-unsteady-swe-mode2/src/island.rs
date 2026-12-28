//! Implicit micro-islands: the few cells whose faces cannot stay explicit.
//!
//! An island's unknowns are the new stages `x` of its cells:
//!
//! ```text
//!   V_i(x_i) + extra_i x_i + sum_j W_ij (x_i - x_j) = rhs_i
//! ```
//!
//! `V_i` is the cell's volume table (piecewise linear, convex and rising, so Newton ends in a
//! finite number of steps and needs no line search: see [`solve_with`]), `W_ij > 0` the weight
//! of a solve face and `extra_i` the weights towards imposed cells. Each Newton step is a linear
//! system `(diag + Laplacian) dx = -F`, solved exactly by Kron reduction: cells with one or two
//! neighbours are eliminated without fill (a tree island leaves no core at all), and what
//! remains is solved by a dense Cholesky factor.
//!
//! This runs on the host for the CPU and the CUDA engine alike, on the same numbers.

use crate::kernels::cell_inverse;
use crate::mesh::Mesh;
use crate::quarantine::Mode2Error;

/// The island systems of one step, all islands together.
#[derive(Debug, Clone, Default)]
pub struct IslandSystem {
    /// Mesh cell of each unknown.
    pub cells: Vec<u32>,
    /// Solve faces between two unknowns: `(i, j, weight)`.
    pub edges: Vec<(u32, u32, f64)>,
    pub extra: Vec<f64>,
    pub rhs: Vec<f64>,
    /// In: the starting stages. Out: the solution.
    pub x: Vec<f64>,
}

/// What the island solves of a step (or of a run) came to.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct IslandStats {
    pub islands: usize,
    pub cells: usize,
    pub largest: usize,
    /// The largest dense core any island left after Kron reduction.
    pub core_max: usize,
    /// Islands that left a core at all.
    pub cored: usize,
    pub newton: usize,
    /// The largest final residual, relative to the size of the terms of its equation.
    pub residual: f64,
}

impl IslandStats {
    pub fn merge(&mut self, other: &IslandStats) {
        self.islands += other.islands;
        self.cells += other.cells;
        self.largest = self.largest.max(other.largest);
        self.core_max = self.core_max.max(other.core_max);
        self.cored += other.cored;
        self.newton += other.newton;
        self.residual = self.residual.max(other.residual);
    }
}

/// A cell taken out by Kron reduction: the cell, its pivot, and its links when it left.
type Eliminated = (u32, f64, Vec<(u32, f64)>);

/// Solves `(diag(d) + L) x = r`, `L` the Laplacian of the weighted edges, by Kron reduction and a
/// dense solve of the core. Returns the solution and the size of the core, or the size of a core
/// that is over `core_max`.
pub fn kron_solve(
    n: usize,
    diag: &[f64],
    edges: &[(u32, u32, f64)],
    rhs: &[f64],
    core_max: usize,
) -> Result<(Vec<f64>, usize), usize> {
    let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    let mut d = diag.to_vec();
    let mut r = rhs.to_vec();
    let link = |adj: &mut Vec<Vec<(u32, f64)>>, i: u32, j: u32, w: f64| match adj[i as usize]
        .iter_mut()
        .find(|(k, _)| *k == j)
    {
        Some(entry) => entry.1 += w,
        None => adj[i as usize].push((j, w)),
    };
    for &(i, j, w) in edges {
        if i == j {
            continue;
        }
        link(&mut adj, i, j, w);
        link(&mut adj, j, i, w);
        d[i as usize] += w;
        d[j as usize] += w;
    }
    let mut alive = vec![true; n];
    let mut work: Vec<u32> = (0..n as u32)
        .filter(|&v| adj[v as usize].len() <= 2)
        .collect();
    work.reverse();
    let mut record: Vec<Eliminated> = Vec::new();
    while let Some(v) = work.pop() {
        let vi = v as usize;
        if !alive[vi] || adj[vi].len() > 2 {
            continue;
        }
        alive[vi] = false;
        let p = d[vi];
        let links = std::mem::take(&mut adj[vi]);
        for &(j, w) in &links {
            let ji = j as usize;
            d[ji] -= w * w / p;
            r[ji] += w * r[vi] / p;
            adj[ji].retain(|(k, _)| *k != v);
        }
        if links.len() == 2 {
            let ((j, wj), (k, wk)) = (links[0], links[1]);
            let w = wj * wk / p;
            link(&mut adj, j, k, w);
            link(&mut adj, k, j, w);
        }
        for &(j, _) in &links {
            if adj[j as usize].len() <= 2 {
                work.push(j);
            }
        }
        record.push((v, p, links));
    }
    let core: Vec<u32> = (0..n as u32).filter(|&v| alive[v as usize]).collect();
    let m = core.len();
    if m > core_max {
        return Err(m);
    }
    let mut x = vec![0.0; n];
    if m > 0 {
        let mut place = vec![usize::MAX; n];
        for (k, &v) in core.iter().enumerate() {
            place[v as usize] = k;
        }
        let mut a = vec![0.0; m * m];
        let mut b = vec![0.0; m];
        for (k, &v) in core.iter().enumerate() {
            a[k * m + k] = d[v as usize];
            b[k] = r[v as usize];
            for &(j, w) in &adj[v as usize] {
                a[k * m + place[j as usize]] -= w;
            }
        }
        // Cholesky, lower triangle in place.
        for i in 0..m {
            for j in 0..=i {
                let mut s = a[i * m + j];
                for k in 0..j {
                    s -= a[i * m + k] * a[j * m + k];
                }
                a[i * m + j] = if i == j { s.sqrt() } else { s / a[j * m + j] };
            }
        }
        for i in 0..m {
            let mut s = b[i];
            for k in 0..i {
                s -= a[i * m + k] * b[k];
            }
            b[i] = s / a[i * m + i];
        }
        for i in (0..m).rev() {
            let mut s = b[i];
            for k in i + 1..m {
                s -= a[k * m + i] * b[k];
            }
            b[i] = s / a[i * m + i];
        }
        for (k, &v) in core.iter().enumerate() {
            x[v as usize] = b[k];
        }
    }
    for (v, p, links) in record.iter().rev() {
        let mut s = r[*v as usize];
        for &(j, w) in links {
            s += w * x[j as usize];
        }
        x[*v as usize] = s / p;
    }
    Ok((x, m))
}

/// What a cell holds at a stage in an island's equations, and the largest storage slope at or
/// below that stage.
///
/// At and above the level where the cell starts to fill this is the cell's table (above its last
/// row the volume grows with the cell's surface area). Below that level the volume continues
/// downwards with the slope the cell starts to fill with: a negative volume, which says how much
/// more the cell's faces were asked for than it holds. That keeps every island solvable (the
/// storage rises strictly, so the equations have exactly one solution), and the volume limiter
/// of the step then scales the outflow of such a cell exactly as it does for a cell whose faces
/// are all explicit.
///
/// For a convex table (the wet area of a cell never shrinks as the water rises) the slope
/// returned is the slope at the stage itself and the iteration of [`solve`] is Newton's. Where a
/// table is not convex the larger slope keeps a step from overshooting downwards.
pub fn storage(z: &[f32], v: &[f32], surf: f64, x: f64) -> (f64, f64) {
    let (fill, first) = cell_inverse(z, v, surf, 0.0);
    if x < fill {
        return (first * (x - fill), first);
    }
    let n = z.len();
    let mut top = first;
    let mut k = 0;
    loop {
        let last = k + 1 == n;
        let slope = if last {
            surf
        } else {
            (v[k + 1] as f64 - v[k] as f64) / (z[k + 1] as f64 - z[k] as f64)
        };
        if slope > top {
            top = slope;
        }
        if last || x < z[k + 1] as f64 {
            return (v[k] as f64 + (x - z[k] as f64) * slope, top);
        }
        k += 1;
    }
}

/// Residual, diagonal and size of the terms of every equation of an island.
struct Work {
    f: Vec<f64>,
    s: Vec<f64>,
    scale: Vec<f64>,
}

/// Fills `work` for the cells of `part` at the stages `x` and returns the largest residual
/// relative to the size of its equation's terms: the residual of a cell over
/// `|J| |x| + |rhs|` of its row. A stage is a number near the ground elevation, so its last bit
/// is worth `slope * ulp(x)` of volume; measured against the row this way, a residual at
/// rounding is at rounding however little water the cell holds.
fn residual<'a, T>(
    tables: &T,
    sys: &IslandSystem,
    part: &[u32],
    edges: &[(u32, u32, f64)],
    x: &[f64],
    work: &mut Work,
) -> f64
where
    T: Fn(usize) -> (&'a [f32], &'a [f32], f64),
{
    for &i in part {
        let i = i as usize;
        let (z, v, surf) = tables(sys.cells[i] as usize);
        let (vol, slope) = storage(z, v, surf, x[i]);
        work.f[i] = vol + sys.extra[i] * x[i] - sys.rhs[i];
        work.s[i] = slope + sys.extra[i];
        work.scale[i] = vol.abs() + (slope + sys.extra[i]) * x[i].abs() + sys.rhs[i].abs();
    }
    for &(i, j, w) in edges {
        let (i, j) = (i as usize, j as usize);
        let t = w * (x[i] - x[j]);
        work.f[i] += t;
        work.f[j] -= t;
        let size = w * (x[i].abs() + x[j].abs());
        work.scale[i] += size;
        work.scale[j] += size;
    }
    let mut worst = 0.0f64;
    for &i in part {
        let i = i as usize;
        let rel = work.f[i].abs() / (work.scale[i] + 1.0e-300);
        worst = worst.max(rel);
    }
    worst
}

/// An island is solved when no residual is over this part of its equation's terms.
const CONVERGED: f64 = 1.0e-14;
/// Below this a step that does not lower the residual is the rounding of the stage, not a step.
const ROUNDING: f64 = 1.0e-10;
/// What is accepted when the steps run out. Never reached on a convex table.
const ACCEPTED: f64 = 1.0e-9;

/// Solves every island of the system in place.
pub fn solve(
    mesh: &Mesh,
    sys: &mut IslandSystem,
    core_max: usize,
    newton_max: usize,
    step: u64,
) -> Result<IslandStats, Mode2Error> {
    let tables = |c: usize| {
        let (z, v) = mesh.cell_table(c);
        (z, v, mesh.surf[c])
    };
    solve_with(&tables, sys, core_max, newton_max, step)
}

/// [`solve`] for cell tables given by a function: levels, volumes and the surface area above the
/// last row of the cell an unknown stands for.
///
/// Each island is solved by Newton's iteration with full steps. The storage of a cell is convex
/// and rising and the faces form an M-matrix, so one step from any start lands above the
/// solution, and from there the stages only fall, each step exact for the linear piece it is
/// on, until the solution is reached: no line search is needed, and none is used (a line
/// search on the residual stalls where a nearly dry cell meets a steep piece of its table).
pub fn solve_with<'a, T>(
    tables: &T,
    sys: &mut IslandSystem,
    core_max: usize,
    newton_max: usize,
    step: u64,
) -> Result<IslandStats, Mode2Error>
where
    T: Fn(usize) -> (&'a [f32], &'a [f32], f64),
{
    let n = sys.cells.len();
    let mut stats = IslandStats::default();
    if n == 0 {
        return Ok(stats);
    }
    // Islands: connected components of the solve faces.
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut v: u32) -> u32 {
        while p[v as usize] != v {
            p[v as usize] = p[p[v as usize] as usize];
            v = p[v as usize];
        }
        v
    }
    for &(i, j, _) in &sys.edges {
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        if a != b {
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    let mut label = vec![u32::MAX; n];
    let mut parts: Vec<Vec<u32>> = Vec::new();
    for v in 0..n as u32 {
        let root = find(&mut parent, v) as usize;
        if label[root] == u32::MAX {
            label[root] = parts.len() as u32;
            parts.push(Vec::new());
        }
        label[v as usize] = label[root];
        parts[label[root] as usize].push(v);
    }
    let mut part_edges: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); parts.len()];
    for &e in &sys.edges {
        part_edges[label[e.0 as usize] as usize].push(e);
    }
    let mut work = Work {
        f: vec![0.0; n],
        s: vec![0.0; n],
        scale: vec![0.0; n],
    };
    let mut local = vec![0u32; n];
    let mut x = sys.x.clone();
    let mut before = x.clone();
    for (part, edges) in parts.iter().zip(&part_edges) {
        let m = part.len();
        for (k, &v) in part.iter().enumerate() {
            local[v as usize] = k as u32;
        }
        let ledges: Vec<(u32, u32, f64)> = edges
            .iter()
            .map(|&(i, j, w)| (local[i as usize], local[j as usize], w))
            .collect();
        let mut rel = residual(tables, sys, part, edges, &x, &mut work);
        let mut core = 0;
        let mut iterations = 0;
        while rel > CONVERGED && iterations < newton_max {
            iterations += 1;
            let diag: Vec<f64> = part.iter().map(|&v| work.s[v as usize]).collect();
            let minus: Vec<f64> = part.iter().map(|&v| -work.f[v as usize]).collect();
            let (dx, c) = kron_solve(m, &diag, &ledges, &minus, core_max).map_err(|core| {
                Mode2Error::IslandCore {
                    core,
                    limit: core_max,
                    step,
                }
            })?;
            core = core.max(c);
            for (k, &v) in part.iter().enumerate() {
                before[v as usize] = x[v as usize];
                x[v as usize] += dx[k];
            }
            let r = residual(tables, sys, part, edges, &x, &mut work);
            if rel <= ROUNDING && !(r < rel) {
                // The stages cannot be written any closer: keep the better of the two.
                for &v in part {
                    x[v as usize] = before[v as usize];
                }
                break;
            }
            rel = r;
        }
        if !(rel <= ACCEPTED) {
            return Err(Mode2Error::Solver(format!(
                "an island of {m} cells did not converge at step {step}: a residual of {rel:e} of its equation after \
                 {iterations} Newton steps (possible only where a cell's volume table is not convex)"
            )));
        }
        stats.islands += 1;
        stats.cells += m;
        stats.largest = stats.largest.max(m);
        stats.core_max = stats.core_max.max(core);
        stats.cored += usize::from(core > 0);
        stats.newton += iterations;
        stats.residual = stats.residual.max(rel);
    }
    sys.x = x;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(n: usize, diag: &[f64], edges: &[(u32, u32, f64)], rhs: &[f64]) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = diag[i];
        }
        for &(i, j, w) in edges {
            let (i, j) = (i as usize, j as usize);
            a[i * n + i] += w;
            a[j * n + j] += w;
            a[i * n + j] -= w;
            a[j * n + i] -= w;
        }
        let mut b = rhs.to_vec();
        for k in 0..n {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i;
                }
            }
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
            for i in k + 1..n {
                let m = a[i * n + k] / a[k * n + k];
                for j in k..n {
                    a[i * n + j] -= m * a[k * n + j];
                }
                b[i] -= m * b[k];
            }
        }
        for k in (0..n).rev() {
            for j in k + 1..n {
                b[k] -= a[k * n + j] * b[j];
            }
            b[k] /= a[k * n + k];
        }
        b
    }

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / (1u64 << 53) as f64
        }
        fn below(&mut self, n: usize) -> usize {
            ((self.unit() * n as f64) as usize).min(n - 1)
        }
    }

    fn close(a: &[f64], b: &[f64]) -> f64 {
        let scale = b.iter().fold(1.0e-300f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
            / scale
    }

    #[test]
    fn a_tree_island_leaves_no_core_and_matches_a_dense_solve() {
        let mut rng = Rng(3);
        for n in [1usize, 2, 3, 7, 40, 200] {
            let diag: Vec<f64> = (0..n).map(|_| 0.05 + rng.unit()).collect();
            let rhs: Vec<f64> = (0..n).map(|_| rng.unit() - 0.3).collect();
            let edges: Vec<(u32, u32, f64)> = (1..n)
                .map(|i| {
                    (
                        rng.below(i) as u32,
                        i as u32,
                        10f64.powf(rng.unit() * 6.0 - 3.0),
                    )
                })
                .collect();
            let (x, core) = kron_solve(n, &diag, &edges, &rhs, 0).unwrap();
            assert_eq!(core, 0, "a tree needs no dense solve");
            assert!(close(&x, &dense(n, &diag, &edges, &rhs)) < 1e-11, "n = {n}");
        }
    }

    #[test]
    fn rings_and_grids_match_a_dense_solve() {
        let mut rng = Rng(5);
        // a ring: every cell has two neighbours, so it reduces to nothing
        let n = 30;
        let diag: Vec<f64> = (0..n).map(|_| 0.01 + rng.unit()).collect();
        let rhs: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let ring: Vec<(u32, u32, f64)> = (0..n)
            .map(|i| (i as u32, ((i + 1) % n) as u32, 0.5 + rng.unit()))
            .collect();
        let (x, core) = kron_solve(n, &diag, &ring, &rhs, 0).unwrap();
        assert_eq!(core, 0);
        assert!(close(&x, &dense(n, &diag, &ring, &rhs)) < 1e-12);
        // a 6 x 6 grid keeps a core
        let side = 6;
        let n = side * side;
        let diag: Vec<f64> = (0..n).map(|_| 0.01 + rng.unit()).collect();
        let rhs: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let mut grid = Vec::new();
        for i in 0..side {
            for j in 0..side {
                let v = (i * side + j) as u32;
                if j + 1 < side {
                    grid.push((v, v + 1, 0.2 + rng.unit()));
                }
                if i + 1 < side {
                    grid.push((v, v + side as u32, 0.2 + rng.unit()));
                }
            }
        }
        let (x, core) = kron_solve(n, &diag, &grid, &rhs, 64).unwrap();
        assert!(core > 0 && core < n, "core {core}");
        assert!(close(&x, &dense(n, &diag, &grid, &rhs)) < 1e-12);
        assert_eq!(kron_solve(n, &diag, &grid, &rhs, 2).unwrap_err(), core);
        // a doubled edge is one edge of the summed weight
        let twice = [(0u32, 1u32, 0.3), (1, 0, 0.7), (1, 2, 2.0)];
        let once = [(0u32, 1u32, 1.0), (1, 2, 2.0)];
        let (a, _) = kron_solve(3, &[1.0, 2.0, 3.0], &twice, &[1.0, 0.0, -1.0], 0).unwrap();
        let (b, _) = kron_solve(3, &[1.0, 2.0, 3.0], &once, &[1.0, 0.0, -1.0], 0).unwrap();
        assert!(close(&a, &b) < 1e-15);
    }

    type Table = (Vec<f32>, Vec<f32>, f64);

    /// Solves the system and returns the stats and the largest residual of an equation, in
    /// volume, worked out here from the tables and not by the solver.
    fn run(tables: &[Table], sys: &mut IslandSystem) -> (IslandStats, f64) {
        let get = |c: usize| (&tables[c].0[..], &tables[c].1[..], tables[c].2);
        let stats = solve_with(&get, sys, 256, 60, 0).unwrap();
        let mut f: Vec<f64> = (0..sys.cells.len())
            .map(|i| {
                let t = &tables[sys.cells[i] as usize];
                storage(&t.0, &t.1, t.2, sys.x[i]).0 + sys.extra[i] * sys.x[i] - sys.rhs[i]
            })
            .collect();
        for &(i, j, w) in &sys.edges {
            let t = w * (sys.x[i as usize] - sys.x[j as usize]);
            f[i as usize] += t;
            f[j as usize] -= t;
        }
        (stats, f.iter().fold(0.0f64, |m, v| m.max(v.abs())))
    }

    #[test]
    fn storage_is_the_table_and_goes_on_below_it() {
        let (z, v, surf) = (vec![10.0f32, 11.0, 13.0], vec![0.0f32, 2.0, 12.0], 9.0);
        assert_eq!(storage(&z, &v, surf, 10.0), (0.0, 2.0));
        assert_eq!(storage(&z, &v, surf, 10.5), (1.0, 2.0));
        assert_eq!(storage(&z, &v, surf, 11.0), (2.0, 5.0));
        assert_eq!(storage(&z, &v, surf, 12.0), (7.0, 5.0));
        assert_eq!(storage(&z, &v, surf, 14.0), (21.0, 9.0));
        // Below the bed: a negative volume, on the line the cell starts to fill with.
        assert_eq!(storage(&z, &v, surf, 9.0), (-2.0, 2.0));
        // Rows that hold nothing: the cell starts to fill at the last of them.
        let (z, v) = (
            vec![10.0f32, 10.5, 11.0, 13.0],
            vec![0.0f32, 0.0, 2.0, 12.0],
        );
        assert_eq!(storage(&z, &v, surf, 10.5), (0.0, 4.0));
        assert_eq!(storage(&z, &v, surf, 10.25), (-1.0, 4.0));
        assert_eq!(storage(&z, &v, surf, 10.75), (1.0, 4.0));
        // A table that is not convex: the slope reported is the largest one below.
        let (z, v) = (vec![0.0f32, 1.0, 2.0], vec![0.0f32, 8.0, 10.0]);
        assert_eq!(storage(&z, &v, 3.0, 1.5), (9.0, 8.0));
        assert_eq!(storage(&z, &v, 3.0, 4.0), (16.0, 8.0));
    }

    #[test]
    fn a_nearly_dry_cell_converges_at_the_rounding_of_its_stage() {
        // The island of a real mesh that a residual measured against the water alone could not
        // finish: the third cell holds 6e-11 of volume at a stage of 335 ft, where one bit of
        // the stage is worth more volume than that.
        let tables: Vec<Table> = vec![
            (
                vec![
                    344.10226, 346.85205, 347.14755, 347.4967, 347.86426, 348.2318, 348.83826,
                    348.85663,
                ],
                vec![
                    0.0, 284.06265, 354.17645, 449.7122, 563.72675, 691.31165, 928.5998, 1029.6678,
                ],
                1.05929697265625e4,
            ),
            (
                vec![
                    344.1381, 344.75272, 344.90292, 345.13657, 345.28677, 345.45367, 345.60388,
                    345.7541,
                ],
                vec![
                    0.0, 0.2692295, 0.7793431, 1.9695387, 3.003939, 4.435122, 5.9796367, 7.7650332,
                ],
                1.30086044921875e4,
            ),
            (
                vec![335.48615, 339.71118, 340.0872],
                vec![0.0, 308.4397, 382.69058],
                7.461412109375e3,
            ),
            (
                vec![335.41782, 340.01654, 340.35477],
                vec![0.0, 640.78973, 736.0642],
                1.399199609375e4,
            ),
        ];
        let mut sys = IslandSystem {
            cells: vec![0, 1, 2, 3],
            edges: vec![
                (0, 1, 2.271155010387189e-1),
                (0, 2, 4.812028328619541e-10),
                (3, 1, 7.401693397903784e-6),
            ],
            extra: vec![0.0; 4],
            rhs: vec![
                1.066_135_806_301_611_5,
                3.104_662_350_262_709e-1,
                6.492_732_426_737_571e-11,
                8.186_221_417_839_619e-1,
            ],
            x: vec![
                3.441_101_829_180_405_5e2,
                3.443_645_874_335_532e2,
                3.354_861_450_195_312_5e2,
                3.354_217_364_683_354_4e2,
            ],
        };
        let (stats, worst) = run(&tables, &mut sys);
        assert_eq!((stats.islands, stats.cells, stats.core_max), (1, 4, 0));
        assert!(stats.residual <= 1.0e-14, "{}", stats.residual);
        assert!(stats.newton <= 6, "{} Newton steps", stats.newton);
        // In volume: far below anything a cell can show.
        assert!(worst < 1.0e-9, "{worst}");
    }

    #[test]
    fn a_dry_cell_under_a_steep_table_needs_no_line_search() {
        // A pit that holds almost nothing under a wide floor: the first step from the dry stage
        // overshoots by thousands of feet, and no fraction of it down to 1/128 lowers the
        // residual. Full steps come back down the table and end on the solution.
        let tables: Vec<Table> = vec![
            (vec![10.0, 10.001, 12.0], vec![0.0, 1.0e-6, 2000.0], 1500.0),
            (vec![9.5, 12.0], vec![0.0, 2500.0], 1200.0),
            (
                vec![9.0, 9.0001, 9.5, 11.0],
                vec![0.0, 1.0e-7, 40.0, 900.0],
                800.0,
            ),
        ];
        let mut sys = IslandSystem {
            cells: vec![0, 1, 2],
            edges: vec![(0, 1, 5.0), (1, 2, 0.3)],
            extra: vec![0.0, 0.0, 0.02],
            rhs: vec![50.0, 300.0, 12.0 + 0.02 * 9.2],
            x: vec![10.0, 9.5, 9.0],
        };
        let (stats, worst) = run(&tables, &mut sys);
        assert!(stats.residual <= 1.0e-14, "{}", stats.residual);
        assert!(worst < 1.0e-9, "{worst}");
        assert!(stats.newton <= 12, "{} Newton steps", stats.newton);
        assert!(
            sys.x.iter().zip([10.0, 9.5, 9.0]).all(|(x, bed)| *x > bed),
            "every cell ends wet: {:?}",
            sys.x
        );
    }

    #[test]
    fn an_island_asked_for_more_than_it_holds_still_has_its_solution() {
        // Explicit faces took more than the cells hold: no stage gives these cells a volume that
        // is not negative. The equations are solved all the same, and the cells that were
        // overdrawn say so with a stage below the level they fill from.
        let tables: Vec<Table> = (0..3)
            .map(|k| (vec![5.0 + k as f32, 7.0 + k as f32], vec![0.0, 60.0], 40.0))
            .collect();
        let mut sys = IslandSystem {
            cells: vec![0, 1, 2],
            edges: vec![(0, 1, 2.0), (1, 2, 1.0e-3)],
            extra: vec![0.0; 3],
            rhs: vec![-1.0, 0.2, -0.5],
            x: vec![5.0, 6.0, 7.0],
        };
        let (stats, worst) = run(&tables, &mut sys);
        assert!(
            stats.residual <= 1.0e-14 && worst < 1.0e-12,
            "{} {worst}",
            stats.residual
        );
        assert!(
            sys.x[2] < 7.0,
            "the overdrawn cell is below its bed: {}",
            sys.x[2]
        );
        let held: f64 = (0..3)
            .map(|i| storage(&tables[i].0, &tables[i].1, tables[i].2, sys.x[i]).0)
            .sum();
        assert!(
            (held - (-1.3)).abs() < 1.0e-12,
            "the island holds what its right sides say: {held}"
        );
    }

    #[test]
    fn random_convex_islands_converge_from_any_start() {
        let mut rng = Rng(41);
        let mut steps_max = 0;
        for case in 0..300 {
            let n = 1 + rng.below(40);
            let tables: Vec<Table> = (0..n)
                .map(|_| {
                    let rows = 1 + rng.below(12);
                    let (mut z, mut v) = (vec![(300.0 + 20.0 * rng.unit()) as f32], vec![0.0f32]);
                    let mut slope = 10f64.powf(rng.unit() * 6.0 - 4.0);
                    for _ in 1..rows {
                        let dz = 10f64.powf(rng.unit() * 3.0 - 3.0);
                        let (lz, lv) = (*z.last().unwrap() as f64, *v.last().unwrap() as f64);
                        let nz = (lz + dz) as f32;
                        if !(nz as f64 > lz) {
                            continue;
                        }
                        // A volume that keeps the slopes rising after rounding to a float.
                        let nv = (lv + slope * (nz as f64 - lz)) as f32;
                        if !(nv as f64 > lv) {
                            continue;
                        }
                        slope = (nv as f64 - lv) / (nz as f64 - lz);
                        z.push(nz);
                        v.push(nv);
                        slope *= 1.0 + 10f64.powf(rng.unit() * 4.0 - 2.0);
                    }
                    (z, v, slope)
                })
                .collect();
            // A tree with a few extra faces, weights over twelve decades.
            let mut edges: Vec<(u32, u32, f64)> = (1..n)
                .map(|i| {
                    (
                        rng.below(i) as u32,
                        i as u32,
                        10f64.powf(rng.unit() * 12.0 - 9.0),
                    )
                })
                .collect();
            for _ in 0..n / 4 {
                let (i, j) = (rng.below(n), rng.below(n));
                if i != j {
                    edges.push((i as u32, j as u32, 10f64.powf(rng.unit() * 6.0 - 3.0)));
                }
            }
            let extra: Vec<f64> = (0..n)
                .map(|_| {
                    if rng.unit() < 0.2 {
                        10f64.powf(rng.unit() * 4.0 - 2.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            // Right sides from a known answer that has dry cells, wet cells and cells over the table.
            let answer: Vec<f64> = (0..n)
                .map(|i| tables[i].0[0] as f64 + 12.0 * rng.unit() - 4.0)
                .collect();
            let mut rhs: Vec<f64> = (0..n)
                .map(|i| {
                    storage(&tables[i].0, &tables[i].1, tables[i].2, answer[i]).0
                        + extra[i] * answer[i]
                })
                .collect();
            for &(i, j, w) in &edges {
                let t = w * (answer[i as usize] - answer[j as usize]);
                rhs[i as usize] += t;
                rhs[j as usize] -= t;
            }
            let start: Vec<f64> = (0..n)
                .map(|i| tables[i].0[0] as f64 + 60.0 * rng.unit() - 30.0)
                .collect();
            let mut sys = IslandSystem {
                cells: (0..n as u32).collect(),
                edges,
                extra,
                rhs,
                x: start,
            };
            let (stats, _) = run(&tables, &mut sys);
            assert!(stats.residual <= 1.0e-14, "case {case}: {}", stats.residual);
            steps_max = steps_max.max(stats.newton);
        }
        // Finite termination: a step for each piece of table on the way down, not sixty.
        assert!(steps_max <= 40, "{steps_max} Newton steps");
    }

    #[test]
    fn a_table_that_is_not_convex_is_still_solved() {
        // The wet area falls from 8 to 2 going up: Newton with the slope at the stage could
        // jump back and forth over the knot. The largest slope below keeps the steps short, at
        // the price of a linear rate there: solved to what is accepted, not to the last bit.
        let tables: Vec<Table> = vec![
            (vec![0.0, 1.0, 2.0], vec![0.0, 8.0, 10.0], 3.0),
            (vec![0.5, 3.0], vec![0.0, 30.0], 12.0),
        ];
        for (start, rhs0) in [
            (-3.0, 8.7),
            (0.99, 8.7),
            (1.01, 8.7),
            (9.0, 8.7),
            (9.0, 7.9),
            (0.0, 11.5),
        ] {
            let mut sys = IslandSystem {
                cells: vec![0, 1],
                edges: vec![(0, 1, 0.75)],
                extra: vec![0.0, 0.1],
                rhs: vec![rhs0, 4.0],
                x: vec![start, start],
            };
            let (stats, worst) = run(&tables, &mut sys);
            assert!(
                stats.residual <= ACCEPTED && worst < 1.0e-8,
                "start {start}: {} {worst}",
                stats.residual
            );
        }
    }
}
