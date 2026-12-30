//! One-shot component-split sparse Cholesky for variable-pattern local grids.
//!
//! Local re-solve grids change sparsity pattern on almost every step and are typically solved only
//! once or twice before being discarded. Running the full-mesh pattern cache, nested dissection,
//! and monolithic symbolic analysis on every local grid wastes ordering time and fills the pattern
//! cache with one-off entries. Instead, this solver splits the nonzero off-diagonal graph into
//! connected components, handles 1x1 and 2x2 components directly, and factors larger components
//! with AMD-ordered solvers of their own (`FaerSpdSolver::for_block`, which bypasses the pattern
//! cache of the meshes) in parallel across components when `faer-parallel` is enabled. The analyses
//! of those components are parked by pattern on the calling thread: a wet front that stands still
//! gives the same few components step after step.

use super::{FaerOptions, FaerSpdSolver, Ordering, options};
use crate::spd_reuse;
use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};

struct PairBlock {
    u: usize,
    v: usize,
    l00: f64,
    l10: f64,
    l11: f64,
}

struct DenseBlock {
    nodes: Vec<usize>,
    /// Lower-triangular Cholesky factor `L` stored row-major (`m * m`).
    l: Vec<f64>,
}

impl DenseBlock {
    #[allow(clippy::needless_range_loop)]
    fn factor_solve(
        nodes: Vec<usize>,
        row_ptr: &[usize],
        col_idx: &[usize],
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<Self, SolverError> {
        let m = nodes.len();
        let mut l = vec![0.0; m * m];
        for (p, &u) in nodes.iter().enumerate() {
            let start = row_ptr[u];
            let end = row_ptr[u + 1];
            l[p * m + p] = values[start];
            for k in start + 1..end {
                let v = values[k];
                if v != 0.0
                    && let Ok(q) = nodes.binary_search(&col_idx[k])
                {
                    l[q * m + p] = v;
                }
            }
        }
        // In-place lower Cholesky: L * L^T = A.
        for j in 0..m {
            let mut sum = l[j * m + j];
            for k in 0..j {
                let ljk = l[j * m + k];
                sum -= ljk * ljk;
            }
            if !(sum > 0.0 && sum.is_finite()) {
                return Err(SolverError::ZeroPivot { row: nodes[j] });
            }
            let ljj = sum.sqrt();
            l[j * m + j] = ljj;
            for i in j + 1..m {
                let mut s = l[i * m + j];
                for k in 0..j {
                    s -= l[i * m + k] * l[j * m + k];
                }
                l[i * m + j] = s / ljj;
            }
        }
        let block = Self { nodes, l };
        block.solve(rhs, x);
        Ok(block)
    }

    #[allow(clippy::needless_range_loop)]
    fn solve(&self, rhs: &[f64], x: &mut [f64]) {
        let m = self.nodes.len();
        let mut y = [0.0f64; 16];
        for i in 0..m {
            let mut s = rhs[self.nodes[i]];
            for k in 0..i {
                s -= self.l[i * m + k] * y[k];
            }
            y[i] = s / self.l[i * m + i];
        }
        for i in (0..m).rev() {
            let mut s = y[i];
            for k in i + 1..m {
                s -= self.l[k * m + i] * y[k];
            }
            y[i] = s / self.l[i * m + i];
        }
        for (i, &u) in self.nodes.iter().enumerate() {
            x[u] = y[i];
        }
    }
}

struct SparseBlock {
    nodes: Vec<usize>,
    solver: FaerSpdSolver,
    rhs: Vec<f64>,
    x: Vec<f64>,
}

/// Factored one-shot SPD solver split by nonzero connected components.
pub struct FaerOneShotSolver {
    n: usize,
    threads: usize,
    singles: Vec<(usize, f64)>,
    pairs: Vec<PairBlock>,
    denses: Vec<DenseBlock>,
    blocks: Vec<SparseBlock>,
}

impl FaerOneShotSolver {
    /// Analyze, factor, and solve `matrix * x = rhs` in one call, keeping the factored blocks for
    /// follow-up [`Self::solve`] calls on the same matrix.
    pub fn factor_solve(
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<Self, SolverError> {
        let _timer = spd_reuse::timer("faer.oneshot_factor_solve");
        spd_reuse::count("faer.oneshot.calls");
        let n = matrix.pattern.n;
        if n == 0 {
            return Err(SolverError::Pattern("empty SPD matrix".into()));
        }
        if matrix.values.len() != matrix.pattern.nnz() || rhs.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch(
                "one-shot matrix or vector dimension mismatch".into(),
            ));
        }

        let row_ptr = &matrix.pattern.row_ptr;
        let col_idx = &matrix.pattern.col_idx;
        let values = &matrix.values;

        // Validate diagonals and count nonzero symmetric degrees in one pass.
        let mut deg = vec![0usize; n];
        for i in 0..n {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            let d = values[start];
            if !(d > 0.0 && d.is_finite()) {
                return Err(SolverError::ZeroPivot { row: i });
            }
            for k in start + 1..end {
                let v = values[k];
                if !v.is_finite() {
                    return Err(SolverError::Backend(
                        "SPD matrix contains a non-finite value".into(),
                    ));
                }
                if v != 0.0 {
                    let j = col_idx[k];
                    deg[i] += 1;
                    deg[j] += 1;
                }
            }
        }

        // Build flat undirected adjacency of nonzero off-diagonals.
        let mut adj_ptr = vec![0usize; n + 1];
        for i in 0..n {
            adj_ptr[i + 1] = adj_ptr[i] + deg[i];
        }
        let mut adj = vec![0usize; adj_ptr[n]];
        let mut cursor = adj_ptr[..n].to_vec();
        for i in 0..n {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            for k in start + 1..end {
                if values[k] != 0.0 {
                    let j = col_idx[k];
                    adj[cursor[i]] = j;
                    cursor[i] += 1;
                    adj[cursor[j]] = i;
                    cursor[j] += 1;
                }
            }
        }

        // Partition into connected components via BFS.
        let mut visited = vec![false; n];
        let mut queue = Vec::new();
        let mut singles = Vec::new();
        let mut pairs = Vec::new();
        let mut denses = Vec::new();
        let mut raw_blocks: Vec<Vec<usize>> = Vec::new();

        for start_node in 0..n {
            if visited[start_node] {
                continue;
            }
            visited[start_node] = true;
            if deg[start_node] == 0 {
                singles.push((start_node, values[row_ptr[start_node]]));
                continue;
            }
            queue.clear();
            queue.push(start_node);
            let mut head = 0;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                for &v in &adj[adj_ptr[u]..adj_ptr[u + 1]] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
            if queue.len() == 2 {
                let (u, v) = if queue[0] < queue[1] {
                    (queue[0], queue[1])
                } else {
                    (queue[1], queue[0])
                };
                let d0 = values[row_ptr[u]];
                let d1 = values[row_ptr[v]];
                let mut a_uv = 0.0;
                for k in row_ptr[u] + 1..row_ptr[u + 1] {
                    if col_idx[k] == v {
                        a_uv = values[k];
                        break;
                    }
                }
                let l00 = d0.sqrt();
                let l10 = a_uv / l00;
                let rem = d1 - l10 * l10;
                if !(rem > 0.0 && rem.is_finite()) {
                    return Err(SolverError::ZeroPivot { row: v });
                }
                pairs.push(PairBlock {
                    u,
                    v,
                    l00,
                    l10,
                    l11: rem.sqrt(),
                });
            } else if queue.len() <= 16 {
                let mut nodes = queue.clone();
                nodes.sort_unstable();
                denses.push(DenseBlock::factor_solve(
                    nodes, row_ptr, col_idx, values, rhs, x,
                )?);
            } else {
                let mut nodes = queue.clone();
                nodes.sort_unstable();
                raw_blocks.push(nodes);
            }
        }

        // Largest blocks first to minimize parallel tail latency.
        raw_blocks.sort_unstable_by_key(|b| std::cmp::Reverse(b.len()));

        let base_opts = *options();
        let threads = base_opts.threads.max(1);
        let par_blocks = cfg!(feature = "faer-parallel")
            && threads > 1
            && raw_blocks.len() > 1
            && raw_blocks[0].len() < base_opts.par_min_rows;

        // Extract compact upper-CSR submatrices containing only nonzero off-diagonals.
        let mut local_pos = vec![usize::MAX; n];
        type Job = (Vec<usize>, CsrMatrix, Vec<f64>, FaerSpdSolver);
        let mut jobs: Vec<Job> = Vec::with_capacity(raw_blocks.len());
        // Taken here, on the caller's thread: the blocks may run on pool threads.
        let counters = spd_reuse::HandleCounters::default();
        for nodes in raw_blocks {
            let bn = nodes.len();
            for (pos, &node) in nodes.iter().enumerate() {
                local_pos[node] = pos;
            }
            let mut b_row_ptr = Vec::with_capacity(bn + 1);
            b_row_ptr.push(0);
            let mut b_col_idx = Vec::with_capacity(bn * 4);
            let mut b_values = Vec::with_capacity(bn * 4);
            let mut b_rhs = Vec::with_capacity(bn);
            for (pos, &node) in nodes.iter().enumerate() {
                let start = row_ptr[node];
                let end = row_ptr[node + 1];
                b_col_idx.push(pos);
                b_values.push(values[start]);
                b_rhs.push(rhs[node]);
                for k in start + 1..end {
                    let v = values[k];
                    if v != 0.0 {
                        let cpos = local_pos[col_idx[k]];
                        b_col_idx.push(cpos);
                        b_values.push(v);
                    }
                }
                b_row_ptr.push(b_col_idx.len());
            }
            for &node in &nodes {
                local_pos[node] = usize::MAX;
            }
            let sub = CsrMatrix {
                pattern: CsrPattern {
                    n: bn,
                    row_ptr: b_row_ptr,
                    col_idx: b_col_idx,
                },
                values: b_values,
            };
            let block_threads = if !par_blocks && threads > 1 && bn >= base_opts.par_min_rows {
                threads
            } else {
                1
            };
            let opts = FaerOptions {
                ordering: if bn >= 60_000 {
                    Ordering::Auto
                } else {
                    Ordering::Amd
                },
                threads: block_threads,
                par_min_rows: if block_threads > 1 {
                    base_opts.par_min_rows
                } else {
                    usize::MAX
                },
                subtree: block_threads > 1 && base_opts.subtree,
                top_parallel: block_threads > 1 && base_opts.top_parallel,
                flush_subnormals: base_opts.flush_subnormals,
                ..FaerOptions::default()
            };
            let solver = FaerSpdSolver::for_block(&sub.pattern, opts, &counters);
            jobs.push((nodes, sub, b_rhs, solver));
        }

        let solve_block =
            |(nodes, sub, b_rhs, mut solver): Job| -> Result<SparseBlock, SolverError> {
                let bn = nodes.len();
                solver.analyze(&sub.pattern)?;
                let mut bx = vec![0.0; bn];
                solver
                    .factor_solve_analyzed(&sub, &b_rhs, &mut bx)
                    .map_err(|e| match e {
                        SolverError::ZeroPivot { row } if row < bn => {
                            SolverError::ZeroPivot { row: nodes[row] }
                        }
                        other => other,
                    })?;
                Ok(SparseBlock {
                    nodes,
                    solver,
                    rhs: b_rhs,
                    x: bx,
                })
            };

        let blocks: Vec<SparseBlock> = {
            #[cfg(feature = "faer-parallel")]
            if par_blocks {
                use rayon::prelude::*;
                jobs.into_par_iter()
                    .map(solve_block)
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                jobs.into_iter()
                    .map(solve_block)
                    .collect::<Result<Vec<_>, _>>()?
            }
            #[cfg(not(feature = "faer-parallel"))]
            {
                jobs.into_iter()
                    .map(solve_block)
                    .collect::<Result<Vec<_>, _>>()?
            }
        };

        for &(u, d) in &singles {
            x[u] = rhs[u] / d;
        }
        for p in &pairs {
            let y0 = rhs[p.u] / p.l00;
            let y1 = (rhs[p.v] - p.l10 * y0) / p.l11;
            let x1 = y1 / p.l11;
            let x0 = (y0 - p.l10 * x1) / p.l00;
            x[p.u] = x0;
            x[p.v] = x1;
        }
        for b in &blocks {
            for (&node, &val) in b.nodes.iter().zip(&b.x) {
                x[node] = val;
            }
        }

        Ok(Self {
            n,
            threads,
            singles,
            pairs,
            denses,
            blocks,
        })
    }

    /// Solve with the already-factored components for a new right-hand side.
    pub fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let _timer = spd_reuse::timer("faer.oneshot_solve");
        if rhs.len() != self.n || x.len() != self.n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        for &(u, d) in &self.singles {
            x[u] = rhs[u] / d;
        }
        for p in &self.pairs {
            let y0 = rhs[p.u] / p.l00;
            let y1 = (rhs[p.v] - p.l10 * y0) / p.l11;
            let x1 = y1 / p.l11;
            let x0 = (y0 - p.l10 * x1) / p.l00;
            x[p.u] = x0;
            x[p.v] = x1;
        }
        for d in &self.denses {
            d.solve(rhs, x);
        }

        for b in &mut self.blocks {
            for (dst, &node) in b.rhs.iter_mut().zip(&b.nodes) {
                *dst = rhs[node];
            }
        }

        let par_blocks =
            cfg!(feature = "faer-parallel") && self.threads > 1 && self.blocks.len() > 1;
        #[cfg(feature = "faer-parallel")]
        if par_blocks {
            use rayon::prelude::*;
            self.blocks
                .par_iter_mut()
                .try_for_each(|b| b.solver.solve(&b.rhs, &mut b.x))?;
        } else {
            for b in &mut self.blocks {
                b.solver.solve(&b.rhs, &mut b.x)?;
            }
        }
        #[cfg(not(feature = "faer-parallel"))]
        {
            let _ = par_blocks;
            for b in &mut self.blocks {
                b.solver.solve(&b.rhs, &mut b.x)?;
            }
        }

        for b in &self.blocks {
            for (&node, &val) in b.nodes.iter().zip(&b.x) {
                x[node] = val;
            }
        }
        Ok(())
    }
}

impl Drop for FaerOneShotSolver {
    fn drop(&mut self) {
        for block in &mut self.blocks {
            block.solver.park_block();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_spd::tests::grid;

    #[test]
    fn a_repeated_local_grid_keeps_its_analysis_and_its_bits() {
        let counters = std::sync::Arc::new(spd_reuse::Counters::default());
        let first = grid(12, 3);
        let mut second = first.clone();
        for value in &mut second.values {
            *value *= 1.25;
        }
        let rhs: Vec<f64> = (0..first.pattern.n).map(|i| (i % 5) as f64 - 2.0).collect();
        let solve = |matrix: &CsrMatrix| {
            let mut x = vec![0.0; rhs.len()];
            counters.install(|| {
                FaerOneShotSolver::factor_solve(matrix, &rhs, &mut x).unwrap();
            });
            x
        };
        let fresh = std::thread::scope(|s| s.spawn(|| solve(&second)).join().unwrap());
        assert_eq!(counters.work().analyses, 1);
        solve(&first);
        assert_eq!(counters.work().analyses, 2);
        let reused = solve(&second);
        assert_eq!(
            counters.work().analyses,
            2,
            "the pattern was analysed again"
        );
        assert_eq!(counters.stats().hits, 1);
        assert!(spd_reuse::bitwise_equal(&fresh, &reused));
    }

    #[test]
    fn oneshot_matches_monolithic_on_disconnected_blocks() {
        let a = grid(12, 3);
        let b = grid(8, 7);
        // Combine: 1 singleton, 1 pair, block a, 1 singleton, block b, plus zeroed off-diagonals.
        let n = 1 + 2 + a.pattern.n + 1 + b.pattern.n;
        let off_a = 3;
        let single2 = off_a + a.pattern.n;
        let off_b = single2 + 1;
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        // Row 0: singleton with a zero off-diagonal to row 1.
        col_idx.extend([0, 1]);
        values.extend([4.0, 0.0]);
        row_ptr.push(col_idx.len());
        // Row 1, 2: 2x2 SPD block [[5, -1.5], [-1.5, 4]].
        col_idx.extend([1, 2]);
        values.extend([5.0, -1.5]);
        row_ptr.push(col_idx.len());
        col_idx.push(2);
        values.push(4.0);
        row_ptr.push(col_idx.len());
        // Block a
        for i in 0..a.pattern.n {
            for k in a.pattern.row_ptr[i]..a.pattern.row_ptr[i + 1] {
                col_idx.push(off_a + a.pattern.col_idx[k]);
                values.push(a.values[k]);
            }
            if i == 0 {
                // Zero coupling across blocks (like a cut fringe edge).
                col_idx.push(single2);
                values.push(0.0);
            }
            row_ptr.push(col_idx.len());
        }
        // Singleton 2
        col_idx.push(single2);
        values.push(9.5);
        row_ptr.push(col_idx.len());
        // Block b
        for i in 0..b.pattern.n {
            for k in b.pattern.row_ptr[i]..b.pattern.row_ptr[i + 1] {
                col_idx.push(off_b + b.pattern.col_idx[k]);
                values.push(b.values[k]);
            }
            row_ptr.push(col_idx.len());
        }
        let mat = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        let rhs1: Vec<f64> = (0..n).map(|i| ((i % 13) as f64 - 6.0) * 0.7).collect();
        let rhs2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 1.3).collect();

        let mut mono = FaerSpdSolver::with_options(FaerOptions::default());
        mono.analyze(&mat.pattern).unwrap();
        let mut want1 = vec![0.0; n];
        let mut want2 = vec![0.0; n];
        mono.factor_solve_analyzed(&mat, &rhs1, &mut want1).unwrap();
        mono.solve(&rhs2, &mut want2).unwrap();

        let mut got1 = vec![0.0; n];
        let mut got2 = vec![0.0; n];
        let mut oneshot = FaerOneShotSolver::factor_solve(&mat, &rhs1, &mut got1).unwrap();
        oneshot.solve(&rhs2, &mut got2).unwrap();

        for (tag, want, got) in [("rhs1", &want1, &got1), ("rhs2", &want2, &got2)] {
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let diff = want
                .iter()
                .zip(got)
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                diff <= 1e-13 * scale,
                "{tag}: diff={diff:.3e} scale={scale:.3e}"
            );
        }
    }
}
