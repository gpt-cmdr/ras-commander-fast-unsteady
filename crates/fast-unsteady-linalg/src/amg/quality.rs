//! Opt-in, observe-only pair quality of the frozen aggregation (`FAST_UNSTEADY_AMG_QUALITY_LOG=1`).
//!
//! For two cells `i, j` joined by conductance `w_ij` in a symmetric M-matrix, with
//! `t_i = Σ_{k≠i} w_ik`, the pair quality `μ(i,j)` is at most
//!
//! ```text
//! κ_ij = max(t_i, t_j) / w_ij
//! ```
//!
//! for **every** non-negative storage on the diagonal (Wave 1 T5.8,
//! `codeQuality_le_storage_uniform`; exact arithmetic). `κ` reads off-diagonals only, so it moves
//! only when conductances do. It is evaluated directly from the current values: a bound built from
//! the ratio of new to old weights is not valid.
//!
//! Scope: the pairs of the **first pairwise pass on level 0**, fixed when the hierarchy is built.
//! It says nothing about the second pass, coarser levels or a convergence rate, and nothing here
//! feeds the rebuild policy. A face that wets where the build saw an exact zero already forces a
//! rebuild on this CPU path, so there is no separate counter for newly wet unaggregated cells.

use super::{SymCsr, UNAGGREGATED, pairwise_aggregate};
use std::sync::OnceLock;

/// Growth factors `γ` for which violations of `κ > max(4, γ·κ_at_build)` are counted.
pub const PAIR_QUALITY_GAMMAS: [f64; 3] = [1.5, 2.0, 4.0];
/// The floor of the violation threshold (the aggregation quality limit used on the GPU path).
const QUALITY_FLOOR: f64 = 4.0;

/// The T5 bound `max(t_i, t_j) / w_ij`. `None` when both cells are uncoupled (all faces dry);
/// infinite when the pair's own face is closed while either cell still has a coupling.
pub fn pair_conductance_bound(t_i: f64, t_j: f64, w_ij: f64) -> Option<f64> {
    let t = t_i.max(t_j);
    if t <= 0.0 {
        None
    } else if w_ij > 0.0 {
        Some(t / w_ij)
    } else {
        Some(f64::INFINITY)
    }
}

/// Distribution of the bound over the frozen pairs at one set of conductances.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairQuality {
    /// Frozen pass-1 pairs.
    pub pairs: usize,
    /// Pairs with no coupling at all, left out of the distribution.
    pub all_dry: usize,
    /// Pairs next to a positive off-diagonal, where the theorem does not apply; left out too.
    pub outside_hypotheses: usize,
    /// Pairs whose face closed (infinite bound).
    pub unbounded: usize,
    pub median: f64,
    pub p99: f64,
    pub max: f64,
    /// Largest `κ / κ_at_build`.
    pub max_growth: f64,
    /// Pairs with `κ > max(4, γ·κ_at_build)` for each of [`PAIR_QUALITY_GAMMAS`].
    pub violations: [usize; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Bound {
    AllDry,
    OutsideHypotheses,
    Kappa(f64),
}

fn pair_bounds(a: &SymCsr, pairs: &[(u32, u32)]) -> Vec<Bound> {
    let row = |i: usize| a.row_ptr[i] as usize..a.row_ptr[i + 1] as usize;
    // `t_i`, or `None` for a row with a positive off-diagonal.
    let total = |i: usize| {
        a.off_val[row(i)]
            .iter()
            .try_fold(0.0, |t, &v| (v <= 0.0).then_some(t - v))
    };
    pairs
        .iter()
        .map(|&(i, j)| {
            let (i, j) = (i as usize, j as usize);
            let (Some(t_i), Some(t_j)) = (total(i), total(j)) else {
                return Bound::OutsideHypotheses;
            };
            let w = row(i)
                .find(|&k| a.col_idx[k] as usize == j)
                .map_or(0.0, |k| -a.off_val[k]);
            pair_conductance_bound(t_i, t_j, w).map_or(Bound::AllDry, Bound::Kappa)
        })
        .collect()
}

fn summarize(current: &[Bound], reference: &[Bound]) -> PairQuality {
    let mut quality = PairQuality {
        pairs: current.len(),
        ..PairQuality::default()
    };
    let mut kappas = Vec::with_capacity(current.len());
    for (&now, &built) in current.iter().zip(reference) {
        let kappa = match now {
            Bound::AllDry => {
                quality.all_dry += 1;
                continue;
            }
            Bound::OutsideHypotheses => {
                quality.outside_hypotheses += 1;
                continue;
            }
            Bound::Kappa(kappa) => kappa,
        };
        kappas.push(kappa);
        quality.unbounded += usize::from(kappa.is_infinite());
        let Bound::Kappa(built) = built else {
            continue;
        };
        quality.max_growth = quality.max_growth.max(kappa / built);
        for (count, gamma) in quality.violations.iter_mut().zip(PAIR_QUALITY_GAMMAS) {
            *count += usize::from(kappa > QUALITY_FLOOR.max(gamma * built));
        }
    }
    kappas.sort_unstable_by(f64::total_cmp);
    if let Some(&max) = kappas.last() {
        quality.median = kappas[(kappas.len() - 1) / 2];
        quality.p99 = kappas[(kappas.len() - 1) * 99 / 100];
        quality.max = max;
    }
    quality
}

/// `FAST_UNSTEADY_AMG_QUALITY_LOG=1`, read once.
pub(super) fn env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FAST_UNSTEADY_AMG_QUALITY_LOG").is_ok_and(|v| v.trim() == "1")
    })
}

/// The pairs of one hierarchy and their bounds, at build and now.
pub(super) struct QualityLog {
    pairs: Vec<(u32, u32)>,
    reference: Vec<Bound>,
    pub(super) current: PairQuality,
    /// How the hierarchy reached its present values.
    pub(super) factor: &'static str,
}

impl QualityLog {
    /// `a` is level 0 of a freshly built hierarchy. The first pairwise pass is repeated on it
    /// (it is deterministic), so the build itself is untouched. `coarsened` is false when the
    /// system is solved directly and has no aggregation to watch.
    pub(super) fn new(a: &SymCsr, beta: f64, coarsened: bool) -> Self {
        let mut pairs = Vec::new();
        if coarsened {
            let (agg, count) = pairwise_aggregate(a, beta);
            let mut first = vec![UNAGGREGATED; count];
            for (i, &id) in agg.iter().enumerate() {
                if id == UNAGGREGATED {
                    continue;
                }
                match first[id as usize] {
                    UNAGGREGATED => first[id as usize] = i as u32,
                    partner => pairs.push((partner, i as u32)),
                }
            }
        }
        let reference = pair_bounds(a, &pairs);
        let current = summarize(&reference, &reference);
        Self {
            pairs,
            reference,
            current,
            factor: "build",
        }
    }

    /// Re-evaluate after the level-0 values changed.
    pub(super) fn update(&mut self, a: &SymCsr) {
        self.current = summarize(&pair_bounds(a, &self.pairs), &self.reference);
        self.factor = "galerkin";
    }

    /// One stderr line per solve, so the bounds can be set beside the iteration counts.
    pub(super) fn log(&self, n: usize, steps_since_rebuild: usize, iters: usize, residual: f64) {
        let q = &self.current;
        if q.pairs == 0 {
            return;
        }
        eprintln!(
            "amg-quality n={n} factor={} steps_since_rebuild={steps_since_rebuild} \
             fcg_iters={iters} rel_res={residual:.3e} pairs={} all_dry={} outside={} \
             unbounded={} kappa_p50={:.4e} kappa_p99={:.4e} kappa_max={:.4e} max_growth={:.4e} \
             viol_g1.5={} viol_g2={} viol_g4={}",
            self.factor,
            q.pairs,
            q.all_dry,
            q.outside_hypotheses,
            q.unbounded,
            q.median,
            q.p99,
            q.max,
            q.max_growth,
            q.violations[0],
            q.violations[1],
            q.violations[2],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{perturb_off_diagonals, poisson_2d};
    use super::super::{AmgOptions, AmgSpdSolver};
    use super::*;
    use crate::{CsrMatrix, CsrPattern, LinearSolver};

    /// `diag(storage) + graph Laplacian` of `edges` (ascending, `i < j`) as upper-triangular CSR.
    /// A zero weight keeps its slot, as a dried face does in the engine's fixed pattern.
    fn graph(storage: &[f64], edges: &[(usize, usize, f64)]) -> CsrMatrix {
        let n = storage.len();
        let mut diagonal = storage.to_vec();
        for &(i, j, w) in edges {
            diagonal[i] += w;
            diagonal[j] += w;
        }
        let (mut row_ptr, mut col_idx, mut values) = (vec![0], Vec::new(), Vec::new());
        for (row, &d) in diagonal.iter().enumerate() {
            col_idx.push(row);
            values.push(d);
            for &(_, j, w) in edges.iter().filter(|e| e.0 == row) {
                col_idx.push(j);
                values.push(-w);
            }
            row_ptr.push(col_idx.len());
        }
        CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        }
    }

    fn sym(matrix: &CsrMatrix) -> SymCsr {
        SymCsr::from_upper_mapped(matrix).unwrap().0
    }

    /// The aggregation quality the code computes: `hmean(a_ii, a_jj) / (w + hmean(s_i, s_j))`.
    fn code_quality(storage: [f64; 2], t: [f64; 2], w: f64) -> f64 {
        let hmean = |x: f64, y: f64| if x + y > 0.0 { x * y / (x + y) } else { 0.0 };
        hmean(storage[0] + t[0], storage[1] + t[1]) / (w + hmean(storage[0], storage[1]))
    }

    const EDGES: [(usize, usize, f64); 4] = [(0, 1, 1.0), (0, 3, 0.5), (1, 2, 3.0), (2, 3, 2.0)];

    #[test]
    fn bound_matches_the_t5_formula_on_two_and_four_cells() {
        // Two cells: the pair's face is each cell's only coupling.
        let two = sym(&graph(&[1.0, 0.0], &[(0, 1, 7.0)]));
        assert_eq!(pair_bounds(&two, &[(0, 1)]), [Bound::Kappa(1.0)]);
        // Four cells: t = [1.5, 4, 5, 2.5].
        let four = sym(&graph(&[1.0; 4], &EDGES));
        assert_eq!(
            pair_bounds(&four, &[(0, 1), (2, 3)]),
            [Bound::Kappa(4.0), Bound::Kappa(2.5)]
        );
    }

    /// One weight collapses while every other stays: the largest new/old ratio is 1, but the
    /// pair's bound goes from 4 to 3001. Only the direct evaluation sees it.
    #[test]
    fn collapsed_pair_weight_is_seen_by_the_direct_bound() {
        let edges = |w| [(0, 1, w), (1, 2, 3.0)];
        let built = pair_bounds(&sym(&graph(&[1.0; 3], &edges(1.0))), &[(0, 1)]);
        let now = pair_bounds(&sym(&graph(&[1.0; 3], &edges(0.001))), &[(0, 1)]);
        assert_eq!(built, [Bound::Kappa(4.0)]);
        let quality = summarize(&now, &built);
        assert!((quality.max - 3001.0).abs() < 1e-9);
        assert!((quality.max_growth - 750.25).abs() < 1e-9);
        assert_eq!(quality.violations, [1, 1, 1]);
    }

    #[test]
    fn bound_ignores_storage_and_covers_the_code_quality() {
        let t = [1.5, 4.0, 5.0, 2.5];
        let pairs = [(0u32, 1u32), (2, 3)];
        let expected = pair_bounds(&sym(&graph(&[1.0; 4], &EDGES)), &pairs);
        let levels = [0.0, 1e-12, 1.0, 1e6, 1e12];
        for &a in &levels {
            for &b in &levels {
                let storage = [a, b, b, a];
                let bounds = pair_bounds(&sym(&graph(&storage, &EDGES)), &pairs);
                assert_eq!(bounds, expected, "storage {storage:?}");
                for (&(i, j), bound) in pairs.iter().zip(&bounds) {
                    let (i, j) = (i as usize, j as usize);
                    let w = EDGES.iter().find(|e| (e.0, e.1) == (i, j)).unwrap().2;
                    let mu = code_quality([storage[i], storage[j]], [t[i], t[j]], w);
                    let Bound::Kappa(kappa) = *bound else {
                        panic!("unbounded pair");
                    };
                    assert!(mu <= kappa * (1.0 + 1e-12), "mu {mu} > kappa {kappa}");
                }
            }
        }
    }

    #[test]
    fn closed_and_dry_pairs_and_positive_couplings_are_set_apart() {
        assert_eq!(pair_conductance_bound(0.0, 0.0, 0.0), None);
        assert_eq!(pair_conductance_bound(0.0, 2.0, 0.0), Some(f64::INFINITY));
        let built = [Bound::Kappa(1.0), Bound::Kappa(1.0), Bound::Kappa(1.0)];
        let now = [
            Bound::Kappa(f64::INFINITY),
            Bound::AllDry,
            Bound::OutsideHypotheses,
        ];
        let quality = summarize(&now, &built);
        assert_eq!(
            (
                quality.unbounded,
                quality.all_dry,
                quality.outside_hypotheses
            ),
            (1, 1, 1)
        );
        assert_eq!(quality.violations, [1, 1, 1]);
        let positive = sym(&graph(&[5.0; 3], &[(0, 1, 1.0), (1, 2, -1.0)]));
        assert_eq!(
            pair_bounds(&positive, &[(0, 1)]),
            [Bound::OutsideHypotheses]
        );
    }

    #[test]
    fn solver_reports_the_frozen_pair_through_both_refreshes() {
        let mut solver = AmgSpdSolver::with_options(AmgOptions {
            coarsest_size: 1,
            ..AmgOptions::default()
        });
        solver.set_quality_log(true);
        let first = graph(&[1.0, 2.0], &[(0, 1, 7.0)]);
        solver.analyze(&first.pattern).unwrap();
        let mut x = [0.0; 2];
        solver.factor_solve(&first, &[1.0, 0.0], &mut x).unwrap();
        let built = *solver.pair_quality().unwrap();
        assert_eq!((built.pairs, built.max), (1, 1.0));
        // Storage only (diagonal refresh): the bound cannot move.
        let wetter = graph(&[1e12, 0.0], &[(0, 1, 7.0)]);
        solver.factor_solve(&wetter, &[1.0, 0.0], &mut x).unwrap();
        assert_eq!(solver.diag_refreshes(), 1);
        assert_eq!(*solver.pair_quality().unwrap(), built);
        // Conductance change (frozen-P Galerkin refresh): the pair is re-evaluated.
        let closed = graph(&[1.0, 2.0], &[(0, 1, 0.0)]);
        solver.factor_solve(&closed, &[1.0, 0.0], &mut x).unwrap();
        assert_eq!(solver.galerkin_refreshes(), 1);
        let dry = *solver.pair_quality().unwrap();
        assert_eq!((dry.pairs, dry.all_dry), (1, 1));
    }

    #[test]
    fn logging_leaves_solutions_and_the_rebuild_policy_unchanged() {
        let base = poisson_2d(48, 0.2);
        let n = base.pattern.n;
        let rhs: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64 * 0.017).sin()).collect();
        let options = AmgOptions {
            freeze_steps: 5,
            ..AmgOptions::default()
        };
        let mut plain = AmgSpdSolver::with_options(options);
        let mut logged = AmgSpdSolver::with_options(options);
        plain.set_quality_log(false);
        logged.set_quality_log(true);
        plain.analyze(&base.pattern).unwrap();
        logged.analyze(&base.pattern).unwrap();
        for step in 0..12 {
            // Steps 9.. include a conductance shock that exercises the rebuild paths.
            let matrix = perturb_off_diagonals(&base, step, step == 9);
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            plain.factor_solve(&matrix, &rhs, &mut a).unwrap();
            logged.factor_solve(&matrix, &rhs, &mut b).unwrap();
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(plain.last_iterations(), logged.last_iterations());
            assert_eq!(plain.full_builds(), logged.full_builds());
            assert_eq!(plain.galerkin_refreshes(), logged.galerkin_refreshes());
        }
        assert!(plain.pair_quality().is_none());
        assert!(logged.pair_quality().unwrap().pairs > n / 4);
        assert!(logged.full_builds() > 1 && logged.galerkin_refreshes() > 0);
    }
}
