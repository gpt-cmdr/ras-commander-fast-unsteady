// A 1-ring Schur–Collatz comparison vector for the actual stored matrix.
// The PCG recurrence is never trusted as a bound on b-Ax.
#[derive(Clone, Copy, Default)]
struct RowBound {
    margin: f64,
    residual: f64,
}

struct System<'a> {
    adjacency: &'a Adjacency,
    upper: &'a [f64],
    values: &'a [f64],
    diagonal: &'a [f64],
    rhs: &'a [f64],
    parallel: bool,
}

impl System<'_> {
    #[inline]
    fn value(&self, k: usize) -> f64 {
        if self.values.is_empty() {
            self.upper[self.adjacency.src[k] as usize]
        } else {
            self.values[k]
        }
    }

    fn row_bound(&self, i: usize, x: &[f64]) -> Option<RowBound> {
        let d = self.diagonal[i];
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        let mut sum = d * x[i];
        let mut mag = sum.abs() + self.rhs[i].abs();
        let mut off = 0.0;
        let row = self.adjacency.row(i);
        // At most u32::MAX terms. For round-to-nearest, the usual dot error
        // gamma_(n+2) times the absolute sum is covered twice over, including
        // accumulation of the magnitude itself. Add an absolute underflow
        // allowance per operation. Nonfinite intermediates cannot certify.
        let pad = (2.0 * row.len() as f64 + 32.0) * f64::EPSILON;
        let tiny = (row.len() as f64 + 2.0) * f64::MIN_POSITIVE;
        for k in row {
            let a = self.value(k);
            if a > 0.0 {
                return None;
            }
            off -= a;
            let term = a * x[self.adjacency.col[k] as usize];
            sum += term;
            mag += term.abs();
        }
        let margin = ((d - off) - (pad * (d + off) + tiny)).next_down();
        let residual = ((self.rhs[i] - sum).abs() + (pad * mag + tiny)).next_up();
        (margin.is_finite() && residual.is_finite()).then_some(RowBound { margin, residual })
    }

    fn certified(
        &self,
        x: &[f64],
        tol: f64,
        bounds: &mut [RowBound],
        lift: &mut [f64],
        done: &mut [[f64; 2]],
    ) -> bool {
        if !(tol > 0.0 && tol.is_finite()) {
            return false;
        }
        let [bad, weak] = blocks!(self.parallel, done, (bounds), |b: usize,
                                                                  (chunk,): (
            &mut [RowBound],
        )| {
            let mut weak = 0.0;
            for (j, r) in chunk.iter_mut().enumerate() {
                let i = b * BLOCK + j;
                let Some(row) = self.row_bound(i, x) else {
                    return [1.0, 0.0];
                };
                *r = row;
                if row.margin < 0.1 * self.diagonal[i] {
                    weak = 1.0;
                } else if row.residual >= (tol * row.margin).next_down() {
                    return [1.0, 0.0];
                }
            }
            [0.0, weak]
        });
        if bad != 0.0 {
            return false;
        }
        if weak == 0.0 {
            return true;
        }

        // Slivers form an independent set. With no geometry in LinearSolver,
        // use the diagonal as the scale for detecting a weak row. Smallest
        // margin wins, then smallest row index. No floor on storage.
        let [bad, delta] = blocks!(
            self.parallel,
            done,
            (lift),
            |b: usize, (chunk,): (&mut [f64],)| {
                let mut delta = 0.0_f64;
                for (offset, l) in chunk.iter_mut().enumerate() {
                    let i = b * BLOCK + offset;
                    let r = bounds[i];
                    *l = 0.0;
                    if r.margin >= 0.1 * self.diagonal[i] {
                        continue;
                    }
                    let selected = !self.adjacency.row(i).any(|k| {
                        let j = self.adjacency.col[k] as usize;
                        self.value(k) < 0.0
                            && bounds[j].margin < 0.1 * self.diagonal[j]
                            && (bounds[j].margin, j) < (r.margin, i)
                    });
                    if selected {
                        // Cover even a slightly negative lower bound on the row
                        // sum, since the common comparison radius is at most tol.
                        let deficit = (-r.margin).max(0.0);
                        *l = ((r.residual + (deficit * tol).next_up()).next_up()
                            / self.diagonal[i])
                            .next_up();
                        delta = delta.max(*l);
                    } else if r.margin <= 0.0 {
                        // Strict inv_s < 0 rejection, even at exactly zero residual.
                        return [1.0, 0.0];
                    }
                }
                [0.0, delta]
            }
        );
        if bad != 0.0 || delta >= tol {
            return false;
        }
        // v = rho*1 + lift. On the remaining rows require A v > |r|.
        // A is a Z-matrix, so this positive supersolution implies inverse
        // positivity and |error| < v <= tol. Test by multiplication, avoiding
        // a rounded reciprocal of the storage margin.
        let rho = (tol - delta).next_down();
        if rho <= 0.0 {
            return false;
        }
        let accepts = |i: usize| {
            if lift[i] > 0.0 {
                return true;
            }
            let mut need = bounds[i].residual;
            for k in self.adjacency.row(i) {
                let l = lift[self.adjacency.col[k] as usize];
                if l > 0.0 {
                    need = (need + (-self.value(k) * l).next_up()).next_up();
                }
            }
            need < (rho * bounds[i].margin).next_down()
        };
        #[cfg(feature = "amg-parallel")]
        if self.parallel {
            use rayon::prelude::*;
            return (0..x.len())
                .into_par_iter()
                .with_min_len(BLOCK)
                .all(accepts);
        }
        (0..x.len()).all(accepts)
    }

    /// Independent fcert-style two-sided enclosure, with each operation
    /// rounded outward. A failed audit means the enclosure was not proved.
    fn audit(&self, x: &[f64], tol: f64, lift: &[f64]) -> bool {
        let base = (tol - lift.iter().copied().fold(0.0, f64::max)) * 0.999;
        let endpoint = |i: usize, sign: f64| sign * x[i] + (base + lift[i] * 1.001);
        base > 0.0
            && (0..x.len()).all(|i| {
                [1.0, -1.0].into_iter().all(|sign| {
                    let hi = endpoint(i, sign);
                    if !(hi > sign * x[i] && (hi - sign * x[i]).next_up() < tol) {
                        return false;
                    }
                    let mut lower = (self.diagonal[i] * hi).next_down();
                    for k in self.adjacency.row(i) {
                        let a = self.value(k);
                        if a > 0.0 {
                            return false;
                        }
                        lower = (lower
                            + (a * endpoint(self.adjacency.col[k] as usize, sign)).next_down())
                        .next_down();
                    }
                    lower > sign * self.rhs[i]
                })
            })
    }
}
