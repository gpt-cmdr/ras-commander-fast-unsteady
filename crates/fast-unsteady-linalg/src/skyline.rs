//! Profile (skyline) storage and an LU factorisation without pivoting.
//!
//! This is the textbook variable-band method (Doolittle LU on an unsymmetric profile; e.g.
//! Bathe, *Finite Element Procedures*, the active-column solver), written from public
//! descriptions. It is a **reference stub**: it is correct, but its floating-point operation
//! order has not been matched to the native in-house skyline elimination, so it carries no parity
//! claim. P1 replaces or qualifies it against prose specifications.
//!
//! Storage: for each row `i`, the lower profile `a[i][fc[i]..=i]` (diagonal included); for each
//! column `j`, the upper profile `a[fr[j]..j][j]` (diagonal excluded). LU without pivoting keeps
//! fill-in inside this profile.

// Profile arithmetic reads clearest with explicit row/column indices.
#![allow(clippy::needless_range_loop)]

use crate::{CsrMatrix, CsrPattern, LinearSolver, SolverError};

#[derive(Debug, Clone, PartialEq)]
pub struct SkylineMatrix {
    pub n: usize,
    /// First stored column of each row's lower profile.
    pub first_col: Vec<usize>,
    /// First stored row of each column's upper profile.
    pub first_row: Vec<usize>,
    lower_start: Vec<usize>,
    upper_start: Vec<usize>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl SkylineMatrix {
    /// The profile that contains a CSR pattern. The diagonal must be present in every row.
    pub fn from_pattern(p: &CsrPattern) -> Result<Self, SolverError> {
        p.validate()?;
        let n = p.n;
        let mut first_col: Vec<usize> = (0..n).collect();
        let mut first_row: Vec<usize> = (0..n).collect();
        for i in 0..n {
            let row = &p.col_idx[p.row_ptr[i]..p.row_ptr[i + 1]];
            if row.binary_search(&i).is_err() {
                return Err(SolverError::Pattern(format!(
                    "row {i} has no diagonal entry"
                )));
            }
            for &j in row {
                if j < i {
                    first_col[i] = first_col[i].min(j);
                } else if j > i {
                    first_row[j] = first_row[j].min(i);
                }
            }
        }
        let mut lower_start = Vec::with_capacity(n + 1);
        let mut upper_start = Vec::with_capacity(n + 1);
        let (mut l, mut u) = (0, 0);
        for k in 0..n {
            lower_start.push(l);
            upper_start.push(u);
            l += k - first_col[k] + 1;
            u += k - first_row[k];
        }
        lower_start.push(l);
        upper_start.push(u);
        Ok(Self {
            n,
            first_col,
            first_row,
            lower_start,
            upper_start,
            lower: vec![0.0; l],
            upper: vec![0.0; u],
        })
    }

    /// Stored entries (lower and upper profile together).
    pub fn profile_len(&self) -> usize {
        self.lower.len() + self.upper.len()
    }

    fn lo(&self, i: usize, j: usize) -> usize {
        self.lower_start[i] + (j - self.first_col[i])
    }

    fn up(&self, i: usize, j: usize) -> usize {
        self.upper_start[j] + (i - self.first_row[j])
    }

    /// Entry (i, j); zero outside the profile.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if j <= i {
            if j >= self.first_col[i] {
                self.lower[self.lo(i, j)]
            } else {
                0.0
            }
        } else if i >= self.first_row[j] {
            self.upper[self.up(i, j)]
        } else {
            0.0
        }
    }

    /// Sets entry (i, j), which must lie in the profile.
    pub fn set(&mut self, i: usize, j: usize, v: f64) -> Result<(), SolverError> {
        if j <= i {
            if j < self.first_col[i] {
                return Err(SolverError::Pattern(format!(
                    "({i},{j}) outside the profile"
                )));
            }
            let k = self.lo(i, j);
            self.lower[k] = v;
        } else {
            if i < self.first_row[j] {
                return Err(SolverError::Pattern(format!(
                    "({i},{j}) outside the profile"
                )));
            }
            let k = self.up(i, j);
            self.upper[k] = v;
        }
        Ok(())
    }

    /// Zeroes the profile and scatters a CSR matrix with a contained pattern into it.
    pub fn load(&mut self, m: &CsrMatrix) -> Result<(), SolverError> {
        if m.pattern.n != self.n {
            return Err(SolverError::DimensionMismatch("matrix order".into()));
        }
        self.lower.iter_mut().for_each(|v| *v = 0.0);
        self.upper.iter_mut().for_each(|v| *v = 0.0);
        let p = &m.pattern;
        for i in 0..p.n {
            for k in p.row_ptr[i]..p.row_ptr[i + 1] {
                self.set(i, p.col_idx[k], m.values[k])?;
            }
        }
        Ok(())
    }

    /// In-place Doolittle LU (unit lower L, upper U) without pivoting.
    pub fn factor_in_place(&mut self) -> Result<(), SolverError> {
        let n = self.n;
        for i in 0..n {
            // Row i of L.
            for j in self.first_col[i]..i {
                let k0 = self.first_col[i].max(self.first_row[j]);
                let mut s = self.lower[self.lo(i, j)];
                for k in k0..j {
                    s -= self.lower[self.lo(i, k)] * self.get(k, j);
                }
                let d = self.lower[self.lo(j, j)];
                let at = self.lo(i, j);
                self.lower[at] = s / d;
            }
            // Row i of U (diagonal, then the columns whose profile reaches row i).
            for j in i..n {
                if j > i && self.first_row[j] > i {
                    continue;
                }
                let k0 = self.first_col[i].max(self.first_row[j]);
                let mut s = self.get(i, j);
                for k in k0..i {
                    s -= self.lower[self.lo(i, k)] * self.get(k, j);
                }
                self.set(i, j, s)?;
            }
            let d = self.lower[self.lo(i, i)];
            if d == 0.0 || !d.is_finite() {
                return Err(SolverError::ZeroPivot { row: i });
            }
        }
        Ok(())
    }

    /// Solves L U x = b with a factorised profile.
    pub fn solve_factored(&self, b: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        let n = self.n;
        if b.len() != n || x.len() != n {
            return Err(SolverError::DimensionMismatch("vector length".into()));
        }
        x.copy_from_slice(b);
        for i in 0..n {
            let mut s = x[i];
            for k in self.first_col[i]..i {
                s -= self.lower[self.lo(i, k)] * x[k];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                if self.first_row[j] <= i {
                    s -= self.upper[self.up(i, j)] * x[j];
                }
            }
            x[i] = s / self.lower[self.lo(i, i)];
        }
        Ok(())
    }
}

/// [`LinearSolver`] over [`SkylineMatrix`].
#[derive(Debug, Default)]
pub struct SkylineSolver {
    matrix: Option<SkylineMatrix>,
    pattern: Option<CsrPattern>,
    factored: bool,
}

impl SkylineSolver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl LinearSolver for SkylineSolver {
    fn name(&self) -> &'static str {
        "skyline-reference"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        self.matrix = Some(SkylineMatrix::from_pattern(pattern)?);
        self.pattern = Some(pattern.clone());
        self.factored = false;
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        if self.pattern.as_ref() != Some(&matrix.pattern) {
            return Err(SolverError::OutOfOrder("factor: pattern was not analysed"));
        }
        let m = self.matrix.as_mut().expect("analysed");
        m.load(matrix)?;
        m.factor_in_place()?;
        self.factored = true;
        Ok(())
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        if !self.factored {
            return Err(SolverError::OutOfOrder("solve before factor"));
        }
        self.matrix
            .as_ref()
            .expect("factored")
            .solve_factored(rhs, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{banded, max_residual};

    #[test]
    fn solves_banded_system() {
        let a = banded(40, 3);
        let b: Vec<f64> = (0..40).map(|i| (i as f64).sin()).collect();
        let mut s = SkylineSolver::new();
        s.analyze(&a.pattern).unwrap();
        s.factor(&a).unwrap();
        let mut x = vec![0.0; 40];
        s.solve(&b, &mut x).unwrap();
        assert!(max_residual(&a, &x, &b) < 1e-12);
    }

    #[test]
    fn reuses_analysis_for_new_values() {
        let mut a = banded(25, 2);
        let mut s = SkylineSolver::new();
        s.analyze(&a.pattern).unwrap();
        for scale in [1.0, 2.0, 0.5] {
            a.values.iter_mut().for_each(|v| *v *= scale);
            s.factor(&a).unwrap();
            let b = vec![1.0; 25];
            let mut x = vec![0.0; 25];
            s.solve(&b, &mut x).unwrap();
            assert!(max_residual(&a, &x, &b) < 1e-12);
        }
    }

    #[test]
    fn irregular_profile() {
        // An arrow-like pattern: a coupling row/column at the end (as a junction might add).
        let n = 8;
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            d[i * n + i] = 10.0 + i as f64;
            if i + 1 < n {
                d[i * n + i + 1] = -1.0;
                d[(i + 1) * n + i] = -2.0;
            }
            d[(n - 1) * n + i] += 0.5;
            d[i * n + (n - 1)] += 0.25;
        }
        let a = CsrMatrix::from_dense(n, &d);
        let mut s = SkylineSolver::new();
        s.analyze(&a.pattern).unwrap();
        s.factor(&a).unwrap();
        let b: Vec<f64> = (0..n).map(|i| i as f64 - 3.0).collect();
        let mut x = vec![0.0; n];
        s.solve(&b, &mut x).unwrap();
        assert!(max_residual(&a, &x, &b) < 1e-12);
    }

    #[test]
    fn refuses_missing_diagonal_and_zero_pivot() {
        let p = CsrPattern {
            n: 2,
            row_ptr: vec![0, 1, 2],
            col_idx: vec![1, 0],
        };
        assert!(matches!(
            SkylineMatrix::from_pattern(&p),
            Err(SolverError::Pattern(_))
        ));
        let a = CsrMatrix::from_dense(2, &[0.0, 1.0, 1.0, 0.0]);
        let mut s = SkylineSolver::new();
        s.analyze(&a.pattern).unwrap();
        assert_eq!(s.factor(&a), Err(SolverError::ZeroPivot { row: 0 }));
    }

    #[test]
    fn solve_before_factor_is_an_error() {
        let mut s = SkylineSolver::new();
        let mut x = [0.0];
        assert!(matches!(
            s.solve(&[1.0], &mut x),
            Err(SolverError::OutOfOrder(_))
        ));
    }
}
