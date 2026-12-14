//! Single-precision skyline elimination in the order specified for the HEC-RAS 7.0.2 classic 1D
//! finite-difference solver (prose spec `specs/P1-03-skyline-solver.md`, sections 2-5).
//!
//! The profile is **not** computed here: it is read from the geometry preprocessor's
//! `Geometry/GeomPreprocess/Skyline` group (`IDIA`, `ILEFT`, `IHIGH`, `IRIGHT`, `ICSPRW`,
//! `ICIDX`, `ICSP`; all one-based) and validated.
//!
//! Arithmetic contract (needed for bitwise parity):
//! - every element, multiplier, product and sum is `f32`;
//! - each update is a rounded multiply followed by a rounded subtract (`a - b * c`); Rust never
//!   contracts these into FMA, and no `mul_add` is used anywhere in this module;
//! - natural row order, no pivoting, no scaling, structural zeros skipped, multipliers left in
//!   place (the lower triangle is stale after elimination and never read again).
//!
//! The release binary is checked for FMA instructions by `harness/check_no_fma.ps1`.

// Index arithmetic on one-based Fortran-style arrays reads clearest with explicit loops.
#![allow(clippy::needless_range_loop)]

use std::fmt;

/// Errors in the preprocessor's skyline arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileError(pub String);

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "skyline profile: {}", self.0)
    }
}

impl std::error::Error for ProfileError {}

/// The skyline profile as written by the geometry preprocessor, converted to zero-based
/// indexing internally. Row and column numbers in the public API are **one-based**, as in the
/// spec, so that tests and diagnostics read like the specification.
#[derive(Debug, Clone, PartialEq)]
pub struct SkylineProfile {
    n: usize,
    /// Packed position of each diagonal, zero-based (IDIA - 1).
    dia: Vec<usize>,
    left: Vec<usize>,
    high: Vec<usize>,
    right: Vec<usize>,
    /// Far-coupled columns (one-based) per row.
    far: Vec<Vec<usize>>,
    len: usize,
}

fn nonneg(name: &str, v: &[i32]) -> Result<Vec<usize>, ProfileError> {
    v.iter()
        .enumerate()
        .map(|(i, &x)| {
            usize::try_from(x)
                .map_err(|_| ProfileError(format!("{name}[{}] = {x} is negative", i + 1)))
        })
        .collect()
}

impl SkylineProfile {
    /// Builds and validates the profile from the preprocessor arrays (one-based values).
    #[allow(clippy::too_many_arguments)]
    pub fn from_preprocessor(
        nrow: usize,
        idia: &[i32],
        ileft: &[i32],
        ihigh: &[i32],
        iright: &[i32],
        icsprw: &[i32],
        icidx: &[i32],
        icsp: &[i32],
    ) -> Result<Self, ProfileError> {
        let n = nrow;
        for (name, v) in [
            ("IDIA", idia),
            ("ILEFT", ileft),
            ("IHIGH", ihigh),
            ("IRIGHT", iright),
            ("ICSPRW", icsprw),
        ] {
            if v.len() != n {
                return Err(ProfileError(format!(
                    "{name} has {} entries, NROW is {n}",
                    v.len()
                )));
            }
        }
        let dia1 = nonneg("IDIA", idia)?;
        let left = nonneg("ILEFT", ileft)?;
        let high = nonneg("IHIGH", ihigh)?;
        let right = nonneg("IRIGHT", iright)?;
        let rw = nonneg("ICSPRW", icsprw)?;
        let cidx = nonneg("ICIDX", icidx)?;
        let csp = nonneg("ICSP", icsp)?;
        // Layout check (spec section 3): row i holds IHIGH[i] upper elements of column i, the
        // diagonal, then ILEFT[i] lower elements of row i, contiguously.
        let mut pos = 0usize;
        for i in 0..n {
            let d = pos + high[i] + 1; // one-based diagonal position
            if dia1[i] != d {
                return Err(ProfileError(format!(
                    "IDIA[{}] = {} but the packed layout puts the diagonal at {d}",
                    i + 1,
                    dia1[i]
                )));
            }
            pos = d + left[i];
            if left[i] > i || high[i] > i {
                return Err(ProfileError(format!(
                    "row {} reaches outside the matrix",
                    i + 1
                )));
            }
        }
        let mut far = Vec::with_capacity(n);
        for i in 0..n {
            let g = rw[i];
            if g == 0 || g >= cidx.len() {
                return Err(ProfileError(format!(
                    "ICSPRW[{}] = {g} outside ICIDX",
                    i + 1
                )));
            }
            let (a, b) = (cidx[g - 1], cidx[g]);
            if a == 0 || b < a || b - 1 > csp.len() {
                return Err(ProfileError(format!(
                    "ICIDX group {g} = {a}..{b} outside ICSP"
                )));
            }
            let cols: Vec<usize> = csp[a - 1..b - 1].to_vec();
            far.push(cols);
        }
        let s = Self {
            n,
            dia: dia1.iter().map(|d| d - 1).collect(),
            left,
            high,
            right,
            far,
            len: pos,
        };
        // Far columns must lie in the profile. Dense IRIGHT columns may reach outside it: such
        // elements read as zero (spec section 3) and are skipped by the plan. JH g03 row 8
        // (a junction flow row) has IRIGHT = 2 but no stored (8,10).
        for i in 1..=n {
            for &c in &s.far[i - 1] {
                if c == 0 || c > n || c <= i || s.index(i, c).is_none() {
                    return Err(ProfileError(format!(
                        "far column {c} of row {i} is outside the profile"
                    )));
                }
            }
        }
        Ok(s)
    }

    /// Number of equations.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Length of the packed value array (`ILEFT[N] + IDIA[N]`).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Zero-based packed index of one-based (row, column), or `None` outside the profile.
    #[inline]
    pub fn index(&self, r: usize, c: usize) -> Option<usize> {
        debug_assert!(r >= 1 && c >= 1 && r <= self.n && c <= self.n);
        if c == r {
            Some(self.dia[r - 1])
        } else if c < r {
            (r - c <= self.left[r - 1]).then(|| self.dia[r - 1] + (r - c))
        } else {
            (c - r <= self.high[c - 1]).then(|| self.dia[c - 1] - (c - r))
        }
    }

    /// One-based far-coupled columns of a one-based row.
    pub fn far_columns(&self, r: usize) -> &[usize] {
        &self.far[r - 1]
    }

    /// Dense right-hand reach of a one-based row (`IRIGHT`).
    pub fn right(&self, r: usize) -> usize {
        self.right[r - 1]
    }

    /// Lower skyline height of a one-based row (`ILEFT`).
    pub fn left(&self, r: usize) -> usize {
        self.left[r - 1]
    }

    /// Builds the flat elimination plan used by [`SkylineSystem::solve`]. Precomputing the
    /// packed indices removes all profile arithmetic from the per-iteration hot path without
    /// changing the order of floating-point operations.
    fn plan(&self) -> Plan {
        let n = self.n;
        let mut fwd = Vec::new();
        let mut rows = Vec::with_capacity(n);
        for i in 1..=n {
            let mut steps = Vec::new();
            for j in (i - self.left[i - 1])..i {
                let aij = self.index(i, j).expect("in profile");
                let ajj = self.dia[j - 1];
                let mut upd = Vec::new();
                for c in j + 1..=(j + self.right[j - 1]).min(n) {
                    // Outside the profile a_jc reads as zero, so the update is skipped.
                    let Some(ajc) = self.index(j, c) else {
                        continue;
                    };
                    let aic = self
                        .index(i, c)
                        .expect("fill-in outside the stored profile is impossible by construction");
                    upd.push((ajc as u32, aic as u32));
                }
                for &c in &self.far[j - 1] {
                    let ajc = self.index(j, c).expect("checked");
                    let aic = self
                        .index(i, c)
                        .expect("fill-in outside the stored profile is impossible by construction");
                    upd.push((ajc as u32, aic as u32));
                }
                steps.push(Step {
                    aij: aij as u32,
                    ajj: ajj as u32,
                    j: (j - 1) as u32,
                    upd_start: fwd.len() as u32,
                    upd_len: upd.len() as u32,
                });
                fwd.extend(upd);
            }
            rows.push(steps);
        }
        let mut back = Vec::with_capacity(n);
        let mut back_terms = Vec::new();
        for i in 1..=n {
            let start = back_terms.len() as u32;
            for c in i + 1..=(i + self.right[i - 1]).min(n) {
                // An element outside the profile reads as zero: its term is s - 0 * x_c, which
                // leaves s unchanged for finite x_c, so it is omitted.
                if let Some(k) = self.index(i, c) {
                    back_terms.push((k as u32, (c - 1) as u32));
                }
            }
            for &c in &self.far[i - 1] {
                back_terms.push((self.index(i, c).unwrap() as u32, (c - 1) as u32));
            }
            back.push((
                start,
                back_terms.len() as u32 - start,
                self.dia[i - 1] as u32,
            ));
        }
        let mut row_start = Vec::with_capacity(n + 1);
        let mut steps = Vec::new();
        for r in rows {
            row_start.push(steps.len() as u32);
            steps.extend(r);
        }
        row_start.push(steps.len() as u32);
        Plan {
            row_start,
            steps,
            fwd,
            back,
            back_terms,
        }
    }
}

#[derive(Debug, Clone)]
struct Step {
    aij: u32,
    ajj: u32,
    j: u32,
    upd_start: u32,
    upd_len: u32,
}

#[derive(Debug, Clone)]
struct Plan {
    row_start: Vec<u32>,
    steps: Vec<Step>,
    /// (a_jc, a_ic) packed index pairs, in update order.
    fwd: Vec<(u32, u32)>,
    /// Per row: (start, len, diagonal) into `back_terms`.
    back: Vec<(u32, u32, u32)>,
    /// (a_ic packed index, zero-based column c), in accumulation order.
    back_terms: Vec<(u32, u32)>,
}

/// A packed single-precision skyline matrix with its right-hand side, ready to be assembled
/// into and solved in place.
#[derive(Debug, Clone)]
pub struct SkylineSystem {
    profile: SkylineProfile,
    plan: Plan,
    /// Packed values (`profile.len()` elements).
    pub a: Vec<f32>,
    /// Right-hand side (overwritten by the forward elimination).
    pub rhs: Vec<f32>,
}

impl SkylineSystem {
    pub fn new(profile: SkylineProfile) -> Self {
        let plan = profile.plan();
        let (len, n) = (profile.len(), profile.n());
        Self {
            profile,
            plan,
            a: vec![0.0; len],
            rhs: vec![0.0; n],
        }
    }

    pub fn profile(&self) -> &SkylineProfile {
        &self.profile
    }

    /// Zeroes matrix and right-hand side.
    pub fn clear(&mut self) {
        self.a.iter_mut().for_each(|v| *v = 0.0);
        self.rhs.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Packed index of one-based (row, column); panics outside the profile (writing outside it
    /// is a programming error, spec section 3).
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> usize {
        self.profile
            .index(r, c)
            .unwrap_or_else(|| panic!("({r},{c}) is outside the skyline profile"))
    }

    /// Sets one-based (row, column).
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        let k = self.at(r, c);
        self.a[k] = v;
    }

    /// Reads one-based (row, column); zero outside the profile.
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.profile.index(r, c).map_or(0.0, |k| self.a[k])
    }

    /// Adds the one-based row `src` into the one-based row `dst`, single precision throughout.
    ///
    /// Every stored, nonzero coefficient of `src` is added to the coefficient of `dst` in the
    /// same column: the lower part, the diagonal and the dense right part, then the far-coupled
    /// columns, each add rounded once to binary32. The right-hand side of `src` is then added to
    /// that of `dst`. A nonzero coefficient of `src` whose column has no stored slot in `dst`
    /// (outside the profile, or beyond the reach the elimination reads for `dst`) stops the
    /// operation with that (row, column) and nothing after it is added.
    pub fn add_row(&mut self, dst: usize, src: usize) -> Result<(), (usize, usize)> {
        let n = self.profile.n();
        assert!(
            dst >= 1 && src >= 1 && dst <= n && src <= n && dst != src,
            "add_row rows {dst} and {src} of {n}"
        );
        let lower = self.profile.left(src);
        let dense_end = (src + self.profile.right(src)).min(n);
        let columns: Vec<usize> = (src - lower..=dense_end)
            .chain(
                self.profile
                    .far_columns(src)
                    .iter()
                    .copied()
                    .filter(|&c| c > dense_end),
            )
            .collect();
        for c in columns {
            let Some(from) = self.profile.index(src, c) else {
                continue;
            };
            let value = self.a[from];
            if value == 0.0 {
                continue;
            }
            // Columns right of the diagonal must lie inside the dense reach or the far list
            // the elimination reads for `dst`, or the added value would never be used.
            let read = c <= dst
                || c <= (dst + self.profile.right(dst)).min(n)
                || self.profile.far_columns(dst).contains(&c);
            let Some(to) = self.profile.index(dst, c).filter(|_| read) else {
                return Err((dst, c));
            };
            self.a[to] += value;
        }
        self.rhs[dst - 1] += self.rhs[src - 1];
        Ok(())
    }

    /// Forward elimination and back substitution (spec sections 4 and 5). Destroys `a` and
    /// `rhs`; writes the solution to `x`.
    pub fn solve(&mut self, x: &mut [f32]) {
        let n = self.profile.n();
        assert_eq!(x.len(), n, "solution length");
        let p = &self.plan;
        let a = &mut self.a[..];
        let rhs = &mut self.rhs[..];
        // Forward elimination, rows in natural order.
        for i in 0..n {
            let (s0, s1) = (p.row_start[i] as usize, p.row_start[i + 1] as usize);
            for st in &p.steps[s0..s1] {
                let aij = a[st.aij as usize];
                if aij == 0.0 {
                    continue;
                }
                let f = aij / a[st.ajj as usize];
                let u0 = st.upd_start as usize;
                for &(jc, ic) in &p.fwd[u0..u0 + st.upd_len as usize] {
                    let ajc = a[jc as usize];
                    if ajc != 0.0 {
                        let prod = ajc * f;
                        a[ic as usize] -= prod;
                    }
                }
                let prod = f * rhs[st.j as usize];
                rhs[i] -= prod;
            }
        }
        // Back substitution, rows in reverse order, accumulation in increasing column order
        // (dense columns, then the far list).
        for i in (0..n).rev() {
            let (start, len, dia) = p.back[i];
            let mut s = rhs[i];
            for &(k, c) in &p.back_terms[start as usize..(start + len) as usize] {
                let prod = a[k as usize] * x[c as usize];
                s -= prod;
            }
            let d = a[dia as usize];
            x[i] = if s == 0.0 || d == 0.0 { 0.0 } else { s / d };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The JunctionHydraulics g03 profile, from the spec's table (P1-03 section 2).
    pub(crate) fn jh_profile() -> SkylineProfile {
        SkylineProfile::from_preprocessor(
            24,
            &[
                1, 3, 7, 13, 16, 21, 24, 29, 32, 35, 38, 43, 46, 51, 54, 59, 70, 81, 84, 89, 92,
                97, 100, 105,
            ],
            &[
                0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 1, 9, 1, 2, 1, 2, 1, 2, 1,
            ],
            &[
                0, 1, 2, 3, 1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 9, 1, 1, 2, 1, 2, 1, 2,
            ],
            &[
                1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 0, 1, 2, 1, 2, 1, 2, 1, 0,
            ],
            &[
                1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
            ],
            &[1, 3, 3, 4, 4],
            &[3, 4, 17, 0],
        )
        .unwrap()
    }

    #[test]
    fn jh_layout_matches_spec_arithmetic() {
        let p = jh_profile();
        assert_eq!(p.n(), 24);
        assert_eq!(p.len(), 106);
        // Spec section 3: IDIA[3] = 7, column 3's upper elements at 5,6 (one-based), row 3's
        // lower elements at 8,9; IHIGH[4] = 3 fills 10-12, IDIA[4] = 13.
        assert_eq!(p.index(3, 3), Some(6));
        assert_eq!(p.index(1, 3), Some(4));
        assert_eq!(p.index(2, 3), Some(5));
        assert_eq!(p.index(3, 2), Some(7));
        assert_eq!(p.index(3, 1), Some(8));
        assert_eq!(p.index(1, 4), Some(9));
        assert_eq!(p.index(4, 4), Some(12));
        assert_eq!(p.index(5, 1), None);
        assert_eq!(p.far_columns(8), &[17]);
        assert_eq!(p.far_columns(1), &[3, 4]);
        assert!(p.far_columns(20).is_empty());
    }

    #[test]
    fn rejects_inconsistent_arrays() {
        // IDIA[2] must be 2 for this layout.
        let e = SkylineProfile::from_preprocessor(
            2,
            &[1, 3],
            &[0, 1],
            &[0, 0],
            &[1, 0],
            &[1, 1],
            &[1, 1],
            &[],
        );
        assert!(e.is_err());
        // A far column outside the profile.
        let e = SkylineProfile::from_preprocessor(
            2,
            &[1, 2],
            &[0, 1],
            &[0, 0],
            &[1, 0],
            &[1, 1],
            &[1, 2],
            &[2],
        );
        assert!(e.is_err());
    }

    /// Solves a diagonally dominant system with the JH profile and checks the residual in f64.
    #[test]
    fn solves_profiled_system() {
        let p = jh_profile();
        let mut s = SkylineSystem::new(p.clone());
        let n = 24;
        let mut dense = vec![0.0f64; n * n];
        for r in 1..=n {
            for c in 1..=n {
                if p.index(r, c).is_some() {
                    let v = if r == c {
                        10.0 + r as f64
                    } else {
                        ((r * 7 + c * 3) % 5) as f64 * 0.25 - 0.5
                    };
                    s.set(r, c, v as f32);
                    dense[(r - 1) * n + c - 1] = f64::from(v as f32);
                }
            }
        }
        let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        s.rhs.copy_from_slice(&b);
        let mut x = vec![0.0f32; n];
        s.solve(&mut x);
        for r in 0..n {
            let ax: f64 = (0..n).map(|c| dense[r * n + c] * f64::from(x[c])).sum();
            assert!(
                (ax - f64::from(b[r])).abs() < 1e-5,
                "row {r}: {ax} vs {}",
                b[r]
            );
        }
    }

    #[test]
    fn add_row_adds_coefficients_and_rhs_in_single_precision() {
        let mut s = SkylineSystem::new(jh_profile());
        // Row 1 stores columns 1 and 2 densely and 3 and 4 as far-coupled; row 2 stores 1..=4.
        for (c, v) in [(1, 1.0f32), (2, 0.25), (4, 3.0)] {
            s.set(1, c, v);
        }
        for (c, v) in [(1, 2.0f32.powi(-25)), (2, 4.0), (3, 5.0), (4, -3.0)] {
            s.set(2, c, v);
        }
        s.rhs[0] = 0.5;
        s.rhs[1] = 7.0;
        s.add_row(2, 1).unwrap();
        // 2^-25 + 1 rounds to 1 in binary32.
        assert_eq!(s.get(2, 1).to_bits(), 1.0f32.to_bits());
        assert_eq!(
            [s.get(2, 2), s.get(2, 3), s.get(2, 4), s.rhs[1]],
            [4.25, 5.0, 0.0, 7.5]
        );
        // The source row is unchanged.
        assert_eq!([s.get(1, 1), s.get(1, 4), s.rhs[0]], [1.0, 3.0, 0.5]);
    }

    #[test]
    fn add_row_refuses_a_coefficient_without_a_slot() {
        let mut s = SkylineSystem::new(jh_profile());
        s.set(1, 1, 1.0);
        s.rhs[0] = 1.0;
        assert_eq!(s.add_row(5, 1), Err((5, 1)));
        assert_eq!(s.rhs[4], 0.0);
    }

    #[test]
    fn zero_numerator_or_diagonal_gives_zero() {
        let p = SkylineProfile::from_preprocessor(1, &[1], &[0], &[0], &[0], &[1], &[1, 1], &[])
            .unwrap();
        let mut s = SkylineSystem::new(p);
        s.set(1, 1, 0.0);
        s.rhs[0] = 3.0;
        let mut x = [9.0f32];
        s.solve(&mut x);
        assert_eq!(x[0], 0.0);
    }
}
