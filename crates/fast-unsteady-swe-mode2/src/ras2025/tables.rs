//! Stage tables of cells (volume) and faces (area and smoothness).
//!
//! The rows are the ones HEC-RAS 2025 prepared, read as `f32` and kept as `f64`. Between rows
//! every column is linear in stage. Above the last row a cell grows by its plan area and a face
//! by its straight length over an unchanged wetted perimeter.
//!
//! Friction uses one number of a face, called its smoothness here: `R / n^1.5`, whose power 4/3
//! divides `g/k^2` in Manning's equation and whose power 2/3 multiplies `k A` in conveyance. It
//! is this number that is linear between rows, not the radius or `n`.

use crate::kernels::cbrt_det;

/// Rows of many tables back to back; table `i` is rows `ptr[i]..ptr[i + 1]`.
#[derive(Debug, Clone, Default)]
pub struct CellTables {
    pub ptr: Vec<u32>,
    pub z: Vec<f64>,
    pub v: Vec<f64>,
    /// Plan area of each cell inside its faces' polylines.
    pub plan: Vec<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct FaceTables {
    pub ptr: Vec<u32>,
    pub z: Vec<f64>,
    pub a: Vec<f64>,
    /// Smoothness.
    pub x: Vec<f64>,
    /// Smoothness per unit of area above the last row.
    pub gain: Vec<f64>,
    /// Straight length of each face.
    pub plan: Vec<f64>,
    /// Wetted perimeter and Manning n.
    pub p: Vec<f64>,
    pub n: Vec<f64>,
}

/// The conveyance terms of a face at one stage.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Section {
    pub area: f64,
    pub smooth: f64,
}

/// The last row in `lo..hi` whose key is not above `x`, starting from a hint. `lo` when none is.
#[inline(always)]
pub(super) fn row_from(key: &[f64], lo: usize, hi: usize, hint: u32, x: f64) -> usize {
    let mut k = (hint as usize).clamp(lo, hi - 1);
    if key[k] <= x {
        while k + 1 < hi && key[k + 1] <= x {
            k += 1;
        }
    } else {
        while k > lo && key[k] > x {
            k -= 1;
        }
    }
    k
}

/// Fails unless the rows of `count` tables fill the columns, each table has at least one row, and
/// its stages are finite and rise.
fn check_rows(count: usize, ptr: &[u32], z: &[f64], others: &[&[f64]]) -> Result<(), String> {
    if ptr.len() != count + 1
        || ptr[0] != 0
        || ptr[count] as usize != z.len()
        || others.iter().any(|column| column.len() != z.len())
    {
        return Err("the columns and the table starts disagree in length".into());
    }
    for (i, w) in ptr.windows(2).enumerate() {
        // The last start is the number of rows, so rising starts are all in range.
        if w[1] < w[0] || w[1] as usize > z.len() {
            return Err("the table starts do not rise".into());
        }
        let rows = &z[w[0] as usize..w[1] as usize];
        if rows.is_empty() || rows.windows(2).any(|w| !(w[1] > w[0])) {
            return Err(format!("table {i} does not rise"));
        }
        if !rows.iter().all(|z| z.is_finite()) {
            return Err(format!(
                "table {i} holds a stage that is not a finite number"
            ));
        }
    }
    Ok(())
}

impl CellTables {
    /// Fails unless there are tables for `count` cells, with finite volumes that rise from zero or
    /// more.
    pub fn check(&self, count: usize) -> Result<(), String> {
        check_rows(count, &self.ptr, &self.z, &[&self.v])?;
        for c in 0..count {
            let v = &self.v[self.ptr[c] as usize..self.ptr[c + 1] as usize];
            if v.windows(2).any(|w| !(w[1] > w[0])) {
                return Err(format!("table {c}: its volumes do not rise"));
            }
            if !(v[0] >= 0.0 && v[v.len() - 1].is_finite()) {
                return Err(format!(
                    "table {c}: its volumes are not finite numbers from zero up"
                ));
            }
        }
        Ok(())
    }

    #[inline(always)]
    pub fn bottom(&self, c: usize) -> f64 {
        self.z[self.ptr[c] as usize]
    }

    /// Stage and surface area (`dV/dz`) at a volume. `hint` carries the row between calls and
    /// never changes the answer.
    #[inline(always)]
    pub fn stage(&self, c: usize, vol: f64, hint: &mut u32) -> (f64, f64) {
        let (lo, hi) = (self.ptr[c] as usize, self.ptr[c + 1] as usize);
        let k = row_from(&self.v, lo, hi, *hint, vol);
        *hint = k as u32;
        if k + 1 == hi {
            let s = self.plan[c];
            return (self.z[k] + (vol - self.v[k]) / s, s);
        }
        let s = (self.v[k + 1] - self.v[k]) / (self.z[k + 1] - self.z[k]);
        if vol <= self.v[lo] {
            return (self.z[lo], s);
        }
        (self.z[k] + (vol - self.v[k]) / s, s)
    }

    /// Volume below a stage.
    pub fn volume(&self, c: usize, stage: f64) -> f64 {
        let (lo, hi) = (self.ptr[c] as usize, self.ptr[c + 1] as usize);
        let k = row_from(&self.z, lo, hi, lo as u32, stage);
        if stage <= self.z[lo] {
            return self.v[lo];
        }
        if k + 1 == hi {
            return self.v[k] + self.plan[c] * (stage - self.z[k]);
        }
        let s = (self.v[k + 1] - self.v[k]) / (self.z[k + 1] - self.z[k]);
        self.v[k] + s * (stage - self.z[k])
    }
}

/// The least hydraulic radius of a table row (ft).
const LEAST_RADIUS: f64 = 0.01;

impl FaceTables {
    /// From the stored columns: stage, area, wetted perimeter and Manning n. Fails unless the
    /// areas are finite and do not fall, every Manning n is a positive number, and every wetted
    /// perimeter is one where the face has area and in its last row, which the face keeps above the
    /// table.
    pub fn new(
        ptr: Vec<u32>,
        z: Vec<f64>,
        a: Vec<f64>,
        p: &[f64],
        n: &[f64],
    ) -> Result<Self, String> {
        check_rows(ptr.len().saturating_sub(1), &ptr, &z, &[&a, p, n])?;
        for (f, w) in ptr.windows(2).enumerate() {
            let rows = w[0] as usize..w[1] as usize;
            // The one-row convention applies only to flat cells, never to faces.
            if rows.len() < 2 {
                return Err(format!("table {f} does not rise"));
            }
            let area = &a[rows.clone()];
            if !(area[0] >= 0.0 && area[area.len() - 1].is_finite())
                || area.windows(2).any(|w| !(w[1] >= w[0]))
            {
                return Err(format!(
                    "table {f}: its areas are not finite numbers that rise from zero"
                ));
            }
            if let Some(k) = rows.clone().find(|&k| !(n[k] > 0.0 && n[k].is_finite())) {
                return Err(format!("table {f}: a Manning n is {}", n[k]));
            }
            let active = |k: usize| a[k] > 0.0 || k + 1 == rows.end;
            let sound = |k: usize| p[k].is_finite() && p[k] >= 0.0 && (p[k] > 0.0 || !active(k));
            if let Some(k) = rows.clone().find(|&k| !sound(k)) {
                return Err(format!(
                    "table {f}: a wetted perimeter is {} at area {}",
                    p[k], a[k]
                ));
            }
        }
        let rough = |k: usize| n[k] * n[k].sqrt();
        let x = (0..z.len())
            .map(|k| {
                let r = if p[k] > 0.0 { a[k] / p[k] } else { 0.0 };
                r.max(LEAST_RADIUS) / rough(k)
            })
            .collect();
        let gain = ptr
            .windows(2)
            .map(|w| {
                let k = (w[1] as usize).max(w[0] as usize + 1) - 1;
                if p.get(k).is_some_and(|p| *p > 0.0) {
                    1.0 / (p[k] * rough(k))
                } else {
                    0.0
                }
            })
            .collect();
        Ok(Self {
            ptr,
            z,
            a,
            x,
            gain,
            p: p.to_vec(),
            n: n.to_vec(),
            plan: vec![],
        })
    }

    #[inline(always)]
    pub fn bottom(&self, f: usize) -> f64 {
        self.z[self.ptr[f] as usize]
    }

    #[inline(always)]
    pub fn top(&self, f: usize) -> f64 {
        self.z[self.ptr[f + 1] as usize - 1]
    }

    /// Conveyance over Manning's constant: `A (A/P)^(2/3) / n`, with `A`, `P` and `n` each linear
    /// between the rows. Outlets use it; friction and inflow lines use the smoothness of
    /// [`FaceTables::section`].
    pub fn conveyance(&self, f: usize, stage: f64) -> f64 {
        let (lo, hi) = (self.ptr[f] as usize, self.ptr[f + 1] as usize);
        let area = self.area(f, stage, &mut 0);
        if !(area > 0.0) {
            return 0.0;
        }
        let k = row_from(&self.z, lo, hi, 0, stage);
        let (mut p, mut n) = (self.p[k], self.n[k]);
        if k + 1 < hi {
            let t = (stage - self.z[k]) / (self.z[k + 1] - self.z[k]);
            p += t * (self.p[k + 1] - p);
            n += t * (self.n[k + 1] - n);
        }
        let r = area / p;
        area * cbrt_det(r * r) / n
    }

    /// Least Manning n of a face.
    pub fn least_n(&self, f: usize) -> f64 {
        let rows = self.ptr[f] as usize..self.ptr[f + 1] as usize;
        self.n[rows].iter().copied().fold(f64::INFINITY, f64::min)
    }

    #[inline(always)]
    pub fn area(&self, f: usize, stage: f64, hint: &mut u32) -> f64 {
        let (lo, hi) = (self.ptr[f] as usize, self.ptr[f + 1] as usize);
        if stage <= self.z[lo] {
            return 0.0;
        }
        let k = row_from(&self.z, lo, hi, *hint, stage);
        *hint = k as u32;
        if k + 1 == hi {
            return self.a[k] + self.plan[f] * (stage - self.z[k]);
        }
        let t = (stage - self.z[k]) / (self.z[k + 1] - self.z[k]);
        self.a[k] + t * (self.a[k + 1] - self.a[k])
    }

    #[inline(always)]
    pub fn section(&self, f: usize, stage: f64, hint: &mut u32) -> Section {
        let (lo, hi) = (self.ptr[f] as usize, self.ptr[f + 1] as usize);
        if stage <= self.z[lo] {
            return Section::default();
        }
        let k = row_from(&self.z, lo, hi, *hint, stage);
        *hint = k as u32;
        if k + 1 == hi {
            let area = self.a[k] + self.plan[f] * (stage - self.z[k]);
            return Section {
                area,
                smooth: area * self.gain[f],
            };
        }
        let t = (stage - self.z[k]) / (self.z[k + 1] - self.z[k]);
        Section {
            area: self.a[k] + t * (self.a[k + 1] - self.a[k]),
            smooth: self.x[k] + t * (self.x[k + 1] - self.x[k]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell() -> CellTables {
        CellTables {
            ptr: vec![0, 3],
            z: vec![10.0, 11.0, 13.0],
            v: vec![0.0, 50.0, 250.0],
            plan: vec![120.0],
        }
    }

    #[test]
    fn stage_and_volume_are_inverse_within_and_above_the_table() {
        let t = cell();
        for hint0 in 0..3 {
            for (vol, z, s) in [
                (0.0, 10.0, 50.0),
                (25.0, 10.5, 50.0),
                (50.0, 11.0, 100.0),
                (150.0, 12.0, 100.0),
                (250.0, 13.0, 120.0),
                (490.0, 15.0, 120.0),
            ] {
                let mut hint = hint0;
                assert_eq!(t.stage(0, vol, &mut hint), (z, s));
                assert_eq!(t.volume(0, z), vol);
            }
        }
        assert_eq!(t.volume(0, 9.0), 0.0);
    }

    #[test]
    fn conveyance_takes_area_perimeter_and_roughness_each_between_the_rows() {
        let mut t = FaceTables::new(
            vec![0, 2],
            vec![1.0, 2.0],
            vec![0.0, 8.0],
            &[0.0, 1.0],
            &[0.25, 0.75],
        )
        .unwrap();
        t.plan = vec![9.0];
        assert_eq!(t.conveyance(0, 1.0), 0.0);
        // Half way: area 4, perimeter 0.5, n 0.5, so 4 * 8^(2/3) / 0.5.
        assert!((t.conveyance(0, 1.5) - 32.0).abs() < 1e-13);
        // Above the table the last perimeter and roughness hold.
        let area: f64 = 8.0 + 9.0 * 2.0;
        assert!((t.conveyance(0, 4.0) - area * area.powf(2.0 / 3.0) / 0.75).abs() < 1e-11);
        assert_eq!(t.least_n(0), 0.25);
    }

    #[test]
    fn a_face_is_dry_at_its_invert_and_grows_by_its_length_above_the_table() {
        let mut t = FaceTables::new(
            vec![0, 2],
            vec![1.0, 2.0],
            vec![0.0, 8.0],
            &[10.0, 16.0],
            &[0.25, 1.0],
        )
        .unwrap();
        t.plan = vec![9.0];
        let mut h = 0;
        assert_eq!(t.area(0, 1.0, &mut h), 0.0);
        assert_eq!(t.section(0, 0.5, &mut h), Section::default());
        assert_eq!(t.area(0, 1.5, &mut h), 4.0);
        // Rows of 0.01 / 0.125 and 0.5 / 1: linear between them.
        let s = t.section(0, 1.5, &mut h);
        assert_eq!(s.area, 4.0);
        assert!((s.smooth - 0.29).abs() < 1e-15);
        // Above: area 26 over the last perimeter.
        let s = t.section(0, 4.0, &mut h);
        assert_eq!((s.area, s.smooth), (26.0, 26.0 / 16.0));
    }

    #[test]
    fn a_table_that_is_not_sound_is_refused() {
        let face = |a: [f64; 3], p: &[f64], n: &[f64]| {
            FaceTables::new(vec![0, 3], vec![1.0, 2.0, 3.0], a.to_vec(), p, n).map(|_| ())
        };
        let (a, p, n) = ([0.0, 8.0, 16.0], [0.0, 9.0, 9.0], [0.03; 3]);
        assert_eq!(face(a, &p, &n), Ok(()));
        for (why, (a, p, n)) in [
            ("length", (a, &p[..2], &n[..])),
            ("length", (a, &p[..], &n[..2])),
            ("areas", (([0.0, f64::NAN, 16.0]), &p[..], &n[..])),
            ("areas", (([0.0, 8.0, f64::INFINITY]), &p[..], &n[..])),
            ("areas", (([0.0, 8.0, 7.0]), &p[..], &n[..])),
            ("areas", (([-1.0, 8.0, 16.0]), &p[..], &n[..])),
            ("perimeter is 0 at area 8", (a, &[0.0, 0.0, 9.0], &n[..])),
            ("perimeter is -1", (a, &[-1.0, 9.0, 9.0], &n[..])),
            ("perimeter is 0 at area 0", ([0.0; 3], &[0.0; 3], &n[..])),
            ("n is 0", (a, &p[..], &[0.03, 0.0, 0.03])),
            ("n is NaN", (a, &p[..], &[f64::NAN, 0.03, 0.03])),
        ] {
            let e = face(a, p, n).unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        }
        assert_eq!(cell().check(1), Ok(()));
        assert!(cell().check(2).is_err());
        let spoil = |change: fn(&mut CellTables)| {
            let mut t = cell();
            change(&mut t);
            t.check(1).unwrap_err()
        };
        assert!(spoil(|t| t.v[2] = f64::INFINITY).contains("finite"));
        assert!(spoil(|t| t.v[1] = f64::NAN).contains("rise"));
        assert!(spoil(|t| t.z[2] = f64::INFINITY).contains("finite"));
        assert!(spoil(|t| t.z[2] = 10.5).contains("rise"));
        assert!(spoil(|t| t.ptr[1] = 9).contains("length"));
    }

    #[test]
    fn migrated_flat_cell_uses_its_plan_area_from_the_only_row() {
        let mut t = CellTables {
            ptr: vec![0, 1],
            z: vec![42.0],
            v: vec![0.0],
            plan: vec![16.0],
        };
        t.check(1).unwrap();
        assert_eq!(t.volume(0, 41.0), 0.0);
        assert_eq!(t.volume(0, 42.5), 8.0);
        let mut hint = u32::MAX;
        assert_eq!(t.stage(0, 8.0, &mut hint), (42.5, 16.0));
        assert_eq!(hint, 0);
        t.ptr = vec![0, 0, 1];
        assert!(t.check(2).is_err());
        assert!(FaceTables::new(vec![0, 1], vec![42.0], vec![0.0], &[1.0], &[0.03]).is_err());
    }
}
