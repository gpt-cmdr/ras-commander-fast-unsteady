//! Meshes and exact answers for the analytic verification problems.
//!
//! The strips are real two-dimensional meshes: rows of rectangles with wall edges, built through
//! the same [`Mesh::build`] as a HEC-RAS mesh, so the 2D reconstruction and advection run on them
//! as they do on any mesh.

use crate::mesh::{Mesh, MeshInput, TiltInput, WALL};
use crate::quarantine::Mode2Error;

/// A rectangular grid of cells. The bed is either flat in each cell (`cell_z`) or planar along x
/// between node elevations (`node_z`, the same for every row), which gives each cell a bed slope
/// for the tilted-surface reconstruction.
#[derive(Debug, Clone, Default)]
pub struct GridSpec {
    /// Node coordinates along x (`columns + 1`) and y (`rows + 1`), rising.
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    /// Bed elevation at the x nodes (planar cells), or
    pub node_z: Option<Vec<f64>>,
    /// one bed elevation per cell, row by row (flat cells).
    pub cell_z: Option<Vec<f64>>,
    /// Manning n in the unit system of `gravity` (n / 1.486 for US Customary).
    pub manning: f64,
    pub gravity: f64,
    /// Rows of the volume table of a sloping cell.
    pub table_rows: usize,
}

impl GridSpec {
    /// A strip of `n` equal cells of length `dx` and the given width, flat at `z`.
    pub fn flat_strip(n: usize, dx: f64, width: f64, z: f64, gravity: f64) -> Self {
        Self {
            xs: (0..=n).map(|i| i as f64 * dx).collect(),
            ys: vec![0.0, width],
            node_z: None,
            cell_z: Some(vec![z; n]),
            manning: 0.0,
            gravity,
            table_rows: 64,
        }
    }
}

/// Cell `(i, j)` of a grid is cell `j * columns + i`.
pub fn grid(spec: &GridSpec) -> Result<Mesh, Mode2Error> {
    let bad = |m: &str| Mode2Error::Input(format!("grid: {m}"));
    if spec.xs.len() < 2 || spec.ys.len() < 2 {
        return Err(bad("needs at least one cell"));
    }
    let (nx, ny) = (spec.xs.len() - 1, spec.ys.len() - 1);
    if spec.xs.windows(2).any(|w| !(w[0] < w[1])) || spec.ys.windows(2).any(|w| !(w[0] < w[1])) {
        return Err(bad("node coordinates must rise"));
    }
    let planar = match (&spec.node_z, &spec.cell_z) {
        (Some(z), None) if z.len() == nx + 1 => true,
        (None, Some(z)) if z.len() == nx * ny => false,
        _ => return Err(bad("give node_z (columns + 1) or cell_z (one per cell)")),
    };
    let n32 = spec.manning as f32;
    let mut input = MeshInput {
        gravity: spec.gravity,
        ..MeshInput::default()
    };
    let (mut slope, mut side_bed) = (Vec::new(), Vec::new());
    input.cell_ptr.push(0);
    for j in 0..ny {
        for i in 0..nx {
            let (dx, dy) = (spec.xs[i + 1] - spec.xs[i], spec.ys[j + 1] - spec.ys[j]);
            let plan = dx * dy;
            let (zl, zr) = match (&spec.node_z, &spec.cell_z) {
                (Some(z), _) => (z[i], z[i + 1]),
                (_, Some(z)) => (z[j * nx + i], z[j * nx + i]),
                _ => unreachable!(),
            };
            let (lo, hi) = if zl < zr { (zl, zr) } else { (zr, zl) };
            input.cell_z.push(lo as f32);
            input.cell_v.push(0.0);
            if hi > lo {
                // a wedge up to the high end of the bed, a prism above
                let rows = spec.table_rows.max(2);
                for k in 1..=rows {
                    let z = lo + (hi - lo) * k as f64 / rows as f64;
                    let v = plan * (z - lo) * (z - lo) / (2.0 * (hi - lo));
                    if (z as f32) > *input.cell_z.last().unwrap()
                        && (v as f32) >= *input.cell_v.last().unwrap()
                    {
                        input.cell_z.push(z as f32);
                        input.cell_v.push(v as f32);
                    }
                }
            }
            input.cell_ptr.push(input.cell_z.len() as u32);
            input.surf.push(plan);
            input.bed.push(lo);
            slope.push([(zr - zl) / dx, 0.0]);
        }
    }
    let cell = |i: usize, j: usize| (j * nx + i) as u32;
    input.face_ptr.push(0);
    let mut face = |input: &mut MeshInput,
                    cells: [u32; 2],
                    p0: [f64; 2],
                    p1: [f64; 2],
                    rows: &[(f64, f64, f64)],
                    beds: [f64; 2]| {
        input.face_cells.push(cells);
        input.face_p0.push(p0);
        input.face_p1.push(p1);
        let len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        input.face_width.push(len);
        input.face_crest.push(rows[0].0);
        for &(z, a, r) in rows {
            input.face_z.push(z as f32);
            input.face_a.push(a as f32);
            input.face_r.push(r as f32);
            input.face_n.push(n32);
        }
        input.face_ptr.push(input.face_z.len() as u32);
        side_bed.push(beds);
    };
    // Faces across x (between columns), walls at both ends.
    for j in 0..ny {
        for i in 0..=nx {
            let (p0, p1) = ([spec.xs[i], spec.ys[j]], [spec.xs[i], spec.ys[j + 1]]);
            let left = if i > 0 { cell(i - 1, j) } else { WALL };
            let right = if i < nx { cell(i, j) } else { WALL };
            let (crest, beds) = match (&spec.node_z, &spec.cell_z) {
                (Some(z), _) => (z[i], [z[i], z[i]]),
                (_, Some(z)) => {
                    let zl = if i > 0 {
                        z[j * nx + i - 1]
                    } else {
                        z[j * nx + i]
                    };
                    let zr = if i < nx { z[j * nx + i] } else { zl };
                    (zl.max(zr), [zl, zr])
                }
                _ => unreachable!(),
            };
            face(
                &mut input,
                [left, right],
                p0,
                p1,
                &[(crest, 0.0, 0.0)],
                beds,
            );
        }
    }
    // Faces across y (between rows), walls at both sides.
    for j in 0..=ny {
        for i in 0..nx {
            let (p0, p1) = ([spec.xs[i + 1], spec.ys[j]], [spec.xs[i], spec.ys[j]]);
            let below = if j > 0 { cell(i, j - 1) } else { WALL };
            let above = if j < ny { cell(i, j) } else { WALL };
            let dx = spec.xs[i + 1] - spec.xs[i];
            match (&spec.node_z, &spec.cell_z) {
                (Some(z), _) => {
                    let (lo, hi) = if z[i] < z[i + 1] {
                        (z[i], z[i + 1])
                    } else {
                        (z[i + 1], z[i])
                    };
                    if planar && hi > lo {
                        let top = 0.5 * dx * (hi - lo);
                        face(
                            &mut input,
                            [below, above],
                            p0,
                            p1,
                            &[(lo, 0.0, 0.0), (hi, top, 0.5 * (hi - lo))],
                            [lo, lo],
                        );
                    } else {
                        face(
                            &mut input,
                            [below, above],
                            p0,
                            p1,
                            &[(lo, 0.0, 0.0)],
                            [lo, lo],
                        );
                    }
                }
                (_, Some(z)) => {
                    let zb = if j > 0 {
                        z[(j - 1) * nx + i]
                    } else {
                        z[j * nx + i]
                    };
                    let za = if j < ny { z[j * nx + i] } else { zb };
                    face(
                        &mut input,
                        [below, above],
                        p0,
                        p1,
                        &[(zb.max(za), 0.0, 0.0)],
                        [zb, za],
                    );
                }
                _ => unreachable!(),
            }
        }
    }
    if planar {
        input.tilt = Some(TiltInput { slope, side_bed });
    }
    Mesh::build(input)
}

/// Stoker's wet dam break of the wave A2 benchmark: 10 ft over 2 ft on `[-500, 500]` ft.
pub mod stoker {
    pub const LEFT: f64 = 10.0;
    pub const RIGHT: f64 = 2.0;
    pub const GRAVITY: f64 = 32.174;
    pub const HALF_LENGTH: f64 = 500.0;

    /// `(c_left, plateau depth, plateau velocity, bore speed, tail speed)`.
    pub fn root(g: f64) -> (f64, f64, f64, f64, f64) {
        let c = (g * LEFT).sqrt();
        let (mut a, mut b) = (RIGHT, LEFT);
        for _ in 0..200 {
            let z = 0.5 * (a + b);
            let f = 2.0 * (c - (g * z).sqrt())
                - (z - RIGHT) * (g * (z + RIGHT) / (2.0 * z * RIGHT)).sqrt();
            if f > 0.0 {
                a = z;
            } else {
                b = z;
            }
        }
        let h = 0.5 * (a + b);
        let u = 2.0 * (c - (g * h).sqrt());
        let s = h * u / (h - RIGHT);
        (c, h, u, s, u - (g * h).sqrt())
    }

    /// Cell centres of `n` cells.
    pub fn centres(n: usize) -> Vec<f64> {
        let dx = 2.0 * HALF_LENGTH / n as f64;
        (0..n)
            .map(|i| (i as f64 + 0.5) * dx - HALF_LENGTH)
            .collect()
    }

    /// Cell-mean depths at time `t`.
    pub fn exact(n: usize, t: f64, g: f64) -> Vec<f64> {
        let dx = 2.0 * HALF_LENGTH / n as f64;
        let x = centres(n);
        if t == 0.0 {
            return x
                .iter()
                .map(|&x| if x < 0.0 { LEFT } else { RIGHT })
                .collect();
        }
        let (c, h, _, s, tail) = root(g);
        x.iter()
            .map(|&x| {
                let (a, b) = (x - 0.5 * dx, x + 0.5 * dx);
                let clip = |z: f64| (z * t).clamp(a, b);
                let (p, q, r) = (clip(-c), clip(tail), clip(s));
                let fan = t * ((2.0 * c - p / t).powi(3) - (2.0 * c - q / t).powi(3)) / (27.0 * g);
                (LEFT * (p - a) + fan + h * (r - q) + RIGHT * (b - r)) / dx
            })
            .collect()
    }

    /// The grade of the frontier evaluation: bore speed from a straight-line fit of the position
    /// where the depth crosses the middle of the jump, over the saved rows from 4 s to 10 s.
    #[derive(Debug, Clone, PartialEq)]
    pub struct Grade {
        pub truth_ft_s: f64,
        pub speed_ft_s: f64,
        pub signed_pct: f64,
        pub max_residual_ft: f64,
        /// Width of the front at 10 s, in cells (10 % to 90 % of the jump).
        pub width_cells: f64,
        pub mean_abs_depth_error_ft: f64,
    }

    /// `rows[k]` are the cell depths at `k / 4` seconds, `k = 0..=40`.
    pub fn grade(rows: &[Vec<f64>], g: f64) -> Result<Grade, String> {
        if rows.len() != 41 {
            return Err(format!("{} rows, not 41", rows.len()));
        }
        let n = rows[0].len();
        let dx = 2.0 * HALF_LENGTH / n as f64;
        let x = centres(n);
        let (_, h, _, s, _) = root(g);
        let crossing = |r: &[f64], p: f64| -> Result<f64, String> {
            let m = RIGHT + p * (h - RIGHT);
            let found: Vec<usize> = (0..n - 1)
                .filter(|&j| r[j] >= m && r[j + 1] < m && x[j] >= 0.0)
                .collect();
            if found.len() != 1 {
                return Err(format!("{} downstream crossings at {p}", found.len()));
            }
            let j = found[0];
            Ok(x[j] + dx * (m - r[j]) / (r[j + 1] - r[j]))
        };
        let (mut ts, mut mids) = (Vec::new(), Vec::new());
        for (k, r) in rows.iter().enumerate().skip(16) {
            ts.push(k as f64 / 4.0);
            mids.push(crossing(r, 0.5)?);
        }
        let m = ts.len() as f64;
        let (tm, ym) = (ts.iter().sum::<f64>() / m, mids.iter().sum::<f64>() / m);
        let num: f64 = ts.iter().zip(&mids).map(|(t, y)| (t - tm) * (y - ym)).sum();
        let den: f64 = ts.iter().map(|t| (t - tm) * (t - tm)).sum();
        let slope = num / den;
        let b = ym - slope * tm;
        let resid = ts
            .iter()
            .zip(&mids)
            .fold(0.0f64, |m, (t, y)| m.max((y - b - slope * t).abs()));
        let last = &rows[40];
        let width = (crossing(last, 0.1)? - crossing(last, 0.9)?) / dx;
        let truth = exact(n, 10.0, g);
        let err = last
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / n as f64;
        Ok(Grade {
            truth_ft_s: s,
            speed_ft_s: slope,
            signed_pct: 100.0 * (slope / s - 1.0),
            max_residual_ft: resid,
            width_cells: width,
            mean_abs_depth_error_ft: err,
        })
    }
}

/// Thin sheet flow down a frictionless slope from a wedge pool behind a gate (the steep-slope trap).
pub mod sheet {
    pub const GRAVITY: f64 = 9.81;
    pub const SLOPE: f64 = 0.02;
    pub const GATE: f64 = 200.0;
    pub const DEPTH: f64 = 1.0;
    pub const LENGTH: f64 = 1000.0;
    /// Bed elevation at `x`.
    pub fn bed(x: f64) -> f64 {
        20.0 - SLOPE * x
    }
    /// No characteristic can outrun this position: 364.52 m at 20 s, 929.01 m at 60 s.
    pub fn bound(t: f64) -> f64 {
        GATE + 2.0 * (GRAVITY * DEPTH).sqrt() * t + 0.5 * GRAVITY * SLOPE * t * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stoker_answer_is_the_benchmark() {
        let (_, h, u, s, _) = stoker::root(stoker::GRAVITY);
        assert!((s - 17.0050).abs() < 5e-5, "{s}");
        // Rankine-Hugoniot across the bore
        assert!((s * h * u - h * u * u - stoker::GRAVITY * (h * h - 4.0) / 2.0).abs() < 1e-9);
        let d = stoker::exact(200, 10.0, stoker::GRAVITY);
        assert_eq!(d[0], 10.0);
        assert_eq!(d[199], 2.0);
        let total: f64 = d.iter().sum::<f64>() * 5.0;
        assert!(
            (total - 6000.0).abs() < 1e-8,
            "volume is conserved: {total}"
        );
        assert!((sheet::bound(20.0) - 364.52).abs() < 0.005);
        assert!((sheet::bound(60.0) - 929.01).abs() < 0.005);
    }

    #[test]
    fn a_grid_has_the_faces_and_geometry_of_its_rectangles() {
        let spec = GridSpec {
            xs: vec![0.0, 2.0, 5.0, 6.0],
            ys: vec![0.0, 4.0, 5.0],
            node_z: None,
            cell_z: Some(vec![1.0, 2.0, 3.0, 1.5, 2.5, 3.5]),
            manning: 0.02,
            gravity: 9.81,
            table_rows: 8,
        };
        let m = grid(&spec).unwrap();
        assert_eq!((m.nc, m.nf), (6, 7));
        assert_eq!(m.area, vec![8.0, 12.0, 4.0, 2.0, 3.0, 1.0]);
        assert!((m.cx[1] - 3.5).abs() < 1e-14 && (m.cy[1] - 2.0).abs() < 1e-14);
        for c in 0..m.nc {
            assert!(m.cell_faces(c).len() >= 2);
        }
        for f in 0..m.nf {
            let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
            // the normal points from a to b and the distance is the centre spacing
            let d = (m.cx[b] - m.cx[a]) * m.nx[f] + (m.cy[b] - m.cy[a]) * m.ny[f];
            assert!((d * m.inv_dist[f] - 1.0).abs() < 1e-14);
            // on rectangles each cell gives half its volume to each of two opposite faces
            assert!((m.beta_a[f] - 0.5).abs() < 1e-14 && (m.beta_b[f] - 0.5).abs() < 1e-14);
            assert_eq!(m.crest[f], m.bed[a].max(m.bed[b]));
        }
    }

    #[test]
    fn a_sloping_strip_has_wedge_tables_and_bed_slopes() {
        let spec = GridSpec {
            xs: vec![0.0, 10.0, 20.0],
            ys: vec![0.0, 1.0],
            node_z: Some(vec![3.0, 2.0, 2.0]),
            cell_z: None,
            manning: 0.0,
            gravity: 9.81,
            table_rows: 16,
        };
        let m = grid(&spec).unwrap();
        assert!(m.has_tilt);
        assert_eq!((m.nc, m.nf), (2, 1));
        assert!((m.sbm[0] - 0.1).abs() < 1e-15 && m.sbm[1] == 0.0);
        let (z, v) = m.cell_table(0);
        assert_eq!(z.len(), 17);
        assert_eq!((z[0], v[0], z[16], v[16]), (2.0, 0.0, 3.0, 5.0));
        assert_eq!(m.cell_table(1).0.len(), 1);
        // uphill of cell 0 is towards -x, so the way out through its face (+x) is downhill
        assert_eq!(m.cf_cos[m.cf_ptr[0] as usize], -1.0);
        assert_eq!((m.zsa[0], m.zsb[0], m.crest[0]), (2.0, 2.0, 2.0));
    }
}
