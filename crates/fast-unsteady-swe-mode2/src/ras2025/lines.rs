//! Which faces or cells a boundary line acts on.
//!
//! An internal line feeds the cells it crosses, by the length in each. Any
//! other line acts on the perimeter faces between the points nearest its ends, taken the shorter
//! way round; a point shared by two faces belongs to the one it starts.

use super::problem::{Mesh, OUTSIDE};

#[derive(Debug, Clone, PartialEq)]
pub enum Placed {
    Faces(Vec<u32>),
    Cells(Vec<(u32, f64)>),
}

/// The perimeter faces in order, each starting where the last one ends.
pub(super) fn perimeter(m: &Mesh) -> Result<Vec<u32>, String> {
    let key = |p: [f64; 2]| (p[0].to_bits(), p[1].to_bits());
    let mut from = std::collections::HashMap::new();
    let mut first = None;
    let mut total = 0;
    for f in 0..m.nf {
        if m.b[f] == OUTSIDE {
            first.get_or_insert(f);
            total += 1;
            if from.insert(key(m.ends[f][0]), f).is_some() {
                return Err("the perimeter of the area touches itself".into());
            }
        }
    }
    let first = first.ok_or("the area has no perimeter")?;
    let mut ring = vec![first as u32];
    loop {
        let last = *ring.last().unwrap() as usize;
        match from.get(&key(m.ends[last][1])) {
            Some(&f) if f == first => break,
            Some(&f) if ring.len() < total => ring.push(f as u32),
            _ => return Err("the perimeter of the area is not closed".into()),
        }
    }
    if ring.len() != total {
        return Err("the area has holes".into());
    }
    Ok(ring)
}

pub(super) fn inside(m: &Mesh, ring: &[u32], p: [f64; 2]) -> bool {
    let mut odd = false;
    for &f in ring {
        let [a, b] = m.ends[f as usize];
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            odd = !odd;
        }
    }
    odd
}

/// Position in the ring of the face nearest a point.
fn nearest(m: &Mesh, ring: &[u32], p: [f64; 2]) -> (f64, usize) {
    let mut best = (f64::INFINITY, 0);
    for (i, &f) in ring.iter().enumerate() {
        let [a, b] = m.ends[f as usize];
        let d = [b[0] - a[0], b[1] - a[1]];
        let t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]);
        if t >= 1.0 {
            // The end point belongs to the next face.
            continue;
        }
        let t = t.max(0.0);
        let e = [a[0] + t * d[0] - p[0], a[1] + t * d[1] - p[1]];
        let dist = e[0] * e[0] + e[1] * e[1];
        if dist < best.0 {
            best = (dist, i);
        }
    }
    best
}

/// Length of the segment `p..q` inside a cell, whose faces are taken as straight.
fn length_in_cell(m: &Mesh, c: usize, p: [f64; 2], q: [f64; 2]) -> f64 {
    let d = [q[0] - p[0], q[1] - p[1]];
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for k in m.faces_of(c) {
        let f = m.cf[k] as usize;
        let (nx, ny) = (m.nx[f] * m.cf_sign[k], m.ny[f] * m.cf_sign[k]);
        let o = m.ends[f][0];
        let out = (p[0] - o[0]) * nx + (p[1] - o[1]) * ny;
        let slope = d[0] * nx + d[1] * ny;
        if slope > 0.0 {
            t1 = t1.min(-out / slope);
        } else if slope < 0.0 {
            t0 = t0.max(-out / slope);
        } else if out >= 0.0 {
            return 0.0;
        }
    }
    (t1 - t0).max(0.0) * (d[0] * d[0] + d[1] * d[1]).sqrt()
}

/// A migrated perimeter polyline can alternate between sides of the straight
/// mesh edges, even with both endpoints just inside. Require an outside vertex
/// and ordered projections along the shorter arc within one local face length.
/// Keep fully internal lines on the cell path and reject ambiguous crossings.
fn follows_perimeter(
    m: &Mesh,
    ring: &[u32],
    line: &[[f64; 2]],
    i: usize,
    j: usize,
) -> Result<bool, String> {
    if !line[1..line.len() - 1].iter().any(|&p| !inside(m, ring, p)) {
        return Ok(false);
    }
    let n = ring.len();
    let forward = (j + n - i) % n;
    let position = |k: usize| {
        if forward <= n / 2 {
            (k + n - i) % n
        } else {
            (i + n - k) % n
        }
    };
    let mut last = 0;
    for &point in line {
        let (dist2, k) = nearest(m, ring, point);
        let at = position(k);
        let [a, b] = m.ends[ring[k] as usize];
        let length2 = (b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2);
        if i == j || at < last || at > position(j) || dist2 > length2 {
            return Err("the line leaves the area and does not follow its perimeter".into());
        }
        last = at;
    }
    Ok(true)
}

pub fn place(m: &Mesh, line: &[[f64; 2]]) -> Result<Placed, String> {
    let (Some(&p), Some(&q)) = (line.first(), line.last()) else {
        return Err("the line has no points".into());
    };
    if line.len() < 2 {
        return Err("the line has one point".into());
    }
    let ring = perimeter(m)?;
    let (i, j) = (nearest(m, &ring, p).1, nearest(m, &ring, q).1);
    if inside(m, &ring, p) && inside(m, &ring, q) && !follows_perimeter(m, &ring, line, i, j)? {
        let mut cells = Vec::new();
        for c in 0..m.nc {
            let length: f64 = line
                .windows(2)
                .map(|w| length_in_cell(m, c, w[0], w[1]))
                .sum();
            if length > 0.0 {
                cells.push((c as u32, length));
            }
        }
        let total: f64 = cells.iter().map(|c| c.1).sum();
        if !(total > 0.0) {
            return Err("the line crosses no cell".into());
        }
        let length: f64 = line
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum();
        if (total - length).abs() > 1e-6 * length {
            return Err(format!(
                "its cells hold {total} ft of its {length} ft: it runs along a face, leaves the \
                 area, or crosses a cell that is not convex"
            ));
        }
        for c in &mut cells {
            c.1 /= total;
        }
        return Ok(Placed::Cells(cells));
    }
    let (lo, hi) = (i.min(j), i.max(j));
    let n = ring.len();
    Ok(Placed::Faces(if 2 * (hi - lo) <= n {
        ring[lo..=hi].to_vec()
    } else {
        ring[hi..].iter().chain(&ring[..=lo]).copied().collect()
    }))
}
