//! Flow that a law gives and not the momentum equation: boundary lines, and the gates, weirs and
//! breaches between a storage area and the 2D area.
//!
//! The laws are the ones of the Mode 1 solver (`fast-unsteady-2d`: `coupling`, `mesh_connection`,
//! `same_mesh_link`, `breach`), which grades them against HEC-RAS 7.0.2. They are written again here
//! for two reasons: Mode 2 may not link a Mode 1 solver, and these run on doubles with `+ - * /
//! sqrt` only, so that `swe_mode2_lts.cu` gives the same bits. Two things differ on purpose:
//!
//! * the submergence factor of an ogee crest goes to zero with the head difference instead of
//!   stopping at 1e-4 of it, so that level water on both sides is exactly at rest;
//! * tail water above the pool sends the flow back by the same law with the two sides swapped, each
//!   side at its mean stage over the piece.
//!
//! When you change an expression here, change it in the `.cu` file too, and keep the order.

use crate::kernels::{RMIN, bed_limited, cbrt_det, face_friction};
use crate::mesh::Mesh;
use crate::proved::ktab;

/// What drives a face at the end of the mesh.
pub const KIND_STAGE: u32 = 0;
pub const KIND_FLOW: u32 = 1;
pub const KIND_SLOPE: u32 = 2;
pub const KIND_LINK: u32 = 3;

/// "No face" at a face point.
pub const NO_FACE: u32 = u32::MAX;

/// Values of one gate: invert, width, height, sluice, orifice and weir coefficients.
pub const GATE_VALUES: usize = 6;
/// Values of one crest piece: its ends, its level, and the half of the face it lies in.
pub const PIECE_VALUES: usize = 4;
/// Values of one structure: weir coefficient, design head (not positive: broad crest), submergence
/// decay exponent, breach station, breach pipe and weir coefficients, crest level at the breach.
pub const LINK_VALUES: usize = 7;
/// Values of one opening: 0 none, 1 a pipe, 2 open; width, bottom, left side slope, right side
/// slope, top.
pub const BREACH_VALUES: usize = 6;

/// Least head difference that moves water through a gate, and least head.
const GATE_HEAD: f64 = 0.001;

/// The faces at the end of a mesh whose flow comes from a boundary line or a structure, in the
/// arrays an engine uploads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Specials {
    /// One of `KIND_*` for each face.
    pub kind: Vec<u32>,
    /// The square root of the friction slope of a normal-depth face.
    pub root: Vec<f64>,
    /// The structure of a link face, or -1.
    pub link: Vec<i32>,
    /// Stations of the ends of a link face along the structure.
    pub x0: Vec<f64>,
    pub x1: Vec<f64>,
    /// The mesh face between a link face's cell and the cell of the next link face, at either end.
    pub points: Vec<[u32; 2]>,
    pub piece_ptr: Vec<u32>,
    pub pieces: Vec<[f64; PIECE_VALUES]>,
    pub gate_ptr: Vec<u32>,
    pub gates: Vec<[f64; GATE_VALUES]>,
    /// The schedule that opens each gate.
    pub gate_series: Vec<u32>,
    pub links: Vec<[f64; LINK_VALUES]>,
    /// Gate schedules.
    pub series: usize,
}

/// Flow of each face and opening of each gate schedule at the two ends of a window.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DriveEnds {
    pub q0: Vec<f64>,
    pub q1: Vec<f64>,
    pub open0: Vec<f64>,
    pub open1: Vec<f64>,
}

/// A breach opening as the laws read it.
pub type Opening = [f64; BREACH_VALUES];

#[inline(always)]
fn high(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline(always)]
fn low(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// Linear in a short table, held at both ends.
#[inline(always)]
fn table<const N: usize>(xs: &[f64; N], ys: &[f64; N], x: f64) -> f64 {
    if !(x > xs[0]) {
        return ys[0];
    }
    let mut i = 1;
    while i < N {
        if x < xs[i] {
            let t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return ys[i - 1] + t * (ys[i] - ys[i - 1]);
        }
        i += 1;
    }
    ys[N - 1]
}

/// Free correction of an ogee crest (approach height 0.6 of the design head) at a head over the
/// design head.
#[inline(always)]
pub fn ogee_ratio(x: f64) -> f64 {
    table(
        &[0.0, 0.04, 0.16, 0.31, 0.61, 1.0, 1.35, 1.6],
        &[0.785, 0.8, 0.84, 0.88, 0.94, 1.0, 1.04, 1.07],
        x,
    )
}

/// Submergence factor of an ogee crest at a head difference over the head (Design of Small Dams).
#[inline(always)]
pub fn ogee_submergence(x: f64) -> f64 {
    table(
        &[0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85],
        &[0.0, 0.4, 0.6, 0.9, 0.94, 0.97, 0.99, 1.0],
        x,
    )
}

/// Submergence factor of a broad crest at a tail-water depth over the head-water depth.
#[inline(always)]
pub fn broad_submergence(ratio: f64) -> f64 {
    table(
        &[0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0],
        &[1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.35, 0.0],
        ratio,
    )
}

/// A submergence factor to the whole power `times`.
#[inline(always)]
fn decayed(factor: f64, times: f64) -> f64 {
    let mut f = factor;
    let mut k = 1.0;
    while k < times {
        f *= factor;
        k += 1.0;
    }
    f
}

/// A flow, and how fast it follows its two stages: every part of it over that part's own fall.
///
/// The parts of a structure read their tail water at different places. A part goes to zero with its
/// own fall, so its rate stays finite. The whole flow over the fall to the cell's stage does not:
/// that fall can go through zero while water still runs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Drawn {
    pub q: f64,
    pub rate: f64,
}

impl Drawn {
    #[inline(always)]
    fn add(&mut self, q: f64, pool: f64, tail: f64) {
        self.q += q;
        let fall = pool - tail;
        if q != 0.0 && fall != 0.0 {
            self.rate += q / fall;
        }
    }
}

/// Flow over a level crest piece from the side at `pool` to the side whose mean stage is `tail`.
#[inline(always)]
pub fn crest_flow(link: &[f64; LINK_VALUES], z: f64, length: f64, pool: f64, tail: f64) -> f64 {
    let (up, down, sign) = if pool >= tail {
        (pool, tail, 1.0)
    } else {
        (tail, pool, -1.0)
    };
    let head = up - z;
    if !(head > 0.0) || !(up > down) {
        return 0.0;
    }
    let mut q = link[0] * length * (head * head.sqrt());
    if down > z {
        let factor = if link[1] > 0.0 {
            ogee_submergence((up - down) / head)
        } else {
            broad_submergence((down - z) / head)
        };
        q *= decayed(factor, link[2]);
    }
    if link[1] > 0.0 {
        q *= ogee_ratio(head / link[1]);
    }
    sign * q
}

/// Sluice or orifice flow under a gate, or their blend.
#[inline(always)]
fn under_gate(g: f64, gate: &[f64; GATE_VALUES], open: f64, head: f64, fall: f64, sub: f64) -> f64 {
    let area = gate[1] * open;
    let sluice = |h: f64| gate[3] * area * ((g + g) * h).sqrt();
    let orifice = gate[4] * area * ((g + g) * fall).sqrt();
    if sub < 0.67 {
        return sluice(head);
    }
    if sub >= 0.8 {
        return orifice;
    }
    let free = sluice(3.0 * fall);
    free + (sub - 0.67) / (0.8 - 0.67) * (orifice - free)
}

/// Flow through one gate opened by `open`, from the side at `pool` to the side at `tail`.
#[inline(always)]
pub fn gate_flow(g: f64, gate: &[f64; GATE_VALUES], open: f64, pool: f64, tail: f64) -> f64 {
    let (up, down, sign) = if pool >= tail {
        (pool - gate[0], tail - gate[0], 1.0)
    } else {
        (tail - gate[0], pool - gate[0], -1.0)
    };
    if !(open > 0.0) || !(up > 0.0) {
        return 0.0;
    }
    let fall = up - down;
    if down > 0.0 && fall <= GATE_HEAD {
        return 0.0;
    }
    let sub = high(down, 0.0) / up;
    let full = 1.25 * open;
    if up >= full {
        return sign * under_gate(g, gate, open, up, fall, sub);
    }
    let weir = gate[5] * broad_submergence(sub) * gate[1] * (up * up.sqrt());
    if up <= open {
        return sign * weir;
    }
    let under = under_gate(g, gate, open, up, fall, sub);
    sign * (weir + (up - open) / (full - open) * (under - weir))
}

/// Flow through a pipe between `o[2]` and `o[5]`.
#[inline(always)]
pub fn pipe_flow(g: f64, link: &[f64; LINK_VALUES], o: &Opening, pool: f64, tail: f64) -> f64 {
    let (up, down, sign) = if pool >= tail {
        (pool, tail, 1.0)
    } else {
        (tail, pool, -1.0)
    };
    let (width, bottom, top) = (o[1], o[2], o[5]);
    let depth = up - bottom;
    let height = top - bottom;
    if !(depth > 0.0) || !(up > down) || !(height > 0.0) {
        return 0.0;
    }
    let drop = high(up - high(0.5 * (bottom + top), down), 0.0);
    let orifice = link[4] * (width * height) * ((g + g) * drop).sqrt();
    let blend = low(high((depth / height - 1.0) / 0.25, 0.0), 1.0);
    if blend >= 1.0 {
        return sign * orifice;
    }
    let mut weir = link[5] * width * (depth * depth.sqrt());
    if link[1] > 0.0 {
        weir *= ogee_ratio(depth / link[1]);
    }
    if down > bottom {
        let factor = if link[1] > 0.0 {
            ogee_submergence((up - down) / depth)
        } else {
            broad_submergence((down - bottom) / depth)
        };
        weir *= decayed(factor, link[2]);
    }
    sign * (weir + blend * (orifice - weir))
}

/// Flow through the part of an open breach between two points `[station, tail stage]`, the tail
/// water a line between them.
#[inline(always)]
pub fn open_flow(
    link: &[f64; LINK_VALUES],
    o: &Opening,
    pool: f64,
    from: [f64; 2],
    to: [f64; 2],
) -> Drawn {
    let (width, bottom, rim) = (o[1], o[2], high(link[6], o[2]));
    let half = 0.5 * width;
    let wing_left = o[3] * (rim - bottom);
    let wing_right = o[4] * (rim - bottom);
    let xs = [
        link[3] - (half + wing_left),
        link[3] - half,
        link[3] + half,
        link[3] + (half + wing_right),
    ];
    let zs = [rim, bottom, bottom, rim];
    let mut sum = Drawn::default();
    for s in 0..3 {
        let (start, end) = (xs[s], xs[s + 1]);
        let mut l = high(start, from[0]);
        let mut r = low(end, to[0]);
        if !(r > l) {
            continue;
        }
        let grade = (zs[s + 1] - zs[s]) / (end - start);
        let mut zl = zs[s] + (l - start) * grade;
        let mut zr = zs[s] + (r - start) * grade;
        // The tail water is read at the ends of the whole piece, also where its upper part is dry.
        let tail_at = |x: f64| from[1] + (x - from[0]) * (to[1] - from[1]) / (to[0] - from[0]);
        let mean = 0.5 * (tail_at(l) + tail_at(r));
        let (up, down, sign) = if pool >= mean {
            (pool, mean, 1.0)
        } else {
            (mean, pool, -1.0)
        };
        if !(up > down) {
            continue;
        }
        if s != 1 && (zl > up || zr > up) {
            let edge = start + (up - zs[s]) / grade;
            if zl > up {
                l = high(l, edge);
                zl = up;
            } else {
                r = low(r, edge);
                zr = up;
            }
        }
        let length = r - l;
        if !(length > 0.0) {
            continue;
        }
        let (dl, dr) = (high(up - zl, 0.0), high(up - zr, 0.0));
        let depth = up - 0.5 * (zl + zr);
        if !(depth > 0.0) {
            continue;
        }
        let mut q = if s == 1 {
            dl * dl.sqrt() * length * link[5]
        } else {
            0.4 * link[5] * (dl * dl * dl.sqrt() - dr * dr * dr.sqrt()) / grade
        };
        let ratio = (up - down) / depth;
        if ratio < 1.0 {
            q *= decayed(ogee_submergence(ratio), link[2]);
        }
        if link[1] > 0.0 {
            q *= ogee_ratio(depth / link[1]);
        }
        sum.add(sign * q, pool, mean);
    }
    sum
}

/// Flow from the storage area into the 2D area through link face `k` (its place in `specials`), with
/// `opened` the opening of each gate schedule and `breach` the opening of each structure.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
pub fn link_flow(
    m: &Mesh,
    g: f64,
    k: usize,
    eta: &[f64],
    vol: &[f64],
    opened: impl Fn(usize) -> f64,
    breach: &[Opening],
) -> Drawn {
    let s = &m.specials;
    let f = m.first_special() + k;
    let (a, b) = (m.ca[f] as usize, m.cb[f] as usize);
    let pool = eta[a];
    // A dry cell stands at its bed: it holds nothing that could flow back.
    let own = if !(vol[b] > 0.0) && eta[b] > pool {
        pool
    } else {
        eta[b]
    };
    // The tail water at the two face points: the water surface of the mesh face that ends there where
    // that face is wet, the cell's own stage where not. A dry cell has a level line.
    let point = |side: usize| {
        let p = s.points[k][side];
        if p == NO_FACE || !(vol[b] > 0.0) {
            return own;
        }
        let p = p as usize;
        let (pa, pb) = (m.ca[p] as usize, m.cb[p] as usize);
        let (upper, lower) = if eta[pa] >= eta[pb] {
            (pa, pb)
        } else {
            (pb, pa)
        };
        if !(vol[upper] > 0.0) {
            return own;
        }
        let z = bed_limited(eta[pa], eta[pb], m.bed[pa], m.bed[pb], m.crest[p]);
        // Between the two stages also after rounding: level water gives its own level.
        let z = high(z, eta[lower]);
        if z > m.crest[p] { z } else { own }
    };
    let ends = [point(0), point(1)];
    let (x0, x1) = (s.x0[k], s.x1[k]);
    let mid = 0.5 * (x0 + x1);
    let link = &s.links[s.link[k] as usize];
    let o = &breach[s.link[k] as usize];
    let mut all = Drawn::default();
    for j in s.gate_ptr[k] as usize..s.gate_ptr[k + 1] as usize {
        let open = opened(s.gate_series[j] as usize);
        all.add(gate_flow(g, &s.gates[j], open, pool, own), pool, own);
    }
    // The stretch an open breach has taken out of the crest.
    let (mut cut0, mut cut1) = (0.0, 0.0);
    if o[0] > 1.5 {
        let depth = high(link[6], o[2]) - o[2];
        let reach_left = 0.5 * o[1] + o[3] * depth;
        let reach_right = 0.5 * o[1] + o[4] * depth;
        cut0 = link[3] - reach_left;
        cut1 = link[3] + reach_right;
    }
    for j in s.piece_ptr[k] as usize..s.piece_ptr[k + 1] as usize {
        let p = &s.pieces[j];
        let (from, to) = (p[0], p[1]);
        let mean = 0.5 * (from + to);
        let tail = if p[3] < 0.5 {
            ends[0] + (mean - x0) * (own - ends[0]) / (mid - x0)
        } else {
            own + (mean - mid) * (ends[1] - own) / (x1 - mid)
        };
        let gone = high(low(to, cut1) - high(from, cut0), 0.0);
        let length = to - from - gone;
        if length > 0.0 {
            all.add(crest_flow(link, p[2], length, pool, tail), pool, tail);
        }
    }
    if o[0] > 1.5 {
        let left = open_flow(link, o, pool, [x0, ends[0]], [mid, own]);
        let right = open_flow(link, o, pool, [mid, own], [x1, ends[1]]);
        for part in [left, right] {
            all.q += part.q;
            all.rate += part.rate;
        }
    } else if o[0] > 0.5 && x0 <= link[3] && link[3] < x1 {
        let tail = ends[0] + (link[3] - x0) * (ends[1] - ends[0]) / (x1 - x0);
        all.add(pipe_flow(g, link, o, pool, tail), pool, tail);
    }
    all
}

/// Flow area of a special face at the stage of its inner cell, and its conveyance over the friction
/// slope's root.
#[inline(always)]
pub fn inner_section(m: &Mesh, f: usize, eta: f64) -> [f64; 2] {
    let (lo, hi) = (m.ft_off[f] as usize, (m.ft_off[f] + m.ft_cnt[f]) as usize);
    let (tz, ta) = (&m.ft_z[lo..hi], &m.ft_a[lo..hi]);
    let z = high(eta, m.crest[f]);
    let p = ktab::look(tz, ta, &m.ft_k[lo..hi], m.width[f], z);
    if !(p.area > 0.0) {
        return [0.0; 2];
    }
    let (rad, n) = face_friction(tz, ta, &m.ft_r[lo..hi], &m.ft_n[lo..hi], z, p);
    if !(rad > RMIN) || !(n > 0.0) {
        return [p.area, 0.0];
    }
    let c = cbrt_det(rad);
    [p.area, p.area * (c * c) / n]
}

/// The velocity a flow gives its face: over the area at the inner stage, and not above the critical
/// velocity of that flow over the width of the face.
#[inline(always)]
pub fn face_velocity(g: f64, width: f64, area: f64, q: f64) -> f64 {
    let size = if q < 0.0 { -q } else { q };
    if !(size > 0.0) {
        return 0.0;
    }
    let critical = cbrt_det(g * size / width);
    let mut u = critical;
    if area > 0.0 && size < area * critical {
        u = size / area;
    }
    if q < 0.0 { -u } else { u }
}

/// `[A/d, A u]` of a special face for the step limits. To the conductance of its area a structure
/// adds the one that makes the step resolve how fast its flow follows the two stages, the rate of
/// [`Drawn`].
#[inline(always)]
pub fn special_conductance(
    m: &Mesh,
    g: f64,
    f: usize,
    eta: &[f64],
    slope: &[f64],
    Drawn { q, rate }: Drawn,
) -> [f64; 2] {
    let b = m.cb[f] as usize;
    let mut c = inner_section(m, f, eta[b])[0] * m.inv_dist[f];
    if m.specials.kind[f - m.first_special()] == KIND_LINK {
        c += 8.0 * (rate * rate) / (g * slope[b]);
    }
    [c, q]
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAM: [f64; LINK_VALUES] = [3.82, 20.0, 1.0, 100.0, 0.5, 2.6, 683.0];

    #[test]
    fn level_water_does_not_move() {
        let gate = [590.0, 7.0, 15.0, 0.65, 0.8, 3.0];
        for z in [580.0, 591.0, 600.0, 640.0, 690.0] {
            assert_eq!(gate_flow(32.174, &gate, 4.0, z, z), 0.0);
            assert_eq!(crest_flow(&DAM, 657.0, 50.0, z, z), 0.0);
            for o in [
                [2.0, 50.0, 600.0, 0.5, 0.5, 0.0],
                [1.0, 50.0, 600.0, 0.0, 0.0, 640.0],
            ] {
                assert_eq!(
                    open_flow(&DAM, &o, z, [0.0, z], [200.0, z]),
                    Drawn::default()
                );
                assert_eq!(pipe_flow(32.174, &DAM, &o, z, z), 0.0);
            }
        }
    }

    /// The spillway of a dam whose tail cell fills to the level of the pool while the water beside it
    /// is low: it still runs, and what the step limit sees of it must not blow up there.
    #[test]
    fn the_rate_stays_finite_where_the_tail_cell_passes_the_pool() {
        let pool = 604.0;
        let rate = |own: f64| {
            let mut all = Drawn::default();
            for (tail, length) in [(598.0 + 0.5 * (own - 598.0), 40.0), (own, 40.0)] {
                all.add(crest_flow(&DAM, 600.0, length, pool, tail), pool, tail);
            }
            assert!(all.q > 0.0, "{own}: {all:?}");
            all.rate
        };
        let far = rate(pool - 0.05);
        for d in [
            1.0e-2, 1.0e-4, 1.0e-6, 1.0e-9, 0.0, -1.0e-9, -1.0e-6, -1.0e-4, -1.0e-2,
        ] {
            let near = rate(pool - d);
            assert!(near > 0.0 && near < 1.1 * far, "{d}: {near} against {far}");
        }
    }

    #[test]
    fn a_law_is_odd_in_the_two_sides_and_grows_with_the_fall() {
        let gate = [590.0, 7.0, 15.0, 0.65, 0.8, 3.0];
        let laws: [&dyn Fn(f64, f64) -> f64; 4] = [
            &|a, b| gate_flow(32.174, &gate, 4.0, a, b),
            &|a, b| crest_flow(&DAM, 600.0, 50.0, a, b),
            &|a, b| pipe_flow(32.174, &DAM, &[1.0, 50.0, 595.0, 0.0, 0.0, 605.0], a, b),
            &|a, b| {
                let o = [2.0, 50.0, 595.0, 0.5, 0.5, 0.0];
                open_flow(&DAM, &o, a, [0.0, b], [200.0, b]).q
            },
        ];
        for (k, law) in laws.iter().enumerate() {
            for up in [596.5, 604.0, 620.0] {
                let mut last = 0.0;
                for i in 0..200 {
                    let down = up - 0.05 * f64::from(i);
                    let q = law(up, down);
                    assert_eq!(q, -law(down, up), "law {k}: {up} {down}");
                    // The blend of sluice and orifice flow is not monotone: 5 % is its dip.
                    assert!(q >= 0.95 * last, "law {k}: {up} {down}: {q} after {last}");
                    last = q;
                }
            }
        }
    }

    /// Rows of the native Dam gate of BaldEagleDamBrk p01: pool 650 ft, two gates 7 ft wide.
    #[test]
    fn a_free_sluice_gate_gives_the_native_flow() {
        let gate = [590.0, 7.0, 15.0, 0.65, 0.8, 3.0];
        let q = 2.0 * gate_flow(32.174_05, &gate, 2.0, 650.0, 585.0);
        assert!((q - 1130.86).abs() < 0.05, "{q}");
    }

    #[test]
    fn a_breach_cut_at_the_water_is_the_wetted_trapezoid() {
        // Free flow, no ogee correction: the bottom as a level weir and two triangles.
        let link = [3.0, 0.0, 1.0, 100.0, 0.5, 2.6, 610.0];
        let o = [2.0, 20.0, 600.0, 1.0, 1.0, 0.0];
        let h: f64 = 4.0;
        let want = 2.6 * 20.0 * h.powf(1.5) + 2.0 * 0.4 * 2.6 * h.powf(2.5);
        let mut got = 0.0;
        for k in 0..10 {
            let x = 20.0 * f64::from(k);
            got += open_flow(&link, &o, 604.0, [x, 500.0], [x + 20.0, 500.0]).q;
        }
        assert!((got - want).abs() < 1.0e-9 * want, "{got} {want}");
        // Unequal slopes: left 0.25, right 0.75 sum to the same total area and free discharge.
        let asym = [2.0, 20.0, 600.0, 0.25, 0.75, 0.0];
        let left_q = open_flow(&link, &asym, 604.0, [0.0, 500.0], [100.0, 500.0]).q;
        let right_q = open_flow(&link, &asym, 604.0, [100.0, 500.0], [200.0, 500.0]).q;
        let want_left = 2.6 * 10.0 * h.powf(1.5) + 0.25 * 0.4 * 2.6 * h.powf(2.5);
        let want_right = 2.6 * 10.0 * h.powf(1.5) + 0.75 * 0.4 * 2.6 * h.powf(2.5);
        assert!((left_q - want_left).abs() < 1.0e-9 * want_left);
        assert!((right_q - want_right).abs() < 1.0e-9 * want_right);
    }
}
