//! Hydraulic properties of a cross section at a water surface, from the exact station-elevation
//! geometry, as the HEC-RAS 7.0.2 steady-flow computation reports them.
//!
//! Our own code: each rule is stated as an assumption and checked against the HEC-RAS steady
//! output of the initial profile (`<project>.ic.o##`): area, wetted perimeter, conveyance,
//! alpha, velocity head,
//! energy grade and top width are bitwise at every cross section of JunctionHydraulics p04 and
//! 3ReachUnsteady p02. All arithmetic is float32 in the native order; the libm calls are `powf`
//! (conveyance, Froude) and an integer cube.
//!
//! Steps, for water surface `ws` and flow `q`:
//! 1. Wet intervals: left-to-right scan of the polyline. For each crossing, evaluate
//!    the interpolation in the direction from the dry endpoint to the wet endpoint.
//! 2. Roughness sections: the wet intervals split at the Manning's n break stations that lie
//!    outside the channel, with the channel `[bank_left, bank_right]` as one section.
//! 3. Pieces: the wet intervals split at the roughness limits and ineffective-flow boundaries.
//!    A piece below its ineffective-flow trigger carries no flow. Above a permanent trigger,
//!    only the area above the trigger contributes to active conveyance.
//! 4. Each piece is walked from its left end: both ends of a sub-segment are first lowered to the
//!    water surface, then an end that falls inside the segment is replaced by the interpolated
//!    ground point (not lowered). Wetted perimeter `sqrt(dy^2 + dx^2)`, area
//!    `((d1 + d2) 0.5) dx`.
//! 5. Piece totals go to the roughness section holding their midpoint; sections to the left
//!    overbank, channel or right overbank by their right station.
//! 6. Conveyance `(1.48592 / n) (A/P)^(2/3) A` per overbank roughness section and for the whole
//!    channel; alpha from the three subsections; velocity head `(V V alpha) / 2g`. When several
//!    n values lie in the channel, the pieces are also split at those breaks and the channel n
//!    is the composite `(sum P n^1.5 / sum P)^(2/3)`, clamped to the range
//!    of the contributing values (checked against the Manati Lower `ic.o01` conveyances).

use super::xgeom::{Ineffective, XsNode};

pub const BIG: f32 = 3.4e38;
const HALF: f32 = 0.5;
/// Manning constant of the steady routines (English units). 1.48592 is used, not 1.486: only
/// that value reproduces the native conveyances bitwise.
pub const C_MANN: f32 = 1.485_92;

/// `powf` as the native libm computes it for these arguments: the double-precision power
/// rounded once to float.
#[inline]
pub fn powf(a: f32, b: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    (a as f64).powf(b as f64) as f32
}

/// Integer power `x^3`: the cube in double precision, rounded once.
#[inline]
pub fn cube(x: f32) -> f32 {
    let d = x as f64;
    ((d * d) * d) as f32
}

/// Linear interpolation: the abscissa where the line through `(x1, y1)`, `(x2, y2)` takes ordinate
/// `w`, anchored at the second point.
#[inline]
pub fn line_interp(y1: f32, y2: f32, w: f32, x1: f32, x2: f32) -> f32 {
    if y2 != y1 {
        ((x2 - x1) * (y2 - w)) / (y1 - y2) + x2
    } else {
        (x1 + x2) / 2.0
    }
}

/// Ordered search: one-based index of the first element `>= x` (`n + 1` if none) and whether it
/// is equal to `x`.
#[inline]
pub fn first_at_or_above(a: &[f32], x: f32) -> (usize, bool) {
    for (k, &v) in a.iter().enumerate() {
        if x <= v {
            return (k + 1, v == x);
        }
    }
    (a.len() + 1, false)
}

/// Hydraulic quantities of one section at one water surface (the fields the steady routines
/// read).
#[derive(Debug, Clone, Copy, Default)]
pub struct Hyd {
    pub ws: f32,
    pub eg: f32,
    pub depth: f32,
    pub vh: f32,
    /// Total, left overbank, channel, right overbank (3.4e38 for a dry subsection).
    pub q: [f32; 4],
    pub a: [f32; 4],
    pub p: [f32; 4],
    pub k: [f32; 4],
    pub v: [f32; 4],
    pub alpha: f32,
    pub beta: f32,
    /// Top width of the flowing (effective) water surface.
    pub top_width: f32,
    pub froude: f32,
    /// Specific force `beta Q^2 / (g A) + A ybar` of the flowing area.
    pub momentum: f32,
}

/// A cross section prepared for the steady routines.
#[derive(Debug, Clone)]
pub struct XsSteady {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub n_sta: Vec<f32>,
    pub n_val: Vec<f32>,
    vertical_n: Option<super::xgeom::VerticalN>,
    /// Water surface the start profile takes here instead of a computed step.
    pub(crate) prescribed: Option<f32>,
    pub bank_left: f32,
    pub bank_right: f32,
    pub contraction: f32,
    pub expansion: f32,
    /// Minor loss coefficient for the reach to the next section downstream.
    pub minor_loss: f32,
    pub len: [f32; 3],
    pub ineffective: Vec<Ineffective>,
    pub(super) pilot_channel: bool,
    levees: super::levee::Levees,
    stage_breaks: Vec<f32>,
    /// Lowest ground elevation.
    pub zmin: f32,
    /// Lowest channel elevation.
    pub zmin_ch: f32,
    /// Highest ground elevation.
    pub zmax: f32,
    /// Lowest subsection minimum plus 0.01.
    pub zmin01: f32,
    /// Main-channel conveyance uses the composite channel n.
    pub composite: bool,
    /// The main channel is subdivided at its n breaks: several n values and no steep bank.
    subdivided: bool,
    /// See [`XsSteady::between_levels`].
    by_level: bool,
}

#[derive(Default)]
struct Scratch {
    wet: Vec<[f32; 2]>,
    nsec: Vec<[f32; 2]>,
    segs: Vec<[f32; 2]>,
    tmp: Vec<[f32; 2]>,
    ineff: Vec<EffectiveFlow>,
    na: Vec<f32>,
    np: Vec<f32>,
    /// Wetted perimeter of each piece in `segs` (0 for an inactive piece).
    pp: Vec<f32>,
    /// Manning's n of each region at the water surface.
    roughness: Vec<f32>,
}

#[derive(Clone, Copy)]
pub(super) enum EffectiveFlow {
    Full,
    Inactive,
    Above(f32),
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// Splits the interval list at `b` when `b` lies strictly inside one of its intervals.
fn split_at(list: &mut Vec<[f32; 2]>, b: f32) {
    let mut k = list.len() + 1;
    let mut eq = false;
    for (i, s) in list.iter().enumerate() {
        if b <= s[1] {
            k = i + 1;
            eq = s[1] == b;
            break;
        }
    }
    if k <= list.len() && !eq && list[k - 1][0] < b {
        let right = list[k - 1][1];
        list[k - 1][1] = b;
        list.insert(k, [b, right]);
    }
}

impl XsSteady {
    /// Number of Manning's n regions that overlap the main channel.
    fn channel_regions(&self) -> usize {
        let (lb, rb) = (self.bank_left, self.bank_right);
        (0..self.n_sta.len())
            .filter(|&k| {
                let next = self.n_sta.get(k + 1).copied().unwrap_or(f32::INFINITY);
                next > lb && self.n_sta[k] < rb
            })
            .count()
    }

    pub(super) fn stage_breaks(&self) -> &[f32] {
        &self.stage_breaks
    }

    /// The levels at which ineffective areas of this section start to carry flow, lowest first,
    /// where the start profile solves the section once per range between them (HEC-RAS 6.6).
    pub(super) fn flow_levels(&self) -> Vec<f32> {
        let mut levels: Vec<f32> = self
            .ineffective
            .iter()
            .filter(|a| self.by_level && !a.permanent && self.zmin01 < a.elev && a.elev <= 3e38)
            .map(|a| a.elev)
            .collect();
        levels.sort_unstable_by(f32::total_cmp);
        levels.dedup();
        levels
    }

    /// This section with its ineffective areas at or below `level` carrying flow at every stage
    /// and the others at none, so that its geometry does not change with the stage.
    pub(super) fn between_levels(&self, level: Option<f32>) -> Self {
        let mut fixed = self.clone();
        for area in fixed.ineffective.iter_mut().filter(|a| !a.permanent) {
            area.elev = if level.is_some_and(|z| area.elev <= z) {
                f32::MIN
            } else {
                f32::MAX
            };
            fixed
                .stage_breaks
                .retain(|&z| self.levees.crests().any(|c| c == z));
        }
        fixed.by_level = false;
        fixed
    }

    pub(super) fn lowest_effective_stage(&self) -> f32 {
        if self.ineffective.is_empty() {
            return self.zmin01;
        }
        let (first, last) = (self.x[0], self.x[self.x.len() - 1]);
        let mut minimum = f32::INFINITY;
        let mut left = first;
        for block in &self.ineffective {
            let right = block.x_left.min(last);
            if left < right {
                minimum = minimum.min(self.lowest_in_interval(left, right));
            }
            let blocked_left = left.max(block.x_left);
            let blocked_right = block.x_right.min(last);
            if blocked_left < blocked_right {
                minimum = minimum.min(
                    self.lowest_in_interval(blocked_left, blocked_right)
                        .max(block.elev),
                );
            }
            left = left.max(block.x_right);
        }
        if left < last {
            minimum = minimum.min(self.lowest_in_interval(left, last));
        }
        minimum + 0.01
    }

    fn lowest_in_interval(&self, left: f32, right: f32) -> f32 {
        let edges = self.right_elevation(left).min(self.ground_at(right).0);
        self.x
            .iter()
            .zip(&self.y)
            .filter_map(|(&x, &z)| (left < x && x < right).then_some(z))
            .fold(edges, f32::min)
    }

    pub fn new(n: &XsNode) -> Self {
        let (x, y) = (&n.x, &n.y);
        let sub = |a: f32, b: f32| {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for (&xi, &yi) in x.iter().zip(y) {
                if a <= xi && xi <= b {
                    lo = lo.min(yi);
                    hi = hi.max(yi);
                }
            }
            (lo, hi)
        };
        let parts = [
            sub(x[0], n.bank_left),
            sub(n.bank_left, n.bank_right),
            sub(n.bank_right, x[x.len() - 1]),
        ];
        let zmin = parts.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
        let zmax = parts.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        let zmin01 = parts
            .iter()
            .map(|p| p.0 + 0.01)
            .fold(f32::INFINITY, f32::min);
        let mut stage_breaks: Vec<_> = n
            .levees
            .crests()
            .chain(
                n.ineffective
                    .iter()
                    .filter(|a| !a.permanent)
                    .map(|a| a.elev),
            )
            .filter(|&z| zmin01 < z && z <= 3e38)
            .collect();
        stage_breaks.sort_unstable_by(f32::total_cmp);
        stage_breaks.dedup();
        let mut xs = Self {
            x: x.clone(),
            y: y.clone(),
            n_sta: n.n_sta.clone(),
            n_val: n.n_val.clone(),
            vertical_n: n.vertical_n.clone(),
            prescribed: None,
            bank_left: n.bank_left,
            bank_right: n.bank_right,
            contraction: n.contraction,
            expansion: n.expansion,
            minor_loss: n.minor_loss,
            len: n.len,
            ineffective: n.ineffective.clone(),
            pilot_channel: n.pilot_channel,
            levees: n.levees,
            stage_breaks,
            zmin,
            zmin_ch: parts[1].0,
            zmax,
            zmin01,
            composite: false,
            subdivided: false,
            by_level: n.by_level,
        };
        if xs.channel_regions() > 1 {
            xs.composite = !n.subdivided;
            xs.subdivided = n.subdivided;
        }
        xs.levees = xs.levees.with_ground(|station| xs.ground_at(station).0);
        xs
    }

    /// Ground elevation at station `xq`, the next vertex after it and that
    /// vertex's zero-based index.
    #[inline]
    pub fn ground_at(&self, xq: f32) -> (f32, f32, f32, usize) {
        let (x, y) = (&self.x, &self.y);
        let n = x.len();
        let (k, eq) = first_at_or_above(x, xq);
        if eq {
            let yv = y[k - 1];
            if k < n {
                return (yv, x[k], y[k], k + 1);
            }
            return (yv, xq, yv, k + 1);
        }
        let k = k.max(2);
        if k > n {
            return (BIG, BIG, BIG, k);
        }
        let yv = line_interp(x[k - 2], x[k - 1], xq, y[k - 2], y[k - 1]);
        (yv, x[k - 1], y[k - 1], k)
    }

    /// Ground elevation on the right face of a vertical segment.
    pub(super) fn right_elevation(&self, station: f32) -> f32 {
        let after = self.x.partition_point(|&x| x <= station);
        if after > 0 && self.x[after - 1] == station {
            self.y[after - 1]
        } else {
            self.ground_at(station).0
        }
    }

    /// At an above-trigger permanent area, start and end its split at the ground crossing
    /// if the nominal bound is on ground higher than the trigger.
    fn permanent_bounds(&self, left: f32, right: f32, crest: f32) -> (f32, f32) {
        let line = || self.x.windows(2).zip(self.y.windows(2));
        let left = if crest < self.ground_at(left).0 {
            let first = self.x[1..].partition_point(|&x| x < left);
            line()
                .skip(first)
                .find(|(_, y)| crest <= y[0] && y[1] <= crest)
                .map_or(left, |(x, y)| line_interp(y[0], y[1], crest, x[0], x[1]))
        } else {
            left
        };
        let right = if crest < self.right_elevation(right) {
            let last = self.x[..self.x.len() - 1].partition_point(|&x| x <= right);
            line()
                .take(last)
                .rev()
                .find(|(_, y)| crest <= y[1] && y[0] <= crest)
                .map_or(right, |(x, y)| line_interp(y[1], y[0], crest, x[1], x[0]))
        } else {
            right
        };
        (left, right)
    }

    fn wet(&self, ws: f32, out: &mut Vec<[f32; 2]>) {
        out.clear();
        let (x, y) = (&self.x, &self.y);
        let mut start = if y[0] < ws { Some(x[0]) } else { None };
        for k in 1..x.len() {
            let (y1, y2) = (y[k - 1], y[k]);
            match start {
                None if y1 >= ws && y2 < ws => {
                    start = Some(line_interp(y1, y2, ws, x[k - 1], x[k]));
                }
                Some(s) if y1 < ws && y2 >= ws => {
                    // Keep the dry-to-wet argument order on the rising bank.
                    out.push([s, line_interp(y2, y1, ws, x[k], x[k - 1])]);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            out.push([s, x[x.len() - 1]]);
        }
        self.levees.trim_wet_intervals(ws, out);
    }

    /// Roughness sections: overbank n breaks first, then the channel as one section.
    fn nsections(&self, wet: &[[f32; 2]], s: &mut Vec<[f32; 2]>, copy: &mut Vec<[f32; 2]>) {
        s.clear();
        s.extend_from_slice(wet);
        let (lb, rb) = (self.bank_left, self.bank_right);
        for &b in &self.n_sta {
            if !(b < lb || rb < b) {
                continue;
            }
            let (mut k, eq) = first_end_at_or_above(s, b);
            if eq {
                k += 1;
            }
            if k > s.len() {
                break;
            }
            if s[k - 1][0] < b {
                let right = s[k - 1][1];
                s[k - 1][1] = b;
                s.insert(k, [b, right]);
            }
        }
        copy.clear();
        copy.extend_from_slice(s);
        let (mut k, eq) = first_end_at_or_above(s, lb);
        if eq {
            k += 1;
        }
        if k > s.len() {
            return;
        }
        let xl = s[k - 1][0];
        let pos = if lb <= xl {
            if rb <= xl || (xl == lb && rb == s[k - 1][1]) {
                return;
            }
            k - 1
        } else {
            s[k - 1][1] = lb;
            k
        };
        s.truncate(pos);
        s.push([lb, rb]);
        let (j, eq) = first_end_at_or_above(copy, rb);
        let j2 = j + usize::from(eq);
        if j2 > copy.len() {
            return;
        }
        let start = s.len();
        s.extend_from_slice(&copy[j2 - 1..]);
        if s[start][0] < rb {
            s[start][0] = rb;
        }
    }

    /// Area and wetted perimeter of the wet piece `[a, b]`.
    fn walk(&self, ws: f32, a: f32, b: f32, flow: EffectiveFlow) -> (f32, f32, f32) {
        let (x, y) = (&self.x, &self.y);
        let (mut y1, mut nx, mut ny, mut k) = self.ground_at(a);
        let mut x1 = a;
        let mut area = 0.0f32;
        // The section ends act as vertical walls when the water covers the endpoints.
        let mut per = if a == x[0] { (ws - y[0]).max(0.0) } else { 0.0 };
        let mut mom = 0.0f32;
        loop {
            if ws < y1 {
                y1 = ws;
            }
            let mut x2 = nx;
            let mut y2 = if ws < ny { ws } else { ny };
            let last;
            if b < x2 {
                x2 = b;
                y2 = self.ground_at(b).0;
                last = true;
            } else {
                // Reach the right face of a wall at the end of the wetted piece.
                last = x2 == b && x.get(k).copied() != Some(b);
            }
            let (hi, lo) = if y1 < y2 { (y2, y1) } else { (y1, y2) };
            let dx = x2 - x1;
            per += ((hi - lo) * (hi - lo) + dx * dx).sqrt();
            if dx > 0.0 {
                let (d1, d2) = match flow {
                    EffectiveFlow::Above(crest) => (ws - y1.max(crest), ws - y2.max(crest)),
                    _ => (ws - y1, ws - y2),
                };
                area += (d1 + d2) * HALF * dx;
                let dmin = if d2 <= d1 { d2 } else { d1 };
                let dd = (d1 - d2).abs();
                let mut m = HALF * dmin * dmin * dx;
                if 0.0 < dd {
                    let triangle_centroid = dmin + dd / 3.0;
                    m += match flow {
                        EffectiveFlow::Above(_) => triangle_centroid * HALF * dd * dx,
                        _ => dd * HALF * dx * triangle_centroid,
                    };
                }
                mom += m;
            }
            if last {
                break;
            }
            x1 = x2;
            y1 = y2;
            if k < x.len() {
                nx = x[k];
                ny = y[k];
                k += 1;
            } else {
                nx = BIG;
                ny = BIG;
            }
        }
        if b == x[x.len() - 1] {
            per += (ws - y[y.len() - 1]).max(0.0);
        }
        (area, per, mom)
    }

    /// Manning's n of the region containing station `xs` (ordered search with the
    /// equality adjustment, clamped to the table).
    #[inline]
    fn n_at(&self, roughness: &[f32], xs: f32) -> f32 {
        let (k, eq) = first_at_or_above(&self.n_sta, xs);
        let j = (usize::from(eq) + k)
            .saturating_sub(1)
            .clamp(1, self.n_sta.len());
        roughness[j - 1]
    }

    /// Search over the n break stations: n of the last region starting at or left
    /// of `xs`.
    #[inline]
    fn n_left_of(&self, roughness: &[f32], xs: f32) -> f32 {
        let k = self.n_sta.iter().rposition(|&s| s <= xs).unwrap_or(0);
        roughness[k]
    }

    /// The composite main-channel n `(sum P n^1.5 / sum P)^(2/3)` over the
    /// effective channel pieces, clamped to the range of the contributing n values.
    fn composite_n(
        &self,
        roughness: &[f32],
        segs: &[[f32; 2]],
        ineff: &[EffectiveFlow],
        pp: &[f32],
    ) -> f32 {
        let (lb, rb) = (self.bank_left, self.bank_right);
        let lefts = segs.iter().map(|s| s[0]);
        let first = lefts
            .clone()
            .position(|l| lb <= l)
            .map_or(segs.len() + 1, |k| k + 1);
        let last = segs
            .iter()
            .position(|s| rb <= s[1])
            .map_or(segs.len() + 1, |k| k + 1)
            .min(segs.len());
        if last <= first {
            let s = segs[first - 1];
            return self.n_left_of(roughness, (s[0] + s[1]) * HALF);
        }
        let (mut lo, mut hi) = (BIG, -BIG);
        let (mut spn, mut sp) = (0.0f32, 0.0f32);
        for k in first..=last {
            let s = segs[k - 1];
            if matches!(ineff[k - 1], EffectiveFlow::Inactive) || !(rb > s[0]) || !(s[1] > lb) {
                continue;
            }
            let n = self.n_left_of(roughness, (s[0] + s[1]) * HALF);
            lo = lo.min(n);
            hi = hi.max(n);
            spn += pp[k - 1] * powf(n, 1.5);
            sp += pp[k - 1];
        }
        let nc = powf(spn / sp, 2.0 / 3.0);
        if lo > nc || nc > hi {
            nc.min(hi).max(lo)
        } else {
            nc
        }
    }

    /// Main-channel conveyance summed over the n regions of a channel without a steep bank.
    fn subdivided_conveyance(
        &self,
        ws: f32,
        roughness: &[f32],
        segs: &[[f32; 2]],
        ineff: &[EffectiveFlow],
        pp: &[f32],
    ) -> f32 {
        let region = |s: &[f32; 2]| {
            let mid = (s[0] + s[1]) * HALF;
            self.n_sta.iter().rposition(|&b| b <= mid).unwrap_or(0)
        };
        let conveyance = |k: usize, area: f32, perimeter: f32| {
            if area <= 0.0 || perimeter <= 0.0 {
                0.0
            } else {
                (C_MANN / roughness[k]) * crate::libm::two_thirds(area / perimeter) * area
            }
        };
        let (mut total, mut area, mut perimeter) = (0.0f32, 0.0f32, 0.0f32);
        let mut current = 0;
        for ((s, &flow), &p) in segs.iter().zip(ineff).zip(pp) {
            let mid = (s[0] + s[1]) * HALF;
            if mid <= self.bank_left
                || self.bank_right < mid
                || matches!(flow, EffectiveFlow::Inactive)
            {
                continue;
            }
            let k = region(s);
            if k != current {
                total += conveyance(current, area, perimeter);
                (current, area, perimeter) = (k, 0.0, 0.0);
            }
            area += self.walk(ws, s[0], s[1], flow).0;
            perimeter += p;
        }
        total + conveyance(current, area, perimeter)
    }

    /// Hydraulic properties at water surface `ws` and flow `q`; `g` is the plan gravity.
    pub fn hydpar(&self, ws: f32, q: f32, g: f32) -> Hyd {
        SCRATCH.with(|c| self.hydpar_in(&mut c.borrow_mut(), ws, q, g))
    }

    fn hydpar_in(&self, sc: &mut Scratch, ws: f32, q: f32, g: f32) -> Hyd {
        let (lb, rb) = (self.bank_left, self.bank_right);
        let g2 = g * 2.0;
        let Scratch {
            wet,
            nsec,
            segs,
            tmp,
            ineff,
            na,
            np,
            pp,
            roughness,
        } = sc;
        let roughness: &[f32] = if let Some(table) = &self.vertical_n {
            table.at(ws, roughness);
            roughness
        } else {
            &self.n_val
        };
        self.wet(ws, wet);
        self.nsections(wet, nsec, tmp);
        segs.clear();
        segs.extend_from_slice(wet);
        for s in nsec.iter() {
            split_at(segs, s[0]);
            split_at(segs, s[1]);
        }
        if self.composite || self.subdivided {
            for &b in &self.n_sta {
                if lb < b && b < rb {
                    split_at(segs, b);
                }
            }
        }
        let (x0, xn) = (self.x[0], self.x[self.x.len() - 1]);
        for z in &self.ineffective {
            if x0 < z.x_right && z.x_left < xn && (ws <= z.elev || z.permanent) {
                let (left, right) = (x0.max(z.x_left), xn.min(z.x_right));
                let (left, right) = if z.permanent && z.elev < ws {
                    self.permanent_bounds(left, right, z.elev)
                } else {
                    (left, right)
                };
                split_at(segs, left);
                split_at(segs, right);
            }
        }
        ineff.clear();
        for s in segs.iter() {
            let mid = if s[0] == s[1] {
                s[0]
            } else {
                (s[0] + s[1]) * HALF
            };
            let mut flow = EffectiveFlow::Full;
            if !self.ineffective.is_empty() {
                let mut k = self.ineffective.len() + 1;
                let mut eq = false;
                for (i, z) in self.ineffective.iter().enumerate() {
                    if mid <= z.x_right {
                        k = i + 1;
                        eq = z.x_right == mid;
                        break;
                    }
                }
                if eq {
                    k += 1;
                }
                if k <= self.ineffective.len() && self.ineffective[k - 1].x_left < mid {
                    let z = self.ineffective[k - 1];
                    if ws <= z.elev {
                        flow = EffectiveFlow::Inactive;
                    } else if z.permanent {
                        flow = EffectiveFlow::Above(z.elev);
                    }
                }
            }
            ineff.push(flow);
        }
        // Pieces -> roughness sections by midpoint.
        na.clear();
        na.resize(nsec.len(), 0.0);
        np.clear();
        np.resize(nsec.len(), 0.0);
        let mut tw = [0.0f32; 4];
        let mut moment = 0.0f32;
        pp.clear();
        for (s, &flow) in segs.iter().zip(ineff.iter()) {
            let (a, b) = (s[0], s[1]);
            let mid = (b + a) * HALF;
            let sub = if !(mid <= rb) {
                3
            } else if lb < mid {
                2
            } else {
                1
            };
            if matches!(flow, EffectiveFlow::Inactive) {
                pp.push(0.0);
                continue;
            }
            let (pa, piece_p, pm) = self.walk(ws, a, b, flow);
            pp.push(piece_p);
            moment += pm;
            tw[sub] += b - a;
            let (k, _) = first_end_at_or_above(nsec, mid);
            if k <= nsec.len() && nsec[k - 1][0] <= mid {
                na[k - 1] += pa;
                np[k - 1] += piece_p;
            }
        }
        self.levees.add_perimeter(ws, segs, ineff, nsec, np);
        let top_width = (tw[2] + tw[1]) + tw[3];
        // Roughness sections -> subsections by right station.
        let mut a4 = [0.0f32; 4];
        let mut p4 = [0.0f32; 4];
        for ((s, &ar), &pr) in nsec.iter().zip(na.iter()).zip(np.iter()) {
            let i = if s[1] <= lb {
                1
            } else if s[1] <= rb {
                2
            } else {
                3
            };
            a4[i] += ar;
            p4[i] += pr;
        }
        a4[0] = (a4[1] + a4[2]) + a4[3];
        p4[0] = (p4[1] + p4[2]) + p4[3];
        // Channel conveyance.
        let mut k4 = [0.0f32; 4];
        if a4[2] > 0.0 && self.subdivided {
            k4[2] = self.subdivided_conveyance(ws, roughness, segs, ineff, pp);
        } else if a4[2] > 0.0 {
            let mut xn94 = BIG;
            for s in segs.iter() {
                if lb <= s[0] {
                    xn94 = s[0];
                    break;
                }
            }
            if xn94 < lb || rb < xn94 {
                xn94 = (lb + rb) * HALF;
            }
            let nch = if self.composite {
                self.composite_n(roughness, segs, ineff, pp)
            } else {
                self.n_at(roughness, xn94)
            };
            let r = if p4[2] > 0.0 {
                crate::libm::two_thirds(a4[2] / p4[2])
            } else {
                0.0
            };
            k4[2] = (C_MANN / nch) * r * a4[2];
        }
        // Overbank conveyance per roughness section, summed per subsection.
        for ((s, &ar), &pr) in nsec.iter().zip(na.iter()).zip(np.iter()) {
            let xr = s[1];
            if !(xr <= rb) || xr <= lb {
                let kk = if pr <= 0.0 || ar <= 0.0 {
                    0.0
                } else {
                    let n = self.n_at(roughness, s[0]);
                    (C_MANN / n) * crate::libm::two_thirds(ar / pr) * ar
                };
                let i = if xr <= lb { 1 } else { 3 };
                k4[i] += kk;
            }
        }
        k4[0] = (k4[1] + k4[2]) + k4[3];
        // Alpha and beta.
        let mut s3 = 0.0f32;
        let mut s2 = 0.0f32;
        for i in 1..4 {
            if a4[i] > 0.0 {
                s3 += cube(k4[i]) / (a4[i] * a4[i]);
                s2 += (k4[i] * k4[i]) / a4[i];
            }
        }
        let (at, kt) = (a4[0], k4[0]);
        let alpha = (at * at * s3) / cube(kt);
        let beta = (s2 * at) / (kt * kt);
        // Subsection flows and velocities.
        let tiny = 1e-4f32;
        let mut q4 = [q, 0.0, 0.0, 0.0];
        let mut v4 = [0.0f32; 4];
        for i in 1..4 {
            if a4[i] <= tiny || k4[i] <= tiny || a4[i] > 1e38 || k4[i] > 1e38 {
                q4[i] = BIG;
                v4[i] = BIG;
            } else {
                q4[i] = (k4[i] * q) / kt;
                v4[i] = q4[i] / a4[i];
            }
        }
        v4[0] = q / at;
        let vh = (v4[0] * v4[0] * alpha) / g2;
        let eg = vh + ws;
        // Froude number.
        let froude = if 0.0 < at && at < 1e38 {
            // powf(x, 0.5): the correctly rounded square root.
            (((q * q * alpha * top_width) / (cube(at) * g)) as f64).sqrt() as f32
        } else {
            0.0
        };
        Hyd {
            ws,
            eg,
            depth: ws - self.zmin,
            vh,
            q: q4,
            a: a4,
            p: p4,
            k: k4,
            v: v4,
            alpha,
            beta,
            top_width,
            froude,
            momentum: (q * q * beta) / (at * g) + moment,
        }
    }
}

/// Ordered search over the right ends of an interval list.
#[inline]
fn first_end_at_or_above(list: &[[f32; 2]], x: f32) -> (usize, bool) {
    for (k, s) in list.iter().enumerate() {
        if x <= s[1] {
            return (k + 1, s[1] == x);
        }
    }
    (list.len() + 1, false)
}
