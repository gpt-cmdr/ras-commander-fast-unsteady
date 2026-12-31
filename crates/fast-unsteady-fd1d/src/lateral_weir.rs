//! Lateral discharges from 1D cross sections to a free-flow outlet, level pool, or receiving reach.

use crate::breach::{CutCrest, Growth, Opening, Progress, Record, crest_at, cut_crest};
use crate::core_switches::CoreSwitches;
use crate::lateral_culvert::Group as Culvert;
use crate::lateral_gate::{Group, Transfer};
use crate::storage::PoolRun;
use crate::structure_path::interpolate;
use crate::{Refusal, assemble::Assembler, libm::powf, model::Model, network::Network};
use fast_unsteady_bundle::{
    Bundle,
    execution_nodes::{Diversion, ExecutionNodes},
    ruleset::RuleSet,
};
use fast_unsteady_linalg::hec_skyline::{SkylineProfile, SkylineSystem};
use fast_unsteady_results::{LateralWeirSeries, LateralWeirValues};
use std::borrow::Cow;
use std::ffi::OsStr;

const ATTR: &str = "Geometry/Structures/Attributes";
const HW: &str = "Geometry/Structures/Default Weir Connectivity";

/// Environment switch, off by default. `1` adds each weir segment's flow and downstream slope to
/// the receiving storage area's balance as the segment is assembled. Off adds the structure
/// subtotal once, after the last segment. Only float32 rounding differs between the two.
/// Static-confirmed, ungraded.
const PER_SEGMENT_POOL_BALANCE_ENV: &str = "FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE";

/// Whether `FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE` turns the per-segment balance on. The solve
/// receipt records the answer.
pub fn per_segment_pool_balance_from_env() -> Result<bool, String> {
    parse_per_segment_pool_balance(std::env::var_os(PER_SEGMENT_POOL_BALANCE_ENV).as_deref())
}

/// Unset, empty or `0` is off and `1` is on; anything else is an error.
fn parse_per_segment_pool_balance(value: Option<&OsStr>) -> Result<bool, String> {
    parse_switch(PER_SEGMENT_POOL_BALANCE_ENV, value)
}

/// Two rules for lateral structures, read by static inspection. Each is off by default, so solved
/// values change only when a switch is turned on. The pool network always applies both, which
/// HEC-RAS 7.0.2 results confirm there; elsewhere they are ungraded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LateralWeirSwitches {
    /// Each interior headwater station of a 1D lateral weir becomes a crest point before the
    /// crest is cut into pieces; the original crest points keep their elevations.
    pub headwater_crest_points: bool,
    /// Connectivity stations are taken as the execution text holds them, in an eight-character
    /// field. It applies to 1D lateral weirs and to laterals into a 2D area.
    pub text_stations: bool,
}

impl LateralWeirSwitches {
    pub const CREST_POINTS_ENV: &'static str = "FAST_UNSTEADY_LATERAL_HEADWATER_CREST_POINTS";
    pub const TEXT_STATIONS_ENV: &'static str = "FAST_UNSTEADY_LATERAL_TEXT_STATIONS";

    /// For each variable, unset, empty or `0` is off and `1` is on; anything else is an error.
    pub fn from_env() -> Result<Self, String> {
        let read = |name| parse_switch(name, std::env::var_os(name).as_deref());
        Ok(Self {
            headwater_crest_points: read(Self::CREST_POINTS_ENV)?,
            text_stations: read(Self::TEXT_STATIONS_ENV)?,
        })
    }

    /// The variable names of the switches that are on.
    pub fn enabled(self) -> impl Iterator<Item = &'static str> {
        [
            (self.headwater_crest_points, Self::CREST_POINTS_ENV),
            (self.text_stations, Self::TEXT_STATIONS_ENV),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
    }
}

fn parse_switch(name: &str, value: Option<&OsStr>) -> Result<bool, String> {
    match value.map(OsStr::to_str) {
        None | Some(Some("" | "0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err(format!(
            "{name} must be 0 or 1, not {:?}",
            value.unwrap_or_default()
        )),
    }
}

/// Insert each of `stations` into the crest, in order, unless the crest already has a point
/// there. The elevation comes from the two neighbours in the profile built so far, in binary32.
/// Every station must lie strictly inside the crest.
fn insert_crest_points(crest: &mut Vec<[f32; 2]>, stations: impl Iterator<Item = f32>) {
    for x in stations {
        let at = crest.partition_point(|row| row[0] < x);
        if crest[at][0] != x {
            let [[x_lo, z_lo], [x_hi, z_hi]] = [crest[at - 1], crest[at]];
            let z = crate::steady::hydpar::line_interp(x_lo, x_hi, x, z_lo, z_hi);
            crest.insert(at, [x, z]);
        }
    }
}

/// The part of one crest interval between headwater stations `x0` and `x1`, as a pair of
/// `[station, elevation]` ends. With `split` both stations are already crest points, so a whole
/// interval is taken as it is; otherwise the interval is clipped to the segment and its line
/// evaluated at the clipped ends. Only a breach cut can leave an interval that crosses a station
/// of a split crest.
fn clip_span(
    [[x_lo, z_lo], [x_hi, z_hi]]: [[f32; 2]; 2],
    [x0, x1]: [f32; 2],
    split: bool,
) -> Option<[[f32; 2]; 2]> {
    if split && x_hi > x_lo && x_lo >= x0 && x_hi <= x1 {
        return Some([[x_lo, z_lo], [x_hi, z_hi]]);
    }
    let start = x0.max(x_lo);
    let end = x1.min(x_hi);
    (end > start).then(|| {
        let g = (z_hi - z_lo) / (x_hi - x_lo);
        let c = z_lo - g * x_lo;
        [[start, g * start + c], [end, g * end + c]]
    })
}

#[derive(Debug, Clone, Copy)]
enum HagerCrest {
    Broad { radius: f32 },
    Sharp,
    Ogee { radius: f32, design_head: f32 },
}

#[derive(Debug, Clone, Copy)]
struct Hager {
    height: f32,
    slope: f32,
    root_gravity: f32,
    fallback: f32,
    crest: HagerCrest,
}

impl Hager {
    fn coefficient(&self, h: f32, he: f32) -> f32 {
        if he <= h {
            return self.fallback;
        }
        let shape = match self.crest {
            HagerCrest::Broad { radius } => 1.0 - 2.0 / ((powf(he / radius, 4.0) + 1.0) * 9.0),
            HagerCrest::Sharp => 1.0,
            HagerCrest::Ogee { radius, .. } => {
                let r = he / radius;
                let r2 = r * r;
                (0.2716 * r2 / (r2 * 0.5 + 1.0) + 1.0) * 0.866025
            }
        };
        let depth = (h + self.height) / (he + self.height);
        let base = self.height / (he + self.height);
        let acceleration = powf((1.0 - base) / ((3.0 - (depth + depth)) - base), 0.5);
        let correction = 1.0 - self.slope * powf(((1.0 - depth) * 3.0) / (depth - base), 0.5);
        (shape * 0.6 * self.root_gravity * acceleration * correction).max(0.0)
    }

    // The shape-specific submergence reduction comes before the ogee design-head factor.
    fn submerged_factor(&self, ratio: f32, direct_drop: f32) -> f32 {
        match self.crest {
            HagerCrest::Broad { .. } => crate::weir_submergence::broad_crest_factor(ratio),
            HagerCrest::Sharp => powf(1.0 - powf(ratio, 1.5), 0.385),
            HagerCrest::Ogee { .. } => {
                const DROPS: [f32; 8] = [0.0, 0.052, 0.086, 0.23, 0.34, 0.495, 0.705, 0.85];
                const REDUCTION: [f32; 8] = [100.0, 60.0, 40.0, 10.0, 6.0, 3.0, 1.0, 0.0];
                let drop = if ratio <= 0.95 {
                    direct_drop
                } else {
                    1.0 - ratio
                };
                let drop = drop.clamp(0.0001, 0.85);
                let i = DROPS.partition_point(|&h| h <= drop).clamp(1, 7);
                let fraction = (drop - DROPS[i - 1]) / (DROPS[i] - DROPS[i - 1]);
                let reduced = REDUCTION[i - 1] - fraction * (REDUCTION[i - 1] - REDUCTION[i]);
                (100.0 - reduced) * 0.01
            }
        }
    }

    fn discharge_factor(&self, h: f32) -> f32 {
        let HagerCrest::Ogee { design_head, .. } = self.crest else {
            return 1.0;
        };
        const HEAD_RATIO: [f32; 8] = [0.0, 0.04, 0.16, 0.31, 0.61, 1.0, 1.35, 1.6];
        const FACTOR: [f32; 8] = [0.785, 0.8, 0.84, 0.88, 0.94, 1.0, 1.04, 1.07];
        let ratio = h / design_head;
        if ratio > HEAD_RATIO[7] {
            return FACTOR[7];
        }
        let i = HEAD_RATIO.partition_point(|&x| x <= ratio).clamp(1, 7);
        let (xl, xr) = (HEAD_RATIO[i - 1], HEAD_RATIO[i]);
        let (yl, yr) = (FACTOR[i - 1], FACTOR[i]);
        ((xr - ratio) * (yr - yl)) / (xl - xr) + yr
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Spill {
    pub total: f32,
    weir: f32,
    coefficient: f32,
    tailwater: f32,
    submergence: Option<f32>,
    /// The flow of the diversion rating curve.
    rating: f32,
}

pub(crate) struct GateWork {
    direct: Vec<Vec<Transfer>>,
    shifted: [Vec<Vec<Transfer>>; 4],
}

impl GateWork {
    fn new(segments: usize) -> Self {
        Self {
            direct: vec![Vec::new(); segments],
            shifted: std::array::from_fn(|_| vec![Vec::new(); segments]),
        }
    }

    fn clear(transfers: &mut [Vec<Transfer>]) {
        for segment in transfers {
            segment.clear();
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SubmergedSpill {
    q: f32,
    up: f32,
    down: f32,
    weighted_coefficient: f32,
}

#[derive(Default)]
struct Submergence {
    weighted_ratio: f32,
    magnitude: f32,
    weighted_coefficient: f32,
}

struct Headwater {
    surface: [f32; 2],
    energy: [f32; 2],
    stations: [f32; 2],
    slope: f32,
    intercept: f32,
}

#[derive(Debug, Clone)]
struct CrestPiece {
    start: f32,
    end: f32,
    slope: f32,
    intercept: f32,
    elevations: [f32; 2],
    /// The weir coefficient of the structure, or of its breach.
    coefficient: f32,
    breach: bool,
    /// HEC-RAS 6.6: the lower surface of a reverse flow is the river's mean over the whole piece.
    whole_river_mean: bool,
}

impl CrestPiece {
    /// The pieces of a crest between two headwater stations.
    fn between(
        crest: &CutCrest,
        ends: [f32; 2],
        split: bool,
        [weir, breach]: [f32; 2],
        whole_river_mean: bool,
    ) -> Vec<Self> {
        let clip = |(i, &span): (usize, &[[f32; 2]; 2])| {
            let [[start, z0], [end, z1]] = clip_span(span, ends, split)?;
            // Native divides the original crest at the headwater attachment station
            // and recomputes the crest grade using the rounded elevations there.
            let slope = (z0 - z1) / (start - end);
            let intercept = z0 - slope * start;
            let in_breach = crest.breach.contains(&i);
            Some(Self {
                start,
                end,
                slope,
                intercept,
                elevations: [start, end].map(|x| slope * x + intercept),
                coefficient: if in_breach { breach } else { weir },
                breach: in_breach,
                whole_river_mean,
            })
        };
        crest.spans.iter().enumerate().filter_map(clip).collect()
    }
}

/// An overtopping breach of a lateral weir.
#[derive(Debug, Clone)]
struct LateralBreach {
    growth: Growth,
    station: f32,
    coefficient: f32,
    /// The opening cut into this copy of the weir.
    opening: Option<Opening>,
}

/// A lateral structure's diversion rating curve (6.6 rule set). The diverted flow leaves the river
/// in one segment, whether or not the crest is wet.
#[derive(Debug, Clone)]
struct DiversionCurve {
    /// The curve is entered with the river stage at `station`, not the flow of the first attached
    /// section.
    by_stage: bool,
    station: f32,
    segment: usize,
    curve: Vec<[f32; 2]>,
}

impl DiversionCurve {
    /// `stations` are the attachment stations, the first and last cut to the crest.
    fn bind(record: Diversion, stations: &[f32]) -> Option<Self> {
        let Diversion {
            by_stage,
            station,
            curve,
        } = record;
        let inside = stations[0] <= station && station <= stations[stations.len() - 1];
        // A station between two attachments goes to the segment that starts at the second one; a
        // station on an attachment goes to the segment that ends there.
        let next = stations.partition_point(|&x| x < station);
        let segment = next - usize::from(next > 0 && stations.get(next) == Some(&station));
        inside.then(|| Self {
            by_stage,
            station,
            segment: segment.min(stations.len() - 2),
            curve,
        })
    }

    /// The diverted flow at `argument`, and the slope native gives the matrix for it: that of the
    /// next interval up the curve, in the last interval its own.
    fn flow(&self, argument: f32) -> [f32; 2] {
        let last = self.curve.len() - 1;
        if argument <= self.curve[0][0] {
            return [self.curve[0][1], 0.0];
        }
        // Above the last ordinate the last interval goes on.
        let i = self
            .curve
            .partition_point(|row| row[0] <= argument)
            .min(last);
        let [[x0, q0], [x1, q1]] = [self.curve[i - 1], self.curve[i]];
        let next = (i + 1).min(last);
        let [[a, low], [b, high]] = [self.curve[next - 1], self.curve[next]];
        [
            interpolate(x0, x1, argument, q0, q1),
            (high - low) / (b - a),
        ]
    }
}

/// The growth of a lateral breach during a run, with the weir it has been cut into.
#[derive(Default)]
pub(crate) struct BreachRun {
    progress: Progress,
    opened: Option<Box<LateralWeir>>,
}

impl BreachRun {
    /// The weir as it stands in the current step.
    pub(crate) fn weir<'a>(&'a self, closed: &'a LateralWeir) -> &'a LateralWeir {
        self.opened.as_deref().unwrap_or(closed)
    }

    pub(crate) fn started_at(&self) -> Option<f64> {
        self.progress.started_at
    }

    /// Advance the breach for the step that ends at `hour`, from the stages `z` of this assembly.
    pub(crate) fn advance(
        &mut self,
        closed: &LateralWeir,
        z: &[f32],
        hour: f32,
        dt: f32,
    ) -> Result<(), Refusal> {
        let Some(breach) = &closed.breach else {
            return Ok(());
        };
        let stage = closed.stage_at(breach.station, z);
        let previous = self.progress.opening();
        let opening = breach.growth.advance(&mut self.progress, hour, dt, stage);
        if let Some(opening) = opening
            && previous != Some(opening)
        {
            let weir = closed
                .opened(breach, opening)
                .ok_or_else(|| closed.breach_refusal("the opening does not fit the crest"))?;
            self.opened = Some(Box::new(weir));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Segment {
    node: usize,
    start: f32,
    end: f32,
    pieces: Vec<CrestPiece>,
    receiver_columns: Option<[usize; 2]>,
    pool_column: Option<usize>,
    tailwater_columns: Option<[usize; 2]>,
}

#[derive(Debug, Clone)]
enum Receiver {
    Outlet,
    Pool { index: usize, row: usize },
    Reach { node: usize, stations: Vec<String> },
}

impl Receiver {
    fn row(&self, net: &Network) -> Option<usize> {
        match self {
            Self::Outlet => None,
            Self::Pool { row, .. } => Some(*row),
            Self::Reach { node, .. } => Some(net.col_z(*node)),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LateralWeir {
    /// Position among the lateral structures that empty into the same pool.
    pub(crate) pool_slot: usize,
    segments: Vec<Segment>,
    coefficient: f32,
    hager: Option<Hager>,
    half_stability: f32,
    stability: f32,
    submergence_exponent: f32,
    gravity: f32,
    gates: Vec<Group>,
    culvert: Option<Culvert>,
    blend_initial_flow: bool,
    pub(crate) name: String,
    pub(crate) schematic_node: usize,
    stations: Vec<f32>,
    river_stations: Vec<String>,
    crest: CutCrest,
    /// The interior headwater stations are crest points.
    split_crest: bool,
    diversion: Option<DiversionCurve>,
    breach: Option<LateralBreach>,
    minimum_crest: f32,
    receiver: Receiver,
    /// See [`PER_SEGMENT_POOL_BALANCE_ENV`].
    per_segment_pool_balance: bool,
    /// The energy grade of the river, not its water surface, drives the structure.
    energy_reference: bool,
    /// The rules of HEC-RAS 6.6 apply where they are not known to be those of 7.0.2.
    hecras_6_6: bool,
    /// `FAST_UNSTEADY_LATERAL_HEAD_ABOVE_TABLE`, see [`crate::htab::XsTable::energy_head`].
    head_above_table: bool,
}

impl CrestPiece {
    fn hager_heads(&self, hw: &Headwater) -> (f32, f32) {
        let [x0, x1] = [self.start, self.end];
        let [w0, w1] = [hw.slope * x0 + hw.intercept, hw.slope * x1 + hw.intercept];
        let [a, b] = hw.stations;
        let e_slope = (hw.energy[0] - hw.energy[1]) / (a - b);
        let e_intercept = hw.energy[0] - a * e_slope;
        let [e0, e1] = [e_slope * x0 + e_intercept, e_slope * x1 + e_intercept];
        let [c0, c1] = self.elevations;
        let w0 = if x0 == a { hw.surface[0] } else { w0 };
        let w1 = if x1 == b { hw.surface[1] } else { w1 };
        let e0 = if x0 == a { hw.energy[0] } else { e0 };
        let e1 = if x1 == b { hw.energy[1] } else { e1 };
        let cmean = (c0 + c1) * 0.5;
        let water = (w0.max(c0) + w1.max(c1)) * 0.5 - cmean;
        let energy = (e0.max(c0 + (e0 - w0)) + e1.max(c1 + (e1 - w1))) * 0.5 - cmean;
        (water, energy)
    }

    // Point transfers use mean headwater to select crest pieces, then integrate spill
    // and wetted width using the sloping water surface.
    fn included_for_receiver(&self, slope: f32, intercept: f32) -> bool {
        let w0 = slope * self.start + intercept;
        let w1 = slope * self.end + intercept;
        (w0 + w1) * 0.5 > self.elevations[0].min(self.elevations[1])
    }

    fn heads(&self, slope: f32, intercept: f32) -> [f32; 2] {
        [
            slope * self.start + intercept - self.elevations[0],
            slope * self.end + intercept - self.elevations[1],
        ]
    }

    // The higher mean surface selects the integration direction for each crest piece.
    // The submergence ratio uses the mean crest and the mean higher surface over the wet part of
    // that piece. The lower surface of a reverse flow is the river's mean over the part of the
    // piece where either surface is above the crest (see `union_river_mean`). HEC-RAS 6.6 takes
    // the mean over the whole piece.
    fn submergence(&self, slope: f32, intercept: f32, tailwater: f32) -> Option<(bool, f32, f32)> {
        let river = [self.start, self.end].map(|x| slope * x + intercept);
        let river_mean = (river[0] + river[1]) * 0.5;
        let reverse = river_mean < tailwater;
        let [mut first, mut last] = if reverse { [tailwater; 2] } else { river };
        let [mut c0, mut c1] = self.elevations;
        let [h0, h1] = [first - c0, last - c1];
        if h0 <= 0.0 && h1 <= 0.0 {
            return None;
        }
        if h0 < 0.0 || h1 < 0.0 {
            let fraction = f64::from(h0) / (f64::from(h0) - f64::from(h1));
            let elevation = (f64::from(c0) + f64::from(c1 - c0) * fraction) as f32;
            if h0 < 0.0 {
                first = elevation;
                c0 = elevation;
            } else {
                last = elevation;
                c1 = elevation;
            }
        }
        let crest = (c0 + c1) * 0.5;
        let high = (first + last) * 0.5;
        let low = if reverse && self.whole_river_mean {
            river_mean
        } else if reverse {
            self.union_river_mean(slope, intercept, tailwater, river_mean)
        } else {
            tailwater
        };
        Some((
            reverse,
            ((low - crest) / (high - crest)).clamp(0.0, 1.0),
            (high - low) / (high - crest),
        ))
    }

    /// The lower surface of a reverse flow: the river's mean over the part of the piece where
    /// either surface is above the crest, the union of the river-wet and tailwater-wet parts
    /// (`whole`, the mean over the whole piece, when that union is the piece). With the union
    /// the 1D shortened BaldEagleDamBrk plans (p04cut25sec, p04cut32sec, p05cut41sec) stay within
    /// L2 of HEC-RAS 7.0.2 and the direct-coupled BE17b keeps the error the tailwater-wet part
    /// gave it; the whole piece alone doubled BE17b's flow error, the wet part alone broke
    /// p04cut32sec.
    ///
    /// When the two wet parts overlap, the union mean is not taken below `whole`. The direction
    /// is chosen on the whole-piece mean, so with the floor a piece that has just turned reverse
    /// starts with its lower surface at the tailwater and a ratio of one instead of a jump. On
    /// Baxter p02 (RS 33042, a crest notch from 70 to 66.08 ft under a pool within 0.0005 ft of
    /// the river mean) the union alone added about 12.7 cfs of reverse flow at each switch, a
    /// sawtooth of 5 to 6 steps that HEC-RAS 7.0.2 does not show. The floor leaves the
    /// shortened plans and BE17b unchanged.
    fn union_river_mean(&self, slope: f32, intercept: f32, tailwater: f32, whole: f32) -> f32 {
        let [c0, c1] = self.elevations;
        let river = [self.start, self.end].map(|x| slope * x + intercept);
        let wet = |h0: f32, h1: f32| (h0 > 0.0 || h1 > 0.0).then(|| self.cut_wet(h0, h1));
        let tail = wet(tailwater - c0, tailwater - c1);
        let reach = wet(river[0] - c0, river[1] - c1);
        let line = |x: f32| x * slope + intercept;
        let mean = |[a, b]: [f32; 2]| (line(a) + line(b)) * 0.5;
        match (tail, reach) {
            (None, None) => whole,
            (Some(p), None) | (None, Some(p)) => mean(p),
            (Some(p), Some(q)) => {
                let (p, q) = if p[0] <= q[0] { (p, q) } else { (q, p) };
                if p[1] >= q[0] {
                    let span = [p[0], p[1].max(q[1])];
                    if span == [self.start, self.end] {
                        whole
                    } else {
                        mean(span).max(whole)
                    }
                } else {
                    let [lp, lq] = [p[1] - p[0], q[1] - q[0]];
                    (mean(p) * lp + mean(q) * lq) / (lp + lq)
                }
            }
        }
    }

    /// The part of the piece where a surface `h0`/`h1` above the crest at its ends is positive,
    /// cut as HEC-RAS cuts a partly wet piece (the fraction in float64).
    fn cut_wet(&self, h0: f32, h1: f32) -> [f32; 2] {
        let [mut a, mut b] = [self.start, self.end];
        if h0 < 0.0 || h1 < 0.0 {
            let fraction = f64::from(h0) / (f64::from(h0) - f64::from(h1));
            let cross = (f64::from(a) + f64::from(b - a) * fraction) as f32;
            if h0 < 0.0 {
                a = cross;
            } else {
                b = cross;
            }
        }
        [a, b]
    }

    fn submerged_discharge(
        &self,
        slope: f32,
        intercept: f32,
        tailwater: f32,
        c: f32,
        exponent: f32,
    ) -> (f32, f32, f32, f32) {
        let Some((reverse, ratio, _)) = self.submergence(slope, intercept, tailwater) else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let (high_slope, high_intercept) = if reverse {
            (0.0, tailwater)
        } else {
            (slope, intercept)
        };
        let (mut q, derivative) = self.discharge(high_slope, high_intercept, c);
        let correction = crate::weir_submergence::broad_crest_factor(ratio);
        q *= if exponent == 1.0 {
            correction
        } else {
            powf(correction, exponent)
        };
        let downstream = if ratio >= 0.75 {
            -((ratio - 0.75) * derivative) / 0.25
        } else {
            0.0
        };
        if reverse {
            (-q, -downstream, -derivative, ratio)
        } else {
            (q, derivative, downstream, ratio)
        }
    }

    fn discharge(&self, slope: f32, intercept: f32, coefficient: f32) -> (f32, f32) {
        let (x0, x1) = (self.start, self.end);
        let [h0, h1] = self.heads(slope, intercept);
        if h0 <= 0.0 && h1 <= 0.0 {
            return (0.0, 0.0);
        }
        let gradient = slope - self.slope;
        if gradient.abs() <= 0.0001 {
            let h = h0.max(0.0);
            let wet = if h0 < 0.0 || h1 < 0.0 {
                (x1 - x0) * h0.max(h1) / (h1 - h0).abs()
            } else {
                x1 - x0
            };
            let q = wet * coefficient * powf(h, 1.5);
            return (q, (q * 1.5) / h.max(0.001));
        }
        let offset = intercept - self.intercept;
        let h0 = if h0.abs() <= 0.0001 {
            0.0
        } else {
            (x0 * gradient + offset).max(0.0)
        };
        let h1 = if h1.abs() <= 0.0001 {
            0.0
        } else {
            (x1 * gradient + offset).max(0.0)
        };
        let q = (0.4 * coefficient * (powf(h1, 2.5) - powf(h0, 2.5))) / gradient;
        let derivative = (coefficient * (powf(h1, 1.5) - powf(h0, 1.5))) / gradient;
        (q, derivative)
    }
}

pub(crate) fn mesh_discharge(
    stations: [f32; 2],
    elevations: [f32; 2],
    headwater: [f32; 2],
    tailwater: Option<f32>,
    coefficient: f32,
) -> (f32, f32, f32) {
    let slope = (headwater[1] - headwater[0]) / (stations[1] - stations[0]);
    let intercept = headwater[0] - slope * stations[0];
    mesh_discharge_on_line(
        stations,
        elevations,
        [slope, intercept],
        tailwater,
        coefficient,
    )
}

pub(crate) fn mesh_discharge_on_line(
    stations: [f32; 2],
    elevations: [f32; 2],
    water_line: [f32; 2],
    tailwater: Option<f32>,
    coefficient: f32,
) -> (f32, f32, f32) {
    mesh_discharge_split(
        stations,
        elevations,
        water_line,
        tailwater,
        coefficient,
        None,
    )
}

/// Evaluate a crest piece, optionally split at a station inside it.
///
/// Native splits a mesh-connected crest piece at the midpoint of its tailwater face-point
/// interval. Both halves keep the parent piece's crest line, so the midpoint elevation is
/// never rounded into a new crest grade. The half discharges add in float32.
pub(crate) fn mesh_discharge_split(
    stations: [f32; 2],
    elevations: [f32; 2],
    [water_slope, water_intercept]: [f32; 2],
    tailwater: Option<f32>,
    coefficient: f32,
    middle: Option<f32>,
) -> (f32, f32, f32) {
    let [start, end] = stations;
    let span = end - start;
    let slope = (elevations[1] - elevations[0]) / span;
    let intercept = elevations[0] - slope * start;
    mesh_discharge_crest(
        stations,
        elevations,
        [slope, intercept],
        [water_slope, water_intercept],
        tailwater,
        coefficient,
        middle,
        1.0,
    )
}

/// Evaluate a crest piece on a stored native crest-table chord `[slope, intercept]`.
///
/// The endpoint crest elevations come from the chord, so they can differ
/// by one float32 step from the table elevations themselves. `decay` is the plan's 1D-2D weir
/// submergence decay exponent, applied to the submergence factor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mesh_discharge_line(
    stations: [f32; 2],
    [slope, intercept]: [f32; 2],
    water_line: [f32; 2],
    tailwater: Option<f32>,
    coefficient: f32,
    middle: Option<f32>,
    decay: f32,
) -> (f32, f32, f32) {
    mesh_discharge_crest(
        stations,
        stations.map(|x| slope * x + intercept),
        [slope, intercept],
        water_line,
        tailwater,
        coefficient,
        middle,
        decay,
    )
}

#[allow(clippy::too_many_arguments)]
fn mesh_discharge_crest(
    stations: [f32; 2],
    elevations: [f32; 2],
    [slope, intercept]: [f32; 2],
    [water_slope, water_intercept]: [f32; 2],
    tailwater: Option<f32>,
    coefficient: f32,
    middle: Option<f32>,
    decay: f32,
) -> (f32, f32, f32) {
    let [start, end] = stations;
    let flow = |piece: CrestPiece| {
        let Some(tailwater) = tailwater else {
            let (q, derivative) = piece.discharge(water_slope, water_intercept, coefficient);
            return (q, derivative, 0.0);
        };
        let (q, derivative, _, ratio) =
            piece.submerged_discharge(water_slope, water_intercept, tailwater, coefficient, decay);
        (q, derivative, ratio)
    };
    let piece = |start, end, elevations| CrestPiece {
        start,
        end,
        slope,
        intercept,
        elevations,
        coefficient,
        breach: false,
        whole_river_mean: false,
    };
    match middle.filter(|&x| start < x && x < end) {
        Some(x) => {
            let elevation = slope * x + intercept;
            let (qa, da, ra) = flow(piece(start, x, [elevations[0], elevation]));
            let (qb, db, rb) = flow(piece(x, end, [elevation, elevations[1]]));
            (qa + qb, da + db, ra.max(rb))
        }
        None => flow(piece(start, end, elevations)),
    }
}

impl Segment {
    fn water_slope(&self, z: &[f32]) -> f32 {
        (z[self.node] - z[self.node + 1]) / (self.start - self.end)
    }

    fn water_line(&self, z: &[f32]) -> (f32, f32) {
        let slope = self.water_slope(z);
        (slope, z[self.node] - self.start * slope)
    }
}

impl LateralWeir {
    fn breach_refusal(&self, detail: &str) -> Refusal {
        Refusal::unsupported(
            crate::breach::KEY,
            format!("lateral structure {}: {detail}", self.name),
            "P2",
        )
    }

    /// Attach the breach of a sidecar record to this weir.
    pub(crate) fn bind_breach(&mut self, record: &Record) -> Result<(), Refusal> {
        if self.breach.is_some() {
            return Err(self.breach_refusal("more than one breach record"));
        }
        if record.pipe_center.is_some() {
            return Err(self.breach_refusal("only an overtopping breach is implemented"));
        }
        if record.lateral || record.second_flag {
            return Err(self.breach_refusal("the record has the controls of a 2D receiver"));
        }
        if !self.gates.is_empty()
            || self.culvert.is_some()
            || self.hager.is_some()
            || !matches!(self.receiver, Receiver::Pool { .. })
        {
            return Err(self.breach_refusal(
                "a breach needs a plain weir with a fixed coefficient that empties into a \
                 storage area",
            ));
        }
        let crest = crest_at(&self.crest.spans, record.station)
            .filter(|&crest| crest > record.final_invert)
            .ok_or_else(|| self.breach_refusal("the breach does not cut the crest"))?;
        let breach = LateralBreach {
            growth: record.growth(crest),
            station: record.station,
            coefficient: record.weir_coefficient,
            opening: None,
        };
        let last = Opening {
            width: record.final_width,
            bottom: record.final_invert,
            left_slope: record.left_slope,
            right_slope: record.right_slope,
            top: None,
        };
        if self.opened(&breach, last).is_none() {
            return Err(self.breach_refusal("the final breach extends past the crest"));
        }
        self.breach = Some(breach);
        Ok(())
    }

    /// A copy of this closed weir with `opening` cut into its crest.
    fn opened(&self, breach: &LateralBreach, opening: Opening) -> Option<Self> {
        let crest = cut_crest(&self.crest.spans, breach.station, opening)?;
        let mut weir = self.clone();
        for seg in &mut weir.segments {
            seg.pieces = CrestPiece::between(
                &crest,
                [seg.start, seg.end],
                self.split_crest,
                [self.coefficient, breach.coefficient],
                self.hecras_6_6,
            );
        }
        weir.minimum_crest = self.minimum_crest.min(opening.bottom);
        weir.breach = Some(LateralBreach {
            opening: Some(opening),
            ..breach.clone()
        });
        Some(weir)
    }

    /// The river stage at a crest station.
    fn stage_at(&self, station: f32, z: &[f32]) -> f32 {
        let last = self.segments.len() - 1;
        let i = self.segments[..last].partition_point(|seg| seg.end < station);
        let seg = &self.segments[i];
        z[seg.node] + (station - seg.start) * seg.water_slope(z)
    }

    /// The level this structure gives a pool that has no starting level: the mean stage of the
    /// structure's river segments, each the mean of its two cross sections ([`Self::levels`]),
    /// weighted with their flows. The first pass takes the flows into the pool at its `minimum`, the second the flows
    /// into the first pass's level, in either direction. `None` when a pass finds no flow.
    pub(crate) fn start_level(
        &self,
        steady: &crate::steady::SteadyModel,
        z: &[f32],
        q: &[f32],
        minimum: f32,
    ) -> Result<Option<f32>, Refusal> {
        if !self.gates.is_empty() || self.diversion.is_some() {
            return Err(Refusal::unsupported(
                "storage.unset_level",
                "a pool without a starting level beside lateral gates or a diversion curve",
                "P2",
            ));
        }
        let river = self.steady_levels(steady, z, q);
        let mut level = minimum;
        for _ in 0..2 {
            let mut flows = self.steady_flows(steady, q, z, Some(level));
            if let Some(group) = &self.culvert {
                let (transfer, _) = self.evaluate_culvert(group, &river, level, 0.0, |_| {})?;
                flows[group.segment].1 += transfer.discharge;
            }
            // Double-precision sums over single-precision means and flows, as native rounds.
            let [mut weighted, mut total] = [0.0_f64; 2];
            for (i, flow) in flows {
                let flow = f64::from(flow.abs());
                weighted += flow * f64::from((river[i] + river[i + 1]) * 0.5);
                total += flow;
            }
            if total <= 0.0 {
                return Ok(None);
            }
            level = (weighted / total) as f32;
        }
        Ok(Some(level))
    }

    /// The river levels that drive this structure: the water surface `z`, or the energy grade at
    /// its own cross sections when the plan refers its weir to the energy grade.
    pub(crate) fn levels<'a>(&self, model: &Model, z: &'a [f32], q: &[f32]) -> Cow<'a, [f32]> {
        self.graded(z, |i| {
            model.tables[i].energy_head(z[i], q[i], model.params.gravity, self.head_above_table)
        })
    }

    /// The levels, and what is still to be added to them, for river stages raised by `shift`:
    /// an energy grade is formed again from the raised water surface.
    fn shifted_levels<'a>(
        &self,
        model: &Model,
        asm: &Assembler,
        levels: &'a [f32],
        shift: f32,
    ) -> (Cow<'a, [f32]>, f32) {
        if !self.energy_reference || shift == 0.0 {
            return (Cow::Borrowed(levels), shift);
        }
        let gravity = model.params.gravity;
        let raised = self.graded(levels, |i| {
            model.tables[i].energy_head(asm.z[i] + shift, asm.q[i], gravity, self.head_above_table)
        });
        (raised, 0.0)
    }

    /// [`Self::levels`] for a steady profile.
    fn steady_levels<'a>(
        &self,
        steady: &crate::steady::SteadyModel,
        z: &'a [f32],
        q: &[f32],
    ) -> Cow<'a, [f32]> {
        self.graded(z, |i| steady.ctx.hyd(&steady.xs[i], z[i], q[i]).eg)
    }

    fn graded<'a>(&self, z: &'a [f32], energy: impl Fn(usize) -> f32) -> Cow<'a, [f32]> {
        if !self.energy_reference {
            return Cow::Borrowed(z);
        }
        let mut levels = z.to_vec();
        let first = self.segments[0].node;
        let attached = levels.iter_mut().enumerate().skip(first);
        for (i, level) in attached.take(self.segments.len() + 1) {
            *level = energy(i);
        }
        Cow::Owned(levels)
    }

    /// Whether the start profile takes no exchange from the river. Native leaves the flow of a
    /// diversion curve to the warm-up, so it does not count.
    pub(crate) fn is_dry(&self, z: &[f32]) -> bool {
        self.gates.is_empty()
            && self.culvert.is_none()
            && self.segments.iter().all(|seg| {
                let (slope, intercept) = seg.water_line(z);
                seg.pieces
                    .iter()
                    .all(|p| p.heads(slope, intercept).iter().all(|h| *h <= 0.0))
            })
    }

    pub(crate) fn result<'a>(
        &'a self,
        cadences: &'a [LateralWeirSeries; 3],
    ) -> LateralWeirValues<'a> {
        let (station_sum, opening_count) = self
            .gates
            .iter()
            .flat_map(Group::stations)
            .fold((0.0, 0), |(sum, count), station| (sum + station, count + 1));
        LateralWeirValues {
            rules: None,
            name: &self.name,
            after_node: self.segments[0].node,
            schematic_node: self.schematic_node,
            stations: &self.stations,
            river_stations: &self.river_stations,
            tailwater_stations: match &self.receiver {
                Receiver::Reach { stations, .. } => Some(stations),
                _ => None,
            },
            gate_names: self.gates.iter().map(|g| g.name.as_str()).collect(),
            culvert_name: self.culvert.as_ref().map(|group| group.name.as_str()),
            report_station: if let Some(group) = &self.culvert {
                group.station
            } else if opening_count == 0
                && matches!(self.receiver, Receiver::Pool { .. })
                && let [start, end] = self.stations.as_slice()
            {
                0.5 * (start + end)
            } else if opening_count == 0 {
                self.stations[self.stations.len() - 1]
            } else {
                station_sum / opening_count as f32
            },
            cadences,
            breach_station: self.breach.as_ref().map(|breach| breach.station),
            piping_breach: false,
            breach_start: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        series: &mut [LateralWeirSeries; 3],
        cadences: [bool; 3],
        z: &[f32],
        q: &[f32],
        lateral: &[f32],
        spill: Spill,
        hour: f32,
    ) -> Result<(), Refusal> {
        if !cadences.iter().any(|&save| save) {
            return Ok(());
        }
        let first = self.segments[0].node;
        let last = first + self.segments.len();
        let first_seg = &self.segments[0];
        let last_seg = &self.segments[self.segments.len() - 1];
        let start = self.stations[0];
        let stop = self.stations[self.stations.len() - 1];
        let left_z = if start == first_seg.start {
            z[first]
        } else {
            z[first] + (start - first_seg.start) * first_seg.water_slope(z)
        };
        let right_z = if stop == last_seg.end {
            z[last]
        } else {
            z[last - 1] + (stop - last_seg.start) * last_seg.water_slope(z)
        };
        let mut gate_values = Vec::with_capacity(self.gates.len());
        self.evaluate_gates(
            z,
            spill.tailwater,
            hour,
            0.0,
            |_, _| {},
            |value| gate_values.push(value),
        )?;
        let gate_total = gate_values.iter().map(|v| v[0]).sum::<f32>();
        let culvert = self
            .culvert
            .as_ref()
            .map(|group| {
                self.evaluate_culvert(group, z, spill.tailwater, 0.0, |_| {})
                    .map(|(_, row)| row)
            })
            .transpose()?;
        let total = spill.weir;
        let structure = [
            spill.total,
            total,
            0.5 * (left_z + right_z),
            spill.tailwater,
            q[first],
            q[last],
            left_z,
            right_z,
        ];
        let mut weir = [f32::NAN; 9];
        weir[0] = total;
        if self.hecras_6_6 {
            // Every dry row of the public 6.6 results holds 0 as its depth and its coefficient;
            // 7.0.2 rows hold NaN.
            weir[4] = 0.0;
            weir[7] = 0.0;
        }
        if z[first..=last]
            .iter()
            .any(|&stage| stage > self.minimum_crest)
        {
            weir[4] = 0.0;
        }
        let receiving_reach = matches!(self.receiver, Receiver::Reach { .. });
        let submerged = spill.tailwater > self.minimum_crest && !self.is_outlet();
        let [mut breach_flow, mut breach_area] = [0.0_f32; 2];
        if total > 0.0 || receiving_reach || submerged {
            let (mut sum_sub, mut sum_flow) = (0.0, 0.0);
            let (mut start, mut end) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut width, mut depth, mut area) = (0.0f32, 0.0f32, 0.0f32);
            for seg in &self.segments {
                let (slope, intercept) = seg.water_line(z);
                for crest in &seg.pieces {
                    if submerged {
                        let mut bounds = [crest.start, crest.end];
                        let river = bounds.map(|x| slope * x + intercept);
                        let reverse = (river[0] + river[1]) * 0.5 < spill.tailwater;
                        let stage = if reverse { [spill.tailwater; 2] } else { river };
                        let downstream = if reverse { river } else { [spill.tailwater; 2] };
                        let [c0, c1] = crest.elevations;
                        let [mut h0, mut h1] = [stage[0] - c0, stage[1] - c1];
                        if h0 <= 0.0 && h1 <= 0.0 {
                            if !self.gates.is_empty() && (river[0] > c0 || river[1] > c1) {
                                start = start.min(crest.start);
                                end = end.max(crest.end);
                            }
                            continue;
                        }
                        if h0 < 0.0 {
                            bounds[0] += ((bounds[1] - bounds[0]) as f64 * (-h0 as f64)
                                / ((h1 - h0) as f64))
                                as f32;
                            h0 = 0.0;
                        } else if h1 < 0.0 {
                            bounds[1] = bounds[0]
                                + ((bounds[1] - bounds[0]) as f64 * h0 as f64 / ((h0 - h1) as f64))
                                    as f32;
                            h1 = 0.0;
                        }
                        if spill.submergence.is_none() {
                            let (flow, _, _, ratio) = crest.submerged_discharge(
                                slope,
                                intercept,
                                spill.tailwater,
                                crest.coefficient,
                                self.submergence_exponent,
                            );
                            if crest.breach {
                                breach_flow += flow;
                            }
                            let pq = flow.abs();
                            sum_sub += ratio * pq;
                            sum_flow += pq;
                        }
                        start = start.min(bounds[0]);
                        end = end.max(bounds[1]);
                        let w = bounds[1] - bounds[0];
                        width += w;
                        depth = depth
                            .max(stage[0] - c0.max(downstream[0]))
                            .max(stage[1] - c1.max(downstream[1]));
                        let wet = (0.5 * w) * (h0 + h1);
                        area += wet;
                        if crest.breach {
                            breach_area += wet;
                        }
                        continue;
                    }
                    if receiving_reach {
                        if !crest.included_for_receiver(slope, intercept) {
                            continue;
                        }
                        start = start.min(crest.start);
                        end = end.max(crest.end);
                    }
                    let (mut x0, mut x1) = (crest.start, crest.end);
                    let [mut h0, mut h1] = crest.heads(slope, intercept);
                    if h0 <= 0.0 && h1 <= 0.0 {
                        continue;
                    }
                    if h0 < 0.0 {
                        x0 += ((x1 - x0) as f64 * (-h0 as f64) / ((h1 - h0) as f64)) as f32;
                        h0 = 0.0;
                    } else if h1 < 0.0 {
                        x1 = x0 + ((x1 - x0) as f64 * h0 as f64 / ((h0 - h1) as f64)) as f32;
                        h1 = 0.0;
                    }
                    if !receiving_reach {
                        start = start.min(x0);
                        end = end.max(x1);
                    }
                    width += x1 - x0;
                    depth = depth.max(h0.max(h1));
                    let wet = (0.5 * (x1 - x0)) * (h0 + h1);
                    area += wet;
                    if crest.breach {
                        breach_flow += crest.discharge(slope, intercept, crest.coefficient).0;
                        breach_area += wet;
                    }
                }
            }
            if start.is_finite() {
                weir[1] = start;
                weir[2] = end;
                weir[4] = depth;
            }
            if width > 0.0 {
                weir = [
                    total,
                    start,
                    end,
                    width,
                    depth,
                    area / width,
                    area,
                    spill.coefficient,
                    if let Some(value) = spill.submergence {
                        value
                    } else if submerged && sum_flow > 0.0 {
                        (sum_sub / sum_flow).abs()
                    } else if total == 0.0 {
                        1.0
                    } else {
                        0.0
                    },
                ];
            }
        }
        let breach = self.breach.as_ref().map(|breach| {
            let mut row = [f32::NAN; 9];
            row[0] = self.stage_at(breach.station, z);
            row[1] = spill.tailwater;
            if let Some(opening) = breach.opening {
                let velocity = if breach_area > 0.0 {
                    breach_flow / breach_area
                } else {
                    0.0
                };
                row[2..].copy_from_slice(&[
                    opening.width,
                    opening.bottom,
                    opening.left_slope,
                    opening.right_slope,
                    breach_flow,
                    velocity,
                    breach_area,
                ]);
            }
            row
        });
        for (s, save) in series.iter_mut().zip(cadences) {
            if save {
                s.breach.extend(breach.iter().flatten());
                s.segment_flow
                    .extend(lateral[first..last].iter().map(|&spill| 0.0 - spill));
                s.segment_flow.push(0.0);
                s.headwater.push(left_z);
                s.headwater.extend_from_slice(&z[first + 1..last]);
                s.headwater.push(right_z);
                s.structure.push(structure);
                if self.diversion.is_some() {
                    s.rating.push(spill.rating);
                }
                s.weir.push(weir);
                if let Some(row) = culvert {
                    s.culvert.push(row);
                }
                if !gate_values.is_empty() {
                    s.gates.extend_from_slice(&gate_values);
                    s.gate_total.push(gate_total);
                }
            }
        }
        Ok(())
    }

    fn headwater_max(&self, z: &[f32]) -> f32 {
        self.segments
            .iter()
            .enumerate()
            .flat_map(|(i, seg)| {
                let [up, down] = [z[seg.node], z[seg.node + 1]];
                self.stations[i..=i + 1].iter().map(move |&station| {
                    // Crest-station stages are interpolated before taking the maximum.
                    if station == seg.start {
                        up
                    } else if station == seg.end {
                        down
                    } else {
                        interpolate(seg.start, seg.end, station, up, down)
                    }
                })
            })
            .fold(f32::NEG_INFINITY, f32::max)
    }

    fn evaluate_culvert(
        &self,
        group: &Culvert,
        z: &[f32],
        tailwater: f32,
        river_shift: f32,
        record: impl FnMut(f32),
    ) -> Result<(Transfer, [f32; 5]), Refusal> {
        let segment = &self.segments[group.segment];
        let left = z[segment.node] + river_shift;
        let right = z[segment.node + 1] + river_shift;
        let slope = (left - right) / (segment.start - segment.end);
        let start = self.stations[group.segment];
        let end = self.stations[group.segment + 1];
        let stage_at = |station| {
            if station == segment.end {
                right
            } else {
                left + (station - segment.start) * slope
            }
        };
        group.evaluate(
            tailwater,
            |station| interpolate(start, end, station, stage_at(start), stage_at(end)),
            record,
        )
    }

    pub(crate) fn initial_ratio(&self, steps: u32, elapsed: u32) -> f32 {
        crate::lateral_gate::warmup_initial_ratio(steps, elapsed, self.hecras_6_6)
    }

    pub(crate) fn uses_initial_ratio(&self) -> bool {
        self.blend_initial_flow
    }

    pub(crate) fn gate_work(&self) -> Option<GateWork> {
        (!self.gates.is_empty()).then(|| GateWork::new(self.segments.len()))
    }

    fn evaluate_gates(
        &self,
        z: &[f32],
        tailwater: f32,
        hour: f32,
        river_shift: f32,
        mut apply: impl FnMut(usize, Transfer),
        mut record: impl FnMut([f32; 6]),
    ) -> Result<(), Refusal> {
        let stage_at = |i: usize, station: f32| {
            let segment = &self.segments[i];
            interpolate(
                segment.start,
                segment.end,
                station,
                z[segment.node] + river_shift,
                z[segment.node + 1] + river_shift,
            )
        };
        for group in &self.gates {
            let value = group.evaluate(hour, tailwater, self.gravity, stage_at, &mut apply)?;
            record(value);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble(
        &self,
        model: &Model,
        asm: &Assembler,
        sys: &mut SkylineSystem,
        theta: f32,
        hour: f32,
        initial_ratio: f32,
        gate_work: Option<&mut GateWork>,
        output: &mut [f32],
        pools: &mut PoolRun<'_>,
    ) -> Result<Spill, Refusal> {
        let tailwater = self.tailwater(pools, &asm.z)?;
        let levels = self.levels(model, &asm.z, &asm.q);
        let z = &*levels;
        if let Some(total) = asm.lateral_rule_state.fixed_structure_flow() {
            debug_assert!(self.supports_fixed_outlet());
            let i = self.segments[0].node;
            sys.rhs[model.net.col_z(i) - 1] -= total / asm.segment_length(model, i);
            output[i] = 0.0 - total;
            return Ok(Spill {
                total,
                tailwater,
                ..Spill::default()
            });
        }
        let hager_headwater = |seg: &Segment, shift| {
            self.hager.map(|_| {
                let [i, j] = [seg.node, seg.node + 1];
                let surface = [z[i] + shift, z[j] + shift];
                let slope = (surface[0] - surface[1]) / (seg.start - seg.end);
                let energy = [i, j].map(|i| {
                    model.tables[i].energy_head(
                        z[i] + shift,
                        asm.q[i],
                        model.params.gravity,
                        self.head_above_table,
                    )
                });
                Headwater {
                    surface,
                    energy,
                    stations: [seg.start, seg.end],
                    slope,
                    intercept: surface[0] - seg.start * slope,
                }
            })
        };
        let (reach_row, receiver_dx) = match self.receiver {
            Receiver::Reach { node, .. } => {
                (Some(model.net.col_z(node)), asm.segment_length(model, node))
            }
            _ => (None, 1.0),
        };
        let submerged = tailwater > self.minimum_crest && !self.is_outlet();
        let mut submerged_spill = Vec::new();
        let mut delta = 0.0;
        let mut submergence = Submergence::default();
        if submerged {
            submerged_spill.reserve_exact(self.segments.len());
            for seg in &self.segments {
                let (slope, intercept) = seg.water_line(z);
                submerged_spill.push(self.submerged_segment(
                    seg,
                    slope,
                    intercept,
                    tailwater,
                    Some(&mut submergence),
                    hager_headwater(seg, 0.0).as_ref(),
                ));
            }
            // Numerical derivatives are selected from the discharge-weighted mean
            // submergence of the entire weir, with a bounded stage perturbation. In HEC-RAS 6.6 a
            // culvert that passes nothing leaves the structure under that rule.
            let idle_culvert = match &self.culvert {
                Some(group) if self.hecras_6_6 => {
                    let (transfer, _) = self.evaluate_culvert(group, z, tailwater, 0.0, |_| {})?;
                    transfer.discharge == 0.0
                }
                _ => false,
            };
            let numerical = if self.gates.is_empty() && (self.culvert.is_none() || idle_culvert) {
                submergence.magnitude > 0.0
                    && submergence.weighted_ratio / submergence.magnitude > 0.75
            } else {
                // Gated and culvert structures use separate crest-piece thresholds.
                self.segments.iter().any(|seg| {
                    let (slope, intercept) = seg.water_line(z);
                    seg.pieces.iter().any(|piece| {
                        piece.submergence(slope, intercept, tailwater).is_some_and(
                            |(_, ratio, _)| {
                                if self.culvert.is_some() {
                                    ratio >= 0.8
                                } else {
                                    ratio > 0.75
                                }
                            },
                        )
                    })
                })
            };
            if numerical {
                delta = ((self.headwater_max(z) - tailwater).abs() / 10.0).clamp(0.01, 0.1);
            } else if self.hecras_6_6 && submergence.magnitude == 0.0 {
                // Without any flow over the crest, as with the pool at the river stage, HEC-RAS
                // 6.6 leaves the matrix alone.
                for spill in &mut submerged_spill {
                    [spill.up, spill.down] = [0.0; 2];
                }
            }
        }
        let hager = self.hager.as_ref();
        let energy_head = |i: usize| {
            hager.map_or(z[i], |_| {
                let gravity = model.params.gravity;
                model.tables[i].energy_head(z[i], asm.q[i], gravity, self.head_above_table)
            })
        };
        let mut gate_terms = &[][..];
        let mut numerical_gates = None;
        if let Some(work) = gate_work {
            GateWork::clear(&mut work.direct);
            self.evaluate_gates(
                z,
                tailwater,
                hour,
                0.0,
                |i, transfer| work.direct[i].push(transfer),
                |_| {},
            )?;
            gate_terms = &work.direct;
            if delta > 0.0 {
                for (storage, (river_shift, pool_shift)) in work.shifted.iter_mut().zip([
                    (delta, 0.0),
                    (-delta, 0.0),
                    (0.0, delta),
                    (0.0, -delta),
                ]) {
                    GateWork::clear(storage);
                    let (z, river_shift) = self.shifted_levels(model, asm, z, river_shift);
                    self.evaluate_gates(
                        &z,
                        tailwater + pool_shift,
                        hour,
                        river_shift,
                        |i, flow| storage[i].push(flow),
                        |_| {},
                    )?;
                }
                numerical_gates = Some(&work.shifted);
            }
        }
        let culvert_terms = self
            .culvert
            .as_ref()
            .map(|group| {
                let mut direct = Vec::with_capacity(group.stations.len());
                let (transfer, _) =
                    self.evaluate_culvert(group, z, tailwater, 0.0, |q| direct.push(q))?;
                let mut shifted = None;
                if transfer.discharge != 0.0 || delta > 0.0 {
                    let shift = ((self.headwater_max(z) - tailwater).abs() / 10.0).clamp(0.01, 0.1);
                    let mut samples: [Vec<f32>; 4] =
                        std::array::from_fn(|_| Vec::with_capacity(group.stations.len()));
                    for (sample, (shift_river, shift_pool)) in samples.iter_mut().zip([
                        (shift, 0.0),
                        (-shift, 0.0),
                        (0.0, shift),
                        (0.0, -shift),
                    ]) {
                        let (z, shift_river) = self.shifted_levels(model, asm, z, shift_river);
                        self.evaluate_culvert(
                            group,
                            &z,
                            tailwater + shift_pool,
                            shift_river,
                            |q| sample.push(q),
                        )?;
                    }
                    shifted = Some((shift, samples));
                }
                Ok::<_, Refusal>((group.segment, direct, shifted))
            })
            .transpose()?;
        let mut total = 0.0;
        let mut diverted = 0.0;
        let mut weir_total = 0.0;
        let mut total_down = 0.0;
        let mut weighted_coeff = 0.0;
        let mut first_energy = energy_head(self.segments[0].node);
        for (segment, seg) in self.segments.iter().enumerate() {
            let i = seg.node;
            let (slope, intercept) = seg.water_line(z);
            let last_energy = energy_head(i + 1);
            let hw = Headwater {
                surface: [z[i], z[i + 1]],
                energy: [first_energy, last_energy],
                stations: [seg.start, seg.end],
                slope,
                intercept,
            };
            first_energy = last_energy;
            let (q, derivative, downstream, coef) = if submerged {
                let SubmergedSpill {
                    q,
                    mut up,
                    mut down,
                    weighted_coefficient,
                } = submerged_spill[segment];
                if delta > 0.0 {
                    let eval_head = |shift| {
                        let (z, shift) = self.shifted_levels(model, asm, z, shift);
                        let left = z[i] + shift;
                        let right = z[i + 1] + shift;
                        let grade = (left - right) / (seg.start - seg.end);
                        self.submerged_segment(
                            seg,
                            grade,
                            left - seg.start * grade,
                            tailwater,
                            None,
                            hager_headwater(seg, shift).as_ref(),
                        )
                        .q
                    };
                    let eval_tail = |shift| {
                        // Shift the cross-section stages before taking the receiving mean.
                        let shifted = match self.receiver {
                            Receiver::Reach { node, .. } => {
                                ((z[node] + shift) + (z[node + 1] + shift)) * 0.5
                            }
                            _ => tailwater + shift,
                        };
                        self.submerged_segment(
                            seg,
                            slope,
                            intercept,
                            shifted,
                            None,
                            hager_headwater(seg, 0.0).as_ref(),
                        )
                        .q
                    };
                    let mut samples = [
                        eval_head(delta),
                        eval_head(-delta),
                        eval_tail(delta),
                        eval_tail(-delta),
                    ];
                    if let Some(terms) = numerical_gates {
                        for (q, gates) in samples.iter_mut().zip(terms) {
                            for gate in &gates[segment] {
                                *q += gate.discharge;
                            }
                        }
                    }
                    // The diverted flow is part of each sample.
                    if let Some(curve) = self.diversion.as_ref().filter(|c| c.segment == segment) {
                        for (q, shift) in samples.iter_mut().zip([delta, -delta, 0.0, 0.0]) {
                            let (levels, shift) = self.shifted_levels(model, asm, z, shift);
                            let raised: Vec<_> = levels.iter().map(|level| level + shift).collect();
                            *q += self.diverted(curve, &raised, &asm.q)[0];
                        }
                    }
                    let [up_plus, up_minus, down_plus, down_minus] = samples;
                    up = (up_plus - up_minus) / (delta + delta);
                    down = (down_plus - down_minus) / (delta + delta);
                }
                (q, up, down, weighted_coefficient)
            } else {
                let (q, d, c) = self.segment_discharge(seg, &hw, tailwater);
                (q, d, 0.0, c)
            };
            weighted_coeff += coef;
            weir_total += q;
            let (q, derivative, downstream) = if let Some(gates) = gate_terms.get(segment) {
                let mut combined = Transfer {
                    discharge: q,
                    river_slope: derivative,
                    pool_slope: downstream,
                };
                if numerical_gates.is_some() {
                    for gate in gates {
                        combined.discharge += gate.discharge;
                    }
                } else {
                    for gate in gates {
                        combined.add(*gate);
                    }
                }
                (
                    combined.discharge,
                    combined.river_slope,
                    combined.pool_slope,
                )
            } else {
                (q, derivative, downstream)
            };
            let (q, derivative, downstream) =
                if let Some((culvert_segment, direct, shifted)) = &culvert_terms {
                    let q = if segment == *culvert_segment {
                        direct.iter().fold(q, |sum, flow| sum + flow)
                    } else {
                        q
                    };
                    if let Some((shift, culvert_samples)) = shifted {
                        let shift = *shift;
                        let crest = |river_shift, pool_shift| {
                            let (z, river_shift) = self.shifted_levels(model, asm, z, river_shift);
                            let left = z[i] + river_shift;
                            let right = z[i + 1] + river_shift;
                            let slope = (left - right) / (seg.start - seg.end);
                            let intercept = left - seg.start * slope;
                            let tw = tailwater + pool_shift;
                            if tw > self.minimum_crest {
                                self.submerged_segment(seg, slope, intercept, tw, None, None)
                                    .q
                            } else {
                                let surface = [left, right];
                                self.segment_discharge(
                                    seg,
                                    &Headwater {
                                        surface,
                                        energy: surface,
                                        stations: [seg.start, seg.end],
                                        slope,
                                        intercept,
                                    },
                                    tw,
                                )
                                .0
                            }
                        };
                        let mut samples = [
                            crest(shift, 0.0),
                            crest(-shift, 0.0),
                            crest(0.0, shift),
                            crest(0.0, -shift),
                        ];
                        if segment == *culvert_segment {
                            for (q, barrels) in samples.iter_mut().zip(culvert_samples) {
                                *q = barrels.iter().fold(*q, |sum, flow| sum + flow);
                            }
                        }
                        // The samples hold crest and culvert flow. A structure that also has
                        // gates keeps their part: their shifted flows where the gates are
                        // differenced numerically, their slopes where they are not.
                        if let Some(terms) = numerical_gates {
                            for (q, gates) in samples.iter_mut().zip(terms) {
                                for gate in &gates[segment] {
                                    *q += gate.discharge;
                                }
                            }
                        }
                        let [up_plus, up_minus, down_plus, down_minus] = samples;
                        let mut up = (up_plus - up_minus) / (shift + shift);
                        let mut down = (down_plus - down_minus) / (shift + shift);
                        if numerical_gates.is_none() {
                            for gate in gate_terms.get(segment).into_iter().flatten() {
                                up += gate.river_slope;
                                down += gate.pool_slope;
                            }
                        }
                        (q, up, down)
                    } else {
                        (q, derivative, downstream)
                    }
                } else {
                    (q, derivative, downstream)
                };
            let (q, derivative) = match &self.diversion {
                Some(curve) if curve.segment == segment => {
                    let mut slope;
                    [diverted, slope] = self.diverted(curve, z, &asm.q);
                    if submerged && delta > 0.0 {
                        // Already in the numerical difference of the segment.
                        slope = 0.0;
                    }
                    (q + diverted, derivative + slope)
                }
                _ => (q, derivative),
            };
            let (q, derivative, downstream) = if self.uses_initial_ratio() {
                let scale = 1.0 - initial_ratio;
                let initial = model.ic.warmup_exchange(i, self.hecras_6_6);
                (
                    scale * q + initial_ratio * initial,
                    scale * derivative,
                    scale * downstream,
                )
            } else {
                (q, derivative, downstream)
            };
            output[i] = 0.0 - q;
            total += q;
            if q != 0.0 || derivative != 0.0 || downstream != 0.0 {
                let row = model.net.col_z(i);
                let dx = asm.segment_length(model, i);
                let derivative = (derivative * self.half_stability) * theta;
                let k = derivative / dx;
                sys.rhs[row - 1] -= q / dx;
                for slot in asm.continuity_stage_slots(i) {
                    sys.a[slot] += k;
                }
                if let Some(slot) = seg.pool_column {
                    let down = (downstream * self.stability) * theta;
                    sys.a[slot] += down / dx;
                    total_down += down;
                    if self.per_segment_pool_balance
                        && let Receiver::Pool { row: pool_row, .. } = self.receiver
                    {
                        // Each segment rounds into the storage-area balance on its own.
                        let diag = sys.at(pool_row, pool_row);
                        sys.a[diag] -= down;
                        sys.rhs[pool_row - 1] += q;
                    }
                }
                if let Some(row) = reach_row {
                    if downstream != 0.0 {
                        let down = (downstream * self.half_stability) * theta;
                        let slots = seg.tailwater_columns.ok_or_else(|| Refusal::invalid(
                            "submerged lateral receiving stages are outside the skyline profile",
                        ))?;
                        for slot in slots {
                            sys.a[slot] += down / dx;
                        }
                        if let Receiver::Reach { node, .. } = self.receiver {
                            for slot in asm.continuity_stage_slots(node) {
                                sys.a[slot] -= down / receiver_dx;
                            }
                        }
                    }
                    // Apply each source segment in crest order so the receiving RHS rounds
                    // at the same point as native lateral-spill assembly.
                    sys.rhs[row - 1] += q / receiver_dx;
                }
                if let Some(slots) = seg.receiver_columns {
                    for slot in slots {
                        sys.a[slot] -= derivative / receiver_dx;
                    }
                }
            }
        }
        match self.receiver {
            Receiver::Pool { index, row } => {
                // With the switch on, the segments have already entered the balance.
                if !self.per_segment_pool_balance {
                    sys.rhs[row - 1] += total;
                    if total_down != 0.0 {
                        let diag = sys.at(row, row);
                        sys.a[diag] -= total_down;
                    }
                }
                pools.add_lateral_flow(index, self.pool_slot, total);
            }
            Receiver::Reach { node, .. } => output[node] = total,
            Receiver::Outlet => {}
        }
        let mut spill = self.spill(total, weir_total, weighted_coeff, tailwater, submergence);
        spill.rating = diverted;
        Ok(spill)
    }

    /// The diverted flow, and the slope of the curve. Native puts that slope in the column of the
    /// river stage for a curve against flow too.
    fn diverted(&self, curve: &DiversionCurve, z: &[f32], q: &[f32]) -> [f32; 2] {
        let argument = if curve.by_stage {
            let seg = &self.segments[curve.segment];
            interpolate(
                seg.start,
                seg.end,
                curve.station,
                z[seg.node],
                z[seg.node + 1],
            )
        } else {
            q[self.segments[0].node]
        };
        let [flow, slope] = curve.flow(argument);
        [flow, if flow == 0.0 { 0.0 } else { slope }]
    }

    pub(crate) fn initial_spill(
        &self,
        model: &Model,
        z: &[f32],
        q: &[f32],
        output: &mut [f32],
        pools: &PoolRun<'_>,
    ) -> Result<Spill, Refusal> {
        let tailwater = self.tailwater(pools, z)?;
        if !self.gates.is_empty() {
            return Err(Refusal::unsupported(
                "structure.lateral_gate_start",
                "gated lateral structures require a warm-up solve",
                "P2",
            ));
        }
        if self.culvert.is_some() {
            return Err(Refusal::unsupported(
                "structure.lateral_culvert_start",
                "lateral culverts require a warm-up solve",
                "P2",
            ));
        }
        if self.diversion.is_some() {
            return Err(Refusal::unsupported(
                "structure.lateral_diversion_curve",
                "lateral diversion curves require a warm-up solve",
                "P2",
            ));
        }
        // A storage level above the crest at a start without warm-up takes the submerged crest
        // law, as for a reach receiver (Baxter p02, RS 33042 into Southside: every segment flow
        // of the first row is bitwise with HEC-RAS 7.0.2).
        let submerged = tailwater > self.minimum_crest;
        if !self.energy_reference && !submerged && self.is_dry(z) {
            return Ok(self.spill(0.0, 0.0, 0.0, tailwater, Submergence::default()));
        }
        let steady = model.steady.as_ref().ok_or_else(|| {
            Refusal::unsupported(
                "structure.lateral_initial_energy",
                "initial spill needs steady cross sections",
                "P2",
            )
        })?;
        let levels = self.steady_levels(steady, z, q);
        let [surface, z] = [z, &*levels];
        let mut submergence = Submergence::default();
        let mut total = 0.0;
        let mut weighted_coeff = 0.0;
        for seg in &self.segments {
            let i = seg.node;
            let (slope, intercept) = seg.water_line(z);
            let energy = [i, i + 1].map(|i| steady.ctx.hyd(&steady.xs[i], surface[i], q[i]).eg);
            let hw = Headwater {
                surface: [z[i], z[i + 1]],
                energy,
                stations: [seg.start, seg.end],
                slope,
                intercept,
            };
            let (q, coef) = if submerged {
                let spill = self.submerged_segment(
                    seg,
                    slope,
                    intercept,
                    tailwater,
                    Some(&mut submergence),
                    Some(&hw),
                );
                (spill.q, spill.weighted_coefficient)
            } else {
                let (q, _, coef) = self.segment_discharge(seg, &hw, tailwater);
                (q, coef)
            };
            output[i] = 0.0 - q;
            total += q;
            weighted_coeff += coef;
        }
        if let Receiver::Reach { node, .. } = self.receiver {
            output[node] = total;
        }
        Ok(self.spill(total, total, weighted_coeff, tailwater, submergence))
    }

    /// Whether the weir, not a Hager weir, drains into a storage area that starts above its
    /// lowest crest: the start [`Self::initial_spill`] used to refuse.
    pub(crate) fn pool_starts_submerged(&self, pools: &PoolRun<'_>) -> bool {
        match self.receiver {
            Receiver::Pool { index, .. } => {
                self.hager.is_none() && pools.assembly_stage(index) > self.minimum_crest
            }
            _ => false,
        }
    }

    pub(crate) fn pool_index(&self) -> Option<usize> {
        match self.receiver {
            Receiver::Pool { index, .. } => Some(index),
            _ => None,
        }
    }

    pub(crate) fn is_outlet(&self) -> bool {
        matches!(self.receiver, Receiver::Outlet)
    }

    pub(crate) fn supports_fixed_outlet(&self) -> bool {
        self.is_outlet()
            && self.segments.len() == 1
            && self.gates.is_empty()
            && self.culvert.is_none()
    }

    pub(crate) fn steady_reach_nodes(&self) -> (usize, Option<usize>) {
        let receiving = match self.receiver {
            Receiver::Reach { node, .. } => Some(node),
            _ => None,
        };
        (self.segments[0].node, receiving)
    }

    pub(crate) fn supports_active_start(&self, pool_stage: Option<f32>) -> bool {
        self.pool_index().is_none()
            || (self.hager.is_some() && pool_stage.is_some_and(|stage| stage > self.minimum_crest))
    }

    pub(crate) fn steady_flows(
        &self,
        steady: &crate::steady::SteadyModel,
        q: &[f32],
        z: &[f32],
        pool_stage: Option<f32>,
    ) -> Vec<(usize, f32)> {
        let tailwater = match self.receiver {
            Receiver::Reach { node, .. } => Some((z[node] + z[node + 1]) * 0.5),
            _ => pool_stage,
        };
        let levels = self.steady_levels(steady, z, q);
        let [surface, z] = [z, &*levels];
        self.segments
            .iter()
            .map(|seg| {
                let i = seg.node;
                let (slope, intercept) = seg.water_line(z);
                let hw = Headwater {
                    surface: [z[i], z[i + 1]],
                    energy: [i, i + 1].map(|i| steady.ctx.hyd(&steady.xs[i], surface[i], q[i]).eg),
                    stations: [seg.start, seg.end],
                    slope,
                    intercept,
                };
                let flow =
                    if let Some(stage) = tailwater.filter(|&stage| stage > self.minimum_crest) {
                        self.submerged_segment(seg, slope, intercept, stage, None, Some(&hw))
                            .q
                    } else {
                        self.segment_discharge(seg, &hw, tailwater.unwrap_or(f32::NEG_INFINITY))
                            .0
                    };
                (i, flow)
            })
            .collect()
    }

    fn tailwater(&self, pools: &PoolRun<'_>, z: &[f32]) -> Result<f32, Refusal> {
        let stage = match self.receiver {
            Receiver::Outlet => return Ok(self.minimum_crest),
            Receiver::Pool { index, .. } => pools.assembly_stage(index),
            Receiver::Reach { node, .. } => (z[node] + z[node + 1]) * 0.5,
        };
        if stage > self.minimum_crest && self.hager.is_some() && self.pool_index().is_none() {
            return Err(Refusal::unsupported(
                "structure.lateral_submergence",
                format!(
                    "tailwater stage {stage} exceeds the lowest weir crest {}",
                    self.minimum_crest
                ),
                "P2",
            ));
        }
        Ok(stage)
    }

    fn spill(
        &self,
        total: f32,
        weir: f32,
        weighted_coeff: f32,
        tailwater: f32,
        submergence: Submergence,
    ) -> Spill {
        let magnitude = submergence.magnitude;
        let (coefficient, submergence) = match (self.hager.is_some(), magnitude > 0.0) {
            (true, true) => (
                weighted_coeff / magnitude,
                Some(submergence.weighted_ratio / magnitude),
            ),
            (false, true) => (submergence.weighted_coefficient / magnitude, None),
            (_, false) if weir > 0.0 => ((weighted_coeff / weir).abs(), None),
            _ => (self.coefficient, None),
        };
        Spill {
            total,
            weir,
            coefficient,
            tailwater,
            submergence,
            rating: 0.0,
        }
    }

    fn submerged_segment(
        &self,
        seg: &Segment,
        slope: f32,
        intercept: f32,
        tailwater: f32,
        mut submergence: Option<&mut Submergence>,
        hw: Option<&Headwater>,
    ) -> SubmergedSpill {
        let mut result = SubmergedSpill::default();
        for piece in &seg.pieces {
            let (q, up, down, ratio) = if let (Some(hager), Some(hw)) = (self.hager.as_ref(), hw) {
                let Some((reverse, ratio, direct_drop)) =
                    piece.submergence(slope, intercept, tailwater)
                else {
                    continue;
                };
                let reverse_headwater;
                let head = if reverse {
                    reverse_headwater = Headwater {
                        // Reverse flow uses the pool surface and the river energy grade.
                        slope: 0.0,
                        intercept: tailwater,
                        surface: [tailwater; 2],
                        energy: hw.energy,
                        stations: hw.stations,
                    };
                    &reverse_headwater
                } else {
                    hw
                };
                let (h, he) = piece.hager_heads(head);
                let c = hager.coefficient(h, he);
                let (q, d) = piece.discharge(head.slope, head.intercept, c);
                let q =
                    (q * hager.submerged_factor(ratio, direct_drop)) * hager.discharge_factor(h);
                let tail_d = if ratio >= 0.75 {
                    -((ratio - 0.75) * d) / 0.25
                } else {
                    0.0
                };
                let q = if reverse { -q } else { q };
                result.weighted_coefficient += q.abs() * c;
                if reverse {
                    (q, -tail_d, -d, ratio)
                } else {
                    (q, d, tail_d, ratio)
                }
            } else {
                piece.submerged_discharge(
                    slope,
                    intercept,
                    tailwater,
                    piece.coefficient,
                    self.submergence_exponent,
                )
            };
            result.q += q;
            result.up += up;
            result.down += down;
            if let Some(weights) = submergence.as_deref_mut() {
                let discharge = q.abs();
                weights.weighted_ratio += discharge * ratio;
                weights.magnitude += discharge;
                if self.hager.is_none() {
                    weights.weighted_coefficient += discharge * piece.coefficient;
                }
            }
        }
        result
    }

    fn segment_discharge(&self, seg: &Segment, hw: &Headwater, tailwater: f32) -> (f32, f32, f32) {
        let (mut q, mut derivative, mut weighted_coeff) = (0.0, 0.0, 0.0);
        for crest in &seg.pieces {
            if matches!(self.receiver, Receiver::Reach { .. })
                && !crest.included_for_receiver(hw.slope, hw.intercept)
            {
                continue;
            }
            // A piece whose mean river stage is below the tailwater flows towards the river, and
            // the tailwater is below its crest. The tailwater of an outlet is the lowest crest.
            let ends = [crest.start, crest.end].map(|x| hw.slope * x + hw.intercept);
            if self.hecras_6_6 && (ends[0] + ends[1]) * 0.5 < tailwater {
                continue;
            }
            let (c, factor) = if let Some(hager) = &self.hager {
                if crest
                    .heads(hw.slope, hw.intercept)
                    .into_iter()
                    .all(|h| h <= 0.0)
                {
                    continue;
                }
                let (h, he) = crest.hager_heads(hw);
                (hager.coefficient(h, he), hager.discharge_factor(h))
            } else {
                (crest.coefficient, 1.0)
            };
            let (spill, d) = crest.discharge(hw.slope, hw.intercept, c);
            let spill = spill * factor;
            weighted_coeff += spill * c;
            q += spill;
            derivative += d;
        }
        (q, derivative, weighted_coeff)
    }
}

/// The river station and crest station of each attachment, and the diversion curve.
type Attachments = (Vec<(String, f32)>, Option<Diversion>);

/// The river stations and crest stations a HEC-RAS 6.6 lateral is attached to, from its record
/// in the execution sidecar: 6.6 writes no `Default Weir Connectivity` in the plan HDF. `number`
/// is the structure's one-based schematic node.
fn execution_attachments(
    b: &Bundle,
    sections: &[Vec<String>],
    number: usize,
) -> Result<Attachments, Refusal> {
    let path = &b.summary.execution_sidecar.path;
    let invalid = |detail: String| Refusal::invalid(format!("{}: {detail}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| invalid(e.to_string()))?;
    let text = String::from_utf8_lossy(&bytes);
    let schematic =
        b.h5.shape("Geometry/GeomPreprocess/NODE2ICS/NODE2IBC")?
            .and_then(|shape| shape.first().copied())
            .ok_or_else(|| Refusal::invalid("missing schematic node lookup"))?;
    let records = ExecutionNodes::parse(&text, schematic as usize).map_err(invalid)?;
    let lateral = records.lateral(number).map_err(invalid)?;
    // Cross sections are the first record type; they come in the order of the plan HDF.
    let index = |node: usize| {
        let at = records.index(node)?;
        let record = records.nodes.get(at).filter(|n| n.is_cross_section())?;
        let row = records.nodes[..at]
            .iter()
            .filter(|n| n.is_cross_section())
            .count();
        let station = &sections.get(row)?[2];
        (*station == record.station).then(|| station.clone())
    };
    let headwater = lateral
        .headwater
        .iter()
        .map(|&(node, position)| {
            let station = index(node)
                .ok_or_else(|| invalid(format!("node {node} is not the plan's cross section")))?;
            Ok((station, position))
        })
        .collect::<Result<_, Refusal>>()?;
    Ok((headwater, lateral.diversion))
}

pub(crate) fn read(
    b: &Bundle,
    net: &Network,
    profile: &SkylineProfile,
    storage_rows: &[i32],
    gravity: f32,
) -> Result<LateralWeir, Refusal> {
    read_at(b, net, profile, storage_rows, gravity, 0, false)
}

/// Lateral structure `structure_id`. In the pool network (`network`) both rules of
/// [`LateralWeirSwitches`] apply without their switches: on BaldEagleDamBrk the per-segment flows
/// of HEC-RAS 7.0.2 confirm them.
pub(crate) fn read_at(
    b: &Bundle,
    net: &Network,
    profile: &SkylineProfile,
    storage_rows: &[i32],
    gravity: f32,
    structure_id: usize,
    network: bool,
) -> Result<LateralWeir, Refusal> {
    let h = &b.h5;
    let name = h.compound_strings(ATTR, &["River", "Reach", "RS"])?;
    let meta = h.compound_strings(
        "Geometry/Cross Sections/Attributes",
        &["River", "Reach", "RS"],
    )?;
    let reach = name
        .get(structure_id)
        .ok_or_else(|| Refusal::invalid("missing lateral structure attributes"))?;
    let number = |field| -> Result<f32, Refusal> { Ok(h.compound_f32(ATTR, field)?[structure_id]) };
    let schematic_id = h.compound_number(ATTR, "SNN ID")?[structure_id];
    if !(1.0..=f64::from(u32::MAX)).contains(&schematic_id) || schematic_id.fract() != 0.0 {
        return Err(Refusal::invalid("invalid lateral structure schematic node"));
    }
    let schematic_node = schematic_id as usize - 1;
    let switches = LateralWeirSwitches::from_env().map_err(Refusal::invalid)?;
    let hecras_6_6 = b.summary.ruleset == Some(RuleSet::Hecras66);
    let (attachments, diversion) = if b.summary.written_by == RuleSet::Hecras66 {
        execution_attachments(b, &meta, schematic_node + 1)?
    } else {
        let labels = h.compound_strings(HW, &["HW/TW", "RS/FP"])?;
        let mut station = h.compound_f32(HW, "Station")?;
        if network || switches.text_stations {
            station
                .iter_mut()
                .for_each(|x| *x = crate::lateral_mesh::execution_text_station(*x));
        }
        let attachments = labels
            .into_iter()
            .zip(station)
            .zip(h.compound_number(HW, "SID")?)
            .filter(|((label, _), id)| label[0] == "HW" && *id == structure_id as f64)
            .map(|((label, position), _)| (label[1].clone(), position))
            .collect();
        (attachments, None)
    };
    let mut points = Vec::new();
    for (label, position) in attachments {
        let n = meta
            .iter()
            .position(|r| r[0] == reach[0] && r[1] == reach[1] && r[2] == label)
            .ok_or_else(|| {
                Refusal::invalid(format!("invalid lateral-weir headwater station {label:?}"))
            })?;
        points.push((n, position));
    }
    if points.len() < 2
        || points.iter().any(|(_, x)| !x.is_finite())
        || points
            .windows(2)
            .any(|w| w[0].0 + 1 != w[1].0 || w[0].1 >= w[1].1)
        || !net
            .reaches
            .iter()
            .any(|r| r.first <= points[0].0 && points[points.len() - 1].0 <= r.last)
    {
        return Err(Refusal::unsupported(
            "structure.lateral_attachments",
            "non-consecutive lateral-weir headwater mapping",
            "P2",
        ));
    }
    let (shape, raw) = h.f32_array("Geometry/Structures/Profile Data")?;
    if !matches!(shape.as_slice(), [n, 2] if *n > 1) {
        return Err(Refusal::invalid("invalid lateral-weir profile shape"));
    }
    let rows = raw.as_chunks::<2>().0;
    let rows = if name.len() == 1 {
        rows
    } else {
        let table = "Geometry/Structures/Table Info";
        let start = h.compound_number(table, "Centerline Profile (Index)")?[structure_id] as usize;
        let count = h.compound_number(table, "Centerline Profile (Count)")?[structure_id] as usize;
        rows.get(start..start.saturating_add(count))
            .ok_or_else(|| Refusal::invalid("invalid lateral-weir profile bounds"))?
    };
    if rows.len() < 2
        || rows.iter().flatten().any(|v| !v.is_finite())
        || rows.windows(2).any(|w| w[0][0] > w[1][0])
    {
        return Err(Refusal::invalid("invalid lateral-weir crest"));
    }
    let first = rows[0][0];
    let last = rows[rows.len() - 1][0];
    if first >= last {
        return Err(Refusal::invalid(
            "lateral-weir crest has no horizontal span",
        ));
    }
    let n = points.len();
    if points[0].1 > first
        || points[n - 1].1 < last
        || points[1].1 <= first
        || points[n - 2].1 >= last
    {
        return Err(Refusal::unsupported(
            "structure.lateral_crest_span",
            "crest and headwater attachment extents differ",
            "P2",
        ));
    }
    let receiver = read_receiver(b, storage_rows, net, &meta, &points, structure_id)?;
    // Interpolate stages on the original section coordinates. Report the clipped
    // stations and intersect the hydraulic line with the physical crest.
    let stations: Vec<_> = points.iter().map(|p| p.1.clamp(first, last)).collect();
    let gates = crate::lateral_gate::read(b, &stations, structure_id)?;
    let into_pool = matches!(receiver, Receiver::Pool { .. });
    let diversion = diversion
        .map(|record| {
            DiversionCurve::bind(record, &stations).ok_or_else(|| {
                Refusal::unsupported(
                    "structure.lateral_diversion_curve",
                    "the diversion station is off the crest",
                    "P2",
                )
            })
        })
        .transpose()?;
    let culvert = crate::lateral_culvert::read(b, &stations, gravity, structure_id, into_pool)?;
    if diversion.is_some() && (culvert.is_some() || !gates.is_empty()) {
        return Err(Refusal::unsupported(
            "structure.lateral_diversion_curve",
            "a diversion curve beside lateral gates or culverts",
            "P2",
        ));
    }
    // The warm-up blend applies to plain pool weirs in the
    // multi-lateral path as well as to gated and culverted structures, and to every lateral
    // under the 6.6 rule set.
    let blend_initial_flow = hecras_6_6
        || culvert.is_some()
        || !gates.is_empty()
        || diversion.is_some()
        || (name.len() > 1
            && matches!(receiver, Receiver::Pool { .. })
            && h.compound_strings(ATTR, &["Type"])?
                .iter()
                .filter(|row| row[0] == "Lateral")
                .nth(1)
                .is_some());
    let receiver_row = receiver.row(net);
    let mut crest = rows.to_vec();
    // Under 6.6 a sloped crest cut at an attachment station is a last digit off without this; the
    // error grows in the feedback of a pool near its river (public LatMultXS p01 variants).
    let split_crest = network || hecras_6_6 || switches.headwater_crest_points;
    if split_crest {
        insert_crest_points(&mut crest, points[1..n - 1].iter().map(|p| p.1));
    }
    let coefficient = number("Weir Coef")?;
    let crest = CutCrest {
        spans: crest.windows(2).map(|pair| [pair[0], pair[1]]).collect(),
        breach: 0..0,
    };
    let mut segments = Vec::new();
    for pair in points.windows(2) {
        let [(i, x0), (_, x1)] = [pair[0], pair[1]];
        let pieces =
            CrestPiece::between(&crest, [x0, x1], split_crest, [coefficient; 2], hecras_6_6);
        let receiver_columns = receiver_row
            .map(|row| {
                let slot = |i| {
                    profile.index(row, net.col_z(i)).ok_or_else(|| {
                        Refusal::invalid("lateral receiving row is outside the skyline profile")
                    })
                };
                Ok::<_, Refusal>([slot(i)?, slot(i + 1)?])
            })
            .transpose()?;
        let pool_column = if let Receiver::Pool { row, .. } = receiver {
            Some(profile.index(net.col_z(i), row).ok_or_else(|| {
                Refusal::invalid("lateral pool column is outside the skyline profile")
            })?)
        } else {
            None
        };
        let tailwater_columns = if let Receiver::Reach { node, .. } = receiver {
            let slot = |j| profile.index(net.col_z(i), net.col_z(j));
            slot(node).zip(slot(node + 1)).map(|(a, b)| [a, b])
        } else {
            None
        };
        segments.push(Segment {
            node: i,
            receiver_columns,
            pool_column,
            tailwater_columns,
            start: x0,
            end: x1,
            pieces,
        });
    }
    let submergence_exponent = if net.with_2d() || hecras_6_6 {
        b.summary
            .plan_parameters
            .get("1D-2D Weir Flow Submergence Decay Exponent")
            .and_then(|value| value.as_f64())
            .map(|value| value as f32)
            .filter(|value| (1.0..=3.0).contains(value))
            .ok_or_else(|| Refusal::invalid("invalid lateral weir submergence decay exponent"))?
    } else {
        1.0
    };
    let stability = b
        .summary
        .plan_parameters
        .get("1D-2D LS Stablity Factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(2.0) as f32;
    if !coefficient.is_finite() || coefficient <= 0.0 || !stability.is_finite() || stability <= 0.0
    {
        return Err(Refusal::invalid(
            "invalid lateral-weir coefficient or stability factor",
        ));
    }
    let hager_coefficient = number("Hagers Weir Coef")?;
    // Only the 6.6 rule set admits a weir referred to the energy grade.
    let energy_reference =
        h.compound_number(ATTR, "Use WS for Weir Reference")?[structure_id] == 0.0;
    if energy_reference && hager_coefficient.is_finite() {
        return Err(Refusal::unsupported(
            "structure.lateral_energy_reference",
            "a Hager lateral weir referred to the energy grade",
            "P2",
        ));
    }
    if hecras_6_6 && submergence_exponent != 1.0 && hager_coefficient.is_finite() {
        return Err(Refusal::unsupported(
            "plan.weir_submergence_decay_exponent",
            format!("a Hager lateral weir with an exponent of {submergence_exponent}"),
            "P2",
        ));
    }
    let hager = if hager_coefficient.is_finite() {
        let height = number("Hagers Height")?;
        let slope = number("Hagers Slope")?;
        let shape = &h.compound_strings(ATTR, &["Weir Shape"])?[structure_id][0];
        let crest = match shape.as_str() {
            "Broad Crested" => HagerCrest::Broad {
                radius: number("Weir Width")?,
            },
            "Sharp Crested" => HagerCrest::Sharp,
            "Ogee" => HagerCrest::Ogee {
                radius: number("Hagers Radius")?,
                design_head: number("Weir Design EG Head")?,
            },
            _ => return Err(Refusal::unsupported("geometry.hager_crest", shape, "P2")),
        };
        let positive = |x: f32| x.is_finite() && x > 0.0;
        let valid_crest = match crest {
            HagerCrest::Broad { radius } => positive(radius),
            HagerCrest::Sharp => true,
            HagerCrest::Ogee {
                radius,
                design_head,
            } => positive(radius) && positive(design_head),
        };
        let angle = number("Hagers Angle")?;
        if !positive(height)
            || !slope.is_finite()
            || !valid_crest
            || (!angle.is_nan() && angle != 0.0)
        {
            return Err(Refusal::unsupported(
                "geometry.hager_parameters",
                "requires positive depth and crest dimensions and zero skew",
                "P2",
            ));
        }
        Some(Hager {
            height,
            slope,
            root_gravity: powf(gravity, 0.5),
            fallback: hager_coefficient,
            crest,
        })
    } else {
        None
    };
    let per_segment_pool_balance = per_segment_pool_balance_from_env().map_err(Refusal::invalid)?;
    let head_above_table = CoreSwitches::from_env()
        .map_err(Refusal::invalid)?
        .lateral_head_above_table;
    if per_segment_pool_balance && matches!(receiver, Receiver::Pool { .. }) {
        // The run log shows the switch was on, so a grade cannot mistake the two.
        eprintln!(
            "Note: {PER_SEGMENT_POOL_BALANCE_ENV}=1 (static-confirmed, ungraded): lateral weir {} \
             enters its storage-area balance segment by segment.",
            reach.join(" ")
        );
    }
    Ok(LateralWeir {
        pool_slot: 0,
        hager,
        segments,
        coefficient,
        half_stability: stability * 0.5,
        stability,
        submergence_exponent,
        gravity,
        gates,
        culvert,
        blend_initial_flow,
        name: reach.join(" "),
        schematic_node,
        stations,
        river_stations: points.iter().map(|&(i, _)| meta[i][2].clone()).collect(),
        crest,
        split_crest,
        breach: None,
        diversion,
        minimum_crest: rows.iter().map(|row| row[1]).fold(f32::INFINITY, f32::min),
        receiver,
        // With the segment-by-segment form every section of BaldEagleDamBrk p04 (6.6) is bitwise
        // for 7,142 steps, against 5,891 steps with the summed form.
        per_segment_pool_balance: per_segment_pool_balance || hecras_6_6,
        energy_reference,
        hecras_6_6,
        head_above_table,
    })
}

fn read_receiver(
    b: &Bundle,
    storage_rows: &[i32],
    net: &Network,
    xs: &[Vec<String>],
    headwater: &[(usize, f32)],
    structure_id: usize,
) -> Result<Receiver, Refusal> {
    let h = &b.h5;
    let dst = h.compound_strings(
        ATTR,
        &["DS Type", "DS River", "DS Reach", "DS RS", "DS SA/2D"],
    )?;
    let fields = &dst[structure_id];
    match fields[0].as_str() {
        "--" => Ok(Receiver::Outlet),
        "SA" => {
            let names = h.compound_strings("Geometry/Storage Areas/Attributes", &["Name"])?;
            let index = names
                .iter()
                .position(|v| v[0] == fields[4])
                .ok_or_else(|| {
                    Refusal::invalid(format!("unknown lateral receiving pool {:?}", fields[4]))
                })?;
            let row = storage_rows
                .get(index)
                .and_then(|&r| usize::try_from(r).ok())
                .filter(|&r| r > 0 && r <= net.nrow)
                .ok_or_else(|| Refusal::invalid("lateral receiving pool has no skyline row"))?;
            Ok(Receiver::Pool { index, row })
        }
        "XS" => {
            let node = xs
                .iter()
                .position(|v| v[..] == fields[1..4])
                .ok_or_else(|| {
                    Refusal::invalid(format!(
                        "unknown lateral receiving cross section {:?}",
                        &fields[1..4]
                    ))
                })?;
            let pos = h.compound_number(ATTR, "LW TW Position")?[structure_id];
            let distance = h.compound_f32(ATTR, "LW TW Distance")?[structure_id];
            let span = h.compound_number(ATTR, "LW Span Multiple")?[structure_id];
            let other_reach = net.reaches.iter().any(|r| {
                r.first <= node && node < r.last && !(r.first..=r.last).contains(&headwater[0].0)
            });
            // HEC-RAS 6.6 leaves an unset distance blank; 7.0.2 writes zero.
            let distance_unset =
                distance == 0.0 || (b.summary.written_by == RuleSet::Hecras66 && distance.is_nan());
            if !other_reach || pos != 2.0 || !distance_unset || span != 0.0 {
                return Err(Refusal::unsupported(
                    "structure.lateral_reach_attachment",
                    "tailwater must enter one segment at a cross section of another reach",
                    "P2",
                ));
            }
            let mut stations = vec![xs[node + 1][2].clone(); headwater.len()];
            stations[0] = xs[node][2].clone();
            Ok(Receiver::Reach { node, stations })
        }
        kind => Err(Refusal::unsupported(
            "structure.lateral_tailwater",
            kind,
            "P2",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_segment_pool_balance_is_off_unless_set_to_one() {
        for off in [None, Some(""), Some("0")] {
            let value = off.map(OsStr::new);
            assert_eq!(parse_per_segment_pool_balance(value), Ok(false));
        }
        let on = Some(OsStr::new("1"));
        assert_eq!(parse_per_segment_pool_balance(on), Ok(true));
        assert!(parse_per_segment_pool_balance(Some(OsStr::new("yes"))).is_err());
    }

    #[test]
    fn execution_text_station_takes_the_text_value() {
        // The HDF holds 1950.10107; the text geometry reads 1950.101.
        let stored = f32::from_bits(0x44f3_c33c);
        let read = crate::lateral_mesh::execution_text_station;
        assert_eq!(read(stored).to_bits(), 0x44f3_c33b);
        assert_eq!(read(888.26), 888.26);
    }

    #[test]
    fn crest_points_are_inserted_in_order_and_hits_change_nothing() {
        let mut crest = vec![[0.0, 10.0], [100.0, 20.0]];
        insert_crest_points(&mut crest, [25.0, 50.0, 75.0].into_iter());
        assert_eq!(
            crest,
            [
                [0.0, 10.0],
                [25.0, 12.5],
                [50.0, 15.0],
                [75.0, 17.5],
                [100.0, 20.0]
            ]
        );
        let before = crest.clone();
        insert_crest_points(&mut crest, [50.0].into_iter());
        assert_eq!(crest, before);
    }

    #[test]
    fn reverse_flow_over_a_partly_wet_piece_takes_the_mean_river_of_the_whole_piece() {
        // BaldEagleDamBrk p02, HEC-RAS 7.0.2 step 2717: the pool is under the crest's high end.
        let [start, end] = [1430.208_f32, 1950.101];
        let elevations = [542.916_5_f32, 541.016_6];
        let slope = (elevations[1] - elevations[0]) / (end - start);
        let piece = CrestPiece {
            start,
            end,
            slope,
            intercept: elevations[0] - slope * start,
            elevations,
            coefficient: 1.0,
            breach: false,
            whole_river_mean: false,
        };
        let river = [542.979_5_f32, 542.601_26];
        let grade = (river[1] - river[0]) / (end - start);
        let intercept = river[0] - grade * start;
        let (q, _, _, ratio) = piece.submerged_discharge(grade, intercept, 542.791_9, 1.0, 1.0);
        assert!((ratio - 0.998_31).abs() < 1e-4, "{ratio}");
        // Native: -53.1 cfs. The wet part's mean river would give -252 cfs.
        assert!((q + 53.1).abs() < 4.0, "{q}");
    }

    #[test]
    fn reverse_flow_low_surface_is_the_river_mean_over_the_wet_union() {
        // Crest 10 ft falling to 0 ft over 100 ft; river rising from 3 ft to 4.5 ft.
        let elevations = [10.0_f32, 0.0];
        let piece = CrestPiece {
            start: 0.0,
            end: 100.0,
            slope: -0.1,
            intercept: 10.0,
            elevations,
            coefficient: 1.0,
            breach: false,
            whole_river_mean: false,
        };
        let [grade, intercept] = [0.015_f32, 3.0];
        // Tailwater 5 ft wets [50, 100]; the river wets [60.9, 100]: the union is [50, 100].
        let low = piece.union_river_mean(grade, intercept, 5.0, -1.0);
        assert!((low - 4.125).abs() < 1e-5, "{low}");
        // A tailwater over the whole crest makes the union the piece: the whole-piece mean.
        assert_eq!(piece.union_river_mean(grade, intercept, 11.0, -1.0), -1.0);
        // Both surfaces below the crest everywhere: the whole-piece mean.
        assert_eq!(piece.union_river_mean(0.0, -1.0, -1.0, -2.0), -2.0);
    }

    #[test]
    fn overlapping_reverse_union_is_floored_at_the_whole_piece_mean() {
        // Crest 10 ft falling to 0 ft over 100 ft; river falling from 5.2 ft to 4.8 ft, mean 5 ft.
        let piece = CrestPiece {
            start: 0.0,
            end: 100.0,
            slope: -0.1,
            intercept: 10.0,
            elevations: [10.0, 0.0],
            coefficient: 1.0,
            breach: false,
            whole_river_mean: false,
        };
        let [grade, intercept] = [-0.004_f32, 5.2];
        let whole = (intercept + (grade * 100.0 + intercept)) * 0.5;
        // Tailwater 5.01 ft wets [49.9, 100] and the river [50, 100]: the union mean (4.90 ft)
        // lies below the whole-piece mean, so the whole-piece mean is the lower surface.
        assert_eq!(piece.union_river_mean(grade, intercept, 5.01, whole), whole);
        // Just past the reverse switch the ratio is one, not the union's 0.96.
        let (reverse, ratio, _) = piece.submergence(grade, intercept, whole + 1e-4).unwrap();
        assert!(reverse);
        assert!(ratio > 0.9999, "{ratio}");
    }

    #[test]
    fn a_diversion_curve_has_one_segment_and_the_slope_of_the_next_interval() {
        let record = |station| Diversion {
            by_stage: true,
            station,
            curve: vec![[10.0, 0.0], [12.0, 100.0], [16.0, 500.0]],
        };
        let stations = [0.0, 50.0, 100.0];
        let bind = |station| DiversionCurve::bind(record(station), &stations);
        // A station on an attachment belongs to the segment that ends there; one between two
        // attachments to the later one, while there is one.
        assert_eq!(bind(50.0).unwrap().segment, 0);
        assert_eq!(bind(20.0).unwrap().segment, 1);
        assert_eq!(bind(80.0).unwrap().segment, 1);
        assert!(bind(101.0).is_none());

        let curve = bind(50.0).unwrap();
        assert_eq!(curve.flow(9.0), [0.0, 0.0]);
        // In the first interval the flow is its own and the slope the next interval's.
        assert_eq!(curve.flow(11.0), [50.0, 100.0]);
        assert_eq!(curve.flow(14.0), [300.0, 100.0]);
        // Above the last ordinate the last interval goes on.
        assert_eq!(curve.flow(17.0), [600.0, 100.0]);
    }

    #[test]
    fn a_6_6_reverse_flow_reads_the_river_mean_of_the_whole_piece() {
        // Crest 0 ft rising to 10 ft over 100 ft; river falling from 5.2 ft to 4.8 ft, mean 5 ft.
        let ratio = |whole_river_mean| {
            let piece = CrestPiece {
                start: 0.0,
                end: 100.0,
                slope: 0.1,
                intercept: 0.0,
                elevations: [0.0, 10.0],
                coefficient: 1.0,
                breach: false,
                whole_river_mean,
            };
            let (reverse, ratio, _) = piece.submergence(-0.004, 5.2, 5.05).unwrap();
            assert!(reverse);
            ratio
        };
        // The river's mean over the wet part, 5.1 ft, is above the pool: no head for a flow.
        assert_eq!(ratio(false), 1.0);
        assert!((ratio(true) - 2.475 / 2.525).abs() < 1e-5);
    }

    #[test]
    fn mesh_decay_exponent_raises_the_submergence_factor() {
        // Flat crest at 0 ft, headwater 10 ft, tailwater 9 ft: ratio 0.9, table factor 0.93.
        let flow = |tailwater, decay| {
            mesh_discharge_line(
                [0.0, 10.0],
                [0.0, 0.0],
                [0.0, 10.0],
                tailwater,
                1.0,
                None,
                decay,
            )
        };
        let (free, _, _) = flow(None, 3.0);
        let (one, _, ratio) = flow(Some(9.0), 1.0);
        let (three, _, _) = flow(Some(9.0), 3.0);
        assert!((ratio - 0.9).abs() < 1e-6, "{ratio}");
        assert!((one / free - 0.93).abs() < 1e-5, "{}", one / free);
        assert!(
            (three / free - 0.93_f32.powi(3)).abs() < 1e-5,
            "{}",
            three / free
        );
    }

    #[test]
    fn crest_spans_clip_or_take_whole_intervals() {
        let whole = [[0.0, 10.0], [100.0, 20.0]];
        assert_eq!(
            clip_span(whole, [-5.0, 25.0], false),
            Some([[0.0, 10.0], [25.0, 12.5]])
        );
        let split = [[[0.0, 10.0], [25.0, 12.5]], [[25.0, 12.5], [100.0, 20.0]]];
        assert_eq!(clip_span(split[0], [25.0, 100.0], true), None);
        assert_eq!(clip_span(split[1], [25.0, 100.0], true), Some(split[1]));
    }

    /// A plain weir into a storage area: crest 573 ft to 575 ft over 1,000 ft, river at 574 ft.
    fn pool_weir() -> LateralWeir {
        let crest = CutCrest {
            spans: vec![[[0.0, 573.0], [1000.0, 575.0]]],
            breach: 0..0,
        };
        let pieces = CrestPiece::between(&crest, [0.0, 1000.0], false, [1.0; 2], false);
        LateralWeir {
            pool_slot: 0,
            segments: vec![Segment {
                node: 0,
                start: 0.0,
                end: 1000.0,
                pieces,
                receiver_columns: None,
                pool_column: None,
                tailwater_columns: None,
            }],
            coefficient: 1.0,
            hager: None,
            half_stability: 1.0,
            stability: 2.0,
            submergence_exponent: 1.0,
            gravity: 32.174,
            gates: Vec::new(),
            culvert: None,
            blend_initial_flow: false,
            energy_reference: false,
            hecras_6_6: false,
            name: "weir".into(),
            schematic_node: 0,
            stations: vec![0.0, 1000.0],
            river_stations: vec!["2".into(), "1".into()],
            crest,
            split_crest: false,
            breach: None,
            diversion: None,
            minimum_crest: 573.0,
            receiver: Receiver::Pool { index: 0, row: 5 },
            per_segment_pool_balance: false,
            head_above_table: false,
        }
    }

    fn breach_record(text: &str) -> Record {
        crate::breach::read_records(text).unwrap()[0]
    }

    const BREACH: &str = "Breach Data\n       1\n\
        \x20      1     500      .5       T       F                             2.6       0       T       T               0\n\
        \x20    100     560              .1      .1       F       F       1\n\
        \x20    574      0.       2               T       F       F                       F       F\n\
        \x20      2\n       0       0       1       1\nHydrograph Data\n";

    #[test]
    fn a_breach_cuts_the_weir_and_reports_its_flow_and_area() {
        let mut weir = pool_weir();
        weir.bind_breach(&breach_record(BREACH)).unwrap();
        let z = [574.0_f32; 2];
        let mut run = BreachRun::default();
        run.advance(&weir, &z, 0.0, 60.0).unwrap();
        assert!(run.weir(&weir).breach.as_ref().unwrap().opening.is_none());
        for minute in 1..=10 {
            run.advance(&weir, &z, minute as f32 / 60.0, 60.0).unwrap();
        }
        assert_eq!(run.started_at(), Some(60.0));
        // Nine steps of 100 ft in 2 h: 7.5 ft wide, 7.5 ft down from the crest at 574 ft.
        let open = run.weir(&weir);
        let opening = open.breach.as_ref().unwrap().opening.unwrap();
        assert!((opening.width - 7.5).abs() < 1e-4 && (opening.bottom - 566.5).abs() < 1e-3);
        assert_eq!(open.minimum_crest, opening.bottom);
        assert_eq!(
            open.segments[0].pieces.iter().filter(|p| p.breach).count(),
            3
        );

        let hw = Headwater {
            surface: z,
            energy: z,
            stations: [0.0, 1000.0],
            slope: 0.0,
            intercept: 574.0,
        };
        let (closed_flow, ..) = weir.segment_discharge(&weir.segments[0], &hw, 0.0);
        let (flow, _, weighted) = open.segment_discharge(&open.segments[0], &hw, 0.0);
        let mut series = <[LateralWeirSeries; 3]>::default();
        let spill = open.spill(flow, flow, weighted, 560.0, Submergence::default());
        let on = [true, false, false];
        open.record(&mut series, on, &z, &z, &[0.0; 2], spill, 0.0)
            .unwrap();
        let columns = series[0].breach.len();
        let [hw, tw, .., breach_flow, velocity, area] = series[0].breach[..] else {
            panic!("{columns} breach columns");
        };
        assert_eq!([hw, tw], [574.0, 560.0]);
        // Bottom 7.5 ft wide plus two sides of 0.75 ft, 7.5 ft deep.
        assert!((area - (7.5 + 0.75) * 7.5).abs() < 0.01, "{area}");
        assert_eq!(velocity, breach_flow / area);
        let bottom = 2.6 * 7.5 * 7.5_f32.powf(1.5);
        assert!(
            breach_flow > bottom && breach_flow < 1.1 * bottom,
            "{breach_flow}"
        );
        assert!((flow - closed_flow - breach_flow).abs() < 0.1);

        // Before the breach only the stages are known.
        weir.record(&mut series, on, &z, &z, &[0.0; 2], spill, 0.0)
            .unwrap();
        assert!(
            series[0].breach[columns + 2..]
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn breaches_outside_the_lateral_form_are_refused() {
        let refused = |weir: &mut LateralWeir, record: &str| {
            weir.bind_breach(&breach_record(record))
                .unwrap_err()
                .feature
        };
        for record in [
            // The record of a 2D receiver, a pipe, a breach past the end of the crest and one
            // above it.
            BREACH.replace("T               0\n", "T       2       0\n"),
            BREACH
                .replace("F       F       1\n", "T       F       1\n")
                .replace("       2               T", "       2     570       T"),
            BREACH.replace("     500 ", "     980 "),
            BREACH.replace("     560 ", "     575 "),
        ] {
            assert_ne!(record, BREACH);
            assert_eq!(refused(&mut pool_weir(), &record), "plan.breach");
        }
        let mut twice = pool_weir();
        twice.bind_breach(&breach_record(BREACH)).unwrap();
        assert_eq!(refused(&mut twice, BREACH), "plan.breach");
        let mut outlet = pool_weir();
        outlet.receiver = Receiver::Outlet;
        assert_eq!(refused(&mut outlet, BREACH), "plan.breach");
    }

    #[test]
    fn switches_accept_only_zero_and_one() {
        let parse = |value: &str| parse_switch("NAME", Some(OsStr::new(value)));
        assert_eq!(parse_switch("NAME", None), Ok(false));
        assert_eq!(
            [parse(""), parse("0"), parse("1")],
            [Ok(false), Ok(false), Ok(true)]
        );
        assert!(parse("true").unwrap_err().contains("NAME"));
        assert_eq!(LateralWeirSwitches::default().enabled().count(), 0);
    }
}
