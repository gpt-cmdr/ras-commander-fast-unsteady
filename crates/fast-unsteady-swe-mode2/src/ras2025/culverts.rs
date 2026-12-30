//! Culvert barrels between two cells of the mesh.
//!
//! A barrel carries a flow that depends on the two stages alone. Loading makes a table of it, as
//! HEC-RAS 2025 does: the headwater that each of a rising row of flows needs over each of an even
//! row of tailwaters, the greater of inlet control (the FHWA equations) and outlet control (a water
//! surface profile through the barrel). A run reads the flow back from the table, linear between
//! its entries. With both ends under water the flow has a closed form and needs no table.
//!
//! What leaves the cell at one end enters the cell at the other: [`Culverts`] holds one flow per
//! barrel, and both cells take that number, once with each sign, in the order of the barrels.
//!
//! The rules were worked out from saved results of HEC-RAS 2025 for made-up barrels, and
//! `docs/ras2025-explicit.md` says how close they come. The tables are made on the host with
//! additions, multiplications, divisions and square roots only, so a CUDA device, which gets the
//! finished tables, gives the bits of the CPU.

use super::load::{Reader, bad, span};
use super::par::each;
use super::problem::Constants;
use crate::kernels::cbrt_det;
use crate::quarantine::Mode2Error;

/// Cross-section of a barrel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Box,
    Circle,
}

impl Shape {
    fn named(name: &str) -> Option<Self> {
        match name {
            "Box" => Some(Self::Box),
            "Circle" => Some(Self::Circle),
            _ => None,
        }
    }
}

/// `x^m` of the unsubmerged inlet equation, for the exponents of [`Opening::ALL`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Power {
    ThreeQuarters,
    One,
    ThreeHalves,
    Two,
    FiveHalves,
}

impl Power {
    fn of(self, x: f64) -> f64 {
        let root = x.sqrt();
        match self {
            Self::ThreeQuarters => root * root.sqrt(),
            Self::One => x,
            Self::ThreeHalves => x * root,
            Self::Two => x * x,
            Self::FiveHalves => x * x * root,
        }
    }
}

/// Coefficients of the inlet control equations for a chart and scale of FHWA HDS-5.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    /// `chart:scale`, as the file has it.
    pub code: &'static str,
    k: f64,
    m: Power,
    c: f64,
    y: f64,
}

const fn opening(code: &'static str, k: f64, m: Power, c: f64, y: f64) -> Opening {
    Opening { code, k, m, c, y }
}

impl Opening {
    /// The openings whose coefficients were found to be those of HEC-RAS 2025. It takes any code it
    /// does not know for `1:1` without a word; here such a code is refused.
    pub const ALL: [Self; 10] = [
        opening("1:1", 0.0098, Power::Two, 0.0398, 0.67),
        opening("1:2", 0.0018, Power::Two, 0.0292, 0.74),
        opening("1:3", 0.0045, Power::Two, 0.0317, 0.69),
        opening("2:1", 0.0078, Power::Two, 0.0379, 0.69),
        opening("2:3", 0.0340, Power::ThreeHalves, 0.0553, 0.54),
        opening("3:1", 0.0018, Power::FiveHalves, 0.0300, 0.74),
        opening("3:2", 0.0018, Power::FiveHalves, 0.0243, 0.83),
        opening("8:1", 0.026, Power::One, 0.0347, 0.81),
        opening("8:2", 0.061, Power::ThreeQuarters, 0.0400, 0.80),
        opening("8:3", 0.061, Power::ThreeQuarters, 0.0423, 0.82),
    ];

    pub fn named(code: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|o| o.code == code)
    }
}

/// One end of a barrel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct End {
    /// The cell the end lies in.
    pub cell: u32,
    pub invert: f64,
    /// Loss coefficients where water enters or leaves here.
    pub k_in: f64,
    pub k_out: f64,
    pub opening: Opening,
}

/// Roughness of the bottom of a barrel, up to a depth measured from its unblocked bottom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bottom {
    pub n: f64,
    pub depth: f64,
}

/// A culvert barrel as the file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Barrel {
    pub name: String,
    pub shape: Shape,
    pub rise: f64,
    /// Width of a box; a circle has its rise for a diameter.
    pub span: f64,
    pub n: f64,
    pub bottom: Option<Bottom>,
    /// Depth filled in from the bottom.
    pub blocked: f64,
    /// Along the barrel's line.
    pub length: f64,
    /// Unit vector from the first point of the line to the last.
    pub along: [f64; 2],
    /// Where the line starts and where it ends.
    pub ends: [End; 2],
}

impl Barrel {
    /// Fails unless the barrel can be solved, with a reason that does not name it.
    fn check(&self, cells: usize) -> Result<(), String> {
        let sizes = [self.rise, self.span, self.n, self.length];
        if !sizes.iter().all(|x| *x > 0.0 && x.is_finite()) {
            return Err(format!(
                "its rise, span, Manning n and length are {sizes:?}; each has to be over zero"
            ));
        }
        if !(self.blocked >= 0.0 && self.blocked < self.rise) {
            return Err(format!(
                "{} of its rise of {} is blocked",
                self.blocked, self.rise
            ));
        }
        for end in &self.ends {
            if end.cell as usize >= cells {
                return Err(format!("cell {} is out of range", end.cell));
            }
            let losses = [end.k_in, end.k_out];
            if !end.invert.is_finite() || !losses.iter().all(|k| (0.0..=1.0).contains(k)) {
                return Err(format!(
                    "an end has invert {} and loss coefficients {losses:?}, which have to be from \
                     0 to 1",
                    end.invert
                ));
            }
        }
        if self.ends[0].cell == self.ends[1].cell {
            return Err(format!("both its ends lie in cell {}", self.ends[0].cell));
        }
        let [x, y] = self.along;
        if !((x * x + y * y - 1.0).abs() < 1e-9) {
            return Err("its line ends where it starts".into());
        }
        let drop = self.ends[0].invert - self.ends[1].invert;
        if !(drop.abs() < self.length) {
            return Err(format!(
                "it falls {drop} over a length of {}: steeper than its own line",
                self.length
            ));
        }
        // Over these HEC-RAS 2025 gives a flow that is not a number, or does not run at all.
        if self.shape == Shape::Circle
            && TALLEST_CRITICAL * (self.rise - self.blocked) <= self.blocked
        {
            return Err(format!(
                "{} of a circle of {} is blocked; more than about 0.48 of it is not modelled",
                self.blocked, self.rise
            ));
        }
        // For some blocked depths, 0.2 of a rise of 1 among them, HEC-RAS 2025 loses outlet control to
        // rounding and gives up to twice the flow. None was found among depths exact in binary.
        let exact = |x: f64| (x * 1024.0).fract() == 0.0;
        if self.blocked > 0.0 && !(exact(self.blocked) && exact(self.rise)) {
            return Err(format!(
                "{} of its rise of {} is blocked; only depths that are whole 1024ths of a foot, \
                 like 0.25, are modelled",
                self.blocked, self.rise
            ));
        }
        if self.shape == Shape::Circle && self.blocked > 0.0 && self.bottom.is_none() {
            return Err(
                "it is a blocked circle without a Manning n for its bottom, which \
                        HEC-RAS 2025 does not run either"
                    .into(),
            );
        }
        if let Some(bottom) = self.bottom {
            if !(bottom.n > 0.0 && bottom.n.is_finite() && bottom.depth.is_finite()) {
                return Err(format!(
                    "its bottom has Manning n {} up to a depth of {}",
                    bottom.n, bottom.depth
                ));
            }
            if bottom.depth < self.blocked {
                return Err(format!(
                    "its bottom Manning n ends at a depth of {}, under the {} that is blocked",
                    bottom.depth, self.blocked
                ));
            }
            if !(Section::new(self).least_mixed() > 0.0) {
                return Err(format!(
                    "its bottom Manning n of {} is smoother than its n of {} and reaches over the \
                     bed; HEC-RAS 2025 has no roughness for its shallow flows",
                    bottom.n, self.n
                ));
            }
        }
        Ok(())
    }
}

/// Fails unless every barrel fits the mesh and can be solved.
pub(super) fn check(barrels: &[Barrel], cells: usize) -> Result<(), Mode2Error> {
    for b in barrels {
        b.check(cells)
            .map_err(|e| bad(format!("culvert barrel {:?}: {e}", b.name)))?;
    }
    Ok(())
}

const GRAVITY: f64 = Constants::US.gravity;
const MANNING: f64 = Constants::US.manning;
/// The highest depth of a circle that critical flow is looked for at, over the open height.
const TALLEST_CRITICAL: f64 = 0.93665;
/// Tailwaters of the table over the open height.
const ROW: f64 = 0.1;
/// Flows of the table over the full area: 12 ft/s at this place, each 1.25 times the one before.
const TWELVE: i32 = 18;
/// Flows of the table, with the zero it starts at. The last is over 1600 ft/s.
pub(super) const COLUMNS: usize = 42;
/// A smaller fall (ft) from the headwater to the tailwater drives no flow.
const LEAST_FALL: f64 = 1e-4;
/// Above this full velocity (ft/s) the table's headwaters come from the barrel turned round.
const TURNED: f64 = 17.0;

/// `acos` for `-1..=1` from additions, multiplications, divisions and square roots alone, with the
/// coefficients of fdlibm: the library's own differs between machines.
fn acos(x: f64) -> f64 {
    const PS: [f64; 6] = [
        0.166_666_666_666_666_66,
        -0.325_565_818_622_400_9,
        0.201_212_532_134_862_93,
        -0.040_055_534_500_679_41,
        0.000_791_534_994_289_814_5,
        3.479_331_075_960_212e-5,
    ];
    const QS: [f64; 4] = [
        -2.403_394_911_734_414,
        2.020_945_760_233_505_7,
        -0.688_283_971_605_453_3,
        0.077_038_150_555_901_94,
    ];
    let ratio = |z: f64| {
        let p = PS.iter().rev().fold(0.0, |s, c| c + z * s) * z;
        p / (1.0 + z * QS.iter().rev().fold(0.0, |s, c| c + z * s))
    };
    let half = std::f64::consts::FRAC_PI_2;
    if x.abs() <= 0.5 {
        half - (x + x * ratio(x * x))
    } else {
        let z = 0.5 * (1.0 - x.abs());
        let s = z.sqrt();
        let near = 2.0 * (s + s * ratio(z));
        if x > 0.0 { near } else { 2.0 * half - near }
    }
}

fn three_halves(x: f64) -> f64 {
    x * x.sqrt()
}

/// `x^(2/3)` for `x > 0`.
fn two_thirds(x: f64) -> f64 {
    cbrt_det(x * x)
}

/// Area, wetted perimeter and top width.
#[derive(Debug, Clone, Copy)]
struct Wetted {
    area: f64,
    perimeter: f64,
    top: f64,
}

/// The open part of a barrel's cross-section. Depths are over the blocked bed.
#[derive(Debug, Clone)]
struct Section {
    shape: Shape,
    rise: f64,
    span: f64,
    blocked: f64,
    /// Open height.
    height: f64,
    /// The circle under the bed, and the width of the bed.
    under: Wetted,
    full: Wetted,
    /// Manning n to the power 3/2, plain when there is no other for the bottom.
    n: f64,
    n_power: f64,
    /// `(n^(3/2), perimeter)` of the bottom. The perimeter is not held under the wetted one:
    /// HEC-RAS 2025 does not either.
    bottom: Option<(f64, f64)>,
    /// The deepest that normal depth is looked for.
    ceiling: f64,
}

impl Section {
    fn new(b: &Barrel) -> Self {
        let mut s = Self {
            shape: b.shape,
            rise: b.rise,
            span: b.span,
            blocked: b.blocked,
            height: b.rise - b.blocked,
            under: Wetted {
                area: 0.0,
                perimeter: 0.0,
                top: b.span,
            },
            full: Wetted {
                area: 0.0,
                perimeter: 0.0,
                top: 0.0,
            },
            n: b.n,
            n_power: three_halves(b.n),
            bottom: None,
            ceiling: 0.0,
        };
        match b.shape {
            Shape::Box => {
                s.full.area = s.height * s.span;
                s.full.perimeter = 2.0 * (s.height + s.span);
            }
            Shape::Circle => {
                s.under = s.circle(s.blocked);
                let around = std::f64::consts::PI * b.rise;
                s.full.area = around * b.rise / 4.0 - s.under.area;
                s.full.perimeter = around - s.under.perimeter + s.under.top;
            }
        }
        if let Some(bottom) = b.bottom.filter(|x| x.n != b.n && x.depth > 0.0) {
            let over = bottom.depth - b.blocked;
            let perimeter = if over >= s.height {
                s.full.perimeter
            } else if over <= 0.0 {
                s.under.top
            } else {
                s.at(over).perimeter
            };
            s.bottom = Some((three_halves(bottom.n), perimeter));
        }
        s.ceiling = match b.shape {
            Shape::Box => b.rise - 2.0 * b.blocked - 0.01,
            Shape::Circle if b.blocked <= 0.0 => 0.938 * s.height,
            Shape::Circle => {
                // The depth that carries most, to a hundredth of the open height.
                let mut best = (f64::INFINITY, 0.0);
                for i in 1..100 {
                    let y = 0.01 * f64::from(i) * s.height;
                    let slope = s.friction(y, 1.0);
                    if slope < best.0 {
                        best = (slope, y);
                    }
                }
                best.1
            }
        };
        s
    }

    /// The circle up to a depth over its bottom.
    fn circle(&self, y: f64) -> Wetted {
        if y <= 0.0 {
            return Wetted {
                area: 0.0,
                perimeter: 0.0,
                top: 0.0,
            };
        }
        let d = self.rise;
        let c = 1.0 - 2.0 * y / d;
        let s = (1.0 - c * c).max(0.0).sqrt();
        let half = acos(c.max(-1.0));
        Wetted {
            area: d * d / 4.0 * (half - s * c),
            perimeter: d * half,
            top: d * s,
        }
    }

    fn at(&self, y: f64) -> Wetted {
        if y >= self.height {
            return self.full;
        }
        match self.shape {
            Shape::Box => Wetted {
                area: self.span * y,
                perimeter: self.span + 2.0 * y,
                top: self.span,
            },
            Shape::Circle => {
                let w = self.circle(y + self.blocked);
                Wetted {
                    area: w.area - self.under.area,
                    perimeter: w.perimeter - self.under.perimeter + self.under.top,
                    top: w.top,
                }
            }
        }
    }

    /// The sum under the power 2/3 of the mixed roughness.
    fn mixed(&self, (power, wetted): (f64, f64), perimeter: f64) -> f64 {
        (wetted * power + (perimeter - wetted) * self.n_power) / perimeter
    }

    /// The least of [`Section::mixed`], at the shallowest flow.
    fn least_mixed(&self) -> f64 {
        let bed = self.under.top;
        self.bottom.map_or(1.0, |b| {
            self.mixed(b, bed).min(self.mixed(b, self.full.perimeter))
        })
    }

    /// Manning n of a wetted perimeter (Horton).
    fn roughness(&self, perimeter: f64) -> f64 {
        self.bottom
            .map_or(self.n, |b| two_thirds(self.mixed(b, perimeter)))
    }

    /// Friction slope of a flow.
    fn friction(&self, y: f64, q: f64) -> f64 {
        let w = self.at(y);
        let r = w.area / w.perimeter;
        let root = q * self.roughness(w.perimeter) / (MANNING * w.area * two_thirds(r));
        root * root
    }

    /// Velocity head of a flow, `(1 + loss)` times.
    fn head(&self, y: f64, q: f64, loss: f64) -> f64 {
        let a = self.at(y).area;
        (1.0 + loss) * q * q / (2.0 * GRAVITY * a * a)
    }

    fn energy(&self, y: f64, q: f64) -> f64 {
        y + self.head(y, q, 0.0)
    }

    /// Critical depth. A circle whose flow is critical over [`TALLEST_CRITICAL`] runs full.
    fn critical(&self, q: f64) -> f64 {
        let faster = |w: Wetted| q * q * w.top >= GRAVITY * w.area * w.area * w.area;
        if self.shape == Shape::Circle {
            let mut w = self.circle(TALLEST_CRITICAL * self.height);
            w.area -= self.under.area;
            if w.area <= 0.0 || faster(w) {
                return self.height;
            }
        }
        let (mut low, mut high) = (0.0, self.height);
        for _ in 0..60 {
            let y = 0.5 * (low + high);
            let w = self.at(y);
            if w.top > 0.0 && faster(w) {
                low = y;
            } else {
                high = y;
            }
        }
        0.5 * (low + high)
    }

    /// Normal depth, to the hundredth HEC-RAS 2025 looks for; infinite when there is none.
    fn normal(&self, q: f64, slope: f64) -> f64 {
        let (mut low, mut high) = (0.0, self.ceiling);
        if slope <= 0.0 || high <= 0.0 || self.friction(high, q) > slope {
            return f64::INFINITY;
        }
        while high - low > 0.01 {
            let y = 0.5 * (low + high);
            if self.friction(y, q) > slope {
                low = y;
            } else {
                high = y;
            }
        }
        0.5 * (low + high)
    }
}

/// A barrel with water going one way through it.
#[derive(Debug, Clone)]
struct Way<'a> {
    section: &'a Section,
    length: f64,
    /// The invert water enters at less the one it leaves at.
    drop: f64,
    k_in: f64,
    k_out: f64,
    opening: Opening,
}

/// One flow through a [`Way`], with what does not depend on the tailwater.
struct Through {
    q: f64,
    critical: f64,
    normal: f64,
    /// Headwater of inlet control.
    inlet: f64,
}

impl Way<'_> {
    /// Slope of the bed over its horizontal length.
    fn slope(&self) -> f64 {
        self.drop / (self.length * self.length - self.drop * self.drop).sqrt()
    }

    fn through(&self, q: f64) -> Through {
        let slope = self.slope();
        let critical = self.section.critical(q);
        Through {
            q,
            critical,
            normal: self.section.normal(q, slope),
            inlet: self.inlet(q, slope, critical),
        }
    }

    /// Headwater of inlet control: unsubmerged, submerged, or in proportion between the two.
    fn inlet(&self, q: f64, slope: f64, critical: f64) -> f64 {
        let (s, o, d) = (self.section, &self.opening, self.section.height);
        let x = q / (s.full.area * d.sqrt());
        let submerged = d * (o.c * x * x + o.y - 0.5 * slope);
        let open = d * (s.energy(critical, q) / d + o.k * o.m.of(x) - 0.5 * slope);
        if x <= 3.5 {
            open
        } else if x >= 4.0 {
            submerged
        } else {
            open + (submerged - open) * (x - 3.5) / 0.5
        }
    }

    /// Depth at the end the water leaves by: its energy less the exit loss is the tailwater's.
    fn exit(&self, t: &Through, tailwater: f64) -> f64 {
        if tailwater <= t.critical {
            return t.critical;
        }
        let over = |y: f64| y + self.section.head(y, t.q, -self.k_out) - tailwater;
        // That energy is least at the critical depth of the head that is left.
        let low = if self.k_out < 1.0 {
            self.section.critical(t.q * (1.0 - self.k_out).sqrt())
        } else {
            t.critical
        };
        let (mut low, mut high) = (low.max(t.critical), tailwater);
        if over(low) >= 0.0 {
            return t.critical;
        }
        for _ in 0..50 {
            let y = 0.5 * (low + high);
            if over(y) < 0.0 {
                low = y;
            } else {
                high = y;
            }
        }
        high
    }

    /// Hydraulic grade over the invert where the water enters, from a depth where it leaves.
    fn profile(&self, t: &Through, from: f64) -> f64 {
        let (s, q, slope) = (self.section, t.q, self.slope());
        let (d, length) = (s.height, self.length);
        let (critical, normal) = (t.critical, t.normal);
        let full = s.friction(d, q);
        let step = (d / 400.0).max(0.02);
        let (mut x, mut y) = (0.0, from);
        if y >= d {
            // Under pressure up to where the grade meets the crown.
            let along = self.drop / length;
            if full >= along {
                return y + (full - along) * length;
            }
            let open = (y - d) / (along - full);
            if open >= length {
                return y - (along - full) * length;
            }
            x = open;
            if normal == f64::INFINITY {
                return d;
            }
            let z = (d - step).min(s.ceiling);
            let limit = normal.max(critical);
            if z <= limit {
                return limit;
            }
            let friction = 0.5 * (full + s.friction(z, q));
            let dx = (s.energy(z, q) - s.energy(d, q)) / (friction - slope);
            if x + dx >= length {
                return d + (z - d) * (length - x) / dx;
            }
            x += dx;
            y = z;
        }
        let rising = y < normal;
        if normal <= critical && y <= critical * (1.0 + 1e-12) {
            return critical;
        }
        let limit = if rising { normal } else { normal.max(critical) };
        loop {
            let z = if rising { y + step } else { y - step };
            if rising && z >= d {
                return d + (full - slope) * (length - x);
            }
            if (rising && z >= limit) || (!rising && z <= limit) {
                return limit;
            }
            let friction = 0.5 * (s.friction(y, q) + s.friction(z, q));
            let dx = (s.energy(z, q) - s.energy(y, q)) / (friction - slope);
            // Also when it is not a number.
            if !(dx > 0.0) {
                return critical;
            }
            if x + dx >= length {
                return y + (z - y) * (length - x) / dx;
            }
            x += dx;
            y = z;
        }
    }

    /// Headwater of a depth where the water leaves: outlet control, or inlet control when higher.
    fn headwater(&self, t: &Through, exit: f64) -> f64 {
        let y = self.profile(t, exit);
        let d = self.section.height;
        (y + self.section.head(y.min(d), t.q, self.k_in)).max(t.inlet)
    }
}

/// Flow of a barrel one way, by the headwater and the tailwater over the inverts of the ends the
/// water enters and leaves by.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Table {
    /// Height of the tailwater rows.
    pub row: f64,
    pub rows: usize,
    pub q: Vec<f64>,
    /// By row and then by flow.
    pub headwater: Vec<f64>,
    pub velocity: Vec<f64>,
    pub closed: Closed,
}

/// Flow of a barrel with both ends under water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Closed {
    /// From these depths on.
    pub headwater: f64,
    pub tailwater: f64,
    pub drop: f64,
    /// Head lost over the square of the flow.
    pub loss: f64,
    pub area: f64,
    /// Inlet control: the flow is at most `cap * sqrt(((hw + lift) / height - y) / c)`.
    pub cap: f64,
    pub lift: f64,
    pub height: f64,
    pub y: f64,
    pub c: f64,
}

/// A flow, its velocity in the barrel, and how it changes with the two stages: `up` more for a
/// higher headwater and `down` less for a higher tailwater.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct Flow {
    pub q: f64,
    pub v: f64,
    pub up: f64,
    pub down: f64,
}

impl Table {
    fn new(b: &Barrel, section: &Section, reverse: bool) -> Self {
        let [start, end] = &b.ends;
        let (from, to) = if reverse { (end, start) } else { (start, end) };
        let way = |from: &End, to: &End, own: &End| Way {
            section,
            length: b.length,
            drop: from.invert - to.invert,
            k_in: own.k_in,
            k_out: own.k_out,
            opening: own.opening,
        };
        let forth = way(from, to, from);
        // The losses and the opening of a barrel turned round are those of the line's last end,
        // whichever way the water goes.
        let back = way(to, from, end);
        let (d, drop) = (section.height, forth.drop);
        let area = section.full.area;
        let slope = forth.slope();
        let closed = Closed {
            headwater: d + (-drop).max(0.0),
            tailwater: d + drop.max(0.0),
            drop,
            loss: (forth.k_out + forth.k_in) / (2.0 * GRAVITY * area * area)
                + section.friction(d, 1.0) * b.length,
            area,
            cap: area * d.sqrt(),
            lift: drop.max(0.0),
            height: d,
            y: forth.opening.y - 0.5 * slope,
            c: forth.opening.c,
        };
        let row = ROW * d;
        let rows = (closed.tailwater / row) as usize + 3;
        let mut q = vec![0.0; COLUMNS];
        let mut full = 12.0;
        for _ in 0..TWELVE {
            full /= 1.25;
        }
        let mut headwater = vec![0.0; rows * COLUMNS];
        let mut velocity = headwater.clone();
        for j in 0..rows {
            headwater[j * COLUMNS] = (j as f64 * row - drop).max(0.0);
        }
        for (k, q) in q.iter_mut().enumerate().skip(1) {
            *q = area * full;
            let own = forth.through(*q);
            let turned = (full > TURNED).then(|| back.through(*q));
            full *= 1.25;
            // Low tailwaters all leave the critical depth.
            let mut last: Option<(f64, f64)> = None;
            for j in 0..rows {
                let at = j * COLUMNS + k;
                let tailwater = j as f64 * row;
                let exit = forth.exit(&own, tailwater);
                velocity[at] = *q / section.at(exit).area;
                let (way, t, tailwater, less) = match &turned {
                    None => (&forth, &own, tailwater, 0.0),
                    Some(t) => (&back, t, tailwater - drop, drop),
                };
                let exit = way.exit(t, tailwater);
                let hw = match last {
                    Some((same, hw)) if same == exit => hw,
                    _ => way.headwater(t, exit) - less,
                };
                last = Some((exit, hw));
                headwater[at] = hw;
            }
        }
        Self {
            row,
            rows,
            q,
            headwater,
            velocity,
            closed,
        }
    }

    /// The flow at a headwater and a tailwater, from zero up.
    fn flow(&self, headwater: f64, tailwater: f64) -> Flow {
        let c = &self.closed;
        if headwater - (tailwater - c.drop) < LEAST_FALL {
            return Flow::default();
        }
        if headwater >= c.headwater && tailwater >= c.tailwater {
            return c.flow(headwater, tailwater);
        }
        let place = tailwater.max(0.0) / self.row;
        let j = (place as usize).min(self.rows - 2);
        let w = place - j as f64;
        let at = |k: usize| {
            let low = j * COLUMNS + k;
            let high = low + COLUMNS;
            let hw = self.headwater[high] - self.headwater[low];
            let v = self.velocity[high] - self.velocity[low];
            (
                self.headwater[low] + w * hw,
                self.velocity[low] + w * v,
                hw / self.row,
            )
        };
        let mut low = at(0);
        if headwater <= low.0 {
            return Flow::default();
        }
        for k in 1..COLUMNS {
            let high = at(k);
            if high.0 >= headwater {
                let up = (self.q[k] - self.q[k - 1]) / (high.0 - low.0);
                let over = headwater - low.0;
                return Flow {
                    q: self.q[k - 1] + over * up,
                    v: low.1 + over / (high.0 - low.0) * (high.1 - low.1),
                    up,
                    down: up * high.2,
                };
            }
            low = high;
        }
        Flow {
            q: self.q[COLUMNS - 1],
            v: low.1,
            up: 0.0,
            down: 0.0,
        }
    }
}

impl Closed {
    /// The fields in their order, which `ras2025_lts.cu` reads them by.
    pub fn numbers(&self) -> [f64; 10] {
        [
            self.headwater,
            self.tailwater,
            self.drop,
            self.loss,
            self.area,
            self.cap,
            self.lift,
            self.height,
            self.y,
            self.c,
        ]
    }

    fn flow(&self, headwater: f64, tailwater: f64) -> Flow {
        let fall = (headwater - (tailwater - self.drop)).max(0.0);
        let mut q = (fall / self.loss).sqrt();
        let mut up = 0.5 / (self.loss * q);
        let mut down = up;
        let room = ((headwater + self.lift) / self.height - self.y) / self.c;
        if room > 0.0 {
            let most = self.cap * room.sqrt();
            if most < q {
                q = most;
                up = 0.5 * most / (room * self.c * self.height);
                down = 0.0;
            }
        }
        Flow {
            q,
            v: q / self.area,
            up,
            down,
        }
    }
}

/// The two tables of a barrel and where it lies.
#[derive(Debug, Clone)]
pub(super) struct Laid {
    pub cell: [u32; 2],
    pub invert: [f64; 2],
    pub along: [f64; 2],
    /// Water that enters where the line starts, and where it ends.
    pub table: [Table; 2],
}

impl Laid {
    fn new(b: &Barrel) -> Self {
        let section = Section::new(b);
        Self {
            cell: b.ends.map(|e| e.cell),
            invert: b.ends.map(|e| e.invert),
            along: b.along,
            table: [false, true].map(|reverse| Table::new(b, &section, reverse)),
        }
    }

    /// The flow at two stages, against the line when under zero. Each cell adds the head of its
    /// velocity along the line, which a velocity against the line has not, whichever end it is at.
    /// The water goes from the higher of these energies to the lower, driven by the energy where it
    /// enters and held by the stage alone where it leaves.
    fn flow(&self, stage: [f64; 2], velocity: [[f64; 2]; 2]) -> Flow {
        let depth = [stage[0] - self.invert[0], stage[1] - self.invert[1]];
        let head = |[x, y]: [f64; 2]| {
            let v = (x * self.along[0] + y * self.along[1]).max(0.0);
            v * v / (2.0 * GRAVITY)
        };
        let over = velocity.map(head);
        let energy = [depth[0] + over[0], depth[1] + over[1]];
        if energy[0] >= energy[1] - (self.invert[0] - self.invert[1]) {
            self.table[0].flow(energy[0], depth[1])
        } else {
            let f = self.table[1].flow(energy[1], depth[0]);
            Flow {
                q: -f.q,
                v: -f.v,
                ..f
            }
        }
    }
}

/// The state of the cells as the barrels see it.
#[derive(Clone, Copy)]
pub(super) struct Cells<'a> {
    pub eta: &'a [f64],
    pub surf: &'a [f64],
    pub vx: &'a [f64],
    pub vy: &'a [f64],
}

/// The barrels of a run and the flow each carries.
///
/// The flow and its velocity follow the table with a lag. Those along the line move from what they
/// were towards the table's by one part in `1 + dt * (dQ/dV of both cells)`: over the whole global
/// step where it starts, and over half the finest step of the plan's levels in the middle of every
/// local step, once the face velocities have moved. Those against the line are the table's at the same moments.
#[derive(Debug, Clone, Default)]
pub(super) struct Culverts {
    pub laid: Vec<Laid>,
    /// Flow, and the velocity in the barrel, under zero against the line.
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    before: [Vec<f64>; 2],
    pub level: Vec<u8>,
    /// Barrels of each level, rising.
    lists: Vec<Vec<u32>>,
    /// The barrels at each cell, rising, with `+1` where a flow along the line leaves the cell.
    ptr: Vec<u32>,
    at: Vec<(u32, f64)>,
    /// Barrels between two cells without a time limit, which this global step leaves alone.
    idle: Vec<bool>,
    /// No velocity has been fitted to a cell since the start.
    still: bool,
}

impl Culverts {
    pub fn new(barrels: &[Barrel], cells: usize) -> Self {
        use rayon::prelude::*;
        if barrels.is_empty() {
            return Self::default();
        }
        // Each table is made from its own barrel alone, so any order gives the same tables.
        let laid: Vec<Laid> = barrels.par_iter().map(Laid::new).collect();
        let mut ends: Vec<(u32, u32, f64)> = Vec::new();
        for (i, b) in laid.iter().enumerate() {
            ends.push((b.cell[0], i as u32, 1.0));
            ends.push((b.cell[1], i as u32, -1.0));
        }
        ends.sort_by_key(|&(c, i, _)| (c, i));
        let mut ptr = vec![0u32; cells + 1];
        for &(c, ..) in &ends {
            ptr[c as usize + 1] += 1;
        }
        for c in 0..cells {
            ptr[c + 1] += ptr[c];
        }
        Self {
            q: vec![0.0; laid.len()],
            v: vec![0.0; laid.len()],
            before: [vec![0.0; laid.len()], vec![0.0; laid.len()]],
            level: vec![0; laid.len()],
            lists: vec![Vec::new(); 5],
            ptr,
            at: ends.into_iter().map(|(_, i, sign)| (i, sign)).collect(),
            idle: vec![false; laid.len()],
            still: true,
            laid,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.laid.is_empty()
    }

    /// Both cells of every barrel.
    pub fn cells(&self) -> impl Iterator<Item = u32> + '_ {
        self.laid.iter().flat_map(|b| b.cell)
    }

    /// Flat lists for a device: `(ptr, barrel, sign)` by cell.
    pub fn by_cell(&self) -> (&[u32], Vec<u32>, Vec<f64>) {
        let (at, sign) = self.at.iter().copied().unzip();
        (&self.ptr, at, sign)
    }

    /// Back to rest, before the first global step of a warm-up or of a run.
    pub fn rest(&mut self) {
        self.q.fill(0.0);
        self.v.fill(0.0);
        self.still = true;
    }

    /// Keeps the flows a global step starts from.
    pub fn keep(&mut self) {
        self.before[0].copy_from_slice(&self.q);
        self.before[1].copy_from_slice(&self.v);
    }

    /// Back to the kept flows, for the same global step with finer levels.
    pub fn put_back(&mut self) {
        self.q.copy_from_slice(&self.before[0]);
        self.v.copy_from_slice(&self.before[1]);
    }

    /// After a refused global step, which a shorter one follows. The cells go back to where it
    /// started and the barrels do not: like HEC-RAS 2025, they go on from the flows the refused
    /// step left. Only a flow that is not a number goes back.
    pub fn after_refusal(&mut self) {
        for i in 0..self.laid.len() {
            if !(self.q[i].is_finite() && self.v[i].is_finite()) {
                (self.q[i], self.v[i]) = (self.before[0][i], self.before[1][i]);
            }
        }
    }

    /// What leaves a cell through its barrels, less what enters.
    #[inline(always)]
    pub fn net(&self, c: usize) -> f64 {
        self.sum(c, false, |q| q)
    }

    /// What leaves a cell through the barrels that take water from it, as the time limits count it:
    /// a barrel left alone in the last global step may take part in the next.
    #[inline(always)]
    pub fn leaving(&self, c: usize) -> f64 {
        self.sum(c, true, |q| q.max(0.0))
    }

    #[inline(always)]
    fn sum(&self, c: usize, idle: bool, part: impl Fn(f64) -> f64) -> f64 {
        let mut out = 0.0;
        for &(i, sign) in self.of(c) {
            if idle || !self.idle[i as usize] {
                out += part(sign * self.q[i as usize]);
            }
        }
        out
    }

    #[inline(always)]
    fn of(&self, c: usize) -> &[(u32, f64)] {
        if self.is_empty() {
            return &[];
        }
        &self.at[self.ptr[c] as usize..self.ptr[c + 1] as usize]
    }

    /// Adds what enters a cell through its barrels, and the momentum it brings, to sums over the
    /// cell's faces. The water comes out along the barrel at the velocity it has inside.
    #[inline(always)]
    pub fn gather(&self, c: usize, sums: &mut [f64; 3]) {
        for &(i, sign) in self.of(c) {
            let i = i as usize;
            let inward = -(sign * self.q[i]);
            if inward > 0.0 && !self.idle[i] {
                let [x, y] = self.laid[i].along;
                sums[0] += inward;
                sums[1] += inward * (self.v[i] * x);
                sums[2] += inward * (self.v[i] * y);
            }
        }
    }

    /// The cells have velocities from here on.
    pub fn moving(&mut self) {
        self.still = false;
    }

    /// Finds the barrels to leave alone, from the time limits of the cells.
    pub fn set_idle(&mut self, limited: impl Fn(usize) -> bool) {
        for (idle, b) in self.idle.iter_mut().zip(&self.laid) {
            *idle = !b.cell.iter().any(|&c| limited(c as usize));
        }
    }

    /// Gives each barrel, like a face, the finer level of its two cells, and tells the cells.
    pub fn set_levels(&mut self, raw: &[u8], mut tell: impl FnMut(usize, u8)) {
        for list in &mut self.lists {
            list.clear();
        }
        for (i, b) in self.laid.iter().enumerate() {
            let [a, z] = b.cell.map(|c| c as usize);
            let level = raw[a].min(raw[z]);
            self.level[i] = level;
            self.lists[level as usize].push(i as u32);
            tell(a, level);
            tell(z, level);
        }
    }

    /// Tells both cells of each barrel, in barrel order, the finer of their two levels.
    pub fn tie(&self, level: &[u8], mut tell: impl FnMut(usize, u8)) {
        for b in &self.laid {
            let [a, z] = b.cell.map(|c| c as usize);
            let l = level[a].min(level[z]);
            tell(a, l);
            tell(z, l);
        }
    }

    fn table_flow(b: &Laid, s: Cells, still: bool) -> Flow {
        let [a, z] = b.cell.map(|c| c as usize);
        let velocity = if still {
            [[0.0; 2]; 2]
        } else {
            [[s.vx[a], s.vy[a]], [s.vx[z], s.vy[z]]]
        };
        b.flow([s.eta[a], s.eta[z]], velocity)
    }

    /// Moves the flows of the barrels of a level towards the present stages, for a step of `dt`:
    /// `middle` in the middle of their local step, which idle barrels have not.
    pub fn follow(&mut self, grain: usize, level: usize, middle: bool, dt: f64, s: Cells) {
        let Some(list) = self.lists.get(level) else {
            return;
        };
        let (laid, still, idle) = (&self.laid, self.still, &self.idle);
        let out = (&mut self.q[..], &mut self.v[..]);
        each(grain, list, out, |k, i, (q, v)| {
            if middle && idle[k] {
                return;
            }
            let b = &laid[k];
            let f = Self::table_flow(b, s, still);
            if f.q < 0.0 {
                (q[i], v[i]) = (f.q, f.v);
                return;
            }
            let [a, z] = b.cell.map(|c| c as usize);
            let slower = 1.0 + dt * (f.up / s.surf[a] + f.down / s.surf[z]);
            q[i] += (f.q - q[i]) / slower;
            v[i] += (f.v - v[i]) / slower;
        });
    }

    /// Flow and velocity of a barrel as HEC-RAS 2025 saves them: the table's at the saved stages.
    pub fn saved(&self, i: usize, s: Cells) -> (f64, f64) {
        let f = Self::table_flow(&self.laid[i], s, self.still);
        (f.q, f.v)
    }
}

/// The cell whose faces, along their polylines, go round each point.
fn containing(r: &Reader, area: &str, points: &[[f64; 2]]) -> Result<Vec<Option<u32>>, Mode2Error> {
    let nodes = r.points(&format!("{area}/Node Coordinates"))?;
    let (_, faces) = r.h.i32_array(&format!("{area}/Face Data")).map_err(bad)?;
    let faces = faces.as_chunks::<4>().0;
    let path = format!("{area}/Face Internal Points");
    let inner = r.points(&path)?;
    let ranges = r.ranges(&path, faces.len())?;
    // The faces a line from the point along x crosses, per cell: an odd number for the one it is in.
    let mut odd: Vec<std::collections::BTreeSet<i32>> = vec![Default::default(); points.len()];
    for (f, range) in faces.iter().zip(ranges) {
        let [a, b, first, last] = *f;
        let node = |i: i32| usize::try_from(i).ok().and_then(|i| nodes.get(i)).copied();
        let (Some(first), Some(last)) = (node(first), node(last)) else {
            return Err(bad(format!("{area}/Face Data: a point is out of range")));
        };
        let inside = if range[1] == 0.0 {
            &[][..]
        } else {
            span(&inner, range)
                .ok_or_else(|| bad(format!("{path}: a range is outside the points")))?
        };
        for (p, odd) in points.iter().zip(&mut odd) {
            let mut from = first;
            for to in inside.iter().copied().chain([last]) {
                if (from[1] > p[1]) != (to[1] > p[1])
                    && p[0] < (to[0] - from[0]) * (p[1] - from[1]) / (to[1] - from[1]) + from[0]
                {
                    for c in [a, b] {
                        if c >= 0 && !odd.remove(&c) {
                            odd.insert(c);
                        }
                    }
                }
                from = to;
            }
        }
    }
    Ok(odd
        .into_iter()
        .map(|cells| match cells.len() {
            1 => cells.first().map(|&c| c as u32),
            _ => None,
        })
        .collect())
}

const GROUP: &str = "Geometry/Culverts";

/// Reads the barrels of a file. Shapes, openings and settings the scheme does not model are refused
/// by name.
pub(super) fn read(r: &Reader, areas: &[(String, usize)]) -> Result<Vec<Vec<Barrel>>, Mode2Error> {
    let mut by_area = vec![Vec::new(); areas.len()];
    let h = r.h;
    let rows = format!("{GROUP}/Barrels/Attributes");
    if !h.exists(&rows).map_err(bad)? {
        return Ok(by_area);
    }
    let (groups, loose) = h.members(GROUP).map_err(bad)?;
    for name in groups.iter().chain(&loose) {
        if !["Barrel Types", "Opening Types", "Barrels"].contains(&name.as_str()) {
            return Err(bad(format!("{GROUP}/{name} is not modelled")));
        }
    }
    if h.shape(&rows).map_err(bad)?.is_none_or(|s| s[0] == 0) {
        return Ok(by_area);
    }
    let text = |path: &str, fields: &[&str]| h.compound_strings(path, fields).map_err(bad);
    let column = |path: &str, field: &str| h.compound_number(path, field).map_err(bad);
    let types = format!("{GROUP}/Barrel Types/Attributes");
    let type_names = text(&types, &["Name", "Shape"])?;
    let sizes = [
        "Rise",
        "Span",
        "Mann",
        "Mann Bot",
        "Mann Switch Depth",
        "Depth Blocked",
    ];
    let mut size = Vec::new();
    for field in sizes {
        size.push(column(&types, field)?);
    }
    let openings = format!("{GROUP}/Opening Types/Attributes");
    let opening_names = text(&openings, &["Name", "Opening"])?;
    let (k_in, k_out) = (column(&openings, "K In")?, column(&openings, "K Out")?);
    let names = text(
        &rows,
        &[
            "Name",
            "Barrel Properties",
            "Upstream Opening",
            "Downstream Opening",
        ],
    )?;
    let inverts = [
        column(&rows, "Upstream Invert")?,
        column(&rows, "Downstream Invert")?,
    ];
    if size.iter().any(|c| c.len() != type_names.len())
        || [&k_in, &k_out]
            .iter()
            .any(|c| c.len() != opening_names.len())
        || inverts.iter().any(|c| c.len() != names.len())
    {
        return Err(bad(format!("{GROUP}: its columns disagree in length")));
    }
    let path = format!("{GROUP}/Barrels/Polyline");
    let points = r.points(&path)?;
    let ranges = r.ranges(&path, names.len())?;
    let mut lines = Vec::new();
    for (row, range) in names.iter().zip(ranges) {
        let line = span(&points, range)
            .ok_or_else(|| bad(format!("{path}: a range is outside the points")))?;
        if line.len() != 2 || line.iter().flatten().any(|x| !x.is_finite()) {
            return Err(bad(format!(
                "culvert barrel {:?}: its line has {} points; only straight barrels between two \
                 points are modelled",
                row[0].trim(),
                line.len()
            )));
        }
        lines.push([line[0], line[1]]);
    }
    // Resolve each endpoint against the actual cell polygons. A barrel with no
    // unique owner, or one linking two clocks, cannot be solved independently.
    let mut cells = vec![None; 2 * lines.len()];
    for (owner, (area, nc)) in areas.iter().enumerate() {
        for (idx, cell) in containing(r, area, lines.as_flattened())?
            .into_iter()
            .enumerate()
        {
            if let Some(c) = cell.filter(|&c| (c as usize) < *nc)
                && cells[idx].replace((owner, c)).is_some()
            {
                return Err(bad(format!(
                    "culvert barrel {:?}: an end lies in multiple 2D areas",
                    names[idx / 2][0]
                )));
            }
        }
    }
    let find = |list: &[Vec<String>], name: &str| {
        let mut found = (0..list.len()).filter(|&i| list[i][0].trim() == name.trim());
        found.next().filter(|_| found.next().is_none())
    };
    for (i, row) in names.iter().enumerate() {
        let name = row[0].trim().to_string();
        let refuse = |why: String| bad(format!("culvert barrel {name:?}: {why}"));
        let kind = find(&type_names, &row[1])
            .ok_or_else(|| refuse(format!("no one barrel type is named {:?}", row[1].trim())))?;
        let shape = type_names[kind][1].trim();
        let shape = Shape::named(shape).ok_or_else(|| {
            refuse(format!(
                "its shape {shape:?} is not modelled; only \"Box\" and \"Circle\" are"
            ))
        })?;
        let mut ends = Vec::new();
        for side in 0..2 {
            let which = &row[2 + side];
            let k = find(&opening_names, which).ok_or_else(|| {
                refuse(format!("no one opening type is named {:?}", which.trim()))
            })?;
            let code = opening_names[k][1].trim();
            let opening = Opening::named(code)
                .ok_or_else(|| refuse(format!("its opening {code:?} is not modelled")))?;
            let (owner, cell) = cells[2 * i + side]
                .ok_or_else(|| refuse(format!("its end at {:?} is in no cell", lines[i][side])))?;
            if side == 1 && cells[2 * i].unwrap().0 != owner {
                return Err(refuse("an inter-area culvert is not modelled".into()));
            }
            ends.push(End {
                cell,
                invert: inverts[side][i],
                k_in: k_in[k],
                k_out: k_out[k],
                opening,
            });
        }
        let [from, to] = lines[i];
        let (x, y) = (to[0] - from[0], to[1] - from[1]);
        let length = (x * x + y * y).sqrt();
        let value = |field: usize| size[field][kind];
        by_area[cells[2 * i].unwrap().0].push(Barrel {
            shape,
            rise: value(0),
            span: value(1),
            n: value(2),
            // Without a Manning n for the bottom its depth has no meaning.
            bottom: (!value(3).is_nan()).then(|| Bottom {
                n: value(3),
                depth: value(4),
            }),
            blocked: value(5),
            length,
            along: [x / length, y / length],
            ends: [ends[0], ends[1]],
            name,
        });
    }
    for (barrels, (_, nc)) in by_area.iter().zip(areas) {
        check(barrels, *nc)?;
    }
    Ok(by_area)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shape; rise, span, n, bottom n and its depth, blocked depth, length; loss coefficients in and
    /// out at the first and at the last end; their openings; inverts; stages; flow and velocity.
    type Row = (
        Shape,
        [f64; 7],
        [f64; 2],
        [f64; 2],
        [&'static str; 2],
        [f64; 2],
        [f64; 2],
        [f32; 2],
    );

    /// The first forty of a thousand random barrels, solved by HEC-RAS 2025 0.1.0.5048-dev after
    /// the rules of this module were settled.
    #[rustfmt::skip]
    const HELD_OUT: [Row; 40] = [
    (Shape::Box, [5.0, 10.0, 0.013, 0.03, 2.5, 0.0, 60.0], [0.0, 1.0], [0.2, 1.0], ["1:3", "8:3"], [101.203125, 100.0], [110.859375, 103.703125], [698.8194, 14.130413]),
    (Shape::Circle, [6.0, 6.0, 0.011, 0.05, 3.0, 0.296875, 100.0], [0.0, 0.5], [0.5, 1.0], ["8:2", "8:1"], [101.0, 100.0], [114.21875, 106.828125], [387.06427, 13.946276]),
    (Shape::Circle, [5.0, 5.0, 0.024, f64::NAN, 0.0, 0.0, 300.0], [0.2, 0.5], [0.5, 0.5], ["2:3", "1:2"], [101.796875, 100.0], [103.953125, 102.53125], [28.660833, 2.9934645]),
    (Shape::Box, [2.0, 4.0, 0.013, f64::NAN, 0.0, 0.0, 30.0], [0.5, 0.5], [0.2, 0.5], ["2:3", "1:3"], [100.03125, 100.0], [103.828125, 102.390625], [56.406345, 7.050793]),
    (Shape::Box, [10.0, 10.0, 0.011, f64::NAN, 0.0, 0.0, 30.0], [0.2, 1.0], [0.2, 1.0], ["2:1", "2:1"], [100.296875, 100.0], [116.078125, 115.375], [606.2101, 6.062101]),
    (Shape::Circle, [4.0, 4.0, 0.011, 0.05, 2.0, 0.0, 30.0], [0.9, 0.5], [0.2, 1.0], ["8:3", "3:2"], [100.03125, 100.0], [103.515625, 107.265625], [-126.12615, -10.760449]),
    (Shape::Box, [3.0, 4.5, 0.03, f64::NAN, 0.0, 0.0, 300.0], [0.0, 1.0], [0.2, 0.5], ["1:2", "3:1"], [106.0, 100.0], [106.40625, 104.21875], [3.5845094, 0.2655192]),
    (Shape::Circle, [6.0, 6.0, 0.011, f64::NAN, 0.0, 0.0, 180.0], [0.2, 0.3], [0.2, 0.5], ["3:2", "8:2"], [101.078125, 100.0], [106.40625, 100.296875], [170.20709, 9.754713]),
    (Shape::Circle, [1.5, 1.5, 0.024, f64::NAN, 0.0, 0.0, 300.0], [0.5, 0.5], [0.2, 0.5], ["8:3", "1:2"], [100.0, 100.0], [102.234375, 100.25], [3.4890335, 4.2146053]),
    (Shape::Box, [1.5, 3.0, 0.011, f64::NAN, 0.0, 0.0, 300.0], [0.5, 0.5], [0.2, 1.0], ["8:2", "8:3"], [100.0, 100.0], [100.703125, 100.125], [3.0181215, 3.1857426]),
    (Shape::Circle, [2.5, 2.5, 0.03, f64::NAN, 0.0, 0.0, 60.0], [0.2, 0.5], [0.5, 0.5], ["1:2", "1:2"], [100.0, 100.0], [107.875, 104.375], [38.58492, 7.860455]),
    (Shape::Circle, [10.0, 10.0, 0.013, 0.05, 5.0, 1.0, 100.0], [0.2, 0.5], [0.5, 1.0], ["2:1", "2:3"], [101.0, 100.0], [113.28125, 112.171875], [476.161, 6.395519]),
    (Shape::Box, [10.0, 20.0, 0.011, f64::NAN, 0.0, 0.0, 180.0], [0.5, 0.3], [0.5, 0.5], ["1:3", "1:1"], [103.59375, 100.0], [117.65625, 114.1875], [3102.6482, 15.513242]),
    (Shape::Circle, [6.0, 6.0, 0.03, f64::NAN, 0.0, 0.0, 30.0], [0.2, 0.5], [0.5, 1.0], ["2:1", "8:1"], [100.09375, 100.0], [104.75, 106.21875], [-172.9938, -7.3854737]),
    (Shape::Circle, [4.0, 4.0, 0.011, f64::NAN, 0.0, 0.0, 300.0], [0.5, 0.3], [0.2, 0.5], ["1:3", "2:1"], [100.0, 100.0], [107.3125, 100.828125], [120.08432, 10.832539]),
    (Shape::Circle, [3.0, 3.0, 0.024, f64::NAN, 0.0, 0.0, 180.0], [0.9, 1.0], [0.2, 1.0], ["1:3", "1:1"], [100.1875, 100.0], [101.4375, 101.9375], [-8.4602785, -3.069172]),
    (Shape::Box, [4.0, 4.0, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.9, 0.5], [0.5, 1.0], ["1:3", "1:2"], [100.59375, 100.0], [109.234375, 101.921875], [197.57828, 12.348642]),
    (Shape::Circle, [8.0, 8.0, 0.013, f64::NAN, 0.0, 0.0, 30.0], [0.2, 0.3], [0.2, 0.5], ["2:3", "3:2"], [100.03125, 100.0], [106.5625, 100.6875], [272.658, 10.307312]),
    (Shape::Box, [10.0, 7.5, 0.03, f64::NAN, 0.0, 0.0, 60.0], [0.9, 0.3], [0.5, 0.5], ["1:1", "3:2"], [100.359375, 100.0], [108.796875, 103.59375], [410.40582, 12.058313]),
    (Shape::Circle, [2.0, 2.0, 0.011, f64::NAN, 0.0, 0.0, 60.0], [0.2, 0.3], [0.5, 0.5], ["2:1", "8:2"], [100.0625, 100.0], [103.921875, 101.703125], [25.30261, 8.625516]),
    (Shape::Box, [5.0, 10.0, 0.03, f64::NAN, 0.0, 0.0, 60.0], [0.0, 0.5], [0.2, 0.5], ["1:3", "2:1"], [100.359375, 100.0], [114.90625, 107.109375], [951.1418, 19.022835]),
    (Shape::Box, [2.0, 2.0, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.2, 0.3], [0.2, 1.0], ["2:3", "8:3"], [100.1875, 100.0], [102.796875, 102.53125], [14.823044, 3.705761]),
    (Shape::Box, [3.0, 6.0, 0.024, 0.05, 1.5, 0.15625, 30.0], [0.9, 1.0], [0.2, 1.0], ["2:1", "8:2"], [100.59375, 100.0], [106.65625, 105.125], [94.40381, 5.532824]),
    (Shape::Box, [2.0, 1.5, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.0, 1.0], [0.5, 1.0], ["1:1", "1:1"], [101.203125, 100.0], [104.25, 103.34375], [16.55682, 5.5189404]),
    (Shape::Circle, [2.0, 2.0, 0.03, f64::NAN, 0.0, 0.0, 180.0], [0.0, 0.5], [0.2, 1.0], ["1:2", "3:2"], [100.546875, 100.0], [101.40625, 100.6875], [1.9110515, 2.3325686]),
    (Shape::Circle, [6.0, 6.0, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.9, 0.5], [0.2, 1.0], ["2:1", "3:1"], [100.1875, 100.0], [108.625, 108.53125], [55.38661, 1.9589005]),
    (Shape::Box, [4.0, 3.0, 0.024, f64::NAN, 0.0, 0.0, 30.0], [0.5, 0.5], [0.5, 0.5], ["3:1", "3:2"], [100.03125, 100.0], [113.078125, 105.859375], [203.29251, 16.941044]),
    (Shape::Box, [1.5, 1.5, 0.013, 0.05, 0.75, 0.0, 60.0], [0.0, 0.3], [0.2, 1.0], ["8:3", "3:2"], [100.59375, 100.0], [100.65625, 102.578125], [-5.423487, -4.877386]),
    (Shape::Circle, [10.0, 10.0, 0.011, f64::NAN, 0.0, 0.0, 100.0], [0.0, 0.3], [0.2, 1.0], ["3:2", "2:1"], [100.0, 100.0], [119.078125, 105.40625], [1420.3423, 19.33439]),
    (Shape::Box, [4.0, 8.0, 0.03, f64::NAN, 0.0, 0.0, 30.0], [0.2, 0.3], [0.2, 1.0], ["8:3", "3:2"], [100.296875, 100.0], [104.59375, 111.984375], [-529.6132, -16.550413]),
    (Shape::Box, [8.0, 6.0, 0.011, f64::NAN, 0.0, 0.0, 180.0], [0.9, 1.0], [0.5, 1.0], ["2:1", "1:3"], [101.796875, 100.0], [120.28125, 112.953125], [701.2455, 14.609281]),
    (Shape::Box, [4.0, 6.0, 0.024, f64::NAN, 0.0, 0.0, 100.0], [0.9, 0.3], [0.5, 0.5], ["2:1", "2:3"], [100.296875, 100.0], [103.234375, 109.96875], [-272.5837, -11.660173]),
    (Shape::Circle, [5.0, 5.0, 0.03, f64::NAN, 0.0, 0.0, 30.0], [0.0, 0.5], [0.5, 1.0], ["2:1", "8:2"], [100.296875, 100.0], [107.625, 113.78125], [-270.68686, -13.785969]),
    (Shape::Circle, [2.5, 2.5, 0.011, f64::NAN, 0.0, 0.0, 60.0], [0.0, 0.5], [0.2, 1.0], ["8:1", "8:2"], [100.359375, 100.0], [101.015625, 100.203125], [2.1560514, 3.2765667]),
    (Shape::Circle, [8.0, 8.0, 0.024, 0.05, 4.0, 0.796875, 180.0], [0.9, 0.5], [0.5, 0.5], ["3:2", "2:1"], [101.796875, 100.0], [121.765625, 112.1875], [554.03064, 11.62356]),
    (Shape::Box, [5.0, 3.75, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.9, 1.0], [0.2, 1.0], ["2:3", "1:2"], [100.59375, 100.0], [117.078125, 109.0], [290.2283, 15.478843]),
    (Shape::Circle, [2.0, 2.0, 0.013, f64::NAN, 0.0, 0.0, 30.0], [0.2, 0.3], [0.2, 0.5], ["8:3", "2:3"], [100.296875, 100.0], [105.015625, 101.9375], [26.679111, 8.983444]),
    (Shape::Circle, [1.5, 1.5, 0.03, f64::NAN, 0.0, 0.0, 300.0], [0.5, 0.3], [0.2, 0.5], ["8:1", "2:1"], [106.0, 100.0], [108.484375, 101.25], [7.18902, 5.4484944]),
    (Shape::Circle, [5.0, 5.0, 0.03, f64::NAN, 0.0, 0.0, 180.0], [0.0, 0.5], [0.2, 0.5], ["3:2", "8:1"], [101.796875, 100.0], [102.96875, 102.3125], [9.426827, 1.0888879]),
    (Shape::Box, [8.0, 6.0, 0.013, f64::NAN, 0.0, 0.0, 60.0], [0.0, 1.0], [0.2, 1.0], ["8:1", "3:2"], [100.1875, 100.0], [112.96875, 111.921875], [368.32935, 7.673528]),
    ];

    fn barrel(row: &Row) -> Barrel {
        let (shape, [rise, span, n, bottom, depth, blocked, length], first, last, code, z, ..) =
            *row;
        let losses = [first, last];
        Barrel {
            name: "held out".into(),
            shape,
            rise,
            span,
            n,
            bottom: bottom.is_finite().then_some(Bottom { n: bottom, depth }),
            blocked,
            length,
            along: [1.0, 0.0],
            ends: [0, 1].map(|i| End {
                cell: i as u32,
                invert: z[i],
                k_in: losses[i][0],
                k_out: losses[i][1],
                opening: Opening::named(code[i]).unwrap(),
            }),
        }
    }

    #[test]
    fn barrels_that_were_held_out_carry_the_official_flow() {
        for (i, row) in HELD_OUT.iter().enumerate() {
            let b = barrel(row);
            b.check(2).unwrap();
            let f = Laid::new(&b).flow(row.6, [[0.0; 2]; 2]);
            for (ours, official, most) in [(f.q, row.7[0], 2e-3), (f.v, row.7[1], 5e-3)] {
                let official = f64::from(official);
                let off = (ours - official).abs() / official.abs().max(0.1);
                assert!(off < most, "{i}: {ours} for {official}");
            }
        }
    }

    #[test]
    fn acos_is_that_of_the_library_to_the_last_bits() {
        for i in -1000..=1000 {
            let x = f64::from(i) / 1000.0;
            let off = (acos(x) - x.acos()).abs();
            assert!(off <= 4.0 * f64::EPSILON, "{x}: {off}");
        }
    }

    /// Only products and sums that are rounded one by one, so that a device gives the same bits.
    #[test]
    fn nothing_here_fuses_or_calls_the_library() {
        let source = include_str!("culverts.rs");
        let code = source.split("#[cfg(test)]").next().unwrap();
        for call in [
            "mul_add", ".powf", ".powi", ".cbrt(", ".acos(", ".sin(", ".exp(",
        ] {
            assert!(!code.contains(call), "{call}");
        }
    }

    fn two_at_a_cell() -> Culverts {
        let first = barrel(&HELD_OUT[0]);
        let mut second = barrel(&HELD_OUT[1]);
        (second.ends[0].cell, second.ends[1].cell) = (2, 1);
        Culverts::new(&[first, second], 3)
    }

    #[test]
    fn what_leaves_one_cell_enters_the_other() {
        let mut c = two_at_a_cell();
        c.q = vec![0.1, -7.3];
        c.v = vec![0.7, -1.9];
        assert_eq!([c.net(0), c.net(1), c.net(2)], [0.1, -0.1 + 7.3, -7.3]);
        assert_eq!([c.leaving(0), c.leaving(1), c.leaving(2)], [0.1, 7.3, 0.0]);
        let into = |cell| {
            let mut sums = [0.0; 3];
            c.gather(cell, &mut sums);
            sums
        };
        assert_eq!(into(0), [0.0; 3]);
        assert_eq!(into(1), [0.1, 0.1 * 0.7, 0.0]);
        assert_eq!(into(2), [7.3, 7.3 * -1.9, 0.0]);
    }

    /// A barrel between cells without a time limit moves nothing in the step, and still counts in
    /// the limits of the next.
    #[test]
    fn an_idle_barrel_moves_no_water() {
        let mut c = two_at_a_cell();
        c.q = vec![0.1, -7.3];
        c.set_idle(|cell| cell == 2);
        assert_eq!([c.net(0), c.net(1), c.net(2)], [0.0, 7.3, -7.3]);
        assert_eq!(c.leaving(0), 0.1);
    }

    #[test]
    fn a_step_taken_again_starts_from_the_right_flows() {
        let mut c = two_at_a_cell();
        (c.q, c.v) = (vec![1.0, 2.0], vec![3.0, 4.0]);
        c.keep();
        (c.q, c.v) = (vec![5.0, f64::NAN], vec![6.0, 7.0]);
        let mut finer = c.clone();
        finer.put_back();
        assert_eq!((finer.q, finer.v), (vec![1.0, 2.0], vec![3.0, 4.0]));
        c.after_refusal();
        assert_eq!((c.q, c.v), (vec![5.0, 2.0], vec![6.0, 4.0]));
    }

    #[test]
    fn a_velocity_along_the_line_drives_the_barrel_from_either_end() {
        let row = &HELD_OUT[0];
        let laid = Laid::new(&barrel(row));
        let still = laid.flow(row.6, [[0.0; 2]; 2]);
        let against = laid.flow(row.6, [[-9.0, 4.0], [-9.0, 4.0]]);
        assert_eq!(still, against);
        let level = row.5[0].max(row.5[1]) + 0.9 * row.1[0];
        let there = laid.flow([level; 2], [[6.0, 0.0], [0.0; 2]]);
        let back = laid.flow([level; 2], [[0.0; 2], [6.0, 0.0]]);
        assert!(there.q > 0.0 && back.q < 0.0, "{there:?} {back:?}");
    }

    #[test]
    fn a_fall_under_a_ten_thousandth_of_a_foot_drives_no_flow() {
        let laid = Laid::new(&barrel(&HELD_OUT[0]));
        let level = 100.0 + 0.9 * HELD_OUT[0].1[0];
        let q = |a: f64, z: f64| laid.flow([level + a, level + z], [[0.0; 2]; 2]).q;
        assert_eq!([q(9e-5, 0.0), q(0.0, 9e-5), q(0.0, 0.0)], [0.0; 3]);
        assert!(q(1.1e-4, 0.0) > 0.0 && q(0.0, 1.1e-4) < 0.0);
    }

    #[test]
    fn a_barrel_that_cannot_be_solved_is_refused() {
        type Spoil = fn(&mut Barrel);
        let whole = barrel(&(
            Shape::Circle,
            [4.0, 4.0, 0.013, 0.03, 2.0, 0.5, 100.0],
            [0.5, 1.0],
            [0.5, 1.0],
            ["1:1", "1:1"],
            [101.0, 100.0],
            [0.0; 2],
            [0.0; 2],
        ));
        whole.check(2).unwrap();
        let spoils: [(&str, Spoil); 13] = [
            ("has to be over zero", |b| b.rise = 0.0),
            ("has to be over zero", |b| b.n = f64::NAN),
            ("4 of its rise of 4 is blocked", |b| b.blocked = 4.0),
            ("whole 1024ths", |b| b.blocked = 0.2),
            ("0.48 of it", |b| b.blocked = 1.9375),
            ("without a Manning n for its bottom", |b| b.bottom = None),
            ("loss coefficients", |b| b.ends[1].k_out = 1.5),
            ("has invert NaN", |b| b.ends[0].invert = f64::NAN),
            ("cell 7 is out of range", |b| b.ends[1].cell = 7),
            ("both its ends lie in cell 0", |b| b.ends[1].cell = 0),
            ("steeper than its own line", |b| b.ends[0].invert = 201.0),
            ("ends where it starts", |b| b.along = [f64::NAN; 2]),
            ("under the 0.5 that is blocked", |b| {
                b.bottom = Some(Bottom {
                    n: 0.03,
                    depth: 0.25,
                })
            }),
        ];
        for (say, spoil) in spoils {
            let mut b = whole.clone();
            spoil(&mut b);
            let said = check(&[b], 2).unwrap_err().to_string();
            assert!(said.contains(say), "{say}: {said}");
            assert!(said.contains("culvert barrel \"held out\""), "{said}");
        }
    }
}
