//! SCS curve-number losses on 2D cells, with HEC-RAS 7.0.2 arithmetic, and the per-cell event
//! state of accepted steps.
//!
//! The rules are in docs/2d-infiltration.md. Per cell and step, with the step's gross rainfall
//! depth `P = rate x dt` (ft) and binary64 throughout:
//!
//! - the curve number is clamped to [30, 100]; `S = (1000 / CN - 10) / 12` ft; the initial
//!   abstraction is `ratio x S`; the minimum rate is in/hr converted to ft/s;
//! - `Pcum += P`. Above the initial abstraction, the SCS excess is
//!   `(Pcum - Ia)^2 / ((S + Pcum) - Ia)` and the infiltration rate is
//!   `min(max(((excess + P) - scs) x (1 / dt), minimum), P x (1 / dt))` (native on Windows
//!   multiplies by the reciprocal of the step, which rounds differently from a division; for
//!   the Linux build see [`CN_LOSS_DIVIDES_ENV`]), where `excess` is
//!   the stored `Pcum - infiltrated` of the previous step; the step's infiltration is
//!   `rate x dt` and the stored excess becomes `Pcum - infiltrated`. At or below it, all of `P` infiltrates, the
//!   rate is `P x (1 / dt)` and the stored excess is zero;
//! - the excess rate that reaches the surface is `max(rain rate - infiltration rate, +0)`, so
//!   the reciprocal cap can leave one rounding of the rain rate as excess;
//! - a step with `P < 1e-30` adds `dt` to the dry time, and when the dry time plus `dt` exceeds
//!   the reset time it zeroes `Pcum`, the infiltrated depth, the stored excess and the dry time.
//!   A wet step zeroes the dry time.
//!
//! The reported `Cumulative Infiltration Depth` is the infiltrated depth (it restarts after a
//! reset); `Cumulative Excess Depth` sums each step's excess rate x dt and never restarts.
//!
//! Percent impervious (the area's `Percent Impervious` layer, binary32 percent per cell) sets a
//! pervious fraction `f = 1 - (PI / 100)` per cell; a negative value keeps the default `f = 1`.
//! The loss is computed on the gross rain rate only where `f > 0` (elsewhere the infiltration
//! rate stays 0), the surface excess is `max(rain rate - f x infiltration rate, +0)`, and the
//! reported infiltration depth is `(f x 12) x depth`. With `f = 1` every product is exact, so a
//! layer without percent impervious is unchanged.
//!
//! Green-Ampt (docs/2d-infiltration.md): with `S = psi x (theta_s - theta_i)` (ft), the
//! saturated conductivity `K` (ft/s) and the Brooks-Corey conductivity of the initial water
//! content `Ki = K Se^((2 + 3 lambda) / lambda)`, `Se = (theta_i - theta_r) / (theta_s -
//! theta_r)`, a wet step solves the ponded form `F1 - F0 - S ln((S + F1) / (S + F0)) = K dt`
//! from the water held above the wetting front `F0 = F - D` (the cumulative infiltration `F` less
//! the initial soil water `D` drained below the front, which grows by `Ki dt` after each step)
//! and infiltrates `min(F1 - F0, P)`. Once infiltration has started, rain below `K` (none
//! included) is a pause: it infiltrates, and the water behind the front redistributes (Ogden and
//! Saghafian, 1997). Rain after a pause enters through a second front, the same form from that
//! front's own depth with `S = psi x (theta_s - theta)` for the redistributed content `theta`,
//! until the second front reaches the first and the two become one.
//!
//! [`CN_ROUNDING_NATIVE_ENV`], off by default, takes alternative rounding forms instead, which are
//! our own assumptions: `S = (1 / CN) x (1000 / 12) + (-10 / 12)` with two assumed binary64
//! constants (`RETENTION_SCALE`, `RETENTION_OFFSET`), the minimum rate as in/hr times
//! the binary64 `1 / 43200`, the SCS denominator `(Pcum - Ia) + S`, `f = PI x (-0.01) + 1` and
//! the reported depth `(depth x 12) x f`. The forms of `S` and the SCS denominator move last
//! bits of the hydraulics; they are consistent with HEC-RAS 7.0.2 results, exact form not
//! singled out. The other three are assumptions: they give the same bits as the default forms
//! on every native reference held.

use fast_unsteady_bundle::{hdf::H5, ruleset::RuleSet};

/// The one property of the qualified curve-number layer.
pub const RESET_PROPERTY: &str = "SCS Initial Loss Reset Time";
/// Per-cell datasets of the qualified curve-number layer (`Geometry/2D Flow Areas/<area>/
/// Infiltration`), besides `Properties`.
pub const CURVE_NUMBER_DATASETS: [&str; 5] = [
    "Abstraction Ratio",
    "Cell Center Classifications",
    "Curve Number",
    "Face Center Classifications",
    "Minimum Infiltration Rate",
];

/// Per-cell datasets of the qualified deficit-and-constant layer, besides the classifications.
pub const DEFICIT_CONSTANT_DATASETS: [&str; 5] = [
    "Cell Center Classifications",
    "Face Center Classifications",
    "Initial Deficit",
    "Maximum Deficit",
    "Potential Percolation Rate",
];

/// Per-cell datasets of the qualified Green-Ampt layer, sorted; the layer has no `Properties`.
pub const GREEN_AMPT_DATASETS: [&str; 8] = [
    "Cell Center Classifications",
    "Face Center Classifications",
    "Initial Soil Water Content",
    "Pore Size Distribution Index",
    "Residual Soil Water Content",
    "Saturated Hydraulic Conductivity",
    "Saturated Soil Water Content",
    "Wetting Front Suction",
];

/// Members of the qualified percent-impervious layer (`Geometry/2D Flow Areas/<area>/
/// Percent Impervious`).
pub const PERCENT_IMPERVIOUS_DATASETS: [&str; 3] = [
    "Cell Center Classifications",
    "Face Center Classifications",
    "Percent Impervious",
];

/// Native rainfall below this depth (ft) is a dry step.
const DRY_DEPTH: f64 = 1e-30;
/// Native unit factors for deficit-and-constant inputs (US units): inches to feet and in/hr to
/// ft/s, applied as multiplications by these binary64 constants.
const INCHES_TO_FEET: f64 = f64::from_bits(0x3fb5_5555_5555_5555);
const INCHES_PER_HOUR_TO_FEET_PER_SECOND: f64 = f64::from_bits(0x3ef8_45c8_a0ce_5129);
/// Native lower bound of the deficit rate in the potential-rate weight (ft/s).
const DEFICIT_RATE_FLOOR: f64 = 1e-20;
/// Largest difference of water content between the Euler and Heun values of a Green-Ampt
/// redistribution step that keeps the Heun value.
const REDISTRIBUTION_TOLERANCE: f64 = 1e-4;
/// Assumed constants of the curve-number retention `S = (1 / CN) x RETENTION_SCALE +
/// RETENTION_OFFSET` (ft): binary64 `1000 / 12`, and `-10 / 12` one unit in the last place
/// toward zero from its nearest binary64 (assumptions). Read only under
/// [`CN_ROUNDING_NATIVE_ENV`].
const RETENTION_SCALE: f64 = f64::from_bits(0x4054_d555_5555_5555);
const RETENTION_OFFSET: f64 = f64::from_bits(0xbfea_aaaa_aaaa_aaaa);
/// Native factor of the pervious fraction `f = PI x IMPERVIOUS_SCALE + 1` (binary64 `-0.01`).
/// Read only under [`CN_ROUNDING_NATIVE_ENV`].
const IMPERVIOUS_SCALE: f64 = f64::from_bits(0xbf84_7ae1_47ae_147b);

/// `1`: the losses take the 7.0.2 rounding forms of the module documentation, and the
/// curve-number and percent-impervious refusals under Courant stepping carry their gates (so
/// `--allow-unqualified-feature` can waive them, and the Courant result tree writes the loss
/// series). It also takes two no-data rules of the curve-number layer, our assumptions: a negative
/// minimum rate sets no floor, and a `NaN` reset time never resets. Unset, empty or `0`: the
/// default forms, and Courant stepping with infiltration stays refused with no gate.
pub const CN_ROUNDING_NATIVE_ENV: &str = "FAST_UNSTEADY_CN_ROUNDING_NATIVE";

/// Whether [`CN_ROUNDING_NATIVE_ENV`] is on; a value other than `0`, `1` or empty is an error.
pub fn cn_rounding_native_from_env() -> Result<bool, String> {
    crate::env_switch(CN_ROUNDING_NATIVE_ENV)
}

/// `1`: below the initial abstraction the curve-number loss rate is `P / dt`, as the Linux build of
/// HEC-RAS 7.0.2 rounds it. Unset, empty or `0`: `P x (1 / dt)`, as the Windows build does. The two
/// builds differ in the last bit on the same input, and so do the dry cells left with a rounding of
/// the rain rate as excess (docs/2d-infiltration.md).
///
/// The CLI exposes this setting directly via `--cn-loss-mode windows|linux` (default `windows`),
/// falling back to this environment variable when the flag is omitted.
pub const CN_LOSS_DIVIDES_ENV: &str = "FAST_UNSTEADY_CN_LOSS_DIVIDES";

/// Curve-number loss-rate rounding mode below initial abstraction (`docs/2d-infiltration.md`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CnLossMode {
    /// Windows HEC-RAS 7.0.2 (`P * (1 / dt)`). Default.
    #[default]
    Windows,
    /// Linux HEC-RAS 7.0.2 (`P / dt`).
    Linux,
}

impl CnLossMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Linux => "linux",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "windows" => Some(Self::Windows),
            "linux" => Some(Self::Linux),
            _ => None,
        }
    }

    pub fn divides(self) -> bool {
        matches!(self, Self::Linux)
    }
}

/// Process-wide override installed by the CLI (`--cn-loss-mode`).
/// `0` = unset (fall back to [`CN_LOSS_DIVIDES_ENV`]), `1` = Windows, `2` = Linux.
static CN_LOSS_MODE_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Set or clear the process-wide curve-number loss mode (`None` restores env fallback).
pub fn set_cn_loss_mode(mode: Option<CnLossMode>) {
    let encoded = match mode {
        None => 0,
        Some(CnLossMode::Windows) => 1,
        Some(CnLossMode::Linux) => 2,
    };
    CN_LOSS_MODE_OVERRIDE.store(encoded, std::sync::atomic::Ordering::Relaxed);
}

/// Effective curve-number loss mode: explicit CLI override if set, otherwise
/// [`CN_LOSS_DIVIDES_ENV`] (`1` -> [`CnLossMode::Linux`], unset/empty/`0` -> [`CnLossMode::Windows`]).
pub fn cn_loss_mode() -> Result<CnLossMode, String> {
    match CN_LOSS_MODE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Ok(CnLossMode::Windows),
        2 => Ok(CnLossMode::Linux),
        _ => Ok(if cn_loss_divides_from_env()? {
            CnLossMode::Linux
        } else {
            CnLossMode::Windows
        }),
    }
}

/// Whether [`CN_LOSS_DIVIDES_ENV`] is on; a value other than `0`, `1` or empty is an error.
pub fn cn_loss_divides_from_env() -> Result<bool, String> {
    crate::env_switch(CN_LOSS_DIVIDES_ENV)
}

/// The 2D infiltration loss of one area: SCS curve number, deficit and constant, or Green-Ampt.
#[derive(Debug)]
pub struct InfiltrationLoss {
    method: Method,
    /// Pervious fraction per physical cell (1 without a percent-impervious layer).
    pervious: Vec<f64>,
    /// Whether [`CN_ROUNDING_NATIVE_ENV`] was on when the layer was read.
    native_rounding: bool,
}

/// SCS curve-number losses using the original curve-number-only API.
/// Use [`InfiltrationLoss`] to include the area's percent-impervious layer.
#[derive(Debug)]
pub struct CurveNumberLoss(InfiltrationLoss);

#[derive(Debug)]
enum Method {
    CurveNumber {
        cells: Vec<Parameters>,
        reset_seconds: f64,
    },
    DeficitConstant {
        cells: Vec<DeficitParameters>,
    },
    GreenAmpt {
        cells: Vec<GreenAmptParameters>,
    },
}

/// Green-Ampt parameters of one cell, in feet and ft/s.
#[derive(Debug, Clone, Copy)]
struct GreenAmptParameters {
    /// Suction head times the moisture deficit `psi x (theta_s - theta_i)`, ft.
    suction_deficit: f64,
    /// Saturated hydraulic conductivity, ft/s.
    conductivity: f64,
    /// Brooks-Corey conductivity of the initial water content, ft/s: the rate at which the
    /// initial soil water drains below the wetting front once infiltration has started.
    drainage: f64,
    /// Wetting-front suction head, ft.
    suction: f64,
    /// Initial, saturated and residual water contents and the pore-size index.
    initial: f64,
    saturated: f64,
    residual: f64,
    pore_size: f64,
}

/// The wetting fronts of a Green-Ampt cell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Fronts {
    /// One saturated front, under rain that has not paused.
    #[default]
    Single,
    /// No rain: the water behind the front redistributes.
    Redistributing,
    /// Rain after a pause: a second saturated front enters the redistributed soil.
    Second,
}

#[derive(Debug, Clone, Copy)]
struct Parameters {
    retention: f64,
    abstraction: f64,
    minimum_rate: f64,
    /// Whether the step takes the SCS denominator of [`CN_ROUNDING_NATIVE_ENV`].
    native_rounding: bool,
    /// Whether the rate below the initial abstraction is the division of [`CN_LOSS_DIVIDES_ENV`].
    divides: bool,
}

/// Deficit-and-constant parameters of one cell, in feet and ft/s.
#[derive(Debug, Clone, Copy)]
struct DeficitParameters {
    initial: f64,
    maximum: f64,
    rate: f64,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct CellState {
    rainfall: f64,
    infiltrated: f64,
    excess: f64,
    dry_seconds: f64,
    /// Running sum of the step's surface excess rate x dt, ft (never reset).
    excess_total: f64,
    /// Deficit and constant: the soil moisture deficit, ft.
    deficit: f64,
    /// Deficit and constant: running sum of percolation rate x dt, ft.
    percolated: f64,
    /// Green-Ampt: the initial soil water drained below the wetting front since infiltration
    /// started, ft.
    drained: f64,
    /// Green-Ampt: which fronts the cell has.
    fronts: Fronts,
    /// Green-Ampt: the redistributed water content behind the first front (unused while
    /// [`Fronts::Single`]).
    moisture: f64,
    /// Green-Ampt: depth held by the second front, ft (zero while there is none).
    second: f64,
    /// The infiltration rate of the last step, ft/s (a restart file records it).
    rate: f64,
    /// The surface excess rate of the last step, ft/s (a restart file records it).
    excess_rate: f64,
}

/// The part of a [`CellState`] a curve-number layer changes. A step of a large mesh reads and
/// writes the state of every cell, dry ones included, at the speed of the memory, so the fields
/// of the other methods are not kept beside these.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CurveNumberState {
    rainfall: f64,
    infiltrated: f64,
    excess: f64,
    dry_seconds: f64,
    excess_total: f64,
    rate: f64,
    excess_rate: f64,
}

/// How the state of a cell is held.
trait Stored: Copy + Send + Sync {
    fn of(state: CellState) -> Self;
    fn state(self) -> CellState;
}

impl Stored for CellState {
    fn of(state: CellState) -> Self {
        state
    }

    fn state(self) -> CellState {
        self
    }
}

impl Stored for CurveNumberState {
    #[inline]
    fn of(s: CellState) -> Self {
        Self {
            rainfall: s.rainfall,
            infiltrated: s.infiltrated,
            excess: s.excess,
            dry_seconds: s.dry_seconds,
            excess_total: s.excess_total,
            rate: s.rate,
            excess_rate: s.excess_rate,
        }
    }

    #[inline]
    fn state(self) -> CellState {
        CellState {
            rainfall: self.rainfall,
            infiltrated: self.infiltrated,
            excess: self.excess,
            dry_seconds: self.dry_seconds,
            excess_total: self.excess_total,
            rate: self.rate,
            excess_rate: self.excess_rate,
            ..CellState::default()
        }
    }
}

/// The states of an area's cells.
#[derive(Clone, Debug, PartialEq)]
enum Cells {
    CurveNumber(Vec<CurveNumberState>),
    Soil(Vec<CellState>),
}

impl Cells {
    fn len(&self) -> usize {
        match self {
            Self::CurveNumber(cells) => cells.len(),
            Self::Soil(cells) => cells.len(),
        }
    }

    fn at(&self, cell: usize) -> CellState {
        match self {
            Self::CurveNumber(cells) => cells[cell].state(),
            Self::Soil(cells) => cells[cell],
        }
    }

    fn iter(&self) -> impl Iterator<Item = CellState> + '_ {
        (0..self.len()).map(|cell| self.at(cell))
    }

    /// Change the state of every cell. `change` takes the cell's number.
    fn try_update(
        &mut self,
        mut change: impl FnMut(usize, &mut CellState) -> Result<(), String>,
    ) -> Result<(), String> {
        for cell in 0..self.len() {
            let mut state = self.at(cell);
            change(cell, &mut state)?;
            match self {
                Self::CurveNumber(cells) => cells[cell] = Stored::of(state),
                Self::Soil(cells) => cells[cell] = state,
            }
        }
        Ok(())
    }
}

/// Per-cell curve-number parameters for a device evaluation of the loss (depths in ft, rates
/// in ft/s).
#[cfg(feature = "gpu-amg")]
pub(crate) struct CurveNumberArrays {
    pub retention: Vec<f64>,
    pub abstraction: Vec<f64>,
    pub minimum_rate: Vec<f64>,
    pub pervious: Vec<f64>,
    pub reset_seconds: f64,
    pub native_rounding: bool,
}

/// A tentative solve can route losses without changing the accepted storm state.
pub struct LossState<'a> {
    loss: &'a InfiltrationLoss,
    accepted: Cells,
    trial: Cells,
}

impl Parameters {
    fn new(curve_number: f32, ratio: f32, minimum_in_per_hour: f32) -> Self {
        let cn = f64::from(curve_number).clamp(30.0, 100.0);
        let retention = (1000.0 / cn - 10.0) / 12.0;
        Self {
            retention,
            abstraction: f64::from(ratio) * retention,
            minimum_rate: f64::from(minimum_in_per_hour) / 12.0 / 3600.0,
            native_rounding: false,
            divides: false,
        }
    }

    /// [`Parameters::new`] with the forms of [`CN_ROUNDING_NATIVE_ENV`].
    fn native(curve_number: f32, ratio: f32, minimum_in_per_hour: f32) -> Self {
        let cn = f64::from(curve_number).clamp(30.0, 100.0);
        let retention = (1.0 / cn) * RETENTION_SCALE + RETENTION_OFFSET;
        Self {
            retention,
            abstraction: f64::from(ratio) * retention,
            minimum_rate: f64::from(minimum_in_per_hour) * INCHES_PER_HOUR_TO_FEET_PER_SECOND,
            native_rounding: true,
            divides: false,
        }
    }
}

impl DeficitParameters {
    /// Native conversion of the geometry values (inches and in/hr, binary32): each is widened
    /// and multiplied by the binary64 unit factor.
    fn new(initial_inches: f32, maximum_inches: f32, rate_in_per_hour: f32) -> Self {
        Self {
            initial: f64::from(initial_inches) * INCHES_TO_FEET,
            maximum: f64::from(maximum_inches) * INCHES_TO_FEET,
            rate: f64::from(rate_in_per_hour) * INCHES_PER_HOUR_TO_FEET_PER_SECOND,
        }
    }
}

impl GreenAmptParameters {
    /// The suction head (inches) times the deficit `saturated - initial` water content, the
    /// conductivity (in/hr), and the Brooks-Corey conductivity of the initial water content
    /// `K Se^((2 + 3 lambda) / lambda)` with `Se = (initial - residual) / (saturated - residual)`
    /// and the pore-size index `lambda`; each widened from binary32 and converted by the unit
    /// factors of the deficit-and-constant layer.
    fn new(
        suction_inches: f32,
        conductivity_in_per_hour: f32,
        initial: f32,
        saturated: f32,
        residual: f32,
        pore_size: f32,
    ) -> Self {
        let (initial, saturated, residual) = (
            f64::from(initial),
            f64::from(saturated),
            f64::from(residual),
        );
        let deficit = saturated - initial;
        let conductivity = f64::from(conductivity_in_per_hour) * INCHES_PER_HOUR_TO_FEET_PER_SECOND;
        let range = saturated - residual;
        let effective = if range > 0.0 {
            ((initial - residual) / range).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let lambda = f64::from(pore_size);
        let suction = f64::from(suction_inches) * INCHES_TO_FEET;
        Self {
            suction_deficit: suction * deficit,
            conductivity,
            drainage: conductivity * effective.powf((2.0 + 3.0 * lambda) / lambda),
            suction,
            initial,
            saturated,
            residual,
            pore_size: lambda,
        }
    }

    /// Effective saturation of a water content, 0 to 1.
    fn effective_saturation(&self, content: f64) -> f64 {
        let range = self.saturated - self.residual;
        if range > 0.0 {
            ((content - self.residual) / range).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// The rate of change (1/s) of the water content `content` behind a front that holds `held`
    /// feet of water above the initial content, under rain at `rain_rate` ft/s (Ogden and
    /// Saghafian, 1997): `(d / H) (r - Ki - (K(content) + Ks G d / H))` with
    /// `d = content - initial`, the Brooks-Corey conductivity `K` and the suction integral
    /// `G = psi (Se^(3 + 1/lambda) - Si^(3 + 1/lambda)) / (1 - Si^(3 + 1/lambda))`.
    fn redistribution_rate(&self, content: f64, held: f64, rain_rate: f64) -> f64 {
        let above = (content - self.initial).max(0.0);
        let se = self.effective_saturation(content);
        let exponent = 3.0 + 1.0 / self.pore_size;
        let floor = self.effective_saturation(self.initial).powf(exponent);
        let conductivity =
            self.conductivity * se.powf((2.0 + 3.0 * self.pore_size) / self.pore_size);
        let integral = if floor < 1.0 {
            self.suction * (se.powf(exponent) - floor) / (1.0 - floor)
        } else {
            0.0
        };
        let gradient = above / held;
        gradient
            * (rain_rate - self.drainage - (conductivity + self.conductivity * integral * gradient))
    }

    /// The water content behind the first front after `dt` seconds of redistribution, over which
    /// the held water goes linearly from `start` to `end` feet. The step is Heun's. Where Heun and
    /// Euler differ by more than [`REDISTRIBUTION_TOLERANCE`], a Runge-Kutta step is added to the
    /// Heun value with the first slope kept from the start of the step, the form that reproduces
    /// HEC-RAS 7.0.2 (docs/2d-infiltration.md). A front left without water is at the initial
    /// content.
    fn redistribute(&self, content: f64, start: f64, end: f64, rain_rate: f64, dt: f64) -> f64 {
        if start <= 0.0 || end <= 0.0 {
            return self.initial;
        }
        let middle = 0.5 * (start + end);
        let rate = |content: f64, held: f64| self.redistribution_rate(content, held, rain_rate);
        let first = rate(content, start);
        let euler = content + dt * first;
        let heun = content + 0.5 * dt * (first + rate(euler, end));
        let next = if (heun - euler).abs() > REDISTRIBUTION_TOLERANCE {
            let a = rate(heun + 0.5 * dt * first, middle);
            let b = rate(heun + 0.5 * dt * a, middle);
            let c = rate(heun + dt * b, end);
            heun + dt / 6.0 * (first + 2.0 * a + 2.0 * b + c)
        } else {
            heun
        };
        next.clamp(self.initial, self.saturated)
    }

    /// The cumulative infiltration `F1 >= F0` (ft) that the Green-Ampt capacity
    /// `K (1 + S / F)` reaches from `F0` over `dt` seconds under ponding: the root of
    /// `F1 - F0 - S ln((S + F1) / (S + F0)) = K dt`, where `s` is the suction head times the
    /// moisture deficit of the soil the front enters (ft).
    ///
    /// `g(F1)` is increasing and convex for `F1 >= F0`, so Newton's method from an upper
    /// bound decreases monotonically to the root; it stops when an iterate no longer decreases.
    fn ponded_depth(&self, s: f64, f0: f64, dt: f64) -> f64 {
        let k = self.conductivity * dt;
        if s <= 0.0 {
            return f0 + k;
        }
        // `ln(1 + u) <= sqrt(u)` bounds the step `d` by `d - k <= sqrt(S d)`.
        let bound = 0.5 * (s.sqrt() + (s + 4.0 * k).sqrt());
        let mut x = f0 + bound * bound;
        for _ in 0..200 {
            let g = (x - f0) - s * ((s + x) / (s + f0)).ln() - k;
            let slope = x / (s + x);
            if g <= 0.0 || slope <= 0.0 {
                break;
            }
            let next = x - g / slope;
            if next.is_nan() || next >= x {
                break;
            }
            x = next.max(f0);
        }
        x
    }
}

impl CurveNumberLoss {
    /// Read the area's curve-number parameters. Returns `None` when the area has no
    /// infiltration layer. As in the original API, all cells are treated as pervious and the
    /// HEC-RAS 7.0 rules apply.
    pub fn read(h5: &H5, area: &str, cells: usize) -> Result<Option<Self>, String> {
        let path = format!("Geometry/2D Flow Areas/{area}/Infiltration");
        if !h5.exists(&path)? {
            return Ok(None);
        }
        let native_rounding = cn_rounding_native_from_env()?;
        Ok(Some(Self(InfiltrationLoss {
            method: read_curve_number(h5, &path, cells, native_rounding, RuleSet::Hecras70)?,
            pervious: vec![1.0; cells],
            native_rounding,
        })))
    }

    pub fn state(&self) -> LossState<'_> {
        self.0.state()
    }
}

impl InfiltrationLoss {
    #[cfg(all(test, feature = "faer"))]
    pub(crate) fn mixed_curve_numbers(n: usize) -> Self {
        Self {
            method: Method::CurveNumber {
                cells: (0..n)
                    .map(|i| Parameters::new(99.8 - (i % 4) as f32 * 0.1, 0.2, 0.05))
                    .collect(),
                reset_seconds: 86400.0,
            },
            pervious: (0..n)
                .map(|i| if i % 3 == 0 { 1.0 } else { 0.75 })
                .collect(),
            native_rounding: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn fully_pervious_curve_numbers(curve_numbers: &[f32]) -> Self {
        Self {
            method: Method::CurveNumber {
                cells: curve_numbers
                    .iter()
                    .map(|&cn| Parameters::new(cn, 0.5, 0.0))
                    .collect(),
                reset_seconds: 86400.0,
            },
            pervious: vec![1.0; curve_numbers.len()],
            native_rounding: false,
        }
    }

    /// A fully pervious deficit-and-constant layer: per cell the initial and maximum deficits
    /// (inches) and the potential percolation rate (in/hr).
    #[cfg(test)]
    pub(crate) fn fully_pervious_deficit_constant(cells: &[[f32; 3]]) -> Self {
        Self {
            method: Method::DeficitConstant {
                cells: cells
                    .iter()
                    .map(|&[initial, maximum, rate]| DeficitParameters::new(initial, maximum, rate))
                    .collect(),
            },
            pervious: vec![1.0; cells.len()],
            native_rounding: false,
        }
    }

    /// Read the infiltration layer of one 2D area: an SCS curve-number layer (curve numbers,
    /// abstraction ratios, minimum rates in in/hr and the reset time) or a deficit-and-constant
    /// layer (initial and maximum deficits in inches, potential percolation rates in in/hr).
    /// `None` when the area has no infiltration layer. The capability guard admits only these
    /// forms; anything else is an error here.
    pub fn read(
        h5: &H5,
        area: &str,
        cells: usize,
        ruleset: RuleSet,
    ) -> Result<Option<Self>, String> {
        let path = format!("Geometry/2D Flow Areas/{area}/Infiltration");
        if !h5.exists(&path)? {
            return Ok(None);
        }
        let native_rounding = cn_rounding_native_from_env()?;
        if h5.exists(&format!("{path}/Wetting Front Suction"))? {
            return Ok(Some(Self {
                method: read_green_ampt(h5, &path, cells)?,
                pervious: pervious_fractions(h5, area, cells, native_rounding)?,
                native_rounding,
            }));
        }
        if !h5.exists(&format!("{path}/Curve Number"))? {
            let initial = cell_values(h5, &path, "Initial Deficit", cells)?;
            let maximum = cell_values(h5, &path, "Maximum Deficit", cells)?;
            let rates = cell_values(h5, &path, "Potential Percolation Rate", cells)?;
            let mut params = Vec::with_capacity(cells);
            for (index, ((initial, maximum), rate)) in
                initial.into_iter().zip(maximum).zip(rates).enumerate()
            {
                // Native keeps its default for a negative value; the qualified form has none.
                if initial < 0.0 || maximum < 0.0 || rate < 0.0 {
                    return Err(format!(
                        "{path}: negative deficit-and-constant values for cell {index}"
                    ));
                }
                params.push(DeficitParameters::new(initial, maximum, rate));
            }
            return Ok(Some(Self {
                method: Method::DeficitConstant { cells: params },
                pervious: pervious_fractions(h5, area, cells, native_rounding)?,
                native_rounding,
            }));
        }
        Ok(Some(Self {
            method: read_curve_number(h5, &path, cells, native_rounding, ruleset)?,
            pervious: pervious_fractions(h5, area, cells, native_rounding)?,
            native_rounding,
        }))
    }

    /// Whether any cell has an impervious part.
    pub fn has_impervious(&self) -> bool {
        self.pervious.iter().any(|&f| f != 1.0)
    }

    pub(crate) fn is_curve_number(&self) -> bool {
        matches!(self.method, Method::CurveNumber { .. })
    }

    /// Whether this is a deficit-and-constant layer.
    pub fn is_deficit_constant(&self) -> bool {
        matches!(self.method, Method::DeficitConstant { .. })
    }

    /// Whether this is a Green-Ampt layer.
    pub fn is_green_ampt(&self) -> bool {
        matches!(self.method, Method::GreenAmpt { .. })
    }

    /// The curve-number parameters as flat arrays; `None` for a deficit-and-constant layer.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn curve_number_arrays(&self) -> Option<CurveNumberArrays> {
        let Method::CurveNumber {
            cells,
            reset_seconds,
        } = &self.method
        else {
            return None;
        };
        // The device step has only the default form.
        if cells.iter().any(|p| p.divides) {
            return None;
        }
        Some(CurveNumberArrays {
            retention: cells.iter().map(|p| p.retention).collect(),
            abstraction: cells.iter().map(|p| p.abstraction).collect(),
            minimum_rate: cells.iter().map(|p| p.minimum_rate).collect(),
            pervious: self.pervious.clone(),
            reset_seconds: *reset_seconds,
            native_rounding: self.native_rounding,
        })
    }

    pub fn state(&self) -> LossState<'_> {
        let accepted = match &self.method {
            Method::CurveNumber { cells, .. } => {
                Cells::CurveNumber(vec![Stored::of(CellState::default()); cells.len()])
            }
            Method::GreenAmpt { cells } => Cells::Soil(vec![CellState::default(); cells.len()]),
            Method::DeficitConstant { cells } => Cells::Soil(
                cells
                    .iter()
                    .map(|p| CellState {
                        deficit: p.initial,
                        ..CellState::default()
                    })
                    .collect(),
            ),
        };
        LossState {
            trial: accepted.clone(),
            accepted,
            loss: self,
        }
    }
}

fn cell_values(h5: &H5, layer: &str, name: &str, cells: usize) -> Result<Vec<f32>, String> {
    let path = format!("{layer}/{name}");
    let (shape, values) = h5.f32_array(&path)?;
    if shape != [cells as u64] || values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{path}: expected {cells} finite cell values"));
    }
    Ok(values)
}

fn read_curve_number(
    h5: &H5,
    path: &str,
    cells: usize,
    native_rounding: bool,
    ruleset: RuleSet,
) -> Result<Method, String> {
    let numbers = cell_values(h5, path, "Curve Number", cells)?;
    let ratios = cell_values(h5, path, "Abstraction Ratio", cells)?;
    let rates = cell_values(h5, path, "Minimum Infiltration Rate", cells)?;
    let reset_hours = reset_hours(h5, path)?;
    let divides = cn_loss_mode()?.divides();
    let mut params = Vec::with_capacity(cells);
    for (index, ((cn, ratio), rate)) in numbers.into_iter().zip(ratios).zip(rates).enumerate() {
        let rate = minimum_rate_in_per_hour(rate, ruleset, native_rounding);
        if !(0.0..=100.0).contains(&cn) || !(0.0..=1.0).contains(&ratio) || rate < 0.0 {
            return Err(format!(
                "{path}: invalid curve-number values for cell {index} (curve number {cn}, \
                 abstraction ratio {ratio}, minimum infiltration rate {rate})"
            ));
        }
        let cell = if native_rounding {
            Parameters::native(cn, ratio, rate)
        } else {
            Parameters::new(cn, ratio, rate)
        };
        params.push(Parameters { divides, ..cell });
    }
    Ok(Method::CurveNumber {
        cells: params,
        reset_seconds: f64::from(reset_hours) * 3600.0,
    })
}

/// Read a Green-Ampt layer: suction (inches), saturated conductivity (in/hr) and the initial,
/// saturated and residual water contents and pore-size index per cell. The residual content and
/// the pore-size index set the drainage of the initial soil water below the wetting front.
fn read_green_ampt(h5: &H5, path: &str, cells: usize) -> Result<Method, String> {
    let suction = cell_values(h5, path, "Wetting Front Suction", cells)?;
    let conductivity = cell_values(h5, path, "Saturated Hydraulic Conductivity", cells)?;
    let initial = cell_values(h5, path, "Initial Soil Water Content", cells)?;
    let saturated = cell_values(h5, path, "Saturated Soil Water Content", cells)?;
    let residual = cell_values(h5, path, "Residual Soil Water Content", cells)?;
    let pore_size = cell_values(h5, path, "Pore Size Distribution Index", cells)?;
    let mut params = Vec::with_capacity(cells);
    for (index, &psi) in suction.iter().enumerate() {
        let ks = conductivity[index];
        let (ti, ts, tr) = (initial[index], saturated[index], residual[index]);
        if psi < 0.0
            || ks < 0.0
            || pore_size[index] <= 0.0
            || !(0.0..=1.0).contains(&ts)
            || !(0.0..=ts).contains(&tr)
            || !(tr..=ts).contains(&ti)
        {
            return Err(format!(
                "{path}: invalid Green-Ampt values for cell {index} (suction {psi}, \
                 conductivity {ks}, water contents initial {ti}, saturated {ts}, residual {tr}, \
                 pore-size index {})",
                pore_size[index]
            ));
        }
        params.push(GreenAmptParameters::new(
            psi,
            ks,
            ti,
            ts,
            tr,
            pore_size[index],
        ));
    }
    Ok(Method::GreenAmpt { cells: params })
}

/// The pervious fraction of each cell from the area's percent-impervious layer: native widens
/// the binary32 percent and stores `1 - (PI / 100)` where `PI >= 0`; elsewhere, and without the
/// layer, the fraction is 1. With `native_rounding` the form is `PI x (-0.01) + 1`.
fn pervious_fractions(
    h5: &H5,
    area: &str,
    cells: usize,
    native_rounding: bool,
) -> Result<Vec<f64>, String> {
    let path = format!("Geometry/2D Flow Areas/{area}/Percent Impervious/Percent Impervious");
    if !h5.exists(&format!("Geometry/2D Flow Areas/{area}/Percent Impervious"))? {
        return Ok(vec![1.0; cells]);
    }
    let (shape, values) = h5.f32_array(&path)?;
    if shape != [cells as u64] || values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{path}: expected {cells} finite cell values"));
    }
    Ok(values
        .into_iter()
        .map(|percent| {
            if percent >= 0.0 {
                if native_rounding {
                    f64::from(percent) * IMPERVIOUS_SCALE + 1.0
                } else {
                    1.0 - f64::from(percent) / 100.0
                }
            } else {
                1.0
            }
        })
        .collect())
}

/// What HEC-RAS writes for a minimum rate the layer leaves empty.
const EMPTY_MINIMUM_RATE: f32 = -9999.0;

/// The minimum rate that the losses use. An empty one sets no floor (`0`), whoever wrote it:
/// graded on eBFE MIDG02 for 6.6, and HEC-RAS 7.0.2 gives bitwise the same BaldEagle p06 results
/// for -9999 as for 0. Any other negative rate is `0` under 6.6 or [`CN_ROUNDING_NATIVE_ENV`]
/// (an assumption) and otherwise stays negative, which the reader refuses.
fn minimum_rate_in_per_hour(rate: f32, written_by: RuleSet, native_rounding: bool) -> f32 {
    let no_floor = match written_by {
        RuleSet::Hecras66 => rate < 0.0,
        RuleSet::Hecras70 => rate == EMPTY_MINIMUM_RATE || (native_rounding && rate < 0.0),
    };
    if no_floor { 0.0 } else { rate }
}

/// The reset time (hours) a `Properties` value gives. Under [`CN_ROUNDING_NATIVE_ENV`] a `NaN`
/// value marks no data: the strict test `dry + dt > reset` is then never true, so the loss
/// never resets (an infinite reset time). Any other value must be finite and positive.
fn assumed_reset_hours(hours: f32, assumed: bool) -> Option<f32> {
    if hours.is_finite() && hours > 0.0 {
        Some(hours)
    } else if assumed && hours.is_nan() {
        Some(f32::INFINITY)
    } else {
        None
    }
}

/// The reset time (hours) of a curve-number layer: its single `Properties` row.
pub fn reset_hours(h5: &H5, layer: &str) -> Result<f32, String> {
    let properties = format!("{layer}/Properties");
    let names = h5.compound_strings(&properties, &["Name"])?;
    let values = h5.compound_f32(&properties, "Value")?;
    let assumed = cn_rounding_native_from_env().unwrap_or(false);
    if let ([name], [hours]) = (names.as_slice(), values.as_slice())
        && name[0] == RESET_PROPERTY
        && let Some(hours) = assumed_reset_hours(*hours, assumed)
    {
        return Ok(hours);
    }
    Err(format!(
        "{properties}: expected one positive {RESET_PROPERTY:?} row (found {names:?} with \
         values {values:?})"
    ))
}

/// `maxsd a, b`: `a` when `a > b`, else `b` (so `max(-0, +0)` is `+0`).
fn maxsd(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `minsd a, b`: `a` when `a < b`, else `b`.
fn minsd(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// The surface excess rate (ft/s): the rain rate less the pervious fraction times the
/// infiltration rate, floored at +0 as native does (the reciprocal cap `depth x (1 / dt)` can
/// leave the difference one rounding either side of zero). `pervious x rate` is exact at 1.
fn excess_rate(rain_rate: f64, pervious: f64, infiltration_rate: f64) -> f64 {
    let excess = rain_rate - pervious * infiltration_rate;
    if excess > 0.0 { excess } else { 0.0 }
}

impl CellState {
    /// One native step of gross rainfall at `rain_rate` (ft/s) over `dt` seconds on a cell with
    /// pervious fraction `pervious`; returns the infiltration rate (ft/s). The step depth is
    /// `rain_rate x dt`; the excess that reaches the surface is [`excess_rate`] x dt.
    fn step(
        &mut self,
        p: &Parameters,
        reset_seconds: f64,
        pervious: f64,
        rain_rate: f64,
        dt: f64,
    ) -> f64 {
        let rain = rain_rate * dt;
        // Native on Windows multiplies by the reciprocal of the step rather than dividing.
        let per_second = 1.0 / dt;
        let rainfall = self.rainfall + rain;
        let infiltration = if rainfall > p.abstraction {
            let available = rainfall - p.abstraction;
            let scs = if p.native_rounding {
                available * available / (available + p.retention)
            } else {
                available * available / ((p.retention + rainfall) - p.abstraction)
            };
            let rate = (((self.excess + rain) - scs) * per_second)
                .max(p.minimum_rate)
                .min(rain * per_second);
            self.infiltrated += rate * dt;
            self.excess = rainfall - self.infiltrated;
            rate
        } else {
            // All of the depth infiltrates; native adds the depth itself to the total and
            // stores the rate `P x (1 / dt)`, or `P / dt` in its Linux build.
            self.infiltrated += rain;
            self.excess = 0.0;
            if p.divides {
                rain / dt
            } else {
                rain * per_second
            }
        };
        self.rainfall = rainfall;
        self.excess_total += excess_rate(rain_rate, pervious, infiltration) * dt;
        if rain < DRY_DEPTH {
            if self.dry_seconds + dt > reset_seconds {
                self.rainfall = 0.0;
                self.infiltrated = 0.0;
                self.excess = 0.0;
                self.dry_seconds = 0.0;
            } else {
                self.dry_seconds += dt;
            }
        } else {
            self.dry_seconds = 0.0;
        }
        infiltration
    }

    /// One native deficit-and-constant step at gross rain rate `rain_rate` (ft/s) over `dt`
    /// seconds, without evapotranspiration or surface storage; returns the infiltration rate
    /// (ft/s). In native order:
    ///
    /// - the capacity is the rain rate; with `w = (deficit / dt) / max(capacity,
    ///   max(deficit / dt, 1e-20))` the potential rate is `capacity x w + rate x (1 - w)`, and
    ///   the infiltration rate is the lesser of capacity and potential;
    /// - the deficit loses `infiltration x dt`; percolation is `min(max(deficit x (-1/dt), 0), rate)`
    ///   and the deficit gains `percolation x dt`;
    /// - a deficit above the maximum adds the overshoot per second to percolation and is held
    ///   at the maximum; a negative deficit removes its depth per second from infiltration and
    ///   is set to zero;
    /// - the totals gain infiltration x dt and percolation x dt.
    fn deficit_step(
        &mut self,
        p: &DeficitParameters,
        pervious: f64,
        rain_rate: f64,
        dt: f64,
    ) -> f64 {
        let capacity = rain_rate;
        let deficit_rate = self.deficit / dt;
        let weight = deficit_rate / maxsd(capacity, maxsd(deficit_rate, DEFICIT_RATE_FLOOR));
        let potential = capacity * weight + p.rate * (1.0 - weight);
        let mut infiltration = minsd(capacity, potential);
        self.deficit -= infiltration * dt;
        // The reciprocal product preserves the rounding of drainage in a saturated cell.
        let percolation_capacity = self.deficit * (-1.0 / dt);
        let mut percolation = minsd(maxsd(percolation_capacity, 0.0), p.rate);
        self.deficit += percolation * dt;
        if self.deficit > p.maximum {
            percolation += (self.deficit - p.maximum) / dt;
            self.deficit = p.maximum;
        } else if self.deficit < 0.0 {
            infiltration += self.deficit / dt;
            self.deficit = 0.0;
        }
        self.infiltrated += infiltration * dt;
        self.percolated += percolation * dt;
        self.excess_total += excess_rate(rain_rate, pervious, infiltration) * dt;
        infiltration
    }

    /// One Green-Ampt step at gross rain rate `rain_rate` (ft/s) over `dt` seconds; returns the
    /// infiltration rate (ft/s). Only rain infiltrates. A wet step takes the ponded capacity from
    /// the water held above the wetting front, the cumulative depth `F` less the initial soil
    /// water drained below it ([`GreenAmptParameters::ponded_depth`]), and infiltrates the lesser
    /// of it and the step's rain, so the capacity grows only with what actually infiltrated.
    /// After each wet step the drained depth grows by the initial-content conductivity times the
    /// step. With nothing held above the front the capacity is unbounded and the step's rain
    /// infiltrates.
    ///
    /// Once the cell has infiltrated, rain below the saturated conductivity counts as a pause.
    /// The first step of a pause takes the content behind the front from saturation; on each step
    /// of it the rain infiltrates, the initial water goes on draining and the content
    /// redistributes ([`GreenAmptParameters::redistribute`]). Rain that follows enters through a
    /// second front: the same ponded form, from that front's own depth, into a deficit measured
    /// from the redistributed content. The first front takes the drainage, down to empty, and its
    /// content goes on redistributing without rain. When the second front reaches the first,
    /// `F2 (theta_s - theta) >= H (theta - theta_i)`, the two become one saturated front holding
    /// the water of both.
    fn green_ampt_step(
        &mut self,
        p: &GreenAmptParameters,
        pervious: f64,
        rain_rate: f64,
        dt: f64,
    ) -> f64 {
        let rain = rain_rate * dt;
        let drainage = p.drainage * dt;
        if rain < DRY_DEPTH && self.infiltrated <= 0.0 {
            return 0.0;
        }
        if self.infiltrated > 0.0 && rain_rate < p.conductivity {
            if self.fronts != Fronts::Redistributing {
                self.fronts = Fronts::Redistributing;
                self.moisture = p.saturated;
                self.second = 0.0;
            }
            let start = self.infiltrated - self.drained;
            self.infiltrated += rain;
            self.drained = (self.drained + drainage).min(self.infiltrated);
            let end = start + rain - drainage;
            self.moisture = p.redistribute(self.moisture, start, end, rain_rate, dt);
            return rain_rate;
        }
        if self.fronts == Fronts::Redistributing {
            self.fronts = Fronts::Second;
            self.second = 0.0;
        }
        let second = self.fronts == Fronts::Second;
        let (suction_deficit, held) = if second {
            (p.suction * (p.saturated - self.moisture), self.second)
        } else {
            (p.suction_deficit, self.infiltrated - self.drained)
        };
        let capacity = if held > 0.0 || second || self.drained == 0.0 {
            p.ponded_depth(suction_deficit, held, dt) - held
        } else {
            f64::INFINITY
        };
        let infiltration = if capacity >= rain {
            rain_rate
        } else {
            capacity / dt
        };
        if second {
            let start = ((self.infiltrated - self.drained) - self.second).max(0.0);
            self.second += infiltration * dt;
            self.infiltrated += infiltration * dt;
            let end = start - drainage;
            self.moisture = p.redistribute(self.moisture, start, end, 0.0, dt);
            let first = end.max(0.0);
            self.drained = (self.infiltrated - self.second) - first;
            if self.second * (p.saturated - self.moisture) >= first * (self.moisture - p.initial) {
                self.fronts = Fronts::Single;
            }
        } else {
            self.drained += drainage;
            self.infiltrated += infiltration * dt;
        }
        self.excess_total += excess_rate(rain_rate, pervious, infiltration) * dt;
        infiltration
    }

    /// A fully impervious cell (`pervious <= 0`): native skips its loss, so the infiltration
    /// rate stays 0 and the whole rain rate is excess.
    fn impervious_step(&mut self, pervious: f64, rain_rate: f64, dt: f64) -> f64 {
        self.excess_total += excess_rate(rain_rate, pervious, 0.0) * dt;
        0.0
    }
}

impl InfiltrationLoss {
    /// Route one step of `seconds` on every cell from the `accepted` state into `trial`:
    /// [`LossState::route_trial_drying_in`].
    fn route<S: Stored>(
        &self,
        workers: Option<&rayon::ThreadPool>,
        seconds: f64,
        rates: &mut [f64],
        soil: Option<&[f64]>,
        accepted: &[S],
        trial: &mut [S],
    ) {
        let route = |first: usize, rates: &mut [f64], trial: &mut [S]| {
            for (offset, (rain, trial)) in rates.iter_mut().zip(trial).enumerate() {
                let index = first + offset;
                *trial = self.route_cell(index, seconds, soil, rain, accepted[index]);
            }
        };
        match crate::par::pool_for(workers, rates.len(), crate::par::Cost::Light) {
            Some(pool) => {
                let run = crate::par::run_length(pool, rates.len());
                let parts = rates.chunks_mut(run).zip(trial.chunks_mut(run)).enumerate();
                crate::par::run_parts(pool, parts, |(part, (rates, trial))| {
                    route(part * run, rates, trial)
                });
            }
            None => route(0, rates, trial),
        }
    }
}

impl InfiltrationLoss {
    fn route_cell<S: Stored>(
        &self,
        index: usize,
        seconds: f64,
        soil: Option<&[f64]>,
        rain: &mut f64,
        stored: S,
    ) -> S {
        let mut state = stored.state();
        let pervious = self.pervious[index];
        let infiltration = match &self.method {
            _ if pervious <= 0.0 => state.impervious_step(pervious, *rain, seconds),
            Method::CurveNumber {
                cells,
                reset_seconds,
            } => state.step(&cells[index], *reset_seconds, pervious, *rain, seconds),
            Method::DeficitConstant { cells } => {
                let p = &cells[index];
                let infiltration = state.deficit_step(p, pervious, *rain, seconds);
                if let Some(soil) = soil {
                    state.deficit =
                        (state.deficit + soil[index] * seconds).min(p.maximum.max(state.deficit));
                }
                infiltration
            }
            Method::GreenAmpt { cells } => {
                state.green_ampt_step(&cells[index], pervious, *rain, seconds)
            }
        };
        let excess = excess_rate(*rain, pervious, infiltration);
        state.rate = infiltration;
        state.excess_rate = excess;
        *rain = excess;
        S::of(state)
    }
}

/// A detached CN storm, in compact row order. The coarse trial remains
/// available for every exterior cell and for rejection of the entire patch.
pub(crate) struct PatchLoss<'a> {
    loss: &'a InfiltrationLoss,
    history: Vec<CurveNumberState>,
}

impl PatchLoss<'_> {
    pub(crate) fn route(&mut self, cells: &[usize], seconds: f64, rates: &mut [f64]) {
        for ((&i, rate), stored) in cells.iter().zip(rates).zip(&mut self.history) {
            *stored = self.loss.route_cell(i, seconds, None, rate, *stored);
        }
    }

    #[cfg(all(test, feature = "faer"))]
    pub(crate) fn cumulative_excess_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.history.iter().map(|state| state.excess_total)
    }
}

impl<'a> LossState<'a> {
    pub(crate) fn refinement_trial(&self, cells: &[usize]) -> PatchLoss<'a> {
        let Cells::CurveNumber(accepted) = &self.accepted else {
            unreachable!("local refinement requires curve-number losses");
        };
        PatchLoss {
            loss: self.loss,
            history: cells.iter().map(|&i| accepted[i]).collect(),
        }
    }

    /// The caller accepts the merged trial exactly once on the outer clock.
    pub(crate) fn stage_refinement(&mut self, fine: &PatchLoss<'_>, cells: &[usize]) {
        let Cells::CurveNumber(coarse) = &mut self.trial else {
            unreachable!("local refinement requires curve-number losses");
        };
        for (&i, &stored) in cells.iter().zip(&fine.history) {
            coarse[i] = stored;
        }
    }
}

impl LossState<'_> {
    /// Write the accepted state of every cell (a slab checkpoint).
    pub(crate) fn save(&self, out: &mut crate::checkpoint::Writer) {
        out.u64(self.accepted.len() as u64);
        for s in self.accepted.iter() {
            for value in [
                s.rainfall,
                s.infiltrated,
                s.excess,
                s.dry_seconds,
                s.excess_total,
                s.deficit,
                s.percolated,
                s.drained,
                s.moisture,
                s.second,
                s.rate,
                s.excess_rate,
            ] {
                out.f64(value);
            }
            out.u64(match s.fronts {
                Fronts::Single => 0,
                Fronts::Redistributing => 1,
                Fronts::Second => 2,
            });
        }
    }

    /// Replace the accepted state with a saved one; the trial state is rebuilt by the next step.
    pub(crate) fn load(&mut self, input: &mut crate::checkpoint::Reader) -> Result<(), String> {
        if input.u64()? != self.accepted.len() as u64 {
            return Err("state file infiltration cell count differs".into());
        }
        self.accepted.try_update(|_, s| {
            s.rainfall = input.f64()?;
            s.infiltrated = input.f64()?;
            s.excess = input.f64()?;
            s.dry_seconds = input.f64()?;
            s.excess_total = input.f64()?;
            s.deficit = input.f64()?;
            s.percolated = input.f64()?;
            s.drained = input.f64()?;
            s.moisture = input.f64()?;
            s.second = input.f64()?;
            s.rate = input.f64()?;
            s.excess_rate = input.f64()?;
            s.fronts = match input.u64()? {
                0 => Fronts::Single,
                1 => Fronts::Redistributing,
                2 => Fronts::Second,
                code => return Err(format!("state file has wetting-front code {code}")),
            };
            Ok(())
        })
    }

    /// Replace gross rainfall rates (ft/s) of a step of `seconds` with the excess rates that
    /// reach the surface. The accepted state is unchanged until
    /// [`accept_trial`](Self::accept_trial).
    pub fn route_trial(&mut self, seconds: f64, rates: &mut [f64]) -> Result<(), String> {
        self.route_trial_in(None, seconds, rates)
    }

    /// [`route_trial`](Self::route_trial) on `workers`: every cell routes on its own, so the
    /// result is the serial result bit for bit.
    pub fn route_trial_in(
        &mut self,
        workers: Option<&rayon::ThreadPool>,
        seconds: f64,
        rates: &mut [f64],
    ) -> Result<(), String> {
        self.route_trial_drying_in(workers, seconds, rates, None)
    }

    /// [`route_trial`](Self::route_trial) with an evapotranspiration rate (ft/s) drawn from the
    /// soil of each cell. Only a deficit-and-constant layer takes one: its deficit grows by the
    /// depth after the step's loss, up to the maximum deficit (a deficit already above it stays).
    #[cfg(test)]
    pub(crate) fn route_trial_drying(
        &mut self,
        seconds: f64,
        rates: &mut [f64],
        soil: Option<&[f64]>,
    ) -> Result<(), String> {
        self.route_trial_drying_in(None, seconds, rates, soil)
    }

    /// [`route_trial_drying`](Self::route_trial_drying) on `workers`: every cell routes on its
    /// own, so the result is the serial result bit for bit.
    #[inline(never)]
    pub(crate) fn route_trial_drying_in(
        &mut self,
        workers: Option<&rayon::ThreadPool>,
        seconds: f64,
        rates: &mut [f64],
        soil: Option<&[f64]>,
    ) -> Result<(), String> {
        if let Some(soil) = soil
            && (!self.loss.is_deficit_constant()
                || soil.len() != self.accepted.len()
                || soil.iter().any(|v| !v.is_finite() || *v < 0.0))
        {
            return Err(
                "evapotranspiration from the soil requires a deficit-and-constant layer and \
                 finite nonnegative rates"
                    .into(),
            );
        }
        if !seconds.is_finite()
            || seconds <= 0.0
            || rates.len() != self.accepted.len()
            || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid infiltration time step or rainfall rates".into());
        }
        match (&self.accepted, &mut self.trial) {
            (Cells::CurveNumber(accepted), Cells::CurveNumber(trial)) => {
                self.loss
                    .route(workers, seconds, rates, soil, accepted, trial);
            }
            (Cells::Soil(accepted), Cells::Soil(trial)) => {
                self.loss
                    .route(workers, seconds, rates, soil, accepted, trial);
            }
            _ => unreachable!("the trial state is a copy of the accepted one"),
        }
        Ok(())
    }

    /// The curve-number loss record a native 7.0.2 DW restart carries for the accepted state, or
    /// `None` for another method. Per physical cell: the first record (last infiltration rate,
    /// infiltrated depth, rainfall less infiltration and rainfall since the last reset, dry-period
    /// seconds) and the second, whose nonzero values are `average_depth` (the cell's water volume
    /// over its surface area at the start of the last step), the last excess rate, the running
    /// excess total and the excess rate times `surface_area` (ft², the cell's excess inflow).
    pub fn curve_number_restart(
        &self,
        average_depth: &[f64],
        surface_area: &[f64],
    ) -> Option<fast_unsteady_bundle::restart::CurveNumberRestart> {
        use fast_unsteady_bundle::restart::CurveNumberRestart;
        if !matches!(self.loss.method, Method::CurveNumber { .. })
            || average_depth.len() < self.accepted.len()
            || surface_area.len() < self.accepted.len()
        {
            return None;
        }
        let field = |f: fn(&CellState) -> f64| self.accepted.iter().map(|c| f(&c)).collect();
        Some(CurveNumberRestart {
            infiltration_rate: field(|c| c.rate),
            infiltrated: field(|c| c.infiltrated),
            excess: field(|c| c.excess),
            rainfall: field(|c| c.rainfall),
            dry_seconds: field(|c| c.dry_seconds),
            surface: self
                .accepted
                .iter()
                .enumerate()
                .map(|(cell, c)| {
                    let mut values = [0.0; 10];
                    values[CurveNumberRestart::AVERAGE_DEPTH] = average_depth[cell];
                    values[CurveNumberRestart::EXCESS_RATE] = c.excess_rate;
                    values[CurveNumberRestart::EXCESS_TOTAL] = c.excess_total;
                    values[CurveNumberRestart::EXCESS_FLOW] = c.excess_rate * surface_area[cell];
                    values
                })
                .collect(),
        })
    }

    /// The reported `Cell Cumulative Infiltration Depth` per physical cell, inches: native
    /// scales the depth by the pervious fraction times 12, then rounds to binary32. Under
    /// [`CN_ROUNDING_NATIVE_ENV`] the depth is scaled by 12, then by the pervious fraction.
    pub fn cumulative_infiltration_inches(&self) -> impl Iterator<Item = f32> + '_ {
        let native_rounding = self.loss.native_rounding;
        self.accepted
            .iter()
            .zip(&self.loss.pervious)
            .map(move |(state, &pervious)| {
                if native_rounding {
                    ((state.infiltrated * 12.0) * pervious) as f32
                } else {
                    ((pervious * 12.0) * state.infiltrated) as f32
                }
            })
    }

    pub fn accept_trial(&mut self) {
        std::mem::swap(&mut self.accepted, &mut self.trial);
    }

    /// Replace the accepted curve-number state with a restart's, per physical cell: rainfall,
    /// infiltrated depth and excess since the last reset, the dry-period time and the running
    /// excess total. The trial state is rebuilt by the next step.
    pub fn restore_curve_number(
        &mut self,
        saved: &fast_unsteady_bundle::restart::CurveNumberRestart,
    ) -> Result<(), String> {
        if !matches!(self.loss.method, Method::CurveNumber { .. }) {
            return Err(
                "the restart carries curve-number loss state but the area's layer is not curve \
                 number"
                    .into(),
            );
        }
        if saved.cells() != self.accepted.len() {
            return Err(format!(
                "the restart carries loss state for {} cells, the area has {}",
                saved.cells(),
                self.accepted.len()
            ));
        }
        let mut totals = saved.excess_total().zip(saved.excess_rate());
        self.accepted.try_update(|i, state| {
            let (total, excess_rate) = totals.next().ok_or("the restart ends before its cells")?;
            state.rainfall = saved.rainfall[i];
            state.infiltrated = saved.infiltrated[i];
            state.excess = saved.excess[i];
            state.dry_seconds = saved.dry_seconds[i];
            state.excess_total = total;
            state.rate = saved.infiltration_rate[i];
            state.excess_rate = excess_rate;
            Ok(())
        })
    }

    /// Replace the accepted curve-number state with a device evaluation's, per physical cell.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn set_accepted_curve_number(
        &mut self,
        rainfall: &[f64],
        infiltrated: &[f64],
        excess: &[f64],
        dry_seconds: &[f64],
        excess_total: &[f64],
    ) -> Result<(), String> {
        let n = self.accepted.len();
        if [
            rainfall.len(),
            infiltrated.len(),
            excess.len(),
            dry_seconds.len(),
            excess_total.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err("device infiltration state disagrees with the cell count".into());
        }
        self.accepted.try_update(|i, state| {
            state.rainfall = rainfall[i];
            state.infiltrated = infiltrated[i];
            state.excess = excess[i];
            state.dry_seconds = dry_seconds[i];
            state.excess_total = excess_total[i];
            Ok(())
        })
    }

    /// Replace the accepted curve-number last-step rates (infiltration and excess, ft/s) with a
    /// device evaluation's, per physical cell, for restart checkpoint writing.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn set_accepted_curve_number_rates(
        &mut self,
        rate: &[f64],
        excess_rate: &[f64],
    ) -> Result<(), String> {
        let n = self.accepted.len();
        if rate.len() != n || excess_rate.len() != n {
            return Err("device infiltration rates disagree with the cell count".into());
        }
        self.accepted.try_update(|i, state| {
            state.rate = rate[i];
            state.excess_rate = excess_rate[i];
            Ok(())
        })
    }

    /// Infiltrated depth since the last reset, per physical cell, ft.
    pub fn cumulative_depth_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.infiltrated)
    }

    /// Running sum of the step excess, per physical cell, ft.
    pub fn cumulative_excess_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.excess_total)
    }

    /// Deficit and constant: the moisture deficit per physical cell, ft.
    pub fn deficit_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.deficit)
    }

    /// Deficit and constant: running sum of percolation, per physical cell, ft.
    pub fn cumulative_percolation_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.percolated)
    }

    /// Deficit-and-constant percolation as reported at the base output interval, inches: scaled
    /// by the pervious fraction as the infiltration depth is ([`Self::cumulative_infiltration_inches`]).
    /// With `f = 1` this is `12 x depth` exactly.
    pub(crate) fn cumulative_percolation_inches(&self) -> Option<impl Iterator<Item = f32> + '_> {
        let native_rounding = self.loss.native_rounding;
        self.loss.is_deficit_constant().then(|| {
            self.cumulative_percolation_ft()
                .zip(&self.loss.pervious)
                .map(move |(depth, &pervious)| {
                    if native_rounding {
                        ((depth * 12.0) * pervious) as f32
                    } else {
                        ((pervious * 12.0) * depth) as f32
                    }
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 120.0;

    fn run(p: &Parameters, reset: f64, rains: &[f64]) -> Vec<(f64, CellState)> {
        let mut state = CellState::default();
        rains
            .iter()
            .map(|&rain| {
                let rate = state.step(p, reset, 1.0, rain / DT, DT);
                (rate * DT, state)
            })
            .collect()
    }

    /// One accepted loss step of `rain` ft/s on every cell; returns the excess rates.
    fn advance(state: &mut LossState<'_>, rain: f64, seconds: f64) -> Vec<f64> {
        let mut rates = vec![rain; state.accepted.len()];
        state.route_trial(seconds, &mut rates).unwrap();
        state.accept_trial();
        rates
    }

    /// The curve-number record a restart file carries for `state` (the last step's rate is not
    /// part of the restored state).
    fn restart_record(state: &LossState<'_>) -> fast_unsteady_bundle::restart::CurveNumberRestart {
        use fast_unsteady_bundle::restart::CurveNumberRestart;
        let field = |f: fn(&CellState) -> f64| state.accepted.iter().map(|c| f(&c)).collect();
        CurveNumberRestart {
            infiltration_rate: vec![0.0; state.accepted.len()],
            infiltrated: field(|c| c.infiltrated),
            excess: field(|c| c.excess),
            rainfall: field(|c| c.rainfall),
            dry_seconds: field(|c| c.dry_seconds),
            surface: state
                .accepted
                .iter()
                .map(|c| {
                    let mut values = [0.0; 10];
                    values[CurveNumberRestart::EXCESS_TOTAL] = c.excess_total;
                    values
                })
                .collect(),
        }
    }

    /// A storm saved mid-pause and continued from the restart record gives the continuous run's
    /// losses bitwise, through a reset the saved dry-period time brings forward.
    #[test]
    fn a_mid_storm_restart_continues_the_curve_number_loss_bitwise() {
        let layer = || InfiltrationLoss {
            method: Method::CurveNumber {
                cells: [75.0, 92.0, 60.0]
                    .iter()
                    .map(|&cn| Parameters::native(cn, 0.2, 0.05))
                    .collect(),
                reset_seconds: 1800.0,
            },
            // A pervious, a partly pervious and an impervious cell.
            pervious: vec![1.0, 0.6, 0.0],
            native_rounding: true,
        };
        let seconds = 600.0;
        // Rain on steps 0-4 and 9-13, a pause on steps 5-8: the reset (more than 1800 s dry)
        // falls on step 8.
        let rain = |step: usize| {
            if (5..9).contains(&step) {
                0.0
            } else {
                (1.0 + step as f64 * 0.25) / 12.0 / 3600.0
            }
        };
        let steps = 14;
        let continuous_layer = layer();
        let mut continuous = continuous_layer.state();
        let mut states = Vec::new();
        let expected: Vec<_> = (0..steps)
            .map(|step| {
                let rates = advance(&mut continuous, rain(step), seconds);
                states.push(continuous.accepted.clone());
                rates
            })
            .collect();
        assert!(states[7].at(0).rainfall > 0.0 && states[8].at(0).rainfall == 0.0);

        // Saved after step 6, 1200 s into the pause.
        let saved_at = 7;
        let first_layer = layer();
        let mut first = first_layer.state();
        for step in 0..saved_at {
            advance(&mut first, rain(step), seconds);
        }
        let record = restart_record(&first);
        assert_eq!(record.dry_seconds[..2], [1200.0; 2]);

        let continued = |record: &fast_unsteady_bundle::restart::CurveNumberRestart| {
            let resumed_layer = layer();
            let mut resumed = resumed_layer.state();
            resumed.restore_curve_number(record).unwrap();
            let rates: Vec<_> = (saved_at..steps)
                .map(|step| advance(&mut resumed, rain(step), seconds))
                .collect();
            (rates, resumed.accepted.clone())
        };
        let (rates, last) = continued(&record);
        assert_eq!(rates, expected[saved_at..]);
        assert_eq!(last, continuous.accepted);

        // Each restored quantity matters: a record without its dry-period time misses the
        // reset, and one without its rainfall misses the excess.
        let mut no_timer = record.clone();
        no_timer.dry_seconds.fill(0.0);
        assert_ne!(continued(&no_timer).0, expected[saved_at..]);
        let mut no_rain = record.clone();
        no_rain.rainfall.fill(0.0);
        no_rain.dry_seconds.fill(0.0);
        assert_ne!(continued(&no_rain).1, continuous.accepted);

        // A record for another cell count, or for a layer that is not curve number, refuses.
        let mut short = record.clone();
        short.rainfall.pop();
        assert!(layer().state().restore_curve_number(&short).is_err());
        let deficit = InfiltrationLoss {
            method: Method::DeficitConstant {
                cells: vec![DeficitParameters::new(1.0, 2.0, 0.1); 3],
            },
            pervious: vec![1.0; 3],
            native_rounding: true,
        };
        assert!(deficit.state().restore_curve_number(&record).is_err());
    }

    /// The written record carries the last step's rates beside the restored state, and reads
    /// back into a state that continues bitwise; another method writes none.
    #[test]
    fn the_curve_number_restart_record_carries_the_last_step() {
        use fast_unsteady_bundle::restart::CurveNumberRestart;
        let layer = InfiltrationLoss {
            method: Method::CurveNumber {
                cells: [75.0, 92.0]
                    .iter()
                    .map(|&cn| Parameters::native(cn, 0.2, 0.05))
                    .collect(),
                reset_seconds: 3600.0,
            },
            pervious: vec![1.0, 0.6],
            native_rounding: true,
        };
        let mut state = layer.state();
        let rain = 2.0 / 12.0 / 3600.0;
        let mut excess = Vec::new();
        for _ in 0..20 {
            excess = advance(&mut state, rain, 120.0);
        }
        let depth = [1.5, 0.25];
        let area = [6.0e4, 2.5e4];
        let record = state.curve_number_restart(&depth, &area).unwrap();
        for cell in 0..2 {
            let s = state.accepted.at(cell);
            assert!(s.rate > 0.0 && excess[cell] > 0.0);
            assert_eq!(record.infiltration_rate[cell], s.rate);
            assert_eq!(
                record.surface[cell][CurveNumberRestart::AVERAGE_DEPTH],
                depth[cell]
            );
            assert_eq!(
                record.surface[cell][CurveNumberRestart::EXCESS_RATE],
                excess[cell]
            );
            assert_eq!(
                record.surface[cell][CurveNumberRestart::EXCESS_TOTAL],
                s.excess_total
            );
            assert_eq!(
                record.surface[cell][CurveNumberRestart::EXCESS_FLOW],
                excess[cell] * area[cell]
            );
            for unused in [0, 1, 2, 4, 5, 6] {
                assert_eq!(record.surface[cell][unused], 0.0);
            }
        }
        let mut resumed = layer.state();
        resumed.restore_curve_number(&record).unwrap();
        assert_eq!(resumed.accepted, state.accepted);
        assert_eq!(
            advance(&mut resumed, rain, 120.0),
            advance(&mut state, rain, 120.0)
        );
        let deficit = InfiltrationLoss {
            method: Method::DeficitConstant {
                cells: vec![DeficitParameters::new(1.0, 2.0, 0.1); 2],
            },
            pervious: vec![1.0; 2],
            native_rounding: true,
        };
        assert!(
            deficit
                .state()
                .curve_number_restart(&depth, &area)
                .is_none()
        );
    }

    #[test]
    fn curve_number_is_clamped_and_converted() {
        let low = Parameters::new(25.0, 0.2, 0.0);
        let thirty = Parameters::new(30.0, 0.2, 0.0);
        assert_eq!(low.retention, thirty.retention);
        assert_eq!(low.abstraction, thirty.abstraction);
        let full = Parameters::new(100.0, 0.2, 1.2);
        assert_eq!(full.retention, 0.0);
        assert_eq!(full.minimum_rate, 1.2_f32 as f64 / 12.0 / 3600.0);
        let cn = Parameters::new(80.0, 0.05, 0.0);
        assert_eq!(cn.retention, (1000.0 / 80.0 - 10.0) / 12.0);
        assert_eq!(cn.abstraction, f64::from(0.05_f32) * cn.retention);
    }

    #[test]
    fn abstraction_infiltrates_all_then_scs_excess() {
        let p = Parameters::new(88.0, 0.2, 0.0);
        let step = 1.0 / 15.0 / 12.0;
        let steps = run(&p, 86400.0, &[step; 15]);
        let mut rainfall = 0.0;
        for (loss, state) in &steps {
            rainfall += step;
            if rainfall <= p.abstraction {
                assert_eq!(*loss, step);
                assert_eq!(state.excess, 0.0);
            }
            assert!((state.excess_total - (state.rainfall - state.infiltrated)).abs() < 1e-15);
        }
        let last = steps.last().unwrap().1;
        let available = last.rainfall - p.abstraction;
        let scs = available * available / (available + p.retention);
        assert!((last.excess - scs).abs() < 1e-12);
        // 1 inch on CN 88 leaves 0.2530 in of excess.
        assert!((12.0 * last.excess - 0.2530).abs() < 1e-4);
    }

    #[test]
    fn minimum_rate_floor_and_rain_cap() {
        // Floor above the rain rate: everything infiltrates (cap at P x (1 / dt)).
        let p = Parameters::new(100.0, 0.0, 3.0);
        let rain = 2.0 / 12.0 / 3600.0 * DT;
        let rate = rain / DT;
        let capped = (rate * DT) * (1.0 / DT);
        let residual = excess_rate(rate, 1.0, capped) * DT;
        for (step, (loss, state)) in run(&p, 3600.0, &[rain; 5]).into_iter().enumerate() {
            assert_eq!(loss, capped * DT);
            // Only the rounding of the reciprocal cap can reach the surface.
            assert_eq!(state.excess_total, residual * (step + 1) as f64);
            assert!(state.excess_total < 1e-17);
        }
        // Floor below the rain rate but above the SCS rate.
        let p = Parameters::new(99.0, 0.0, 1.0);
        let steps = run(&p, 3600.0, &[rain; 15]);
        let (loss, _) = steps.last().unwrap();
        assert_eq!(*loss, p.minimum_rate * DT);
    }

    fn deficit_run(p: &DeficitParameters, rates: &[f64]) -> Vec<(f64, CellState)> {
        let mut state = CellState {
            deficit: p.initial,
            ..CellState::default()
        };
        rates
            .iter()
            .map(|&rate| (state.deficit_step(p, 1.0, rate, DT), state))
            .collect()
    }

    const TWO_IN_PER_HOUR: f64 = 2.0 / 12.0 / 3600.0;

    #[test]
    fn deficit_constant_units_are_native_multiplications() {
        assert_eq!(INCHES_TO_FEET, 1.0 / 12.0);
        assert_eq!(INCHES_PER_HOUR_TO_FEET_PER_SECOND, 1.0 / 43200.0);
        let p = DeficitParameters::new(0.6, 0.4, 0.1);
        assert_eq!(p.initial, f64::from(0.6_f32) * (1.0 / 12.0));
        assert_eq!(p.maximum, f64::from(0.4_f32) * (1.0 / 12.0));
        assert_eq!(p.rate, f64::from(0.1_f32) * (1.0 / 43200.0));
        // A multiplication by 1/12 is not always the division by 12.
        assert_ne!(
            (0..1000)
                .map(|i| i as f32 * 0.01)
                .filter(|&v| f64::from(v) * INCHES_TO_FEET != f64::from(v) / 12.0)
                .count(),
            0
        );
    }

    #[test]
    fn deficit_fills_then_infiltrates_at_the_constant_rate() {
        let p = DeficitParameters::new(0.1, 0.5, 0.2);
        let steps = deficit_run(&p, &[TWO_IN_PER_HOUR; 30]);
        // While the deficit per second exceeds the rain rate, all of the rain infiltrates.
        assert_eq!(steps[0].0, TWO_IN_PER_HOUR);
        assert_eq!(steps[0].1.percolated, 0.0);
        // Once filled, the loss is the constant rate, percolated at the same rate.
        let (rate, last) = steps.last().unwrap();
        assert!((rate - p.rate).abs() < 1e-18, "{rate} vs {}", p.rate);
        assert!(last.deficit.abs() < 1e-15);
        for (step, (rate, state)) in steps.iter().enumerate() {
            assert!(*rate <= TWO_IN_PER_HOUR);
            // Mass: infiltration less percolation is the deficit that was filled, and rain is
            // infiltration plus excess.
            let filled = p.initial - state.deficit;
            assert!((state.infiltrated - state.percolated - filled).abs() < 1e-15);
            let rain = TWO_IN_PER_HOUR * DT * (step + 1) as f64;
            assert!((state.excess_total + state.infiltrated - rain).abs() < 1e-15);
        }
    }

    #[test]
    fn rate_above_the_rain_rate_takes_all_of_it() {
        let p = DeficitParameters::new(0.0, 0.0, 3.0);
        let rain = 1.0 / 32_768.0;
        for (index, (rate, state)) in deficit_run(&p, &[rain; 10]).into_iter().enumerate() {
            assert_eq!(rate, rain);
            assert_eq!(state.excess_total, 0.0);
            assert_eq!(state.deficit, 0.0);
            let expected = rain * DT * (index + 1) as f64;
            assert!((state.percolated - expected).abs() < 1e-16);
        }
    }

    #[test]
    fn deficit_constant_zero_rate_limits_loss_to_initial_deficit() {
        let p = DeficitParameters::new(0.075, 0.5, 0.0);
        let steps = deficit_run(&p, &[TWO_IN_PER_HOUR; 5]);
        let (last_rate, last) = steps.last().unwrap();
        assert_eq!(*last_rate, 0.0);
        assert_eq!(last.deficit, 0.0);
        assert_eq!(last.percolated, 0.0);
        assert!((last.infiltrated - p.initial).abs() < 1e-16);
    }

    #[test]
    fn deficit_constant_saturated_start_passes_the_constant_rate_through() {
        let p = DeficitParameters {
            initial: 0.0,
            maximum: 0.5,
            rate: 1.0 / 65_536.0,
        };
        let (rate, state) = deficit_run(&p, &[TWO_IN_PER_HOUR])[0];
        assert_eq!(rate, p.rate);
        assert_eq!(state.deficit, 0.0);
        assert_eq!(state.infiltrated, p.rate * DT);
        assert_eq!(state.percolated, state.infiltrated);
    }

    #[test]
    fn deficit_constant_dry_steps_preserve_soil_state_without_evapotranspiration() {
        for initial in [0.0, 1.0 / 32.0] {
            let p = DeficitParameters {
                initial,
                maximum: 0.5,
                rate: 1.0 / 65_536.0,
            };
            let steps = deficit_run(&p, &[TWO_IN_PER_HOUR, 0.0, 0.0, TWO_IN_PER_HOUR]);
            for (rate, state) in &steps[1..3] {
                assert_eq!(*rate, 0.0);
                assert_eq!(*state, steps[0].1);
            }
            assert_eq!(steps[0].0, steps[3].0);
        }
    }

    #[test]
    fn evapotranspiration_from_the_soil_grows_the_deficit_up_to_its_maximum() {
        // Deficits of 0.5 of at most 2 in, and 0.5 of 0.5 in, drying by 0.2 in per step.
        let layer =
            InfiltrationLoss::fully_pervious_deficit_constant(&[[0.5, 2.0, 0.1], [0.5, 0.5, 0.1]]);
        let mut state = layer.state();
        let soil = [0.2 / 12.0 / DT; 2];
        for _ in 0..3 {
            let mut rates = [0.0; 2];
            state
                .route_trial_drying(DT, &mut rates, Some(&soil))
                .unwrap();
            assert_eq!(rates, [0.0; 2]);
            state.accept_trial();
        }
        assert!((state.accepted.at(0).deficit - 1.1 / 12.0).abs() < 1e-15);
        assert_eq!(state.accepted.at(1).deficit, 0.5 * INCHES_TO_FEET);
        assert!(state.accepted.iter().all(|cell| cell.percolated == 0.0));

        let curve = InfiltrationLoss::fully_pervious_curve_numbers(&[70.0, 70.0]);
        let refused = curve
            .state()
            .route_trial_drying(DT, &mut [0.0; 2], Some(&soil));
        assert!(refused.is_err());
    }

    #[test]
    fn deficit_constant_percolation_reciprocal_retains_the_positive_rounding() {
        let first = (1.0_f64 / (256.0 * DT)).to_bits();
        let rain = (first..first + 128)
            .map(f64::from_bits)
            .find(|&rate| {
                let depth = rate * DT;
                (depth * (1.0 / DT)) * DT < depth
            })
            .expect("a below-capacity rate that distinguishes the drainage roundings");
        let p = DeficitParameters::new(0.0, 0.5, 3.0);
        let (rate, state) = deficit_run(&p, &[rain])[0];
        assert!(rate < rain);
        assert_eq!(state.deficit, 0.0);
        assert_eq!(state.excess_total, (rain - rate) * DT);
    }

    #[test]
    fn deficit_above_maximum_is_clamped_through_percolation() {
        let p = DeficitParameters::new(0.6, 0.4, 0.1);
        let (rate, state) = deficit_run(&p, &[0.0])[0];
        assert_eq!(rate, 0.0);
        assert_eq!(state.deficit, p.maximum);
        assert_eq!(state.percolated, ((p.initial - p.maximum) / DT) * DT);
        // A dry step at zero deficit infiltrates nothing.
        let p = DeficitParameters::new(0.0, 0.4, 0.1);
        let (rate, state) = deficit_run(&p, &[0.0])[0];
        assert_eq!((rate, state.deficit, state.percolated), (0.0, 0.0, 0.0));
    }

    fn green_ampt_run(p: &GreenAmptParameters, rates: &[f64]) -> Vec<(f64, CellState)> {
        let mut state = CellState::default();
        rates
            .iter()
            .map(|&rate| (state.green_ampt_step(p, 1.0, rate, DT), state))
            .collect()
    }

    #[test]
    fn green_ampt_ponded_depth_solves_the_implicit_form() {
        let p = GreenAmptParameters::new(6.0, 0.3, 0.2, 0.46, 0.05, 0.25);
        assert_eq!(
            p.suction_deficit,
            f64::from(6.0_f32) * INCHES_TO_FEET * (f64::from(0.46_f32) - f64::from(0.2_f32))
        );
        let k = p.conductivity * DT;
        for f0 in [0.0, 1e-6, 0.01, 0.1, 1.0, 10.0] {
            let f1 = p.ponded_depth(p.suction_deficit, f0, DT);
            let s = p.suction_deficit;
            let g = (f1 - f0) - s * ((s + f1) / (s + f0)).ln() - k;
            assert!(g.abs() <= 1e-15 * (1.0 + f1), "{f0}: residual {g}");
            assert!(f1 >= f0 + k, "{f0}");
        }
        // No suction deficit: the conductivity alone.
        let saturated = GreenAmptParameters::new(6.0, 0.3, 0.46, 0.46, 0.05, 0.25);
        // At saturation the initial water drains at the saturated conductivity.
        assert_eq!(saturated.drainage, saturated.conductivity);
        assert_eq!(
            saturated.ponded_depth(saturated.suction_deficit, 0.25, DT),
            0.25 + saturated.conductivity * DT
        );
    }

    /// Cell 0 of the loam fixture of the 7.0.2 comparison (authored suction 6 in, 0.3 in/hr,
    /// water contents 0.20 and 0.46; the compiled binary32 values below) under 2 in/hr of rain:
    /// four steps take all of the rain, then the capacity (native cumulative-depth increments
    /// 0.0624045 and 0.0538386 in, binary32).
    #[test]
    fn green_ampt_loam_follows_the_native_increments() {
        let p = GreenAmptParameters::new(
            6.0,
            f32::from_bits(0x3e99_9c92),
            f32::from_bits(0x3e4c_ca4b),
            f32::from_bits(0x3eeb_81e6),
            f32::from_bits(0x3d4c_ca4b),
            0.25,
        );
        let steps = green_ampt_run(&p, &[TWO_IN_PER_HOUR; 6]);
        let inches: Vec<f64> = steps.iter().map(|(rate, _)| rate * DT * 12.0).collect();
        for step in &inches[..4] {
            assert!((step - 2.0 / 30.0).abs() < 1e-12, "{step}");
        }
        assert!((inches[4] - 0.0624045).abs() < 1e-6, "{}", inches[4]);
        assert!((inches[5] - 0.0538386).abs() < 1e-6, "{}", inches[5]);
        for (step, (_, state)) in steps.iter().enumerate() {
            let rain = TWO_IN_PER_HOUR * DT * (step + 1) as f64;
            assert!((state.infiltrated + state.excess_total - rain).abs() < 1e-15);
        }
    }

    /// Cell 0 of the near-saturation fixture (initial water content 0.44 of 0.46, residual 0.05,
    /// pore-size index 0.25) under 2 in/hr of rain: the native 7.0.2 cumulative-depth increments
    /// (binary32 differences, inches). The ponded form alone falls short from the second step
    /// (0.0273471 in against 0.0287318 in); the drainage below the front closes it.
    #[test]
    fn green_ampt_near_saturation_follows_the_native_increments() {
        let p = GreenAmptParameters::new(
            6.0,
            f32::from_bits(0x3e99_9c92),
            0.439_960_3,
            f32::from_bits(0x3eeb_81e6),
            f32::from_bits(0x3d4c_ca4b),
            0.25,
        );
        let native = [
            0.0558921, 0.0287318, 0.0241426, 0.0217560, 0.0202284, 0.0191430, 0.0183209, 0.0176705,
            0.0171395, 0.0166955, 0.0163171, 0.0159898, 0.0157031, 0.0154492, 0.0152224,
        ];
        let steps = green_ampt_run(&p, &[TWO_IN_PER_HOUR; 15]);
        for (n, ((rate, _), expected)) in steps.iter().zip(native).enumerate() {
            let inches = rate * DT * 12.0;
            assert!(
                (inches - expected).abs() < 3e-7,
                "step {n}: {inches} vs {expected}"
            );
        }
        let drained = steps[14].1.drained;
        assert!((drained - 15.0 * p.drainage * DT).abs() < 1e-15);
    }

    /// Cell 0 of four 7.0.2 runs whose rain pauses and returns: the native cumulative-depth
    /// increments (binary32 differences, inches) after the pause. The first three stop raining
    /// between the bursts; in the last, 38 steps of rain below the conductivity separate them, and
    /// its second front joins the first.
    #[test]
    fn green_ampt_follows_the_native_increments_after_a_pause() {
        let loam = 0x3e4c_ca4b;
        let near_saturation = 0x3ee1_427a;
        let k03 = 0x3e99_9c92;
        let k10 = 0x3f80_0000;
        let full = 2.0 / 30.0;
        let third = full / 3.0;
        let storm = 0.078_909_55;
        let drizzle = 0.002_630_32;
        type Case<'a> = (u32, u32, &'a [(usize, f64)], &'a [f64]);
        let cases: [Case; 4] = [
            (
                k03,
                near_saturation,
                &[(3, full), (8, 0.0), (1, third), (3, full)],
                &[0.0222222, 0.0261102, 0.0228648, 0.0209635],
            ),
            (
                k10,
                near_saturation,
                &[(3, full), (8, 0.0), (1, third), (3, full)],
                &[0.0222222, 0.0666667, 0.0666667, 0.0612212],
            ),
            (
                k03,
                loam,
                &[(5, full), (4, 0.0), (1, third), (5, full)],
                &[
                    0.0222223, 0.0666667, 0.0597214, 0.0452080, 0.0388464, 0.0350503,
                ],
            ),
            (
                k03,
                loam,
                &[(10, storm), (38, drizzle), (20, storm)],
                &[
                    0.0789094, 0.0580862, 0.0430133, 0.0366397, 0.0328857, 0.0303419, 0.0284745,
                    0.0270299, 0.0258702, 0.0249132, 0.0241061, 0.0234140, 0.0228118, 0.0222818,
                    0.0218104, 0.0213881, 0.0210063, 0.0206596, 0.0203422, 0.0200509,
                ],
            ),
        ];
        for (case, (conductivity, initial, rain, native)) in cases.into_iter().enumerate() {
            let p = GreenAmptParameters::new(
                6.0,
                f32::from_bits(conductivity),
                f32::from_bits(initial),
                f32::from_bits(0x3eeb_81e6),
                f32::from_bits(0x3d4c_ca4b),
                0.25,
            );
            let rates: Vec<f64> = rain
                .iter()
                .flat_map(|&(steps, inches)| vec![inches / (12.0 * DT); steps])
                .collect();
            let steps = green_ampt_run(&p, &rates);
            let after = &steps[steps.len() - native.len()..];
            for (n, ((rate, _), expected)) in after.iter().zip(native).enumerate() {
                let inches = rate * DT * 12.0;
                assert!(
                    (inches - expected).abs() < 4e-6,
                    "case {case} step {n}: {inches} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn green_ampt_dry_steps_infiltrate_nothing_and_recover_capacity() {
        let p = GreenAmptParameters::new(10.5, 0.03, 0.28, 0.43, 0.09, 0.15);
        // Dry steps before any rain leave the state as it is.
        assert_eq!(
            green_ampt_run(&p, &[0.0; 3])[2],
            (0.0, CellState::default())
        );

        let mut rates = vec![TWO_IN_PER_HOUR; 10];
        rates.extend([0.0; 20]);
        rates.push(TWO_IN_PER_HOUR);
        let steps = green_ampt_run(&p, &rates);
        let wet = steps[9].1;
        assert_eq!(wet.fronts, Fronts::Single);
        let mut moisture = p.saturated;
        for (step, (rate, state)) in steps[10..30].iter().enumerate() {
            assert_eq!(*rate, 0.0);
            assert_eq!(
                (state.infiltrated, state.excess_total),
                (wet.infiltrated, wet.excess_total)
            );
            // The initial water drains on dry steps as on wet ones.
            let drained = p.drainage * DT * (11 + step) as f64;
            assert!((state.drained - drained).abs() < 1e-15);
            assert_eq!(state.fronts, Fronts::Redistributing);
            assert!(state.moisture < moisture && state.moisture > p.initial);
            moisture = state.moisture;
        }
        // The second front starts with more capacity than the first had left, and the cumulative
        // depth goes on from the first storm's.
        let (rate, state) = steps[30];
        assert_eq!(state.fronts, Fronts::Second);
        assert!(rate > steps[9].0);
        assert_eq!(state.second, rate * DT);
        assert_eq!(state.infiltrated, wet.infiltrated + rate * DT);
    }

    #[test]
    fn green_ampt_rain_below_the_conductivity_is_a_pause_that_infiltrates() {
        let p = GreenAmptParameters::new(6.0, 0.3, 0.2, 0.46, 0.05, 0.25);
        let drizzle = 0.5 * p.conductivity;
        let mut rates = vec![TWO_IN_PER_HOUR; 10];
        rates.extend([drizzle; 10]);
        let wet = green_ampt_run(&p, &rates);
        rates[10..].fill(0.0);
        let dry = green_ampt_run(&p, &rates);
        for (step, (rate, state)) in wet[10..].iter().enumerate() {
            assert_eq!(*rate, drizzle);
            assert_eq!(state.fronts, Fronts::Redistributing);
            assert_eq!(state.excess_total, wet[9].1.excess_total);
            // The rain that enters keeps the content above that of a dry pause.
            assert!(state.moisture > dry[10 + step].1.moisture);
        }
    }

    /// Near saturation the drainage empties the first front during a long pause: its content is
    /// then the initial one, and the rain that follows starts a front of its own.
    #[test]
    fn green_ampt_front_that_drains_empty_starts_over() {
        let p = GreenAmptParameters::new(6.0, 1.0, 0.44, 0.46, 0.05, 0.25);
        let mut rates = vec![TWO_IN_PER_HOUR; 3];
        rates.extend([0.0; 40]);
        rates.extend([TWO_IN_PER_HOUR; 3]);
        let steps = green_ampt_run(&p, &rates);
        let empty = steps[42].1;
        assert_eq!(empty.moisture, p.initial);
        assert_eq!(empty.drained, empty.infiltrated);
        // The new front meets no water of the first, so the two join at once. Its first step loses
        // nothing to drainage, which still belonged to the empty first front.
        let (rate, state) = steps[43];
        assert_eq!(rate, steps[0].0);
        assert_eq!(state.fronts, Fronts::Single);
        assert!((state.infiltrated - state.drained - rate * DT).abs() < 1e-15);
        for (_, state) in &steps[44..] {
            assert_eq!(state.fronts, Fronts::Single);
        }
    }

    /// The second front joins the first once it has come as deep, and the one front then holds
    /// the water of both.
    #[test]
    fn green_ampt_fronts_join_and_keep_their_water() {
        let p = GreenAmptParameters::new(6.0, 0.3, 0.2, 0.46, 0.05, 0.25);
        let mut rates = vec![TWO_IN_PER_HOUR; 3];
        rates.extend([0.0; 4]);
        rates.extend([TWO_IN_PER_HOUR; 60]);
        let steps = green_ampt_run(&p, &rates);
        assert_eq!(steps[7].1.fronts, Fronts::Second);
        let joined = (7..steps.len())
            .find(|&k| steps[k].1.fronts == Fronts::Single)
            .expect("the fronts join");
        for (k, (_, state)) in steps.iter().enumerate().skip(7) {
            assert_eq!(state.fronts == Fronts::Single, k >= joined);
            let drained = p.drainage * DT * (k + 1) as f64;
            assert!((state.drained - drained).abs() < 1e-14, "{k}");
        }
    }

    #[test]
    fn native_min_max_operand_order() {
        assert_eq!(maxsd(-0.0, 0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(maxsd(0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(minsd(1.0, 2.0), 1.0);
        assert_eq!(minsd(2.0, 2.0), 2.0);
    }

    #[test]
    fn an_empty_minimum_rate_sets_no_floor() {
        for ruleset in [RuleSet::Hecras66, RuleSet::Hecras70] {
            for rounding in [false, true] {
                let rate = |rate| minimum_rate_in_per_hour(rate, ruleset, rounding);
                assert_eq!(rate(-9999.0), 0.0);
                assert_eq!(rate(0.0), 0.0);
                assert_eq!(rate(0.25), 0.25);
            }
        }
    }

    #[test]
    fn no_data_rules_apply_only_under_the_assumption_switch() {
        // A negative minimum rate that is not the empty value: refused (kept negative) by default
        // under 7.0, no floor when assumed.
        for bad in [-0.5, -9998.0, -10000.0] {
            assert_eq!(minimum_rate_in_per_hour(bad, RuleSet::Hecras70, false), bad);
            assert_eq!(minimum_rate_in_per_hour(bad, RuleSet::Hecras70, true), 0.0);
        }
        // A NaN reset time: refused by default, never reached when assumed.
        assert_eq!(assumed_reset_hours(f32::NAN, false), None);
        assert_eq!(assumed_reset_hours(f32::NAN, true), Some(f32::INFINITY));
        assert_eq!(assumed_reset_hours(24.0, false), Some(24.0));
        for bad in [0.0, -1.0, f32::INFINITY] {
            assert_eq!(assumed_reset_hours(bad, true), None, "{bad}");
        }
        // An infinite reset time never zeroes a dry cell's storm state.
        let reset_seconds = f64::from(f32::INFINITY) * 3600.0;
        assert!(reset_seconds.is_infinite());
        assert!(1.0e12 + 600.0 <= reset_seconds);
    }

    #[test]
    fn excess_rate_is_floored_at_positive_zero() {
        assert_eq!(excess_rate(1.0, 1.0, 0.25), 0.75);
        let below = excess_rate(1.0, 1.0, 1.0 + f64::EPSILON);
        assert_eq!(below.to_bits(), 0.0_f64.to_bits());
        assert_eq!(excess_rate(1.0, 1.0, 1.0).to_bits(), 0.0_f64.to_bits());
    }

    fn loss_with(pervious: Vec<f64>) -> InfiltrationLoss {
        let cells = vec![Parameters::new(80.0, 0.05, 0.0); pervious.len()];
        InfiltrationLoss {
            method: Method::CurveNumber {
                cells,
                reset_seconds: 86400.0,
            },
            pervious,
            native_rounding: false,
        }
    }

    #[test]
    fn full_pervious_fraction_leaves_the_loss_bitwise_unchanged() {
        // The fraction 1 - (0 / 100) is exactly 1, so the products are exact.
        assert_eq!(1.0 - f64::from(0.0_f32) / 100.0, 1.0);
        let p = Parameters::new(80.0, 0.05, 0.0);
        let loss = loss_with(vec![1.0]);
        assert!(!loss.has_impervious());
        let mut state = loss.state();
        let mut reference = CellState::default();
        for depth in [0.3 / 12.0, 0.4 / 12.0, 0.0, 0.2 / 12.0] {
            let rain = depth / DT;
            // Without the fraction: the curve-number step and `max(rain - rate, +0)`.
            let rate = reference.step(&p, 86400.0, 1.0, rain, DT);
            let excess = rain - rate;
            let expected = if excess > 0.0 { excess } else { 0.0 };
            // The routed state also records the step's rates for a restart file.
            reference.rate = rate;
            reference.excess_rate = expected;
            let mut rates = [rain];
            state.route_trial(DT, &mut rates).unwrap();
            state.accept_trial();
            assert_eq!(state.accepted.at(0), reference);
            assert_eq!(rates[0].to_bits(), expected.to_bits());
        }
        let inches: Vec<f32> = state.cumulative_infiltration_inches().collect();
        assert_eq!(inches, [(12.0 * reference.infiltrated) as f32]);
    }

    #[test]
    fn impervious_part_scales_only_the_infiltration() {
        let p = Parameters::new(80.0, 0.05, 0.0);
        let rain = 0.5 / 12.0 / DT;
        let rate = CellState::default().step(&p, 86400.0, 1.0, rain, DT);
        assert!(rate > 0.0 && rate < rain);
        let loss = loss_with(vec![1.0, 0.25, 0.0, -0.0]);
        assert!(loss.has_impervious());
        let mut state = loss.state();
        let mut rates = [rain; 4];
        state.route_trial(DT, &mut rates).unwrap();
        state.accept_trial();
        // The pervious part sees the gross rain: the loss state matches the fully pervious cell.
        assert_eq!(
            state.accepted.at(1).infiltrated,
            state.accepted.at(0).infiltrated
        );
        assert_eq!(rates[0], rain - rate);
        assert_eq!(rates[1], rain - 0.25 * rate);
        // Fully impervious cells skip the loss: all of the rain is excess.
        for cell in [2, 3] {
            assert_eq!(rates[cell], rain);
            assert_eq!(state.accepted.at(cell).infiltrated, 0.0);
            assert_eq!(state.accepted.at(cell).excess_total, rain * DT);
        }
        let inches: Vec<f32> = state.cumulative_infiltration_inches().collect();
        let depth = state.accepted.at(0).infiltrated;
        assert_eq!(inches[1], ((0.25 * 12.0) * depth) as f32);
        assert_eq!(inches[2], 0.0);
    }

    #[test]
    fn dry_reset_is_strict_and_keeps_the_excess_total() {
        let p = Parameters::new(88.0, 0.2, 0.0);
        let rain = 1.0 / 15.0 / 12.0;
        let mut rains = vec![rain; 15];
        // 1800 s reset: 15 dry steps reach 1800 s, the 16th resets.
        rains.extend([0.0; 16]);
        let steps = run(&p, 1800.0, &rains);
        let wet = steps[14].1;
        assert!(wet.infiltrated > 0.0 && wet.excess > 0.0);
        let held = steps[14 + 15].1;
        assert_eq!(held.dry_seconds, 1800.0);
        assert_eq!(held.infiltrated, wet.infiltrated);
        let reset = steps[14 + 16].1;
        assert_eq!(
            (
                reset.rainfall,
                reset.infiltrated,
                reset.excess,
                reset.dry_seconds
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(reset.excess_total, wet.excess_total);
    }
}

/// The 7.0.2 rounding forms of [`CN_ROUNDING_NATIVE_ENV`] beside the default forms.
#[cfg(test)]
mod rounding_form_tests {
    use super::{
        CellState, IMPERVIOUS_SCALE, INCHES_PER_HOUR_TO_FEET_PER_SECOND, InfiltrationLoss, Method,
        Parameters, RETENTION_OFFSET, RETENTION_SCALE,
    };

    #[test]
    fn native_constants_are_the_stated_binary64_values() {
        assert_eq!(RETENTION_SCALE, 1000.0 / 12.0);
        // One unit in the last place toward zero from the nearest binary64 of -10 / 12.
        let nearest = 10.0_f64 / 12.0;
        assert_eq!(-RETENTION_OFFSET, f64::from_bits(nearest.to_bits() - 1));
        assert_eq!(IMPERVIOUS_SCALE, -0.01);
        assert_eq!(INCHES_PER_HOUR_TO_FEET_PER_SECOND, 1.0 / 43200.0);
    }

    /// `S = (1 / CN) x (1000 / 12) + (-10 / 12)`: CN 100 retains nothing, and CN 80 is five
    /// units in the last place above the default `(1000 / CN - 10) / 12`.
    #[test]
    fn native_parameters_take_the_reciprocal_retention_and_rate() {
        assert_eq!(Parameters::native(100.0, 0.2, 0.0).retention, 0.0);
        let default = Parameters::new(80.0, 0.05, 1.2);
        let native = Parameters::native(80.0, 0.05, 1.2);
        assert!(native.native_rounding && !default.native_rounding);
        assert_eq!(default.retention, (1000.0 / 80.0 - 10.0) / 12.0);
        assert_eq!(native.retention.to_bits(), default.retention.to_bits() + 5);
        assert_eq!(native.abstraction, f64::from(0.05_f32) * native.retention);
        assert_eq!(default.minimum_rate, f64::from(1.2_f32) / 12.0 / 3600.0);
        assert_eq!(
            native.minimum_rate,
            f64::from(1.2_f32) * INCHES_PER_HOUR_TO_FEET_PER_SECOND
        );
    }

    /// Above the initial abstraction the native SCS excess divides by `(Pcum - Ia) + S`, the
    /// default by `(S + Pcum) - Ia`.
    #[test]
    fn scs_denominator_follows_the_parameters() {
        const DT: f64 = 120.0;
        for p in [
            Parameters::new(88.0, 0.2, 0.0),
            Parameters::native(88.0, 0.2, 0.0),
        ] {
            for depth in [0.05, 0.3, 1.0, 2.5] {
                let rain_rate = depth / 12.0 / DT;
                let mut state = CellState::default();
                let rate = state.step(&p, 86400.0, 1.0, rain_rate, DT);
                let rain = rain_rate * DT;
                let per_second = 1.0 / DT;
                let expected = if rain > p.abstraction {
                    let available = rain - p.abstraction;
                    let denominator = if p.native_rounding {
                        available + p.retention
                    } else {
                        (p.retention + rain) - p.abstraction
                    };
                    let scs = available * available / denominator;
                    ((rain - scs) * per_second)
                        .max(p.minimum_rate)
                        .min(rain * per_second)
                } else {
                    rain * per_second
                };
                assert_eq!(rate.to_bits(), expected.to_bits(), "{depth} in");
            }
        }
    }

    /// Below the initial abstraction the Linux form divides by the step. The surface excess it
    /// leaves differs from the default's; above the abstraction the two forms are one.
    #[test]
    fn the_linux_loss_rate_divides_by_the_step_below_the_abstraction() {
        const DT: f64 = 60.0;
        let product = Parameters::new(75.0, 0.2, 0.0);
        let quotient = Parameters {
            divides: true,
            ..product
        };
        let (mut left, mut differ) = ([0; 2], 0);
        for k in 0..1000 {
            let rain_rate = 1e-6 * (1.0 + f64::from(k) / 777.0);
            let rates = [product, quotient].map(|p| {
                let mut state = CellState::default();
                let rate = state.step(&p, 86400.0, 1.0, rain_rate, DT);
                assert_eq!(state.infiltrated, rain_rate * DT);
                (rate, state.excess_total)
            });
            assert_eq!(rates[0].0, (rain_rate * DT) * (1.0 / DT));
            assert_eq!(rates[1].0, (rain_rate * DT) / DT);
            differ += usize::from(rates[0].0 != rates[1].0);
            for (left, (_, excess)) in left.iter_mut().zip(rates) {
                assert!(excess < 1e-19);
                *left += usize::from(excess > 0.0);
            }
        }
        assert!(differ > 0 && left[0] != left[1], "{differ} {left:?}");
        let wet = [product, quotient].map(|p| {
            CellState::default()
                .step(&p, 86400.0, 1.0, 3.0 / 12.0 / DT, DT)
                .to_bits()
        });
        assert_eq!(wet[0], wet[1]);
    }

    /// `f = PI x (-0.01) + 1`; a fully impervious cell has `f = 0` and a fully pervious one 1.
    #[test]
    fn pervious_fraction_takes_the_multiplied_form() {
        for percent in [0.0_f32, 12.5, 37.3, 100.0] {
            let f = f64::from(percent) * IMPERVIOUS_SCALE + 1.0;
            assert!((f - (1.0 - f64::from(percent) / 100.0)).abs() <= f64::EPSILON);
        }
        assert_eq!(100.0 * IMPERVIOUS_SCALE + 1.0, 0.0);
    }

    /// The reported depth is `(depth x 12) x f` with the switch and `(f x 12) x depth` without.
    #[test]
    fn reported_depth_order_follows_the_loss() {
        for native_rounding in [false, true] {
            let loss = InfiltrationLoss {
                method: Method::CurveNumber {
                    cells: vec![Parameters::new(80.0, 0.05, 0.0); 3],
                    reset_seconds: 86400.0,
                },
                pervious: vec![0.1, 0.3, 0.7],
                native_rounding,
            };
            let mut state = loss.state();
            let mut rates = [0.5 / 12.0 / 120.0; 3];
            state.route_trial(120.0, &mut rates).unwrap();
            state.accept_trial();
            let inches: Vec<f32> = state.cumulative_infiltration_inches().collect();
            for (cell, &f) in loss.pervious.iter().enumerate() {
                let depth = state.accepted.at(cell).infiltrated;
                let expected = if native_rounding {
                    (depth * 12.0) * f
                } else {
                    (f * 12.0) * depth
                };
                assert_eq!(inches[cell], expected as f32, "{native_rounding} {cell}");
            }
        }
    }
}
