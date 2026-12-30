//! Courant controls materialized in the pre-solve plan information.

use crate::assumed_rules::AssumedRules;
use fast_unsteady_bundle::hdf::{H5, Value};

const PLAN: &str = "Plan Data/Plan Information";

/// `1`: Courant stepping takes our assumed rules for the ladder and its output, checked against
/// HEC-RAS 7.0.2 results: the ladder climbs to the assumed ladder period, the DSS Adaptive
/// Hydrograph Output and DSS Profile Output rows follow the assumed row rule, a run stops before a
/// step of 0.288 s or less without its own opt-in, and a plan whose Courant bounds HEC-RAS 7.0.2
/// did not run is refused. `0`: the ladder stops at the set doublings and the earlier row rule
/// applies. Unset or empty: as `1` on a plan with a same-mesh connection
/// ([`courant_accept_native`]), as `0` on every other plan.
pub const COURANT_ACCEPT_NATIVE_ENV: &str = "FAST_UNSTEADY_COURANT_ACCEPT_NATIVE";

/// Whether [`COURANT_ACCEPT_NATIVE_ENV`] is set on; a value other than `0`, `1` or empty is an
/// error.
pub fn courant_accept_native_from_env() -> Result<bool, String> {
    crate::env_switch(COURANT_ACCEPT_NATIVE_ENV)
}

/// Whether a Courant run takes the rules of [`COURANT_ACCEPT_NATIVE_ENV`]. A plan with a same-mesh
/// connection takes them unless the variable is `0`: with them stock BaldEagle p06 writes every
/// HEC-RAS 7.0.2 dataset at its native shape, without them 50 of its 246 datasets have another
/// number of rows.
pub fn courant_accept_native(same_mesh: bool) -> Result<bool, String> {
    if same_mesh {
        crate::env_switch_default_on(COURANT_ACCEPT_NATIVE_ENV)
    } else {
        courant_accept_native_from_env()
    }
}

/// Our explanation of the Courant-bounds refusal, in our own words. HEC-RAS 7.0.2 stopped at its
/// data check and computed nothing for such bounds (CH-lt: stock Chippewa_2D p02 with Min Courant
/// 5 and Max Courant 10).
pub const HALF_MAX_MESSAGE: &str = "Min Courant must be below half of Max Courant (an assumption).";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativeCourantControls {
    pub minimum: f64,
    pub maximum: f64,
    pub count_to_double: u32,
    pub max_doublings: u32,
    pub max_halvings: u32,
}

impl NativeCourantControls {
    /// Read the native representative-length and velocity settings when enabled.
    pub fn read(h5: &H5) -> Result<Option<Self>, String> {
        let attrs = h5.attrs(PLAN)?;
        let Some(method) = attrs.get("Computation Time Courant Method") else {
            return Ok(None);
        };
        if method.as_text() != Some("Representative Length/Velocity") {
            return Err(format!("{PLAN}: unsupported Courant method {method:?}"));
        }
        let float = |name: &str| {
            attrs
                .get(name)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{PLAN}: invalid {name}"))
        };
        let count = |name: &str| {
            attrs
                .get(name)
                .and_then(Value::as_i64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("{PLAN}: invalid {name}"))
        };
        let settings = Self {
            minimum: float("Computation Time Step Min Courant")?,
            maximum: float("Computation Time Step Max Courant")?,
            count_to_double: count("Computation Time Step Count To Double")?,
            max_doublings: count("Computation Time Step Max Doubling")?,
            max_halvings: count("Computation Time Step Max Halving")?,
        };
        if settings.minimum < 0.0 || settings.maximum <= settings.minimum {
            return Err(format!("{PLAN}: invalid Courant bounds"));
        }
        Ok(Some(settings))
    }

    /// Whether the bounds pass our assumed check: Min Courant below half of Max Courant, strictly
    /// ([`HALF_MAX_MESSAGE`]). Halving is exact, so the outcome does not depend
    /// on the precision the comparison is made in.
    pub fn passes_half_max_check(&self) -> bool {
        self.minimum < 0.5 * self.maximum
    }
}

/// Native 7.0.2 Courant stepping (docs/2d-rain-adaptive.md, "Courant stepping rules").
///
/// Steps are `S / divisor`, where `S` is the mapping interval over 2^(maximum doublings) and the
/// divisor is the starting divisor `k` scaled by a power of two. A base step of at least `2S`
/// starts on the highest rung `S · 2^m` at or below it ([`start_level`]). Time runs on integer
/// ticks of the starting step over 2^(maximum halvings), so every accepted step and every mapping
/// instant is an exact tick count.
///
/// The ladder stops at the set doublings. Our assumption is a largest step equal to a ladder
/// period `D`: when the mapping interval is not a whole multiple of the base step times
/// 2^(maximum doublings), the ladder climbs one level more than the setting (the HEC-RAS 7.0.2
/// run log of BaldEagle p18c reports a largest step of 42.857 s with b = 20 s, P = 5 min and one
/// doubling). The engine takes that level only under [`COURANT_ACCEPT_NATIVE_ENV`]
/// ([`Self::with_ladder`]).
#[derive(Debug)]
pub struct NativeStepController {
    settings: NativeCourantControls,
    /// Mapping interval, seconds.
    mapping_seconds: i64,
    /// Mapping interval over 2^(maximum doublings), seconds.
    sync_seconds: f64,
    /// Starting divisor: the starting step is `sync_seconds / start_divisor`.
    start_divisor: u64,
    /// Power-of-two level relative to `sync_seconds / start_divisor` (negative: halved).
    level: i32,
    /// The level the ladder starts on: 0, or, when the base step is at least twice
    /// `sync_seconds`, the highest rung `sync_seconds * 2^m` at or below the base step
    /// ([`start_level`]).
    start_level: i32,
    /// The highest level: the set doublings, or under [`COURANT_ACCEPT_NATIVE_ENV`] the level
    /// whose step is the ladder period `D`.
    top_level: i32,
    low_courant_steps: u32,
    /// The assumption switches; the ladder reads two of them.
    rules: AssumedRules,
}

impl NativeStepController {
    /// The controller for a base step and mapping interval, both whole seconds.
    pub fn new(
        settings: NativeCourantControls,
        base_seconds: i64,
        mapping_seconds: i64,
    ) -> Result<Self, String> {
        Self::with_rules(
            settings,
            base_seconds,
            mapping_seconds,
            AssumedRules::default(),
        )
    }

    /// [`Self::new`] under the assumption switches.
    pub fn with_rules(
        settings: NativeCourantControls,
        base_seconds: i64,
        mapping_seconds: i64,
        rules: AssumedRules,
    ) -> Result<Self, String> {
        Self::with_ladder(settings, base_seconds, mapping_seconds, rules, false)
    }

    /// [`Self::with_rules`]; with `accept_native` ([`COURANT_ACCEPT_NATIVE_ENV`]) the ladder
    /// climbs to the assumed period `D`, otherwise to the set doublings.
    pub fn with_ladder(
        mut settings: NativeCourantControls,
        base_seconds: i64,
        mapping_seconds: i64,
        rules: AssumedRules,
        accept_native: bool,
    ) -> Result<Self, String> {
        // With the edge rules on, a count to double of 101 or more reads as 0, and 0 doubles
        // at every low step on the doubled grid.
        if rules.ladder_edges && settings.count_to_double > 100 {
            settings.count_to_double = 0;
        }
        if base_seconds <= 0
            || mapping_seconds <= 0
            || !settings.minimum.is_finite()
            || !settings.maximum.is_finite()
            || settings.minimum < 0.0
            || settings.maximum <= settings.minimum
            || (!rules.ladder_edges && settings.max_doublings > 0 && settings.count_to_double == 0)
            || settings.max_doublings > 20
            || settings.max_halvings > 20
        {
            return Err("invalid native Courant step limits".into());
        }
        let sync_seconds = mapping_seconds as f64 / f64::from(1_u32 << settings.max_doublings);
        let base = base_seconds as f64;
        let start_divisor = if base >= sync_seconds {
            1
        } else {
            let whole = (sync_seconds / base).floor() as u64;
            if sync_seconds == base * whole as f64 {
                whole
            } else {
                2 * whole
            }
        };
        let start_level = start_level(base_seconds, mapping_seconds, settings.max_doublings);
        let top_level = if accept_native {
            top_level(
                base_seconds,
                mapping_seconds,
                settings.max_doublings,
                start_divisor,
            )
        } else {
            settings.max_doublings as i32
        }
        .max(start_level);
        Ok(Self {
            settings,
            mapping_seconds,
            sync_seconds,
            start_divisor,
            level: start_level,
            start_level,
            top_level,
            low_courant_steps: 0,
            rules,
        })
    }

    /// The ladder's state between steps: level and count of low-Courant steps (a slab
    /// checkpoint).
    pub(crate) fn save_state(&self) -> (i32, u32) {
        (self.level, self.low_courant_steps)
    }

    pub(crate) fn restore_state(&mut self, level: i32, low_courant_steps: u32) {
        self.level = level.clamp(self.floor_level(), self.top_level);
        self.low_courant_steps = low_courant_steps;
    }

    /// The lowest level: the starting level less the maximum halvings. HEC-RAS 7.0.2 counts the
    /// halvings from the step it starts on (the Chippewa_2D p02 SWE-ELM run with Max Courant
    /// 0.1 starts at 15 s and halves to 3.75 s, not to the 1.875 s below its 7.5 s rung).
    fn floor_level(&self) -> i32 {
        self.start_level - self.settings.max_halvings as i32
    }

    /// Ticks of the largest step the ladder can take.
    pub(crate) fn largest_ticks(&self) -> i64 {
        1_i64 << (self.top_level - self.floor_level())
    }

    /// Seconds per tick: the step of the lowest level.
    pub fn tick_seconds(&self) -> f64 {
        let floor = self.floor_level();
        if floor <= 0 {
            self.sync_seconds / (self.start_divisor as f64 * 2_f64.powi(-floor))
        } else {
            self.sync_seconds / self.start_divisor as f64 * 2_f64.powi(floor)
        }
    }

    /// Ticks per mapping interval over `k`: 2^(d - floor). The starting level never exceeds the
    /// set doublings, so the shift is not negative.
    fn tick_shift(&self) -> u32 {
        (self.settings.max_doublings as i32 - self.floor_level()) as u32
    }

    /// Whole ticks in `seconds`, when it is an exact multiple of the tick.
    pub fn ticks(&self, seconds: i64) -> Option<i64> {
        // seconds / tick = seconds * k * 2^(d - floor) / mapping, exact in integers.
        let shift = self.tick_shift();
        let numerator = i128::from(seconds) * i128::from(self.start_divisor) * (1_i128 << shift);
        let mapping = i128::from(self.mapping_seconds);
        (numerator % mapping == 0).then(|| (numerator / mapping) as i64)
    }

    /// The tick at or before `seconds` and whether `seconds` falls exactly on it.
    pub fn position(&self, seconds: i64) -> (i64, bool) {
        let shift = self.tick_shift();
        let numerator = i128::from(seconds) * i128::from(self.start_divisor) * (1_i128 << shift);
        let mapping = i128::from(self.mapping_seconds);
        (
            numerator.div_euclid(mapping) as i64,
            numerator.rem_euclid(mapping) == 0,
        )
    }

    fn divisor(&self) -> f64 {
        // Exact: a power-of-two scaling of an integer.
        self.start_divisor as f64 * 2_f64.powi(-self.level)
    }

    /// The next step in ticks.
    pub fn next_ticks(&self) -> i64 {
        1_i64 << (self.level - self.floor_level())
    }

    /// The next step in seconds. Under
    /// [`STEP_FROM_HOURS_ENV`](crate::assumed_rules::STEP_FROM_HOURS_ENV) it is the step in
    /// hours times 3600, which rounds differently for some divisors.
    pub fn next_seconds(&self) -> f64 {
        if self.rules.step_from_hours {
            self.next_hours() * 3600.0
        } else {
            self.sync_seconds / self.divisor()
        }
    }

    /// The longest step of the initial-conditions ramp, seconds: the starting step in hours times
    /// 3600, whether or not the run's own steps are formed so ([`Self::next_seconds`]).
    ///
    /// A 20 s step cut from a 300 s window is 19.999999999999996 s that way, so a ramp counts one
    /// step more than at a fixed 20 s step (`model::area_warmup_steps`). Derived BaldEagle p03
    /// with stock p06's Courant controls (HEC-RAS 7.0.2, one core): after ramps of 0.5, 2, 6 and
    /// 20 h it holds the inflow of exactly one more 20 s step than the same plan on a fixed step,
    /// and with a 30 s step, which is exact both ways, it holds the same water.
    pub fn ramp_step_seconds(&self) -> f64 {
        self.next_hours() * 3600.0
    }

    /// The next step in hours, as native accumulates its clock.
    pub fn next_hours(&self) -> f64 {
        (self.sync_seconds / 3600.0) / self.divisor()
    }

    /// Whether the next step, started at `hours`, also takes the rest of a window that ends at
    /// `end_hours`: under the edge rules it does when a quarter step past its end reaches the
    /// window's end.
    pub fn closes_window(&self, hours: f64, end_hours: f64) -> bool {
        let step = self.next_hours();
        self.rules.ladder_edges && (hours + step) + step / 4.0 >= end_hours
    }

    /// The assumed predicted following step, binary32 hours, which the assumed row test reads:
    /// twice this step when one more low step would complete the count to double and a larger
    /// step exists, else this step. The doubled-grid test and the last-step rule are not part of
    /// it. Read it before [`Self::accept`]: it belongs to the choice of this step. An assumption;
    /// above 0.288 s the other half of the row test decides every row first, and no HEC-RAS
    /// result has a step short enough for the prediction to change one.
    pub fn predicted_hours(&self) -> f32 {
        let hours = self.next_hours();
        let one_more = self.low_courant_steps.saturating_add(1);
        if self.level < self.top_level && one_more >= self.settings.count_to_double {
            (2.0 * hours) as f32
        } else {
            hours as f32
        }
    }

    /// Whether the next step is above the base step times 2^(maximum doublings): the rung the
    /// assumed ladder adds when the mapping interval is not a whole multiple of that product, taken only
    /// under [`COURANT_ACCEPT_NATIVE_ENV`].
    pub fn above_set_doublings(&self) -> bool {
        self.level > self.settings.max_doublings as i32
    }

    /// The Courant bounds and halving/doubling settings of this controller.
    pub fn settings(&self) -> NativeCourantControls {
        self.settings
    }

    /// The largest step on the controller's ladder, in ticks.
    pub fn max_ladder_ticks(&self) -> i64 {
        self.largest_ticks()
    }

    /// Apply the limits to the following interval. The observed step remains accepted.
    ///
    /// A step in which nothing moves (Courant number 0) is not a low step: it restarts the count
    /// to double. HEC-RAS 6.6 and 7.0.2 both hold their starting step while a dry mesh is still
    /// (docs/2d-rain-adaptive.md, "Still steps").
    pub fn accept(&mut self, elapsed_ticks: i64, courant: f64) {
        let low = if self.rules.ladder_edges {
            // Equal to the minimum is low (a binary32 test).
            courant > 0.0 && courant <= f64::from(self.settings.minimum as f32)
        } else {
            courant > 0.0 && courant < self.settings.minimum
        };
        if low {
            self.low_courant_steps = self.low_courant_steps.saturating_add(1);
            let step = self.next_ticks();
            if self.level < self.top_level
                && self.low_courant_steps >= self.settings.count_to_double
                && elapsed_ticks % (2 * step) == 0
            {
                self.level += 1;
                self.low_courant_steps = 0;
            }
        } else {
            self.low_courant_steps = 0;
            if courant > self.settings.maximum && self.level > self.floor_level() {
                self.level -= 1;
            }
        }
    }
}

/// The level the ladder starts on, relative to the rung `mapping / 2^doublings`: the largest `m`
/// in `0..=doublings` with `mapping · 2^m ≤ base · 2^doublings`, that is the highest rung
/// `(mapping / 2^doublings) · 2^m` at or below the base step. 0 when the base step is below twice
/// that rung, where the starting step is the rung itself or the divisor rule below it.
///
/// HEC-RAS 7.0.2 runs of Chippewa_2D p02 (2 min mapping interval, four doublings, rung 7.5 s):
/// with a 20 s base step both the SWE-ELM and the diffusion-wave runs start at 15 s, and with a
/// 1 min base step both start at 60 s.
fn start_level(base_seconds: i64, mapping_seconds: i64, doublings: u32) -> i32 {
    let base = i128::from(base_seconds) << doublings;
    let mapping = i128::from(mapping_seconds);
    let mut level = 0;
    while level < doublings && mapping << (level + 1) <= base {
        level += 1;
    }
    level as i32
}

/// The highest level the ladder reaches above a starting step of `mapping / (2^doublings · k)`
/// seconds: the largest `L` with `start · 2^L ≤ D`.
///
/// The assumed ladder period is `D = P / m`, with `m` the truncation of `P / bmax` when
/// `bmax = base · 2^doublings` is below `P`, and `m = 1` otherwise. The periods match the largest
/// steps that the HEC-RAS 7.0.2 run logs of p18c (42.857 s), stock p06 (40.0 s) and the c30 case
/// (600 s) report. Any addition below one second before truncating cannot change the integer
/// quotient of whole seconds below 24 h. Then `start · 2^L ≤ D` is
/// `2^L · m ≤ 2^doublings · k`:
/// `L` is the setting `doublings` when `P` is a whole multiple of `bmax` or `bmax ≥ P`, and one
/// more otherwise.
fn top_level(base_seconds: i64, mapping_seconds: i64, doublings: u32, start_divisor: u64) -> i32 {
    let bmax = i128::from(base_seconds) << doublings;
    let mapping = i128::from(mapping_seconds);
    let m = if bmax < mapping { mapping / bmax } else { 1 };
    let span = i128::from(start_divisor) << doublings;
    let mut level = 0;
    while m << (level + 1) <= span {
        level += 1;
    }
    level
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls(max_doublings: u32, max_halvings: u32) -> NativeCourantControls {
        NativeCourantControls {
            minimum: 0.45,
            maximum: 1.5,
            count_to_double: 5,
            max_doublings,
            max_halvings,
        }
    }

    /// Native 7.0.2 starting steps from the Chippewa sweep (base, mapping, doublings, step).
    #[test]
    fn starting_step_matches_native_sweep() {
        for (base, mapping, doublings, step) in [
            (15, 1800, 2, 15.0),
            (20, 1800, 2, 450.0 / 44.0),
            (30, 1800, 2, 30.0),
            (60, 1800, 2, 450.0 / 14.0),
            (120, 1800, 2, 75.0),
            (300, 1800, 2, 225.0),
            (600, 1800, 2, 450.0),
            (120, 600, 2, 75.0),
            (120, 1200, 2, 75.0),
            (120, 3600, 2, 900.0 / 14.0),
            (20, 3600, 2, 20.0),
            (60, 3600, 2, 60.0),
            (300, 3600, 2, 300.0),
            (600, 3600, 2, 450.0),
            (120, 7200, 2, 120.0),
            (120, 1800, 1, 900.0 / 14.0),
            (120, 1800, 3, 112.5),
            (120, 1800, 0, 120.0),
            (20, 600, 1, 20.0),
        ] {
            let c = NativeStepController::new(controls(doublings, 2), base, mapping).unwrap();
            assert_eq!(
                c.next_seconds(),
                step,
                "base {base} mapping {mapping} doublings {doublings}"
            );
        }
    }

    /// The ramp steps of derived BaldEagle p03 under stock p06's Courant controls: a 20 s step cut
    /// from a 300 s window takes one step more than a fixed 20 s step, a 30 s step does not.
    #[test]
    fn a_ramp_step_is_formed_in_hours() {
        use crate::model::area_warmup_steps;
        let ramp = |base| {
            let clock = NativeStepController::new(controls(1, 2), base, 600).unwrap();
            assert_eq!(clock.next_seconds(), base as f64);
            clock.ramp_step_seconds()
        };
        let (short, exact) = (ramp(20), ramp(30));
        assert_eq!(short, 19.999_999_999_999_996);
        assert_eq!(exact, 30.0);
        for (seconds, steps) in [(1800, 89), (7200, 359), (21_600, 1079), (72_000, 3599)] {
            assert_eq!(area_warmup_steps(seconds, 20.0), steps);
            assert_eq!(area_warmup_steps(seconds, short), steps + 1);
        }
        assert_eq!(area_warmup_steps(72_000, exact), 2399);
    }

    /// The steps the ladder takes over the Courant numbers of a HEC-RAS result.
    fn ladder(mut clock: NativeStepController, courant: &[f64]) -> Vec<f64> {
        let mut ticks = 0;
        courant
            .iter()
            .map(|&value| {
                let step = clock.next_seconds();
                ticks += clock.next_ticks();
                clock.accept(ticks, value);
                step
            })
            .collect()
    }

    /// The first Courant numbers of the HEC-RAS 6.6 result of eBFE MIDG02 (1 min base step, 15 min
    /// mapping, two doublings) and the steps it took.
    #[test]
    fn a_still_step_restarts_the_count_to_double_in_hecras66() {
        let courant = [
            0.0, 0.0, 0.0, 0.0, 0.0003674, 0.0656216, 0.0182536, 0.0999086, 0.0325600, 0.1155584,
            0.0909143,
        ];
        let clock = NativeStepController::new(controls(2, 2), 60, 900).unwrap();
        let steps = ladder(clock, &courant);
        assert_eq!(steps[..10], [37.5; 10]);
        assert_eq!(steps[10], 75.0);
    }

    /// HEC-RAS 7.0.2, derived Chippewa_2D p02 on diffusion wave with a dry mesh and no inflow for
    /// the first 10 minutes (20 s base step, 10 min mapping, four doublings): 32 still steps, then
    /// the Courant numbers of the filling mesh.
    #[test]
    fn a_dry_mesh_holds_the_starting_step_in_hecras702() {
        let mut courant = vec![0.0; 32];
        courant.extend([
            0.0485159, 0.0607921, 0.0698382, 0.0760029, 0.0806024, 0.0846267, 0.1835553, 0.1958357,
            0.2066585, 0.2165342, 0.2253046, 0.4792012,
        ]);
        let settings = NativeCourantControls {
            minimum: 1.5,
            maximum: 4.0,
            count_to_double: 5,
            max_doublings: 4,
            max_halvings: 2,
        };
        // The sixth moving step ends on the doubled grid; the fifth, at 693.75 s, does not.
        let native = [vec![18.75; 38], vec![37.5; 5], vec![75.0]].concat();
        for ladder_edges in [false, true] {
            let rules = AssumedRules {
                ladder_edges,
                ..AssumedRules::default()
            };
            let clock = NativeStepController::with_rules(settings, 20, 600, rules).unwrap();
            assert_eq!(ladder(clock, &courant), native);
        }
    }

    /// Chippewa_2D p02 Courant controls: 2 min mapping, four doublings, two halvings, count to
    /// double 5.
    fn chippewa(minimum: f64, maximum: f64) -> NativeCourantControls {
        NativeCourantControls {
            minimum,
            maximum,
            count_to_double: 5,
            max_doublings: 4,
            max_halvings: 2,
        }
    }

    /// A base step of at least twice the rung starts on the highest rung at or below it. HEC-RAS
    /// 7.0.2, Chippewa_2D p02 with Courant stepping: 20 s starts at 15 s (SWE-ELM and diffusion
    /// wave), 60 s at 60 s; the rung is 120 s / 16 = 7.5 s.
    #[test]
    fn a_base_step_above_twice_the_rung_starts_on_the_highest_rung_below_it() {
        for (base, start) in [(20, 15.0), (60, 60.0), (10, 7.5), (15, 15.0), (120, 120.0)] {
            let c = NativeStepController::new(chippewa(1.5, 4.0), base, 120).unwrap();
            assert_eq!(c.next_seconds(), start, "base {base}");
            assert_eq!(
                c.ticks(120),
                Some((120.0 / c.tick_seconds()) as i64),
                "base {base}"
            );
        }
        assert_eq!(start_level(20, 120, 4), 1);
        assert_eq!(start_level(60, 120, 4), 3);
        assert_eq!(start_level(600, 120, 4), 4, "never above the set doublings");
        assert_eq!(start_level(120, 1800, 2), 0);
        assert_eq!(start_level(600, 1800, 2), 0, "below twice the rung");
    }

    /// The native ladders of the Chippewa_2D p02 Courant runs, replayed with their reported
    /// Courant numbers: Min 1.5 / Max 4 takes 15 s ×6, 30 s ×5, then 60 s; Min 0.45 / Max 1
    /// stays at 15 s; Max 0.1 halves twice from 15 s and stops at 3.75 s.
    #[test]
    fn chippewa_native_ladders_replay() {
        let ladder = |controls, courant_per_second: f64, steps: usize| {
            let mut c = NativeStepController::new(controls, 20, 120).unwrap();
            let mut ticks = 0;
            let mut out: Vec<(f64, usize)> = Vec::new();
            for _ in 0..steps {
                let dt = c.next_seconds();
                match out.last_mut() {
                    Some((s, n)) if *s == dt => *n += 1,
                    _ => out.push((dt, 1)),
                }
                ticks += c.next_ticks();
                c.accept(ticks, courant_per_second * dt);
            }
            out
        };
        // 0.6358 at 15 s: 0.04239 per second on the inflow face.
        let rate = 0.6358 / 15.0;
        assert_eq!(
            ladder(chippewa(1.5, 4.0), rate, 247),
            [(15.0, 6), (30.0, 5), (60.0, 236)]
        );
        assert_eq!(ladder(chippewa(0.45, 1.0), rate, 960), [(15.0, 960)]);
        assert_eq!(
            ladder(chippewa(0.04, 0.1), rate, 3836),
            [(15.0, 1), (7.5, 1), (3.75, 3834)]
        );
    }

    #[test]
    fn halving_and_doubling_follow_courant() {
        let mut c = NativeStepController::new(controls(2, 2), 120, 1800).unwrap();
        assert_eq!(c.tick_seconds(), 18.75);
        assert_eq!(c.next_ticks(), 4);
        c.accept(4, 3.33);
        assert_eq!((c.next_ticks(), c.next_seconds()), (2, 37.5));
        c.accept(6, 1.66);
        assert_eq!((c.next_ticks(), c.next_seconds()), (1, 18.75));
        c.accept(7, 1.6);
        assert_eq!(c.next_ticks(), 1, "no halving past the limit");
        for elapsed in 8..12 {
            c.accept(elapsed, 0.4);
            assert_eq!(c.next_ticks(), 1);
        }
        c.accept(12, 0.4);
        assert_eq!((c.next_ticks(), c.next_seconds()), (2, 37.5));
        assert_eq!(c.ticks(1800), Some(96));
        assert_eq!(c.ticks(600), Some(32));
        assert_eq!(c.ticks(10), None);
    }

    #[test]
    fn hour_step_uses_the_native_divisor() {
        let c = NativeStepController::new(controls(2, 2), 60, 1800).unwrap();
        assert_eq!(c.next_hours(), (450.0 / 3600.0) / 14.0);
        assert_eq!(c.ticks(1800), Some(224));
        assert_eq!(c.ticks(600), None);
    }

    #[test]
    fn step_seconds_follow_the_hour_step_under_their_switch() {
        let rules = AssumedRules {
            step_from_hours: true,
            ..AssumedRules::default()
        };
        let with = NativeStepController::with_rules(controls(2, 2), 20, 1800, rules).unwrap();
        assert_eq!(with.next_seconds(), with.next_hours() * 3600.0);
        let without = NativeStepController::new(controls(2, 2), 20, 1800).unwrap();
        assert_eq!(without.next_seconds(), 450.0 / 44.0);
    }

    #[test]
    fn ladder_edges_follow_their_switch() {
        let rules = AssumedRules {
            ladder_edges: true,
            ..AssumedRules::default()
        };
        let mut bounds = controls(2, 2);
        bounds.minimum = 0.5;
        let pair = || {
            (
                NativeStepController::new(bounds, 120, 1800).unwrap(),
                NativeStepController::with_rules(bounds, 120, 1800, rules).unwrap(),
            )
        };
        // A Courant number equal to the minimum is low only under the rules.
        let (mut without, mut with) = pair();
        for _ in 0..5 {
            without.accept(8, 0.5);
            with.accept(8, 0.5);
        }
        assert_eq!((without.next_ticks(), with.next_ticks()), (4, 8));
        // A step in which nothing moves is not low, with or without them.
        let (mut without, mut with) = pair();
        for _ in 0..5 {
            without.accept(8, 0.0);
            with.accept(8, 0.0);
        }
        assert_eq!((without.next_ticks(), with.next_ticks()), (4, 4));
        // The window closes early by up to a quarter step, only under them.
        let (without, with) = pair();
        let step = with.next_hours();
        assert!(with.closes_window(1.0, 1.0 + step * 1.2));
        assert!(!with.closes_window(1.0, 1.0 + step * 1.3));
        assert!(!without.closes_window(1.0, 1.0 + step * 1.2));
        // A count to double of 101 or more reads as 0, and 0 doubles at once.
        bounds.count_to_double = 101;
        let mut with = NativeStepController::with_rules(bounds, 120, 1800, rules).unwrap();
        with.accept(8, 0.1);
        assert_eq!(with.next_ticks(), 8);
        bounds.count_to_double = 0;
        assert!(NativeStepController::new(bounds, 120, 1800).is_err());
        assert!(NativeStepController::with_rules(bounds, 120, 1800, rules).is_ok());
    }
}

#[cfg(test)]
mod courant_ladder_tests {
    use super::*;

    fn climbing(max_doublings: u32) -> NativeCourantControls {
        NativeCourantControls {
            minimum: 0.45,
            maximum: 1.5,
            count_to_double: 1,
            max_doublings,
            max_halvings: 0,
        }
    }

    /// The controller with the switch on: its ladder climbs to the assumed period.
    fn native(controls: NativeCourantControls, base: i64, mapping: i64) -> NativeStepController {
        NativeStepController::with_ladder(controls, base, mapping, AssumedRules::default(), true)
            .unwrap()
    }

    /// Steps taken while every Courant number is low, until the ladder stops climbing.
    fn climb(base: i64, mapping: i64, doublings: u32) -> (Vec<f64>, f64) {
        let mut c = native(climbing(doublings), base, mapping);
        let mut steps = vec![c.next_seconds()];
        let mut ticks = 0;
        for _ in 0..256 {
            ticks += c.next_ticks();
            c.accept(ticks, 0.1);
            if c.next_seconds() != *steps.last().unwrap() {
                steps.push(c.next_seconds());
            }
        }
        (steps, c.next_hours())
    }

    /// The top rung is the assumed ladder period D = P / trunc(P / (b·2^d)), or P when b·2^d ≥ P
    /// (checked against the HEC-RAS 7.0.2 run logs in the table below), and its hour value is
    /// (P / 3600) / m bit for bit.
    #[test]
    fn top_rung_is_the_native_ladder_period() {
        // (base, mapping (Base Output Interval), doublings, start step, ladder period D, m)
        for (base, mapping, doublings, start, top, m) in [
            // BE-p18c: the run log reports a largest step of 42.857 s, one level past b·2^d.
            (20, 300, 1, 150.0 / 14.0, 300.0 / 7.0, 7),
            // The b20s case (b = 20 s, P = 30 min, two doublings): its HEC-RAS 7.0.2 run log
            // lists 10.227, 20.45, 40.91 and 81.82 s.
            (20, 1800, 2, 450.0 / 44.0, 1800.0 / 22.0, 22),
            // The c30 case: D = 600 s (run log) above b·2^d = 480 s.
            (120, 1800, 2, 75.0, 600.0, 3),
            // Stock p06: P a whole multiple of b·2^d, so D = b·2^d (run log 40.0 s).
            (20, 600, 1, 20.0, 40.0, 15),
            (60, 3600, 2, 60.0, 240.0, 15),
            // b·2^d at or above P: D = P.
            (600, 1800, 2, 450.0, 1800.0, 1),
        ] {
            let (steps, top_hours) = climb(base, mapping, doublings);
            let label = format!("base {base} mapping {mapping} doublings {doublings}");
            assert_eq!(steps[0], start, "{label}");
            assert_eq!(*steps.last().unwrap(), top, "{label}");
            assert_eq!(
                top_hours.to_bits(),
                ((mapping as f64 / 3600.0) / f64::from(m)).to_bits(),
                "{label}: D in hours"
            );
            for pair in steps.windows(2) {
                assert_eq!(pair[1], 2.0 * pair[0], "{label}: one level per doubling");
            }
        }
    }

    /// Where P is not a whole multiple of b·2^d the ladder climbs d + 1 levels.
    #[test]
    fn the_ladder_climbs_one_level_past_the_setting_only_when_p_is_not_a_multiple() {
        assert_eq!(top_level(20, 300, 1, 14), 2);
        assert_eq!(top_level(20, 1800, 2, 44), 3);
        assert_eq!(top_level(120, 1800, 2, 6), 3);
        assert_eq!(top_level(20, 600, 1, 15), 1);
        assert_eq!(top_level(600, 1800, 2, 1), 2);
        assert_eq!(top_level(120, 1800, 0, 15), 0);
    }

    /// The run-time stop's test: the next step is above b·2^d exactly on the extra rung.
    #[test]
    fn only_the_extra_rung_is_above_the_set_doublings() {
        for (base, mapping, doublings) in
            [(20, 300, 1), (20, 1800, 2), (120, 1800, 2), (20, 600, 1)]
        {
            let mut c = native(climbing(doublings), base, mapping);
            let bmax = (base << doublings) as f64;
            let mut ticks = 0;
            let mut seen = Vec::new();
            for _ in 0..256 {
                let above = c.above_set_doublings();
                assert_eq!(
                    above,
                    c.next_seconds() > bmax,
                    "{base} {mapping} {doublings}"
                );
                if seen.last() != Some(&above) {
                    seen.push(above);
                }
                ticks += c.next_ticks();
                c.accept(ticks, 0.1);
            }
            let extra = mapping % (base << doublings) != 0;
            let expected: &[bool] = if extra { &[false, true] } else { &[false] };
            assert_eq!(seen, expected, "{base} {mapping} {doublings}");
        }
    }

    /// Without the switch the ladder stops at the set doublings, so it never goes above them.
    #[test]
    fn without_the_switch_the_ladder_stops_at_the_set_doublings() {
        for (base, mapping, doublings) in
            [(20, 300, 1), (20, 1800, 2), (120, 1800, 2), (20, 600, 1)]
        {
            let mut c = NativeStepController::new(climbing(doublings), base, mapping).unwrap();
            let mut ticks = 0;
            for _ in 0..256 {
                assert!(!c.above_set_doublings(), "{base} {mapping} {doublings}");
                ticks += c.next_ticks();
                c.accept(ticks, 0.1);
            }
            assert_eq!(c.level, doublings as i32, "{base} {mapping} {doublings}");
        }
    }

    fn bounds(minimum: f64, maximum: f64) -> NativeCourantControls {
        NativeCourantControls {
            minimum,
            maximum,
            count_to_double: 5,
            max_doublings: 1,
            max_halvings: 2,
        }
    }

    /// HEC-RAS 7.0.2 computed nothing for Min 5 with Max 10; Min 5 with Max 11 is the
    /// revised CH-lt plan. Stock Chippewa_2D p02 stores Min 1.5 and Max 4.
    #[test]
    fn half_max_check_is_strict() {
        assert!(!bounds(5.0, 10.0).passes_half_max_check());
        assert!(!bounds(6.0, 10.0).passes_half_max_check());
        assert!(bounds(5.0, 11.0).passes_half_max_check());
        assert!(bounds(1.5, 4.0).passes_half_max_check());
        assert!(bounds(0.0, 1.0).passes_half_max_check());
        // Single-precision bounds: half of Max is exact, so equality stays equality.
        let max = f64::from(0.3_f32);
        assert!(!bounds(f64::from(0.15_f32), max).passes_half_max_check());
        assert!(HALF_MAX_MESSAGE.starts_with("Min Courant must be below half of Max Courant"));
    }

    /// The assumed predicted step the assumed row test reads: twice this step when one more low step would
    /// complete the count to double and a larger step exists. The doubled-grid test is not part
    /// of it, so it can predict a doubling the grid then defers.
    #[test]
    fn the_predicted_step_doubles_one_low_step_before_the_count() {
        let controls = NativeCourantControls {
            minimum: 0.45,
            maximum: 1.5,
            count_to_double: 2,
            max_doublings: 1,
            max_halvings: 1,
        };
        // Base 10 s, one doubling, 60 s mapping: the ladder is 10 s and 20 s.
        let mut c = NativeStepController::new(controls, 10, 60).unwrap();
        let single = |c: &NativeStepController| c.next_hours() as f32;
        let double = |c: &NativeStepController| (2.0 * c.next_hours()) as f32;
        // A tick is 5 s, so a 10 s step is 2 ticks and the 20 s grid is every 4 ticks.
        assert_eq!(c.predicted_hours(), single(&c), "no low step yet");
        c.accept(2, 0.1);
        assert_eq!(c.predicted_hours(), double(&c), "one low step of two");
        // An elapsed count off the 20 s grid defers the doubling; the prediction still doubles.
        c.accept(6, 0.1);
        assert_eq!(c.next_seconds(), 10.0);
        assert_eq!(c.predicted_hours(), double(&c), "deferred by the grid");
        c.accept(8, 0.1);
        assert_eq!(c.next_seconds(), 20.0);
        assert_eq!(c.predicted_hours(), single(&c), "the count restarts");
        c.accept(12, 0.1);
        assert_eq!(c.predicted_hours(), single(&c), "no larger step");
    }
}
