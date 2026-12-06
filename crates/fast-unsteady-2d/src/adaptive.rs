//! Courant controls materialized in the pre-solve plan information.

use fast_unsteady_bundle::hdf::{H5, Value};

const PLAN: &str = "Plan Data/Plan Information";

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
}

/// Native 7.0.2 Courant stepping (docs/2d-rain-adaptive.md, "Courant stepping rules").
///
/// Steps are `S / divisor`, where `S` is the mapping interval over 2^(maximum doublings) and the
/// divisor is the starting divisor `k` scaled by a power of two. Time runs on integer ticks of the
/// starting step over 2^(maximum halvings), so every accepted step and every mapping instant is an
/// exact tick count.
#[derive(Debug)]
pub struct NativeStepController {
    settings: NativeCourantControls,
    /// Mapping interval, seconds.
    mapping_seconds: i64,
    /// Mapping interval over 2^(maximum doublings), seconds.
    sync_seconds: f64,
    /// Starting divisor: the starting step is `sync_seconds / start_divisor`.
    start_divisor: u64,
    /// Power-of-two level relative to the starting step (negative: halved).
    level: i32,
    low_courant_steps: u32,
}

impl NativeStepController {
    /// The controller for a base step and mapping interval, both whole seconds.
    pub fn new(
        settings: NativeCourantControls,
        base_seconds: i64,
        mapping_seconds: i64,
    ) -> Result<Self, String> {
        if base_seconds <= 0
            || mapping_seconds <= 0
            || !settings.minimum.is_finite()
            || !settings.maximum.is_finite()
            || settings.minimum < 0.0
            || settings.maximum <= settings.minimum
            || (settings.max_doublings > 0 && settings.count_to_double == 0)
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
        Ok(Self {
            settings,
            mapping_seconds,
            sync_seconds,
            start_divisor,
            level: 0,
            low_courant_steps: 0,
        })
    }

    /// Seconds per tick.
    pub fn tick_seconds(&self) -> f64 {
        self.sync_seconds
            / (self.start_divisor as f64 * f64::from(1_u32 << self.settings.max_halvings))
    }

    /// Whole ticks in `seconds`, when it is an exact multiple of the tick.
    pub fn ticks(&self, seconds: i64) -> Option<i64> {
        // seconds / tick = seconds * k * 2^(h + d) / mapping, exact in integers.
        let shift = self.settings.max_halvings + self.settings.max_doublings;
        let numerator = i128::from(seconds) * i128::from(self.start_divisor) * (1_i128 << shift);
        let mapping = i128::from(self.mapping_seconds);
        (numerator % mapping == 0).then(|| (numerator / mapping) as i64)
    }

    /// The tick at or before `seconds` and whether `seconds` falls exactly on it.
    pub fn position(&self, seconds: i64) -> (i64, bool) {
        let shift = self.settings.max_halvings + self.settings.max_doublings;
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
        1_i64 << (self.settings.max_halvings as i32 + self.level)
    }

    /// The next step in seconds.
    pub fn next_seconds(&self) -> f64 {
        self.sync_seconds / self.divisor()
    }

    /// The next step in hours, as native accumulates its clock.
    pub fn next_hours(&self) -> f64 {
        (self.sync_seconds / 3600.0) / self.divisor()
    }

    /// Apply the limits to the following interval. The observed step remains accepted.
    pub fn accept(&mut self, elapsed_ticks: i64, courant: f64) {
        if courant < self.settings.minimum {
            self.low_courant_steps = self.low_courant_steps.saturating_add(1);
            let step = self.next_ticks();
            if self.level < self.settings.max_doublings as i32
                && self.low_courant_steps >= self.settings.count_to_double
                && elapsed_ticks % (2 * step) == 0
            {
                self.level += 1;
                self.low_courant_steps = 0;
            }
        } else {
            self.low_courant_steps = 0;
            if courant > self.settings.maximum && self.level > -(self.settings.max_halvings as i32)
            {
                self.level -= 1;
            }
        }
    }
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
}
