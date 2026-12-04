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

/// Select the next step from Courant values on accepted steps.
#[derive(Debug)]
pub struct NativeStepController {
    settings: NativeCourantControls,
    minimum_step: i64,
    maximum_step: i64,
    step: i64,
    low_courant_steps: u32,
}

impl NativeStepController {
    pub fn new(settings: NativeCourantControls, base_seconds: i64) -> Result<Self, String> {
        let halvings = 1_i64.checked_shl(settings.max_halvings).filter(|&n| n > 0);
        let maximum_step = 1_i64
            .checked_shl(settings.max_doublings)
            .and_then(|n| n.checked_mul(base_seconds))
            .filter(|&n| n >= base_seconds);
        if base_seconds <= 0
            || !settings.minimum.is_finite()
            || !settings.maximum.is_finite()
            || settings.minimum < 0.0
            || settings.maximum <= settings.minimum
            || (settings.max_doublings > 0 && settings.count_to_double == 0)
            || halvings.is_none_or(|n| base_seconds % n != 0)
            || maximum_step.is_none()
        {
            return Err("invalid native Courant step limits".into());
        }
        Ok(Self {
            settings,
            minimum_step: base_seconds / halvings.unwrap(),
            maximum_step: maximum_step.unwrap(),
            step: base_seconds,
            low_courant_steps: 0,
        })
    }

    pub fn next_seconds(&self) -> i64 {
        self.step
    }

    /// Apply the limit to the following interval. The observed step remains accepted.
    pub fn accept(&mut self, elapsed_seconds: i64, courant: f64) {
        if courant < self.settings.minimum {
            self.low_courant_steps = self.low_courant_steps.saturating_add(1);
            if self.step < self.maximum_step
                && self.low_courant_steps >= self.settings.count_to_double
                && elapsed_seconds % (2 * self.step) == 0
            {
                self.step *= 2;
                self.low_courant_steps = 0;
            }
        } else {
            self.low_courant_steps = 0;
            if courant > self.settings.maximum && self.step > self.minimum_step {
                self.step /= 2;
            }
        }
    }
}
