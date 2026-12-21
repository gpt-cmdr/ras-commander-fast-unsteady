//! Constant evapotranspiration on 2D cells, beside gridded rain and a deficit-and-constant loss
//! layer.
//!
//! The rule is fitted to HEC-RAS 7.0.2 results (docs/2d-infiltration.md, "Evapotranspiration").
//! Per cell and step, with the potential depth `E = rate x dt`:
//!
//! - standing water gives up `min(E, V / A)`, the cell's water volume at the start of the step
//!   over its surface area. It leaves the cell as a negative source over the step, also while it
//!   rains, and is the reported `Cell Cumulative Evapotranspiration Depth`;
//! - on a step whose rain rate is below [`DRY_RAIN_RATE`] the soil gives up the rest of `E`: the
//!   deficit of the loss layer grows by it, up to the maximum deficit. This part is not in the
//!   reported depth.

use fast_unsteady_bundle::hdf::{H5, Value};

/// The plan HDF group of the evapotranspiration record.
pub(crate) const ROOT: &str = "Event Conditions/Meteorology/Evapotranspiration";
/// in/hr to ft/s, the factor of the loss layers.
const INCHES_PER_HOUR_TO_FEET_PER_SECOND: f64 = f64::from_bits(0x3ef8_45c8_a0ce_5129);

/// Rain rate (ft/s) below which a step counts as dry for the soil draw. Fitted to HEC-RAS 7.0.2:
/// on two references whose rain steps up from 1e-8 to 0.3 in/hr (per raster cell 0.4 to 2 times
/// that) every cell's soil draw matches only for a threshold between 9.95e-11 and 1.004e-10 ft/s,
/// at a potential of 0.5 and of 0.1 in/hr alike. The interpolation trace a step leaves just after
/// a burst ends (about 1e-11 ft/s) is dry.
pub(crate) const DRY_RAIN_RATE: f64 = 1e-10;

/// A constant potential evapotranspiration rate over every cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evapotranspiration {
    /// Potential rate, ft/s.
    rate: f64,
}

impl Evapotranspiration {
    /// The plan's evapotranspiration, `None` when it has none. An `Err` names the part of the
    /// record outside the graded form, a nonnegative constant in in/hr.
    pub fn read(h5: &H5) -> Result<Option<Self>, String> {
        if !h5.exists(ROOT)? {
            return Ok(None);
        }
        let attrs = h5.attrs(ROOT)?;
        let text = |name: &str| attrs.get(name).and_then(Value::as_text).unwrap_or("");
        Self::from_record(
            text("Mode"),
            text("Constant Units"),
            attrs.get("Constant Value").and_then(Value::as_f64),
        )
        .map(Some)
    }

    fn from_record(mode: &str, units: &str, value: Option<f64>) -> Result<Self, String> {
        if mode != "Constant" {
            return Err(format!(
                "evapotranspiration Mode = {mode:?}; only Constant has a HEC-RAS 7.0.2 reference"
            ));
        }
        if units != "in/hr" {
            return Err(format!(
                "evapotranspiration Constant Units = {units:?}; only in/hr is graded (HEC-RAS \
                 7.0.2 applies a value labelled mm/day per hour)"
            ));
        }
        match value {
            Some(value) if value.is_finite() && value >= 0.0 => {
                Ok(Self::from_inches_per_hour(value))
            }
            _ => Err(format!(
                "evapotranspiration Constant Value = {value:?}; a nonnegative number is expected"
            )),
        }
    }

    /// A constant rate in in/hr.
    pub(crate) fn from_inches_per_hour(value: f64) -> Self {
        Self {
            rate: value * INCHES_PER_HOUR_TO_FEET_PER_SECOND,
        }
    }

    /// The depth (ft) that leaves standing water `depth` feet deep over `seconds`, and the rate
    /// (ft/s) left for the soil under rain at `rain_rate` ft/s.
    pub(crate) fn split(&self, depth: f64, rain_rate: f64, seconds: f64) -> (f64, f64) {
        let potential = self.rate * seconds;
        let surface = potential.min(depth.max(0.0));
        let soil = if rain_rate >= DRY_RAIN_RATE {
            0.0
        } else {
            (potential - surface) / seconds
        };
        (surface, soil)
    }
}

#[cfg(test)]
mod tests {
    use super::Evapotranspiration;

    #[test]
    fn only_a_constant_in_inches_per_hour_is_read() {
        let read = |mode, units, value| Evapotranspiration::from_record(mode, units, value);
        let rate = read("Constant", "in/hr", Some(0.5)).unwrap().rate;
        assert!((rate * 43200.0 - 0.5).abs() < 1e-15);
        assert!(read("Point Gage", "in/hr", Some(0.5)).is_err());
        assert!(read("Constant", "mm/day", Some(4.8)).is_err());
        for value in [None, Some(-1.0), Some(f64::NAN)] {
            assert!(read("Constant", "in/hr", value).is_err());
        }
    }

    #[test]
    fn standing_water_goes_first_and_the_soil_only_without_rain() {
        let et = Evapotranspiration::from_inches_per_hour(0.6);
        // 0.6 in/hr over 120 s is 0.02 in.
        let potential = 0.02 / 12.0;
        let near = |a: f64, b: f64| (a - b).abs() < 1e-15;
        let (surface, soil) = et.split(1.0, 0.0, 120.0);
        assert!(near(surface, potential) && soil == 0.0);
        let (surface, soil) = et.split(0.25 * potential, 0.0, 120.0);
        assert!(near(surface, 0.25 * potential) && near(soil * 120.0, 0.75 * potential));
        assert_eq!(et.split(0.0, 1e-6, 120.0), (0.0, 0.0));
        let (surface, soil) = et.split(1.0, 1e-6, 120.0);
        assert!(near(surface, potential) && soil == 0.0);
        // A rain rate below the dry threshold leaves the soil draw in place.
        assert_eq!(et.split(0.0, super::DRY_RAIN_RATE, 120.0).1, 0.0);
        let (_, soil) = et.split(0.0, 0.5 * super::DRY_RAIN_RATE, 120.0);
        assert!(near(soil * 120.0, potential));
    }
}
