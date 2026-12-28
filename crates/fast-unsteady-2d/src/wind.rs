//! 2D wind forcing: the `Event Conditions/Meteorology/Wind` record of a plan whose unsteady flow
//! data turns wind on.
//!
//! The record stores the wind as Cartesian components `VX` and `VY` (ft/s, the direction the air
//! moves toward) at `Timestamp` rows over a raster. A wind speed and direction given as constants
//! is stored on a one-cell raster with a sentinel extent (one value for the whole mesh) and two
//! rows, at the simulation start and end. The direction attribute is the meteorological one, the
//! direction the wind comes from, clockwise from north: 30 ft/s from 45 degrees is stored as
//! `VX = VY = -21.213203` (HEC-RAS 7.0.2).
//!
//! The surface stress is `rho_air Cd |W| W`. A SWE-ELM face takes it as the acceleration
//! `(rho_air / rho_water) Cd |W| (W . n) / h` over the step, added to the departure velocity
//! before the friction factor, with `h` the face section's area over its wetted perimeter (over
//! the face length on a face with a boundary condition). The initial-condition warm-up steps take
//! no stress. `Cd` follows the plan's `Wind Formulation`; the forms below take the 10 m wind speed
//! in m/s.
//!
//! This rule is identified from HEC-RAS 7.0.2 results, not from a published description: on
//! derived Chippewa_2D SWE-ELM Courant plans it is L2 at 10 ft/s and misses L2 at 30 ft/s and
//! above (`docs/known-gaps.md`, `event.wind`), so the route admits wind only under
//! `--allow-unqualified-feature event.wind`.

use crate::precipitation::timestamps_at;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_results::time::parse_datetime;

/// Opt-in and refusal key of 2D wind forcing in its experimental form.
pub const WIND_KEY: &str = "event.wind";

const METEOROLOGY: &str = "Event Conditions/Meteorology";
const WIND: &str = "Event Conditions/Meteorology/Wind";
const AIR_DENSITY: &str = "Event Conditions/Meteorology/Air Density";
/// Feet to metres.
const METRES_PER_FOOT: f64 = 0.3048;
/// Water density, kg/m3, against which the air density (kg/m3) is taken.
const WATER_DENSITY_KG_M3: f64 = 1000.0;
/// Air density, kg/m3, of a plan without an `Air Density` record.
const DEFAULT_AIR_DENSITY_KG_M3: f64 = 1.225;
/// Von Karman constant of the Hsu (1988) drag law.
const VON_KARMAN: f64 = 0.4;

/// Drag-coefficient law named by the plan's `Wind Formulation` attribute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DragLaw {
    /// Hsu (1988): `Cd = (kappa / (14.56 - 2 ln U10))^2`.
    Hsu,
    /// Garratt (1977): `Cd = (0.75 + 0.067 U10) 1e-3`.
    Garratt,
    /// Large and Pond (1981): `(0.49 + 0.065 U10) 1e-3` up to 25 m/s. The published law is a
    /// constant `1.2e-3` below 11 m/s; HEC-RAS 7.0.2 keeps the line there (at 10 ft/s the line
    /// gives 0.0018 ft of WSE difference, the constant 0.0032 ft).
    LargePond,
    /// Andreas et al. (2012): `u* = 0.239 + 0.0433 ((U - 8.271) + sqrt(0.120 (U - 8.271)^2 +
    /// 0.181))`, `Cd = (u* / U10)^2`.
    Andreas,
}

impl DragLaw {
    fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        if name.starts_with("hsu") {
            Some(Self::Hsu)
        } else if name.starts_with("garratt") {
            Some(Self::Garratt)
        } else if name.starts_with("large") {
            Some(Self::LargePond)
        } else if name.starts_with("andreas") {
            Some(Self::Andreas)
        } else {
            None
        }
    }

    /// Drag coefficient for a wind speed in m/s.
    pub fn coefficient(self, speed: f64) -> f64 {
        match self {
            Self::Hsu => {
                if speed <= 0.0 {
                    return 0.0;
                }
                let k = VON_KARMAN / (14.56 - 2.0 * speed.ln());
                k * k
            }
            Self::Garratt => (0.75 + 0.067 * speed) * 1e-3,
            Self::LargePond => (0.49 + 0.065 * speed.min(25.0)) * 1e-3,
            Self::Andreas => {
                if speed <= 0.0 {
                    return 0.0;
                }
                let x = speed - 8.271;
                let friction = 0.239 + 0.0433 * (x + (0.120 * x * x + 0.181).sqrt());
                let r = friction / speed;
                r * r
            }
        }
    }
}

/// A uniform wind record over the run.
#[derive(Debug, Clone)]
pub struct Wind {
    /// Seconds from the simulation start of each record row.
    times: Vec<f64>,
    /// Wind components, ft/s, toward which the air moves.
    vx: Vec<f64>,
    vy: Vec<f64>,
    /// Air density over water density.
    density_ratio: f64,
    drag: DragLaw,
}

impl Wind {
    #[cfg(test)]
    pub(crate) fn test_record() -> Self {
        Self {
            times: vec![0.0, 100.0],
            vx: vec![0.0, 10.0],
            vy: vec![-2.0, -2.0],
            density_ratio: 1.225e-3,
            drag: DragLaw::Garratt,
        }
    }

    /// The plan's wind record, `None` when the plan has none. An `Err` names the part of the
    /// record outside the supported form: a raster with more than one cell, a reference frame
    /// other than Eulerian, an unknown drag law, an air density other than one constant.
    pub fn read(h5: &H5) -> Result<Option<Self>, String> {
        if !h5.exists(WIND)? {
            return Ok(None);
        }
        let parameters = h5.attrs("Plan Data/Plan Parameters")?;
        let text = |k: &str| {
            parameters
                .get(k)
                .and_then(Value::as_text)
                .map(str::to_owned)
        };
        let reference = text("Wind Reference").unwrap_or_default();
        if !reference.eq_ignore_ascii_case("Eulerian") {
            return Err(format!(
                "Wind Reference = {reference:?}; only the Eulerian frame is graded"
            ));
        }
        let formulation = text("Wind Formulation").unwrap_or_default();
        let drag = DragLaw::parse(&formulation)
            .ok_or_else(|| format!("Wind Formulation = {formulation:?} is not supported"))?;
        let attrs = h5.attrs(WIND)?;
        let units = attrs.get("Units").and_then(Value::as_text).unwrap_or("");
        if units != "ft/s" {
            return Err(format!("wind units {units:?}; ft/s expected"));
        }
        let rows = attrs.get("Raster Rows").and_then(Value::as_i64);
        let cols = attrs.get("Raster Cols").and_then(Value::as_i64);
        if rows != Some(1) || cols != Some(1) {
            return Err(format!(
                "a wind raster of {rows:?} x {cols:?} cells; only a uniform wind is supported"
            ));
        }
        let info = h5.attrs("Plan Data/Plan Information")?;
        let start = info
            .get("Simulation Start Time")
            .and_then(Value::as_text)
            .ok_or("Plan Information has no Simulation Start Time")?;
        let times = timestamps_at(h5, &format!("{WIND}/Timestamp"), parse_datetime(start)?)?;
        let read = |name: &str| -> Result<Vec<f64>, String> {
            let (shape, values) = h5.f32_array(&format!("{WIND}/{name}"))?;
            if shape.first().copied() != Some(times.len() as u64)
                || values.len() != times.len()
                || values.iter().any(|v| !v.is_finite())
            {
                return Err(format!("wind {name}: expected one finite value per row"));
            }
            Ok(values.into_iter().map(f64::from).collect())
        };
        let (vx, vy) = (read("VX")?, read("VY")?);
        if times.is_empty() {
            return Err("wind record without rows".into());
        }
        Ok(Some(Self {
            times,
            vx,
            vy,
            density_ratio: air_density(h5)? / WATER_DENSITY_KG_M3,
            drag,
        }))
    }

    /// Wind components at `seconds` from the start: linear in time between rows, held beyond.
    pub fn velocity(&self, seconds: f64) -> [f64; 2] {
        let n = self.times.len();
        if seconds <= self.times[0] || n == 1 {
            return [self.vx[0], self.vy[0]];
        }
        if seconds >= self.times[n - 1] {
            return [self.vx[n - 1], self.vy[n - 1]];
        }
        let k = self.times.partition_point(|&t| t <= seconds) - 1;
        let w = (seconds - self.times[k]) / (self.times[k + 1] - self.times[k]);
        [
            self.vx[k] + w * (self.vx[k + 1] - self.vx[k]),
            self.vy[k] + w * (self.vy[k + 1] - self.vy[k]),
        ]
    }

    /// Kinematic surface stress `(rho_air / rho_water) Cd |W| W`, ft²/s², at `seconds`.
    pub fn kinematic_stress(&self, seconds: f64) -> [f64; 2] {
        let [x, y] = self.velocity(seconds);
        let speed = x.hypot(y);
        let factor = self.density_ratio * self.drag.coefficient(speed * METRES_PER_FOOT) * speed;
        [factor * x, factor * y]
    }
}

/// Velocity change of a face over `seconds` under the kinematic stress `stress` (ft²/s²) along
/// the unit `normal`, spread over `depth` (ft). Zero for a dry face (depth not above zero).
pub fn face_acceleration(stress: [f64; 2], normal: [f64; 2], depth: f64, seconds: f64) -> f64 {
    if depth.is_nan() || depth <= 0.0 {
        return 0.0;
    }
    (stress[0] * normal[0] + stress[1] * normal[1]) * seconds / depth
}

/// The constant air density of the record, kg/m3 (1.225 when the plan has none).
fn air_density(h5: &H5) -> Result<f64, String> {
    if !h5.exists(AIR_DENSITY)? {
        return Ok(DEFAULT_AIR_DENSITY_KG_M3);
    }
    let attrs = h5.attrs(AIR_DENSITY)?;
    let mode = attrs.get("Mode").and_then(Value::as_text).unwrap_or("");
    let units = attrs
        .get("Constant Units")
        .and_then(Value::as_text)
        .unwrap_or("");
    if mode != "Constant" || units != "kg/m3" {
        return Err(format!(
            "air density Mode = {mode:?}, units {units:?}; a constant in kg/m3 is supported"
        ));
    }
    let (_, values) = h5.f32_array(&format!("{AIR_DENSITY}/Values"))?;
    match values.as_slice() {
        [v] if v.is_finite() && *v > 0.0 => Ok(f64::from(*v)),
        _ => Err("air density: expected one positive value".into()),
    }
}

/// Whether the meteorology group holds only the wind record and its companions (`Wind Speed`,
/// `Wind Direction`, `Air Density`, `Wind`, and the `Attributes` table).
pub fn is_wind_only(h5: &H5) -> Result<bool, String> {
    let (groups, sets) = h5.members(METEOROLOGY)?;
    Ok(groups.iter().any(|g| g == "Wind")
        && groups.iter().all(|g| {
            matches!(
                g.as_str(),
                "Wind" | "Wind Speed" | "Wind Direction" | "Air Density"
            )
        })
        && sets.iter().all(|s| s == "Attributes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_laws_follow_their_published_forms() {
        // Hsu at 10 m/s: (0.4 / (14.56 - 2 ln 10))^2.
        let hsu = DragLaw::Hsu.coefficient(10.0);
        assert!((hsu - (0.4 / (14.56 - 2.0 * 10f64.ln())).powi(2)).abs() < 1e-15);
        assert!((DragLaw::Garratt.coefficient(10.0) - 1.42e-3).abs() < 1e-12);
        assert!((DragLaw::LargePond.coefficient(5.0) - 0.815e-3).abs() < 1e-12);
        assert!((DragLaw::LargePond.coefficient(20.0) - 1.79e-3).abs() < 1e-12);
        assert_eq!(DragLaw::Hsu.coefficient(0.0), 0.0);
        assert!(DragLaw::Andreas.coefficient(10.0) > 0.0);
    }

    #[test]
    fn formulation_names_are_read_by_their_author() {
        assert_eq!(DragLaw::parse("Hsu"), Some(DragLaw::Hsu));
        assert_eq!(DragLaw::parse("Hsu (1988)"), Some(DragLaw::Hsu));
        assert_eq!(DragLaw::parse("Garratt"), Some(DragLaw::Garratt));
        assert_eq!(DragLaw::parse("Large and Pond"), Some(DragLaw::LargePond));
        assert_eq!(DragLaw::parse("Andreas"), Some(DragLaw::Andreas));
        assert_eq!(DragLaw::parse("Constant"), None);
    }

    #[test]
    fn the_record_is_linear_in_time_and_held_beyond_its_rows() {
        let wind = Wind::test_record();
        assert_eq!(wind.velocity(-5.0), [0.0, -2.0]);
        assert_eq!(wind.velocity(50.0), [5.0, -2.0]);
        assert_eq!(wind.velocity(500.0), [10.0, -2.0]);
        let [tx, ty] = wind.kinematic_stress(100.0);
        assert!(tx > 0.0 && ty < 0.0);
        assert_eq!(face_acceleration([1.0, 0.0], [0.0, 1.0], 2.0, 10.0), 0.0);
        assert_eq!(face_acceleration([1.0, 0.0], [1.0, 0.0], 2.0, 10.0), 5.0);
        assert_eq!(face_acceleration([1.0, 0.0], [1.0, 0.0], 0.0, 10.0), 0.0);
        assert_eq!(
            face_acceleration([1.0, 0.0], [1.0, 0.0], f64::NAN, 10.0),
            0.0
        );
    }
}
