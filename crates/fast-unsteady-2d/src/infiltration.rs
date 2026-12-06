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
//!   `min(max(((excess + P) - scs) x (1 / dt), minimum), P x (1 / dt))` (native multiplies by
//!   the reciprocal of the step, which rounds differently from a division), where `excess` is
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

use fast_unsteady_bundle::hdf::H5;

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

/// Native rainfall below this depth (ft) is a dry step.
const DRY_DEPTH: f64 = 1e-30;

#[derive(Debug)]
pub struct CurveNumberLoss {
    cells: Vec<Parameters>,
    reset_seconds: f64,
}

#[derive(Debug, Clone, Copy)]
struct Parameters {
    retention: f64,
    abstraction: f64,
    minimum_rate: f64,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct CellState {
    rainfall: f64,
    infiltrated: f64,
    excess: f64,
    dry_seconds: f64,
    /// Running sum of the step's surface excess rate x dt, ft (never reset).
    excess_total: f64,
}

/// A tentative solve can route losses without changing the accepted storm state.
pub struct LossState<'a> {
    loss: &'a CurveNumberLoss,
    accepted: Vec<CellState>,
    trial: Vec<CellState>,
}

impl Parameters {
    fn new(curve_number: f32, ratio: f32, minimum_in_per_hour: f32) -> Self {
        let cn = f64::from(curve_number).clamp(30.0, 100.0);
        let retention = (1000.0 / cn - 10.0) / 12.0;
        Self {
            retention,
            abstraction: f64::from(ratio) * retention,
            minimum_rate: f64::from(minimum_in_per_hour) / 12.0 / 3600.0,
        }
    }
}

impl CurveNumberLoss {
    /// Read the curve numbers, abstraction ratios, minimum rates (in/hr) and reset time of one
    /// 2D area. `None` when the area has no infiltration layer. The capability guard admits
    /// only this form; anything else is an error here.
    pub fn read(h5: &H5, area: &str, cells: usize) -> Result<Option<Self>, String> {
        let path = format!("Geometry/2D Flow Areas/{area}/Infiltration");
        if !h5.exists(&path)? {
            return Ok(None);
        }
        let cell_values = |name: &str| -> Result<Vec<f32>, String> {
            let path = format!("{path}/{name}");
            let (shape, values) = h5.f32_array(&path)?;
            if shape != [cells as u64] || values.iter().any(|v| !v.is_finite()) {
                return Err(format!("{path}: expected {cells} finite cell values"));
            }
            Ok(values)
        };
        let numbers = cell_values("Curve Number")?;
        let ratios = cell_values("Abstraction Ratio")?;
        let rates = cell_values("Minimum Infiltration Rate")?;
        let reset_hours = reset_hours(h5, &path)?;
        let mut params = Vec::with_capacity(cells);
        for (index, ((cn, ratio), rate)) in numbers.into_iter().zip(ratios).zip(rates).enumerate() {
            if !(0.0..=100.0).contains(&cn) || !(0.0..=1.0).contains(&ratio) || rate < 0.0 {
                return Err(format!(
                    "{path}: invalid curve-number values for cell {index}"
                ));
            }
            params.push(Parameters::new(cn, ratio, rate));
        }
        Ok(Some(Self {
            cells: params,
            reset_seconds: f64::from(reset_hours) * 3600.0,
        }))
    }

    pub fn state(&self) -> LossState<'_> {
        let accepted = vec![CellState::default(); self.cells.len()];
        LossState {
            trial: accepted.clone(),
            accepted,
            loss: self,
        }
    }
}

/// The reset time (hours) of a curve-number layer: its single `Properties` row.
pub fn reset_hours(h5: &H5, layer: &str) -> Result<f32, String> {
    let properties = format!("{layer}/Properties");
    let names = h5.compound_strings(&properties, &["Name"])?;
    let values = h5.compound_f32(&properties, "Value")?;
    match (names.as_slice(), values.as_slice()) {
        ([name], [hours]) if name[0] == RESET_PROPERTY && hours.is_finite() && *hours > 0.0 => {
            Ok(*hours)
        }
        _ => Err(format!(
            "{properties}: expected one positive {RESET_PROPERTY:?} row"
        )),
    }
}

/// The surface excess rate (ft/s): the rain rate less the infiltration rate, floored at +0
/// as native does (the reciprocal cap `depth x (1 / dt)` can leave the difference one
/// rounding either side of zero).
fn excess_rate(rain_rate: f64, infiltration_rate: f64) -> f64 {
    let excess = rain_rate - infiltration_rate;
    if excess > 0.0 { excess } else { 0.0 }
}

impl CellState {
    /// One native step of gross rainfall at `rain_rate` (ft/s) over `dt` seconds; returns the
    /// infiltration rate (ft/s). The step depth is `rain_rate x dt`; the excess that reaches
    /// the surface is [`excess_rate`] x dt.
    fn step(&mut self, p: &Parameters, reset_seconds: f64, rain_rate: f64, dt: f64) -> f64 {
        let rain = rain_rate * dt;
        // Native multiplies by the reciprocal of the step rather than dividing.
        let per_second = 1.0 / dt;
        let rainfall = self.rainfall + rain;
        let infiltration = if rainfall > p.abstraction {
            let available = rainfall - p.abstraction;
            let scs = available * available / ((p.retention + rainfall) - p.abstraction);
            let rate = (((self.excess + rain) - scs) * per_second)
                .max(p.minimum_rate)
                .min(rain * per_second);
            self.infiltrated += rate * dt;
            self.excess = rainfall - self.infiltrated;
            rate
        } else {
            // All of the depth infiltrates; native adds the depth itself to the total and
            // stores the rate `P x (1 / dt)`.
            self.infiltrated += rain;
            self.excess = 0.0;
            rain * per_second
        };
        self.rainfall = rainfall;
        self.excess_total += excess_rate(rain_rate, infiltration) * dt;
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
}

impl LossState<'_> {
    /// Replace gross rainfall rates (ft/s) of a step of `seconds` with the excess rates that
    /// reach the surface. The accepted state is unchanged until
    /// [`accept_trial`](Self::accept_trial).
    pub fn route_trial(&mut self, seconds: f64, rates: &mut [f64]) -> Result<(), String> {
        if !seconds.is_finite()
            || seconds <= 0.0
            || rates.len() != self.accepted.len()
            || rates.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid curve-number time step or rainfall rates".into());
        }
        for (index, rain) in rates.iter_mut().enumerate() {
            let mut state = self.accepted[index];
            let loss = state.step(
                &self.loss.cells[index],
                self.loss.reset_seconds,
                *rain,
                seconds,
            );
            self.trial[index] = state;
            *rain = excess_rate(*rain, loss);
        }
        Ok(())
    }

    pub fn accept_trial(&mut self) {
        std::mem::swap(&mut self.accepted, &mut self.trial);
    }

    /// Infiltrated depth since the last reset, per physical cell, ft.
    pub fn cumulative_depth_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.infiltrated)
    }

    /// Running sum of the step excess, per physical cell, ft.
    pub fn cumulative_excess_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.excess_total)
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
                let rate = state.step(p, reset, rain / DT, DT);
                (rate * DT, state)
            })
            .collect()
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
        let residual = excess_rate(rate, capped) * DT;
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

    #[test]
    fn excess_rate_is_floored_at_positive_zero() {
        assert_eq!(excess_rate(1.0, 0.25), 0.75);
        let below = excess_rate(1.0, 1.0 + f64::EPSILON);
        assert_eq!(below.to_bits(), 0.0_f64.to_bits());
        assert_eq!(excess_rate(1.0, 1.0).to_bits(), 0.0_f64.to_bits());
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
