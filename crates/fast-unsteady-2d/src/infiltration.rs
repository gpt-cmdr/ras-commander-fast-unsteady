//! Materialized SCS curve-number losses and accepted per-cell event state.

use fast_unsteady_bundle::hdf::H5;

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
    pervious_fraction: f64,
}

#[derive(Default, Clone, Copy)]
struct CellState {
    rainfall: f64,
    potential_excess: f64,
    cumulative_loss: f64,
    dry_seconds: f64,
}

/// A tentative solve can route losses without changing the accepted storm state.
pub struct LossState<'a> {
    loss: &'a CurveNumberLoss,
    accepted: Vec<CellState>,
    trial: Vec<CellState>,
}

impl CurveNumberLoss {
    #[cfg(test)]
    pub(crate) fn uniform_for_test(
        cells: usize,
        cn: f32,
        abstraction_ratio: f32,
        min_rate_in_hr: f32,
        impervious_pct: f32,
        reset_hours: f32,
    ) -> Self {
        let retention = (1000.0 / f64::from(cn) - 10.0) / 12.0;
        let param = Parameters {
            retention,
            abstraction: f64::from(abstraction_ratio) * retention,
            minimum_rate: f64::from(min_rate_in_hr) / (12.0 * 3600.0),
            pervious_fraction: 1.0 - f64::from(impervious_pct) / 100.0,
        };
        let mut params = Vec::with_capacity(cells);
        for _ in 0..cells {
            params.push(Parameters { ..param });
        }
        Self {
            cells: params,
            reset_seconds: 3600.0 * f64::from(reset_hours),
        }
    }

    /// Read native curve numbers, abstraction ratios, rates in in/hr, and impervious area.
    pub fn read(h5: &H5, area: &str, cells: usize) -> Result<Option<Self>, String> {
        let area = format!("Geometry/2D Flow Areas/{area}");
        let path = format!("{area}/Infiltration");
        if !h5.exists(&path)? {
            return Ok(None);
        }
        let cell_values = |path: &str| -> Result<Vec<f32>, String> {
            let (shape, values) = h5.f32_array(path)?;
            if shape != [cells as u64] || values.iter().any(|v| !v.is_finite()) {
                return Err(format!("{path}: expected {cells} finite cell values"));
            }
            Ok(values)
        };
        let numbers = cell_values(&format!("{path}/Curve Number"))?;
        let ratio = cell_values(&format!("{path}/Abstraction Ratio"))?;
        let rates = cell_values(&format!("{path}/Minimum Infiltration Rate"))?;
        let properties = format!("{path}/Properties");
        let names = h5.compound_strings(&properties, &["Name"])?;
        let values = h5.compound_f32(&properties, "Value")?;
        let reset_hours = names
            .iter()
            .zip(values)
            .find_map(|(row, value)| (row[0] == "SCS Initial Loss Reset Time").then_some(value))
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| format!("{path}: invalid SCS initial loss reset time"))?;
        let path_impervious = format!("{area}/Percent Impervious/Percent Impervious");
        let impervious = if h5.exists(&path_impervious)? {
            cell_values(&path_impervious)?
        } else {
            vec![0.0; cells]
        };
        let mut params = Vec::with_capacity(cells);
        for (index, (((cn, ratio), rate), impervious)) in numbers
            .into_iter()
            .zip(ratio)
            .zip(rates)
            .zip(impervious)
            .enumerate()
        {
            if !(1.0..=100.0).contains(&cn)
                || !(0.0..=1.0).contains(&ratio)
                || rate < 0.0
                || !(0.0..=100.0).contains(&impervious)
            {
                return Err(format!(
                    "{path}: invalid curve-number values for cell {index}"
                ));
            }
            let retention = (1000.0 / f64::from(cn) - 10.0) / 12.0;
            params.push(Parameters {
                retention,
                abstraction: f64::from(ratio) * retention,
                minimum_rate: f64::from(rate) / (12.0 * 3600.0),
                pervious_fraction: 1.0 - f64::from(impervious) / 100.0,
            });
        }
        Ok(Some(Self {
            cells: params,
            reset_seconds: 3600.0 * f64::from(reset_hours),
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

impl LossState<'_> {
    /// Replace gross rainfall depths with net rainfall depths, in feet.
    pub fn route_trial(&mut self, seconds: f64, rainfall_ft: &mut [f64]) -> Result<(), String> {
        if !seconds.is_finite()
            || seconds <= 0.0
            || rainfall_ft.len() != self.accepted.len()
            || rainfall_ft.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid curve-number time step or rainfall depths".into());
        }
        for (index, rain) in rainfall_ft.iter_mut().enumerate() {
            let p = &self.loss.cells[index];
            let mut state = self.accepted[index];
            let mut loss = 0.0;
            if *rain > 0.0 && p.retention > 0.0 && p.pervious_fraction > 0.0 {
                state.rainfall += *rain;
                let available = (state.rainfall - p.abstraction).max(0.0);
                let excess = available * available / (available + p.retention);
                let potential_loss = *rain - (excess - state.potential_excess);
                loss =
                    potential_loss.max(p.minimum_rate * seconds).min(*rain) * p.pervious_fraction;
                state.potential_excess = excess;
            }
            if loss > 0.0 {
                state.dry_seconds = 0.0;
                state.cumulative_loss += loss;
            } else {
                state.dry_seconds += seconds;
                if state.dry_seconds >= self.loss.reset_seconds {
                    state.rainfall = 0.0;
                    state.potential_excess = 0.0;
                }
            }
            self.trial[index] = state;
            *rain -= loss;
        }
        Ok(())
    }

    pub fn accept_trial(&mut self) {
        std::mem::swap(&mut self.accepted, &mut self.trial);
    }

    pub fn cumulative_depth_ft(&self) -> impl Iterator<Item = f64> + '_ {
        self.accepted.iter().map(|state| state.cumulative_loss)
    }
}
