//! The water a plan's rain and inflow bring over its window, read before any hydraulic step.
//! `advise` uses it to find the storm's peak and to weigh the steps it probed.

use crate::boundary::{self, BoundaryKind, InternalLine};
use crate::geometry::Geometry;
use crate::precipitation;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::precipitation_hydrograph;
use fast_unsteady_results::time::parse_datetime;

/// The points of a [`Storm`] at most.
const POINTS: f64 = 1000.0;

/// The mean depth of water (ft) over the 2D areas that has fallen or flowed in since the start of
/// the window, at even times. Losses and outflow are not taken off.
#[derive(Debug, Clone, PartialEq)]
pub struct Storm {
    step_seconds: f64,
    water_ft: Vec<f64>,
    /// Shares of the total that fell as rain and that entered through boundary lines.
    pub rain_ft: f64,
    pub inflow_ft: f64,
}

/// `(seconds, value)` points joined by straight lines, held outside them.
fn interpolate(points: &[(f64, f64)], at: f64) -> f64 {
    let after = points.partition_point(|&(t, _)| t < at);
    match (after.checked_sub(1).map(|i| points[i]), points.get(after)) {
        (Some((t0, v0)), Some(&(t1, v1))) => v0 + (v1 - v0) * (at - t0) / (t1 - t0),
        (Some((_, v)), None) | (None, Some(&(_, v))) => v,
        (None, None) => 0.0,
    }
}

impl Storm {
    /// A storm from its cumulative depth (ft) at every `step_seconds`, all of it rain.
    pub fn of(step_seconds: f64, water_ft: Vec<f64>) -> Self {
        Self {
            step_seconds,
            rain_ft: water_ft.last().copied().unwrap_or(0.0),
            water_ft: if water_ft.is_empty() {
                vec![0.0]
            } else {
                water_ft
            },
            inflow_ft: 0.0,
        }
    }

    /// The storm of a window of `window_seconds` stepped by `base_step_seconds`; `None` for a
    /// plan whose water does not grow.
    pub(crate) fn read(
        bundle: &Bundle,
        geometry: &Geometry,
        window_seconds: i64,
        base_step_seconds: f64,
    ) -> Result<Option<Self>, String> {
        let start = parse_datetime(&bundle.summary.plan.simulation_start)?;
        let area: f64 = geometry
            .areas
            .iter()
            .flat_map(|area| &area.mesh.cells[..area.mesh.physical_cell_count])
            .map(|cell| f64::from(cell.surface_area))
            .sum();
        // Each area can have its own clock. Interpolate its cumulative depth first,
        // then average over the entire domain (including areas without a record).
        let records = precipitation_hydrograph::read_all(bundle)?;
        let area_record = !records.is_empty();
        let mut storms = Vec::new();
        if !area_record && let Some(periods) = precipitation::mean_depths(&bundle.h5, start)? {
            let length = match periods.as_slice() {
                [(first, _), (second, _), ..] => second - first,
                _ => 0.0,
            };
            let mut total = 0.0;
            let mut fallen = Vec::new();
            fallen.extend(periods.first().map(|&(end, _)| (end - length, 0.0)));
            for (end, depth) in periods {
                total += depth / 12.0;
                while fallen.last().is_some_and(|&(t, _)| t >= end) {
                    fallen.pop();
                }
                fallen.push((end, total));
            }
            storms.push((1.0, fallen));
        }
        for record in records {
            let mesh = &geometry
                .areas
                .iter()
                .find(|a| a.name == record.area)
                .ok_or_else(|| format!("unknown precipitation area {:?}", record.area))?
                .mesh;
            let surface: f64 = mesh.cells[..mesh.physical_cell_count]
                .iter()
                .map(|cell| f64::from(cell.surface_area))
                .sum();
            let curve = precipitation::area_storm_curve(&record.ordinates, base_step_seconds)?;
            storms.push((surface / area.max(1.0), curve));
        }
        let fallen = |t| {
            storms
                .iter()
                .map(|(weight, points)| weight * interpolate(points, t))
                .sum::<f64>()
        };
        let mut internal: Vec<Vec<InternalLine>> = Vec::new();
        let lines =
            boundary::read_with_reach(bundle, geometry, true, area_record, Some(&mut internal))?;
        let mut inflows: Vec<_> = lines
            .iter()
            .flatten()
            .filter_map(|line| match &line.kind {
                BoundaryKind::Flow { series, .. } => Some(series),
                _ => None,
            })
            .collect();
        inflows.extend(internal.iter().flatten().map(|line| &line.series));
        // A whole number of base steps, so a start taken from the storm keeps the plan's clock.
        let base = base_step_seconds;
        let stride = (window_seconds as f64 / POINTS / base).ceil().max(1.0) * base;
        let points = (window_seconds as f64 / stride).ceil() as usize + 1;
        let (mut water_ft, mut inflow_ft) = (Vec::with_capacity(points), 0.0);
        let flow_at = |t: f64| {
            inflows
                .iter()
                .map(|series| series.at(t).max(0.0))
                .sum::<f64>()
        };
        let dry = fallen(0.0);
        for k in 0..points {
            let t = k as f64 * stride;
            if k > 0 && !inflows.is_empty() {
                inflow_ft += flow_at(t - 0.5 * stride) * stride / area.max(1.0);
            }
            water_ft.push(fallen(t) - dry + inflow_ft);
        }
        let total = water_ft.last().copied().unwrap_or(0.0);
        Ok((total > 0.0).then_some(Self {
            step_seconds: stride,
            rain_ft: total - inflow_ft,
            water_ft,
            inflow_ft,
        }))
    }

    /// The water (ft) since the start of the window.
    pub fn water_at(&self, seconds: f64) -> f64 {
        let last = self.water_ft.len() - 1;
        let at = (seconds / self.step_seconds).clamp(0.0, last as f64);
        let before = (at as usize).min(last);
        let after = (before + 1).min(last);
        self.water_ft[before] + (self.water_ft[after] - self.water_ft[before]) * at.fract()
    }

    /// The start (seconds) of the `span_seconds` that bring the most water. Of nearly equal ones
    /// the first.
    pub fn peak_start(&self, span_seconds: f64) -> f64 {
        let span = (span_seconds / self.step_seconds).round().max(1.0) as usize;
        let water = &self.water_ft;
        let gain = |k: usize| water[(k + span).min(water.len() - 1)] - water[k];
        let most = (0..water.len()).map(gain).fold(0.0, f64::max);
        let first = (0..water.len()).find(|&k| gain(k) >= 0.95 * most);
        first.unwrap_or(0) as f64 * self.step_seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_peak_is_the_first_of_the_wettest_spans() {
        let storm = |water_ft: &[f64]| Storm::of(60.0, water_ft.to_vec());
        let burst = storm(&[0.0, 0.1, 0.2, 0.9, 1.6, 1.7, 1.8]);
        assert_eq!(burst.peak_start(60.0), 120.0);
        assert_eq!(burst.peak_start(120.0), 120.0);
        assert_eq!(burst.water_at(90.0), 0.15000000000000002);
        assert_eq!(burst.water_at(1e9), 1.8);
        // Steady rain has no peak.
        assert_eq!(storm(&[0.0, 0.1, 0.2, 0.3]).peak_start(60.0), 0.0);
    }

    #[test]
    fn delayed_area_rain_uses_the_second_ordinate_from_zero_then_stops() {
        for anchor in [0.0, 9.0] {
            let rows = [[1.0 / 24.0, anchor], [2.0 / 24.0, 1.0]];
            let curve = precipitation::area_storm_curve(&rows, 60.0).unwrap();
            // One of two equal areas is dry. The other receives two inches.
            for (seconds, inches) in [(0.0, 0.0), (3600.0, 0.5), (7200.0, 1.0), (9000.0, 1.0)] {
                assert!((0.5 * interpolate(&curve, seconds) * 12.0 - inches).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn storm_uses_whole_steps_ending_in_each_period() {
        let rows = [[0.0, 0.0], [1.0 / 24.0, 1.0], [2.0 / 24.0, 4.0]];
        let curve = precipitation::area_storm_curve(&rows, 2400.0).unwrap();
        // Steps ending at minutes 40, 80 and 120 use rates 1, 4 and 4 inches per hour.
        for (seconds, inches) in [
            (2400.0, 2.0 / 3.0),
            (4800.0, 10.0 / 3.0),
            (7200.0, 6.0),
            (9600.0, 6.0),
        ] {
            assert!((interpolate(&curve, seconds) * 12.0 - inches).abs() < 1e-6);
        }
    }

    #[test]
    fn points_hold_outside_their_range() {
        let points = [(10.0, 1.0), (20.0, 3.0)];
        let values = [0.0, 10.0, 15.0, 20.0, 99.0].map(|t| interpolate(&points, t));
        assert_eq!(values, [1.0, 1.0, 2.0, 3.0, 3.0]);
        assert_eq!(interpolate(&[], 5.0), 0.0);
    }
}
