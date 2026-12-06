//! Materialized gridded rainfall and native mesh interpolation stencils.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::hdf::{H5, Value, trim_fixed};
use fast_unsteady_results::time::{Instant, parse_datetime};

const METEOROLOGY: &str = "Event Conditions/Meteorology";
const ROOT: &str = "Event Conditions/Meteorology/Precipitation";

#[derive(Debug)]
pub struct GriddedRain {
    /// Grid times in binary32 hours from the simulation start, with native's extrapolated
    /// time before the first record: `times[k + 1]` is the end of value row `k`.
    times: Vec<f32>,
    /// Grid cumulative depth in feet (binary32), one row per entry of `times`.
    cumulative_ft: Vec<f32>,
    width: usize,
    areas: Vec<AreaStencil>,
}

#[derive(Debug)]
struct AreaStencil {
    count: usize,
    spans: Vec<std::ops::Range<usize>>,
    indexes: Vec<usize>,
    weights: Vec<f32>,
}

/// One interpolation state: the previous and next pushed columns and their times.
#[derive(Debug, Clone)]
struct MetSlot {
    started: bool,
    t0: f64,
    t1: f64,
    previous: Vec<f64>,
    next: Vec<f64>,
}

/// Per-area interpolation state of a run: native keeps independent step-begin and step-end
/// objects.
#[derive(Debug, Clone)]
pub struct RainState {
    begin: MetSlot,
    end: MetSlot,
    scratch: Vec<f64>,
}

impl MetSlot {
    fn new(count: usize) -> Self {
        Self {
            started: false,
            t0: 0.0,
            t1: -1e30,
            previous: vec![0.0; count],
            next: vec![0.0; count],
        }
    }

    fn push(&mut self, time: f64, column: impl FnOnce(&mut [f64])) {
        if (self.t1 - time).abs() < 1e-10 {
            return;
        }
        if self.t1 < -1e-20 {
            self.previous.fill(0.0);
        } else {
            std::mem::swap(&mut self.previous, &mut self.next);
        }
        column(&mut self.next);
        self.t0 = if self.started { self.t1 } else { 0.0 };
        self.started = true;
        self.t1 = time;
        if (self.t0 - self.t1).abs() < 1e-10 {
            self.previous.copy_from_slice(&self.next);
        }
    }

    /// Linear interpolation between the slots: two multiplies and an add, no fused form.
    fn at(&self, t: f64, out: &mut [f64]) {
        let (t0, t1) = (self.t0, self.t1);
        let (w1, w2) = if t0 < t && t < t1 {
            let w2 = (t - t0) / (t1 - t0);
            (1.0 - w2, w2)
        } else if t == t0 {
            (1.0, 0.0)
        } else if t >= t1 {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        };
        for ((value, &p), &n) in out.iter_mut().zip(&self.previous).zip(&self.next) {
            *value = w1 * p + w2 * n;
        }
    }
}

impl GriddedRain {
    /// Read the native solver's US customary period-accumulation rainfall product.
    pub fn read(h5: &H5, geometry: &Geometry, origin: Instant) -> Result<Option<Self>, String> {
        let (groups, datasets) = h5.members(METEOROLOGY)?;
        if groups.iter().any(|g| g != "Precipitation") || datasets.iter().any(|d| d != "Attributes")
        {
            return Err(format!("unsupported meteorology: {groups:?}, {datasets:?}"));
        }
        if !h5.exists(ROOT)? {
            return Ok(None);
        }
        let attrs = h5.attrs(ROOT)?;
        let mode = attrs.get("Mode").and_then(Value::as_text);
        if mode == Some("None") {
            return Ok(None);
        }
        if mode != Some("Gridded")
            || !attrs
                .get("Data Type")
                .and_then(Value::as_text)
                .is_some_and(|s| s.eq_ignore_ascii_case("per-cum"))
            || attrs.get("Units").and_then(Value::as_text) != Some("in")
        {
            return Err(format!("{ROOT}: expected gridded period depths in inches"));
        }

        let record = timestamps(h5, origin)?;
        let (shape, values) = h5.f32_array(&format!("{ROOT}/Values"))?;
        let [frames, grid_cells] = shape.as_slice() else {
            return Err(format!("{ROOT}: expected a two-dimensional Values dataset"));
        };
        if record.len() < 2
            || *frames as usize != record.len()
            || *grid_cells == 0
            || values.iter().any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(format!("{ROOT}: invalid interval depths"));
        }
        let width = usize::try_from(*grid_cells).map_err(|_| "rainfall grid is too large")?;
        // Native record times: whole hours and the remaining minutes, each in binary32.
        let mut times = Vec::with_capacity(record.len() + 1);
        times.push(0.0_f32);
        for &seconds in &record {
            let hours = (seconds / 3600.0).floor();
            let minutes = ((seconds - hours * 3600.0) / 60.0) as f32;
            times.push((f64::from(hours as f32) + f64::from(minutes / 60.0)) as f32);
        }
        times[0] = times[1] - (times[2] - times[1]);
        // Grid cumulative depth (binary32), skipping periods that end at or before time zero.
        let mut cumulative = vec![0.0_f32; times.len() * width];
        for k in 0..record.len() {
            let (start, end) = (times[k], times[k + 1]);
            let (done, rest) = cumulative.split_at_mut((k + 1) * width);
            let previous = &done[k * width..];
            let row = &mut rest[..width];
            if end > 0.0 {
                let fraction = (end - start.max(0.0)) / (end - start);
                for ((out, &value), &before) in row
                    .iter_mut()
                    .zip(&values[k * width..][..width])
                    .zip(previous)
                {
                    *out = value * fraction + before;
                }
            } else {
                row.copy_from_slice(previous);
            }
        }
        for value in &mut cumulative {
            *value /= 12.0;
        }

        let mut areas = Vec::with_capacity(geometry.areas.len());
        for area in &geometry.areas {
            let path = format!("{ROOT}/2D Flow Areas/{}", area.name);
            let count = area.mesh.physical_cell_count;
            let info = rows::<2, _>(h5.i32_array(&format!("{path}/Cell Info"))?, &path)?;
            let (index_shape, indexes) = h5.i32_array(&format!("{path}/Cell Indexes"))?;
            let (weight_shape, weights) = h5.f32_array(&format!("{path}/Cell Weights"))?;
            if info.len() != count
                || index_shape != [indexes.len() as u64]
                || weight_shape != index_shape
                || indexes.iter().any(|&i| i < 0 || i as usize >= width)
                || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            {
                return Err(format!("{path}: invalid cell interpolation arrays"));
            }
            let spans = info
                .iter()
                .enumerate()
                .map(|(cell, &[offset, length])| {
                    let range = usize::try_from(offset)
                        .ok()
                        .zip(usize::try_from(length).ok())
                        .and_then(|(start, size)| Some(start..start.checked_add(size)?))
                        .filter(|span| !span.is_empty() && span.end <= indexes.len());
                    range.ok_or_else(|| format!("{path}: invalid stencil for cell {cell}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            areas.push(AreaStencil {
                count,
                spans,
                indexes: indexes.iter().map(|&i| i as usize).collect(),
                weights,
            });
        }
        Ok(Some(Self {
            times,
            cumulative_ft: cumulative,
            width,
            areas,
        }))
    }

    /// A fresh interpolation state for an area.
    pub fn state(&self, area: usize) -> RainState {
        let count = self.areas.get(area).map_or(0, |a| a.count);
        RainState {
            begin: MetSlot::new(count),
            end: MetSlot::new(count),
            scratch: vec![0.0; count],
        }
    }

    /// Spatially interpolate grid column `index` onto the area's cells (sequential binary64
    /// weighted sum from zero).
    fn column(&self, area: &AreaStencil, index: usize, out: &mut [f64]) {
        let row = &self.cumulative_ft[index * self.width..][..self.width];
        for (value, span) in out.iter_mut().zip(&area.spans) {
            let mut sum = 0.0;
            for (&grid, &weight) in area.indexes[span.clone()]
                .iter()
                .zip(&area.weights[span.clone()])
            {
                sum += f64::from(row[grid]) * f64::from(weight);
            }
            *value = sum;
        }
    }

    /// The first grid time at or after `t` (the last when none).
    fn index_at(&self, t: f32) -> usize {
        self.times
            .partition_point(|&time| time < t)
            .min(self.times.len() - 1)
    }

    /// Native per-cell rain rate (ft/s) through the step from `begin_hours` to `end_hours`
    /// (the model clock in binary64 hours) of `step_seconds`.
    ///
    /// Native pushes the grid columns at or after the binary32 step begin and end into
    /// independent begin and end objects, interpolates each in time, and divides the
    /// difference by the step. After the record ends, both objects hold the last column and
    /// the rate is zero.
    pub fn step_rates(
        &self,
        area: usize,
        state: &mut RainState,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
        rates: &mut [f64],
    ) -> Result<(), String> {
        let stencil = self.areas.get(area).ok_or("unknown rainfall area")?;
        if rates.len() != stencil.count
            || state.scratch.len() != stencil.count
            || !(begin_hours.is_finite() && end_hours.is_finite() && end_hours > begin_hours)
        {
            return Err("invalid rainfall step".into());
        }
        let t32 = begin_hours as f32;
        let dt32 = (step_seconds as f32) / 3600.0;
        let first = self.index_at(t32);
        let last = self.index_at(t32 + dt32);
        state.begin.push(f64::from(self.times[first]), |out| {
            self.column(stencil, first, out)
        });
        state.end.push(f64::from(self.times[last]), |out| {
            self.column(stencil, last, out)
        });
        state.begin.at(begin_hours, &mut state.scratch);
        state.end.at(end_hours, rates);
        let inverse = 1.0 / (3600.0 * (end_hours - begin_hours)).max(1e-10);
        for (rate, &begin) in rates.iter_mut().zip(&state.scratch) {
            let value = (*rate - begin) * inverse;
            *rate = if value.abs() < 1e-15 { 0.0 } else { value };
        }
        Ok(())
    }
}

fn timestamps(h5: &H5, origin: Instant) -> Result<Vec<f64>, String> {
    let path = format!("{ROOT}/Timestamp");
    let d = h5
        .dataset(&path)?
        .ok_or_else(|| format!("missing {path}"))?;
    let dt = d.raw_datatype().map_err(|e| e.to_string())?;
    if dt.len() < 8 || dt[0] & 0x0f != 3 {
        return Err(format!("{path}: expected fixed strings"));
    }
    let width = u32::from_le_bytes(dt[4..8].try_into().unwrap()) as usize;
    let [count] = d.shape() else {
        return Err(format!("{path}: expected a one-dimensional dataset"));
    };
    let raw = d.read_raw_bytes().map_err(|e| e.to_string())?;
    if width == 0 || (*count as usize).checked_mul(width) != Some(raw.len()) {
        return Err(format!("{path}: invalid timestamp data size"));
    }
    let times = raw
        .chunks_exact(width)
        .map(|bytes| {
            let s = trim_fixed(bytes);
            let (whole, fraction) = match s.split_once('.') {
                Some((whole, fraction)) if fraction.len() == 3 => {
                    let ms: u16 = fraction
                        .parse()
                        .map_err(|_| format!("{path}: invalid timestamp {s:?}"))?;
                    (whole, f64::from(ms) / 1000.0)
                }
                None => (s.as_str(), 0.0),
                _ => return Err(format!("{path}: invalid timestamp {s:?}")),
            };
            Ok((parse_datetime(whole)? - origin) as f64 + fraction)
        })
        .collect::<Result<Vec<_>, String>>()?;
    if times.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("{path}: times must be strictly increasing"));
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One grid cell, one mesh cell: frames ending at 0, 1, 2 and 3 minutes holding 0, 0.6,
    /// 1.2 and 0 inches.
    fn rain() -> GriddedRain {
        let times = vec![-1.0 / 60.0, 0.0, 1.0 / 60.0, 2.0 / 60.0, 3.0 / 60.0];
        let values = [0.0_f32, 0.6, 1.2, 0.0];
        let mut cumulative = vec![0.0_f32];
        for (k, &v) in values.iter().enumerate() {
            let before = cumulative[k];
            cumulative.push(if times[k + 1] > 0.0 {
                v + before
            } else {
                before
            });
        }
        GriddedRain {
            times: times.into_iter().map(|t: f64| t as f32).collect(),
            cumulative_ft: cumulative.into_iter().map(|c| c / 12.0).collect(),
            width: 1,
            areas: vec![AreaStencil {
                count: 1,
                spans: std::iter::once(0..1).collect(),
                indexes: vec![0],
                weights: vec![1.0],
            }],
        }
    }

    #[test]
    fn rates_follow_the_record_and_stop_after_it() {
        let rain = rain();
        let mut state = rain.state(0);
        let mut rate = [0.0];
        let mut depth = 0.0;
        let mut hours = 0.0;
        let step = 30.0;
        for _ in 0..12 {
            let end = hours + step / 3600.0;
            rain.step_rates(0, &mut state, hours, end, step, &mut rate)
                .unwrap();
            assert!(rate[0] >= 0.0);
            depth += rate[0] * ((end - hours) * 3600.0);
            hours = end;
        }
        assert!((depth * 12.0 - 1.8).abs() < 1e-5, "{depth}");
        let end = hours + step / 3600.0;
        rain.step_rates(0, &mut state, hours, end, step, &mut rate)
            .unwrap();
        assert_eq!(rate, [0.0]);
    }

    #[test]
    fn invalid_steps_are_refused() {
        let rain = rain();
        let mut state = rain.state(0);
        let mut rate = [0.0];
        assert!(
            rain.step_rates(0, &mut state, 0.1, 0.1, 0.0, &mut rate)
                .is_err()
        );
        assert!(
            rain.step_rates(1, &mut state, 0.0, 0.1, 360.0, &mut rate)
                .is_err()
        );
    }
}
