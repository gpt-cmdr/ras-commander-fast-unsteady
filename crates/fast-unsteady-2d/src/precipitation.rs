//! Materialized gridded rainfall and native mesh interpolation stencils.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::hdf::{H5, Value, trim_fixed};
use fast_unsteady_results::time::{Instant, parse_datetime};

const METEOROLOGY: &str = "Event Conditions/Meteorology";
pub(crate) const ROOT: &str = "Event Conditions/Meteorology/Precipitation";
const STRUCTURES: &str = "Geometry/Structures/Attributes";

/// Feet per inch used by the area-hydrograph depth record. The lower binary32
/// neighbor reproduces the saved precipitation depths on the 7.0.2 reference cases.
const AREA_HYDROGRAPH_FEET_PER_INCH: f32 = (1.0_f32 / 12.0).next_down();

/// Key of the refusal for a rain step that straddles a record time where the rain rate changes,
/// in a plan with structures. The engine splits such a step exactly by time, as in every other
/// plan; no HEC-RAS run with structures confirms it, so the rain-with-structures cell refuses the
/// step unless the caller opts in by the same key (`Gate::RainStraddlingStep`).
pub const STRADDLING_STEP: &str = "event.2d_rainfall.straddling_step";

#[derive(Debug)]
pub struct GriddedRain {
    /// Grid times in binary32 hours from the simulation start, with native's extrapolated
    /// time before the first record: `times[k + 1]` is the end of value row `k`.
    times: Vec<f32>,
    /// Grid cumulative depth in feet (binary32), one row per entry of `times`.
    cumulative_ft: Vec<f32>,
    width: usize,
    areas: Vec<AreaStencil>,
    uniform: bool,
    /// For a plan with structures, whether the rain rate changes at each entry of `times`
    /// ([`Record::rate_changes`]); a step that straddles such a time is refused. `None` without
    /// structures.
    straddle: Option<Vec<bool>>,
    /// Integrate over every covered period after the caller opts into straddling steps.
    split_straddles: bool,
}

/// A gridded rain record as the engine reads it, before any mesh interpolation.
struct Record {
    /// Record times in seconds from the simulation start.
    seconds: Vec<f64>,
    /// [`GriddedRain::times`]: binary32 hours with native's extrapolated first time.
    times: Vec<f32>,
    /// Period depths in inches, one row of `width` grid cells per record time.
    values: Vec<f32>,
    width: usize,
}

#[derive(Debug)]
struct AreaStencil {
    count: usize,
    spans: Vec<std::ops::Range<usize>>,
    indexes: Vec<usize>,
    weights: Vec<f32>,
}

/// One native "metdata" object: the previous and next pushed columns and their times.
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
    /// [`crate::assumed_rules::RAIN_SUM_ORDER_ENV`], off by default: the stencil sum runs
    /// over two lanes.
    two_lanes: bool,
}

impl RainState {
    /// Turn on the stencil order of [`crate::assumed_rules::RAIN_SUM_ORDER_ENV`].
    pub(crate) fn use_two_lanes(&mut self, on: bool) {
        self.two_lanes = on;
    }
}

/// Two lanes over whole pairs of stencil entries, then an odd last term.
fn two_lane_sum(indexes: &[usize], weights: &[f32], row: &[f32]) -> f64 {
    let term = |k: usize| f64::from(row[indexes[k]]) * f64::from(weights[k]);
    let paired = indexes.len() & !1;
    let mut lanes = [0.0_f64; 2];
    for k in 0..paired {
        lanes[k % 2] += term(k);
    }
    let pairs = lanes[0] + lanes[1];
    if paired < indexes.len() {
        pairs + term(paired)
    } else {
        pairs
    }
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

impl Record {
    /// Read the native solver's US customary period-accumulation rainfall product.
    fn read(h5: &H5, origin: Instant) -> Result<Option<Self>, String> {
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
        Ok(Some(Self {
            seconds: record,
            times,
            values,
            width,
        }))
    }

    /// Whether the rain rate changes at each of [`Record::times`]: `changes[j]` compares the
    /// period ending at `times[j]` with the period starting there, in any grid cell, with the
    /// rate taken as zero before the first period and after the last. Two periods of different
    /// lengths compare their rates (depth over length, cross-multiplied).
    fn rate_changes(&self) -> Vec<bool> {
        let n = self.seconds.len();
        let row = |k: usize| &self.values[k * self.width..][..self.width];
        let length = |k: usize| self.seconds[k.max(1)] - self.seconds[k.max(1) - 1];
        let wet = |k: usize| row(k).iter().any(|&v| v != 0.0);
        let mut changes = Vec::with_capacity(n + 1);
        changes.push(wet(0));
        for j in 1..n {
            let (before, after) = (length(j - 1), length(j));
            changes.push(
                row(j - 1)
                    .iter()
                    .zip(row(j))
                    .any(|(&a, &b)| f64::from(a) * after != f64::from(b) * before),
            );
        }
        changes.push(wet(n - 1));
        changes
    }
}

impl GriddedRain {
    /// Use the cell-source interpolation path with one depth column for the whole flow area.
    pub(crate) fn read_area_hydrograph(
        record: fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation,
        geometry: &Geometry,
        origin: Instant,
    ) -> Result<Self, String> {
        let [area] = geometry.areas.as_slice() else {
            return Err("precipitation hydrograph requires exactly one 2D flow area".into());
        };
        if area.name != record.area || parse_datetime(&record.start_date)? != origin {
            return Err("precipitation hydrograph must name the computed area and start at the simulation start".into());
        }
        Self::area_hydrograph(&record.ordinates, area.mesh.physical_cell_count)
    }

    fn area_hydrograph(ordinates: &[[f32; 2]], cell_count: usize) -> Result<Self, String> {
        let times: Vec<_> = ordinates.iter().map(|[day, _]| *day * 24.0).collect();
        if times.iter().any(|v| !v.is_finite()) || times.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("invalid precipitation hydrograph times in hours".into());
        }
        let mut cumulative_inches = 0.0_f32;
        let cumulative_ft: Vec<_> = ordinates
            .iter()
            .map(|[_, depth]| {
                cumulative_inches += *depth;
                cumulative_inches * AREA_HYDROGRAPH_FEET_PER_INCH
            })
            .collect();
        if cumulative_ft.iter().any(|v| !v.is_finite()) {
            return Err("precipitation hydrograph has non-finite cumulative depth".into());
        }
        Ok(Self {
            times,
            cumulative_ft,
            width: 1,
            areas: vec![AreaStencil {
                count: cell_count,
                spans: Vec::new(),
                indexes: Vec::new(),
                weights: Vec::new(),
            }],
            uniform: true,
            straddle: None,
            split_straddles: false,
        })
    }

    /// Read the native solver's US customary period-accumulation rainfall product.
    pub fn read(h5: &H5, geometry: &Geometry, origin: Instant) -> Result<Option<Self>, String> {
        let Some(record) = Record::read(h5, origin)? else {
            return Ok(None);
        };
        let structures = h5.shape(STRUCTURES)?.and_then(|s| s.first().copied());
        let straddle = (structures.unwrap_or(0) > 0).then(|| record.rate_changes());
        let Record {
            seconds: record,
            times,
            values,
            width,
        } = record;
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
            uniform: false,
            straddle,
            split_straddles: false,
        }))
    }

    /// For a plan with structures, the first record time strictly inside the step at which the
    /// rain rate changes; `None` otherwise.
    fn straddled(&self, begin_hours: f64, end_hours: f64) -> Option<f32> {
        first_straddle(
            &self.times,
            self.straddle.as_deref()?,
            begin_hours,
            end_hours,
        )
    }

    /// Split a straddling step by time instead of refusing it (`Gate::RainStraddlingStep`).
    pub(crate) fn split_straddling_steps(&mut self) {
        self.split_straddles = self.straddle.is_some();
    }

    /// A fresh interpolation state for an area.
    pub fn state(&self, area: usize) -> RainState {
        let count = self.areas.get(area).map_or(0, |a| a.count);
        RainState {
            begin: MetSlot::new(count),
            end: MetSlot::new(count),
            scratch: vec![0.0; count],
            two_lanes: false,
        }
    }

    /// Spatially interpolate grid column `index` onto the area's cells.
    ///
    /// Native sums a cell's binary64 products `depth × weight` as a four-lane vector
    /// reduction: term `k` accumulates into lane `k mod 4` (each lane from zero), then the
    /// lanes combine as `(lane0 + lane2) + (lane1 + lane3)`. A sequential sum differs in the
    /// last bit in a few cells, which reaches the capped infiltration excess (#21).
    ///
    /// With `two_lanes` ([`crate::assumed_rules::RAIN_SUM_ORDER_ENV`]) the sum runs over two
    /// lanes instead, which gives the same result for 1, 2 and 4 entries.
    fn column(&self, area: &AreaStencil, index: usize, two_lanes: bool, out: &mut [f64]) {
        let row = &self.cumulative_ft[index * self.width..][..self.width];
        if self.uniform {
            out.fill(f64::from(row[0]));
            return;
        }
        for (value, span) in out.iter_mut().zip(&area.spans) {
            if two_lanes {
                *value = two_lane_sum(
                    &area.indexes[span.clone()],
                    &area.weights[span.clone()],
                    row,
                );
                continue;
            }
            let mut lanes = [0.0_f64; 4];
            for (k, (&grid, &weight)) in area.indexes[span.clone()]
                .iter()
                .zip(&area.weights[span.clone()])
                .enumerate()
            {
                lanes[k % 4] += f64::from(row[grid]) * f64::from(weight);
            }
            *value = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
        }
    }

    /// The first grid time at or after `t` (the last when none).
    fn index_at(&self, t: f32) -> usize {
        self.times
            .partition_point(|&time| time < t)
            .min(self.times.len() - 1)
    }

    /// Evaluate cumulative rain from the two records immediately bracketing the endpoint.
    /// A step can span several grid periods, so the previous step's column is insufficient.
    fn cumulative_at(
        &self,
        stencil: &AreaStencil,
        hours: f64,
        two_lanes: bool,
        slot: &mut MetSlot,
        out: &mut [f64],
    ) {
        let upper = self.times.partition_point(|&time| f64::from(time) < hours);
        let before = upper.saturating_sub(1);
        let after = upper.min(self.times.len() - 1);
        slot.t0 = f64::from(self.times[before]);
        slot.t1 = f64::from(self.times[after]);
        self.column(stencil, before, two_lanes, &mut slot.previous);
        self.column(stencil, after, two_lanes, &mut slot.next);
        slot.at(hours, out);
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
        // Rain with structures: the fail-closed run-time stop for a step that straddles a record
        // time where the rate changes (Courant steps are only known here; fixed steps are refused
        // at admission, `route::admission::straddling_step`).
        if !self.split_straddles
            && let Some(record) = self.straddled(begin_hours, end_hours)
        {
            return Err(format!(
                "{STRADDLING_STEP}: the step from {begin_hours} h to {end_hours} h straddles the \
                 rain record time {record} h, where the rate changes; native's rain over such a \
                 step is not established with structures"
            ));
        }
        let two_lanes = state.two_lanes;
        if self.split_straddles {
            self.cumulative_at(
                stencil,
                begin_hours,
                two_lanes,
                &mut state.begin,
                &mut state.scratch,
            );
            self.cumulative_at(stencil, end_hours, two_lanes, &mut state.end, rates);
        } else {
            let t32 = begin_hours as f32;
            let dt32 = (step_seconds as f32) / 3600.0;
            let first = self.index_at(t32);
            let last = self.index_at(t32 + dt32);
            state.begin.push(f64::from(self.times[first]), |out| {
                self.column(stencil, first, two_lanes, out)
            });
            state.end.push(f64::from(self.times[last]), |out| {
                self.column(stencil, last, two_lanes, out)
            });
            state.begin.at(begin_hours, &mut state.scratch);
            state.end.at(end_hours, rates);
        }
        let inverse = 1.0 / (3600.0 * (end_hours - begin_hours)).max(1e-10);
        for (rate, &begin) in rates.iter_mut().zip(&state.scratch) {
            let value = (*rate - begin) * inverse;
            *rate = if value.abs() < 1e-15 { 0.0 } else { value };
        }
        Ok(())
    }
}

/// The first fixed computation step that straddles a rain record time where the rate changes, as
/// `(begin hours, end hours, record hours)`. Steps are `step_seconds` long from the simulation
/// start, the last one cut at `duration_seconds`, as the fixed-step run takes them.
///
/// `Ok(None)` also when the plan has no gridded record, or when the record or the step cannot be
/// read: the run refuses those itself.
pub(crate) fn fixed_step_straddle(
    h5: &H5,
    origin: Instant,
    step_seconds: i64,
    duration_seconds: i64,
) -> Result<Option<(f64, f64, f32)>, String> {
    let Ok(Some(record)) = Record::read(h5, origin) else {
        return Ok(None);
    };
    let changes = record.rate_changes();
    Ok(first_fixed_straddle(
        &record.times,
        &changes,
        step_seconds,
        duration_seconds,
    ))
}

/// [`fixed_step_straddle`] on record times (binary32 hours) and their rate-change flags.
fn first_fixed_straddle(
    times: &[f32],
    changes: &[bool],
    step_seconds: i64,
    duration_seconds: i64,
) -> Option<(f64, f64, f32)> {
    if step_seconds <= 0 || duration_seconds <= 0 {
        return None;
    }
    for (&time, _) in times.iter().zip(changes).filter(|&(_, &c)| c) {
        let hours = f64::from(time);
        if hours <= 0.0 {
            continue;
        }
        let begin = (hours * 3600.0 / step_seconds as f64).floor() as i64 * step_seconds;
        if begin >= duration_seconds {
            break;
        }
        let end = (begin + step_seconds).min(duration_seconds);
        let (begin, end) = (begin as f64 / 3600.0, end as f64 / 3600.0);
        if strictly_inside(hours, begin, end) {
            return Some((begin, end, time));
        }
    }
    None
}

/// The first of `times` strictly inside the step `begin..end` (hours) whose `changes` entry is set.
fn first_straddle(times: &[f32], changes: &[bool], begin: f64, end: f64) -> Option<f32> {
    let from = times.partition_point(|&t| f64::from(t) <= begin);
    times[from..]
        .iter()
        .zip(&changes[from..])
        .take_while(|&(&t, _)| f64::from(t) < end)
        .find(|&(&t, &change)| change && strictly_inside(f64::from(t), begin, end))
        .map(|(&t, _)| t)
}

/// Whether `time` lies inside the step by more than two binary32 spacings from either end. The
/// engine's record times are binary32 hours, so a record closer than that to a step boundary is
/// on the boundary.
fn strictly_inside(time: f64, begin: f64, end: f64) -> bool {
    let spacing = |hours: f64| {
        let x = (hours.abs() as f32).max(f32::MIN_POSITIVE);
        f64::from(f32::from_bits(x.to_bits() + 1) - x)
    };
    time - begin > 2.0 * spacing(time.abs().max(begin.abs()))
        && end - time > 2.0 * spacing(time.abs().max(end.abs()))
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
            uniform: false,
            straddle: None,
            split_straddles: false,
        }
    }

    #[test]
    fn area_hydrograph_delivers_uniform_depth_and_ends_dry() {
        let rain =
            GriddedRain::area_hydrograph(&[[0.0, 0.0], [0.25, 0.0], [0.5, 1.5], [0.75, 0.5]], 3)
                .unwrap();
        let mut state = rain.state(0);
        let mut rates = [0.0; 3];
        let mut depth = 0.0;
        for hour in 0..24 {
            let end = hour + 1;
            rain.step_rates(
                0,
                &mut state,
                f64::from(hour),
                f64::from(end),
                3600.0,
                &mut rates,
            )
            .unwrap();
            assert!(rates.iter().all(|&v| v == rates[0] && v >= 0.0));
            if !(6..18).contains(&hour) {
                assert_eq!(rates, [0.0; 3]);
            } else {
                let depth_in = if hour < 12 { 0.25 } else { 1.0 / 12.0 };
                assert!((rates[0] * 3600.0 * 12.0 - depth_in).abs() < 1e-7);
            }
            depth += rates[0] * 3600.0;
        }
        assert!((depth - 2.0 * f64::from(AREA_HYDROGRAPH_FEET_PER_INCH)).abs() < 1e-15);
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

    /// Chippewa_2D cell 13's stencil: the four-lane order differs from a sequential sum in
    /// the last bit for a uniform 0.001 in grid depth.
    #[test]
    fn stencil_sum_uses_the_native_lane_order() {
        let weights = [0.301_057_f32, 0.690_046_9, 0.002_702_263_6, 0.006_193_806_4];
        let depth = 0.001_f32 / 12.0;
        let rain = GriddedRain {
            times: vec![0.0, 1.0],
            cumulative_ft: vec![depth; 4],
            width: 4,
            areas: vec![AreaStencil {
                count: 1,
                spans: std::iter::once(0..4).collect(),
                indexes: vec![0, 1, 2, 3],
                weights: weights.to_vec(),
            }],
            uniform: false,
            straddle: None,
            split_straddles: false,
        };
        let mut out = [0.0];
        rain.column(&rain.areas[0], 0, false, &mut out);
        let t = weights.map(|w| f64::from(depth) * f64::from(w));
        let lanes = (t[0] + t[2]) + (t[1] + t[3]);
        let sequential = ((t[0] + t[1]) + t[2]) + t[3];
        assert_ne!(lanes, sequential, "the case must tell the orders apart");
        assert_eq!(out[0].to_bits(), lanes.to_bits());
    }

    /// The rain-sum switch: two lanes over pairs, then the odd entry. Three entries tell it
    /// apart from the four-lane order; four entries do not.
    #[test]
    fn two_lane_sum_adds_the_odd_entry_last() {
        let row = [1.0_f32; 4];
        let small = f32::EPSILON * f32::EPSILON / 128.0; // 2^-53
        let weights = [small, small, 1.0];
        let two = two_lane_sum(&[0, 1, 2], &weights, &row);
        let (t0, t2) = (f64::from(small), 1.0_f64);
        assert_eq!(two, (t0 + t0) + t2);
        let four_lanes = (t0 + t2) + t0;
        assert_ne!(two, four_lanes, "the case must tell the orders apart");
        let weights = [0.301_057_f32, 0.690_046_9, 0.002_702_263_6, 0.006_193_806_4];
        let t = weights.map(f64::from);
        assert_eq!(
            two_lane_sum(&[0, 1, 2, 3], &weights, &row),
            (t[0] + t[2]) + (t[1] + t[3])
        );
    }

    /// A rejected trial advances the interpolation objects. The prototype Courant driver
    /// therefore retries from a copy of the accepted state; retrying from the advanced state
    /// would read the rejected step's end column (about 1.8 in instead of 0.6 in).
    #[test]
    fn a_retried_step_restarts_from_the_accepted_state() {
        let rain = rain();
        let accepted = rain.state(0);
        let mut rate = [0.0];
        let minute = 1.0 / 60.0;
        let mut trial = accepted.clone();
        rain.step_rates(0, &mut trial, 0.0, 2.0 * minute, 120.0, &mut rate)
            .unwrap();
        assert!((rate[0] * 120.0 * 12.0 - 1.8).abs() < 1e-5, "{rate:?}");

        let mut retry = accepted.clone();
        rain.step_rates(0, &mut retry, 0.0, minute, 60.0, &mut rate)
            .unwrap();
        assert!((rate[0] * 60.0 * 12.0 - 0.6).abs() < 1e-5, "{rate:?}");

        rain.step_rates(0, &mut trial, 0.0, minute, 60.0, &mut rate)
            .unwrap();
        assert!((rate[0] * 60.0 * 12.0 - 0.6).abs() > 0.1, "{rate:?}");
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

#[cfg(test)]
mod straddling_step_tests {
    use super::*;

    const MINUTE: f64 = 1.0 / 60.0;

    /// One grid cell: frames ending at 0, 1, 2 and 3 minutes holding 0, 0.6, 1.2 and 0 inches.
    fn record() -> Record {
        Record {
            seconds: vec![0.0, 60.0, 120.0, 180.0],
            times: [-1.0, 0.0, 1.0, 2.0, 3.0]
                .map(|m: f64| (m * MINUTE) as f32)
                .to_vec(),
            values: vec![0.0, 0.6, 1.2, 0.0],
            width: 1,
        }
    }

    /// [`record`] on one mesh cell, with or without structures in the plan.
    fn rain(structures: bool) -> GriddedRain {
        let record = record();
        let mut cumulative = vec![0.0_f32];
        for (k, &v) in record.values.iter().enumerate() {
            let before = cumulative[k];
            cumulative.push(if record.times[k + 1] > 0.0 {
                v + before
            } else {
                before
            });
        }
        GriddedRain {
            uniform: false,
            straddle: structures.then(|| record.rate_changes()),
            split_straddles: false,
            times: record.times,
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
    fn the_rate_changes_where_neighbouring_periods_differ() {
        assert_eq!(record().rate_changes(), [false, true, true, true, false]);
    }

    /// Periods of different lengths compare rates, not depths: 1 in over a minute then 2 in over
    /// two minutes is one rate; the rate falls to zero after the last period.
    #[test]
    fn periods_of_different_lengths_compare_rates() {
        let record = Record {
            seconds: vec![0.0, 60.0, 120.0, 240.0],
            times: [-60.0, 0.0, 60.0, 120.0, 240.0]
                .map(|s: f64| (s / 3600.0) as f32)
                .to_vec(),
            values: vec![0.0, 1.0, 1.0, 2.0],
            width: 1,
        };
        let changes = record.rate_changes();
        assert_eq!(changes, [false, true, false, false, true]);
        // 240 s steps end on the only interior change; 90 s steps straddle it at 240 s.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 240, 3600),
            None
        );
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 90, 3600),
            Some((180.0 / 3600.0, 270.0 / 3600.0, record.times[4]))
        );
    }

    #[test]
    fn fixed_steps_straddle_a_rate_change_inside_a_step() {
        let record = record();
        let changes = record.rate_changes();
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 120, 3600),
            Some((0.0, 120.0 / 3600.0, record.times[2]))
        );
        // One-minute steps end on every record time.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 60, 3600),
            None
        );
        // The last step is cut at the end of the run: a 90 s run holds the one-minute change.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 120, 90),
            Some((0.0, 90.0 / 3600.0, record.times[2]))
        );
        assert_eq!(first_fixed_straddle(&record.times, &changes, 120, 60), None);
    }

    #[test]
    fn a_record_within_binary32_rounding_of_a_step_boundary_is_on_it() {
        let record = f64::from((31.0 * MINUTE) as f32);
        assert_ne!(record, 31.0 * MINUTE, "the case must round");
        assert!(!strictly_inside(record, 29.0 * MINUTE, 31.0 * MINUTE));
        assert!(!strictly_inside(record, 31.0 * MINUTE, 33.0 * MINUTE));
        assert!(strictly_inside(record, 30.0 * MINUTE, 32.0 * MINUTE));
    }

    #[test]
    fn with_structures_a_step_across_a_rate_change_stops_the_run() {
        let rain = rain(true);
        let mut rate = [0.0];
        let mut state = rain.state(0);
        let error = rain
            .step_rates(0, &mut state, 0.0, 2.0 * MINUTE, 120.0, &mut rate)
            .unwrap_err();
        assert!(error.starts_with(STRADDLING_STEP), "{error}");
        // One-minute steps end on every record time; a step across an unchanged rate runs.
        let mut state = rain.state(0);
        for k in 0..3 {
            let (begin, end) = (f64::from(k) * MINUTE, f64::from(k + 1) * MINUTE);
            rain.step_rates(0, &mut state, begin, end, 60.0, &mut rate)
                .unwrap();
        }
        rain.step_rates(0, &mut state, 3.0 * MINUTE, 5.0 * MINUTE, 120.0, &mut rate)
            .unwrap();
    }

    #[test]
    fn opting_in_integrates_every_period_even_when_the_step_skips_columns() {
        let mut rain = rain(true);
        let mut state = rain.state(0);
        let mut rate = [0.0];
        let (begin, end) = (0.5 * MINUTE, 2.5 * MINUTE);
        assert!(
            rain.step_rates(0, &mut state, begin, end, 120.0, &mut rate)
                .unwrap_err()
                .starts_with(STRADDLING_STEP)
        );

        rain.split_straddling_steps();
        // Half of the 0.6 in period, all of the 1.2 in period and half of the dry period.
        rain.step_rates(0, &mut state, begin, end, 120.0, &mut rate)
            .unwrap();
        assert!((rate[0] * 120.0 * 12.0 - 1.5).abs() < 1e-6, "{rate:?}");

        // The next step is dry even though it crosses the final timestamp.
        rain.step_rates(0, &mut state, end, end + MINUTE, 60.0, &mut rate)
            .unwrap();
        assert_eq!(rate, [0.0]);
    }

    #[test]
    fn without_structures_the_step_is_split_by_time_as_before() {
        let rain = rain(false);
        let mut rate = [0.0];
        let mut state = rain.state(0);
        rain.step_rates(0, &mut state, 0.0, 2.0 * MINUTE, 120.0, &mut rate)
            .unwrap();
        assert!((rate[0] * 120.0 * 12.0 - 1.8).abs() < 1e-5, "{rate:?}");
    }
}
