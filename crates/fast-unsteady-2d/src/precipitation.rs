//! Materialized gridded rainfall and native mesh interpolation stencils.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_results::time::{Instant, parse_datetime};
use std::sync::Arc;

const METEOROLOGY: &str = "Event Conditions/Meteorology";
pub(crate) const ROOT: &str = "Event Conditions/Meteorology/Precipitation";
const STRUCTURES: &str = "Geometry/Structures/Attributes";

/// Whether the plan holds an active `Precipitation` group (`Mode != "None"`).
///
/// A stripped template plan may leave a `Precipitation` group whose `Mode` attribute is `"None"`;
/// HEC-RAS and capability assessment treat that identically to no precipitation group.
pub(crate) fn has_active_group(h5: &H5) -> Result<bool, String> {
    if !h5.exists(ROOT)? {
        return Ok(false);
    }
    let attrs = h5.attrs(ROOT)?;
    Ok(attrs.get("Mode").and_then(Value::as_text) != Some("None"))
}

/// Feet per inch used by the area-hydrograph depth record. The lower binary32
/// neighbor reproduces the saved precipitation depths on the 7.0.2 reference cases.
const AREA_HYDROGRAPH_FEET_PER_INCH: f32 = (1.0_f32 / 12.0).next_down();

/// With structures, only a step across an interior change of rate needs the opt-in.
/// The dry edges are integrated by time on both clocks.
pub const STRADDLING_STEP: &str = "event.2d_rainfall.straddling_step";

#[derive(Debug, Clone)]
pub struct GriddedRain {
    /// Grid times in binary32 hours from the simulation start, with native's extrapolated
    /// time before the first record: `times[k + 1]` is the end of value row `k`.
    times: Vec<f32>,
    /// Grid cumulative depth in feet (binary32), one row per entry of `times`.
    cumulative_ft: Vec<f32>,
    width: usize,
    /// The interpolation stencils depend on the mesh and the grid only, so the storms of an
    /// ensemble hold one copy.
    areas: Arc<Vec<AreaStencil>>,
    uniform: bool,
    /// Interior changes of rate subject to the straddling-step gate on meshes with structures.
    straddle: Option<Vec<bool>>,
    /// Integrate over every covered period after the caller opts into straddling steps.
    split_straddles: bool,
    /// Regular area records use step-end rates. Other records interpolate cumulative depth.
    period_rates: Option<PeriodRates>,
    /// The first period's rate (ft/s) of an area record that starts at time zero or one
    /// interval after it, for the connection warm-up steps. `None` for gridded rain.
    warmup_rate: Option<f64>,
}

/// Constant-rate evaluation of an area precipitation record of period depths.
///
/// Fixed and Courant steps take the rate of the first period ending at or after the step
/// end. HEC-RAS 7.0.2 uses the whole step even across a period boundary. The first interval
/// (ordinates 0 and 1) extends back to simulation start. No interval extends past the last
/// ordinate. A fixed step uses the period's rate in place of a difference of cumulative
/// depths. Which binary32 operations native uses is not known. The form here, the intensity in
/// in/h times the interval in seconds, times the constant 1/43200, over the interval in seconds,
/// is the closest one found by a search. The stored water surfaces of two HEC-RAS 7.0.2 plans give
/// the native rates of 22 periods: 21 of the 300,219-cell rain plan (15-minute record, 180 s
/// steps) and the first of the 138,005-cell rain plan (30-minute record, 30 s steps). This form
/// has 16 of them and is one digit high on the other six. On the 138,005-cell plan that digit
/// moves a cell by 0.02 ft.
#[derive(Debug, Clone)]
struct PeriodRates {
    /// Record end times in binary32 hours, strictly increasing and evenly spaced.
    hours: Vec<f32>,
    /// Uniform rate of each row in ft/s: `f64(f32(ft_per_hour / 3600))`. `ft_per_hour` is
    /// `depth * f32(1 / (interval * 12))` on Courant steps, all binary32. Fixed steps take
    /// `depth / interval * seconds * f32(1 / 43200) / seconds`.
    feet_per_second: Vec<f64>,
}

/// On long records, rounding elapsed days to binary32 can make adjacent differences
/// look irregular. Recover only a zero-anchored whole-second grid, leaving delayed
/// records and the stored period boundaries alone.
fn recovered_fixed_interval(hours: &[f32]) -> Option<f32> {
    let [first, .., last] = *hours else {
        return None;
    };
    if first != 0.0 || !last.is_finite() || !hours.windows(2).all(|pair| pair[0] < pair[1]) {
        return None;
    }
    let end = f64::from(last) * 3600.0;
    let seconds = (end / (hours.len() - 1) as f64).round();
    // Stay within the range where whole seconds are distinguishable after the round trip.
    if seconds <= 0.0 || end > 2_000_000.0 {
        return None;
    }
    // HDF stores f32 days. Require one encoding for the entire record, whether
    // the writer rounded to f32 hours first or converted straight to days.
    let matches = |days: fn(f64) -> f32| {
        hours
            .iter()
            .enumerate()
            .all(|(i, &hour)| days(i as f64 * seconds) * 24.0 == hour)
    };
    (matches(|s| (s / 3600.0) as f32 / 24.0) || matches(|s| (s / 86_400.0) as f32))
        .then_some((seconds / 3600.0) as f32)
}

impl PeriodRates {
    fn new(hours: Vec<f32>, depths_inches: &[f32], fixed: bool) -> Result<Self, String> {
        use fast_unsteady_bundle::precipitation_hydrograph::{
            SPACING_TOLERANCE, regular_interval_hours,
        };
        let interval = regular_interval_hours(hours.iter().copied())
            .or_else(|| {
                if fixed {
                    recovered_fixed_interval(&hours)
                } else {
                    None
                }
            })
            .ok_or("precipitation hydrograph needs a constant record interval")?;
        let feet_per_hour_per_inch = (1.0_f64 / (f64::from(interval) * 12.0)) as f32;
        // Record times are binary32 products, so a whole number of seconds is a last bit off.
        let seconds = interval * 3600.0;
        let whole = seconds.round();
        let near = (seconds - whole).abs() <= seconds * SPACING_TOLERANCE;
        let seconds = if near { whole } else { seconds };
        let feet_per_second: Vec<f64> = depths_inches
            .iter()
            .map(|&depth| {
                f64::from(if fixed {
                    depth / (seconds / 3600.0) * seconds * (1.0_f32 / 43_200.0) / seconds
                } else {
                    (depth * feet_per_hour_per_inch) / 3600.0_f32
                })
            })
            .collect();
        if feet_per_second.len() != hours.len() || feet_per_second.iter().any(|v| !v.is_finite()) {
            return Err("precipitation hydrograph has a non-finite rate".into());
        }
        Ok(Self {
            hours,
            feet_per_second,
        })
    }

    /// The first ordinate is a time anchor. Row 1 supplies the first interval's depth.
    /// An exact endpoint belongs to that period, and an end beyond the record is dry.
    fn rate_at(&self, end_hours: f64) -> f64 {
        let end = end_hours as f32;
        let row = 1 + self.hours[1..].partition_point(|&time| time < end);
        self.feet_per_second.get(row).copied().unwrap_or(0.0)
    }
}

/// The period depths of an area record in inches, and whether its first period's rate is known
/// from time zero.
///
/// A record may start one interval after time zero. The period from time zero to its first
/// ordinate then takes the depth of the following period; the first ordinate's own depth, wet or
/// dry, is not read. A record that starts at time zero reads no depth from its first ordinate
/// either. These depths support the cumulative fallback for irregular records. For regular
/// records, [`PeriodRates::rate_at`] also extends the first rate over longer leading gaps.
fn leading_depths(ordinates: &[[f32; 2]]) -> (Vec<f32>, bool) {
    use fast_unsteady_bundle::precipitation_hydrograph::starts_one_interval_late;
    let mut depths: Vec<f32> = ordinates.iter().map(|&[_, depth]| depth).collect();
    let [[first, _], _, ..] = *ordinates else {
        return (depths, false);
    };
    let one_interval_late = starts_one_interval_late(ordinates);
    if one_interval_late {
        depths[0] = depths[1];
    } else if first == 0.0 {
        depths[0] = 0.0;
    }
    (depths, one_interval_late || first == 0.0)
}

/// Cumulative feet for storm advice. Each period covers the whole base steps
/// ending in it. Row 0 anchors the interval length, never the start of rainfall.
pub(super) fn area_storm_curve(
    ordinates: &[[f32; 2]],
    step_seconds: f64,
) -> Result<Vec<(f64, f64)>, String> {
    let rain = GriddedRain::area_hydrograph_fixed_steps(ordinates, 1)?;
    let Some(rates) = rain.period_rates else {
        // Irregular single-area records use cumulative interpolation in the solver.
        let mut curve = Vec::new();
        if rain.times[0] > 0.0 {
            curve.push((0.0, 0.0));
        }
        curve.extend(
            rain.times
                .into_iter()
                .zip(rain.cumulative_ft)
                .map(|(hour, depth)| (f64::from(hour) * 3600.0, f64::from(depth))),
        );
        return Ok(curve);
    };
    let mut curve = vec![(0.0, 0.0)];
    let (mut previous, mut depth) = (0.0, 0.0);
    for (&hour, &rate) in rates.hours.iter().zip(&rates.feet_per_second).skip(1) {
        // Round the candidate step end to binary32 hours as in PeriodRates::rate_at.
        // Keep just the last step of each constant-rate span, even for long plans.
        let mut step = (f64::from(hour) * 3600.0 / step_seconds).floor();
        if ((step + 1.0) * step_seconds / 3600.0) as f32 <= hour {
            step += 1.0;
        }
        let end = step * step_seconds;
        if end > previous {
            depth += (end - previous) * rate;
            curve.push((end, depth));
            previous = end;
        }
    }
    Ok(curve)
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
    // Column identities let a local trial carry just the interpolation clock.
    // A changed bracket is materialized on the next use of that stencil.
    columns: [Option<usize>; 2],
    pending: bool,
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

/// A local trial uses the ordinary interpolation kernel, with the same
/// stencil order for each cell but no entries for cells outside the patch.
pub(crate) struct PatchRain {
    stencil: AreaStencil,
    pub(crate) state: RainState,
    pub(crate) rates: Vec<f64>,
}

impl RainState {
    pub(crate) fn cursor(&self) -> Self {
        let mut cursor = GriddedRain::state_of(0);
        cursor.adopt_clock(self);
        cursor
    }

    pub(crate) fn adopt_clock(&mut self, other: &Self) {
        self.two_lanes = other.two_lanes;
        self.begin.adopt(&other.begin);
        self.end.adopt(&other.end);
    }

    /// Keep the checkpoint format self-contained. After a local trial the
    /// clock can be ahead of the full stencil's arrays. Rebuild only those
    /// columns, in a snapshot-only buffer, without changing the live run.
    pub(crate) fn save(
        &self,
        out: &mut crate::checkpoint::Writer,
        (rain, area): (&GriddedRain, usize),
    ) {
        let mut buffer = Vec::new();
        for slot in [&self.begin, &self.end] {
            out.u64(u64::from(slot.started));
            out.f64(slot.t0);
            out.f64(slot.t1);
            if slot.pending {
                buffer.resize(slot.next.len(), 0.0);
                for column in slot.columns {
                    rain.slot_column(&rain.areas[area], column, self.two_lanes, &mut buffer);
                    out.f64s(&buffer);
                }
            } else {
                out.f64s(&slot.previous);
                out.f64s(&slot.next);
            }
        }
    }

    pub(crate) fn load(&mut self, input: &mut crate::checkpoint::Reader) -> Result<(), String> {
        for slot in [&mut self.begin, &mut self.end] {
            slot.started = input.u64()? != 0;
            slot.t0 = input.f64()?;
            slot.t1 = input.f64()?;
            input.f64s_into(&mut slot.previous)?;
            input.f64s_into(&mut slot.next)?;
            // The saved columns are already present, even if the state
            // we just replaced had deferred a different bracket.
            slot.columns = [None; 2];
            slot.pending = false;
        }
        Ok(())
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
            columns: [None; 2],
            pending: false,
            started: false,
            t0: 0.0,
            t1: -1e30,
            previous: vec![0.0; count],
            next: vec![0.0; count],
        }
    }

    fn adopt(&mut self, other: &Self) {
        self.pending |= self.columns != other.columns;
        self.columns = other.columns;
        self.started = other.started;
        self.t0 = other.t0;
        self.t1 = other.t1;
    }

    fn push(&mut self, index: usize, time: f64, column: impl FnOnce(&mut [f64])) {
        if (self.t1 - time).abs() < 1e-10 {
            return;
        }
        self.columns[0] = self.columns[1];
        self.columns[1] = Some(index);
        if self.t1 < -1e-20 {
            self.columns[0] = None;
            self.previous.fill(0.0);
        } else {
            std::mem::swap(&mut self.previous, &mut self.next);
        }
        column(&mut self.next);
        self.t0 = if self.started { self.t1 } else { 0.0 };
        self.started = true;
        self.t1 = time;
        if (self.t0 - self.t1).abs() < 1e-10 {
            self.columns[0] = Some(index);
            self.previous.copy_from_slice(&self.next);
        }
    }

    /// The weights of the two slots at time `t`.
    fn weights(&self, t: f64) -> (f64, f64) {
        let (t0, t1) = (self.t0, self.t1);
        if t0 < t && t < t1 {
            let w2 = (t - t0) / (t1 - t0);
            (1.0 - w2, w2)
        } else if t == t0 {
            (1.0, 0.0)
        } else if t >= t1 {
            (0.0, 1.0)
        } else {
            (1.0, 0.0)
        }
    }

    /// Linear interpolation between the slots: two multiplies and an add, no fused form.
    fn at(&self, t: f64, out: &mut [f64]) {
        let (w1, w2) = self.weights(t);
        for ((value, &p), &n) in out.iter_mut().zip(&self.previous).zip(&self.next) {
            *value = w1 * p + w2 * n;
        }
    }
}

impl Record {
    /// Read the native solver's US customary period-accumulation rainfall product.
    fn read(h5: &H5, origin: Instant) -> Result<Option<Self>, String> {
        let (groups, datasets) = h5.members(METEOROLOGY)?;
        // A wind record alone carries no rain; the wind reader and the route check it.
        if crate::wind::is_wind_only(h5)? {
            return Ok(None);
        }
        // The model reads an evapotranspiration record itself and refuses it outside its form.
        if groups
            .iter()
            .any(|g| g != "Precipitation" && g != "Evapotranspiration")
            || datasets.iter().any(|d| d != "Attributes")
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

    /// Rate changes between adjacent grid periods, compared by cross multiplication
    /// for unequal durations. The first and last flags stay false because a step
    /// across a dry edge needs no opt-in, including on a mesh with structures.
    fn interior_rate_changes(&self) -> Vec<bool> {
        let n = self.seconds.len();
        let row = |k: usize| &self.values[k * self.width..][..self.width];
        let length = |k: usize| self.seconds[k.max(1)] - self.seconds[k.max(1) - 1];
        let mut changes = Vec::with_capacity(n + 1);
        changes.push(false);
        for j in 1..n {
            let (before, after) = (length(j - 1), length(j));
            changes.push(
                row(j - 1)
                    .iter()
                    .zip(row(j))
                    .any(|(&a, &b)| f64::from(a) * after != f64::from(b) * before),
            );
        }
        changes.push(false);
        changes
    }
}

/// The mean depth (inches) over the grid of each period of a gridded record, with the period's end
/// in seconds from `origin`. A wide grid is sampled.
pub(crate) fn mean_depths(h5: &H5, origin: Instant) -> Result<Option<Vec<(f64, f64)>>, String> {
    const COLUMNS: usize = 4096;
    let Some(record) = Record::read(h5, origin)? else {
        return Ok(None);
    };
    let stride = record.width.div_ceil(COLUMNS);
    let mean = |row: &[f32]| {
        let sampled = row.iter().step_by(stride);
        let count = sampled.len() as f64;
        sampled.map(|&depth| f64::from(depth)).sum::<f64>() / count
    };
    let rows = record.values.chunks_exact(record.width).map(mean);
    Ok(Some(record.seconds.iter().copied().zip(rows).collect()))
}

thread_local! {
    /// The storm multiplier of the rain read on this thread ([`RainScale`]); 1 when unset.
    static RAIN_SCALE: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}

/// An opt-in storm multiplier on every rain depth and rate read on this thread while the guard
/// lives (a multi-storm ensemble on one mesh). Without a guard, or at 1, the rain is read
/// unchanged, bit for bit. Dropping the guard restores the previous multiplier.
///
/// The multiplier belongs to the thread that set it, so the guard cannot leave that thread:
///
/// ```compile_fail,E0277
/// let guard = fast_unsteady_2d::precipitation::RainScale::set(2.0).unwrap();
/// std::thread::spawn(move || drop(guard));
/// ```
#[must_use = "the multiplier is withdrawn when the guard is dropped"]
pub struct RainScale {
    previous: f64,
    /// Neither `Send` nor `Sync`.
    _this_thread: std::marker::PhantomData<*const ()>,
}

/// Runs `work` with `factor` as this thread's rain multiplier. The previous multiplier is back
/// when this returns, also when `work` panics.
pub fn with_rain_scale<T>(factor: f64, work: impl FnOnce() -> T) -> Result<T, String> {
    let _scale = RainScale::set(factor)?;
    Ok(work())
}

impl RainScale {
    /// Sets `factor` (finite and positive) as this thread's rain multiplier. Guards are dropped
    /// in the reverse of the order they were set; [`with_rain_scale`] does that by itself.
    pub fn set(factor: f64) -> Result<Self, String> {
        if !(factor.is_finite() && factor > 0.0) {
            return Err(format!(
                "the rain scale must be a finite positive number, got {factor}"
            ));
        }
        Ok(Self {
            previous: RAIN_SCALE.with(|s| s.replace(factor)),
            _this_thread: std::marker::PhantomData,
        })
    }

    /// This thread's rain multiplier.
    pub fn current() -> f64 {
        RAIN_SCALE.with(std::cell::Cell::get)
    }
}

impl Drop for RainScale {
    fn drop(&mut self) {
        RAIN_SCALE.with(|s| s.set(self.previous));
    }
}

impl GriddedRain {
    /// Multiplies every rain depth and rate by `factor`; 1 leaves the rain untouched.
    pub(crate) fn scale_depths(&mut self, factor: f64) {
        if factor == 1.0 {
            return;
        }
        for depth in &mut self.cumulative_ft {
            *depth = (f64::from(*depth) * factor) as f32;
        }
        if let Some(rates) = self.period_rates.as_mut() {
            for rate in &mut rates.feet_per_second {
                *rate *= factor;
            }
        }
        if let Some(rate) = self.warmup_rate.as_mut() {
            *rate *= factor;
        }
    }

    /// Start the record `seconds` later: time zero then takes the rain of that time. The depths
    /// restart from zero there, as the interpolation slots of [`RainState`] do.
    pub(crate) fn advance(&mut self, seconds: f64) {
        let hours = (seconds / 3600.0) as f32;
        let periods = self.period_rates.as_mut().map(|rates| &mut rates.hours);
        for time in self.times.iter_mut().chain(periods.into_iter().flatten()) {
            *time -= hours;
        }
        let next = self.times.partition_point(|&time| time <= 0.0);
        let Some(last) = next.checked_sub(1) else {
            return;
        };
        if let Some(&end) = self.times.get(next) {
            let part = -self.times[last] / (end - self.times[last]);
            let (before, after) = self.cumulative_ft.split_at_mut(next * self.width);
            let fallen = &mut before[last * self.width..];
            for (depth, &later) in fallen.iter_mut().zip(&after[..self.width]) {
                *depth += part * (later - *depth);
            }
        }
        self.times[last] = 0.0;
        self.times.drain(..last);
        self.cumulative_ft.drain(..last * self.width);
        let fallen = self.cumulative_ft[..self.width].to_vec();
        for row in self.cumulative_ft.chunks_exact_mut(self.width) {
            for (depth, &before) in row.iter_mut().zip(&fallen) {
                *depth -= before;
            }
        }
        if let Some(changes) = &mut self.straddle {
            changes.drain(..last);
        }
    }

    /// The compiled table already contains elapsed days from simulation start.
    /// A later Start Date attribute does not shift regular ordinates a second time.
    fn area_cell_count(
        record: &fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation,
        geometry: &Geometry,
        origin: Instant,
    ) -> Result<usize, String> {
        let area = geometry
            .areas
            .iter()
            .find(|area| area.name == record.area)
            .ok_or("precipitation hydrograph must name the computed area")?;
        let start = parse_datetime(&record.start_date)?;
        if start < origin
            || (start > origin
                && fast_unsteady_bundle::precipitation_hydrograph::regular_interval_hours(
                    record.ordinates.iter().map(|row| row[0] * 24.0),
                )
                .is_none())
        {
            return Err("precipitation hydrograph requires a matching start date or a later date with regular ordinates".into());
        }
        Ok(area.mesh.physical_cell_count)
    }

    /// Area record with fixed-step rate rounding.
    pub(crate) fn read_area_hydrograph(
        record: fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation,
        geometry: &Geometry,
        origin: Instant,
    ) -> Result<Self, String> {
        let count = Self::area_cell_count(&record, geometry, origin)?;
        Self::area_hydrograph_fixed_steps(&record.ordinates, count)
    }

    /// Area record with Courant-step rate rounding.
    pub(crate) fn read_area_hydrograph_constant_rate(
        record: fast_unsteady_bundle::precipitation_hydrograph::AreaPrecipitation,
        geometry: &Geometry,
        origin: Instant,
    ) -> Result<Self, String> {
        let count = Self::area_cell_count(&record, geometry, origin)?;
        Self::area_hydrograph_constant_rate(&record.ordinates, count)
    }

    fn area_hydrograph_constant_rate(
        ordinates: &[[f32; 2]],
        cell_count: usize,
    ) -> Result<Self, String> {
        let mut rain = Self::area_hydrograph(ordinates, cell_count)?;
        let (depths, _) = leading_depths(ordinates);
        rain.period_rates = Some(PeriodRates::new(rain.times.clone(), &depths, false)?);
        Ok(rain)
    }

    /// Fixed steps use native's fixed-step rounding. Irregular records retain the
    /// cumulative-depth fallback.
    fn area_hydrograph_fixed_steps(
        ordinates: &[[f32; 2]],
        cell_count: usize,
    ) -> Result<Self, String> {
        let mut rain = Self::area_hydrograph(ordinates, cell_count)?;
        let (depths, _) = leading_depths(ordinates);
        rain.period_rates = PeriodRates::new(rain.times.clone(), &depths, true).ok();
        if let (Some(rates), Some(warmup)) = (&rain.period_rates, rain.warmup_rate.as_mut()) {
            *warmup = rates.feet_per_second[1];
        }
        Ok(rain)
    }

    fn area_hydrograph(ordinates: &[[f32; 2]], cell_count: usize) -> Result<Self, String> {
        let times: Vec<_> = ordinates.iter().map(|[day, _]| *day * 24.0).collect();
        if times.iter().any(|v| !v.is_finite()) || times.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("invalid precipitation hydrograph times in hours".into());
        }
        let (depths, leading) = leading_depths(ordinates);
        let mut cumulative_inches = 0.0_f32;
        let cumulative_ft: Vec<_> = depths
            .iter()
            .map(|depth| {
                cumulative_inches += *depth;
                cumulative_inches * AREA_HYDROGRAPH_FEET_PER_INCH
            })
            .collect();
        if cumulative_ft.iter().any(|v| !v.is_finite()) {
            return Err("precipitation hydrograph has non-finite cumulative depth".into());
        }
        let warmup_rate = (leading && times.len() > 1).then(|| {
            f64::from(depths[1] * AREA_HYDROGRAPH_FEET_PER_INCH)
                / (f64::from(times[1] - times[0]) * 3600.0)
        });
        Ok(Self {
            warmup_rate,
            times,
            cumulative_ft,
            width: 1,
            areas: Arc::new(vec![AreaStencil {
                count: cell_count,
                spans: Vec::new(),
                indexes: Vec::new(),
                weights: Vec::new(),
            }]),
            uniform: true,
            straddle: None,
            split_straddles: false,
            period_rates: None,
        })
    }

    /// [`GriddedRain::read`] for the bundle's plan. Solves that share a pooled bundle share one
    /// read; each gets the depths as read, to multiply by its own storm factor.
    pub(crate) fn read_bundle(
        bundle: &Bundle,
        geometry: &Geometry,
        origin: Instant,
    ) -> Result<Option<Self>, String> {
        if !bundle.is_shared() {
            return Self::read(&bundle.h5, geometry, origin);
        }
        let read = bundle.shared("2d.gridded_rain", || {
            Self::read(&bundle.h5, geometry, origin)
        })?;
        Ok(Option::clone(&read))
    }

    /// Read the native solver's US customary period-accumulation rainfall product.
    pub fn read(h5: &H5, geometry: &Geometry, origin: Instant) -> Result<Option<Self>, String> {
        let Some(record) = Record::read(h5, origin)? else {
            return Ok(None);
        };
        let structures = h5.shape(STRUCTURES)?.and_then(|s| s.first().copied());
        let straddle = (structures.unwrap_or(0) > 0).then(|| record.interior_rate_changes());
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
            areas: Arc::new(areas),
            uniform: false,
            straddle,
            split_straddles: false,
            period_rates: None,
            warmup_rate: None,
        }))
    }

    /// The uniform rate (ft/s) of a connection warm-up step: the first period's rate of an area
    /// record that reaches back to time zero.
    pub(crate) fn warmup_rate(&self) -> Option<f64> {
        self.warmup_rate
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

    /// Whether one rate applies to every cell of an area (an area record, no grid stencil).
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn is_uniform(&self) -> bool {
        self.uniform
    }

    /// A one-column interpolation state for [`Self::uniform_step_rate`].
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn uniform_state(&self) -> RainState {
        Self::state_of(1)
    }

    /// The single rate (ft/s) every cell takes over a step of a [uniform](Self::is_uniform)
    /// record, bit for bit the value [`Self::step_rates`] writes to each cell.
    #[cfg(feature = "gpu-amg")]
    pub(crate) fn uniform_step_rate(
        &self,
        state: &mut RainState,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
    ) -> Result<f64, String> {
        if !self.uniform {
            return Err("a single rain rate needs a uniform record".into());
        }
        let stencil = AreaStencil {
            count: 1,
            spans: Vec::new(),
            indexes: Vec::new(),
            weights: Vec::new(),
        };
        let mut rate = [0.0];
        self.stencil_rates(
            None,
            &stencil,
            state,
            begin_hours,
            end_hours,
            step_seconds,
            &mut rate,
        )?;
        Ok(rate[0])
    }

    /// A fresh interpolation state for an area.
    pub fn state(&self, area: usize) -> RainState {
        Self::state_of(self.areas.get(area).map_or(0, |a| a.count))
    }

    pub(crate) fn refinement_trial(
        &self,
        area: usize,
        cursor: &RainState,
        cells: &[usize],
    ) -> Result<PatchRain, String> {
        let source = self.areas.get(area).ok_or("unknown rainfall area")?;
        let mut stencil = AreaStencil {
            count: cells.len(),
            spans: Vec::new(),
            indexes: Vec::new(),
            weights: Vec::new(),
        };
        if !source.spans.is_empty() {
            for &i in cells {
                let span = source.spans[i].clone();
                let start = stencil.indexes.len();
                stencil
                    .indexes
                    .extend_from_slice(&source.indexes[span.clone()]);
                stencil.weights.extend_from_slice(&source.weights[span]);
                stencil.spans.push(start..stencil.indexes.len());
            }
        }
        let mut state = Self::state_of(cells.len());
        state.adopt_clock(cursor);
        Ok(PatchRain {
            stencil,
            state,
            rates: vec![0.0; cells.len()],
        })
    }

    pub(crate) fn refinement_rates(
        &self,
        patch: &mut PatchRain,
        begin: f64,
        end: f64,
        seconds: f64,
    ) -> Result<(), String> {
        self.stencil_rates(
            None,
            &patch.stencil,
            &mut patch.state,
            begin,
            end,
            seconds,
            &mut patch.rates,
        )
    }

    fn state_of(count: usize) -> RainState {
        RainState {
            begin: MetSlot::new(count),
            end: MetSlot::new(count),
            scratch: vec![0.0; count],
            two_lanes: false,
        }
    }

    /// A missing previous column represents the dry initial bracket.
    fn slot_column(
        &self,
        stencil: &AreaStencil,
        column: Option<usize>,
        two_lanes: bool,
        values: &mut [f64],
    ) {
        if let Some(index) = column {
            self.column(stencil, index, two_lanes, values);
        } else {
            values.fill(0.0);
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
        slot.columns = [Some(before), Some(after)];
        slot.pending = false;
        slot.started = true;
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
        self.step_rates_in(
            None,
            area,
            state,
            begin_hours,
            end_hours,
            step_seconds,
            rates,
        )
    }

    /// [`Self::step_rates`] on `workers`: every cell interpolates on its own, so the result is the
    /// serial result bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_rates_in(
        &self,
        workers: Option<&rayon::ThreadPool>,
        area: usize,
        state: &mut RainState,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
        rates: &mut [f64],
    ) -> Result<(), String> {
        let stencil = self.areas.get(area).ok_or("unknown rainfall area")?;
        self.stencil_rates(
            workers,
            stencil,
            state,
            begin_hours,
            end_hours,
            step_seconds,
            rates,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stencil_rates(
        &self,
        workers: Option<&rayon::ThreadPool>,
        stencil: &AreaStencil,
        state: &mut RainState,
        begin_hours: f64,
        end_hours: f64,
        step_seconds: f64,
        rates: &mut [f64],
    ) -> Result<(), String> {
        if rates.len() != stencil.count
            || state.scratch.len() != stencil.count
            || !(begin_hours.is_finite() && end_hours.is_finite() && end_hours > begin_hours)
        {
            return Err("invalid rainfall step".into());
        }
        if let Some(period) = &self.period_rates {
            rates.fill(period.rate_at(end_hours));
            return Ok(());
        }
        // Interior changes of rate with structures are checked here for Courant steps
        // and by `route::admission::straddling_step` for fixed steps.
        if !self.split_straddles
            && let Some(record) = self.straddled(begin_hours, end_hours)
        {
            return Err(format!(
                "{STRADDLING_STEP}: the step from {begin_hours} h to {end_hours} h straddles the \
                 rain record time {record} h, where the rate changes; native's rain over such a \
                 step is not established with structures"
            ));
        }
        let inverse = 1.0 / (3600.0 * (end_hours - begin_hours)).max(1e-10);
        let per_second = |end: f64, begin: f64| {
            let value = (end - begin) * inverse;
            if value.abs() < 1e-15 { 0.0 } else { value }
        };
        let two_lanes = state.two_lanes;
        // A fresh interpolation slot has no preceding column. At a record edge, use
        // the actual brackets so a partial first or last period contributes only its
        // overlap, even on a restart or a step that spans the entire record.
        let start = f64::from(self.times[0]);
        let stop = f64::from(self.times[self.times.len() - 1]);
        if begin_hours >= stop || (end_hours <= start && !self.uniform) {
            rates.fill(0.0);
            return Ok(());
        }
        let leading_edge = !self.uniform && start > 0.0 && begin_hours <= start;
        if self.split_straddles || end_hours > stop || leading_edge {
            self.cumulative_at(
                stencil,
                begin_hours,
                two_lanes,
                &mut state.begin,
                &mut state.scratch,
            );
            self.cumulative_at(stencil, end_hours, two_lanes, &mut state.end, rates);
            for (rate, &begin) in rates.iter_mut().zip(&state.scratch) {
                *rate = per_second(*rate, begin);
            }
        } else {
            let t32 = begin_hours as f32;
            let dt32 = (step_seconds as f32) / 3600.0;
            let first = self.index_at(t32);
            let last = self.index_at(t32 + dt32);
            for slot in [&mut state.begin, &mut state.end] {
                if slot.pending {
                    for (column, values) in slot
                        .columns
                        .into_iter()
                        .zip([&mut slot.previous, &mut slot.next])
                    {
                        self.slot_column(stencil, column, two_lanes, values);
                    }
                    slot.pending = false;
                }
            }
            state
                .begin
                .push(first, f64::from(self.times[first]), |out| {
                    self.column(stencil, first, two_lanes, out)
                });
            state.end.push(last, f64::from(self.times[last]), |out| {
                self.column(stencil, last, two_lanes, out)
            });
            // Both interpolations in one pass over the cells ([`MetSlot::at`] twice).
            let (begin, end) = (&state.begin, &state.end);
            let ((b1, b2), (e1, e2)) = (begin.weights(begin_hours), end.weights(end_hours));
            crate::par::each_run(workers, crate::par::Cost::Light, rates, |start, run| {
                let begin = begin.previous[start..].iter().zip(&begin.next[start..]);
                let end = end.previous[start..].iter().zip(&end.next[start..]);
                for ((rate, (&bp, &bn)), (&ep, &en)) in run.iter_mut().zip(begin).zip(end) {
                    *rate = per_second(e1 * ep + e2 * en, b1 * bp + b2 * bn);
                }
            });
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
    step_seconds: f64,
    duration_seconds: i64,
) -> Result<Option<(f64, f64, f32)>, String> {
    let Ok(Some(record)) = Record::read(h5, origin) else {
        return Ok(None);
    };
    let changes = record.interior_rate_changes();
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
    step_seconds: f64,
    duration_seconds: i64,
) -> Option<(f64, f64, f32)> {
    if step_seconds <= 0.0 || duration_seconds <= 0 {
        return None;
    }
    let duration = duration_seconds as f64;
    for (&time, _) in times.iter().zip(changes).filter(|&(_, &c)| c) {
        let hours = f64::from(time);
        if hours <= 0.0 {
            continue;
        }
        let begin = (hours * 3600.0 / step_seconds).floor() * step_seconds;
        if begin >= duration {
            break;
        }
        let end = (begin + step_seconds).min(duration);
        let (begin, end) = (begin / 3600.0, end / 3600.0);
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
    timestamps_at(h5, &format!("{ROOT}/Timestamp"), origin)
}

pub(crate) use fast_unsteady_results::time::timestamps_at;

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
            areas: Arc::new(vec![AreaStencil {
                count: 1,
                spans: std::iter::once(0..1).collect(),
                indexes: vec![0],
                weights: vec![1.0],
            }]),
            uniform: false,
            straddle: None,
            split_straddles: false,
            period_rates: None,
            warmup_rate: None,
        }
    }

    #[test]
    fn substep_adopted_rain_resumes_from_the_saved_bracket() {
        use crate::checkpoint::{Reader, Writer};
        let rain = rain();
        let mut coarse = rain.state(0);
        let step = |state: &mut RainState, t: f64, dt: f64| {
            let mut rates = [0.0];
            rain.step_rates(0, state, t / 3600.0, (t + dt) / 3600.0, dt, &mut rates)
                .unwrap();
            rates[0]
        };
        step(&mut coarse, 0.0, 30.0);
        let mut fine = coarse.clone();
        step(&mut coarse, 30.0, 75.0);
        for t in [30.0, 55.0, 80.0] {
            step(&mut fine, t, 25.0);
        }
        coarse.adopt_clock(&fine);
        assert!(coarse.begin.pending);
        // The next begin push matches t1, so it will reuse the saved values.
        assert_eq!(
            coarse.begin.t1,
            f64::from(rain.times[rain.index_at((105.0 / 3600.0) as f32)])
        );
        let mut saved = Writer::default();
        coarse.save(&mut saved, (&rain, 0));
        assert!(coarse.begin.pending);
        let mut direct = Writer::default();
        fine.save(&mut direct, (&rain, 0));
        assert_eq!(saved.0, direct.0);
        let mut resumed = rain.state(0);
        let mut input = Reader::new(&saved.0);
        resumed.load(&mut input).unwrap();
        input.finish().unwrap();
        let expected = step(&mut fine, 105.0, 15.0);
        assert!(expected > 0.0);
        assert_eq!(
            step(&mut resumed, 105.0, 15.0).to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn substep_patch_preserves_rain_brackets_and_stencil_order() {
        let mut rain = rain();
        rain.areas = Arc::new(vec![AreaStencil {
            count: 3,
            spans: vec![0..3, 3..4, 4..7],
            indexes: vec![0; 7],
            weights: vec![0.2, 0.7, 0.1, 1.0, 0.1, 0.2, 0.7],
        }]);
        for split in [false, true] {
            rain.split_straddles = split;
            for two_lanes in [false, true] {
                let mut state = rain.state(0);
                state.two_lanes = two_lanes;
                let mut rates = [0.0; 3];
                rain.step_rates(0, &mut state, 0.0, 30.0 / 3600.0, 30.0, &mut rates)
                    .unwrap();
                let mut full = state.clone();
                let cells = [2, 0];
                let mut patch = rain.refinement_trial(0, &state.cursor(), &cells).unwrap();
                // The coarse and fine clocks push different brackets.
                rain.step_rates(
                    0,
                    &mut state,
                    30.0 / 3600.0,
                    105.0 / 3600.0,
                    75.0,
                    &mut rates,
                )
                .unwrap();
                for t in [30.0, 55.0, 80.0] {
                    let (a, b) = (t / 3600.0, (t + 25.0) / 3600.0);
                    rain.step_rates(0, &mut full, a, b, 25.0, &mut rates)
                        .unwrap();
                    rain.refinement_rates(&mut patch, a, b, 25.0).unwrap();
                    for (&i, &rate) in cells.iter().zip(&patch.rates) {
                        assert_eq!(rates[i].to_bits(), rate.to_bits());
                    }
                }
                state.adopt_clock(&patch.state);
                for t in [105.0, 120.0, 135.0] {
                    let (a, b) = (t / 3600.0, (t + 15.0) / 3600.0);
                    let mut merged = [0.0; 3];
                    rain.step_rates(0, &mut full, a, b, 15.0, &mut rates)
                        .unwrap();
                    rain.step_rates(0, &mut state, a, b, 15.0, &mut merged)
                        .unwrap();
                    assert_eq!(rates.map(f64::to_bits), merged.map(f64::to_bits));
                }
            }
        }
    }

    /// Six-minute periods whose dry first ordinate is one interval after time zero: the period
    /// before it takes the next period's rate on fixed and Courant steps and in the warm-up.
    #[test]
    fn a_record_one_interval_late_rains_from_time_zero_at_its_first_rate() {
        let ordinates: Vec<[f32; 2]> = [0.0_f32, 0.3, 0.9]
            .iter()
            .enumerate()
            .map(|(k, &depth)| [(k + 1) as f32 / 240.0, depth])
            .collect();
        for rain in [
            GriddedRain::area_hydrograph(&ordinates, 2).unwrap(),
            GriddedRain::area_hydrograph_constant_rate(&ordinates, 2).unwrap(),
        ] {
            assert!((inches_per_hour(rain.warmup_rate().unwrap()) - 3.0).abs() < 1e-5);
            let mut state = rain.state(0);
            let mut rates = [0.0; 2];
            for (step, expected) in [(0, 3.0), (1, 3.0), (2, 9.0)] {
                let (begin, end) = (f64::from(step) * 0.1, f64::from(step + 1) * 0.1);
                rain.step_rates(0, &mut state, begin, end, 360.0, &mut rates)
                    .unwrap();
                let got = inches_per_hour(rates[0]);
                assert!((got - expected).abs() < 1e-4, "{step}: {got} vs {expected}");
            }
        }
        let later: Vec<[f32; 2]> = ordinates.iter().map(|&[d, v]| [d + 0.5, v]).collect();
        let rain = GriddedRain::area_hydrograph_fixed_steps(&later, 2).unwrap();
        assert_eq!(rain.warmup_rate(), None);
        let mut rates = [0.0; 2];
        rain.step_rates(0, &mut rain.state(0), 0.0, 0.1, 360.0, &mut rates)
            .unwrap();
        assert!((inches_per_hour(rates[0]) - 3.0).abs() < 1e-5);
    }

    fn five_minute_rain() -> Vec<[f32; 2]> {
        let mut rows: Vec<_> = (0..=6 * 24 * 12)
            .map(|i| [(f64::from(i) / 12.0) as f32 / 24.0, 0.0])
            .collect();
        rows[6][1] = 0.125;
        rows
    }

    #[test]
    fn a_dry_suffix_preserves_fixed_step_period_selection() {
        let (hours, depths): (Vec<_>, Vec<_>) = five_minute_rain()
            .iter()
            .map(|&[day, depth]| (day * 24.0, depth))
            .unzip();
        let short = PeriodRates::new(hours[..145].to_vec(), &depths[..145], true).unwrap();
        let long = PeriodRates::new(hours.clone(), &depths, true).unwrap();
        let mut inches = 0.0;
        for minute in 1..=720 {
            let end = f64::from(minute) / 60.0;
            let rate = long.rate_at(end);
            assert_eq!(
                rate.to_bits(),
                short.rate_at(end).to_bits(),
                "minute {minute}"
            );
            // The stored 25-minute boundary is just below the step end.
            assert_eq!(rate > 0.0, (25..=30).contains(&minute));
            inches += rate * 60.0 * 12.0;
        }
        assert!((inches - 0.15).abs() < 1e-7);
        assert!(PeriodRates::new(hours, &depths, false).is_err());
    }

    #[test]
    fn a_dry_suffix_preserves_area_hydrograph_step_rates() {
        let rows = five_minute_rain();
        let short = GriddedRain::area_hydrograph_fixed_steps(&rows[..145], 1).unwrap();
        let long = GriddedRain::area_hydrograph_fixed_steps(&rows, 1).unwrap();
        let (mut a, mut b) = (short.state(0), long.state(0));
        for minute in 1..=720 {
            let begin = f64::from(minute - 1) / 60.0;
            let end = f64::from(minute) / 60.0;
            let (mut left, mut right) = ([0.0], [0.0]);
            short
                .step_rates(0, &mut a, begin, end, 60.0, &mut left)
                .unwrap();
            long.step_rates(0, &mut b, begin, end, 60.0, &mut right)
                .unwrap();
            assert_eq!(left[0].to_bits(), right[0].to_bits(), "minute {minute}");
        }
    }

    #[test]
    fn fixed_steps_reject_off_grid_or_missing_ordinates() {
        let (mut hours, mut depths): (Vec<_>, Vec<_>) = five_minute_rain()
            .iter()
            .map(|&[day, depth]| (day * 24.0, depth))
            .unzip();
        for offset in [-1, 1, 13] {
            let mut bad = hours.clone();
            let hour = (f64::from(1500 * 300 + offset) / 3600.0) as f32;
            bad[1500] = hour / 24.0 * 24.0;
            assert!(PeriodRates::new(bad, &depths, true).is_err(), "{offset} s");
        }
        let mut duplicate = hours.clone();
        duplicate[1500] = duplicate[1499];
        assert!(PeriodRates::new(duplicate, &depths, true).is_err());
        hours.remove(1500);
        depths.remove(1500);
        assert!(PeriodRates::new(hours, &depths, true).is_err());
    }

    #[test]
    fn fixed_steps_require_one_day_encoding_for_the_whole_record() {
        let mut rows = five_minute_rain();
        // A direct conversion to days rounds the 25-minute boundary up instead.
        rows[5][0] = 5.0 / 288.0;
        let mixed = GriddedRain::area_hydrograph_fixed_steps(&rows, 1).unwrap();
        assert!(mixed.period_rates.is_none());
        for (i, row) in rows.iter_mut().enumerate() {
            row[0] = i as f32 / 288.0;
        }
        let direct = GriddedRain::area_hydrograph_fixed_steps(&rows, 1).unwrap();
        let rates = direct.period_rates.unwrap();
        assert_eq!(rates.rate_at(25.0 / 60.0), 0.0);
        assert!(rates.rate_at(26.0 / 60.0) > 0.0);

        let delayed = GriddedRain::area_hydrograph_fixed_steps(&rows[1..], 1).unwrap();
        assert!(delayed.period_rates.is_none());
    }

    #[test]
    fn a_dry_suffix_preserves_saved_rain_only_depths() {
        use crate::geometry::FlowArea;
        use crate::htab::{FaceMemo, HydraulicTables, Tables};
        use fast_unsteady_linalg::skyline::SkylineSolver;

        // One closed, unit-area cell at elevation zero. Its saved stage is its depth in feet.
        let mut mesh = crate::dw_partial::tests::strip_of(1);
        mesh.faces[0].minimum_elevation = 0.0;
        let section = [[0.0, 0.0, 0.0, 0.04], [1.0, 1.0, 1.0, 0.04]];
        let tables = HydraulicTables {
            cell_volume: Arc::new(Tables::from_owned(
                vec![0..2, 2..2, 2..2],
                vec![[0.0, 0.0], [1.0, 1.0]],
            )),
            face_area: Arc::new(Tables::from_owned(vec![0..2, 2..4], section.repeat(2))),
            face_memo: FaceMemo::new(2),
        };
        let mut model = crate::model::tests::flow_model(0, 0);
        model.geometry.areas[0] = FlowArea::new("test".into(), mesh, tables);
        model.boundaries[0].clear();
        model.base_step = 60.into();
        model.areas[0].step.seconds = 60.0;
        model.output_seconds = 60;
        model.end = model.start + 3600;
        let mut saved_depths = |rows: &[[f32; 2]]| {
            model.precipitation = Some(GriddedRain::area_hydrograph_fixed_steps(rows, 1).unwrap());
            let result = model
                .run_fixed_step_outputs(|| Box::new(SkylineSolver::new()), 60)
                .unwrap();
            let area = &result.areas[0];
            area.water_surface
                .chunks_exact(area.cell_count)
                .map(|row| row[0])
                .collect::<Vec<_>>()
        };
        let rows = five_minute_rain();
        let short = saved_depths(&rows[..145]);
        assert_eq!(short.len(), 61);
        assert!((short[60] * 12.0 - 0.15).abs() < 1e-6);
        assert_eq!(short, saved_depths(&rows));
    }

    /// A wet first ordinate at time zero or one interval after it rains as a dry one: its depth
    /// is not read (HEC-RAS 7.0.2, San Gabriel 503 wet/dry A/B).
    #[test]
    fn a_wet_first_ordinate_rains_as_a_dry_one() {
        for start in [0.0_f32, 1.0 / 240.0] {
            let series = |first: f32| -> Vec<[f32; 2]> {
                [first, 0.3, 0.9, 0.1]
                    .iter()
                    .enumerate()
                    .map(|(k, &depth)| [start + k as f32 / 240.0, depth])
                    .collect()
            };
            let (dry, wet) = (series(0.0), series(0.5));
            let pairs = [
                (
                    GriddedRain::area_hydrograph(&dry, 2).unwrap(),
                    GriddedRain::area_hydrograph(&wet, 2).unwrap(),
                ),
                (
                    GriddedRain::area_hydrograph_constant_rate(&dry, 2).unwrap(),
                    GriddedRain::area_hydrograph_constant_rate(&wet, 2).unwrap(),
                ),
            ];
            for (dry, wet) in pairs {
                assert_eq!(dry.warmup_rate(), wet.warmup_rate());
                let (mut dry_state, mut wet_state) = (dry.state(0), wet.state(0));
                for step in 0..6 {
                    let (begin, end) = (f64::from(step) * 0.05, f64::from(step + 1) * 0.05);
                    let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
                    dry.step_rates(0, &mut dry_state, begin, end, 180.0, &mut a)
                        .unwrap();
                    wet.step_rates(0, &mut wet_state, begin, end, 180.0, &mut b)
                        .unwrap();
                    assert_eq!(a, b, "start {start} step {step}");
                }
            }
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

    /// Inches per hour of a uniform rate in ft/s.
    fn inches_per_hour(rate: f64) -> f64 {
        rate * 3600.0 * 12.0
    }

    /// The rain rates (ft/s) native applied in 21 periods of the 300,219-cell rain plan (HEC-RAS
    /// 7.0.2, 15-minute record, 180 s steps) and in the first of the 138,005-cell rain plan
    /// (30-minute record, 30 s steps), read back from their water surfaces, against the fixed-step
    /// rates.
    #[test]
    fn fixed_step_rates_are_within_a_digit_of_native_rates_read_from_water_surfaces() {
        let native: [(f32, f32); 21] = [
            (0.005_011_365_3, 4.640_153e-7),
            (0.046_989_35, 4.350_865_8e-6),
            (0.108_112_514, 1.001_041_8e-5),
            (0.147_638_74, 1.367_025_3e-5),
            (0.191_803_37, 1.775_957e-5),
            (0.216_103_78, 2.000_961e-5),
            (0.238_033_09, 2.204_01e-5),
            (0.252_406_95, 2.337_101_4e-5),
            (0.259_588_63, 2.403_598_2e-5),
            (0.268_314_06, 2.484_389_6e-5),
            (0.266_836_2, 2.470_705_5e-5),
            (0.2723503, 2.521762e-05),
            (0.2592606, 2.4005609e-05),
            (0.26272142, 2.4326057e-05),
            (0.24760327, 2.2926228e-05),
            (0.24987161, 2.313626e-05),
            (0.22889595, 2.1194068e-05),
            (0.23037325, 2.1330856e-05),
            (0.20847471, 1.9303212e-05),
            (0.20945412, 1.93939e-05),
            (0.18693507, 1.7308803e-05),
        ];
        let depths: Vec<f32> = [0.0, 0.0]
            .into_iter()
            .chain(native.map(|(depth, _)| depth))
            .collect();
        let hours = (1..=depths.len()).map(|k| k as f32 / 96.0 * 24.0).collect();
        let rates = PeriodRates::new(hours, &depths, true).unwrap();
        let digits: Vec<i64> = native
            .iter()
            .zip(&rates.feet_per_second[2..])
            .map(|(&(_, native), &rate)| {
                i64::from((rate as f32).to_bits()) - i64::from(native.to_bits())
            })
            .collect();
        let high = |period: usize| i64::from([11, 12, 14, 17, 18, 19].contains(&period));
        assert_eq!(digits, (0..21).map(high).collect::<Vec<_>>());
        let hours = vec![0.5_f32, 1.0, 1.5];
        let depths = [0.0_f32, 0.574_906_7, 0.569_010_73];
        let rates = PeriodRates::new(hours, &depths, true).unwrap();
        assert_eq!(rates.feet_per_second[1] as f32, 2.661_605_1e-5_f32);
    }

    /// Fixed steps inside one record period take a constant rate within a binary32 digit of a
    /// Courant step's. Both stop after the record.
    #[test]
    fn a_fixed_step_inside_one_period_takes_the_constant_rate() {
        // The first wet period of the 300,219-cell rain plan: 0.005011365 in over 15 minutes, 180
        // s steps.
        let depths = [0.0_f32, 0.0, 0.005_011_365, 0.046_989_35];
        let ordinates: Vec<[f32; 2]> = depths
            .iter()
            .enumerate()
            .map(|(k, &depth)| [(k + 1) as f32 / 96.0, depth])
            .collect();
        let fixed = GriddedRain::area_hydrograph_fixed_steps(&ordinates, 2).unwrap();
        let courant = GriddedRain::area_hydrograph_constant_rate(&ordinates, 2).unwrap();
        let depth_form = GriddedRain::area_hydrograph(&ordinates, 2).unwrap();
        let mut states = [fixed.state(0), courant.state(0), depth_form.state(0)];
        let mut rates = |begin: f64, end: f64| {
            let mut out = [[0.0; 2]; 3];
            for ((rain, state), out) in [&fixed, &courant, &depth_form]
                .into_iter()
                .zip(&mut states)
                .zip(&mut out)
            {
                rain.step_rates(0, state, begin, end, (end - begin) * 3600.0, out)
                    .unwrap();
            }
            out.map(|rate| rate[0].to_bits())
        };
        for step in 0..20 {
            let (begin, end) = (f64::from(step) * 0.05, f64::from(step + 1) * 0.05);
            let [fixed, courant, _] = rates(begin, end);
            let [fixed, courant] = [fixed, courant].map(|bits| f64::from_bits(bits) as f32);
            assert!(
                fixed.to_bits().abs_diff(courant.to_bits()) <= 1,
                "step {step}"
            );
        }
        let last = f64::from_bits(rates(0.95, 1.0)[0]);
        assert_eq!(last, f64::from(4.350_865_7e-6_f32));
        // Both clocks stop at the same endpoint.
        let [fixed, courant, depth_form] = rates(1.0, 1.05);
        assert!(fixed == depth_form && f64::from_bits(fixed) == 0.0);
        assert_eq!(courant, fixed);
    }

    /// On steps that end on record times, the step-end-time constant rate books the interval
    /// depths of the fixed-step record and stops after the final period.
    #[test]
    fn constant_rate_matches_the_fixed_step_depths_on_record_aligned_steps() {
        let ordinates = [[0.0, 0.0], [0.25, 0.0], [0.5, 1.5], [0.75, 0.5]];
        let linear = GriddedRain::area_hydrograph(&ordinates, 3).unwrap();
        let constant = GriddedRain::area_hydrograph_constant_rate(&ordinates, 3).unwrap();
        let (mut linear_state, mut constant_state) = (linear.state(0), constant.state(0));
        let (mut linear_rates, mut constant_rates) = ([0.0; 3], [0.0; 3]);
        let mut depth = 0.0;
        for hour in 0..24 {
            let (begin, end) = (f64::from(hour), f64::from(hour + 1));
            linear
                .step_rates(0, &mut linear_state, begin, end, 3600.0, &mut linear_rates)
                .unwrap();
            constant
                .step_rates(
                    0,
                    &mut constant_state,
                    begin,
                    end,
                    3600.0,
                    &mut constant_rates,
                )
                .unwrap();
            assert!(constant_rates.iter().all(|&v| v == constant_rates[0]));
            if hour < 18 {
                assert!((linear_rates[0] - constant_rates[0]).abs() * 3600.0 < 1e-7);
                depth += constant_rates[0] * 3600.0;
            } else {
                assert_eq!(constant_rates, [0.0; 3]);
            }
        }
        assert!((depth - 2.0 / 12.0).abs() < 1e-7, "{depth}");
    }

    /// A record started late rains as the unshifted one does from that time on, whether its start
    /// is on a record time or inside a period, and leaves out what fell before.
    #[test]
    fn a_record_started_later_rains_as_from_that_time() {
        let depths = [0.0_f32, 0.3, 0.9, 0.0, 0.6, 0.2];
        let ordinates: Vec<[f32; 2]> = depths
            .iter()
            .enumerate()
            .map(|(k, &depth)| [k as f32 / 240.0, depth])
            .collect();
        for record in [
            rain(),
            GriddedRain::area_hydrograph(&ordinates, 1).unwrap(),
            GriddedRain::area_hydrograph_constant_rate(&ordinates, 1).unwrap(),
        ] {
            for start in [60.0, 90.0, 360.0] {
                let mut later = record.clone();
                later.advance(start);
                let (mut state, mut shifted) = (record.state(0), later.state(0));
                let step = 30.0 / 3600.0;
                // Up to the time of the start the unshifted record runs alone.
                let skipped = (start / 30.0) as usize;
                for k in 0..skipped + 40 {
                    let begin = k as f64 * step;
                    let mut expected = [0.0];
                    record
                        .step_rates(0, &mut state, begin, begin + step, 30.0, &mut expected)
                        .unwrap();
                    let Some(k) = k.checked_sub(skipped) else {
                        continue;
                    };
                    let begin = k as f64 * step;
                    let mut rates = [0.0];
                    later
                        .step_rates(0, &mut shifted, begin, begin + step, 30.0, &mut rates)
                        .unwrap();
                    let (got, expected) = (inches_per_hour(rates[0]), inches_per_hour(expected[0]));
                    assert!(
                        got >= 0.0 && (got - expected).abs() < 1e-3,
                        "start {start}, step {k}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    /// A step takes the rate of the row that holds its end time, whole: a step across a record
    /// time is not split, and a dry row takes no rain.
    #[test]
    fn constant_rate_takes_the_row_holding_the_step_end_for_a_courant_step() {
        // Six-minute periods (0.1 h): 0.3, 0.9, 0.0 and 0.6 in, after the dry first ordinate.
        let depths = [0.0_f32, 0.3, 0.9, 0.0, 0.6];
        let ordinates: Vec<[f32; 2]> = depths
            .iter()
            .enumerate()
            .map(|(k, &depth)| [k as f32 / 240.0, depth])
            .collect();
        let rain = GriddedRain::area_hydrograph_constant_rate(&ordinates, 2).unwrap();
        let mut state = rain.state(0);
        let mut rates = [0.0; 2];
        let mut rate = |begin: f64, end: f64| {
            rain.step_rates(
                0,
                &mut state,
                begin,
                end,
                (end - begin) * 3600.0,
                &mut rates,
            )
            .unwrap();
            assert_eq!(rates[0], rates[1]);
            inches_per_hour(rates[0])
        };
        let expected = |in_per_hour: f64, got: f64| {
            assert!((got - in_per_hour).abs() < 1e-5, "{got} vs {in_per_hour}");
        };
        // Ends inside the first period.
        expected(3.0, rate(0.0, 0.03));
        // Begins in the first period and ends in the second: the second row's rate for the
        // whole step, which a split by time would not give (0.07 h at 3 and 0.03 h at 9).
        let straddling = rate(0.03, 0.13);
        expected(9.0, straddling);
        expected(9.0, rate(0.13, 0.19));
        // Ends in the dry period.
        expected(0.0, rate(0.19, 0.25));
        // The final period includes its right endpoint.
        expected(6.0, rate(0.25, 0.31 + 0.05));
        expected(6.0, rate(0.36, 0.4));
        expected(0.0, rate(0.36, 0.5));
        expected(0.0, rate(0.5, 0.6));
        // A depth booked by the straddling step is the end row's rate over the whole step.
        let booked = straddling * 0.1;
        assert!((booked - 0.9).abs() < 1e-5, "{booked}");
        // A record whose interval changes has no constant rate.
        assert!(
            GriddedRain::area_hydrograph_constant_rate(&[[0.0, 0.0], [0.25, 1.0], [0.75, 1.0]], 1)
                .is_err()
        );
    }

    #[test]
    fn gridded_rain_integrates_only_the_overlap_at_both_edges() {
        // Two quarter-hour periods starting at 00:30. The last one is wet.
        let mut grid = rain();
        grid.times = vec![0.5, 0.75, 1.0];
        grid.cumulative_ft = vec![0.0, 0.25 / 12.0, 0.75 / 12.0];
        for split in [false, true] {
            grid.split_straddles = split;
            let mut state = grid.state(0);
            let mut depth = |begin: f64, end: f64| {
                let dt = (end - begin) * 3600.0;
                let mut rates = [f64::NAN];
                grid.step_rates(0, &mut state, begin, end, dt, &mut rates)
                    .unwrap();
                rates[0] * dt * 12.0
            };
            assert_eq!(depth(0.0, 0.375), 0.0);
            assert!((depth(0.375, 0.625) - 0.125).abs() < 1e-7);
            assert!((depth(0.625, 0.75) - 0.125).abs() < 1e-7);
            assert!((depth(0.75, 0.875) - 0.25).abs() < 1e-7);
            assert!((depth(0.875, 1.25) - 0.25).abs() < 1e-7);
            assert_eq!(depth(1.25, 168.0), 0.0);
        }
        // Starting with an empty interpolation cache in the final period must
        // still use its preceding column, not a ramp from simulation start.
        grid.split_straddles = false;
        let mut rates = [0.0];
        grid.step_rates(0, &mut grid.state(0), 0.875, 1.125, 900.0, &mut rates)
            .unwrap();
        assert!((rates[0] * 900.0 * 12.0 - 0.25).abs() < 1e-7);
        grid.advance(7200.0);
        grid.step_rates(0, &mut grid.state(0), 0.0, 0.25, 900.0, &mut rates)
            .unwrap();
        assert_eq!(rates, [0.0]);
    }

    #[test]
    fn area_rain_uses_the_step_end_and_stops_after_a_wet_last_row() {
        // A delayed first ordinate is ignored. Row 1 determines whether the lead is dry.
        for first_rate in [0.0_f32, 0.125] {
            let rows = [
                [0.5 / 24.0, 0.75],
                [0.75 / 24.0, first_rate],
                [1.0 / 24.0, 0.5],
            ];
            for rain in [
                GriddedRain::area_hydrograph_fixed_steps(&rows, 2).unwrap(),
                GriddedRain::area_hydrograph_constant_rate(&rows, 2).unwrap(),
            ] {
                let mut state = rain.state(0);
                #[cfg(feature = "gpu-amg")]
                let mut scalar = rain.uniform_state();
                for (begin, end, expected) in [
                    (0.0, 0.25, f64::from(first_rate) * 4.0),
                    (0.25, 0.75, f64::from(first_rate) * 4.0),
                    (0.75, 1.0, 2.0),
                    (0.95, 1.05, 0.0),
                    (1.05, 72.0, 0.0),
                ] {
                    let dt = (end - begin) * 3600.0;
                    let mut rates = [f64::NAN; 2];
                    rain.step_rates(0, &mut state, begin, end, dt, &mut rates)
                        .unwrap();
                    assert_eq!(rates[0], rates[1]);
                    assert!((inches_per_hour(rates[0]) - expected).abs() < 1e-6);
                    if expected == 0.0 {
                        assert_eq!(rates[0].to_bits(), 0);
                    }
                    #[cfg(feature = "gpu-amg")]
                    assert_eq!(
                        rain.uniform_step_rate(&mut scalar, begin, end, dt)
                            .unwrap()
                            .to_bits(),
                        rates[0].to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn a_day_of_five_minute_area_rain_has_no_source_in_the_dry_tail() {
        let rows: Vec<_> = (1..=288)
            .map(|k| [k as f32 / 288.0, if k == 288 { 0.5 } else { 0.0 }])
            .collect();
        for mut rain in [
            GriddedRain::area_hydrograph_fixed_steps(&rows, 1).unwrap(),
            GriddedRain::area_hydrograph_constant_rate(&rows, 1).unwrap(),
        ] {
            let mut rates = [0.0];
            let mut state = rain.state(0);
            rain.step_rates(0, &mut state, 24.0 - 1.0 / 60.0, 24.0, 60.0, &mut rates)
                .unwrap();
            assert!((inches_per_hour(rates[0]) - 6.0).abs() < 1e-5);
            for (begin, end) in [(24.0, 24.125), (24.125, 60.0), (60.0, 168.0)] {
                rain.step_rates(
                    0,
                    &mut state,
                    begin,
                    end,
                    (end - begin) * 3600.0,
                    &mut rates,
                )
                .unwrap();
                assert_eq!(rates, [0.0]);
            }
            rain.advance(25.0 * 3600.0);
            rain.step_rates(0, &mut rain.state(0), 0.0, 0.25, 900.0, &mut rates)
                .unwrap();
            assert_eq!(rates, [0.0]);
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
    fn a_storm_scale_multiplies_the_depth_and_the_guard_restores_it() {
        assert_eq!(RainScale::current(), 1.0);
        assert!(RainScale::set(0.0).is_err());
        assert!(RainScale::set(f64::NAN).is_err());
        {
            let _outer = RainScale::set(2.0).unwrap();
            assert_eq!(RainScale::current(), 2.0);
            {
                let _inner = RainScale::set(0.5).unwrap();
                assert_eq!(RainScale::current(), 0.5);
            }
            assert_eq!(RainScale::current(), 2.0);
        }
        assert_eq!(RainScale::current(), 1.0);

        let depth_of = |rain: &GriddedRain| {
            let mut state = rain.state(0);
            let (mut rate, mut depth, mut hours) = ([0.0], 0.0, 0.0);
            for _ in 0..12 {
                let end = hours + 30.0 / 3600.0;
                rain.step_rates(0, &mut state, hours, end, 30.0, &mut rate)
                    .unwrap();
                depth += rate[0] * ((end - hours) * 3600.0);
                hours = end;
            }
            depth
        };
        let unscaled = rain();
        let mut same = rain();
        same.scale_depths(1.0);
        assert_eq!(depth_of(&same).to_bits(), depth_of(&unscaled).to_bits());
        let mut doubled = rain();
        doubled.scale_depths(2.0);
        let ratio = depth_of(&doubled) / depth_of(&unscaled);
        assert!((ratio - 2.0).abs() < 1e-6, "{ratio}");
    }

    #[test]
    fn a_scoped_rain_scale_ends_with_its_scope() {
        assert!(with_rain_scale(-1.0, || unreachable!()).is_err());
        let seen = with_rain_scale(2.0, || {
            let inner = with_rain_scale(0.5, RainScale::current).unwrap();
            // Another thread reads its own rain.
            let other = std::thread::spawn(RainScale::current).join().unwrap();
            (RainScale::current(), inner, other)
        });
        assert_eq!(seen, Ok((2.0, 0.5, 1.0)));
        assert_eq!(RainScale::current(), 1.0);
        let unwound = std::panic::catch_unwind(|| {
            with_rain_scale(3.0, || {
                assert_eq!(RainScale::current(), 3.0);
                std::panic::resume_unwind(Box::new("storm"));
            })
        });
        assert!(unwound.is_err());
        assert_eq!(RainScale::current(), 1.0);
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
            areas: Arc::new(vec![AreaStencil {
                count: 1,
                spans: std::iter::once(0..4).collect(),
                indexes: vec![0, 1, 2, 3],
                weights: weights.to_vec(),
            }]),
            uniform: false,
            straddle: None,
            split_straddles: false,
            period_rates: None,
            warmup_rate: None,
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
            straddle: structures.then(|| record.interior_rate_changes()),
            split_straddles: false,
            period_rates: None,
            warmup_rate: None,
            times: record.times,
            cumulative_ft: cumulative.into_iter().map(|c| c / 12.0).collect(),
            width: 1,
            areas: Arc::new(vec![AreaStencil {
                count: 1,
                spans: std::iter::once(0..1).collect(),
                indexes: vec![0],
                weights: vec![1.0],
            }]),
        }
    }

    #[test]
    fn the_rate_changes_where_neighbouring_periods_differ() {
        assert_eq!(
            record().interior_rate_changes(),
            [false, true, true, true, false]
        );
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
        let changes = record.interior_rate_changes();
        assert_eq!(changes, [false, true, false, false, false]);
        // A step crossing only the record end is admitted even with structures.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 240.0, 3600),
            None
        );
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 90.0, 3600),
            None
        );
    }

    #[test]
    fn with_structures_only_interior_changes_need_the_opt_in() {
        let grid = Record {
            seconds: vec![240.0, 420.0],
            times: vec![1.0 / 60.0, 4.0 / 60.0, 7.0 / 60.0],
            values: vec![0.5, 0.5],
            width: 1,
        };
        let changes = grid.interior_rate_changes();
        assert_eq!(changes, [false, false, false]);
        assert_eq!(first_fixed_straddle(&grid.times, &changes, 40.0, 600), None);
        assert_eq!(first_straddle(&grid.times, &changes, 0.0, 0.2), None);
    }

    #[test]
    fn fixed_steps_straddle_a_rate_change_inside_a_step() {
        let record = record();
        let changes = record.interior_rate_changes();
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 120.0, 3600),
            Some((0.0, 120.0 / 3600.0, record.times[2]))
        );
        // One-minute steps end on every record time.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 60.0, 3600),
            None
        );
        // The last step is cut at the end of the run: a 90 s run holds the one-minute change.
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 120.0, 90),
            Some((0.0, 90.0 / 3600.0, record.times[2]))
        );
        assert_eq!(
            first_fixed_straddle(&record.times, &changes, 120.0, 60),
            None
        );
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
