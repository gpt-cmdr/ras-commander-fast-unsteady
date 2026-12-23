//! Materialized gridded rainfall and native mesh interpolation stencils.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::Bundle;
use fast_unsteady_bundle::hdf::{H5, Value, trim_fixed};
use fast_unsteady_results::time::{Instant, parse_datetime};
use std::sync::Arc;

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
    /// For a plan with structures, whether the rain rate changes at each entry of `times`
    /// ([`Record::rate_changes`]); a step that straddles such a time is refused. `None` without
    /// structures.
    straddle: Option<Vec<bool>>,
    /// Integrate over every covered period after the caller opts into straddling steps.
    split_straddles: bool,
    /// Constant-rate period evaluation of an area record ([`PeriodRates`]); `None` evaluates the
    /// cumulative depth by linear interpolation in time.
    period_rates: Option<PeriodRates>,
    /// The first period's rate (ft/s) of an area record that starts at time zero or one
    /// interval after it, for the connection warm-up steps. `None` for gridded rain.
    warmup_rate: Option<f64>,
}

/// Constant-rate evaluation of an area precipitation record of period depths.
///
/// Row `k` holds the depth that fell in the period ending at `hours[k]`, spread evenly over the
/// constant record interval. A computation step takes the rate of the row whose period contains
/// the step's end time, whole: it is neither interpolated nor split where it crosses a record
/// time. After the last record time the last row's rate is held.
#[derive(Debug, Clone)]
struct PeriodRates {
    /// Record end times in binary32 hours, strictly increasing and evenly spaced.
    hours: Vec<f32>,
    /// Uniform rate of each row in ft/s: `f64(f32(ft_per_hour / 3600))`, with
    /// `ft_per_hour = depth * f32(1 / (interval * 12))`. Row 0 is zero, unless the record
    /// starts one interval after time zero ([`leading_depths`]).
    feet_per_second: Vec<f64>,
}

impl PeriodRates {
    /// Relative tolerance on the spacing of record times, which are binary32 products.
    const SPACING_TOLERANCE: f32 = 1e-4;

    fn new(hours: Vec<f32>, depths_inches: &[f32]) -> Result<Self, String> {
        let [first, second, ..] = hours.as_slice() else {
            return Err("precipitation hydrograph needs at least two ordinates".into());
        };
        let interval = *second - *first;
        let evenly_spaced = hours.windows(2).all(|pair| {
            ((pair[1] - pair[0]) - interval).abs() <= interval * Self::SPACING_TOLERANCE
        });
        if !(interval.is_finite() && interval > 0.0) || !evenly_spaced {
            return Err("precipitation hydrograph needs a constant record interval".into());
        }
        let feet_per_hour_per_inch = (1.0_f64 / (f64::from(interval) * 12.0)) as f32;
        let feet_per_second: Vec<f64> = depths_inches
            .iter()
            .map(|&depth| f64::from((depth * feet_per_hour_per_inch) / 3600.0_f32))
            .collect();
        if feet_per_second.len() != hours.len() || feet_per_second.iter().any(|v| !v.is_finite()) {
            return Err("precipitation hydrograph has a non-finite rate".into());
        }
        Ok(Self {
            hours,
            feet_per_second,
        })
    }

    /// The uniform rate (ft/s) of the step that ends at `end_hours`: row 0 up to the first record
    /// time, then the row whose period contains the step end, and the last row beyond the record.
    fn rate_at(&self, end_hours: f64) -> f64 {
        let end = end_hours as f32;
        let last = self.hours.len() - 1;
        if end <= self.hours[0] {
            return self.feet_per_second[0];
        }
        let row = 1 + self.hours[1..last].partition_point(|&time| end > time);
        self.feet_per_second[row]
    }
}

/// The period depths of an area record in inches, and whether its first period's rate is known
/// from time zero.
///
/// A record may start one interval after time zero. The period from time zero to its first
/// ordinate then takes the depth of the following period; the first ordinate's own depth, wet or
/// dry, is not read. A record that starts at time zero reads no depth from its first ordinate
/// either: that period ends before the simulation. HEC-RAS 7.0.2 gives bitwise the same results
/// for a wet and a dry first ordinate in both forms. Any later start keeps its depths (the bundle
/// admits only a dry first ordinate there), with no known rate before the record.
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

impl RainState {
    /// Write both interpolation slots (a slab checkpoint). The scratch column is rebuilt.
    pub(crate) fn save(&self, out: &mut crate::checkpoint::Writer) {
        for slot in [&self.begin, &self.end] {
            out.u64(u64::from(slot.started));
            out.f64(slot.t0);
            out.f64(slot.t1);
            out.f64s(&slot.previous);
            out.f64s(&slot.next);
        }
    }

    pub(crate) fn load(&mut self, input: &mut crate::checkpoint::Reader) -> Result<(), String> {
        for slot in [&mut self.begin, &mut self.end] {
            slot.started = input.u64()? != 0;
            slot.t0 = input.f64()?;
            slot.t1 = input.f64()?;
            input.f64s_into(&mut slot.previous)?;
            input.f64s_into(&mut slot.next)?;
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

thread_local! {
    /// The storm multiplier of the rain read on this thread ([`RainScale`]); 1 when unset.
    static RAIN_SCALE: std::cell::Cell<f64> = const { std::cell::Cell::new(1.0) };
}

/// An opt-in storm multiplier on every rain depth and rate read on this thread while the guard
/// lives (a multi-storm ensemble on one mesh). Without a guard, or at 1, the rain is read
/// unchanged, bit for bit. Dropping the guard restores the previous multiplier.
#[must_use = "the multiplier is withdrawn when the guard is dropped"]
pub struct RainScale {
    previous: f64,
}

impl RainScale {
    /// Sets `factor` (finite and positive) as this thread's rain multiplier.
    pub fn set(factor: f64) -> Result<Self, String> {
        if !(factor.is_finite() && factor > 0.0) {
            return Err(format!(
                "the rain scale must be a finite positive number, got {factor}"
            ));
        }
        Ok(Self {
            previous: RAIN_SCALE.with(|s| s.replace(factor)),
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

    /// [`GriddedRain::read_area_hydrograph`] with the constant-rate period evaluation of
    /// [`PeriodRates`]: each step takes the rate of the row that holds its end time. It is the
    /// evaluation for Courant-controlled steps, whose ends fall anywhere inside a record period.
    pub(crate) fn read_area_hydrograph_constant_rate(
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
        Self::area_hydrograph_constant_rate(&record.ordinates, area.mesh.physical_cell_count)
    }

    fn area_hydrograph_constant_rate(
        ordinates: &[[f32; 2]],
        cell_count: usize,
    ) -> Result<Self, String> {
        let mut rain = Self::area_hydrograph(ordinates, cell_count)?;
        let (depths, _) = leading_depths(ordinates);
        rain.period_rates = Some(PeriodRates::new(rain.times.clone(), &depths)?);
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

    fn state_of(count: usize) -> RainState {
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
        self.stencil_rates(stencil, state, begin_hours, end_hours, step_seconds, rates)
    }

    fn stencil_rates(
        &self,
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
        // An area record of period depths: the whole step takes the rate of the row holding its
        // end time, however long the step is and wherever it begins.
        if let Some(period) = &self.period_rates {
            rates.fill(period.rate_at(end_hours));
            return Ok(());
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
    timestamps_at(h5, &format!("{ROOT}/Timestamp"), origin)
}

/// Seconds from `origin` of a meteorology `Timestamp` dataset (`DDMonYYYY HH:MM:SS.mmm`),
/// strictly increasing.
pub(crate) fn timestamps_at(h5: &H5, path: &str, origin: Instant) -> Result<Vec<f64>, String> {
    let d = h5.dataset(path)?.ok_or_else(|| format!("missing {path}"))?;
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

    /// Six-minute periods whose dry first ordinate is one interval after time zero: the period
    /// before it takes the next period's rate, on fixed and Courant steps and in the warm-up. A
    /// record that starts later than that stays dry before its first ordinate.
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
        let rain = GriddedRain::area_hydrograph(&later, 2).unwrap();
        assert_eq!(rain.warmup_rate(), None);
        let mut rates = [0.0; 2];
        rain.step_rates(0, &mut rain.state(0), 0.0, 0.1, 360.0, &mut rates)
            .unwrap();
        assert_eq!(rates, [0.0; 2]);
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

    /// On steps that end on record times, the step-end-time constant rate books the interval
    /// depths of the fixed-step record; past the record it holds the last row's rate.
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
                // The last row's depth over its six hours, held.
                assert!((inches_per_hour(constant_rates[0]) - 0.5 / 6.0).abs() < 1e-6);
            }
        }
        assert!((depth - 2.0 / 12.0).abs() < 1e-7, "{depth}");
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
        // Ends in the last period, then beyond the record: the last rate is held.
        expected(6.0, rate(0.25, 0.31 + 0.05));
        expected(6.0, rate(0.36, 0.5));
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
            straddle: structures.then(|| record.rate_changes()),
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
