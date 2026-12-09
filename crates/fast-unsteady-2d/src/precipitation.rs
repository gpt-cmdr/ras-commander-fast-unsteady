//! Compact gridded rainfall storage and native mesh interpolation stencils.
//!
//! Retains the raw `f32` meteorological grid frames and per-area CSR interpolation stencils
//! instead of expanding every `(frame, cell)` pair into `f64` up front (saving ~2.3 GB at
//! 1M cells x 288 frames), while evaluating each active frame on demand in exact `f64`
//! accumulation order for bitwise-identical rainfall depths.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::hdf::{H5, Value, trim_fixed};
use fast_unsteady_results::time::{Instant, parse_datetime};
use std::sync::Mutex;

const METEOROLOGY: &str = "Event Conditions/Meteorology";
const ROOT: &str = "Event Conditions/Meteorology/Precipitation";

#[derive(Debug)]
pub struct GriddedRain {
    times: Vec<f64>,
    width: usize,
    /// Raw meteorological grid frames (`frames * width` in native `f32` precision).
    values: Vec<f32>,
    areas: Vec<AreaRain>,
}

#[derive(Debug)]
struct AreaRain {
    count: usize,
    /// Compact CSR offsets into `indexes` and `weights` (`len == count + 1`).
    offsets: Vec<u32>,
    indexes: Vec<u32>,
    weights: Vec<f32>,
    /// Lazy single-frame materialized cache `(frame_index, depth_inches_f64)` so consecutive
    /// timesteps inside the same rainfall period reuse the interpolated `f64` frame without
    /// storing all `frames * count` `f64` entries simultaneously.
    cached_frame: Mutex<Option<(usize, Vec<f64>)>>,
}

impl AreaRain {
    fn from_stencil(
        count: usize,
        stencil_ranges: &[std::ops::Range<usize>],
        raw_indexes: &[i32],
        raw_weights: &[f32],
    ) -> Result<Self, String> {
        let mut offsets = Vec::with_capacity(count + 1);
        let mut indexes = Vec::with_capacity(raw_indexes.len());
        let mut weights = Vec::with_capacity(raw_weights.len());
        offsets.push(0u32);
        for span in stencil_ranges {
            for (&idx, &w) in raw_indexes[span.clone()]
                .iter()
                .zip(&raw_weights[span.clone()])
            {
                indexes.push(u32::try_from(idx).map_err(|_| "rainfall grid index exceeds u32")?);
                weights.push(w);
            }
            let end = u32::try_from(indexes.len())
                .map_err(|_| "rainfall interpolation stencil exceeds u32")?;
            offsets.push(end);
        }
        Ok(Self {
            count,
            offsets,
            indexes,
            weights,
            cached_frame: Mutex::new(None),
        })
    }

    /// Evaluate `frame` into `out` using the exact `f64` summation order of the original
    /// pre-materialized loader.
    fn eval_frame_into(&self, frame: &[f32], out: &mut [f64]) {
        for (cell, slot) in out.iter_mut().enumerate() {
            let start = self.offsets[cell] as usize;
            let end = self.offsets[cell + 1] as usize;
            *slot = self.indexes[start..end]
                .iter()
                .zip(&self.weights[start..end])
                .map(|(&index, &weight)| f64::from(frame[index as usize]) * f64::from(weight))
                .sum::<f64>();
        }
    }
}

impl GriddedRain {
    #[cfg(test)]
    pub(crate) fn uniform_for_test(
        times: Vec<f64>,
        depths_in: Vec<f32>,
        cell_count: usize,
    ) -> Self {
        let stencil = vec![0..1; cell_count];
        let indexes = vec![0i32; cell_count];
        let weights = vec![1.0_f32; cell_count];
        Self {
            times,
            width: 1,
            values: depths_in,
            areas: vec![AreaRain::from_stencil(cell_count, &stencil, &indexes, &weights).unwrap()],
        }
    }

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

        let times = timestamps(h5, origin)?;
        let (shape, values) = h5.f32_array(&format!("{ROOT}/Values"))?;
        let [frames, grid_cells] = shape.as_slice() else {
            return Err(format!("{ROOT}: expected a two-dimensional Values dataset"));
        };
        if times.len() < 2
            || *frames as usize != times.len()
            || *grid_cells == 0
            || values.iter().any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(format!("{ROOT}: invalid interval depths"));
        }
        let width = usize::try_from(*grid_cells).map_err(|_| "rainfall grid is too large")?;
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

            let stencil = info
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
            areas.push(AreaRain::from_stencil(count, &stencil, &indexes, &weights)?);
        }
        Ok(Some(Self {
            times,
            width,
            values,
            areas,
        }))
    }

    /// Integrate rainfall through a time step, returning depth in feet for each physical cell.
    pub fn step_depth_ft(
        &self,
        area: usize,
        start_seconds: f64,
        end_seconds: f64,
        depth: &mut [f64],
    ) -> Result<(), String> {
        let area = self.areas.get(area).ok_or("unknown rainfall area")?;
        if depth.len() != area.count
            || !start_seconds.is_finite()
            || !end_seconds.is_finite()
            || start_seconds >= end_seconds
            || start_seconds < self.times[0]
            || end_seconds > self.times[self.times.len() - 1]
        {
            return Err("rainfall step falls outside the available periods".into());
        }
        depth.fill(0.0);
        let first = self.times.partition_point(|&time| time <= start_seconds);
        let mut cache = area.cached_frame.lock().unwrap_or_else(|e| e.into_inner());
        for (i, &end) in self.times.iter().enumerate().skip(first) {
            let start = self.times[i - 1];
            let overlap = end.min(end_seconds) - start.max(start_seconds);
            let weight = (overlap / (end - start)) / 12.0;
            let frame_depths = match &mut *cache {
                Some((cached_idx, buf)) if *cached_idx == i => buf.as_slice(),
                slot => {
                    let mut buf = slot
                        .take()
                        .map(|(_, mut b)| {
                            b.resize(area.count, 0.0);
                            b
                        })
                        .unwrap_or_else(|| vec![0.0; area.count]);
                    let raw_frame = &self.values[i * self.width..][..self.width];
                    area.eval_frame_into(raw_frame, &mut buf);
                    slot.insert((i, buf)).1.as_slice()
                }
            };
            for (out, &value) in depth.iter_mut().zip(frame_depths) {
                *out += value * weight;
            }
            if end >= end_seconds {
                break;
            }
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

    #[test]
    fn compact_gridded_rain_is_bitwise_identical_to_prematerialized() {
        let times = vec![0.0, 300.0, 600.0, 900.0];
        let width = 3usize;
        // 4 frames x 3 grid cells
        let values: Vec<f32> = vec![
            0.0, 0.0, 0.0, // frame 0 (unused start timestamp)
            0.25, 0.50, 0.125, // frame 1
            0.75, 0.30, 0.60, // frame 2
            0.10, 0.20, 0.90, // frame 3
        ];
        let raw_indexes = vec![0i32, 1, 1, 2, 0, 1, 2];
        let raw_weights = vec![0.4f32, 0.6, 0.25, 0.75, 0.2, 0.3, 0.5];
        let stencil = vec![0..2, 2..4, 4..7];
        let count = stencil.len();

        // Reference pre-materialized f64 table (original implementation).
        let prematerialized: Vec<f64> = values
            .chunks_exact(width)
            .flat_map(|frame| {
                stencil.iter().map(|span| {
                    raw_indexes[span.clone()]
                        .iter()
                        .zip(&raw_weights[span.clone()])
                        .map(|(&idx, &w)| f64::from(frame[idx as usize]) * f64::from(w))
                        .sum::<f64>()
                })
            })
            .collect();

        let rain = GriddedRain {
            times: times.clone(),
            width,
            values,
            areas: vec![
                AreaRain::from_stencil(count, &stencil, &raw_indexes, &raw_weights).unwrap(),
            ],
        };

        let mut actual = vec![0.0; count];
        let mut expected = vec![0.0; count];
        for (start_s, end_s) in [
            (0.0, 60.0),
            (60.0, 120.0),  // cache hit on frame 1
            (250.0, 350.0), // spans frame 1 -> frame 2
            (350.0, 500.0), // cache hit on frame 2
            (150.0, 850.0), // spans frames 1, 2, 3
        ] {
            rain.step_depth_ft(0, start_s, end_s, &mut actual).unwrap();
            expected.fill(0.0);
            let first = times.partition_point(|&t| t <= start_s);
            for (i, &end) in times.iter().enumerate().skip(first) {
                let start = times[i - 1];
                let overlap = end.min(end_s) - start.max(start_s);
                let weight = (overlap / (end - start)) / 12.0;
                for (out, &v) in expected
                    .iter_mut()
                    .zip(&prematerialized[i * count..][..count])
                {
                    *out += v * weight;
                }
                if end >= end_s {
                    break;
                }
            }
            for c in 0..count {
                assert_eq!(
                    actual[c].to_bits(),
                    expected[c].to_bits(),
                    "step [{start_s}, {end_s}] cell {c}"
                );
            }
        }
    }
}
