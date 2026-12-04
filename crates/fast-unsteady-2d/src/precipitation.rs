//! Materialized gridded rainfall and native mesh interpolation stencils.

use crate::geometry::{Geometry, rows};
use fast_unsteady_bundle::hdf::{H5, Value, trim_fixed};
use fast_unsteady_results::time::{Instant, parse_datetime};

const METEOROLOGY: &str = "Event Conditions/Meteorology";
const ROOT: &str = "Event Conditions/Meteorology/Precipitation";

#[derive(Debug)]
pub struct GriddedRain {
    times: Vec<f64>,
    areas: Vec<AreaRain>,
}

#[derive(Debug)]
struct AreaRain {
    count: usize,
    // A frame stores the depth for the interval ending at its timestamp.
    depth_inches: Vec<f64>,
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
            let depth_inches = values
                .chunks_exact(width)
                .flat_map(|frame| {
                    let indexes = &indexes;
                    let weights = &weights;
                    stencil.iter().map(move |span| {
                        indexes[span.clone()]
                            .iter()
                            .zip(&weights[span.clone()])
                            .map(|(&index, &weight)| {
                                f64::from(frame[index as usize]) * f64::from(weight)
                            })
                            .sum::<f64>()
                    })
                })
                .collect();
            areas.push(AreaRain {
                count,
                depth_inches,
            });
        }
        Ok(Some(Self { times, areas }))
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
        for (i, &end) in self.times.iter().enumerate().skip(first) {
            let start = self.times[i - 1];
            let overlap = end.min(end_seconds) - start.max(start_seconds);
            let weight = (overlap / (end - start)) / 12.0;
            for (out, value) in depth
                .iter_mut()
                .zip(&area.depth_inches[i * area.count..][..area.count])
            {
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
