//! Energy slopes used by flow-hydrograph and normal-depth faces.

use fast_unsteady_bundle::hdf::H5;

use crate::arithmetic::Arithmetic;
use crate::grid::Grid;

const BC_GROUP: &str = "Event Conditions/Unsteady/Boundary Conditions";
const NODE_TO_SECTION: &str = "Geometry/GeomPreprocess/NODE2ICS/NODE2ICS";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergySlope(f32);

impl EnergySlope {
    pub fn new(value: f64) -> Result<Self, String> {
        let slope = value as f32;
        if !slope.is_finite() || slope <= 0.0 {
            return Err(format!(
                "expected a finite positive energy slope, found {value}"
            ));
        }
        Ok(Self(slope))
    }

    /// Reads the prescribed energy grade slope for an upstream flow hydrograph.
    pub fn for_inflow(hdf: &H5, dataset: &str) -> Result<Self, String> {
        let path = format!("{BC_GROUP}/Flow Hydrographs/{dataset}");
        let value = hdf
            .attrs(&path)?
            .get("EG Slope For Distributing Flow")
            .and_then(|attr| attr.as_f64())
            .ok_or_else(|| format!("{path}: missing numeric EG Slope For Distributing Flow"))?;
        Self::new(value).map_err(|e| format!("{path}: {e}"))
    }

    /// Reads the energy grade slope for a normal-depth outflow.
    pub fn for_normal_depth(hdf: &H5, dataset: &str) -> Result<Self, String> {
        let path = format!("{BC_GROUP}/Normal Depths/{dataset}");
        let (shape, values) = hdf.f32_array(&path)?;
        if shape != [1] {
            return Err(format!(
                "{path}: expected one slope value, found shape {shape:?}"
            ));
        }
        Self::new(f64::from(values[0])).map_err(|e| format!("{path}: {e}"))
    }

    /// Magnitude of the face discharge for a given conveyance under uniform flow.
    pub fn normal_flow(self, conveyance: f64) -> f64 {
        let slope = f64::from(self.0);
        conveyance * (slope / slope.sqrt())
    }

    /// Conveyance at which the prescribed flow satisfies Manning's equation.
    pub fn target_conveyance(self, flow: f32) -> f32 {
        flow / self.0.sqrt()
    }

    pub fn value(self) -> f64 {
        f64::from(self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FlowSample {
    pub elapsed_days: f32,
    pub discharge_cfs: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct StageSample {
    pub elapsed_days: f32,
    pub stage_ft: f32,
}

#[derive(Debug, Clone)]
pub enum Boundary {
    FlowHydrograph {
        slope: EnergySlope,
        samples: Vec<FlowSample>,
    },
    NormalDepth {
        slope: EnergySlope,
    },
    StageHydrograph {
        samples: Vec<StageSample>,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct InletForcing {
    pub discharge_cfs: f64,
    pub velocity_ft_s: f64,
    pub stage_ft: f64,
    pub search_stage_ft: f32,
}

impl Boundary {
    /// Returns the prescribed downstream ghost-cell stage in feet.
    pub fn stage_at_hours(&self, elapsed_hours: f64) -> Option<f64> {
        let Self::StageHydrograph { samples } = self else {
            return None;
        };
        let last = samples.len().checked_sub(1)?;
        if last == 0 || !elapsed_hours.is_finite() {
            return None;
        }
        let hour = elapsed_hours as f32;
        let index = samples
            .partition_point(|sample| sample.elapsed_days * 24.0 < hour)
            .clamp(1, last);
        let [left, right] = [samples[index - 1], samples[index]];
        let left_hour = left.elapsed_days * 24.0;
        let right_hour = right.elapsed_days * 24.0;
        let interval_hours = left_hour - right_hour;
        let stage = ((right.stage_ft - left.stage_ft) * (right_hour - hour)) / interval_hours
            + right.stage_ft;
        Some(f64::from(stage))
    }

    /// Evaluates the flow hydrograph at the model's elapsed-hour clock.
    /// During warm-up the calling time loop passes zero hours.
    pub fn inflow_at_hours(&self, elapsed_hours: f64) -> Option<f32> {
        let Self::FlowHydrograph { samples, .. } = self else {
            return None;
        };
        let last = samples.len().checked_sub(1)?;
        if last == 0 || !elapsed_hours.is_finite() {
            return None;
        }
        let hours = elapsed_hours as f32;
        let right = samples
            .partition_point(|sample| sample.elapsed_days * 24.0 < hours)
            .clamp(1, last);
        let [left, right] = [samples[right - 1], samples[right]];
        let tl = left.elapsed_days * 24.0;
        let tr = right.elapsed_days * 24.0;
        let ql = left.discharge_cfs;
        let qr = right.discharge_cfs;
        Some(if tl == tr {
            (ql + qr) * 0.5
        } else {
            ((qr - ql) * (tr - hours)) / (tl - tr) + qr
        })
    }

    /// Resolves the wet inlet velocity from the adjacent cell or a normal-depth search.
    ///
    /// Retain the returned search stage for subsequent calls at this face.
    pub fn inlet_forcing(
        &self,
        grid: &Grid,
        face: usize,
        adjacent_stage_ft: f64,
        elapsed_hours: f64,
        previous_search_stage_ft: Option<f32>,
    ) -> Result<InletForcing, String> {
        self.inlet_forcing_with_arithmetic(
            grid,
            face,
            adjacent_stage_ft,
            elapsed_hours,
            previous_search_stage_ft,
            Arithmetic::Scalar,
        )
    }

    pub(crate) fn inlet_forcing_with_arithmetic(
        &self,
        grid: &Grid,
        face: usize,
        adjacent_stage_ft: f64,
        elapsed_hours: f64,
        previous_search_stage_ft: Option<f32>,
        arithmetic: Arithmetic,
    ) -> Result<InletForcing, String> {
        let Self::FlowHydrograph { slope, .. } = self else {
            return Err("only a flow hydrograph provides Q1D inlet forcing".into());
        };
        let flow = self
            .inflow_at_hours(elapsed_hours)
            .filter(|q| *q > 0.0)
            .ok_or("Q1D inlet requires positive wet flow")?;
        let target = slope.target_conveyance(flow);
        let (area, capacity) =
            grid.inlet_area_and_conveyance(face, adjacent_stage_ft, arithmetic)?;
        let (area, search_stage) = if capacity >= f64::from(target) {
            (area, adjacent_stage_ft as f32)
        } else {
            normal_depth_search(grid, face, target, previous_search_stage_ft, arithmetic)?
        };
        inlet_from_area(grid, face, f64::from(flow), area, search_stage)
    }
}

fn inlet_from_area(
    grid: &Grid,
    face: usize,
    discharge_cfs: f64,
    area_ft2: f64,
    search_stage_ft: f32,
) -> Result<InletForcing, String> {
    let velocity_ft_s = f64::from((discharge_cfs / area_ft2) as f32);
    let stage_ft = grid.stage_from_area(face, discharge_cfs / velocity_ft_s)?;
    Ok(InletForcing {
        discharge_cfs,
        velocity_ft_s,
        stage_ft,
        search_stage_ft,
    })
}

fn normal_depth_search(
    grid: &Grid,
    face: usize,
    target: f32,
    previous_stage_ft: Option<f32>,
    arithmetic: Arithmetic,
) -> Result<(f64, f32), String> {
    const STAGE_TOLERANCE_FT: f32 = 0.005;
    const PROBE_FT: f64 = (STAGE_TOLERANCE_FT * 0.99) as f64;
    let tolerance = f64::from(target * 0.001);
    let target64 = f64::from(target);
    let bed = grid.sections()[face][0].elevation;
    let mut lower = (bed as f32, 0.0_f32);
    let mut trial = bed + 1.0;

    let mut bracket = None;
    if let Some(previous) = previous_stage_ft.filter(|&stage| f64::from(stage) >= bed) {
        let (area, k) = grid.inlet_area_and_conveyance(face, f64::from(previous), arithmetic)?;
        if (k - target64).abs() <= tolerance {
            return Ok((area, previous));
        }
        if k > target64 {
            bracket = Some((previous, k as f32));
        } else {
            lower = (previous, k as f32);
            trial = f64::from(previous) + PROBE_FT;
        }
    }
    for count in 1..=100 {
        if bracket.is_some() {
            break;
        }
        let (area, k) = grid.inlet_area_and_conveyance(face, trial, arithmetic)?;
        let stage = trial as f32;
        if (k - target64).abs() <= tolerance {
            return Ok((area, stage));
        }
        if k > target64 {
            // A narrow bracket during the initial search posts the last
            // evaluated area and retains its midpoint as the next search seed.
            if stage - lower.0 <= STAGE_TOLERANCE_FT {
                return Ok((area, (stage + lower.0) * 0.5));
            }
            bracket = Some((stage, k as f32));
            break;
        }
        lower = (stage, k as f32);
        let depth = (trial - bed) as f32;
        trial = bed
            + if count < 8 && k >= 0.5 * target64 {
                let scale = if count < 4 { 1.01_f32 } else { 1.1_f32 };
                ((target64 / k) * f64::from(scale)) * f64::from(depth)
            } else {
                f64::from(2.0 * (depth + 1.0))
            };
    }

    // The bracket and interpolation stay in single precision. Each conveyance
    // evaluation and the final area inversion use the double-precision table.
    let mut upper = bracket.ok_or("Q1D inlet normal depth did not bracket")?;
    let mut candidate = interpolate_stage(lower, upper, target);
    let (mut above, mut below) = (0, 0);
    for count in 1..=100 {
        let (area, k) = grid.inlet_area_and_conveyance(face, f64::from(candidate), arithmetic)?;
        if (k - target64).abs() <= tolerance {
            return Ok((area, candidate));
        }
        if k > target64 {
            upper = (candidate, k as f32);
            above += 1;
            below = 0;
        } else {
            lower = (candidate, k as f32);
            below += 1;
            above = 0;
        }
        if upper.0 - lower.0 <= STAGE_TOLERANCE_FT {
            return Ok((area, interpolate_stage(lower, upper, target)));
        }
        candidate = match (above, below) {
            (9.., _) => 0.1 * upper.0 + 0.9 * lower.0,
            (5.., _) => 0.3 * upper.0 + 0.7 * lower.0,
            (_, 9..) => 0.9 * upper.0 + 0.1 * lower.0,
            (_, 5..) => 0.7 * upper.0 + 0.3 * lower.0,
            _ if count % 2 == 0 => interpolate_stage(lower, upper, target),
            _ => (upper.0 + lower.0) * 0.5,
        };
    }
    Err("Q1D inlet normal depth did not converge".into())
}

fn interpolate_stage(
    (low_stage, low_k): (f32, f32),
    (high_stage, high_k): (f32, f32),
    k: f32,
) -> f32 {
    if high_k == low_k {
        (high_stage + low_stage) * 0.5
    } else {
        (((low_stage - high_stage) * (low_k - k)) / (high_k - low_k)) + low_stage
    }
}

/// Reads external flow, normal-depth and stage conditions into face order.
pub fn read(hdf: &H5, grid: &Grid) -> Result<Vec<Option<Boundary>>, String> {
    let (node_shape, node_to_section) = hdf.i32_array(NODE_TO_SECTION)?;
    if node_shape != [node_to_section.len() as u64] {
        return Err(format!(
            "{NODE_TO_SECTION}: expected a vector, found {node_shape:?}"
        ));
    }
    let (groups, sets) = hdf.members(BC_GROUP)?;
    if !sets.is_empty() {
        return Err(format!("{BC_GROUP}: unexpected datasets {sets:?}"));
    }
    let mut boundaries = vec![None; grid.faces().len()];
    for group in groups {
        let inflow = match group.as_str() {
            "Flow Hydrographs" => true,
            "Normal Depths" | "Stage Hydrographs" => false,
            other => return Err(format!("{BC_GROUP}: unsupported boundary group {other:?}")),
        };
        let group_path = format!("{BC_GROUP}/{group}");
        let (subgroups, names) = hdf.members(&group_path)?;
        if !subgroups.is_empty() {
            return Err(format!("{group_path}: unexpected subgroups {subgroups:?}"));
        }
        for name in names {
            let path = format!("{group_path}/{name}");
            let attributes = hdf.attrs(&path)?;
            let face_index = attributes
                .get("Node Index")
                .and_then(|attr| attr.as_i64())
                .and_then(one_based_index)
                .and_then(|node| node_to_section.get(node))
                .and_then(|&section| one_based_index(i64::from(section)))
                .filter(|&index| index < grid.faces().len())
                .ok_or_else(|| format!("{path}: Node Index does not map to a cross section"))?;
            let face = grid.faces()[face_index];
            if group != "Normal Depths"
                && (attributes.get("Interval").and_then(|a| a.as_text()) != Some("Days")
                    || attributes.get("Data Type").and_then(|a| a.as_text()) != Some("INST-VAL"))
            {
                return Err(format!("{path}: expected instantaneous ordinates in days"));
            }
            let boundary = if inflow && face.upstream.is_none() {
                Boundary::FlowHydrograph {
                    slope: EnergySlope::for_inflow(hdf, &name)?,
                    samples: read_samples(hdf, &path, |[elapsed_days, discharge_cfs]| {
                        FlowSample {
                            elapsed_days,
                            discharge_cfs,
                        }
                    })?,
                }
            } else if !inflow && face.downstream.is_none() {
                if group == "Normal Depths" {
                    Boundary::NormalDepth {
                        slope: EnergySlope::for_normal_depth(hdf, &name)?,
                    }
                } else {
                    Boundary::StageHydrograph {
                        samples: read_samples(hdf, &path, |[elapsed_days, stage_ft]| {
                            StageSample {
                                elapsed_days,
                                stage_ft,
                            }
                        })?,
                    }
                }
            } else {
                return Err(format!(
                    "{path}: {group} cannot be applied at this cross section"
                ));
            };
            if boundaries[face_index].replace(boundary).is_some() {
                return Err(format!(
                    "{path}: duplicate boundary at face {}",
                    face_index + 1
                ));
            }
        }
    }
    for (index, face) in grid.faces().iter().enumerate() {
        if (face.upstream.is_none() || face.downstream.is_none()) && boundaries[index].is_none() {
            return Err(format!("Q1D grid: missing boundary at face {}", index + 1));
        }
    }
    Ok(boundaries)
}

fn one_based_index(value: i64) -> Option<usize> {
    usize::try_from(value).ok()?.checked_sub(1)
}

fn read_samples<T>(hdf: &H5, path: &str, sample: impl Fn([f32; 2]) -> T) -> Result<Vec<T>, String> {
    let (shape, values) = hdf.f32_array(path)?;
    if !matches!(shape.as_slice(), [n, 2] if *n >= 2) {
        return Err(format!(
            "{path}: expected at least two time/value rows, found {shape:?}"
        ));
    }
    let (rows, extra) = values.as_chunks::<2>();
    if !extra.is_empty() || shape[0] != rows.len() as u64 {
        return Err(format!(
            "{path}: hydrograph payload disagrees with its shape"
        ));
    }
    if rows[0][0] != 0.0
        || values.iter().any(|v| !v.is_finite())
        || rows.windows(2).any(|w| w[0][0] >= w[1][0])
    {
        return Err(format!("{path}: invalid ordinates or elapsed days"));
    }
    Ok(rows.iter().copied().map(sample).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prescribed_stage_converts_sample_times_before_subtraction() {
        let boundary = Boundary::StageHydrograph {
            samples: vec![
                StageSample {
                    elapsed_days: 4.0 / 24.0,
                    stage_ft: 60.78,
                },
                StageSample {
                    elapsed_days: 5.0 / 24.0,
                    stage_ft: 61.15,
                },
            ],
        };
        assert_eq!(
            boundary.stage_at_hours(496.0 / 120.0),
            Some(60.8293342590332)
        );
    }
}
