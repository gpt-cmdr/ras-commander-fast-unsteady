//! Boundary-condition lines from the pre-solve Event Conditions tree.

use crate::geometry::{Geometry, rows};
use crate::mesh::Mesh;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_results::time::{Instant, parse_datetime};
use std::collections::{BTreeMap, BTreeSet};

const ROOT: &str = "Event Conditions/Unsteady/Boundary Conditions";

#[derive(Debug)]
pub struct Hydrograph {
    origin_seconds: f64,
    times: Vec<f32>,
    values: Vec<f32>,
}

impl Hydrograph {
    /// A hydrograph from hours and values, for tests.
    #[cfg(test)]
    pub(crate) fn from_points(times: Vec<f32>, values: Vec<f32>) -> Self {
        Self {
            origin_seconds: 0.0,
            times,
            values,
        }
    }

    /// Calendar-aligned interpolation. The time is in seconds from simulation start.
    pub fn at(&self, seconds: f64) -> f64 {
        let time = ((seconds - self.origin_seconds) / 3600.0) as f32;
        let n = self.values.len();
        let hi = self.times.partition_point(|&t| t < time);
        if hi == 0 {
            return f64::from(self.values[0]);
        }
        if hi == n {
            return f64::from(self.values[n - 1]);
        }
        let lo = hi - 1;
        let value = self.values[hi]
            + (self.values[hi] - self.values[lo]) * (self.times[hi] - time)
                / (self.times[lo] - self.times[hi]);
        f64::from(value)
    }
}

#[derive(Debug)]
pub enum BoundaryKind {
    Flow {
        series: Hydrograph,
        energy_slope: f64,
    },
    Stage {
        series: Hydrograph,
        use_initial_stage: bool,
    },
    NormalDepth {
        energy_slope: f64,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct BoundaryFace {
    pub index: usize,
    pub fraction: f64,
}

#[derive(Debug)]
pub struct BoundaryLine {
    pub name: String,
    pub kind: BoundaryKind,
    pub faces: Vec<BoundaryFace>,
}

/// Seed physical cells from initial-stage boundary lines, through faces below
/// the prescribed stage. Unconnected cells start at their bed inverts.
pub fn initial_stage(mesh: &Mesh, boundaries: &[BoundaryLine]) -> Vec<f64> {
    let mut stage: Vec<_> = mesh.cells[..mesh.physical_cell_count]
        .iter()
        .map(|cell| f64::from(cell.minimum_elevation))
        .collect();
    let mut pending = Vec::new();
    for boundary in boundaries {
        let BoundaryKind::Stage {
            series,
            use_initial_stage: true,
        } = &boundary.kind
        else {
            continue;
        };
        let water_surface = series.at(0.0);
        for face in &boundary.faces {
            let (cell, _) = mesh.boundary_cell(face.index).unwrap();
            if water_surface > f64::from(mesh.faces[face.index].minimum_elevation)
                && water_surface > stage[cell]
            {
                stage[cell] = water_surface;
                pending.push(cell);
            }
        }
        while let Some(cell) = pending.pop() {
            for entry in mesh.cell_faces(cell) {
                let face = &mesh.faces[entry.face];
                let other = face.cells[usize::from(entry.orientation == 1)];
                if mesh.is_physical_cell(other)
                    && water_surface > f64::from(face.minimum_elevation)
                    && water_surface > stage[other]
                {
                    stage[other] = water_surface;
                    pending.push(other);
                }
            }
        }
    }
    stage
}

pub fn read(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Vec<BoundaryLine>>, String> {
    read_with_reach(bundle, geometry, false, false)
}

pub(crate) fn read_with_reach(
    bundle: &Bundle,
    geometry: &Geometry,
    coupled: bool,
    area_precipitation_loaded: bool,
) -> Result<Vec<Vec<BoundaryLine>>, String> {
    let start = parse_datetime(&bundle.summary.plan.simulation_start)?;
    let mut boundaries: Vec<Vec<BoundaryLine>> =
        geometry.areas.iter().map(|_| Vec::new()).collect();
    let mut assigned: Vec<BTreeSet<usize>> =
        geometry.areas.iter().map(|_| BTreeSet::new()).collect();

    let (groups, datasets) = bundle.h5.members(ROOT)?;
    if !datasets.is_empty() {
        return Err(format!("{ROOT}: unexpected datasets {datasets:?}"));
    }
    for group in groups {
        if area_precipitation_loaded
            && group == fast_unsteady_bundle::precipitation_hydrograph::GROUP
        {
            continue;
        }
        let base = format!("{ROOT}/{group}");
        let (children, datasets) = bundle.h5.members(&base)?;
        if !children.is_empty() {
            return Err(format!("{base}: unexpected subgroups {children:?}"));
        }
        for dataset in datasets {
            let path = format!("{base}/{dataset}");
            let attrs = bundle.h5.attrs(&path)?;
            if coupled
                && !attrs.contains_key("2D Flow Area")
                && !attrs.contains_key("BC Line")
                && ["River", "Reach", "RS"]
                    .into_iter()
                    .all(|name| text_attr(&attrs, name).is_some())
            {
                // The FD reader validates reach boundaries and their supported types.
                continue;
            }
            let text = |name: &str| {
                text_attr(&attrs, name).ok_or_else(|| format!("{path}: missing {name}"))
            };
            let area_name = text("2D Flow Area")?;
            let line_name = text("BC Line")?;
            let index = geometry
                .areas
                .iter()
                .position(|area| area.name == area_name)
                .ok_or_else(|| format!("{path}: unknown area {area_name:?}"))?;
            if text_attr(&attrs, "Check TW Stage").is_some_and(|v| v != "False") {
                return Err(format!("{path}: tailwater check enabled"));
            }
            let (Some(Value::Ints(ids)), Some(Value::Floats(fractions))) =
                (attrs.get("Face Indexes"), attrs.get("Face Fraction"))
            else {
                return Err(format!("{path}: missing external face mapping"));
            };
            if ids.is_empty() || ids.len() != fractions.len() {
                return Err(format!("{path}: mismatched face indices and fractions"));
            }

            let mesh = &geometry.areas[index].mesh;
            let mut faces = Vec::with_capacity(ids.len());
            for (&id, &fraction) in ids.iter().zip(fractions) {
                let face = id as usize;
                if face >= mesh.faces.len()
                    || mesh.boundary_cell(face).is_none()
                    || !fraction.is_finite()
                    || fraction <= 0.0
                    || fraction > 1.0
                    || !assigned[index].insert(face)
                {
                    return Err(format!("{path}: invalid or repeated boundary face {id}"));
                }
                faces.push(BoundaryFace {
                    index: face,
                    fraction,
                });
            }
            let kind = match group.as_str() {
                "Flow Hydrographs" => BoundaryKind::Flow {
                    series: read_hydrograph(bundle, &path, &attrs, start)?,
                    energy_slope: positive(
                        attrs
                            .get("EG Slope For Distributing Flow")
                            .and_then(Value::as_f64),
                    )
                    .ok_or_else(|| format!("{path}: missing or invalid energy slope"))?,
                },
                "Stage Hydrographs" => BoundaryKind::Stage {
                    series: read_hydrograph(bundle, &path, &attrs, start)?,
                    use_initial_stage: text_attr(&attrs, "Use Initial Stage") == Some("True"),
                },
                "Normal Depths" => {
                    let (shape, values) = bundle.h5.f32_array(&path)?;
                    let energy_slope = positive(values.first().copied().map(f64::from))
                        .filter(|_| shape == [1])
                        .ok_or_else(|| format!("{path}: invalid normal-depth energy slope"))?;
                    BoundaryKind::NormalDepth { energy_slope }
                }
                _ => return Err(format!("{path}: unsupported boundary type {group}")),
            };
            boundaries[index].push(BoundaryLine {
                name: line_name.to_owned(),
                kind,
                faces,
            });
        }
    }
    Ok(boundaries)
}

fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v > 0.0)
}

fn text_attr<'a>(attrs: &'a BTreeMap<String, Value>, name: &str) -> Option<&'a str> {
    attrs.get(name).and_then(Value::as_text)
}

fn read_hydrograph(
    bundle: &Bundle,
    path: &str,
    attrs: &BTreeMap<String, Value>,
    start: Instant,
) -> Result<Hydrograph, String> {
    if text_attr(attrs, "Data Type") != Some("INST-VAL") {
        return Err(format!("{path}: expected INST-VAL hydrograph"));
    }
    let hours_per_ordinate = match text_attr(attrs, "Interval") {
        Some("Days") => 24.0,
        Some("Hours") => 1.0,
        Some("Minutes") => 1.0 / 60.0,
        Some("Seconds") => 1.0 / 3600.0,
        other => return Err(format!("{path}: unsupported time unit {other:?}")),
    };
    let origin =
        text_attr(attrs, "Start Date").ok_or_else(|| format!("{path}: missing Start Date"))?;
    let origin = parse_datetime(origin)?;
    let offset = (origin - start) as f64;
    let data = rows::<2, _>(bundle.h5.f32_array(path)?, path)?;
    if data.is_empty()
        || data.iter().flatten().any(|x| !x.is_finite())
        || data.windows(2).any(|pair| pair[0][0] >= pair[1][0])
    {
        return Err(format!("{path}: invalid hydrograph rows"));
    }
    let times: Vec<f32> = data
        .iter()
        .map(|r| (f64::from(r[0]) * hours_per_ordinate) as f32)
        .collect();
    if times.iter().any(|t| !t.is_finite()) || times.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(format!("{path}: invalid float32 hydrograph hours"));
    }
    Ok(Hydrograph {
        origin_seconds: offset,
        times,
        values: data.iter().map(|r| r[1]).collect(),
    })
}
