//! Sampling of accepted 2D states at preprocessed reference locations.

use crate::dw::Step;
use crate::forcing::FaceForcing;
use crate::geometry::{FlowArea, Geometry};
use crate::model::Output;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_results::twod::{
    DSS_HYDROGRAPH, ReferenceLineSeries, ReferencePointSeries, add_reference_lines,
    add_reference_points,
};
use fast_unsteady_results::{BASE_TS, ResultsTree, UNSTEADY};
use std::collections::BTreeSet;

pub(crate) const SWITCH: &str = "FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT";
const LINES: &str = "Geometry/Reference Lines/Attributes";
const POINTS: &str = "Geometry/Reference Points/Attributes";
const LINE_FACES: &str = "Geometry/Reference Lines/Internal Faces";

#[derive(Debug, Default)]
pub(crate) struct Locations {
    pub lines: Vec<Line>,
    pub points: Vec<Point>,
}

impl Locations {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.points.is_empty()
    }
}

#[derive(Debug)]
pub(crate) struct Line {
    pub ordinal: usize,
    pub name: String,
    faces: Vec<LineFace>,
}

#[derive(Debug)]
pub(crate) struct Point {
    pub ordinal: usize,
    pub name: String,
    pub cell: usize,
}

#[derive(Debug)]
struct LineFace {
    index: usize,
    direction: f64,
    coverage: f64,
}

fn index(value: f64, bound: usize, label: &str) -> Result<usize, String> {
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < bound as f64 {
        Ok(value as usize)
    } else {
        Err(format!(
            "invalid reference {label} {value} for {bound} rows"
        ))
    }
}

fn area_index(geometry: &Geometry, area_name: &str) -> Result<usize, String> {
    geometry
        .areas
        .iter()
        .position(|area| area.name == area_name)
        .ok_or_else(|| format!("reference location is not assigned to a 2D area: {area_name:?}"))
}

fn valid_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains(['|', '/', '\0']) {
        Err(format!("invalid reference location name {name:?}"))
    } else {
        Ok(())
    }
}

/// Read faces and cells that preprocessing assigned to each location.
pub(crate) fn read(hdf: &H5, geometry: &Geometry) -> Result<Vec<Locations>, String> {
    let mut locations: Vec<_> = geometry
        .areas
        .iter()
        .map(|_| Locations::default())
        .collect();
    if hdf.exists(LINES)? {
        let names = hdf.compound_strings(LINES, &["Name", "SA-2D"])?;
        if !names.is_empty() {
            read_lines(hdf, geometry, &mut locations, names)?;
        }
    }
    if hdf.exists(POINTS)? {
        let names = hdf
            .compound_strings(POINTS, &["Name", "SA/2D"])
            .or_else(|_| hdf.compound_strings(POINTS, &["Name", "SA-2D"]))?;
        if !names.is_empty() {
            let cells = hdf.compound_number(POINTS, "Cell Index")?;
            if names.len() != cells.len() {
                return Err("reference point identities and cells have different lengths".into());
            }
            for (ordinal, (row, cell)) in names.into_iter().zip(cells).enumerate() {
                let area = area_index(geometry, &row[1])?;
                valid_name(&row[0])?;
                let cell = index(cell, geometry.areas[area].mesh.physical_cell_count, "cell")?;
                locations[area].points.push(Point {
                    ordinal,
                    name: row[0].clone(),
                    cell,
                });
            }
        }
    }
    Ok(locations)
}

fn read_lines(
    hdf: &H5,
    geometry: &Geometry,
    locations: &mut [Locations],
    names: Vec<Vec<String>>,
) -> Result<(), String> {
    let duplicate = {
        let mut distinct = BTreeSet::new();
        names.iter().any(|row| !distinct.insert(&row[0]))
    };
    if duplicate {
        return Err("duplicate reference line name".into());
    }
    let mut lines = names
        .into_iter()
        .enumerate()
        .map(|(ordinal, row)| {
            valid_name(&row[0])?;
            Ok((
                area_index(geometry, &row[1])?,
                Line {
                    ordinal,
                    name: row[0].clone(),
                    faces: Vec::new(),
                },
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let ids = hdf
        .compound_number(LINE_FACES, "Reference Line ID")
        .or_else(|_| hdf.compound_number(LINE_FACES, "BC Line ID"))?;
    let faces = hdf.compound_number(LINE_FACES, "Face Index")?;
    let starts = hdf.compound_number(LINE_FACES, "FP Start Index")?;
    let ends = hdf.compound_number(LINE_FACES, "FP End Index")?;
    let station_starts = hdf.compound_number(LINE_FACES, "Station Start")?;
    let station_ends = hdf.compound_number(LINE_FACES, "Station End")?;
    if [
        faces.len(),
        starts.len(),
        ends.len(),
        station_starts.len(),
        station_ends.len(),
    ] != [ids.len(); 5]
    {
        return Err("reference line face columns have different lengths".into());
    }
    for (((((id, face), start), end), station_start), station_end) in ids
        .into_iter()
        .zip(faces)
        .zip(starts)
        .zip(ends)
        .zip(station_starts)
        .zip(station_ends)
    {
        let line_index = index(id, lines.len(), "line")?;
        let (area, line) = &mut lines[line_index];
        let mesh = &geometry.areas[*area].mesh;
        let face_index = index(face, mesh.faces.len(), "face")?;
        let start = index(start, mesh.face_points.len(), "start point")?;
        let end = index(end, mesh.face_points.len(), "end point")?;
        let face = &mesh.faces[face_index];
        if face.points != [start, end] && face.points != [end, start] {
            return Err(format!(
                "reference line {:?}: inconsistent face endpoints",
                line.name
            ));
        }
        let [x0, y0] = mesh.face_points[start];
        let [x1, y1] = mesh.face_points[end];
        let [nx, ny] = face.unit_normal.map(f64::from);
        // The preprocessed face endpoints give the reference series its signed direction.
        let orientation = (y0 - y1) * nx + (x1 - x0) * ny;
        if !orientation.is_finite() || orientation == 0.0 {
            return Err(format!(
                "reference line {:?}: missing face orientation",
                line.name
            ));
        }
        let fraction = (station_end - station_start).abs() / f64::from(face.length);
        if !fraction.is_finite() || fraction == 0.0 {
            return Err(format!(
                "reference line {:?}: invalid face stations",
                line.name
            ));
        }
        line.faces.push(LineFace {
            index: face_index,
            direction: orientation.signum(),
            coverage: fraction.min(1.0),
        });
    }
    for (area, line) in lines {
        if line.faces.is_empty() {
            return Err(format!(
                "reference line {:?} has no assigned faces",
                line.name
            ));
        }
        locations[area].lines.push(line);
    }
    Ok(())
}

impl Line {
    pub fn face_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().map(|face| face.index)
    }

    pub fn sample(
        &self,
        discharge: &[f64],
        face_stage: impl Fn(usize) -> f64,
        initial: bool,
        initial_elevation: Option<f64>,
    ) -> [f32; 2] {
        let (mut flow, mut weight, mut stage) = (0.0, 0.0, 0.0);
        let (mut fraction_total, mut stage_by_fraction) = (0.0, 0.0);
        for face in &self.faces {
            let q = if initial {
                0.0
            } else {
                face.direction * discharge[face.index]
            };
            let magnitude = q.abs();
            let elevation = face_stage(face.index);
            flow += q;
            fraction_total += face.coverage;
            stage_by_fraction += face.coverage * elevation;
            if magnitude > 0.0 {
                stage += magnitude * elevation;
                weight += magnitude;
            }
        }
        let surface = if weight > 0.0 {
            stage / weight
        } else if initial && let Some(elevation) = initial_elevation {
            elevation
        } else {
            stage_by_fraction / fraction_total
        };
        [flow as f32, surface as f32]
    }
}

impl Point {
    pub fn sample(
        &self,
        area: &FlowArea,
        stage: f64,
        face_values: impl Fn(usize) -> (f64, f64),
    ) -> [f32; 3] {
        let cell = &area.mesh.cells[self.cell];
        if stage <= f64::from(cell.minimum_elevation) {
            return [stage as f32, 0.0, 0.0];
        }
        let [vx, vy] = crate::cell_velocity::cell_velocity(
            area.mesh.cell_faces(self.cell).iter().map(|entry| {
                let face = entry.face;
                let (velocity, flow_area) = face_values(face);
                (area.mesh.faces[face].solver_normal(), velocity, flow_area)
            }),
            f64::from(cell.surface_area),
        );
        [
            stage as f32,
            vx.hypot(vy) as f32,
            vy.atan2(vx).to_degrees() as f32,
        ]
    }
}

#[derive(Debug)]
struct Series<const N: usize> {
    base: Vec<[f32; N]>,
    hydrograph: Vec<[f32; N]>,
}

impl<const N: usize> Series<N> {
    fn empty() -> Self {
        Self {
            base: Vec::new(),
            hydrograph: Vec::new(),
        }
    }

    fn push(&mut self, sample: [f32; N], base: bool, hydrograph: bool) {
        if base {
            self.base.push(sample);
        }
        if hydrograph {
            self.hydrograph.push(sample);
        }
    }

    fn rows(&self, hydrograph: bool) -> &[[f32; N]] {
        if hydrograph {
            &self.hydrograph
        } else {
            &self.base
        }
    }
}

#[derive(Debug)]
pub(crate) struct Samples {
    lines: Vec<Series<2>>,
    points: Vec<Series<3>>,
    initial_elevation: Option<f64>,
}

impl Samples {
    pub fn new(locations: &Locations, initial_elevation: Option<f32>) -> Self {
        Self {
            lines: locations.lines.iter().map(|_| Series::empty()).collect(),
            points: locations.points.iter().map(|_| Series::empty()).collect(),
            initial_elevation: initial_elevation.map(f64::from),
        }
    }

    pub fn record(
        &mut self,
        locations: &Locations,
        row: AcceptedRow<'_, '_>,
        base: bool,
        hydrograph: bool,
    ) {
        for (line, series) in locations.lines.iter().zip(&mut self.lines) {
            let sample = line.sample(
                &row.state.discharge,
                |face| {
                    let mesh = &row.area.mesh;
                    if mesh.boundary_cell(face).is_some() {
                        f64::from(row.forcing.output_face_stage(face))
                    } else {
                        let [left, right] = mesh.faces[face].cells;
                        row.state.stage[left].max(row.state.stage[right])
                    }
                },
                row.initial,
                self.initial_elevation,
            );
            series.push(sample, base, hydrograph);
        }
        for (point, series) in locations.points.iter().zip(&mut self.points) {
            let sample = point.sample(row.area, row.state.stage[point.cell], |face| {
                (
                    row.forcing.output_velocity_exact(
                        face,
                        row.state.discharge[face],
                        &row.state.stage,
                        row.initial,
                    ),
                    row.forcing.output_face_area(face),
                )
            });
            series.push(sample, base, hydrograph);
        }
    }
}

pub(crate) struct AcceptedRow<'a, 'geometry> {
    pub area: &'geometry FlowArea,
    pub forcing: &'a FaceForcing<'geometry>,
    pub state: &'a Step,
    pub initial: bool,
}

pub(crate) fn write(
    tree: &mut ResultsTree,
    geometry: &Geometry,
    locations: &[Locations],
    output: &Output,
    hydrograph_seconds: i64,
) -> Result<(), String> {
    let elapsed = output
        .times
        .last()
        .zip(output.times.first())
        .map_or(0, |(end, start)| end - start);
    let hydrograph_rows = (elapsed / hydrograph_seconds + 1) as usize;
    let hydrograph_path =
        format!("{UNSTEADY}/Output/Output Blocks/{DSS_HYDROGRAPH}/Unsteady Time Series");
    for (block, rows, hydrograph) in [
        (BASE_TS, output.times.len(), false),
        (hydrograph_path.as_str(), hydrograph_rows, true),
    ] {
        let mut lines = Vec::new();
        let mut points = Vec::new();
        for (index, (area, (locations, values))) in geometry
            .areas
            .iter()
            .zip(locations.iter().zip(&output.areas))
            .enumerate()
        {
            let Some(samples) = &values.reference else {
                continue;
            };
            for (line, series) in locations.lines.iter().zip(&samples.lines) {
                lines.push((
                    line.ordinal,
                    ReferenceLineSeries {
                        name: &line.name,
                        area: &area.name,
                        area_index: index as i32,
                        faces: line.face_indices().map(|face| face as i32).collect(),
                        samples: series.rows(hydrograph),
                    },
                ));
            }
            for (point, series) in locations.points.iter().zip(&samples.points) {
                points.push((
                    point.ordinal,
                    ReferencePointSeries {
                        name: &point.name,
                        area: &area.name,
                        area_index: index as i32,
                        cell: point.cell as i32,
                        samples: series.rows(hydrograph),
                    },
                ));
            }
        }
        lines.sort_by_key(|(ordinal, _)| *ordinal);
        points.sort_by_key(|(ordinal, _)| *ordinal);
        let lines: Vec<_> = lines.into_iter().map(|(_, series)| series).collect();
        let points: Vec<_> = points.into_iter().map(|(_, series)| series).collect();
        for area in
            std::iter::once(None).chain(geometry.areas.iter().map(|area| Some(area.name.as_str())))
        {
            add_reference_lines(tree, block, area, rows, &lines)?;
            add_reference_points(tree, block, area, rows, &points)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Mesh};

    #[test]
    fn a_single_face_keeps_its_stage_and_drawn_flow_sign() {
        let line = Line {
            ordinal: 0,
            name: "Line".into(),
            faces: vec![LineFace {
                index: 0,
                direction: -1.0,
                coverage: 0.9,
            }],
        };
        assert_eq!(line.sample(&[12.0], |_| 78.0, false, None), [-12.0, 78.0]);
        assert_eq!(line.sample(&[0.0], |_| 78.0, false, None), [0.0, 78.0]);
        assert_eq!(
            line.sample(&[12.0], |_| 78.0, true, Some(77.0)),
            [0.0, 77.0]
        );
    }

    #[test]
    fn reversing_one_face_changes_total_flow_without_cancelling_stage_weights() {
        let line = Line {
            ordinal: 0,
            name: "Line".into(),
            faces: vec![
                LineFace {
                    index: 0,
                    direction: 1.0,
                    coverage: 1.0,
                },
                LineFace {
                    index: 1,
                    direction: -1.0,
                    coverage: 0.5,
                },
            ],
        };
        assert_eq!(
            line.sample(&[10.0, 30.0], |face| [20.0, 24.0][face], false, None),
            [-20.0, 23.0]
        );
    }

    #[test]
    fn a_dry_point_has_no_speed_or_direction() {
        let area = FlowArea {
            name: "Area".into(),
            mesh: Mesh::with_edge_vectors(
                vec![Cell {
                    center: [0.0, 0.0],
                    minimum_elevation: 14.0,
                    surface_area: 16.0,
                    faces: 0..0,
                }],
                Vec::new(),
                Vec::new(),
                1,
                Vec::new(),
            ),
            tables: HydraulicTables {
                cell_volume: Tables {
                    ranges: Vec::new(),
                    values: Vec::new(),
                },
                face_area: Tables {
                    ranges: Vec::new(),
                    values: Vec::new(),
                },
                face_memo: FaceMemo::new(0),
            },
        };
        let point = Point {
            ordinal: 0,
            name: "Point".into(),
            cell: 0,
        };
        assert_eq!(
            point.sample(&area, 14.0, |_| unreachable!()),
            [14.0, 0.0, 0.0]
        );
    }
}
