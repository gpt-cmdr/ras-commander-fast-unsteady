//! Sampling of accepted 2D states at preprocessed reference locations.

use crate::dw::Step;
use crate::forcing::FaceForcing;
use crate::geometry::{FlowArea, Geometry};
use crate::mesh::Mesh;
use crate::model::AreaOutput;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_results::twod::{
    DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH, ReferenceLineSeries, ReferencePointSeries,
    add_reference_lines, add_reference_points,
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
    /// The area's authored initial elevation, where the route does not start from it (SWE-ELM).
    /// Only the first row of a reference line reads it.
    pub initial_elevation: Option<f32>,
}

/// Whether this solve samples reference locations: the environment asks for their output, or a
/// linked solve takes the flow of one of its reference lines.
pub(crate) fn requested() -> Result<bool, String> {
    Ok(crate::env_switch(SWITCH)? || crate::hydro::needs_reference_lines())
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
        let mut lowest = f64::INFINITY;
        for face in &self.faces {
            let q = if initial {
                0.0
            } else {
                face.direction * discharge[face.index]
            };
            let magnitude = q.abs();
            let elevation = face_stage(face.index);
            flow += q;
            lowest = lowest.min(elevation);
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
            // At zero transport a dry high bank must not raise the section stage.
            lowest
        };
        [flow as f32, surface as f32]
    }
}

impl Point {
    pub fn sample(
        &self,
        area: &FlowArea,
        stage: f64,
        starting: Option<f64>,
        face_values: impl Fn(usize) -> (f64, f64),
    ) -> [f32; 3] {
        if let Some(stage) = starting {
            return [stage as f32, 0.0, 0.0];
        }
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
        // Native directions run from 0 to 360 degrees, counter-clockwise from the x axis.
        let degrees = vy.atan2(vx).to_degrees();
        let direction = if degrees < 0.0 {
            degrees + 360.0
        } else {
            degrees
        };
        [stage as f32, vx.hypot(vy) as f32, direction as f32]
    }
}

#[derive(Clone, Copy)]
enum Block {
    Base,
    Hydrograph,
    Adaptive,
}

#[derive(Debug)]
struct Series<const N: usize> {
    base: Vec<[f32; N]>,
    hydrograph: Vec<[f32; N]>,
    adaptive: Vec<[f32; N]>,
}

impl<const N: usize> Series<N> {
    fn empty() -> Self {
        Self {
            base: Vec::new(),
            hydrograph: Vec::new(),
            adaptive: Vec::new(),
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

    fn rows(&self, block: Block) -> &[[f32; N]] {
        match block {
            Block::Base => &self.base,
            Block::Hydrograph => &self.hydrograph,
            Block::Adaptive => &self.adaptive,
        }
    }

    fn resample(&mut self, action: Resample<'_>) -> Result<(), String> {
        match action {
            Resample::Move => {
                let row = self
                    .hydrograph
                    .pop()
                    .ok_or("missing reference hydrograph row")?;
                self.adaptive.push(row);
            }
            Resample::Copy(back) => {
                let row = self
                    .adaptive
                    .iter()
                    .rev()
                    .nth(back)
                    .ok_or("missing reference snap row")?;
                self.hydrograph.push(*row);
            }
            Resample::Between(weight) => {
                let [.., lo, hi] = self.adaptive.as_slice() else {
                    return Err("missing reference interpolation bracket".into());
                };
                self.hydrograph.push(std::array::from_fn(|i| {
                    ((1.0 - weight) * f64::from(lo[i]) + weight * f64::from(hi[i])) as f32
                }));
            }
            Resample::Keep(written) => {
                if self.adaptive.len() != written.len() {
                    return Err("reference rows and adaptive flags differ in count".into());
                }
                let mut flags = written.iter();
                self.adaptive.retain(|_| *flags.next().unwrap());
            }
        }
        Ok(())
    }
}

/// Follow the same accepted states, snaps and interpolation brackets as the DSS clock.
#[derive(Clone, Copy)]
pub(crate) enum Resample<'a> {
    Move,
    Copy(usize),
    Between(f64),
    Keep(&'a [bool]),
}

#[derive(Debug)]
pub(crate) struct Samples {
    lines: Vec<Series<2>>,
    points: Vec<Series<3>>,
    /// The water surface each line and point reports on the starting row, where the plan authors
    /// an initial elevation.
    starting_lines: Vec<Option<f64>>,
    starting_points: Vec<Option<f64>>,
}

impl Samples {
    /// The hydrograph output rows of line `line` recorded so far: flow and water surface.
    pub fn line_hydrograph(&self, line: usize) -> &[[f32; 2]] {
        &self.lines[line].hydrograph
    }

    pub fn resample(&mut self, action: Resample<'_>) -> Result<(), String> {
        for line in &mut self.lines {
            line.resample(action)?;
        }
        for point in &mut self.points {
            point.resample(action)?;
        }
        Ok(())
    }

    /// The starting row has every cell at the authored initial elevation or its own minimum,
    /// whichever is higher, and no motion. A point reports its cell and a line its lowest face
    /// stage (HEC-RAS 7.0.2 Chippewa_2D p02, diffusion wave and SWE-ELM: 679 ft across the
    /// channel, the dry face stage on a line above that level).
    pub fn new(locations: &Locations, mesh: &Mesh, initial_elevation: Option<f32>) -> Self {
        let invert = |cell: usize| f64::from(mesh.cells[cell].minimum_elevation);
        let line_stage = |line: &Line, elevation: f64| {
            line.face_indices()
                .map(|index| {
                    let face = &mesh.faces[index];
                    let inverts = face.cells.map(invert);
                    crate::forcing::swe_interior_face_stage(
                        inverts.map(|invert| invert.max(elevation)),
                        inverts,
                        f64::from(face.minimum_elevation),
                    )
                })
                .fold(f64::INFINITY, f64::min)
        };
        let elevation = initial_elevation.map(f64::from);
        Self {
            lines: locations.lines.iter().map(|_| Series::empty()).collect(),
            points: locations.points.iter().map(|_| Series::empty()).collect(),
            starting_lines: locations
                .lines
                .iter()
                .map(|line| elevation.map(|level| line_stage(line, level)))
                .collect(),
            starting_points: locations
                .points
                .iter()
                .map(|point| elevation.map(|level| invert(point.cell).max(level)))
                .collect(),
        }
    }

    pub fn record_swe(
        &mut self,
        locations: &Locations,
        area: &FlowArea,
        engine: &crate::swe_elm::step::SweElm<'_>,
        initial: bool,
        base: bool,
        hydrograph: bool,
    ) {
        let stage = &engine.state().stage;
        for ((line, series), &starting) in locations
            .lines
            .iter()
            .zip(&mut self.lines)
            .zip(&self.starting_lines)
        {
            let sample = line.sample(
                engine.output_discharge(),
                |face| engine.reference_stage(face),
                initial,
                starting,
            );
            series.push(sample, base, hydrograph);
        }
        for ((point, series), &starting) in locations
            .points
            .iter()
            .zip(&mut self.points)
            .zip(&self.starting_points)
        {
            let starting = starting.filter(|_| initial);
            let sample = point.sample(area, stage[point.cell], starting, |face| {
                (
                    engine.output_velocity()[face],
                    engine.output_sections()[face],
                )
            });
            series.push(sample, base, hydrograph);
        }
    }

    pub fn record(
        &mut self,
        locations: &Locations,
        row: AcceptedRow<'_, '_>,
        base: bool,
        hydrograph: bool,
    ) {
        for ((line, series), &starting) in locations
            .lines
            .iter()
            .zip(&mut self.lines)
            .zip(&self.starting_lines)
        {
            let sample = line.sample(
                &row.state.discharge,
                |face| row.forcing.output_face_stage_exact(face),
                row.initial,
                starting,
            );
            series.push(sample, base, hydrograph);
        }
        for ((point, series), &starting) in locations
            .points
            .iter()
            .zip(&mut self.points)
            .zip(&self.starting_points)
        {
            let starting = starting.filter(|_| row.initial);
            let sample = point.sample(row.area, row.state.stage[point.cell], starting, |face| {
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
    areas: &[AreaOutput],
    base_rows: usize,
    hydrograph_rows: usize,
    adaptive_rows: Option<usize>,
) -> Result<(), String> {
    if areas.len() != geometry.areas.len() || locations.len() != areas.len() {
        return Err("reference areas do not match the mesh".into());
    }
    let path = |name: &str| format!("{UNSTEADY}/Output/Output Blocks/{name}/Unsteady Time Series");
    let fixed = path(DSS_HYDROGRAPH);
    let adaptive = path(DSS_ADAPTIVE_HYDROGRAPH);
    for (block, rows, kind) in [
        (BASE_TS, Some(base_rows), Block::Base),
        (fixed.as_str(), Some(hydrograph_rows), Block::Hydrograph),
        (adaptive.as_str(), adaptive_rows, Block::Adaptive),
    ] {
        let Some(rows) = rows else { continue };
        let mut lines = Vec::new();
        let mut points = Vec::new();
        for (index, (area, (locations, values))) in geometry
            .areas
            .iter()
            .zip(locations.iter().zip(areas))
            .enumerate()
        {
            if locations.is_empty() {
                continue;
            }
            let samples = values
                .reference
                .as_ref()
                .ok_or("missing reference output")?;
            if samples.lines.len() != locations.lines.len()
                || samples.points.len() != locations.points.len()
            {
                return Err("reference samples do not match the requested locations".into());
            }
            for (line, series) in locations.lines.iter().zip(&samples.lines) {
                lines.push((
                    line.ordinal,
                    ReferenceLineSeries {
                        name: &line.name,
                        area: &area.name,
                        area_index: index as i32,
                        faces: line.face_indices().map(|face| face as i32).collect(),
                        samples: series.rows(kind),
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
                        samples: series.rows(kind),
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
    use crate::mesh::{Cell, Face};

    #[test]
    fn adaptive_snap_and_interpolation_precede_filtering() {
        let mut series = Series::empty();
        series.push([4., 30.], true, true);
        series.resample(Resample::Move).unwrap();
        series.resample(Resample::Copy(0)).unwrap();
        series.push([-8., 38.], false, true);
        series.resample(Resample::Move).unwrap();
        series.resample(Resample::Copy(1)).unwrap();
        series.resample(Resample::Between(0.25)).unwrap();
        series.resample(Resample::Copy(0)).unwrap();
        series.resample(Resample::Keep(&[true, false])).unwrap();
        assert_eq!(series.base, [[4., 30.]]);
        assert_eq!(series.adaptive, [[4., 30.]]);
        assert_eq!(
            series.hydrograph,
            [[4., 30.], [4., 30.], [1., 32.], [-8., 38.]]
        );
    }

    #[test]
    fn missing_adaptive_state_is_an_error() {
        let mut series = Series::<2>::empty();
        for action in [
            Resample::Move,
            Resample::Copy(0),
            Resample::Between(0.5),
            Resample::Keep(&[true]),
        ] {
            assert!(series.resample(action).is_err());
        }
    }

    #[test]
    fn a_single_face_keeps_its_stage_and_drawn_flow_sign() {
        let line = Line {
            ordinal: 0,
            name: "Line".into(),
            faces: vec![LineFace {
                index: 0,
                direction: -1.0,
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
    fn locations_start_from_the_authored_level() {
        let cell = |minimum_elevation| Cell {
            center: [0.0, 0.0],
            minimum_elevation,
            surface_area: 16.0,
            faces: 0..0,
        };
        let face = |cells, minimum_elevation| Face {
            cells,
            points: [0, 0],
            unit_normal: [1.0, 0.0],
            length: 1.0,
            minimum_elevation,
        };
        let mesh = Mesh::with_edge_vectors(
            vec![cell(10.0), cell(12.0), cell(20.0), cell(21.0)],
            vec![face([0, 1], 12.0), face([2, 3], 21.5)],
            Vec::new(),
            4,
            Vec::new(),
        );
        let line = |faces: &[usize]| Line {
            ordinal: 0,
            name: "Line".into(),
            faces: faces
                .iter()
                .map(|&index| LineFace {
                    index,
                    direction: 1.0,
                })
                .collect(),
        };
        let point = |cell| Point {
            ordinal: 0,
            name: "Point".into(),
            cell,
        };
        let locations = Locations {
            lines: vec![line(&[0, 1]), line(&[1])],
            points: vec![point(0), point(2)],
            initial_elevation: None,
        };
        // Across the channel the line starts at the level; wholly above it, at the dry face
        // stage, which is the higher cell's minimum and not the face's.
        let samples = Samples::new(&locations, &mesh, Some(15.0));
        assert_eq!(samples.starting_lines, [Some(15.0), Some(21.0)]);
        assert_eq!(samples.starting_points, [Some(15.0), Some(20.0)]);
        let samples = Samples::new(&locations, &mesh, None);
        assert_eq!(samples.starting_lines, [None; 2]);
        assert_eq!(samples.starting_points, [None; 2]);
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
                },
                LineFace {
                    index: 1,
                    direction: -1.0,
                },
            ],
        };
        assert_eq!(
            line.sample(&[10.0, 30.0], |face| [20.0, 24.0][face], false, None),
            [-20.0, 23.0]
        );
        assert_eq!(
            line.sample(&[0., 0.], |face| [24., 20.][face], false, None),
            [0., 20.]
        );
    }

    #[test]
    fn a_dry_or_starting_point_has_no_speed_or_direction() {
        let area = FlowArea::new(
            "Area".into(),
            Mesh::with_edge_vectors(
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
            HydraulicTables {
                cell_volume: std::sync::Arc::new(Tables {
                    ranges: Vec::new(),
                    values: Vec::new(),
                }),
                face_area: std::sync::Arc::new(Tables {
                    ranges: Vec::new(),
                    values: Vec::new(),
                }),
                face_memo: FaceMemo::new(0),
            },
        );
        let point = Point {
            ordinal: 0,
            name: "Point".into(),
            cell: 0,
        };
        assert_eq!(
            point.sample(&area, 14.0, None, |_| unreachable!()),
            [14.0, 0.0, 0.0]
        );
        assert_eq!(
            point.sample(&area, 18.0, Some(16.0), |_| unreachable!()),
            [16.0, 0.0, 0.0]
        );
    }
}
