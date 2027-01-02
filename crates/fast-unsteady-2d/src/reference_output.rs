//! Sampling of accepted 2D states at preprocessed reference locations.
//!
//! The reference line formulas were read off HEC-RAS 7.0.2 results written at every computational
//! step (`docs/omitted-outputs.md`, "Reference lines and points").

use crate::dw::Step;
use crate::forcing::{FaceForcing, table_section};
use crate::geometry::{FlowArea, Geometry};
use crate::mesh::Mesh;
use crate::model::AreaOutput;
use fast_unsteady_bundle::hdf::H5;
use fast_unsteady_results::twod::{
    DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH, LINE_COLUMNS, LineColumn, ReferenceLineSeries,
    ReferencePointSeries, add_reference_lines, add_reference_points,
};
use fast_unsteady_results::{BASE_TS, ResultsTree, UNSTEADY};
use std::collections::BTreeSet;

pub(crate) const SWITCH: &str = "FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT";
const LINES: &str = "Geometry/Reference Lines/Attributes";
const POINTS: &str = "Geometry/Reference Points/Attributes";
const LINE_FACES: &str = "Geometry/Reference Lines/Internal Faces";

/// A face whose station span on the line is below this fraction of its length (it stands more
/// than 45 degrees off the line) joins its wider neighbour in one unit.
const NARROW_FRACTION: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Line flows below this magnitude (cfs) report no velocity.
const MINIMUM_LINE_FLOW: f64 = 1e-4;
/// The flow magnitude (cfs) over all faces from which it weights the line's stage.
const MINIMUM_WEIGHTING_FLOW: f64 = 1e-5;
/// A face enters the section series above this hydraulic radius (ft).
const MINIMUM_FACE_RADIUS: f64 = 1e-4;
const SQUARE_FEET_PER_ACRE: f64 = 43_560.0;

#[derive(Debug, Default)]
pub(crate) struct Locations {
    pub lines: Vec<Line>,
    pub points: Vec<Point>,
    /// The area's authored initial elevation, where the route does not start from it (SWE-ELM).
    /// Only the first row of a reference line reads it.
    pub initial_elevation: Option<f32>,
}

/// Whether this solve samples reference locations: default-on (unless opted out with
/// `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=0`), or whenever a linked solve takes the flow of one
/// of its reference lines.
pub(crate) fn requested() -> Result<bool, String> {
    Ok(crate::env_switch_default_on(SWITCH)? || crate::hydro::needs_reference_lines())
}

/// Whether the caller explicitly demanded reference output (`FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1`)
/// or a linked `solve-dag` run requires a reference line's flow.
pub(crate) fn explicitly_requested() -> Result<bool, String> {
    Ok(crate::env_switch(SWITCH)? || crate::hydro::needs_reference_lines())
}

impl Locations {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.points.is_empty()
    }

    /// Integrate signed face discharges on the clock that solved them.
    pub(crate) fn accumulate_volumes(&self, volumes: &mut [f64], discharge: &[f64], seconds: f64) {
        debug_assert_eq!(volumes.len(), self.lines.len());
        for (line, volume) in self.lines.iter().zip(volumes) {
            *volume += line.flow(discharge) * seconds;
        }
    }

    #[cfg(all(test, any(feature = "gpu-amg", feature = "faer")))]
    pub(crate) fn synthetic(
        line_name: &str,
        faces: &[(usize, f64)],
        point_cells: &[usize],
    ) -> Self {
        let faces: Vec<_> = faces
            .iter()
            .map(|&(index, direction)| LineFace {
                index,
                direction,
                fraction: 1.0,
                span: 1.0,
            })
            .collect();
        Self {
            lines: vec![Line {
                ordinal: 0,
                name: line_name.into(),
                units: units(&faces),
                faces,
            }],
            points: point_cells
                .iter()
                .enumerate()
                .map(|(ordinal, &cell)| Point {
                    ordinal,
                    name: format!("Point {ordinal}"),
                    cell,
                })
                .collect(),
            initial_elevation: None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Line {
    pub ordinal: usize,
    pub name: String,
    faces: Vec<LineFace>,
    units: Vec<Unit>,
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
    /// Station span over face length: the share of the face section the line crosses.
    fraction: f64,
    /// Station span, ft.
    span: f64,
}

/// Consecutive faces HEC-RAS reports as one: a face with the narrow faces that join it.
#[derive(Debug, Clone, PartialEq)]
struct Unit {
    faces: std::ops::Range<usize>,
    /// The widest member; the unit is dry while it is.
    parent: usize,
}

/// Groups the faces of a line, in line order, into units.
fn units(faces: &[LineFace]) -> Vec<Unit> {
    // `joined[k]`: faces k and k + 1 belong to one unit.
    let mut joined = vec![false; faces.len().saturating_sub(1)];
    for (k, face) in faces.iter().enumerate() {
        if face.fraction >= NARROW_FRACTION {
            continue;
        }
        let before = k.checked_sub(1).map(|j| faces[j].span);
        let after = faces.get(k + 1).map(|next| next.span);
        match (before, after) {
            (Some(before), after) if after.is_none_or(|after| before >= after) => {
                joined[k - 1] = true;
            }
            (_, Some(_)) => joined[k] = true,
            _ => {}
        }
    }
    let mut units = Vec::new();
    let mut start = 0;
    for end in 1..=faces.len() {
        if end < faces.len() && joined[end - 1] {
            continue;
        }
        let parent = (start..end).fold(start, |best, k| {
            if faces[k].span > faces[best].span {
                k
            } else {
                best
            }
        });
        units.push(Unit {
            faces: start..end,
            parent,
        });
        start = end;
    }
    units
}

/// The flow and section of one face of a line at a recorded state.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FaceState {
    /// Flow along the face normal, cfs.
    pub discharge: f64,
    pub stage: f64,
    /// The section at `stage`: area (ft2), top width (ft), hydraulic radius (ft), conveyance
    /// (cfs) and depth above the face's lowest point (ft).
    pub area: f64,
    pub width: f64,
    pub radius: f64,
    pub conveyance: f64,
    pub depth: f64,
}

impl FaceState {
    fn is_wet(&self) -> bool {
        self.radius > MINIMUM_FACE_RADIUS
    }

    pub fn new(area: &FlowArea, face: usize, discharge: f64, stage: f64) -> Self {
        let geometry = &area.mesh.faces[face];
        let (section, radius) = table_section(area, face, stage);
        let conveyance = if section.manning_n > 0.0 && radius > 0.0 {
            // The roughness carries the English scale, so Manning's constant is one here.
            section.area * crate::native_pow::pow(radius, 2.0 / 3.0) / section.manning_n
        } else {
            0.0
        };
        Self {
            discharge,
            stage,
            area: section.area,
            width: top_width(
                area.tables.face_area.curve(face),
                f64::from(geometry.length),
                stage,
            ),
            radius,
            conveyance,
            depth: (stage - f64::from(geometry.minimum_elevation)).max(0.0),
        }
    }
}

/// The top width of a face at `stage`: each table row carries the width of the interval above it
/// (the area slope; the face length above the last row), linear in elevation between the rows.
fn top_width(curve: &[[f32; 4]], length: f64, stage: f64) -> f64 {
    let Some(first) = curve.first() else {
        return 0.0;
    };
    if stage <= f64::from(first[0]) {
        return 0.0;
    }
    let upper = curve.partition_point(|row| f64::from(row[0]) < stage);
    if upper == curve.len() {
        return length;
    }
    let width = |row: usize| match (curve[row], curve.get(row + 1)) {
        (low, Some(next)) => {
            (f64::from(next[1]) - f64::from(low[1])) / (f64::from(next[0]) - f64::from(low[0]))
        }
        (_, None) => length,
    };
    let (low, high) = (f64::from(curve[upper - 1][0]), f64::from(curve[upper][0]));
    let fraction = (stage - low) / (high - low);
    let bottom = width(upper - 1);
    bottom + (width(upper) - bottom) * fraction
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
                // HEC-RAS 7.0.2 leaves a point outside every 2D area out of the output
                // (USGS Silver Creek p10: 19 of 21 points).
                if row[1].is_empty() && cell < 0.0 {
                    continue;
                }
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
                    units: Vec::new(),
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
        let span = (station_end - station_start).abs();
        let fraction = span / f64::from(face.length);
        if !fraction.is_finite() || fraction == 0.0 {
            return Err(format!(
                "reference line {:?}: invalid face stations",
                line.name
            ));
        }
        line.faces.push(LineFace {
            index: face_index,
            direction: orientation.signum(),
            fraction,
            span,
        });
    }
    for (area, mut line) in lines {
        if line.faces.is_empty() {
            return Err(format!(
                "reference line {:?} has no assigned faces",
                line.name
            ));
        }
        line.units = units(&line.faces);
        locations[area].lines.push(line);
    }
    Ok(())
}

impl Line {
    pub(crate) fn signed_faces(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.faces.iter().map(|f| (f.index, f.direction))
    }

    pub fn face_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.faces.iter().map(|face| face.index)
    }

    /// The series of the line at a recorded state. The starting row holds the starting stage and
    /// no flow or section.
    pub fn sample(
        &self,
        state: impl Fn(usize) -> FaceState,
        initial: bool,
        initial_elevation: Option<f64>,
        volume: f64,
    ) -> LineSample {
        let faces: Vec<FaceState> = self
            .faces
            .iter()
            .map(|face| {
                let mut state = state(face.index);
                state.discharge = if initial {
                    0.0
                } else {
                    face.direction * state.discharge
                };
                state
            })
            .collect();
        let (flow, surface) = flow_and_stage(&faces, initial, initial_elevation);
        let mut row = [0.0_f32; LINE_COLUMNS];
        let mut set = |column: LineColumn, value: f64| row[column as usize] = value as f32;
        set(LineColumn::Flow, flow);
        set(LineColumn::WaterSurface, surface);
        set(LineColumn::WaterSurfaceMax, surface);
        set(LineColumn::WaterSurfaceMin, surface);
        set(LineColumn::VolumeCumulative, volume);
        if initial {
            return row;
        }
        // A dry high bank cannot set the maximum, but a dry low face sets the minimum even while
        // a higher face carries water (HEC-RAS 7.0.2, diffusion wave and SWE-ELM).
        if let Some(highest) = faces
            .iter()
            .filter(|face| face.area > 0.0)
            .map(|face| face.stage)
            .reduce(f64::max)
        {
            set(LineColumn::WaterSurfaceMax, highest);
        }
        if let Some(lowest) = faces.iter().map(|face| face.stage).reduce(f64::min) {
            set(LineColumn::WaterSurfaceMin, lowest);
        }
        let mut depth = 0.0_f64;
        let (mut area, mut width, mut depth_area) = (0.0, 0.0, 0.0);
        let (mut transport, mut conveyance) = (0.0, 0.0);
        for (face, state) in self.faces.iter().zip(&faces) {
            if !state.is_wet() {
                continue;
            }
            depth = depth.max(state.depth);
            let share = face.fraction;
            area += state.area * share;
            width += state.width * share;
            depth_area += state.area * share * state.area / state.width;
            transport += state.discharge.abs() * share;
            conveyance += state.conveyance * share;
        }
        if area <= 0.0 {
            return row;
        }
        set(LineColumn::DepthMax, depth);
        set(LineColumn::Area, area);
        set(LineColumn::TopWidth, width);
        set(LineColumn::DepthHydraulic, depth_area / area);
        if conveyance > 0.0 {
            set(LineColumn::FrictionSlope, (transport / conveyance).powi(2));
        }
        if flow.abs() >= MINIMUM_LINE_FLOW {
            set(LineColumn::Velocity, flow / area);
        }
        let units = self.unit_states(&faces);
        let fastest = units.iter().fold(0.0_f64, |best, unit| {
            if unit.velocity.abs() > best.abs() {
                unit.velocity
            } else {
                best
            }
        });
        set(LineColumn::VelocityMax, fastest);
        if let Some(unit) = unit_face(&units) {
            set(LineColumn::VelocityUnit, units[unit].velocity);
            set(LineColumn::DepthUnit, units[unit].depth);
            // Native reports the first face of the unit after it.
            let next = self.units[unit + 1].faces.start;
            set(LineColumn::FaceUnit, self.faces[next].index as f64);
        }
        row
    }

    /// The velocity and hydraulic depth of every unit; zero while its widest face is dry.
    fn unit_states(&self, faces: &[FaceState]) -> Vec<UnitState> {
        self.units
            .iter()
            .map(|unit| {
                if !faces[unit.parent].is_wet() {
                    return UnitState::default();
                }
                let (mut discharge, mut area, mut width) = (0.0, 0.0, 0.0);
                for k in unit.faces.clone() {
                    let share = self.faces[k].fraction;
                    discharge += faces[k].discharge;
                    area += faces[k].area * share;
                    width += faces[k].width * share;
                }
                UnitState {
                    velocity: discharge / area,
                    depth: area / width,
                    wet: true,
                }
            })
            .collect()
    }

    /// The flow along the line, cfs, as [`Self::sample`] reports it.
    fn flow(&self, discharge: &[f64]) -> f64 {
        self.faces
            .iter()
            .map(|face| face.direction * discharge[face.index])
            .sum()
    }
}

/// The columns of one line at one output row, by [`LineColumn`].
pub(crate) type LineSample = [f32; LINE_COLUMNS];

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct UnitState {
    velocity: f64,
    depth: f64,
    wet: bool,
}

/// The unit HEC-RAS 7.0.2 reports as the unit face: the largest forward flow per width among the
/// wet units whose neighbours are wet, never the last one; without one, among those followed by a
/// wet unit. An every-step native (San Gabriel p03, three lines) gives it on 333 of 357 rows; the
/// others are films of 0.001 ft or less while the lines first wet.
fn unit_face(units: &[UnitState]) -> Option<usize> {
    let wet = |k: usize| units.get(k).is_some_and(|unit| unit.wet);
    let largest = |both: bool| {
        (0..units.len())
            .filter(|&k| wet(k) && wet(k + 1) && (!both || k == 0 || wet(k - 1)))
            .map(|k| (k, units[k].velocity * units[k].depth))
            .fold(None, |best: Option<(usize, f64)>, (k, value)| {
                if value > best.map_or(0.0, |(_, best)| best) {
                    Some((k, value))
                } else {
                    best
                }
            })
            .map(|(k, _)| k)
    };
    largest(true).or_else(|| largest(false))
}

/// The flow through the faces and their stage weighted by the flow magnitude. The lowest stage
/// stands in for the weighted one where the flow is negligible.
fn flow_and_stage(
    faces: &[FaceState],
    initial: bool,
    initial_elevation: Option<f64>,
) -> (f64, f64) {
    let (mut flow, mut weight, mut stage) = (0.0, 0.0, 0.0);
    let mut lowest = f64::INFINITY;
    for face in faces {
        let magnitude = face.discharge.abs();
        flow += face.discharge;
        lowest = lowest.min(face.stage);
        if magnitude > 0.0 {
            stage += magnitude * face.stage;
            weight += magnitude;
        }
    }
    let surface = if weight > MINIMUM_WEIGHTING_FLOW {
        stage / weight
    } else if initial && let Some(elevation) = initial_elevation {
        elevation
    } else {
        // At zero transport a dry high bank must not raise the section stage.
        lowest
    };
    (flow, surface)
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

/// The state the starting row reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Start {
    /// The authored initial elevation, or dry cells without one. HEC-RAS 7.0.2 reports it even
    /// where a warm-up changed the state (Kalamazoo p44: 5,046 points at their cells' minimum).
    Level(Option<f32>),
    /// The solver state: a start from a saved state or from initial-condition points, for which
    /// no native result was compared.
    State,
    /// The state the combined 1D-2D warm-up steps reached, with its flows and sections: after
    /// them HEC-RAS 7.0.2 reports the first row like every later one, and the volume counts the
    /// combined steps (Chippewa_2D p02 with four of them, diffusion wave and SWE-ELM).
    Stepped,
}

#[derive(Debug)]
pub(crate) struct Samples {
    lines: Vec<Series<LINE_COLUMNS>>,
    points: Vec<Series<3>>,
    /// The volume each line has passed since the start, ft3.
    volumes: Vec<f64>,
    /// The water surface each line and point reports on the starting row under [`Start::Level`].
    starting_lines: Vec<Option<f64>>,
    starting_points: Vec<Option<f64>>,
    /// The starting row is reported as a later one ([`Start::Stepped`]).
    stepped: bool,
}

impl Samples {
    /// The hydrograph output rows of line `line` recorded so far; column [`LineColumn::Flow`]
    /// holds its flow.
    pub fn line_hydrograph(&self, line: usize) -> &[LineSample] {
        &self.lines[line].hydrograph
    }

    #[cfg(all(test, any(feature = "gpu-amg", feature = "faer")))]
    pub(crate) fn line_base(&self, line: usize) -> &[LineSample] {
        &self.lines[line].base
    }

    #[cfg(all(test, feature = "gpu-amg"))]
    pub(crate) fn point_base(&self, point: usize) -> &[[f32; 3]] {
        &self.points[point].base
    }

    /// Book the flow of an accepted step of `seconds`; every step after the start is booked once.
    /// The volume takes the flow at the step's end over the whole step.
    pub fn advance(&mut self, locations: &Locations, discharge: &[f64], seconds: f64) {
        locations.accumulate_volumes(&mut self.volumes, discharge, seconds);
    }

    /// Add only the signed increments from a successful refinement. The
    /// output row still samples the final instantaneous discharge in `record`.
    pub(crate) fn accept_refined_volumes(&mut self, increments: &[f64]) {
        debug_assert_eq!(self.volumes.len(), increments.len());
        for (volume, increment) in self.volumes.iter_mut().zip(increments) {
            *volume += increment;
        }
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
    pub fn new(locations: &Locations, mesh: &Mesh, start: Start) -> Self {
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
        let elevation = match start {
            Start::Level(level) => Some(level.map_or(f64::NEG_INFINITY, f64::from)),
            Start::State | Start::Stepped => None,
        };
        Self {
            lines: locations.lines.iter().map(|_| Series::empty()).collect(),
            points: locations.points.iter().map(|_| Series::empty()).collect(),
            volumes: vec![0.0; locations.lines.len()],
            stepped: start == Start::Stepped,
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
        let initial = initial && !self.stepped;
        let stage = &engine.state().stage;
        for (((line, series), &starting), &volume) in locations
            .lines
            .iter()
            .zip(&mut self.lines)
            .zip(&self.starting_lines)
            .zip(&self.volumes)
        {
            let discharge = engine.output_discharge();
            let sample = line.sample(
                |face| FaceState::new(area, face, discharge[face], engine.reference_stage(face)),
                initial,
                starting,
                volume / SQUARE_FEET_PER_ACRE,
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
        mut row: AcceptedRow<'_, '_>,
        base: bool,
        hydrograph: bool,
    ) {
        row.initial &= !self.stepped;
        for (((line, series), &starting), &volume) in locations
            .lines
            .iter()
            .zip(&mut self.lines)
            .zip(&self.starting_lines)
            .zip(&self.volumes)
        {
            let sample = line.sample(
                |face| {
                    FaceState::new(
                        row.area,
                        face,
                        row.state.discharge[face],
                        row.forcing.output_face_stage_exact(face),
                    )
                },
                row.initial,
                starting,
                volume / SQUARE_FEET_PER_ACRE,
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

    /// Faces wholly across the line, one unit each.
    fn line(faces: &[(usize, f64)]) -> Line {
        spanning(
            &faces
                .iter()
                .map(|&(index, direction)| (index, direction, 1.0, 10.0))
                .collect::<Vec<_>>(),
        )
    }

    /// A line of (face, direction, fraction, span).
    fn spanning(faces: &[(usize, f64, f64, f64)]) -> Line {
        let faces: Vec<_> = faces
            .iter()
            .map(|&(index, direction, fraction, span)| LineFace {
                index,
                direction,
                fraction,
                span,
            })
            .collect();
        Line {
            ordinal: 0,
            name: "Line".into(),
            units: units(&faces),
            faces,
        }
    }

    fn dry(discharge: f64, stage: f64) -> FaceState {
        FaceState {
            discharge,
            stage,
            ..FaceState::default()
        }
    }

    /// A rectangular section 10 ft wide that carries `velocity` at `depth`.
    fn wet(velocity: f64, depth: f64) -> FaceState {
        let area = 10.0 * depth;
        FaceState {
            discharge: velocity * area,
            stage: 50.0 + depth,
            area,
            width: 10.0,
            radius: depth,
            conveyance: 4.0 * area,
            depth,
        }
    }

    fn at(row: &LineSample, column: LineColumn) -> f32 {
        row[column as usize]
    }

    fn flow_and_surface(row: LineSample) -> [f32; 2] {
        [
            at(&row, LineColumn::Flow),
            at(&row, LineColumn::WaterSurface),
        ]
    }

    #[test]
    fn a_single_face_keeps_its_stage_and_drawn_flow_sign() {
        let line = line(&[(0, -1.0)]);
        let sample = |discharge, initial, elevation| {
            flow_and_surface(line.sample(|_| dry(discharge, 78.0), initial, elevation, 0.0))
        };
        assert_eq!(sample(12.0, false, None), [-12.0, 78.0]);
        assert_eq!(sample(0.0, false, None), [0.0, 78.0]);
        assert_eq!(sample(12.0, true, Some(77.0)), [0.0, 77.0]);
    }

    #[test]
    fn the_first_row_holds_only_the_starting_stage() {
        let row = line(&[(0, 1.0)]).sample(|_| wet(2.0, 3.0), true, Some(60.0), 0.0);
        assert_eq!(row.len(), LINE_COLUMNS);
        for (column, &value) in row.iter().enumerate() {
            let stage = [
                LineColumn::WaterSurface,
                LineColumn::WaterSurfaceMax,
                LineColumn::WaterSurfaceMin,
            ]
            .map(|column| column as usize);
            let expected = if stage.contains(&column) { 60.0 } else { 0.0 };
            assert_eq!(value, expected, "column {column}");
        }
    }

    #[test]
    fn narrow_faces_join_the_wider_neighbour() {
        // San Gabriel p03, line FIS_BERRY_CR: faces 2 and 3, and 15 and 16, report one velocity
        // (HEC-RAS 7.0.2).
        let faces: Vec<_> = [
            (0.98, 114.7),
            (0.52, 7.2),
            (0.98, 92.0),
            (0.94, 55.6),
            (0.45, 24.5),
            (0.95, 49.0),
        ]
        .iter()
        .enumerate()
        .map(|(index, &(fraction, span))| (index, 1.0, fraction, span))
        .collect();
        let grouped: Vec<_> = spanning(&faces)
            .units
            .iter()
            .map(|unit| (unit.faces.clone(), unit.parent))
            .collect();
        assert_eq!(grouped, [(0..2, 0), (2..3, 2), (3..5, 3), (5..6, 5)]);
        // Alone, a narrow face stays its own unit.
        assert_eq!(spanning(&[(0, 1.0, 0.3, 5.0)]).units.len(), 1);
    }

    #[test]
    fn a_dry_low_face_sets_the_minimum_below_a_wet_section() {
        let line = line(&[(0, 1.0), (1, 1.0), (2, 1.0)]);
        let states = [dry(0.0, 40.0), wet(1.0, 2.0), dry(0.0, 90.0)];
        let sample = |initial| line.sample(|face| states[face], initial, Some(44.0), 0.0);
        assert_eq!(at(&sample(true), LineColumn::WaterSurfaceMin), 44.0);
        let row = sample(false);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMin), 40.0);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMax), 52.0);
        assert_eq!(at(&row, LineColumn::WaterSurface), 52.0);
    }

    #[test]
    fn the_line_minimum_is_the_native_one_over_dry_low_ground() {
        // Derived Chippewa_2D p02 on diffusion wave, line "Valley low" (28 faces) at 10 minutes:
        // three of its faces with their cells' stages and minimum elevations as HEC-RAS 7.0.2
        // stored them. It reports the dry face 508 as the minimum, 0.36 ft below the lowest
        // wet one.
        const NATIVE_MINIMUM: f32 = 679.857_24;
        let faces = [
            // Face 508: both cells dry at their minimum elevations.
            ([679.7224, 679.85724], [679.7224, 679.85724], 679.85724),
            // Face 529: the lowest one with water.
            ([680.21375, 679.7169], [680.16675, 679.71686], 680.16675),
            // Face 473: in the channel.
            ([681.1644, 681.2222], [671.7632, 671.96735], 672.59766),
        ];
        let states = faces.map(|(stage, invert, bed)| {
            let stage = crate::forcing::swe_interior_face_stage(stage, invert, bed);
            if stage > bed {
                FaceState {
                    stage,
                    ..wet(1.0, stage - bed)
                }
            } else {
                dry(0.0, stage)
            }
        });
        assert_eq!(states.map(|state| state.area > 0.0), [false, true, true]);
        let row =
            line(&[(0, 1.0), (1, 1.0), (2, 1.0)]).sample(|face| states[face], false, None, 0.0);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMin), NATIVE_MINIMUM);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMax), 681.2222);
    }

    #[test]
    fn section_series_weigh_the_crossed_share_of_every_wet_face() {
        let line = spanning(&[(0, 1.0, 0.5, 5.0), (1, 1.0, 1.0, 10.0), (2, 1.0, 1.0, 10.0)]);
        let states = [wet(1.0, 2.0), wet(3.0, 4.0), dry(0.0, 90.0)];
        let row = line.sample(|face| states[face], false, None, 7.0);
        // Areas 20 and 40 ft2, the first crossed over half its length.
        assert_eq!(at(&row, LineColumn::Flow), 140.0);
        assert_eq!(at(&row, LineColumn::Area), 50.0);
        assert_eq!(at(&row, LineColumn::Velocity), 2.8);
        assert_eq!(at(&row, LineColumn::TopWidth), 15.0);
        assert_eq!(at(&row, LineColumn::DepthHydraulic), 3.6);
        assert_eq!(at(&row, LineColumn::DepthMax), 4.0);
        // The dry bank at 90 ft is not a stage of the line.
        assert_eq!(at(&row, LineColumn::WaterSurfaceMax), 54.0);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMin), 52.0);
        assert_eq!(at(&row, LineColumn::VolumeCumulative), 7.0);
        // Flow and conveyance both take the crossed share: (10 + 120) / (40 + 160).
        assert_eq!(
            at(&row, LineColumn::FrictionSlope),
            (0.65_f64 * 0.65) as f32
        );
        // The narrow first face and its neighbour are one unit.
        assert_eq!(at(&row, LineColumn::VelocityMax), 2.8);
    }

    #[test]
    fn a_trickle_reports_no_velocity() {
        let line = line(&[(0, 1.0)]);
        let sample = |flow: f64| {
            let state = FaceState {
                discharge: flow,
                ..wet(0.0, 1.0)
            };
            at(
                &line.sample(|_| state, false, None, 0.0),
                LineColumn::Velocity,
            )
        };
        assert_eq!(sample(0.9e-4), 0.0);
        assert_eq!(sample(1.1e-4), 1.1e-5);
    }

    #[test]
    fn films_leave_the_section_and_a_trickle_does_not_weigh_the_stage() {
        let line = line(&[(0, 1.0), (1, 1.0)]);
        let film = FaceState {
            stage: 70.0,
            ..wet(0.01, 0.9e-4)
        };
        let states = [film, wet(0.0, 2.0)];
        let row = line.sample(|face| states[face], false, None, 0.0);
        assert_eq!(at(&row, LineColumn::Area), 20.0);
        assert_eq!(at(&row, LineColumn::TopWidth), 10.0);
        // The film's 9e-6 cfs is below the weighting flow, and its stage is still an extreme.
        assert_eq!(at(&row, LineColumn::WaterSurface), 52.0);
        assert_eq!(at(&row, LineColumn::WaterSurfaceMax), 70.0);
    }

    #[test]
    fn the_unit_face_lies_between_wet_units() {
        let line = line(&[(3, 1.0), (4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]);
        let report = |states: [FaceState; 5]| {
            let row = line.sample(|face| states[face - 3], false, None, 0.0);
            (
                at(&row, LineColumn::VelocityUnit),
                at(&row, LineColumn::FaceUnit),
            )
        };
        // The last unit carries the most and is never taken; the face id is the next unit's.
        let states = [
            wet(1.0, 1.0),
            wet(2.0, 1.0),
            wet(3.0, 1.0),
            wet(2.0, 1.0),
            wet(9.0, 1.0),
        ];
        assert_eq!(report(states), (3.0, 6.0));
        // A dry neighbour rules out units 1 and 3; without any candidate between wet units the
        // following unit alone has to be wet.
        let mut gap = states;
        gap[2] = dry(0.0, 50.0);
        assert_eq!(report(gap), (1.0, 4.0));
        gap[0] = dry(0.0, 50.0);
        assert_eq!(report(gap), (2.0, 7.0));
        // Reverse flow names no unit.
        assert_eq!(report([wet(-1.0, 1.0); 5]), (0.0, 0.0));
    }

    #[test]
    fn the_top_width_is_linear_between_the_interval_slopes() {
        // Chippewa_2D, reference line "One face": the first two table intervals.
        let curve = [
            [0.0, 0.0, 0.0, 0.07],
            [0.2, 18.0, 160.0, 0.07],
            [0.4, 54.0, 197.0, 0.07],
        ];
        let width = |stage| top_width(&curve, 198.0, stage);
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-4, "{a} {b}");
        assert_eq!(width(0.0), 0.0);
        close(width(1e-9), 90.0);
        close(width(0.1), 135.0);
        close(width(0.2), 180.0);
        close(width(0.3), 189.0);
        assert_eq!(width(0.5), 198.0);
    }

    #[test]
    fn the_volume_takes_the_end_flow_of_each_step() {
        let locations = Locations {
            lines: vec![line(&[(0, 1.0), (1, -1.0)])],
            points: Vec::new(),
            initial_elevation: None,
        };
        let mesh = Mesh::with_edge_vectors(Vec::new(), Vec::new(), Vec::new(), 0, Vec::new());
        let mut samples = Samples::new(&locations, &mesh, Start::State);
        samples.advance(&locations, &[30.0, 10.0], 60.0);
        samples.advance(&locations, &[5.0, 10.0], 30.0);
        assert_eq!(samples.volumes, [20.0 * 60.0 - 5.0 * 30.0]);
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
        let point = |cell| Point {
            ordinal: 0,
            name: "Point".into(),
            cell,
        };
        let locations = Locations {
            lines: vec![line(&[(0, 1.0), (1, 1.0)]), line(&[(1, 1.0)])],
            points: vec![point(0), point(2)],
            initial_elevation: None,
        };
        // Across the channel the line starts at the level; wholly above it, at the dry face
        // stage, which is the higher cell's minimum and not the face's.
        let samples = Samples::new(&locations, &mesh, Start::Level(Some(15.0)));
        assert_eq!(samples.starting_lines, [Some(15.0), Some(21.0)]);
        assert_eq!(samples.starting_points, [Some(15.0), Some(20.0)]);
        // Without an authored level every cell starts dry, whatever a warm-up left.
        let samples = Samples::new(&locations, &mesh, Start::Level(None));
        assert_eq!(samples.starting_lines, [Some(12.0), Some(21.0)]);
        assert_eq!(samples.starting_points, [Some(10.0), Some(20.0)]);
        let samples = Samples::new(&locations, &mesh, Start::State);
        assert_eq!(samples.starting_lines, [None; 2]);
        assert_eq!(samples.starting_points, [None; 2]);
    }

    #[test]
    fn reversing_one_face_changes_total_flow_without_cancelling_stage_weights() {
        let line = line(&[(0, 1.0), (1, -1.0)]);
        let sample = |flows: [f64; 2], stages: [f64; 2]| {
            flow_and_surface(line.sample(|face| dry(flows[face], stages[face]), false, None, 0.0))
        };
        assert_eq!(sample([10.0, 30.0], [20.0, 24.0]), [-20.0, 23.0]);
        assert_eq!(sample([0., 0.], [24., 20.]), [0., 20.]);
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
                cell_volume: std::sync::Arc::new(Tables::from_owned(Vec::new(), Vec::new())),
                face_area: std::sync::Arc::new(Tables::from_owned(Vec::new(), Vec::new())),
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
