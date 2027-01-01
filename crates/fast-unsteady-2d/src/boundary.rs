//! Boundary-condition lines from the pre-solve Event Conditions tree.

pub mod constants;

use crate::geometry::{Geometry, rows};
use crate::hydro::{InflowSeries, Transfer};
use crate::mesh::Mesh;
use fast_unsteady_bundle::{Bundle, hdf::Value};
use fast_unsteady_results::time::{Instant, parse_datetime};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const ROOT: &str = "Event Conditions/Unsteady/Boundary Conditions";
const LINES: &str = "Geometry/Boundary Condition Lines/Attributes";

/// Key of a boundary condition placed on an internal 2D boundary-condition line (one drawn
/// inside the area, with internal cells and faces but no perimeter faces). A flow hydrograph
/// there is read under its opt-in on the standalone diffusion-wave route ([`InternalLine`]);
/// every other form stays refused.
pub const INTERNAL_LINE_KEY: &str = "bc.2d_internal_line";

const INTERNAL_CELLS: &str = "Geometry/Boundary Condition Lines/Internal Cells";

/// Whether the geometry stores `line` of `area` as an internal boundary-condition line.
fn internal_line(bundle: &Bundle, area: &str, line: &str) -> Result<bool, String> {
    if !bundle.h5.exists(LINES)? {
        return Ok(false);
    }
    Ok(bundle
        .h5
        .compound_strings(LINES, &["Name", "SA-2D", "Type"])?
        .iter()
        .any(|row| row[0] == line && row[1] == area && row[2] == "Internal"))
}

/// The boundary conditions placed on internal lines, as `[group, area, line]` per dataset.
pub fn internal_conditions(bundle: &Bundle) -> Result<Vec<[String; 3]>, String> {
    if !bundle.h5.exists(ROOT)? {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let (groups, _) = bundle.h5.members(ROOT)?;
    for group in groups {
        let base = format!("{ROOT}/{group}");
        let (_, datasets) = bundle.h5.members(&base)?;
        for dataset in datasets {
            let path = format!("{base}/{dataset}");
            let attrs = bundle.h5.attrs(&path)?;
            if attrs.contains_key("Face Indexes") || bundle.leaves_out(&path) {
                continue;
            }
            if let (Some(area), Some(line)) = (
                text_attr(&attrs, "2D Flow Area"),
                text_attr(&attrs, "BC Line"),
            ) && internal_line(bundle, area, line)?
            {
                out.push([group.clone(), area.to_owned(), line.to_owned()]);
            }
        }
    }
    Ok(out)
}

/// Join assigned internal flow lines to their physical cells without sampling
/// the series. Repeated intervals in a cell are a single boundary for this test.
pub(crate) fn internal_flow_cells(
    bundle: &Bundle,
    conditions: &[[String; 3]],
    mut visit: impl FnMut(&str, usize, &str),
) -> Result<(), String> {
    let assigned: BTreeSet<_> = conditions
        .iter()
        .filter(|[group, _, _]| group == "Flow Hydrographs")
        .map(|[_, area, name]| (area, name))
        .collect();
    if assigned.is_empty() {
        return Ok(());
    }
    let h = &bundle.h5;
    let lines = h.compound_strings(LINES, &["Name", "SA-2D", "Type"])?;
    let ids = h.compound_number(INTERNAL_CELLS, "BC Line ID")?;
    let cells = h.compound_number(INTERNAL_CELLS, "Cell Index")?;
    for (id, cell) in ids.into_iter().zip(cells) {
        if id < 0.0 || id.fract() != 0.0 || cell < 0.0 || cell.fract() != 0.0 {
            continue; // The line reader diagnoses malformed intervals.
        }
        if let Some(line) = lines.get(id as usize)
            && line[2] == "Internal"
            && assigned.contains(&(&line[1], &line[0]))
        {
            visit(&line[1], cell as usize, &line[0]);
        }
    }
    Ok(())
}

#[derive(Debug)]
pub struct Hydrograph {
    origin_seconds: f64,
    times: Vec<f32>,
    values: Ordinates,
}

#[derive(Debug)]
enum Ordinates {
    Table(Vec<f32>),
    /// Flows other solves of a linked watershed hand over in memory ([`crate::hydro`]).
    Linked(Arc<InflowSeries>),
}

impl Ordinates {
    fn get(&self, row: usize) -> f32 {
        match self {
            Self::Table(values) => values[row],
            Self::Linked(series) => series.flow(row) as f32,
        }
    }
}

impl Hydrograph {
    /// The hydrograph other solves hand over, with the times its table in a plan HDF would have.
    pub(crate) fn linked(series: Arc<InflowSeries>, start: Instant) -> Result<Self, String> {
        Ok(Self {
            origin_seconds: (series.clock().start - start) as f64,
            times: series.hours()?,
            values: Ordinates::Linked(series),
        })
    }

    /// A hydrograph from hours and values, for tests.
    #[cfg(test)]
    pub(crate) fn from_points(times: Vec<f32>, values: Vec<f32>) -> Self {
        Self {
            origin_seconds: 0.0,
            times,
            values: Ordinates::Table(values),
        }
    }

    /// Whether the plan's table holds a negative value. Linked ordinates are not known before the
    /// solve; a line that refuses them must read its table.
    pub(crate) fn has_negative_ordinate(&self) -> bool {
        match &self.values {
            Ordinates::Table(values) => values.iter().any(|&value| value < 0.0),
            Ordinates::Linked(_) => false,
        }
    }

    /// Start the series `seconds` later: time zero then takes the ordinate of that time.
    fn advance(&mut self, seconds: f64) {
        self.origin_seconds -= seconds;
    }

    /// Calendar-aligned interpolation. The time is in seconds from simulation start.
    pub fn at(&self, seconds: f64) -> f64 {
        if let Ordinates::Linked(series) = &self.values
            && series.transfer() == Transfer::F64Native
        {
            return series.at(seconds - self.origin_seconds);
        }
        let time = ((seconds - self.origin_seconds) / 3600.0) as f32;
        let n = self.times.len();
        let hi = self.times.partition_point(|&t| t < time);
        if hi == 0 {
            return f64::from(self.values.get(0));
        }
        if hi == n {
            return f64::from(self.values.get(n - 1));
        }
        let lo = hi - 1;
        let (from, to) = (self.values.get(lo), self.values.get(hi));
        let value = to + (to - from) * (self.times[hi] - time) / (self.times[lo] - self.times[hi]);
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

/// One cell an internal boundary-condition line crosses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InternalCell {
    pub cell: usize,
    /// `(Station End - Station Start) / Length` of the line, in binary32 as stored.
    pub fraction: f32,
}

/// A flow hydrograph on an internal boundary-condition line ([`INTERNAL_LINE_KEY`]). The line
/// adds its flow to the cells it crosses as a volume source, each cell its part of the line's
/// length; it has no faces and does not close the mesh. HEC-RAS 7.0.2 (Silver Creek p10, 14
/// internal lines) reports each cell's flow as the line flow times that part, the line's stage
/// as the lowest water surface of its cells, and each cell's water surface in `Stage per Face`.
#[derive(Debug)]
pub struct InternalLine {
    pub name: String,
    pub series: Hydrograph,
    pub cells: Vec<InternalCell>,
}

impl InternalLine {
    /// Each cell's flow, ft³/s, at `seconds` under the warm-up `weight` (as a flow line).
    pub fn cell_flows(&self, seconds: f64, weight: Option<f32>) -> impl Iterator<Item = f32> + '_ {
        let flow = crate::forcing::sampled_flow(&self.series, seconds, 1.0, weight) as f32;
        self.cells.iter().map(move |cell| flow * cell.fraction)
    }

    /// The cells of `line` of `area` from `Internal Cells`, whose `BC Line ID` is the row of the
    /// line in the attributes table. A line can leave a cell and re-enter it. Keep each
    /// interval in file order for the output columns. Both solvers add its share to the cell.
    fn cells(
        bundle: &Bundle,
        mesh: &Mesh,
        area: &str,
        line: &str,
        path: &str,
    ) -> Result<Vec<InternalCell>, String> {
        let rows = bundle.h5.compound_strings(LINES, &["Name", "SA-2D"])?;
        let id = rows
            .iter()
            .position(|row| row[0] == line && row[1] == area)
            .ok_or_else(|| format!("{path}: no boundary-condition line {line:?}"))?;
        let length = bundle
            .h5
            .compound_f32(LINES, "Length")?
            .get(id)
            .copied()
            .filter(|length| length.is_finite() && *length > 0.0)
            .ok_or_else(|| format!("{path}: invalid length of line {line:?}"))?;
        let ids = bundle.h5.compound_number(INTERNAL_CELLS, "BC Line ID")?;
        let indexes = bundle.h5.compound_number(INTERNAL_CELLS, "Cell Index")?;
        let starts = bundle.h5.compound_f32(INTERNAL_CELLS, "Station Start")?;
        let ends = bundle.h5.compound_f32(INTERNAL_CELLS, "Station End")?;
        if [indexes.len(), starts.len(), ends.len()] != [ids.len(); 3] {
            return Err(format!("{INTERNAL_CELLS}: mismatched columns"));
        }
        let mut cells = Vec::new();
        let mut invalid = Vec::new();
        for row in (0..ids.len()).filter(|&row| ids[row] == id as f64) {
            let index = indexes[row];
            let fraction = (ends[row] - starts[row]) / length;
            if index < 0.0
                || index.fract() != 0.0
                || index as usize >= mesh.physical_cell_count
                || !(fraction > 0.0 && fraction <= 1.0)
            {
                invalid.push(format!("invalid row {row}"));
                continue;
            }
            cells.push(InternalCell {
                cell: index as usize,
                fraction,
            });
        }
        if !invalid.is_empty() {
            return Err(format!(
                "{INTERNAL_CELLS}: {} of line {line:?}",
                invalid.join(", ")
            ));
        }
        let covered: f32 = cells.iter().map(|cell| cell.fraction).sum();
        if cells.is_empty() || (covered - 1.0).abs() > 1e-4 {
            return Err(format!("its cells cover {covered} of its length"));
        }
        Ok(cells)
    }
}

/// Seed each cell on an initial-stage line up to the prescribed level, even
/// behind a raised perimeter face. Only propagation from those cells into the
/// mesh requires a submerged connecting face.
///
/// HEC-RAS 7.0.2 starts all 27 cells behind such a face on a 1.13M-cell estuary
/// plan at the coast stage, on diffusion wave and on SWE-ELM alike. Two of them
/// have no lower face to a seeded neighbour, so only this rule wets them.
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
            if water_surface > stage[cell] {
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

/// Start every hydrograph `seconds` later ([`Hydrograph::advance`]).
pub(crate) fn advance(
    boundaries: &mut [Vec<BoundaryLine>],
    internal: &mut [Vec<InternalLine>],
    seconds: f64,
) {
    for line in boundaries.iter_mut().flatten() {
        match &mut line.kind {
            BoundaryKind::Flow { series, .. } | BoundaryKind::Stage { series, .. } => {
                series.advance(seconds);
            }
            BoundaryKind::NormalDepth { .. } => {}
        }
    }
    for line in internal.iter_mut().flatten() {
        line.series.advance(seconds);
    }
}

pub fn read(bundle: &Bundle, geometry: &Geometry) -> Result<Vec<Vec<BoundaryLine>>, String> {
    read_with_reach(bundle, geometry, false, false, None)
}

/// The boundary lines of each area. With `internal`, a flow hydrograph on an internal line is
/// read into it (one list per area) instead of refused.
pub(crate) fn read_with_reach(
    bundle: &Bundle,
    geometry: &Geometry,
    coupled: bool,
    area_precipitation_loaded: bool,
    mut internal: Option<&mut Vec<Vec<InternalLine>>>,
) -> Result<Vec<Vec<BoundaryLine>>, String> {
    if let Some(lines) = internal.as_deref_mut() {
        lines.clear();
        lines.resize_with(geometry.areas.len(), Vec::new);
    }
    let start = parse_datetime(&bundle.summary.plan.simulation_start)?;
    let mut boundaries: Vec<Vec<BoundaryLine>> =
        geometry.areas.iter().map(|_| Vec::new()).collect();
    let mut assigned: Vec<BTreeSet<usize>> =
        geometry.areas.iter().map(|_| BTreeSet::new()).collect();

    let mut internal_errors = Vec::new();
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
            if bundle.leaves_out(&path) {
                continue;
            }
            let check_line = || {
                bundle.check_line_number(&path)?;
                if text_attr(&attrs, "Check TW Stage").is_some_and(|v| v != "False") {
                    return Err(format!("{path}: tailwater check enabled"));
                }
                Ok(())
            };
            let (Some(Value::Ints(ids)), Some(Value::Floats(fractions))) =
                (attrs.get("Face Indexes"), attrs.get("Face Fraction"))
            else {
                if internal_line(bundle, area_name, line_name)? {
                    // Keep checking the remaining lines even when this one cannot be read.
                    let mut read = || {
                        check_line()?;
                        let Some(lines) = internal
                            .as_deref_mut()
                            .filter(|_| group == "Flow Hydrographs")
                        else {
                            return Err(format!("{group} (no perimeter faces)"));
                        };
                        let series = read_hydrograph(bundle, &path, &attrs, start)?;
                        if series.has_negative_ordinate() {
                            return Err("a withdrawal is not implemented".to_owned());
                        }
                        let mesh = &geometry.areas[index].mesh;
                        lines[index].push(InternalLine {
                            name: line_name.to_owned(),
                            series,
                            cells: InternalLine::cells(bundle, mesh, area_name, line_name, &path)?,
                        });
                        Ok(())
                    };
                    if let Err(detail) = read() {
                        internal_errors.push(format!(
                            "internal line {line_name:?} of {area_name:?}: {detail}"
                        ));
                    }
                    continue;
                }
                return Err(format!("{path}: missing external face mapping"));
            };
            check_line()?;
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
                    series: match crate::hydro::inflow(area_name, line_name, &path) {
                        Some(linked) => Hydrograph::linked(linked, start)?,
                        None => read_hydrograph(bundle, &path, &attrs, start)?,
                    },
                    // Zero splits the flow equally (`forcing::distribute_flow`).
                    energy_slope: attrs
                        .get("EG Slope For Distributing Flow")
                        .and_then(Value::as_f64)
                        .filter(|slope| slope.is_finite() && *slope >= 0.0)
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
    if !internal_errors.is_empty() {
        return Err(format!(
            "{INTERNAL_LINE_KEY}: {}",
            internal_errors.join("; ")
        ));
    }
    constants::apply(&mut boundaries, internal)?;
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
        values: Ordinates::Table(data.iter().map(|r| r[1]).collect()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, OrientedFace};

    /// Cell 0 lies behind a boundary face at 5 ft and next to cell 1 across a face at 2 ft. A
    /// stage of 4 ft starts it, and the cell beyond, only with the whole line seeded.
    #[test]
    fn a_whole_line_start_seeds_cells_behind_high_faces() {
        let cell = |faces| Cell {
            center: [0.0; 2],
            minimum_elevation: 1.0,
            surface_area: 1.0,
            faces,
        };
        let face = |cells, minimum_elevation| Face {
            cells,
            points: [0, 1],
            unit_normal: [1.0, 0.0],
            length: 1.0,
            minimum_elevation,
        };
        let entry = |face, orientation| OrientedFace { face, orientation };
        let mesh = Mesh::with_edge_vectors(
            vec![cell(0..2), cell(2..3), cell(3..3)],
            vec![face([0, 2], 5.0), face([0, 1], 2.0)],
            vec![[0.0, 0.0], [0.0, 1.0]],
            2,
            vec![entry(0, 1), entry(1, 1), entry(1, -1)],
        );
        let line = |stage: f32| BoundaryLine {
            name: "Coast".into(),
            kind: BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, 24.0], vec![stage, stage]),
                use_initial_stage: true,
            },
            faces: vec![BoundaryFace {
                index: 0,
                fraction: 1.0,
            }],
        };
        // The boundary face stands at 5 ft: the line wets its cell below that face as well.
        assert_eq!(initial_stage(&mesh, &[line(4.0)]), [4.0, 4.0]);
        assert_eq!(initial_stage(&mesh, &[line(6.0)]), [6.0, 6.0]);
        // Below the bed it wets nothing.
        assert_eq!(initial_stage(&mesh, &[line(0.5)]), [1.0, 1.0]);
    }

    /// Silver Creek p10's Subbasin-19 crosses two cells; each takes the line flow times its part
    /// of the line's length, in binary32, ramped by the warm-up weight as a flow line is.
    #[test]
    fn an_internal_line_splits_its_flow_by_length() {
        let length = 41.95901_f32;
        let parts = [18.886625_f32 / length, (41.95901_f32 - 18.886625) / length];
        let line = InternalLine {
            name: "Subbasin-19".into(),
            series: Hydrograph::from_points(vec![0.0, 24.0], vec![5.0, 5.0]),
            cells: vec![
                InternalCell {
                    cell: 11467,
                    fraction: parts[0],
                },
                InternalCell {
                    cell: 11466,
                    fraction: parts[1],
                },
            ],
        };
        let flows: Vec<f32> = line.cell_flows(1800.0, None).collect();
        assert_eq!(flows, [5.0 * parts[0], 5.0 * parts[1]]);
        let ramped: Vec<f32> = line.cell_flows(0.0, Some(0.25)).collect();
        assert_eq!(ramped, [1.25 * parts[0], 1.25 * parts[1]]);
    }
}
