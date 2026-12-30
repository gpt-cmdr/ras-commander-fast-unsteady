//! Geometry and precomputed hydraulic curves for same-area SA/2D bridges (routing type 32).
//!
//! The geometry footprint and approach samples are separate from the centerline
//! face sequence. The route precheck refuses each bridge under [`KEY`]; with that opt-in a
//! fixed-step 2D-only diffusion-wave or SWE-ELM area applies rating-curve drag on the bridge
//! faces ([`DwBridges`]) and writes the `2D Bridges` output. See `docs/2d-bridges.md`.

use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_fd1d::structure_rating::{RatingFamily, read_families};
use fast_unsteady_results::twod::{BridgeSample, BridgeSeries};
use std::collections::BTreeSet;

const ROOT: &str = "Geometry/Structures";
const ATTRIBUTES: &str = "Geometry/Structures/Attributes";
const AREAS: &str = "Geometry/2D Flow Areas/Attributes";

/// Refusal and opt-in key of mode-32 SA/2D bridges inside one 2D flow area.
pub const KEY: &str = "geometry.2d_bridges";

/// The `Mode` of a routing-type-32 SA/2D bridge in `Geometry/Structures/Attributes`.
pub const MODE: &str = "Bridge Opening";

/// One refusal detail per mode-32 bridge, in structure-table order. The bridge form itself is
/// validated when the opted-in model is read.
pub fn refusal_details(bundle: &Bundle) -> Result<Vec<String>, String> {
    let h = &bundle.h5;
    if !h.exists(ATTRIBUTES)? {
        return Ok(Vec::new());
    }
    let rows = h.compound_strings(ATTRIBUTES, &["Type", "Mode", "US SA/2D", "Connection"])?;
    Ok(rows
        .into_iter()
        .filter(|row| row[0] == "Connection" && row[1] == MODE)
        .map(|row| {
            format!(
                "{} (2D bridge in {}): rating-curve bridge hydraulics require \
                 --allow-unqualified-feature {KEY}",
                row[3], row[2]
            )
        })
        .collect())
}

/// One stage sample interval along an outside bridge cross section.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleCell {
    pub cell: usize,
    pub station: [f32; 2],
}

/// One cell that intersects the bridge deck.
#[derive(Debug, Clone, PartialEq)]
pub struct DeckCell {
    pub cell: usize,
    pub low_chord: f32,
    pub high_chord: f32,
}

/// One edge face and its directed endpoint indices.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeFace {
    pub face: usize,
    pub points: [usize; 2],
}

/// Ordered centerline segment, oriented from headwater to tailwater across the face.
#[derive(Debug, Clone, PartialEq)]
pub struct CenterlineFace {
    pub face: usize,
    pub points: [usize; 2],
    pub headwater_cell: usize,
    pub tailwater_cell: usize,
}

/// The footprint and curves of one in-mesh bridge, ordered as stored by the preprocessor.
#[derive(Debug, Clone, PartialEq)]
pub struct Bridge {
    pub name: String,
    pub structure: usize,
    pub area: usize,
    pub node_pointer: i64,
    pub upstream: Vec<SampleCell>,
    pub downstream: Vec<SampleCell>,
    pub deck: Vec<DeckCell>,
    pub centerline: Vec<CenterlineFace>,
    pub faces: Vec<usize>,
    pub upstream_edges: Vec<EdgeFace>,
    pub downstream_edges: Vec<EdgeFace>,
    pub rating: RatingFamily,
}

struct BridgeRow {
    id: usize,
    mesh: usize,
    name: String,
    area_name: String,
    node: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct Controller {
    drag: f64,
    error: f64,
    rate: f64,
}

impl Default for Controller {
    fn default() -> Self {
        Self {
            drag: 1.0,
            error: 0.0,
            rate: 0.0,
        }
    }
}

/// Gains of the drag controller: proportional (on the error rate), integral (on the error),
/// derivative (on the change of the rate), the rate smoothing and the weight of the new error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Gains {
    pub proportional: f64,
    pub integral: f64,
    pub derivative: f64,
    pub smoothing: f64,
    pub blend: f64,
}

impl Gains {
    /// The diffusion-wave gains: 5, 0.1 and 5, rate smoothing 0.1, error blend 0.5.
    pub const DIFFUSION_WAVE: Self = Self {
        proportional: 5.0,
        integral: 0.1,
        derivative: 5.0,
        smoothing: 0.1,
        blend: 0.5,
    };

    /// `FAST_UNSTEADY_BRIDGE_PID=kp:ki:kd:smoothing:blend` (qualification knob, unset by
    /// default; `,` also separates) replaces the gains; any other value keeps `default` and
    /// says so.
    fn from_env(default: Self) -> Self {
        let Ok(text) = std::env::var("FAST_UNSTEADY_BRIDGE_PID") else {
            return default;
        };
        let values: Vec<f64> = text
            .split([',', ':'])
            .filter_map(|v| v.trim().parse().ok())
            .filter(|v: &f64| v.is_finite())
            .collect();
        match values[..] {
            [proportional, integral, derivative, smoothing, blend] => Self {
                proportional,
                integral,
                derivative,
                smoothing,
                blend,
            },
            _ => {
                eprintln!("fast-unsteady: FAST_UNSTEADY_BRIDGE_PID={text:?} ignored (5 numbers)");
                default
            }
        }
    }
}

impl Controller {
    #[cfg(test)]
    fn advance(&mut self, discharge: f32, error: f64, seconds: f64) {
        self.advance_with(Gains::DIFFUSION_WAVE, discharge, error, seconds);
    }

    fn advance_with(&mut self, gains: Gains, discharge: f32, error: f64, seconds: f64) {
        let error = (1.0 - gains.blend) * self.error + gains.blend * error;
        let rate = ((error - self.error) / seconds) * gains.smoothing
            + (1.0 - gains.smoothing) * self.rate;
        let proportional = gains.proportional * rate;
        let derivative = ((rate - self.rate) * gains.derivative) / seconds;
        let drag = self.drag + ((proportional + gains.integral * error) + derivative) * seconds;
        *self = if drag < 1.0 || discharge.abs() < 1e-6_f32 {
            Self::default()
        } else {
            Self { drag, error, rate }
        };
    }
}

/// The headwater the drag controller aims at: the largest of the free-flow headwater, the
/// tailwater and the in-range submerged headwater. With `direct` (opt-in, assumption) it is the
/// rating lookup's value as it is.
fn rated_headwater(rating: &RatingFamily, flow: f32, tailwater: f32, lookup: Lookup) -> f32 {
    let direct = || rating.direct_headwater(flow, tailwater);
    let rated = rating.free_headwater(flow).0.max(tailwater);
    match lookup {
        Lookup::Direct => direct(),
        Lookup::MaxDirect => rated.max(direct()),
        Lookup::Max => rating
            .submerged_headwater(flow, tailwater)
            .map_or(rated, |submerged| rated.max(submerged.elevation)),
    }
}

/// How the controller's rated headwater is formed from the family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lookup {
    /// The largest of the free-flow headwater, the tailwater and the in-range submerged one.
    Max,
    /// The lookup's value as it is (opt-in, assumption).
    Direct,
    /// The largest of the free-flow headwater, the tailwater and the lookup's value, which
    /// extrapolates the outer curve pairs outside the tailwater range.
    MaxDirect,
}

impl Lookup {
    /// `FAST_UNSTEADY_BRIDGE_LOOKUP=max|direct|max-direct` (qualification knob) replaces
    /// `default`; any other value keeps it and says so.
    fn from_env(default: Self) -> Self {
        match std::env::var("FAST_UNSTEADY_BRIDGE_LOOKUP").as_deref() {
            Err(_) => default,
            Ok("max") => Self::Max,
            Ok("direct") => Self::Direct,
            Ok("max-direct") => Self::MaxDirect,
            Ok(other) => {
                eprintln!("fast-unsteady: FAST_UNSTEADY_BRIDGE_LOOKUP={other:?} ignored");
                default
            }
        }
    }
}

/// One independently initialized bridge set for a DW run.
pub(crate) struct DwBridges<'a> {
    bridges: &'a [Bridge],
    controllers: Vec<Controller>,
    drag: Vec<(usize, f64)>,
    lookup: Lookup,
    gains: Gains,
}

impl<'a> DwBridges<'a> {
    pub(crate) fn validate(area: &FlowArea, bridges: &[Bridge]) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for bridge in bridges {
            if bridge.area != 0 || bridge.upstream.is_empty() || bridge.downstream.is_empty() {
                return Err(format!(
                    "{}: expected two nonempty bridge approach sections",
                    bridge.name
                ));
            }
            for &face in &bridge.faces {
                if area.mesh.boundary_cell(face).is_some() || !seen.insert(face) {
                    return Err(format!(
                        "{}: bridge face {face} must be a unique interior face",
                        bridge.name
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn new(bridges: &'a [Bridge]) -> Self {
        Self {
            lookup: Lookup::from_env(Lookup::Direct),
            gains: Gains::from_env(Gains::DIFFUSION_WAVE),
            bridges,
            controllers: bridges.iter().map(|_| Controller::default()).collect(),
            drag: Vec::with_capacity(bridges.iter().map(|bridge| bridge.faces.len()).sum()),
        }
    }

    pub(crate) fn advance(
        &mut self,
        area: &FlowArea,
        stages: &[f64],
        discharges: &[f64],
        seconds: f64,
    ) -> &[(usize, f64)] {
        self.drag.clear();
        for (bridge, state) in self.bridges.iter().zip(&mut self.controllers) {
            let Measured {
                flow: q,
                headwater,
                tailwater,
            } = measure(area, bridge, stages, discharges);
            // Below the free-flow curve's zero-flow stage the controller stays reset (on the
            // 7.0.2 p05 bridge fixture no native row has a live controller there).
            let below_curve = bridge
                .rating
                .free_flow()
                .first()
                .is_some_and(|point| headwater < point.headwater);
            if below_curve {
                *state = Controller::default();
            } else {
                let rated = rated_headwater(&bridge.rating, q.abs(), tailwater, self.lookup);
                let error = f64::from(rated) - f64::from(headwater);
                state.advance_with(self.gains, q, error, seconds);
            }
            if state.drag > 1.0 {
                let roughness_factor = state.drag.sqrt();
                self.drag
                    .extend(bridge.faces.iter().map(|&face| (face, roughness_factor)));
            }
        }
        &self.drag
    }

    /// The controllers' memory, for a step that may be redone.
    pub(crate) fn controllers(&self) -> Vec<Controller> {
        self.controllers.clone()
    }

    pub(crate) fn set_controllers(&mut self, controllers: Vec<Controller>) {
        self.controllers = controllers;
    }

    /// Empty output series, one per bridge, named as native names its output groups.
    pub(crate) fn output_series(&self, area: &FlowArea) -> Vec<BridgeSeries> {
        let ids = |cells: &[SampleCell]| cells.iter().map(|s| s.cell as i32).collect();
        self.bridges
            .iter()
            .map(|bridge| BridgeSeries {
                area: area.name.clone(),
                connection: bridge.name.clone(),
                headwater_cells: ids(&bridge.upstream),
                tailwater_cells: ids(&bridge.downstream),
                faces: bridge.centerline.iter().map(|s| s.face as i32).collect(),
                ..Default::default()
            })
            .collect()
    }

    /// One saved row per bridge: the sampling-cell water surfaces, the measured flow and
    /// stages of the current state, and the controller's drag factor and filtered error.
    pub(crate) fn samples(
        &self,
        area: &FlowArea,
        stages: &[f64],
        discharges: &[f64],
    ) -> Vec<BridgeSample> {
        let cells = |section: &[SampleCell]| -> Vec<f32> {
            section.iter().map(|s| stages[s.cell] as f32).collect()
        };
        self.bridges
            .iter()
            .zip(&self.controllers)
            .map(|(bridge, state)| {
                let Measured {
                    flow,
                    headwater,
                    tailwater,
                } = measure(area, bridge, stages, discharges);
                // Native reports no head loss at a near-zero flow (SWE-ELM swebr row 279:
                // 1.5e-9 cfs, head loss 0).
                let head_loss = if flow.abs() < 1e-6 {
                    0.0
                } else {
                    headwater - tailwater
                };
                BridgeSample {
                    upstream: cells(&bridge.upstream),
                    downstream: cells(&bridge.downstream),
                    variables: [
                        flow,
                        headwater,
                        tailwater,
                        head_loss,
                        state.drag as f32,
                        state.error as f32,
                    ],
                }
            })
            .collect()
    }
}

struct Measured {
    flow: f32,
    headwater: f32,
    tailwater: f32,
}

/// Bridge flow (positive from headwater to tailwater across the centerline) and the higher and
/// lower of the two approach-section stages.
fn measure(area: &FlowArea, bridge: &Bridge, stages: &[f64], discharges: &[f64]) -> Measured {
    let flow = bridge.centerline.iter().fold(0.0, |sum, segment| {
        let flow = discharges[segment.face];
        let [first, _] = area.mesh.faces[segment.face].cells;
        if first == segment.headwater_cell {
            sum + flow
        } else {
            sum - flow
        }
    }) as f32;
    let upstream = approach_stage(area, &bridge.upstream, stages);
    let downstream = approach_stage(area, &bridge.downstream, stages);
    Measured {
        flow,
        headwater: upstream.max(downstream),
        tailwater: upstream.min(downstream),
    }
}

fn approach_stage(area: &FlowArea, section: &[SampleCell], stages: &[f64]) -> f32 {
    let mut minimum = f64::INFINITY;
    let mut weighted = 0.0;
    let mut total = 0.0;
    for sample in section {
        let cell = sample.cell;
        let stage = stages[cell];
        let (volume, _) = cell_storage(
            area.tables.cell_volume.curve(cell),
            f64::from(area.mesh.cells[cell].surface_area),
            stage,
        );
        let weight = f64::from(sample.station[1] - sample.station[0]) * volume;
        weighted += weight * stage;
        total += weight;
        minimum = minimum.min(stage);
    }
    (if total < 1e-6 {
        minimum
    } else {
        weighted / total
    }) as f32
}

impl Bridge {
    /// Read the native rating-curve form, in structure-table order.
    pub fn read_all(bundle: &Bundle) -> Result<Vec<Self>, String> {
        let h = &bundle.h5;
        if !h.exists(ATTRIBUTES)? {
            return Ok(Vec::new());
        }
        let columns = [
            "Type",
            "Mode",
            "US Type",
            "US SA/2D",
            "DS Type",
            "DS SA/2D",
            "Connection",
        ];
        let fields = h.compound_strings(ATTRIBUTES, &columns)?;
        let selected: Vec<_> = fields
            .into_iter()
            .enumerate()
            .filter(|(_, row)| row[0] == "Connection" && row[1] == MODE)
            .collect();
        if selected.is_empty() {
            return Ok(Vec::new());
        }

        let areas = h.compound_strings(AREAS, &["Name"])?;
        let cell_counts = h.compound_number(AREAS, "Cell Count")?;
        let nodes = h.compound_number(ATTRIBUTES, "SNN ID")?;
        let mut rows = Vec::with_capacity(selected.len());
        for (id, fields) in selected {
            let [_, _, us_type, area_name, ds_type, ds_area, name]: [String; 7] = fields
                .try_into()
                .map_err(|_| "incomplete bridge attribute row")?;
            if us_type != "2D" || ds_type != "2D" || area_name != ds_area {
                return Err(format!(
                    "{name}: rating-curve bridge must be internal to one mesh"
                ));
            }
            let mesh = areas
                .iter()
                .position(|area| area[0] == area_name)
                .ok_or_else(|| format!("{name}: missing 2D area {area_name:?}"))?;
            let node = nodes[id] as i64;
            if node <= 0 || node as f64 != nodes[id] {
                return Err(format!("{name}: invalid SNN ID {}", nodes[id]));
            }
            rows.push(BridgeRow {
                id,
                mesh,
                name,
                area_name,
                node,
            });
        }

        let mut families = read_families(bundle).map_err(|e| e.detail)?;
        let sidecar = &bundle.summary.execution_sidecar.path;
        let text = std::fs::read(sidecar).map_err(|e| format!("{}: {e}", sidecar.display()))?;
        let text = String::from_utf8_lossy(&text);
        rows.into_iter()
            .map(|row| {
                let path = format!("{ROOT}/Property Tables/{}, {}", row.area_name, row.name);
                let attributes = h.attrs(&path)?;
                let number = attributes.get("IB Curve Number").and_then(|v| v.as_i64());
                if attributes.get("SSN ID").and_then(|v| v.as_i64()) != Some(row.node) {
                    return Err(format!(
                        "{path}: SSN ID does not match bridge schematic node"
                    ));
                }
                let rating = number
                    .and_then(|key| families.remove(&key))
                    .ok_or_else(|| format!("{path}: missing or shared IB Curve Number"))?;
                let mesh_path = format!("Geometry/2D Flow Areas/{}", row.area_name);
                let faces = row_count(h, &format!("{mesh_path}/Faces FacePoint Indexes"))?;
                let points = row_count(h, &format!("{mesh_path}/FacePoints Coordinate"))?;
                let cells = index(cell_counts[row.mesh], usize::MAX)
                    .ok_or_else(|| format!("{}: invalid physical cell count", row.name))?;
                let (upstream, downstream) = (
                    read_samples(h, &row, "2DBR US Cells", cells)?,
                    read_samples(h, &row, "2DBR DS Cells", cells)?,
                );
                let deck = read_deck(h, &row, cells)?;
                let footprint = read_members(h, &row, "2DBR Faces", "Face Index", faces)?;
                let upstream_edges = read_edges(h, &row, "2DBR BU Faces", faces, points)?;
                let downstream_edges = read_edges(h, &row, "2DBR BD Faces", faces, points)?;
                let centerline = read_centerline(&text, &row, cells, points, &footprint)?;
                validate_centerline(h, &mesh_path, &row, &centerline)?;
                Ok(Self {
                    name: row.name,
                    structure: row.id,
                    area: row.mesh,
                    node_pointer: row.node,
                    upstream,
                    downstream,
                    deck,
                    centerline,
                    faces: footprint.into_iter().map(|(_, face)| face).collect(),
                    upstream_edges,
                    downstream_edges,
                    rating,
                })
            })
            .collect()
    }
}

fn validate_centerline(
    h: &H5,
    mesh: &str,
    row: &BridgeRow,
    centerline: &[CenterlineFace],
) -> Result<(), String> {
    for (dataset, column) in [
        (
            "Faces FacePoint Indexes",
            CenterlineFace::face_points as fn(&CenterlineFace) -> [usize; 2],
        ),
        ("Faces Cell Indexes", CenterlineFace::cells),
    ] {
        let (shape, values) = h.i32_array(&format!("{mesh}/{dataset}"))?;
        if shape.len() != 2 || shape[1] != 2 {
            return Err(format!("{mesh}/{dataset}: expected index pairs"));
        }
        let pairs = values.as_chunks::<2>().0;
        for face in centerline {
            let [first, second] = column(face);
            let expected = pairs.get(face.face);
            let matches = expected.is_some_and(|[a, b]| {
                let first = i32::try_from(first).ok();
                let second = i32::try_from(second).ok();
                (first == Some(*a) && second == Some(*b))
                    || (first == Some(*b) && second == Some(*a))
            });
            if !matches {
                return Err(format!(
                    "{}: face {} does not match {dataset}",
                    row.name, face.face
                ));
            }
        }
    }
    Ok(())
}

impl CenterlineFace {
    fn face_points(&self) -> [usize; 2] {
        self.points
    }

    fn cells(&self) -> [usize; 2] {
        [self.headwater_cell, self.tailwater_cell]
    }
}

fn row_count(h: &H5, path: &str) -> Result<usize, String> {
    h.shape(path)?
        .and_then(|shape| shape.first().copied())
        .and_then(|count| usize::try_from(count).ok())
        .filter(|&count| count > 0)
        .ok_or_else(|| format!("{path}: missing or empty mesh array"))
}

fn index(value: f64, upper: usize) -> Option<usize> {
    let integer = value as usize;
    (value >= 0.0 && integer < upper && integer as f64 == value).then_some(integer)
}

fn read_members(
    h: &H5,
    row: &BridgeRow,
    table: &str,
    column: &str,
    upper: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let path = format!("{ROOT}/{table}");
    let ids = h.compound_number(&path, "Structure ID")?;
    let meshes = h.compound_number(&path, "Mesh ID")?;
    let values = h.compound_number(&path, column)?;
    let members = ids
        .into_iter()
        .enumerate()
        .filter(|&(_, id)| id == row.id as f64)
        .map(|(i, _)| {
            index(values[i], upper)
                .filter(|_| meshes[i] == row.mesh as f64)
                .map(|v| (i, v))
                .ok_or_else(|| format!("{}: invalid {column} or Mesh ID in {table}", row.name))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if members.is_empty() {
        return Err(format!("{}: no rows in {table}", row.name));
    }
    Ok(members)
}

fn read_samples(
    h: &H5,
    row: &BridgeRow,
    table: &str,
    cells: usize,
) -> Result<Vec<SampleCell>, String> {
    let path = format!("{ROOT}/{table}");
    let start = h.compound_f32(&path, "Station Start")?;
    let end = h.compound_f32(&path, "Station End")?;
    read_members(h, row, table, "Cell Index", cells)?
        .into_iter()
        .map(|(i, cell)| {
            let station = [start[i], end[i]];
            if !station.iter().all(|value| value.is_finite()) || station[0] > station[1] {
                return Err(format!("{}: invalid station interval in {table}", row.name));
            }
            Ok(SampleCell { cell, station })
        })
        .collect()
}

fn read_deck(h: &H5, row: &BridgeRow, cells: usize) -> Result<Vec<DeckCell>, String> {
    let table = "2DBR Cells";
    let path = format!("{ROOT}/{table}");
    let low = h.compound_f32(&path, "Low Chord")?;
    let high = h.compound_f32(&path, "High Chord")?;
    read_members(h, row, table, "Cell Index", cells)?
        .into_iter()
        .map(|(i, cell)| {
            let (low_chord, high_chord) = (low[i], high[i]);
            if !low_chord.is_finite() || !high_chord.is_finite() || low_chord > high_chord {
                return Err(format!(
                    "{}: invalid chord elevations for cell {cell}",
                    row.name
                ));
            }
            Ok(DeckCell {
                cell,
                low_chord,
                high_chord,
            })
        })
        .collect()
}

fn read_edges(
    h: &H5,
    row: &BridgeRow,
    table: &str,
    faces: usize,
    points: usize,
) -> Result<Vec<EdgeFace>, String> {
    let path = format!("{ROOT}/{table}");
    let start = h.compound_number(&path, "FP Start Index")?;
    let end = h.compound_number(&path, "FP End Index")?;
    read_members(h, row, table, "Face Index", faces)?
        .into_iter()
        .map(|(i, face)| {
            let a = index(start[i], points);
            let b = index(end[i], points);
            match (a, b) {
                (Some(a), Some(b)) if a != b => Ok(EdgeFace {
                    face,
                    points: [a, b],
                }),
                _ => Err(format!(
                    "{}: invalid face points for {table} face {face}",
                    row.name
                )),
            }
        })
        .collect()
}

fn read_centerline(
    sidecar: &str,
    row: &BridgeRow,
    cells: usize,
    points: usize,
    footprint: &[(usize, usize)],
) -> Result<Vec<CenterlineFace>, String> {
    let header = |line: &str| {
        line.starts_with("Conn  32") && line.get(64..).is_some_and(|name| name.trim() == row.name)
    };
    let mut lines = sidecar.lines();
    let valid_header = lines.find(|line| header(line)).is_some()
        && lines.next().and_then(|line| line.trim().parse().ok()) == Some(row.mesh + 1)
        && lines.next() == Some("Mesh Connectivity - Faces, FacePoints, Cells US, Cells DS");
    let invalid = || {
        format!(
            "{}: invalid mode-32 centerline in execution sidecar",
            row.name
        )
    };
    if !valid_header {
        return Err(invalid());
    }

    let read = |lines: &mut std::str::Lines<'_>, max_count: usize| -> Option<Vec<usize>> {
        let count = lines.next()?.trim().parse::<usize>().ok()?;
        if count == 0 || count > max_count {
            return None;
        }
        let mut values = Vec::with_capacity(count);
        while values.len() < count {
            for field in lines.next()?.as_bytes().chunks(8) {
                let value = std::str::from_utf8(field).ok()?.trim();
                if !value.is_empty() {
                    values.push(value.parse::<usize>().ok()?);
                }
            }
        }
        (values.len() == count).then_some(values)
    };
    let faces = read(&mut lines, footprint.len()).ok_or_else(invalid)?;
    let face_points = read(&mut lines, faces.len() + 1).ok_or_else(invalid)?;
    let hw = read(&mut lines, faces.len()).ok_or_else(invalid)?;
    let tw = read(&mut lines, faces.len()).ok_or_else(invalid)?;
    if face_points.len() != faces.len() + 1 || hw.len() != faces.len() || tw.len() != faces.len() {
        return Err(invalid());
    }
    faces
        .iter()
        .enumerate()
        .map(|(i, &face)| {
            let [a, b] = [face_points[i], face_points[i + 1]];
            let [headwater_cell, tailwater_cell] = [hw[i], tw[i]];
            if a == b
                || a >= points
                || b >= points
                || headwater_cell == tailwater_cell
                || headwater_cell >= cells
                || tailwater_cell >= cells
                || !footprint.iter().any(|&(_, candidate)| candidate == face)
            {
                return Err(invalid());
            }
            Ok(CenterlineFace {
                face,
                points: [a, b],
                headwater_cell,
                tailwater_cell,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dw_controller_retains_drag_and_resets_at_zero_flow() {
        let mut state = Controller::default();
        state.advance(10.0, 2.0, 5.0);
        assert!((state.drag - 2.1).abs() < 1e-12);
        state.advance(10.0, 2.0, 5.0);
        assert!(state.drag > 2.1);
        state.advance(0.0, 2.0, 5.0);
        assert_eq!((state.drag, state.error, state.rate), (1.0, 0.0, 0.0));
        state.advance(10.0, -2.0, 5.0);
        assert_eq!((state.drag, state.error, state.rate), (1.0, 0.0, 0.0));
    }

    #[test]
    fn controller_gains_scale_each_term() {
        let mut dw = Controller::default();
        dw.advance_with(Gains::DIFFUSION_WAVE, 10.0, 2.0, 5.0);
        let mut legacy = Controller::default();
        legacy.advance(10.0, 2.0, 5.0);
        assert_eq!(dw.drag, legacy.drag);
        // Integral only: drag = 1 + ki * (blend * error) * dt.
        let integral = Gains {
            proportional: 0.0,
            integral: 0.2,
            derivative: 0.0,
            smoothing: 0.1,
            blend: 0.5,
        };
        let mut state = Controller::default();
        state.advance_with(integral, 10.0, 2.0, 5.0);
        assert!((state.drag - 2.0).abs() < 1e-12);
    }

    #[test]
    #[ignore = "requires the derived BaldEagle p05 native preprocess bundle"]
    fn bald_eagle_bridge_trial_loads() {
        let path = std::env::var("FAST_UNSTEADY_BALD_EAGLE_P05_BRIDGE_TRIAL")
            .expect("set FAST_UNSTEADY_BALD_EAGLE_P05_BRIDGE_TRIAL to the derived plan HDF");
        let bundle = Bundle::open(std::path::Path::new(&path), None).expect("derived p05 bundle");
        crate::model::Model::read_bridge_trial(&bundle, true)
            .expect("valid fixed-step bridge plan");
    }

    #[test]
    #[ignore = "requires the retained HEC-RAS 7.0.2 BaldEagle p05 execution bundle"]
    fn bald_eagle_bridge_layout() {
        let path = std::env::var("FAST_UNSTEADY_BALD_EAGLE_P05")
            .expect("set FAST_UNSTEADY_BALD_EAGLE_P05 to the retained p05 plan HDF");
        let bundle = Bundle::open(std::path::Path::new(&path), None).expect("BaldEagle p05 bundle");
        let bridges = Bridge::read_all(&bundle).expect("valid bridge tables");
        let counts: Vec<_> = bridges
            .iter()
            .map(|bridge| bridge.centerline.len())
            .collect();
        assert_eq!(counts, [6, 5, 6, 14, 16, 7, 10]);
        let first = &bridges[0];
        assert_eq!(first.name, "Highway 120");
        assert_eq!(
            first.centerline[0],
            CenterlineFace {
                face: 48102,
                points: [29738, 29739],
                headwater_cell: 24421,
                tailwater_cell: 24420,
            }
        );
        assert_eq!((first.upstream.len(), first.downstream.len()), (10, 9));
        assert_eq!((first.deck.len(), first.faces.len()), (12, 16));
        assert_eq!(first.rating.free_flow().len(), 100);
        assert_eq!(first.rating.submerged().len(), 60);
        assert_eq!(first.rating.free_flow()[0].headwater, 535.86);
    }
}
