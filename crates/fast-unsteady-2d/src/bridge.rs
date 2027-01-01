//! Geometry and precomputed hydraulic curves for same-area SA/2D bridges (routing type 32).
//!
//! The geometry footprint and approach samples are separate from the centerline
//! face sequence. The route precheck refuses each bridge under [`KEY`]; with that opt-in a
//! fixed-step 2D-only diffusion-wave or SWE-ELM area applies rating-curve drag on the bridge
//! faces ([`DwBridges`]) and writes the `2D Bridges` output. See `docs/2d-bridges.md`.

use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use fast_unsteady_bundle::{Bundle, hdf::H5, ruleset::RuleSet};
use fast_unsteady_fd1d::structure_rating::{RatingFamily, read_family_tables};
use fast_unsteady_results::twod::{BridgeSample, BridgeSeries};
use std::collections::BTreeSet;

pub(crate) mod collision;
mod derived;

const ROOT: &str = "Geometry/Structures";
const ATTRIBUTES: &str = "Geometry/Structures/Attributes";
const AREAS: &str = "Geometry/2D Flow Areas/Attributes";

/// The bridge layout tables HEC-RAS 7.0 writes. HEC-RAS 6.6 writes all but the last two, and
/// HEC-RAS 6.4.1 none.
const LAYOUT_TABLES: [&str; 6] = [
    "2DBR US Cells",
    "2DBR DS Cells",
    "2DBR Cells",
    "2DBR Faces",
    "2DBR BU Faces",
    "2DBR BD Faces",
];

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

/// The bridges with cells on both of their sides, each with those cells, in a plan that runs under
/// the HEC-RAS 6.6 rules. Empty where the bridges cannot be read: the model names the reason.
pub fn shared_cells_66(bundle: &Bundle) -> Vec<String> {
    if bundle.summary.ruleset != Some(RuleSet::Hecras66) {
        return Vec::new();
    }
    let bridges = Bridge::read_all(bundle).unwrap_or_default();
    bridges.iter().filter_map(Bridge::shared_cells).collect()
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
    /// Low and high chord, absent when the layout was derived. No solver reads them.
    pub chords: Option<[f32; 2]>,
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
    /// Faces along the deck edges, empty when the layout was derived. No solver reads them.
    pub upstream_edges: Vec<EdgeFace>,
    pub downstream_edges: Vec<EdgeFace>,
    pub rating: RatingFamily,
}

/// The `2DBR *` tables of a geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
enum LayoutTables {
    /// All six, as HEC-RAS 7.0 writes them.
    Complete,
    /// Without the deck edge faces, as HEC-RAS 6.6 writes them. Its `2DBR Faces` are the
    /// footprint of the 6.6 rule set; that of the 7.0 rule set is derived instead.
    WithoutEdges,
    /// None, as HEC-RAS 6.4.1 writes them.
    Absent,
}

/// The parts of a [`Bridge`] that the `2DBR *` tables hold.
struct Layout {
    upstream: Vec<SampleCell>,
    downstream: Vec<SampleCell>,
    deck: Vec<DeckCell>,
    faces: Vec<usize>,
    upstream_edges: Vec<EdgeFace>,
    downstream_edges: Vec<EdgeFace>,
    centerline: Vec<CenterlineFace>,
}

struct BridgeRow {
    id: usize,
    mesh: usize,
    name: String,
    area_name: String,
    node: i64,
}

impl BridgeRow {
    fn named(&self) -> impl Fn(String) -> String + Copy + '_ {
        move |why| format!("{}: {why}", self.name)
    }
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

    /// The gains of HEC-RAS 6.6: 0.5, 3 and 1, rate smoothing 0.1 and no error blend.
    const HECRAS_66: Self = Self {
        proportional: 0.5,
        integral: 3.0,
        derivative: 1.0,
        smoothing: 0.1,
        blend: 1.0,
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

    #[cfg(test)]
    fn advance_with(&mut self, gains: Gains, discharge: f32, error: f64, seconds: f64) {
        self.advance_within(gains, f64::INFINITY, discharge, error, seconds);
    }

    /// As [`Self::advance_with`], with the drag changed by at most `share` of itself.
    fn advance_within(
        &mut self,
        gains: Gains,
        share: f64,
        discharge: f32,
        error: f64,
        seconds: f64,
    ) {
        let error = (1.0 - gains.blend) * self.error + gains.blend * error;
        let rate = ((error - self.error) / seconds) * gains.smoothing
            + (1.0 - gains.smoothing) * self.rate;
        let proportional = gains.proportional * rate;
        let derivative = ((rate - self.rate) * gains.derivative) / seconds;
        let drag = self.drag + ((proportional + gains.integral * error) + derivative) * seconds;
        let drag = if share.is_finite() {
            drag.clamp(self.drag * (1.0 - share), self.drag * (1.0 + share))
        } else {
            drag
        };
        *self = if drag < 1.0 || discharge.abs() < 1e-6_f32 {
            Self::default()
        } else {
            Self { drag, error, rate }
        };
    }
}

/// The target stage is read from the single-precision family in both releases.
fn rated_headwater(rating: &RatingFamily, flow: f32, tailwater: f32, lookup: Lookup) -> f32 {
    let rated = || rating.free_headwater(flow).0.max(tailwater);
    match lookup {
        Lookup::Hecras66 => rating.hecras66_bridge_headwater(flow, tailwater),
        Lookup::Direct => rating.direct_headwater(flow, tailwater),
        Lookup::MaxDirect => rated().max(rating.direct_headwater(flow, tailwater)),
        Lookup::Max => rating
            .submerged_headwater(flow, tailwater)
            .map_or_else(rated, |submerged| rated().max(submerged.elevation)),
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
    /// The lookup of HEC-RAS 6.6 ([`RatingFamily::hecras66_bridge_headwater`]).
    Hecras66,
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

/// How a HEC-RAS release runs the drag controller. The figures are measured on the drag and error
/// native writes at every step (docs/2d-bridges.md).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Rules {
    gains: Gains,
    lookup: Lookup,
    /// The largest change of the drag in one step, as a share of the drag.
    share: f64,
    /// The controller stays reset while the headwater is below the free-flow curve's zero-flow
    /// stage (on the 7.0.2 p05 bridge fixture no native row has a live controller there).
    resets_below_curve: bool,
    /// A saved row has the stages and flow at the start of the step that ends at its time, as the
    /// controller read them. Otherwise it has those at its own time.
    saves_step_start: bool,
    /// Under 7.0 the measured headwater is rounded to single precision before subtraction.
    /// In 6.6 the sum of the saved headwater and Error HW rounds to the single-precision
    /// rating, but the error itself retains the low bits of the measured stage.
    round_headwater: bool,
}

impl Rules {
    fn of(rules: RuleSet) -> Self {
        match rules {
            RuleSet::Hecras70 => Self {
                gains: Gains::from_env(Gains::DIFFUSION_WAVE),
                lookup: Lookup::from_env(Lookup::Direct),
                share: f64::INFINITY,
                resets_below_curve: true,
                saves_step_start: false,
                round_headwater: true,
            },
            RuleSet::Hecras66 => Self {
                gains: Gains::from_env(Gains::HECRAS_66),
                lookup: Lookup::from_env(Lookup::Hecras66),
                share: 0.1,
                resets_below_curve: false,
                saves_step_start: true,
                round_headwater: false,
            },
        }
    }

    fn advance(self, state: &mut Controller, bridge: &Bridge, now: &Measured, seconds: f64) {
        let flow = now.flow as f32;
        let headwater = if self.round_headwater {
            f64::from(now.headwater as f32)
        } else {
            now.headwater
        };
        let start = bridge.rating.free_flow().first();
        if self.resets_below_curve
            && start.is_some_and(|point| headwater < f64::from(point.headwater))
        {
            *state = Controller::default();
            return;
        }
        let rated = rated_headwater(
            &bridge.rating,
            flow.abs(),
            now.tailwater as f32,
            self.lookup,
        );
        let error = f64::from(rated) - headwater;
        state.advance_within(self.gains, self.share, flow, error, seconds);
    }
}

/// One independently initialized bridge set for a DW run.
pub(crate) struct DwBridges<'a> {
    bridges: &'a [Bridge],
    controllers: Vec<Controller>,
    drag: Vec<(usize, f64)>,
    rules: Rules,
    /// The rows of the last step's start, under the rules that save them.
    step_start: Vec<BridgeSample>,
}

impl<'a> DwBridges<'a> {
    pub(crate) fn new(bridges: &'a [Bridge], rules: RuleSet) -> Self {
        Self {
            rules: Rules::of(rules),
            step_start: Vec::new(),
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
        self.step_start.clear();
        for (bridge, state) in self.bridges.iter().zip(&mut self.controllers) {
            let now = measure(area, bridge, stages, discharges);
            self.rules.advance(state, bridge, &now, seconds);
            if self.rules.saves_step_start {
                self.step_start.push(sample(bridge, state, &now, stages));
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
    /// stages, and the controller's drag factor and error. The state is the current one, or that at
    /// the start of the last step under the rules that save it.
    pub(crate) fn samples(
        &self,
        area: &FlowArea,
        stages: &[f64],
        discharges: &[f64],
    ) -> Vec<BridgeSample> {
        if !self.step_start.is_empty() {
            return self.step_start.clone();
        }
        self.bridges
            .iter()
            .zip(&self.controllers)
            .map(|(bridge, state)| {
                let now = measure(area, bridge, stages, discharges);
                sample(bridge, state, &now, stages)
            })
            .collect()
    }
}

/// The saved row of one bridge.
fn sample(bridge: &Bridge, state: &Controller, now: &Measured, stages: &[f64]) -> BridgeSample {
    let cells = |section: &[SampleCell]| -> Vec<f32> {
        section.iter().map(|s| stages[s.cell] as f32).collect()
    };
    let [flow, headwater, tailwater] =
        [now.flow, now.headwater, now.tailwater].map(|value| value as f32);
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
}

struct Measured {
    flow: f64,
    headwater: f64,
    tailwater: f64,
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
    });
    let upstream = approach_stage(area, &bridge.upstream, stages);
    let downstream = approach_stage(area, &bridge.downstream, stages);
    Measured {
        flow,
        headwater: upstream.max(downstream),
        tailwater: upstream.min(downstream),
    }
}

fn approach_stage(area: &FlowArea, section: &[SampleCell], stages: &[f64]) -> f64 {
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
    if total < 1e-6 {
        minimum
    } else {
        weighted / total
    }
}

impl Bridge {
    /// The bridge and its cells on both the upstream and the downstream side, or `None`.
    pub(crate) fn shared_cells(&self) -> Option<String> {
        shared_cells(&self.name, &self.upstream, &self.downstream)
    }

    /// Read the native rating-curve form, in structure-table order. Every bridge is read before
    /// an error is returned, and the error names each bridge that cannot run.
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

        // A shared input can fail before any one layout is read.
        let all = |why: String| {
            let names: Vec<_> = selected
                .iter()
                .map(|(_, fields)| fields[6].as_str())
                .collect();
            format!("{}: {why}", names.join(", "))
        };
        let areas = h.compound_strings(AREAS, &["Name"]).map_err(all)?;
        let cell_counts = h.compound_number(AREAS, "Cell Count").map_err(all)?;
        let nodes = h.compound_number(ATTRIBUTES, "SNN ID").map_err(all)?;
        let total = selected.len();
        let mut families = read_family_tables(bundle).map_err(|e| all(e.detail))?;
        let sidecar = &bundle.summary.execution_sidecar.path;
        let text = std::fs::read(sidecar).map_err(|e| all(format!("execution sidecar: {e}")))?;
        let text = String::from_utf8_lossy(&text);
        let tables = layout_tables(|table| h.exists(&format!("{ROOT}/{table}")));
        let rules = bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70);
        static NOTE: std::sync::Once = std::sync::Once::new();
        let derived = match tables {
            Err(_) => None,
            Ok(tables) if stored_layout(tables, rules) => None,
            Ok(LayoutTables::Absent) => Some("layout"),
            Ok(LayoutTables::Complete | LayoutTables::WithoutEdges) => Some("footprint faces"),
        };
        if let Some(part) = derived {
            NOTE.call_once(|| {
                eprintln!(
                    "fast-unsteady: the geometry lacks 2DBR tables of {}: deriving the {part} \
                     of its 2D bridges from the mesh and the execution sidecar",
                    rules.label()
                );
            });
        }
        let mut meshes = derived::Meshes::default();
        let bridges = selected.into_iter().map(|(id, fields)| {
            let [_, _, us_type, area_name, ds_type, ds_area, name]: [String; 7] = fields
                .try_into()
                .map_err(|_| "incomplete bridge attribute row")?;
            let path = format!("{ROOT}/Property Tables/{area_name}, {name}");
            let family = families.remove(&path);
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
            let row = BridgeRow {
                id,
                mesh,
                name,
                area_name,
                node,
            };
            let named = row.named();
            let (number, rating) = family
                .ok_or_else(|| named(format!("missing or shared rating table {path}")))?
                .map_err(|e| named(e.detail))?;
            let attributes = h.attrs(&path).map_err(named)?;
            if attributes.get("SSN ID").and_then(|v| v.as_i64()) != Some(row.node) {
                return Err(named(format!(
                    "{path}: SSN ID does not match bridge schematic node"
                )));
            }
            if attributes.get("IB Curve Number").and_then(|v| v.as_i64()) != Some(number) {
                return Err(named(format!("{path}: inconsistent IB Curve Number")));
            }
            let tables = *tables.as_ref().map_err(|why| named(why.clone()))?;
            let mesh_path = format!("Geometry/2D Flow Areas/{}", row.area_name);
            let faces =
                row_count(h, &format!("{mesh_path}/Faces FacePoint Indexes")).map_err(named)?;
            let points =
                row_count(h, &format!("{mesh_path}/FacePoints Coordinate")).map_err(named)?;
            let cells = index(cell_counts[row.mesh], usize::MAX)
                .ok_or_else(|| named("invalid physical cell count".to_owned()))?;
            let layout = if stored_layout(tables, rules) {
                let layout =
                    read_layout(h, &row, &text, [cells, faces, points], rules, &mut meshes)?;
                check_shared_cells(&row.name, &layout.upstream, &layout.downstream, rules)?;
                layout
            } else {
                let mesh = meshes.get(h, &mesh_path, cells).map_err(named)?;
                derive_layout(h, &row, &text, mesh, tables, rules)?
            };
            validate_faces(h, &mesh_path, &row, &layout, cells)?;
            Ok(Self {
                name: row.name,
                structure: row.id,
                area: row.mesh,
                node_pointer: row.node,
                upstream: layout.upstream,
                downstream: layout.downstream,
                deck: layout.deck,
                centerline: layout.centerline,
                faces: layout.faces,
                upstream_edges: layout.upstream_edges,
                downstream_edges: layout.downstream_edges,
                rating,
            })
        });
        // Keep good layouts until we have checked for face collisions, even if another
        // bridge could not be read. Each owner of a repeated face must be named.
        let mut read = Vec::with_capacity(total);
        let mut failures = Vec::new();
        let mut seen = BTreeSet::new();
        let mut duplicates = BTreeSet::new();
        for bridge in bridges {
            match bridge {
                Ok(bridge) => {
                    for &face in &bridge.faces {
                        if !seen.insert((bridge.area, face)) {
                            duplicates.insert((bridge.area, face));
                        }
                    }
                    read.push(bridge);
                }
                Err(why) => failures.push(why),
            }
        }
        for bridge in &read {
            if let Some(face) = bridge
                .faces
                .iter()
                .find(|&&face| duplicates.contains(&(bridge.area, face)))
            {
                failures.push(format!(
                    "{}: bridge face {face} must be a unique interior face",
                    bridge.name
                ));
            }
        }
        // A malformed property table outside the selected bridges is still a bundle error.
        let other = families
            .into_values()
            .filter_map(Result::err)
            .map(|e| e.detail);
        let mut errors = other.collect::<Vec<_>>();
        if let Some(why) = bridge_failures(failures, total) {
            errors.push(why);
        }
        if errors.is_empty() {
            Ok(read)
        } else {
            Err(errors.join("\n"))
        }
    }
}

/// Keep the one-bridge diagnostic intact for existing callers.
fn bridge_failures(mut failures: Vec<String>, total: usize) -> Option<String> {
    match failures.len() {
        0 => None,
        1 => failures.pop(),
        count => Some(format!(
            "{count} of {total} 2D bridges cannot run:\n- {}",
            failures.join("\n- ")
        )),
    }
}

/// Which `2DBR *` tables the geometry has. Any set that no HEC-RAS version writes is an error.
fn layout_tables(exists: impl Fn(&str) -> Result<bool, String>) -> Result<LayoutTables, String> {
    let mut missing = Vec::new();
    for table in LAYOUT_TABLES {
        if !exists(table)? {
            missing.push(table);
        }
    }
    if missing.is_empty() {
        Ok(LayoutTables::Complete)
    } else if missing == LAYOUT_TABLES[4..] {
        Ok(LayoutTables::WithoutEdges)
    } else if missing == LAYOUT_TABLES {
        Ok(LayoutTables::Absent)
    } else {
        Err(format!(
            "{ROOT}: some 2D bridge tables are missing ({})",
            missing.join(", ")
        ))
    }
}

/// Whether the stored tables are the layout of the rule set, so that nothing is derived. The
/// `2DBR Faces` of HEC-RAS 6.6 and 7.0 are different sets.
fn stored_layout(tables: LayoutTables, rules: RuleSet) -> bool {
    matches!(
        (tables, rules),
        (LayoutTables::Complete, RuleSet::Hecras70)
            | (LayoutTables::WithoutEdges, RuleSet::Hecras66)
    )
}

/// A cell on both sides of a bridge. HEC-RAS 7.0.2 stops on such a geometry, and so do its rules
/// here. HEC-RAS 6.6 computes it: the cell keeps its own interval in each approach section, so it
/// enters both stage averages.
fn check_shared_cells(
    bridge: &str,
    upstream: &[SampleCell],
    downstream: &[SampleCell],
    rules: RuleSet,
) -> Result<(), String> {
    match shared_cells(bridge, upstream, downstream) {
        Some(why) if rules == RuleSet::Hecras70 => Err(why),
        _ => Ok(()),
    }
}

/// The bridge and its cells on both sides, or `None` without any.
fn shared_cells(
    bridge: &str,
    upstream: &[SampleCell],
    downstream: &[SampleCell],
) -> Option<String> {
    let cells = |section: &[SampleCell]| section.iter().map(|s| s.cell).collect::<Vec<_>>();
    derived::check_sides(cells(upstream), cells(downstream))
        .err()
        .map(|why| format!("{bridge}: {why}"))
}

fn read_footprint(h: &H5, row: &BridgeRow, faces: usize) -> Result<Vec<usize>, String> {
    Ok(read_members(h, row, "2DBR Faces", "Face Index", faces)?
        .into_iter()
        .map(|(_, face)| face)
        .collect())
}

/// Return whether the chain also needs a geometry and stationing check.
/// A wide deck can have more drag faces than centerline faces. The reverse was measured only
/// for one terminal turn in 6.6. Its repeated headwater cell belongs to the deck and the new
/// tailwater cell does not. Keep the full chain for discharge and output, including that turn.
fn check_footprint(
    footprint: &[usize],
    centerline: &[CenterlineFace],
    deck: &[DeckCell],
    rules: RuleSet,
) -> Result<bool, String> {
    let stored: BTreeSet<_> = footprint.iter().copied().collect();
    if stored.len() != footprint.len() {
        return Err("duplicate face in 2DBR Faces".into());
    }
    let mut outside = centerline
        .iter()
        .enumerate()
        .filter(|(_, f)| !stored.contains(&f.face));
    let Some((i, extra)) = outside.next() else {
        // In 6.6 a strict subset can be either a genuine wide deck or a truncated
        // sidecar. Only the full chain can use the stored layout without checking
        // its stationing and endpoints against the authored line.
        return Ok(rules == RuleSet::Hecras66 && centerline.len() < stored.len());
    };
    let mismatch = || {
        format!(
            "centerline face {} in the execution sidecar is outside the 2DBR Faces footprint ({} centerline faces, {} footprint faces)",
            extra.face,
            centerline.len(),
            footprint.len()
        )
    };
    if rules != RuleSet::Hecras66
        || outside.next().is_some()
        || centerline.len() != stored.len() + 1
        || stored.is_empty()
        || (i != 0 && i + 1 != centerline.len())
    {
        return Err(mismatch());
    }
    let neighbor = &centerline[if i == 0 { 1 } else { i - 1 }];
    let members: BTreeSet<_> = deck.iter().map(|d| d.cell).collect();
    if extra.headwater_cell != neighbor.headwater_cell
        || members.contains(&extra.tailwater_cell)
        || centerline
            .iter()
            .enumerate()
            .any(|(j, f)| j != i && f.cells().iter().any(|cell| !members.contains(cell)))
    {
        return Err(mismatch());
    }
    Ok(true)
}

/// The layout HEC-RAS stored in the `2DBR *` tables. `limits` are the cell, face and face-point
/// counts of the mesh.
fn read_layout(
    h: &H5,
    row: &BridgeRow,
    sidecar: &str,
    limits: [usize; 3],
    rules: RuleSet,
    meshes: &mut derived::Meshes,
) -> Result<Layout, String> {
    let [cells, faces, points] = limits;
    let footprint = read_footprint(h, row, faces)?;
    let (centerline, mut rest) = read_centerline(sidecar, row, cells, points, faces)?;
    let deck = read_deck(h, row, cells, rules)?;
    if check_footprint(&footprint, &centerline, &deck, rules).map_err(row.named())? {
        // An adjoining mesh face alone does not prove that the sidecar belongs to this bridge.
        let path = format!("Geometry/2D Flow Areas/{}", row.area_name);
        let mesh = meshes.get(h, &path, cells).map_err(row.named())?;
        let maps = derived::read_maps(&mut rest).ok_or_else(|| {
            format!(
                "{}: invalid Connectivity Stationing Maps in the sidecar",
                row.name
            )
        })?;
        let line = read_structure_line(h, row).map_err(row.named())?;
        derived::check_centerline(mesh, &line, &centerline, &maps).map_err(row.named())?;
    }
    let edges = |table: &str| match rules {
        RuleSet::Hecras70 => read_edges(h, row, table, faces, points),
        RuleSet::Hecras66 => Ok(Vec::new()),
    };
    Ok(Layout {
        upstream: read_samples(h, row, "2DBR US Cells", cells)?,
        downstream: read_samples(h, row, "2DBR DS Cells", cells)?,
        deck,
        upstream_edges: edges("2DBR BU Faces")?,
        downstream_edges: edges("2DBR BD Faces")?,
        faces: footprint,
        centerline,
    })
}

/// The layout of a geometry whose `2DBR *` tables are not those of the rule set ([`derived`]).
fn derive_layout(
    h: &H5,
    row: &BridgeRow,
    sidecar: &str,
    mesh: &derived::MeshArrays,
    tables: LayoutTables,
    rules: RuleSet,
) -> Result<Layout, String> {
    let refuse = |why: String| {
        format!(
            "{}: the geometry lacks 2DBR tables of {} and the bridge layout cannot be derived: {why}",
            row.name,
            rules.label()
        )
    };
    if h.presents_us_customary_view() {
        return Err(refuse("the plan is in SI units".into()));
    }
    let (centerline, mut rest) = read_centerline(
        sidecar,
        row,
        mesh.cell_faces.len(),
        mesh.points.len(),
        mesh.face_points.len(),
    )?;
    let maps = derived::read_maps(&mut rest)
        .ok_or_else(|| refuse("invalid Connectivity Stationing Maps in the sidecar".into()))?;
    let line = read_structure_line(h, row).map_err(refuse)?;
    let number = |column: &str| -> Result<f64, String> {
        h.compound_number(ATTRIBUTES, column)?
            .get(row.id)
            .copied()
            .ok_or_else(|| format!("{ATTRIBUTES}: no {column}"))
    };
    let deck = derived::Deck {
        centerline: &line,
        width: number("Weir Width").map_err(refuse)?,
        upstream_distance: number("Upstream Distance").map_err(refuse)?,
    };
    if tables != LayoutTables::Absent {
        let cells = mesh.cell_faces.len();
        // Report every overlap before checking whether the stored deck supports a
        // new footprint. A shifted bridge can fail both tests at the same end face.
        let upstream = read_samples(h, row, "2DBR US Cells", cells)?;
        let downstream = read_samples(h, row, "2DBR DS Cells", cells)?;
        check_shared_cells(&row.name, &upstream, &downstream, rules)?;
        let members = read_deck(h, row, cells, rules)?;
        // Deriving a 7.0 band must not hide a sidecar mismatch in the stored 6.6 layout.
        if rules == RuleSet::Hecras70 {
            let stored = read_footprint(h, row, mesh.face_points.len())?;
            check_footprint(&stored, &centerline, &members, rules).map_err(refuse)?;
        }
        let ids = members.iter().map(|deck| deck.cell).collect();
        return Ok(Layout {
            upstream,
            downstream,
            deck: members,
            faces: derived::footprint(mesh, &deck, &centerline, &maps, &ids, rules)
                .map_err(refuse)?,
            upstream_edges: Vec::new(),
            downstream_edges: Vec::new(),
            centerline,
        });
    }
    let layout = derived::derive(mesh, &deck, &centerline, &maps, rules).map_err(refuse)?;
    let samples = |section: Vec<derived::Section>| {
        section
            .into_iter()
            .map(|derived::Section { cell, station }| SampleCell { cell, station })
            .collect()
    };
    Ok(Layout {
        upstream: samples(layout.upstream),
        downstream: samples(layout.downstream),
        deck: layout
            .deck
            .into_iter()
            .map(|cell| DeckCell { cell, chords: None })
            .collect(),
        faces: layout.faces,
        upstream_edges: Vec::new(),
        downstream_edges: Vec::new(),
        centerline,
    })
}

/// The structure's centerline from `Geometry/Structures/Centerline *`.
fn read_structure_line(h: &H5, row: &BridgeRow) -> Result<Vec<[f64; 2]>, String> {
    let path = format!("{ROOT}/Centerline Info");
    let (shape, info) = h.i32_array(&path)?;
    let columns = shape.get(1).map_or(0, |&n| n as usize);
    let invalid = || format!("{path}: no single-part centerline for structure {}", row.id);
    let record = (columns == 4)
        .then(|| info.as_chunks::<4>().0.get(row.id))
        .flatten()
        .ok_or_else(invalid)?;
    let (Ok(start), Ok(count), 1) = (
        usize::try_from(record[0]),
        usize::try_from(record[1]),
        record[3],
    ) else {
        return Err(invalid());
    };
    let path = format!("{ROOT}/Centerline Points");
    let points = derived::pairs(h.f64_array(&path)?, &path)?;
    start
        .checked_add(count)
        .and_then(|end| points.get(start..end))
        .map(<[_]>::to_vec)
        .ok_or_else(invalid)
}

fn validate_faces(
    h: &H5,
    mesh: &str,
    row: &BridgeRow,
    layout: &Layout,
    cells: usize,
) -> Result<(), String> {
    for (dataset, column) in [
        (
            "Faces FacePoint Indexes",
            CenterlineFace::face_points as fn(&CenterlineFace) -> [usize; 2],
        ),
        ("Faces Cell Indexes", CenterlineFace::cells),
    ] {
        let (shape, values) = h
            .i32_array(&format!("{mesh}/{dataset}"))
            .map_err(|why| format!("{}: {why}", row.name))?;
        if shape.len() != 2 || shape[1] != 2 {
            return Err(format!(
                "{}: {mesh}/{dataset}: expected index pairs",
                row.name
            ));
        }
        let pairs = values.as_chunks::<2>().0;
        if dataset == "Faces Cell Indexes" {
            for &face in &layout.faces {
                if !pairs
                    .get(face)
                    .is_some_and(|sides| sides.iter().all(|&cell| (cell as usize) < cells))
                {
                    return Err(format!(
                        "{}: bridge face {face} must be an interior face",
                        row.name
                    ));
                }
            }
        }
        for face in &layout.centerline {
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
    let ids = h
        .compound_number(&path, "Structure ID")
        .map_err(row.named())?;
    let meshes = h.compound_number(&path, "Mesh ID").map_err(row.named())?;
    let values = h.compound_number(&path, column).map_err(row.named())?;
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
    let start = h
        .compound_f32(&path, "Station Start")
        .map_err(row.named())?;
    let end = h.compound_f32(&path, "Station End").map_err(row.named())?;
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

/// On the 6.6 diffusion-wave route only membership seeds the active grid. The low chord may
/// be undefined or above the high chord. Preserve the input values without substituting a level.
fn valid_chords(low: f32, high: f32, rules: RuleSet) -> bool {
    high.is_finite()
        && match rules {
            RuleSet::Hecras66 => !low.is_infinite(),
            RuleSet::Hecras70 => low.is_finite() && low <= high,
        }
}

fn read_deck(
    h: &H5,
    row: &BridgeRow,
    cells: usize,
    rules: RuleSet,
) -> Result<Vec<DeckCell>, String> {
    let table = "2DBR Cells";
    let path = format!("{ROOT}/{table}");
    let low = h.compound_f32(&path, "Low Chord").map_err(row.named())?;
    let high = h.compound_f32(&path, "High Chord").map_err(row.named())?;
    let mut deck = Vec::new();
    let mut invalid = Vec::new();
    for (i, cell) in read_members(h, row, table, "Cell Index", cells)? {
        if !valid_chords(low[i], high[i], rules) {
            invalid.push(format!(
                "cell {cell} (Low Chord {}, High Chord {})",
                low[i], high[i]
            ));
        }
        deck.push(DeckCell {
            cell,
            chords: Some([low[i], high[i]]),
        });
    }
    if !invalid.is_empty() {
        return Err(format!(
            "{}: invalid chord elevations for {}",
            row.name,
            invalid.join(", ")
        ));
    }
    Ok(deck)
}

fn read_edges(
    h: &H5,
    row: &BridgeRow,
    table: &str,
    faces: usize,
    points: usize,
) -> Result<Vec<EdgeFace>, String> {
    let path = format!("{ROOT}/{table}");
    let start = h
        .compound_number(&path, "FP Start Index")
        .map_err(row.named())?;
    let end = h
        .compound_number(&path, "FP End Index")
        .map_err(row.named())?;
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

fn invalid_centerline(row: &BridgeRow) -> String {
    format!(
        "{}: invalid mode-32 centerline in execution sidecar (check the Conn 32 header, counts, and face, point and cell indices)",
        row.name
    )
}

/// A count line, then that many values in 8-character fields.
fn read_list<T: std::str::FromStr>(
    lines: &mut std::str::Lines<'_>,
    max_count: usize,
) -> Option<Vec<T>> {
    let count = lines.next()?.trim().parse::<usize>().ok()?;
    if count == 0 || count > max_count {
        return None;
    }
    let mut values = Vec::new();
    while values.len() < count {
        for field in lines.next()?.as_bytes().chunks(8) {
            let value = std::str::from_utf8(field).ok()?.trim();
            if !value.is_empty() {
                values.push(value.parse().ok()?);
            }
        }
    }
    (values.len() == count).then_some(values)
}

/// The `Mesh Connectivity` lists of the bridge's `Conn  32` record, and the lines after them.
fn read_centerline<'a>(
    sidecar: &'a str,
    row: &BridgeRow,
    cells: usize,
    points: usize,
    max_faces: usize,
) -> Result<(Vec<CenterlineFace>, std::str::Lines<'a>), String> {
    let header = |line: &str| {
        line.starts_with("Conn  32") && line.get(64..).is_some_and(|name| name.trim() == row.name)
    };
    let mut lines = sidecar.lines();
    let valid_header = lines.find(|line| header(line)).is_some()
        && lines.next().and_then(|line| line.trim().parse().ok()) == Some(row.mesh + 1)
        && lines.next() == Some("Mesh Connectivity - Faces, FacePoints, Cells US, Cells DS");
    let invalid = || invalid_centerline(row);
    if !valid_header {
        return Err(invalid());
    }
    let faces: Vec<usize> = read_list(&mut lines, max_faces).ok_or_else(invalid)?;
    let face_points: Vec<usize> = read_list(&mut lines, faces.len() + 1).ok_or_else(invalid)?;
    let hw: Vec<usize> = read_list(&mut lines, faces.len()).ok_or_else(invalid)?;
    let tw: Vec<usize> = read_list(&mut lines, faces.len()).ok_or_else(invalid)?;
    if face_points.len() != faces.len() + 1
        || hw.len() != faces.len()
        || tw.len() != faces.len()
        || faces.iter().collect::<BTreeSet<_>>().len() != faces.len()
        || face_points.iter().collect::<BTreeSet<_>>().len() != face_points.len()
    {
        return Err(invalid());
    }
    let chain = faces
        .iter()
        .enumerate()
        .map(|(i, &face)| {
            let [a, b] = [face_points[i], face_points[i + 1]];
            let [headwater_cell, tailwater_cell] = [hw[i], tw[i]];
            if face >= max_faces
                || a == b
                || a >= points
                || b >= points
                || headwater_cell == tailwater_cell
                || headwater_cell >= cells
                || tailwater_cell >= cells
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
        .collect::<Result<_, _>>()?;
    Ok((chain, lines))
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
    fn the_66_controller_moves_the_drag_by_at_most_a_tenth() {
        let rules = Rules::of(RuleSet::Hecras66);
        let step = |state: &mut Controller, error: f64| {
            state.advance_within(rules.gains, rules.share, 100.0, error, 5.0);
        };
        let mut state = Controller::default();
        for _ in 0..8 {
            step(&mut state, 0.5);
        }
        // Native's first saved minute of Highway 120: 1.1 to the eighth, 2.14359.
        assert!((state.drag - 1.1_f64.powi(8)).abs() < 1e-12);
        step(&mut state, -551.0);
        assert!((state.drag - 0.9 * 1.1_f64.powi(8)).abs() < 1e-12);
        // Near balance: (0.5 rate + 3 error + 1 d(rate)/dt) dt, with the rate smoothed by 0.1.
        let mut state = Controller {
            drag: 10.0,
            error: 0.0,
            rate: 0.0,
        };
        step(&mut state, 0.01);
        let rate = 0.1 * 0.01 / 5.0;
        let change = (0.5 * rate + 3.0 * 0.01 + rate / 5.0) * 5.0;
        assert!((state.drag - 10.0 - change).abs() < 1e-12);
        assert_eq!(state.error, 0.01);
        // The 7.0 rules have no such limit.
        assert_eq!(Rules::of(RuleSet::Hecras70).share, f64::INFINITY);
    }

    #[test]
    fn layout_tables_are_those_of_a_hecras_version() {
        let without = |absent: &[&str]| layout_tables(|table| Ok(!absent.contains(&table)));
        assert_eq!(without(&[]), Ok(LayoutTables::Complete));
        assert_eq!(
            without(&["2DBR BU Faces", "2DBR BD Faces"]),
            Ok(LayoutTables::WithoutEdges)
        );
        assert_eq!(without(&LAYOUT_TABLES), Ok(LayoutTables::Absent));
        for table in LAYOUT_TABLES {
            let partial = without(&[table]).unwrap_err();
            assert!(partial.contains(&format!("({table})")), "{partial}");
        }
        assert!(without(&LAYOUT_TABLES[1..]).is_err());
        assert!(without(&LAYOUT_TABLES[3..]).is_err());
        assert!(layout_tables(|_| Err("unreadable".into())).is_err());
    }

    #[test]
    fn stored_tables_are_used_only_under_the_rules_of_their_release() {
        use LayoutTables::{Absent, Complete, WithoutEdges};
        for (tables, on_66, on_70) in [
            (Complete, false, true),
            (WithoutEdges, true, false),
            (Absent, false, false),
        ] {
            assert_eq!(
                stored_layout(tables, RuleSet::Hecras66),
                on_66,
                "{tables:?}"
            );
            assert_eq!(
                stored_layout(tables, RuleSet::Hecras70),
                on_70,
                "{tables:?}"
            );
        }
    }

    #[test]
    fn a_cell_on_both_sides_is_refused_by_name_under_the_70_rules_only() {
        let section = |cells: &[usize]| -> Vec<SampleCell> {
            let sample = |&cell| SampleCell {
                cell,
                station: [0.0, 10.0],
            };
            cells.iter().map(sample).collect()
        };
        let (upstream, downstream) = (section(&[5, 9, 7]), section(&[7, 3, 5]));
        let check = |downstream: &[SampleCell], rules| {
            check_shared_cells("Mill Road", &upstream, downstream, rules)
        };
        let refused = check(&downstream, RuleSet::Hecras70).unwrap_err();
        assert_eq!(
            refused,
            "Mill Road: cells on both the upstream and the downstream side: 5, 7"
        );
        assert_eq!(check(&downstream, RuleSet::Hecras66), Ok(()));
        for rules in [RuleSet::Hecras66, RuleSet::Hecras70] {
            assert_eq!(check(&section(&[3, 4]), rules), Ok(()));
        }
    }

    #[test]
    fn a_single_failure_keeps_its_own_diagnostic() {
        assert_eq!(bridge_failures(Vec::new(), 4), None);
        assert_eq!(
            bridge_failures(vec!["B: no maps".into()], 4).as_deref(),
            Some("B: no maps")
        );
    }

    #[test]
    fn only_66_accepts_a_missing_or_crossed_low_chord() {
        for rules in [RuleSet::Hecras66, RuleSet::Hecras70] {
            for low in [5.0, 6.0] {
                assert!(valid_chords(low, 6.0, rules));
            }
            for low in [7.0, f32::NAN] {
                assert_eq!(valid_chords(low, 6.0, rules), rules == RuleSet::Hecras66);
            }
            for infinity in [f32::NEG_INFINITY, f32::INFINITY] {
                assert!(!valid_chords(infinity, 6.0, rules));
                assert!(!valid_chords(5.0, infinity, rules));
            }
            assert!(!valid_chords(5.0, f32::NAN, rules));
            assert!(!valid_chords(f32::NAN, f32::NAN, rules));
        }
    }

    #[test]
    fn only_a_single_terminal_turn_can_lie_outside_the_66_footprint() {
        let face = |i: usize, hw, tw| CenterlineFace {
            face: i,
            points: [i, i + 1],
            headwater_cell: hw,
            tailwater_cell: tw,
        };
        let chain = [face(0, 4, 0), face(1, 4, 1), face(2, 5, 2), face(3, 5, 3)];
        let deck = [1, 2, 4, 5].map(|cell| DeckCell { cell, chords: None });
        for (faces, footprint) in [(&chain[1..], [1, 2]), (&chain[..3], [2, 1])] {
            assert_eq!(
                check_footprint(&footprint, faces, &deck, RuleSet::Hecras66),
                Ok(true)
            );
            assert!(check_footprint(&footprint, faces, &deck, RuleSet::Hecras70).is_err());
        }
        let check = |stored: &[usize], faces: &[CenterlineFace]| {
            check_footprint(stored, faces, &deck, RuleSet::Hecras66)
        };
        assert_eq!(check(&[1, 2], &chain[1..3]), Ok(false)); // Complete chain.
        assert_eq!(check(&[1, 2, 9], &chain[1..3]), Ok(true)); // Check a possible wide deck.
        assert_eq!(
            check_footprint(&[1, 2, 9], &chain[1..3], &deck, RuleSet::Hecras70),
            Ok(false)
        );
        assert!(check(&[1, 2], &chain).is_err()); // Both ends.
        assert!(check(&[1, 3], &chain[1..]).is_err()); // Interior.
        assert!(check(&[1, 9], &chain[1..]).is_err()); // Unrelated face in the footprint.
        assert!(check(&[1, 1], &chain[1..]).is_err());
        for wrong in [face(3, 4, 3), face(3, 5, 1)] {
            let mut bad = chain.clone();
            bad[3] = wrong;
            assert!(check(&[1, 2], &bad[1..]).is_err());
        }
    }

    #[test]
    fn centerline_record_is_followed_by_its_stationing_maps() {
        let row = BridgeRow {
            id: 0,
            mesh: 0,
            name: "Crossing".into(),
            area_name: "Area".into(),
            node: 1,
        };
        let text = format!(
            "{:<64}{:<16}\n       1\n\
             Mesh Connectivity - Faces, FacePoints, Cells US, Cells DS\n\
             {:>8}\n{:>8}{:>8}\n{:>8}\n{:>8}{:>8}{:>8}\n\
             {:>8}\n{:>8}{:>8}\n{:>8}\n{:>8}{:>8}\n\
             Connectivity Stationing Maps - Face Stationing\n",
            "Conn  32", "Crossing", 2, 7, 8, 3, 10, 11, 12, 2, 0, 1, 2, 2, 3
        );
        let (faces, mut rest) = read_centerline(&text, &row, 4, 13, 20).expect("valid record");
        assert_eq!(
            faces[1],
            CenterlineFace {
                face: 8,
                points: [11, 12],
                headwater_cell: 1,
                tailwater_cell: 3,
            }
        );
        assert!(
            rest.next()
                .unwrap()
                .starts_with("Connectivity Stationing Maps")
        );
        // A list longer than the mesh, a cell or a face point outside it, and another name.
        assert!(read_centerline(&text, &row, 4, 13, 1).is_err());
        assert!(read_centerline(&text, &row, 4, 13, 8).is_err());
        assert!(read_centerline(&text, &row, 3, 13, 20).is_err());
        assert!(read_centerline(&text, &row, 4, 12, 20).is_err());
        assert!(read_centerline(&text.replace("Crossing", "Other"), &row, 4, 13, 20).is_err());
        let short = text.replace(
            "       3\n      10      11      12",
            "       2\n      10      11",
        );
        assert_ne!(short, text);
        assert!(read_centerline(&short, &row, 4, 13, 20).is_err());
    }

    /// Derives the layout of every 2D bridge of the listed plan HDFs and compares it with the
    /// `2DBR *` tables HEC-RAS wrote. Native also lists some cells a section only touches, with an
    /// interval of zero length up to rounding, which the derivation leaves out.
    #[test]
    #[ignore = "requires public HEC-RAS 7.0 plan HDFs with 2D bridges and their .x## files"]
    fn derived_layouts_match_the_native_tables() {
        let paths = std::env::var("FAST_UNSTEADY_2D_BRIDGE_TABLES")
            .expect("set FAST_UNSTEADY_2D_BRIDGE_TABLES to plan HDF paths separated by ;");
        let (mut bridges, mut touched, mut widest) = (0, 0, 0.0_f32);
        for path in paths.split(';') {
            let bundle = Bundle::open(std::path::Path::new(path), None).expect(path);
            let h = &bundle.h5;
            let areas = h.compound_strings(AREAS, &["Name"]).unwrap();
            let counts = h.compound_number(AREAS, "Cell Count").unwrap();
            let sidecar = std::fs::read(&bundle.summary.execution_sidecar.path).unwrap();
            let sidecar = String::from_utf8_lossy(&sidecar);
            let mut meshes = derived::Meshes::default();
            for native in Bridge::read_all(&bundle).expect(path) {
                let row = BridgeRow {
                    id: native.structure,
                    mesh: native.area,
                    name: native.name.clone(),
                    area_name: areas[native.area][0].clone(),
                    node: native.node_pointer,
                };
                let mesh_path = format!("Geometry/2D Flow Areas/{}", row.area_name);
                let mesh = meshes
                    .get(h, &mesh_path, counts[native.area] as usize)
                    .unwrap();
                let rules = RuleSet::Hecras70;
                let layout = derive_layout(h, &row, &sidecar, mesh, LayoutTables::Absent, rules)
                    .unwrap_or_else(|e| panic!("{path}: {e}"));
                for (derived, native) in [
                    (&layout.upstream, &native.upstream),
                    (&layout.downstream, &native.downstream),
                ] {
                    let crossed: Vec<_> = native
                        .iter()
                        .filter(|s| s.station[1] - s.station[0] > 1e-6)
                        .collect();
                    touched += native.len() - crossed.len();
                    let cells = |s: &[&SampleCell]| s.iter().map(|s| s.cell).collect::<Vec<_>>();
                    let derived: Vec<_> = derived.iter().collect();
                    assert_eq!(cells(&derived), cells(&crossed), "{path}: {}", row.name);
                    for (a, b) in derived.iter().zip(&crossed) {
                        for (a, b) in a.station.iter().zip(&b.station) {
                            widest = widest.max((a - b).abs());
                        }
                    }
                }
                let cells = |deck: &[DeckCell]| deck.iter().map(|d| d.cell).collect::<Vec<_>>();
                assert_eq!(
                    cells(&layout.deck),
                    cells(&native.deck),
                    "{path}: {}",
                    row.name
                );
                assert_eq!(layout.faces, native.faces, "{path}: {}", row.name);
                assert_eq!(layout.centerline, native.centerline, "{path}: {}", row.name);
                // Only the footprint is derived beside the other HEC-RAS 6.6 tables.
                let without_edges = LayoutTables::WithoutEdges;
                let layout = derive_layout(h, &row, &sidecar, mesh, without_edges, rules).unwrap();
                assert_eq!(layout.upstream, native.upstream, "{path}: {}", row.name);
                assert_eq!(layout.downstream, native.downstream, "{path}: {}", row.name);
                assert_eq!(layout.deck, native.deck, "{path}: {}", row.name);
                assert_eq!(layout.faces, native.faces, "{path}: {}", row.name);
                bridges += 1;
            }
        }
        println!("{bridges} bridges, {touched} touched cells, stations within {widest} ft");
        assert!(
            bridges > 0 && widest < 5e-4,
            "{bridges} bridges, {widest} ft"
        );
    }

    /// The same model preprocessed by HEC-RAS 6.4.1 or 6.6 and by 7.0 gives one layout.
    #[test]
    #[ignore = "requires public plan HDFs of one model from HEC-RAS 6.4.1 or 6.6 and from 7.0"]
    fn older_geometries_give_the_native_layout() {
        let pairs = std::env::var("FAST_UNSTEADY_2D_BRIDGE_VERSIONS")
            .expect("set FAST_UNSTEADY_2D_BRIDGE_VERSIONS to older=7.0 pairs separated by ;");
        compare_layouts(&pairs, RuleSet::Hecras70);
    }

    #[test]
    #[ignore = "requires public plan HDFs of one model from HEC-RAS 6.4.1 and 6.6"]
    fn older_geometries_give_the_66_layout() {
        let pairs = std::env::var("FAST_UNSTEADY_2D_BRIDGE_66_VERSIONS")
            .expect("set FAST_UNSTEADY_2D_BRIDGE_66_VERSIONS to 6.4.1=6.6 pairs separated by ;");
        compare_layouts(&pairs, RuleSet::Hecras66);
    }

    fn compare_layouts(pairs: &str, rules: RuleSet) {
        // A rule set is requested for the whole process. Run each test on its own.
        fast_unsteady_bundle::ruleset::request(rules).unwrap();
        let read = |path: &str| {
            let bundle = Bundle::open(std::path::Path::new(path), None).expect(path);
            Bridge::read_all(&bundle).expect(path)
        };
        for pair in pairs.split(';') {
            let (older, native) = pair.split_once('=').expect(pair);
            let (older, native) = (read(older), read(native));
            assert_eq!(older.len(), native.len(), "{pair}");
            for (a, b) in older.iter().zip(&native) {
                assert_eq!(a.name, b.name, "{pair}");
                assert_eq!(a.centerline, b.centerline, "{pair}: {}", a.name);
                if rules == RuleSet::Hecras70 {
                    assert_eq!(a.faces, b.faces, "{pair}: {}", a.name);
                } else {
                    // 6.6 writes these in mesh traversal order. Drag acts on the set.
                    let faces =
                        |bridge: &Bridge| bridge.faces.iter().copied().collect::<BTreeSet<_>>();
                    assert_eq!(faces(a), faces(b), "{pair}: {}", a.name);
                }
                let deck = |bridge: &Bridge| {
                    let cells = bridge.deck.iter().map(|deck| deck.cell);
                    cells.collect::<BTreeSet<_>>()
                };
                assert_eq!(deck(a), deck(b), "{pair}: {}", a.name);
                for (a, b) in [(&a.upstream, &b.upstream), (&a.downstream, &b.downstream)] {
                    let crossed = |section: &[SampleCell]| {
                        let mut cells: Vec<_> = section
                            .iter()
                            .filter(|s| s.station[1] - s.station[0] > 1e-6)
                            .cloned()
                            .collect();
                        cells.sort_by_key(|s| s.cell);
                        cells
                    };
                    let (a, b) = (crossed(a), crossed(b));
                    assert_eq!(a.len(), b.len(), "{pair}");
                    for (a, b) in a.iter().zip(&b) {
                        assert_eq!(a.cell, b.cell, "{pair}");
                        for (a, b) in a.station.iter().zip(&b.station) {
                            assert!((a - b).abs() < 5e-4, "{pair}: {a} {b}");
                        }
                    }
                }
            }
        }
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
