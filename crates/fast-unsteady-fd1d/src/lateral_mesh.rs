//! Materialized cross-section and face-point connectivity for lateral weirs.

use crate::Refusal;
use crate::assemble::Assembler;
use crate::model::Model;
use fast_unsteady_bundle::{Bundle, hdf::H5};
use fast_unsteady_linalg::hec_skyline::SkylineSystem;

const ATTRIBUTES: &str = "Geometry/Structures/Attributes";
const DEFAULT: &str = "Geometry/Structures/Default Weir Connectivity";
const OVERRIDE: &str = "Geometry/Structures/User Defined Weir Connectivity";
const TABLES: &str = "Geometry/Structures/Table Info";
const PROFILE: &str = "Geometry/Structures/Profile Data";
const SCHEMATIC: &str = "Geometry/GeomPreprocess/NODE2ICS";

#[derive(Debug, Clone)]
pub struct LateralMesh {
    pub name: String,
    pub area: String,
    /// Zero-based schematic node, distinct from the hydraulic cross-section index.
    pub node: usize,
    pub coefficient: f32,
    pub maximum_submergence: f32,
    /// Native saved segment boundaries.
    pub stations: Vec<f32>,
    /// River section and station pairs on the default output map.
    pub output_headwater: Vec<(usize, f32)>,
    pub report_station: f32,
    pub headwater_sections: Vec<usize>,
    pub headwater_stations: Vec<f32>,
    pub tailwater_points: Vec<usize>,
    pub tailwater_stations: Vec<f32>,
    pub pieces: Vec<LateralPiece>,
    /// Evaluate each crest piece whole instead of splitting it at its tailwater midpoint.
    /// Native results match whole pieces when 1D-2D sweeps are configured and midpoint halves
    /// otherwise.
    pub whole_pieces: bool,
    /// The plan's 1D-2D weir submergence decay exponent (1 when the plan does not carry it):
    /// HEC-RAS 7.0.2 raises each crest piece's submergence factor to it (BaldEagle p13, at 3).
    pub decay: f32,
    /// One circular culvert group through the structure into the 2D area, if any. It discharges
    /// into the receiving cell of the tailwater interval holding its barrel station.
    pub(crate) culvert: Option<crate::lateral_culvert::Group>,
    /// One prescribed sluice-gate group through the structure into the 2D area, if any, and the
    /// gravity it is solved with. Each opening discharges into the receiving cell of the
    /// tailwater interval holding its station.
    pub(crate) gate: Option<(crate::lateral_gate::Group, f32)>,
}

/// One step's state of a lateral gate group into a 2D area. The caller sets one tailwater per
/// opening (the stage of the cell it discharges into) before the step; the step writes each
/// opening's flow (cfs, positive into the mesh) and the group's reported values: total flow,
/// opening, headwater and tailwater stages at the last opening, mean flowing area and
/// flow-weighted submergence.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshGate {
    pub tailwater: Vec<f32>,
    pub flows: Vec<f32>,
    pub values: [f32; 6],
}

/// One step's state of a lateral culvert into a 2D area. The caller sets the tailwater (the
/// outlet cell's stage) before the step; the step writes `values`: culvert flow (cfs, positive
/// into the mesh), headwater stage, tailwater stage and the headwater and tailwater velocities.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MeshCulvert {
    pub tailwater: f32,
    pub values: [f32; 5],
}

#[derive(Debug, Clone)]
pub struct LateralPiece {
    pub station: [f32; 2],
    /// Crest elevations from the native crest-table chord at each piece endpoint.
    pub crest: [f32; 2],
    /// Native crest-table chord `[slope, intercept]` for the table interval holding this piece.
    pub line: [f32; 2],
    /// Native crest-table elevations at the piece ends, used by the wetted pre-check.
    pub crest_ends: [f32; 2],
    pub headwater_ends: [usize; 2],
    /// Downstream interpolation fraction at each piece endpoint.
    pub headwater_weights: [f32; 2],
    pub tailwater_points: [usize; 2],
    /// Index in the saved segments, which can contain several hydraulic pieces.
    pub segment: usize,
    /// The headwater section pair straddles a river bridge or other in-reach structure. HEC-RAS
    /// 7.0.2 passes no flow over such a piece (BaldEagle p13 RS 21200, whose last segment lies
    /// between RS 15496 and RS 14914 across the bridge at RS 15127).
    pub across_structure: bool,
}

impl LateralPiece {
    /// Return discharge, the upstream stage derivative and submergence for this crest piece.
    pub fn hydraulics(
        &self,
        stages: &[f32],
        tailwater: Option<f32>,
        coefficient: f32,
    ) -> (f32, f32, f32) {
        if self.across_structure {
            return (0.0, 0.0, 0.0);
        }
        let [upstream, downstream] = self.headwater_ends;
        let left = stages[upstream];
        let change = stages[downstream] - left;
        let headwater = self.headwater_weights.map(|weight| left + weight * change);
        crate::lateral_weir::mesh_discharge(
            self.station,
            self.crest,
            headwater,
            tailwater,
            coefficient,
        )
    }
}

/// One weir evaluation: the wetted part of a crest piece or of one of its halves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeirCall {
    pub start: f32,
    pub end: f32,
    /// Headwater stage minus chord crest elevation at each call end.
    pub head: [f32; 2],
}

/// The weir evaluations for one crest piece and the stations they report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeirCalls {
    pub calls: Vec<WeirCall>,
    /// `[start, end]` of each half that passed the wetted pre-check, after any
    /// wetted-end crossing. Native reports the first start as `Weir Sta US` and the last end
    /// as `Weir Sta DS`.
    pub reported: Vec<[f32; 2]>,
}

/// Intersect the water line and crest line through the same two stations.
///
/// Every difference is formed in float32 relative to `(x0, hw0)`; the products are exact in
/// float64, which reproduces the native float32 stations. It returns `None` for parallel
/// lines.
fn water_crest_crossing(x: [f32; 2], water: [f32; 2], crest: [f32; 2]) -> Option<(f32, f32)> {
    let run = f64::from(x[1] - x[0]);
    let rise = f64::from(water[1] - water[0]);
    let below = [crest[0] - water[0], crest[1] - water[0]].map(f64::from);
    let denominator = rise + (below[0] - below[1]);
    if denominator == 0.0 {
        return None;
    }
    let along = if run == 0.0 {
        0.0
    } else {
        ((run * below[0]) / denominator) as f32
    };
    let up = ((rise * below[0]) / denominator) as f32;
    Some((along + x[0], up + water[0]))
}

impl LateralMesh {
    /// The culvert group's name, when the structure has one.
    pub fn culvert_name(&self) -> Option<&str> {
        self.culvert.as_ref().map(|group| group.name.as_str())
    }

    /// The culvert's barrel station along the crest (the mean of its barrels).
    pub fn culvert_station(&self) -> Option<f32> {
        self.culvert.as_ref().map(|group| group.station)
    }

    /// The saved segment that holds the culvert barrels.
    pub fn culvert_segment(&self) -> Option<usize> {
        self.culvert.as_ref().map(|group| group.segment)
    }

    /// The culvert's values before the first step: no flow, and the inlet and outlet inverts as
    /// the headwater and tailwater stages (as HEC-RAS 7.0.2 writes the first row).
    pub fn culvert_start_values(&self) -> Option<[f32; 5]> {
        self.culvert.as_ref().map(|group| {
            let [inlet, outlet] = group.inverts();
            [0.0, inlet, outlet, 0.0, 0.0]
        })
    }

    /// The gate group's name, when the structure has one.
    pub fn gate_name(&self) -> Option<&str> {
        self.gate.as_ref().map(|(group, _)| group.name.as_str())
    }

    /// The crest station of each gate opening, in source order (empty without a gate group).
    pub fn gate_stations(&self) -> Vec<f32> {
        self.gate
            .as_ref()
            .map_or_else(Vec::new, |(group, _)| group.stations().collect())
    }

    /// The crest span of each gate opening, in source order: the opening discharges into the
    /// tailwater cells this span crosses (see `lateral_gate::Group::opening_spans`).
    pub fn gate_spans(&self) -> Vec<[f32; 2]> {
        self.gate
            .as_ref()
            .map_or_else(Vec::new, |(group, _)| group.opening_spans().collect())
    }

    /// The gate group's invert elevation, when the structure has one.
    pub fn gate_invert(&self) -> Option<f32> {
        self.gate.as_ref().map(|(group, _)| group.invert())
    }

    /// The saved segment holding each gate opening, in source order.
    pub fn gate_segments(&self) -> Vec<usize> {
        self.gate
            .as_ref()
            .map_or_else(Vec::new, |(group, _)| group.segments().collect())
    }

    /// The gate group's values before the first step, as HEC-RAS 7.0.2 writes the first row:
    /// no flow or area, the opening, and no stages or submergence.
    pub fn gate_start_values(&self) -> Option<[f32; 6]> {
        self.gate
            .as_ref()
            .map(|(group, _)| closed_gate_values(group.opening_at(0.0)))
    }

    /// The reach section each culvert or gate flow leaves from: the upstream section of the
    /// crest piece holding `station`.
    pub fn control_section(&self, station: f32) -> usize {
        self.piece_at(station).headwater_ends[0]
    }

    fn piece_at(&self, x: f32) -> &LateralPiece {
        self.pieces
            .iter()
            .find(|piece| piece.station[0] <= x && x <= piece.station[1])
            .unwrap_or(&self.pieces[self.pieces.len() - 1])
    }

    /// The reach water surface at crest station `x`, on the headwater line of the piece holding
    /// it.
    fn stage_at(&self, stages: &[f32], x: f32) -> f32 {
        let piece = self.piece_at(x);
        let [slope, intercept] = self.water_line(piece, stages);
        slope * x + intercept
    }

    /// Each gate opening's discharge into the mesh and its derivative with respect to the reach
    /// stage, offered to `apply` by opening index, and the group's reported values, for reach
    /// `stages`, one outlet-cell `tailwater` per opening and the boundary `hour`. A closed gate
    /// reports no stages or submergence.
    pub(crate) fn gate_flow(
        &self,
        stages: &[f32],
        tailwater: &[f32],
        hour: f32,
        mut apply: impl FnMut(usize, f32, f32),
    ) -> Result<Option<[f32; 6]>, Refusal> {
        let Some((group, gravity)) = &self.gate else {
            return Ok(None);
        };
        if tailwater.len() != group.opening_count() {
            return Err(Refusal::invalid("lateral gate tailwater shape"));
        }
        let values = group.evaluate_openings(
            hour,
            *gravity,
            |i| tailwater[i],
            |_, x| self.stage_at(stages, x),
            |i, _, response| apply(i, response.discharge, response.river_slope),
        )?;
        Ok(Some(if values[1] == 0.0 {
            closed_gate_values(0.0)
        } else {
            values
        }))
    }

    /// The culvert's discharge into the mesh, its derivative with respect to the reach stage,
    /// and its reported values, for reach `stages` and outlet-cell `tailwater`.
    pub(crate) fn culvert_flow(
        &self,
        stages: &[f32],
        tailwater: f32,
    ) -> Result<Option<(f32, f32, [f32; 5])>, Refusal> {
        let Some(group) = &self.culvert else {
            return Ok(None);
        };
        let (transfer, values) = group.evaluate(tailwater, |x| self.stage_at(stages, x), |_| {})?;
        Ok(Some((transfer.discharge, transfer.river_slope, values)))
    }

    /// Headwater line `[slope, intercept]` of the section pair holding the piece start.
    pub fn water_line(&self, piece: &LateralPiece, stages: &[f32]) -> [f32; 2] {
        let i = self
            .headwater_stations
            .partition_point(|&station| station <= piece.station[0])
            - 1;
        let [x0, x1] = [self.headwater_stations[i], self.headwater_stations[i + 1]];
        let [z0, z1] = piece.headwater_ends.map(|section| stages[section]);
        let slope = (z0 - z1) / (x0 - x1);
        [slope, z0 - x0 * slope]
    }

    /// Midpoint of the tailwater face-point interval holding the piece start.
    pub fn middle(&self, piece: &LateralPiece) -> Option<f32> {
        let j = self
            .tailwater_stations
            .partition_point(|&station| station <= piece.station[0])
            .saturating_sub(1);
        self.tailwater_stations
            .get(j..j + 2)
            .map(|pair| 0.5 * (pair[0] + pair[1]))
    }

    /// Evaluate a crest piece using the headwater line of its source section pair.
    ///
    /// The piece is split at its tailwater midpoint. Each half is evaluated only when it passes
    /// the wetted pre-check against the piece-end crest elevations.
    pub fn hydraulics(
        &self,
        piece: &LateralPiece,
        stages: &[f32],
        tailwater: Option<f32>,
    ) -> (f32, f32, f32) {
        self.hydraulics_with(piece, stages, tailwater, |_| tailwater)
    }

    /// [`Self::hydraulics`] for piece `index`, with every piece's receiving-cell stage in
    /// `tails` (None when dry). Each evaluated half takes the tailwater at its centre, linear
    /// between the receiving cells' stages, each held at the midpoint of its tailwater
    /// face-point interval (see [`Self::tailwater_at`]).
    pub fn hydraulics_in(
        &self,
        index: usize,
        stages: &[f32],
        tails: &[Option<f32>],
    ) -> (f32, f32, f32) {
        let piece = &self.pieces[index];
        self.hydraulics_with(piece, stages, tails[index], |x| {
            self.tailwater_at(index, 0.5 * (x[0] + x[1]), tails)
        })
    }

    fn hydraulics_with(
        &self,
        piece: &LateralPiece,
        stages: &[f32],
        own: Option<f32>,
        tail: impl Fn([f32; 2]) -> Option<f32>,
    ) -> (f32, f32, f32) {
        let mut total = (0.0f32, 0.0f32, 0.0f32);
        if piece.across_structure {
            return total;
        }
        let line = self.water_line(piece, stages);
        for x in self.halves(piece) {
            if !self.passes(piece, line, x, own) {
                continue;
            }
            let (q, derivative, ratio) = crate::lateral_weir::mesh_discharge_line(
                x,
                piece.line,
                line,
                tail(x),
                self.coefficient,
                None,
                self.decay,
            );
            total = (total.0 + q, total.1 + derivative, total.2.max(ratio));
        }
        total
    }

    /// Index of the tailwater face-point interval holding station `x`.
    fn interval(&self, x: f32) -> usize {
        self.tailwater_stations
            .partition_point(|&station| station <= x)
            .saturating_sub(1)
    }

    /// The tailwater at crest station `x` of piece `index`: linear between the stage of the
    /// piece's receiving cell, held at the midpoint of its tailwater interval, and the stage of
    /// the neighbouring interval's cell on the side of `x`, held at that interval's midpoint.
    /// A dry or missing neighbour leaves the piece's own cell stage.
    ///
    /// HEC-RAS 7.0.2 splits a crest piece at its interval midpoint for this reason. With the
    /// rule, BaldEagle p13's RS 74000 segment 11 enters submergence within 0.007 cfs of native
    /// (78.4575 against 78.4511 cfs at 31 h, where the receiving cell's own stage gives 78.2017).
    pub fn tailwater_at(&self, index: usize, x: f32, tails: &[Option<f32>]) -> Option<f32> {
        let own = tails[index]?;
        let mid = |k: usize| {
            self.tailwater_stations
                .get(k..k + 2)
                .map(|pair| 0.5 * (pair[0] + pair[1]))
        };
        let j = self.interval(self.pieces[index].station[0]);
        let Some(m) = mid(j) else {
            return Some(own);
        };
        let k = if x < m { j.checked_sub(1) } else { Some(j + 1) };
        let Some((k, mk)) = k.and_then(|k| mid(k).map(|mk| (k, mk))) else {
            return Some(own);
        };
        let neighbour = self
            .pieces
            .iter()
            .position(|piece| self.interval(piece.station[0]) == k)
            .and_then(|i| tails[i]);
        Some(neighbour.map_or(own, |other| (other - own) * (x - m) / (mk - m) + own))
    }

    /// The piece, or its two halves when the tailwater midpoint lies strictly inside it.
    fn halves(&self, piece: &LateralPiece) -> Vec<[f32; 2]> {
        let [a, b] = piece.station;
        if self.whole_pieces {
            return vec![[a, b]];
        }
        match self.middle(piece).filter(|&m| a < m && m < b) {
            Some(m) => vec![[a, m], [m, b]],
            None => vec![[a, b]],
        }
    }

    /// Wetted pre-check: the larger headwater or tailwater stage must exceed the
    /// piece-end crest elevation at one end of the half.
    fn passes(
        &self,
        piece: &LateralPiece,
        [slope, intercept]: [f32; 2],
        x: [f32; 2],
        tailwater: Option<f32>,
    ) -> bool {
        let reach = x.map(|x| {
            let stage = slope * x + intercept;
            tailwater.map_or(stage, |tail| stage.max(tail))
        });
        x[1] > x[0] && (reach[0] > piece.crest_ends[0] || reach[1] > piece.crest_ends[1])
    }

    /// Wetted free-flow evaluations for a crest piece, in station order, after the piece is
    /// split at its tailwater midpoint.
    ///
    /// The pre-check compares each half's larger headwater or tailwater stage at each end with
    /// the piece-end crest elevations, not the half's chord. A half that passes this pre-check
    /// updates the reported stations even when the chord then finds it dry (as native
    /// reports).
    pub fn weir_calls(
        &self,
        piece: &LateralPiece,
        stages: &[f32],
        tailwater: Option<f32>,
    ) -> WeirCalls {
        let mut result = WeirCalls::default();
        if piece.across_structure {
            return result;
        }
        let line = self.water_line(piece, stages);
        let [slope, intercept] = line;
        for mut x in self.halves(piece) {
            if !self.passes(piece, line, x, tailwater) {
                continue;
            }
            let mut water = x.map(|x| slope * x + intercept);
            let mut crest = x.map(|x| piece.line[0] * x + piece.line[1]);
            if water[0] <= crest[0] && water[1] <= crest[1] {
                result.reported.push(x);
                continue;
            }
            if (water[0] < crest[0] || water[1] < crest[1])
                && let Some((station, stage)) = water_crest_crossing(x, water, crest)
            {
                let end = usize::from(crest[0] <= water[0]);
                x[end] = station;
                water[end] = stage;
                crest[end] = stage;
            }
            result.reported.push(x);
            result.calls.push(WeirCall {
                start: x[0],
                end: x[1],
                head: [water[0] - crest[0], water[1] - crest[1]],
            });
        }
        result
    }
}

/// A gate group's row with no flow: HEC-RAS 7.0.2 writes `[0, opening, NaN, NaN, 0, NaN]`.
fn closed_gate_values(opening: f32) -> [f32; 6] {
    [0.0, opening, f32::NAN, f32::NAN, 0.0, f32::NAN]
}

#[derive(Default)]
struct Connectivity {
    headwater: Vec<(String, f32)>,
    tailwater: Vec<(String, f32)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    model: &Model,
    assembler: &Assembler,
    system: &mut SkylineSystem,
    theta: f32,
    hour: f32,
    tailwater: &[Vec<Option<f32>>],
    transfers: &mut [Vec<f32>],
    culverts: &mut [MeshCulvert],
    gates: &mut [MeshGate],
) -> Result<(), Refusal> {
    let mut segments = vec![[0.0f32; 2]; model.net.nodes];
    for ((weir, tailwater), transfers) in model.mesh_laterals.iter().zip(tailwater).zip(transfers) {
        for ((index, piece), transfer) in weir.pieces.iter().enumerate().zip(transfers.iter_mut()) {
            let upstream = piece.headwater_ends[0];
            let (q, slope, _) = weir.hydraulics_in(index, &assembler.z, tailwater);
            *transfer = q;
            segments[upstream][0] += q;
            segments[upstream][1] += slope;
        }
    }
    // Each culvert leaves the reach at the upstream section of the piece holding its barrels.
    let mut slots = culverts.iter_mut();
    for weir in &model.mesh_laterals {
        let Some(station) = weir.culvert_station() else {
            continue;
        };
        let slot = slots
            .next()
            .ok_or_else(|| Refusal::invalid("missing lateral culvert state"))?;
        let Some((q, slope, values)) = weir.culvert_flow(&assembler.z, slot.tailwater)? else {
            continue;
        };
        slot.values = values;
        let upstream = weir.control_section(station);
        segments[upstream][0] += q;
        segments[upstream][1] += slope;
    }
    // Each gate opening leaves the reach the same way, at the piece holding its station.
    let mut slots = gates.iter_mut();
    for weir in &model.mesh_laterals {
        if weir.gate.is_none() {
            continue;
        }
        let slot = slots
            .next()
            .ok_or_else(|| Refusal::invalid("missing lateral gate state"))?;
        let stations = weir.gate_stations();
        if slot.flows.len() != stations.len() {
            return Err(Refusal::invalid("lateral gate flow shape"));
        }
        let flows = &mut slot.flows;
        let values = weir.gate_flow(&assembler.z, &slot.tailwater, hour, |i, q, slope| {
            flows[i] = q;
            let upstream = weir.control_section(stations[i]);
            segments[upstream][0] += q;
            segments[upstream][1] += slope;
        })?;
        if let Some(values) = values {
            slot.values = values;
        }
    }
    let half_stability = 0.5 * model.mesh_lateral_stability;
    for (section, [q, slope]) in segments.into_iter().enumerate() {
        if q != 0.0 || slope != 0.0 {
            let row = model.net.col_z(section);
            let dx = assembler.segment_length(model, section);
            system.rhs[row - 1] -= q / dx;
            let diagonal = (slope * half_stability) * theta / dx;
            for slot in assembler.continuity_stage_slots(section) {
                system.a[slot] += diagonal;
            }
        }
    }
    Ok(())
}

fn unsupported(detail: impl Into<String>) -> Refusal {
    Refusal::unsupported("structure.lateral_to_2d", detail, "P4C")
}

fn coupled_bridges(detail: impl Into<String>) -> Refusal {
    Refusal::unsupported("geometry.coupled_bridges", detail, "P4C")
}

/// Whether a `Geometry/Structures/Attributes` row (fields in the order read by [`read`], the
/// type first) is a river bridge. The finite-difference reach rates bridges itself.
fn is_bridge_row(fields: &[String]) -> bool {
    fields.first().is_some_and(|kind| kind == "Bridge")
}

/// Whether a structure row (fields in the order read by [`read`]) is a lateral weir into a
/// storage-area pool. Such rows belong to the 1D lateral-weir reader.
fn is_pool_row(fields: &[String]) -> bool {
    fields.first().is_some_and(|kind| kind == "Lateral")
        && fields.get(3).is_some_and(|ds| ds == "SA")
}

/// The lateral-weir checks that bridge rows cannot pass: a lateral exchanges flow with the mesh
/// from the water surface (`Use WS for Weir Reference` = 1) with no Hager coefficient or
/// pilot flow, while a bridge row carries 0 and no weir settings of that kind.
fn plain_water_surface_weirs(
    bridge: &[bool],
    reference: &[f64],
    hagers: &[f32],
    pilot: &[f32],
) -> bool {
    bridge.iter().zip(reference).zip(hagers).zip(pilot).all(
        |(((&bridge, &reference), hagers), pilot)| {
            bridge || (reference == 1.0 && hagers.is_nan() && (pilot.is_nan() || *pilot == 0.0))
        },
    )
}

/// Schematic nodes (0-based) of the `Bridge` rows of the structure attribute table, in table
/// order. [`read`] skips these rows; the model checks them against the crossings it rates.
pub(crate) fn bridge_nodes(bundle: &Bundle) -> Result<Vec<usize>, Refusal> {
    let h = &bundle.h5;
    if h.shape(ATTRIBUTES)?.is_none() {
        return Ok(Vec::new());
    }
    let kinds = h.compound_strings(ATTRIBUTES, &["Type"])?;
    let nodes = h.compound_number(ATTRIBUTES, "SNN ID")?;
    if kinds.len() != nodes.len() {
        return Err(Refusal::invalid(
            "lateral metadata does not match the structure count",
        ));
    }
    kinds
        .iter()
        .zip(nodes)
        .filter(|(fields, _)| is_bridge_row(fields))
        .map(|(_, node)| {
            index(node, "SNN ID")?
                .checked_sub(1)
                .ok_or_else(|| Refusal::invalid("bridge SNN ID lies outside NODE2IBC"))
        })
        .collect()
}

fn index(value: f64, key: &str) -> Result<usize, Refusal> {
    if !value.is_finite() || value < 0.0 || value > i32::MAX as f64 || value.fract() != 0.0 {
        return Err(Refusal::invalid(format!("invalid {key} index: {value}")));
    }
    Ok(value as usize)
}

/// The connectivity table at `path`, one entry per structure. With `text_stations` each station
/// is taken as the execution text holds it.
fn connectivity(
    h: &H5,
    path: &str,
    count: usize,
    text_stations: bool,
) -> Result<Vec<Connectivity>, Refusal> {
    let side = h.compound_strings(path, &["HW/TW", "RS/FP"])?;
    let structure = h.compound_number(path, "SID")?;
    let mut stations = h.compound_f32(path, "Station")?;
    if text_stations {
        stations
            .iter_mut()
            .for_each(|x| *x = execution_text_station(*x));
    }
    let mut result: Vec<_> = (0..count).map(|_| Connectivity::default()).collect();
    for ((fields, sid), station) in side.into_iter().zip(structure).zip(stations) {
        let row = result
            .get_mut(index(sid, "connectivity SID")?)
            .ok_or_else(|| Refusal::invalid(format!("{path}: unknown structure {sid}")))?;
        let points = match fields[0].as_str() {
            "HW" => &mut row.headwater,
            "TW" => &mut row.tailwater,
            side => return Err(Refusal::invalid(format!("{path}: invalid side {side:?}"))),
        };
        points.push((fields[1].clone(), station));
    }
    Ok(result)
}

fn covers<T>(points: &[(T, f32)], first: f32, last: f32) -> bool {
    points.len() >= 2
        && points.iter().all(|(_, station)| station.is_finite())
        && points.windows(2).all(|pair| pair[0].1 < pair[1].1)
        && points[0].1 <= first
        && points[points.len() - 1].1 >= last
}

fn headwater_sections(
    points: &[(String, f32)],
    reach: &[String],
    xs: &[[String; 4]],
) -> Result<Vec<(usize, f32)>, Refusal> {
    points
        .iter()
        .map(|(rs, station)| {
            xs.iter()
                .position(|section| section[..2] == *reach && section[2] == *rs)
                .map(|section| (section, *station))
                .ok_or_else(|| Refusal::invalid(format!("unknown lateral cross section {rs:?}")))
        })
        .collect()
}

fn insert_cuts(cuts: &mut Vec<f32>, stations: impl Iterator<Item = f32>, first: f32, last: f32) {
    cuts.extend(stations.filter(|&station| first < station && station < last));
    cuts.sort_unstable_by(f32::total_cmp);
    cuts.dedup();
}

/// A connectivity station as HEC-RAS receives it. The execution text holds it in an
/// eight-character field, with as many decimals as fit and no leading zero.
pub(crate) fn execution_text_station(station: f32) -> f32 {
    (0..8_usize)
        .rev()
        .map(|decimals| {
            let text = format!("{:.*}", decimals, f64::from(station));
            if let Some(rest) = text.strip_prefix("0.") {
                format!(".{rest}")
            } else if let Some(rest) = text.strip_prefix("-0.") {
                format!("-.{rest}")
            } else {
                text
            }
        })
        .find(|text| text.len() <= 8)
        .and_then(|text| text.parse().ok())
        .unwrap_or(station)
}

/// Elevation at `x` between `(x1, y1)` and `(x2, y2)`, anchored at the second point.
fn crest_interp(x1: f32, x2: f32, x: f32, y1: f32, y2: f32) -> f32 {
    if x2 == x1 {
        return (y1 + y2) * 0.5;
    }
    (((x2 - x) * (y2 - y1)) / (x1 - x2)) + y2
}

/// Build the crest table the run uses (it reproduces the native reported crest stations).
///
/// Starting from the centerline profile, it inserts the interior default headwater stations
/// and then the interior tailwater stations one at a time. Each new elevation is interpolated
/// between the current neighbors, so earlier rounded insertions feed later ones.
fn native_crest_table(crest: &[[f32; 2]], headwater: &[f32], tailwater: &[f32]) -> Vec<[f32; 2]> {
    let mut table = crest.to_vec();
    let interior = |list: &[f32]| {
        list.get(1..list.len().saturating_sub(1))
            .unwrap_or(&[])
            .to_vec()
    };
    for station in interior(headwater).into_iter().chain(interior(tailwater)) {
        if table.iter().any(|row| row[0] == station) {
            continue;
        }
        let k = table.partition_point(|row| row[0] < station);
        if k == 0 || k == table.len() {
            continue;
        }
        let [[x1, y1], [x2, y2]] = [table[k - 1], table[k]];
        table.insert(k, [station, crest_interp(x1, x2, station, y1, y2)]);
    }
    table
}

/// Chord through consecutive crest-table points, and those points'
/// elevations.
fn table_line(table: &[[f32; 2]], station: f32) -> ([f32; 2], [f32; 2]) {
    let i = table
        .partition_point(|row| row[0] <= station)
        .clamp(1, table.len() - 1)
        - 1;
    let [[x1, y1], [x2, y2]] = [table[i], table[i + 1]];
    let slope = (y1 - y2) / (x1 - x2);
    ([slope, y1 - slope * x1], [y1, y2])
}

fn split_crest(
    crest: &[[f32; 2]],
    stations: &[f32],
    headwater: &[(usize, f32)],
    tailwater: &[(usize, f32)],
    default_headwater: &[f32],
) -> Vec<LateralPiece> {
    let tailwater_stations: Vec<f32> = tailwater.iter().map(|point| point.1).collect();
    let table = native_crest_table(crest, default_headwater, &tailwater_stations);
    let first = stations[0];
    let last = stations[stations.len() - 1];
    let mut cuts = stations.to_vec();
    insert_cuts(
        &mut cuts,
        crest
            .iter()
            .map(|row| row[0])
            .chain(headwater.iter().map(|point| point.1)),
        first,
        last,
    );
    cuts.windows(2)
        .map(|cut| {
            let station = [cut[0], cut[1]];
            let left = station[0];
            let (line, crest_ends) = table_line(&table, left);
            let hw = headwater.partition_point(|point| point.1 <= left) - 1;
            let [(i, x0), (j, x1)] = [headwater[hw], headwater[hw + 1]];
            let tw = tailwater.partition_point(|point| point.1 <= left) - 1;
            LateralPiece {
                station,
                crest: station.map(|x| line[0] * x + line[1]),
                line,
                crest_ends,
                headwater_ends: [i, j],
                headwater_weights: station.map(|x| (x - x0) / (x1 - x0)),
                tailwater_points: [tailwater[tw].0, tailwater[tw + 1].0],
                segment: stations.partition_point(|&value| value <= left) - 1,
                across_structure: false,
            }
        })
        .collect()
}

/// Reads the crest and receiver geometry independently of the river solver.
pub fn read_geometry(bundle: &Bundle, xs: &[[String; 4]]) -> Result<Vec<LateralMesh>, Refusal> {
    let (_, sections) = bundle.h5.i32_array(&format!("{SCHEMATIC}/ICS2NODE"))?;
    let mut section_nodes = std::collections::BTreeSet::new();
    for node in sections.into_iter().take(xs.len()) {
        let node = usize::try_from(node)
            .ok()
            .and_then(|node| node.checked_sub(1))
            .ok_or_else(|| Refusal::invalid("invalid cross-section schematic node"))?;
        if !section_nodes.insert(node) {
            return Err(Refusal::invalid("duplicate cross-section schematic node"));
        }
    }
    if section_nodes.len() != xs.len() {
        return Err(Refusal::invalid("missing cross-section schematic nodes"));
    }
    read(bundle, xs, |node| section_nodes.contains(&node), None)
}

/// Read the lateral structures into 2D areas. With `culvert_gravity` a lateral may carry one
/// circular culvert group into its area (solved with that gravity); without it a culvert group
/// refuses the plan.
pub(crate) fn read(
    bundle: &Bundle,
    xs: &[[String; 4]],
    schematic_is_section: impl Fn(usize) -> bool,
    culvert_gravity: Option<f32>,
) -> Result<Vec<LateralMesh>, Refusal> {
    let h = &bundle.h5;
    let Some(shape) = h.shape(ATTRIBUTES)? else {
        return Ok(Vec::new());
    };
    let &[count] = shape.as_slice() else {
        return Err(Refusal::invalid(
            "invalid lateral structure attributes shape",
        ));
    };
    if count == 0 {
        return Ok(Vec::new());
    }
    if fast_unsteady_bundle::breach::requires_routing(bundle) {
        return Err(unsupported("active breach data in lateral-to-2D plan"));
    }

    let count = usize::try_from(count).map_err(|_| Refusal::invalid("too many structures"))?;
    let decay = match bundle
        .summary
        .plan_parameters
        .get("1D-2D Weir Flow Submergence Decay Exponent")
    {
        None => 1.0,
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| Refusal::invalid("invalid 1D-2D weir submergence decay exponent"))?,
    };
    let names = h.compound_strings(
        ATTRIBUTES,
        &[
            "Type",
            "Mode",
            "US Type",
            "DS Type",
            "Weir Shape",
            "River",
            "Reach",
            "RS",
            "US River",
            "US Reach",
            "US RS",
            "DS SA/2D",
        ],
    )?;
    let areas = h.compound_strings("Geometry/2D Flow Areas/Attributes", &["Name"])?;
    if areas.is_empty() || areas.iter().any(|area| area[0].is_empty()) {
        return Err(unsupported("lateral exchange requires named 2D areas"));
    }
    let forbidden = [
        "Culverts Flap Gates",
        "Use 2D for Overflow",
        "Use Velocity into 2D",
        "Use RC Family",
        "Use Override HTabIBCurves",
        "LW Span Multiple",
    ];
    for field in forbidden {
        if h.compound_number(ATTRIBUTES, field)?
            .iter()
            .any(|&value| value != 0.0)
        {
            return Err(unsupported(format!("active lateral control {field}")));
        }
    }
    // River bridges that the finite-difference reach rates itself share the table with the
    // laterals. They are not exchanged with the mesh, so the lateral-weir checks skip them.
    // Lateral weirs into storage-area pools are the 1D lateral-weir reader's; this reader only
    // accounts for their schematic nodes.
    let pool_rows: Vec<bool> = names.iter().map(|fields| is_pool_row(fields)).collect();
    let bridge_rows: Vec<bool> = names
        .iter()
        .zip(&pool_rows)
        .map(|(fields, &pool)| pool || is_bridge_row(fields))
        .collect();
    // A culvert group or a gate group is read only on a lateral into a 2D area, and only when
    // the caller solves lateral controls. A lateral carries at most one of them.
    let culvert_groups = h.compound_number(ATTRIBUTES, "Culvert Groups")?;
    let gate_groups = h.compound_number(ATTRIBUTES, "Gate Groups")?;
    if culvert_groups.len() != count || gate_groups.len() != count {
        return Err(Refusal::invalid(
            "lateral metadata does not match the structure count",
        ));
    }
    for (field, groups) in [
        ("Culvert Groups", &culvert_groups),
        ("Gate Groups", &gate_groups),
    ] {
        if groups
            .iter()
            .zip(&bridge_rows)
            .any(|(&groups, &other)| groups != 0.0 && (other || culvert_gravity.is_none()))
        {
            return Err(unsupported(format!("active lateral control {field}")));
        }
    }
    if let Some(id) = (0..count).find(|&id| {
        !bridge_rows[id]
            && (gate_groups[id] > 1.0 || (gate_groups[id] != 0.0 && culvert_groups[id] != 0.0))
    }) {
        return Err(Refusal::unsupported(
            "structure.lateral_gate_to_2d",
            format!(
                "lateral structure {} into a 2D area with {} gate group(s) and {} culvert group(s) (qualified: one gate group, or one culvert group)",
                id + 1,
                gate_groups[id],
                culvert_groups[id]
            ),
            "P4C",
        ));
    }
    let reference = h.compound_number(ATTRIBUTES, "Use WS for Weir Reference")?;
    let hagers = h.compound_f32(ATTRIBUTES, "Hagers Weir Coef")?;
    let pilot = h.compound_f32(ATTRIBUTES, "Pilot Flow")?;
    if [reference.len(), hagers.len(), pilot.len()]
        .iter()
        .any(|&len| len != count)
    {
        return Err(Refusal::invalid(
            "lateral metadata does not match the structure count",
        ));
    }
    if !plain_water_surface_weirs(&bridge_rows, &reference, &hagers, &pilot) {
        return Err(unsupported(
            "lateral exchange requires a water-surface-referenced plain weir",
        ));
    }
    let nodes = h.compound_number(ATTRIBUTES, "SNN ID")?;
    let coefficients = h.compound_f32(ATTRIBUTES, "Weir Coef")?;
    let submergence = h.compound_f32(ATTRIBUTES, "Weir Max Submergence")?;
    let override_hw = h.compound_number(ATTRIBUTES, "Use Override HW Connectivity")?;
    let override_tw = h.compound_number(ATTRIBUTES, "Use Override TW Connectivity")?;
    if override_hw
        .iter()
        .chain(&override_tw)
        .any(|&value| value != 0.0 && value != 1.0)
    {
        return Err(Refusal::invalid(
            "invalid lateral connectivity override flag",
        ));
    }
    let text_stations = crate::LateralWeirSwitches::from_env()
        .map_err(Refusal::invalid)?
        .text_stations;
    let default = connectivity(h, DEFAULT, count, text_stations)?;
    let overrides = override_hw
        .iter()
        .chain(&override_tw)
        .any(|&value| value == 1.0)
        .then(|| connectivity(h, OVERRIDE, count, text_stations))
        .transpose()?;
    let start = h.compound_number(TABLES, "Centerline Profile (Index)")?;
    let length = h.compound_number(TABLES, "Centerline Profile (Count)")?;
    if start.len() != count || length.len() != count || names.len() != count {
        return Err(Refusal::invalid(
            "lateral metadata does not match the structure count",
        ));
    }
    let (shape, profile) = h.f32_array(PROFILE)?;
    if !matches!(shape.as_slice(), [_, 2]) {
        return Err(Refusal::invalid("invalid lateral crest profile shape"));
    }
    let crest_table = profile.as_chunks::<2>().0;
    let (ibc_shape, node2ibc) = h.i32_array(&format!("{SCHEMATIC}/NODE2IBC"))?;
    let (ics_shape, node2ics) = h.i32_array(&format!("{SCHEMATIC}/NODE2ICS"))?;
    if ibc_shape.len() != 1 || ibc_shape != ics_shape {
        return Err(Refusal::invalid(
            "inconsistent schematic lateral node tables",
        ));
    }

    // Sections followed by a river bridge or another in-reach structure: NODE2ICS names the
    // section just upstream of each internal-boundary node.
    let structure_sections: Vec<usize> = names
        .iter()
        .zip(&nodes)
        .filter(|(fields, _)| fields.first().is_some_and(|kind| kind != "Lateral"))
        .filter_map(|(_, &node)| {
            let node = (node as usize).checked_sub(1)?;
            let section = *node2ics.get(node)?;
            usize::try_from(section).ok()?.checked_sub(1)
        })
        .collect();
    let mut result = Vec::with_capacity(count);
    let mut recognized = vec![false; node2ibc.len()];
    for (id, fields) in names.iter().enumerate() {
        if pool_rows[id] {
            let node = index(nodes[id], "SNN ID")?
                .checked_sub(1)
                .filter(|&node| node < node2ibc.len())
                .ok_or_else(|| Refusal::invalid("pool lateral SNN ID lies outside NODE2IBC"))?;
            if schematic_is_section(node) || recognized[node] || node2ibc[node] != (id + 1) as i32 {
                return Err(unsupported(format!(
                    "schematic node {} is not pool lateral structure {}",
                    node + 1,
                    id + 1
                )));
            }
            recognized[node] = true;
            continue;
        }
        if bridge_rows[id] {
            // The reach solves the bridge from its rating family. Account for its schematic
            // node so that the unrecognized-boundary check below still covers every other one.
            // The structure table and the internal-boundary table need not share an order
            // (the retained BE13b2 lists its 2D connection first in the latter), so the node only has
            // to be an unclaimed internal boundary; the model matches it to the rated crossing.
            let node = index(nodes[id], "SNN ID")?
                .checked_sub(1)
                .filter(|&node| node < node2ibc.len())
                .ok_or_else(|| Refusal::invalid("bridge SNN ID lies outside NODE2IBC"))?;
            if schematic_is_section(node) || recognized[node] || node2ibc[node] == 0 {
                return Err(coupled_bridges(format!(
                    "schematic node {} is not an internal boundary for bridge row {}",
                    node + 1,
                    id + 1
                )));
            }
            recognized[node] = true;
            continue;
        }
        if fields[..5] != ["Lateral", "Weir/Gate/Culverts", "XS", "2D", "Broad Crested"]
            || !areas.iter().any(|area| area[0] == fields[11])
            || fields[5..7] != fields[8..10]
        {
            return Err(unsupported(format!(
                "unsupported lateral structure {id}: {fields:?}"
            )));
        }
        let node = index(nodes[id], "SNN ID")?
            .checked_sub(1)
            .filter(|&node| node < node2ibc.len())
            .ok_or_else(|| Refusal::invalid("lateral SNN ID lies outside NODE2IBC"))?;
        if schematic_is_section(node) || recognized[node] || node2ibc[node] != (id + 1) as i32 {
            return Err(unsupported(format!(
                "schematic node {} is not lateral structure {}",
                node + 1,
                id + 1
            )));
        }
        let offset = index(start[id], "centerline profile offset")?;
        let count = index(length[id], "centerline profile count")?;
        let crest = offset
            .checked_add(count)
            .and_then(|end| crest_table.get(offset..end))
            .filter(|rows| rows.len() >= 2)
            .ok_or_else(|| Refusal::invalid("invalid lateral crest profile range"))?;
        let first = crest[0][0];
        let last = crest[crest.len() - 1][0];
        if first >= last
            || crest.iter().flatten().any(|value| !value.is_finite())
            || crest.windows(2).any(|row| row[0][0] > row[1][0])
        {
            return Err(Refusal::invalid("invalid lateral crest profile"));
        }

        let default = &default[id];
        let hw_points = if override_hw[id] == 1.0 {
            &overrides.as_ref().unwrap()[id].headwater
        } else {
            &default.headwater
        };
        let tw_points = if override_tw[id] == 1.0 {
            &overrides.as_ref().unwrap()[id].tailwater
        } else {
            &default.tailwater
        };
        if !covers(&default.headwater, first, last)
            || !covers(hw_points, first, last)
            || !covers(tw_points, first, last)
        {
            return Err(unsupported(
                "lateral connectivity does not cover the crest on both sides",
            ));
        }
        // A station-only HW override retains the default section axis in the native FD exchange.
        let same_sections = hw_points
            .iter()
            .map(|point| &point.0)
            .eq(default.headwater.iter().map(|point| &point.0));
        let source = if same_sections {
            &default.headwater
        } else {
            hw_points
        };
        let headwater = headwater_sections(source, &fields[8..10], xs)?;
        if headwater.windows(2).any(|pair| pair[0].0 + 1 != pair[1].0)
            || xs[headwater[0].0][2] != fields[10]
            || node2ics[node] != (headwater[0].0 + 1) as i32
        {
            return Err(unsupported(
                "lateral headwater sections do not match the schematic alias",
            ));
        }
        let tailwater = tw_points
            .iter()
            .map(|(point, station)| {
                point
                    .parse::<usize>()
                    .map(|point| (point, *station))
                    .map_err(|_| {
                        Refusal::invalid(format!(
                            "invalid lateral tailwater face-point ID {point:?}"
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if tailwater.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(Refusal::invalid("repeated lateral tailwater face point"));
        }
        let coefficient = coefficients[id];
        let maximum_submergence = submergence[id];
        if !coefficient.is_finite()
            || coefficient <= 0.0
            || !(0.0 < maximum_submergence && maximum_submergence <= 1.0)
        {
            return Err(Refusal::invalid(
                "invalid lateral weir coefficient or maximum submergence",
            ));
        }

        // Saved segment boundaries use the HW axis of the exchange: the completed default axis,
        // also under a station-only override (Muncie p03), and the override's own axis when it
        // names other sections (BaldEagle p13 RS 74000, which drops the default's last section).
        let mut stations = vec![first, last];
        insert_cuts(
            &mut stations,
            source
                .iter()
                .map(|point| point.1)
                .chain(tailwater.iter().map(|point| point.1)),
            first,
            last,
        );
        let axis_stations: Vec<f32> = source.iter().map(|point| point.1).collect();
        let mut pieces = split_crest(crest, &stations, &headwater, &tailwater, &axis_stations);
        for piece in &mut pieces {
            piece.across_structure = structure_sections.contains(&piece.headwater_ends[0]);
        }
        let output_headwater = headwater_sections(source, &fields[8..10], xs)?;
        let culvert = match culvert_gravity {
            Some(gravity) if culvert_groups[id] != 0.0 => {
                crate::lateral_culvert::read(bundle, &stations, gravity, id)?
            }
            _ => None,
        };
        let gate = match culvert_gravity {
            Some(gravity) if gate_groups[id] != 0.0 => {
                let mut groups = crate::lateral_gate::read(bundle, &stations, id)?;
                (groups.len() == 1).then(|| (groups.remove(0), gravity))
            }
            _ => None,
        };
        // HEC-RAS reports the structure's stages at the culvert barrels when it has a culvert,
        // at the mean gate-opening station when it has a gate group, and at the lowest crest
        // point otherwise.
        let report_station = match (&culvert, &gate) {
            (Some(group), _) => group.station,
            (None, Some((group, _))) => group.mean_station(),
            (None, None) => crest.iter().min_by(|a, b| a[1].total_cmp(&b[1])).unwrap()[0],
        };
        let (headwater_sections, headwater_stations) = headwater.into_iter().unzip();
        let (tailwater_points, tailwater_stations) = tailwater.into_iter().unzip();
        result.push(LateralMesh {
            name: fields[5..8].join(" "),
            area: fields[11].clone(),
            node,
            coefficient,
            maximum_submergence,
            stations,
            output_headwater,
            report_station,
            headwater_sections,
            headwater_stations,
            tailwater_points,
            tailwater_stations,
            pieces,
            whole_pieces: false,
            decay,
            culvert,
            gate,
        });
        recognized[node] = true;
    }
    if node2ibc
        .iter()
        .zip(recognized)
        .any(|(&kind, recognized)| kind != 0 && !recognized)
    {
        return Err(unsupported(
            "unrecognized internal boundary in lateral-to-2D plan",
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod bridge_rows {
    use super::{is_bridge_row, plain_water_surface_weirs};

    fn row(kind: &str) -> Vec<String> {
        [kind, "Weir/Gate/Culverts", "XS", "2D", "Broad Crested"]
            .map(String::from)
            .to_vec()
    }

    #[test]
    fn only_a_bridge_type_is_a_bridge_row() {
        assert!(is_bridge_row(&row("Bridge")));
        for other in ["Lateral", "Inline", "Connection", "Culvert", "bridge", ""] {
            assert!(!is_bridge_row(&row(other)), "{other:?}");
        }
        assert!(!is_bridge_row(&[]));
    }

    #[test]
    fn bridge_rows_are_exempt_from_the_lateral_weir_checks() {
        let nan = f32::NAN;
        // Table order of BE17b: Bridge, Lateral, Bridge. Bridges carry reference 0.
        let bridge = [true, false, true];
        let reference = [0.0, 1.0, 0.0];
        let hagers = [nan, nan, nan];
        let pilot = [nan, nan, nan];
        assert!(plain_water_surface_weirs(
            &bridge, &reference, &hagers, &pilot
        ));
        // Without the exemption the bridge rows would refuse the plan.
        assert!(!plain_water_surface_weirs(
            &[false; 3],
            &reference,
            &hagers,
            &pilot
        ));
    }

    #[test]
    fn lateral_rows_keep_every_check() {
        let nan = f32::NAN;
        let bridge = [true, false];
        let ok = |reference: [f64; 2], hagers: [f32; 2], pilot: [f32; 2]| {
            plain_water_surface_weirs(&bridge, &reference, &hagers, &pilot)
        };
        assert!(ok([0.0, 1.0], [nan, nan], [nan, 0.0]));
        assert!(
            !ok([0.0, 0.0], [nan, nan], [nan, nan]),
            "lateral without WS reference"
        );
        assert!(
            !ok([0.0, 1.0], [nan, 2.0], [nan, nan]),
            "lateral with Hager coefficient"
        );
        assert!(
            !ok([0.0, 1.0], [nan, nan], [nan, 5.0]),
            "lateral with pilot flow"
        );
        // Whatever a bridge row carries in those columns is not a lateral setting.
        assert!(ok([0.0, 1.0], [3.0, nan], [7.0, nan]));
    }
}

#[cfg(test)]
mod tests {
    use super::{LateralMesh, LateralPiece};

    /// A flat crest at 0 ft over three 10 ft tailwater intervals, one piece each, with the
    /// headwater line between sections 0 and 1.
    fn three_intervals() -> LateralMesh {
        let piece = |a: f32| LateralPiece {
            station: [a, a + 10.0],
            crest: [0.0; 2],
            line: [0.0; 2],
            crest_ends: [0.0; 2],
            headwater_ends: [0, 1],
            headwater_weights: [a / 30.0, (a + 10.0) / 30.0],
            tailwater_points: [0, 1],
            segment: 0,
            across_structure: false,
        };
        LateralMesh {
            name: String::new(),
            area: String::new(),
            node: 0,
            coefficient: 1.0,
            maximum_submergence: 1.0,
            stations: vec![0.0, 30.0],
            output_headwater: Vec::new(),
            report_station: 0.0,
            headwater_sections: vec![0, 1],
            headwater_stations: vec![0.0, 30.0],
            tailwater_points: vec![0, 1, 2, 3],
            tailwater_stations: vec![0.0, 10.0, 20.0, 30.0],
            pieces: vec![piece(0.0), piece(10.0), piece(20.0)],
            whole_pieces: false,
            decay: 1.0,
            culvert: None,
            gate: None,
        }
    }

    #[test]
    fn tailwater_is_linear_between_interval_midpoints() {
        let weir = three_intervals();
        let tails = [Some(1.0), Some(2.0), None];
        // At its own midpoint a piece sees its receiving cell's stage.
        assert_eq!(weir.tailwater_at(1, 15.0, &tails), Some(2.0));
        // Towards the wet neighbour, linear to that cell's stage at its midpoint.
        assert_eq!(weir.tailwater_at(1, 12.5, &tails), Some(1.75));
        assert_eq!(weir.tailwater_at(1, 5.0, &tails), Some(1.0));
        // Towards a dry neighbour, or past the end of the structure, the own stage.
        assert_eq!(weir.tailwater_at(1, 17.5, &tails), Some(2.0));
        assert_eq!(weir.tailwater_at(0, 2.5, &tails), Some(1.0));
        // A dry receiving cell has no tailwater.
        assert_eq!(weir.tailwater_at(2, 25.0, &tails), None);
    }

    #[test]
    fn a_piece_across_a_river_structure_passes_no_flow() {
        let mut weir = three_intervals();
        let stages = [10.0_f32, 10.0];
        let tails = [Some(1.0), Some(2.0), None];
        let (q, _, _) = weir.hydraulics_in(1, &stages, &tails);
        assert!(q > 0.0);
        assert!(weir.pieces[1].hydraulics(&stages, Some(2.0), 1.0).0 > 0.0);
        weir.pieces[1].across_structure = true;
        assert_eq!(weir.hydraulics_in(1, &stages, &tails), (0.0, 0.0, 0.0));
        assert_eq!(
            weir.pieces[1].hydraulics(&stages, Some(2.0), 1.0),
            (0.0, 0.0, 0.0)
        );
        assert!(
            weir.weir_calls(&weir.pieces[1], &stages, Some(2.0))
                .calls
                .is_empty()
        );
    }

    #[test]
    fn execution_text_station_fills_eight_characters() {
        for (stored, text) in [
            (12.345678_f32, 12.34568_f32),
            (f32::from_bits(265.1234_f32.to_bits() + 1), 265.1234),
            (1093.4568, 1093.457),
            (-16.123456, -16.1235),
            (0.12345678, 0.1234568),
            (10000.456, 10000.46),
            (6126.39, 6126.39),
        ] {
            assert_eq!(super::execution_text_station(stored), text);
        }
    }
}
