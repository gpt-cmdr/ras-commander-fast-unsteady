//! One level pool connected to a 2D area by scheduled sluice gates and an ogee crest.

mod mesh_links;
mod series;

pub(crate) use self::series::Series;

use crate::boundary::BoundaryLine;
use crate::breach;
use crate::geometry::{Geometry, rows};
use crate::mesh_connection::{
    ConnectionSide, MeshConnection, crest_flow_back, decayed, ogee_submergence,
};
use crate::native_pow::{half_power32, pow32};
use crate::plan_gravity::plan_two_g;
use crate::same_mesh_link::GateCoefficients;
use crate::weir_connectivity::WeirConnectivityTable;
use fast_unsteady_bundle::{Bundle, ruleset::RuleSet};
use fast_unsteady_results::twod::{PoolGeometry, PoolSample};

const STORAGE: &str = "Geometry/Storage Areas";
const STRUCTURES: &str = "Geometry/Structures";
const GATE: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";
const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";
const FT2_PER_ACRE: f64 = 43_560.0;

/// Switch for the storage connection's gate states outside free sluice flow that no HEC-RAS
/// result has graded: weir flow through the opening, the weir-to-sluice band and submergence
/// from [`SUBMERGED_GRADED_BELOW`], by the gate law of the same-mesh connections
/// (`same_mesh_link::GateCoefficients::law`). Off by default: a run that reaches such a state
/// stops. The graded submerged band runs without it.
pub const POOL_GATE_SUBMERGED_ENV: &str = "FAST_UNSTEADY_POOL_GATE_SUBMERGED";

/// The graded submerged band of a storage-connection gate: submergence (tail water over head
/// water above the invert) from 0.67 up to this value, with the head above 1.25 openings: the
/// sluice law with 3 (H - T) for H, blended toward orifice flow up to 0.8, and orifice flow from
/// there. Graded against HEC-RAS 7.0.2 on derived BaldEagleDamBrk p19 runs at output-row
/// submergence from 0.67 to 0.863 (docs/known-gaps.md); the bound leaves the computation steps
/// between rows that margin within the orifice equation.
const SUBMERGED_GRADED_BELOW: f32 = 0.9;

/// Which gate states outside free sluice flow the storage connection computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BeyondFree {
    /// None: the plan's gate submergence decay exponent is not 1, or the coefficients the law
    /// needs are missing.
    Stop,
    /// The graded submerged band (default).
    Graded,
    /// Every state the law covers ([`POOL_GATE_SUBMERGED_ENV`]).
    All,
}

/// Recorded as an unqualified feature by a 2D solve with [`POOL_GATE_SUBMERGED_ENV`] on.
pub const POOL_GATE_SUBMERGED_FEATURE: &str = "structure.storage_gate_submerged_unverified";

/// Whether [`POOL_GATE_SUBMERGED_ENV`] is on.
pub fn pool_gate_submerged_from_env() -> Result<bool, String> {
    crate::mesh_connection::env_switch(POOL_GATE_SUBMERGED_ENV)
}

#[derive(Debug)]
pub(crate) struct PoolConnection {
    pub(crate) area: usize,
    ruleset: RuleSet,
    pub(crate) output_geometry: PoolGeometry,
    tailwater_inverts: Vec<f32>,
    pub(crate) segment_faces: Vec<usize>,
    gate_reference: usize,
    pool_initial: f32,
    curve: Vec<[f32; 2]>,
    inflows: Vec<Series>,
    schedule: Series,
    stability: f32,
    gate: Gate,
    crest: Crest,
    breach: Option<breach::Input>,
    breach_pool_iterations: Option<(f32, usize)>,
    breach_stage_faces: Vec<Option<BreachStageFace>>,
    /// Elevation of the level crest span the breach is cut into.
    breach_top: f32,
}

#[derive(Debug)]
struct BreachStageFace {
    face: usize,
    cells: [usize; 2],
    cell_inverts: [f64; 2],
    face_invert: f64,
}

#[derive(Debug)]
struct Gate {
    width: f32,
    maximum_opening: f32,
    invert: f32,
    coefficient: f32,
    /// Twice the plan's gravity, in float32 (`plan_gravity`).
    two_g: f32,
    face_cells: Vec<(usize, usize)>,
    /// The law outside free sluice flow.
    law: GateCoefficients,
    beyond_free: BeyondFree,
}

impl Gate {
    /// Flow from the pool through one opening and its slope in the pool stage. `head` and
    /// `tail` are the pool and tailwater stages above the invert.
    fn opening_flow(&self, opening: f32, head: f32, tail: f32) -> Result<(f32, f32), String> {
        let free = !(opening > 0.0 && (head <= 1.25 * opening || tail >= 0.67 * head));
        if free {
            let discharge = pow32(self.two_g, 0.5)
                * self.coefficient
                * self.width
                * opening
                * pow32(head.max(0.0), 0.5);
            let slope = if head > 0.0 {
                (discharge * 0.5) / head
            } else {
                0.0
            };
            return Ok((discharge, slope));
        }
        let graded = head > 1.25 * opening && tail < SUBMERGED_GRADED_BELOW * head;
        let computed = match self.beyond_free {
            BeyondFree::Stop => false,
            BeyondFree::Graded => graded,
            BeyondFree::All => true,
        };
        if !computed {
            return Err(format!(
                "storage connection left the free sluice range: head {head} ft, tail {tail} ft \
                 above the gate invert, opening {opening} ft"
            ));
        }
        let law = self.law;
        let flow = law.law(opening, head, tail).ok_or_else(|| {
            format!(
                "storage gate law has no value: head {head} ft, tail {tail} ft, opening {opening} ft"
            )
        })?;
        if flow.reversed && flow.flow != 0.0 {
            return Err(format!(
                "reverse flow through a storage gate is unsupported: head {head} ft, tail {tail} ft"
            ));
        }
        Ok((flow.flow, flow.slope))
    }
}

#[derive(Debug)]
struct Crest {
    coefficient: f32,
    design_head: f32,
    /// The crest-law switch (`TWO_MESH_CREST_LAWS_ENV`) is on; it covers this pool path too.
    crest_laws: bool,
    /// The perimeter the crest discharges to, for the tail water over a submerged crest. `None`
    /// stops a run whose tail water rises above the crest.
    tail_side: Option<ConnectionSide>,
    /// The plan's 1D-2D weir submergence decay exponent.
    decay: f32,
    spans: Vec<CrestSpan>,
}

impl Crest {
    /// Whether the tail-water line over a span is established: the face point at its end of the
    /// interval has a stage face. A span without one stops the run when its tail water rises above
    /// the crest (BaldEagle p02 has one such point, 1,400 ft from the spillway).
    fn has_tail_line(&self, span: &CrestSpan) -> bool {
        self.tail_side
            .as_ref()
            .is_some_and(|side| side.point_faces[span.interval + span.half].is_some())
    }

    /// Submergence factor and tail-water to head-water depth ratio of one wetted span, from the
    /// mean of the tail-water line over it. A span whose mean tail water is not above the crest
    /// discharges freely.
    ///
    /// The line runs from the face-point stage to the cell stage at mid-face, as between two
    /// meshes; the point takes the face water surface, not the reported mean of its two cells.
    /// Fed the HEC-RAS 7.0.2 stages of derived BaldEagle p04 (breach off), this gives the
    /// spillway's segment flows within 0.5 cfs of up to 39,000 cfs on all 3,254 overtopped
    /// one-minute rows; the reported point stages miss by up to 600 cfs.
    ///
    /// Where the mean tail water is above the pool the span flows back ([`crest_flow_back`]).
    fn submergence(&self, span: &CrestSpan, stage: f32, line: [f32; 2]) -> [f32; 2] {
        let tail = [span.station_start, span.station_end].map(|x| line[0] * x + line[1]);
        let mean_tail = (tail[0] + tail[1]) * 0.5;
        if mean_tail <= span.elevation {
            return [1.0, 0.0];
        }
        let head = stage - span.elevation;
        [
            decayed(ogee_submergence((stage - mean_tail) / head), self.decay),
            ((mean_tail - span.elevation) / head).min(1.0),
        ]
    }
}

#[derive(Debug)]
struct CrestSpan {
    face: usize,
    cell: usize,
    /// Tail-water face interval holding the span, and which half of it.
    interval: usize,
    half: usize,
    /// Minimum elevation of the cell.
    floor: f32,
    elevation: f32,
    length: f32,
    station_start: f32,
    station_end: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ConnectionSample {
    pub pool_stage_ft: f32,
    pub inflow_cfs: f32,
    pub gate_cfs: f32,
    pub weir_cfs: f32,
    pub opening_ft: f32,
}

pub(crate) struct ConnectionStep {
    pub(crate) sample: ConnectionSample,
    pub(crate) face_flows: Vec<(usize, f64)>,
    /// DW: crest areas per face with the gate areas added (p4a).
    pub(crate) connection_areas: Vec<(usize, f32)>,
    /// SWE-ELM: wetted gate and crest areas per face, kept apart (p4b).
    pub(crate) wetted_gates: Vec<(usize, f32)>,
    pub(crate) wetted_crests: Vec<(usize, f32)>,
    stage_at_assembly: f32,
    weir_coefficient: f32,
    /// Sum over the crest spans of discharge times tail-water to head-water depth.
    weighted_submergence: f32,
    tailwater: Vec<f64>,
    level_ft: f64,
    breach: Option<breach::Sample>,
    breach_outflow: Option<f32>,
}

impl ConnectionStep {
    pub(crate) fn outflow_cfs(&self) -> f32 {
        self.breach_outflow
            .unwrap_or(self.sample.gate_cfs + self.sample.weir_cfs)
    }

    fn add_breach_transfer(&mut self, face: usize, flow: f32, area: f32) {
        self.face_flows.push((face, f64::from(flow)));
        add_face_area(&mut self.connection_areas, face, area);
        add_face_area(&mut self.wetted_crests, face, area);
    }
}

pub(crate) struct PoolRun<'a> {
    model: &'a PoolConnection,
    pub(crate) accepted: ConnectionStep,
}

impl PoolConnection {
    pub(crate) fn read(bundle: &Bundle, geometry: &Geometry) -> Result<Option<Self>, String> {
        let h = &bundle.h5;
        let shape = |path: &str| {
            h.shape(path).and_then(|shape| match shape.as_deref() {
                Some(&[n]) => Ok(n),
                None => Ok(0),
                _ => Err(format!("{path}: expected a vector of records")),
            })
        };
        let pool_count = shape(&format!("{STORAGE}/Attributes"))?;
        let conn_count = shape(&format!("{STRUCTURES}/Attributes"))?;
        if pool_count == 0 && conn_count == 0 {
            return Ok(None);
        }
        let id_key = format!("{STRUCTURES}/Attributes");
        let attributes = if conn_count == 0 {
            Vec::new()
        } else {
            h.compound_strings(
                &id_key,
                &[
                    "Type",
                    "Mode",
                    "US Type",
                    "US SA/2D",
                    "DS Type",
                    "DS SA/2D",
                    "Weir Shape",
                    "Connection",
                ],
            )?
        };
        if mesh_links::check(bundle, geometry, &attributes)? && pool_count == 0 {
            return Ok(None);
        }
        let row = storage_connection(pool_count, &attributes)?;
        let pool = &h.compound_strings(&format!("{STORAGE}/Attributes"), &["Name", "Mode"])?[0];
        let item = &attributes[row];
        if pool[1] != "Elev Vol RC"
            || item[0] != "Connection"
            || item[1] != "Weir/Gate/Culverts"
            || item[2] != "SA"
            || item[3] != pool[0]
            || item[4] != "2D"
            || item[6] != "Ogee"
            || h.compound_number(&id_key, "Culvert Groups")?[row] != 0.0
            || h.compound_number(&id_key, "Gate Groups")?[row] != 1.0
        {
            return Err("unsupported storage-to-2D connection controls".into());
        }
        let area = geometry
            .areas
            .iter()
            .position(|area| area.name == item[5])
            .ok_or("storage connection downstream area does not exist")?;
        let mesh = &geometry.areas[area].mesh;
        let curve = rows::<2, _>(
            h.f32_array(&format!("{STORAGE}/Volume Elevation Values"))?,
            STORAGE,
        )?;
        let (_, initial) = h.f32_array(&format!("{INITIAL}/Storage Area Elevations"))?;
        let fixed = h.u8_array(&format!("{INITIAL}/Storage Area Fixed"))?.1;
        if curve.len() < 2
            || curve.iter().flatten().any(|v| !v.is_finite())
            || curve
                .windows(2)
                .any(|v| v[1][0] <= v[0][0] || v[1][1] <= v[0][1])
            || initial.len() != 1
            || !initial[0].is_finite()
            || fixed != [0]
            || !(curve[0][1]..=curve[curve.len() - 1][1]).contains(&initial[0])
        {
            return Err("unsupported storage table or initial elevation".into());
        }

        let connectivity = WeirConnectivityTable::read(bundle)?;
        if !connectivity.side(row, &item[7], "HW")?.is_empty() {
            return Err("invalid storage tailwater face-point sequence".into());
        }
        let tw_rows = connectivity.side(row, &item[7], "TW")?;
        if tw_rows.len() < 2 {
            return Err("storage connection has no ordered face-point stations".into());
        }
        let face_points: Vec<usize> = tw_rows.iter().map(|&(fp, _)| fp).collect();
        let stations: Vec<f32> = tw_rows.iter().map(|&(_, station)| station).collect();
        let mut sections = Vec::new();
        for (i, pair) in face_points.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            let face = mesh
                .faces
                .iter()
                .position(|face| face.points == [a, b] || face.points == [b, a])
                .ok_or("storage tailwater face-point pair is not a mesh face")?;
            let (cell, _) = mesh
                .boundary_cell(face)
                .ok_or("storage tailwater face must be on the area perimeter")?;
            let [lo, hi] = [stations[i], stations[i + 1]];
            if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                return Err("storage tailwater stations must be ordered".into());
            }
            sections.push((lo, hi, face, cell));
        }

        // Gate groups and openings of every structure share one table each. A plan with one
        // connection has no other rows to tell apart.
        let alone = conn_count == 1;
        let rows_of = |path: &str, rows: usize| -> Result<Vec<usize>, String> {
            if alone {
                return Ok((0..rows).collect());
            }
            let ids = h.compound_number(path, "Structure ID")?;
            Ok((0..rows).filter(|&i| ids[i] == row as f64).collect())
        };
        let group_count = shape(GATE)?;
        let groups = rows_of(GATE, group_count as usize)?;
        let &[group] = groups.as_slice() else {
            return Err("storage connection requires one gate group".into());
        };
        let gate_name = &h.compound_strings(GATE, &["Name"])?[group][0];
        let all_stations = h.compound_f32(OPENINGS, "Station")?;
        let gate_stations: Vec<f32> = rows_of(OPENINGS, all_stations.len())?
            .into_iter()
            .map(|i| all_stations[i])
            .collect();
        let gate_field = |field| h.compound_f32(GATE, field).map(|v| v[group]);
        let mut face_cells = Vec::new();
        let reference_station = gate_stations.iter().sum::<f32>() / gate_stations.len() as f32;
        for &station in &gate_stations {
            let &(_, _, face, cell) = sections
                .iter()
                .find(|&&(lo, hi, _, _)| lo <= station && station < hi)
                .ok_or_else(|| {
                    format!("gate station {station} is outside tailwater connectivity")
                })?;
            if geometry.areas[area].tables.face_area.curve(face).is_empty() {
                return Err(format!("gate face {face} has no hydraulic property table"));
            }
            face_cells.push((face, cell));
        }
        if face_cells.len() as f32 != gate_field("Openings")?
            || face_cells.is_empty()
            || gate_field("Method")? != 0.0
            || gate_field("Head Reference")? != 0.0
        {
            return Err("storage connection requires conventional sluice gates".into());
        }
        let two_g = plan_two_g(h)?;
        let switch = pool_gate_submerged_from_env()?;
        // The law needs the orifice and weir coefficients; without the switch a geometry that
        // lacks them still reads, and its gate stops outside free sluice flow.
        let coefficient = |field| {
            let value = gate_field(field);
            if switch {
                value
            } else {
                Ok(value.unwrap_or(f32::NAN))
            }
        };
        let law = GateCoefficients {
            width: gate_field("Width")?,
            sluice_coefficient: gate_field("Sluice Coef")?,
            orifice_coefficient: coefficient("Orifice Coef")?,
            weir_coefficient: coefficient("Weir Coef")?,
            broad_crested: h
                .compound_strings(GATE, &["Spillway Shape"])
                .ok()
                .and_then(|rows| rows.into_iter().nth(group))
                .is_some_and(|shape| shape[0] == "Broad Crested"),
            two_g,
        };
        let usable = [law.orifice_coefficient, law.weir_coefficient]
            .iter()
            .all(|c| c.is_finite() && *c > 0.0);
        if switch && !usable {
            return Err("invalid storage gate orifice or weir coefficient".into());
        }
        // Whether HEC-RAS applies the plan's gate submergence decay exponent to these states is
        // not graded, so any exponent but 1 keeps the stop.
        let exponent = bundle
            .summary
            .plan_parameters
            .get("1D-2D Gate Flow Submergence Decay Exponent")
            .and_then(|value| value.as_f64())
            .unwrap_or(1.0);
        let beyond_free = if exponent != 1.0 || !usable {
            BeyondFree::Stop
        } else if switch {
            BeyondFree::All
        } else {
            BeyondFree::Graded
        };
        let gate = Gate {
            width: gate_field("Width")?,
            maximum_opening: gate_field("Height")?,
            invert: gate_field("Invert")?,
            coefficient: gate_field("Sluice Coef")?,
            two_g,
            face_cells,
            law,
            beyond_free,
        };
        if !gate.width.is_finite()
            || gate.width <= 0.0
            || !gate.maximum_opening.is_finite()
            || gate.maximum_opening <= 0.0
            || !gate.invert.is_finite()
            || !gate.coefficient.is_finite()
            || gate.coefficient <= 0.0
        {
            return Err("invalid storage sluice dimensions or coefficient".into());
        }
        let mut profile = rows::<2, _>(
            h.f32_array(&format!("{STRUCTURES}/Profile Data"))?,
            STRUCTURES,
        )?;
        if !alone {
            let table = format!("{STRUCTURES}/Table Info");
            let field = |name: &str| {
                h.compound_number(&table, name).and_then(|values| {
                    values
                        .get(row)
                        .filter(|value| **value >= 0.0)
                        .map(|&value| value as usize)
                        .ok_or_else(|| format!("{table}: no {name} for the storage connection"))
                })
            };
            let start = field("Centerline Profile (Index)")?;
            let count = field("Centerline Profile (Count)")?;
            profile = start
                .checked_add(count)
                .and_then(|end| profile.get(start..end))
                .ok_or("invalid storage connection centerline profile range")?
                .to_vec();
        }
        let design_head = h.compound_f32(&id_key, "Weir Design EG Head")?[row];
        let approach = h.compound_f32(&id_key, "Weir Design Spillway HT")?[row];
        if !design_head.is_finite()
            || design_head <= 0.0
            || !approach.is_finite()
            || (approach / design_head - 0.6).abs() > 1e-6
            || profile.len() < 2
            || profile.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("unqualified ogee spillway approach/design-head ratio".into());
        }
        let mut crest = Crest {
            coefficient: h.compound_f32(&id_key, "Weir Coef")?[row],
            design_head,
            crest_laws: crate::mesh_connection::two_mesh_crest_laws_from_env()?,
            tail_side: crate::mesh_connection::read_side_with_gaps(
                &item[7],
                "TW",
                area,
                &geometry.areas[area],
                &tw_rows,
            )
            .ok(),
            decay: crate::mesh_connection::weir_decay_exponent(bundle)?,
            spans: Vec::new(),
        };
        let profile_spans: Vec<_> = profile
            .windows(2)
            .map(|row| (row[0], row[1]))
            .filter(|([start, _], [end, _])| start != end)
            .collect();
        if profile_spans
            .iter()
            .any(|([start, left], [end, right])| start > end || left != right)
        {
            return Err("storage connection requires horizontal crest spans".into());
        }
        for (interval, &(lo, hi, face, cell)) in sections.iter().enumerate() {
            // The connection integrates each half-face separately before
            // accumulating its transfer in single precision.
            let mid = 0.5 * (lo + hi);
            for (half, (lo, hi)) in [(lo, mid), (mid, hi)].into_iter().enumerate() {
                for &([start, elevation], [end, _]) in &profile_spans {
                    let station_start = start.max(lo);
                    let station_end = end.min(hi);
                    if station_end > station_start {
                        if geometry.areas[area].tables.face_area.curve(face).is_empty() {
                            return Err(format!(
                                "crest face {face} has no hydraulic property table"
                            ));
                        }
                        crest.spans.push(CrestSpan {
                            face,
                            cell,
                            interval,
                            half,
                            floor: geometry.areas[area].mesh.cells[cell].minimum_elevation,
                            elevation,
                            length: station_end - station_start,
                            station_start,
                            station_end,
                        });
                    }
                }
            }
        }
        let sidecar =
            std::fs::read(&bundle.summary.boundary_sidecar.path).map_err(|e| e.to_string())?;
        let sidecar = String::from_utf8_lossy(&sidecar);
        let node = h.compound_number(&id_key, "SNN ID")?[row] as usize;
        let ruleset = bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70);
        let breach = breach::for_node(bundle, &breach::read(&sidecar, gate.two_g)?, node)?;
        if let Some(input) = &breach
            && (ruleset != RuleSet::Hecras70
                || input.station - input.growth.final_width * 0.5 < profile[0][0]
                || input.station + input.growth.final_width * 0.5 > profile.last().unwrap()[0])
        {
            return Err("unsupported breach structure binding or centerline extent".into());
        }
        // The open breach is cut into one level crest span: its full top width must lie on it.
        let breach_top = match &breach {
            Some(input) => {
                let span = profile_spans.iter().find(|([start, _], [end, _])| {
                    *start <= input.station && input.station <= *end
                });
                let Some(&([start, top], [end, _])) = span else {
                    return Err("breach station is off the structure crest".into());
                };
                let last = input.growth;
                let half_left =
                    last.final_width * 0.5 + last.left_slope * (top - last.final_invert);
                let half_right =
                    last.final_width * 0.5 + last.right_slope * (top - last.final_invert);
                if top <= last.final_invert
                    || input.station - half_left < start
                    || input.station + half_right > end
                {
                    return Err("breach cut must lie within one level crest span".into());
                }
                top
            }
            None => f32::NAN,
        };
        let breach = breach.map(|input| input.with_crest(breach_top));
        let breach_pool_iterations = if breach.is_some() {
            let params = &bundle.summary.plan_parameters;
            if params.get("1D Theta").and_then(|value| value.as_f64()) != Some(1.0) {
                return Err("breach storage area iteration requires 1D Theta of 1".into());
            }
            let tolerance = params
                .get("1D Storage Area Elevation Tolerance")
                .and_then(|value| value.as_f64())
                .map(|value| value as f32)
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or("invalid breach storage area elevation tolerance")?;
            let maximum = params
                .get("1D Maximum Iterations")
                .and_then(|value| value.as_i64())
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value > 0)
                .ok_or("invalid breach storage area iteration limit")?;
            Some((tolerance, maximum))
        } else {
            None
        };
        let schedule = Series::gate(&sidecar, node, gate_name, bundle.summary.written_by)?;
        let stability = bundle
            .summary
            .plan_parameters
            .get("1D-2D LS Stablity Factor")
            .and_then(|value| value.as_f64())
            .unwrap_or(2.0) as f32;
        if !stability.is_finite() || stability <= 0.0 {
            return Err("invalid storage connection stability factor".into());
        }
        let inflows = Series::storage_inflows(&sidecar, &pool[0])?;
        let mut segment_stations = stations.clone();
        *segment_stations.last_mut().unwrap() = profile.last().unwrap()[0];
        let gate_reference = sections
            .iter()
            .position(|&(lo, hi, _, _)| lo <= reference_station && reference_station < hi)
            .ok_or("storage gate reference station is outside tailwater connectivity")?;
        let tailwater_inverts = sections
            .iter()
            .map(|&(_, _, _, cell)| mesh.cells[cell].minimum_elevation)
            .collect();
        let mut breach_stage_faces = Vec::new();
        if breach.is_some() {
            breach_stage_faces.resize_with(face_points.len(), || None);
            for (j, neighbors) in sections.windows(2).enumerate() {
                let cells = [neighbors[0].3, neighbors[1].3];
                let stage_face = mesh.faces.iter().enumerate().find(|(_, face)| {
                    face.points.contains(&face_points[j + 1])
                        && (face.cells == cells || face.cells == [cells[1], cells[0]])
                });
                if let Some((index, face)) = stage_face {
                    breach_stage_faces[j + 1] = Some(BreachStageFace {
                        face: index,
                        cells,
                        cell_inverts: cells
                            .map(|cell| f64::from(mesh.cells[cell].minimum_elevation)),
                        face_invert: f64::from(face.minimum_elevation),
                    });
                }
            }
        }
        let output_geometry = PoolGeometry {
            pool_name: pool[0].clone(),
            connection_name: item[7].clone(),
            gate_name: gate_name.clone(),
            node_pointer: i32::try_from(node).map_err(|_| "storage node pointer exceeds int32")?,
            reference_station,
            breach_station: breach.as_ref().map(|input| input.station),
            tailwater_face_points: face_points
                .iter()
                .map(|&fp| i32::try_from(fp).map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?,
            tailwater_face_point_stations: stations,
            segment_stations,
            tailwater_cells: sections
                .iter()
                .map(|&(_, _, _, cell)| cell as i32)
                .collect(),
            gate_cells: gate
                .face_cells
                .iter()
                .map(|&(_, cell)| cell as i32)
                .collect(),
        };
        Ok(Some(Self {
            area,
            ruleset: bundle.summary.ruleset.unwrap_or(RuleSet::Hecras70),
            output_geometry,
            tailwater_inverts,
            segment_faces: sections.iter().map(|&(_, _, face, _)| face).collect(),
            gate_reference,
            pool_initial: initial[0],
            curve,
            inflows,
            schedule,
            stability,
            gate,
            crest,
            breach,
            breach_pool_iterations,
            breach_stage_faces,
            breach_top,
        }))
    }

    pub(crate) fn has_breach(&self) -> bool {
        self.breach.is_some()
    }

    /// The mesh faces a breach reads its tailwater at.
    pub(crate) fn breach_stage_face_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.breach_stage_faces
            .iter()
            .flatten()
            .map(|face| face.face)
    }

    /// Stop where the tail water rises above the crest: the submerged crest was compared with
    /// HEC-RAS on diffusion-wave plans only.
    pub(crate) fn require_free_crest(&mut self) {
        self.crest.tail_side = None;
    }

    /// The mesh faces whose section stages set the crest's tail-water face points on SWE-ELM
    /// ([`PoolRun::trial_with_sweep_stages`]); empty when the crest runs free.
    pub(crate) fn crest_point_faces(&self) -> Vec<usize> {
        self.crest
            .tail_side
            .as_ref()
            .map(|side| side.point_faces.iter().flatten().copied().collect())
            .unwrap_or_default()
    }

    /// Structure node and name of the breached connection.
    pub(crate) fn breach_identity(&self) -> Option<(usize, &str)> {
        let name = self.output_geometry.connection_name.as_str();
        self.breach.as_ref().map(|input| (input.node, name))
    }

    pub(crate) fn check_boundaries(&self, lines: &[BoundaryLine]) -> Result<(), String> {
        for face in lines.iter().flat_map(|line| &line.faces) {
            if self
                .gate
                .face_cells
                .iter()
                .any(|&(index, _)| index == face.index)
                || self.crest.spans.iter().any(|span| span.face == face.index)
            {
                return Err("storage connection overlaps an external boundary line".into());
            }
        }
        Ok(())
    }

    fn surface_area_acres(&self, stage: f32) -> f32 {
        let [[before, low], [volume, high]] = self.curve_interval(f64::from(stage));
        (volume - before) / (high - low)
    }

    fn curve_interval(&self, stage: f64) -> [[f32; 2]; 2] {
        let i = self
            .curve
            .partition_point(|row| f64::from(row[1]) < stage)
            .clamp(1, self.curve.len() - 1);
        [self.curve[i - 1], self.curve[i]]
    }

    fn storage_acre_feet(&self, stage: f32) -> f64 {
        if self.has_breach() {
            // Endpoint volume accounting interpolates the table in cubic feet,
            // then rounds the converted acre-feet before accumulating the totals.
            let i = self
                .curve
                .partition_point(|row| row[1] <= stage)
                .clamp(1, self.curve.len() - 1);
            let [[before, low], [volume, high]] = [self.curve[i - 1], self.curve[i]];
            let feet_per_acre = FT2_PER_ACRE as f32;
            let before = before * feet_per_acre;
            let volume = volume * feet_per_acre;
            let slope = (volume - before) / (high - low);
            let cubic_feet = (before + (stage - low) * slope).max(0.0);
            return f64::from(cubic_feet / feet_per_acre);
        }
        let stage = f64::from(stage);
        let [[before, low], [volume, high]] = self.curve_interval(stage);
        f64::from(before) + (stage - f64::from(low)) * f64::from((volume - before) / (high - low))
    }

    pub(crate) fn start(&self) -> PoolRun<'_> {
        PoolRun {
            model: self,
            accepted: ConnectionStep {
                level_ft: f64::from(self.pool_initial),
                stage_at_assembly: self.pool_initial,
                weir_coefficient: f32::NAN,
                weighted_submergence: 0.0,
                tailwater: Vec::new(),
                sample: ConnectionSample {
                    pool_stage_ft: self.pool_initial,
                    inflow_cfs: 0.0,
                    gate_cfs: 0.0,
                    weir_cfs: 0.0,
                    opening_ft: 0.0,
                },
                face_flows: Vec::new(),
                connection_areas: Vec::new(),
                wetted_gates: Vec::new(),
                wetted_crests: Vec::new(),
                breach: None,
                breach_outflow: None,
            },
        }
    }

    /// Gate and crest flow at pool stage `stage`, with the slope of their sum in the stage.
    /// `previous` holds the mesh stages one step before `tailwater`, for the face-point stages.
    fn flows(
        &self,
        stage: f32,
        opening: f32,
        tailwater: &[f64],
        previous: &[f64],
        sweep: Option<&dyn Fn(usize) -> f64>,
    ) -> Result<(ConnectionStep, f32), String> {
        let mut face_flows =
            Vec::with_capacity(self.gate.face_cells.len() + self.crest.spans.len());
        let mut gate_cfs = 0.0;
        let mut gate_slope = 0.0_f32;
        let mut gate_areas = Vec::<(usize, f32)>::new();
        let gate_head = stage - self.gate.invert;
        let gate_area = ((self.gate.invert + opening) - self.gate.invert) * self.gate.width;
        if opening > self.gate.maximum_opening {
            return Err("gate opening exceeds the group height".into());
        }
        let mut wetted_gates = Vec::<(usize, f32)>::new();
        for &(face, cell) in &self.gate.face_cells {
            let tw = tailwater[cell] as f32;
            let (discharge, slope) =
                self.gate
                    .opening_flow(opening, gate_head, tw - self.gate.invert)?;
            gate_cfs += discharge;
            face_flows.push((face, f64::from(discharge)));
            if let Some((_, area)) = gate_areas.iter_mut().find(|(id, _)| *id == face) {
                *area += gate_area;
            } else {
                gate_areas.push((face, gate_area));
            }
            let wetted_area = self.gate.width * opening;
            if let Some((_, area)) = wetted_gates.iter_mut().find(|(index, _)| *index == face) {
                *area += wetted_area;
            } else {
                wetted_gates.push((face, wetted_area));
            }
            gate_slope += slope;
        }
        let mut crest_flows = Vec::<(usize, f32)>::new();
        let mut wetted_crests = Vec::<(usize, f32)>::new();
        let mut piece_discharge = 0.0_f32;
        let mut weighted_coefficient = 0.0_f32;
        let mut crest_area = 0.0_f32;
        let mut face_start_area = 0.0_f32;
        let mut crest_slope = 0.0_f32;
        let mut weighted_submergence = 0.0_f32;
        let overtopped = self.crest.spans.iter().any(|span| stage > span.elevation);
        let tail_lines =
            self.crest
                .tail_side
                .as_ref()
                .filter(|_| overtopped)
                .map(|side| match sweep {
                    Some(face_stage) => {
                        MeshConnection::sweep_half_lines(side, tailwater, face_stage)
                    }
                    None => MeshConnection::half_lines(side, tailwater, previous),
                });
        for span in &self.crest.spans {
            let head = stage - span.elevation;
            if head <= 0.0 {
                // Water over the crest on the mesh side only is flow back into the pool, which
                // this path does not compute. Behind the switch it stops the run; without it the
                // span carries no flow.
                if self.crest.crest_laws
                    && tailwater[span.cell] > f64::from(span.elevation.max(span.floor))
                {
                    return Err(format!(
                        "storage connection has reverse crest flow at cell {}: tailwater {} ft, \
                         pool {stage} ft, crest {} ft",
                        span.cell, tailwater[span.cell], span.elevation
                    ));
                }
                continue;
            }
            let line = tail_lines
                .as_ref()
                .filter(|_| self.crest.has_tail_line(span))
                .map(|lines| lines[span.interval][span.half]);
            if line.is_none() && tailwater[span.cell] >= f64::from(span.elevation) {
                return Err(format!(
                    "storage connection left the free ogee range at cell {}: tailwater {} ft, crest {} ft",
                    span.cell, tailwater[span.cell], span.elevation
                ));
            }
            let back = line.and_then(|line| {
                crest_flow_back(
                    [span.station_start, span.station_end],
                    span.elevation,
                    [
                        self.crest.coefficient,
                        self.crest.design_head,
                        self.crest.decay,
                    ],
                    line,
                    stage,
                )
            });
            let (discharge, submergence, area, slope) = if let Some(back) = back {
                // The mesh sets this flow, so it has no slope in the pool stage.
                (-back.discharge, back.submergence, back.area, 0.0)
            } else {
                let [factor, submergence] =
                    line.map_or([1.0, 0.0], |line| self.crest.submergence(span, stage, line));
                let ratio = ogee_ratio(head / self.crest.design_head, self.crest.crest_laws)?;
                let free_flow = (self.crest.coefficient * span.length) * pow32(head, 1.5);
                // The submergence factor comes before the ogee correction, as between two
                // meshes. The ogee design-head multiplier applies to discharge; the storage
                // Jacobian uses the free-flow slope before that correction.
                (
                    free_flow * factor * ratio,
                    submergence,
                    span.length * head,
                    (1.5 * free_flow) / head.max(0.001),
                )
            };
            weighted_submergence += discharge * submergence;
            // Weight the reported coefficient before grouping the flows by mesh face.
            piece_discharge += discharge;
            weighted_coefficient += discharge * self.crest.coefficient;
            if let Some((_, flow)) = crest_flows
                .last_mut()
                .filter(|(face, _)| *face == span.face)
            {
                *flow += discharge;
            } else {
                crest_flows.push((span.face, discharge));
            }
            // Recover each face area from differences of the rounded crest totals.
            if wetted_crests
                .last()
                .is_none_or(|&(face, _)| face != span.face)
            {
                face_start_area = crest_area;
                wetted_crests.push((span.face, 0.0));
            }
            crest_area += area;
            wetted_crests.last_mut().unwrap().1 = crest_area - face_start_area;
            crest_slope += slope;
        }
        let weir_cfs = crest_flows
            .iter()
            .fold(0.0, |total, &(_, flow)| total + flow);
        face_flows.extend(
            crest_flows
                .into_iter()
                .map(|(face, flow)| (face, f64::from(flow))),
        );
        let mut connection_areas = wetted_crests.clone();
        for (face, gate_area) in gate_areas {
            if let Some((_, area)) = connection_areas.iter_mut().find(|(id, _)| *id == face) {
                *area += gate_area;
            } else {
                connection_areas.push((face, gate_area));
            }
        }
        let step = ConnectionStep {
            level_ft: f64::from(stage),
            stage_at_assembly: stage,
            weir_coefficient: weighted_coefficient / piece_discharge,
            weighted_submergence,
            tailwater: self
                .output_geometry
                .tailwater_cells
                .iter()
                .map(|&cell| tailwater[cell as usize])
                .collect(),
            sample: ConnectionSample {
                pool_stage_ft: stage,
                inflow_cfs: 0.0,
                gate_cfs,
                weir_cfs,
                opening_ft: opening,
            },
            face_flows,
            connection_areas,
            wetted_gates,
            wetted_crests,
            breach: None,
            breach_outflow: None,
        };
        Ok((step, gate_slope + crest_slope))
    }

    fn apply_breach(
        &self,
        step: &mut ConnectionStep,
        previous: breach::Progress,
        elapsed: f64,
        step_start: f64,
        hydraulic_tailwater: &[Option<f32>],
    ) -> Result<f32, String> {
        let Some(input) = &self.breach else {
            return Ok(0.0);
        };
        let stage = step.stage_at_assembly;
        let stations = &self.output_geometry.segment_stations;
        let (points, cells) = self.tailwater_points(&step.tailwater);
        let i = stations.partition_point(|&x| x <= input.station) - 1;
        let fraction = (input.station - stations[i]) / (stations[i + 1] - stations[i]);
        let tailwater = points[i] + fraction * (points[i + 1] - points[i]);
        let (progress, opening) = input.trial(previous, elapsed, step_start, stage);
        let mut sample = breach::Sample::dry(progress, stage, tailwater);
        let mut derivative = 0.0;
        let base_len = step.face_flows.len();
        if let Some(opening) = opening {
            if tailwater > stage {
                return Err("reverse flow through a pool breach is unsupported".into());
            }
            let (flow, area, slope) = if let Some(top) = opening.top {
                let (flow, area, slope) =
                    input.pipe_discharge(opening, top, stage, tailwater, self.crest.design_head);
                // All of the pipe discharges to the face holding the breach station, also where
                // the pipe is wider than that face: in HEC-RAS 7.0.2 (derived BaldEagle p04, dam
                // breach at station 5700, 14 ft from a face point) the next face takes nothing
                // until the pipe collapses, up to 69.9 ft of width.
                // The pipe adds no flow area to the face for its reported velocity: on derived
                // BaldEagle p04 (HEC-RAS 7.0.2) the face reports the critical-section velocity in
                // the last piping rows (28.67 ft/s at 28.75 h, where the pipe's area would give
                // 24.48), and the same velocity as before on every other row.
                let wetted = input.wetted_pipe(opening, top, stage);
                if wetted > 0.0 {
                    step.add_breach_transfer(self.segment_faces[i], flow, 0.0);
                }
                (flow, area, slope)
            } else {
                let mut transfer = breach::OpenTransfer::default();
                let mut points = points;
                for (point, hydraulic) in points.iter_mut().zip(hydraulic_tailwater) {
                    if let Some(hydraulic) = hydraulic {
                        *point = *hydraulic;
                    }
                }
                // Native keeps one running float32 discharge and area over every piece.
                let mut running = [0.0_f32; 2];
                for (i, &face) in self.segment_faces.iter().enumerate() {
                    let lo = stations[i];
                    let hi = stations[i + 1];
                    let mid = 0.5 * (lo + hi);
                    let mut segment = input.open_piece(
                        opening,
                        stage,
                        self.breach_top,
                        self.crest.design_head,
                        [lo, mid],
                        [points[i], cells[i]],
                        &mut running,
                    );
                    segment.add(input.open_piece(
                        opening,
                        stage,
                        self.breach_top,
                        self.crest.design_head,
                        [mid, hi],
                        [cells[i], points[i + 1]],
                        &mut running,
                    ));
                    if segment.area > 0.0 {
                        step.add_breach_transfer(face, segment.discharge, segment.area);
                    }
                    transfer.add(segment);
                }
                sample.maximum_weir_head = transfer.maximum_head;
                sample.weighted_submergence = transfer.weighted_submergence;
                (running[0], running[1], transfer.derivative)
            };
            let [left_slope, right_slope] = opening
                .top
                .map_or([opening.left_slope, opening.right_slope], |_| [f32::NAN; 2]);
            sample.values[2..].copy_from_slice(&[
                opening.width,
                opening.bottom,
                left_slope,
                right_slope,
                flow,
                if area > 0.0 { flow / area } else { 0.0 },
                area,
                opening.top.unwrap_or(f32::NAN),
            ]);
            if opening.top.is_none() {
                step.weir_coefficient = if step.sample.weir_cfs > 0.0 {
                    (step.weir_coefficient * step.sample.weir_cfs + input.weir_coefficient() * flow)
                        / (step.sample.weir_cfs + flow)
                } else {
                    input.weir_coefficient()
                };
                step.sample.weir_cfs += flow;
            }
            derivative = slope;
            self.merge_breach_faces(step, base_len);
            // Native totals the float32 transfer of each segment in station order.
            step.breach_outflow = Some(self.segment_flows(&step.face_flows).into_iter().sum());
        }
        step.breach = Some(sample);
        Ok(derivative)
    }

    /// Join the breach transfer of each receiving face with the face's other transfers into
    /// one float32 total: breach first, then gate openings, then crest spans. On BaldEagle p19
    /// the HEC-RAS 7.0.2 segment flow of the breach face (which also holds two gate openings)
    /// is this total; the transfers applied separately in double precision are not.
    fn merge_breach_faces(&self, step: &mut ConnectionStep, base_len: usize) {
        let gate_count = self.gate.face_cells.len().min(base_len);
        let mut faces: Vec<usize> = step.face_flows[base_len..]
            .iter()
            .map(|&(face, _)| face)
            .collect();
        faces.dedup();
        for face in faces {
            let on_face = |range: std::ops::Range<usize>| {
                step.face_flows[range]
                    .iter()
                    .filter(move |&&(f, _)| f == face)
                    .map(|&(_, q)| q as f32)
            };
            let total = on_face(base_len..step.face_flows.len())
                .chain(on_face(0..gate_count))
                .chain(on_face(gate_count..base_len))
                .fold(0.0_f32, |total, q| total + q);
            let first = step
                .face_flows
                .iter()
                .position(|&(f, _)| f == face)
                .expect("the breach face holds a transfer");
            let mut index = 0;
            step.face_flows.retain(|&(f, _)| {
                index += 1;
                f != face || index - 1 == first
            });
            step.face_flows[first].1 = f64::from(total);
        }
    }

    fn segment_flows(&self, transfers: &[(usize, f64)]) -> Vec<f32> {
        let mut flows = vec![0.0; self.segment_faces.len() + 1];
        for &(face, flow) in transfers {
            let i = self.segment_faces.iter().position(|&f| f == face).unwrap();
            flows[i] += flow as f32;
        }
        flows
    }

    fn tailwater_points(&self, tailwater_exact: &[f64]) -> (Vec<f32>, Vec<f32>) {
        let tailwater_cells: Vec<_> = tailwater_exact.iter().map(|&value| value as f32).collect();
        let mut tailwater_points = vec![tailwater_cells[0]];
        for (z, invert) in tailwater_exact
            .windows(2)
            .zip(self.tailwater_inverts.windows(2))
        {
            // Native tests wetness before narrowing the adjacent cell stages.
            let [left, right] = [z[0] as f32, z[1] as f32];
            let point = if z[0] > f64::from(invert[0]) && z[1] > f64::from(invert[1]) {
                0.5 * (left + right)
            } else {
                left.min(right)
            };
            tailwater_points.push(point);
        }
        tailwater_points.push(*tailwater_cells.last().unwrap());
        let stations = &self.output_geometry.tailwater_face_point_stations;
        let end = *self.output_geometry.segment_stations.last().unwrap();
        let upper = stations.partition_point(|&station| station < end);
        if (1..stations.len()).contains(&upper) {
            let offset = stations[upper] - end;
            let span = stations[upper - 1] - stations[upper];
            let rise = tailwater_points[upper] - tailwater_points[upper - 1];
            *tailwater_points.last_mut().unwrap() =
                tailwater_points[upper] + (offset * rise) / span;
        }
        (tailwater_points, tailwater_cells)
    }
}

/// The row of the one storage-to-2D connection in the structure table (`Type`, `Mode`, `US Type`,
/// `US SA/2D`, `DS Type`, `DS SA/2D`, ..). Every other row must be a connection inside one 2D
/// area, which the area's own diffusion-wave step routes beside the storage connection.
fn storage_connection(pools: u64, attributes: &[Vec<String>]) -> Result<usize, String> {
    let inside_one_mesh = |item: &Vec<String>| {
        item[0] == "Connection" && item[2] == "2D" && item[4] == "2D" && item[3] == item[5]
    };
    let mut others = attributes
        .iter()
        .enumerate()
        .filter(|(_, item)| !inside_one_mesh(item));
    match (pools, others.next(), others.next()) {
        (1, Some((row, _)), None) => Ok(row),
        _ => Err(format!(
            "DW coupling requires one storage area and one storage connection, beside which only \
             connections inside one 2D area are admitted ({pools} storage areas, {} of {} \
             connections not inside one 2D area)",
            attributes
                .iter()
                .filter(|item| !inside_one_mesh(item))
                .count(),
            attributes.len()
        )),
    }
}

fn add_face_area(areas: &mut Vec<(usize, f32)>, face: usize, addition: f32) {
    if let Some((_, area)) = areas.iter_mut().find(|(id, _)| *id == face) {
        *area += addition;
    } else {
        areas.push((face, addition));
    }
}

impl PoolRun<'_> {
    pub(crate) fn all_connection_faces(&self) -> &[usize] {
        &self.model.segment_faces
    }

    pub(crate) fn storage_cubic_feet(&self) -> f64 {
        self.model
            .storage_acre_feet(self.accepted.sample.pool_stage_ft)
            * FT2_PER_ACRE
    }

    pub(crate) fn result_sample(&self) -> PoolSample {
        let model = self.model;
        let step = &self.accepted;
        let sample = step.sample;
        let stage = step.stage_at_assembly;
        let (tailwater_points, tailwater_cells) = model.tailwater_points(&step.tailwater);
        let tail = tailwater_cells[model.gate_reference];
        let segment_flows = model.segment_flows(&step.face_flows);
        let outflow = step.outflow_cfs();
        let gate_area =
            ((model.gate.invert + sample.opening_ft) - model.gate.invert) * model.gate.width;
        let gate_submergence = if sample.gate_cfs > 0.0 {
            let ratio = (tail - model.gate.invert).max(0.0) / (stage - model.gate.invert);
            ratio * sample.gate_cfs / sample.gate_cfs
        } else {
            0.0
        };
        let mut weir = dry_weir_variables(sample.weir_cfs, model.ruleset);
        if sample.weir_cfs > 0.0 {
            let mut width = 0.0;
            let mut area = 0.0;
            let mut start = f32::INFINITY;
            let mut end = f32::NEG_INFINITY;
            let mut submergence = step.weighted_submergence / sample.weir_cfs;
            for span in model
                .crest
                .spans
                .iter()
                .filter(|span| stage > span.elevation)
            {
                let depth = stage - span.elevation;
                weir[4] = weir[4].max(depth);
                width += span.length;
                area += depth * span.length;
                start = start.min(span.station_start);
                end = end.max(span.station_end);
            }
            if let Some((breach, input)) = step.breach.zip(model.breach.as_ref())
                && breach.values[9].is_nan()
                && breach.values[8].is_finite()
            {
                let depth = stage - breach.values[3];
                let half_width = 0.5 * breach.values[2] + breach.values[4] * depth;
                weir[4] = weir[4].max(breach.maximum_weir_head);
                submergence =
                    (step.weighted_submergence + breach.weighted_submergence) / sample.weir_cfs;
                width += 2.0 * half_width;
                area += breach.values[8];
                start = start.min(input.station - half_width);
                end = end.max(input.station + half_width);
            }
            weir = [
                sample.weir_cfs,
                start,
                end,
                width,
                weir[4],
                area / width,
                area,
                step.weir_coefficient,
                submergence,
            ];
        }
        // The reported volume interpolates from the upper knot in single precision.
        let [[volume_low, stage_low], [volume_high, stage_high]] =
            model.curve_interval(f64::from(stage));
        let volume_slope = (volume_high - volume_low) / (stage_high - stage_low);
        let pool_volume = volume_high - (stage_high - stage) * volume_slope;
        PoolSample {
            accepted_stage: sample.pool_stage_ft,
            pool: [
                stage,
                sample.inflow_cfs - outflow,
                sample.inflow_cfs,
                outflow,
                model.surface_area_acres(stage),
                pool_volume,
            ],
            gate: [
                sample.gate_cfs,
                sample.opening_ft,
                stage,
                tail,
                gate_area,
                gate_submergence,
            ],
            structure: [
                outflow,
                sample.weir_cfs,
                stage,
                model.breach.as_ref().map_or(tail, |input| {
                    let i = model
                        .output_geometry
                        .segment_stations
                        .partition_point(|&s| s <= input.station)
                        - 1;
                    tailwater_cells[i]
                }),
                sample.gate_cfs,
            ],
            weir,
            segment_flows,
            tailwater_cells,
            tailwater_points,
            breach: step.breach.map(|b| b.values),
            breach_started_at: step.breach.and_then(|b| b.progress.started_at),
        }
    }

    pub(crate) fn initial_conditions(&self, tailwater: &[f64]) -> Result<ConnectionStep, String> {
        let opening = self.model.schedule.at(0.0);
        let (mut step, _) =
            self.model
                .flows(self.model.pool_initial, opening, tailwater, tailwater, None)?;
        step.sample.inflow_cfs = self.model.inflows.iter().map(|s| s.at(0.0)).sum();
        self.model
            .apply_breach(&mut step, breach::Progress::default(), 0.0, 0.0, &[])?;
        Ok(step)
    }

    /// The result sample of the initial conditions at `tailwater`: the first warm-up row.
    pub(crate) fn start_sample(&self, tailwater: &[f64]) -> Result<PoolSample, String> {
        let start = Self {
            model: self.model,
            accepted: self.initial_conditions(tailwater)?,
        };
        Ok(start.result_sample())
    }

    pub(crate) fn trial(
        &self,
        elapsed: f64,
        seconds: f64,
        tailwater: &[f64],
        outflow_fraction: f32,
    ) -> Result<ConnectionStep, String> {
        self.trial_with_face_stages(elapsed, seconds, tailwater, tailwater, outflow_fraction)
    }

    /// A diffusion-wave step: a breach reads its tailwater at the interior face points from the
    /// stages the previous step started at.
    pub(crate) fn trial_with_face_stages(
        &self,
        elapsed: f64,
        seconds: f64,
        tailwater: &[f64],
        previous: &[f64],
        outflow_fraction: f32,
    ) -> Result<ConnectionStep, String> {
        let stages = self.wet_face_stages(|face| {
            crate::forcing::interior_face_stage(
                face.cells.map(|cell| previous[cell]),
                face.cell_inverts,
                face.face_invert,
            )
        });
        let water = [tailwater, previous];
        self.trial_at(elapsed, seconds, water, &stages, outflow_fraction, None)
    }

    /// A SWE-ELM step: the same face points read the section stage `face_stage` gives for their
    /// mesh face, the one of the last accepted sweep. A crest under tail water (when the plan's
    /// route keeps its tail side, see `PoolConnection::require_free_crest`) reads its
    /// tail-water face points the same way ([`MeshConnection::sweep_half_lines`]).
    pub(crate) fn trial_with_sweep_stages(
        &self,
        elapsed: f64,
        seconds: f64,
        tailwater: &[f64],
        face_stage: impl Fn(usize) -> f64,
    ) -> Result<ConnectionStep, String> {
        let stages = self.wet_face_stages(|face| face_stage(face.face));
        self.trial_at(
            elapsed,
            seconds,
            [tailwater, tailwater],
            &stages,
            1.0,
            Some(&face_stage),
        )
    }

    /// The stage at each breach face point whose mesh face is wet.
    fn wet_face_stages(&self, stage: impl Fn(&BreachStageFace) -> f64) -> Vec<Option<f32>> {
        self.model
            .breach_stage_faces
            .iter()
            .map(|face| {
                let face = face.as_ref()?;
                let water = stage(face);
                (water > face.face_invert).then_some(water as f32)
            })
            .collect()
    }

    /// `tailwater` and `previous` are the mesh stages `PoolConnection::flows` reads.
    fn trial_at(
        &self,
        elapsed: f64,
        seconds: f64,
        [tailwater, previous]: [&[f64]; 2],
        face_stages: &[Option<f32>],
        outflow_fraction: f32,
        sweep: Option<&dyn Fn(usize) -> f64>,
    ) -> Result<ConnectionStep, String> {
        let hour = (elapsed / 3600.0) as f32;
        let opening = self.model.schedule.at(hour);
        let inflow = self.model.inflows.iter().map(|s| s.at(hour)).sum::<f32>();
        let stage = self.accepted.level_ft as f32;
        let (mut result, mut outflow_slope) = self
            .model
            .flows(stage, opening, tailwater, previous, sweep)?;
        if outflow_fraction != 1.0 {
            for (_, discharge) in &mut result.face_flows {
                *discharge = f64::from(*discharge as f32 * outflow_fraction);
            }
            let (gate, crest) = result.face_flows.split_at(self.model.gate.face_cells.len());
            result.sample.gate_cfs = gate.iter().map(|&(_, q)| q as f32).sum();
            result.sample.weir_cfs = crest.iter().map(|&(_, q)| q as f32).sum();
        }
        // Solve the storage row in single precision and promote its correction
        // into the accumulated level. DW receives the transfers from this assembly.
        let step_start = (elapsed - seconds).max(0.0);
        if self.model.has_breach() {
            outflow_slope += self.model.apply_breach(
                &mut result,
                self.accepted
                    .breach
                    .map(|sample| sample.progress)
                    .unwrap_or_default(),
                elapsed,
                step_start,
                face_stages,
            )?;
        }
        let area_ft2 = self.model.surface_area_acres(stage) * FT2_PER_ACRE as f32;
        let rate = area_ft2 / seconds as f32;
        let diagonal = rate + outflow_slope * (self.model.stability * outflow_fraction);
        let mut correction = (inflow - result.outflow_cfs()) / diagonal;
        let mut total_correction = correction;
        if let (Some((tolerance, maximum)), Some(first)) =
            (self.model.breach_pool_iterations, result.breach)
            && first.values[6].is_finite()
        {
            let mut progress = first.progress;
            for _ in 0..maximum {
                if correction.abs() < tolerance {
                    break;
                }
                // The storage residual is relative to the accepted step-start
                // level. Keep the step clock fixed while rebuilding the
                // connection at the new pool iterate.
                let iterated_stage = stage + total_correction;
                let (mut next, ordinary_slope) =
                    self.model
                        .flows(iterated_stage, opening, tailwater, previous, sweep)?;
                let breach_slope = self.model.apply_breach(
                    &mut next,
                    progress,
                    elapsed,
                    step_start,
                    face_stages,
                )?;
                progress = next.breach.unwrap().progress;
                let area_ft2 = self.model.surface_area_acres(iterated_stage) * FT2_PER_ACRE as f32;
                let storage_rate = total_correction * area_ft2 / seconds as f32;
                let rhs = inflow - next.outflow_cfs() - storage_rate;
                let diagonal = area_ft2 / seconds as f32
                    + (ordinary_slope + breach_slope) * self.model.stability;
                correction = rhs / diagonal;
                total_correction += fast_unsteady_fd1d::engine::RELAX * correction;
                result = next;
            }
            if !correction.is_finite() || correction.abs() >= tolerance {
                return Err("breach storage area iteration did not converge".into());
            }
        }
        result.level_ft = self.accepted.level_ft + f64::from(total_correction);
        result.sample.pool_stage_ft = result.level_ft as f32;
        result.sample.inflow_cfs = inflow;
        Ok(result)
    }
}

/// Fraction of the current connection discharge applied during combined warmup.
pub(crate) fn warmup_outflow_fraction(remaining: usize, total: usize) -> f32 {
    let library_powf = crate::rule_switches::switches().warmup_weight_intel_powf;
    outflow_fraction(remaining, total, library_powf)
}

/// [`warmup_outflow_fraction`] with its powers from the loaded library when `library_powf`.
fn outflow_fraction(remaining: usize, total: usize, library_powf: bool) -> f32 {
    let split = total / 3;
    if total < 10 || remaining < split {
        return 1.0;
    }
    let power = |x: f32| {
        if library_powf {
            pow32(x, 0.3)
        } else {
            x.powf(0.3)
        }
    };
    let head = (remaining - split) as f32;
    let mut weight = power(head) / power((total - split) as f32);
    if weight >= 0.9 {
        let blend = (weight - 0.9) / 0.1;
        let root = if library_powf {
            half_power32(weight)
        } else {
            weight.sqrt()
        };
        weight = (weight - 0.9) * root / 0.1 + (1.0 - blend) * weight;
    } else if remaining <= 2 * split {
        weight *= head / split as f32;
    }
    1.0 - weight
}

/// Dry-crest `Weir Variables` row under the active rule set.
///
/// HEC-RAS 6.6 writes `0.0` in the reported `Weir Coef` slot (column 7) when crest flow is
/// zero, not `NaN`. HEC-RAS 7.0.2 writes `NaN` in column 7.
pub(crate) fn dry_weir_variables(weir_cfs: f32, ruleset: RuleSet) -> [f32; 9] {
    let dry_coef = match ruleset {
        RuleSet::Hecras66 => 0.0,
        RuleSet::Hecras70 => f32::NAN,
    };
    [
        weir_cfs,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        0.0,
        f32::NAN,
        f32::NAN,
        dry_coef,
        f32::NAN,
    ]
}

fn ogee_ratio(head_ratio: f32, extended: bool) -> Result<f32, String> {
    // Approach-height ratio 0.6. The breakpoints are assumptions until HEC-RAS results confirm
    // them.
    const KNOTS: [[f32; 2]; 6] = [
        [0.0, 0.785],
        [0.04, 0.8],
        [0.16, 0.84],
        [0.31, 0.88],
        [0.61, 0.94],
        [1.0, 1.0],
    ];
    // Behind the switch, above the design head the curve goes on to 1.07 at 1.6 and stays
    // there, as the two-mesh crest applies it (an assumption for a storage connection).
    if extended && head_ratio > 1.0 {
        return Ok(crate::mesh_connection::ogee_ratio(head_ratio));
    }
    let i = KNOTS.partition_point(|row| row[0] < head_ratio).max(1);
    let Some(&[high, b]) = KNOTS.get(i) else {
        return Err("storage crest head exceeds the qualified ogee curve".into());
    };
    let [low, a] = KNOTS[i - 1];
    Ok((b - a) * (high - head_ratio) / (low - high) + b)
}

#[cfg(test)]
mod tests {
    use super::{dry_weir_variables, outflow_fraction, storage_connection};
    use fast_unsteady_bundle::ruleset::RuleSet;

    #[test]
    fn one_storage_connection_is_found_beside_connections_inside_a_mesh() {
        let row = |up: [&str; 2], down: [&str; 2]| {
            [
                "Connection",
                "Weir/Gate/Culverts",
                up[0],
                up[1],
                down[0],
                down[1],
            ]
            .map(str::to_owned)
            .to_vec()
        };
        let dam = row(["SA", "Pool"], ["2D", "Creek"]);
        let levee = row(["2D", "Creek"], ["2D", "Creek"]);
        let between = row(["2D", "Upper"], ["2D", "Creek"]);
        let find = |pools, rows: &[&Vec<String>]| {
            storage_connection(
                pools,
                &rows.iter().map(|r| (*r).clone()).collect::<Vec<_>>(),
            )
        };
        assert_eq!(find(1, &[&dam]), Ok(0));
        assert_eq!(find(1, &[&levee, &dam, &levee]), Ok(1));
        assert!(find(1, &[&dam, &dam]).is_err());
        assert!(find(1, &[&dam, &between]).is_err());
        assert!(find(1, &[&levee]).is_err());
        assert!(find(2, &[&dam]).is_err());
    }

    /// The crest takes the mean of the tail-water line over each span: free flow up to the
    /// crest, the submergence factor with the plan's decay exponent above it, and flow back into
    /// the pool where the mean is above the pool.
    #[test]
    fn a_storage_crest_span_is_submerged_by_the_mean_of_its_tailwater_line() {
        use crate::mesh_connection::ogee_submergence;
        let span = super::CrestSpan {
            face: 0,
            cell: 0,
            interval: 0,
            half: 0,
            floor: 640.0,
            elevation: 657.0,
            length: 10.0,
            station_start: 100.0,
            station_end: 110.0,
        };
        let mut crest = super::Crest {
            coefficient: 3.95,
            design_head: 20.0,
            crest_laws: false,
            tail_side: None,
            decay: 1.0,
            spans: Vec::new(),
        };
        let level = |z: f32| [0.0, z];
        assert_eq!(crest.submergence(&span, 667.0, level(650.0)), [1.0, 0.0]);
        assert_eq!(crest.submergence(&span, 667.0, level(657.0)), [1.0, 0.0]);
        // 5 ft of tail water over the crest under 10 ft of head.
        let [factor, ratio] = crest.submergence(&span, 667.0, level(662.0));
        assert_eq!((factor, ratio), (ogee_submergence(0.5), 0.5));
        // A line from 660 to 664 ft over the span has the same mean.
        let sloped = crest.submergence(&span, 667.0, [0.4, 620.0]);
        assert!((sloped[0] - factor).abs() < 1e-4 && (sloped[1] - ratio).abs() < 1e-4);
        // Tail water above the crest at one end only, with the mean below it, leaves it free.
        assert_eq!(crest.submergence(&span, 667.0, [0.4, 614.5]), [1.0, 0.0]);
        crest.decay = 3.0;
        let [decayed, _] = crest.submergence(&span, 667.0, level(662.0));
        assert!((decayed - factor.powi(3)).abs() < 1e-5);
    }

    /// HEC-RAS 7.0.2 rows of derived BaldEagle p02, spillway segment 2425.1 to 2524.0 ft (crest
    /// 657 ft from 2450 ft): a tail-water cell above the pool sends water back into it. The
    /// stages are the reported ones, so the flow agrees to their 0.00006 ft rounding.
    #[test]
    fn the_storage_crest_flows_back_under_a_higher_tail_water() {
        use crate::mesh_connection::crest_flow_back;
        let law = [3.82, 20.0, 1.0];
        let flow = |pool: f32, tail: f32| {
            crest_flow_back([2450.0, 2524.0], 657.0, law, [0.0, tail], pool)
                .unwrap()
                .discharge
        };
        // (row, pool, tail water, segment flow)
        for (row, pool, tail, native) in [
            (1081, 657.1942, 657.2929, 33.257),
            (1085, 657.2502, 657.8068, 161.998),
            (1091, 657.3348, 658.1393, 274.158),
            (1100, 657.4633, 658.5898, 456.209),
            (1125, 657.8284, 659.631, 989.879),
        ] {
            let q = flow(pool, tail);
            assert!(
                (q / native - 1.0).abs() < 2e-3,
                "row {row}: {q} for {native}"
            );
        }
        // A pool at or above the mean tail water discharges the other way.
        assert!(crest_flow_back([0.0, 10.0], 657.0, law, [0.0, 660.0], 660.0).is_none());
        assert!(crest_flow_back([0.0, 10.0], 657.0, law, [0.4, 657.9], 660.0).is_none());
    }

    /// Flow back over one span leaves its mesh face and counts against the forward spans.
    #[test]
    fn a_pool_takes_the_flow_back_over_its_crest() {
        let mut pool = breached_pool();
        let side = |point: usize| Some(point);
        pool.crest.tail_side = Some(super::ConnectionSide {
            area: 0,
            face_points: vec![0, 1, 2, 3],
            stations: vec![0.0, 4.0, 10.0, 20.0],
            faces: vec![7, 8, 9],
            cells: vec![0, 1, 2],
            cell_inverts: vec![90.0; 3],
            point_faces: (0..4).map(side).collect(),
            // No point face is wet, so every point takes its own cell's stage.
            point_face_cells: vec![Vec::new(); 4],
            point_face_inverts: vec![f32::INFINITY; 4],
            point_face_cell_inverts: vec![Vec::new(); 4],
        });
        let span = |face, interval, [start, end]: [f32; 2]| super::CrestSpan {
            face,
            cell: interval,
            interval,
            half: 0,
            floor: 90.0,
            elevation: 104.0,
            length: end - start,
            station_start: start,
            station_end: end,
        };
        pool.crest.spans = vec![span(7, 0, [0.0, 2.0]), span(8, 1, [4.0, 7.0])];
        let stage = [108.0, 95.0, 95.0];
        let (step, slope) = pool.flows(106.0, 0.0, &stage, &stage, None).unwrap();
        let [(7, back), (8, forward)] = step.face_flows[..] else {
            panic!("{:?}", step.face_flows);
        };
        assert!(back < 0.0 && forward > 0.0, "{back} {forward}");
        assert_eq!(step.sample.weir_cfs, back as f32 + forward as f32);
        assert_eq!(step.connection_areas, [(7, 8.0), (8, 6.0)]);
        assert!(slope > 0.0);
    }

    /// Two perimeter faces whose shared point has no stage face.
    #[test]
    fn a_crest_span_at_a_face_point_without_a_stage_face_has_no_tail_line() {
        let span = |interval, half| super::CrestSpan {
            face: 0,
            cell: 0,
            interval,
            half,
            floor: 640.0,
            elevation: 657.0,
            length: 10.0,
            station_start: 0.0,
            station_end: 10.0,
        };
        let spans = [span(0, 0), span(0, 1), span(1, 0), span(1, 1)];
        let mut crest = super::Crest {
            coefficient: 3.95,
            design_head: 20.0,
            crest_laws: false,
            tail_side: Some(super::ConnectionSide {
                area: 0,
                face_points: vec![0, 1, 2],
                stations: vec![0.0, 20.0, 40.0],
                faces: vec![0, 1],
                cells: vec![0, 1],
                cell_inverts: vec![640.0; 2],
                point_faces: vec![Some(2), None, Some(3)],
                point_face_cells: vec![vec![0], vec![], vec![1]],
                point_face_inverts: vec![640.0, f32::INFINITY, 640.0],
                point_face_cell_inverts: vec![vec![640.0], vec![], vec![640.0]],
            }),
            decay: 1.0,
            spans: Vec::new(),
        };
        let known = |crest: &super::Crest| [0, 1, 2, 3].map(|i| crest.has_tail_line(&spans[i]));
        assert_eq!(known(&crest), [true, false, false, true]);
        // Both sides of that point take their own cell's stage: level lines there.
        let stage = [660.0, 662.0];
        let side = crest.tail_side.as_ref().unwrap();
        let lines = super::MeshConnection::half_lines(side, &stage, &stage);
        assert_eq!([lines[0][1], lines[1][0]], [[0.0, 660.0], [0.0, 662.0]]);
        crest.tail_side = None;
        assert_eq!(known(&crest), [false; 4]);
    }

    /// A pool beside three perimeter faces, 7 to 9, with the breach of `small_breach` at station
    /// 5, one foot from the point between faces 7 and 8.
    fn breached_pool() -> super::PoolConnection {
        let stations = vec![0.0, 4.0, 10.0, 20.0];
        super::PoolConnection {
            area: 0,
            ruleset: RuleSet::Hecras70,
            output_geometry: super::PoolGeometry {
                pool_name: "Pool".into(),
                connection_name: "Dam".into(),
                gate_name: "Gate #1".into(),
                node_pointer: 1,
                reference_station: 1.0,
                breach_station: Some(5.0),
                tailwater_face_points: vec![0, 1, 2, 3],
                tailwater_face_point_stations: stations.clone(),
                segment_stations: stations,
                tailwater_cells: vec![0, 1, 2],
                gate_cells: Vec::new(),
            },
            tailwater_inverts: vec![90.0; 3],
            segment_faces: vec![7, 8, 9],
            gate_reference: 0,
            pool_initial: 106.0,
            curve: vec![[0.0, 90.0], [100.0, 120.0]],
            inflows: Vec::new(),
            schedule: super::Series::constant(0.0),
            stability: 1.0,
            gate: dam_gate(super::BeyondFree::Stop),
            crest: super::Crest {
                coefficient: 3.95,
                design_head: 20.0,
                crest_laws: false,
                tail_side: None,
                decay: 1.0,
                spans: Vec::new(),
            },
            breach: Some(crate::breach::tests::small_breach()),
            breach_pool_iterations: None,
            breach_stage_faces: Vec::new(),
            breach_top: 110.0,
        }
    }

    /// The pipe discharges to the face that holds the breach station alone, however wide it is,
    /// and adds no flow area there; the open breach discharges to every face it crosses.
    #[test]
    fn a_pipe_discharges_to_one_face_and_an_open_breach_to_all_it_crosses() {
        let pool = breached_pool();
        let tail = [98.0; 3];
        let step = |previous, hour: f64| {
            let (mut step, _) = pool.flows(106.0, 0.0, &tail, &tail, None).unwrap();
            let seconds = [hour * 3600.0, (hour + 1.0) * 3600.0];
            pool.apply_breach(&mut step, previous, seconds[1], seconds[0], &[None; 4])
                .unwrap();
            step
        };
        let pipe = step(Default::default(), 0.0);
        let row = pipe.breach.unwrap();
        // 4 ft wide about station 5, from 99 to 103 ft.
        assert_eq!([row.values[2], row.values[9]], [4.0, 103.0]);
        assert!(row.values[6] > 0.0);
        assert_eq!(pipe.face_flows, [(8, f64::from(row.values[6]))]);
        // The pipe's flow area is not the face's: the velocity takes the critical section.
        assert_eq!(pipe.connection_areas, [(8, 0.0)]);
        let open = step(row.progress, 1.0);
        let row = open.breach.unwrap();
        assert!(row.values[9].is_nan());
        let faces: Vec<_> = open.face_flows.iter().map(|&(face, _)| face).collect();
        assert_eq!(faces, [7, 8]);
        assert_eq!(open.connection_areas, [(7, 7.0), (8, 21.0)]);
    }

    #[test]
    fn warmup_weight_library_powers_match_rust_without_the_library() {
        if crate::libm_source() != fast_unsteady_fd1d::libm::PowfSource::Rust {
            return;
        }
        for total in [9, 10, 20, 36, 120] {
            for remaining in 0..total {
                assert_eq!(
                    outflow_fraction(remaining, total, true).to_bits(),
                    outflow_fraction(remaining, total, false).to_bits(),
                    "{remaining} of {total}"
                );
            }
        }
    }

    #[test]
    fn dry_weir_variables_follow_ruleset_weir_coef_sentinel() {
        let v66 = dry_weir_variables(0.0, RuleSet::Hecras66);
        assert_eq!(v66[0], 0.0);
        assert_eq!(v66[4], 0.0);
        assert_eq!(v66[7].to_bits(), 0.0_f32.to_bits());
        for col in [1, 2, 3, 5, 6, 8] {
            assert!(v66[col].is_nan(), "6.6 col {col} must be NaN");
        }

        let v70 = dry_weir_variables(0.0, RuleSet::Hecras70);
        assert_eq!(v70[0], 0.0);
        assert_eq!(v70[4], 0.0);
        for col in [1, 2, 3, 5, 6, 7, 8] {
            assert!(v70[col].is_nan(), "7.0 col {col} must be NaN");
        }
    }

    /// A gate group with the coefficients of the BaldEagle example dam (7 ft wide, sluice 0.65,
    /// orifice 0.8, broad-crested, weir 3), computing `beyond_free` outside free sluice flow.
    fn dam_gate(beyond_free: super::BeyondFree) -> super::Gate {
        let two_g = 2.0 * 32.174_05_f32;
        super::Gate {
            width: 7.0,
            maximum_opening: 15.0,
            invert: 590.0,
            coefficient: 0.65,
            two_g,
            face_cells: Vec::new(),
            law: super::GateCoefficients {
                width: 7.0,
                sluice_coefficient: 0.65,
                orifice_coefficient: 0.8,
                weir_coefficient: 3.0,
                broad_crested: true,
                two_g,
            },
            beyond_free,
        }
    }

    /// Free sluice flow is the same in every mode. Outside it the graded submerged-sluice band
    /// takes the gate law by default, the other states only behind the switch, and a plan whose
    /// decay exponent is not 1 stops on all of them.
    #[test]
    fn the_storage_gate_takes_the_gate_law_in_the_graded_band_and_elsewhere_behind_the_switch() {
        use super::BeyondFree::{All, Graded, Stop};
        use crate::native_pow::pow32;
        let [stop, graded, all] = [dam_gate(Stop), dam_gate(Graded), dam_gate(All)];
        // Free sluice: 40 ft of head, 4 ft open, tailwater below the invert.
        let free = stop.opening_flow(4.0, 40.0, -2.0).unwrap();
        assert_eq!(free, graded.opening_flow(4.0, 40.0, -2.0).unwrap());
        assert_eq!(free, all.opening_flow(4.0, 40.0, -2.0).unwrap());
        let expected = pow32(all.two_g, 0.5) * 0.65 * 7.0 * 4.0 * pow32(40.0, 0.5);
        assert_eq!(free.0.to_bits(), expected.to_bits());
        assert_eq!(free.1, 0.5 * expected / 40.0);
        // A closed gate moves nothing under any tailwater.
        assert_eq!(stop.opening_flow(0.0, 40.0, 39.0).unwrap(), (0.0, 0.0));
        // (head, tail, inside the graded band)
        for (head, tail, in_band) in [
            (40.0, 27.0, true),
            (40.0, 30.0, true),
            (40.0, 35.0, true),
            (40.0, 37.0, false),
            (4.5, -1.0, false),
        ] {
            let stopped = stop.opening_flow(4.0, head, tail).unwrap_err();
            assert!(stopped.contains("left the free sluice range"), "{stopped}");
            let law = all.law.law(4.0, head, tail).unwrap();
            let (flow, slope) = all.opening_flow(4.0, head, tail).unwrap();
            assert_eq!((flow, slope), (law.flow, law.slope));
            assert!(flow > 0.0 && flow < free.0, "{head} {tail}: {flow}");
            match graded.opening_flow(4.0, head, tail) {
                Ok(by_default) => {
                    assert!(in_band, "{head} {tail}");
                    assert_eq!(by_default, (flow, slope));
                }
                Err(e) => {
                    assert!(!in_band, "{head} {tail}: {e}");
                    assert!(e.contains("left the free sluice range"), "{e}");
                }
            }
        }
        // Submerged sluice at S = 0.75 uses 3 (H - T) for H, moved part of the way toward the
        // orifice flow.
        let on = &all;
        let (flow, _) = on.opening_flow(4.0, 40.0, 30.0).unwrap();
        let sluice = pow32(on.two_g, 0.5) * 0.65 * 7.0 * 4.0 * pow32(30.0, 0.5);
        let orifice = 0.8 * 7.0 * 4.0 * pow32(on.two_g * 10.0, 0.5);
        let weight = (0.75 - 0.67) / (0.8 - 0.67);
        assert!((flow - (sluice + weight * (orifice - sluice))).abs() < 1e-2);
        // A tailwater above the pool would reverse the flow: refused.
        let reverse = on.opening_flow(4.0, 20.0, 25.0).unwrap_err();
        assert!(reverse.contains("reverse flow"), "{reverse}");
    }
}
