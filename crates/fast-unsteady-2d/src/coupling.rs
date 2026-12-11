//! One level pool connected to a 2D area by scheduled free-flow sluice gates and an ogee crest.

mod mesh_links;
mod series;

pub(crate) use self::series::Series;

use crate::boundary::BoundaryLine;
use crate::geometry::{Geometry, rows};
use crate::native_pow::pow32;
use crate::regime::RegimeExit;
use fast_unsteady_bundle::Bundle;
use fast_unsteady_results::twod::{PoolGeometry, PoolSample};

const STORAGE: &str = "Geometry/Storage Areas";
const STRUCTURES: &str = "Geometry/Structures";
const GATE: &str = "Geometry/Structures/Gate Groups/Attributes";
const OPENINGS: &str = "Geometry/Structures/Gate Groups/Openings/Attributes";
const INITIAL: &str = "Event Conditions/Unsteady/Initial Conditions";
const FT2_PER_ACRE: f64 = 43_560.0;

#[derive(Debug)]
pub(crate) struct PoolConnection {
    /// The connection's name (`Connection` column of the structure attributes), for errors.
    name: String,
    pub(crate) area: usize,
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
}

#[derive(Debug)]
struct Gate {
    width: f32,
    maximum_opening: f32,
    invert: f32,
    coefficient: f32,
    face_cells: Vec<(usize, usize)>,
}

#[derive(Debug)]
struct Crest {
    coefficient: f32,
    design_head: f32,
    spans: Vec<CrestSpan>,
}

#[derive(Debug)]
struct CrestSpan {
    face: usize,
    cell: usize,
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
    /// DW: crest areas per face with the gate areas added.
    pub(crate) connection_areas: Vec<(usize, f32)>,
    /// SWE-ELM: wetted gate and crest areas per face, kept apart.
    pub(crate) wetted_gates: Vec<(usize, f32)>,
    pub(crate) wetted_crests: Vec<(usize, f32)>,
    stage_at_assembly: f32,
    weir_coefficient: f32,
    tailwater: Vec<f64>,
    level_ft: f64,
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
        if mesh_links::check(h, geometry, &attributes)? && pool_count == 0 {
            return Ok(None);
        }
        if pool_count != 1 || conn_count != 1 {
            return Err("DW coupling requires one storage area and one connection".into());
        }
        let pool = &h.compound_strings(&format!("{STORAGE}/Attributes"), &["Name", "Mode"])?[0];
        let item = &attributes[0];
        if pool[1] != "Elev Vol RC"
            || item[0] != "Connection"
            || item[1] != "Weir/Gate/Culverts"
            || item[2] != "SA"
            || item[3] != pool[0]
            || item[4] != "2D"
            || item[6] != "Ogee"
            || h.compound_number(&id_key, "Culvert Groups")?[0] != 0.0
            || h.compound_number(&id_key, "Gate Groups")?[0] != 1.0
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

        let points = format!("{STRUCTURES}/Default Weir Connectivity");
        let tags = h.compound_strings(&points, &["HW/TW", "RS/FP"])?;
        let stations = h.compound_f32(&points, "Station")?;
        if tags.len() < 2 || stations.len() != tags.len() {
            return Err("storage connection has no ordered face-point stations".into());
        }
        let mut sections = Vec::new();
        for (i, pair) in tags.windows(2).enumerate() {
            let index = |row: &[String]| {
                (row[0] == "TW")
                    .then(|| row[1].parse::<usize>().ok())
                    .flatten()
            };
            let [a, b] = [index(&pair[0]), index(&pair[1])];
            let (a, b) = a
                .zip(b)
                .ok_or("invalid storage tailwater face-point sequence")?;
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

        if shape(GATE)? != 1 {
            return Err("storage connection requires one gate group".into());
        }
        let gate_name = &h.compound_strings(GATE, &["Name"])?[0][0];
        let gate_stations = h.compound_f32(OPENINGS, "Station")?;
        let gate_field = |field| h.compound_f32(GATE, field).map(|v| v[0]);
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
        let gate = Gate {
            width: gate_field("Width")?,
            maximum_opening: gate_field("Height")?,
            invert: gate_field("Invert")?,
            coefficient: gate_field("Sluice Coef")?,
            face_cells,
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
        let profile = rows::<2, _>(
            h.f32_array(&format!("{STRUCTURES}/Profile Data"))?,
            STRUCTURES,
        )?;
        let design_head = h.compound_f32(&id_key, "Weir Design EG Head")?[0];
        let approach = h.compound_f32(&id_key, "Weir Design Spillway HT")?[0];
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
            coefficient: h.compound_f32(&id_key, "Weir Coef")?[0],
            design_head,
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
        for &(lo, hi, face, cell) in &sections {
            // The connection integrates each half-face separately before
            // accumulating its transfer in single precision.
            let mid = 0.5 * (lo + hi);
            for (lo, hi) in [(lo, mid), (mid, hi)] {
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
        let node = h.compound_number(&id_key, "SNN ID")?[0] as usize;
        let schedule = Series::gate(&sidecar, node, gate_name)?;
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
        let output_geometry = PoolGeometry {
            pool_name: pool[0].clone(),
            connection_name: item[7].clone(),
            gate_name: gate_name.clone(),
            node_pointer: i32::try_from(node).map_err(|_| "storage node pointer exceeds int32")?,
            reference_station,
            tailwater_face_points: tags
                .iter()
                .map(|tag| tag[1].parse::<i32>().map_err(|e| e.to_string()))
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
            name: item[7].clone(),
            area,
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
        }))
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

    fn storage_acre_feet(&self, stage: f64) -> f64 {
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
            },
        }
    }

    fn flows(
        &self,
        stage: f32,
        opening: f32,
        tailwater: &[f64],
    ) -> Result<(ConnectionStep, f32), RegimeExit> {
        let exit = |regime, detail: &str| RegimeExit::new(&self.name, regime, detail);
        let mut face_flows =
            Vec::with_capacity(self.gate.face_cells.len() + self.crest.spans.len());
        let mut gate_cfs = 0.0;
        let mut gate_slope = 0.0_f32;
        let mut gate_areas = Vec::<(usize, f32)>::new();
        let gate_head = stage - self.gate.invert;
        let gate_area = ((self.gate.invert + opening) - self.gate.invert) * self.gate.width;
        if opening > self.gate.maximum_opening {
            return Err(
                exit("gate opening", "gate opening exceeds the group height")
                    .head(opening)
                    .margin(self.gate.maximum_opening - opening),
            );
        }
        let mut wetted_gates = Vec::<(usize, f32)>::new();
        for &(face, cell) in &self.gate.face_cells {
            let tw = tailwater[cell] as f32;
            if opening > 0.0
                && (gate_head <= 1.25 * opening || tw - self.gate.invert >= 0.67 * gate_head)
            {
                // Free flow needs head > 1.25 opening and tailwater depth < 0.67 head.
                let margin =
                    (gate_head - 1.25 * opening).min(0.67 * gate_head - (tw - self.gate.invert));
                return Err(exit(
                    "free sluice",
                    "storage connection left the free sluice range",
                )
                .head(gate_head)
                .margin(margin));
            }
            let gravity_root = pow32(64.3481, 0.5);
            let discharge = gravity_root
                * self.gate.coefficient
                * self.gate.width
                * opening
                * pow32(gate_head.max(0.0), 0.5);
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
            if gate_head > 0.0 {
                gate_slope += (discharge * 0.5) / gate_head;
            }
        }
        let mut crest_flows = Vec::<(usize, f32)>::new();
        let mut wetted_crests = Vec::<(usize, f32)>::new();
        let mut piece_discharge = 0.0_f32;
        let mut weighted_coefficient = 0.0_f32;
        let mut crest_area = 0.0_f32;
        let mut face_start_area = 0.0_f32;
        let mut crest_slope = 0.0_f32;
        for span in &self.crest.spans {
            let head = stage - span.elevation;
            if head <= 0.0 {
                continue;
            }
            if tailwater[span.cell] >= f64::from(span.elevation) {
                return Err(exit(
                    "free ogee crest",
                    &format!(
                        "storage connection left the free ogee range at cell {}: tailwater {} ft, crest {} ft",
                        span.cell, tailwater[span.cell], span.elevation
                    ),
                )
                .head(head)
                .margin((f64::from(span.elevation) - tailwater[span.cell]) as f32));
            }
            let ratio = ogee_ratio(head / self.crest.design_head).map_err(|detail| {
                // The qualified table ends at head = design head.
                exit("free ogee crest", &detail)
                    .head(head)
                    .margin(self.crest.design_head - head)
            })?;
            let free_flow = (self.crest.coefficient * span.length) * pow32(head, 1.5);
            let discharge = free_flow * ratio;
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
            crest_area += span.length * head;
            wetted_crests.last_mut().unwrap().1 = crest_area - face_start_area;
            // The ogee design-head multiplier applies to discharge. The storage
            // Jacobian uses the free-flow slope before that correction.
            crest_slope += (1.5 * free_flow) / head.max(0.001);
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
        };
        Ok((step, gate_slope + crest_slope))
    }
}

impl PoolRun<'_> {
    pub(crate) fn all_connection_faces(&self) -> &[usize] {
        &self.model.segment_faces
    }

    pub(crate) fn storage_cubic_feet(&self) -> f64 {
        self.model
            .storage_acre_feet(f64::from(self.accepted.sample.pool_stage_ft))
            * FT2_PER_ACRE
    }

    pub(crate) fn result_sample(&self) -> PoolSample {
        let model = self.model;
        let step = &self.accepted;
        let sample = step.sample;
        let stage = step.stage_at_assembly;
        let tailwater_exact = &step.tailwater;
        let tailwater_cells: Vec<_> = tailwater_exact.iter().map(|&value| value as f32).collect();
        let tail = tailwater_cells[model.gate_reference];
        let mut tailwater_points = vec![tailwater_cells[0]];
        for (z, invert) in tailwater_exact
            .windows(2)
            .zip(model.tailwater_inverts.windows(2))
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
        let stations = &model.output_geometry.tailwater_face_point_stations;
        let end = *model.output_geometry.segment_stations.last().unwrap();
        let upper = stations.partition_point(|&station| station < end);
        if (1..stations.len()).contains(&upper) {
            let offset = stations[upper] - end;
            let span = stations[upper - 1] - stations[upper];
            let rise = tailwater_points[upper] - tailwater_points[upper - 1];
            *tailwater_points.last_mut().unwrap() =
                tailwater_points[upper] + (offset * rise) / span;
        }
        let mut segment_flows = vec![0.0; model.segment_faces.len() + 1];
        for &(face, flow) in &step.face_flows {
            let i = model.segment_faces.iter().position(|&f| f == face).unwrap();
            segment_flows[i] += flow as f32;
        }
        let outflow = sample.gate_cfs + sample.weir_cfs;
        let gate_area =
            ((model.gate.invert + sample.opening_ft) - model.gate.invert) * model.gate.width;
        let gate_submergence = if sample.gate_cfs > 0.0 {
            let ratio = (tail - model.gate.invert).max(0.0) / (stage - model.gate.invert);
            ratio * sample.gate_cfs / sample.gate_cfs
        } else {
            0.0
        };
        let mut weir = [
            sample.weir_cfs,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            0.0,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        if sample.weir_cfs > 0.0 {
            let mut width = 0.0;
            let mut area = 0.0;
            let mut start = f32::INFINITY;
            let mut end = f32::NEG_INFINITY;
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
            weir = [
                sample.weir_cfs,
                start,
                end,
                width,
                weir[4],
                area / width,
                area,
                step.weir_coefficient,
                0.0,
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
            structure: [outflow, sample.weir_cfs, stage, tail, sample.gate_cfs],
            weir,
            segment_flows,
            tailwater_cells,
            tailwater_points,
        }
    }

    pub(crate) fn initial_conditions(&self, tailwater: &[f64]) -> Result<ConnectionStep, String> {
        let opening = self.model.schedule.at(0.0);
        let (mut step, _) = self
            .model
            .flows(self.model.pool_initial, opening, tailwater)
            .map_err(|exit| exit.at_seconds(0.0))?;
        step.sample.inflow_cfs = self.model.inflows.iter().map(|s| s.at(0.0)).sum();
        Ok(step)
    }

    pub(crate) fn trial(
        &self,
        elapsed: f64,
        seconds: f64,
        tailwater: &[f64],
        outflow_fraction: f32,
    ) -> Result<ConnectionStep, String> {
        let hour = (elapsed / 3600.0) as f32;
        let opening = self.model.schedule.at(hour);
        let inflow = self.model.inflows.iter().map(|s| s.at(hour)).sum::<f32>();
        let stage = self.accepted.level_ft as f32;
        let (mut result, outflow_slope) = self
            .model
            .flows(stage, opening, tailwater)
            .map_err(|exit| exit.at_seconds(elapsed))?;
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
        let outflow = result.sample.gate_cfs + result.sample.weir_cfs;
        let area_rate =
            (self.model.surface_area_acres(stage) * FT2_PER_ACRE as f32) / seconds as f32;
        let diagonal = area_rate + outflow_slope * (self.model.stability * outflow_fraction);
        result.level_ft = self.accepted.level_ft + f64::from((inflow - outflow) / diagonal);
        result.sample.pool_stage_ft = result.level_ft as f32;
        result.sample.inflow_cfs = inflow;
        Ok(result)
    }
}

/// Fraction of the current connection discharge applied during combined warmup.
pub(crate) fn warmup_outflow_fraction(remaining: usize, total: usize) -> f32 {
    let split = total / 3;
    if total < 10 || remaining < split {
        return 1.0;
    }
    let head = (remaining - split) as f32;
    let mut weight = head.powf(0.3) / ((total - split) as f32).powf(0.3);
    if weight >= 0.9 {
        let blend = (weight - 0.9) / 0.1;
        weight = (weight - 0.9) * weight.sqrt() / 0.1 + (1.0 - blend) * weight;
    } else if remaining <= 2 * split {
        weight *= head / split as f32;
    }
    1.0 - weight
}

fn ogee_ratio(head_ratio: f32) -> Result<f32, String> {
    // Approach-height ratio 0.6. Breakpoints are from the native free-crest correction.
    const KNOTS: [[f32; 2]; 6] = [
        [0.0, 0.785],
        [0.04, 0.8],
        [0.16, 0.84],
        [0.31, 0.88],
        [0.61, 0.94],
        [1.0, 1.0],
    ];
    let i = KNOTS.partition_point(|row| row[0] < head_ratio).max(1);
    let Some(&[high, b]) = KNOTS.get(i) else {
        return Err("storage crest head exceeds the qualified ogee curve".into());
    };
    let [low, a] = KNOTS[i - 1];
    Ok((b - a) * (high - head_ratio) / (low - high) + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The storage-connection table ends at head = design head and refuses above it, where the
    /// mesh-connection table (`mesh_connection.rs`) continues to 1.6. Pinned, not endorsed:
    /// hydraulics are unchanged until a native above-design-head case settles the knots.
    #[test]
    fn ogee_ratio_stops_at_the_design_head() {
        assert_eq!(ogee_ratio(0.0), Ok(0.785));
        assert_eq!(ogee_ratio(1.0), Ok(1.0));
        assert_eq!(
            ogee_ratio(1.0001),
            Err("storage crest head exceeds the qualified ogee curve".to_string())
        );
        assert!(ogee_ratio(1.6).is_err());
    }

    #[test]
    fn a_regime_exit_names_the_structure_time_head_and_margin() {
        // The ogee refusal as `flows` builds it: head above design head, negative margin.
        let detail = ogee_ratio(1.2).unwrap_err();
        let exit = RegimeExit::new("Spillway", "free ogee crest", &detail)
            .head(4.5)
            .margin(-0.5);
        let message = exit.at_seconds(36_000.0);
        assert!(
            message.starts_with("Spillway: left the free ogee crest regime"),
            "{message}"
        );
        assert!(message.contains("head 4.5 ft, margin -0.5 ft"), "{message}");
        assert!(
            message.contains("exceeds the qualified ogee curve"),
            "{message}"
        );
        assert!(message.ends_with("at t = 36000 s"), "{message}");
    }
}
