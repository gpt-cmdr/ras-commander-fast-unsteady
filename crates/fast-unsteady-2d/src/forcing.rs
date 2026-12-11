//! Face properties and external boundary terms for the DW volume solve.

use crate::boundary::{BoundaryKind, BoundaryLine, Hydrograph};
use crate::dw::{FacePressure, FaceTerm, PreparedFaces, Step};
use crate::dw_gradient::FaceGradient;
use crate::geometry::FlowArea;
use crate::htab::{FaceHydraulics, face_section, face_section_with_mode};
use crate::structure_velocity::connection_velocity;
use crate::tuning::FloatingPointMode;
use rayon::ThreadPool;
use std::sync::Arc;

// Convert each roughness table knot from SI to the engine's English hydraulic units.
pub(crate) const MANNING_ENGLISH_SCALE: f64 = 0.6729843849755062; // 0.3048^(1/3)
const GRADIENT_ROOT_FLOOR: f64 = 1e-6;
const MINIMUM_FACE_RADIUS_FT: f64 = 1e-6;
const MINIMUM_NORMAL_SLOPE: f64 = 1e-10;
const FACE_GRAIN: usize = 96;

type FacePartition<'a> = (usize, ((&'a mut [FaceTerm], &'a mut [f64]), &'a mut [f64]));

pub struct FaceForcing<'a> {
    area: &'a FlowArea,
    boundaries: &'a [BoundaryLine],
    gradients: Vec<FaceGradient>,
    normal_gradient: Vec<f64>,
    terms: Vec<FaceTerm>,
    implicit_face_weights: Vec<f64>,
    corrected_stage_weights: Vec<f64>,
    pressure: Vec<FacePressure>,
    flow_area: Vec<f64>,
    previous_stage: Vec<f64>,
    flow_stages: Vec<Option<f32>>,
    next_flow_stages: Vec<Option<f32>>,
    flow_face_stages: Vec<f32>,
    next_flow_face_stages: Vec<f32>,
    connection_velocities: Vec<(usize, f32)>,
    normal_depth_flows: Vec<(usize, f64)>,
    /// Per face, the position of its first entry in `connection_velocities`:
    /// replaces a linear search per face and step; `NO_SLOT` when absent).
    connection_slot: Vec<u32>,
    /// Per face, the position of its first entry in `normal_depth_flows`.
    normal_depth_slot: Vec<u32>,
    fp_mode: FloatingPointMode,
    workers: Option<Arc<ThreadPool>>,
}

const NO_SLOT: u32 = u32::MAX;

impl<'a> FaceForcing<'a> {
    pub fn new(area: &'a FlowArea, boundaries: &'a [BoundaryLine]) -> Result<Self, String> {
        Self::new_with_fp_mode(area, boundaries, FloatingPointMode::from_env())
    }

    pub fn new_with_fp_mode(
        area: &'a FlowArea,
        boundaries: &'a [BoundaryLine],
        fp_mode: FloatingPointMode,
    ) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.faces.len();
        let gradients = FaceGradient::build_with_mode(mesh, fp_mode)?;
        let pressure = gradients
            .iter()
            .map(|g| FacePressure {
                factor: 0.0,
                inverse_distance: g.inverse_distance,
            })
            .collect();
        let flow_face_stages: Vec<_> = mesh.faces.iter().map(|f| f.minimum_elevation).collect();
        Ok(Self {
            area,
            boundaries,
            gradients,
            normal_gradient: vec![0.0; n],
            terms: vec![FaceTerm::Closed; n],
            implicit_face_weights: vec![0.0; n],
            corrected_stage_weights: vec![0.0; n],
            pressure,
            flow_area: vec![0.0; n],
            previous_stage: vec![0.0; mesh.physical_cell_count],
            flow_stages: vec![None; boundaries.len()],
            next_flow_stages: vec![None; boundaries.len()],
            next_flow_face_stages: flow_face_stages.clone(),
            flow_face_stages,
            connection_velocities: Vec::new(),
            normal_depth_flows: Vec::new(),
            connection_slot: vec![NO_SLOT; n],
            normal_depth_slot: vec![NO_SLOT; n],
            fp_mode,
            workers: None,
        })
    }

    /// Active floating-point evaluation mode.
    pub fn fp_mode(&self) -> FloatingPointMode {
        self.fp_mode
    }

    fn section(&self, face: usize, stage: f64) -> (f64, f64, f64) {
        section_two_thirds_with_mode(self.area, face, stage, self.fp_mode)
    }

    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.workers = workers;
    }

    pub fn update(
        &mut self,
        stage: &[f64],
        time_seconds: f64,
        flow_multiplier: f64,
    ) -> Result<&[FaceTerm], String> {
        self.update_with_ramp(stage, time_seconds, flow_multiplier, None, 1.0)?;
        self.accept_flow_stages();
        Ok(&self.terms)
    }

    pub(crate) fn accept_flow_stages(&mut self) {
        self.flow_stages.copy_from_slice(&self.next_flow_stages);
        self.flow_face_stages
            .copy_from_slice(&self.next_flow_face_stages);
    }

    pub(crate) fn update_with_ramp(
        &mut self,
        stage: &[f64],
        time_seconds: f64,
        flow_multiplier: f64,
        warmup_ramp: Option<f32>,
        implicit_seconds: f64,
    ) -> Result<&[FaceTerm], String> {
        let _p = crate::prof::phase("dw.forcing");
        let mesh = &self.area.mesh;
        if stage.len() != mesh.physical_cell_count
            || !time_seconds.is_finite()
            || !flow_multiplier.is_finite()
            || flow_multiplier < 0.0
        {
            return Err("invalid DW forcing state".into());
        }
        self.previous_stage.copy_from_slice(stage);
        for &(face, _) in &self.connection_velocities {
            self.connection_slot[face] = NO_SLOT;
        }
        for &(face, _) in &self.normal_depth_flows {
            self.normal_depth_slot[face] = NO_SLOT;
        }
        self.connection_velocities.clear();
        self.normal_depth_flows.clear();
        let area = self.area;
        let gradients = &self.gradients;
        let fp_mode = self.fp_mode;
        let initialize_face =
            |i: usize, term: &mut FaceTerm, wetted: &mut f64, normal: &mut f64| {
                let face = &mesh.faces[i];
                let [a, b] = face.cells;
                *normal = 0.0;
                if mesh.boundary_cell(i).is_some() {
                    *term = FaceTerm::Closed;
                    *wetted = 0.0;
                } else {
                    let face_stage = interior_face_stage_with_mode(
                        [stage[a], stage[b]],
                        face.cells
                            .map(|cell| f64::from(mesh.cells[cell].minimum_elevation)),
                        f64::from(face.minimum_elevation),
                        fp_mode,
                    );
                    let (section_area, conductance, radius) =
                        section_two_thirds_with_mode(area, i, face_stage, fp_mode);
                    *wetted = section_area;
                    if radius > MINIMUM_FACE_RADIUS_FT {
                        *normal = gradients[i].normal(stage[a], stage[b]);
                        *term = FaceTerm::Interior { conductance };
                    } else {
                        *term = FaceTerm::Closed;
                    }
                }
            };
        let (terms, wetted, normals) = (
            &mut self.terms,
            &mut self.flow_area,
            &mut self.normal_gradient,
        );
        if let Some(pool) = &self.workers {
            let grain = terms
                .len()
                .div_ceil(pool.current_num_threads() + 1)
                .max(FACE_GRAIN);
            let mut partitions = terms
                .chunks_mut(grain)
                .zip(wetted.chunks_mut(grain))
                .zip(normals.chunks_mut(grain))
                .enumerate();
            let initialize_partition =
                |(partition, ((terms, wetted), normals)): FacePartition<'_>| {
                    for (offset, ((term, area), normal)) in
                        terms.iter_mut().zip(wetted).zip(normals).enumerate()
                    {
                        initialize_face(partition * grain + offset, term, area, normal);
                    }
                };
            pool.in_place_scope(|scope| {
                let first = partitions.next();
                for partition in partitions {
                    scope.spawn(move |_| initialize_partition(partition));
                }
                if let Some(first) = first {
                    initialize_partition(first);
                }
            });
        } else {
            for (face, ((term, area), normal)) in
                terms.iter_mut().zip(wetted).zip(normals).enumerate()
            {
                initialize_face(face, term, area, normal);
            }
        }
        self.next_flow_stages.copy_from_slice(&self.flow_stages);
        self.next_flow_face_stages
            .copy_from_slice(&self.flow_face_stages);
        for (line_index, bc) in self.boundaries.iter().enumerate() {
            match &bc.kind {
                BoundaryKind::Flow {
                    series,
                    energy_slope,
                } => {
                    let scaled = sampled_flow(series, time_seconds, flow_multiplier, warmup_ramp);
                    self.next_flow_stages[line_index] = distribute_flow_with_mode(
                        self.area,
                        bc,
                        scaled,
                        *energy_slope,
                        self.flow_stages[line_index],
                        self.fp_mode,
                        |face, discharge, area, elevation| {
                            self.terms[face] = FaceTerm::Flux { discharge };
                            self.flow_area[face] = area;
                            let invert = f64::from(mesh.faces[face].minimum_elevation);
                            if elevation > invert {
                                self.next_flow_face_stages[face] = elevation as f32;
                                // Native's ghost cell holds max(cell stage, face invert). A flow
                                // face that carries water into a cell below its invert keeps that
                                // drop as its normal gradient, which enters the tangential
                                // gradient of the neighbouring faces (BaldEagle p18 inflow).
                                let [a, b] = mesh.faces[face].cells;
                                let cell_stage =
                                    stage[if a < mesh.physical_cell_count { a } else { b }];
                                let ghost = cell_stage.max(invert);
                                let [za, zb] = if a < mesh.physical_cell_count {
                                    [cell_stage, ghost]
                                } else {
                                    [ghost, cell_stage]
                                };
                                self.normal_gradient[face] = self.gradients[face].normal(za, zb);
                            }
                        },
                    )?;
                }
                BoundaryKind::Stage {
                    series,
                    use_initial_stage,
                } => {
                    let elevation =
                        sampled_stage(series, time_seconds, *use_initial_stage, warmup_ramp);
                    for face in &bc.faces {
                        let (cell, sign) = mesh.boundary_cell(face.index).unwrap();
                        let (area, conveyance, radius) = self.section(face.index, elevation);
                        let mut conductance = 0.0;
                        if radius > MINIMUM_FACE_RADIUS_FT {
                            self.normal_gradient[face.index] = f64::from(sign)
                                * self.gradients[face.index].normal(stage[cell], elevation);
                            conductance = conveyance;
                        }
                        self.terms[face.index] = FaceTerm::Stage {
                            conductance,
                            elevation,
                        };
                        // A stage boundary prescribes the whole hydraulic face.
                        self.flow_area[face.index] = area;
                    }
                }
                BoundaryKind::NormalDepth { energy_slope } => {
                    for face in &bc.faces {
                        let (cell, sign) = mesh.boundary_cell(face.index).unwrap();
                        let (area, conveyance, radius) = self.section(face.index, stage[cell]);
                        // The native normal-depth boundary uses the full hydraulic face.
                        let root = energy_slope.sqrt();
                        let discharge = if *energy_slope > MINIMUM_NORMAL_SLOPE {
                            f64::from(sign) * (conveyance * energy_slope / root)
                        } else {
                            0.0
                        };
                        let report_flow = if radius > MINIMUM_FACE_RADIUS_FT
                            && *energy_slope >= MINIMUM_NORMAL_SLOPE
                        {
                            f64::from(sign) * (conveyance * (energy_slope / root))
                        } else {
                            0.0
                        };
                        self.terms[face.index] = FaceTerm::Flux { discharge };
                        self.flow_area[face.index] = area;
                        if self.normal_depth_slot[face.index] == NO_SLOT {
                            self.normal_depth_slot[face.index] =
                                self.normal_depth_flows.len() as u32;
                        }
                        self.normal_depth_flows.push((face.index, report_flow));
                    }
                }
            }
        }
        self.implicit_face_weights.fill(0.0);

        self.corrected_stage_weights.fill(0.0);
        for (face, term) in self.terms.iter().enumerate() {
            if let FaceTerm::Stage {
                conductance,
                elevation,
            } = *term
                && conductance > 0.0
            {
                let (h, _, r23) =
                    table_section_r23_with_mode(self.area, face, elevation, self.fp_mode);
                // The later outer iterations multiply by area before dividing by roughness.
                self.corrected_stage_weights[face] = (r23 * h.area) / h.manning_n;
            }
        }
        for (face, term) in self.terms.iter_mut().enumerate() {
            self.pressure[face].factor = 0.0;
            match term {
                FaceTerm::Interior { conductance } | FaceTerm::Stage { conductance, .. }
                    if *conductance > 0.0 =>
                {
                    let geometry = &self.gradients[face];
                    let root = geometry
                        .gradient_root(&self.normal_gradient, face)
                        .max(GRADIENT_ROOT_FLOOR);
                    let gradient_factor = 1.0 / root;
                    self.implicit_face_weights[face] = (*conductance * implicit_seconds)
                        * gradient_factor
                        * geometry.inverse_distance;
                    self.corrected_stage_weights[face] = (self.corrected_stage_weights[face]
                        * implicit_seconds)
                        * gradient_factor
                        * geometry.inverse_distance;
                    self.pressure[face].factor = *conductance * gradient_factor;
                    *conductance = self.pressure[face].factor * geometry.inverse_distance;
                }
                _ => {}
            }
        }
        Ok(&self.terms)
    }

    pub(crate) fn prepared_terms(&self) -> (&[FaceTerm], PreparedFaces<'_>) {
        (
            &self.terms,
            PreparedFaces {
                weights: &self.implicit_face_weights,
                outer_stage_weights: &self.corrected_stage_weights,
                pressure: &self.pressure,
            },
        )
    }

    pub(crate) fn add_connection_flow(&mut self, face: usize, inflow_cfs: f64) {
        let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
        let previous = match self.terms[face] {
            FaceTerm::Flux { discharge } => discharge,
            _ => 0.0,
        };
        self.terms[face] = FaceTerm::Flux {
            discharge: previous - f64::from(sign) * inflow_cfs,
        };
        self.flow_area[face] = self.section(face, self.previous_stage[cell]).0;
    }

    pub(crate) fn record_connection_velocities(
        &mut self,
        faces: impl IntoIterator<Item = usize>,
        discharge: &[f64],
        connection_areas: &[(usize, f32)],
    ) {
        let mut minimum_energy = 3.4e38_f32;
        for face in faces {
            let discharge = discharge[face] as f32;
            if self.connection_slot[face] == NO_SLOT {
                self.connection_slot[face] = self.connection_velocities.len() as u32;
            }
            if discharge == 0.0 {
                self.connection_velocities.push((face, 0.0));
                continue;
            }
            let (cell, _) = self.area.mesh.boundary_cell(face).unwrap();
            let connection_area = connection_areas
                .iter()
                .find_map(|&(index, area)| (index == face).then_some(area));
            let velocity = connection_velocity(
                self.area,
                face,
                discharge,
                connection_area,
                self.previous_stage[cell] as f32,
                &mut minimum_energy,
            );
            self.connection_velocities.push((face, velocity));
        }
    }

    /// Report zero velocity on these connection faces, replacing any recorded value.
    pub(crate) fn zero_connection_velocities(&mut self, faces: impl IntoIterator<Item = usize>) {
        for face in faces {
            match self
                .connection_velocities
                .iter_mut()
                .find(|(f, _)| *f == face)
            {
                Some((_, velocity)) => *velocity = 0.0,
                None => self.connection_velocities.push((face, 0.0)),
            }
        }
    }

    pub fn ghost_stage_at_face(&self, face: usize, physical_stage: f64) -> f64 {
        let elevation = match self.terms[face] {
            FaceTerm::Stage { elevation, .. } => elevation,
            _ => physical_stage,
        };
        elevation.max(f64::from(self.area.mesh.faces[face].minimum_elevation))
    }

    pub fn velocity(&self, face: usize, discharge: f64) -> f64 {
        let area = self.flow_area[face];
        if area > 0.0 { discharge / area } else { 0.0 }
    }

    pub(crate) fn output_velocity(
        &self,
        face: usize,
        discharge: f64,
        stage: &[f64],
        initial: bool,
    ) -> f32 {
        if let Some(&slot) = self.connection_slot.get(face)
            && slot != NO_SLOT
        {
            return self.connection_velocities[slot as usize].1;
        }
        let area = self.flow_area[face];
        match self.terms[face] {
            FaceTerm::Stage { elevation, .. } if area > 0.0 && !initial => {
                // Main-run stage BC output divides rounded discharge by rounded area.
                let (cell, sign) = self.area.mesh.boundary_cell(face).unwrap();
                let discharge =
                    f64::from(sign) * self.stage_line_discharge(face, stage[cell], elevation);
                discharge as f32 / area as f32
            }
            FaceTerm::Flux { .. } => match self.normal_depth_flow(face) {
                Some(flow) => flow as f32 / area.max(1e-10) as f32,
                None if discharge == 0.0 => discharge as f32,
                None => self.velocity(face, discharge) as f32,
            },
            FaceTerm::Interior { conductance } if conductance > 0.0 && discharge == 0.0 => -0.0,
            // The starting state reports a still closed face as +0; later rows keep the sign
            // (BaldEagle p18 Dam faces at the start, Upper face 630 at row 262).
            FaceTerm::Closed if initial => self.closed_boundary_velocity(face, stage) + 0.0,
            FaceTerm::Closed => self.closed_boundary_velocity(face, stage),
            _ => self.velocity(face, discharge) as f32,
        }
    }

    fn normal_depth_flow(&self, face: usize) -> Option<f64> {
        match self.normal_depth_slot.get(face) {
            Some(&slot) if slot != NO_SLOT => Some(self.normal_depth_flows[slot as usize].1),
            _ => None,
        }
    }

    fn stage_line_discharge(&self, face: usize, stage: f64, elevation: f64) -> f64 {
        let pressure = self.pressure[face];
        let inverse_distance = self.gradients[face].output_inverse_distance;
        pressure.factor * (stage * inverse_distance - elevation * inverse_distance)
    }

    pub(crate) fn visit_boundary_volume(
        &self,
        previous: &Step,
        current: &Step,
        sample_time: f64,
        seconds: f64,
        theta: f64,
        mut add: impl FnMut(f64),
    ) {
        for line in self.boundaries {
            if let BoundaryKind::Flow { series, .. } = &line.kind {
                // Accounting uses the prescribed ordinate before splitting it among faces.
                add(-series.at(sample_time) * seconds);
                continue;
            }
            for entry in &line.faces {
                let face = entry.index;
                let (cell, direction) = self.area.mesh.boundary_cell(face).unwrap();
                let sign = f64::from(direction);
                let outward = match self.terms[face] {
                    FaceTerm::Stage { elevation, .. } => {
                        self.stage_line_discharge(face, current.stage[cell], elevation)
                    }
                    _ => sign * current.discharge[face],
                };
                let weighted = theta * outward + (1.0 - theta) * sign * previous.discharge[face];
                add(weighted * seconds);
            }
        }
    }

    pub(crate) fn boundary_output(
        &self,
        line_index: usize,
        stage: &[f64],
        discharge: &[f64],
        initial: bool,
    ) -> (f32, Vec<[f32; 2]>) {
        let line = &self.boundaries[line_index];
        let mesh = &self.area.mesh;
        let samples: Vec<_> = line
            .faces
            .iter()
            .map(|entry| {
                let face = entry.index;
                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                let outward = discharge[face] * f64::from(sign);
                match self.terms[face] {
                    FaceTerm::Stage { elevation, .. } => {
                        let flow = if !initial && self.flow_area[face] > 0.0 {
                            self.stage_line_discharge(face, stage[cell], elevation)
                        } else {
                            outward
                        };
                        [
                            elevation as f32,
                            if flow == 0.0 { 0.0 } else { flow as f32 },
                        ]
                    }
                    FaceTerm::Flux { .. } if matches!(&line.kind, BoundaryKind::Flow { .. }) => {
                        let flow = if initial {
                            0.0
                        } else if outward == 0.0 {
                            -0.0
                        } else {
                            -outward
                        };
                        [self.flow_face_stages[face], flow as f32]
                    }
                    FaceTerm::Flux { .. }
                        if matches!(&line.kind, BoundaryKind::NormalDepth { .. }) =>
                    {
                        // The outflow uses the section from the start of the step.
                        let invert = mesh.faces[face].minimum_elevation;
                        let outward = self.normal_depth_flow(face).unwrap() * f64::from(sign);
                        let elevation = if outward == 0.0 {
                            invert
                        } else {
                            (self.previous_stage[cell] as f32).max(invert)
                        };
                        [elevation, outward as f32]
                    }
                    _ => [stage[cell] as f32, outward as f32],
                }
            })
            .collect();
        let stage = match &line.kind {
            BoundaryKind::Stage { .. } => samples[0][0],
            BoundaryKind::Flow { .. } => self.flow_stages[line_index]
                .unwrap_or_else(|| samples.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min)),
            BoundaryKind::NormalDepth { .. } => {
                let flow = samples.iter().map(|v| f64::from(v[1].abs())).sum::<f64>();
                if flow > f64::from(1e-5_f32) {
                    let weighted = samples
                        .iter()
                        .map(|&[stage, discharge]| f64::from(stage) * f64::from(discharge.abs()))
                        .sum::<f64>();
                    (weighted / flow) as f32
                } else {
                    // Assumption: this negligible-flow branch is not yet checked against a HEC-RAS result.
                    samples.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min)
                }
            }
        };
        (stage, samples)
    }

    fn closed_boundary_velocity(&self, face: usize, stage: &[f64]) -> f32 {
        let Some((cell, sign)) = self.area.mesh.boundary_cell(face) else {
            return 0.0;
        };
        let invert = f64::from(self.area.mesh.faces[face].minimum_elevation);
        let previous = self.previous_stage[cell];
        if previous <= invert {
            return 0.0;
        }
        let (area, conveyance, radius) = self.section(face, previous);
        if area <= 0.0 || radius <= MINIMUM_FACE_RADIUS_FT {
            return 0.0;
        }
        // The solved ghost follows the physical stage with a floor at the face invert.
        // A face can carry a small diagnostic velocity on the step it dries.
        let current = stage[cell];
        let ghost = current.max(invert);
        let difference = if sign > 0 {
            ghost - current
        } else {
            current - ghost
        };
        let geometry = &self.gradients[face];
        let root = geometry
            .gradient_root(&self.normal_gradient, face)
            .max(GRADIENT_ROOT_FLOOR);
        let flow = -(conveyance / root) * geometry.inverse_distance * difference;
        (flow / area) as f32
    }
    pub fn maximum_courant(&self, seconds: f64, discharge: &[f64]) -> f64 {
        discharge
            .iter()
            .enumerate()
            .map(|(i, &q)| self.velocity(i, q).abs() * seconds * self.gradients[i].inverse_distance)
            .fold(0.0, f64::max)
    }
}

pub(crate) fn sampled_flow(
    series: &Hydrograph,
    seconds: f64,
    multiplier: f64,
    warmup_ramp: Option<f32>,
) -> f64 {
    let flow = series.at(seconds);
    match warmup_ramp {
        Some(weight) => f64::from(flow as f32 * weight),
        None => flow * multiplier,
    }
}

pub(crate) fn sampled_stage(
    series: &Hydrograph,
    seconds: f64,
    use_initial_stage: bool,
    warmup_ramp: Option<f32>,
) -> f64 {
    let elevation = series.at(seconds);
    if let (Some(weight), true) = (warmup_ramp, use_initial_stage) {
        let initial = series.at(0.0) as f32;
        f64::from((1.0 - weight) * initial + weight * elevation as f32)
    } else {
        elevation
    }
}

pub(crate) fn table_section(area: &FlowArea, face: usize, stage: f64) -> (FaceHydraulics, f64) {
    table_section_with_mode(area, face, stage, FloatingPointMode::LegacyParity)
}

pub(crate) fn table_section_with_mode(
    area: &FlowArea,
    face: usize,
    stage: f64,
    mode: FloatingPointMode,
) -> (FaceHydraulics, f64) {
    let geom = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    match mode {
        FloatingPointMode::LegacyParity => {
            let compute =
                || face_section(curve, f64::from(geom.length), stage, MANNING_ENGLISH_SCALE);
            if crate::tuning::switches().face_memo && !stage.is_nan() {
                area.tables.face_memo.get_or(face, stage, compute)
            } else {
                compute()
            }
        }
        FloatingPointMode::WellBalanced => face_section_with_mode(
            curve,
            f64::from(geom.length),
            stage,
            MANNING_ENGLISH_SCALE,
            mode,
        ),
    }
}

/// Like [`table_section`], also caching `native_pow::pow(radius, 2.0 / 3.0)` inside `FaceMemo`.
#[allow(dead_code)]
pub(crate) fn table_section_r23(
    area: &FlowArea,
    face: usize,
    stage: f64,
) -> (FaceHydraulics, f64, f64) {
    table_section_r23_with_mode(area, face, stage, FloatingPointMode::LegacyParity)
}

pub(crate) fn table_section_r23_with_mode(
    area: &FlowArea,
    face: usize,
    stage: f64,
    mode: FloatingPointMode,
) -> (FaceHydraulics, f64, f64) {
    let geom = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    let pow23 = |r: f64| crate::native_pow::pow(r, 2.0 / 3.0);
    match mode {
        FloatingPointMode::LegacyParity => {
            let compute =
                || face_section(curve, f64::from(geom.length), stage, MANNING_ENGLISH_SCALE);
            if crate::tuning::switches().face_memo && !stage.is_nan() {
                area.tables
                    .face_memo
                    .get_or_with_pow::<4>(face, stage, compute, pow23)
            } else {
                let (h, r) = compute();
                let p = if r > 0.0 { pow23(r) } else { 0.0 };
                (h, r, p)
            }
        }
        FloatingPointMode::WellBalanced => {
            let (h, r) = face_section_with_mode(
                curve,
                f64::from(geom.length),
                stage,
                MANNING_ENGLISH_SCALE,
                mode,
            );
            let p = if r > 0.0 { pow23(r) } else { 0.0 };
            (h, r, p)
        }
    }
}

/// Like [`table_section`], also caching `native_pow::pow(radius, 4.0 / 3.0)` inside `FaceMemo`.
#[allow(dead_code)]
pub(crate) fn table_section_r43(
    area: &FlowArea,
    face: usize,
    stage: f64,
) -> (FaceHydraulics, f64, f64) {
    table_section_r43_with_mode(area, face, stage, FloatingPointMode::LegacyParity)
}

pub(crate) fn table_section_r43_with_mode(
    area: &FlowArea,
    face: usize,
    stage: f64,
    mode: FloatingPointMode,
) -> (FaceHydraulics, f64, f64) {
    let geom = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    match mode {
        FloatingPointMode::LegacyParity => {
            let compute =
                || face_section(curve, f64::from(geom.length), stage, MANNING_ENGLISH_SCALE);
            let pow43 = |r: f64| crate::native_pow::pow(r, 4.0 / 3.0);
            if crate::tuning::switches().face_memo && !stage.is_nan() {
                area.tables
                    .face_memo
                    .get_or_with_pow::<5>(face, stage, compute, pow43)
            } else {
                let (h, r) = compute();
                let p = if r > 0.0 { pow43(r) } else { 0.0 };
                (h, r, p)
            }
        }
        FloatingPointMode::WellBalanced => {
            let (h, r) = face_section_with_mode(
                curve,
                f64::from(geom.length),
                stage,
                MANNING_ENGLISH_SCALE,
                mode,
            );
            let p = if r > 0.0 {
                r * crate::tuning::cbrt_no_fma(r)
            } else {
                0.0
            };
            (h, r, p)
        }
    }
}

fn section_two_thirds_with_mode(
    area: &FlowArea,
    face: usize,
    stage: f64,
    mode: FloatingPointMode,
) -> (f64, f64, f64) {
    let (h, radius, r23) = table_section_r23_with_mode(area, face, stage, mode);
    let conveyance = if h.area <= 0.0 || radius <= 0.0 || h.manning_n <= 0.0 {
        0.0
    } else {
        (r23 / h.manning_n) * h.area
    };
    (h.area, conveyance, radius)
}

fn section_with_exponent(
    area: &FlowArea,
    face: usize,
    stage: f64,
    exponent: f64,
    mode: FloatingPointMode,
) -> (f64, f64, f64) {
    let (h, radius) = table_section_with_mode(area, face, stage, mode);
    let conveyance = if h.area <= 0.0 || radius <= 0.0 || h.manning_n <= 0.0 {
        0.0
    } else {
        (crate::native_pow::pow(radius, exponent) / h.manning_n) * h.area
    };
    (h.area, conveyance, radius)
}

/// Split a signed line hydrograph over its hydraulic sections. The stage is
/// retained as the initial guess for the next boundary evaluation.
#[allow(dead_code)]
pub(crate) fn distribute_flow(
    area: &FlowArea,
    line: &BoundaryLine,
    flow: f64,
    slope: f64,
    previous: Option<f32>,
    set_face: impl FnMut(usize, f64, f64, f64),
) -> Result<Option<f32>, String> {
    distribute_flow_with_mode(
        area,
        line,
        flow,
        slope,
        previous,
        FloatingPointMode::LegacyParity,
        set_face,
    )
}

pub(crate) fn distribute_flow_with_mode(
    area: &FlowArea,
    line: &BoundaryLine,
    flow: f64,
    slope: f64,
    previous: Option<f32>,
    mode: FloatingPointMode,
    mut set_face: impl FnMut(usize, f64, f64, f64),
) -> Result<Option<f32>, String> {
    let mesh = &area.mesh;
    let bottom = line
        .faces
        .iter()
        .map(|f| f64::from(mesh.faces[f.index].minimum_elevation))
        .fold(f64::INFINITY, f64::min);
    let target = f64::from(flow.abs() as f32 / (slope as f32).sqrt());
    let exponent = match mode {
        FloatingPointMode::LegacyParity => f64::from(2.0_f32 / 3.0_f32),
        FloatingPointMode::WellBalanced => 2.0_f64 / 3.0_f64,
    };
    let section = |face, stage| section_with_exponent(area, face, stage, exponent, mode);
    let capacity = |z| {
        line.faces
            .iter()
            .map(|f| f.fraction * section(f.index, z).1)
            .sum::<f64>()
    };
    let (elevation, total, next) = if flow == 0.0 {
        (bottom, 0.0, previous)
    } else {
        let stage = flow_stage(bottom, previous, target, capacity)
            .ok_or_else(|| format!("BC line {:?}: no Manning stage for {flow} cfs", line.name))?;
        let total = capacity(f64::from(stage));
        (f64::from(stage), total, Some(stage))
    };
    for face in &line.faces {
        let (_, sign) = mesh.boundary_cell(face.index).unwrap();
        let (area, conveyance, _) = section(face.index, elevation);
        let share = if total > 0.0 {
            let fraction = ((face.fraction * conveyance) / total).clamp(0.0, 1.0) as f32;
            flow as f32 * fraction
        } else {
            0.0
        };
        let discharge = -f64::from(sign) * f64::from(share);
        // The fraction weights the discharge split. Velocity uses the full face area.
        set_face(face.index, discharge, area, elevation);
    }
    Ok(next)
}

fn flow_stage(
    bottom: f64,
    previous: Option<f32>,
    target: f64,
    capacity: impl Fn(f64) -> f64,
) -> Option<f32> {
    let tolerance = f64::from((target * f64::from(0.001_f32)) as f32);
    let increment = f64::from(0.005_f32 * 0.99_f32);
    let mut low = (bottom as f32, 0.0_f32);
    let mut high = None;
    let mut stage = bottom + 1.0;

    if let Some(saved) = previous.filter(|&z| f64::from(z) > bottom) {
        let have = capacity(f64::from(saved));
        if (have - target).abs() <= tolerance {
            return Some(saved);
        }
        if have > target {
            high = Some((saved, have as f32));
        } else {
            low = (saved, have as f32);
            stage = f64::from(saved) + increment;
        }
    }

    for attempt in 1..=101 {
        if high.is_some() {
            break;
        }
        let have = capacity(stage);
        if (have - target).abs() <= tolerance {
            return Some(stage as f32);
        }
        if have > target {
            high = Some((stage as f32, have as f32));
        } else {
            low = (stage as f32, have as f32);
        }
        if let Some(high) = high {
            if high.0 - low.0 <= 0.005 {
                return Some((high.0 + low.0) * 0.5);
            }
            break;
        }
        let depth = (stage - bottom) as f32;
        stage = if attempt < 8 && have >= 0.5 * target {
            let factor = if attempt < 4 { 1.01_f32 } else { 1.10_f32 };
            bottom + (target / have) * f64::from(factor) * f64::from(depth)
        } else {
            bottom + f64::from(2.0 * (depth + 1.0))
        };
    }

    let mut high = high?;
    let interpolate = |low: (f32, f32), high: (f32, f32)| {
        if high.1 == low.1 {
            (high.0 + low.0) * 0.5
        } else {
            low.0 + (low.1 - target as f32) * (low.0 - high.0) / (high.1 - low.1)
        }
    };
    stage = f64::from(interpolate(low, high));
    let mut below = 0;
    let mut above = 0;
    for attempt in 1..=101 {
        let have = capacity(stage);
        if (have - target).abs() <= tolerance {
            return Some(stage as f32);
        }
        if have > target {
            high = (stage as f32, have as f32);
            above += 1;
            below = 0;
        } else {
            low = (stage as f32, have as f32);
            below += 1;
            above = 0;
        }
        if high.0 - low.0 <= 0.005 {
            return Some(interpolate(low, high));
        }
        stage = f64::from(if above > 8 {
            0.1 * high.0 + 0.9 * low.0
        } else if below > 8 {
            0.9 * high.0 + 0.1 * low.0
        } else if above > 4 {
            0.3 * high.0 + 0.7 * low.0
        } else if below > 4 {
            0.7 * high.0 + 0.3 * low.0
        } else if attempt % 2 == 0 {
            interpolate(low, high)
        } else {
            (high.0 + low.0) * 0.5
        });
    }
    None
}

/// Diffusion-wave face water surface. Equal stages give the stage itself: native then takes
/// the lower-invert cell as the upper one, which leaves no bed step (BaldEagle p18 flat pool).
pub(crate) fn interior_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    interior_face_stage_with_mode(stage, invert, face_invert, FloatingPointMode::LegacyParity)
}

pub(crate) fn interior_face_stage_with_mode(
    stage: [f64; 2],
    invert: [f64; 2],
    face_invert: f64,
    mode: FloatingPointMode,
) -> f64 {
    if stage[0] == stage[1] {
        return stage[0];
    }
    bed_limited_face_stage_with_mode(stage, invert, face_invert, mode)
}

/// SWE-ELM face water surface: equal stages take the first cell as the upper one (the rule
/// SWE Chippewa p02 and BaldEagle p19 were qualified with).
pub(crate) fn swe_interior_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    bed_limited_face_stage_with_mode(stage, invert, face_invert, FloatingPointMode::LegacyParity)
}

pub(crate) fn swe_interior_face_stage_with_mode(
    stage: [f64; 2],
    invert: [f64; 2],
    face_invert: f64,
    mode: FloatingPointMode,
) -> f64 {
    bed_limited_face_stage_with_mode(stage, invert, face_invert, mode)
}

pub(crate) fn bed_limited_face_stage_with_mode(
    stage: [f64; 2],
    invert: [f64; 2],
    face_invert: f64,
    mode: FloatingPointMode,
) -> f64 {
    let [high, low] = if stage[0] >= stage[1] { [0, 1] } else { [1, 0] };
    let upper = stage[high];
    let bed_difference = invert[high] - invert[low];
    let depth = upper - invert[high];
    let transition = bed_difference + bed_difference;
    if bed_difference <= 0.0 || upper <= face_invert || depth >= transition {
        return upper;
    }
    let base = face_invert.max(stage[low]);
    let base_depth = base - invert[high];
    let limited = match mode {
        FloatingPointMode::LegacyParity => {
            base + (depth * depth - base_depth * base_depth) / transition
        }
        FloatingPointMode::WellBalanced => {
            base + ((depth - base_depth) * (depth + base_depth)) / transition
        }
    };
    let interpolated = if depth > bed_difference {
        ((transition - depth) * limited + (depth - bed_difference) * upper) / bed_difference
    } else {
        limited
    };
    upper.min(interpolated)
}
