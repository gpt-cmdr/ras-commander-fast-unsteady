//! Face properties and external boundary terms for the DW volume solve.

use crate::boundary::{BoundaryKind, BoundaryLine, Hydrograph};
use crate::dw::{FacePressure, FaceTerm, PreparedFaces, Step};
use crate::dw_gradient::FaceGradient;
use crate::geometry::FlowArea;
use crate::htab::{FaceHydraulics, face_section};
use crate::structure_velocity::connection_velocity;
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
    /// Flow-boundary faces that withdraw water this step (negative line flow), in line and
    /// face order. The DW solve limits each by the volume of its cell.
    withdrawals: Vec<Withdrawal>,
    /// Per boundary line, whether its flow this step is a withdrawal.
    withdrawing: Vec<bool>,
    workers: Option<Arc<ThreadPool>>,
}

const NO_SLOT: u32 = u32::MAX;

/// A flow-boundary face that withdraws water from its cell this step.
#[derive(Debug, Clone, Copy)]
struct Withdrawal {
    face: usize,
    cell: usize,
    /// Outward sign of the stored face normal.
    sign: i32,
    /// The requested flow in the stored face-normal direction, before the volume limit.
    requested: f64,
}

/// Native withdrawal limit (rule R2), all in double: the requested rate, capped by the
/// cell's volume per second plus the inflow through its other faces; nothing from a dry cell.
/// Inflow into `cell` through its faces other than `skip`, summing the inflows only, from
/// face flows stored in the face-normal direction.
pub(crate) fn other_face_inflow(
    mesh: &crate::mesh::Mesh,
    cell: usize,
    skip: usize,
    discharge: &[f64],
) -> f64 {
    let mut inflow = 0.0;
    for entry in mesh.cell_faces(cell) {
        let face = entry.face;
        if face == skip {
            continue;
        }
        let into = match mesh.boundary_cell(face) {
            Some((_, outward)) => -f64::from(outward) * discharge[face],
            None if mesh.faces[face].cells[1] == cell => discharge[face],
            None => -discharge[face],
        };
        if into > 0.0 {
            inflow += into;
        }
    }
    inflow
}

pub(crate) fn limited_withdrawal(requested: f64, volume_rate: f64, inflow: f64) -> f64 {
    if volume_rate <= 0.0 {
        return 0.0;
    }
    requested.min((volume_rate + inflow).max(0.0))
}

impl<'a> FaceForcing<'a> {
    pub fn new(area: &'a FlowArea, boundaries: &'a [BoundaryLine]) -> Result<Self, String> {
        let mesh = &area.mesh;
        let n = mesh.faces.len();
        let gradients = FaceGradient::build(mesh)?;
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
            withdrawals: Vec::new(),
            withdrawing: vec![false; boundaries.len()],
            workers: None,
        })
    }

    fn section(&self, face: usize, stage: f64) -> (f64, f64, f64) {
        section_with_exponent(self.area, face, stage, 2.0 / 3.0)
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
        self.withdrawals.clear();
        self.withdrawing.fill(false);
        let area = self.area;
        let gradients = &self.gradients;
        let initialize_face =
            |i: usize, term: &mut FaceTerm, wetted: &mut f64, normal: &mut f64| {
                let face = &mesh.faces[i];
                let [a, b] = face.cells;
                *normal = 0.0;
                if mesh.boundary_cell(i).is_some() {
                    *term = FaceTerm::Closed;
                    *wetted = 0.0;
                } else {
                    let face_stage = interior_face_stage(
                        [stage[a], stage[b]],
                        face.cells
                            .map(|cell| f64::from(mesh.cells[cell].minimum_elevation)),
                        f64::from(face.minimum_elevation),
                    );
                    let (section_area, conductance, radius) =
                        section_with_exponent(area, i, face_stage, 2.0 / 3.0);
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
                    let withdrawing = scaled < 0.0;
                    self.withdrawing[line_index] = withdrawing;
                    self.next_flow_stages[line_index] = distribute_flow(
                        self.area,
                        bc,
                        scaled,
                        *energy_slope,
                        self.flow_stages[line_index],
                        stage,
                        |FlowFace {
                             face,
                             discharge,
                             area,
                             stage: face_stage,
                             ..
                         }| {
                            self.terms[face] = FaceTerm::Flux { discharge };
                            self.flow_area[face] = area;
                            if withdrawing {
                                let (cell, sign) = mesh.boundary_cell(face).unwrap();
                                self.withdrawals.push(Withdrawal {
                                    face,
                                    cell,
                                    sign,
                                    requested: discharge,
                                });
                            }
                            let invert = f64::from(mesh.faces[face].minimum_elevation);
                            if let Some(face_stage) = face_stage {
                                self.next_flow_face_stages[face] = face_stage;
                            }
                            if let Some(elevation) = face_stage.map(f64::from)
                                && elevation > invert
                            {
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
                let (h, radius) = table_section(self.area, face, elevation);
                // The later outer iterations multiply by area before dividing by roughness.
                self.corrected_stage_weights[face] =
                    (crate::native_pow::pow(radius, 2.0 / 3.0) * h.area) / h.manning_n;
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

    /// Native volume limit on flow-boundary withdrawals (rule R2). Each withdrawing face is
    /// capped at its cell's start-of-step volume per second plus the inflow into the cell
    /// through its other faces in the previous accepted step (`discharge`). A face whose cell
    /// is already dry takes nothing. The limited double replaces the face term; the request
    /// is kept for the boundary report.
    pub(crate) fn limit_withdrawals(&mut self, discharge: &[f64], seconds: f64) {
        let area = self.area;
        let mesh = &area.mesh;
        for w in &mut self.withdrawals {
            let sign = f64::from(w.sign);
            let wanted = sign * w.requested;
            if wanted <= 0.0 {
                continue;
            }
            let volume = crate::htab::cell_storage(
                area.tables.cell_volume.curve(w.cell),
                f64::from(mesh.cells[w.cell].surface_area),
                self.previous_stage[w.cell],
            )
            .0;
            let inflow = other_face_inflow(mesh, w.cell, w.face, discharge);
            let allowed = limited_withdrawal(wanted, volume / seconds, inflow);
            if allowed != wanted {
                self.terms[w.face] = FaceTerm::Flux {
                    discharge: sign * allowed,
                };
            }
        }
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
        for (line, &withdrawing) in self.boundaries.iter().zip(&self.withdrawing) {
            if let BoundaryKind::Flow { series, .. } = &line.kind {
                if withdrawing {
                    // A withdrawal books the volume-limited flows actually taken.
                    let mut taken = 0.0;
                    for entry in &line.faces {
                        let (_, direction) = self.area.mesh.boundary_cell(entry.index).unwrap();
                        taken += f64::from(direction) * current.discharge[entry.index];
                    }
                    add(taken.abs() * seconds);
                } else {
                    // Accounting uses the prescribed ordinate before splitting it among faces.
                    add(-series.at(sample_time) * seconds);
                }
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
        let flow_report = |outward: f64| {
            let flow = if initial {
                0.0
            } else if outward == 0.0 {
                -0.0
            } else {
                -outward
            };
            flow as f32
        };
        // A withdrawal reports the volume-limited flow only when the requested line total is
        // negative; otherwise it reports the request.
        let requested = |face: usize| {
            self.withdrawals
                .iter()
                .find(|w| w.face == face)
                .map(|w| w.requested * f64::from(w.sign))
        };
        let limited = self.withdrawing[line_index]
            && line_total(
                line.faces
                    .iter()
                    .filter_map(|entry| requested(entry.index).map(flow_report)),
            ) < 0.0;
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
                        let flow = match requested(face) {
                            Some(requested) if !limited => flow_report(requested),
                            _ => flow_report(outward),
                        };
                        // The stored per-face stage is floored at the face invert.
                        let invert = mesh.faces[face].minimum_elevation;
                        [self.flow_face_stages[face].max(invert), flow]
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
            BoundaryKind::Flow { .. } => flow_line_stage(&samples),
            BoundaryKind::NormalDepth { .. } => {
                let flow = samples.iter().map(|v| f64::from(v[1].abs())).sum::<f64>();
                if flow > f64::from(1e-5_f32) {
                    let weighted = samples
                        .iter()
                        .map(|&[stage, discharge]| f64::from(stage) * f64::from(discharge.abs()))
                        .sum::<f64>();
                    (weighted / flow) as f32
                } else {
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
    /// The largest face Courant number of a step and its face (`None` when every face is dry).
    pub fn maximum_courant_face(&self, seconds: f64, discharge: &[f64]) -> (f64, Option<usize>) {
        self.visit_face_courants(seconds, discharge, 1.0, |_, _| {})
    }

    /// Visit every face Courant number (|velocity| x step x inverse spacing, times `scale`)
    /// and return the largest with its face (`None` when every face is dry).
    pub fn visit_face_courants(
        &self,
        seconds: f64,
        discharge: &[f64],
        scale: f64,
        mut visit: impl FnMut(usize, f64),
    ) -> (f64, Option<usize>) {
        let mut best = (0.0, None);
        for (i, &q) in discharge.iter().enumerate() {
            let courant =
                self.velocity(i, q).abs() * seconds * self.gradients[i].inverse_distance * scale;
            visit(i, courant);
            if courant > best.0 {
                best = (courant, Some(i));
            }
        }
        best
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

/// Line flow of a boundary: the float32 sum of the per-face flows in line order, from +0.
pub(crate) fn line_total(flows: impl IntoIterator<Item = f32>) -> f32 {
    flows.into_iter().fold(0.0_f32, |total, flow| total + flow)
}

/// Native line stage of a flow-hydrograph boundary from its per-face `[stage, flow]` rows.
/// With a line flow above 1e-4 the stage is the flow-weighted mean above the lowest per-face
/// stage; otherwise it is that lowest stage.
pub(crate) fn flow_line_stage(samples: &[[f32; 2]]) -> f32 {
    let lowest = samples
        .iter()
        .map(|row| row[0])
        .fold(f32::INFINITY, f32::min);
    let flow = line_total(samples.iter().map(|row| row[1]));
    if flow > 1e-4_f32 {
        let mut weighted = 0.0_f64;
        for &[stage, discharge] in samples {
            weighted += f64::from((stage - lowest) * discharge);
        }
        lowest + (weighted / f64::from(flow)) as f32
    } else {
        lowest
    }
}

pub(crate) fn table_section(area: &FlowArea, face: usize, stage: f64) -> (FaceHydraulics, f64) {
    let geom = &area.mesh.faces[face];
    let curve = area.tables.face_area.curve(face);
    let compute = || face_section(curve, f64::from(geom.length), stage, MANNING_ENGLISH_SCALE);
    if crate::tuning::switches().face_memo && !stage.is_nan() {
        area.tables.face_memo.get_or(face, stage, compute)
    } else {
        compute()
    }
}

fn section_with_exponent(
    area: &FlowArea,
    face: usize,
    stage: f64,
    exponent: f64,
) -> (f64, f64, f64) {
    let (h, radius) = table_section(area, face, stage);
    let conveyance = if h.area <= 0.0 || radius <= 0.0 || h.manning_n <= 0.0 {
        0.0
    } else {
        (crate::native_pow::pow(radius, exponent) / h.manning_n) * h.area
    };
    (h.area, conveyance, radius)
}

/// One face of a flow-hydrograph line after the split.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlowFace {
    pub face: usize,
    /// Signed flow in the stored face-normal direction.
    pub discharge: f64,
    /// Face area at the evaluation elevation, zero where the split sets no velocity.
    pub area: f64,
    /// The elevation the face conveyance was evaluated at.
    pub elevation: f64,
    /// The per-face stage to store, or `None` to keep the stored one.
    pub stage: Option<f32>,
}

/// Split a signed line hydrograph over its faces (native rules R1-R4).
///
/// * Positive flow: a Manning stage from the flow, retained as the next first guess. Each face
///   weighs `fraction * K` at that stage.
/// * Negative flow (withdrawal): no stage search and no change to the saved stage. Each face
///   weighs `fraction * K` at the start-of-step water surface of its own cell. The per-face
///   stage reports the face invert.
/// * Zero flow: every face carries zero; the saved and per-face stages are left untouched.
/// * A weight total of zero or less splits the flow equally, `float32(1/N)`, over all N faces
///   of the line and sets no per-face velocity or stage.
pub(crate) fn distribute_flow(
    area: &FlowArea,
    line: &BoundaryLine,
    flow: f64,
    slope: f64,
    previous: Option<f32>,
    cell_stage: &[f64],
    mut set_face: impl FnMut(FlowFace),
) -> Result<Option<f32>, String> {
    let mesh = &area.mesh;
    let bottom = line
        .faces
        .iter()
        .map(|f| f64::from(mesh.faces[f.index].minimum_elevation))
        .fold(f64::INFINITY, f64::min);
    let section =
        |face, stage| section_with_exponent(area, face, stage, f64::from(2.0_f32 / 3.0_f32));
    if flow == 0.0 {
        for face in &line.faces {
            let (_, sign) = mesh.boundary_cell(face.index).unwrap();
            set_face(FlowFace {
                face: face.index,
                discharge: -f64::from(sign) * f64::from(0.0_f32),
                area: section(face.index, bottom).0,
                elevation: bottom,
                stage: None,
            });
        }
        return Ok(previous);
    }
    let (line_stage, next) = if flow > 0.0 {
        let target = f64::from(flow.abs() as f32 / (slope as f32).sqrt());
        let capacity = |z| {
            line.faces
                .iter()
                .map(|f| f.fraction * section(f.index, z).1)
                .sum::<f64>()
        };
        let stage = flow_stage(bottom, previous, target, capacity)
            .ok_or_else(|| format!("BC line {:?}: no Manning stage for {flow} cfs", line.name))?;
        (Some(f64::from(stage)), Some(stage))
    } else {
        (None, previous)
    };
    let mut evaluated = Vec::with_capacity(line.faces.len());
    let mut total = 0.0;
    for face in &line.faces {
        let (cell, sign) = mesh.boundary_cell(face.index).unwrap();
        let elevation = match line_stage {
            Some(stage) => stage,
            None => *cell_stage.get(cell).ok_or_else(|| {
                format!(
                    "BC line {:?}: a withdrawal needs the boundary cell stages",
                    line.name
                )
            })?,
        };
        let (face_area, conveyance, _) = section(face.index, elevation);
        let weight = face.fraction * conveyance;
        total += weight;
        evaluated.push((face.index, sign, elevation, face_area, weight));
    }
    let equal = if total > 0.0 {
        None
    } else {
        Some((1.0 / line.faces.len() as f64) as f32)
    };
    for (face, sign, elevation, face_area, weight) in evaluated {
        let share = equal.unwrap_or_else(|| (weight / total).clamp(0.0, 1.0) as f32);
        let discharge = -f64::from(sign) * f64::from(flow as f32 * share);
        let invert = mesh.faces[face].minimum_elevation;
        let stage = match line_stage {
            _ if equal.is_some() && flow > 0.0 => None,
            Some(stage) => (stage > f64::from(invert)).then_some(stage as f32),
            None => Some(invert),
        };
        // The fraction weights the discharge split. Velocity uses the full face area.
        set_face(FlowFace {
            face,
            discharge,
            area: if equal.is_some() { 0.0 } else { face_area },
            elevation,
            stage,
        });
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
    if stage[0] == stage[1] {
        return stage[0];
    }
    bed_limited_face_stage(stage, invert, face_invert)
}

/// SWE-ELM face water surface: equal stages take the first cell as the upper one (the rule
/// SWE Chippewa p02 and BaldEagle p19 were qualified with).
pub(crate) fn swe_interior_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
    bed_limited_face_stage(stage, invert, face_invert)
}

fn bed_limited_face_stage(stage: [f64; 2], invert: [f64; 2], face_invert: f64) -> f64 {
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
    let limited = base + (depth * depth - base_depth * base_depth) / transition;
    let interpolated = if depth > bed_difference {
        ((transition - depth) * limited + (depth - bed_difference) * upper) / bed_difference
    } else {
        limited
    };
    upper.min(interpolated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::BoundaryFace;
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};

    /// Two physical cells (0, 1) with one flow-boundary face each (faces 0 and 1, ghosts 2
    /// and 3) and an interior face 2 between them. Face inverts 100 and 100.5 ft.
    fn two_cell_area() -> FlowArea {
        let cell = |center: [f64; 2], minimum_elevation, faces| Cell {
            center,
            minimum_elevation,
            surface_area: 100.0,
            faces,
        };
        let face = |cells, points, minimum_elevation| Face {
            cells,
            points,
            unit_normal: [-1.0, 0.0],
            length: 10.0,
            minimum_elevation,
        };
        let oriented = |face, orientation| OrientedFace { face, orientation };
        let mesh = Mesh::with_edge_vectors(
            vec![
                cell([5.0, 5.0], 100.0, 0..2),
                cell([5.0, 15.0], 100.5, 2..4),
                cell([-5.0, 5.0], 100.0, 4..4),
                cell([-5.0, 15.0], 100.5, 4..4),
            ],
            vec![
                face([0, 2], [3, 0], 100.0),
                face([1, 3], [4, 3], 100.5),
                face([0, 1], [2, 3], 100.5),
            ],
            vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
                [0.0, 20.0],
            ],
            2,
            vec![
                oriented(0, 1),
                oriented(2, 1),
                oriented(1, 1),
                oriented(2, -1),
            ],
        );
        let knots = |z: f32| {
            vec![
                [z, 0.0, 0.0, 0.04],
                [z + 1.0, 10.0, 12.0, 0.04],
                [z + 2.0, 20.0, 14.0, 0.05],
            ]
        };
        let face_values: Vec<_> = [100.0, 100.5, 100.5].into_iter().flat_map(knots).collect();
        let tables = HydraulicTables {
            cell_volume: Tables {
                ranges: vec![0..3, 3..6, 6..6, 6..6],
                values: vec![
                    [100.0, 0.0],
                    [101.0, 100.0],
                    [102.0, 200.0],
                    [100.5, 0.0],
                    [101.5, 100.0],
                    [102.5, 200.0],
                ],
            },
            face_area: Tables {
                ranges: vec![0..3, 3..6, 6..9],
                values: face_values,
            },
            face_memo: FaceMemo::new(3),
        };
        FlowArea {
            name: "test".into(),
            mesh,
            tables,
        }
    }

    fn line(fractions: [f64; 2]) -> BoundaryLine {
        BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: 0.001,
            },
            faces: vec![
                BoundaryFace {
                    index: 0,
                    fraction: fractions[0],
                },
                BoundaryFace {
                    index: 1,
                    fraction: fractions[1],
                },
            ],
        }
    }

    fn split(
        area: &FlowArea,
        line: &BoundaryLine,
        flow: f64,
        previous: Option<f32>,
        cell_stage: &[f64],
    ) -> (Option<f32>, Vec<FlowFace>) {
        let mut faces = Vec::new();
        let next = distribute_flow(area, line, flow, 0.001, previous, cell_stage, |face| {
            faces.push(face)
        })
        .unwrap();
        (next, faces)
    }

    fn conveyance(area: &FlowArea, face: usize, stage: f64) -> f64 {
        section_with_exponent(area, face, stage, f64::from(2.0_f32 / 3.0_f32)).1
    }

    #[test]
    fn withdrawal_weighs_each_face_at_its_own_cell_stage() {
        let area = two_cell_area();
        let line = line([1.0, 0.5]);
        let stage = [101.5, 101.0];
        let (next, faces) = split(&area, &line, -3.0, Some(101.25), &stage);
        // No stage search and no change to the saved stage.
        assert_eq!(next, Some(101.25));
        let weights = [
            conveyance(&area, 0, 101.5),
            0.5 * conveyance(&area, 1, 101.0),
        ];
        assert!(weights.iter().all(|&w| w > 0.0));
        let total = weights[0] + weights[1];
        for (face, weight) in faces.iter().zip(weights) {
            let share = (weight / total).clamp(0.0, 1.0) as f32;
            // Both faces point out of their cells, so the stored discharge is the outflow.
            assert_eq!(face.discharge, -f64::from(-3.0_f32 * share));
            assert!(face.discharge > 0.0);
            assert_eq!(face.elevation, stage[face.face]);
            assert!(face.area > 0.0);
            // A withdrawal reports the face invert as its per-face stage.
            assert_eq!(
                face.stage,
                Some(area.mesh.faces[face.face].minimum_elevation)
            );
        }
    }

    #[test]
    fn no_conveyance_splits_equally_for_either_sign() {
        let area = two_cell_area();
        let line = line([1.0, 0.25]);
        // Both cells are dry at their inverts: every face conveyance is zero.
        let dry = [100.0, 100.5];
        let (next, faces) = split(&area, &line, -2.0e-5, None, &dry);
        assert_eq!(next, None);
        let half = (1.0_f64 / 2.0) as f32;
        for face in &faces {
            assert_eq!(face.discharge, -f64::from(-2.0e-5_f32 * half));
            assert_eq!(face.area, 0.0);
            assert_eq!(
                face.stage,
                Some(area.mesh.faces[face.face].minimum_elevation)
            );
        }
        // A tiny positive flow settles on the line bottom, where every conveyance is zero:
        // the same equal split, with no per-face velocity or stage.
        let (next, faces) = split(&area, &line, 1.0e-30, None, &dry);
        assert_eq!(next, Some(100.0));
        for face in &faces {
            assert_eq!(face.discharge, -f64::from(1.0e-30_f32 * half));
            assert_eq!(face.area, 0.0);
            assert_eq!(face.stage, None);
        }
    }

    #[test]
    fn zero_flow_keeps_the_saved_and_per_face_stages() {
        let area = two_cell_area();
        let line = line([1.0, 1.0]);
        let (next, faces) = split(&area, &line, 0.0, Some(101.5), &[101.5, 101.0]);
        assert_eq!(next, Some(101.5));
        for face in faces {
            assert_eq!(face.discharge, 0.0);
            assert!(face.discharge.is_sign_negative());
            assert_eq!(face.stage, None);
        }
    }

    #[test]
    fn positive_flow_uses_the_manning_stage() {
        let area = two_cell_area();
        let line = line([1.0, 1.0]);
        let (next, faces) = split(&area, &line, 50.0, None, &[]);
        let stage = f64::from(next.unwrap());
        assert!(stage > 100.5);
        let weights = [conveyance(&area, 0, stage), conveyance(&area, 1, stage)];
        let total = weights[0] + weights[1];
        for (face, weight) in faces.iter().zip(weights) {
            let share = (weight / total).clamp(0.0, 1.0) as f32;
            assert_eq!(face.discharge, -f64::from(50.0_f32 * share));
            assert_eq!(face.elevation, stage);
            assert_eq!(face.stage, Some(stage as f32));
        }
    }

    #[test]
    fn a_withdrawal_needs_cell_stages() {
        let area = two_cell_area();
        let error =
            distribute_flow(&area, &line([1.0, 1.0]), -1.0, 0.001, None, &[], |_| {}).unwrap_err();
        assert!(error.contains("boundary cell stages"), "{error}");
    }

    #[test]
    fn withdrawal_limit_follows_the_cell_volume() {
        // Unlimited: the request is returned bit for bit.
        let requested = f64::from(1.5072548e-5_f32);
        assert_eq!(limited_withdrawal(requested, 2.3e-5, 0.0), requested);
        // Limited by the start-of-step volume per second plus the other-face inflow.
        assert_eq!(limited_withdrawal(1.0e-4, 8.0e-6, 2.0e-7), 8.0e-6 + 2.0e-7);
        // A dry cell gives nothing, even with inflow through its other faces.
        assert_eq!(limited_withdrawal(1.0e-4, 0.0, 1.1e-14), 0.0);
    }

    #[test]
    fn other_face_inflow_counts_only_inflows() {
        let area = two_cell_area();
        let mesh = &area.mesh;
        // Face 2 is stored from cell 0 to cell 1: a positive flow leaves cell 0.
        let mut discharge = vec![0.0, 0.0, 3.0];
        assert_eq!(other_face_inflow(mesh, 0, 0, &discharge), 0.0);
        assert_eq!(other_face_inflow(mesh, 1, 1, &discharge), 3.0);
        discharge[2] = -2.0;
        assert_eq!(other_face_inflow(mesh, 0, 0, &discharge), 2.0);
        assert_eq!(other_face_inflow(mesh, 1, 1, &discharge), 0.0);
        // A boundary face of the cell flowing in (negative outward discharge) counts too.
        discharge[1] = -0.5;
        assert_eq!(other_face_inflow(mesh, 1, 2, &discharge), 0.5);
    }

    #[test]
    fn line_flow_and_stage_follow_the_native_writer() {
        // The line flow sums from +0, so a line of -0 faces reports +0.
        assert!(line_total([-0.0_f32, -0.0]).is_sign_positive());
        // At or below 1e-4 cfs the line stage is the lowest per-face stage.
        let low = [[1406.5_f32, 5.0e-5], [1374.25, 5.0e-5]];
        assert_eq!(flow_line_stage(&low), 1374.25);
        // Above it, the flow-weighted mean above that stage.
        let rows = [[101.0_f32, 2.0], [100.0, 0.0], [102.0, 6.0]];
        let weighted = (f64::from((101.0_f32 - 100.0) * 2.0)
            + f64::from((100.0_f32 - 100.0) * 0.0)
            + f64::from((102.0_f32 - 100.0) * 6.0))
            / f64::from(8.0_f32);
        assert_eq!(flow_line_stage(&rows), 100.0 + weighted as f32);
    }
}
