//! Prescribed external faces for the SWE-ELM continuity step.

use super::FaceContinuityFlux;
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::forcing::{
    distribute_flow_with_mode, sampled_flow, sampled_stage, table_section_with_mode,
};
use crate::geometry::FlowArea;
use crate::htab::FaceHydraulics;
use crate::tuning::FloatingPointMode;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum Prescription {
    /// Prescribed flow from cell 0 toward cell 1, in ft^3/s.
    Flow(f64),
    NormalDepth(f64),
    Connection(f64),
    Stage,
}

#[derive(Clone, Copy, Debug)]
pub struct PrescribedFace {
    pub index: usize,
    pub cell: usize,
    pub outward_sign: i32,
    /// Stage for the face hydraulic lookup, in feet.
    pub elevation: f64,
    pub(crate) output_elevation: f32,
    pub(super) normal_depth_slope: Option<f64>,
    pub section: FaceHydraulics,
    pub radius: f64,
    pub prescription: Prescription,
}

impl PrescribedFace {
    pub(super) fn update_normal_depth_with_mode(
        &mut self,
        area: &FlowArea,
        elevation: f64,
        energy_slope: f64,
        mode: FloatingPointMode,
    ) {
        self.output_elevation = elevation as f32;
        self.elevation = elevation.max(f64::from(area.mesh.faces[self.index].minimum_elevation));
        (self.section, self.radius) =
            table_section_with_mode(area, self.index, self.elevation, mode);
        self.set_normal_depth_discharge(energy_slope);
    }

    fn set_normal_depth_discharge(&mut self, energy_slope: f64) {
        let section = self.section;
        // Assumption: the 1e-10 slope guard is not yet checked against a HEC-RAS result.
        let discharge = if section.area > 0.0
            && section.manning_n > 0.0
            && self.radius > 0.0
            && energy_slope > 1e-10
        {
            let power = crate::native_pow::pow(self.radius, 2.0 / 3.0);
            let conveyance = (power * section.area) / section.manning_n;
            ((f64::from(self.outward_sign) * conveyance) * energy_slope) / energy_slope.sqrt()
        } else {
            0.0
        };
        self.prescription = Prescription::NormalDepth(discharge);
    }

    /// Add this face to its physical cell's continuity target.
    /// For a stage face, apply the known outward transport before adding
    /// pressure weight times the supplied ghost stage.
    pub fn add_to_target(self, target: f64, seconds: f64, pressure: FaceContinuityFlux) -> f64 {
        self.add_to_target_with_mode(target, seconds, pressure, FloatingPointMode::LegacyParity)
    }

    pub(super) fn add_to_target_with_mode(
        self,
        target: f64,
        seconds: f64,
        pressure: FaceContinuityFlux,
        mode: FloatingPointMode,
    ) -> f64 {
        let sign = f64::from(self.outward_sign);
        match self.prescription {
            Prescription::Flow(discharge)
            | Prescription::NormalDepth(discharge)
            | Prescription::Connection(discharge) => target - (sign * discharge) * seconds,
            Prescription::Stage => match mode {
                FloatingPointMode::LegacyParity => {
                    (target - sign * pressure.known_volume)
                        + pressure.pressure_weight * self.elevation
                }
                FloatingPointMode::WellBalanced => target - sign * pressure.known_volume,
            },
        }
    }
}

/// Flow schedules and fixed-stage faces in boundary-line order.
#[derive(Clone)]
pub struct PrescribedBoundaries<'a> {
    area: &'a FlowArea,
    lines: &'a [BoundaryLine],
    initial_flow_stage: Vec<Option<f32>>,
    flow_stage: Vec<Option<f32>>,
    flow_face_stages: Vec<f32>,
    faces: Vec<PrescribedFace>,
    fp_mode: FloatingPointMode,
}

impl<'a> PrescribedBoundaries<'a> {
    pub(super) fn faces(&self) -> &[PrescribedFace] {
        &self.faces
    }

    pub(crate) fn line_samples(&self) -> impl Iterator<Item = (Option<f32>, &[PrescribedFace])> {
        self.lines
            .iter()
            .zip(&self.flow_stage)
            .scan(0, |offset, (line, &stage)| {
                let start = *offset;
                *offset += line.faces.len();
                Some((stage, &self.faces[start..*offset]))
            })
    }

    pub fn new(area: &'a FlowArea, lines: &'a [BoundaryLine]) -> Result<Self, String> {
        if lines
            .iter()
            .any(|line| matches!(line.kind, BoundaryKind::NormalDepth { .. }))
        {
            return Err("SWE-ELM prescribed boundaries require flow or stage hydrographs".into());
        }
        Self::new_with_state(area, lines, &[])
    }

    pub(super) fn new_with_state(
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
        stage: &[f64],
    ) -> Result<Self, String> {
        Self::new_with_state_and_mode(area, lines, stage, FloatingPointMode::from_env())
    }

    pub(super) fn new_with_state_and_mode(
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
        stage: &[f64],
        fp_mode: FloatingPointMode,
    ) -> Result<Self, String> {
        let mut state = Self {
            area,
            lines,
            initial_flow_stage: vec![None; lines.len()],
            flow_stage: vec![None; lines.len()],
            flow_face_stages: area
                .mesh
                .faces
                .iter()
                .map(|f| f.minimum_elevation)
                .collect(),
            faces: Vec::with_capacity(lines.iter().map(|line| line.faces.len()).sum()),
            fp_mode,
        };
        state.update_with_state(0.0, None, stage, &[])?;
        state.initial_flow_stage.copy_from_slice(&state.flow_stage);
        Ok(state)
    }

    pub(super) fn set_fp_mode(&mut self, fp_mode: FloatingPointMode) {
        self.fp_mode = fp_mode;
    }

    /// Sample the event hydrographs. During warmup use the simulation-start
    /// sample and the single-precision ramp controlled by the flow area.
    pub fn update(
        &mut self,
        seconds: f64,
        warmup_ramp: Option<f32>,
    ) -> Result<&[PrescribedFace], String> {
        if self
            .lines
            .iter()
            .any(|line| matches!(line.kind, BoundaryKind::NormalDepth { .. }))
        {
            return Err("SWE-ELM normal-depth boundaries require current cell stages".into());
        }
        self.update_with_state(seconds, warmup_ramp, &[], &[])
            .map(|faces| &*faces)
    }

    pub(super) fn update_with_state(
        &mut self,
        seconds: f64,
        warmup_ramp: Option<f32>,
        stage: &[f64],
        connection_flows: &[(usize, f64)],
    ) -> Result<&mut [PrescribedFace], String> {
        let area = self.area;
        let mesh = &area.mesh;
        self.faces.clear();
        let flow_face_stages = &mut self.flow_face_stages;
        let fp_mode = self.fp_mode;
        let mut push = |index, elevation: f64, prescription, normal_depth_slope| {
            let (cell, outward_sign) = mesh.boundary_cell(index).unwrap();
            let output_elevation = match prescription {
                Prescription::Flow(_) => {
                    if elevation > f64::from(mesh.faces[index].minimum_elevation) {
                        flow_face_stages[index] = elevation as f32;
                    }
                    flow_face_stages[index]
                }
                Prescription::Stage
                | Prescription::NormalDepth(_)
                | Prescription::Connection(_) => elevation as f32,
            };
            let elevation = elevation.max(f64::from(mesh.faces[index].minimum_elevation));
            let (section, radius) = table_section_with_mode(area, index, elevation, fp_mode);
            let mut face = PrescribedFace {
                index,
                cell,
                outward_sign,
                elevation,
                output_elevation,
                normal_depth_slope,
                section,
                radius,
                prescription,
            };
            if let Some(slope) = normal_depth_slope {
                face.set_normal_depth_discharge(slope);
            }
            self.faces.push(face);
        };
        for (i, line) in self.lines.iter().enumerate() {
            match &line.kind {
                BoundaryKind::Flow {
                    series,
                    energy_slope,
                } => {
                    let flow = sampled_flow(series, seconds, 1.0, warmup_ramp);
                    self.flow_stage[i] = distribute_flow_with_mode(
                        area,
                        line,
                        flow,
                        *energy_slope,
                        self.flow_stage[i],
                        fp_mode,
                        |face, discharge, _, mut elevation| {
                            if discharge == 0.0
                                && warmup_ramp.is_some()
                                && let Some(initial) = self.initial_flow_stage[i]
                            {
                                elevation = f64::from(initial);
                            }
                            push(face, elevation, Prescription::Flow(discharge), None);
                        },
                    )?;
                }
                BoundaryKind::NormalDepth { energy_slope } => {
                    for face in &line.faces {
                        let (cell, _) = mesh.boundary_cell(face.index).unwrap();
                        push(
                            face.index,
                            stage[cell],
                            Prescription::NormalDepth(0.0),
                            Some(*energy_slope),
                        );
                    }
                }
                BoundaryKind::Stage {
                    series,
                    use_initial_stage,
                } => {
                    let elevation = sampled_stage(series, seconds, *use_initial_stage, warmup_ramp);
                    for face in &line.faces {
                        push(face.index, elevation, Prescription::Stage, None);
                    }
                }
            }
        }
        let mut totals = BTreeMap::<usize, f64>::new();
        for &(face, inflow) in connection_flows {
            *totals.entry(face).or_default() += inflow;
        }
        for (face, inflow) in totals {
            let (cell, sign) = mesh
                .boundary_cell(face)
                .ok_or("SWE connection requires a perimeter face")?;
            push(
                face,
                stage[cell],
                Prescription::Connection(-f64::from(sign) * inflow),
                None,
            );
        }
        Ok(&mut self.faces)
    }
}
