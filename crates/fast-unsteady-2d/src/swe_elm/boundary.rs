//! Prescribed external faces for the SWE-ELM continuity step.

use super::FaceContinuityFlux;
use crate::boundary::{BoundaryKind, BoundaryLine};
use crate::forcing::{FlowFace, distribute_flow, sampled_flow, sampled_stage, table_section};
use crate::geometry::FlowArea;
use crate::htab::FaceHydraulics;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum Prescription {
    /// Prescribed flow from cell 0 toward cell 1, in ft^3/s.
    Flow(f64),
    NormalDepth(f64),
    Connection(f64),
    Stage,
}

impl Prescription {
    fn connection(inflow: f64, outward_sign: i32) -> Self {
        Self::Connection(-f64::from(outward_sign) * inflow)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PrescribedFace {
    pub index: usize,
    pub cell: usize,
    pub outward_sign: i32,
    /// Stage for the face hydraulic lookup, in feet.
    pub elevation: f64,
    pub(crate) output_elevation: f32,
    /// Set on the faces of a flow-hydrograph line that carries zero flow: the boundary section
    /// stage of the last sweep ([`sweep_ghost_stage`]), which native reports for the face.
    pub(crate) zero_flow_stage: Option<f32>,
    /// The line's energy slope is zero: the face reports a dry section and takes no velocity
    /// from its flow (HEC-RAS 7.0.2, USGS Millstone p08, p19, p23 and p24).
    pub(crate) zero_slope: bool,
    pub(super) normal_depth_slope: Option<f64>,
    pub section: FaceHydraulics,
    pub radius: f64,
    pub prescription: Prescription,
}

/// The boundary section stage of an outer sweep, for a face whose ghost follows its cell: the
/// start-of-step cell stage floored at the face invert on the first sweep, then the mean of that
/// value and the iterate's cell stage. The iterate is not floored, so the mean can lie below the
/// invert.
pub(super) fn sweep_ghost_stage(sweep: usize, previous: f64, iterate: f64, invert: f64) -> f64 {
    let old_ghost = previous.max(invert);
    if sweep == 1 {
        old_ghost
    } else {
        0.5 * old_ghost + 0.5 * iterate
    }
}

impl PrescribedFace {
    pub(super) fn update_normal_depth(
        &mut self,
        area: &FlowArea,
        elevation: f64,
        energy_slope: f64,
    ) {
        self.output_elevation = elevation as f32;
        self.elevation = elevation.max(f64::from(area.mesh.faces[self.index].minimum_elevation));
        (self.section, self.radius) = table_section(area, self.index, self.elevation);
        self.set_normal_depth_discharge(energy_slope);
    }

    fn set_normal_depth_discharge(&mut self, energy_slope: f64) {
        let section = self.section;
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
        let sign = f64::from(self.outward_sign);
        match self.prescription {
            Prescription::Flow(discharge)
            | Prescription::NormalDepth(discharge)
            | Prescription::Connection(discharge) => target - (sign * discharge) * seconds,
            Prescription::Stage => {
                (target - sign * pressure.known_volume) + pressure.pressure_weight * self.elevation
            }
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
}

/// The part of [`PrescribedBoundaries`] that earlier steps wrote, without the forcing itself.
#[derive(Clone, Debug)]
pub(super) struct BoundaryHistory {
    initial_flow_stage: Vec<Option<f32>>,
    flow_stage: Vec<Option<f32>>,
    flow_face_stages: Vec<f32>,
    faces: Vec<PrescribedFace>,
}

impl BoundaryHistory {
    /// Append every value; `Debug` prints a float's shortest exact form.
    pub(super) fn encode(&self, out: &mut crate::checkpoint::Writer) {
        out.bytes(format!("{self:?}").as_bytes());
    }
}

impl<'a> PrescribedBoundaries<'a> {
    pub(super) fn history(&self) -> BoundaryHistory {
        BoundaryHistory {
            initial_flow_stage: self.initial_flow_stage.clone(),
            flow_stage: self.flow_stage.clone(),
            flow_face_stages: self.flow_face_stages.clone(),
            faces: self.faces.clone(),
        }
    }

    /// Whether [`Self::set_history`] can take `history`: the same lines on the same faces.
    pub(super) fn accepts(&self, history: &BoundaryHistory) -> bool {
        let face = |f: &PrescribedFace| {
            let slope = f.normal_depth_slope.map(f64::to_bits);
            (f.index, f.cell, f.outward_sign, slope)
        };
        self.initial_flow_stage.len() == history.initial_flow_stage.len()
            && self.flow_stage.len() == history.flow_stage.len()
            && self.flow_face_stages.len() == history.flow_face_stages.len()
            && self
                .faces
                .iter()
                .map(face)
                .eq(history.faces.iter().map(face))
    }

    /// Take what the steps of another run wrote; the lines and their forcing stay this run's.
    pub(super) fn set_history(&mut self, history: &BoundaryHistory) {
        self.initial_flow_stage
            .clone_from(&history.initial_flow_stage);
        self.flow_stage.clone_from(&history.flow_stage);
        self.flow_face_stages.clone_from(&history.flow_face_stages);
        self.faces.clone_from(&history.faces);
    }
}

#[cfg(feature = "gpu-amg")]
pub(super) struct GpuBoundaryHistory {
    stage: Vec<Option<f32>>,
    face_stages: Vec<f32>,
}

impl<'a> PrescribedBoundaries<'a> {
    // The final prefix step is replayed by every storm. It rebuilds faces, but zero
    // flow can leave the previous line and per-face stages in place.
    #[cfg(feature = "gpu-amg")]
    pub(super) fn gpu_history(&self) -> GpuBoundaryHistory {
        GpuBoundaryHistory {
            stage: self.flow_stage.clone(),
            face_stages: self.flow_face_stages.clone(),
        }
    }

    #[cfg(feature = "gpu-amg")]
    pub(super) fn restore_gpu_history(&mut self, saved: &GpuBoundaryHistory) {
        self.flow_stage.clone_from(&saved.stage);
        self.flow_face_stages.clone_from(&saved.face_stages);
    }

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
        };
        state.update_with_state(0.0, None, stage, &[])?;
        state.initial_flow_stage.copy_from_slice(&state.flow_stage);
        Ok(state)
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
        // A flow face passes the per-face stage to store (`None` keeps the stored one).
        let mut push = |index,
                        elevation: f64,
                        face_stage: Option<f32>,
                        [zero_flow, zero_slope]: [bool; 2],
                        prescription,
                        normal_depth_slope| {
            let (cell, outward_sign) = mesh.boundary_cell(index).unwrap();
            let output_elevation = match prescription {
                Prescription::Flow(_) => {
                    if let Some(face_stage) = face_stage {
                        flow_face_stages[index] = face_stage;
                    }
                    flow_face_stages[index]
                }
                Prescription::Stage
                | Prescription::NormalDepth(_)
                | Prescription::Connection(_) => elevation as f32,
            };
            let elevation = elevation.max(f64::from(mesh.faces[index].minimum_elevation));
            let (section, radius) = table_section(area, index, elevation);
            let mut face = PrescribedFace {
                index,
                cell,
                outward_sign,
                elevation,
                output_elevation,
                zero_flow_stage: zero_flow.then_some(output_elevation),
                zero_slope,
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
                    self.flow_stage[i] = distribute_flow(
                        area,
                        line,
                        flow,
                        *energy_slope,
                        self.flow_stage[i],
                        stage,
                        |FlowFace {
                             face,
                             discharge,
                             mut elevation,
                             stage: mut face_stage,
                             ..
                         }| {
                            if discharge == 0.0
                                && warmup_ramp.is_some()
                                && let Some(initial) = self.initial_flow_stage[i]
                            {
                                elevation = f64::from(initial);
                                face_stage = (elevation
                                    > f64::from(mesh.faces[face].minimum_elevation))
                                .then_some(initial);
                            }
                            push(
                                face,
                                elevation,
                                face_stage,
                                [flow == 0.0, *energy_slope == 0.0],
                                Prescription::Flow(discharge),
                                None,
                            );
                        },
                    )?;
                }
                BoundaryKind::NormalDepth { energy_slope } => {
                    for face in &line.faces {
                        let (cell, _) = mesh.boundary_cell(face.index).unwrap();
                        push(
                            face.index,
                            stage[cell],
                            None,
                            [false; 2],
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
                        push(
                            face.index,
                            elevation,
                            None,
                            [false; 2],
                            Prescription::Stage,
                            None,
                        );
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
                None,
                [false; 2],
                Prescription::connection(inflow, sign),
                None,
            );
        }
        Ok(&mut self.faces)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FaceContinuityFlux, FaceHydraulics, PrescribedFace, Prescription, sweep_ghost_stage,
    };

    /// HEC-RAS 7.0.2 SWE-ELM, the zero-flow line of `m1512k`: the first sweep takes the
    /// start-of-step cell stage floored at the face invert; a later one averages that with the
    /// iterate, which is not floored.
    #[test]
    fn the_ghost_stage_follows_the_cell_from_the_second_sweep() {
        let (invert, wet, dry) = (100.0, 103.0, 99.0);
        assert_eq!(sweep_ghost_stage(1, wet, 104.0, invert), 103.0);
        assert_eq!(sweep_ghost_stage(1, dry, 104.0, invert), 100.0);
        for sweep in [2, 7] {
            assert_eq!(sweep_ghost_stage(sweep, wet, 104.0, invert), 103.5);
            assert_eq!(sweep_ghost_stage(sweep, dry, 98.0, invert), 99.0);
        }
    }

    #[test]
    fn lateral_connection_supplies_the_same_volume_to_either_dry_face_orientation() {
        let pressure = FaceContinuityFlux {
            known_volume: 0.0,
            pressure_weight: 0.0,
        };
        for sign in [-1, 1] {
            for inflow in [-2.0, 0.0, 2.0] {
                let face = PrescribedFace {
                    index: 0,
                    cell: 0,
                    outward_sign: sign,
                    elevation: 100.0,
                    output_elevation: 100.0,
                    zero_flow_stage: None,
                    zero_slope: false,
                    normal_depth_slope: None,
                    section: FaceHydraulics {
                        area: 0.0,
                        perimeter: 0.0,
                        manning_n: 0.03,
                    },
                    radius: 0.0,
                    prescription: Prescription::connection(inflow, sign),
                };
                assert_eq!(face.add_to_target(8.0, 3.0, pressure), 8.0 + inflow * 3.0);
            }
        }
    }
}
