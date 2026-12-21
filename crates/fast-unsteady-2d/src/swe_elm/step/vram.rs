//! VRAM-resident branch of [`SweElm`] (`--solver gpu-amg-vram` with the `solver.gpu_swe`
//! opt-in).
//!
//! Once enabled, each step's outer sweeps run on the CUDA device: face sections, momentum start
//! (the SWE-ELM characteristic trace or the SWE-LIA face velocity), Manning friction, continuity
//! targets, the inner Newton pressure solves on the embedded AGMG, face velocities, the terminal
//! velocity fit, the partial-grid reselection and the acceptance. The host samples the boundary
//! hydrographs, uploads the step's prescribed faces and rain, and reads the accepted state back
//! once per step for the outputs and the next step's boundary sampling.
//!
//! On a step coupled to a storage-area connection the host evaluates the structure, prescribes
//! its flows on the connection faces and names the structure's perimeter faces; the connection
//! velocities it records after the step go back to the device before the next one.
//!
//! The device does not carry Coriolis, wind, the HEC-RAS 6.6 rules, reference lines,
//! calibration regions, breaches or the additional face outputs; [`SweElm::enable_device`]
//! refuses an engine that uses any of them.

use super::{MINIMUM_RADIUS, StepControls, StepOutcome, SweElm};
use crate::dw::iteration_record;
use crate::swe_elm::boundary::Prescription;
use crate::swe_elm::partial::PartialGrid;
use fast_unsteady_gpu_dw_cuda::{
    CudaSweBoundaryFace, GpuVramSweSession, SWE_BC_CONNECTION, SWE_BC_FLOW, SWE_BC_NORMAL,
    SWE_BC_STAGE, SweVramControls, SweVramMesh, SweVramState, options as gpu_amg_options,
};

const TAG: &str = "[gpu-amg-vram] SWE";

/// The device session of an engine and its host readback buffers.
pub(super) struct Device {
    session: GpuVramSweSession,
    accepted: SweVramState,
    faces: Vec<CudaSweBoundaryFace>,
    structure: Vec<i32>,
    /// Carried velocities the host set after the last step (connection velocities), uploaded
    /// before the next one.
    pending_faces: Vec<i32>,
    pending_velocity: Vec<f64>,
}

impl Device {
    /// Queue a carried velocity the host set after the accepted step.
    pub(super) fn queue_carry(&mut self, face: usize, velocity: f64) {
        // Faces were checked against the i32 range when the session was built.
        self.pending_faces.push(face as i32);
        self.pending_velocity.push(velocity);
    }
}

fn unsupported<T>(what: &str) -> Result<T, String> {
    Err(format!(
        "{TAG}: {what} is not carried by the VRAM-resident engine"
    ))
}

fn index(value: usize) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{TAG}: the mesh exceeds the i32 index range"))
}

impl SweElm<'_> {
    /// Run every later step of this engine on the CUDA device, starting from its current state.
    /// Call it after the output tracking is set up; it refuses an engine whose plan uses a
    /// feature the device does not carry.
    pub(crate) fn enable_device(&mut self) -> Result<(), String> {
        let mesh = &self.area.mesh;
        if self.coriolis != 0.0 {
            return unsupported("Coriolis");
        }
        if self.wind.is_some() {
            return unsupported("wind forcing");
        }
        if mesh.legacy_swe {
            return unsupported("the HEC-RAS 6.6 SWE rules");
        }
        if self.output_sections.is_some()
            || self.output_face_stage.is_some()
            || !self.reference_stages.is_empty()
        {
            return unsupported(
                "face section output (reference lines, calibration regions, same-mesh \
                 connections, breaches or additional face outputs)",
            );
        }
        let mut seen = vec![false; mesh.faces.len()];
        for face in self.boundaries.faces() {
            if std::mem::replace(&mut seen[face.index], true) {
                return unsupported("a face shared by two boundary lines");
            }
        }
        let input = self.device_mesh()?;
        let session = GpuVramSweSession::new(&input, *gpu_amg_options())
            .map_err(|e| format!("{TAG}: {e}"))?;
        self.device = Some(Device {
            session,
            accepted: SweVramState::default(),
            faces: Vec::new(),
            structure: Vec::new(),
            pending_faces: Vec::new(),
            pending_velocity: Vec::new(),
        });
        Ok(())
    }

    /// The mesh, tables, stencils and current state in the flat layout of the device engine.
    fn device_mesh(&self) -> Result<SweVramMesh, String> {
        let area = self.area;
        let mesh = &area.mesh;
        let tables = &area.tables;
        let (cells, physical, faces, nodes) = (
            mesh.cells.len(),
            mesh.physical_cell_count,
            mesh.faces.len(),
            mesh.face_points.len(),
        );
        if tables.cell_volume.ranges.len() != cells || tables.face_area.ranges.len() != faces {
            return Err(format!("{TAG}: hydraulic tables disagree with the mesh"));
        }
        let elm = !self.local_inertia;
        let mut out = SweVramMesh {
            num_cells: cells,
            num_physical: physical,
            num_faces: faces,
            num_nodes: nodes,
            local_inertia: self.local_inertia,
            gravity: self.gravity,
            manning_scale: crate::forcing::MANNING_ENGLISH_SCALE,
            cell_vol_ptr: vec![0],
            ring_ptr: vec![0],
            face_tab_ptr: vec![0],
            initial_stage: self.state.stage.clone(),
            initial_velocity: self.carry_velocity.clone(),
            face_inv_dist: self.inverse_distance.clone(),
            ..SweVramMesh::default()
        };
        for (cell, geometry) in mesh.cells.iter().enumerate() {
            out.cell_min_elev.push(geometry.minimum_elevation);
            out.cell_surface_area.push(geometry.surface_area);
            for row in tables.cell_volume.curve(cell) {
                out.cell_vol.extend_from_slice(row);
            }
            out.cell_vol_ptr.push(index(out.cell_vol.len() / 2)?);
            let ring = mesh.cell_faces(cell);
            let edges = mesh.cell_edge_vectors(cell);
            if elm && edges.len() != ring.len() {
                return Err(format!("{TAG}: cell {cell} has no edge vector per face"));
            }
            for oriented in ring {
                out.ring_face.push(index(oriented.face)?);
                out.ring_orient.push(oriented.orientation);
            }
            if elm {
                for edge in edges {
                    out.ring_edge.extend_from_slice(edge);
                }
            }
            out.ring_ptr.push(index(out.ring_face.len())?);
        }
        for (face, geometry) in mesh.faces.iter().enumerate() {
            for cell in geometry.cells {
                out.face_cells.push(index(cell)?);
            }
            for point in geometry.points {
                out.face_points.push(index(point)?);
            }
            out.face_normal
                .extend_from_slice(&mesh.swe_normal(geometry));
            out.face_length.push(geometry.length);
            out.face_min_elev.push(geometry.minimum_elevation);
            for row in tables.face_area.curve(face) {
                out.face_tab.extend_from_slice(row);
            }
            out.face_tab_ptr.push(index(out.face_tab.len() / 4)?);
        }

        let terminal = self
            .terminal_fit
            .device_layout()
            .ok_or_else(|| format!("{TAG}: the terminal fit exceeds the device layout"))?;
        out.tangent_face = terminal.tangent_face;
        out.tangent_coef = terminal.tangent_coef;
        out.boundary_side = terminal.boundary_side;
        if elm {
            out.fan_ptr = terminal.fan_ptr;
            out.fan_face = terminal.fan_face;
            out.fan_next_side = terminal.fan_next_side;
            out.fan_cell_ptr = terminal.fan_cell_ptr;
            out.fan_cell = terminal.fan_cell;
            out.fan_perimeter = terminal.fan_perimeter;
            let (ptr, fit_faces, weights) = self
                .node_fit
                .device_layout()
                .ok_or_else(|| format!("{TAG}: the node fit exceeds the device layout"))?;
            out.nfit_ptr = ptr;
            out.nfit_face = fit_faces;
            out.nfit_weight = weights;
        }

        // The full-grid upper pattern the host solves: diagonal first, then ascending columns.
        let pattern = self.full_pressure.pattern();
        out.upper_row_ptr = pattern
            .row_ptr
            .iter()
            .map(|&k| index(k))
            .collect::<Result<_, _>>()?;
        out.upper_col_idx = pattern
            .col_idx
            .iter()
            .map(|&k| index(k))
            .collect::<Result<_, _>>()?;
        out.face_upper_slot = vec![-1; faces];
        for (face, geometry) in mesh.faces.iter().enumerate() {
            let [a, b] = geometry.cells;
            if a >= physical || b >= physical || a == b {
                continue;
            }
            let (row, column) = (a.min(b), a.max(b));
            let start = pattern.row_ptr[row];
            let columns = &pattern.col_idx[start..pattern.row_ptr[row + 1]];
            let slot = columns
                .binary_search(&column)
                .map_err(|_| format!("{TAG}: interior face {face} has no pressure slot"))?;
            out.face_upper_slot[face] = index(start + slot)?;
        }
        out.validate().map_err(|e| format!("{TAG}: {e}"))?;
        Ok(out)
    }

    /// [`SweElm::advance`] on the device.
    pub(super) fn advance_device(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        connection_flows: &[(usize, f64)],
        connection_faces: Option<&[usize]>,
        rain_volume: &[f64],
    ) -> Result<StepOutcome, String> {
        let _p = crate::prof::phase("swe.device_step");
        let area = self.area;
        let mesh = &area.mesh;
        let mut pending = self.boundaries.clone();
        let boundary = pending.update_with_state(
            sample_seconds,
            warmup_ramp,
            &self.state.stage,
            connection_flows,
        )?;
        if rain_volume.is_empty() {
            if let Some(structure) = connection_faces {
                // A coupled step opens on the previous-stage selection, which the device makes;
                // the host checks its seed faces as `PartialGrid::from_previous_stage` does.
                for face in boundary
                    .iter()
                    .map(|face| face.index)
                    .chain(structure.iter().copied())
                {
                    if mesh
                        .faces
                        .get(face)
                        .and_then(|_| mesh.boundary_cell(face))
                        .is_none()
                    {
                        return Err(format!("invalid prescribed SWE-ELM face {face}"));
                    }
                }
            } else if PartialGrid::from_previous_stage(
                mesh,
                &self.state.stage,
                boundary.iter().map(|face| face.index),
            )?
            .is_some()
            {
                // The host's opening selection decides whether a standalone step may start.
                return Err("opening SWE-ELM partial sweep needs a prior momentum state".into());
            }
        }
        let device = self
            .device
            .as_mut()
            .expect("advance_device runs with a device session");
        if !device.pending_faces.is_empty() {
            device
                .session
                .set_carry(&device.pending_faces, &device.pending_velocity)
                .map_err(|e| format!("{TAG}: {e}"))?;
            device.pending_faces.clear();
            device.pending_velocity.clear();
        }
        device.structure.clear();
        for &face in connection_faces.into_iter().flatten() {
            device.structure.push(index(face)?);
        }
        device.faces.clear();
        for face in boundary.iter() {
            let (kind, discharge, energy_slope) = match face.prescription {
                Prescription::Flow(discharge) => (SWE_BC_FLOW, discharge, 0.0),
                Prescription::NormalDepth(discharge) => {
                    let slope = face.normal_depth_slope.ok_or_else(|| {
                        format!(
                            "{TAG}: normal-depth face {} has no energy slope",
                            face.index
                        )
                    })?;
                    (SWE_BC_NORMAL, discharge, slope)
                }
                Prescription::Stage => (SWE_BC_STAGE, 0.0, 0.0),
                Prescription::Connection(discharge) => (SWE_BC_CONNECTION, discharge, 0.0),
            };
            device.faces.push(CudaSweBoundaryFace {
                face: index(face.index)?,
                cell: index(face.cell)?,
                outward_sign: face.outward_sign,
                kind,
                elevation: face.elevation,
                area: face.section.area,
                manning_n: face.section.manning_n,
                radius: face.radius,
                discharge,
                energy_slope,
            });
        }
        let device_controls = SweVramControls {
            seconds: controls.seconds,
            stage_tolerance: controls.stage_tolerance,
            volume_tolerance: controls.volume_tolerance,
            maximum_sweeps: controls.maximum_sweeps,
            warmup: warmup_ramp.is_some(),
        };
        let rain = (!rain_volume.is_empty()).then_some(rain_volume);
        let structure = connection_faces.map(|_| device.structure.as_slice());
        let (out, normal_stage) = device
            .session
            .step(device_controls, &device.faces, rain, structure)
            .map_err(|e| format!("{TAG}: {e}"))?;
        device
            .session
            .read_state(&mut device.accepted)
            .map_err(|e| format!("{TAG}: {e}"))?;

        // A normal-depth face reports the section of the accepted sweep.
        for (face, &stage) in boundary.iter_mut().zip(&normal_stage) {
            if let Some(slope) = face.normal_depth_slope {
                if !stage.is_finite() {
                    return Err(format!(
                        "{TAG}: no accepted stage for normal-depth face {}",
                        face.index
                    ));
                }
                face.update_normal_depth(area, stage, slope);
            }
        }
        let accepted = &device.accepted;
        self.state.stage.clone_from(&accepted.stage);
        self.state
            .normal_velocity
            .clone_from(&accepted.normal_velocity);
        self.carry_velocity.clone_from(&accepted.carry_velocity);
        self.reported_velocity.clone_from(&accepted.carry_velocity);
        self.outer_reference_stage
            .clone_from(&accepted.reference_stage);
        // Prescribed faces take their prescribed section in every sweep.
        for face in boundary.iter() {
            let section = face.section.area;
            self.output_discharge[face.index] = match face.prescription {
                Prescription::NormalDepth(_) if face.radius <= MINIMUM_RADIUS => 0.0,
                Prescription::Flow(discharge)
                | Prescription::NormalDepth(discharge)
                | Prescription::Connection(discharge) => discharge,
                Prescription::Stage => self.state.normal_velocity[face.index] * section,
            };
        }
        self.boundaries = pending;

        let sweeps = usize::try_from(out.sweeps)
            .ok()
            .filter(|&sweeps| sweeps > 0)
            .ok_or_else(|| format!("{TAG}: the device reported {} sweeps", out.sweeps))?;
        let pressure_solves = usize::try_from(out.pressure_solves).unwrap_or(0);
        let converged = out.converged != 0;
        let mut diagnostic = iteration_record(
            pressure_solves,
            sweeps - 1,
            (out.residual, out.residual_cell),
            (out.correction, out.correction_cell),
            converged,
            (f64::from(out.active_cells) * 100.0 / mesh.physical_cell_count as f64) as f32,
        );
        if let Ok(cell) = usize::try_from(out.correction_cell) {
            let invert = f64::from(mesh.cells[cell].minimum_elevation);
            diagnostic.trimmed_correction = Some(
                (self.state.stage[cell] - self.outer_reference_stage[cell].max(invert)).abs()
                    as f32,
            );
        }
        diagnostic.sampled_status = (out.reached_limit != 0).then_some(-1);
        Ok(StepOutcome {
            sweeps,
            pressure_solves,
            maximum_stage_change: out.correction,
            converged,
            diagnostic,
        })
    }
}
