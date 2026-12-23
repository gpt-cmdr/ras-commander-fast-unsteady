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
//! velocities it records after the step go back to the device before the next one. A crest under
//! tail water reads the section stages of its tail-water faces in the accepted sweep; the host
//! forms them from the cell stages that sweep started from, which it reads back with the state.
//!
//! The device does not carry Coriolis, wind, the HEC-RAS 6.6 rules, reference lines,
//! calibration regions, breaches or the additional face outputs; [`SweElm::enable_device`]
//! refuses an engine that uses any of them.

use super::{MINIMUM_RADIUS, StepControls, StepOutcome, SweElm, interior_face_hydraulics};
use crate::dw::iteration_record;
use crate::geometry::FlowArea;
use crate::swe_elm::boundary::{PrescribedFace, Prescription};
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

/// The section stage of `face` in the accepted sweep, as the CPU sweep forms it: `previous` are
/// the cell stages the step started from, `sweep_start` those the accepted sweep started from
/// (both with their ghost cells). `prescribed` is the face's boundary section in that sweep and
/// `structure` marks a perimeter face of the storage-area connection.
fn accepted_section_stage(
    area: &FlowArea,
    face: usize,
    prescribed: Option<&PrescribedFace>,
    structure: bool,
    previous: &[f64],
    sweep_start: &[f64],
) -> f64 {
    let mesh = &area.mesh;
    let cells = mesh.faces[face].cells;
    let middle = |cell: usize| 0.5 * previous[cell] + 0.5 * sweep_start[cell];
    match prescribed {
        Some(face) if !matches!(face.prescription, Prescription::Connection(_)) => face.elevation,
        // A connection face or structure wall takes its higher side.
        Some(_) => middle(cells[0]).max(middle(cells[1])),
        None if structure => middle(cells[0]).max(middle(cells[1])),
        None => match mesh.boundary_cell(face) {
            Some((cell, _)) => middle(cell),
            None => {
                let [old, start] = [previous, sweep_start].map(|stage| cells.map(|c| stage[c]));
                interior_face_hydraulics(area, face, old, start, 0.5).0
            }
        },
    }
}

impl SweElm<'_> {
    /// Run every later step of this engine on the CUDA device, starting from its current state.
    /// Call it after the output tracking is set up; it refuses an engine whose plan uses a
    /// feature the device does not carry.
    pub(crate) fn enable_device(&mut self) -> Result<(), String> {
        self.check_device_features()?;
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

    /// Refuse, by name, what this engine uses and the device does not carry.
    pub(super) fn check_device_features(&self) -> Result<(), String> {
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
        if self.output_sections.is_some() || self.output_face_stage.is_some() {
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
        // A step without rain opens on the previous-stage selection, which the device makes.
        // A coupled step always asks for it (the host checks its seed faces as
        // `PartialGrid::from_previous_stage` does); a standalone step asks for it when the
        // host's own opening selection is partial, so the device and `advance` open alike.
        let mut open_partial = false;
        if rain_volume.is_empty() {
            if let Some(structure) = connection_faces {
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
            } else {
                open_partial = PartialGrid::from_previous_stage(
                    mesh,
                    &self.state.stage,
                    boundary.iter().map(|face| face.index),
                )?
                .is_some();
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
        // The device opens on the previous-stage selection on a coupled step; a standalone
        // opening selection is a coupled step with no structure faces.
        let structure = match connection_faces {
            Some(_) => Some(device.structure.as_slice()),
            None if open_partial => Some(&[][..]),
            None => None,
        };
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
        for (&face, stage) in &mut self.reference_stages {
            *stage = accepted_section_stage(
                area,
                face,
                boundary.iter().find(|prescribed| prescribed.index == face),
                connection_faces.is_some_and(|faces| faces.contains(&face)),
                &self.state.stage,
                &accepted.reference_stage,
            );
        }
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

#[cfg(all(test, feature = "faer"))]
mod tests {
    use super::*;
    use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine};
    use crate::htab::{FaceMemo, HydraulicTables, Tables};
    use crate::mesh::{Cell, Face, Mesh, OrientedFace};
    use fast_unsteady_bundle::hdf::H5;
    use fast_unsteady_h5::build::{attr_f32, i32_dataset};
    use fast_unsteady_h5::{File, write_new};
    use std::path::PathBuf;
    use std::sync::Arc;

    const CELLS: usize = 6;
    const SIDE: f64 = 10.0;
    /// Faces: `CELLS - 1` interior ones from low to high x, then bottom, top, west and east.
    const FACES: usize = 3 * CELLS + 1;
    const WEST: usize = FACES - 2;
    const EAST: usize = FACES - 1;

    fn ghost(face: usize) -> usize {
        CELLS + face - (CELLS - 1)
    }

    /// A walled strip of ten-foot square cells at bed zero.
    fn strip() -> FlowArea {
        let mut cells: Vec<Cell> = (0..CELLS)
            .map(|i| Cell {
                center: [SIDE * (i as f64 + 0.5), 0.5 * SIDE],
                minimum_elevation: 0.0,
                surface_area: 100.0,
                faces: 4 * i..4 * i + 4,
            })
            .collect();
        cells.extend((CELLS - 1..FACES).map(|_| Cell {
            center: [0.0, 0.0],
            minimum_elevation: 0.0,
            surface_area: 0.0,
            faces: 4 * CELLS..4 * CELLS,
        }));
        // Points: the bottom row, then the top row.
        let top = |i: usize| CELLS + 1 + i;
        let face = |cells, points, unit_normal| Face {
            cells,
            points,
            unit_normal,
            length: SIDE as f32,
            minimum_elevation: 0.0,
        };
        let mut faces: Vec<Face> = (1..CELLS)
            .map(|i| face([i - 1, i], [i, top(i)], [1.0, 0.0]))
            .collect();
        for i in 0..CELLS {
            faces.push(face([i, ghost(faces.len())], [i, i + 1], [0.0, -1.0]));
        }
        for i in 0..CELLS {
            let points = [top(i + 1), top(i)];
            faces.push(face([i, ghost(faces.len())], points, [0.0, 1.0]));
        }
        faces.push(face([0, ghost(WEST)], [top(0), 0], [-1.0, 0.0]));
        let points = [CELLS, top(CELLS)];
        faces.push(face([CELLS - 1, ghost(EAST)], points, [1.0, 0.0]));
        let ring = (0..CELLS)
            .flat_map(|i| {
                let east = if i + 1 < CELLS { i } else { EAST };
                let (west, inward) = if i > 0 { (i - 1, -1) } else { (WEST, 1) };
                [
                    (CELLS - 1 + i, 1),
                    (east, 1),
                    (2 * CELLS - 1 + i, 1),
                    (west, inward),
                ]
            })
            .map(|(face, orientation)| OrientedFace { face, orientation })
            .collect();
        let points = [0.0, SIDE]
            .into_iter()
            .flat_map(|y| (0..=CELLS).map(move |i| [SIDE * i as f64, y]))
            .collect();
        FlowArea::new(
            "Strip".into(),
            Mesh::with_edge_vectors(cells, faces, points, CELLS, ring),
            HydraulicTables {
                cell_volume: Arc::new(Tables {
                    // The device layout wants a range per cell; a ghost cell's is empty.
                    ranges: (0..=ghost(EAST))
                        .map(|c| if c < CELLS { 2 * c..2 * c + 2 } else { 0..0 })
                        .collect(),
                    values: [[0.0, 0.0], [10.0, 1000.0]].repeat(CELLS),
                }),
                face_area: Arc::new(Tables {
                    ranges: (0..FACES).map(|f| 2 * f..2 * f + 2).collect(),
                    values: [[0.0, 0.0, 10.0, 0.03], [10.0, 100.0, 10.0, 0.03]].repeat(FACES),
                }),
                face_memo: FaceMemo::default(),
            },
        )
    }

    /// The plan HDF objects the engine reads beside the area: gravity and the face-point fans,
    /// each clockwise from the outside of the mesh.
    fn write_plan(name: &str) -> PathBuf {
        let (bottom, top) = (|i: usize| CELLS - 1 + i, |i: usize| 2 * CELLS - 1 + i);
        let mut fans: Vec<(Vec<[usize; 2]>, Vec<usize>)> = Vec::new();
        for i in 0..=CELLS {
            let (mut faces, mut cells) = (Vec::new(), Vec::new());
            if i > 0 {
                faces.push([bottom(i - 1), 0]);
                cells.extend([ghost(bottom(i - 1)), i - 1]);
            } else {
                cells.push(ghost(WEST));
            }
            faces.push(match i {
                0 => [WEST, 0],
                CELLS => [EAST, 1],
                _ => [i - 1, 1],
            });
            if i < CELLS {
                faces.push([bottom(i), 1]);
                cells.extend([i, ghost(bottom(i))]);
            } else {
                cells.push(ghost(EAST));
            }
            fans.push((faces, cells));
        }
        for i in 0..=CELLS {
            let (mut faces, mut cells) = (Vec::new(), Vec::new());
            if i < CELLS {
                faces.push([top(i), 0]);
                cells.extend([ghost(top(i)), i]);
            } else {
                cells.push(ghost(EAST));
            }
            faces.push(match i {
                0 => [WEST, 1],
                CELLS => [EAST, 0],
                _ => [i - 1, 0],
            });
            if i > 0 {
                faces.push([top(i - 1), 1]);
                cells.extend([i - 1, ghost(top(i - 1))]);
            } else {
                cells.push(ghost(WEST));
            }
            fans.push((faces, cells));
        }
        let (mut faces, mut face_info) = (Vec::new(), Vec::new());
        let (mut cells, mut cell_info) = (Vec::new(), Vec::new());
        for (fan, around) in &fans {
            face_info.extend([faces.len() as i32 / 2, fan.len() as i32]);
            for &[face, starts] in fan {
                faces.extend([face as i32, if starts == 1 { 1 } else { -1 }]);
            }
            cell_info.extend([cells.len() as i32, around.len() as i32]);
            cells.extend(around.iter().map(|&cell| cell as i32));
        }
        let points = fans.len() as u64;
        let dataset = |name: &str, shape: &[u64], values: &[i32]| {
            let path = format!("Geometry/2D Flow Areas/Strip/FacePoints {name}");
            i32_dataset(&path, shape, values, vec![])
        };
        let image = File {
            group_attrs: vec![(
                "Plan Data/Plan Parameters".into(),
                vec![attr_f32("Gravity", 32.174)],
            )],
            datasets: vec![
                dataset(
                    "Face and Orientation Values",
                    &[faces.len() as u64 / 2, 2],
                    &faces,
                ),
                dataset("Face and Orientation Info", &[points, 2], &face_info),
                dataset("Cell Index Values", &[cells.len() as u64], &cells),
                dataset("Cell Info", &[points, 2], &cell_info),
                dataset("Is Perimeter", &[points], &vec![1; points as usize]),
            ],
            ..File::default()
        };
        let path = std::env::temp_dir().join(format!("swe-{name}-{}.hdf", std::process::id()));
        write_new(&image, &path).expect("write strip HDF");
        path
    }

    /// The strip's HDF, removed when the test ends.
    struct Plan(PathBuf, H5);

    impl Plan {
        fn new(name: &str) -> Self {
            let path = write_plan(name);
            let h5 = H5::open(&path).unwrap();
            Self(path, h5)
        }

        /// An engine whose water stands higher in the west.
        fn engine<'a>(&self, area: &'a FlowArea) -> SweElm<'a> {
            self.engine_with(area, &[])
        }

        fn engine_with<'a>(&self, area: &'a FlowArea, lines: &'a [BoundaryLine]) -> SweElm<'a> {
            let stage = (0..CELLS).map(|cell| 3.0 - 0.2 * cell as f64).collect();
            SweElm::new_from(
                &self.1,
                area,
                lines,
                crate::dw::faer_solver(),
                crate::dw::faer_solver(),
                Some((stage, vec![0.0; FACES])),
                false,
            )
            .unwrap()
        }
    }

    impl Drop for Plan {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A step with a structure inflow through the east wall; the wall below it belongs to the
    /// structure too.
    fn step(engine: &mut SweElm<'_>, k: usize) {
        let controls = StepControls {
            seconds: 2.0,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        engine
            .step_coupled(
                2.0 * k as f64,
                None,
                controls,
                &[(EAST, 40.0)],
                &[EAST, STRUCTURE_WALL],
            )
            .unwrap();
    }

    const STRUCTURE_WALL: usize = 2 * CELLS - 2;
    const OUTLET: usize = CELLS - 1;

    /// The faces a crest reads its tail water at. Its inner points take the interior face between
    /// two connection cells; its end points take the perimeter face next to the connection, here
    /// each kind of one: a connection face, a structure wall, a plain wall and a boundary line.
    const CREST_FACES: [usize; 6] = [CELLS - 2, 1, EAST, STRUCTURE_WALL, WEST, OUTLET];

    fn outlet() -> [BoundaryLine; 1] {
        [BoundaryLine {
            name: "Outlet".into(),
            kind: BoundaryKind::NormalDepth {
                energy_slope: 0.001,
            },
            faces: vec![BoundaryFace {
                index: OUTLET,
                fraction: 1.0,
            }],
        }]
    }

    /// What the host computes from the read-back stages is, bit for bit, the section stage the
    /// CPU sweep evaluates.
    #[test]
    fn the_read_back_stages_give_the_accepted_section_stage() {
        let (plan, area, outlet) = (Plan::new("section-stage"), strip(), outlet());
        for lines in [&[][..], &outlet[..]] {
            let mut engine = plan.engine_with(&area, lines);
            engine.track_reference_stages(CREST_FACES.into_iter());
            for k in 1..=20 {
                let previous = engine.state().stage.clone();
                step(&mut engine, k);
                let prescribed: Vec<PrescribedFace> = engine
                    .boundary_samples()
                    .flat_map(|(_, faces)| faces.to_vec())
                    .collect();
                assert_eq!(prescribed.len(), lines.len());
                for face in CREST_FACES {
                    let stage = accepted_section_stage(
                        &area,
                        face,
                        prescribed.iter().find(|line| line.index == face),
                        [EAST, STRUCTURE_WALL].contains(&face),
                        &previous,
                        engine.outer_reference_stage(),
                    );
                    assert_eq!(engine.reference_stage(face), stage, "step {k}, face {face}");
                }
            }
            // 40 cfs for 40 s over the six 100 ft² cells, from a mean stage of 2.5 ft.
            let volume = 100.0 * engine.state().stage[..CELLS].iter().sum::<f64>();
            if lines.is_empty() {
                assert!((volume - 3100.0).abs() < 1e-2, "volume {volume} ft³");
            } else {
                assert!(volume < 3000.0, "volume {volume} ft³");
            }
        }
    }

    /// A storage-area crest alone (BaldEagle p19 without its breach) runs on the device; what
    /// needs the sections or friction of the sweep is refused by name.
    #[test]
    fn a_storage_crest_is_admitted_and_section_output_is_refused() {
        let (plan, area) = (Plan::new("admission"), strip());
        let mut crest = plan.engine(&area);
        crest.track_reference_stages(CREST_FACES.into_iter());
        assert_eq!(crest.check_device_features(), Ok(()));

        let mut reference_line = plan.engine(&area);
        reference_line.track_sections([1].into_iter());
        let mut face_outputs = plan.engine(&area);
        face_outputs.track_face_outputs();
        for engine in [reference_line, face_outputs] {
            let refused = engine.check_device_features().unwrap_err();
            assert!(refused.contains("face section output"), "{refused}");
        }
    }

    /// The device engine keeps the crest's tail-water section stages as the CPU engine does.
    /// Runs where the CUDA plugin with the SWE exports loads; skipped elsewhere.
    #[test]
    fn the_device_keeps_the_crest_tail_water_stages() {
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area, lines) = (Plan::new("device-stage"), strip(), outlet());
        let [mut host, mut device] = [(); 2].map(|()| plan.engine_with(&area, &lines));
        for engine in [&mut host, &mut device] {
            engine.track_reference_stages(CREST_FACES.into_iter());
        }
        device.enable_device().unwrap();
        let start = CREST_FACES.map(|face| host.reference_stage(face));
        for k in 1..=20 {
            step(&mut host, k);
            step(&mut device, k);
            for face in CREST_FACES {
                let (a, b) = (host.reference_stage(face), device.reference_stage(face));
                assert!((a - b).abs() < 1e-5, "step {k}, face {face}: {a} and {b}");
            }
        }
        assert_ne!(start, CREST_FACES.map(|face| device.reference_stage(face)));
    }
}
