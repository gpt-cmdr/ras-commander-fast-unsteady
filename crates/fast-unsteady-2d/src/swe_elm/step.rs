//! Structure-free SWE-ELM timestep with unit implicit weight.

use super::FaceContinuityFlux;
use super::advection::FacePoint;
use super::boundary::{PrescribedBoundaries, PrescribedFace, Prescription};
use super::partial::PartialGrid;
use super::pressure::{
    ActivePressure, FixedContinuityRow, FrozenFaceMomentum, PartialTransport, apply_correction,
    interior_continuity_target, interior_face_hydraulics_r43_with_mode,
    interior_face_hydraulics_with_mode, manning_gamma, projected_inverse_distances,
    radius_four_thirds,
};
use super::terminal::{ActiveTerminalStencils, TerminalVelocities, TerminalVelocityFit};
use super::velocity::NodeVelocityFit;
use crate::boundary::{BoundaryLine, initial_stage};
use crate::coupling::ConnectionStep;
use crate::dw::{iteration_record, update_maximum};
use crate::forcing::{table_section_r43_with_mode, table_section_with_mode};
use crate::geometry::FlowArea;
use crate::htab::cell_storage_hinted;
use crate::native_pow::pow32;
use crate::tuning::FloatingPointMode;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::twod::AreaIteration;
use rayon::ThreadPool;
use std::sync::Arc;

const MINIMUM_RADIUS: f64 = 1e-6;
const MINIMUM_RESIDUAL_AREA_FRACTION: f64 = 0.1;

#[derive(Debug, Clone, Copy)]
pub struct StepControls {
    pub seconds: f64,
    pub stage_tolerance: f64,
    /// Continuity residual expressed as an equivalent depth in feet.
    pub volume_tolerance: f64,
    /// Pressure solve limit checked after each completed outer sweep.
    pub maximum_sweeps: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct StepOutcome {
    pub sweeps: usize,
    pub pressure_solves: usize,
    /// Maximum change among cells still above their invert after this sweep.
    pub maximum_stage_change: f64,
    pub converged: bool,
    pub(crate) diagnostic: AreaIteration,
}

#[derive(Clone)]
pub struct State {
    pub stage: Vec<f64>,
    pub normal_velocity: Vec<f64>,
    terminal: TerminalVelocities,
}

struct SweepFace {
    area: f64,
    momentum: FrozenFaceMomentum,
}

/// Persistent per-step scratch buffers reused across all timesteps of [`SweElm`], eliminating
/// ~560 MB/step of heap allocation churn at $N = 1\text{M}$ cells.
struct SweWorkspace {
    iterate: State,
    prescribed: Vec<Option<PrescribedFace>>,
    prescribed_indices: Vec<usize>,
    frozen_discharge: Vec<f64>,
    area: Vec<f64>,
    nodes: Vec<[f64; 2]>,
    trace_velocity: Vec<f64>,
    known: Vec<f64>,
    weights: Vec<f64>,
    stage_faces: Vec<usize>,
    stage_face_elevations: Vec<(usize, f64)>,
    all_faces: Vec<usize>,
    pressure_faces: Vec<SweepFace>,
    structure_face: Vec<bool>,
    structure_indices: Vec<usize>,
    targets: Vec<f64>,
    rows: Vec<FixedContinuityRow>,
    delta: Vec<f64>,
    before: Vec<f64>,
}

impl SweWorkspace {
    fn new(
        total_cells: usize,
        physical_cells: usize,
        faces: usize,
        face_points: usize,
        template: &State,
    ) -> Self {
        Self {
            iterate: template.clone(),
            prescribed: vec![None; faces],
            prescribed_indices: Vec::new(),
            frozen_discharge: vec![0.0; faces],
            area: vec![0.0; faces],
            nodes: vec![[0.0; 2]; face_points],
            trace_velocity: vec![0.0; faces],
            known: vec![0.0; faces],
            weights: vec![0.0; faces],
            stage_faces: Vec::new(),
            stage_face_elevations: Vec::new(),
            all_faces: (0..faces).collect(),
            pressure_faces: Vec::with_capacity(faces),
            structure_face: vec![false; faces],
            structure_indices: Vec::new(),
            targets: Vec::with_capacity(physical_cells),
            rows: Vec::with_capacity(physical_cells),
            delta: Vec::with_capacity(physical_cells),
            before: vec![0.0; total_cells],
        }
    }
}

pub struct SweElm<'a> {
    area: &'a FlowArea,
    boundaries: PrescribedBoundaries<'a>,
    state: State,
    carry_velocity: Vec<f64>,
    reported_velocity: Vec<f64>,
    output_discharge: Vec<f64>,
    outer_reference_stage: Vec<f64>,
    gravity: f64,
    inverse_distance: Vec<f64>,
    node_fit: NodeVelocityFit,
    terminal_fit: TerminalVelocityFit,
    full_rows: Vec<usize>,
    full_pressure: ActivePressure,
    full_solver: Box<dyn LinearSolver>,
    partial_solver: Box<dyn LinearSolver>,
    fp_mode: FloatingPointMode,
    workers: Option<Arc<ThreadPool>>,
    /// Exact per-cell memo of `storage`: the last stage bits, result, and `u8` HTAB segment hint.
    prior_storage_memo: Vec<StorageMemo>,
    iterate_storage_memo: Vec<StorageMemo>,
    work: SweWorkspace,
    /// Observer only: steps taken and steps accepted at the sweep cap.
    tally: crate::telemetry::SweepTally,
}

/// Stage bits, `storage` result, and cached `u8` HTAB segment hint. The initial key is a NaN
/// pattern, for which `storage` returns `(0, 0)` anyway.
type StorageMemo = (u64, f64, f64, u8);
const EMPTY_STORAGE_MEMO: StorageMemo = (u64::MAX, 0.0, 0.0, 0);

#[inline]
fn memo_storage(memo: &mut [StorageMemo], area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
    let entry = &mut memo[cell];
    let bits = stage.to_bits();
    if entry.0 == bits {
        return (entry.1, entry.2);
    }
    let mut hint = entry.3;
    let curve = area.tables.cell_volume.curve(cell);
    let surface = f64::from(area.mesh.cells[cell].surface_area);
    let (volume, derivative) = cell_storage_hinted(curve, surface, stage, &mut hint);
    *entry = (bits, volume, derivative, hint);
    (volume, derivative)
}

impl<'a> SweElm<'a> {
    pub fn new(
        h5: &H5,
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
        mut full_solver: Box<dyn LinearSolver>,
        partial_solver: Box<dyn LinearSolver>,
    ) -> Result<Self, String> {
        let gravity = h5
            .attrs("Plan Data/Plan Parameters")?
            .get("Gravity")
            .and_then(Value::as_f64)
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or("SWE-ELM requires positive plan gravity")?;
        let fp_mode = FloatingPointMode::from_env();
        let mesh = &area.mesh;
        let full_rows: Vec<_> = (0..mesh.physical_cell_count).collect();
        let full_pressure = ActivePressure::new(mesh, &full_rows)
            .map_err(|e| e.to_string())?
            .with_fp_mode(fp_mode);
        full_solver
            .analyze(full_pressure.pattern())
            .map_err(|e| e.to_string())?;

        let terminal_fit = TerminalVelocityFit::read(h5, area)?;
        let mut stage = initial_stage(mesh, lines);
        stage.resize(mesh.cells.len(), 0.0);
        let mut boundaries =
            PrescribedBoundaries::new_with_state_and_mode(area, lines, &stage, fp_mode)?;
        let initial = boundaries.update_with_state(0.0, None, &stage, &[])?;
        set_ghost_stages(area, &mut stage, initial, true);
        let state = State {
            stage,
            normal_velocity: vec![0.0; mesh.faces.len()],
            terminal: terminal_fit.empty_fields(),
        };
        let work = SweWorkspace::new(
            mesh.cells.len(),
            mesh.physical_cell_count,
            mesh.faces.len(),
            mesh.face_points.len(),
            &state,
        );
        Ok(Self {
            area,
            boundaries,
            state,
            carry_velocity: vec![0.0; mesh.faces.len()],
            reported_velocity: vec![0.0; mesh.faces.len()],
            output_discharge: vec![0.0; mesh.faces.len()],
            outer_reference_stage: vec![0.0; mesh.cells.len()],
            gravity: f64::from(gravity),
            inverse_distance: projected_inverse_distances(mesh)?,
            node_fit: NodeVelocityFit::read(h5, area)?,
            terminal_fit,
            full_rows,
            full_pressure,
            full_solver,
            partial_solver,
            fp_mode,
            workers: None,
            prior_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            iterate_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            work,
            tally: Default::default(),
        })
    }

    /// Override the floating-point evaluation mode for this SWE-ELM engine.
    pub fn with_fp_mode(mut self, mode: FloatingPointMode) -> Self {
        self.set_fp_mode(mode);
        self
    }

    /// Update the floating-point evaluation mode for subsequent steps.
    pub fn set_fp_mode(&mut self, mode: FloatingPointMode) {
        self.fp_mode = mode;
        self.full_pressure.set_fp_mode(mode);
        self.boundaries.set_fp_mode(mode);
    }

    /// Active floating-point evaluation mode.
    pub fn fp_mode(&self) -> FloatingPointMode {
        self.fp_mode
    }

    /// Worker pool for the face, node and cell loops. Results do not depend on it.
    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.workers = workers;
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// Steps taken and steps accepted at the sweep cap so far (observer only).
    pub fn tally(&self) -> crate::telemetry::SweepTally {
        self.tally
    }

    pub(crate) fn output_velocity(&self) -> &[f64] {
        &self.reported_velocity
    }

    pub(super) fn record_connection_velocities(&mut self, connection: &ConnectionStep) {
        self.record_connection_group(&connection.wetted_gates, false);
        self.record_connection_group(&connection.wetted_crests, true);
    }

    fn record_connection_group(&mut self, wetted_areas: &[(usize, f32)], crest: bool) {
        // The minimum energy is shared by the faces visited in this connection.
        let mut minimum_energy = 3.4e38_f32;
        for &(index, wetted_area) in wetted_areas {
            let discharge = self.output_discharge[index] as f32;
            if discharge == 0.0 {
                continue;
            }
            let mut area = wetted_area;
            if crest {
                let section_area = self
                    .boundaries
                    .faces()
                    .iter()
                    .find(|face| face.index == index)
                    .map_or(0.0, |face| face.section.area);
                area = area.max(section_area as f32);
            }
            let velocity = connection_velocity(
                discharge,
                area,
                self.area.mesh.faces[index].length,
                self.area.tables.face_area.curve(index),
                self.gravity as f32,
                &mut minimum_energy,
            );
            self.reported_velocity[index] = f64::from(velocity);
            self.carry_velocity[index] = f64::from(velocity);
        }
    }

    pub(crate) fn output_discharge(&self) -> &[f64] {
        &self.output_discharge
    }

    pub(crate) fn outer_reference_stage(&self) -> &[f64] {
        &self.outer_reference_stage
    }

    pub(crate) fn boundary_samples(
        &self,
    ) -> impl Iterator<Item = (Option<f32>, &[PrescribedFace])> {
        self.boundaries.line_samples()
    }

    /// Advance the unit-theta outer sweeps, freezing hydraulics for the inner solve.
    /// Keep the final iterate when the pressure solve limit is reached.
    pub fn step(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
    ) -> Result<StepOutcome, String> {
        let outcome = self.advance(sample_seconds, warmup_ramp, controls, &[], None)?;
        self.tally.observe(outcome.converged);
        Ok(outcome)
    }

    pub(super) fn step_coupled(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        connection_flows: &[(usize, f64)],
        perimeter_faces: &[usize],
    ) -> Result<StepOutcome, String> {
        let outcome = self.advance(
            sample_seconds,
            warmup_ramp,
            controls,
            connection_flows,
            Some(perimeter_faces),
        )?;
        self.tally.observe(outcome.converged);
        Ok(outcome)
    }

    fn advance(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        connection_flows: &[(usize, f64)],
        connection_faces: Option<&[usize]>,
    ) -> Result<StepOutcome, String> {
        if !controls.seconds.is_finite()
            || controls.seconds <= 0.0
            || !controls.stage_tolerance.is_finite()
            || controls.stage_tolerance <= 0.0
            || !controls.volume_tolerance.is_finite()
            || controls.volume_tolerance <= 0.0
            || controls.maximum_sweeps == 0
        {
            return Err("invalid SWE-ELM step controls".into());
        }
        let _p = crate::prof::phase("swe.step");
        let p_setup = crate::prof::phase("swe.setup");
        let Self {
            area: flow_area,
            boundaries,
            state,
            carry_velocity,
            reported_velocity,
            output_discharge,
            outer_reference_stage,
            gravity,
            inverse_distance,
            node_fit,
            terminal_fit,
            full_rows,
            full_pressure,
            full_solver,
            partial_solver,
            fp_mode,
            workers,
            prior_storage_memo,
            iterate_storage_memo,
            work,
            tally: _,
        } = self;
        let fp_mode = *fp_mode;
        let mesh = &flow_area.mesh;
        let pool = workers.clone();
        let workers = pool.as_deref();
        let mut pending_boundaries = boundaries.clone();
        let boundary = pending_boundaries.update_with_state(
            sample_seconds,
            warmup_ramp,
            &state.stage,
            connection_flows,
        )?;
        for idx in work.prescribed_indices.drain(..) {
            work.prescribed[idx] = None;
        }
        for &face in boundary.iter() {
            work.prescribed[face.index] = Some(face);
            work.prescribed_indices.push(face.index);
        }

        let previous = &*state;
        work.iterate.stage.copy_from_slice(&previous.stage);
        work.iterate.normal_velocity.copy_from_slice(carry_velocity);
        work.iterate.terminal.copy_from(&previous.terminal);
        set_ghost_stages(flow_area, &mut work.iterate.stage, boundary, true);
        let mut grid = PartialGrid::from_previous_stage(
            mesh,
            &previous.stage,
            boundary
                .iter()
                .map(|face| face.index)
                .chain(connection_faces.into_iter().flatten().copied()),
        )?;
        if grid.is_some() && connection_faces.is_none() {
            return Err("opening SWE-ELM partial sweep needs a prior momentum state".into());
        }
        let mut partial_pressure = grid
            .as_ref()
            .map(|grid| ActivePressure::new(mesh, &grid.cells).map(|p| p.with_fp_mode(fp_mode)))
            .transpose()
            .map_err(|e| e.to_string())?;
        if let Some(pressure) = &partial_pressure {
            partial_solver
                .analyze(pressure.pattern())
                .map_err(|e| e.to_string())?;
        }
        // An opening selection covers the previous wet cells and their halo.
        // Omitted dry faces carry zero transport on the first sweep.
        work.frozen_discharge.fill(0.0);
        work.area.fill(0.0);
        work.nodes.fill([0.0; 2]);
        work.trace_velocity.fill(0.0);
        work.known.fill(0.0);
        work.weights.fill(0.0);
        work.stage_faces.clear();
        let seconds = controls.seconds;
        let gravity_step = *gravity * seconds;
        let pressure_scale = *gravity * (seconds * seconds);
        work.pressure_faces.clear();
        let mut pressure_solves = 0;
        for idx in work.structure_indices.drain(..) {
            work.structure_face[idx] = false;
        }
        for &face in connection_faces.into_iter().flatten() {
            work.structure_face[face] = true;
            work.structure_indices.push(face);
        }

        drop(p_setup);
        for sweep in 1..=controls.maximum_sweeps {
            let p_nodes = crate::prof::phase("swe.node_fit");
            let requested = grid.as_ref();
            let faces = requested.map_or(work.all_faces.as_slice(), |grid| &grid.faces);
            let cells = requested.map_or(full_rows.as_slice(), |grid| &grid.cells);
            // Normal-depth reporting refreshes the boundary section on every sweep.
            for face in boundary.iter_mut() {
                if let Some(slope) = face.normal_depth_slope {
                    let invert = f64::from(mesh.faces[face.index].minimum_elevation);
                    let old_ghost = previous.stage[face.cell].max(invert);
                    let stage = if sweep == 1 {
                        old_ghost
                    } else {
                        0.5 * old_ghost + 0.5 * work.iterate.stage[face.cell]
                    };
                    face.update_normal_depth_with_mode(flow_area, stage, slope, fp_mode);
                    work.prescribed[face.index] = Some(*face);
                }
            }
            for (face, velocity) in work.trace_velocity.iter_mut().enumerate() {
                *velocity = 0.5 * carry_velocity[face] + 0.5 * work.iterate.normal_velocity[face];
            }
            node_fit.refresh(
                &work.trace_velocity,
                &mut work.nodes,
                requested.map(|grid| grid.nodes.as_slice()),
            )?;

            drop(p_nodes);
            let p_faces = crate::prof::phase("swe.faces");
            let prescribed = work.prescribed.as_slice();
            let structure_face = work.structure_face.as_slice();
            let nodes = work.nodes.as_slice();
            let iterate_ref = &work.iterate;
            let face_section = |face: usize| {
                let geom = &mesh.faces[face];
                let has_connection = prescribed[face]
                    .is_some_and(|face| matches!(face.prescription, Prescription::Connection(_)));
                // Structure perimeter faces take the higher time-averaged
                // side, including the ghost floored at the face invert.
                let structure_wall = structure_face[face] && prescribed[face].is_none();
                if has_connection || structure_wall {
                    let [left, right] = geom
                        .cells
                        .map(|cell| 0.5 * previous.stage[cell] + 0.5 * iterate_ref.stage[cell]);
                    table_section_with_mode(flow_area, face, left.max(right), fp_mode)
                } else if let Some(face) = prescribed[face] {
                    (face.section, face.radius)
                } else if let Some((cell, _)) = mesh.boundary_cell(face) {
                    let stage = 0.5 * previous.stage[cell] + 0.5 * iterate_ref.stage[cell];
                    table_section_with_mode(flow_area, face, stage, fp_mode)
                } else {
                    let old = geom.cells.map(|c| previous.stage[c]);
                    let new = geom.cells.map(|c| iterate_ref.stage[c]);
                    let (_, section, radius) =
                        interior_face_hydraulics_with_mode(flow_area, face, old, new, 0.5, fp_mode);
                    (section, radius)
                }
            };
            let face_section_r43 = |face: usize| {
                let geom = &mesh.faces[face];
                let has_connection = prescribed[face]
                    .is_some_and(|face| matches!(face.prescription, Prescription::Connection(_)));
                let structure_wall = structure_face[face] && prescribed[face].is_none();
                if has_connection || structure_wall {
                    let [left, right] = geom
                        .cells
                        .map(|cell| 0.5 * previous.stage[cell] + 0.5 * iterate_ref.stage[cell]);
                    let (sec, rad, r43) =
                        table_section_r43_with_mode(flow_area, face, left.max(right), fp_mode);
                    (sec, rad, Some(r43))
                } else if let Some(face) = prescribed[face] {
                    (face.section, face.radius, None)
                } else if let Some((cell, _)) = mesh.boundary_cell(face) {
                    let stage = 0.5 * previous.stage[cell] + 0.5 * iterate_ref.stage[cell];
                    let (sec, rad, r43) =
                        table_section_r43_with_mode(flow_area, face, stage, fp_mode);
                    (sec, rad, Some(r43))
                } else {
                    let old = geom.cells.map(|c| previous.stage[c]);
                    let new = geom.cells.map(|c| iterate_ref.stage[c]);
                    let (_, sec, rad, r43) = interior_face_hydraulics_r43_with_mode(
                        flow_area, face, old, new, 0.5, fp_mode,
                    );
                    (sec, rad, Some(r43))
                }
            };
            // Native evaluates every face section on a partial sweep. Faces
            // outside the selection keep their frozen transport, but their
            // current area still decides the terminal tangent and node fits.
            if let Some(grid) = requested {
                crate::par::each_mut(
                    workers,
                    crate::par::Cost::Heavy,
                    &mut work.area,
                    |face, area| {
                        if !grid.face_mask[face] {
                            *area = face_section(face).0.area;
                        }
                    },
                );
            }

            // Each face's momentum depends only on the frozen sweep state. Faces are
            // evaluated in parallel and stored in face order; the first error in that
            // order is the one returned.
            let evaluate = |&face: &usize| -> Result<(f64, SweepFace), String> {
                // Ordinary walls carry no momentum.
                let no_advection = mesh.boundary_cell(face).is_some()
                    && prescribed[face].is_none()
                    && !structure_face[face];
                let (section, radius, cached_r43) = if no_advection {
                    let (s, r) = face_section(face);
                    (s, r, None)
                } else {
                    face_section_r43(face)
                };
                // Native traces the perimeter faces of a structure connection
                // and applies friction to them wherever they are wet, whether
                // or not the structure is passing flow through the face.
                let b = if no_advection {
                    0.0
                } else {
                    terminal_fit
                        .trace_departure(
                            mesh,
                            FacePoint {
                                face,
                                fraction: 0.5,
                            },
                            seconds,
                            nodes,
                        )
                        .map_err(|e| format!("face {face}: characteristic trace {e:?}"))?
                        .map_or(0.0, |path| {
                            terminal_fit.departure_components(mesh, &previous.terminal, face, path)
                                [0]
                        })
                };
                let gamma = if !no_advection && radius > MINIMUM_RADIUS {
                    let power = cached_r43.unwrap_or_else(|| radius_four_thirds(radius, fp_mode));
                    let speed = if sweep == 1 {
                        previous.terminal.initial_friction_speed(face)
                    } else {
                        previous
                            .terminal
                            .friction_speed(&iterate_ref.terminal, face)
                    };
                    manning_gamma(power, section.manning_n, speed, gravity_step)
                } else {
                    0.0
                };
                let momentum = FrozenFaceMomentum {
                    b,
                    inverse_distance: inverse_distance[face],
                    gamma,
                };
                Ok((
                    section.area,
                    SweepFace {
                        area: section.area,
                        momentum,
                    },
                ))
            };
            let evaluated =
                crate::par::map_collect(workers, crate::par::Cost::Heavy, faces, evaluate);
            work.pressure_faces.clear();
            for (&face, result) in faces.iter().zip(evaluated) {
                let (section_area, sweep_face) = result?;
                work.area[face] = section_area;
                work.known[face] = sweep_face.momentum.known_volume(section_area, seconds);
                work.weights[face] = sweep_face
                    .momentum
                    .pressure_weight(section_area, pressure_scale);
                work.pressure_faces.push(sweep_face);
            }

            drop(p_faces);
            let p_targets = crate::prof::phase("swe.targets");
            let partial = requested.map(|grid| PartialTransport {
                active_faces: &grid.face_mask,
                frozen_discharge: &work.frozen_discharge,
                seconds,
            });
            work.targets.clear();
            work.targets.extend(cells.iter().map(|&cell| {
                let prior =
                    memo_storage(prior_storage_memo, flow_area, cell, previous.stage[cell]).0;
                interior_continuity_target(mesh, cell, prior, &work.known, partial)
            }));
            work.stage_faces.clear();
            work.stage_face_elevations.clear();
            for &face in boundary.iter() {
                if requested.is_some_and(|grid| !grid.face_mask[face.index]) {
                    continue;
                }
                let row = cells
                    .binary_search(&face.cell)
                    .map_err(|_| "SWE boundary has no active row")?;
                if matches!(face.prescription, Prescription::Stage) {
                    work.stage_faces.push(face.index);
                    work.stage_face_elevations
                        .push((face.index, face.elevation));
                }
                let pressure = FaceContinuityFlux {
                    known_volume: work.known[face.index],
                    pressure_weight: work.weights[face.index],
                };
                work.targets[row] =
                    face.add_to_target_with_mode(work.targets[row], seconds, pressure, fp_mode);
            }
            work.rows.clear();
            work.rows
                .extend(cells.iter().zip(&work.targets).map(|(&cell, &target)| {
                    let stage = work.iterate.stage[cell];
                    let (storage, storage_derivative) =
                        memo_storage(iterate_storage_memo, flow_area, cell, stage);
                    FixedContinuityRow {
                        stage,
                        storage,
                        storage_derivative,
                        target,
                    }
                }));

            drop(p_targets);
            let p_prepare = crate::prof::phase("swe.prepare");
            let (pressure, solver) = if requested.is_some() {
                (
                    partial_pressure
                        .as_mut()
                        .expect("selected grid has a pressure pattern"),
                    &mut *partial_solver,
                )
            } else {
                (&mut *full_pressure, &mut *full_solver)
            };
            match fp_mode {
                FloatingPointMode::LegacyParity => pressure
                    .prepare_native(
                        mesh,
                        &work.weights,
                        &work.stage_faces,
                        requested.map(|grid| grid.face_mask.as_slice()),
                    )
                    .map_err(|e| e.to_string())?,
                FloatingPointMode::WellBalanced => pressure
                    .prepare_native_with_stage_elevations(
                        mesh,
                        &work.weights,
                        &work.stage_faces,
                        &work.stage_face_elevations,
                        requested.map(|grid| grid.face_mask.as_slice()),
                    )
                    .map_err(|e| e.to_string())?,
            }

            drop(p_prepare);
            work.before.copy_from_slice(&work.iterate.stage);
            work.delta.resize(cells.len(), 0.0);
            work.delta.fill(0.0);
            let mut residual = (0.0, -1);
            for inner in 0..controls.maximum_sweeps {
                let p_assemble = crate::prof::phase("swe.assemble");
                let (matrix, rhs) = pressure
                    .assemble_prepared(&work.rows)
                    .map_err(|e| e.to_string())?;
                drop(p_assemble);
                let p_residual = crate::prof::phase("swe.residual");
                residual = (0.0, -1);
                for ((&cell, row), &rhs) in cells.iter().zip(&work.rows).zip(rhs) {
                    let geometry = &mesh.cells[cell];
                    if row.stage > f64::from(geometry.minimum_elevation) {
                        let area_floor =
                            MINIMUM_RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area);
                        let area = row.storage_derivative.max(area_floor);
                        update_maximum(&mut residual, (rhs / area).abs(), cell);
                    }
                }
                drop(p_residual);
                let residual_above_tolerance = residual.0 >= controls.volume_tolerance;
                if inner > 0 && !residual_above_tolerance {
                    break;
                }
                let p_solve = crate::prof::phase("swe.solve");
                solver
                    .factor_solve(matrix, rhs, &mut work.delta)
                    .map_err(|e| e.to_string())?;
                drop(p_solve);
                pressure_solves += 1;
                apply_correction(&mut work.iterate.stage, cells, &work.delta)
                    .map_err(|e| e.to_string())?;
                // A sweep always takes its first correction. The residual used for
                // that solve also controls whether to assemble the next correction.
                if !residual_above_tolerance {
                    break;
                }
                let _p = crate::prof::phase("swe.rows");
                for (&cell, row) in cells.iter().zip(&mut work.rows) {
                    row.stage = work.iterate.stage[cell];
                    (row.storage, row.storage_derivative) =
                        memo_storage(iterate_storage_memo, flow_area, cell, row.stage);
                }
            }
            let p_velocity = crate::prof::phase("swe.velocity");
            set_ghost_stages(flow_area, &mut work.iterate.stage, boundary, false);
            for (&face, term) in faces.iter().zip(&work.pressure_faces) {
                let stage = mesh.faces[face].cells.map(|cell| work.iterate.stage[cell]);
                let velocity = match work.prescribed[face].map(|face| face.prescription) {
                    Some(Prescription::Flow(q)) => {
                        if term.area > 0.0 {
                            f64::from((q / term.area) as f32)
                        } else {
                            q
                        }
                    }
                    // A wet structure perimeter face keeps its momentum velocity
                    // for the terminal fit. Acceptance stores zero for it.
                    // Ordinary walls have no friction factor and stay at zero.
                    Some(Prescription::Connection(_)) | None
                        if mesh.boundary_cell(face).is_some() && term.momentum.gamma == 0.0 =>
                    {
                        0.0
                    }
                    Some(Prescription::NormalDepth(_)) if term.momentum.gamma == 0.0 => 0.0,
                    Some(Prescription::Stage)
                        if stage[0] == stage[1] && term.momentum.gamma == 0.0 =>
                    {
                        term.momentum.b * 0.0
                    }
                    _ => term.momentum.velocity(stage, gravity_step),
                };
                work.iterate.normal_velocity[face] = velocity;
            }
            drop(p_velocity);
            let p_terminal = crate::prof::phase("swe.terminal_fit");
            terminal_fit.refresh_with(
                workers,
                &work.iterate.normal_velocity,
                &work.area,
                &mut work.iterate.terminal,
                requested.map(|grid| ActiveTerminalStencils {
                    faces: &grid.faces,
                    nodes: &grid.nodes,
                }),
            )?;

            drop(p_terminal);
            let p_accept = crate::prof::phase("swe.correction_accept");
            let mut correction = (0.0, -1);
            for &cell in cells {
                if work.iterate.stage[cell] > f64::from(mesh.cells[cell].minimum_elevation) {
                    update_maximum(
                        &mut correction,
                        (work.iterate.stage[cell] - work.before[cell]).abs(),
                        cell,
                    );
                }
            }
            let reached_limit = pressure_solves >= controls.maximum_sweeps;
            let converged = correction.0 < controls.stage_tolerance;
            if converged || reached_limit {
                for (cell, stage) in mesh
                    .cells
                    .iter()
                    .zip(&mut work.iterate.stage)
                    .take(mesh.physical_cell_count)
                {
                    *stage = stage.max(f64::from(cell.minimum_elevation));
                }
                set_ghost_stages(flow_area, &mut work.iterate.stage, boundary, true);
                for (face, velocity) in work.iterate.normal_velocity.iter_mut().enumerate() {
                    let held = work.prescribed[face].is_none_or(|face| {
                        matches!(face.prescription, Prescription::Connection(_))
                    });
                    if held && mesh.boundary_cell(face).is_some() {
                        *velocity = 0.0;
                    }
                }
                carry_velocity.copy_from_slice(&work.iterate.normal_velocity);
                for face in boundary.iter() {
                    let section = match face.prescription {
                        Prescription::NormalDepth(_) => face.section.area,
                        _ => work.area[face.index],
                    };
                    let discharge = match face.prescription {
                        Prescription::NormalDepth(_) if face.radius <= MINIMUM_RADIUS => 0.0,
                        Prescription::Flow(discharge)
                        | Prescription::NormalDepth(discharge)
                        | Prescription::Connection(discharge) => discharge,
                        Prescription::Stage => work.iterate.normal_velocity[face.index] * section,
                    };
                    output_discharge[face.index] = discharge;
                    if warmup_ramp.is_none()
                        && matches!(
                            face.prescription,
                            Prescription::Stage | Prescription::NormalDepth(_)
                        )
                        && section > 0.0
                    {
                        // Both carry and output divide narrowed discharge by narrowed area.
                        carry_velocity[face.index] =
                            f64::from((discharge as f32) / (section as f32));
                    }
                }
                let mut diagnostic = iteration_record(
                    pressure_solves,
                    sweep - 1,
                    residual,
                    correction,
                    converged,
                    (cells.len() as f64 * 100.0 / mesh.physical_cell_count as f64) as f32,
                );
                if let Ok(cell) = usize::try_from(correction.1) {
                    let invert = f64::from(mesh.cells[cell].minimum_elevation);
                    diagnostic.trimmed_correction = Some(
                        (work.iterate.stage[cell] - work.before[cell].max(invert)).abs() as f32,
                    );
                }
                diagnostic.sampled_status = reached_limit.then_some(-1);
                reported_velocity.copy_from_slice(carry_velocity);
                outer_reference_stage.resize(work.before.len(), 0.0);
                outer_reference_stage.copy_from_slice(&work.before);
                std::mem::swap(state, &mut work.iterate);
                *boundaries = pending_boundaries;
                return Ok(StepOutcome {
                    sweeps: sweep,
                    pressure_solves,
                    maximum_stage_change: correction.0,
                    converged,
                    diagnostic,
                });
            }
            drop(p_accept);
            let _p_grid = crate::prof::phase("swe.partial_grid");
            if let Some(subset) = PartialGrid::after_sweep(
                mesh,
                &work.before,
                &work.iterate.stage,
                controls.stage_tolerance,
                requested,
            )? {
                for (&i, term) in faces.iter().zip(&work.pressure_faces) {
                    if !subset.face_mask[i] {
                        let stage = mesh.faces[i].cells.map(|cell| work.iterate.stage[cell]);
                        work.frozen_discharge[i] =
                            term.momentum.discharge(stage, gravity_step, term.area);
                    }
                }
                let pressure = ActivePressure::new(mesh, &subset.cells)
                    .map_err(|e| e.to_string())?
                    .with_fp_mode(fp_mode);
                partial_solver
                    .analyze(pressure.pattern())
                    .map_err(|e| e.to_string())?;
                partial_pressure = Some(pressure);
                grid = Some(subset);
            }
        }
        unreachable!("the last sweep accepts the timestep")
    }
}

fn connection_velocity(
    discharge: f32,
    area: f32,
    width: f32,
    curve: &[[f32; 4]],
    gravity: f32,
    minimum_energy: &mut f32,
) -> f32 {
    let flow = discharge.abs();
    let initial = flow / area;
    let (Some(first), Some(last)) = (curve.first(), curve.last()) else {
        return initial.copysign(discharge);
    };
    let unit_flow = flow / width;
    let critical = pow32((unit_flow * unit_flow) / gravity, 1.0 / 3.0);
    let minimum_speed = flow / (critical * width) / 3.0;
    let mut selected_speed = minimum_speed;
    let depth = (last[0] - first[0]) + critical;
    for i in 1..=100 {
        let stage = (i as f32 * depth) / 100.0 + first[0];
        let area = if stage <= first[0] {
            first[1]
        } else if stage > last[0] {
            (stage - last[0]) * width + last[1]
        } else {
            let upper = curve.partition_point(|row| row[0] < stage);
            let low = curve[upper - 1].map(f64::from);
            let high = curve[upper].map(f64::from);
            (low[1] + (f64::from(stage) - low[0]) * (high[1] - low[1]) / (high[0] - low[0])) as f32
        };
        let speed = flow / area;
        if speed < 100.0 {
            let energy = stage + (speed * speed) / (gravity + gravity);
            if energy <= *minimum_energy {
                *minimum_energy = energy;
                selected_speed = speed;
            }
        }
    }
    initial
        .min(minimum_speed.max(selected_speed))
        .copysign(discharge)
}

fn set_ghost_stages(
    area: &FlowArea,
    stage: &mut [f64],
    boundary: &[PrescribedFace],
    floor_walls: bool,
) {
    let mesh = &area.mesh;
    for (i, face) in mesh.faces.iter().enumerate() {
        let Some((cell, sign)) = mesh.boundary_cell(i) else {
            continue;
        };
        let ghost = face.cells[usize::from(sign > 0)];
        stage[ghost] = if floor_walls {
            stage[cell].max(f64::from(face.minimum_elevation))
        } else {
            stage[cell]
        };
    }
    for face in boundary {
        let ghost = mesh.faces[face.index].cells[usize::from(face.outward_sign > 0)];
        stage[ghost] = match face.prescription {
            Prescription::Flow(_) => stage[face.cell],
            Prescription::NormalDepth(_) | Prescription::Connection(_) if !floor_walls => {
                stage[face.cell]
            }
            Prescription::NormalDepth(_) | Prescription::Connection(_) => {
                stage[face.cell].max(f64::from(mesh.faces[face.index].minimum_elevation))
            }
            Prescription::Stage => face.elevation,
        };
    }
}
