//! Structure-free SWE-ELM timestep with unit implicit weight.

use super::FaceContinuityFlux;
use super::advection::FacePoint;
use super::boundary::{PrescribedBoundaries, PrescribedFace, Prescription};
use super::partial::PartialGrid;
use super::pressure::{
    ActivePressure, FixedContinuityRow, FrozenFaceMomentum, PartialTransport, apply_correction,
    interior_continuity_target, interior_face_hydraulics, manning_gamma,
    projected_inverse_distances, weighted_face_hydraulics,
};
use super::terminal::{ActiveTerminalStencils, TerminalVelocities, TerminalVelocityFit};
use super::velocity::NodeVelocityFit;
use crate::boundary::{BoundaryLine, initial_stage};
use crate::coupling::ConnectionStep;
use crate::dw::{MaxPick, iteration_record};
use crate::forcing::{CutFace, table_section};
use crate::geometry::FlowArea;
use crate::htab::cell_storage;
use crate::native_pow::pow32;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::twod::AreaIteration;
use rayon::ThreadPool;
use std::sync::Arc;

#[cfg(feature = "gpu-amg")]
mod vram;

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

impl State {
    /// Copy `other`'s stages and terminal fields into this state's allocations (the node
    /// sectors only `with_nodes`). The normal velocities are left for the caller to set.
    fn copy_stage_and_terminal(&mut self, other: &Self, with_nodes: bool) {
        self.stage.clone_from(&other.stage);
        self.terminal.copy_from(&other.terminal, with_nodes);
    }
}

#[cfg(any(feature = "faer", feature = "mkl-link"))]
pub(crate) struct StepCheckpoint<'a> {
    state: State,
    boundaries: PrescribedBoundaries<'a>,
    carry_velocity: Vec<f64>,
    reported_velocity: Vec<f64>,
    output_discharge: Vec<f64>,
    outer_reference_stage: Vec<f64>,
}

#[derive(Clone, Copy)]
struct SweepFace {
    area: f64,
    momentum: FrozenFaceMomentum,
    /// The stage the face section was taken at in this sweep, ft.
    stage: f64,
    /// Friction radius (ft), roughness (Manning n / 1.486) and speed (ft/s) of this sweep's
    /// friction factor; zeros where the face carries no friction.
    friction: [f64; 3],
}

impl SweepFace {
    /// A placeholder that every sweep overwrites before reading.
    const EMPTY: Self = Self {
        area: 0.0,
        momentum: FrozenFaceMomentum {
            b: 0.0,
            inverse_distance: 0.0,
            gamma: 0.0,
        },
        stage: 0.0,
        friction: [0.0; 3],
    };
}

/// The working arrays of one step, kept between steps so a step allocates nothing for them.
/// [`SweElm::advance`] resets every array to the value a fresh one had before reading it.
#[derive(Default)]
struct StepScratch {
    prescribed: Vec<Option<PrescribedFace>>,
    frozen_discharge: Vec<f64>,
    area: Vec<f64>,
    nodes: Vec<[f64; 2]>,
    known: Vec<f64>,
    weights: Vec<f64>,
    structure_face: Vec<bool>,
    face_stage: Vec<f64>,
    friction: Vec<[f64; 3]>,
    pressure_faces: Vec<SweepFace>,
    rows: Vec<FixedContinuityRow>,
    delta: Vec<f64>,
    stage_faces: Vec<usize>,
    before: Vec<f64>,
    /// The state the last accepted step replaced, reused as the next step's iterate.
    spare: Option<State>,
}

/// Set `values` to `len` copies of `value`, reusing its allocation.
#[inline]
fn reset<T: Clone>(values: &mut Vec<T>, len: usize, value: T) {
    values.clear();
    values.resize(len, value);
}

/// [`update_maximum`](crate::dw::update_maximum) over `candidate(i)` for `i` in `0..len`, in
/// order: the serial loop's `(value, cell)` at any thread count. `candidate` returns `None`
/// for an index the loop skips.
fn ordered_maximum(
    workers: Option<&ThreadPool>,
    len: usize,
    candidate: impl Fn(usize) -> Option<(f64, usize)> + Sync + Send,
) -> (f64, i32) {
    crate::par::ordered_scan(
        workers,
        crate::par::Cost::Light,
        len,
        |range| {
            let mut pick = MaxPick::NONE;
            for i in range {
                if let Some((value, cell)) = candidate(i) {
                    pick.offer(value, cell);
                }
            }
            pick
        },
        MaxPick::join,
    )
    .result()
}

pub struct SweElm<'a> {
    area: &'a FlowArea,
    boundaries: PrescribedBoundaries<'a>,
    state: State,
    carry_velocity: Vec<f64>,
    reported_velocity: Vec<f64>,
    output_discharge: Vec<f64>,
    outer_reference_stage: Vec<f64>,
    /// Accepted section areas, retained only for reference and region output.
    output_sections: Option<Vec<f64>>,
    /// Accepted face section stages and friction inputs (see [`SweepFace`]), retained only for
    /// the additional face outputs.
    output_face_stage: Option<Vec<f64>>,
    output_friction: Option<Vec<[f64; 3]>>,
    /// Section elevations for just the faces crossed by reference lines.
    reference_stages: std::collections::BTreeMap<usize, f64>,
    gravity: f64,
    /// Coriolis parameter `2 Omega sin(latitude)`, 1/s; zero when the plan switches it off.
    coriolis: f64,
    /// SWE-LIA: the momentum step starts from the face's own velocity, without advection.
    local_inertia: bool,
    /// Uniform wind forcing of the plan, if any ([`crate::wind`]).
    wind: Option<crate::wind::Wind>,
    /// Per-face Manning's n multiplier of the step (`sqrt` of a 2D bridge's drag factor, so
    /// the friction term scales by the factor); empty when no face carries one.
    roughness_factor: Vec<f64>,
    inverse_distance: Vec<f64>,
    node_fit: NodeVelocityFit,
    terminal_fit: TerminalVelocityFit,
    full_rows: Vec<usize>,
    full_pressure: ActivePressure,
    full_solver: Box<dyn LinearSolver>,
    partial_solver: Box<dyn LinearSolver>,
    workers: Option<Arc<ThreadPool>>,
    /// Every face in order (the face list of a full-grid sweep).
    all_faces: Vec<usize>,
    /// Faces with a ghost cell, in face order: (face, physical cell, ghost cell, face invert).
    ghosts: Vec<(usize, usize, usize, f64)>,
    /// A dry imposed-flow face's ghost cell is floored at the face invert, as a normal-depth
    /// face's is ([`set_ghost_stages`]). On only for a plan with opted-in 2D bridges.
    floor_flow_ghosts: bool,
    /// Interior faces read through the crest tables of an open same-mesh breach instead of the
    /// area's own ([`Self::set_cut_faces`]); empty without one.
    cut_faces: Vec<CutFace>,
    /// Crest faces carry their velocity through the wetted crest area alone.
    crest_wetted_area: bool,
    scratch: StepScratch,
    /// Exact per-cell memo of `storage` (perf/2d-analysis): the last stage bits and result,
    /// one slot for prior-stage calls and one for iterate-stage calls.
    prior_storage_memo: Vec<StorageMemo>,
    iterate_storage_memo: Vec<StorageMemo>,
    /// The VRAM-resident session that runs every step once enabled ([`Self::enable_device`]).
    #[cfg(feature = "gpu-amg")]
    device: Option<vram::Device>,
}

/// Stage bits and the `storage` result for that stage. The initial key is a NaN pattern,
/// for which `storage` returns the initial (0, 0) anyway.
type StorageMemo = (u64, f64, f64);

const EMPTY_STORAGE_MEMO: StorageMemo = (u64::MAX, 0.0, 0.0);

/// `storage` through the cell's own memo entry.
#[inline]
fn memo_entry(entry: &mut StorageMemo, area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
    if entry.0 == stage.to_bits() {
        return (entry.1, entry.2);
    }
    let (volume, derivative) = storage(area, cell, stage);
    *entry = (stage.to_bits(), volume, derivative);
    (volume, derivative)
}

impl<'a> SweElm<'a> {
    pub fn new(
        h5: &H5,
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
        full_solver: Box<dyn LinearSolver>,
        partial_solver: Box<dyn LinearSolver>,
    ) -> Result<Self, String> {
        Self::new_from(h5, area, lines, full_solver, partial_solver, None, false)
    }

    /// [`Self::new`] from a given starting state: the physical cells' water surface and every
    /// face's normal velocity (a `Prior WS` startup). The ghost cells and boundaries are set
    /// from the stage as at a computed start. `floor_flow_ghosts` floors a dry imposed-flow
    /// face's ghost cell at the face invert ([`set_ghost_stages`]).
    pub(crate) fn new_from(
        h5: &H5,
        area: &'a FlowArea,
        lines: &'a [BoundaryLine],
        mut full_solver: Box<dyn LinearSolver>,
        partial_solver: Box<dyn LinearSolver>,
        start: Option<(Vec<f64>, Vec<f64>)>,
        floor_flow_ghosts: bool,
    ) -> Result<Self, String> {
        let parameters = h5.attrs("Plan Data/Plan Parameters")?;
        let gravity = parameters
            .get("Gravity")
            .and_then(Value::as_f64)
            .map(|value| value as f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or("SWE-ELM requires positive plan gravity")?;
        let coriolis = match super::coriolis_setting(&parameters) {
            super::CoriolisSetting::Off => 0.0,
            super::CoriolisSetting::On { latitude } => super::coriolis_parameter(latitude),
            super::CoriolisSetting::Unusable(why) => {
                return Err(format!("SWE-ELM Coriolis: {why}"));
            }
        };
        let mesh = &area.mesh;
        let full_rows: Vec<_> = (0..mesh.physical_cell_count).collect();
        let full_pressure = ActivePressure::new(mesh, &full_rows).map_err(|e| e.to_string())?;
        full_solver
            .analyze(full_pressure.pattern())
            .map_err(|e| e.to_string())?;

        let terminal_fit = TerminalVelocityFit::read(h5, area)?;
        let (mut stage, velocity) = match start {
            Some((stage, velocity)) => {
                if stage.len() != mesh.physical_cell_count || velocity.len() != mesh.faces.len() {
                    return Err("SWE-ELM starting state disagrees with the mesh".into());
                }
                (stage, velocity)
            }
            None => (initial_stage(mesh, lines), vec![0.0; mesh.faces.len()]),
        };
        stage.resize(mesh.cells.len(), 0.0);
        let ghosts: Vec<_> = (0..mesh.faces.len())
            .filter_map(|face| {
                let (cell, sign) = mesh.boundary_cell(face)?;
                let geometry = &mesh.faces[face];
                let ghost = geometry.cells[usize::from(sign > 0)];
                Some((face, cell, ghost, f64::from(geometry.minimum_elevation)))
            })
            .collect();
        let mut boundaries = PrescribedBoundaries::new_with_state(area, lines, &stage)?;
        let initial = boundaries.update_with_state(0.0, None, &stage, &[])?;
        set_ghost_stages(&ghosts, &mut stage, mesh, initial, true, floor_flow_ghosts);
        let state = State {
            stage,
            normal_velocity: velocity.clone(),
            terminal: terminal_fit.empty_fields(),
        };
        Ok(Self {
            area,
            boundaries,
            state,
            carry_velocity: velocity.clone(),
            reported_velocity: velocity,
            output_discharge: vec![0.0; mesh.faces.len()],
            outer_reference_stage: Vec::new(),
            output_sections: None,
            output_face_stage: None,
            output_friction: None,
            reference_stages: Default::default(),
            gravity: f64::from(gravity),
            coriolis,
            local_inertia: super::local_inertia(&parameters),
            wind: crate::wind::Wind::read(h5)?,
            roughness_factor: Vec::new(),
            inverse_distance: projected_inverse_distances(mesh)?,
            node_fit: NodeVelocityFit::read(h5, area)?,
            terminal_fit,
            full_rows,
            full_pressure,
            full_solver,
            partial_solver,
            workers: None,
            all_faces: (0..mesh.faces.len()).collect(),
            ghosts,
            floor_flow_ghosts,
            cut_faces: Vec::new(),
            crest_wetted_area: false,
            scratch: StepScratch::default(),
            prior_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            iterate_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            #[cfg(feature = "gpu-amg")]
            device: None,
        })
    }

    /// Worker pool for the face, node and cell loops. Results do not depend on it.
    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.workers = workers;
    }

    /// Read these interior faces through the crest tables an open same-mesh breach cut, as the
    /// diffusion-wave forcing does: the face invert is the cut's first knot and the section comes
    /// from the cut table (`same_mesh_breach`). The next step reads them.
    pub(crate) fn set_cut_faces(&mut self, faces: Vec<CutFace>) {
        self.cut_faces = faces;
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// Set the Manning's n multipliers of the next steps: every face listed takes its factor,
    /// every other face 1. An empty list clears them.
    pub(crate) fn set_roughness_factors(&mut self, factors: &[(usize, f64)]) {
        if factors.is_empty() {
            self.roughness_factor.clear();
            return;
        }
        let faces = self.area.mesh.faces.len();
        self.roughness_factor.clear();
        self.roughness_factor.resize(faces, 1.0);
        for &(face, factor) in factors {
            self.roughness_factor[face] = factor;
        }
    }

    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn checkpoint(&self) -> StepCheckpoint<'a> {
        StepCheckpoint {
            state: self.state.clone(),
            boundaries: self.boundaries.clone(),
            carry_velocity: self.carry_velocity.clone(),
            reported_velocity: self.reported_velocity.clone(),
            output_discharge: self.output_discharge.clone(),
            outer_reference_stage: self.outer_reference_stage.clone(),
        }
    }

    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn restore(&mut self, checkpoint: &StepCheckpoint<'a>) {
        self.state.clone_from(&checkpoint.state);
        self.boundaries.clone_from(&checkpoint.boundaries);
        self.carry_velocity.clone_from(&checkpoint.carry_velocity);
        self.reported_velocity
            .clone_from(&checkpoint.reported_velocity);
        self.output_discharge
            .clone_from(&checkpoint.output_discharge);
        self.outer_reference_stage
            .clone_from(&checkpoint.outer_reference_stage);
    }

    pub(crate) fn output_velocity(&self) -> &[f64] {
        &self.reported_velocity
    }

    /// Inverse of each face's projected cell-center distance, 1/ft: the representative length
    /// of the face Courant number under Courant stepping.
    pub(crate) fn courant_inverse_distance(&self) -> &[f64] {
        &self.inverse_distance
    }

    pub(super) fn record_connection_velocities(&mut self, connection: &ConnectionStep) {
        self.record_connection_group(&connection.wetted_gates, false);
        let face_section = !self.crest_wetted_area;
        self.record_connection_group(&connection.wetted_crests, face_section);
    }

    /// Carry crest face velocities through the wetted crest area alone
    /// ([`super::CREST_WETTED_AREA_ENV`]).
    pub(crate) fn set_crest_wetted_area(&mut self, on: bool) {
        self.crest_wetted_area = on;
    }

    #[cfg(any(feature = "faer", feature = "mkl-link"))]
    pub(crate) fn record_lateral_velocities(&mut self, wetted_areas: &[(usize, f32)]) {
        // Lateral momentum uses the hydraulic area of the wetted crest pieces.
        self.record_connection_group(wetted_areas, false);
    }

    fn record_connection_group(
        &mut self,
        wetted_areas: &[(usize, f32)],
        include_face_section: bool,
    ) {
        // The minimum energy is shared by the faces visited in this connection.
        let mut minimum_energy = 3.4e38_f32;
        for &(index, wetted_area) in wetted_areas {
            let discharge = self.output_discharge[index] as f32;
            if discharge == 0.0 {
                continue;
            }
            let mut area = wetted_area;
            if include_face_section {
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
            #[cfg(feature = "gpu-amg")]
            if let Some(device) = &mut self.device {
                device.queue_carry(index, f64::from(velocity));
            }
        }
    }

    /// Keep the section stage each of these interior faces takes in the last accepted sweep
    /// ([`Self::reference_stage`]), starting from the current state. Unlike
    /// [`Self::track_sections`] it keeps no face sections, so the VRAM-resident engine carries it.
    pub(super) fn track_reference_stages(&mut self, faces: impl Iterator<Item = usize>) {
        for face in faces {
            let geometry = &self.area.mesh.faces[face];
            let elevation = crate::forcing::swe_interior_face_stage(
                geometry.cells.map(|cell| self.state.stage[cell]),
                geometry
                    .cells
                    .map(|cell| f64::from(self.area.mesh.cells[cell].minimum_elevation)),
                f64::from(geometry.minimum_elevation),
            );
            self.reference_stages.insert(face, elevation);
        }
    }

    pub(super) fn track_sections(&mut self, faces: impl Iterator<Item = usize>) {
        self.track_reference_stages(faces);
        self.output_sections = Some(vec![0.0; self.area.mesh.faces.len()]);
    }

    /// Keep the accepted face discharge, section stage and friction inputs of every face for the
    /// additional face outputs. The hydraulics do not depend on it.
    pub(crate) fn track_face_outputs(&mut self) {
        let faces = self.area.mesh.faces.len();
        if self.output_sections.is_none() {
            self.output_sections = Some(vec![0.0; faces]);
        }
        self.output_face_stage = Some(vec![0.0; faces]);
        self.output_friction = Some(vec![[0.0; 3]; faces]);
    }

    /// The accepted face section stages (ft), when [`Self::track_face_outputs`] is on.
    pub(crate) fn output_face_stage(&self) -> Option<&[f64]> {
        self.output_face_stage.as_deref()
    }

    /// `Face Shear Stress` of every face, lb/ft², from the friction inputs of the accepted
    /// sweep and the reported face velocity; `None` unless [`Self::track_face_outputs`] is on.
    /// `section` replaces a face's hydraulic radius and roughness where it returns them.
    pub(crate) fn output_shear_stress(
        &self,
        section: impl Fn(usize) -> Option<(f64, f64)>,
    ) -> Option<Vec<f32>> {
        let friction = self.output_friction.as_ref()?;
        let gravity = self.gravity as f32;
        Some(
            friction
                .iter()
                .zip(&self.reported_velocity)
                .enumerate()
                .map(|(face, (&[radius, roughness, speed], &velocity))| {
                    let (radius, roughness) = section(face).unwrap_or((radius, roughness));
                    if roughness <= 0.0 {
                        return 0.0;
                    }
                    let conveyance = crate::native_pow::pow(radius, 2.0 / 3.0) / roughness;
                    crate::additional_outputs::face_shear(
                        gravity, radius, conveyance, speed, velocity,
                    )
                })
                .collect(),
        )
    }

    pub(crate) fn reference_stage(&self, face: usize) -> f64 {
        self.reference_stages[&face]
    }

    pub(crate) fn output_sections(&self) -> &[f64] {
        self.output_sections
            .as_deref()
            .expect("section tracking enabled")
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
        self.advance(sample_seconds, warmup_ramp, controls, &[], None, &[])
    }

    /// Advance with one integrated rainfall volume (ft³) per physical cell.
    pub(super) fn step_with_rain(
        &mut self,
        sample_seconds: f64,
        controls: StepControls,
        rain_volume: &[f64],
    ) -> Result<StepOutcome, String> {
        if rain_volume.len() != self.area.mesh.physical_cell_count
            || rain_volume.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid SWE-ELM cell rainfall volume".into());
        }
        if rain_volume.iter().all(|&v| v == 0.0) {
            return self.step(sample_seconds, None, controls);
        }
        self.advance(sample_seconds, None, controls, &[], None, rain_volume)
    }

    pub(crate) fn step_coupled(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        connection_flows: &[(usize, f64)],
        perimeter_faces: &[usize],
    ) -> Result<StepOutcome, String> {
        self.advance(
            sample_seconds,
            warmup_ramp,
            controls,
            connection_flows,
            Some(perimeter_faces),
            &[],
        )
    }

    fn advance(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        connection_flows: &[(usize, f64)],
        connection_faces: Option<&[usize]>,
        rain_volume: &[f64],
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
        #[cfg(feature = "gpu-amg")]
        if self.device.is_some() {
            return self.advance_device(
                sample_seconds,
                warmup_ramp,
                controls,
                connection_flows,
                connection_faces,
                rain_volume,
            );
        }
        let _p = crate::prof::phase("swe.step");
        let p_setup = crate::prof::phase("swe.setup");
        let mesh = &self.area.mesh;
        let face_count = mesh.faces.len();
        let pool = self.workers.clone();
        let workers = pool.as_deref();
        let (heavy, light) = (crate::par::Cost::Heavy, crate::par::Cost::Light);
        // The step's working arrays live across steps; each is reset here to the value a fresh
        // allocation had, so a step reads the same numbers as with new arrays.
        let mut scratch = std::mem::take(&mut self.scratch);
        let StepScratch {
            prescribed,
            frozen_discharge,
            area,
            nodes,
            known,
            weights,
            structure_face,
            face_stage,
            friction,
            pressure_faces,
            rows,
            delta,
            stage_faces,
            before,
            spare,
        } = &mut scratch;
        let mut pending_boundaries = self.boundaries.clone();
        let boundary = pending_boundaries.update_with_state(
            sample_seconds,
            warmup_ramp,
            &self.state.stage,
            connection_flows,
        )?;
        prescribed.clear();
        prescribed.resize(face_count, None);
        for &face in boundary.iter() {
            prescribed[face.index] = Some(face);
        }

        let previous = &self.state;
        // SWE-LIA never reads a node sector (no characteristic trace).
        let with_nodes = !self.local_inertia;
        let mut iterate = match spare.take() {
            Some(mut state) => {
                state.copy_stage_and_terminal(previous, with_nodes);
                state
            }
            None => previous.clone(),
        };
        iterate.normal_velocity.clone_from(&self.carry_velocity);
        set_ghost_stages(
            &self.ghosts,
            &mut iterate.stage,
            mesh,
            boundary,
            true,
            self.floor_flow_ghosts,
        );
        // A rainfall source can wet cells outside the prior wet grid and halo, so a step that
        // supplies rain opens on the full grid. Later sweeps select from it as a dry step does.
        // Every other step, standalone or coupled, opens on the previous-stage selection as
        // native does, including the first step of a nearly dry mesh: the omitted cells are dry
        // beyond the five-layer halo, so their faces carry no transport and keep their carried
        // velocity (zero on the first step).
        let mut grid = if rain_volume.is_empty() {
            PartialGrid::from_previous_stage(
                mesh,
                &previous.stage,
                boundary
                    .iter()
                    .map(|face| face.index)
                    .chain(connection_faces.into_iter().flatten().copied()),
            )?
        } else {
            None
        };
        let mut partial_pressure = grid
            .as_ref()
            .map(|grid| ActivePressure::new(mesh, &grid.cells))
            .transpose()
            .map_err(|e| e.to_string())?;
        if let Some(pressure) = &partial_pressure {
            self.partial_solver
                .analyze(pressure.pattern())
                .map_err(|e| e.to_string())?;
        }
        // An opening selection covers the previous wet cells and their halo.
        // Omitted dry faces carry zero transport on the first sweep.
        reset(frozen_discharge, face_count, 0.0);
        reset(area, face_count, 0.0);
        reset(
            nodes,
            if with_nodes {
                mesh.face_points.len()
            } else {
                0
            },
            [0.0; 2],
        );
        reset(known, face_count, 0.0);
        reset(weights, face_count, 0.0);
        let track_faces = self.output_face_stage.is_some();
        reset(face_stage, if track_faces { face_count } else { 0 }, 0.0);
        reset(friction, if track_faces { face_count } else { 0 }, [0.0; 3]);
        stage_faces.clear();
        let seconds = controls.seconds;
        // Kinematic wind stress at the end of this step (ft²/s²); the initial-condition warm-up
        // takes none.
        let wind = self
            .wind
            .as_ref()
            .filter(|_| warmup_ramp.is_none())
            .map(|w| w.kinematic_stress(sample_seconds));
        let gravity_step = self.gravity * seconds;
        let pressure_scale = self.gravity * (seconds * seconds);
        let mut pressure_solves = 0;
        reset(structure_face, face_count, false);
        for &face in connection_faces.into_iter().flatten() {
            structure_face[face] = true;
        }

        drop(p_setup);
        for sweep in 1..=controls.maximum_sweeps {
            let p_nodes = crate::prof::phase("swe.node_fit");
            let requested = grid.as_ref();
            let faces = requested.map_or(self.all_faces.as_slice(), |grid| &grid.faces);
            let cells = requested.map_or(self.full_rows.as_slice(), |grid| &grid.cells);
            // Normal-depth reporting refreshes the boundary section on every sweep.
            for face in boundary.iter_mut() {
                if let Some(slope) = face.normal_depth_slope {
                    let invert = f64::from(mesh.faces[face.index].minimum_elevation);
                    let old_ghost = previous.stage[face.cell].max(invert);
                    let stage = if sweep == 1 {
                        old_ghost
                    } else {
                        0.5 * old_ghost + 0.5 * iterate.stage[face.cell]
                    };
                    face.update_normal_depth(self.area, stage, slope);
                    prescribed[face.index] = Some(*face);
                }
            }
            // Only the characteristic trace reads the node velocities. The trace velocity of a
            // face is formed where a node stencil reads it, with the same arithmetic.
            if !self.local_inertia {
                let (carry, current) = (&self.carry_velocity, &iterate.normal_velocity);
                self.node_fit.refresh_with(
                    workers,
                    |face| 0.5 * carry[face] + 0.5 * current[face],
                    nodes,
                    requested.map(|grid| grid.nodes.as_slice()),
                )?;
            }

            drop(p_nodes);
            let p_faces = crate::prof::phase("swe.faces");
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
                        .map(|cell| 0.5 * previous.stage[cell] + 0.5 * iterate.stage[cell]);
                    let stage = left.max(right);
                    let (section, radius) = table_section(self.area, face, stage);
                    (stage, section, radius)
                } else if let Some(face) = prescribed[face] {
                    (face.elevation, face.section, face.radius)
                } else if let Some((cell, _)) = mesh.boundary_cell(face) {
                    let stage = 0.5 * previous.stage[cell] + 0.5 * iterate.stage[cell];
                    let (section, radius) = table_section(self.area, face, stage);
                    (stage, section, radius)
                } else {
                    let old = geom.cells.map(|c| previous.stage[c]);
                    let new = geom.cells.map(|c| iterate.stage[c]);
                    match self.cut_faces.iter().find(|cut| cut.face == face) {
                        Some(cut) => weighted_face_hydraulics(
                            self.area,
                            face,
                            (cut.invert(), &cut.curve),
                            [old, new],
                            0.5,
                        ),
                        None => interior_face_hydraulics(self.area, face, old, new, 0.5),
                    }
                }
            };
            for (&face, stage) in &mut self.reference_stages {
                *stage = face_section(face).0;
            }
            // Native evaluates every face section on a partial sweep. Faces
            // outside the selection keep their frozen transport, but their
            // current area still decides the terminal tangent and node fits.
            if let Some(grid) = requested {
                crate::par::each_mut(workers, heavy, area, |face, area| {
                    if !grid.face_mask[face] {
                        *area = face_section(face).1.area;
                    }
                });
                if track_faces {
                    for (face, stage) in face_stage.iter_mut().enumerate() {
                        if !grid.face_mask[face] {
                            *stage = face_section(face).0;
                        }
                    }
                }
            }

            // Each face's momentum depends only on the frozen sweep state. Faces are
            // evaluated in parallel and stored in face order; the first error in that
            // order is the one returned.
            let evaluate = |&face: &usize| -> Result<(f64, SweepFace), String> {
                // Ordinary walls carry no momentum.
                let no_advection = mesh.boundary_cell(face).is_some()
                    && prescribed[face].is_none()
                    && !structure_face[face];
                let (section_stage, section, radius) = face_section(face);
                // Native traces the perimeter faces of a structure connection
                // and applies friction to them wherever they are wet, whether
                // or not the structure is passing flow through the face.
                let b = if no_advection {
                    0.0
                } else if self.local_inertia {
                    let start = self.carry_velocity[face];
                    if self.coriolis == 0.0 {
                        start
                    } else {
                        super::coriolis_normal_velocity(
                            self.terminal_fit
                                .local_components(&previous.terminal, face, start),
                            1.0,
                            seconds,
                            self.coriolis,
                        )
                    }
                } else {
                    self.terminal_fit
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
                            let components = self.terminal_fit.departure_components(
                                mesh,
                                &previous.terminal,
                                face,
                                path,
                            );
                            // Coriolis off leaves the departure normal velocity untouched,
                            // signed zeros included.
                            if self.coriolis == 0.0 {
                                components[0]
                            } else {
                                super::coriolis_normal_velocity(
                                    components,
                                    1.0,
                                    seconds,
                                    self.coriolis,
                                )
                            }
                        })
                };
                let (friction_section, friction_radius) = if mesh.legacy_swe
                    && let Some(prescription) = prescribed[face]
                    && !matches!(prescription.prescription, Prescription::Connection(_))
                {
                    let cell = prescription.cell;
                    let cell_stage = 0.5 * previous.stage[cell] + 0.5 * iterate.stage[cell];
                    let stage = if matches!(prescription.prescription, Prescription::Stage) {
                        let face_invert = f64::from(mesh.faces[face].minimum_elevation);
                        let cell_invert = f64::from(mesh.cells[cell].minimum_elevation);
                        let cell_top = self
                            .area
                            .tables
                            .cell_volume
                            .curve(cell)
                            .last()
                            .map_or(cell_invert, |row| f64::from(row[0]));
                        legacy_boundary_face_stage(
                            cell_stage,
                            prescription.elevation,
                            cell_invert,
                            face_invert,
                            cell_top,
                            prescription.outward_sign > 0,
                        )
                    } else {
                        cell_stage
                    };
                    table_section(self.area, face, stage)
                } else {
                    (section, radius)
                };
                let mut friction = [0.0; 3];
                let gamma = if !no_advection && friction_radius > MINIMUM_RADIUS {
                    let power = crate::native_pow::pow(friction_radius, 4.0 / 3.0);
                    let speed = if sweep == 1 {
                        previous.terminal.initial_friction_speed(face)
                    } else {
                        previous.terminal.friction_speed(&iterate.terminal, face)
                    };
                    // A 2D bridge face takes the effective roughness n sqrt(lambda).
                    let roughness = match self.roughness_factor.get(face) {
                        Some(&factor) if factor != 1.0 => friction_section.manning_n * factor,
                        _ => friction_section.manning_n,
                    };
                    friction = [friction_radius, roughness, speed];
                    manning_gamma(power, roughness, speed, gravity_step)
                } else {
                    0.0
                };
                // Wind adds its stress over the step to the departure velocity, spread over the
                // face section's area over its wetted perimeter, or over the face length on a
                // face with a boundary condition.
                let b = match wind {
                    Some(stress) if !no_advection => {
                        let normal = mesh.swe_normal(&mesh.faces[face]);
                        let width = if prescribed[face].is_some() {
                            f64::from(mesh.faces[face].length)
                        } else {
                            section.perimeter
                        };
                        let depth = section.area / width;
                        b + crate::wind::face_acceleration(stress, normal, depth, seconds)
                    }
                    _ => b,
                };
                let momentum = FrozenFaceMomentum {
                    b,
                    inverse_distance: self.inverse_distance[face],
                    gamma,
                };
                Ok((
                    section.area,
                    SweepFace {
                        area: section.area,
                        momentum,
                        stage: section_stage,
                        friction,
                    },
                ))
            };
            // The selected faces are distinct (ascending), so each task writes its own face's
            // entries; the first error in face order is the one returned.
            reset(pressure_faces, faces.len(), SweepFace::EMPTY);
            let failure = std::sync::Mutex::new(None::<(usize, String)>);
            {
                let area_out = crate::par::DisjointSlice::new(area);
                let known_out = crate::par::DisjointSlice::new(known);
                let weights_out = crate::par::DisjointSlice::new(weights);
                let stage_out = crate::par::DisjointSlice::new(face_stage);
                let friction_out = crate::par::DisjointSlice::new(friction);
                crate::par::each_mut(workers, heavy, pressure_faces, |i, slot| {
                    let face = faces[i];
                    match evaluate(&face) {
                        Ok((section_area, sweep_face)) => {
                            // SAFETY: `face` is this task's own face (the faces are distinct).
                            unsafe {
                                *area_out.element(face) = section_area;
                                if track_faces {
                                    *stage_out.element(face) = sweep_face.stage;
                                    *friction_out.element(face) = sweep_face.friction;
                                }
                                *known_out.element(face) =
                                    sweep_face.momentum.known_volume(section_area, seconds);
                                *weights_out.element(face) = sweep_face
                                    .momentum
                                    .pressure_weight(section_area, pressure_scale);
                            }
                            *slot = sweep_face;
                        }
                        Err(error) => {
                            let mut first = failure.lock().expect("face error slot");
                            if first.as_ref().is_none_or(|&(j, _)| i < j) {
                                *first = Some((i, error));
                            }
                        }
                    }
                });
            }
            if let Some((_, error)) = failure.into_inner().expect("face error slot") {
                return Err(error);
            }

            drop(p_faces);
            let p_targets = crate::prof::phase("swe.targets");
            let partial = requested.map(|grid| PartialTransport {
                active_faces: &grid.face_mask,
                frozen_discharge,
                seconds,
            });
            // One row per selected cell: the interior continuity target and the storage at
            // the iterate. Distinct cells own distinct storage-memo entries, so the threaded
            // pass is an element map with the serial loop's memo states and values.
            reset(rows, cells.len(), FixedContinuityRow::ZERO);
            {
                let flow_area = self.area;
                let known = &**known;
                let stages = &iterate.stage;
                let prior_memo = crate::par::DisjointSlice::new(&mut self.prior_storage_memo);
                let iterate_memo = crate::par::DisjointSlice::new(&mut self.iterate_storage_memo);
                crate::par::each_mut(workers, heavy, rows, |i, row| {
                    let cell = cells[i];
                    // SAFETY: the selected cells are distinct (ascending).
                    let (prior, current) =
                        unsafe { (prior_memo.element(cell), iterate_memo.element(cell)) };
                    let prior = memo_entry(prior, flow_area, cell, previous.stage[cell]).0;
                    let target = interior_continuity_target(mesh, cell, prior, known, partial);
                    let stage = stages[cell];
                    let (storage, storage_derivative) = memo_entry(current, flow_area, cell, stage);
                    *row = FixedContinuityRow {
                        stage,
                        storage,
                        storage_derivative,
                        target,
                    };
                });
            }
            stage_faces.clear();
            for &face in boundary.iter() {
                if requested.is_some_and(|grid| !grid.face_mask[face.index]) {
                    continue;
                }
                let row = cells
                    .binary_search(&face.cell)
                    .map_err(|_| "SWE boundary has no active row")?;
                if matches!(face.prescription, Prescription::Stage) {
                    stage_faces.push(face.index);
                }
                let pressure = FaceContinuityFlux {
                    known_volume: known[face.index],
                    pressure_weight: weights[face.index],
                };
                rows[row].target = face.add_to_target(rows[row].target, seconds, pressure);
            }
            if !rain_volume.is_empty() {
                add_rain(
                    rows.iter_mut().map(|row| &mut row.target),
                    cells,
                    rain_volume,
                );
            }

            drop(p_targets);
            let p_prepare = crate::prof::phase("swe.prepare");
            let (pressure, solver) = if requested.is_some() {
                (
                    partial_pressure
                        .as_mut()
                        .expect("selected grid has a pressure pattern"),
                    &mut self.partial_solver,
                )
            } else {
                (&mut self.full_pressure, &mut self.full_solver)
            };
            pressure
                .prepare_native(
                    mesh,
                    weights,
                    stage_faces,
                    requested.map(|grid| grid.face_mask.as_slice()),
                )
                .map_err(|e| e.to_string())?;

            drop(p_prepare);
            before.clone_from(&iterate.stage);
            reset(delta, cells.len(), 0.0);
            let mut residual = (0.0, -1);
            for inner in 0..controls.maximum_sweeps {
                let p_assemble = crate::prof::phase("swe.assemble");
                let (matrix, rhs) = pressure
                    .assemble_prepared(rows)
                    .map_err(|e| e.to_string())?;
                drop(p_assemble);
                let p_residual = crate::prof::phase("swe.residual");
                let row_view = &**rows;
                residual = ordered_maximum(workers, cells.len(), |i| {
                    let (cell, row) = (cells[i], &row_view[i]);
                    let geometry = &mesh.cells[cell];
                    (row.stage > f64::from(geometry.minimum_elevation)).then(|| {
                        let area_floor =
                            MINIMUM_RESIDUAL_AREA_FRACTION * f64::from(geometry.surface_area);
                        let area = row.storage_derivative.max(area_floor);
                        ((rhs[i] / area).abs(), cell)
                    })
                });
                drop(p_residual);
                let residual_above_tolerance = residual.0 >= controls.volume_tolerance;
                if inner > 0 && !residual_above_tolerance {
                    break;
                }
                let p_solve = crate::prof::phase("swe.solve");
                solver
                    .factor_solve(matrix, rhs, delta)
                    .map_err(|e| e.to_string())?;
                drop(p_solve);
                pressure_solves += 1;
                apply_correction(&mut iterate.stage, cells, delta).map_err(|e| e.to_string())?;
                // A sweep always takes its first correction. The residual used for
                // that solve also controls whether to assemble the next correction.
                if !residual_above_tolerance {
                    break;
                }
                let _p = crate::prof::phase("swe.rows");
                let flow_area = self.area;
                let stages = &iterate.stage;
                let memo = crate::par::DisjointSlice::new(&mut self.iterate_storage_memo);
                crate::par::each_mut(workers, light, rows, |i, row| {
                    let cell = cells[i];
                    row.stage = stages[cell];
                    // SAFETY: the selected cells are distinct (ascending).
                    let entry = unsafe { memo.element(cell) };
                    (row.storage, row.storage_derivative) =
                        memo_entry(entry, flow_area, cell, row.stage);
                });
            }
            let p_velocity = crate::prof::phase("swe.velocity");
            set_ghost_stages(
                &self.ghosts,
                &mut iterate.stage,
                mesh,
                boundary,
                false,
                self.floor_flow_ghosts,
            );
            // Each face's velocity reads only the corrected stages: an element map over the
            // distinct selected faces.
            let velocities = crate::par::DisjointSlice::new(&mut iterate.normal_velocity);
            let stages = &iterate.stage;
            let prescribed_view = &**prescribed;
            let faces_view = &**pressure_faces;
            crate::par::for_range(workers, light, faces.len(), |i| {
                let (face, term) = (faces[i], &faces_view[i]);
                let stage = mesh.faces[face].cells.map(|cell| stages[cell]);
                let velocity = match prescribed_view[face].map(|face| face.prescription) {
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
                // SAFETY: `face` is this task's own face (the faces are distinct).
                *unsafe { velocities.element(face) } = velocity;
            });
            drop(p_velocity);
            let p_terminal = crate::prof::phase("swe.terminal_fit");
            self.terminal_fit.refresh_with(
                workers,
                &iterate.normal_velocity,
                area,
                &mut iterate.terminal,
                requested.map(|grid| ActiveTerminalStencils {
                    faces: &grid.faces,
                    nodes: &grid.nodes,
                }),
                with_nodes,
            )?;

            drop(p_terminal);
            let p_accept = crate::prof::phase("swe.correction_accept");
            let (stages, start) = (&iterate.stage, &**before);
            let correction = ordered_maximum(workers, cells.len(), |i| {
                let cell = cells[i];
                (stages[cell] > f64::from(mesh.cells[cell].minimum_elevation))
                    .then(|| ((stages[cell] - start[cell]).abs(), cell))
            });
            let reached_limit = pressure_solves >= controls.maximum_sweeps;
            let converged = correction.0 < controls.stage_tolerance;
            if converged || reached_limit {
                let physical = mesh.physical_cell_count;
                crate::par::each_mut(
                    workers,
                    light,
                    &mut iterate.stage[..physical],
                    |cell, stage| {
                        *stage = stage.max(f64::from(mesh.cells[cell].minimum_elevation));
                    },
                );
                set_ghost_stages(
                    &self.ghosts,
                    &mut iterate.stage,
                    mesh,
                    boundary,
                    true,
                    self.floor_flow_ghosts,
                );
                for &(face, ..) in &self.ghosts {
                    let held = prescribed[face].is_none_or(|face| {
                        matches!(face.prescription, Prescription::Connection(_))
                    });
                    if held {
                        iterate.normal_velocity[face] = 0.0;
                    }
                }
                self.carry_velocity.clone_from(&iterate.normal_velocity);
                if let Some(sections) = &mut self.output_sections {
                    sections.copy_from_slice(area);
                    for (face, &section) in area.iter().enumerate() {
                        self.output_discharge[face] = iterate.normal_velocity[face] * section;
                    }
                }
                if let Some(stages) = &mut self.output_face_stage {
                    stages.copy_from_slice(face_stage);
                }
                if let Some(inputs) = &mut self.output_friction {
                    inputs.copy_from_slice(friction);
                }
                for face in boundary.iter() {
                    let section = match face.prescription {
                        Prescription::NormalDepth(_) => face.section.area,
                        _ => area[face.index],
                    };
                    let discharge = match face.prescription {
                        Prescription::NormalDepth(_) if face.radius <= MINIMUM_RADIUS => 0.0,
                        Prescription::Flow(discharge)
                        | Prescription::NormalDepth(discharge)
                        | Prescription::Connection(discharge) => discharge,
                        Prescription::Stage => iterate.normal_velocity[face.index] * section,
                    };
                    self.output_discharge[face.index] = discharge;
                    if warmup_ramp.is_none()
                        && matches!(
                            face.prescription,
                            Prescription::Stage | Prescription::NormalDepth(_)
                        )
                        && section > 0.0
                    {
                        // Both carry and output divide narrowed discharge by narrowed area.
                        self.carry_velocity[face.index] =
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
                    diagnostic.trimmed_correction =
                        Some((iterate.stage[cell] - before[cell].max(invert)).abs() as f32);
                }
                diagnostic.sampled_status = reached_limit.then_some(-1);
                self.reported_velocity.clone_from(&self.carry_velocity);
                std::mem::swap(before, &mut self.outer_reference_stage);
                *spare = Some(std::mem::replace(&mut self.state, iterate));
                self.boundaries = pending_boundaries;
                self.scratch = scratch;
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
                before,
                &iterate.stage,
                controls.stage_tolerance,
                requested,
            )? {
                for (&i, term) in faces.iter().zip(pressure_faces.iter()) {
                    if !subset.face_mask[i] {
                        let stage = mesh.faces[i].cells.map(|cell| iterate.stage[cell]);
                        frozen_discharge[i] =
                            term.momentum.discharge(stage, gravity_step, term.area);
                    }
                }
                let pressure =
                    ActivePressure::new(mesh, &subset.cells).map_err(|e| e.to_string())?;
                self.partial_solver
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

fn storage(area: &FlowArea, cell: usize, stage: f64) -> (f64, f64) {
    let curve = area.tables.cell_volume.curve(cell);
    let surface = f64::from(area.mesh.cells[cell].surface_area);
    cell_storage(curve, surface, stage)
}

// 6.6 evaluates Manning friction before prescribing the boundary face section.
fn legacy_boundary_face_stage(
    cell_stage: f64,
    ghost_stage: f64,
    cell_invert: f64,
    face_invert: f64,
    cell_top: f64,
    ghost_on_right: bool,
) -> f64 {
    let upper = cell_stage.max(ghost_stage);
    let bed_difference = cell_top - face_invert;
    if cell_stage <= ghost_stage || upper <= face_invert || bed_difference <= 0.0 {
        return upper;
    }
    let depth = upper - cell_invert;
    let transition = bed_difference + bed_difference;
    if depth >= transition {
        return upper;
    }
    let lower = if ghost_on_right {
        ghost_stage - (cell_stage - ghost_stage)
    } else {
        ghost_stage
    };
    let base = face_invert.max(lower);
    let base_depth = base - cell_invert;
    let limited = base + (depth * depth - base_depth * base_depth) / transition;
    if depth > bed_difference {
        (((transition - depth) * limited + (depth - bed_difference) * upper) / bed_difference)
            .min(upper)
    } else {
        limited.min(upper)
    }
}

/// `ghosts` lists the faces with a ghost cell in face order (see [`SweElm::ghosts`]).
///
/// `floor_flow` floors a dry imposed-flow face's ghost cell at the face invert, as a
/// normal-depth face's is: HEC-RAS 7.0.2 writes the invert there on the BaldEagle p05 2D bridges
/// derivative (Upstream Inflow ghost cells 0.8 to 12.3 ft low without it). Off, the ghost takes
/// the boundary cell's stage, which grades closer on Kalamazoo p52 (no bridges; 0.0251 ft
/// against 0.0325 ft floored), so the floor is kept to plans with opted-in 2D bridges.
fn set_ghost_stages(
    ghosts: &[(usize, usize, usize, f64)],
    stage: &mut [f64],
    mesh: &crate::mesh::Mesh,
    boundary: &[PrescribedFace],
    floor_walls: bool,
    floor_flow: bool,
) {
    for &(_, cell, ghost, invert) in ghosts {
        stage[ghost] = if floor_walls {
            stage[cell].max(invert)
        } else {
            stage[cell]
        };
    }
    for face in boundary {
        let ghost = mesh.faces[face.index].cells[usize::from(face.outward_sign > 0)];
        stage[ghost] = match face.prescription {
            Prescription::Flow(_) if !(floor_walls && floor_flow) => stage[face.cell],
            Prescription::NormalDepth(_) | Prescription::Connection(_) if !floor_walls => {
                stage[face.cell]
            }
            Prescription::Flow(_) | Prescription::NormalDepth(_) | Prescription::Connection(_) => {
                stage[face.cell].max(f64::from(mesh.faces[face.index].minimum_elevation))
            }
            Prescription::Stage => face.elevation,
        };
    }
}

/// Add each selected cell's rainfall volume (ft³) to its continuity target. `targets` holds one
/// row per entry of `cells`; `rain_volume` holds one value per physical cell of the mesh.
fn add_rain<'t>(targets: impl Iterator<Item = &'t mut f64>, cells: &[usize], rain_volume: &[f64]) {
    for (target, &cell) in targets.zip(cells) {
        *target += rain_volume[cell];
    }
}

#[cfg(test)]
mod tests {
    use super::{add_rain, legacy_boundary_face_stage};

    /// A raining step's later sweeps solve the selected cells only, so the rain of a row is the
    /// rain of its cell, not of its position.
    #[test]
    fn rain_follows_the_selected_cells() {
        let rain = [1.0, 2.0, 4.0, 8.0];
        let mut partial = [10.0, 20.0];
        add_rain(partial.iter_mut(), &[1, 3], &rain);
        assert_eq!(partial, [12.0, 28.0]);
        let mut full = [0.0; 4];
        add_rain(full.iter_mut(), &[0, 1, 2, 3], &rain);
        assert_eq!(full, rain);
    }

    #[test]
    fn legacy_boundary_stage_keeps_the_upper_stage_outside_the_limiter() {
        // Cell at or below the ghost stage, or dry face: the upper stage.
        assert_eq!(
            legacy_boundary_face_stage(10.0, 11.0, 5.0, 6.0, 7.0, true),
            11.0
        );
        assert_eq!(
            legacy_boundary_face_stage(5.5, 5.2, 5.0, 6.0, 7.0, true),
            5.5
        );
        // No bed difference: the upper stage.
        assert_eq!(
            legacy_boundary_face_stage(10.0, 9.0, 5.0, 7.0, 7.0, true),
            10.0
        );
        // Deep flow beyond the transition depth: the upper stage.
        assert_eq!(
            legacy_boundary_face_stage(20.0, 19.0, 5.0, 6.0, 7.0, true),
            20.0
        );
    }

    #[test]
    fn legacy_boundary_stage_limits_shallow_flow_toward_the_ghost() {
        // Shallow flow above the face invert: limited below the upper stage.
        let right = legacy_boundary_face_stage(6.2, 6.0, 5.0, 5.5, 7.0, true);
        let left = legacy_boundary_face_stage(6.2, 6.0, 5.0, 5.5, 7.0, false);
        assert!((right - (5.8 + 0.8 / 3.0)).abs() < 1e-12, "{right}");
        assert!((left - (6.0 + 0.44 / 3.0)).abs() < 1e-12, "{left}");
        // The right-hand ghost is reflected below the ghost stage before limiting.
        assert!(right < left, "{right} {left}");
    }
}
