//! Structure-free SWE-ELM timestep with time-weighted momentum and transport.

use super::FaceContinuityFlux;
use super::advection::FacePoint;
use super::boundary::{
    BoundaryHistory, PrescribedBoundaries, PrescribedFace, Prescription, sweep_ghost_stage,
};
use super::partial::{PartialGrid, PartialScratch};
use super::pressure::interior_face_hydraulics;
use super::pressure::{
    ActivePressure, FixedContinuityRow, FrozenFaceMomentum, InteriorCellFaces, PartialTransport,
    apply_correction, interior_continuity_target_fast, manning_gamma, projected_inverse_distances,
    weighted_face_hydraulics,
};
use super::terminal::{ActiveTerminalStencils, TerminalVelocities, TerminalVelocityFit};
use super::velocity::NodeVelocityFit;
use super::weir::WeirFaces;
use crate::boundary::{BoundaryLine, initial_stage};
use crate::coupling::ConnectionStep;
use crate::dw::{MaxPick, Transfer, iteration_record};
use crate::forcing::{CutFace, MANNING_ENGLISH_SCALE, swe_interior_face_stage, table_section};
use crate::gate_coupling::FlowTolerance;
use crate::geometry::FlowArea;
use crate::htab::{FaceHydraulics, cell_storage_hinted, face_section, face_section_hinted};
use crate::native_pow::pow32;
use crate::same_mesh_link::SameMeshLink;
use fast_unsteady_bundle::hdf::{H5, Value};
use fast_unsteady_linalg::LinearSolver;
use fast_unsteady_results::twod::AreaIteration;
use rayon::ThreadPool;
use std::sync::Arc;

mod nepin;
#[cfg(feature = "gpu-amg")]
mod vram;
#[cfg(feature = "gpu-amg")]
pub use vram::GpuWarmup;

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
    fn copy_stage_and_terminal(
        &mut self,
        workers: Option<&ThreadPool>,
        other: &Self,
        with_nodes: bool,
    ) {
        copy_slice_par(workers, &mut self.stage, &other.stage);
        self.terminal
            .copy_from_par(workers, &other.terminal, with_nodes);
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

/// Everything an engine's steps so far leave to the next one and to the output of the state they
/// end in, without the plan's forcing. The solvers, the scratch arrays and the storage memos are
/// not in it: under the options `warmup_fork` admits, no result depends on them.
#[derive(Clone)]
pub(super) struct WarmState {
    state: State,
    boundaries: BoundaryHistory,
    carry_velocity: Vec<f64>,
    reported_velocity: Vec<f64>,
    output_discharge: Vec<f64>,
    outer_reference_stage: Vec<f64>,
    output_sections: Option<Vec<f64>>,
    output_face_stage: Option<Vec<f64>>,
    output_friction: Option<Vec<[f64; 3]>>,
    reference_stages: std::collections::BTreeMap<usize, f64>,
}

/// The state a step starts from ([`SweElm::step_start`]).
pub(super) enum StepStart {
    Host(Box<WarmState>),
    #[cfg(feature = "gpu-amg")]
    Device(vram::DeviceStart),
}

impl WarmState {
    /// Every value with its exact bits, for comparison and checksums.
    pub(super) fn encode(&self) -> Vec<u8> {
        let Self {
            state:
                State {
                    stage,
                    normal_velocity,
                    terminal,
                },
            boundaries,
            carry_velocity,
            reported_velocity,
            output_discharge,
            outer_reference_stage,
            output_sections,
            output_face_stage,
            output_friction,
            reference_stages,
        } = self;
        let mut out = crate::checkpoint::Writer::default();
        for values in [
            stage,
            normal_velocity,
            carry_velocity,
            reported_velocity,
            output_discharge,
            outer_reference_stage,
        ] {
            out.f64s(values);
        }
        terminal.encode(&mut out);
        boundaries.encode(&mut out);
        let friction = output_friction.as_ref().map(|f| f.as_flattened());
        for tracked in [
            output_sections.as_deref(),
            output_face_stage.as_deref(),
            friction,
        ] {
            out.u64(u64::from(tracked.is_some()));
            out.f64s(tracked.unwrap_or_default());
        }
        out.u64(reference_stages.len() as u64);
        for (&face, &stage) in reference_stages {
            out.u64(face as u64);
            out.f64(stage);
        }
        out.0
    }
}

#[derive(Clone, Copy)]
struct SweepFace {
    area: f64,
    momentum: FrozenFaceMomentum,
    /// The momentum's B term without the old stage gradient, in ft/s
    /// ([`Self::whole_gradient_velocity`]).
    departure: f64,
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
        departure: 0.0,
        stage: 0.0,
        friction: [0.0; 3],
    };

    /// The velocity used for the terminal field with theta below one.
    ///
    /// The stages are solved with the theta mean of the old and new gradients, but HEC-RAS 7.0.2
    /// carries the velocity of the whole new gradient and no old one. Chippewa_2D p02 at theta
    /// 0.6 and 30 s steps: the native run grows an alternating stage error 1.77-fold a step,
    /// which this velocity reproduces. A stage boundary also uses this velocity for
    /// the fit, then takes the continuity mean for its reported flux and its carry.
    fn whole_gradient_velocity(&self, stage: [f64; 2], gravity_step: f64) -> f64 {
        FrozenFaceMomentum {
            b: self.departure,
            ..self.momentum
        }
        .velocity(stage, gravity_step)
    }
}

/// The working arrays of one step, kept between steps so a step allocates nothing for them.
/// [`SweElm::advance`] resets every array to the value a fresh one had before reading it.
#[derive(Default)]
struct StepScratch {
    /// Per face, index into the step's `boundary` slice, or `u32::MAX` when not prescribed.
    /// Avoids storing a ~104-byte `Option<PrescribedFace>` per face.
    prescribed_idx: Vec<u32>,
    touched_prescribed: Vec<usize>,
    frozen_discharge: Vec<f64>,
    dirty_frozen: Vec<usize>,
    dirty_frozen_all: bool,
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
    oscillation: Vec<nepin::History>,
    dirty_unselected: Vec<usize>,
    partial: PartialScratch,
    row_for_cell: Vec<u32>,
    /// The state the last accepted step replaced, reused as the next step's iterate.
    spare: Option<State>,
}

/// Set `values` to `len` copies of `value`, reusing its allocation.
#[inline]
/// The gravity HEC-RAS 7.0.2 solves the momentum equation with, ft/s^2, from the plan's
/// `Gravity` attribute.
///
/// The interface writes 32.17405 as the `Gravity` of every plan, an SI plan included, and the
/// solver computes an SI plan in feet ([`fast_unsteady_bundle::units`]). It converts the
/// attribute of an SI plan from metres to feet all the same, so the momentum equation of an SI
/// plan runs with 32.17405 x 3.28084 = 105.558 ft/s^2, which is 32.174 m/s^2 (native defect
/// ND-3, docs/native-defects.md). Three SI plans against HEC-RAS 7.0.2 show it: the water
/// surface of a 16.5 m flume differs from native by 0.0368 m with 32.174 ft/s^2 and by
/// 0.00023 m with 105.558 ft/s^2, with a sharp minimum at that value (docs/si-units.md). The
/// diffusion wave has no gravity term and is not affected.
fn native_gravity(plan: f32, si_plan: bool) -> f32 {
    if si_plan {
        fast_unsteady_bundle::units::Quantity::Length.to_us_f32(plan)
    } else {
        plan
    }
}

fn reset<T: Clone>(values: &mut Vec<T>, len: usize, value: T) {
    values.clear();
    values.resize(len, value);
}

/// Ensure `values.len() == len` without zeroing elements that will be overwritten before read.
#[inline]
fn ensure_len<T: Clone>(values: &mut Vec<T>, len: usize, fill: T) {
    if values.len() != len {
        values.resize(len, fill);
    }
}

/// Copy `src` into `dst`, parallelized on `workers` when `dst.len() == src.len()`.
#[inline]
fn copy_slice_par<T: Copy + Send + Sync>(
    workers: Option<&ThreadPool>,
    dst: &mut Vec<T>,
    src: &[T],
) {
    if dst.len() == src.len()
        && crate::par::pool_for(workers, src.len(), crate::par::Cost::Memory).is_some()
    {
        let out = crate::par::DisjointSlice::new(dst);
        crate::par::for_chunks(workers, crate::par::Cost::Memory, src.len(), |range| {
            // SAFETY: disjoint chunk ranges inside `0..src.len()`.
            unsafe { out.range_mut(range.clone()) }.copy_from_slice(&src[range]);
        });
    } else {
        dst.clone_from_slice_or_resize(src);
    }
}

trait CloneFromSliceOrResize<T> {
    fn clone_from_slice_or_resize(&mut self, src: &[T]);
}

impl<T: Copy> CloneFromSliceOrResize<T> for Vec<T> {
    #[inline]
    fn clone_from_slice_or_resize(&mut self, src: &[T]) {
        if self.len() == src.len() {
            self.copy_from_slice(src);
        } else {
            self.clear();
            self.extend_from_slice(src);
        }
    }
}

/// Fill `values` to `len` copies of `value`, parallelized on `workers` when already sized.
#[inline]
fn fill_par<T: Copy + Send + Sync>(
    workers: Option<&ThreadPool>,
    values: &mut Vec<T>,
    len: usize,
    value: T,
) {
    if values.len() == len && crate::par::pool_for(workers, len, crate::par::Cost::Memory).is_some()
    {
        let out = crate::par::DisjointSlice::new(values);
        crate::par::for_chunks(workers, crate::par::Cost::Memory, len, |range| {
            // SAFETY: disjoint chunk ranges inside `0..len`.
            unsafe { out.range_mut(range) }.fill(value);
        });
    } else {
        values.clear();
        values.resize(len, value);
    }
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
    /// Stage-line velocity used for transport, saved until after the terminal fit.
    /// Keep a face's last value when a later sweep no longer selects it.
    stage_mean: std::collections::BTreeMap<usize, f64>,
    outer_reference_stage: Vec<f64>,
    /// Accepted section areas, retained only for reference and region output.
    output_sections: Option<Vec<f64>>,
    /// Accepted face section stages and friction inputs (see [`SweepFace`]), retained only for
    /// the additional face outputs.
    output_face_stage: Option<Vec<f64>>,
    output_friction: Option<Vec<[f64; 3]>>,
    /// Section elevations for just the faces crossed by reference lines.
    reference_stages: std::collections::BTreeMap<usize, f64>,
    /// Gravity of the momentum equation, ft/s^2 ([`native_gravity`]).
    gravity: f64,
    /// The plan's `Gravity` attribute as written, ft/s^2.
    plan_gravity: f64,
    /// Coriolis parameter `2 Omega sin(latitude)`, 1/s; zero when the plan switches it off.
    coriolis: f64,
    /// SWE-LIA: the momentum step starts from the face's own velocity, without advection.
    local_inertia: bool,
    pub(super) nepin_face: bool,
    pub(crate) theta: f64,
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
    /// The faces a same-mesh weir equation prescribes, if any ([`Self::set_weirs`]).
    weirs: Option<WeirFaces>,
    /// Crest faces carry their velocity through the wetted crest area alone.
    crest_wetted_area: bool,
    scratch: StepScratch,
    /// Exact per-cell memo of `storage` (perf/2d-analysis): the last stage bits, table bracket
    /// hint, and result, one slot for prior-stage calls and one for iterate-stage calls.
    prior_storage_memo: Vec<StorageMemo>,
    iterate_storage_memo: Vec<StorageMemo>,
    /// Compact 32-byte per-face geometry metadata precomputed once for `swe.faces` and
    /// `swe.velocity` (eliminates random `mesh.cells` and `mesh.boundary_cell` reads).
    face_meta: Vec<SweFaceMeta>,
    /// Non-atomic per-face section memo owned exclusively by this `SweElm` instance
    /// (accessed disjointly by face ID during parallel sweeps, zero atomics or fences).
    swe_face_memo: Vec<SweFaceMemo>,
    /// Compact per-cell minimum elevation and surface area (avoids touching 40-byte `mesh.cells`
    /// in `swe.targets`, `swe.rows`, `swe.residual`, and `swe.correction_accept`).
    cell_min_elev: Vec<f32>,
    cell_surface_area: Vec<f32>,
    /// Precomputed per-cell interior face CSR for `swe.targets` and `swe.prepare`.
    interior_cell_faces: InteriorCellFaces,
    /// The VRAM-resident session that runs every step once enabled ([`Self::enable_device`]).
    #[cfg(feature = "gpu-amg")]
    device: Option<vram::Device>,
}

/// Compact 32-byte per-face metadata for SWE-ELM face hydraulics and velocity updates.
#[derive(Clone, Copy)]
struct SweFaceMeta {
    cells: [u32; 2],
    inverts: [f32; 2],
    face_invert: f32,
    length: f32,
    dry_elev: f32,
    dry_manning_n: f32,
    /// 1 if `mesh.boundary_cell(face).is_none()`, else 0.
    is_interior: u8,
    /// 1 if the face curve has first row area == +0.0 and perimeter == +0.0.
    dry_is_zero: u8,
}

/// Non-atomic per-face memo of `face_section_hinted` and `pow(radius, 4/3)` owned by `SweElm`.
#[derive(Clone, Copy)]
struct SweFaceMemo {
    bits: u64,
    bracket: u32,
    area: f64,
    perimeter: f64,
    manning_n: f64,
    radius: f64,
    /// Cached `pow(radius, 4.0 / 3.0)` for `self.radius`, or `f64::NAN` when uncomputed.
    radius_pow: f64,
}

const EMPTY_FACE_MEMO: SweFaceMemo = SweFaceMemo {
    bits: u64::MAX,
    bracket: 0,
    area: 0.0,
    perimeter: 0.0,
    manning_n: 0.0,
    radius: 0.0,
    radius_pow: f64::NAN,
};

impl SweFaceMemo {
    #[inline]
    fn friction_power(&mut self, radius: f64, reuse: bool) -> f64 {
        // A breach cut reads its own evolving crest curve without updating the
        // ordinary table memo. Never borrow or overwrite that table's power
        // when the cut supplies a different hydraulic radius.
        let cache = reuse && self.bits != u64::MAX && self.radius.to_bits() == radius.to_bits();
        if cache && !self.radius_pow.is_nan() {
            return self.radius_pow;
        }
        let power = crate::native_pow::pow(radius, 4.0 / 3.0);
        if cache {
            self.radius_pow = power;
        }
        power
    }
}

#[inline]
fn swe_table_section(
    memo: &mut SweFaceMemo,
    meta: &SweFaceMeta,
    area: &FlowArea,
    face: usize,
    stage: f64,
    use_memo: bool,
) -> (FaceHydraulics, f64) {
    if meta.dry_is_zero != 0 && stage <= f64::from(meta.dry_elev) {
        return (
            FaceHydraulics {
                area: 0.0,
                perimeter: 0.0,
                manning_n: f64::from(meta.dry_manning_n),
            },
            0.0,
        );
    }
    if use_memo && !stage.is_nan() {
        let bits = stage.to_bits();
        if memo.bits == bits {
            return (
                FaceHydraulics {
                    area: memo.area,
                    perimeter: memo.perimeter,
                    manning_n: memo.manning_n,
                },
                memo.radius,
            );
        }
        let curve = area.tables.face_area.curve(face);
        let (h, radius) = face_section_hinted(
            curve,
            f64::from(meta.length),
            stage,
            MANNING_ENGLISH_SCALE,
            &mut memo.bracket,
        );
        memo.bits = bits;
        memo.area = h.area;
        memo.perimeter = h.perimeter;
        memo.manning_n = h.manning_n;
        memo.radius = radius;
        memo.radius_pow = f64::NAN;
        return (h, radius);
    }
    let curve = area.tables.face_area.curve(face);
    face_section(curve, f64::from(meta.length), stage, MANNING_ENGLISH_SCALE)
}

/// Stage bits, table bracket hint, and the `storage` result for that stage.
#[derive(Clone, Copy)]
struct StorageMemo {
    bits: u64,
    hint: u32,
    volume: f64,
    derivative: f64,
}

const EMPTY_STORAGE_MEMO: StorageMemo = StorageMemo {
    bits: u64::MAX,
    hint: 0,
    volume: 0.0,
    derivative: 0.0,
};

/// `storage` through the cell's own memo entry using hinted bracket lookup.
#[inline]
fn memo_entry(
    entry: &mut StorageMemo,
    area: &FlowArea,
    cell: usize,
    surface_area: f32,
    stage: f64,
) -> (f64, f64) {
    let bits = stage.to_bits();
    if entry.bits == bits {
        return (entry.volume, entry.derivative);
    }
    let curve = area.tables.cell_volume.curve(cell);
    let surface = f64::from(surface_area);
    let (volume, derivative) = cell_storage_hinted(curve, surface, stage, &mut entry.hint);
    entry.bits = bits;
    entry.volume = volume;
    entry.derivative = derivative;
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

    /// Solves with the plan's `Gravity` as written: the correction of native defect ND-3, which
    /// changes the solve of an SI plan only ([`native_gravity`]). Call before the first step.
    pub(crate) fn solve_with_plan_gravity(&mut self) {
        self.gravity = self.plan_gravity;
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
        let plan_gravity = gravity;
        let gravity = native_gravity(gravity, h5.presents_us_customary_view());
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
        let interior_cell_faces = InteriorCellFaces::build(mesh)?;
        let face_meta: Vec<SweFaceMeta> = mesh
            .faces
            .iter()
            .enumerate()
            .map(|(i, face)| {
                let curve = area.tables.face_area.curve(i);
                let (dry_is_zero, dry_elev, dry_manning_n) = match curve.first() {
                    Some(&[z, a, p, n]) if a.to_bits() == 0 && p.to_bits() == 0 => {
                        (1u8, z, (f64::from(n) * MANNING_ENGLISH_SCALE) as f32)
                    }
                    _ => (0u8, f32::NEG_INFINITY, 0.0),
                };
                SweFaceMeta {
                    cells: [face.cells[0] as u32, face.cells[1] as u32],
                    inverts: [
                        mesh.cells[face.cells[0]].minimum_elevation,
                        mesh.cells[face.cells[1]].minimum_elevation,
                    ],
                    face_invert: face.minimum_elevation,
                    length: face.length,
                    dry_elev,
                    dry_manning_n,
                    is_interior: u8::from(mesh.boundary_cell(i).is_none()),
                    dry_is_zero,
                }
            })
            .collect();
        let swe_face_memo = vec![EMPTY_FACE_MEMO; mesh.faces.len()];
        let cell_min_elev: Vec<f32> = mesh.cells.iter().map(|c| c.minimum_elevation).collect();
        let cell_surface_area: Vec<f32> = mesh.cells.iter().map(|c| c.surface_area).collect();
        Ok(Self {
            area,
            boundaries,
            state,
            carry_velocity: velocity.clone(),
            reported_velocity: velocity,
            output_discharge: vec![0.0; mesh.faces.len()],
            stage_mean: Default::default(),
            outer_reference_stage: Vec::new(),
            output_sections: None,
            output_face_stage: None,
            output_friction: None,
            reference_stages: Default::default(),
            gravity: f64::from(gravity),
            plan_gravity: f64::from(plan_gravity),
            coriolis,
            nepin_face: false,
            theta: 1.0,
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
            weirs: None,
            crest_wetted_area: false,
            scratch: StepScratch::default(),
            prior_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            iterate_storage_memo: vec![EMPTY_STORAGE_MEMO; mesh.cells.len()],
            face_meta,
            swe_face_memo,
            cell_min_elev,
            cell_surface_area,
            interior_cell_faces,
            #[cfg(feature = "gpu-amg")]
            device: None,
        })
    }

    /// Worker pool for the face, node and cell loops. Results do not depend on it.
    pub(crate) fn set_workers(&mut self, workers: Option<Arc<ThreadPool>>) {
        self.workers = workers;
    }

    pub(crate) fn workers(&self) -> Option<&ThreadPool> {
        self.workers.as_deref()
    }

    /// Read these interior faces through the crest tables an open same-mesh breach cut, as the
    /// diffusion-wave forcing does: the face invert is the cut's first knot and the section comes
    /// from the cut table (`same_mesh_breach`). The next step reads them.
    pub(crate) fn set_cut_faces(&mut self, faces: Vec<CutFace>) {
        self.cut_faces = faces;
    }

    /// Take the flow of these connections' weir-equation faces from the weir equation.
    pub(super) fn set_weirs(
        &mut self,
        links: &[SameMeshLink],
        tolerance: Option<FlowTolerance>,
    ) -> Result<(), String> {
        self.weirs = WeirFaces::of(links, tolerance)?;
        Ok(())
    }

    /// The part of the weir flows the next steps move (a combined warm-up brings them in).
    pub(super) fn set_weir_fraction(&mut self, fraction: f32) {
        if let Some(weirs) = &mut self.weirs {
            weirs.set_fraction(fraction);
        }
    }

    /// The weir transfers of connection `link` in the last step, and the stage they were last
    /// evaluated at. `None` without weir-equation overflow or before any step.
    pub(super) fn weir_step(&self, link: usize) -> Option<(Vec<Transfer>, &[f64])> {
        let weirs = self.weirs.as_ref().filter(|w| !w.used().is_empty())?;
        let taken = weirs.taken(link);
        (!taken.is_empty()).then(|| (taken, weirs.used()))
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

    /// The names of the full-grid and partial-grid solvers.
    pub(super) fn solver_names(&self) -> [&'static str; 2] {
        [self.full_solver.name(), self.partial_solver.name()]
    }

    /// A copy of what the steps so far leave behind.
    pub(super) fn warm_state(&self) -> WarmState {
        WarmState {
            state: self.state.clone(),
            boundaries: self.boundaries.history(),
            carry_velocity: self.carry_velocity.clone(),
            reported_velocity: self.reported_velocity.clone(),
            output_discharge: self.output_discharge.clone(),
            outer_reference_stage: self.outer_reference_stage.clone(),
            output_sections: self.output_sections.clone(),
            output_face_stage: self.output_face_stage.clone(),
            output_friction: self.output_friction.clone(),
            reference_stages: self.reference_stages.clone(),
        }
    }

    /// Continue as if this engine had taken the steps `warm` was copied after. It must have been
    /// built on the same mesh, boundary faces and tracked outputs, and may differ in forcing;
    /// otherwise nothing is changed.
    pub(super) fn adopt_warm_state(&mut self, warm: &WarmState) -> Result<(), String> {
        fn tracked<T>(a: &Option<Vec<T>>, b: &Option<Vec<T>>) -> bool {
            a.as_ref().map(Vec::len) == b.as_ref().map(Vec::len)
        }
        // A fresh engine keeps no outer reference stage; a stepped one keeps every cell's.
        let fits = self.state.stage.len() == warm.state.stage.len()
            && self.state.normal_velocity.len() == warm.state.normal_velocity.len()
            && self.state.terminal.same_layout(&warm.state.terminal)
            && self.boundaries.accepts(&warm.boundaries)
            && self.carry_velocity.len() == warm.carry_velocity.len()
            && self.reported_velocity.len() == warm.reported_velocity.len()
            && self.output_discharge.len() == warm.output_discharge.len()
            && tracked(&self.output_sections, &warm.output_sections)
            && tracked(&self.output_face_stage, &warm.output_face_stage)
            && tracked(&self.output_friction, &warm.output_friction)
            && self
                .reference_stages
                .keys()
                .eq(warm.reference_stages.keys());
        if !fits {
            return Err("the warmed-up state does not fit this run's mesh and outputs".into());
        }
        let warm = warm.clone();
        self.state = warm.state;
        self.boundaries.set_history(&warm.boundaries);
        self.carry_velocity = warm.carry_velocity;
        self.reported_velocity = warm.reported_velocity;
        self.output_discharge = warm.output_discharge;
        self.outer_reference_stage = warm.outer_reference_stage;
        self.output_sections = warm.output_sections;
        self.output_face_stage = warm.output_face_stage;
        self.output_friction = warm.output_friction;
        self.reference_stages = warm.reference_stages;
        Ok(())
    }

    /// What a step changes, to be given to [`Self::undo_step`] when it is not accepted.
    pub(super) fn step_start(&self) -> StepStart {
        #[cfg(feature = "gpu-amg")]
        if let Some(start) = self.device_start() {
            return StepStart::Device(start);
        }
        StepStart::Host(Box::new(self.warm_state()))
    }

    /// Forget the last step, which `start` was taken before.
    pub(super) fn undo_step(&mut self, start: StepStart) -> Result<(), String> {
        match start {
            StepStart::Host(state) => self.adopt_warm_state(&state),
            #[cfg(feature = "gpu-amg")]
            StepStart::Device(start) => self.undo_device_step(start),
        }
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

    /// Update the implicit weighting factor (for example when transitioning from warm-up steps
    /// at `warm_theta` to the main run at `run_theta`). On a CUDA session, forwards the new
    /// value via `fu_gpu_swe_set_theta`, refusing cleanly if an older plugin lacks that export.
    pub(crate) fn set_theta(&mut self, theta: f64) -> Result<(), String> {
        if !(0.5..=1.0).contains(&theta) {
            return Err(format!("SWE-ELM theta {theta} is outside [0.5, 1]"));
        }
        #[cfg(feature = "gpu-amg")]
        if self.theta != theta {
            self.set_device_theta(theta)?;
        }
        self.theta = theta;
        Ok(())
    }

    pub(crate) fn outer_reference_stage(&self) -> &[f64] {
        &self.outer_reference_stage
    }

    pub(crate) fn boundary_samples(
        &self,
    ) -> impl Iterator<Item = (Option<f32>, &[PrescribedFace])> {
        self.boundaries.line_samples()
    }

    /// Advance the outer sweeps, freezing hydraulics for the inner solve.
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
        self.rain_step(sample_seconds, None, controls, rain_volume)
    }

    /// [`Self::step_with_rain`] for one warm-up step at boundary ramp `weight`.
    pub(super) fn warm_step_with_rain(
        &mut self,
        weight: f32,
        controls: StepControls,
        rain_volume: &[f64],
    ) -> Result<StepOutcome, String> {
        self.rain_step(0.0, Some(weight), controls, rain_volume)
    }

    fn rain_step(
        &mut self,
        sample_seconds: f64,
        warmup_ramp: Option<f32>,
        controls: StepControls,
        rain_volume: &[f64],
    ) -> Result<StepOutcome, String> {
        if rain_volume.len() != self.area.mesh.physical_cell_count
            || rain_volume.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid SWE-ELM cell rainfall volume".into());
        }
        if rain_volume.iter().all(|&v| v == 0.0) {
            return self.step(sample_seconds, warmup_ramp, controls);
        }
        self.step_with_sources(sample_seconds, warmup_ramp, controls, rain_volume)
    }

    /// Advance with a source volume (ft³) per physical cell, during the warm-up under `ramp`.
    pub(super) fn step_with_sources(
        &mut self,
        sample_seconds: f64,
        ramp: Option<f32>,
        controls: StepControls,
        volumes: &[f64],
    ) -> Result<StepOutcome, String> {
        self.advance(sample_seconds, ramp, controls, &[], None, volumes)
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
        let record = crate::step_stats::on();
        if record {
            let cells = &self.area.mesh.cells;
            crate::step_stats::wetness(&self.state.stage, |i| {
                f64::from(cells[i].minimum_elevation)
            });
        }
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
            prescribed_idx,
            touched_prescribed,
            frozen_discharge,
            dirty_frozen,
            dirty_frozen_all,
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
            oscillation,
            dirty_unselected,
            partial: partial_scratch,
            row_for_cell,
            spare,
        } = &mut scratch;
        if self.nepin_face {
            reset(
                oscillation,
                mesh.physical_cell_count,
                nepin::History::default(),
            );
        }
        let mut pending_boundaries = self.boundaries.clone();
        let boundary = pending_boundaries.update_with_state(
            sample_seconds,
            warmup_ramp,
            &self.state.stage,
            connection_flows,
        )?;
        if prescribed_idx.len() != face_count {
            prescribed_idx.clear();
            prescribed_idx.resize(face_count, u32::MAX);
            touched_prescribed.clear();
        } else {
            for &face in touched_prescribed.iter() {
                prescribed_idx[face] = u32::MAX;
            }
            touched_prescribed.clear();
        }
        for (idx, face) in boundary.iter().enumerate() {
            prescribed_idx[face.index] = idx as u32;
            touched_prescribed.push(face.index);
        }

        let previous = &self.state;
        // SWE-LIA never reads a node sector (no characteristic trace).
        let with_nodes = !self.local_inertia;
        let mut iterate = match spare.take() {
            Some(mut state) => {
                state.copy_stage_and_terminal(workers, previous, with_nodes);
                state
            }
            None => previous.clone(),
        };
        copy_slice_par(workers, &mut iterate.normal_velocity, &self.carry_velocity);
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
            PartialGrid::from_previous_stage_in(
                mesh,
                &previous.stage,
                boundary
                    .iter()
                    .map(|face| face.index)
                    .chain(connection_faces.into_iter().flatten().copied()),
                partial_scratch,
            )?
        } else {
            None
        };
        let mut partial_pressure = grid
            .as_ref()
            .map(|grid| ActivePressure::new_with_scratch(mesh, &grid.cells, row_for_cell))
            .transpose()
            .map_err(|e| e.to_string())?;
        if let Some(pressure) = &partial_pressure {
            self.partial_solver
                .analyze(pressure.pattern())
                .map_err(|e| e.to_string())?;
        }
        // Only clear `frozen_discharge` slots written by a previous step's partial freeze.
        if frozen_discharge.len() != face_count {
            frozen_discharge.clear();
            frozen_discharge.resize(face_count, 0.0);
            dirty_frozen.clear();
            *dirty_frozen_all = false;
        } else if *dirty_frozen_all {
            fill_par(workers, frozen_discharge, face_count, 0.0);
            dirty_frozen.clear();
            *dirty_frozen_all = false;
        } else {
            for &f in dirty_frozen.iter() {
                frozen_discharge[f] = 0.0;
            }
            dirty_frozen.clear();
        }
        let node_len = if with_nodes {
            mesh.face_points.len()
        } else {
            0
        };
        let track_faces = self.output_face_stage.is_some();
        if grid.is_some() {
            // An opening partial selection reads unselected faces' zeroed transport/nodes.
            fill_par(workers, area, face_count, 0.0);
            fill_par(workers, nodes, node_len, [0.0; 2]);
            fill_par(workers, known, face_count, 0.0);
            fill_par(workers, weights, face_count, 0.0);
            if track_faces {
                fill_par(workers, face_stage, face_count, 0.0);
                fill_par(workers, friction, face_count, [0.0; 3]);
            } else {
                face_stage.clear();
                friction.clear();
            }
        } else {
            // Full-grid sweep 1 overwrites every entry of `area`, `nodes`, `known`, `weights`
            // (and `face_stage`/`friction` when tracked) before reading them.
            ensure_len(area, face_count, 0.0);
            ensure_len(nodes, node_len, [0.0; 2]);
            ensure_len(known, face_count, 0.0);
            ensure_len(weights, face_count, 0.0);
            if track_faces {
                ensure_len(face_stage, face_count, 0.0);
                ensure_len(friction, face_count, [0.0; 3]);
            } else {
                face_stage.clear();
                friction.clear();
            }
        }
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
        let theta = self.theta;
        self.stage_mean.clear();
        let implicit = theta * seconds;
        let explicit = (1.0 - theta) * seconds;
        let implicit_gravity = self.gravity * implicit;
        let pressure_scale = self.gravity * (implicit * implicit);
        let mut pressure_solves = 0;
        let has_structure = connection_faces.is_some_and(|faces| !faces.is_empty());
        if has_structure {
            reset(structure_face, face_count, false);
            for &face in connection_faces.into_iter().flatten() {
                structure_face[face] = true;
            }
        }
        let use_face_memo = crate::tuning::switches().face_memo;
        let precomputed_edges = crate::tuning::switches().trace_edges;
        let has_cut_faces = !self.cut_faces.is_empty();
        let has_roughness = !self.roughness_factor.is_empty();

        if let Some(weirs) = &mut self.weirs {
            weirs.begin_step(&previous.stage);
        }

        drop(p_setup);
        for sweep in 1..=controls.maximum_sweeps {
            let p_nodes = crate::prof::phase("swe.node_fit");
            let requested = grid.as_ref();
            let faces = requested.map_or(self.all_faces.as_slice(), |grid| &grid.faces);
            let cells = requested.map_or(self.full_rows.as_slice(), |grid| &grid.cells);
            // Normal-depth reporting refreshes the boundary section on every sweep, and so does
            // the reported stage of a flow line that carries zero flow.
            for face in boundary.iter_mut() {
                if face.normal_depth_slope.is_none() && face.zero_flow_stage.is_none() {
                    continue;
                }
                let stage = sweep_ghost_stage(
                    sweep,
                    previous.stage[face.cell],
                    iterate.stage[face.cell],
                    f64::from(mesh.faces[face.index].minimum_elevation),
                );
                if let Some(slope) = face.normal_depth_slope {
                    face.update_normal_depth(self.area, stage, slope);
                } else {
                    face.zero_flow_stage = Some(stage as f32);
                }
            }
            // Only the characteristic trace reads the node velocities. The trace velocity of a
            // face is formed where a node stencil reads it, with the same arithmetic.
            if !self.local_inertia {
                let (carry, current) = (&self.carry_velocity, &iterate.normal_velocity);
                self.node_fit.refresh_ascending(
                    workers,
                    |face| 0.5 * carry[face] + 0.5 * current[face],
                    nodes,
                    requested.map(|grid| grid.nodes.as_slice()),
                );
            }

            drop(p_nodes);
            let p_faces = crate::prof::phase("swe.faces");
            let boundary_view: &[PrescribedFace] = boundary;
            let prescribed_view: &[u32] = prescribed_idx;
            let structure_view: &[bool] = structure_face;
            let face_meta_view: &[SweFaceMeta] = &self.face_meta;
            let face_section_at =
                |face: usize, prev_stage: &[f64], cur_stage: &[f64], memo: &mut SweFaceMemo| {
                    let meta = &face_meta_view[face];
                    if meta.is_interior != 0 {
                        let c0 = meta.cells[0] as usize;
                        let c1 = meta.cells[1] as usize;
                        let old = [prev_stage[c0], prev_stage[c1]];
                        let new = [cur_stage[c0], cur_stage[c1]];
                        if has_cut_faces
                            && let Some(cut) = self.cut_faces.iter().find(|cut| cut.face == face)
                        {
                            return weighted_face_hydraulics(
                                self.area,
                                face,
                                (cut.invert(), &cut.curve),
                                [old, new],
                                0.5,
                            );
                        }
                        let stage = swe_interior_face_stage(
                            [0.5 * old[0] + 0.5 * new[0], 0.5 * old[1] + 0.5 * new[1]],
                            [f64::from(meta.inverts[0]), f64::from(meta.inverts[1])],
                            f64::from(meta.face_invert),
                        );
                        let (section, radius) =
                            swe_table_section(memo, meta, self.area, face, stage, use_face_memo);
                        return (stage, section, radius);
                    }
                    let pidx = prescribed_view[face];
                    let prescribed_face = (pidx != u32::MAX).then(|| boundary_view[pidx as usize]);
                    let has_connection = prescribed_face
                        .is_some_and(|f| matches!(f.prescription, Prescription::Connection(_)));
                    // Structure perimeter faces take the higher time-averaged
                    // side, including the ghost floored at the face invert.
                    let structure_wall =
                        has_structure && structure_view[face] && prescribed_face.is_none();
                    if has_connection || structure_wall {
                        let c0 = meta.cells[0] as usize;
                        let c1 = meta.cells[1] as usize;
                        let left = 0.5 * prev_stage[c0] + 0.5 * cur_stage[c0];
                        let right = 0.5 * prev_stage[c1] + 0.5 * cur_stage[c1];
                        let stage = left.max(right);
                        let (section, radius) =
                            swe_table_section(memo, meta, self.area, face, stage, use_face_memo);
                        (stage, section, radius)
                    } else if let Some(pf) = prescribed_face {
                        (pf.elevation, pf.section, pf.radius)
                    } else {
                        let (cell, _) = mesh.boundary_cell(face).unwrap();
                        let stage = 0.5 * prev_stage[cell] + 0.5 * cur_stage[cell];
                        let (section, radius) =
                            swe_table_section(memo, meta, self.area, face, stage, use_face_memo);
                        (stage, section, radius)
                    }
                };
            let face_section_with_memo = |face: usize, memo: &mut SweFaceMemo| {
                face_section_at(face, &previous.stage, &iterate.stage, memo)
            };
            let weirs = self.weirs.as_ref();
            if !self.reference_stages.is_empty() {
                let swe_memos = &mut self.swe_face_memo;
                for (&face, stage) in &mut self.reference_stages {
                    *stage = face_section_with_memo(face, &mut swe_memos[face]).0;
                }
            }
            // On a partial sweep, the only unselected faces whose `area` is read during the
            // sweep are the 1-ring of faces incident to `grid.nodes` (read by `NodeFans` in
            // `swe.terminal_fit`) and unselected prescribed `boundary` faces (read at step
            // acceptance). If additional full-mesh face outputs (`output_sections` or
            // `output_face_stage`) are requested, the remaining unselected faces are refreshed
            // once upon step convergence using `before` (the exact pre-correction iterate).
            if let Some(grid) = requested {
                let memo_out = crate::par::DisjointSlice::new(&mut self.swe_face_memo);
                let area_out = crate::par::DisjointSlice::new(area);
                let stage_out = crate::par::DisjointSlice::new(face_stage);
                dirty_unselected.clear();
                for &node in &grid.nodes {
                    for &packed in self.terminal_fit.node_sectors(node) {
                        let face = (packed >> 1) as usize;
                        if !grid.face_mask[face] {
                            dirty_unselected.push(face);
                        }
                    }
                }
                for pf in boundary.iter() {
                    if !grid.face_mask[pf.index] {
                        dirty_unselected.push(pf.index);
                    }
                }
                dirty_unselected.sort_unstable();
                dirty_unselected.dedup();
                let dirty_slice: &[usize] = dirty_unselected;
                crate::par::for_each(workers, heavy, dirty_slice, |&face| {
                    // SAFETY: `dirty_slice` is deduplicated.
                    let memo = unsafe { memo_out.element(face) };
                    let (stg, section, _) = face_section_with_memo(face, memo);
                    unsafe {
                        *area_out.element(face) = self
                            .weirs
                            .as_ref()
                            .and_then(|w| w.get(face))
                            .map_or(section.area, |held| held.area);
                        if track_faces {
                            *stage_out.element(face) = stg;
                        }
                    }
                });
            }

            // Each face's momentum depends only on the frozen sweep state. Faces are
            // evaluated in parallel and stored in face order; the first error in that
            // order is the one returned.
            let evaluate =
                |face: usize, memo: &mut SweFaceMemo| -> Result<(f64, SweepFace), String> {
                    // The weir equation gives the flow whatever the stages of the sweep: no pressure
                    // weight, and the velocity through the section over the crest.
                    if let Some(held) = weirs.and_then(|weirs| weirs.get(face)) {
                        let velocity = if held.area > 0.0 {
                            held.discharge / held.area
                        } else {
                            0.0
                        };
                        return Ok((
                            held.area,
                            SweepFace {
                                area: held.area,
                                momentum: FrozenFaceMomentum {
                                    b: velocity,
                                    inverse_distance: 0.0,
                                    gamma: 1.0,
                                },
                                departure: velocity,
                                stage: face_section_with_memo(face, memo).0,
                                friction: [0.0; 3],
                            },
                        ));
                    }
                    let meta = &face_meta_view[face];
                    let (no_advection, prescribed_face) = if meta.is_interior != 0 {
                        (false, None)
                    } else {
                        let pidx = prescribed_view[face];
                        let pf = (pidx != u32::MAX).then(|| boundary_view[pidx as usize]);
                        let wall = pf.is_none() && !(has_structure && structure_view[face]);
                        (wall, pf)
                    };
                    let (section_stage, section, radius) = face_section_with_memo(face, memo);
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
                            .trace_departure_fast(
                                mesh,
                                FacePoint {
                                    face,
                                    fraction: 0.5,
                                },
                                seconds,
                                nodes,
                                precomputed_edges,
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
                    let (friction_section, friction_radius, legacy_override) = if mesh.legacy_swe
                        && let Some(prescription) = prescribed_face
                        && !matches!(prescription.prescription, Prescription::Connection(_))
                    {
                        let cell = prescription.cell;
                        let cell_stage = 0.5 * previous.stage[cell] + 0.5 * iterate.stage[cell];
                        let stage = if matches!(prescription.prescription, Prescription::Stage) {
                            let face_invert = f64::from(meta.face_invert);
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
                        let (s, r) = table_section(self.area, face, stage);
                        (s, r, true)
                    } else {
                        (section, radius, false)
                    };
                    let mut friction = [0.0; 3];
                    let gamma = if !no_advection && friction_radius > MINIMUM_RADIUS {
                        let power = memo.friction_power(
                            friction_radius,
                            use_face_memo && !legacy_override && prescribed_face.is_none(),
                        );
                        let speed = if sweep == 1 {
                            previous.terminal.initial_friction_speed(face)
                        } else {
                            previous.terminal.friction_speed(&iterate.terminal, face)
                        };
                        // A 2D bridge face takes the effective roughness n sqrt(lambda).
                        let roughness = if has_roughness {
                            let factor = self.roughness_factor[face];
                            if factor != 1.0 {
                                friction_section.manning_n * factor
                            } else {
                                friction_section.manning_n
                            }
                        } else {
                            friction_section.manning_n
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
                            let normal = self.terminal_fit.normal(face);
                            let width = if prescribed_face.is_some() {
                                f64::from(meta.length)
                            } else {
                                section.perimeter
                            };
                            let depth = section.area / width;
                            b + crate::wind::face_acceleration(stress, normal, depth, seconds)
                        }
                        _ => b,
                    };
                    let departure = b;
                    let b = if theta == 1.0 {
                        b
                    } else {
                        let [l, r] = mesh.faces[face].cells;
                        let old_drop = previous.stage[l] - previous.stage[r];
                        b + self.gravity * explicit * old_drop * self.inverse_distance[face]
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
                            departure,
                            stage: section_stage,
                            friction,
                        },
                    ))
                };
            // The selected faces are distinct (ascending), so each task writes its own face's
            // entries; the first error in face order is the one returned.
            ensure_len(pressure_faces, faces.len(), SweepFace::EMPTY);
            let failure = std::sync::Mutex::new(None::<(usize, String)>);
            {
                let old_velocity = &self.carry_velocity;
                let area_out = crate::par::DisjointSlice::new(area);
                let known_out = crate::par::DisjointSlice::new(known);
                let weights_out = crate::par::DisjointSlice::new(weights);
                let stage_out = crate::par::DisjointSlice::new(face_stage);
                let friction_out = crate::par::DisjointSlice::new(friction);
                let memo_out = crate::par::DisjointSlice::new(&mut self.swe_face_memo);
                crate::par::each_mut(workers, heavy, pressure_faces, |i, slot| {
                    let face = faces[i];
                    // SAFETY: `face` is this task's own face (the faces are distinct).
                    let memo = unsafe { memo_out.element(face) };
                    match evaluate(face, memo) {
                        Ok((section_area, sweep_face)) => {
                            // SAFETY: `face` is this task's own face (the faces are distinct).
                            unsafe {
                                *area_out.element(face) = section_area;
                                if track_faces {
                                    *stage_out.element(face) = sweep_face.stage;
                                    *friction_out.element(face) = sweep_face.friction;
                                }
                                *known_out.element(face) = if theta == 1.0 {
                                    sweep_face.momentum.known_volume(section_area, seconds)
                                } else {
                                    sweep_face.momentum.known_volume(section_area, implicit)
                                        + explicit * section_area * old_velocity[face]
                                };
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
            ensure_len(rows, cells.len(), FixedContinuityRow::ZERO);
            {
                let flow_area = self.area;
                let interior = &self.interior_cell_faces;
                let cell_surface = &self.cell_surface_area;
                let known = &**known;
                let stages = &iterate.stage;
                let prior_memo = crate::par::DisjointSlice::new(&mut self.prior_storage_memo);
                let iterate_memo = crate::par::DisjointSlice::new(&mut self.iterate_storage_memo);
                crate::par::each_mut(workers, light, rows, |i, row| {
                    let cell = cells[i];
                    let surface = cell_surface[cell];
                    // SAFETY: the selected cells are distinct (ascending).
                    let (prior, current) =
                        unsafe { (prior_memo.element(cell), iterate_memo.element(cell)) };
                    let prior = memo_entry(prior, flow_area, cell, surface, previous.stage[cell]).0;
                    let target =
                        interior_continuity_target_fast(interior, cell, prior, known, partial);
                    let stage = stages[cell];
                    let (storage, storage_derivative) =
                        memo_entry(current, flow_area, cell, surface, stage);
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
                if crate::par::pool_for(workers, cells.len(), crate::par::Cost::Memory).is_some() {
                    let rows_out = crate::par::DisjointSlice::new(rows);
                    crate::par::for_chunks(
                        workers,
                        crate::par::Cost::Memory,
                        cells.len(),
                        |range| {
                            // SAFETY: disjoint chunk ranges.
                            let chunk = unsafe { rows_out.range_mut(range.clone()) };
                            for (row, &cell) in chunk.iter_mut().zip(&cells[range]) {
                                row.target += rain_volume[cell];
                            }
                        },
                    );
                } else {
                    add_rain(
                        rows.iter_mut().map(|row| &mut row.target),
                        cells,
                        rain_volume,
                    );
                }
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
                .prepare_native_par(
                    workers,
                    &self.interior_cell_faces,
                    mesh,
                    weights,
                    stage_faces,
                    requested.map(|grid| grid.face_mask.as_slice()),
                )
                .map_err(|e| e.to_string())?;

            drop(p_prepare);
            copy_slice_par(workers, before, &iterate.stage);
            fill_par(workers, delta, cells.len(), 0.0);
            let mut residual = (0.0, -1);
            for inner in 0..controls.maximum_sweeps {
                let p_assemble = crate::prof::phase("swe.assemble");
                let (matrix, rhs) = pressure
                    .assemble_prepared_par(workers, rows)
                    .map_err(|e| e.to_string())?;
                drop(p_assemble);
                let p_residual = crate::prof::phase("swe.residual");
                let row_view = &**rows;
                let min_elev = &self.cell_min_elev;
                let cell_surface = &self.cell_surface_area;
                residual = ordered_maximum(workers, cells.len(), |i| {
                    let (cell, row) = (cells[i], &row_view[i]);
                    (row.stage > f64::from(min_elev[cell])).then(|| {
                        let area_floor =
                            MINIMUM_RESIDUAL_AREA_FRACTION * f64::from(cell_surface[cell]);
                        let area = row.storage_derivative.max(area_floor);
                        ((rhs[i] / area).abs(), cell)
                    })
                });
                drop(p_residual);
                let residual_above_tolerance = residual.0 >= controls.volume_tolerance;
                if inner > 0 && !residual_above_tolerance {
                    break;
                }
                if record && pressure_solves == 0 {
                    crate::step_stats::coupling(matrix);
                }
                if record {
                    let areas = cells.iter().enumerate().map(|(i, &cell)| {
                        let surface = f64::from(mesh.cells[cell].surface_area);
                        (row_view[i].storage_derivative)
                            .max(MINIMUM_RESIDUAL_AREA_FRACTION * surface)
                    });
                    crate::step_stats::sample(matrix, rhs, areas);
                }
                let solve_started = record.then(std::time::Instant::now);
                let p_solve = crate::prof::phase("swe.solve");
                solver
                    .factor_solve(matrix, rhs, delta)
                    .map_err(|e| e.to_string())?;
                drop(p_solve);
                if let Some(started) = solve_started {
                    crate::step_stats::solve(started.elapsed());
                }
                pressure_solves += 1;
                apply_correction(&mut iterate.stage, cells, delta).map_err(|e| e.to_string())?;
                // A sweep always takes its first correction. The residual used for
                // that solve also controls whether to assemble the next correction.
                if !residual_above_tolerance {
                    break;
                }
                let _p = crate::prof::phase("swe.rows");
                let flow_area = self.area;
                let cell_surface = &self.cell_surface_area;
                let stages = &iterate.stage;
                let memo = crate::par::DisjointSlice::new(&mut self.iterate_storage_memo);
                crate::par::each_mut(workers, light, rows, |i, row| {
                    let cell = cells[i];
                    row.stage = stages[cell];
                    // SAFETY: the selected cells are distinct (ascending).
                    let entry = unsafe { memo.element(cell) };
                    (row.storage, row.storage_derivative) =
                        memo_entry(entry, flow_area, cell, cell_surface[cell], row.stage);
                });
            }
            if self.nepin_face {
                // Sweep in physical-cell order. The pressure solve has already
                // supplied the other stages and the ELM departure velocities.
                let local = nepin::Local {
                    area: self.area,
                    previous: &previous.stage,
                    carry: &self.carry_velocity,
                    seconds,
                    gravity_step,
                    faces,
                    terms: pressure_faces,
                };
                for (i, &cell) in cells.iter().enumerate() {
                    let history = &mut oscillation[cell];
                    if history.flagged {
                        local.correct(cell, &mut iterate.stage, rows[i].target, known);
                    }
                    history.observe(iterate.stage[cell] - before[cell]);
                }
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
            let boundary_view: &[PrescribedFace] = boundary;
            let prescribed_view: &[u32] = prescribed_idx;
            let faces_view = &**pressure_faces;
            let weirs = self.weirs.as_ref();
            let meta_view: &[SweFaceMeta] = &self.face_meta;
            crate::par::for_range(workers, light, faces.len(), |i| {
                let (face, term) = (faces[i], &faces_view[i]);
                let meta = &meta_view[face];
                let stage = [
                    stages[meta.cells[0] as usize],
                    stages[meta.cells[1] as usize],
                ];
                let velocity = if let Some(held) = weirs.and_then(|w| w.get(face)) {
                    held.velocity
                } else if meta.is_interior != 0 {
                    if theta == 1.0 {
                        term.momentum.velocity(stage, implicit_gravity)
                    } else {
                        term.whole_gradient_velocity(stage, gravity_step)
                    }
                } else {
                    let pidx = prescribed_view[face];
                    let prescription =
                        (pidx != u32::MAX).then(|| boundary_view[pidx as usize].prescription);
                    match prescription {
                        Some(Prescription::Flow(q)) if boundary_view[pidx as usize].zero_slope => {
                            q * 0.0
                        }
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
                        Some(Prescription::Connection(_)) | None if term.momentum.gamma == 0.0 => {
                            0.0
                        }
                        Some(Prescription::NormalDepth(_)) if term.momentum.gamma == 0.0 => 0.0,
                        Some(Prescription::Stage)
                            if stage[0] == stage[1] && term.momentum.gamma == 0.0 =>
                        {
                            term.momentum.b * 0.0
                        }
                        _ if theta == 1.0 => term.momentum.velocity(stage, implicit_gravity),
                        _ => term.whole_gradient_velocity(stage, gravity_step),
                    }
                };
                // SAFETY: `face` is this task's own face (the faces are distinct).
                *unsafe { velocities.element(face) } = velocity;
            });
            if theta != 1.0 {
                for face in boundary
                    .iter()
                    .filter(|face| matches!(face.prescription, Prescription::Stage))
                {
                    let Ok(i) = faces.binary_search(&face.index) else {
                        continue;
                    };
                    let term = &pressure_faces[i];
                    let [a, b] = self.face_meta[face.index].cells;
                    let new = term
                        .momentum
                        .velocity([stages[a as usize], stages[b as usize]], implicit_gravity);
                    let mean = mean_velocity(theta, new, self.carry_velocity[face.index]);
                    self.stage_mean.insert(face.index, mean);
                }
            }
            drop(p_velocity);
            let p_terminal = crate::prof::phase("swe.terminal_fit");
            self.terminal_fit.refresh_ascending(
                workers,
                &iterate.normal_velocity,
                area,
                &mut iterate.terminal,
                requested.map(|grid| ActiveTerminalStencils {
                    faces: &grid.faces,
                    nodes: &grid.nodes,
                }),
                with_nodes,
            );

            drop(p_terminal);
            let p_accept = crate::prof::phase("swe.correction_accept");
            let (stages, start) = (&iterate.stage, &**before);
            let min_elev = &self.cell_min_elev;
            let count_emptied = self.nepin_face;
            let correction = ordered_maximum(workers, cells.len(), |i| {
                let cell = cells[i];
                nepin::change(
                    start[cell],
                    stages[cell],
                    f64::from(min_elev[cell]),
                    count_emptied,
                )
                .map(|change| (change, cell))
            });
            let reached_limit = pressure_solves >= controls.maximum_sweeps;
            let settled = correction.0 < controls.stage_tolerance;
            // The weir flows the accepted sweep held are the ones the step reports.
            let mut weirs_moving = false;
            if let Some(weirs) = &mut self.weirs
                && !reached_limit
            {
                let held = weirs.clone();
                weirs_moving = weirs.after_sweep(&iterate.stage, sweep)?;
                if settled && !weirs_moving {
                    *weirs = held;
                }
            }
            let converged = settled && !weirs_moving;
            if converged || reached_limit {
                let physical = mesh.physical_cell_count;
                crate::par::each_mut(
                    workers,
                    light,
                    &mut iterate.stage[..physical],
                    |cell, stage| {
                        *stage = stage.max(f64::from(min_elev[cell]));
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
                    let pidx = prescribed_idx[face];
                    let held = pidx == u32::MAX
                        || matches!(
                            boundary[pidx as usize].prescription,
                            Prescription::Connection(_)
                        );
                    if held {
                        iterate.normal_velocity[face] = 0.0;
                    }
                }
                // The next departure samples the full-gradient terminal field.
                // The stage line itself reports the velocity that moved the water.
                for (&face, &mean) in &self.stage_mean {
                    iterate.normal_velocity[face] = mean;
                }
                copy_slice_par(workers, &mut self.carry_velocity, &iterate.normal_velocity);
                if (self.output_sections.is_some() || track_faces)
                    && let Some(grid) = requested
                {
                    let memo_out = crate::par::DisjointSlice::new(&mut self.swe_face_memo);
                    let area_out = crate::par::DisjointSlice::new(area);
                    let stage_out = crate::par::DisjointSlice::new(face_stage);
                    let prev_stage = &previous.stage;
                    let cur_stage = &**before;
                    crate::par::for_range(workers, heavy, face_count, |face| {
                        if !grid.face_mask[face] {
                            // SAFETY: each `face` index is visited at most once.
                            let memo = unsafe { memo_out.element(face) };
                            let (stg, section, _) =
                                face_section_at(face, prev_stage, cur_stage, memo);
                            unsafe {
                                *area_out.element(face) = self
                                    .weirs
                                    .as_ref()
                                    .and_then(|w| w.get(face))
                                    .map_or(section.area, |held| held.area);
                                if track_faces {
                                    *stage_out.element(face) = stg;
                                }
                            }
                        }
                    });
                }
                if let Some(sections) = &mut self.output_sections {
                    sections.copy_from_slice(area);
                    for (face, &section) in area.iter().enumerate() {
                        self.output_discharge[face] = iterate.normal_velocity[face] * section;
                    }
                }
                for (face, held) in self.weirs.iter().flat_map(WeirFaces::iter) {
                    self.output_discharge[face] = held.discharge;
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
                copy_slice_par(workers, &mut self.reported_velocity, &self.carry_velocity);
                std::mem::swap(before, &mut self.outer_reference_stage);
                *spare = Some(std::mem::replace(&mut self.state, iterate));
                if let Some(old_grid) = grid.take() {
                    partial_scratch.recycle(old_grid);
                }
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
            if let Some(subset) = PartialGrid::after_sweep_in(
                mesh,
                workers,
                before,
                &iterate.stage,
                controls.stage_tolerance,
                requested,
                partial_scratch,
            )? {
                let discharge = |i: usize, term: &SweepFace, stage: [f64; 2]| {
                    if theta == 1.0 {
                        term.momentum.discharge(stage, gravity_step, term.area)
                    } else {
                        let new = term.momentum.velocity(stage, implicit_gravity);
                        term.area * mean_velocity(theta, new, self.carry_velocity[i])
                    }
                };
                if faces.len() == face_count || *dirty_frozen_all {
                    *dirty_frozen_all = true;
                    dirty_frozen.clear();
                    let frozen_out = crate::par::DisjointSlice::new(frozen_discharge);
                    let stages = &iterate.stage;
                    let face_meta_view: &[SweFaceMeta] = &self.face_meta;
                    let mask = &subset.face_mask;
                    let pfaces: &[SweepFace] = pressure_faces;
                    crate::par::for_chunks(workers, light, faces.len(), |range| {
                        for k in range {
                            let i = faces[k];
                            if !mask[i] {
                                let meta = &face_meta_view[i];
                                let stage = [
                                    stages[meta.cells[0] as usize],
                                    stages[meta.cells[1] as usize],
                                ];
                                // SAFETY: `faces` contains distinct face IDs.
                                *unsafe { frozen_out.element(i) } = discharge(i, &pfaces[k], stage);
                            }
                        }
                    });
                } else {
                    for (&i, term) in faces.iter().zip(pressure_faces.iter()) {
                        if !subset.face_mask[i] {
                            let meta = &self.face_meta[i];
                            let stage = [
                                iterate.stage[meta.cells[0] as usize],
                                iterate.stage[meta.cells[1] as usize],
                            ];
                            frozen_discharge[i] = discharge(i, term, stage);
                            dirty_frozen.push(i);
                        }
                    }
                }
                let pressure = ActivePressure::new_with_scratch(mesh, &subset.cells, row_for_cell)
                    .map_err(|e| e.to_string())?;
                self.partial_solver
                    .analyze(pressure.pattern())
                    .map_err(|e| e.to_string())?;
                partial_pressure = Some(pressure);
                if let Some(old_grid) = grid.replace(subset) {
                    partial_scratch.recycle(old_grid);
                }
            }
        }
        unreachable!("the last sweep accepts the timestep")
    }
}

/// The start of a run with theta below one, `None` at theta one
/// ([`crate::boundary::initial_stage`]).
pub(super) fn off_centred_start(
    theta: f64,
    area: &FlowArea,
    lines: &[BoundaryLine],
) -> Option<(Vec<f64>, Vec<f64>)> {
    (theta != 1.0).then(|| {
        let stage = crate::boundary::initial_stage(&area.mesh, lines);
        (stage, vec![0.0; area.mesh.faces.len()])
    })
}

/// The face velocity a step is averaged at: `weight` of the new velocity and the rest of the old
/// one. Continuity takes it at theta, the native face Courant number at one half.
pub(super) fn mean_velocity(weight: f64, new: f64, old: f64) -> f64 {
    weight * new + (1.0 - weight) * old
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
    use super::native_gravity;
    use super::{SweepFace, add_rain, legacy_boundary_face_stage, mean_velocity};

    #[test]
    fn a_breach_cut_cannot_reuse_or_poison_the_uncut_friction_power() {
        let mut memo = super::SweFaceMemo {
            bits: 12.0_f64.to_bits(),
            radius: 2.0,
            ..super::EMPTY_FACE_MEMO
        };
        let power = |r| crate::native_pow::pow(r, 4.0 / 3.0);
        // The face is cut at the same stage, before or after the first ordinary lookup.
        assert_eq!(memo.friction_power(3.0, true), power(3.0));
        assert!(memo.radius_pow.is_nan());
        assert_eq!(memo.friction_power(2.0, true), power(2.0));
        for radius in [3.0, 3.5, 4.0, 2.0] {
            assert_eq!(memo.friction_power(radius, true), power(radius));
            assert_eq!(memo.radius_pow, power(2.0));
        }
    }

    // EastGalvBay p08, Coast13: the first reported velocity out of rest
    // is theta times the solved velocity. Check the old carry on step two.
    #[cfg(feature = "faer")]
    #[test]
    fn a_stage_line_reports_the_transport_mean_after_the_terminal_fit() {
        use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine, Hydrograph};
        use crate::swe_elm::test_strip::{EAST, FACES, Plan, strip};
        let (plan, area) = (Plan::new("stage-transport"), strip());
        let lines = [BoundaryLine {
            name: "Tide".into(),
            kind: BoundaryKind::Stage {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![2.0, 1.0]),
                use_initial_stage: false,
            },
            faces: vec![BoundaryFace {
                index: EAST,
                fraction: 1.0,
            }],
        }];
        let mut engine = plan.engine_with(&area, &lines);
        let controls = super::StepControls {
            seconds: 0.25,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        engine.theta = 0.6;
        for sample in [0.25, 0.5] {
            let old = engine.carry_velocity[EAST];
            engine.step(sample, None, controls).unwrap();
            // All cells of this small strip are selected on every sweep.
            assert_eq!(engine.scratch.pressure_faces.len(), FACES);
            let term = &engine.scratch.pressure_faces[EAST];
            let stages = engine.face_meta[EAST]
                .cells
                .map(|i| engine.state.stage[i as usize]);
            let solved = term
                .momentum
                .velocity(stages, engine.gravity * (0.6 * controls.seconds));
            let mean = 0.6 * solved + 0.4 * old;
            assert!((mean - solved).abs() > 1e-8);
            assert_eq!(engine.state.normal_velocity[EAST], mean);
            assert_eq!(engine.output_discharge()[EAST], mean * term.area);
        }
    }

    /// Theta 0.6: the solved velocity takes 0.4 of the old gradient (in B) and 0.6 of the new one,
    /// the carried velocity the new one alone.
    #[test]
    fn the_carried_velocity_takes_the_whole_new_gradient() {
        let (theta, gravity_step, inverse_distance) = (0.6, 64.0, 0.125);
        let (old, new) = ([2.0, 1.0], [1.5, 1.0]);
        // Upper stage on the negative side drives a positive velocity.
        let push = |stage: [f64; 2]| gravity_step * (stage[0] - stage[1]) * inverse_distance;
        let mut face = SweepFace::EMPTY;
        face.departure = 3.0;
        face.momentum.b = 3.0 + (1.0 - theta) * push(old);
        face.momentum.inverse_distance = inverse_distance;
        face.momentum.gamma = 0.5;
        let solved = face.momentum.velocity(new, theta * gravity_step);
        let carried = face.whole_gradient_velocity(new, gravity_step);
        assert!((carried - 0.5 * (3.0 + push(new))).abs() < 1e-12);
        let mean = (1.0 - theta) * push(old) + theta * push(new);
        assert!((solved - 0.5 * (3.0 + mean)).abs() < 1e-12);
        // Steady stages leave no difference.
        let steady = face.momentum.velocity(old, theta * gravity_step);
        assert!((steady - face.whole_gradient_velocity(old, gravity_step)).abs() < 1e-12);
    }

    #[test]
    fn the_mean_velocity_weights_the_new_end_of_the_step() {
        assert_eq!(mean_velocity(1.0, 3.0, -7.0), 3.0);
        assert_eq!(mean_velocity(0.75, 4.0, 8.0), 5.0);
        // A face that starts from rest has half its new velocity's Courant number.
        assert_eq!(mean_velocity(0.5, 6.0, 0.0), 3.0);
    }

    /// ND-3: an SI plan solves with the plan's gravity times the feet in a metre; a US Customary
    /// plan keeps the plan's value to the bit.
    #[test]
    fn an_si_plan_solves_with_the_plan_gravity_converted_to_feet() {
        let plan = 32.174_05_f32;
        assert_eq!(native_gravity(plan, false).to_bits(), plan.to_bits());
        let si = native_gravity(plan, true);
        assert_eq!(si.to_bits(), ((f64::from(plan) * 3.28084) as f32).to_bits());
        assert!((f64::from(si) - 105.5579).abs() < 1e-3, "{si}");
    }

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
