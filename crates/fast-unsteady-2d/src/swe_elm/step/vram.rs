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
//! A run whose outputs the device keeps itself ([`SweElm::start_resident_steps`]) reads back only
//! the stages and face values needed for boundaries and reference output. The host
//! state is then that of the last [`SweElm::sync_state`] everywhere else.
//!
//! On a step coupled to a storage-area connection the host evaluates the structure, prescribes
//! its flows on the connection faces and names the structure's perimeter faces; the connection
//! velocities it records after the step go back to the device before the next one. A crest under
//! tail water reads the section stages of its tail-water faces in the accepted sweep; the host
//! forms them from the cell stages that sweep started from, which it reads back with the state.
//!
//! Shear tracking optionally retains three friction inputs per face. Legacy rules
//! require hybrid pressure solves. A changing mesh crest (an open same-mesh breach)
//! uploads its cut faces' crest tables to the device (`fu_gpu_swe_set_cut_faces`)
//! before the step that reads them, in the order the breach cut them.

use super::{MINIMUM_RADIUS, StepControls, StepOutcome, SweElm, interior_face_hydraulics};
use crate::dw::iteration_record;
use crate::geometry::FlowArea;
use crate::swe_elm::boundary::{PrescribedFace, Prescription};
use crate::swe_elm::partial::PartialGrid;
use std::sync::Arc;

use fast_unsteady_gpu_dw_cuda::{
    CudaSweBoundaryFace, GpuVramSweSession, IoRing, SWE_BC_CONNECTION, SWE_BC_FLOW, SWE_BC_NORMAL,
    SWE_BC_STAGE, SweEnvelope, SweSnapshotLayout, SweVramControls, SweVramMesh, SweVramState,
    SweWatch, options as gpu_amg_options,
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
    drag_active: bool,
    pending_faces: Vec<i32>,
    pending_velocity: Vec<f64>,
    /// The cut faces last uploaded (`fu_gpu_swe_set_cut_faces`), compared each step.
    cut_uploaded: Vec<crate::forcing::CutFace>,
    resident: Option<Resident>,
}

/// The cells and faces a resident run reads after each step.
struct Resident {
    cells: Vec<usize>,
    faces: Vec<usize>,
    watch: SweWatch,
    /// Whether the device has stepped since the host state was read.
    behind: bool,
}

/// What the host side of a device step changes and the next one reads.
pub(in crate::swe_elm) struct DeviceStart {
    boundaries: super::BoundaryHistory,
    /// The watched stages, and the velocities and carried velocities of the watched faces, of a
    /// resident run, and whether the host state was behind; `None` when every step is read back.
    resident: Option<(Vec<f64>, Vec<[f64; 2]>, bool)>,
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

/// The flat `fu_gpu_swe_set_cut_faces` arguments of the given cut faces, in order:
/// face indices, the end row of each face, and every crest row (4 floats per row).
/// The flat u_gpu_swe_set_cut_faces arguments: faces, row ends, crest rows.
type CutFaceArrays = (Vec<i32>, Vec<i32>, Vec<f32>);

fn cut_face_arrays(cut_faces: &[crate::forcing::CutFace]) -> Result<CutFaceArrays, String> {
    let mut faces = Vec::with_capacity(cut_faces.len());
    let mut row_ends = Vec::with_capacity(cut_faces.len());
    let mut rows: Vec<f32> = Vec::new();
    for cut in cut_faces {
        faces.push(index(cut.face)?);
        for row in &cut.curve {
            rows.extend_from_slice(row);
        }
        row_ends.push(
            i32::try_from(rows.len() / 4)
                .map_err(|_| format!("{TAG}: the cut-face tables exceed the i32 row range"))?,
        );
    }
    Ok((faces, row_ends, rows))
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

// Point::sample traverses the original cell ring (including walls). Only
// transfer order changes when points share a face or overlap a reference line.
fn extend_reference_watch(
    area: &FlowArea,
    locations: &crate::reference_output::Locations,
    section_faces: impl Iterator<Item = usize>,
    cells: &mut Vec<usize>,
    faces: &mut Vec<usize>,
) {
    let mesh = &area.mesh;
    for point in &locations.points {
        cells.push(point.cell);
        faces.extend(mesh.cell_faces(point.cell).iter().map(|e| e.face));
    }
    // track_sections may request more faces than the output lines name.
    for face in section_faces {
        faces.push(face);
        cells.extend(
            mesh.faces[face]
                .cells
                .into_iter()
                .filter(|&c| c < mesh.physical_cell_count),
        );
    }
}

struct Prefix {
    state: Option<fast_unsteady_gpu_dw_cuda::GpuSweSnapshot>,
    history: crate::swe_elm::boundary::GpuBoundaryHistory,
    manifest: crate::swe_elm::warmup_fork::Manifest,
    key: String,
}

/// Scoped to one CLI ensemble of a single immutable plan. Rain scaling only affects
/// the main time loop. Never reuse the scope for a different plan or forcing.
#[derive(Default, Clone)]
pub struct GpuWarmup(Arc<std::sync::OnceLock<Result<Prefix, String>>>);

thread_local! {
    static FORK: std::cell::RefCell<Option<GpuWarmup>> = const { std::cell::RefCell::new(None) };
}

impl GpuWarmup {
    /// Scope one storm's solve to this ensemble, including panic cleanup.
    pub fn run<T>(&self, solve: impl FnOnce() -> T) -> T {
        struct Restore(Option<GpuWarmup>);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORK.set(self.0.take());
            }
        }
        let _restore = Restore(FORK.replace(Some(self.clone())));
        solve()
    }

    pub(crate) fn current() -> Option<Self> {
        FORK.with_borrow(Clone::clone)
    }

    /// Only the builder can have a partially advanced engine on failure. Every
    /// follower still has its initial state and can execute its own full warm-up.
    fn prefix(
        &self,
        build: impl FnOnce() -> Result<Prefix, String>,
    ) -> Result<Option<(&Prefix, bool)>, String> {
        let mut leader = false;
        let saved = self.0.get_or_init(|| {
            leader = true;
            build()
        });
        match saved {
            Ok(prefix) => Ok(Some((prefix, leader))),
            Err(error) if leader => Err(error.clone()),
            Err(_) => Ok(None),
        }
    }

    pub(crate) fn share(
        &self,
        engine: &mut SweElm<'_>,
        steps: usize,
        controls: StepControls,
        ramp_hours: f64,
        manifest: crate::swe_elm::warmup_fork::Manifest,
    ) -> Result<bool, String> {
        let key = manifest.key();
        let mut offered = Some(manifest);
        let Some((saved, leader)) = self.prefix(|| {
            // Replay the final step in each storm. Its boundary samples and iteration
            // record feed the first output block.
            for step in 1..steps {
                let weight = crate::model::ramp_weight(step, controls.seconds, ramp_hours);
                engine.step(0.0, Some(weight), controls)?;
            }
            let dev = engine
                .device
                .as_mut()
                .ok_or("SWE fork requires a CUDA session")?;
            // An accepted prefix can still have unshareable solver history.
            // Its builder continues from here. Only the followers start cold.
            let state = dev.session.try_export_state()?;
            if state.is_some() {
                eprintln!("[gpu-swe-fork] exported {} warm-up steps", steps - 1);
            } else {
                eprintln!("[gpu-swe-fork] solver history requires independent warm-ups");
            }
            Ok(Prefix {
                state,
                manifest: offered.take().expect("single prefix builder"),
                key: key.clone(),
                history: engine.boundaries.gpu_history(),
            })
        })?
        else {
            return Ok(false);
        };
        // The digest is a prefilter. A collision must never authorize an import.
        if !leader && (saved.key != key || offered.as_ref() != Some(&saved.manifest)) {
            return Ok(false);
        }
        if !leader {
            let dev = engine
                .device
                .as_mut()
                .ok_or("SWE fork requires a CUDA session")?;
            let Some(state) = &saved.state else {
                return Ok(false);
            };
            dev.session.import_state(state)?;
            engine.read_device_state()?;
            engine.boundaries.restore_gpu_history(&saved.history);
            eprintln!("[gpu-swe-fork] restored {} warm-up steps", steps - 1);
        }
        Ok(true)
    }
}

impl SweElm<'_> {
    /// Called only for device runs when shear stress was not requested.
    pub(crate) fn omit_device_friction_output(&mut self) {
        self.output_friction = None;
    }

    /// Run every later step of this engine on the CUDA device, starting from its current state.
    /// Call it after the output tracking is set up; it refuses an engine whose plan uses a
    /// feature the device does not carry.
    pub(crate) fn enable_device(&mut self) -> Result<(), String> {
        self.check_device_features()?;
        let input = self.shared_device_mesh()?;
        let mut session = GpuVramSweSession::new(
            &input,
            &self.state.stage,
            &self.carry_velocity,
            *gpu_amg_options(),
        )
        .map_err(|e| format!("{TAG}: {e}"))?;
        if self.theta != 1.0 {
            session
                .set_theta(self.theta)
                .map_err(|e| format!("{TAG}: {e}"))?;
        }
        if self.output_sections.is_some() && !session.has_sections() {
            return unsupported("section output with a plugin lacking fu_gpu_swe_read_sections");
        }
        self.device = Some(Device {
            session,
            accepted: SweVramState::default(),
            faces: Vec::new(),
            structure: Vec::new(),
            drag_active: false,
            pending_faces: Vec::new(),
            pending_velocity: Vec::new(),
            cut_uploaded: Vec::new(),
            resident: None,
        });
        Ok(())
    }

    /// Whether the active CUDA session's loaded plugin exports `fu_gpu_swe_set_theta`.
    pub(crate) fn device_has_set_theta(&self) -> bool {
        self.device
            .as_ref()
            .is_none_or(|device| device.session.has_set_theta())
    }

    /// Forward an updated implicit weight to the active CUDA session (e.g. when transitioning
    /// from warm-up steps at `theta = 1.0` to the main run at `theta < 1.0`).
    pub(super) fn set_device_theta(&mut self, theta: f64) -> Result<(), String> {
        let Some(device) = self.device.as_mut() else {
            return Ok(());
        };
        device
            .session
            .set_theta(theta)
            .map_err(|e| format!("{TAG}: {e}"))
    }

    /// Keep what every later device step changes, so that [`Self::undo_device_step`] can take the
    /// session back to the start of its last one.
    pub(in crate::swe_elm) fn keep_device_start(&mut self) -> Result<(), String> {
        let session = self.device_session()?;
        if !session.can_undo() {
            return unsupported(&format!(
                "redoing a step in smaller pieces with a plugin lacking fu_gpu_swe_undo_step \
                 (use the plugin of this release or {})",
                crate::route::FOLLOW_RAS_EXACTLY_FLAG
            ));
        }
        session.keep_start().map_err(|e| format!("{TAG}: {e}"))
    }

    pub(super) fn device_start(&self) -> Option<DeviceStart> {
        let device = self.device.as_ref()?;
        let resident = device.resident.as_ref().map(|resident| {
            let stage = |&cell: &usize| self.state.stage[cell];
            let velocity =
                |&face: &usize| [self.state.normal_velocity[face], self.carry_velocity[face]];
            (
                resident.cells.iter().map(stage).collect(),
                resident.faces.iter().map(velocity).collect(),
                resident.behind,
            )
        });
        Some(DeviceStart {
            boundaries: self.boundaries.history(),
            resident,
        })
    }

    /// Forget the last device step, which `start` was taken before.
    pub(super) fn undo_device_step(&mut self, start: DeviceStart) -> Result<(), String> {
        let undone = self.device_session()?.undo_step();
        undone.map_err(|e| format!("{TAG}: {e}"))?;
        self.boundaries.set_history(&start.boundaries);
        let Some((stages, velocities, behind)) = start.resident else {
            // The read-back of the step left the state before it in the exchanged buffers.
            self.adopt_accepted();
            return Ok(());
        };
        let resident = (self.device.as_mut()).and_then(|device| device.resident.as_mut());
        let resident = resident.ok_or_else(|| format!("{TAG}: no resident run"))?;
        resident.behind = behind;
        for (&cell, stage) in resident.cells.iter().zip(stages) {
            self.state.stage[cell] = stage;
        }
        for (&face, [velocity, carry]) in resident.faces.iter().zip(velocities) {
            self.state.normal_velocity[face] = velocity;
            self.carry_velocity[face] = carry;
            self.reported_velocity[face] = carry;
        }
        Ok(())
    }

    /// Leave the state on the device from the next step on; false when the plugin cannot. The
    /// caller asks for the full state ([`Self::sync_state`]) before it reads any of it, and
    /// steps the engine without a storage-area connection.
    pub(in crate::swe_elm) fn start_resident_steps(
        &mut self,
        locations: Option<&crate::reference_output::Locations>,
    ) -> Result<bool, String> {
        let mesh = &self.area.mesh;
        let (mut cells, mut faces) = (Vec::new(), Vec::new());
        for face in self.boundaries.faces() {
            cells.push(face.cell);
            if matches!(face.prescription, Prescription::Stage) {
                faces.push(face.index);
            }
        }
        let points = locations.is_some_and(|loc| !loc.points.is_empty());
        let sections = self.output_sections.is_some();
        if self.output_face_stage.is_some()
            || self.output_friction.is_some()
            || sections != locations.is_some()
            || (!sections && !self.reference_stages.is_empty())
        {
            return Ok(false);
        }
        if let Some(locations) = locations {
            extend_reference_watch(
                self.area,
                locations,
                self.reference_stages.keys().copied(),
                &mut cells,
                &mut faces,
            );
        }
        cells.sort_unstable();
        cells.dedup();
        faces.sort_unstable();
        faces.dedup();
        debug_assert!(cells.iter().all(|&cell| cell < mesh.physical_cell_count));
        let ids = |list: &[usize]| {
            list.iter()
                .map(|&id| index(id))
                .collect::<Result<Vec<_>, _>>()
        };
        let (cell_ids, face_ids) = (ids(&cells)?, ids(&faces)?);
        let Some(device) = self.device.as_mut() else {
            return Ok(false);
        };
        if !device.session.has_io() {
            return Ok(false);
        }
        if points {
            if !device
                .session
                .set_reference_watch(&cell_ids, &face_ids)
                .map_err(|e| format!("{TAG}: {e}"))?
            {
                return Ok(false);
            }
        } else if sections {
            if !device.session.has_line_watch() {
                return Ok(false);
            }
            device
                .session
                .set_line_watch(&cell_ids, &face_ids)
                .map_err(|e| format!("{TAG}: {e}"))?;
        } else {
            device
                .session
                .set_watch(&cell_ids, &face_ids)
                .map_err(|e| format!("{TAG}: {e}"))?;
        }
        device.resident = Some(Resident {
            cells,
            faces,
            watch: SweWatch::default(),
            behind: false,
        });
        Ok(true)
    }

    /// Read the state back after every step again.
    pub(in crate::swe_elm) fn stop_resident_steps(&mut self) -> Result<(), String> {
        self.sync_state()?;
        if let Some(device) = &mut self.device
            && device.resident.is_some()
        {
            device
                .session
                .clear_watch()
                .map_err(|e| format!("{TAG}: {e}"))?;
            device.resident = None;
        }
        Ok(())
    }

    /// Bring the host state up to the last accepted step.
    pub(in crate::swe_elm) fn sync_state(&mut self) -> Result<(), String> {
        let behind = |device: &mut Device| {
            let resident = device.resident.as_mut()?;
            Some(std::mem::take(&mut resident.behind))
        };
        if self.device.as_mut().and_then(behind) == Some(true) {
            self.read_device_state()?;
        }
        Ok(())
    }

    fn read_device_state(&mut self) -> Result<(), String> {
        self.device_session()?;
        if let Some(device) = &mut self.device {
            device
                .session
                .read_state(&mut device.accepted)
                .map_err(|e| format!("{TAG}: {e}"))?;
        }
        self.adopt_accepted();
        Ok(())
    }

    /// Take over the state just read back.
    fn adopt_accepted(&mut self) {
        let Some(device) = &mut self.device else {
            return;
        };
        let accepted = &mut device.accepted;
        // The buffers go round: the next read-back overwrites what it gets here.
        std::mem::swap(&mut self.state.stage, &mut accepted.stage);
        std::mem::swap(
            &mut self.state.normal_velocity,
            &mut accepted.normal_velocity,
        );
        std::mem::swap(&mut self.carry_velocity, &mut accepted.carry_velocity);
        std::mem::swap(
            &mut self.outer_reference_stage,
            &mut accepted.reference_stage,
        );
        let carry = &self.carry_velocity;
        self.reported_velocity.resize(carry.len(), 0.0);
        crate::par::each_run(
            self.workers.as_deref(),
            crate::par::Cost::Light,
            &mut self.reported_velocity,
            |start, run| run.copy_from_slice(&carry[start..start + run.len()]),
        );
    }

    fn device_session(&mut self) -> Result<&mut GpuVramSweSession, String> {
        self.device
            .as_mut()
            .map(|device| &mut device.session)
            .ok_or_else(|| format!("{TAG}: no device session"))
    }

    pub(in crate::swe_elm) fn start_envelope(
        &mut self,
        seed: &mut SweEnvelope,
    ) -> Result<(), String> {
        let session = self.device_session()?;
        session.envelope_start(seed).map_err(|e| e.to_string())
    }

    pub(in crate::swe_elm) fn update_envelope(&mut self, days: f32) -> Result<(), String> {
        let session = self.device_session()?;
        session.envelope_update(days).map_err(|e| e.to_string())
    }

    pub(in crate::swe_elm) fn read_envelope(
        &mut self,
        out: &mut SweEnvelope,
    ) -> Result<(), String> {
        let session = self.device_session()?;
        session.envelope_read(out).map_err(|e| e.to_string())
    }

    pub(in crate::swe_elm) fn output_ring(&mut self) -> Result<IoRing, String> {
        self.device_session()?.io_ring().map_err(|e| e.to_string())
    }

    pub(in crate::swe_elm) fn output_layout(&self) -> SweSnapshotLayout {
        SweSnapshotLayout {
            cells: self.area.mesh.cells.len(),
            faces: self.area.mesh.faces.len(),
        }
    }

    /// Queue the accepted stage of every cell and velocity of every face into `ring`.
    pub(in crate::swe_elm) fn queue_output(&mut self, ring: &IoRing) -> Result<u64, String> {
        let session = self.device_session()?;
        session.snapshot(ring).map_err(|e| e.to_string())
    }

    /// Refuse, by name, what this engine uses and the device does not carry.
    pub(super) fn check_device_features(&self) -> Result<(), String> {
        let mesh = &self.area.mesh;
        if mesh.legacy_swe {
            return unsupported("the HEC-RAS 6.6 SWE rules");
        }
        let mut seen = vec![false; mesh.faces.len()];
        for face in self.boundaries.faces() {
            if std::mem::replace(&mut seen[face.index], true) {
                return unsupported("a face shared by two boundary lines");
            }
        }
        Ok(())
    }

    /// [`Self::device_mesh`]: the copy another session of this area is being created from, or a
    /// new one. The area fixes everything in it but the plan's gravity and equation set.
    fn shared_device_mesh(&self) -> Result<Arc<SweVramMesh>, String> {
        let mut slot = self
            .area
            .derived()
            .swe_upload
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mesh_key = Arc::downgrade(&self.area.mesh);
        let face_key = Arc::downgrade(&self.area.tables.face_area);
        if slot.mesh.ptr_eq(&mesh_key)
            && slot.faces.ptr_eq(&face_key)
            && let Some(mesh) = slot.upload.upgrade().filter(|mesh| {
                mesh.gravity.to_bits() == self.gravity.to_bits()
                    && mesh.local_inertia == self.local_inertia
            })
        {
            return Ok(mesh);
        }
        let mesh = Arc::new(self.device_mesh()?);
        *slot = crate::geometry::SweUpload {
            mesh: mesh_key,
            faces: face_key,
            upload: Arc::downgrade(&mesh),
        };
        Ok(mesh)
    }

    /// The mesh, tables and stencils in the flat layout of the device engine.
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
                out.tab_geom.extend_from_slice(&row[..3]);
                out.tab_n.push(row[3]);
            }
            out.face_tab_ptr.push(index(out.tab_n.len())?);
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
            } else if self.device.as_ref().is_some_and(|d| d.resident.is_some()) {
                // The host does not hold the previous stages. The device makes the same selection
                // and opens on the full grid where the host's is not partial.
                open_partial = true;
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
        // A breach that opened since the last step changed the crest tables of its
        // cut faces: hand the device the new tables before this step reads them.
        if self.cut_faces != device.cut_uploaded {
            if !device.session.has_cut_faces() {
                return unsupported(
                    "a changing mesh crest (same-mesh breach) with a plugin lacking \
                     fu_gpu_swe_set_cut_faces",
                );
            }
            let (faces, row_ends, rows) = cut_face_arrays(&self.cut_faces)?;
            device
                .session
                .set_cut_faces(&faces, &row_ends, &rows)
                .map_err(|e| format!("{TAG}: {e}"))?;
            device.cut_uploaded.clone_from(&self.cut_faces);
        }
        device.structure.clear();
        for &face in connection_faces.into_iter().flatten() {
            device.structure.push(index(face)?);
        }
        device.faces.clear();
        for face in boundary.iter() {
            if face.zero_slope {
                return Err(format!(
                    "{TAG}: an energy slope of 0 for distributing the flow is not in the device step"
                ));
            }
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
        if self.coriolis != 0.0
            || self.wind.is_some()
            || self.output_friction.is_some()
            || device.drag_active
            || self.floor_flow_ghosts
            || !self.roughness_factor.is_empty()
        {
            // Project the Rust rotation on the two unit vectors once per step.
            let rotate = |uv| {
                crate::swe_elm::coriolis_normal_velocity(uv, 1.0, controls.seconds, self.coriolis)
            };
            let rotation = [rotate([1.0, 0.0]), rotate([0.0, 1.0])];
            let wind = self
                .wind
                .as_ref()
                .filter(|_| warmup_ramp.is_none())
                .map_or([0.0; 2], |w| w.kinematic_stress(sample_seconds));
            device
                .session
                .set_momentum(
                    rotation,
                    wind,
                    self.floor_flow_ghosts,
                    &self.roughness_factor,
                    self.output_friction.is_some(),
                )
                .map_err(|e| format!("{TAG}: {e}"))?;
            device.drag_active = !self.roughness_factor.is_empty();
        }
        let (out, normal_stage) = device
            .session
            .step(device_controls, &device.faces, rain, structure)
            .map_err(|e| format!("{TAG}: {e}"))?;
        crate::step_stats::device(out.pressure_solves, out.krylov_iters, out.solve_ms);
        if let Some(resident) = &mut device.resident {
            if connection_faces.is_some() {
                return Err(format!(
                    "{TAG}: a coupled step cannot leave its state resident"
                ));
            }
            resident.behind = true;
            device
                .session
                .read_watch(&mut resident.watch)
                .map_err(|e| format!("{TAG}: {e}"))?;
        } else {
            device
                .session
                .read_state(&mut device.accepted)
                .map_err(|e| format!("{TAG}: {e}"))?;
        }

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
            } else if face.zero_flow_stage.is_some() {
                if !stage.is_finite() {
                    return Err(format!(
                        "{TAG}: no accepted stage for zero-flow face {}",
                        face.index
                    ));
                }
                face.zero_flow_stage = Some(stage as f32);
            }
        }
        if let Some(resident) = &device.resident
            && let Some(sections) = &mut self.output_sections
        {
            // sync_state swaps these buffers, including an initially empty one.
            let sweep = &mut device.accepted.reference_stage;
            sweep.resize(self.state.stage.len(), 0.0);
            for (&cell, &z) in resident.cells.iter().zip(&resident.watch.reference) {
                sweep[cell] = z;
            }
            for (i, &face) in resident.faces.iter().enumerate() {
                let area = resident.watch.area[i];
                sections[face] = area;
                if let Some(&carry) = resident.watch.carry.get(i) {
                    self.carry_velocity[face] = carry;
                    self.reported_velocity[face] = carry;
                }
                self.output_discharge[face] = resident.watch.velocity[i] * area;
            }
        }
        // Use pre-adoption stages for reference lines. Prescribed discharges
        // override the watched velocity times area below, in host order.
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
        if device.resident.is_none()
            && let Some(sections) = &mut self.output_sections
        {
            device
                .session
                .read_sections(sections, self.output_friction.as_deref_mut())
                .map_err(|e| format!("{TAG}: {e}"))?;
            // Preserve the host order: normal velocity times area first, followed
            // by the prescribed discharges below. The carried velocity differs.
            for ((flow, &v), &section) in self
                .output_discharge
                .iter_mut()
                .zip(&accepted.normal_velocity)
                .zip(sections.iter())
            {
                *flow = v * section;
            }
        }
        if let Some(stages) = &mut self.output_face_stage {
            // Index only for requested face output. Avoid a boundary search per face.
            let mut prescribed = vec![None; stages.len()];
            let mut structure = vec![false; stages.len()];
            for face in boundary.iter() {
                prescribed[face.index] = Some(face);
            }
            for &face in connection_faces.into_iter().flatten() {
                structure[face] = true;
            }
            for (face, stage) in stages.iter_mut().enumerate() {
                *stage = accepted_section_stage(
                    area,
                    face,
                    prescribed[face],
                    structure[face],
                    &self.state.stage,
                    &accepted.reference_stage,
                );
            }
        }
        // Accepted stage and reference stage of the correction cell of a resident step.
        let mut correction = None;
        if let Some(resident) = &device.resident {
            for (&cell, &stage) in resident.cells.iter().zip(&resident.watch.stage) {
                self.state.stage[cell] = stage;
            }
            for (&face, &velocity) in resident.faces.iter().zip(&resident.watch.velocity) {
                self.state.normal_velocity[face] = velocity;
            }
            correction = Some(resident.watch.correction);
        } else {
            self.adopt_accepted();
        }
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
            let [stage, reference] = correction
                .unwrap_or_else(|| [self.state.stage[cell], self.outer_reference_stage[cell]]);
            diagnostic.trimmed_correction = Some((stage - reference.max(invert)).abs() as f32);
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
    use crate::boundary::{BoundaryFace, BoundaryKind, BoundaryLine, Hydrograph};
    use crate::swe_elm::test_strip::{CELLS, EAST, FACES, Plan, WEST, strip};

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

    /// Section tracking uses an optional export. Shear needs extra momentum inputs.
    #[test]
    fn sections_and_optional_friction_are_admitted() {
        let (plan, area) = (Plan::new("admission"), strip());
        let mut crest = plan.engine(&area);
        crest.track_reference_stages(CREST_FACES.into_iter());
        assert_eq!(crest.check_device_features(), Ok(()));

        let mut reference_line = plan.engine(&area);
        reference_line.track_sections([1].into_iter());
        let mut face_outputs = plan.engine(&area);
        face_outputs.track_face_outputs();
        assert_eq!(reference_line.check_device_features(), Ok(()));
        assert_eq!(face_outputs.check_device_features(), Ok(()));
        face_outputs.omit_device_friction_output();
        assert_eq!(face_outputs.check_device_features(), Ok(()));
    }

    #[test]
    #[ignore = "requires a CUDA device and the section readback extension"]
    fn vram_accepted_sections_and_discharge_match_faer() {
        let (plan, area, lines) = (Plan::new("section-readback"), strip(), outlet());
        let [mut host, mut gpu] = [(); 2].map(|()| plan.engine_with(&area, &lines));
        for engine in [&mut host, &mut gpu] {
            engine.track_sections(CREST_FACES.into_iter());
            engine.track_face_outputs();
        }

        gpu.enable_device().unwrap();
        for k in 1..=5 {
            step(&mut host, k);
            step(&mut gpu, k);
            let shear = |e: &SweElm<'_>| e.output_shear_stress(|_| None).unwrap();
            for (a, b) in shear(&host).iter().zip(shear(&gpu)) {
                assert!((a - b).abs() < 1e-4, "shear, step {k}: {a} vs {b}");
            }
            for (left, right) in [
                (host.output_sections(), gpu.output_sections()),
                (host.output_discharge(), gpu.output_discharge()),
                (
                    host.output_face_stage().unwrap(),
                    gpu.output_face_stage().unwrap(),
                ),
            ] {
                assert_eq!(left.len(), right.len());
                for (a, b) in left.iter().zip(right) {
                    assert!((a - b).abs() < 1e-4, "step {k}: {a} vs {b}");
                }
            }
        }
    }

    /// A hydrograph line over the west and outlet walls that carries `flow` cfs.
    fn inflow(flow: f32) -> [BoundaryLine; 1] {
        [BoundaryLine {
            name: "Inflow".into(),
            kind: BoundaryKind::Flow {
                series: Hydrograph::from_points(vec![0.0, 1.0], vec![flow, flow]),
                energy_slope: 0.001,
            },
            faces: [WEST, OUTLET]
                .map(|index| BoundaryFace {
                    index,
                    fraction: 1.0,
                })
                .to_vec(),
        }]
    }

    fn zero_flow_stages(engine: &SweElm<'_>) -> Vec<Option<f32>> {
        engine
            .boundary_samples()
            .flat_map(|(_, faces)| faces.iter().map(|face| face.zero_flow_stage))
            .collect()
    }

    /// The faces of a line with zero flow report the last sweep's boundary section stage: midway
    /// between the start-of-step stage and the stage of the first cell, here the cell of both.
    #[test]
    fn a_zero_flow_line_reports_the_last_sweeps_section_stage() {
        let (plan, area) = (Plan::new("zero-flow"), strip());
        let lines = inflow(0.0);
        let mut engine = plan.engine_with(&area, &lines);
        for k in 1..=20 {
            let previous = engine.state().stage[0];
            step(&mut engine, k);
            let middle = 0.5 * (previous + engine.state().stage[0]);
            for stage in zero_flow_stages(&engine) {
                let stage = f64::from(stage.expect("a zero-flow face"));
                assert!((stage - middle).abs() < 1e-5, "step {k}: {stage}, {middle}");
            }
        }
        let lines = inflow(3.0);
        let mut engine = plan.engine_with(&area, &lines);
        step(&mut engine, 1);
        assert_eq!(zero_flow_stages(&engine), [None, None]);
    }

    #[test]
    #[ignore = "requires a CUDA device and the momentum extension"]
    fn vram_coriolis_wind_and_bridge_drag_match_faer() {
        let (plan, area, lines) = (Plan::new("vram-forcing"), strip(), outlet());
        for case in 0..4 {
            let [mut host, mut gpu] = [(); 2].map(|()| plan.engine_with(&area, &lines));
            for engine in [&mut host, &mut gpu] {
                if case == 0 || case == 3 {
                    engine.coriolis = -0.0001;
                }
                if case == 1 || case == 3 {
                    engine.wind = Some(crate::wind::Wind::test_record());
                }
                if case >= 2 {
                    engine.floor_flow_ghosts = true;
                }
            }
            gpu.enable_device().unwrap();
            for k in 1..=8 {
                for engine in [&mut host, &mut gpu] {
                    if case >= 2 && k < 5 {
                        engine.set_roughness_factors(&[(1, 1.8)]);
                    } else {
                        engine.set_roughness_factors(&[]);
                    }
                    step(engine, k);
                }
                for (a, b) in host.state().stage.iter().zip(&gpu.state().stage) {
                    assert!((a - b).abs() < 1e-5, "case {case}, step {k}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA device and the AGMG plugin"]
    fn vram_hybrid_pressure_tracks_faer_with_coriolis_and_structure_inflow() {
        use fast_unsteady_gpu_dw_cuda::{GpuAmgOptions, GpuAmgSpdSolver};
        let (plan, area, lines) = (Plan::new("hybrid-pressure"), strip(), outlet());
        let mut host = plan.engine_with(&area, &lines);
        let make = || {
            Box::new(GpuAmgSpdSolver::with_options(GpuAmgOptions {
                min_n: 1,
                ..Default::default()
            }))
        };
        let stage = (0..CELLS).map(|cell| 3.0 - 0.2 * cell as f64).collect();
        let mut hybrid = SweElm::new_from(
            &plan.1,
            &area,
            &lines,
            make(),
            make(),
            Some((stage, vec![0.0; FACES])),
            false,
        )
        .unwrap();
        for engine in [&mut host, &mut hybrid] {
            engine.coriolis = 0.0001;
            engine.track_reference_stages(CREST_FACES.into_iter());
            engine.track_face_outputs();
        }
        let before = fast_unsteady_gpu_dw_cuda::stats().solves;
        for k in 1..=5 {
            step(&mut host, k);
            step(&mut hybrid, k);
            for face in CREST_FACES {
                let (a, b) = (host.reference_stage(face), hybrid.reference_stage(face));
                assert!((a - b).abs() < 1e-5, "step {k}, face {face}: {a} and {b}");
            }
        }
        assert!(fast_unsteady_gpu_dw_cuda::stats().solves > before);
    }

    /// The device reports the same zero-flow stages. Runs where the CUDA plugin loads.
    #[test]
    fn the_device_reports_the_zero_flow_stages_of_the_host() {
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area) = (Plan::new("device-zero-flow"), strip());
        for (flow, reported) in [(0.0, true), (3.0, false)] {
            let lines = inflow(flow);
            let [mut host, mut device] = [(); 2].map(|()| plan.engine_with(&area, &lines));
            device.enable_device().unwrap();
            for k in 1..=20 {
                step(&mut host, k);
                step(&mut device, k);
                for (a, b) in zero_flow_stages(&host)
                    .into_iter()
                    .zip(zero_flow_stages(&device))
                {
                    assert_eq!((a.is_some(), b.is_some()), (reported, reported));
                    let (a, b) = (a.unwrap_or(0.0), b.unwrap_or(0.0));
                    assert!((a - b).abs() < 1e-5, "step {k}: {a} and {b}");
                }
            }
        }
    }

    /// An engine that leaves its state on the device gives, bit for bit, the boundary samples,
    /// iteration records, output rows, summary and final state of one read back every step. Runs
    /// where the CUDA plugin loads.
    #[test]
    fn a_resident_run_gives_the_bits_of_a_run_read_back_every_step() {
        for compact in [false, true] {
            compare_resident(compact, 1.0);
            compare_resident(compact, 0.6);
        }
    }

    /// Flow, normal-depth and stage lines under rain that comes and goes.
    fn open_ends() -> [BoundaryLine; 3] {
        let series = |from, to| Hydrograph::from_points(vec![0.0, 1.0], vec![from, to]);
        let line = |name: &str, kind, index| BoundaryLine {
            name: name.into(),
            kind,
            faces: vec![BoundaryFace {
                index,
                fraction: 1.0,
            }],
        };
        let (energy_slope, use_initial_stage) = (0.001, false);
        let flow = BoundaryKind::Flow {
            series: series(3.0, 90.0),
            energy_slope,
        };
        let stage = BoundaryKind::Stage {
            series: series(2.0, 1.0),
            use_initial_stage,
        };
        [
            line("In", flow, WEST),
            line("Out", BoundaryKind::NormalDepth { energy_slope }, OUTLET),
            line("Tide", stage, EAST),
        ]
    }

    #[test]
    fn off_centred_device_tracks_host_momentum_and_boundary_transport() {
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area, lines) = (Plan::new("theta-device"), strip(), open_ends());
        let controls = StepControls {
            seconds: 0.25,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        for theta in [0.5, f64::from(0.6_f32), 0.9] {
            let [mut host, mut gpu] = [(); 2].map(|()| {
                let mut engine = plan.engine_with(&area, &lines);
                engine.theta = theta;
                engine.floor_flow_ghosts = true;
                engine
            });
            gpu.enable_device().unwrap();
            for k in 1..=12 {
                let time = f64::from(k) * controls.seconds;
                for engine in [&mut host, &mut gpu] {
                    engine.step(time, None, controls).unwrap();
                }
                for (a, b) in host
                    .state
                    .stage
                    .iter()
                    .zip(&gpu.state.stage)
                    .chain(host.carry_velocity.iter().zip(&gpu.carry_velocity))
                {
                    assert!((a - b).abs() < 1e-5, "theta {theta} step {k}: {a} vs {b}");
                }
                assert!(
                    (host.output_discharge()[EAST] - gpu.output_discharge()[EAST]).abs() < 1e-4
                );
            }
            assert_ne!(gpu.output_discharge()[EAST], 0.0);
        }
    }

    /// Warm-up at theta = 1.0 followed by a mid-session transition to theta = 0.6 (the 138k-cell SWE plan):
    /// host `set_theta` transitions cleanly, and when the CUDA plugin is present the device tracks
    /// the host across the warm-up -> run theta switch including stage-line transport mean.
    #[test]
    fn warmup_to_run_theta_transition_matches_between_host_and_device() {
        let (plan, area, lines) = (Plan::new("theta-warmup-transition"), strip(), open_ends());
        let controls = StepControls {
            seconds: 0.25,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        let mut host = plan.engine_with(&area, &lines);
        host.theta = 1.0;
        host.floor_flow_ghosts = true;
        assert!(host.set_theta(0.4).is_err());
        assert!(host.set_theta(1.1).is_err());

        let has_gpu = fast_unsteady_gpu_dw_cuda::vram_swe_available();
        let mut gpu = has_gpu.then(|| {
            let mut engine = plan.engine_with(&area, &lines);
            engine.theta = 1.0;
            engine.floor_flow_ghosts = true;
            engine.enable_device().unwrap();
            engine
        });

        // 4 warm-up steps at theta = 1.0 (the 138k-cell plan takes 100 at warm_theta = 1.0).
        for step in 1..=4 {
            let weight = step as f32 / 4.0;
            host.step(0.0, Some(weight), controls).unwrap();
            if let Some(gpu) = gpu.as_mut() {
                gpu.step(0.0, Some(weight), controls).unwrap();
            }
        }
        // Switch from warm_theta = 1.0 to run_theta = 0.6 mid-session.
        let run_theta = f64::from(0.6_f32);
        host.set_theta(run_theta).unwrap();
        assert_eq!(host.theta, run_theta);
        if let Some(gpu) = gpu.as_mut() {
            gpu.set_theta(run_theta).unwrap();
            assert_eq!(gpu.theta, run_theta);
        }
        // Advance main-run steps at theta = 0.6 and check host vs device parity + non-trivial flow.
        for k in 1..=8 {
            let time = f64::from(k) * controls.seconds;
            host.step(time, None, controls).unwrap();
            if let Some(gpu) = gpu.as_mut() {
                gpu.step(time, None, controls).unwrap();
                for (a, b) in host
                    .state
                    .stage
                    .iter()
                    .zip(&gpu.state.stage)
                    .chain(host.carry_velocity.iter().zip(&gpu.carry_velocity))
                {
                    assert!((a - b).abs() < 1e-5, "post-warmup step {k}: {a} vs {b}");
                }
                assert!(
                    (host.output_discharge()[EAST] - gpu.output_discharge()[EAST]).abs() < 1e-4,
                    "stage-line discharge mismatch at step {k}"
                );
            }
        }
        assert_ne!(host.output_discharge()[EAST], 0.0);
    }

    #[test]
    fn shared_upload_requires_the_same_face_table_even_with_identical_mesh() {
        // Build the host images with both alive. No CUDA driver is needed.
        let (plan, area, lines) = (Plan::new("storm-upload"), strip(), open_ends());
        let mut other = area.share();
        Arc::make_mut(&mut other.tables.face_area).curve_mut(0)[1][3] = 0.07;
        let original = plan.engine_with(&area, &lines);
        let a = original.shared_device_mesh().unwrap();
        assert!(Arc::ptr_eq(&a, &original.shared_device_mesh().unwrap()));
        let b = plan
            .engine_with(&other, &lines)
            .shared_device_mesh()
            .unwrap();
        assert!(Arc::ptr_eq(&area.mesh, &other.mesh));
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(a.tab_geom, b.tab_geom);
        assert_eq!((a.tab_n[1], b.tab_n[1]), (0.03, 0.07));
    }

    #[test]
    fn resident_line_watch_keeps_every_step_and_both_series_bitwise() {
        for theta in [1.0, f64::from(0.6_f32)] {
            compare_line_watch(theta);
        }
    }

    fn compare_line_watch(theta: f64) {
        use crate::reference_output::{Locations, Samples, Start};
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area, lines) = (Plan::new("line-watch"), strip(), open_ends());
        let locations = Locations::synthetic("Section", &[(1, 1.0), (CELLS - 2, -1.0)], &[]);
        let [mut synced, mut resident] = [(); 2].map(|()| {
            let mut engine = plan.engine_with(&area, &lines);
            engine.theta = theta;
            engine.track_sections(CREST_FACES.into_iter());
            engine.enable_device().unwrap();
            engine
        });
        if !resident.device_session().unwrap().has_line_watch() {
            assert!(!resident.start_resident_steps(Some(&locations)).unwrap());
            return;
        }
        assert!(resident.start_resident_steps(Some(&locations)).unwrap());
        assert!(
            resident
                .device_session()
                .unwrap()
                .read_line_watch(&mut [], &mut [])
                .is_err()
        );
        let [mut a, mut b] = [(); 2].map(|()| Samples::new(&locations, &area.mesh, Start::State));
        let controls = StepControls {
            seconds: 2.0,
            stage_tolerance: 1e-7,
            volume_tolerance: 1e-7,
            maximum_sweeps: 20,
        };
        for k in 1..=40 {
            for (engine, samples) in [(&mut synced, &mut a), (&mut resident, &mut b)] {
                let time = 2.0 * k as f64;
                if k % 3 == 0 {
                    engine
                        .step_with_rain(time, controls, &[0.5; CELLS])
                        .unwrap();
                } else {
                    engine.step(time, None, controls).unwrap();
                }
                samples.advance(&locations, engine.output_discharge(), 2.0);
                samples.record_swe(&locations, &area, engine, false, k % 4 == 0, k % 5 == 0);
            }
            let bits = |e: &SweElm<'_>| {
                CREST_FACES.map(|f| {
                    [
                        e.reference_stage(f),
                        e.output_discharge()[f],
                        e.output_sections()[f],
                    ]
                    .map(f64::to_bits)
                })
            };
            assert_eq!(bits(&synced), bits(&resident), "step {k}");
            if k == 1 {
                resident.sync_state().unwrap();
            }
        }
        assert_eq!(a.line_base(0), b.line_base(0));
        assert_eq!(a.line_hydrograph(0), b.line_hydrograph(0));
        assert!(a.line_base(0).iter().any(|row| row[0].abs() > 0.0));
    }

    #[test]
    fn point_ring_watch_reconstructs_the_full_sample_bits_on_host() {
        use crate::reference_output::Locations;
        let area = strip();
        let mut locations = Locations::synthetic("line", &[(WEST, 1.0)], &[0, 1, 1]);
        locations.lines.clear();
        let (mut cells, mut faces) = (vec![], vec![]);
        extend_reference_watch(
            &area,
            &locations,
            std::iter::empty(),
            &mut cells,
            &mut faces,
        );
        cells.sort_unstable();
        cells.dedup();
        faces.sort_unstable();
        faces.dedup();
        assert_eq!(cells, [0, 1]);
        let mut values = vec![None; FACES];
        let full = |f: usize| (0.125 * f as f64 - 0.8, 0.2 + f as f64);
        for &f in &faces {
            values[f] = Some(full(f));
        }
        assert!(faces.len() < FACES);
        let mut mixed = (Vec::new(), Vec::new());
        extend_reference_watch(
            &area,
            &locations,
            CREST_FACES.into_iter(),
            &mut mixed.0,
            &mut mixed.1,
        );
        assert!(
            faces
                .iter()
                .chain(&CREST_FACES)
                .all(|f| mixed.1.contains(f))
        );
        for p in &locations.points {
            let bed = f64::from(area.mesh.cells[p.cell].minimum_elevation);
            for z in [bed, bed + 1.5] {
                let expected = p.sample(&area, z, None, full);
                let actual = p.sample(&area, z, None, |f| values[f].unwrap());
                assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn resident_reference_points_match_full_readback_bitwise() {
        use crate::reference_output::{Locations, Samples, Start};
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin");
            return;
        }
        let (plan, area, lines) = (Plan::new("reference-watch"), strip(), open_ends());
        for theta in [1.0, f64::from(0.6_f32)] {
            for mixed in [false, true] {
                let mut loc = Locations::synthetic(
                    "line",
                    &[(WEST, 1.0), (CREST_FACES[0], -1.0)],
                    &[0, 1, 2, 1],
                );
                if !mixed {
                    loc.lines.clear();
                }
                let [mut full, mut watched] = [(); 2].map(|()| {
                    let mut e = plan.engine_with(&area, &lines);
                    e.theta = theta;
                    e.track_sections(loc.lines.iter().flat_map(|l| l.face_indices()));
                    e.enable_device().unwrap();
                    e
                });
                assert!(watched.start_resident_steps(Some(&loc)).unwrap());
                let mut series = [(); 2].map(|()| Samples::new(&loc, &area.mesh, Start::State));
                for k in 1..=12 {
                    for (e, rows) in [&mut full, &mut watched].into_iter().zip(&mut series) {
                        let ctl = StepControls {
                            seconds: 2.0,
                            stage_tolerance: 1e-7,
                            volume_tolerance: 1e-7,
                            maximum_sweeps: 20,
                        };
                        e.step_with_rain(2.0 * f64::from(k), ctl, &[0.1; CELLS])
                            .unwrap();
                        rows.advance(&loc, e.output_discharge(), 2.0);
                        rows.record_swe(&loc, &area, e, false, k % 2 == 0, k % 3 == 0);
                    }
                    if k == 1 {
                        watched.sync_state().unwrap();
                    }
                }
                for p in 0..loc.points.len() {
                    let bits = |rows: &Samples| {
                        rows.point_base(p)
                            .iter()
                            .map(|r| r.map(f32::to_bits))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&series[0]), bits(&series[1]));
                }
                if mixed {
                    let bits = |rows: &Samples| {
                        rows.line_hydrograph(0)
                            .iter()
                            .map(|r| r.map(f32::to_bits))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&series[0]), bits(&series[1]));
                }
            }
        }
    }

    fn compare_resident(compact: bool, theta: f64) {
        use crate::swe_elm::model::record_summary_at;
        use crate::swe_elm::resident::{seed, store};
        use fast_unsteady_results::twod::{AreaIteration, AreaSummary};
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area, lines) = (Plan::new("device-resident"), strip(), open_ends());
        let [mut synced, mut resident] = [(); 2].map(|()| {
            let mut engine = plan.engine_with(&area, &lines);
            engine.theta = theta;
            engine.floor_flow_ghosts = theta != 1.0;
            engine.enable_device().unwrap();
            engine
        });
        assert!(resident.start_resident_steps(None).unwrap());
        let ring = resident.output_ring().unwrap();
        let layout = resident.output_layout();
        let [mut expected, mut kept] =
            [(); 2].map(|()| AreaSummary::new(area.mesh.cells.len(), FACES));
        let [mut started, mut started_kept] = [(); 2].map(|()| vec![false; FACES]);
        let none = AreaIteration::default();
        record_summary_at(&mut expected, &area, &synced, 0.0, none, &mut started);
        record_summary_at(&mut kept, &area, &resident, 0.0, none, &mut started_kept);
        let mut envelope = seed(&kept, &area, &started_kept, !compact);
        if compact {
            // As `ResidentRun::start` seeds a compact run, before the first step.
            envelope.min_stage.fill(f32::INFINITY);
            resident.start_envelope(&mut envelope).unwrap();
        }
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for k in 1..=40 {
            let time = 2.0 * k as f64;
            let controls = StepControls {
                seconds: 2.0,
                stage_tolerance: 1e-7,
                volume_tolerance: 1e-7,
                maximum_sweeps: 20,
            };
            let rain = [if k % 3 == 0 { 0.5 } else { 0.0 }; CELLS];
            let [a, b] = [&mut synced, &mut resident]
                .map(|engine| engine.step_with_rain(time, controls, &rain).unwrap());
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "step {k}");
            let samples = |engine: &SweElm<'_>| {
                let faces: Vec<_> = engine.boundary_samples().collect();
                let flows = [WEST, OUTLET, EAST].map(|f| engine.output_discharge()[f].to_bits());
                format!("{faces:?} {flows:?}")
            };
            assert_eq!(samples(&synced), samples(&resident), "step {k}");
            let now = &mut started;
            record_summary_at(&mut expected, &area, &synced, time, a.diagnostic, now);
            if k == 1 && !compact {
                resident.sync_state().unwrap();
                let now = &mut started_kept;
                record_summary_at(&mut kept, &area, &resident, time, b.diagnostic, now);
                envelope = seed(&kept, &area, &started_kept, true);
                resident.start_envelope(&mut envelope).unwrap();
            } else {
                let days = ((time / 3600.0) as f32) / 24.0;
                resident.update_envelope(days).unwrap();
            }
            let ticket = resident.queue_output(&ring).unwrap();
            let row = ring.wait(ticket).unwrap();
            let (stage, velocity) = layout.fields(&row).unwrap();
            assert_eq!(bits(stage), bits(&synced.state.stage), "step {k}");
            let written = synced
                .output_velocity()
                .iter()
                .map(|&v| (v as f32).to_bits());
            assert!(velocity.iter().map(|v| v.to_bits()).eq(written), "step {k}");
        }
        resident.read_envelope(&mut envelope).unwrap();
        store(&envelope, &mut kept);
        let records = |summary: &AreaSummary| {
            let detail = (!compact).then_some((&summary.minimum_velocity, &summary.maximum_error));
            format!(
                "{:?} {:?} {:?} {detail:?}",
                summary.maximum_stage, summary.minimum_stage, summary.maximum_velocity
            )
        };
        assert_eq!(records(&expected), records(&kept));
        assert!(
            expected
                .maximum_velocity
                .iter()
                .any(|peak| peak.value != 0.0)
        );
        resident.sync_state().unwrap();
        let state = |engine: &SweElm<'_>| {
            [
                bits(&engine.state.stage),
                bits(&engine.state.normal_velocity),
                bits(&engine.carry_velocity),
                bits(&engine.reported_velocity),
                bits(&engine.outer_reference_stage),
            ]
        };
        assert_eq!(state(&synced), state(&resident));
    }

    /// Steps that are tried and undone leave no trace: the run goes on, bit for bit, as one that
    /// never tried them, on the host and on the device with and without its state read back.
    #[test]
    fn a_step_that_is_undone_leaves_no_trace() {
        let (plan, area, lines) = (Plan::new("undone"), strip(), open_ends());
        let device = fast_unsteady_gpu_dw_cuda::vram_swe_available();
        if !device {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
        }
        let go = |engine: &mut SweElm<'_>, start: f64, seconds: f64, depth: f64| {
            let controls = StepControls {
                seconds,
                stage_tolerance: 1e-7,
                volume_tolerance: 1e-7,
                maximum_sweeps: 20,
            };
            engine
                .step_with_rain(start + seconds, controls, &[depth; CELLS])
                .unwrap()
        };
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (name, on_device, resident) in [
            ("host", false, false),
            ("read back", true, false),
            ("resident", true, true),
        ] {
            if on_device && !device {
                continue;
            }
            let [plain, tried] = [false, true].map(|tries| {
                let mut engine = plan.engine_with(&area, &lines);
                if on_device {
                    engine.enable_device().unwrap();
                    engine.keep_device_start().unwrap();
                }
                if resident {
                    assert!(engine.start_resident_steps(None).unwrap());
                }
                let mut log = Vec::new();
                for k in 0..30 {
                    let start = 2.0 * k as f64;
                    for _ in 0..if tries { k % 3 } else { 0 } {
                        let before = engine.step_start();
                        go(&mut engine, start, 7.0, 3.0);
                        engine.undo_step(before).unwrap();
                    }
                    let out = go(&mut engine, start, 2.0, if k % 4 == 0 { 0.5 } else { 0.0 });
                    let faces: Vec<_> = engine.boundary_samples().collect();
                    log.push(format!("{out:?} {faces:?}"));
                }
                engine.sync_state().unwrap();
                log.push(format!(
                    "{:?}",
                    [
                        bits(&engine.state.stage),
                        bits(&engine.state.normal_velocity),
                        bits(&engine.carry_velocity),
                        bits(&engine.reported_velocity),
                    ]
                ));
                log
            });
            for (k, (a, b)) in plain.iter().zip(&tried).enumerate() {
                assert_eq!(a, b, "{name}, step {k}");
            }
        }
    }

    /// Concurrent sessions of one area upload from one copy of the mesh and hold one copy of it on
    /// the device. Their results are, bit for bit, those of a session of its own. Runs where the
    /// CUDA plugin loads.
    #[test]
    fn sessions_that_share_the_mesh_give_the_bits_of_one_session() {
        use fast_unsteady_gpu_dw_cuda::{set_concurrent_sessions, vram_swe_available};
        let (plan, area, lines) = (Plan::new("device-shared"), strip(), outlet());
        let alone = plan.engine_with(&area, &lines);
        let first = alone.shared_device_mesh().unwrap();
        let second = alone.shared_device_mesh().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        drop((alone, first, second));
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let run = |engines: &mut [SweElm<'_>]| {
            for engine in &mut *engines {
                engine.enable_device().unwrap();
            }
            for k in 1..=20 {
                for engine in &mut *engines {
                    step(engine, k);
                }
            }
            engines
                .iter()
                .map(|e| {
                    let values = [&e.state.stage, &e.carry_velocity, &e.reported_velocity];
                    values.map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                })
                .collect::<Vec<_>>()
        };
        let own = run(&mut [plan.engine_with(&area, &lines)]);
        set_concurrent_sessions(true);
        let shared = run(&mut [(); 3].map(|()| plan.engine_with(&area, &lines)));
        set_concurrent_sessions(false);
        for engine in shared {
            assert_eq!(engine, own[0]);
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

    /// SWE VRAM reference line sampling, `Cell Water Surface Error`, and `Face Courant` match the
    /// CPU SWE engine. Runs where the CUDA plugin with the SWE exports loads; skipped elsewhere.
    #[test]
    fn the_device_reference_lines_and_wse_error_courant_match_cpu() {
        use crate::additional_outputs::AdditionalOutputs;
        use crate::model::AreaOutput;
        use crate::reference_output::{Locations, Samples};
        use crate::swe_elm::model::record;
        if !fast_unsteady_gpu_dw_cuda::vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (plan, area, lines) = (Plan::new("device-ref-addvars"), strip(), outlet());
        let locations = Locations::synthetic("SWE Centerline", &[(CREST_FACES[0], 1.0)], &[0, 2]);
        let additional = AdditionalOutputs {
            cell_water_surface_error: true,
            face_courant: true,
            ..Default::default()
        };
        let [mut host, mut device] = [(); 2].map(|()| plan.engine_with(&area, &lines));
        for engine in [&mut host, &mut device] {
            engine.track_sections(locations.lines.iter().flat_map(|l| l.face_indices()));
        }
        device.enable_device().unwrap();
        let mut cpu_out = AreaOutput::for_run(&area.mesh, &lines, 9, false);
        let mut gpu_out = AreaOutput::for_run(&area.mesh, &lines, 9, false);
        cpu_out.reference = Some(Samples::new(
            &locations,
            &area.mesh,
            crate::reference_output::Start::State,
        ));
        gpu_out.reference = Some(Samples::new(
            &locations,
            &area.mesh,
            crate::reference_output::Start::State,
        ));
        for k in 0..9 {
            if k > 0 {
                step(&mut host, k);
                step(&mut device, k);
            }
            for (engine, out) in [(&host, &mut cpu_out), (&device, &mut gpu_out)] {
                if let Some(samples) = out.reference.as_mut() {
                    samples.record_swe(&locations, &area, engine, k == 0, true, true);
                }
                record(
                    out,
                    &area,
                    engine,
                    additional,
                    2.0,
                    true,
                    true,
                    k == 0,
                    None,
                    crate::swe_elm::model::LineRules::default(),
                );
            }
        }
        let (ra, rb) = (
            cpu_out.reference.as_ref().unwrap(),
            gpu_out.reference.as_ref().unwrap(),
        );
        assert!(ra.line_base(0).iter().any(|row| row[0].abs() > 0.0));
        for (x, y) in ra.line_base(0).iter().zip(rb.line_base(0)) {
            assert!(
                (x[0] - y[0]).abs() < 1e-4,
                "SWE ref line flow {x:?} vs {y:?}"
            );
            assert!(
                (x[1] - y[1]).abs() < 1e-4,
                "SWE ref line stage {x:?} vs {y:?}"
            );
        }
        for p in 0..2 {
            for (x, y) in ra.point_base(p).iter().zip(rb.point_base(p)) {
                assert!(
                    (x[0] - y[0]).abs() < 1e-4,
                    "SWE ref point {p} {x:?} vs {y:?}"
                );
            }
        }
        for (x, y) in cpu_out
            .cell_water_surface_error
            .iter()
            .zip(&gpu_out.cell_water_surface_error)
        {
            assert!((x - y).abs() < 1e-4, "SWE wse error {x} vs {y}");
        }
        assert!(gpu_out.face_courant.iter().any(|&v| v > 0.0));
        for (x, y) in cpu_out.face_courant.iter().zip(&gpu_out.face_courant) {
            assert!((x - y).abs() < 1e-4, "SWE face courant {x} vs {y}");
        }
    }
}

#[cfg(test)]
mod cut_face_tests {
    use super::*;

    #[test]
    fn cut_face_arrays_flatten_crests_in_order() {
        let cuts = vec![
            crate::forcing::CutFace {
                face: 7,
                curve: vec![[600.0, 0.0, 0.0, 0.03], [610.0, 50.0, 20.0, 0.03]],
            },
            crate::forcing::CutFace {
                face: 3,
                curve: vec![[590.0, 0.0, 0.0, 0.04]],
            },
        ];
        let (faces, ends, rows) = cut_face_arrays(&cuts).unwrap();
        assert_eq!(faces, [7, 3]);
        assert_eq!(ends, [2, 3]);
        assert_eq!(rows.len(), 12);
        assert_eq!(&rows[0..4], &[600.0, 0.0, 0.0, 0.03]);
        assert_eq!(&rows[8..12], &[590.0, 0.0, 0.0, 0.04]);
        assert_eq!(cut_face_arrays(&[]).unwrap(), (vec![], vec![], vec![]));
    }
}

#[cfg(test)]
mod warmup_tests {
    use super::*;

    #[test]
    fn failed_warmup_only_fails_its_builder() {
        let fork = GpuWarmup::default();
        let gate = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..4 {
                workers.push(scope.spawn(|| {
                    gate.wait();
                    match fork.prefix(|| Err("failed GPU export".into())) {
                        Err(e) => {
                            assert_eq!(e, "failed GPU export");
                            1
                        }
                        Ok(None) => 0,
                        Ok(Some(_)) => panic!("no snapshot was exported"),
                    }
                }));
            }
            assert_eq!(
                workers
                    .into_iter()
                    .map(|w| w.join().unwrap())
                    .sum::<usize>(),
                1
            );
        });
        assert!(
            fork.prefix(|| panic!("a follower cannot rebuild the shared prefix"))
                .unwrap()
                .is_none()
        );
    }
}
