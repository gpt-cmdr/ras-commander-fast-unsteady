//! Safe RAII wrapper for the VRAM-resident SWE-ELM / SWE-LIA step engine (`fu_gpu_swe_*` in
//! `libfast_unsteady_gpu_agmg.{so,dll}`).
//!
//! One timestep runs on the device: the outer sweeps (face sections, momentum start, Manning
//! friction, continuity targets, the inner Newton pressure solves on the embedded AGMG, face
//! velocities, the terminal velocity fit and the partial-grid reselection) and the acceptance.
//! The host prescribes each step's boundary faces and rain volumes and reads the accepted state
//! back.
//!
//! Experimental. Nothing selects this engine by default: the 2D driver builds a session only
//! for the explicitly selected VRAM-resident backend on a SWE plan with its opt-in.

use crate::backend::CudaAgmgBackend;
use crate::io_ring::{Fields, IoRing, IoRow, record_blocking_read};
use crate::loader::{
    AgmgLibrary, CudaSweBoundaryFace, CudaSweConfig, CudaSweMeshDesc, CudaSweStepInput,
    CudaSweStepOutput, GpuSweHandle, IO_ABI_VERSION, RawEnvelope, SWE_ABI_VERSION, SweWatchMode,
};
use crate::solver::{GpuAmgOptions, record_device_meta};
use fast_unsteady_accel_abi::{ABI_VERSION, AccelError, UnsteadyAccelBackend};
use std::sync::Mutex;

/// Process-wide telemetry of the VRAM-resident SWE engine (for the run receipt).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuVramSweStats {
    pub ir_attempts: u64,
    pub ir_certified: u64,
    pub ir_fallbacks: u64,
    pub steps: u64,
    pub sweeps: u64,
    pub pressure_solves: u64,
    pub krylov_iters: u64,
    pub solve_s: f64,
    pub refresh_s: f64,
    pub step_s: f64,
    /// Host time spent reading the accepted state back, seconds.
    pub readback_s: f64,
    /// Largest device allocation a step reported (engine plus embedded solver), bytes.
    pub vram_used_bytes: u64,
    pub device_name: String,
}

static STATS: Mutex<Option<GpuVramSweStats>> = Mutex::new(None);

/// Snapshot of the SWE engine telemetry, `None` when no session has run in this process.
pub fn vram_swe_stats() -> Option<GpuVramSweStats> {
    STATS.lock().ok().and_then(|stats| stats.clone())
}

fn with_stats(update: impl FnOnce(&mut GpuVramSweStats)) {
    if let Ok(mut stats) = STATS.lock() {
        update(stats.get_or_insert_with(GpuVramSweStats::default));
    }
}

/// Whether the dynamically loaded CUDA plugin is present and exports `fu_gpu_swe_*`.
pub fn vram_swe_available() -> bool {
    AgmgLibrary::global().is_ok_and(AgmgLibrary::has_vram_swe)
}

/// Mesh, tables and stencils of one SWE area, owned by the caller: nothing here depends on a
/// run's state or forcing, so concurrent sessions of one area may upload from one copy (the plugin
/// then keeps one copy on the device too, `set_concurrent_sessions`).
/// Layouts follow `FuGpuSweMeshDesc` in `cuda/agmg_plugin.h`.
#[derive(Debug, Clone, Default)]
pub struct SweVramMesh {
    pub num_cells: usize,
    pub num_physical: usize,
    pub num_faces: usize,
    pub num_nodes: usize,
    pub local_inertia: bool,
    pub gravity: f64,
    pub manning_scale: f64,
    pub cell_min_elev: Vec<f32>,
    pub cell_surface_area: Vec<f32>,
    pub cell_vol_ptr: Vec<i32>,
    pub cell_vol: Vec<f32>,
    pub ring_ptr: Vec<i32>,
    pub ring_face: Vec<i32>,
    pub ring_orient: Vec<i32>,
    pub ring_edge: Vec<f64>,
    pub face_cells: Vec<i32>,
    pub face_points: Vec<i32>,
    pub face_normal: Vec<f64>,
    pub face_length: Vec<f32>,
    pub face_min_elev: Vec<f32>,
    pub face_inv_dist: Vec<f64>,
    pub face_tab_ptr: Vec<i32>,
    /// Elevation, area and wetted perimeter, shared on device across storms.
    pub tab_geom: Vec<f32>,
    /// One Manning n per knot (including vertically varying roughness).
    pub tab_n: Vec<f32>,
    pub tangent_face: Vec<i32>,
    pub tangent_coef: Vec<f64>,
    pub boundary_side: Vec<i32>,
    pub upper_row_ptr: Vec<i32>,
    pub upper_col_idx: Vec<i32>,
    pub face_upper_slot: Vec<i32>,
    pub nfit_ptr: Vec<i32>,
    pub nfit_face: Vec<i32>,
    pub nfit_weight: Vec<f64>,
    pub fan_ptr: Vec<i32>,
    pub fan_face: Vec<i32>,
    pub fan_next_side: Vec<i32>,
    pub fan_cell_ptr: Vec<i32>,
    pub fan_cell: Vec<i32>,
    pub fan_perimeter: Vec<u8>,
}

fn last(v: &[i32]) -> Option<usize> {
    v.last().and_then(|&n| usize::try_from(n).ok())
}

impl SweVramMesh {
    /// Check every array against the declared sizes and its offsets.
    pub fn validate(&self) -> Result<(), String> {
        let (c, p, f, n) = (
            self.num_cells,
            self.num_physical,
            self.num_faces,
            self.num_nodes,
        );
        if p == 0 || c < p || f == 0 {
            return Err("SWE VRAM mesh needs physical cells and faces".into());
        }
        if [c, f, n].iter().any(|&v| i32::try_from(v).is_err()) {
            return Err("SWE VRAM mesh exceeds the i32 index range".into());
        }
        let ok = |what: &str, len: usize, want: usize| {
            if len == want {
                Ok(())
            } else {
                Err(format!(
                    "SWE VRAM mesh: {what} has {len} values, expected {want}"
                ))
            }
        };
        ok("cell_min_elev", self.cell_min_elev.len(), c)?;
        ok("cell_surface_area", self.cell_surface_area.len(), c)?;
        ok("cell_vol_ptr", self.cell_vol_ptr.len(), c + 1)?;
        ok(
            "cell_vol",
            self.cell_vol.len(),
            2 * last(&self.cell_vol_ptr).unwrap_or(0),
        )?;
        ok("ring_ptr", self.ring_ptr.len(), c + 1)?;
        let ring = last(&self.ring_ptr).unwrap_or(0);
        ok("ring_face", self.ring_face.len(), ring)?;
        ok("ring_orient", self.ring_orient.len(), ring)?;
        ok("face_cells", self.face_cells.len(), 2 * f)?;
        ok("face_points", self.face_points.len(), 2 * f)?;
        ok("face_normal", self.face_normal.len(), 2 * f)?;
        ok("face_length", self.face_length.len(), f)?;
        ok("face_min_elev", self.face_min_elev.len(), f)?;
        ok("face_inv_dist", self.face_inv_dist.len(), f)?;
        ok("face_tab_ptr", self.face_tab_ptr.len(), f + 1)?;
        if self.face_tab_ptr[0] != 0 || !self.face_tab_ptr.is_sorted() {
            return Err("invalid SWE face table offsets".into());
        }
        let rows = last(&self.face_tab_ptr).unwrap_or(0);
        ok("tab_geom", self.tab_geom.len(), 3 * rows)?;
        ok("tab_n", self.tab_n.len(), rows)?;
        ok("tangent_face", self.tangent_face.len(), 6 * f)?;
        ok("tangent_coef", self.tangent_coef.len(), 6 * f)?;
        ok("boundary_side", self.boundary_side.len(), f)?;
        ok("upper_row_ptr", self.upper_row_ptr.len(), p + 1)?;
        ok(
            "upper_col_idx",
            self.upper_col_idx.len(),
            last(&self.upper_row_ptr).unwrap_or(0),
        )?;
        ok("face_upper_slot", self.face_upper_slot.len(), f)?;
        if !self.local_inertia {
            ok("ring_edge", self.ring_edge.len(), 2 * ring)?;
            ok("nfit_ptr", self.nfit_ptr.len(), n + 1)?;
            let fit = last(&self.nfit_ptr).unwrap_or(0);
            ok("nfit_face", self.nfit_face.len(), fit)?;
            ok("nfit_weight", self.nfit_weight.len(), 2 * fit)?;
            ok("fan_ptr", self.fan_ptr.len(), n + 1)?;
            let sectors = last(&self.fan_ptr).unwrap_or(0);
            ok("fan_face", self.fan_face.len(), sectors)?;
            ok("fan_next_side", self.fan_next_side.len(), sectors)?;
            ok("fan_cell_ptr", self.fan_cell_ptr.len(), n + 1)?;
            ok(
                "fan_cell",
                self.fan_cell.len(),
                last(&self.fan_cell_ptr).unwrap_or(0),
            )?;
            ok("fan_perimeter", self.fan_perimeter.len(), n)?;
        }
        let in_range = |v: &[i32], bound: usize| v.iter().all(|&x| x >= 0 && (x as usize) < bound);
        if !in_range(&self.face_cells, c)
            || !in_range(&self.ring_face, f)
            || !in_range(&self.face_points, n.max(1))
            || !in_range(&self.upper_col_idx, p)
        {
            return Err("SWE VRAM mesh: an index is outside the mesh".into());
        }
        if self.gravity.is_nan() || self.gravity <= 0.0 {
            return Err("SWE VRAM mesh: gravity must be positive".into());
        }
        Ok(())
    }

    fn interleaved_table(&self) -> Vec<f32> {
        self.tab_geom
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&self.tab_n)
            .flat_map(|(g, &n)| [g[0], g[1], g[2], n])
            .collect()
    }

    fn desc(&self, initial_stage: &[f64], initial_velocity: &[f64]) -> CudaSweMeshDesc {
        fn ptr<T>(v: &[T]) -> *const T {
            if v.is_empty() {
                std::ptr::null()
            } else {
                v.as_ptr()
            }
        }
        CudaSweMeshDesc {
            abi_version: SWE_ABI_VERSION,
            num_cells: self.num_cells as i32,
            num_physical: self.num_physical as i32,
            num_faces: self.num_faces as i32,
            num_nodes: self.num_nodes as i32,
            local_inertia: i32::from(self.local_inertia),
            upper_nnz: self.upper_col_idx.len() as i32,
            _pad0: 0,
            gravity: self.gravity,
            cell_min_elev: ptr(&self.cell_min_elev),
            cell_surface_area: ptr(&self.cell_surface_area),
            cell_vol_ptr: ptr(&self.cell_vol_ptr),
            cell_vol: ptr(&self.cell_vol),
            ring_ptr: ptr(&self.ring_ptr),
            ring_face: ptr(&self.ring_face),
            ring_orient: ptr(&self.ring_orient),
            ring_edge: ptr(&self.ring_edge),
            face_cells: ptr(&self.face_cells),
            face_points: ptr(&self.face_points),
            face_normal: ptr(&self.face_normal),
            face_length: ptr(&self.face_length),
            face_min_elev: ptr(&self.face_min_elev),
            face_inv_dist: ptr(&self.face_inv_dist),
            face_tab_ptr: ptr(&self.face_tab_ptr),
            face_tab: ptr(&self.tab_geom),
            tangent_face: ptr(&self.tangent_face),
            tangent_coef: ptr(&self.tangent_coef),
            boundary_side: ptr(&self.boundary_side),
            upper_row_ptr: ptr(&self.upper_row_ptr),
            upper_col_idx: ptr(&self.upper_col_idx),
            face_upper_slot: ptr(&self.face_upper_slot),
            nfit_ptr: ptr(&self.nfit_ptr),
            nfit_face: ptr(&self.nfit_face),
            nfit_weight: ptr(&self.nfit_weight),
            fan_ptr: ptr(&self.fan_ptr),
            fan_face: ptr(&self.fan_face),
            fan_next_side: ptr(&self.fan_next_side),
            fan_cell_ptr: ptr(&self.fan_cell_ptr),
            fan_cell: ptr(&self.fan_cell),
            fan_perimeter: ptr(&self.fan_perimeter),
            initial_stage: ptr(initial_stage),
            initial_velocity: ptr(initial_velocity),
        }
    }
}

/// Controls of one device step.
#[derive(Debug, Clone, Copy)]
pub struct SweVramControls {
    pub seconds: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub maximum_sweeps: usize,
    /// Inside the ramped initial-condition warm-up (no boundary carry update).
    pub warmup: bool,
}

/// The accepted state of the last step.
#[derive(Debug, Clone, Default)]
pub struct SweVramState {
    pub stage: Vec<f64>,
    pub normal_velocity: Vec<f64>,
    pub carry_velocity: Vec<f64>,
    pub reference_stage: Vec<f64>,
}

/// What a step left of the cells and faces named in [`GpuVramSweSession::set_watch`].
#[derive(Debug, Clone, Default)]
pub struct SweWatch {
    /// Sweep-start stages and accepted face values, for reference output only.
    pub reference: Vec<f64>,
    pub carry: Vec<f64>,
    pub area: Vec<f64>,
    /// Accepted stage of the watched cells.
    pub stage: Vec<f64>,
    /// Accepted normal velocity of the watched faces.
    pub velocity: Vec<f64>,
    /// Accepted stage of the step's correction cell and the stage its sweep started from (NaN when
    /// the step names no cell).
    pub correction: [f64; 2],
}

/// The running extremes of a SWE run over its physical cells and its faces, in the binary32 values
/// and days of the result file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SweEnvelope {
    pub max_stage: Vec<f32>,
    pub max_stage_days: Vec<f32>,
    pub min_stage: Vec<f32>,
    pub min_stage_days: Vec<f32>,
    pub max_velocity: Vec<f32>,
    pub max_velocity_days: Vec<f32>,
    /// 1 once a face has carried a velocity: the first one sets no maximum.
    pub velocity_started: Vec<u8>,
    /// The records a compact result does not hold.
    pub detail: Option<SweEnvelopeDetail>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SweEnvelopeDetail {
    pub max_error: Vec<f64>,
    pub max_error_days: Vec<f32>,
    pub min_velocity: Vec<f32>,
    pub min_velocity_days: Vec<f32>,
}

impl SweEnvelope {
    /// The C view of the arrays, once every one has its length.
    fn raw(&mut self, cells: usize, faces: usize) -> Result<RawEnvelope, AccelError> {
        let per_cell = [
            &self.max_stage,
            &self.max_stage_days,
            &self.min_stage,
            &self.min_stage_days,
        ];
        let per_face = [&self.max_velocity, &self.max_velocity_days];
        let detail = self.detail.as_ref().is_none_or(|d| {
            d.max_error.len() == cells
                && d.max_error_days.len() == cells
                && d.min_velocity.len() == faces
                && d.min_velocity_days.len() == faces
        });
        if per_cell.iter().any(|v| v.len() != cells)
            || per_face.iter().any(|v| v.len() != faces)
            || self.velocity_started.len() != faces
            || !detail
        {
            return Err(AccelError::Backend(
                "SWE VRAM envelope arrays disagree with the mesh".into(),
            ));
        }
        let null = std::ptr::null_mut::<f32>();
        let mut raw = RawEnvelope {
            abi_version: IO_ABI_VERSION,
            num_cells: cells as i32,
            num_faces: faces as i32,
            skip_min_velocity: 0,
            max_wse: self.max_stage.as_mut_ptr(),
            max_wse_days: self.max_stage_days.as_mut_ptr(),
            min_wse: self.min_stage.as_mut_ptr(),
            min_wse_days: self.min_stage_days.as_mut_ptr(),
            max_depth: null,
            cell_bed: null,
            max_error: std::ptr::null_mut(),
            max_error_days: null,
            max_velocity: self.max_velocity.as_mut_ptr(),
            max_velocity_days: self.max_velocity_days.as_mut_ptr(),
            velocity_started: self.velocity_started.as_mut_ptr(),
            min_velocity: null,
            min_velocity_days: null,
        };
        if let Some(detail) = &mut self.detail {
            raw.max_error = detail.max_error.as_mut_ptr();
            raw.max_error_days = detail.max_error_days.as_mut_ptr();
            raw.min_velocity = detail.min_velocity.as_mut_ptr();
            raw.min_velocity_days = detail.min_velocity_days.as_mut_ptr();
        }
        Ok(raw)
    }

    fn bytes(&self) -> usize {
        let extra = if self.detail.is_some() {
            (12, 8)
        } else {
            (0, 0)
        };
        self.max_stage.len() * (16 + extra.0) + self.max_velocity.len() * (9 + extra.1)
    }
}

/// Where a snapshot of a session keeps its fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SweSnapshotLayout {
    pub cells: usize,
    pub faces: usize,
}

impl SweSnapshotLayout {
    /// The accepted stage of every cell and the carried velocity of every face.
    pub fn fields<'a>(&self, row: &'a IoRow<'_>) -> Result<(&'a [f64], &'a [f32]), String> {
        let mut fields = Fields::of(row);
        Ok((fields.f64s(self.cells)?, fields.f32s(self.faces)?))
    }
}

/// RAII session owning one VRAM-resident SWE engine.
pub struct GpuVramSweSession {
    handle: GpuSweHandle,
    num_cells: usize,
    num_physical: usize,
    num_faces: usize,
    /// Cells and faces named in [`Self::set_watch`].
    watch: Option<(usize, usize, SweWatchMode)>,
    ir_seen: [u64; 3],
}

fn io_err(what: &'static str) -> impl FnOnce((crate::FfiStatus, String)) -> AccelError {
    move |(status, message)| AccelError::Backend(format!("{what} ({status:?}): {message}"))
}

impl GpuVramSweSession {
    /// Whether the plugin can take a step back.
    pub fn can_undo(&self) -> bool {
        self.handle.can_undo()
    }

    /// Keep what every later step changes, so that [`Self::undo_step`] can take it back.
    pub fn keep_start(&mut self) -> Result<(), AccelError> {
        self.handle
            .keep_start()
            .map_err(io_err("fu_gpu_swe_keep_start"))
    }

    /// Take the session back to the start of its last step, before its envelope update.
    pub fn undo_step(&mut self) -> Result<(), AccelError> {
        self.handle
            .undo_step()
            .map_err(io_err("fu_gpu_swe_undo_step"))
    }

    /// Whether the loaded CUDA plugin exports `fu_gpu_swe_set_theta`.
    pub fn has_set_theta(&self) -> bool {
        self.handle.has_set_theta()
    }

    /// Set the SWE-ELM implicit weight `theta` in `[0.5, 1.0]`. May be called on a fresh session
    /// or between accepted timesteps (e.g. transitioning from warm-up at `theta = 1.0` to the main
    /// run at `theta < 1.0`). Unit theta is the default and does not require this optional export.
    pub fn set_theta(&mut self, theta: f64) -> Result<(), AccelError> {
        self.handle.set_theta(theta).map_err(|(status, msg)| {
            AccelError::Backend(format!("fu_gpu_swe_set_theta ({status:?}): {msg}"))
        })
    }

    /// Upload the mesh, tables and stencils, and the starting stage of every cell (ghost cells
    /// too) and normal velocity of every face.
    pub fn new(
        mesh: &SweVramMesh,
        initial_stage: &[f64],
        initial_velocity: &[f64],
        opts: GpuAmgOptions,
    ) -> Result<Self, AccelError> {
        mesh.validate().map_err(AccelError::Backend)?;
        if initial_stage.len() != mesh.num_cells || initial_velocity.len() != mesh.num_faces {
            return Err(AccelError::Backend(
                "SWE VRAM starting state disagrees with the mesh".into(),
            ));
        }
        crate::solver::settings_usable().map_err(AccelError::Unavailable)?;
        let lib = AgmgLibrary::global()?;
        if fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_SWE_FP32_IR", false)
            && !lib.has_ir_stats()
        {
            return Err(AccelError::Unavailable(
                "loaded CUDA plugin lacks SWE FP32 IR".into(),
            ));
        }
        if !lib.has_vram_swe() {
            return Err(AccelError::Unavailable(
                "loaded CUDA AGMG plugin does not export fu_gpu_swe_*".into(),
            ));
        }
        let backend = CudaAgmgBackend::with_device(opts.device_id);
        let device = backend.probe_devices()?.into_iter().next().ok_or_else(|| {
            AccelError::Unavailable("no CUDA device reported by GPU AGMG plugin".into())
        })?;
        if !device.supports_unsteady_l2_dw() {
            return Err(AccelError::Unavailable(format!(
                "CUDA device '{}' does not meet the FP64 requirements of the SWE engine",
                device.name
            )));
        }
        record_device_meta(&device);
        let cfg = CudaSweConfig {
            abi_version: SWE_ABI_VERSION,
            agmg: crate::loader::CudaSolveConfig {
                abi_version: ABI_VERSION,
                device_id: opts.device_id,
                max_vram_bytes: CudaAgmgBackend::effective_vram_cap(&device, opts.max_vram_mb),
                tol: opts.tol,
                max_iters: opts.max_iters.min(i32::MAX as usize) as i32,
                cycle_mode: opts.cycle_mode,
                precision_mode: opts.precision_mode(),
                freeze_steps: opts.freeze_steps.min(i32::MAX as usize) as i32,
                use_cuda_graph: crate::loader::cuda_graph_flag(),
                ..crate::loader::CudaSolveConfig::default()
            },
            manning_scale: mesh.manning_scale,
            ..CudaSweConfig::default()
        };
        let mut desc = mesh.desc(initial_stage, initial_velocity);
        let legacy;
        let tab_n = if lib.has_split_tables() {
            Some(mesh.tab_n.as_slice())
        } else {
            legacy = mesh.interleaved_table();
            desc.face_tab = legacy.as_ptr();
            None
        };
        // SAFETY: every pointer in `desc` borrows `mesh` or the starting state, which outlive the
        // call; the lengths the plugin reads are checked above.
        let handle =
            unsafe { lib.create_swe_tables(&desc, &cfg, tab_n) }.map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_create ({status:?}): {msg}"))
            })?;
        with_stats(|stats| stats.device_name.clone_from(&device.name));
        Ok(Self {
            handle,
            num_cells: mesh.num_cells,
            num_physical: mesh.num_physical,
            num_faces: mesh.num_faces,
            watch: None,
            ir_seen: [0; 3],
        })
    }

    /// Advance one step. Returns the device diagnostics and, per boundary face, the stage a
    /// normal-depth face took in the accepted sweep (NaN for the other kinds).
    ///
    /// `structure_faces` is `Some` on a step coupled to a structure connection: those perimeter
    /// faces keep their momentum and friction, and the step opens on the selection of the
    /// previous wet cells and the ghosts of the prescribed and structure faces. A standalone step
    /// whose opening selection is partial passes `Some(&[])`.
    pub fn step(
        &mut self,
        controls: SweVramControls,
        boundary: &[CudaSweBoundaryFace],
        rain_volume: Option<&[f64]>,
        structure_faces: Option<&[i32]>,
    ) -> Result<(CudaSweStepOutput, Vec<f64>), AccelError> {
        if rain_volume.is_some_and(|rain| rain.len() != self.num_physical) {
            return Err(AccelError::Backend(
                "SWE VRAM rain volumes disagree with the physical cells".into(),
            ));
        }
        let num_boundary = i32::try_from(boundary.len())
            .map_err(|_| AccelError::Backend("SWE VRAM boundary face count exceeds i32".into()))?;
        let structure = structure_faces.unwrap_or_default();
        if structure
            .iter()
            .any(|&face| !usize::try_from(face).is_ok_and(|face| face < self.num_faces))
        {
            return Err(AccelError::Backend(
                "SWE VRAM structure face outside the mesh".into(),
            ));
        }
        let num_structure_faces = i32::try_from(structure.len())
            .map_err(|_| AccelError::Backend("SWE VRAM structure face count exceeds i32".into()))?;
        let input = CudaSweStepInput {
            seconds: controls.seconds,
            stage_tolerance: controls.stage_tolerance,
            volume_tolerance: controls.volume_tolerance,
            maximum_sweeps: controls.maximum_sweeps.min(i32::MAX as usize) as i32,
            warmup: i32::from(controls.warmup),
            num_boundary,
            _pad0: 0,
            boundary: if boundary.is_empty() {
                std::ptr::null()
            } else {
                boundary.as_ptr()
            },
            rain_volume: rain_volume.map_or(std::ptr::null(), <[f64]>::as_ptr),
            coupled: i32::from(structure_faces.is_some()),
            num_structure_faces,
            structure_faces: if structure.is_empty() {
                std::ptr::null()
            } else {
                structure.as_ptr()
            },
        };
        let mut normal_stage = vec![f64::NAN; boundary.len()];
        // SAFETY: `input` borrows `boundary`, `rain_volume` (length checked above) and the
        // structure faces (checked inside the mesh) for the call; `normal_stage` holds one value
        // per boundary face.
        let out =
            unsafe { self.handle.step(&input, &mut normal_stage) }.map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_step ({status:?}): {msg}"))
            })?;
        let ir = self.handle.ir_stats().unwrap_or_default();
        let prev = std::mem::replace(&mut self.ir_seen, ir);
        with_stats(|stats| {
            stats.ir_attempts += ir[0].saturating_sub(prev[0]);
            stats.ir_certified += ir[1].saturating_sub(prev[1]);
            stats.ir_fallbacks += ir[2].saturating_sub(prev[2]);
            stats.steps += 1;
            stats.sweeps += out.sweeps.max(0) as u64;
            stats.pressure_solves += out.pressure_solves.max(0) as u64;
            stats.krylov_iters += out.krylov_iters.max(0) as u64;
            stats.solve_s += out.solve_ms * 1e-3;
            stats.refresh_s += out.refresh_ms * 1e-3;
            stats.step_s += out.step_ms * 1e-3;
            stats.vram_used_bytes = stats.vram_used_bytes.max(out.vram_used_bytes);
        });
        Ok((out, normal_stage))
    }

    /// Export an accepted Jacobi state including its retained pressure correction.
    pub fn export_state(&mut self) -> Result<crate::GpuSweSnapshot, String> {
        self.try_export_state()?
            .ok_or_else(|| "SWE prefix is not shareable".into())
    }

    /// An unavailable prefix (e.g. retained multigrid history) is not a failed step.
    pub fn try_export_state(&mut self) -> Result<Option<crate::GpuSweSnapshot>, String> {
        self.handle.export_state()
    }

    /// Restore a snapshot into a fresh session on the same mesh.
    pub fn import_state(&mut self, state: &crate::GpuSweSnapshot) -> Result<(), String> {
        self.handle.import_state(state)
    }

    /// Read the accepted state into `state` (resized to the mesh).
    pub fn read_state(&mut self, state: &mut SweVramState) -> Result<(), AccelError> {
        let started = std::time::Instant::now();
        state.stage.resize(self.num_cells, 0.0);
        state.reference_stage.resize(self.num_cells, 0.0);
        state.normal_velocity.resize(self.num_faces, 0.0);
        state.carry_velocity.resize(self.num_faces, 0.0);
        self.handle
            .read_state(
                Some(&mut state.stage),
                Some(&mut state.normal_velocity),
                Some(&mut state.carry_velocity),
                Some(&mut state.reference_stage),
            )
            .map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_read_state ({status:?}): {msg}"))
            })?;
        let seconds = started.elapsed().as_secs_f64();
        with_stats(|stats| stats.readback_s += seconds);
        record_blocking_read(16 * (self.num_cells + self.num_faces), started);
        Ok(())
    }

    /// Update optional forcing before a step. No face factors clears bridge drag.
    pub fn set_momentum(
        &mut self,
        rotation: [f64; 2],
        wind: [f64; 2],
        floor_flow: bool,
        factors: &[f64],
        track_friction: bool,
    ) -> Result<(), AccelError> {
        if !factors.is_empty()
            && (factors.len() != self.num_faces
                || factors.iter().any(|x| !x.is_finite() || *x <= 0.0))
        {
            return Err(AccelError::Backend(
                "invalid SWE bridge drag factors".into(),
            ));
        }
        self.handle
            .set_momentum(rotation, wind, floor_flow, factors, track_friction)
            .map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_set_momentum ({status:?}): {msg}"))
            })
    }

    /// Older plugins still run plans without section output.
    pub fn has_sections(&self) -> bool {
        self.handle.has_sections()
    }

    /// Read the accepted hydraulic area of each face, including faces outside a partial grid.
    pub fn read_sections(
        &mut self,
        areas: &mut [f64],
        friction: Option<&mut [[f64; 3]]>,
    ) -> Result<(), AccelError> {
        let started = std::time::Instant::now();
        self.handle
            .read_sections(areas, friction)
            .map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_read_sections ({status:?}): {msg}"))
            })?;
        with_stats(|stats| stats.readback_s += started.elapsed().as_secs_f64());
        Ok(())
    }

    /// Whether the plugin accepts mutable crest tables (`fu_gpu_swe_set_cut_faces`).
    pub fn has_cut_faces(&self) -> bool {
        self.handle.has_cut_faces()
    }

    /// Replace the crest tables of the given faces (a breach's cut faces, in order).
    pub fn set_cut_faces(
        &mut self,
        faces: &[i32],
        row_ends: &[i32],
        rows: &[f32],
    ) -> Result<(), AccelError> {
        self.handle
            .set_cut_faces(faces, row_ends, rows)
            .map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_set_cut_faces ({status:?}): {msg}"))
            })
    }

    /// Whether the plugin has the step watch, the device envelopes and the asynchronous rows.
    pub fn has_io(&self) -> bool {
        self.handle.has_io()
    }

    /// Name, once, the cells and faces whose accepted values every later step hands over
    /// ([`Self::read_watch`]).
    pub fn set_watch(&mut self, cells: &[i32], faces: &[i32]) -> Result<(), AccelError> {
        self.handle
            .set_watch(cells, faces)
            .map_err(io_err("fu_gpu_swe_set_watch"))?;
        self.watch = Some((cells.len(), faces.len(), SweWatchMode::Basic));
        Ok(())
    }

    /// Stop gathering step values on a return to synchronous output.
    pub fn clear_watch(&mut self) -> Result<(), AccelError> {
        self.handle
            .clear_watch()
            .map_err(io_err("fu_gpu_swe_clear_watch"))?;
        self.watch = None;
        Ok(())
    }

    /// Whether both optional reference-line watch exports are present.
    pub fn has_line_watch(&self) -> bool {
        self.handle.has_line_watch()
    }

    /// Register cells and faces as in [`Self::set_watch`], also gathering the accepted
    /// sweep's starting stages and sections for reference-line sampling.
    pub fn set_line_watch(&mut self, cells: &[i32], faces: &[i32]) -> Result<(), AccelError> {
        self.handle
            .register_watch(cells, faces, SweWatchMode::Lines)
            .map_err(io_err("fu_gpu_swe_set_line_watch"))?;
        self.watch = Some((cells.len(), faces.len(), SweWatchMode::Lines));
        Ok(())
    }

    /// Read the extra values in registration order, with one slot per cell and face.
    pub fn read_line_watch(
        &mut self,
        reference: &mut [f64],
        areas: &mut [f64],
    ) -> Result<(), AccelError> {
        self.handle
            .read_line_watch(reference, areas)
            .map_err(io_err("fu_gpu_swe_read_line_watch"))
    }

    /// False if this plugin predates reference watches. The caller can still read the full state.
    pub fn set_reference_watch(
        &mut self,
        cells: &[i32],
        faces: &[i32],
    ) -> Result<bool, AccelError> {
        if !self.handle.has_reference_watch() {
            return Ok(false);
        }
        self.handle
            .register_watch(cells, faces, SweWatchMode::Points)
            .map_err(io_err("fu_gpu_swe_set_reference_watch"))?;
        self.watch = Some((cells.len(), faces.len(), SweWatchMode::Points));
        Ok(true)
    }

    /// The watched values of the last step. They came over with the step itself.
    pub fn read_watch(&mut self, watch: &mut SweWatch) -> Result<(), AccelError> {
        let (cells, faces, mode) = self
            .watch
            .ok_or_else(|| AccelError::Backend("SWE VRAM session watches nothing".into()))?;
        watch.stage.resize(cells, 0.0);
        watch.velocity.resize(faces, 0.0);
        // SAFETY: both arrays were just given the registered lengths.
        unsafe {
            self.handle
                .read_watch(&mut watch.stage, &mut watch.velocity, &mut watch.correction)
        }
        .map_err(io_err("fu_gpu_swe_read_watch"))?;
        watch.carry.clear();
        watch.reference.clear();
        watch.area.clear();
        if matches!(mode, SweWatchMode::Lines) {
            watch.reference.resize(cells, 0.0);
            watch.area.resize(faces, 0.0);
            self.read_line_watch(&mut watch.reference, &mut watch.area)?;
        } else if matches!(mode, SweWatchMode::Points) {
            watch.reference.resize(cells, 0.0);
            watch.carry.resize(faces, 0.0);
            watch.area.resize(faces, 0.0);
            // SAFETY: the optional pair was registered with these lengths.
            unsafe {
                self.handle.read_reference_watch(
                    &mut watch.reference,
                    &mut watch.carry,
                    &mut watch.area,
                )
            }
            .map_err(io_err("fu_gpu_swe_read_reference_watch"))?;
        }
        Ok(())
    }

    /// Keep the run's extremes on the device from here on, starting from `seed`.
    pub fn envelope_start(&mut self, seed: &mut SweEnvelope) -> Result<(), AccelError> {
        let raw = seed.raw(self.num_physical, self.num_faces)?;
        // SAFETY: `raw` checked every array against the mesh.
        unsafe { self.handle.envelope_start(&raw) }.map_err(io_err("fu_gpu_swe_envelope_start"))
    }

    /// Fold the accepted state into the extremes at `days`, without waiting.
    pub fn envelope_update(&mut self, days: f32) -> Result<(), AccelError> {
        self.handle
            .envelope_update(days)
            .map_err(io_err("fu_gpu_swe_envelope_update"))
    }

    /// Bring the extremes back into `out` (arrays of the seed's lengths) in one transfer.
    pub fn envelope_read(&mut self, out: &mut SweEnvelope) -> Result<(), AccelError> {
        let started = std::time::Instant::now();
        let raw = out.raw(self.num_physical, self.num_faces)?;
        // SAFETY: `raw` checked every array against the mesh, and `out` is borrowed mutably.
        unsafe { self.handle.envelope_read(&raw) }.map_err(io_err("fu_gpu_swe_envelope_read"))?;
        let seconds = started.elapsed().as_secs_f64();
        with_stats(|stats| stats.readback_s += seconds);
        record_blocking_read(out.bytes(), started);
        Ok(())
    }

    /// A ring for this session's output rows.
    pub fn io_ring(&mut self) -> Result<IoRing, AccelError> {
        self.handle.io_ring().map_err(io_err("fu_gpu_swe_io_ring"))
    }

    /// Queue a copy of the accepted state; the row is read with [`Self::snapshot_layout`].
    pub fn snapshot(&mut self, ring: &IoRing) -> Result<u64, AccelError> {
        self.handle
            .snapshot(ring)
            .map_err(io_err("fu_gpu_swe_snapshot"))
    }

    pub fn snapshot_layout(&self) -> SweSnapshotLayout {
        SweSnapshotLayout {
            cells: self.num_cells,
            faces: self.num_faces,
        }
    }

    /// Overwrite the carried velocity of some faces.
    pub fn set_carry(&mut self, faces: &[i32], velocity: &[f64]) -> Result<(), AccelError> {
        self.handle
            .set_carry(faces, velocity)
            .map_err(|(status, msg)| {
                AccelError::Backend(format!("fu_gpu_swe_set_carry ({status:?}): {msg}"))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Device tests run with --test-threads=1. Keep each session's controls
    // local so an opted-in run retains its preconditioner between tests.
    fn open_test_session<const N: usize>(
        mesh: &SweVramMesh,
        stage: &[f64],
        velocity: &[f64],
        vars: [(&str, &str); N],
    ) -> Result<GpuVramSweSession, AccelError> {
        let saved = vars.map(|(key, _)| std::env::var_os(key));
        // SAFETY: no other thread reads the environment during device tests.
        for (key, value) in vars {
            unsafe { std::env::set_var(key, value) };
        }
        let result = GpuVramSweSession::new(mesh, stage, velocity, *crate::options());
        for ((key, _), prev) in vars.into_iter().zip(saved) {
            // SAFETY: as above. Restore the caller's exact switch values.
            unsafe {
                if let Some(value) = prev {
                    std::env::set_var(key, value);
                } else {
                    std::env::remove_var(key);
                }
            }
        }
        result
    }

    #[test]
    fn validation_names_the_disagreeing_array() {
        let mesh = SweVramMesh {
            num_cells: 2,
            num_physical: 1,
            num_faces: 1,
            num_nodes: 2,
            local_inertia: true,
            gravity: 32.174,
            cell_min_elev: vec![0.0; 2],
            cell_surface_area: vec![1.0; 2],
            cell_vol_ptr: vec![0, 0, 0],
            ring_ptr: vec![0, 1, 1],
            ring_face: vec![0],
            ring_orient: vec![1],
            face_cells: vec![0, 1],
            face_points: vec![0, 1],
            face_normal: vec![1.0, 0.0],
            face_length: vec![1.0],
            face_min_elev: vec![0.0],
            face_inv_dist: vec![1.0],
            face_tab_ptr: vec![0, 0],
            tangent_face: vec![0; 6],
            tangent_coef: vec![0.0; 6],
            boundary_side: vec![0],
            upper_row_ptr: vec![0, 1],
            upper_col_idx: vec![0],
            face_upper_slot: vec![-1],
            ..SweVramMesh::default()
        };
        assert_eq!(mesh.validate(), Ok(()));
        let short = SweVramMesh {
            face_inv_dist: Vec::new(),
            ..mesh.clone()
        };
        let err = short.validate().unwrap_err();
        assert!(err.contains("face_inv_dist"), "{err}");
        // SWE-ELM needs the trace and fit stencils as well.
        let elm = SweVramMesh {
            local_inertia: false,
            ..mesh
        };
        assert!(elm.validate().unwrap_err().contains("ring_edge"));
    }

    #[test]
    fn split_table_preserves_vertical_roughness_and_legacy_bits() {
        let (mut m, _, _) = walled_strip(4);
        m.tab_geom[0] = -0.0;
        m.tab_n[..3].copy_from_slice(&[0.031, 0.035, 0.051]);
        m.validate().unwrap();
        let a = m.interleaved_table();
        let mut storm = m.clone();
        storm.tab_n[1] = 0.043;
        let b = storm.interleaved_table();
        assert_eq!(a[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!((a[3], a[7], a[11]), (0.031, 0.035, 0.051));
        assert_eq!(b[7], 0.043);
        assert_eq!(
            a.iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count(),
            1
        );
        storm.tab_n.pop();
        assert!(storm.validate().unwrap_err().contains("tab_n"));
        m.face_tab_ptr[2] = 0;
        assert!(m.validate().is_err());
    }

    /// A walled SWE-LIA channel strip of `cells` 10 ft x 10 ft cells on a flat bed, every
    /// perimeter face with its own ghost cell, and the start: a sloped water surface at rest.
    fn walled_strip(cells: usize) -> (SweVramMesh, Vec<f64>, Vec<f64>) {
        let (dx, width, n) = (10.0_f64, 10.0_f64, 0.03_f32);
        let p = cells;
        let ghosts = 2 * p + 2;
        let c = p + ghosts;
        let nodes = 2 * (p + 1);
        let bottom = |k: usize| k as i32;
        let top = |k: usize| (p + 1 + k) as i32;
        let mut m = SweVramMesh {
            num_cells: c,
            num_physical: p,
            num_nodes: nodes,
            local_inertia: true,
            gravity: 32.174,
            manning_scale: 0.0,
            ..SweVramMesh::default()
        };
        // Faces: interior faces 0..p-1, then per cell its bottom and top walls, then both ends.
        let mut ghost = p;
        let face = |m: &mut SweVramMesh, a: usize, b: usize, pts: [i32; 2], normal: [f64; 2]| {
            m.face_cells.extend([a as i32, b as i32]);
            m.face_points.extend(pts);
            m.face_normal.extend(normal);
            let length = if normal[0] == 0.0 { dx } else { width };
            m.face_length.push(length as f32);
            m.face_min_elev.push(0.0);
            m.face_inv_dist.push(1.0 / dx);
            let l = length as f32;
            m.tab_geom
                .extend([0.0, 0.0, 0.0, 0.01, 0.01 * l, l, 10.0, 10.0 * l, l]);
            m.tab_n.extend([n; 3]);
            m.face_tab_ptr.push(m.tab_n.len() as i32);
            m.boundary_side.push(if b >= p { 0 } else { -1 });
            m.num_faces += 1;
            m.num_faces - 1
        };
        m.face_tab_ptr.push(0);
        let mut interior = Vec::new();
        for i in 0..p - 1 {
            interior.push(face(
                &mut m,
                i,
                i + 1,
                [bottom(i + 1), top(i + 1)],
                [1.0, 0.0],
            ));
        }
        let mut walls = Vec::new();
        for i in 0..p {
            let low = face(&mut m, i, ghost, [bottom(i), bottom(i + 1)], [0.0, -1.0]);
            let high = face(&mut m, i, ghost + 1, [top(i), top(i + 1)], [0.0, 1.0]);
            ghost += 2;
            walls.push((low, high));
        }
        let left = face(&mut m, 0, ghost, [top(0), bottom(0)], [-1.0, 0.0]);
        let right = face(&mut m, p - 1, ghost + 1, [bottom(p), top(p)], [1.0, 0.0]);
        let f = m.num_faces;
        for k in 0..f {
            m.tangent_face.extend([k as i32; 6]);
            m.tangent_coef.extend([0.0; 6]);
        }
        // Rings, counterclockwise: bottom, right, top, left.
        m.ring_ptr.push(0);
        m.cell_vol_ptr.push(0);
        for i in 0..c {
            if let Some(&(low, high)) = walls.get(i) {
                let east = if i + 1 < p { interior[i] } else { right };
                let west = if i > 0 { interior[i - 1] } else { left };
                for (face, orient) in [
                    (low, 1),
                    (east, 1),
                    (high, 1),
                    (west, if i > 0 { -1 } else { 1 }),
                ] {
                    m.ring_face.push(face as i32);
                    m.ring_orient.push(orient);
                }
                m.cell_vol
                    .extend([0.0, 0.0, 10.0, (10.0 * dx * width) as f32]);
                m.cell_surface_area.push((dx * width) as f32);
            } else {
                m.cell_surface_area.push(0.0);
            }
            m.cell_min_elev.push(0.0);
            m.ring_ptr.push(m.ring_face.len() as i32);
            m.cell_vol_ptr.push((m.cell_vol.len() / 2) as i32);
        }
        // Upper pattern: each cell links to the next one.
        for i in 0..p {
            m.upper_row_ptr.push(m.upper_col_idx.len() as i32);
            m.upper_col_idx.push(i as i32);
            if i + 1 < p {
                m.upper_col_idx.push((i + 1) as i32);
            }
        }
        m.upper_row_ptr.push(m.upper_col_idx.len() as i32);
        m.face_upper_slot = vec![-1; f];
        for (i, &face) in interior.iter().enumerate() {
            m.face_upper_slot[face] = m.upper_row_ptr[i] + 1;
        }
        let mut start = vec![0.0; c];
        for (i, stage) in start.iter_mut().enumerate().take(p) {
            *stage = 1.0 - 0.5 * i as f64 / (p - 1) as f64;
        }
        for k in p - 1..f {
            let (a, b) = (
                m.face_cells[2 * k] as usize,
                m.face_cells[2 * k + 1] as usize,
            );
            if b >= p {
                start[b] = start[a];
            }
        }
        (m, start, vec![0.0; f])
    }

    /// The device engine moves water down the slope of a walled strip and keeps its volume.
    /// Runs where the CUDA plugin with the SWE exports loads; skipped elsewhere.
    #[test]
    fn walled_strip_conserves_volume_on_the_device() {
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(8);
        mesh.validate().expect("strip mesh is consistent");
        let area = 100.0;
        let volume = |stage: &[f64]| stage[..8].iter().map(|z| z * area).sum::<f64>();
        let start = volume(&stage);
        let mut session =
            GpuVramSweSession::new(&mesh, &stage, &velocity, *crate::options()).expect("session");
        let controls = SweVramControls {
            seconds: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            maximum_sweeps: 20,
            warmup: false,
        };
        let mut state = SweVramState::default();
        for step in 0..30 {
            let (out, _) = session
                .step(controls, &[], None, None)
                .expect("device step");
            assert!(out.sweeps >= 1 && out.pressure_solves >= 1, "{out:?}");
            session.read_state(&mut state).expect("readback");
            assert!(
                state.stage[..8]
                    .iter()
                    .all(|z| z.is_finite() && (0.0..=1.5).contains(z))
            );
            if step == 0 {
                // Water starts to run from the high end toward the low end.
                assert!(
                    state.normal_velocity[0] > 0.0,
                    "{:?}",
                    state.normal_velocity
                );
            }
        }
        let end = volume(&state.stage);
        assert!(
            ((end - start) / start).abs() < 1e-6,
            "volume {start} -> {end}"
        );
    }

    /// The certified stop reaches the state of the full 2-norm stop, with no more Krylov
    /// iterations, and a second run with it repeats bit for bit. The switch is read when a
    /// session is created.
    #[test]
    fn certified_stop_keeps_the_state_on_the_device() {
        const SWITCH: &str = "FAST_UNSTEADY_GPU_SWE_CERT_STOP";
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(3000);
        let controls = SweVramControls {
            seconds: 5.0,
            stage_tolerance: 1e-3,
            volume_tolerance: 1e-3,
            maximum_sweeps: 20,
            warmup: false,
        };
        let run = |switch: &str| {
            // The norm-only reference has no certificate to authorize IR.
            let mut session = open_test_session(
                &mesh,
                &stage,
                &velocity,
                [
                    (SWITCH, switch),
                    ("FAST_UNSTEADY_GPU_PRECOND", "amg"),
                    ("FAST_UNSTEADY_GPU_SWE_FUSED", "0"),
                    ("FAST_UNSTEADY_GPU_SWE_FP32_IR", "0"),
                ],
            )
            .expect("session");
            let mut state = SweVramState::default();
            let mut krylov = 0;
            for _ in 0..20 {
                let (out, _) = session
                    .step(controls, &[], None, None)
                    .expect("device step");
                krylov += out.krylov_iters;
            }
            session.read_state(&mut state).expect("readback");
            (state, krylov)
        };
        let (full, full_iters) = run("0");
        let (cert, cert_iters) = run("1");
        let (again, again_iters) = run("1");
        let worst = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let stage = worst(&full.stage[..3000], &cert.stage[..3000]);
        let velocity = worst(&full.normal_velocity, &cert.normal_velocity);
        eprintln!(
            "krylov {full_iters} -> {cert_iters}, stage {stage:e} ft, velocity {velocity:e} ft/s"
        );
        assert!(cert_iters <= full_iters, "{full_iters} -> {cert_iters}");
        assert!(stage < 1e-4, "stage differs by {stage} ft");
        assert!(velocity < 1e-3, "velocity differs by {velocity} ft/s");
        assert_eq!(cert_iters, again_iters);
        assert!(cert.stage == again.stage && cert.normal_velocity == again.normal_velocity);
    }

    /// Without settings a multigrid pressure solve ends at a relative residual of 1e-12 and nothing
    /// else, as `docs/gpu-swe-vram.md` says. The stop before 0.7.0 (`CERT_STOP=1`) leaves an error
    /// at least a hundred times larger, which cells that don't settle amplify. A tolerance named in
    /// the environment stands.
    #[test]
    fn multigrid_pressure_solves_end_near_round_off_on_the_device() {
        const TOL: &str = "FAST_UNSTEADY_GPU_AMG_TOL";
        const STOP: &str = "FAST_UNSTEADY_GPU_SWE_CERT_STOP";
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        if [TOL, STOP, "FAST_UNSTEADY_GPU_PRECOND"]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
        {
            eprintln!("skipped: the environment sets the stop");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(3000);
        let controls = SweVramControls {
            seconds: 5.0,
            stage_tolerance: 1e-3,
            volume_tolerance: 1e-3,
            maximum_sweeps: 20,
            warmup: false,
        };
        let run = |session: Result<GpuVramSweSession, AccelError>| {
            let mut session = session.expect("session");
            let mut krylov = 0;
            for _ in 0..20 {
                let (out, _) = session
                    .step(controls, &[], None, None)
                    .expect("device step");
                krylov += out.krylov_iters;
            }
            let mut state = SweVramState::default();
            session.read_state(&mut state).expect("readback");
            (state, krylov)
        };
        let open = |tol: &str| open_test_session(&mesh, &stage, &velocity, [(TOL, tol)]);
        let (default, default_iters) = run(open_test_session(&mesh, &stage, &velocity, []));
        let (named, named_iters) = run(open("1e-12"));
        let (_, loose_iters) = run(open("1e-9"));
        let (exact, _) = run(open("1e-14"));
        let (earlier, earlier_iters) =
            run(open_test_session(&mesh, &stage, &velocity, [(STOP, "1")]));
        let error = |state: &SweVramState| {
            state.stage[..3000]
                .iter()
                .zip(&exact.stage)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let (now, before) = (error(&default), error(&earlier));
        eprintln!(
            "krylov {earlier_iters} (earlier), {loose_iters} (1e-9), {default_iters}; largest \
             stage error {before:e} ft (earlier), {now:e} ft"
        );
        assert_eq!(default_iters, named_iters);
        assert!(default.stage == named.stage && default.normal_velocity == named.normal_velocity);
        assert!(loose_iters < default_iters);
        assert!(
            now < 1e-9 && 100.0 * now < before,
            "{before:e} ft -> {now:e} ft"
        );
    }

    #[test]
    fn sparse_swe_keeps_dry_tiles_rain_and_opening_halos_bitwise() {
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        // A last one-lane tile, empty interior tiles and rain on disconnected
        // rows across a tile boundary. Follow the full grid with a wet opening.
        let (mesh, mut stage, velocity) = walled_strip(2049);
        stage.fill(0.0);
        let controls = SweVramControls {
            seconds: 0.25,
            stage_tolerance: 1e-3,
            volume_tolerance: 1e-3,
            maximum_sweeps: 20,
            warmup: false,
        };
        let run = |sparse: &str| {
            let mut session = open_test_session(
                &mesh,
                &stage,
                &velocity,
                [
                    ("FAST_UNSTEADY_GPU_PRECOND", "jacobi"),
                    ("FAST_UNSTEADY_GPU_SWE_FUSED", "1"),
                    ("FAST_UNSTEADY_GPU_SWE_SPARSE", sparse),
                ],
            )
            .unwrap();
            let mut rain = vec![0.0; mesh.num_physical];
            let mut history = Vec::new();
            for step in 0..5 {
                if step == 1 {
                    rain[255] = 3.0;
                    rain[256] = 5.0;
                    rain[2048] = 1.0;
                }
                let (out, _) = if step == 2 || step == 3 {
                    session.step(controls, &[], None, Some(&[]))
                } else {
                    session.step(controls, &[], Some(&rain), None)
                }
                .unwrap();
                if step == 2 {
                    assert!(out.active_cells < 100);
                }
                let mut state = SweVramState::default();
                session.read_state(&mut state).unwrap();
                if step == 1 {
                    assert!(state.stage[255] > 0.0 && state.stage[2048] > 0.0);
                }
                let mut areas = vec![0.0; mesh.num_faces];
                session.read_sections(&mut areas, None).unwrap();
                let bits = state
                    .stage
                    .into_iter()
                    .chain(state.reference_stage)
                    .chain(state.normal_velocity)
                    .chain(state.carry_velocity)
                    .chain(areas)
                    .map(f64::to_bits)
                    .collect::<Vec<_>>();
                history.push((
                    out.sweeps,
                    out.pressure_solves,
                    out.krylov_iters,
                    out.converged,
                    out.reached_limit,
                    out.correction_cell,
                    out.residual_cell,
                    bits,
                ));
            }
            history
        };
        assert_eq!(run("0"), run("1"));
    }

    #[test]
    fn accepted_snapshot_restores_next_step_and_refuses_incompatible_sessions() {
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(513);
        // At 10 s the two-step walk exceeds the fused gate on the first
        // solve. Assembled Jacobi still converges within the larger cap.
        for seconds in [0.25, 10.0] {
            let mut assembled = None;
            let controls = SweVramControls {
                seconds,
                stage_tolerance: 1e-3,
                volume_tolerance: 1e-3,
                maximum_sweeps: 20,
                warmup: true,
            };
            for fused in ["0", "1"] {
                let open = |mesh: &SweVramMesh| {
                    // The assembled-vs-fused control compares FP64 in both sessions.
                    open_test_session(
                        mesh,
                        &stage,
                        &velocity,
                        [
                            ("FAST_UNSTEADY_GPU_PRECOND", "jacobi"),
                            ("FAST_UNSTEADY_GPU_SWE_FUSED", fused),
                            ("FAST_UNSTEADY_GPU_SWE_FP32_IR", "0"),
                            ("FAST_UNSTEADY_GPU_JACOBI_MAX_ITERS", "512"),
                        ],
                    )
                    .unwrap()
                };
                let mut source = open(&mesh);
                assert!(source.export_state().is_err());
                // This fixture is SWE-LIA. Non-unit theta only applies to ELM.
                assert!(source.set_theta(0.6).is_err());
                source.step(controls, &[], None, None).unwrap();
                // Exercise a non-empty correction and convergence history before the fork.
                for _ in 0..7 {
                    source.step(controls, &[], None, None).unwrap();
                }
                let saved = source.export_state().unwrap();
                // Unit theta is valid between steps. A non-unit weight is
                // still invalid on this local-inertia fixture.
                source.set_theta(1.0).unwrap();
                assert!(source.set_theta(0.6).is_err());
                let mut other = mesh.clone();
                other.gravity *= 1.01;
                assert!(open(&other).import_state(&saved).is_err());
                let mut rougher = mesh.clone();
                rougher.tab_n[1] += 0.001;
                assert!(open(&rougher).import_state(&saved).is_err());
                let advance = |mut session: GpuVramSweSession| {
                    session.step(controls, &[], None, None).unwrap();
                    let mut state = SweVramState::default();
                    session.read_state(&mut state).unwrap();
                    state
                        .stage
                        .into_iter()
                        .chain(state.reference_stage)
                        .chain(state.normal_velocity)
                        .chain(state.carry_velocity)
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                };
                let expected = advance(source);
                if seconds == 10.0 {
                    if let Some(reference) = assembled.take() {
                        assert_eq!(expected, reference);
                    } else {
                        assembled = Some(expected.clone());
                    }
                }
                for _ in 0..2 {
                    let mut fork = open(&mesh);
                    fork.import_state(&saved).unwrap();
                    assert!(fork.import_state(&saved).is_err());
                    assert_eq!(advance(fork), expected);
                }
            }
        }
    }

    #[test]
    fn fp32_ir_certifies_and_a_cap_restarts_the_original_system() {
        if !vram_swe_available() || !AgmgLibrary::global().unwrap().has_ir_stats() {
            eprintln!("skipped: no CUDA plugin with IR support");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(513);
        let run = |ir: &str, cap: &str| {
            let vars = [
                ("FAST_UNSTEADY_GPU_PRECOND", "jacobi"),
                ("FAST_UNSTEADY_GPU_SWE_FUSED", "on"),
                ("FAST_UNSTEADY_GPU_SWE_FP32_IR", ir),
                ("FAST_UNSTEADY_GPU_JACOBI_MAX_ITERS", cap),
                ("FAST_UNSTEADY_GPU_JACOBI_TIGHTEN", "0.0001"),
            ];
            let mut session = open_test_session(&mesh, &stage, &velocity, vars).unwrap();
            let controls = SweVramControls {
                seconds: 0.25,
                stage_tolerance: 1e-3,
                volume_tolerance: 1e-3,
                maximum_sweeps: 20,
                warmup: false,
            };
            session.step(controls, &[], None, None).unwrap();
            let mut state = SweVramState::default();
            session.read_state(&mut state).unwrap();
            (session.ir_seen, state.stage)
        };
        let ([attempts, certified, fallbacks], result) = run("YeS", "64");
        assert!(certified > 0 && attempts == certified + fallbacks);
        let (_, reference) = run("off", "64");
        assert!(
            reference
                .iter()
                .zip(result)
                .all(|(a, b)| (a - b).abs() < 1e-8)
        );
        let ([_, _, fallback], capped) = run("on", "1");
        assert!(fallback > 0);
        let (_, restart) = run("off", "1");
        assert!(
            restart
                .iter()
                .zip(capped)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    /// Point-Jacobi PCG reaches the state of the multigrid solves, repeats bit for bit, and hands a
    /// solve it cannot finish under its iteration cap to multigrid. The switches are read when a
    /// session is created; one that cannot be read is refused.
    #[test]
    fn jacobi_keeps_the_state_and_falls_back_on_the_device() {
        const PRECOND: &str = "FAST_UNSTEADY_GPU_PRECOND";
        const CAP: &str = "FAST_UNSTEADY_GPU_JACOBI_MAX_ITERS";
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let (mesh, stage, velocity) = walled_strip(3000);
        let controls = SweVramControls {
            seconds: 5.0,
            stage_tolerance: 1e-3,
            volume_tolerance: 1e-3,
            maximum_sweeps: 20,
            warmup: false,
        };
        let open = |precond: &str, cap: &str| {
            // This control compares assembled Jacobi with AMG. Fused IR
            // requires Jacobi and would invalidate the AMG reference.
            open_test_session(
                &mesh,
                &stage,
                &velocity,
                [
                    (PRECOND, precond),
                    (CAP, cap),
                    ("FAST_UNSTEADY_GPU_SWE_FUSED", "0"),
                    ("FAST_UNSTEADY_GPU_SWE_FP32_IR", "0"),
                ],
            )
        };
        let run = |precond: &str, cap: &str| {
            let mut session = open(precond, cap).expect("session");
            let mut state = SweVramState::default();
            let mut krylov = 0;
            for _ in 0..80 {
                let (out, _) = session
                    .step(controls, &[], None, None)
                    .expect("device step");
                krylov += out.krylov_iters;
            }
            session.read_state(&mut state).expect("readback");
            (state, krylov)
        };
        let (amg, amg_iters) = run("amg", "64");
        for cap in ["100000", "2"] {
            let (jacobi, iters) = run("jacobi", cap);
            let (again, again_iters) = run("auto", cap);
            let worst = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max)
            };
            let stage = worst(&amg.stage[..3000], &jacobi.stage[..3000]);
            let velocity = worst(&amg.normal_velocity, &jacobi.normal_velocity);
            eprintln!(
                "cap {cap}: krylov {amg_iters} -> {iters}, stage {stage:e} ft, velocity \
                 {velocity:e} ft/s"
            );
            assert!(stage < 1e-4, "stage differs by {stage} ft");
            assert!(velocity < 1e-3, "velocity differs by {velocity} ft/s");
            assert_eq!(iters, again_iters);
            assert!(jacobi.stage == again.stage);
            assert!(jacobi.normal_velocity == again.normal_velocity);
        }
        for (precond, cap, named) in [("ilu", "64", PRECOND), ("jacobi", "0", CAP)] {
            let refused = open(precond, cap).err().expect("a refusal").to_string();
            assert!(refused.contains(named), "{refused}");
        }
    }

    /// A coupled step takes a structure inflow on its connection face, holds that face's
    /// accepted velocity at zero, and opens on the selection of the wet cells.
    #[test]
    fn coupled_strip_takes_the_connection_inflow_on_the_device() {
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let cells = 100;
        let (mesh, mut stage, velocity) = walled_strip(cells);
        // Only the high end starts wet.
        for stage in &mut stage {
            if *stage < 0.95 {
                *stage = 0.0;
            }
        }
        mesh.validate().expect("strip mesh is consistent");
        let (left, right) = (mesh.num_faces - 2, mesh.num_faces - 1);
        let area = 100.0;
        let volume = |stage: &[f64]| stage[..cells].iter().map(|z| z * area).sum::<f64>();
        let start = volume(&stage);
        let mut session =
            GpuVramSweSession::new(&mesh, &stage, &velocity, *crate::options()).expect("session");
        let controls = SweVramControls {
            seconds: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            maximum_sweeps: 20,
            warmup: false,
        };
        let inflow = CudaSweBoundaryFace {
            face: right as i32,
            cell: (cells - 1) as i32,
            outward_sign: 1,
            kind: crate::loader::SWE_BC_CONNECTION,
            discharge: -2.0,
            ..CudaSweBoundaryFace::default()
        };
        let structure = [left as i32, right as i32];
        let mut state = SweVramState::default();
        let steps = 30;
        for step in 0..steps {
            let (out, _) = session
                .step(controls, &[inflow], None, Some(&structure))
                .expect("coupled device step");
            if step == 0 {
                assert!(
                    out.active_cells > 0 && (out.active_cells as usize) < cells,
                    "the coupled step opens on the wet selection: {out:?}"
                );
            }
            session.read_state(&mut state).expect("readback");
            assert!(
                state.stage[..cells]
                    .iter()
                    .all(|z| z.is_finite() && (0.0..=1.5).contains(z))
            );
            assert_eq!(state.normal_velocity[right], 0.0);
        }
        let end = volume(&state.stage);
        let expected = start + 2.0 * steps as f64;
        assert!(
            ((end - expected) / expected).abs() < 1e-3,
            "volume {start} -> {end}, expected {expected}"
        );
    }

    /// A standalone step of a nearly dry mesh, passed as coupled with no structure faces,
    /// opens on the selection of the wet cells and keeps the volume of the walled strip.
    #[test]
    fn standalone_dry_start_opens_on_the_wet_selection_on_the_device() {
        if !vram_swe_available() {
            eprintln!("skipped: no CUDA plugin with fu_gpu_swe_* exports");
            return;
        }
        let cells = 100;
        let (mesh, mut stage, velocity) = walled_strip(cells);
        for stage in &mut stage {
            if *stage < 0.95 {
                *stage = 0.0;
            }
        }
        mesh.validate().expect("strip mesh is consistent");
        let area = 100.0;
        let volume = |stage: &[f64]| stage[..cells].iter().map(|z| z * area).sum::<f64>();
        let start = volume(&stage);
        let mut session =
            GpuVramSweSession::new(&mesh, &stage, &velocity, *crate::options()).expect("session");
        let controls = SweVramControls {
            seconds: 1.0,
            stage_tolerance: 1e-6,
            volume_tolerance: 1e-6,
            maximum_sweeps: 20,
            warmup: false,
        };
        let mut state = SweVramState::default();
        for step in 0..10 {
            let (out, _) = session
                .step(controls, &[], None, Some(&[]))
                .expect("standalone partial-opening device step");
            if step == 0 {
                assert!(
                    out.active_cells > 0 && (out.active_cells as usize) < cells,
                    "the standalone step opens on the wet selection: {out:?}"
                );
            }
            session.read_state(&mut state).expect("readback");
            assert!(
                state.stage[..cells]
                    .iter()
                    .all(|z| z.is_finite() && (0.0..=1.5).contains(z))
            );
        }
        let end = volume(&state.stage);
        assert!(
            ((end - start) / start).abs() < 1e-6,
            "volume {start} -> {end}"
        );
    }
}
