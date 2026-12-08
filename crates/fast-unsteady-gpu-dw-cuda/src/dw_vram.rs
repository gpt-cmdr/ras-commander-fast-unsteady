//! Safe RAII wrapper for the Full VRAM-Resident Semi-Implicit 2D Diffusion Wave CUDA engine
//! (`fu_gpu_dw_*` in `libfast_unsteady_gpu_agmg.{so,dll}`).
//!
//! Keeps 100% of 7.0.2 DW face forcing, warp-coalesced `AoSoA-32` subgrid HTAB lookups,
//! atomic-free CSR matrix assembly, zero-H2D frozen-$\mathbf{P}$ Galerkin refresh, Casulli
//! inner volume-balance Newton iterations, and AGMG Krylov solves inside GPU VRAM in FP64.
//!
//! Controlled at runtime by `FAST_UNSTEADY_GPU_DW_VRAM`:
//! - Default (unset or any value other than `"0"`/`"false"`): enabled on qualifying standalone
//!   single-area 2D DW plans when the loaded plugin exports `fu_gpu_dw_*`.
//! - `"0"` or `"false"`: forces fallback to the hybrid CPU-assembly + GPU-AGMG path.

use crate::backend::CudaAgmgBackend;
use crate::loader::{
    AgmgLibrary, CudaDwConfig, CudaDwFluxBc, CudaDwMeshDesc, CudaDwNormalDepthBc, CudaDwStageBc,
    CudaDwStepInput, CudaDwStepOutput, DW_ABI_VERSION, FfiStatus, GpuDwHandle, PREC_FP64,
    PREC_MP_SAFE_F32_ALL,
};
use crate::solver::{GpuAmgOptions, record_device_meta};
use fast_unsteady_accel_abi::{ABI_VERSION, AccelError, DeviceCapabilities, UnsteadyAccelBackend};
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide telemetry for the Full VRAM-Resident 2D DW engine (exposed in `engine_report.gpu_amg.vram_dw`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuVramDwStats {
    pub vram_dw_steps: u64,
    pub gpu_forcing_s: f64,
    pub gpu_assemble_s: f64,
    pub gpu_refresh_s: f64,
    pub gpu_rows_spmv_s: f64,
    pub gpu_solve_s: f64,
    pub readbacks: u64,
}

static STAT_STEPS: AtomicU64 = AtomicU64::new(0);
static STAT_FORCING_NS: AtomicU64 = AtomicU64::new(0);
static STAT_ASSEMBLE_NS: AtomicU64 = AtomicU64::new(0);
static STAT_REFRESH_NS: AtomicU64 = AtomicU64::new(0);
static STAT_ROWS_SPMV_NS: AtomicU64 = AtomicU64::new(0);
static STAT_SOLVE_NS: AtomicU64 = AtomicU64::new(0);
static STAT_READBACKS: AtomicU64 = AtomicU64::new(0);

fn add_ms(counter: &AtomicU64, ms: f64) {
    if ms.is_finite() && ms > 0.0 {
        counter.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
    }
}

/// Snapshot process-wide Full VRAM-Resident DW counters.
pub fn vram_dw_stats() -> GpuVramDwStats {
    GpuVramDwStats {
        vram_dw_steps: STAT_STEPS.load(Ordering::Relaxed),
        gpu_forcing_s: STAT_FORCING_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_assemble_s: STAT_ASSEMBLE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_refresh_s: STAT_REFRESH_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_rows_spmv_s: STAT_ROWS_SPMV_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_solve_s: STAT_SOLVE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        readbacks: STAT_READBACKS.load(Ordering::Relaxed),
    }
}

/// Whether `FAST_UNSTEADY_GPU_DW_VRAM` allows the full VRAM-resident DW path (default `true`).
pub fn vram_dw_env_enabled() -> bool {
    match std::env::var("FAST_UNSTEADY_GPU_DW_VRAM") {
        Ok(v) => {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

/// Whether `FAST_UNSTEADY_GPU_DW_VRAM` explicitly forces the VRAM path even on small grids.
pub fn vram_dw_env_forced() -> bool {
    std::env::var("FAST_UNSTEADY_GPU_DW_VRAM")
        .ok()
        .is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("force")
        })
}

/// Whether the dynamically loaded CUDA plugin is present and exports `fu_gpu_dw_*`.
pub fn vram_dw_available() -> bool {
    AgmgLibrary::global().is_ok_and(AgmgLibrary::has_vram_dw)
}

/// Safe borrowed mesh, CSR, `dw_gradient`, and subgrid HTAB descriptor for [`GpuVramDwSession::new`].
pub struct DwVramMeshInput<'a> {
    pub num_cells: usize,
    pub num_faces: usize,
    pub cell_min_elev: &'a [f32],
    pub cell_surface_area: &'a [f32],
    pub initial_stage: &'a [f64],
    pub upper_row_ptr: &'a [i32],
    pub upper_col_idx: &'a [i32],
    pub face_cell_a: &'a [i32],
    pub face_cell_b: &'a [i32],
    pub face_length: &'a [f32],
    pub face_min_elev: &'a [f32],
    pub face_inv_dist: &'a [f64],
    pub face_upper_slot: &'a [i32],
    pub face_is_boundary: &'a [u8],
    pub face_boundary_sign: &'a [i8],
    pub face_type: &'a [u8],
    pub cell_face_offsets: &'a [u32],
    pub cell_face_entries: &'a [u32],
    pub grad_row_ptr: &'a [i32],
    pub grad_nbr_face: &'a [i32],
    pub grad_weight: &'a [f64],
    pub cell_htab_offsets: &'a [u32],
    pub cell_htab_elev: &'a [f32],
    pub cell_htab_vol: &'a [f32],
    pub face_htab_offsets: &'a [u32],
    pub face_htab_elev: &'a [f32],
    pub face_htab_area: &'a [f32],
    pub face_htab_perim: &'a [f32],
    pub face_htab_manning_n: &'a [f32],
}

/// Safe per-step boundary forcing & tolerance controls for [`GpuVramDwSession::step`].
pub struct DwVramStepInput<'a> {
    pub dt: f64,
    pub theta: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub max_iterations: usize,
    pub stage_faces: &'a [CudaDwStageBc],
    pub flux_faces: &'a [CudaDwFluxBc],
    pub normal_depth_faces: &'a [CudaDwNormalDepthBc],
    pub source_rates: Option<&'a [f64]>,
}

/// Safe RAII session owning a VRAM-resident 2D Diffusion Wave CUDA engine (`FuGpuDwHandle`).
pub struct GpuVramDwSession {
    handle: GpuDwHandle,
    num_cells: usize,
    num_faces: usize,
    device: DeviceCapabilities,
}

impl GpuVramDwSession {
    /// Upload static 2D mesh geometry, CSRs, `dw_gradient` stencils, `AoSoA-32` HTABs, and initial
    /// stage into GPU VRAM once, enforcing `MemoryBudget` before allocation.
    pub fn new(mesh: &DwVramMeshInput<'_>, opts: GpuAmgOptions) -> Result<Self, AccelError> {
        let n = mesh.num_cells;
        let nf = mesh.num_faces;
        if n == 0 || nf == 0 {
            return Err(AccelError::Backend("VRAM DW mesh must be non-empty".into()));
        }
        if mesh.cell_min_elev.len() != n
            || mesh.cell_surface_area.len() != n
            || mesh.initial_stage.len() != n
            || mesh.upper_row_ptr.len() != n + 1
            || mesh.cell_face_offsets.len() != n + 1
            || mesh.cell_htab_offsets.len() != n + 1
            || mesh.face_cell_a.len() != nf
            || mesh.face_cell_b.len() != nf
            || mesh.face_length.len() != nf
            || mesh.face_min_elev.len() != nf
            || mesh.face_inv_dist.len() != nf
            || mesh.face_upper_slot.len() != nf
            || mesh.face_is_boundary.len() != nf
            || mesh.face_boundary_sign.len() != nf
            || mesh.face_type.len() != nf
            || mesh.grad_row_ptr.len() != nf + 1
            || mesh.face_htab_offsets.len() != nf + 1
        {
            return Err(AccelError::Backend(
                "VRAM DW mesh slice lengths disagree with num_cells / num_faces".into(),
            ));
        }
        let n_i32 = i32::try_from(n)
            .map_err(|_| AccelError::Backend("num_cells exceeds i32::MAX".into()))?;
        let nf_i32 = i32::try_from(nf)
            .map_err(|_| AccelError::Backend("num_faces exceeds i32::MAX".into()))?;
        let upper_nnz = i32::try_from(mesh.upper_col_idx.len())
            .map_err(|_| AccelError::Backend("upper_nnz exceeds i32::MAX".into()))?;
        if mesh.upper_row_ptr[n] != upper_nnz {
            return Err(AccelError::Backend(
                "upper_row_ptr[num_cells] disagrees with upper_col_idx.len()".into(),
            ));
        }
        if mesh.cell_face_offsets[n] as usize != mesh.cell_face_entries.len() {
            return Err(AccelError::Backend(
                "cell_face_offsets[num_cells] disagrees with cell_face_entries.len()".into(),
            ));
        }
        if mesh.grad_row_ptr[nf] as usize != mesh.grad_nbr_face.len()
            || mesh.grad_nbr_face.len() != mesh.grad_weight.len()
        {
            return Err(AccelError::Backend(
                "grad_row_ptr[num_faces] disagrees with grad_nbr_face / grad_weight length".into(),
            ));
        }
        let ck = mesh.cell_htab_offsets[n] as usize;
        if ck != mesh.cell_htab_elev.len() || ck != mesh.cell_htab_vol.len() {
            return Err(AccelError::Backend(
                "cell_htab_offsets[num_cells] disagrees with cell HTAB curve arrays".into(),
            ));
        }
        let fk = mesh.face_htab_offsets[nf] as usize;
        if fk != mesh.face_htab_elev.len()
            || fk != mesh.face_htab_area.len()
            || fk != mesh.face_htab_perim.len()
            || fk != mesh.face_htab_manning_n.len()
        {
            return Err(AccelError::Backend(
                "face_htab_offsets[num_faces] disagrees with face HTAB curve arrays".into(),
            ));
        }

        let lib = AgmgLibrary::global()?;
        if !lib.has_vram_dw() {
            return Err(AccelError::Unavailable(
                "loaded CUDA AGMG plugin does not export fu_gpu_dw_*".into(),
            ));
        }
        let backend_abi = CudaAgmgBackend::with_device(opts.device_id);
        let devs = backend_abi.probe_devices()?;
        let device = devs.into_iter().next().ok_or_else(|| {
            AccelError::Unavailable("no CUDA device reported by GPU AGMG plugin".into())
        })?;
        if !device.supports_unsteady_l2_dw() {
            return Err(AccelError::Unavailable(format!(
                "CUDA device '{}' does not meet L2 DW requirements",
                device.name
            )));
        }
        record_device_meta(&device);

        let vram_cap = CudaAgmgBackend::effective_vram_cap(&device, opts.max_vram_mb);
        let cfg = CudaDwConfig {
            abi_version: DW_ABI_VERSION,
            agmg: crate::loader::CudaSolveConfig {
                abi_version: ABI_VERSION,
                device_id: opts.device_id,
                max_vram_bytes: vram_cap,
                tol: opts.tol,
                max_iters: opts.max_iters.min(i32::MAX as usize) as i32,
                cycle_mode: opts.cycle_mode,
                precision_mode: if opts.use_fp64_smoothers {
                    PREC_FP64
                } else {
                    PREC_MP_SAFE_F32_ALL
                },
                freeze_steps: opts.freeze_steps.min(i32::MAX as usize) as i32,
                ..crate::loader::CudaSolveConfig::default()
            },
            ..CudaDwConfig::default()
        };

        let desc = CudaDwMeshDesc {
            abi_version: DW_ABI_VERSION,
            num_cells: n_i32,
            num_faces: nf_i32,
            upper_nnz,
            cell_min_elev: mesh.cell_min_elev.as_ptr(),
            cell_surface_area: mesh.cell_surface_area.as_ptr(),
            initial_stage: mesh.initial_stage.as_ptr(),
            upper_row_ptr: mesh.upper_row_ptr.as_ptr(),
            upper_col_idx: mesh.upper_col_idx.as_ptr(),
            face_cell_a: mesh.face_cell_a.as_ptr(),
            face_cell_b: mesh.face_cell_b.as_ptr(),
            face_length: mesh.face_length.as_ptr(),
            face_min_elev: mesh.face_min_elev.as_ptr(),
            face_inv_dist: mesh.face_inv_dist.as_ptr(),
            face_upper_slot: mesh.face_upper_slot.as_ptr(),
            face_is_boundary: mesh.face_is_boundary.as_ptr(),
            face_boundary_sign: mesh.face_boundary_sign.as_ptr(),
            face_type: mesh.face_type.as_ptr(),
            cell_face_offsets: mesh.cell_face_offsets.as_ptr(),
            cell_face_entries: mesh.cell_face_entries.as_ptr(),
            grad_row_ptr: mesh.grad_row_ptr.as_ptr(),
            grad_nbr_face: mesh.grad_nbr_face.as_ptr(),
            grad_weight: mesh.grad_weight.as_ptr(),
            cell_htab_offsets: mesh.cell_htab_offsets.as_ptr(),
            cell_htab_elev: mesh.cell_htab_elev.as_ptr(),
            cell_htab_vol: mesh.cell_htab_vol.as_ptr(),
            face_htab_offsets: mesh.face_htab_offsets.as_ptr(),
            face_htab_elev: mesh.face_htab_elev.as_ptr(),
            face_htab_area: mesh.face_htab_area.as_ptr(),
            face_htab_perim: mesh.face_htab_perim.as_ptr(),
            face_htab_manning_n: mesh.face_htab_manning_n.as_ptr(),
        };

        // SAFETY: all slice lengths were validated above and remain live for the duration of `create_dw`.
        let handle = unsafe { lib.create_dw(&desc, &cfg) }.map_err(map_dw_err)?;
        Ok(Self {
            handle,
            num_cells: n,
            num_faces: nf,
            device,
        })
    }

    pub fn device(&self) -> &DeviceCapabilities {
        &self.device
    }

    /// Execute one full HEC-RAS 7.0.2 semi-implicit 2D DW timestep 100% in VRAM.
    pub fn step(&mut self, input: &DwVramStepInput<'_>) -> Result<CudaDwStepOutput, AccelError> {
        if let Some(src) = input.source_rates
            && src.len() != self.num_cells
        {
            return Err(AccelError::Backend(
                "VRAM DW source_rates length disagrees with num_cells".into(),
            ));
        }
        let num_stage_faces = i32::try_from(input.stage_faces.len())
            .map_err(|_| AccelError::Backend("stage_faces count exceeds i32::MAX".into()))?;
        let num_flux_faces = i32::try_from(input.flux_faces.len())
            .map_err(|_| AccelError::Backend("flux_faces count exceeds i32::MAX".into()))?;
        let num_normal_depth_faces = i32::try_from(input.normal_depth_faces.len())
            .map_err(|_| AccelError::Backend("normal_depth_faces count exceeds i32::MAX".into()))?;

        let c_in = CudaDwStepInput {
            dt: input.dt,
            theta: input.theta,
            stage_tolerance: input.stage_tolerance,
            volume_tolerance: input.volume_tolerance,
            max_iterations: input.max_iterations.min(i32::MAX as usize) as i32,
            num_stage_faces,
            num_flux_faces,
            num_normal_depth_faces,
            stage_faces: if num_stage_faces > 0 {
                input.stage_faces.as_ptr()
            } else {
                std::ptr::null()
            },
            flux_faces: if num_flux_faces > 0 {
                input.flux_faces.as_ptr()
            } else {
                std::ptr::null()
            },
            normal_depth_faces: if num_normal_depth_faces > 0 {
                input.normal_depth_faces.as_ptr()
            } else {
                std::ptr::null()
            },
            source_rates: input.source_rates.map_or(std::ptr::null(), <[f64]>::as_ptr),
        };

        // SAFETY: all input slices remain valid for the duration of `handle.step`.
        let out = unsafe { self.handle.step(&c_in) }.map_err(map_dw_err)?;
        STAT_STEPS.fetch_add(1, Ordering::Relaxed);
        add_ms(&STAT_FORCING_NS, out.forcing_ms);
        add_ms(&STAT_ASSEMBLE_NS, out.assemble_ms);
        add_ms(&STAT_REFRESH_NS, out.refresh_ms);
        add_ms(&STAT_ROWS_SPMV_NS, out.rows_spmv_ms);
        add_ms(&STAT_SOLVE_NS, out.solve_ms);
        Ok(out)
    }

    /// Read back current cell stages (`len == num_cells`) and/or face discharges (`len == num_faces`)
    /// from GPU VRAM. Call only on output/hydrograph write intervals or final readback.
    pub fn read_state(
        &mut self,
        out_stage: Option<&mut [f64]>,
        out_discharge: Option<&mut [f64]>,
    ) -> Result<(), AccelError> {
        if let Some(s) = out_stage.as_ref()
            && s.len() != self.num_cells
        {
            return Err(AccelError::Backend(
                "VRAM DW read_state stage slice disagrees with num_cells".into(),
            ));
        }
        if let Some(q) = out_discharge.as_ref()
            && q.len() != self.num_faces
        {
            return Err(AccelError::Backend(
                "VRAM DW read_state discharge slice disagrees with num_faces".into(),
            ));
        }
        self.handle
            .read_state(out_stage, out_discharge)
            .map_err(map_dw_err)?;
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn map_dw_err((status, msg): (FfiStatus, String)) -> AccelError {
    match status {
        FfiStatus::NoDevice => AccelError::Unavailable(msg),
        FfiStatus::AbiMismatch => AccelError::AbiVersionMismatch {
            expected: DW_ABI_VERSION,
            found: 0,
        },
        _ => AccelError::Backend(msg),
    }
}
