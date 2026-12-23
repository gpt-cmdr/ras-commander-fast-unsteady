//! Pure-`std` cross-platform dynamic loader (`LoadLibraryW`/`dlopen`) and C ABI bindings for
//! `libfast_unsteady_gpu_agmg.{so,dll}` (zero external Cargo dependencies).

use crate::ensemble::{
    EnsCreateFn, EnsDestroyFn, EnsLastErrorFn, EnsSetupFn, EnsSolveFn, EnsSymbols, EnsUpdateFn,
};
use fast_unsteady_accel_abi::{ABI_VERSION, AccelError};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Shared-library base name (without platform prefix/extension).
pub const LIBRARY_STEM: &str = "fast_unsteady_gpu_agmg";

/// Environment variable pointing to an explicit plugin shared-library path.
pub const ENV_LIB_PATH: &str = "FAST_UNSTEADY_GPU_AMG_LIB";

/// C ABI cycle mode constants matching `cuda/agmg_plugin.h`.
pub const CYCLE_ADAPTIVE: i32 = 0;
pub const CYCLE_V_PCG: i32 = 1;
pub const CYCLE_KTOP2_FCG1: i32 = 2;
pub const CYCLE_RELAXED_W: i32 = 3;

/// C ABI precision mode constants matching `cuda/agmg_plugin.h`.
pub const PREC_MP_SAFE_F32_ALL: i32 = 0;
pub const PREC_FP64: i32 = 1;
pub const PREC_V_FP32: i32 = 2;
pub const PREC_RTZ_Q16: i32 = 3;
pub const PREC_RTZ_Q16_V32: i32 = 4;

/// C ABI version for the full VRAM-resident 2D DW engine (`fu_gpu_dw_*`).
pub const DW_ABI_VERSION: u32 = 3;

static CONCURRENT_SESSIONS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Declares that several solver sessions run at once in this process (an opt-in concurrent storm
/// ensemble). Every handle the solvers create afterwards then replays its
/// preconditioner cycle as individual launches instead of capturing it as a CUDA graph: a
/// capturing blocking stream forbids the legacy-stream copies another session makes when it
/// rebuilds its hierarchy, so concurrent capture fails. The graph is a launch-overhead
/// optimisation only; the solution of a session is the same either way. Off by default.
pub fn set_concurrent_sessions(on: bool) {
    CONCURRENT_SESSIONS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether [`set_concurrent_sessions`] is on.
pub fn concurrent_sessions() -> bool {
    CONCURRENT_SESSIONS.load(std::sync::atomic::Ordering::SeqCst)
}

/// The `use_cuda_graph` value of a new solver handle: on unless sessions run concurrently.
pub(crate) fn cuda_graph_flag() -> i32 {
    i32::from(!concurrent_sessions())
}

/// Opaque C handle type (`FuGpuDwHandle`).
#[repr(C)]
pub struct FuGpuDwHandle {
    _private: [u8; 0],
}

/// Stage boundary face descriptor matching `FuGpuDwStageBc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaDwStageBc {
    pub face: i32,
    pub _pad0: i32,
    pub elevation: f64,
    pub override_conductance: f64,
}

/// Flux boundary face descriptor matching `FuGpuDwFluxBc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaDwFluxBc {
    pub face: i32,
    pub _pad0: i32,
    pub discharge: f64,
    pub face_stage: f64,
    pub face_area: f64,
}

/// Normal-depth boundary face descriptor matching `FuGpuDwNormalDepthBc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaDwNormalDepthBc {
    pub face: i32,
    pub _pad0: i32,
    pub energy_slope: f64,
}

/// Static mesh, CSR, gradient stencil, and subgrid HTAB descriptor matching `FuGpuDwMeshDesc`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDwMeshDesc {
    pub abi_version: u32,
    pub num_cells: i32,
    pub num_faces: i32,
    pub upper_nnz: i32,

    pub cell_min_elev: *const f32,
    pub cell_surface_area: *const f32,
    pub initial_stage: *const f64,

    pub upper_row_ptr: *const i32,
    pub upper_col_idx: *const i32,

    pub face_cell_a: *const i32,
    pub face_cell_b: *const i32,
    pub face_length: *const f32,
    pub face_min_elev: *const f32,
    pub face_inv_dist: *const f64,
    pub face_upper_slot: *const i32,
    pub face_is_boundary: *const u8,
    pub face_boundary_sign: *const i8,
    pub face_type: *const u8,

    pub cell_face_offsets: *const u32,
    pub cell_face_entries: *const u32,

    pub grad_row_ptr: *const i32,
    pub grad_nbr_face: *const i32,
    pub grad_weight: *const f64,

    pub cell_htab_offsets: *const u32,
    pub cell_htab_elev: *const f32,
    pub cell_htab_vol: *const f32,

    pub face_htab_offsets: *const u32,
    pub face_htab_elev: *const f32,
    pub face_htab_area: *const f32,
    pub face_htab_perim: *const f32,
    pub face_htab_manning_n: *const f32,

    pub face_output_inv_dist: *const f64,

    pub cn_retention: *const f64,
    pub cn_abstraction: *const f64,
    pub cn_minimum_rate: *const f64,
    pub cn_pervious: *const f64,
    pub cn_reset_seconds: f64,
    pub cn_native_rounding: i32,
    pub _pad_cn: i32,
}

/// VRAM DW engine configuration matching `FuGpuDwConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDwConfig {
    pub abi_version: u32,
    pub _pad0: i32,
    pub agmg: CudaSolveConfig,
    pub manning_scale: f64,
    pub gradient_root_floor: f64,
    pub min_face_radius_ft: f64,
    pub residual_area_fraction: f64,
}

impl Default for CudaDwConfig {
    fn default() -> Self {
        Self {
            abi_version: DW_ABI_VERSION,
            _pad0: 0,
            agmg: CudaSolveConfig::default(),
            manning_scale: 0.672_984_384_975_506_2,
            gradient_root_floor: 1e-6,
            min_face_radius_ft: 1e-6,
            residual_area_fraction: 0.1,
        }
    }
}

/// Per-step boundary forcing & controls matching `FuGpuDwStepInput`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDwStepInput {
    pub dt: f64,
    pub theta: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub max_iterations: i32,
    pub num_stage_faces: i32,
    pub num_flux_faces: i32,
    pub num_normal_depth_faces: i32,
    pub stage_faces: *const CudaDwStageBc,
    pub flux_faces: *const CudaDwFluxBc,
    pub normal_depth_faces: *const CudaDwNormalDepthBc,
    pub source_rates: *const f64,
    pub uniform_rain_rate: f64,
}

/// Per-step diagnostics & timing breakdown matching `FuGpuDwStepOutput`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaDwStepOutput {
    pub converged: i32,
    pub iterations: i32,
    pub outer_iterations: i32,
    pub inner_iterations: i32,
    pub max_res_cell: i32,
    pub max_corr_cell: i32,
    pub total_krylov_iters: i32,
    pub refresh_kind: i32,
    pub vram_used_bytes: u64,
    pub max_vol_res: f64,
    pub max_res_depth: f64,
    pub max_correction: f64,
    pub forcing_ms: f64,
    pub assemble_ms: f64,
    pub refresh_ms: f64,
    pub rows_spmv_ms: f64,
    pub solve_ms: f64,
    pub finish_ms: f64,
    pub max_courant: f64,
    pub max_courant_face: i32,
    pub _pad1: i32,
    pub boundary_vol_in: f64,
    pub boundary_vol_out: f64,
    pub source_vol: f64,
}

/// C ABI version for the VRAM-resident SWE-ELM / SWE-LIA step engine (`fu_gpu_swe_*`).
pub const SWE_ABI_VERSION: u32 = 1;

/// Boundary face kinds matching `FU_GPU_SWE_BC_*`.
pub const SWE_BC_FLOW: i32 = 0;
pub const SWE_BC_NORMAL: i32 = 1;
pub const SWE_BC_STAGE: i32 = 2;
pub const SWE_BC_CONNECTION: i32 = 3;

/// Opaque C handle type (`FuGpuSweHandle`).
#[repr(C)]
pub struct FuGpuSweHandle {
    _private: [u8; 0],
}

/// Static mesh, tables, stencils and starting state matching `FuGpuSweMeshDesc`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaSweMeshDesc {
    pub abi_version: u32,
    pub num_cells: i32,
    pub num_physical: i32,
    pub num_faces: i32,
    pub num_nodes: i32,
    pub local_inertia: i32,
    pub upper_nnz: i32,
    pub _pad0: i32,
    pub gravity: f64,
    pub cell_min_elev: *const f32,
    pub cell_surface_area: *const f32,
    pub cell_vol_ptr: *const i32,
    pub cell_vol: *const f32,
    pub ring_ptr: *const i32,
    pub ring_face: *const i32,
    pub ring_orient: *const i32,
    pub ring_edge: *const f64,
    pub face_cells: *const i32,
    pub face_points: *const i32,
    pub face_normal: *const f64,
    pub face_length: *const f32,
    pub face_min_elev: *const f32,
    pub face_inv_dist: *const f64,
    pub face_tab_ptr: *const i32,
    pub face_tab: *const f32,
    pub tangent_face: *const i32,
    pub tangent_coef: *const f64,
    pub boundary_side: *const i32,
    pub upper_row_ptr: *const i32,
    pub upper_col_idx: *const i32,
    pub face_upper_slot: *const i32,
    pub nfit_ptr: *const i32,
    pub nfit_face: *const i32,
    pub nfit_weight: *const f64,
    pub fan_ptr: *const i32,
    pub fan_face: *const i32,
    pub fan_next_side: *const i32,
    pub fan_cell_ptr: *const i32,
    pub fan_cell: *const i32,
    pub fan_perimeter: *const u8,
    pub initial_stage: *const f64,
    pub initial_velocity: *const f64,
}

/// SWE engine configuration matching `FuGpuSweConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaSweConfig {
    pub abi_version: u32,
    pub _pad0: i32,
    pub agmg: CudaSolveConfig,
    pub manning_scale: f64,
}

impl Default for CudaSweConfig {
    fn default() -> Self {
        Self {
            abi_version: SWE_ABI_VERSION,
            _pad0: 0,
            agmg: CudaSolveConfig::default(),
            manning_scale: 0.672_984_384_975_506_2,
        }
    }
}

/// One prescribed boundary face of a step matching `FuGpuSweBoundaryFace`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CudaSweBoundaryFace {
    pub face: i32,
    pub cell: i32,
    pub outward_sign: i32,
    pub kind: i32,
    pub elevation: f64,
    pub area: f64,
    pub manning_n: f64,
    pub radius: f64,
    pub discharge: f64,
    pub energy_slope: f64,
}

/// Per-step controls and forcing matching `FuGpuSweStepInput`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaSweStepInput {
    pub seconds: f64,
    pub stage_tolerance: f64,
    pub volume_tolerance: f64,
    pub maximum_sweeps: i32,
    pub warmup: i32,
    pub num_boundary: i32,
    pub _pad0: i32,
    pub boundary: *const CudaSweBoundaryFace,
    pub rain_volume: *const f64,
    pub coupled: i32,
    pub num_structure_faces: i32,
    pub structure_faces: *const i32,
}

/// Per-step diagnostics matching `FuGpuSweStepOutput`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaSweStepOutput {
    pub sweeps: i32,
    pub pressure_solves: i32,
    pub converged: i32,
    pub reached_limit: i32,
    pub residual: f64,
    pub correction: f64,
    pub residual_cell: i32,
    pub correction_cell: i32,
    pub active_cells: i32,
    pub krylov_iters: i32,
    pub solve_ms: f64,
    pub refresh_ms: f64,
    pub step_ms: f64,
    pub vram_used_bytes: u64,
}

type SweCreateFn = unsafe extern "C" fn(
    *const CudaSweMeshDesc,
    *const CudaSweConfig,
    *mut *mut FuGpuSweHandle,
) -> i32;
type SweStepFn = unsafe extern "C" fn(
    *mut FuGpuSweHandle,
    *const CudaSweStepInput,
    *mut CudaSweStepOutput,
    *mut f64,
) -> i32;
type SweReadStateFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, *mut f64, *mut f64, *mut f64, *mut f64) -> i32;
type SweSetCarryFn = unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *const i32, *const f64) -> i32;
type SweDestroyFn = unsafe extern "C" fn(*mut FuGpuSweHandle);
type SweLastErrorFn = unsafe extern "C" fn(*const FuGpuSweHandle) -> *const c_char;

/// The SWE engine entry points (all present or none).
#[derive(Clone, Copy)]
struct SweSymbols {
    fn_create: SweCreateFn,
    fn_step: SweStepFn,
    fn_read_state: SweReadStateFn,
    fn_set_carry: SweSetCarryFn,
    fn_destroy: SweDestroyFn,
    fn_last_error: SweLastErrorFn,
}

/// Status codes returned by the C ABI (`cuda/agmg_plugin.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum FfiStatus {
    Ok = 0,
    InvalidArg = -1,
    AbiMismatch = -2,
    NoDevice = -3,
    BudgetExceeded = -4,
    Cuda = -5,
    Pattern = -6,
    NotConverged = -7,
    OutOfOrder = -8,
    ZeroPivot = -9,
    Unknown = -99,
}

impl FfiStatus {
    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            -1 => Self::InvalidArg,
            -2 => Self::AbiMismatch,
            -3 => Self::NoDevice,
            -4 => Self::BudgetExceeded,
            -5 => Self::Cuda,
            -6 => Self::Pattern,
            -7 => Self::NotConverged,
            -8 => Self::OutOfOrder,
            -9 => Self::ZeroPivot,
            _ => Self::Unknown,
        }
    }
}

/// Opaque C handle type (`FuGpuAgmgHandle`).
#[repr(C)]
pub struct FuGpuAgmgHandle {
    _private: [u8; 0],
}

/// C ABI device probe struct matching `FuGpuAgmgDeviceInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDeviceInfo {
    pub abi_version: u32,
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub unified_memory: i32,
    pub native_f64: i32,
    pub _pad0: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub peak_bandwidth_gb_s: f64,
    pub name: [c_char; 256],
}

impl Default for CudaDeviceInfo {
    fn default() -> Self {
        Self {
            abi_version: 0,
            device_id: 0,
            sm_major: 0,
            sm_minor: 0,
            multiprocessor_count: 0,
            unified_memory: 0,
            native_f64: 0,
            _pad0: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            peak_bandwidth_gb_s: 0.0,
            name: [0; 256],
        }
    }
}

impl CudaDeviceInfo {
    pub fn name_string(&self) -> String {
        // SAFETY: `self.name` is a NUL-terminated fixed-size C buffer written by `snprintf`
        // (or zero-initialized by `Default`).
        let bytes: Vec<u8> = self
            .name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// C ABI solver configuration struct matching `FuGpuAgmgConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaSolveConfig {
    pub abi_version: u32,
    pub device_id: i32,
    pub max_vram_bytes: u64,
    pub tol: f64,
    pub max_iters: i32,
    pub cycle_mode: i32,
    pub precision_mode: i32,
    pub adaptive_switch_iters: i32,
    pub use_cuda_graph: i32,
    pub coarsest_max: i32,
    pub fuse_threshold: i32,
    pub freeze_steps: i32,
    pub beta: f64,
    pub mu_max: f64,
}

impl Default for CudaSolveConfig {
    fn default() -> Self {
        Self {
            abi_version: ABI_VERSION,
            device_id: 0,
            max_vram_bytes: 0,
            tol: 1e-9,
            max_iters: 100,
            cycle_mode: CYCLE_ADAPTIVE,
            precision_mode: PREC_RTZ_Q16_V32,
            // V-PCG iterations before K-top2 escalation; independent of `max_iters`, which the
            // plugin treats as a cap only.
            adaptive_switch_iters: 160,
            use_cuda_graph: 1,
            coarsest_max: 64,
            fuse_threshold: 2048,
            freeze_steps: 60,
            beta: 0.25,
            mu_max: 4.0,
        }
    }
}

/// C ABI cumulative hierarchy telemetry struct matching `FuGpuAgmgHierarchyStats`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaHierarchyStats {
    pub num_levels: i32,
    pub coarsest_n: i32,
    pub solves: i32,
    pub iters_median: i32,
    pub iters_p95: i32,
    pub iters_max: i32,
    pub _pad0: i32,
    pub _pad1: i32,
    pub operator_complexity: f64,
    pub setup_ms_total: f64,
    pub solve_ms_total: f64,
}

/// Certified-stop mode reported in [`CudaDwSolverStats::cert_mode`]: certificate not armed.
pub const CERT_MODE_OFF: i32 = -1;
/// `0.1 * cell_area` row-sum floor (default; not a sound bound on sliver and dry cells).
pub const CERT_MODE_LEGACY_FLOOR: i32 = 0;
/// Exact row-sum (Collatz) bound without sliver elimination.
pub const CERT_MODE_ROW_SUM: i32 = 1;
/// 1-ring Schur–Collatz barrier certificate (`FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1`).
pub const CERT_MODE_SCHUR_COLLATZ: i32 = 2;

/// C ABI solver-policy telemetry matching `FuGpuDwSolverStats` (optional export
/// `fu_gpu_dw_solver_stats`): certified-stop mode, A12 three-way acceptance counts and
/// hierarchy-refresh rebuild reasons.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaDwSolverStats {
    pub cert_mode: i32,
    pub adaptive_switch_iters: i32,
    pub accept_norm_only: u64,
    pub accept_cert_only: u64,
    pub accept_both: u64,
    pub accept_none: u64,
    pub sliver_selections: u64,
    pub sliver_cells: u64,
    pub rebuilds_wet: u64,
    pub rebuilds_dt: u64,
    pub rebuilds_iters: u64,
    pub galerkin_refreshes: u64,
}

impl CudaDwSolverStats {
    /// Stable name of [`Self::cert_mode`] for receipts.
    pub fn cert_mode_name(&self) -> &'static str {
        match self.cert_mode {
            CERT_MODE_LEGACY_FLOOR => "legacy-floor",
            CERT_MODE_ROW_SUM => "row-sum",
            CERT_MODE_SCHUR_COLLATZ => "schur-collatz",
            _ => "off",
        }
    }
}

/// C ABI per-solve telemetry struct matching `FuGpuAgmgSolveInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaSolveInfo {
    pub converged: i32,
    pub iters: i32,
    pub num_levels: i32,
    pub used_diag_refresh: i32,
    pub used_k_cycle: i32,
    pub galerkin_refreshes: i32,
    pub vram_used_bytes: u64,
    pub rel_residual: f64,
    pub setup_ms: f64,
    pub solve_ms: f64,
    pub operator_complexity: f64,
}

type ProbeFn = unsafe extern "C" fn(*mut CudaDeviceInfo) -> i32;
type CreateFn = unsafe extern "C" fn(*const CudaSolveConfig, *mut *mut FuGpuAgmgHandle) -> i32;
type AnalyzeFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle, i32, *const i32, *const i32) -> i32;
type FactorSolveFn = unsafe extern "C" fn(
    *mut FuGpuAgmgHandle,
    *const f64,
    *const f64,
    *mut f64,
    *mut CudaSolveInfo,
) -> i32;
type FactorSolveHintedFn = unsafe extern "C" fn(
    *mut FuGpuAgmgHandle,
    *const f64,
    *const f64,
    *mut f64,
    *mut CudaSolveInfo,
    i32,
    f64,
) -> i32;
type HierarchyStatsFn =
    unsafe extern "C" fn(*const FuGpuAgmgHandle, *mut CudaHierarchyStats) -> i32;
type DwHierarchyStatsFn =
    unsafe extern "C" fn(*const FuGpuDwHandle, *mut CudaHierarchyStats) -> i32;
type DwSolverStatsFn = unsafe extern "C" fn(*const FuGpuDwHandle, *mut CudaDwSolverStats) -> i32;
type SetWarmScaleFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle, f64) -> i32;
type DwReadCnStateFn = unsafe extern "C" fn(
    *mut FuGpuDwHandle,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle);
type LastErrorFn = unsafe extern "C" fn(*const FuGpuAgmgHandle) -> *const c_char;

type DwCreateFn = unsafe extern "C" fn(
    *const CudaDwMeshDesc,
    *const CudaDwConfig,
    *mut *mut FuGpuDwHandle,
) -> i32;
type DwStepFn =
    unsafe extern "C" fn(*mut FuGpuDwHandle, *const CudaDwStepInput, *mut CudaDwStepOutput) -> i32;
type DwReadStateFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64, *mut f64) -> i32;
type DwReadPrevStageFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64) -> i32;
type DwDestroyFn = unsafe extern "C" fn(*mut FuGpuDwHandle);
type DwLastErrorFn = unsafe extern "C" fn(*const FuGpuDwHandle) -> *const c_char;

#[derive(Clone, Copy)]
struct DwSymbols {
    fn_create: DwCreateFn,
    fn_step: DwStepFn,
    fn_gridded: Option<DwStepFn>,
    fn_read_state: DwReadStateFn,
    fn_read_prev_stage: DwReadPrevStageFn,
    fn_destroy: DwDestroyFn,
    fn_last_error: DwLastErrorFn,
}

type DwSetRegionFacesFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32, *const i32) -> i32;
type DwReadRegionFlowsFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64, i32) -> i32;
type DwReadVolumeStageFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64) -> i32;

/// Calibration-region entry points (all present or none).
#[derive(Clone, Copy)]
struct DwRegionSymbols {
    fn_set_faces: DwSetRegionFacesFn,
    fn_read_flows: DwReadRegionFlowsFn,
    fn_read_volume_stage: DwReadVolumeStageFn,
}

type DwEnvelopeStartFn = unsafe extern "C" fn(*mut FuGpuDwHandle, f32) -> i32;
type DwEnvelopeUpdateFn = unsafe extern "C" fn(*mut FuGpuDwHandle, f32) -> i32;
type DwReadEnvelopeFn =
    unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64, *mut f32, *mut f64, *mut f32) -> i32;

/// Per-step water-surface envelope entry points (all present or none).
#[derive(Clone, Copy)]
struct DwEnvelopeSymbols {
    fn_start: DwEnvelopeStartFn,
    fn_update: DwEnvelopeUpdateFn,
    fn_read: DwReadEnvelopeFn,
}

type DwVelocityEnvelopeStartFn = unsafe extern "C" fn(*mut FuGpuDwHandle, f32) -> i32;
type DwVelocityEnvelopeUpdateFn = unsafe extern "C" fn(*mut FuGpuDwHandle, f32, i32) -> i32;
type DwReadVelocityEnvelopeFn = unsafe extern "C" fn(
    *mut FuGpuDwHandle,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
) -> i32;

/// Per-step face-velocity envelope entry points (all present or none).
#[derive(Clone, Copy)]
struct DwVelocityEnvelopeSymbols {
    fn_start: DwVelocityEnvelopeStartFn,
    fn_update: DwVelocityEnvelopeUpdateFn,
    fn_read: DwReadVelocityEnvelopeFn,
}

type DwSetDryStepSkipFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
type DwSetSharedSessionsFn = unsafe extern "C" fn(i32) -> i32;
type DwSharedPeakFn = unsafe extern "C" fn(*mut u64, *mut u64) -> i32;
type DwDeviceCountFn = unsafe extern "C" fn(*mut i32) -> i32;
type DwSetDevicesFn = unsafe extern "C" fn(*const i32, *const u64, i32) -> i32;
type DwSessionDeviceFn = unsafe extern "C" fn(*const FuGpuDwHandle) -> i32;
type DwDeviceStatsFn = unsafe extern "C" fn(i32, *mut CudaDwDeviceStats) -> i32;

/// Sessions and shared static buffers of one device, matching `FuGpuDwDeviceStats`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaDwDeviceStats {
    pub sessions: u64,
    pub live: i32,
    pub live_peak: i32,
    pub reserved_bytes: u64,
    pub shared_bytes: u64,
    pub saved_bytes: u64,
    pub shared_peak_bytes: u64,
    pub saved_peak_bytes: u64,
}

/// Session placement on several devices (all present or none).
#[derive(Clone, Copy)]
struct DwDeviceSymbols {
    fn_count: DwDeviceCountFn,
    fn_set: DwSetDevicesFn,
    fn_session: DwSessionDeviceFn,
    fn_stats: DwDeviceStatsFn,
}

type DwSetIterationCapFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
type DwSetWatchFn =
    unsafe extern "C" fn(*mut FuGpuDwHandle, i32, *const i32, i32, *const i32) -> i32;
type DwReadWatchFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64, *mut f64, *mut f64) -> i32;

/// Internal-connection entry points: the native iteration cap and the per-step watch of the
/// connection cells and faces (all present or none).
#[derive(Clone, Copy)]
struct DwConnectionSymbols {
    fn_set_iteration_cap: DwSetIterationCapFn,
    fn_set_watch: DwSetWatchFn,
    fn_read_watch: DwReadWatchFn,
}

/// Platform dynamic library handle.
struct RawLib {
    handle: *mut c_void,
}

// SAFETY: OS shared-library handles (`HMODULE` / `dlopen` handle) are process-wide and thread-safe
// to resolve symbols from once loaded.
unsafe impl Send for RawLib {}
unsafe impl Sync for RawLib {}

impl Drop for RawLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was returned by `LoadLibraryW` / `dlopen`.
            unsafe {
                platform::close(self.handle);
            }
        }
    }
}

/// Dynamically loaded CUDA AGMG plugin library.
pub struct AgmgLibrary {
    _lib: RawLib,
    loaded_path: String,
    fn_probe: ProbeFn,
    fn_create: CreateFn,
    fn_analyze: AnalyzeFn,
    fn_factor_solve: FactorSolveFn,
    fn_factor_solve_hinted: Option<FactorSolveHintedFn>,
    fn_hierarchy_stats: Option<HierarchyStatsFn>,
    fn_destroy: DestroyFn,
    fn_last_error: LastErrorFn,
    dw_syms: Option<DwSymbols>,
    fn_dw_hierarchy_stats: Option<DwHierarchyStatsFn>,
    fn_dw_solver_stats: Option<DwSolverStatsFn>,
    fn_set_warm_scale: Option<SetWarmScaleFn>,
    fn_dw_read_cn_state: Option<DwReadCnStateFn>,
    dw_region_syms: Option<DwRegionSymbols>,
    ens_syms: Option<EnsSymbols>,
    dw_envelope_syms: Option<DwEnvelopeSymbols>,
    dw_velocity_envelope_syms: Option<DwVelocityEnvelopeSymbols>,
    fn_dw_set_dry_step_skip: Option<DwSetDryStepSkipFn>,
    dw_connection_syms: Option<DwConnectionSymbols>,
    fn_dw_set_shared_sessions: Option<DwSetSharedSessionsFn>,
    fn_dw_shared_peak: Option<DwSharedPeakFn>,
    dw_device_syms: Option<DwDeviceSymbols>,
    swe_syms: Option<SweSymbols>,
}

// SAFETY: All function pointers reside in `_lib` which lives as long as `AgmgLibrary`.
unsafe impl Send for AgmgLibrary {}
unsafe impl Sync for AgmgLibrary {}

/// Platform default shared-library file name (`libfast_unsteady_gpu_agmg.so` or
/// `fast_unsteady_gpu_agmg.dll`).
pub fn default_library_filename() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "fast_unsteady_gpu_agmg.dll"
    }
    #[cfg(target_os = "macos")]
    {
        "libfast_unsteady_gpu_agmg.dylib"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libfast_unsteady_gpu_agmg.so"
    }
}

static GLOBAL_LIB: OnceLock<Result<AgmgLibrary, String>> = OnceLock::new();

impl AgmgLibrary {
    /// Load (or return the process-cached) companion CUDA AGMG shared library.
    ///
    /// Search order:
    /// 1. `FAST_UNSTEADY_GPU_AMG_LIB` environment variable (explicit file path).
    /// 2. Executable-adjacent directory (`<exe_dir>/libfast_unsteady_gpu_agmg.{so,dll}`).
    /// 3. Standard OS dynamic library search path (`LD_LIBRARY_PATH` / `PATH`).
    pub fn global() -> Result<&'static Self, AccelError> {
        match GLOBAL_LIB.get_or_init(|| Self::load_default().map_err(|e| e.to_string())) {
            Ok(lib) => Ok(lib),
            Err(msg) => Err(AccelError::Unavailable(msg.clone())),
        }
    }

    /// Load the plugin directly from an explicit path (useful for tests or custom installations).
    pub fn load_from_path(path: &Path) -> Result<Self, AccelError> {
        let display = path.display().to_string();
        // SAFETY: OS dynamic loader call with valid path.
        let handle = unsafe { platform::open(path) }.map_err(|e| {
            AccelError::Unavailable(format!("failed to load CUDA AGMG plugin '{display}': {e}"))
        })?;
        Self::bind_symbols(RawLib { handle }, display)
    }

    fn load_default() -> Result<Self, AccelError> {
        if let Ok(explicit) = std::env::var(ENV_LIB_PATH) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Self::load_from_path(Path::new(trimmed));
            }
        }

        let filename = default_library_filename();
        let mut tried: Vec<String> = Vec::new();

        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let adjacent: PathBuf = dir.join(filename);
            if adjacent.exists() {
                match Self::load_from_path(&adjacent) {
                    Ok(lib) => return Ok(lib),
                    Err(e) => tried.push(format!("{} ({e})", adjacent.display())),
                }
            } else {
                tried.push(adjacent.display().to_string());
            }
        }

        match Self::load_from_path(Path::new(filename)) {
            Ok(lib) => Ok(lib),
            Err(e) => {
                tried.push(format!("{filename} ({e})"));
                Err(AccelError::Unavailable(format!(
                    "CUDA AGMG plugin '{filename}' not found (tried: {}). \
                     Build it via crates/fast-unsteady-gpu-dw-cuda/cuda/build_plugin.sh \
                     (or build_plugin.ps1 on Windows) and set {ENV_LIB_PATH} or place it \
                     next to the fast-unsteady executable.",
                    tried.join("; ")
                )))
            }
        }
    }

    fn bind_symbols(lib: RawLib, loaded_path: String) -> Result<Self, AccelError> {
        unsafe fn load_sym<T: Copy>(
            handle: *mut c_void,
            name: &str,
            path: &str,
        ) -> Result<T, AccelError> {
            let cname = CString::new(name).expect("valid symbol name");
            // SAFETY: `handle` is valid and `cname` is NUL-terminated.
            let ptr = unsafe { platform::symbol(handle, cname.as_ptr()) }.ok_or_else(|| {
                AccelError::Backend(format!(
                    "CUDA AGMG plugin '{path}' is missing required symbol '{name}'"
                ))
            })?;
            // SAFETY: caller ensures `T` matches the exported C function signature in `agmg_plugin.h`.
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
        }

        unsafe fn load_sym_opt<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
            let cname = CString::new(name).ok()?;
            // SAFETY: `handle` is valid and `cname` is NUL-terminated.
            let ptr = unsafe { platform::symbol(handle, cname.as_ptr()) }?;
            // SAFETY: caller ensures `T` matches the exported C function signature in `agmg_plugin.h`.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
        }

        // SAFETY: `lib.handle` is a valid loaded library; signatures match `cuda/agmg_plugin.h`.
        let (fn_probe, fn_create, fn_analyze, fn_factor_solve, fn_destroy, fn_last_error) = unsafe {
            (
                load_sym::<ProbeFn>(lib.handle, "fu_gpu_agmg_probe", &loaded_path)?,
                load_sym::<CreateFn>(lib.handle, "fu_gpu_agmg_create", &loaded_path)?,
                load_sym::<AnalyzeFn>(lib.handle, "fu_gpu_agmg_analyze", &loaded_path)?,
                load_sym::<FactorSolveFn>(lib.handle, "fu_gpu_agmg_factor_solve", &loaded_path)?,
                load_sym::<DestroyFn>(lib.handle, "fu_gpu_agmg_destroy", &loaded_path)?,
                load_sym::<LastErrorFn>(lib.handle, "fu_gpu_agmg_last_error", &loaded_path)?,
            )
        };

        // Optional VRAM-resident 2D DW engine symbols (backward-compatible with AGMG-only plugins).
        // SAFETY: signatures match `fu_gpu_dw_*` in `cuda/agmg_plugin.h`.
        let dw_syms = unsafe {
            match (
                load_sym_opt::<DwCreateFn>(lib.handle, "fu_gpu_dw_create"),
                load_sym_opt::<DwStepFn>(lib.handle, "fu_gpu_dw_step"),
                load_sym_opt::<DwReadStateFn>(lib.handle, "fu_gpu_dw_read_state"),
                load_sym_opt::<DwReadPrevStageFn>(lib.handle, "fu_gpu_dw_read_prev_stage"),
                load_sym_opt::<DwDestroyFn>(lib.handle, "fu_gpu_dw_destroy"),
                load_sym_opt::<DwLastErrorFn>(lib.handle, "fu_gpu_dw_last_error"),
            ) {
                (
                    Some(fn_create),
                    Some(fn_step),
                    Some(fn_read_state),
                    Some(fn_read_prev_stage),
                    Some(fn_destroy),
                    Some(fn_last_error),
                ) => Some(DwSymbols {
                    fn_gridded: load_sym_opt::<DwStepFn>(lib.handle, "fu_gpu_dw_step_gridded"),
                    fn_create,
                    fn_step,
                    fn_read_state,
                    fn_read_prev_stage,
                    fn_destroy,
                    fn_last_error,
                }),
                _ => None,
            }
        };

        // Optional hinted solve / hierarchy telemetry exports (older plugins lack them).
        // SAFETY: signatures match `fu_gpu_agmg_factor_solve_hinted`,
        // `fu_gpu_agmg_hierarchy_stats` and `fu_gpu_dw_hierarchy_stats` in the header.
        let (
            fn_factor_solve_hinted,
            fn_hierarchy_stats,
            fn_dw_hierarchy_stats,
            fn_dw_solver_stats,
            fn_set_warm_scale,
            fn_dw_read_cn_state,
        ) = unsafe {
            (
                load_sym_opt::<FactorSolveHintedFn>(lib.handle, "fu_gpu_agmg_factor_solve_hinted"),
                load_sym_opt::<HierarchyStatsFn>(lib.handle, "fu_gpu_agmg_hierarchy_stats"),
                load_sym_opt::<DwHierarchyStatsFn>(lib.handle, "fu_gpu_dw_hierarchy_stats"),
                load_sym_opt::<DwSolverStatsFn>(lib.handle, "fu_gpu_dw_solver_stats"),
                load_sym_opt::<SetWarmScaleFn>(lib.handle, "fu_gpu_agmg_set_warm_scale"),
                load_sym_opt::<DwReadCnStateFn>(lib.handle, "fu_gpu_dw_read_cn_state"),
            )
        };

        // SAFETY: signatures match the `fu_gpu_dw_*region*` / volume-stage exports in the header.
        let dw_region_syms = unsafe {
            match (
                load_sym_opt::<DwSetRegionFacesFn>(lib.handle, "fu_gpu_dw_set_region_faces"),
                load_sym_opt::<DwReadRegionFlowsFn>(lib.handle, "fu_gpu_dw_read_region_flows"),
                load_sym_opt::<DwReadVolumeStageFn>(lib.handle, "fu_gpu_dw_read_volume_stage"),
            ) {
                (Some(fn_set_faces), Some(fn_read_flows), Some(fn_read_volume_stage)) => {
                    Some(DwRegionSymbols {
                        fn_set_faces,
                        fn_read_flows,
                        fn_read_volume_stage,
                    })
                }
                _ => None,
            }
        };

        // Optional batched multi-storm ensemble exports (all present or none).
        // SAFETY: signatures match the `fu_gpu_ens_*` declarations in the header.
        let ens_syms = unsafe {
            match (
                load_sym_opt::<EnsCreateFn>(lib.handle, "fu_gpu_ens_create"),
                load_sym_opt::<EnsSetupFn>(lib.handle, "fu_gpu_ens_setup"),
                load_sym_opt::<EnsUpdateFn>(lib.handle, "fu_gpu_ens_update"),
                load_sym_opt::<EnsSolveFn>(lib.handle, "fu_gpu_ens_solve"),
                load_sym_opt::<EnsDestroyFn>(lib.handle, "fu_gpu_ens_destroy"),
                load_sym_opt::<EnsLastErrorFn>(lib.handle, "fu_gpu_ens_last_error"),
            ) {
                (
                    Some(create),
                    Some(setup),
                    Some(update),
                    Some(solve),
                    Some(destroy),
                    Some(last_error),
                ) => Some(EnsSymbols {
                    create,
                    setup,
                    update,
                    solve,
                    destroy,
                    last_error,
                }),
                _ => None,
            }
        };

        // SAFETY: signatures match the `fu_gpu_dw_*envelope*` exports in the header.
        let dw_envelope_syms = unsafe {
            match (
                load_sym_opt::<DwEnvelopeStartFn>(lib.handle, "fu_gpu_dw_envelope_start"),
                load_sym_opt::<DwEnvelopeUpdateFn>(lib.handle, "fu_gpu_dw_envelope_update"),
                load_sym_opt::<DwReadEnvelopeFn>(lib.handle, "fu_gpu_dw_read_envelope"),
            ) {
                (Some(fn_start), Some(fn_update), Some(fn_read)) => Some(DwEnvelopeSymbols {
                    fn_start,
                    fn_update,
                    fn_read,
                }),
                _ => None,
            }
        };

        // SAFETY: signatures match the `fu_gpu_dw_*velocity_envelope*` exports in the header.
        let dw_velocity_envelope_syms = unsafe {
            match (
                load_sym_opt::<DwVelocityEnvelopeStartFn>(
                    lib.handle,
                    "fu_gpu_dw_velocity_envelope_start",
                ),
                load_sym_opt::<DwVelocityEnvelopeUpdateFn>(
                    lib.handle,
                    "fu_gpu_dw_velocity_envelope_update",
                ),
                load_sym_opt::<DwReadVelocityEnvelopeFn>(
                    lib.handle,
                    "fu_gpu_dw_read_velocity_envelope",
                ),
            ) {
                (Some(fn_start), Some(fn_update), Some(fn_read)) => {
                    Some(DwVelocityEnvelopeSymbols {
                        fn_start,
                        fn_update,
                        fn_read,
                    })
                }
                _ => None,
            }
        };
        // SAFETY: signature matches `fu_gpu_dw_set_dry_step_skip` in the header.
        let fn_dw_set_dry_step_skip = unsafe {
            load_sym_opt::<DwSetDryStepSkipFn>(lib.handle, "fu_gpu_dw_set_dry_step_skip")
        };
        // SAFETY: signatures match the iteration-cap and watch exports in the header.
        let dw_connection_syms = unsafe {
            match (
                load_sym_opt::<DwSetIterationCapFn>(lib.handle, "fu_gpu_dw_set_iteration_cap"),
                load_sym_opt::<DwSetWatchFn>(lib.handle, "fu_gpu_dw_set_watch"),
                load_sym_opt::<DwReadWatchFn>(lib.handle, "fu_gpu_dw_read_watch"),
            ) {
                (Some(fn_set_iteration_cap), Some(fn_set_watch), Some(fn_read_watch)) => {
                    Some(DwConnectionSymbols {
                        fn_set_iteration_cap,
                        fn_set_watch,
                        fn_read_watch,
                    })
                }
                _ => None,
            }
        };

        // SAFETY: signatures match the shared-session exports in the header.
        let (fn_dw_set_shared_sessions, fn_dw_shared_peak) = unsafe {
            (
                load_sym_opt::<DwSetSharedSessionsFn>(lib.handle, "fu_gpu_dw_set_shared_sessions"),
                load_sym_opt::<DwSharedPeakFn>(lib.handle, "fu_gpu_dw_shared_peak"),
            )
        };

        // SAFETY: signatures match the session-placement exports in the header.
        let dw_device_syms = unsafe {
            match (
                load_sym_opt::<DwDeviceCountFn>(lib.handle, "fu_gpu_dw_device_count"),
                load_sym_opt::<DwSetDevicesFn>(lib.handle, "fu_gpu_dw_set_devices"),
                load_sym_opt::<DwSessionDeviceFn>(lib.handle, "fu_gpu_dw_session_device"),
                load_sym_opt::<DwDeviceStatsFn>(lib.handle, "fu_gpu_dw_device_stats"),
            ) {
                (Some(fn_count), Some(fn_set), Some(fn_session), Some(fn_stats)) => {
                    Some(DwDeviceSymbols {
                        fn_count,
                        fn_set,
                        fn_session,
                        fn_stats,
                    })
                }
                _ => None,
            }
        };

        // Optional VRAM-resident SWE engine exports (all present or none).
        // SAFETY: signatures match the `fu_gpu_swe_*` declarations in the header.
        let swe_syms = unsafe {
            match (
                load_sym_opt::<SweCreateFn>(lib.handle, "fu_gpu_swe_create"),
                load_sym_opt::<SweStepFn>(lib.handle, "fu_gpu_swe_step"),
                load_sym_opt::<SweReadStateFn>(lib.handle, "fu_gpu_swe_read_state"),
                load_sym_opt::<SweSetCarryFn>(lib.handle, "fu_gpu_swe_set_carry"),
                load_sym_opt::<SweDestroyFn>(lib.handle, "fu_gpu_swe_destroy"),
                load_sym_opt::<SweLastErrorFn>(lib.handle, "fu_gpu_swe_last_error"),
            ) {
                (
                    Some(fn_create),
                    Some(fn_step),
                    Some(fn_read_state),
                    Some(fn_set_carry),
                    Some(fn_destroy),
                    Some(fn_last_error),
                ) => Some(SweSymbols {
                    fn_create,
                    fn_step,
                    fn_read_state,
                    fn_set_carry,
                    fn_destroy,
                    fn_last_error,
                }),
                _ => None,
            }
        };

        Ok(Self {
            fn_dw_set_shared_sessions,
            fn_dw_shared_peak,
            dw_device_syms,
            _lib: lib,
            loaded_path,
            fn_probe,
            fn_create,
            fn_analyze,
            fn_factor_solve,
            fn_factor_solve_hinted,
            fn_hierarchy_stats,
            fn_destroy,
            fn_last_error,
            dw_syms,
            fn_set_warm_scale,
            fn_dw_read_cn_state,
            fn_dw_hierarchy_stats,
            fn_dw_solver_stats,
            dw_region_syms,
            ens_syms,
            dw_envelope_syms,
            dw_velocity_envelope_syms,
            fn_dw_set_dry_step_skip,
            dw_connection_syms,
            swe_syms,
        })
    }

    /// Whether the loaded shared library exports the VRAM-resident SWE engine (`fu_gpu_swe_*`).
    pub fn has_vram_swe(&self) -> bool {
        self.swe_syms.is_some()
    }

    fn swe_last_error(&self, handle: *const FuGpuSweHandle) -> String {
        let Some(syms) = self.swe_syms else {
            return "loaded CUDA plugin does not export fu_gpu_swe_*".into();
        };
        // SAFETY: `fn_last_error` accepts NULL or a valid SWE handle and returns a NUL-terminated
        // string.
        let ptr = unsafe { (syms.fn_last_error)(handle) };
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: plugin guarantees a valid NUL-terminated string until the next call on this thread.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Create a VRAM-resident SWE engine handle.
    ///
    /// # Safety
    /// All pointers inside `mesh` must be valid for the duration of `fu_gpu_swe_create` and match
    /// the declared array lengths.
    pub unsafe fn create_swe(
        &'static self,
        mesh: &CudaSweMeshDesc,
        cfg: &CudaSweConfig,
    ) -> Result<GpuSweHandle, (FfiStatus, String)> {
        let Some(syms) = self.swe_syms else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_swe_*".into(),
            ));
        };
        let mut raw: *mut FuGpuSweHandle = std::ptr::null_mut();
        // SAFETY: caller guarantees `mesh` pointers are valid for the duration of this FFI call.
        let rc = unsafe { (syms.fn_create)(mesh, cfg, &mut raw) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok && !raw.is_null() {
            Ok(GpuSweHandle {
                lib: self,
                syms,
                raw,
            })
        } else {
            Err((status, self.swe_last_error(std::ptr::null())))
        }
    }

    /// Whether the loaded shared library exports the batched ensemble solver (`fu_gpu_ens_*`).
    pub fn has_ensemble(&self) -> bool {
        self.ens_syms.is_some()
    }

    pub(crate) fn ens_symbols(&self) -> Option<EnsSymbols> {
        self.ens_syms
    }

    pub fn loaded_path(&self) -> &str {
        &self.loaded_path
    }

    pub fn last_global_error(&self) -> String {
        self.last_error(std::ptr::null())
    }

    pub(crate) fn last_error(&self, handle: *const FuGpuAgmgHandle) -> String {
        // SAFETY: `fn_last_error` accepts NULL or a valid handle and returns a NUL-terminated C string.
        let ptr = unsafe { (self.fn_last_error)(handle) };
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: plugin guarantees a valid NUL-terminated string until the next call on this thread.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn probe(&self, device_id: i32) -> Result<CudaDeviceInfo, AccelError> {
        let mut info = CudaDeviceInfo {
            device_id,
            ..CudaDeviceInfo::default()
        };
        // SAFETY: `info` is valid `#[repr(C)]` memory matching `FuGpuAgmgDeviceInfo`.
        let rc = unsafe { (self.fn_probe)(&mut info) };
        match FfiStatus::from_code(rc) {
            FfiStatus::Ok => {
                if info.abi_version != ABI_VERSION {
                    return Err(AccelError::AbiVersionMismatch {
                        expected: ABI_VERSION,
                        found: info.abi_version,
                    });
                }
                Ok(info)
            }
            FfiStatus::NoDevice => Err(AccelError::Unavailable(self.last_error(std::ptr::null()))),
            _ => Err(AccelError::Backend(format!(
                "fu_gpu_agmg_probe failed (rc={rc}): {}",
                self.last_error(std::ptr::null())
            ))),
        }
    }

    pub fn create(&'static self, cfg: &CudaSolveConfig) -> Result<GpuHandle, (FfiStatus, String)> {
        let mut raw: *mut FuGpuAgmgHandle = std::ptr::null_mut();
        // SAFETY: valid config pointer and output pointer.
        let rc = unsafe { (self.fn_create)(cfg, &mut raw) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok && !raw.is_null() {
            Ok(GpuHandle { lib: self, raw })
        } else {
            Err((status, self.last_error(std::ptr::null())))
        }
    }

    /// Whether the loaded shared library exports the VRAM-resident 2D DW engine (`fu_gpu_dw_*`).
    pub fn has_vram_dw(&self) -> bool {
        self.dw_syms.is_some()
    }

    /// Can this plugin route per-cell gross rainfall on the device?
    pub fn has_gridded_rain(&self) -> bool {
        self.dw_syms
            .as_ref()
            .is_some_and(|s| s.fn_gridded.is_some())
    }

    /// Shared static device buffers of concurrent sessions: the most bytes resident at once, and
    /// the most bytes sharing avoided at once. `None` when the plugin does not export them.
    pub fn dw_shared_peak(&self) -> Option<(u64, u64)> {
        let stats = self.fn_dw_shared_peak?;
        let (mut resident, mut saved) = (0_u64, 0_u64);
        // SAFETY: both pointers are valid for one write each.
        let rc = unsafe { stats(&mut resident, &mut saved) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some((resident, saved))
    }

    /// The CUDA devices this process sees, when the plugin can place sessions on several of them.
    pub fn dw_device_count(&self) -> Option<i32> {
        let syms = self.dw_device_syms?;
        let mut count = 0_i32;
        // SAFETY: `count` is valid for one write.
        let rc = unsafe { (syms.fn_count)(&mut count) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(count)
    }

    /// Places the sessions created from now on over these devices, each with the most device
    /// memory one session may take (0 = the session's own cap).
    pub(crate) fn dw_set_devices(&self, devices: &[(i32, u64)]) -> Result<(), AccelError> {
        let Some(syms) = self.dw_device_syms else {
            return Err(AccelError::Unavailable(
                "loaded CUDA plugin does not export fu_gpu_dw_set_devices".into(),
            ));
        };
        let (ids, caps): (Vec<i32>, Vec<u64>) = devices.iter().copied().unzip();
        let count = i32::try_from(ids.len())
            .map_err(|_| AccelError::Backend("too many CUDA devices".into()))?;
        // SAFETY: both arrays hold `count` entries and are only read during the call.
        let rc = unsafe { (syms.fn_set)(ids.as_ptr(), caps.as_ptr(), count) };
        if FfiStatus::from_code(rc) == FfiStatus::Ok {
            return Ok(());
        }
        Err(AccelError::Unavailable(
            self.dw_last_error(std::ptr::null()),
        ))
    }

    /// The sessions and shared buffers of one device. `None` when the plugin does not count them.
    pub fn dw_device_stats(&self, device: i32) -> Option<CudaDwDeviceStats> {
        let syms = self.dw_device_syms?;
        let mut out = CudaDwDeviceStats::default();
        // SAFETY: `out` is valid `#[repr(C)]` memory matching `FuGpuDwDeviceStats`.
        let rc = unsafe { (syms.fn_stats)(device, &mut out) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(out)
    }

    pub(crate) fn dw_last_error(&self, handle: *const FuGpuDwHandle) -> String {
        let Some(syms) = self.dw_syms else {
            return "loaded CUDA plugin does not export fu_gpu_dw_*".into();
        };
        // SAFETY: `fn_last_error` accepts NULL or a valid DW handle and returns a NUL-terminated string.
        let ptr = unsafe { (syms.fn_last_error)(handle) };
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY: plugin guarantees a valid NUL-terminated string until the next call on this thread.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    /// Create a VRAM-resident 2D DW engine handle.
    ///
    /// # Safety
    /// All pointers inside `mesh` must be valid for the duration of `fu_gpu_dw_create` and match
    /// the declared array lengths.
    pub unsafe fn create_dw(
        &'static self,
        mesh: &CudaDwMeshDesc,
        cfg: &CudaDwConfig,
    ) -> Result<GpuDwHandle, (FfiStatus, String)> {
        let Some(syms) = self.dw_syms else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_*".into(),
            ));
        };
        // Concurrent storm sessions hold one device copy of their equal static arrays. An older
        // plugin without the export gives every session its own copy.
        if let Some(set_shared) = self.fn_dw_set_shared_sessions {
            // SAFETY: the export takes a plain flag.
            unsafe { set_shared(i32::from(concurrent_sessions())) };
        }
        let mut raw: *mut FuGpuDwHandle = std::ptr::null_mut();
        // SAFETY: caller guarantees `mesh` pointers are valid for the duration of this FFI call.
        let rc = unsafe { (syms.fn_create)(mesh, cfg, &mut raw) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok && !raw.is_null() {
            Ok(GpuDwHandle {
                lib: self,
                syms,
                raw,
            })
        } else {
            Err((status, self.dw_last_error(std::ptr::null())))
        }
    }
}

/// RAII wrapper around an opaque `FuGpuDwHandle*`.
pub struct GpuDwHandle {
    lib: &'static AgmgLibrary,
    syms: DwSymbols,
    raw: *mut FuGpuDwHandle,
}

// SAFETY: A `FuGpuDwHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuDwHandle {}

impl GpuDwHandle {
    /// The device the session runs on, when the plugin reports it.
    pub fn device_id(&self) -> Option<i32> {
        let syms = self.lib.dw_device_syms?;
        // SAFETY: `raw` is a valid handle.
        Some(unsafe { (syms.fn_session)(self.raw) })
    }

    /// Execute one full 7.0.2 semi-implicit 2D DW step in VRAM.
    ///
    /// # Safety
    /// All non-null pointers inside `input` must remain valid for the duration of this call.
    pub unsafe fn step(
        &mut self,
        input: &CudaDwStepInput,
    ) -> Result<CudaDwStepOutput, (FfiStatus, String)> {
        // SAFETY: identical pointer contract, ordinary volumetric sources.
        unsafe { self.step_kind(input, false) }
    }

    pub(crate) unsafe fn step_kind(
        &mut self,
        input: &CudaDwStepInput,
        gridded: bool,
    ) -> Result<CudaDwStepOutput, (FfiStatus, String)> {
        let step = if gridded {
            self.syms.fn_gridded.ok_or_else(|| {
                (
                    FfiStatus::InvalidArg,
                    "plugin lacks gridded rainfall".into(),
                )
            })?
        } else {
            self.syms.fn_step
        };
        let mut out = CudaDwStepOutput::default();
        // SAFETY: caller guarantees `input` pointers are valid for the duration of this call.
        let rc = unsafe { step(self.raw, input, &mut out) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(out)
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Read back current stage and/or discharge arrays from VRAM into host slices.
    pub fn read_state(
        &mut self,
        out_stage: Option<&mut [f64]>,
        out_discharge: Option<&mut [f64]>,
    ) -> Result<(), (FfiStatus, String)> {
        let stage_ptr = out_stage.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        let q_ptr = out_discharge.map_or(std::ptr::null_mut(), |q| q.as_mut_ptr());
        // SAFETY: `stage_ptr` / `q_ptr` are NULL or point to valid writable buffers of expected lengths.
        let rc = unsafe { (self.syms.fn_read_state)(self.raw, stage_ptr, q_ptr) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Cumulative hierarchy telemetry of the embedded solver, when exported.
    pub fn hierarchy_stats(&self) -> Option<CudaHierarchyStats> {
        let f = self.lib.fn_dw_hierarchy_stats?;
        let mut out = CudaHierarchyStats::default();
        // SAFETY: `out` is valid `#[repr(C)]` memory matching `FuGpuAgmgHierarchyStats`.
        let rc = unsafe { f(self.raw, &mut out) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(out)
    }

    /// Solver-policy telemetry (certified-stop mode, A12 acceptance counts, rebuild
    /// reasons), when the plugin exports `fu_gpu_dw_solver_stats`.
    pub fn solver_stats(&self) -> Option<CudaDwSolverStats> {
        let f = self.lib.fn_dw_solver_stats?;
        let mut out = CudaDwSolverStats::default();
        // SAFETY: `out` is valid `#[repr(C)]` memory matching `FuGpuDwSolverStats`.
        let rc = unsafe { f(self.raw, &mut out) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(out)
    }

    /// Whether the plugin exports device curve-number state readback.
    pub fn has_cn_state(&self) -> bool {
        self.lib.fn_dw_read_cn_state.is_some()
    }

    /// Read back device curve-number state into host slices (any may be empty to skip).
    pub fn read_cn_state(
        &mut self,
        rainfall: &mut [f64],
        infiltrated: &mut [f64],
        excess: &mut [f64],
        dry_seconds: &mut [f64],
        excess_total: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        let Some(f) = self.lib.fn_dw_read_cn_state else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_read_cn_state".into(),
            ));
        };
        fn ptr(s: &mut [f64]) -> *mut f64 {
            if s.is_empty() {
                std::ptr::null_mut()
            } else {
                s.as_mut_ptr()
            }
        }
        // SAFETY: non-empty slices are valid writable buffers of num_cells length (checked by caller session).
        let rc = unsafe {
            f(
                self.raw,
                ptr(rainfall),
                ptr(infiltrated),
                ptr(excess),
                ptr(dry_seconds),
                ptr(excess_total),
            )
        };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    fn region_syms(&self) -> Result<DwRegionSymbols, (FfiStatus, String)> {
        self.lib.dw_region_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the calibration-region entry points".into(),
            )
        })
    }

    fn check(&self, rc: i32) -> Result<(), (FfiStatus, String)> {
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Register calibration-region perimeter faces and start volume-stage tracking.
    pub fn set_region_faces(&mut self, faces: &[i32]) -> Result<(), (FfiStatus, String)> {
        let syms = self.region_syms()?;
        let count = i32::try_from(faces.len()).map_err(|_| {
            (
                FfiStatus::InvalidArg,
                "region face count exceeds i32".into(),
            )
        })?;
        // SAFETY: `faces` holds `count` face indices.
        let rc = unsafe { (syms.fn_set_faces)(self.raw, count, faces.as_ptr()) };
        self.check(rc)
    }

    /// The last step's value of each registered region face.
    pub fn read_region_flows(&mut self, out: &mut [f64]) -> Result<(), (FfiStatus, String)> {
        let syms = self.region_syms()?;
        let count = i32::try_from(out.len()).map_err(|_| {
            (
                FfiStatus::InvalidArg,
                "region face count exceeds i32".into(),
            )
        })?;
        // SAFETY: `out` is writable for `count` values; the plugin checks the count.
        let rc = unsafe { (syms.fn_read_flows)(self.raw, out.as_mut_ptr(), count) };
        self.check(rc)
    }

    /// Read back the stage of the last cell-volume evaluation.
    pub fn read_volume_stage(&mut self, out: &mut [f64]) -> Result<(), (FfiStatus, String)> {
        let syms = self.region_syms()?;
        // SAFETY: `out` is a writable buffer of num_cells length (checked by the caller session).
        let rc = unsafe { (syms.fn_read_volume_stage)(self.raw, out.as_mut_ptr()) };
        self.check(rc)
    }

    /// Whether the plugin exports the per-step water-surface envelope.
    pub fn has_envelope(&self) -> bool {
        self.lib.dw_envelope_syms.is_some()
    }

    fn envelope_syms(&self) -> Result<DwEnvelopeSymbols, (FfiStatus, String)> {
        self.lib.dw_envelope_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the water-surface envelope entry points".into(),
            )
        })
    }

    /// Seed the device water-surface envelope from the current stage at `days`: the maximum
    /// takes the current stage, the minimum starts empty (set by the first update).
    pub fn envelope_start(&mut self, days: f32) -> Result<(), (FfiStatus, String)> {
        let syms = self.envelope_syms()?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_start)(self.raw, days) };
        self.check(rc)
    }

    /// Fold the current (accepted) device stage into the envelope at `days`.
    pub fn envelope_update(&mut self, days: f32) -> Result<(), (FfiStatus, String)> {
        let syms = self.envelope_syms()?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_update)(self.raw, days) };
        self.check(rc)
    }

    /// Read back the envelope: per cell the maximum and minimum binary32-rounded stage and the
    /// day each was first reached. Each slice holds `num_cells` values.
    pub fn read_envelope(
        &mut self,
        maximum: &mut [f64],
        maximum_days: &mut [f32],
        minimum: &mut [f64],
        minimum_days: &mut [f32],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.envelope_syms()?;
        // SAFETY: every slice is a writable buffer of num_cells length (checked by the caller session).
        let rc = unsafe {
            (syms.fn_read)(
                self.raw,
                maximum.as_mut_ptr(),
                maximum_days.as_mut_ptr(),
                minimum.as_mut_ptr(),
                minimum_days.as_mut_ptr(),
            )
        };
        self.check(rc)
    }

    /// Whether the plugin exports the per-step face-velocity envelope.
    pub fn has_velocity_envelope(&self) -> bool {
        self.lib.dw_velocity_envelope_syms.is_some()
    }

    fn velocity_envelope_syms(&self) -> Result<DwVelocityEnvelopeSymbols, (FfiStatus, String)> {
        self.lib.dw_velocity_envelope_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the face-velocity envelope entry points".into(),
            )
        })
    }

    /// Whether the plugin exports the internal-connection entry points (iteration cap, watch).
    pub fn has_connections(&self) -> bool {
        self.lib.dw_connection_syms.is_some()
    }

    fn connection_syms(&self) -> Result<DwConnectionSymbols, (FfiStatus, String)> {
        self.lib.dw_connection_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the internal-connection entry points".into(),
            )
        })
    }

    /// Clear the device face-velocity envelope at `days`: maximum zero and not started, minimum
    /// 3.4e38.
    pub fn velocity_envelope_start(&mut self, days: f32) -> Result<(), (FfiStatus, String)> {
        let syms = self.velocity_envelope_syms()?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_start)(self.raw, days) };
        self.check(rc)
    }

    /// Fold the face velocity of the step just accepted into the envelope at `days`; `solved`
    /// says whether that step's solve had a correction cell (the minimum's condition).
    pub fn velocity_envelope_update(
        &mut self,
        days: f32,
        solved: bool,
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.velocity_envelope_syms()?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_update)(self.raw, days, i32::from(solved)) };
        self.check(rc)
    }

    /// Read back the face-velocity envelope: per face the signed maximum and its day, the signed
    /// minimum and its day, and whether the maximum started. Each slice holds `num_faces` values.
    pub fn read_velocity_envelope(
        &mut self,
        maximum: &mut [f32],
        maximum_days: &mut [f32],
        minimum: &mut [f32],
        minimum_days: &mut [f32],
        started: &mut [u8],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.velocity_envelope_syms()?;
        // SAFETY: every slice is a writable buffer of num_faces length (checked by the caller session).
        let rc = unsafe {
            (syms.fn_read)(
                self.raw,
                maximum.as_mut_ptr(),
                maximum_days.as_mut_ptr(),
                minimum.as_mut_ptr(),
                minimum_days.as_mut_ptr(),
                started.as_mut_ptr(),
            )
        };
        self.check(rc)
    }

    /// Turn the native iteration cap on or off for later steps.
    pub fn set_iteration_cap(&mut self, on: bool) -> Result<(), (FfiStatus, String)> {
        let syms = self.connection_syms()?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_set_iteration_cap)(self.raw, i32::from(on)) };
        self.check(rc)
    }

    /// Register the watched cells and faces (once).
    pub fn set_watch(&mut self, cells: &[i32], faces: &[i32]) -> Result<(), (FfiStatus, String)> {
        let syms = self.connection_syms()?;
        let too_many = || (FfiStatus::InvalidArg, "watch list exceeds i32".to_owned());
        let cell_count = i32::try_from(cells.len()).map_err(|_| too_many())?;
        let face_count = i32::try_from(faces.len()).map_err(|_| too_many())?;
        // SAFETY: each slice holds its count of indices; the plugin range-checks them.
        let rc = unsafe {
            (syms.fn_set_watch)(
                self.raw,
                cell_count,
                cells.as_ptr(),
                face_count,
                faces.as_ptr(),
            )
        };
        self.check(rc)
    }

    /// Whether the plugin exports the dry-step rule switch.
    pub fn has_dry_step_skip(&self) -> bool {
        self.lib.fn_dw_set_dry_step_skip.is_some()
    }

    /// Turn the device dry-step rule on or off.
    pub fn set_dry_step_skip(&mut self, on: bool) -> Result<(), (FfiStatus, String)> {
        let f = self.lib.fn_dw_set_dry_step_skip.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_set_dry_step_skip".into(),
            )
        })?;
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { f(self.raw, i32::from(on)) };
        self.check(rc)
    }

    /// Copy the last gathered watch values (slices sized to the registered lists).
    pub fn read_watch(
        &mut self,
        stage: &mut [f64],
        start_stage: &mut [f64],
        discharge: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.connection_syms()?;
        // SAFETY: the caller session sizes every slice to the registered lists.
        let rc = unsafe {
            (syms.fn_read_watch)(
                self.raw,
                stage.as_mut_ptr(),
                start_stage.as_mut_ptr(),
                discharge.as_mut_ptr(),
            )
        };
        self.check(rc)
    }

    /// Read back the cell stages the last accepted step started from.
    pub fn read_prev_stage(&mut self, out_stage: &mut [f64]) -> Result<(), (FfiStatus, String)> {
        // SAFETY: `out_stage` is a valid writable buffer of the expected length.
        let rc = unsafe { (self.syms.fn_read_prev_stage)(self.raw, out_stage.as_mut_ptr()) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }
}

impl Drop for GpuDwHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `fu_gpu_dw_create` and is destroyed once here.
            unsafe {
                (self.syms.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// RAII wrapper around an opaque `FuGpuSweHandle*`.
pub struct GpuSweHandle {
    lib: &'static AgmgLibrary,
    syms: SweSymbols,
    raw: *mut FuGpuSweHandle,
}

// SAFETY: A `FuGpuSweHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuSweHandle {}

impl GpuSweHandle {
    fn check(&self, rc: i32) -> Result<(), (FfiStatus, String)> {
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.swe_last_error(self.raw)))
        }
    }

    /// Advance one timestep in VRAM. `normal_stage` receives, per boundary face, the stage a
    /// normal-depth face took in the accepted sweep (NaN for the other kinds).
    ///
    /// # Safety
    /// `input.boundary` must point to `input.num_boundary` faces and `input.rain_volume` must be
    /// NULL or point to one value per physical cell, both valid for the duration of the call;
    /// `normal_stage` must hold `input.num_boundary` values.
    pub unsafe fn step(
        &mut self,
        input: &CudaSweStepInput,
        normal_stage: &mut [f64],
    ) -> Result<CudaSweStepOutput, (FfiStatus, String)> {
        let mut out = CudaSweStepOutput::default();
        let stage_ptr = if normal_stage.is_empty() {
            std::ptr::null_mut()
        } else {
            normal_stage.as_mut_ptr()
        };
        // SAFETY: caller guarantees the input pointers and the output length.
        let rc = unsafe { (self.syms.fn_step)(self.raw, input, &mut out, stage_ptr) };
        self.check(rc).map(|()| out)
    }

    /// Read back the accepted stage (cells), normal and carried velocity (faces) and the stage the
    /// accepted sweep started from (cells). Empty slices are skipped.
    pub fn read_state(
        &mut self,
        stage: &mut [f64],
        normal_velocity: &mut [f64],
        carry_velocity: &mut [f64],
        reference_stage: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        fn ptr(s: &mut [f64]) -> *mut f64 {
            if s.is_empty() {
                std::ptr::null_mut()
            } else {
                s.as_mut_ptr()
            }
        }
        // SAFETY: non-empty slices are writable buffers of the mesh lengths (checked by the
        // session wrapper).
        let rc = unsafe {
            (self.syms.fn_read_state)(
                self.raw,
                ptr(stage),
                ptr(normal_velocity),
                ptr(carry_velocity),
                ptr(reference_stage),
            )
        };
        self.check(rc)
    }

    /// Overwrite the carried velocity of `faces`.
    pub fn set_carry(
        &mut self,
        faces: &[i32],
        velocity: &[f64],
    ) -> Result<(), (FfiStatus, String)> {
        if faces.len() != velocity.len() {
            return Err((
                FfiStatus::InvalidArg,
                "carry faces and velocities differ in length".into(),
            ));
        }
        let count = i32::try_from(faces.len())
            .map_err(|_| (FfiStatus::InvalidArg, "carry face count exceeds i32".into()))?;
        // SAFETY: both slices hold `count` values; the plugin range-checks the faces.
        let rc =
            unsafe { (self.syms.fn_set_carry)(self.raw, count, faces.as_ptr(), velocity.as_ptr()) };
        self.check(rc)
    }
}

impl Drop for GpuSweHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `fu_gpu_swe_create` and is destroyed once here.
            unsafe {
                (self.syms.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// RAII wrapper around an opaque `FuGpuAgmgHandle*`.
pub struct GpuHandle {
    lib: &'static AgmgLibrary,
    raw: *mut FuGpuAgmgHandle,
}

// SAFETY: A `FuGpuAgmgHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuHandle {}

impl GpuHandle {
    pub fn analyze(
        &mut self,
        n: i32,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Result<(), (FfiStatus, String)> {
        // SAFETY: slices are valid for the duration of the FFI call and match `n`.
        let rc = unsafe { (self.lib.fn_analyze)(self.raw, n, row_ptr.as_ptr(), col_idx.as_ptr()) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.last_error(self.raw)))
        }
    }

    pub fn factor_solve(
        &mut self,
        upper_values: &[f64],
        rhs: &[f64],
        sol: &mut [f64],
    ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
        self.factor_solve_hinted(upper_values, rhs, sol, false, 1.0)
    }

    /// [`Self::factor_solve`] with a diagonal-only refresh hint and a tolerance scale.
    /// `diag_only` must only be set when every off-diagonal value is bitwise identical
    /// to the last values this handle factored. Falls back to the plain export on
    /// plugins without `fu_gpu_agmg_factor_solve_hinted`.
    pub fn factor_solve_hinted(
        &mut self,
        upper_values: &[f64],
        rhs: &[f64],
        sol: &mut [f64],
        diag_only: bool,
        tol_scale: f64,
    ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
        let mut info = CudaSolveInfo::default();
        // SAFETY: buffers are valid and sized according to the analyzed pattern.
        let rc = unsafe {
            match self.lib.fn_factor_solve_hinted {
                Some(f) => f(
                    self.raw,
                    upper_values.as_ptr(),
                    rhs.as_ptr(),
                    sol.as_mut_ptr(),
                    &mut info,
                    i32::from(diag_only),
                    tol_scale,
                ),
                None => (self.lib.fn_factor_solve)(
                    self.raw,
                    upper_values.as_ptr(),
                    rhs.as_ptr(),
                    sol.as_mut_ptr(),
                    &mut info,
                ),
            }
        };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(info)
        } else {
            Err((status, self.lib.last_error(self.raw)))
        }
    }

    /// Scale the retained warm-start solution before the next solve, when exported.
    pub fn set_warm_scale(&mut self, scale: f64) {
        if let Some(f) = self.lib.fn_set_warm_scale {
            // SAFETY: `self.raw` is a valid handle; the plugin clamps the scale.
            unsafe {
                f(self.raw, scale);
            }
        }
    }

    /// Cumulative hierarchy telemetry, when the plugin exports it.
    pub fn hierarchy_stats(&self) -> Option<CudaHierarchyStats> {
        let f = self.lib.fn_hierarchy_stats?;
        let mut out = CudaHierarchyStats::default();
        // SAFETY: `out` is valid `#[repr(C)]` memory matching `FuGpuAgmgHierarchyStats`.
        let rc = unsafe { f(self.raw, &mut out) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(out)
    }
}

impl Drop for GpuHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `fu_gpu_agmg_create` and is destroyed once here.
            unsafe {
                (self.lib.fn_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 path.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: retrieves thread-local Windows error code from the failed `LoadLibraryW`.
            let err = unsafe { GetLastError() };
            Err(format!("Windows LoadLibraryW error code {err}"))
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid module and `name` is NUL-terminated ASCII.
        let ptr = unsafe { GetProcAddress(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` was returned by `LoadLibraryW`.
        unsafe {
            FreeLibrary(handle);
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
        let cname = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "library path contains interior NUL byte".to_string())?;
        // SAFETY: `cname` is a NUL-terminated path string.
        let handle = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns NULL or a NUL-terminated error message.
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "unknown dlopen failure".to_string()
            } else {
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            Err(msg)
        } else {
            Ok(handle)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid `dlopen` handle and `name` is NUL-terminated.
        let ptr = unsafe { dlsym(handle, name) };
        (!ptr.is_null()).then_some(ptr)
    }

    pub unsafe fn close(handle: *mut c_void) {
        // SAFETY: `handle` was returned by `dlopen`.
        unsafe {
            dlclose(handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_struct_layouts_match_header() {
        // Verify sizes & alignment match the C header `cuda/agmg_plugin.h` on 64-bit targets.
        assert_eq!(std::mem::size_of::<CudaDeviceInfo>(), 312);
        assert_eq!(std::mem::size_of::<CudaSolveConfig>(), 72);
        assert_eq!(std::mem::size_of::<CudaSolveInfo>(), 64);
        assert_eq!(std::mem::size_of::<CudaHierarchyStats>(), 56);
        assert_eq!(std::mem::size_of::<CudaDwSolverStats>(), 88);
        assert_eq!(std::mem::size_of::<CudaDwStageBc>(), 24);
        assert_eq!(std::mem::size_of::<CudaDwFluxBc>(), 32);
        assert_eq!(std::mem::size_of::<CudaDwNormalDepthBc>(), 16);
        assert_eq!(std::mem::size_of::<CudaDwMeshDesc>(), 288);
        assert_eq!(std::mem::size_of::<CudaDwConfig>(), 112);
        assert_eq!(std::mem::size_of::<CudaDwStepInput>(), 88);
        assert_eq!(std::mem::size_of::<CudaDwStepOutput>(), 152);
        assert_eq!(std::mem::size_of::<CudaDwDeviceStats>(), 56);
        assert_eq!(std::mem::size_of::<CudaSweMeshDesc>(), 304);
        assert_eq!(std::mem::size_of::<CudaSweConfig>(), 88);
        assert_eq!(std::mem::size_of::<CudaSweBoundaryFace>(), 64);
        assert_eq!(std::mem::size_of::<CudaSweStepInput>(), 72);
        assert_eq!(std::mem::size_of::<CudaSweStepOutput>(), 80);
        assert_eq!(std::mem::offset_of!(CudaSweMeshDesc, gravity), 32);
        assert_eq!(std::mem::offset_of!(CudaSweMeshDesc, initial_velocity), 296);
        assert_eq!(std::mem::offset_of!(CudaSweStepOutput, vram_used_bytes), 72);
        assert_eq!(CudaSweConfig::default().abi_version, SWE_ABI_VERSION);

        let cfg = CudaSolveConfig::default();
        assert_eq!(cfg.abi_version, ABI_VERSION);
        assert_eq!(cfg.cycle_mode, CYCLE_ADAPTIVE);
        assert_eq!(cfg.precision_mode, PREC_RTZ_Q16_V32);
        assert_eq!(cfg.adaptive_switch_iters, 160);
        assert_eq!(cfg.fuse_threshold, 2048);
        assert_eq!(cfg.freeze_steps, 60);
    }

    #[test]
    fn missing_plugin_returns_clear_unavailable_error() {
        let err = AgmgLibrary::load_from_path(Path::new(
            "/nonexistent/libfast_unsteady_gpu_agmg_test.so",
        ))
        .err()
        .expect("loading nonexistent path must fail");
        assert!(matches!(err, AccelError::Unavailable(_)), "{err:?}");
    }
}
