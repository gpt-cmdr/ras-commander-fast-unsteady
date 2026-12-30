//! Pure-`std` cross-platform dynamic loader (`LoadLibraryW`/`dlopen`) and C ABI bindings for
//! `libfast_unsteady_gpu_agmg.{so,dll}` (zero external Cargo dependencies).

use crate::ensemble::{
    EnsCreateFn, EnsDestroyFn, EnsLastErrorFn, EnsSetupFn, EnsSolveFn, EnsSymbols, EnsUpdateFn,
};
use crate::io_ring::{
    IoLastErrorFn, IoRing, IoRingSymbols, RawIoRing, RingDestroyFn, RingReleaseFn, RingStatsFn,
    RingWaitFn,
};
use fast_unsteady_accel_abi::{ABI_VERSION, AccelError};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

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
pub const DW_ABI_VERSION: u32 = 5;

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
    pub cell_own_bed: *const f32,
}

/// VRAM DW engine configuration matching `FuGpuDwConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaDwConfig {
    pub abi_version: u32,
    /// 1 selects Schur-Collatz for this session. 0 respects the plugin settings.
    pub breach_cert: i32,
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
            breach_cert: 0,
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
    /// Physical cells of the grid the step solved last; 0 is the whole mesh.
    pub active_cells: i32,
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
type SweIrStatsFn =
    unsafe extern "C" fn(*const FuGpuSweHandle, *mut u64, *mut u64, *mut u64) -> i32;
type SweCreateSplitFn = unsafe extern "C" fn(
    *const CudaSweMeshDesc,
    *const CudaSweConfig,
    *const f32,
    *mut *mut FuGpuSweHandle,
) -> i32;
type SweStepFn = unsafe extern "C" fn(
    *mut FuGpuSweHandle,
    *const CudaSweStepInput,
    *mut CudaSweStepOutput,
    *mut f64,
) -> i32;
type SweExportFn = unsafe extern "C" fn(*mut FuGpuSweHandle, *mut *mut std::ffi::c_void) -> i32;
type SweImportFn = unsafe extern "C" fn(*mut FuGpuSweHandle, *const std::ffi::c_void) -> i32;
type SweFreeFn = unsafe extern "C" fn(*mut std::ffi::c_void);
type SweReadStateFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, *mut f64, *mut f64, *mut f64, *mut f64) -> i32;
type SweThetaFn = unsafe extern "C" fn(*mut FuGpuSweHandle, f64) -> i32;
type SweUndoFn = unsafe extern "C" fn(*mut FuGpuSweHandle) -> i32;
type SweMomentumFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, f64, f64, f64, f64, i32, i32, *const f64, i32) -> i32;
type SweReadSectionsFn = unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *mut f64, *mut f64) -> i32;
type SweSetCarryFn = unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *const i32, *const f64) -> i32;
type SweSetCutFacesFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *const i32, *const i32, *const f32) -> i32;
type SweDestroyFn = unsafe extern "C" fn(*mut FuGpuSweHandle);
type SweLastErrorFn = unsafe extern "C" fn(*const FuGpuSweHandle) -> *const c_char;

/// The SWE engine entry points (all present or none).
#[derive(Clone, Copy)]
struct SweSymbols {
    fn_create: SweCreateFn,
    fn_create_split: Option<SweCreateSplitFn>,
    fn_ir_stats: Option<SweIrStatsFn>,
    fn_step: SweStepFn,
    fn_read_state: SweReadStateFn,
    fn_theta: Option<SweThetaFn>,
    /// `fu_gpu_swe_keep_start` and `fu_gpu_swe_undo_step`, together or not at all.
    fn_undo: Option<[SweUndoFn; 2]>,
    fn_momentum: Option<SweMomentumFn>,
    fn_read_sections: Option<SweReadSectionsFn>,
    fn_set_cut_faces: Option<SweSetCutFacesFn>,
    snapshot: Option<(SweExportFn, SweImportFn, SweFreeFn)>,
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
            max_iters: 1000,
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
/// As [`CERT_MODE_SCHUR_COLLATZ`], then the enclosure check of each returned solution.
pub const CERT_MODE_ENCLOSURE: i32 = 3;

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
            CERT_MODE_ENCLOSURE => "enclosure",
            _ => "off",
        }
    }
}

/// Outcomes of the enclosure check over all solves of a session (optional export
/// `fu_gpu_dw_enclosure_stats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaEnclosureStats {
    /// Returned solutions that passed the check.
    pub shown: u64,
    /// Solutions accepted by the other stop tests without it.
    pub not_shown: u64,
    /// Iterations spent after a first failed check.
    pub extra_iters: u64,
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
type DwEnclosureStatsFn =
    unsafe extern "C" fn(*const FuGpuDwHandle, *mut u64, *mut u64, *mut u64) -> i32;
type SetWarmScaleFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle, f64) -> i32;
type DwReadCnStateFn = unsafe extern "C" fn(
    *mut FuGpuDwHandle,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> i32;
type DwSetCnStateFn = unsafe extern "C" fn(
    *mut FuGpuDwHandle,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
    *const f64,
) -> i32;
type DwReadCnRatesFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64, *mut f64) -> i32;
type DwKeepStartFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
type DwUndoStepFn = unsafe extern "C" fn(*mut FuGpuDwHandle) -> i32;
type DwReadOuterStageFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut f64) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut FuGpuAgmgHandle);
type LastErrorFn = unsafe extern "C" fn(*const FuGpuAgmgHandle) -> *const c_char;

type DwCreateFn = unsafe extern "C" fn(
    *const CudaDwMeshDesc,
    *const CudaDwConfig,
    *mut *mut FuGpuDwHandle,
) -> i32;
#[repr(C)]
struct DwBridge {
    face: i32,
    reserved: i32,
    factor: f64,
}
type DwBridgesFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32, *const DwBridge) -> i32;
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
    fn_bridges: Option<DwBridgesFn>,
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
type DwSetVolumeAuditFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
type DwReadVolumeAuditFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut CudaDwVolumeAudit) -> i32;

/// Water balance of the steps since the audit was switched on, ft³, matching
/// `FuGpuDwVolumeAudit`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CudaDwVolumeAudit {
    pub steps: u64,
    /// Water in every physical cell after the last step.
    pub storage: f64,
    pub last_error: f64,
    pub cumulative_error: f64,
    /// Largest magnitude of a step error.
    pub worst_error: f64,
}

/// The all-cell water balance on the device (both present or none).
#[derive(Clone, Copy)]
struct DwVolumeAuditSymbols {
    fn_set: DwSetVolumeAuditFn,
    fn_read: DwReadVolumeAuditFn,
}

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

type DwSetActiveSeedsFn =
    unsafe extern "C" fn(*mut FuGpuDwHandle, i32, *const i32, i32, *const i32) -> i32;
type DwSetIterationCapFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
type DwSetEmptyGridRuleFn = unsafe extern "C" fn(*mut FuGpuDwHandle, i32) -> i32;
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

/// How a face listed in [`FuGpuDwSections`] reads its section: its own table at the listed beds.
pub const DW_SECTION_OWN: u8 = 0;
/// The table given with the face: a breach has cut its crest.
pub const DW_SECTION_CUT: u8 = 1;
/// None: a weir equation prescribes its flow.
pub const DW_SECTION_PRESCRIBED: u8 = 2;

/// Mirror of `FuGpuDwSections`.
#[repr(C)]
struct FuGpuDwSections {
    num_faces: i32,
    num_rows: i32,
    num_cells: i32,
    _pad: i32,
    faces: *const i32,
    kinds: *const u8,
    row_offsets: *const u32,
    elevation: *const f32,
    area: *const f32,
    perimeter: *const f32,
    manning_n: *const f32,
    cells: *const i32,
    beds: *const f32,
    drops: *const f64,
}

/// One structure flow held through an outer iteration (mirror of `FuGpuDwTransfer`): `flow` from
/// `cell_a` to `cell_b` at the stages `entry_a` and `entry_b`, with its derivatives. `face` is the
/// interior face whose flux it replaces, or -1 for a flow added between the cells.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CudaDwTransfer {
    pub cell_a: i32,
    pub cell_b: i32,
    pub face: i32,
    pub _pad: i32,
    pub flow: f64,
    pub slope_a: f64,
    pub slope_b: f64,
    pub entry_a: f64,
    pub entry_b: f64,
}

/// When a linked step asks the host for its structure flows: at the stages the step starts from.
pub const DW_LINK_START: i32 = 0;
/// Entering an outer iteration of the full mesh.
pub const DW_LINK_FULL: i32 = 1;
/// Entering an outer iteration on a local grid.
pub const DW_LINK_LOCAL: i32 = 2;
/// The full mesh goes on after a local grid: the flows of the last full evaluation again.
pub const DW_LINK_RESUME: i32 = 3;

type DwLinkFn =
    unsafe extern "C" fn(*mut c_void, i32, i32, *const f64, *mut CudaDwTransfer, *mut i32) -> i32;

/// Mirror of `FuGpuDwLinks`.
#[repr(C)]
struct FuGpuDwLinks {
    evaluate: DwLinkFn,
    user: *mut c_void,
    capacity: i32,
    gridded: i32,
}

type DwSetSectionsFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *const FuGpuDwSections) -> i32;
type DwStepLinkedFn = unsafe extern "C" fn(
    *mut FuGpuDwHandle,
    *const CudaDwStepInput,
    *mut CudaDwStepOutput,
    *const FuGpuDwLinks,
) -> i32;
type DwSetFaceAreasFn =
    unsafe extern "C" fn(*mut FuGpuDwHandle, i32, *const i32, *const f64) -> i32;

/// Same-mesh structure entry points (all present or none).
#[derive(Clone, Copy)]
struct DwStructureSymbols {
    fn_set_sections: DwSetSectionsFn,
    fn_step_linked: DwStepLinkedFn,
    fn_set_face_areas: DwSetFaceAreasFn,
}

/// The interior faces a session reads another way than by their own section at their own beds, and
/// the cells whose bed a breach has lowered. Every list holds indices of the session's mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DwSections {
    pub faces: Vec<i32>,
    /// `DW_SECTION_OWN`, `DW_SECTION_CUT` or `DW_SECTION_PRESCRIBED` per face.
    pub kinds: Vec<u8>,
    /// Per face the end of its rows (elevation, area, wetted perimeter, Manning's n) in `rows`.
    pub row_ends: Vec<u32>,
    pub rows: Vec<[f32; 4]>,
    /// Per lowered cell its index, its bed, and how far that is below its own bed.
    pub cells: Vec<(i32, f32, f64)>,
}

/// The host's answer to one evaluation of the structure flows: it writes the flows and returns
/// whether they still move too far to end the step. Arguments: phase (`DW_LINK_*`), outer
/// iteration, the watched cells' stages (empty for `DW_LINK_RESUME`), and the flows to fill.
pub type DwLinkEvaluation<'a> =
    dyn FnMut(i32, i32, &[f64], &mut Vec<CudaDwTransfer>) -> Result<bool, String> + 'a;

/// What the link callback reaches through its user pointer.
struct LinkCall<'c, 'a> {
    evaluate: &'c mut DwLinkEvaluation<'a>,
    watched: usize,
    capacity: usize,
    flows: Vec<CudaDwTransfer>,
    /// The host's own reason for stopping the step.
    error: Option<String>,
}

/// SAFETY: `user` is the `LinkCall` of the `step_linked` in progress, `stage` holds its `watched`
/// values unless null, `out` has room for `capacity` flows and `moving` is writable.
unsafe extern "C" fn link_trampoline(
    user: *mut c_void,
    phase: i32,
    iteration: i32,
    stage: *const f64,
    out: *mut CudaDwTransfer,
    moving: *mut i32,
) -> i32 {
    // SAFETY: see the function contract.
    let call = unsafe { &mut *user.cast::<LinkCall<'_, '_>>() };
    let stages = if stage.is_null() {
        &[][..]
    } else {
        // SAFETY: see the function contract.
        unsafe { std::slice::from_raw_parts(stage, call.watched) }
    };
    call.flows.clear();
    // A panic must not unwind through the C++ frames below this one.
    let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (call.evaluate)(phase, iteration, stages, &mut call.flows)
    }))
    .unwrap_or_else(|_| Err("the structure evaluation panicked".into()));
    let still = match answer {
        Ok(still) if call.flows.len() <= call.capacity => still,
        Ok(_) => {
            call.error = Some("more structure flows than the step has room for".into());
            return -1;
        }
        Err(error) => {
            call.error = Some(error);
            return -1;
        }
    };
    // SAFETY: at most `capacity` flows, and `moving` is writable.
    unsafe {
        std::ptr::copy_nonoverlapping(call.flows.as_ptr(), out, call.flows.len());
        *moving = i32::from(still);
    }
    call.flows.len() as i32
}

type DwIoRingFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut *mut RawIoRing) -> i32;
type DwSnapshotFn = unsafe extern "C" fn(*mut FuGpuDwHandle, *mut RawIoRing, *mut u64) -> i32;

/// The asynchronous output rows of the diffusion-wave engine (all present or none).
#[derive(Clone, Copy)]
struct DwIoSymbols {
    ring: IoRingSymbols,
    fn_ring: DwIoRingFn,
    fn_snapshot: DwSnapshotFn,
}

/// The records of a run's envelope matching `GpuEnvelopeF32`: host arrays here, NULL where a record
/// is not kept.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawEnvelope {
    pub(crate) abi_version: u32,
    pub(crate) num_cells: i32,
    pub(crate) num_faces: i32,
    pub(crate) skip_min_velocity: i32,
    pub(crate) max_wse: *mut f32,
    pub(crate) max_wse_days: *mut f32,
    pub(crate) min_wse: *mut f32,
    pub(crate) min_wse_days: *mut f32,
    pub(crate) max_depth: *mut f32,
    pub(crate) cell_bed: *const f32,
    pub(crate) max_error: *mut f64,
    pub(crate) max_error_days: *mut f32,
    pub(crate) max_velocity: *mut f32,
    pub(crate) max_velocity_days: *mut f32,
    pub(crate) velocity_started: *mut u8,
    pub(crate) min_velocity: *mut f32,
    pub(crate) min_velocity_days: *mut f32,
}

/// `FU_GPU_IO_ABI_VERSION`.
pub(crate) const IO_ABI_VERSION: u32 = 1;

fn watch_count(n: usize) -> Result<i32, (FfiStatus, String)> {
    i32::try_from(n).map_err(|_| (FfiStatus::InvalidArg, "watch count exceeds i32".to_owned()))
}

#[derive(Clone, Copy)]
pub(crate) enum SweWatchMode {
    Basic,
    Lines,
    Points,
}

type SweClearWatchFn = unsafe extern "C" fn(*mut FuGpuSweHandle) -> i32;
type SweSetWatchFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *const i32, i32, *const i32) -> i32;
type SweReadLineWatchFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, i32, *mut f64, i32, *mut f64) -> i32;
type SweReadWatchFn =
    unsafe extern "C" fn(*mut FuGpuSweHandle, *mut f64, *mut f64, *mut f64) -> i32;
type SweEnvelopeFn = unsafe extern "C" fn(*mut FuGpuSweHandle, *const RawEnvelope) -> i32;
type SweEnvelopeUpdateFn = unsafe extern "C" fn(*mut FuGpuSweHandle, f32) -> i32;
type SweIoRingFn = unsafe extern "C" fn(*mut FuGpuSweHandle, *mut *mut RawIoRing) -> i32;
type SweSnapshotFn = unsafe extern "C" fn(*mut FuGpuSweHandle, *mut RawIoRing, *mut u64) -> i32;

/// The step watch, device envelopes and asynchronous output rows of the SWE engine (all present or
/// none).
#[derive(Clone, Copy)]
struct SweIoSymbols {
    ring: IoRingSymbols,
    fn_set_watch: SweSetWatchFn,
    clear_watch: Option<SweClearWatchFn>,
    fn_read_watch: SweReadWatchFn,
    line_watch: Option<(SweSetWatchFn, SweReadLineWatchFn)>,
    reference_watch: Option<(SweSetWatchFn, SweReadWatchFn)>,
    fn_envelope_start: SweEnvelopeFn,
    fn_envelope_update: SweEnvelopeUpdateFn,
    fn_envelope_read: SweEnvelopeFn,
    fn_ring: SweIoRingFn,
    fn_snapshot: SweSnapshotFn,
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
    fn_dw_enclosure_stats: Option<DwEnclosureStatsFn>,
    fn_dw_refresh_stats: Option<DwEnclosureStatsFn>,
    fn_set_warm_scale: Option<SetWarmScaleFn>,
    fn_dw_read_cn_state: Option<DwReadCnStateFn>,
    fn_dw_set_cn_state: Option<DwSetCnStateFn>,
    fn_dw_read_cn_rates: Option<DwReadCnRatesFn>,
    fn_dw_read_outer_stage: Option<DwReadOuterStageFn>,
    /// Present together or not at all.
    fn_dw_undo: Option<(DwKeepStartFn, DwUndoStepFn)>,
    dw_region_syms: Option<DwRegionSymbols>,
    ens_syms: Option<EnsSymbols>,
    dw_envelope_syms: Option<DwEnvelopeSymbols>,
    dw_velocity_envelope_syms: Option<DwVelocityEnvelopeSymbols>,
    fn_dw_set_dry_step_skip: Option<DwSetDryStepSkipFn>,
    fn_dw_set_empty_grid_rule: Option<DwSetEmptyGridRuleFn>,
    fn_dw_set_active_seeds: Option<DwSetActiveSeedsFn>,
    dw_volume_audit_syms: Option<DwVolumeAuditSymbols>,
    dw_connection_syms: Option<DwConnectionSymbols>,
    dw_structure_syms: Option<DwStructureSymbols>,
    fn_dw_set_shared_sessions: Option<DwSetSharedSessionsFn>,
    fn_dw_shared_peak: Option<DwSharedPeakFn>,
    dw_device_syms: Option<DwDeviceSymbols>,
    swe_syms: Option<SweSymbols>,
    swe_io_syms: Option<SweIoSymbols>,
    dw_io_syms: Option<DwIoSymbols>,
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

/// The process-wide plugin. Only a successful load is kept: a failed one is tried again at the
/// next request, so a plugin installed (or a path corrected) later is found.
static GLOBAL_LIB: OnceLock<AgmgLibrary> = OnceLock::new();
static GLOBAL_LIB_LOAD: Mutex<()> = Mutex::new(());

/// Reinterprets a resolved symbol address as the function pointer type `T`.
///
/// # Safety
/// `T` must be the `extern "C"` function pointer type of the exported symbol.
unsafe fn symbol_as<T: Copy>(ptr: *mut c_void) -> T {
    const {
        assert!(
            size_of::<T>() == size_of::<*mut c_void>()
                && align_of::<T>() == align_of::<*mut c_void>(),
            "a plugin symbol must be read as one pointer-sized function pointer"
        );
    }
    // SAFETY: the size and alignment are equal (checked at compile time above) and the caller
    // guarantees the type.
    unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) }
}

/// The error of a safe wrapper: what went wrong, before or inside the plugin.
type FfiError = (FfiStatus, String);

fn invalid(detail: impl Into<String>) -> FfiError {
    (FfiStatus::InvalidArg, detail.into())
}

/// Refuses a host slice whose length is not the one the plugin reads or writes. The C ABI takes
/// bare pointers, so this check is what keeps a safe caller inside its own buffers.
fn exact_len(what: &str, found: usize, expected: usize) -> Result<(), FfiError> {
    if found == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "{what} holds {found} values; the plugin needs exactly {expected}"
        )))
    }
}

/// [`exact_len`] of an output the caller may leave out.
fn exact_len_opt(what: &str, out: &Option<&mut [f64]>, expected: usize) -> Result<(), FfiError> {
    out.as_ref()
        .map_or(Ok(()), |s| exact_len(what, s.len(), expected))
}

/// NULL for an output that is left out.
fn out_ptr(out: Option<&mut [f64]>) -> *mut f64 {
    out.map_or(std::ptr::null_mut(), <[f64]>::as_mut_ptr)
}

/// A mesh count of a C descriptor as a length; the plugin accepted it, so it is not negative.
fn mesh_len(count: i32) -> usize {
    usize::try_from(count).unwrap_or(0)
}

/// Checks an upper-triangular CSR pattern (diagonal first in every row, columns strictly
/// increasing) and returns its order and entry count.
fn check_upper_csr(n: i32, row_ptr: &[i32], col_idx: &[i32]) -> Result<(usize, usize), FfiError> {
    let rows = usize::try_from(n)
        .ok()
        .filter(|&rows| rows > 0)
        .ok_or_else(|| invalid(format!("matrix order {n} is not positive")))?;
    exact_len("row_ptr", row_ptr.len(), rows + 1)?;
    if row_ptr[0] != 0 {
        return Err(invalid(format!("row_ptr starts at {}, not 0", row_ptr[0])));
    }
    let mut start = 0_usize;
    for (row, &end) in row_ptr[1..].iter().enumerate() {
        let end = usize::try_from(end)
            .ok()
            .filter(|&end| end > start && end <= col_idx.len())
            .ok_or_else(|| {
                invalid(format!(
                    "row {row} ends at {end}: rows are not empty and stay inside the {} columns",
                    col_idx.len()
                ))
            })?;
        let columns = &col_idx[start..end];
        if usize::try_from(columns[0]) != Ok(row)
            || columns.windows(2).any(|pair| pair[0] >= pair[1])
            || columns[columns.len() - 1] >= n
        {
            return Err(invalid(format!(
                "row {row} is not an upper-triangular row with its diagonal first and its \
                 columns increasing below {n}"
            )));
        }
        start = end;
    }
    exact_len("col_idx", col_idx.len(), start)?;
    Ok((rows, start))
}

impl AgmgLibrary {
    /// Load (or return the process-cached) companion CUDA AGMG shared library. A failure is not
    /// cached.
    ///
    /// Search order:
    /// 1. `FAST_UNSTEADY_GPU_AMG_LIB` environment variable (explicit file path).
    /// 2. Executable-adjacent directory (`<exe_dir>/libfast_unsteady_gpu_agmg.{so,dll}`).
    /// 3. Standard OS dynamic library search path (`LD_LIBRARY_PATH` / `PATH`).
    pub fn global() -> Result<&'static Self, AccelError> {
        if let Some(lib) = GLOBAL_LIB.get() {
            return Ok(lib);
        }
        // One thread loads; the others wait and find its library.
        let _loading = GLOBAL_LIB_LOAD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(lib) = GLOBAL_LIB.get() {
            return Ok(lib);
        }
        let lib = Self::load_default()?;
        Ok(GLOBAL_LIB.get_or_init(|| lib))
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
            Ok(unsafe { symbol_as::<T>(ptr) })
        }

        unsafe fn load_sym_opt<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
            let cname = CString::new(name).ok()?;
            // SAFETY: `handle` is valid and `cname` is NUL-terminated.
            let ptr = unsafe { platform::symbol(handle, cname.as_ptr()) }?;
            // SAFETY: caller ensures `T` matches the exported C function signature in `agmg_plugin.h`.
            Some(unsafe { symbol_as::<T>(ptr) })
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
                    fn_bridges: load_sym_opt::<DwBridgesFn>(lib.handle, "fu_gpu_dw_set_bridges"),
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
        let (
            fn_factor_solve_hinted,
            fn_hierarchy_stats,
            fn_dw_hierarchy_stats,
            fn_dw_solver_stats,
            fn_dw_enclosure_stats,
            fn_set_warm_scale,
            fn_dw_read_cn_state,
            fn_dw_set_cn_state,
            fn_dw_read_cn_rates,
            fn_dw_read_outer_stage,
            fn_dw_undo,
        ) = unsafe {
            // SAFETY: `lib.handle` is the loaded library, which outlives these pointers in the
            // same struct, and each type is the C signature that `cuda/agmg_plugin.h` declares
            // for the symbol beside it. A symbol an older plugin lacks is `None`.
            (
                load_sym_opt::<FactorSolveHintedFn>(lib.handle, "fu_gpu_agmg_factor_solve_hinted"),
                load_sym_opt::<HierarchyStatsFn>(lib.handle, "fu_gpu_agmg_hierarchy_stats"),
                load_sym_opt::<DwHierarchyStatsFn>(lib.handle, "fu_gpu_dw_hierarchy_stats"),
                load_sym_opt::<DwSolverStatsFn>(lib.handle, "fu_gpu_dw_solver_stats"),
                load_sym_opt::<DwEnclosureStatsFn>(lib.handle, "fu_gpu_dw_enclosure_stats"),
                load_sym_opt::<SetWarmScaleFn>(lib.handle, "fu_gpu_agmg_set_warm_scale"),
                load_sym_opt::<DwReadCnStateFn>(lib.handle, "fu_gpu_dw_read_cn_state"),
                load_sym_opt::<DwSetCnStateFn>(lib.handle, "fu_gpu_dw_set_cn_state"),
                load_sym_opt::<DwReadCnRatesFn>(lib.handle, "fu_gpu_dw_read_cn_rates"),
                load_sym_opt::<DwReadOuterStageFn>(lib.handle, "fu_gpu_dw_read_outer_stage"),
                load_sym_opt::<DwKeepStartFn>(lib.handle, "fu_gpu_dw_keep_start").zip(
                    load_sym_opt::<DwUndoStepFn>(lib.handle, "fu_gpu_dw_undo_step"),
                ),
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
        // SAFETY: signature matches `fu_gpu_dw_set_active_seeds` in the header.
        let fn_dw_set_active_seeds =
            unsafe { load_sym_opt::<DwSetActiveSeedsFn>(lib.handle, "fu_gpu_dw_set_active_seeds") };
        // SAFETY: signature matches `fu_gpu_dw_set_empty_grid_rule` in the header.
        let fn_dw_set_empty_grid_rule = unsafe {
            load_sym_opt::<DwSetEmptyGridRuleFn>(lib.handle, "fu_gpu_dw_set_empty_grid_rule")
        };
        // SAFETY: signature matches `fu_gpu_dw_set_dry_step_skip` in the header.
        let fn_dw_set_dry_step_skip = unsafe {
            load_sym_opt::<DwSetDryStepSkipFn>(lib.handle, "fu_gpu_dw_set_dry_step_skip")
        };
        // SAFETY: signatures match the volume-audit exports in the header.
        let dw_volume_audit_syms = unsafe {
            load_sym_opt::<DwSetVolumeAuditFn>(lib.handle, "fu_gpu_dw_set_volume_audit")
                .zip(load_sym_opt::<DwReadVolumeAuditFn>(
                    lib.handle,
                    "fu_gpu_dw_read_volume_audit",
                ))
                .map(|(fn_set, fn_read)| DwVolumeAuditSymbols { fn_set, fn_read })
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

        // SAFETY: signatures match the same-mesh structure exports in the header.
        let dw_structure_syms = unsafe {
            match (
                load_sym_opt::<DwSetSectionsFn>(lib.handle, "fu_gpu_dw_set_sections"),
                load_sym_opt::<DwStepLinkedFn>(lib.handle, "fu_gpu_dw_step_linked"),
                load_sym_opt::<DwSetFaceAreasFn>(lib.handle, "fu_gpu_dw_set_face_areas"),
            ) {
                (Some(fn_set_sections), Some(fn_step_linked), Some(fn_set_face_areas)) => {
                    Some(DwStructureSymbols {
                        fn_set_sections,
                        fn_step_linked,
                        fn_set_face_areas,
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
                    fn_create_split: load_sym_opt(lib.handle, "fu_gpu_swe_create_split"),
                    fn_ir_stats: load_sym_opt(lib.handle, "fu_gpu_swe_ir_stats"),
                    snapshot: match (
                        load_sym_opt::<SweExportFn>(lib.handle, "fu_gpu_swe_export_state"),
                        load_sym_opt::<SweImportFn>(lib.handle, "fu_gpu_swe_import_state"),
                        load_sym_opt::<SweFreeFn>(lib.handle, "fu_gpu_swe_destroy_state"),
                    ) {
                        (Some(export), Some(import), Some(free)) => Some((export, import, free)),
                        _ => None,
                    },
                    fn_create,
                    fn_step,
                    fn_read_state,
                    fn_theta: load_sym_opt::<SweThetaFn>(lib.handle, "fu_gpu_swe_set_theta"),
                    fn_undo: load_sym_opt::<SweUndoFn>(lib.handle, "fu_gpu_swe_keep_start")
                        .zip(load_sym_opt::<SweUndoFn>(
                            lib.handle,
                            "fu_gpu_swe_undo_step",
                        ))
                        .map(|(keep, undo)| [keep, undo]),
                    fn_momentum: load_sym_opt::<SweMomentumFn>(
                        lib.handle,
                        "fu_gpu_swe_set_momentum",
                    ),
                    fn_read_sections: load_sym_opt::<SweReadSectionsFn>(
                        lib.handle,
                        "fu_gpu_swe_read_sections",
                    ),
                    fn_set_cut_faces: load_sym_opt::<SweSetCutFacesFn>(
                        lib.handle,
                        "fu_gpu_swe_set_cut_faces",
                    ),
                    fn_set_carry,
                    fn_destroy,
                    fn_last_error,
                }),
                _ => None,
            }
        };

        // SAFETY: signatures match `gpu_io_stream.h`.
        let ring_syms = unsafe {
            match (
                // Older plugins allowed duplicate waits and concurrent DMA into a borrowed row.
                // The device query was introduced with exclusive ticket ownership.
                load_sym_opt::<unsafe extern "C" fn(*const RawIoRing) -> i32>(
                    lib.handle,
                    "gpu_io_ring_device",
                ),
                load_sym_opt::<RingWaitFn>(lib.handle, "gpu_io_ring_wait"),
                load_sym_opt::<RingReleaseFn>(lib.handle, "gpu_io_ring_release"),
                load_sym_opt::<RingStatsFn>(lib.handle, "gpu_io_ring_stats"),
                load_sym_opt::<RingDestroyFn>(lib.handle, "gpu_io_ring_destroy"),
                load_sym_opt::<IoLastErrorFn>(lib.handle, "gpu_io_last_error"),
            ) {
                (
                    Some(_),
                    Some(fn_wait),
                    Some(fn_release),
                    Some(fn_stats),
                    Some(fn_destroy),
                    Some(fn_last_error),
                ) => Some(IoRingSymbols {
                    fn_wait,
                    fn_release,
                    fn_stats,
                    fn_destroy,
                    fn_last_error,
                }),
                _ => None,
            }
        };
        // SAFETY: signatures match the ring and snapshot exports in the header.
        let dw_io_syms = unsafe {
            match (
                ring_syms,
                load_sym_opt::<DwIoRingFn>(lib.handle, "fu_gpu_dw_io_ring"),
                load_sym_opt::<DwSnapshotFn>(lib.handle, "fu_gpu_dw_snapshot"),
            ) {
                (Some(ring), Some(fn_ring), Some(fn_snapshot)) => Some(DwIoSymbols {
                    ring,
                    fn_ring,
                    fn_snapshot,
                }),
                _ => None,
            }
        };
        // SAFETY: signatures match the exports `fu_gpu_swe_set_watch` to `fu_gpu_swe_snapshot`.
        let swe_io_syms = unsafe {
            match (
                ring_syms,
                load_sym_opt::<SweSetWatchFn>(lib.handle, "fu_gpu_swe_set_watch"),
                load_sym_opt::<SweReadWatchFn>(lib.handle, "fu_gpu_swe_read_watch"),
                load_sym_opt::<SweEnvelopeFn>(lib.handle, "fu_gpu_swe_envelope_start"),
                load_sym_opt::<SweEnvelopeUpdateFn>(lib.handle, "fu_gpu_swe_envelope_update"),
                load_sym_opt::<SweEnvelopeFn>(lib.handle, "fu_gpu_swe_envelope_read"),
                load_sym_opt::<SweIoRingFn>(lib.handle, "fu_gpu_swe_io_ring"),
                load_sym_opt::<SweSnapshotFn>(lib.handle, "fu_gpu_swe_snapshot"),
            ) {
                (
                    Some(ring),
                    Some(fn_set_watch),
                    Some(fn_read_watch),
                    Some(fn_envelope_start),
                    Some(fn_envelope_update),
                    Some(fn_envelope_read),
                    Some(fn_ring),
                    Some(fn_snapshot),
                ) => Some(SweIoSymbols {
                    reference_watch: load_sym_opt::<SweSetWatchFn>(
                        lib.handle,
                        "fu_gpu_swe_set_reference_watch",
                    )
                    .zip(load_sym_opt::<SweReadWatchFn>(
                        lib.handle,
                        "fu_gpu_swe_read_reference_watch",
                    )),
                    ring,
                    fn_set_watch,
                    fn_read_watch,
                    clear_watch: load_sym_opt::<SweClearWatchFn>(
                        lib.handle,
                        "fu_gpu_swe_clear_watch",
                    ),
                    line_watch: load_sym_opt::<SweSetWatchFn>(
                        lib.handle,
                        "fu_gpu_swe_set_line_watch",
                    )
                    .zip(load_sym_opt::<SweReadLineWatchFn>(
                        lib.handle,
                        "fu_gpu_swe_read_line_watch",
                    )),
                    fn_envelope_start,
                    fn_envelope_update,
                    fn_envelope_read,
                    fn_ring,
                    fn_snapshot,
                }),
                _ => None,
            }
        };

        Ok(Self {
            fn_dw_set_shared_sessions,
            fn_dw_shared_peak,
            dw_device_syms,
            // SAFETY: the optional refresh counters have the same signature as the enclosure counters.
            fn_dw_refresh_stats: unsafe { load_sym_opt(lib.handle, "fu_gpu_dw_refresh_stats") },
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
            fn_dw_set_cn_state,
            fn_dw_read_cn_rates,
            fn_dw_read_outer_stage,
            fn_dw_undo,
            fn_dw_hierarchy_stats,
            fn_dw_solver_stats,
            fn_dw_enclosure_stats,
            dw_region_syms,
            ens_syms,
            dw_envelope_syms,
            dw_velocity_envelope_syms,
            fn_dw_set_dry_step_skip,
            fn_dw_set_empty_grid_rule,
            fn_dw_set_active_seeds,
            dw_volume_audit_syms,
            dw_connection_syms,
            dw_structure_syms,
            swe_syms,
            swe_io_syms,
            dw_io_syms,
        })
    }

    /// Whether the loaded shared library exports device curve-number state seeding.
    pub fn has_cn_set_state(&self) -> bool {
        self.fn_dw_set_cn_state.is_some()
    }

    /// Whether the loaded shared library exports device curve-number rate readback.
    pub fn has_cn_rates(&self) -> bool {
        self.fn_dw_read_cn_rates.is_some()
    }

    /// Whether the loaded shared library exports outer-iteration reference stage readback.
    pub fn has_outer_stage(&self) -> bool {
        self.fn_dw_read_outer_stage.is_some()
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

    pub(crate) fn has_ir_stats(&self) -> bool {
        self.swe_syms.is_some_and(|s| s.fn_ir_stats.is_some())
    }

    pub(crate) fn has_refresh_stats(&self) -> bool {
        self.fn_dw_refresh_stats.is_some()
    }

    pub(crate) fn has_split_tables(&self) -> bool {
        self.swe_syms.is_some_and(|s| s.fn_create_split.is_some())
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
        // SAFETY: the original descriptor always supplies four columns.
        unsafe { self.create_swe_tables(mesh, cfg, None) }
    }

    /// # Safety
    /// As for create_swe. With tab_n, face_tab must have three floats per row and
    /// tab_n must have one. All buffers must remain live through the call.
    pub(crate) unsafe fn create_swe_tables(
        &'static self,
        mesh: &CudaSweMeshDesc,
        cfg: &CudaSweConfig,
        tab_n: Option<&[f32]>,
    ) -> Result<GpuSweHandle, (FfiStatus, String)> {
        let Some(syms) = self.swe_syms else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_swe_*".into(),
            ));
        };
        if let Some(set_shared) = self.fn_dw_set_shared_sessions {
            // SAFETY: the export takes a plain flag.
            unsafe { set_shared(i32::from(concurrent_sessions())) };
        }
        let mut raw: *mut FuGpuSweHandle = std::ptr::null_mut();
        // SAFETY: caller guarantees `mesh` pointers are valid for the duration of this FFI call.
        let rc = unsafe {
            if let Some(n) = tab_n {
                let create = syms
                    .fn_create_split
                    .ok_or_else(|| (FfiStatus::AbiMismatch, "no split SWE tables".into()))?;
                create(mesh, cfg, n.as_ptr(), &mut raw)
            } else {
                (syms.fn_create)(mesh, cfg, &mut raw)
            }
        };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok && !raw.is_null() {
            Ok(GpuSweHandle {
                lib: self,
                syms,
                raw,
                num_cells: mesh_len(mesh.num_cells),
                num_faces: mesh_len(mesh.num_faces),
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
            Ok(GpuHandle {
                lib: self,
                raw,
                pattern: None,
            })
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
                num_cells: mesh_len(mesh.num_cells),
                num_faces: mesh_len(mesh.num_faces),
                region_faces: 0,
                watch: (0, 0),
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
    /// The mesh the plugin copied at creation: what its cell and face outputs hold.
    num_cells: usize,
    num_faces: usize,
    /// Faces registered by [`Self::set_region_faces`].
    region_faces: usize,
    /// Cells and faces registered by [`Self::set_watch`].
    watch: (usize, usize),
}

// SAFETY: A `FuGpuDwHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuDwHandle {}

impl GpuDwHandle {
    pub(crate) fn refresh_stats(&self) -> Option<[u64; 3]> {
        let f = self.lib.fn_dw_refresh_stats?;
        let mut counts = [0; 3];
        let [a, b, c] = &mut counts;
        // SAFETY: the live session writes three independent u64 counters.
        let rc = unsafe { f(self.raw, a, b, c) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(counts)
    }

    /// Whether the plugin has the asynchronous output rows.
    pub fn has_io(&self) -> bool {
        self.lib.dw_io_syms.is_some()
    }

    fn io_syms(&self) -> Result<DwIoSymbols, (FfiStatus, String)> {
        self.lib.dw_io_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the DW output-row entry points".into(),
            )
        })
    }

    fn io_check(&self, rc: i32) -> Result<(), (FfiStatus, String)> {
        match FfiStatus::from_code(rc) {
            FfiStatus::Ok => Ok(()),
            status => Err((status, self.lib.dw_last_error(self.raw))),
        }
    }

    /// A ring for this engine's snapshots.
    pub fn io_ring(&mut self) -> Result<IoRing, (FfiStatus, String)> {
        let syms = self.io_syms()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: a live handle and a writable output.
        let rc = unsafe { (syms.fn_ring)(self.raw, &mut raw) };
        self.io_check(rc)?;
        // SAFETY: the ring was just made by this plugin and nothing else holds it.
        unsafe { IoRing::from_raw(raw, syms.ring) }
            .ok_or_else(|| (FfiStatus::Unknown, "the plugin made no output ring".into()))
    }

    /// Queue a copy of the last accepted step into `ring`; returns the row's ticket.
    pub fn snapshot(&mut self, ring: &IoRing) -> Result<u64, (FfiStatus, String)> {
        let syms = self.io_syms()?;
        let mut ticket = 0;
        // SAFETY: both handles are live; the plugin checks the sizes against the ring.
        let rc = unsafe { (syms.fn_snapshot)(self.raw, ring.as_ptr(), &mut ticket) };
        self.io_check(rc).map(|()| ticket)
    }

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

    /// Whether the plugin exports the same-mesh structure entry points.
    pub fn has_structures(&self) -> bool {
        self.lib.dw_structure_syms.is_some()
    }

    fn structure_syms(&self) -> Result<DwStructureSymbols, (FfiStatus, String)> {
        self.lib.dw_structure_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the same-mesh structure entry points".into(),
            )
        })
    }

    /// [`Self::step_kind`] with structure flows: `evaluate` gives them at the start of the step
    /// and entering every later outer iteration; it writes at most `capacity`.
    ///
    /// # Safety
    /// As for [`Self::step`]; `watched` is the number of cells registered with
    /// [`Self::set_watch`].
    pub(crate) unsafe fn step_linked(
        &mut self,
        input: &CudaDwStepInput,
        gridded: bool,
        watched: usize,
        capacity: usize,
        evaluate: &mut DwLinkEvaluation<'_>,
    ) -> Result<CudaDwStepOutput, (FfiStatus, String)> {
        let syms = self.structure_syms()?;
        let too_many = || {
            (
                FfiStatus::InvalidArg,
                "structure flows exceed i32".to_owned(),
            )
        };
        let c_capacity = i32::try_from(capacity).map_err(|_| too_many())?;
        let mut call = LinkCall {
            evaluate,
            watched,
            capacity,
            flows: Vec::with_capacity(capacity),
            error: None,
        };
        let links = FuGpuDwLinks {
            evaluate: link_trampoline,
            user: std::ptr::from_mut(&mut call).cast(),
            capacity: c_capacity,
            gridded: i32::from(gridded),
        };
        let mut out = CudaDwStepOutput::default();
        // SAFETY: caller guarantees the `input` pointers; `call` outlives the step, which calls
        // back on this thread only.
        let rc = unsafe { (syms.fn_step_linked)(self.raw, input, &mut out, &links) };
        let status = FfiStatus::from_code(rc);
        match call.error {
            None if status == FfiStatus::Ok => Ok(out),
            None => Err((status, self.lib.dw_last_error(self.raw))),
            Some(error) => Err((status, error)),
        }
    }

    /// Replace the listed faces' sections and lower the listed beds for the steps from here on.
    /// The caller session checks the lengths; the plugin checks the indices.
    pub(crate) fn set_sections(
        &mut self,
        sections: &DwSections,
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.structure_syms()?;
        let column = |k: usize| sections.rows.iter().map(|row| row[k]).collect::<Vec<f32>>();
        let [elevation, area, perimeter, manning_n] = [0, 1, 2, 3].map(column);
        let offsets: Vec<u32> = std::iter::once(0)
            .chain(sections.row_ends.iter().copied())
            .collect();
        let cells: Vec<i32> = sections.cells.iter().map(|c| c.0).collect();
        let beds: Vec<f32> = sections.cells.iter().map(|c| c.1).collect();
        let drops: Vec<f64> = sections.cells.iter().map(|c| c.2).collect();
        let count = |len: usize| {
            i32::try_from(len)
                .map_err(|_| (FfiStatus::InvalidArg, "section list exceeds i32".into()))
        };
        let c = FuGpuDwSections {
            num_faces: count(sections.faces.len())?,
            num_rows: count(sections.rows.len())?,
            num_cells: count(cells.len())?,
            _pad: 0,
            faces: sections.faces.as_ptr(),
            kinds: sections.kinds.as_ptr(),
            row_offsets: offsets.as_ptr(),
            elevation: elevation.as_ptr(),
            area: area.as_ptr(),
            perimeter: perimeter.as_ptr(),
            manning_n: manning_n.as_ptr(),
            cells: cells.as_ptr(),
            beds: beds.as_ptr(),
            drops: drops.as_ptr(),
        };
        // SAFETY: every pointer names a live array of the length given with it.
        let rc = unsafe { (syms.fn_set_sections)(self.raw, &c) };
        self.check(rc)
    }

    /// Set the flow area the last step's velocity is reported over at each listed face.
    pub(crate) fn set_face_areas(
        &mut self,
        faces: &[i32],
        areas: &[f64],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.structure_syms()?;
        let count = i32::try_from(faces.len().min(areas.len()))
            .map_err(|_| (FfiStatus::InvalidArg, "face list exceeds i32".to_owned()))?;
        // SAFETY: both arrays hold at least `count` values.
        let rc =
            unsafe { (syms.fn_set_face_areas)(self.raw, count, faces.as_ptr(), areas.as_ptr()) };
        self.check(rc)
    }

    /// Read back current stage and/or discharge arrays from VRAM into host slices.
    pub fn read_state(
        &mut self,
        out_stage: Option<&mut [f64]>,
        out_discharge: Option<&mut [f64]>,
    ) -> Result<(), (FfiStatus, String)> {
        exact_len_opt("stage", &out_stage, self.num_cells)?;
        exact_len_opt("discharge", &out_discharge, self.num_faces)?;
        let stage_ptr = out_ptr(out_stage);
        let q_ptr = out_ptr(out_discharge);
        // SAFETY: each pointer is NULL or a writable buffer of the mesh length checked above.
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

    /// Outcomes of the enclosure check, when the plugin exports `fu_gpu_dw_enclosure_stats`.
    pub fn enclosure_stats(&self) -> Option<CudaEnclosureStats> {
        let f = self.lib.fn_dw_enclosure_stats?;
        let mut out = CudaEnclosureStats::default();
        // SAFETY: the three pointers are valid for writes; the handle is live.
        let rc = unsafe {
            f(
                self.raw,
                &mut out.shown,
                &mut out.not_shown,
                &mut out.extra_iters,
            )
        };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(out)
    }

    /// Whether the plugin exports device curve-number state readback.
    pub fn has_cn_state(&self) -> bool {
        self.lib.fn_dw_read_cn_state.is_some()
    }

    /// Whether the plugin exports device curve-number state seeding.
    pub fn has_cn_set_state(&self) -> bool {
        self.lib.fn_dw_set_cn_state.is_some()
    }

    /// Whether the plugin exports device curve-number rate readback.
    pub fn has_cn_rates(&self) -> bool {
        self.lib.fn_dw_read_cn_rates.is_some()
    }

    /// Whether the plugin exports outer-iteration reference stage readback.
    pub fn has_outer_stage(&self) -> bool {
        self.lib.fn_dw_read_outer_stage.is_some()
    }

    /// Whether the plugin can take a step back (`fu_gpu_dw_undo_step`).
    pub fn can_undo(&self) -> bool {
        self.lib.fn_dw_undo.is_some()
    }

    /// Keep what every later step changes, so that [`Self::undo_step`] can put it back.
    pub fn keep_start(&mut self) -> Result<(), (FfiStatus, String)> {
        // SAFETY: `raw` is the live session of this wrapper.
        self.undo_call(|raw, (keep, _)| unsafe { keep(raw, 1) })
    }

    /// Take the session back to the start of its last step.
    pub fn undo_step(&mut self) -> Result<(), (FfiStatus, String)> {
        // SAFETY: `raw` is the live session of this wrapper.
        self.undo_call(|raw, (_, undo)| unsafe { undo(raw) })
    }

    fn undo_call(
        &mut self,
        call: impl FnOnce(*mut FuGpuDwHandle, (DwKeepStartFn, DwUndoStepFn)) -> i32,
    ) -> Result<(), (FfiStatus, String)> {
        let Some(functions) = self.lib.fn_dw_undo else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_undo_step".into(),
            ));
        };
        match FfiStatus::from_code(call(self.raw, functions)) {
            FfiStatus::Ok => Ok(()),
            status => Err((status, self.lib.dw_last_error(self.raw))),
        }
    }

    /// Read back the cell stages at the start of the last accepted outer iteration.
    pub fn read_outer_stage(&mut self, out_stage: &mut [f64]) -> Result<(), (FfiStatus, String)> {
        exact_len("outer stage", out_stage.len(), self.num_cells)?;
        let Some(f) = self.lib.fn_dw_read_outer_stage else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_read_outer_stage".into(),
            ));
        };
        // SAFETY: `out_stage` has length `num_cells` (checked above).
        let rc = unsafe { f(self.raw, out_stage.as_mut_ptr()) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Seed device curve-number state from host slices (any may be empty to skip).
    #[allow(clippy::too_many_arguments)]
    pub fn set_cn_state(
        &mut self,
        rainfall: &[f64],
        infiltrated: &[f64],
        excess: &[f64],
        dry_seconds: &[f64],
        excess_total: &[f64],
        rate: &[f64],
        excess_rate: &[f64],
    ) -> Result<(), (FfiStatus, String)> {
        for (name, values) in [
            ("rainfall", rainfall),
            ("infiltrated", infiltrated),
            ("excess", excess),
            ("dry seconds", dry_seconds),
            ("excess total", excess_total),
            ("rate", rate),
            ("excess rate", excess_rate),
        ] {
            if !values.is_empty() {
                exact_len(name, values.len(), self.num_cells)?;
            }
        }
        let Some(f) = self.lib.fn_dw_set_cn_state else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_set_cn_state".into(),
            ));
        };
        fn ptr(s: &[f64]) -> *const f64 {
            if s.is_empty() {
                std::ptr::null()
            } else {
                s.as_ptr()
            }
        }
        // SAFETY: non-empty slices are valid readable buffers of num_cells length (checked above).
        let rc = unsafe {
            f(
                self.raw,
                ptr(rainfall),
                ptr(infiltrated),
                ptr(excess),
                ptr(dry_seconds),
                ptr(excess_total),
                ptr(rate),
                ptr(excess_rate),
            )
        };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Read back last-step device curve-number infiltration and excess rates (ft/s).
    pub fn read_cn_rates(
        &mut self,
        rate: &mut [f64],
        excess_rate: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        if !rate.is_empty() {
            exact_len("rate", rate.len(), self.num_cells)?;
        }
        if !excess_rate.is_empty() {
            exact_len("excess rate", excess_rate.len(), self.num_cells)?;
        }
        let Some(f) = self.lib.fn_dw_read_cn_rates else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_read_cn_rates".into(),
            ));
        };
        fn ptr(s: &mut [f64]) -> *mut f64 {
            if s.is_empty() {
                std::ptr::null_mut()
            } else {
                s.as_mut_ptr()
            }
        }
        // SAFETY: non-empty slices are valid writable buffers of num_cells length (checked above).
        let rc = unsafe { f(self.raw, ptr(rate), ptr(excess_rate)) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            Ok(())
        } else {
            Err((status, self.lib.dw_last_error(self.raw)))
        }
    }

    /// Read back device curve-number state into host slices (any may be empty to skip).
    pub fn read_cn_state(
        &mut self,
        rainfall: Option<&mut [f64]>,
        infiltrated: Option<&mut [f64]>,
        excess: Option<&mut [f64]>,
        dry_seconds: Option<&mut [f64]>,
        excess_total: Option<&mut [f64]>,
    ) -> Result<(), (FfiStatus, String)> {
        for (what, out) in [
            ("rainfall", &rainfall),
            ("infiltrated", &infiltrated),
            ("excess", &excess),
            ("dry_seconds", &dry_seconds),
            ("excess_total", &excess_total),
        ] {
            exact_len_opt(what, out, self.num_cells)?;
        }
        let Some(f) = self.lib.fn_dw_read_cn_state else {
            return Err((
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export fu_gpu_dw_read_cn_state".into(),
            ));
        };
        // SAFETY: each pointer is NULL or a writable buffer of `num_cells` values (checked above).
        let rc = unsafe {
            f(
                self.raw,
                out_ptr(rainfall),
                out_ptr(infiltrated),
                out_ptr(excess),
                out_ptr(dry_seconds),
                out_ptr(excess_total),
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

    pub(crate) fn set_bridges(
        &mut self,
        drag: impl Iterator<Item = (usize, f64)>,
    ) -> Result<(), (FfiStatus, String)> {
        let set = self.syms.fn_bridges.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_dw_set_bridges".into(),
            )
        })?;
        let invalid = || {
            (
                FfiStatus::InvalidArg,
                "DW bridge face index or count exceeds i32".into(),
            )
        };
        let mut entries = Vec::new();
        for (face, factor) in drag {
            entries.push(DwBridge {
                face: i32::try_from(face).map_err(|_| invalid())?,
                reserved: 0,
                factor,
            });
        }
        entries.sort_unstable_by_key(|entry| entry.face);
        let n = i32::try_from(entries.len()).map_err(|_| invalid())?;
        // SAFETY: The plugin copies n repr(C) records and synchronizes before returning.
        let rc = unsafe { set(self.raw, n, entries.as_ptr()) };
        self.check(rc)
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
        self.check(rc)?;
        self.region_faces = faces.len();
        Ok(())
    }

    /// The last step's value of each registered region face.
    pub fn read_region_flows(&mut self, out: &mut [f64]) -> Result<(), (FfiStatus, String)> {
        let syms = self.region_syms()?;
        exact_len("region flows", out.len(), self.region_faces)?;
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
        exact_len("volume stage", out.len(), self.num_cells)?;
        // SAFETY: `out` is a writable buffer of `num_cells` values (checked above).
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
        for (what, len) in [
            ("envelope maximum", maximum.len()),
            ("envelope maximum day", maximum_days.len()),
            ("envelope minimum", minimum.len()),
            ("envelope minimum day", minimum_days.len()),
        ] {
            exact_len(what, len, self.num_cells)?;
        }
        // SAFETY: every slice is a writable buffer of `num_cells` values (checked above).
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
        for (what, len) in [
            ("velocity maximum", maximum.len()),
            ("velocity maximum day", maximum_days.len()),
            ("velocity minimum", minimum.len()),
            ("velocity minimum day", minimum_days.len()),
            ("velocity started", started.len()),
        ] {
            exact_len(what, len, self.num_faces)?;
        }
        // SAFETY: every slice is a writable buffer of `num_faces` values (checked above).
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

    /// Turn the HEC-RAS 6.6 empty-grid rule on or off for later steps; `false` when the plugin has
    /// no such entry point (the rule is then off).
    pub fn set_empty_grid_rule(&mut self, on: bool) -> Result<bool, (FfiStatus, String)> {
        let Some(set) = self.lib.fn_dw_set_empty_grid_rule else {
            return Ok(false);
        };
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { set(self.raw, i32::from(on)) };
        self.check(rc).map(|()| true)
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
        self.check(rc)?;
        self.watch = (cells.len(), faces.len());
        Ok(())
    }

    /// Choose the step-start active grid of later steps from the wet cells, these structure cells
    /// and these boundary-condition cells (once). `false` without the export.
    pub fn set_active_seeds(
        &mut self,
        structures: &[i32],
        boundaries: &[i32],
    ) -> Result<bool, (FfiStatus, String)> {
        let Some(f) = self.lib.fn_dw_set_active_seeds else {
            return Ok(false);
        };
        let count = |cells: &[i32]| {
            i32::try_from(cells.len())
                .map_err(|_| (FfiStatus::InvalidArg, "seed list exceeds i32".to_owned()))
        };
        let [ns, nb] = [count(structures)?, count(boundaries)?];
        // SAFETY: each slice holds its count of indices; the plugin range-checks them.
        let rc = unsafe { f(self.raw, ns, structures.as_ptr(), nb, boundaries.as_ptr()) };
        self.check(rc).map(|()| true)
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

    /// Start the all-cell water balance of the steps from here on. `false` without the exports.
    pub fn start_volume_audit(&mut self) -> Result<bool, (FfiStatus, String)> {
        let Some(syms) = self.lib.dw_volume_audit_syms else {
            return Ok(false);
        };
        // SAFETY: `self.raw` is a live DW handle.
        let rc = unsafe { (syms.fn_set)(self.raw, 1) };
        self.check(rc).map(|()| true)
    }

    /// The balance since [`Self::start_volume_audit`]; `None` without the exports.
    pub fn read_volume_audit(&mut self) -> Result<Option<CudaDwVolumeAudit>, (FfiStatus, String)> {
        let Some(syms) = self.lib.dw_volume_audit_syms else {
            return Ok(None);
        };
        let mut out = CudaDwVolumeAudit::default();
        // SAFETY: `self.raw` is a live DW handle and `out` outlives the call.
        let rc = unsafe { (syms.fn_read)(self.raw, &mut out) };
        self.check(rc).map(|()| Some(out))
    }

    /// Copy the last gathered watch values (slices sized to the registered lists).
    pub fn read_watch(
        &mut self,
        stage: &mut [f64],
        start_stage: &mut [f64],
        discharge: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.connection_syms()?;
        let (cells, faces) = self.watch;
        exact_len("watched stage", stage.len(), cells)?;
        exact_len("watched start stage", start_stage.len(), cells)?;
        exact_len("watched discharge", discharge.len(), faces)?;
        // SAFETY: every slice holds the values of the registered lists (checked above).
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
        exact_len("previous stage", out_stage.len(), self.num_cells)?;
        // SAFETY: `out_stage` is a writable buffer of `num_cells` values (checked above).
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
    /// Cells (with their ghosts) and faces of the mesh the plugin copied at creation.
    num_cells: usize,
    num_faces: usize,
}

// SAFETY: A `FuGpuSweHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuSweHandle {}

/// An immutable, host-owned accepted-step snapshot. The plugin remains loaded for
/// the lifetime of the process, including after the exporting session is dropped.
pub struct GpuSweSnapshot {
    ptr: std::ptr::NonNull<std::ffi::c_void>,
    lib: &'static AgmgLibrary,
    free: SweFreeFn,
}

// SAFETY: owned host data has no thread affinity, and import only reads it.
unsafe impl Send for GpuSweSnapshot {}
// SAFETY: concurrent consumers only read the snapshot and use distinct handles.
unsafe impl Sync for GpuSweSnapshot {}

impl Drop for GpuSweSnapshot {
    fn drop(&mut self) {
        // SAFETY: allocated by this plugin, owned uniquely by this wrapper.
        unsafe { (self.free)(self.ptr.as_ptr()) };
    }
}

impl GpuSweHandle {
    pub(crate) fn ir_stats(&self) -> Option<[u64; 3]> {
        let f = self.syms.fn_ir_stats?;
        let mut counts = [0; 3];
        let [a, b, c] = &mut counts;
        // SAFETY: the live session writes three independent u64 counters.
        let rc = unsafe { f(self.raw, a, b, c) };
        (FfiStatus::from_code(rc) == FfiStatus::Ok).then_some(counts)
    }

    pub(crate) fn has_set_theta(&self) -> bool {
        self.syms.fn_theta.is_some()
    }

    pub(crate) fn set_theta(&mut self, theta: f64) -> Result<(), (FfiStatus, String)> {
        let set = self.syms.fn_theta.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_swe_set_theta".into(),
            )
        })?;
        // SAFETY: the handle is live and exclusively borrowed. Theta is a scalar.
        self.check(unsafe { set(self.raw, theta) })
    }

    pub(crate) fn can_undo(&self) -> bool {
        self.syms.fn_undo.is_some()
    }

    /// Keep what every later step changes, so that [`Self::undo_step`] can take it back.
    pub(crate) fn keep_start(&mut self) -> Result<(), (FfiStatus, String)> {
        self.undo_call(0)
    }

    /// Take the session back to the start of its last step.
    pub(crate) fn undo_step(&mut self) -> Result<(), (FfiStatus, String)> {
        self.undo_call(1)
    }

    fn undo_call(&mut self, which: usize) -> Result<(), (FfiStatus, String)> {
        let functions = self.syms.fn_undo.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_swe_undo_step".into(),
            )
        })?;
        // SAFETY: the handle is live and exclusively borrowed.
        self.check(unsafe { functions[which](self.raw) })
    }

    pub(crate) fn export_state(&mut self) -> Result<Option<GpuSweSnapshot>, String> {
        let (export, _, free) = self
            .syms
            .snapshot
            .ok_or("CUDA plugin lacks SWE snapshots")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: a live handle and writable out pointer, retained only on success.
        let rc = unsafe { export(self.raw, &mut raw) };
        // A history-dependent state cannot be shared. It is still valid for
        // the session that stepped it. CUDA and allocation errors stay fatal.
        if FfiStatus::from_code(rc) == FfiStatus::OutOfOrder {
            return Ok(None);
        }
        self.check(rc).map_err(|(_, e)| e)?;
        Ok(Some(GpuSweSnapshot {
            ptr: std::ptr::NonNull::new(raw).ok_or("missing SWE snapshot")?,
            lib: self.lib,
            free,
        }))
    }

    pub(crate) fn import_state(&mut self, state: &GpuSweSnapshot) -> Result<(), String> {
        if !std::ptr::eq(self.lib, state.lib) {
            return Err("SWE snapshot belongs to another plugin".into());
        }
        let (_, import, _) = self
            .syms
            .snapshot
            .ok_or("CUDA plugin lacks SWE snapshots")?;
        // SAFETY: both objects belong to the same loaded plugin, and remain live through import.
        let rc = unsafe { import(self.raw, state.ptr.as_ptr()) };
        self.check(rc).map_err(|(_, e)| e)
    }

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
    /// NULL or point to one value per physical cell, both valid for the duration of the call.
    pub unsafe fn step(
        &mut self,
        input: &CudaSweStepInput,
        normal_stage: &mut [f64],
    ) -> Result<CudaSweStepOutput, (FfiStatus, String)> {
        exact_len(
            "normal stage",
            normal_stage.len(),
            mesh_len(input.num_boundary),
        )?;
        let mut out = CudaSweStepOutput::default();
        let stage_ptr = if normal_stage.is_empty() {
            std::ptr::null_mut()
        } else {
            normal_stage.as_mut_ptr()
        };
        // SAFETY: caller guarantees the input pointers; the output length is checked above.
        let rc = unsafe { (self.syms.fn_step)(self.raw, input, &mut out, stage_ptr) };
        self.check(rc).map(|()| out)
    }

    /// Read back the accepted stage (cells), normal and carried velocity (faces) and the stage the
    /// accepted sweep started from (cells), of those that are asked for.
    pub fn read_state(
        &mut self,
        stage: Option<&mut [f64]>,
        normal_velocity: Option<&mut [f64]>,
        carry_velocity: Option<&mut [f64]>,
        reference_stage: Option<&mut [f64]>,
    ) -> Result<(), (FfiStatus, String)> {
        exact_len_opt("stage", &stage, self.num_cells)?;
        exact_len_opt("normal velocity", &normal_velocity, self.num_faces)?;
        exact_len_opt("carry velocity", &carry_velocity, self.num_faces)?;
        exact_len_opt("reference stage", &reference_stage, self.num_cells)?;
        // SAFETY: each pointer is NULL or a writable buffer of the mesh length checked above.
        let rc = unsafe {
            (self.syms.fn_read_state)(
                self.raw,
                out_ptr(stage),
                out_ptr(normal_velocity),
                out_ptr(carry_velocity),
                out_ptr(reference_stage),
            )
        };
        self.check(rc)
    }

    pub(crate) fn set_momentum(
        &mut self,
        rotation: [f64; 2],
        wind: [f64; 2],
        floor_flow: bool,
        factors: &[f64],
        track_friction: bool,
    ) -> Result<(), (FfiStatus, String)> {
        let set = self.syms.fn_momentum.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_swe_set_momentum".into(),
            )
        })?;
        let count = i32::try_from(factors.len())
            .map_err(|_| (FfiStatus::InvalidArg, "face count exceeds i32".into()))?;
        // SAFETY: count is the length of the immutable factors slice. The plugin
        // reads it only for nonzero count and completes the copy before returning.
        let rc = unsafe {
            set(
                self.raw,
                rotation[0],
                rotation[1],
                wind[0],
                wind[1],
                i32::from(floor_flow),
                count,
                factors.as_ptr(),
                i32::from(track_friction),
            )
        };
        self.check(rc)
    }

    pub(crate) fn has_sections(&self) -> bool {
        self.syms.fn_read_sections.is_some()
    }

    pub(crate) fn has_cut_faces(&self) -> bool {
        self.syms.fn_set_cut_faces.is_some()
    }

    /// Replace the crest tables of `faces` (breach cut faces, in order): `row_ends[k]`
    /// ends face `faces[k]`'s rows in the flat `rows` (4 floats per row).
    pub fn set_cut_faces(
        &mut self,
        faces: &[i32],
        row_ends: &[i32],
        rows: &[f32],
    ) -> Result<(), (FfiStatus, String)> {
        let set = self.syms.fn_set_cut_faces.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_swe_set_cut_faces".into(),
            )
        })?;
        exact_len("cut row ends", row_ends.len(), faces.len())?;
        let mut previous = 0;
        for (&face, &end) in faces.iter().zip(row_ends) {
            if face < 0 || face as usize >= self.num_faces || end <= previous {
                return Err(invalid("invalid cut face or non-increasing row end"));
            }
            previous = end;
        }
        let floats = (previous as usize)
            .checked_mul(4)
            .ok_or_else(|| invalid("cut table size overflow"))?;
        exact_len("cut table", rows.len(), floats)?;
        let count = i32::try_from(faces.len())
            .map_err(|_| (FfiStatus::InvalidArg, "cut face count exceeds i32".into()))?;
        // SAFETY: the slices hold `count` faces/ends and the rows they name; the
        // plugin range-checks them.
        let rc = unsafe {
            set(
                self.raw,
                count,
                faces.as_ptr(),
                row_ends.as_ptr(),
                rows.as_ptr(),
            )
        };
        self.check(rc)
    }

    /// Whether the plugin has the step watch, the device envelopes and the asynchronous rows.
    pub fn has_io(&self) -> bool {
        self.lib.swe_io_syms.is_some()
    }

    fn io_syms(&self) -> Result<SweIoSymbols, (FfiStatus, String)> {
        self.lib.swe_io_syms.ok_or_else(|| {
            (
                FfiStatus::NoDevice,
                "loaded CUDA plugin does not export the SWE output-stream entry points".into(),
            )
        })
    }

    pub(crate) fn has_line_watch(&self) -> bool {
        self.lib
            .swe_io_syms
            .is_some_and(|io| io.line_watch.is_some())
    }

    fn line_watch(&self) -> Result<(SweSetWatchFn, SweReadLineWatchFn), (FfiStatus, String)> {
        self.io_syms()?.line_watch.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks the SWE reference-line watch".into(),
            )
        })
    }

    pub(crate) fn read_line_watch(
        &mut self,
        reference: &mut [f64],
        areas: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        let (_, read) = self.line_watch()?;
        let nc = watch_count(reference.len())?;
        let nf = watch_count(areas.len())?;
        // SAFETY: the slices hold the supplied lengths. The plugin also checks
        // both lengths against the original registration before writing.
        let rc = unsafe { read(self.raw, nc, reference.as_mut_ptr(), nf, areas.as_mut_ptr()) };
        self.check(rc)
    }

    pub(crate) fn has_reference_watch(&self) -> bool {
        self.lib
            .swe_io_syms
            .is_some_and(|s| s.reference_watch.is_some())
    }

    pub fn set_watch(&mut self, cells: &[i32], faces: &[i32]) -> Result<(), (FfiStatus, String)> {
        self.register_watch(cells, faces, SweWatchMode::Basic)
    }

    pub(crate) fn clear_watch(&mut self) -> Result<(), (FfiStatus, String)> {
        let Some(clear) = self.io_syms()?.clear_watch else {
            // Older plugins retain their buffers until session destruction.
            return Ok(());
        };
        // SAFETY: the session owns this live handle and no watch read is in progress.
        let rc = unsafe { clear(self.raw) };
        self.check(rc)
    }

    pub(crate) fn register_watch(
        &mut self,
        cells: &[i32],
        faces: &[i32],
        mode: SweWatchMode,
    ) -> Result<(), (FfiStatus, String)> {
        let set = match mode {
            SweWatchMode::Basic => self.io_syms()?.fn_set_watch,
            SweWatchMode::Lines => self.line_watch()?.0,
            SweWatchMode::Points => {
                self.io_syms()?
                    .reference_watch
                    .ok_or_else(|| invalid("no SWE reference watch"))?
                    .0
            }
        };
        let (cell_count, face_count) = (watch_count(cells.len())?, watch_count(faces.len())?);
        // SAFETY: the slices hold the counts given; the plugin range-checks their values.
        let rc = unsafe {
            set(
                self.raw,
                cell_count,
                cells.as_ptr(),
                face_count,
                faces.as_ptr(),
            )
        };
        self.check(rc)
    }

    pub(crate) fn read_sections(
        &mut self,
        sections: &mut [f64],
        friction: Option<&mut [[f64; 3]]>,
    ) -> Result<(), (FfiStatus, String)> {
        let read = self.syms.fn_read_sections.ok_or_else(|| {
            (
                FfiStatus::AbiMismatch,
                "plugin lacks fu_gpu_swe_read_sections".into(),
            )
        })?;
        let count = i32::try_from(sections.len())
            .map_err(|_| (FfiStatus::InvalidArg, "face count exceeds i32".into()))?;
        let ptr = match friction {
            None => std::ptr::null_mut(),
            Some(values) if values.len() == sections.len() => values.as_mut_ptr().cast::<f64>(),
            Some(_) => return Err((FfiStatus::InvalidArg, "wrong friction output length".into())),
        };
        // SAFETY: both mutable slices have count entries. Each friction entry
        // holds three consecutive doubles. The call synchronizes the copies.
        let rc = unsafe { read(self.raw, count, sections.as_mut_ptr(), ptr) };
        self.check(rc)
    }

    /// The watched values of the last step.
    ///
    /// # Safety
    /// `stage` and `velocity` hold one value per cell and face named in [`Self::set_watch`].
    pub(crate) unsafe fn read_watch(
        &mut self,
        stage: &mut [f64],
        velocity: &mut [f64],
        correction: &mut [f64; 2],
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.io_syms()?;
        // SAFETY: the caller guarantees the lengths.
        let rc = unsafe {
            (syms.fn_read_watch)(
                self.raw,
                stage.as_mut_ptr(),
                velocity.as_mut_ptr(),
                correction.as_mut_ptr(),
            )
        };
        self.check(rc)
    }

    /// # Safety
    /// The arrays must hold the registered cell count, face count and face count.
    pub(crate) unsafe fn read_reference_watch(
        &mut self,
        reference: &mut [f64],
        carry: &mut [f64],
        area: &mut [f64],
    ) -> Result<(), (FfiStatus, String)> {
        let read = self
            .io_syms()?
            .reference_watch
            .ok_or_else(|| invalid("no SWE reference watch"))?
            .1;
        // SAFETY: the caller supplies the registered lengths.
        self.check(unsafe {
            read(
                self.raw,
                reference.as_mut_ptr(),
                carry.as_mut_ptr(),
                area.as_mut_ptr(),
            )
        })
    }

    /// # Safety
    /// Every array `seed` names is readable over the mesh's physical cells or faces.
    pub(crate) unsafe fn envelope_start(
        &mut self,
        seed: &RawEnvelope,
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.io_syms()?;
        // SAFETY: the caller guarantees the arrays; the plugin only reads them.
        let rc = unsafe { (syms.fn_envelope_start)(self.raw, seed) };
        self.check(rc)
    }

    pub fn envelope_update(&mut self, days: f32) -> Result<(), (FfiStatus, String)> {
        let syms = self.io_syms()?;
        // SAFETY: a live handle and a plain value.
        let rc = unsafe { (syms.fn_envelope_update)(self.raw, days) };
        self.check(rc)
    }

    /// # Safety
    /// Every array `out` names is writable over the mesh's physical cells or faces.
    pub(crate) unsafe fn envelope_read(
        &mut self,
        out: &RawEnvelope,
    ) -> Result<(), (FfiStatus, String)> {
        let syms = self.io_syms()?;
        // SAFETY: the caller guarantees the arrays.
        let rc = unsafe { (syms.fn_envelope_read)(self.raw, out) };
        self.check(rc)
    }

    /// A ring for this engine's snapshots.
    pub fn io_ring(&mut self) -> Result<IoRing, (FfiStatus, String)> {
        let syms = self.io_syms()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: a live handle and a writable output.
        let rc = unsafe { (syms.fn_ring)(self.raw, &mut raw) };
        self.check(rc)?;
        // SAFETY: the ring was just made by this plugin and nothing else holds it.
        unsafe { IoRing::from_raw(raw, syms.ring) }
            .ok_or_else(|| (FfiStatus::Unknown, "the plugin made no output ring".into()))
    }

    /// Queue a copy of the accepted state into `ring`; returns the row's ticket.
    pub fn snapshot(&mut self, ring: &IoRing) -> Result<u64, (FfiStatus, String)> {
        let syms = self.io_syms()?;
        let mut ticket = 0;
        // SAFETY: both handles are live; the plugin checks the sizes against the ring.
        let rc = unsafe { (syms.fn_snapshot)(self.raw, ring.as_ptr(), &mut ticket) };
        self.check(rc).map(|()| ticket)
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
    /// Order and entry count of the pattern the plugin last analyzed; `None` before the first
    /// analysis and after a failed one.
    pattern: Option<(usize, usize)>,
}

// SAFETY: A `FuGpuAgmgHandle` owns exclusive GPU resources and is only accessed via `&mut self`.
unsafe impl Send for GpuHandle {}

impl GpuHandle {
    /// Analyze an upper-triangular CSR pattern of order `n`: the diagonal first in every row, the
    /// columns strictly increasing. Any other pattern is refused before the plugin sees it.
    pub fn analyze(
        &mut self,
        n: i32,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Result<(), (FfiStatus, String)> {
        let pattern = check_upper_csr(n, row_ptr, col_idx)?;
        self.pattern = None;
        // SAFETY: `row_ptr` holds `n + 1` offsets into `col_idx` (checked above) and both slices
        // are valid for the duration of the call.
        let rc = unsafe { (self.lib.fn_analyze)(self.raw, n, row_ptr.as_ptr(), col_idx.as_ptr()) };
        let status = FfiStatus::from_code(rc);
        if status == FfiStatus::Ok {
            self.pattern = Some(pattern);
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
    /// plugins without `fu_gpu_agmg_factor_solve_hinted`. `upper_values` holds one value per
    /// entry of the analyzed pattern, `rhs` and `sol` one per row.
    pub fn factor_solve_hinted(
        &mut self,
        upper_values: &[f64],
        rhs: &[f64],
        sol: &mut [f64],
        diag_only: bool,
        tol_scale: f64,
    ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
        let Some((rows, entries)) = self.pattern else {
            return Err((
                FfiStatus::OutOfOrder,
                "factor_solve needs a pattern that was analyzed first".into(),
            ));
        };
        exact_len("matrix values", upper_values.len(), entries)?;
        exact_len("right-hand side", rhs.len(), rows)?;
        exact_len("solution", sol.len(), rows)?;
        let mut info = CudaSolveInfo::default();
        // SAFETY: every buffer holds the values of the analyzed pattern (checked above).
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
#[path = "loader_bounds_tests.rs"]
mod bounds_tests;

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
        assert_eq!(std::mem::size_of::<CudaDwMeshDesc>(), 296);
        assert_eq!(std::mem::size_of::<CudaDwConfig>(), 112);
        assert_eq!(std::mem::size_of::<CudaDwVolumeAudit>(), 40);
        assert_eq!(std::mem::size_of::<CudaDwStepInput>(), 88);
        assert_eq!(std::mem::size_of::<CudaDwStepOutput>(), 152);
        assert_eq!(std::mem::size_of::<CudaDwDeviceStats>(), 56);
        assert_eq!(std::mem::size_of::<FuGpuDwSections>(), 96);
        assert_eq!(std::mem::size_of::<CudaDwTransfer>(), 56);
        assert_eq!(std::mem::size_of::<FuGpuDwLinks>(), 24);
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
