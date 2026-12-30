//! Safe RAII wrapper for the Full VRAM-Resident Semi-Implicit 2D Diffusion Wave CUDA engine
//! (`fu_gpu_dw_*` in `libfast_unsteady_gpu_agmg.{so,dll}`).
//!
//! Keeps 100% of 7.0.2 DW face forcing, CSR subgrid HTAB lookups,
//! atomic-free CSR matrix assembly, zero-H2D frozen-$\mathbf{P}$ Galerkin refresh, Casulli
//! inner volume-balance Newton iterations, and AGMG Krylov solves inside GPU VRAM in FP64.
//!
//! Experimental and unqualified. Nothing selects this engine by default: the 2D driver
//! constructs a session only for the explicitly selected VRAM-resident backend
//! (`--solver gpu-amg-vram` with its opt-in). `FAST_UNSTEADY_GPU_DW_VRAM` is only a kill
//! switch for that selection: `"0"`, `"false"` or `"off"` disables it; any other value (or
//! unset) leaves the explicit selection in force and never enables it on its own.

use crate::devices;
use crate::io_ring::{Fields, IoRing, IoRow, record_blocking_read};
use crate::loader::{
    AgmgLibrary, CudaDwConfig, CudaDwFluxBc, CudaDwMeshDesc, CudaDwNormalDepthBc,
    CudaDwSolverStats, CudaDwStageBc, CudaDwStepInput, CudaDwStepOutput, CudaDwVolumeAudit,
    CudaEnclosureStats, DW_ABI_VERSION, DwLinkEvaluation, DwSections, FfiStatus, GpuDwHandle,
};
use crate::solver::{GpuAmgOptions, record_device_meta};
use fast_unsteady_accel_abi::{ABI_VERSION, AccelError, DeviceCapabilities};
use fast_unsteady_linalg::settings;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU8, AtomicU64, Ordering};

/// The `refresh_kind` of a step the device left unsolved under the dry-step rule.
pub const DRY_STEP_REFRESH_KIND: i32 = -1;

/// Process-wide telemetry for the Full VRAM-Resident 2D DW engine (exposed in `engine_report.gpu_amg.vram_dw`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuVramDwStats {
    pub coarse_full: u64,
    pub coarse_skipped: u64,
    pub coarse_retries: u64,
    pub vram_dw_steps: u64,
    pub gpu_forcing_s: f64,
    pub gpu_assemble_s: f64,
    pub gpu_refresh_s: f64,
    pub gpu_rows_spmv_s: f64,
    pub gpu_solve_s: f64,
    pub readbacks: u64,
    /// Largest device allocation any step reported (engine plus embedded solver), in bytes.
    pub vram_used_bytes: u64,
    /// Embedded solver hierarchy shape (0 before the first step, or on older plugins).
    pub num_levels: i32,
    pub coarsest_n: i32,
    pub operator_complexity: f64,
    /// Median / 95th-percentile / maximum Krylov iterations of one embedded solve.
    pub krylov_iters_median: i32,
    pub krylov_iters_p95: i32,
    pub krylov_iters_max: i32,
    /// Linear solves (full-mesh and local) summed over all steps.
    pub newton_solves: u64,
    /// Outer iterations summed over all steps (one per step when outer 1 ends the step).
    pub outer_iterations: u64,
    /// Krylov iterations summed over all steps.
    pub krylov_iters_total: u64,
    /// The dry-step rule of the last session: `device` (applied on the device), `off` (turned
    /// off), `unsupported` (on, but the plugin lacks the switch, so dry steps were solved), or
    /// empty before any session.
    pub dry_step_skip: &'static str,
    /// Steps the device left unsolved under the dry-step rule.
    pub dry_steps_skipped: u64,
    /// How the summary face-velocity extremes were formed: `device` (every accepted step, on the
    /// device), `readback` (only at the steps read back, an older plugin), or empty.
    pub face_velocity_envelope: &'static str,
    /// Certified-stop mode of the last session (`enclosure`, `schur-collatz`, `row-sum`, `legacy-floor`,
    /// `off`), or empty before any session or on a plugin without `fu_gpu_dw_solver_stats`.
    pub cert_mode: &'static str,
    /// A12 three-way acceptance of armed solve checks, summed over sessions: the residual
    /// norm alone passed, the certificate alone passed, both passed, neither passed.
    pub cert_accept_norm_only: u64,
    pub cert_accept_cert_only: u64,
    pub cert_accept_both: u64,
    pub cert_accept_none: u64,
    /// Cells eliminated as 1-ring Schur slivers, summed over certificate arms.
    pub cert_sliver_cells: u64,
    /// In mode `enclosure`, summed over sessions: solutions that passed the enclosure check,
    /// solutions accepted without it, and iterations spent after a first failed check.
    pub enclosure_shown: u64,
    pub enclosure_not_shown: u64,
    pub enclosure_extra_iters: u64,
    /// Full hierarchy rebuilds by reason: wet-front pattern change, time-step drift, and
    /// iteration degradation.
    pub rebuilds_wet: u64,
    pub rebuilds_dt: u64,
    pub rebuilds_iters: u64,
}

static STAT_CERT_MODE: AtomicI32 = AtomicI32::new(i32::MIN);
static STAT_ACCEPT_NORM_ONLY: AtomicU64 = AtomicU64::new(0);
static STAT_ACCEPT_CERT_ONLY: AtomicU64 = AtomicU64::new(0);
static STAT_ACCEPT_BOTH: AtomicU64 = AtomicU64::new(0);
static STAT_ACCEPT_NONE: AtomicU64 = AtomicU64::new(0);
static STAT_SLIVER_CELLS: AtomicU64 = AtomicU64::new(0);
static STAT_COARSE_FULL: AtomicU64 = AtomicU64::new(0);
static STAT_COARSE_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STAT_COARSE_RETRIES: AtomicU64 = AtomicU64::new(0);
static STAT_ENCLOSURE_SHOWN: AtomicU64 = AtomicU64::new(0);
static STAT_ENCLOSURE_NOT_SHOWN: AtomicU64 = AtomicU64::new(0);
static STAT_ENCLOSURE_EXTRA_ITERS: AtomicU64 = AtomicU64::new(0);
static STAT_REBUILDS_WET: AtomicU64 = AtomicU64::new(0);
static STAT_REBUILDS_DT: AtomicU64 = AtomicU64::new(0);
static STAT_REBUILDS_ITERS: AtomicU64 = AtomicU64::new(0);

static STAT_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_STEPS: AtomicU64 = AtomicU64::new(0);
static STAT_FORCING_NS: AtomicU64 = AtomicU64::new(0);
static STAT_ASSEMBLE_NS: AtomicU64 = AtomicU64::new(0);
static STAT_REFRESH_NS: AtomicU64 = AtomicU64::new(0);
static STAT_ROWS_SPMV_NS: AtomicU64 = AtomicU64::new(0);
static STAT_SOLVE_NS: AtomicU64 = AtomicU64::new(0);
static STAT_READBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_SOLVES: AtomicU64 = AtomicU64::new(0);
static STAT_OUTER: AtomicU64 = AtomicU64::new(0);
static STAT_KRYLOV: AtomicU64 = AtomicU64::new(0);
static STAT_DRY_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// [`DryStepMode`] of the last session, as its code (0 = none yet).
static STAT_DRY_MODE: AtomicU8 = AtomicU8::new(0);
/// [`VelocityEnvelopeMode`] of the last run, as its code (0 = none yet).
static STAT_VELOCITY_ENVELOPE: AtomicU8 = AtomicU8::new(0);
/// (levels, coarsest dimension, operator complexity, median, p95, max iterations).
static STAT_HIERARCHY: Mutex<(i32, i32, f64, i32, i32, i32)> = Mutex::new((0, 0, 0.0, 0, 0, 0));

fn add_ms(counter: &AtomicU64, ms: f64) {
    if ms.is_finite() && ms > 0.0 {
        counter.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
    }
}

/// Snapshot process-wide Full VRAM-Resident DW counters.
pub fn vram_dw_stats() -> GpuVramDwStats {
    let hierarchy = *STAT_HIERARCHY.lock().unwrap();
    GpuVramDwStats {
        vram_dw_steps: STAT_STEPS.load(Ordering::Relaxed),
        gpu_forcing_s: STAT_FORCING_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_assemble_s: STAT_ASSEMBLE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_refresh_s: STAT_REFRESH_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_rows_spmv_s: STAT_ROWS_SPMV_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_solve_s: STAT_SOLVE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        readbacks: STAT_READBACKS.load(Ordering::Relaxed),
        vram_used_bytes: STAT_VRAM_BYTES.load(Ordering::Relaxed),
        num_levels: hierarchy.0,
        coarsest_n: hierarchy.1,
        operator_complexity: hierarchy.2,
        krylov_iters_median: hierarchy.3,
        krylov_iters_p95: hierarchy.4,
        krylov_iters_max: hierarchy.5,
        newton_solves: STAT_SOLVES.load(Ordering::Relaxed),
        outer_iterations: STAT_OUTER.load(Ordering::Relaxed),
        krylov_iters_total: STAT_KRYLOV.load(Ordering::Relaxed),
        dry_step_skip: DryStepMode::from_code(STAT_DRY_MODE.load(Ordering::Relaxed))
            .map_or("", DryStepMode::name),
        dry_steps_skipped: STAT_DRY_SKIPPED.load(Ordering::Relaxed),
        face_velocity_envelope: VelocityEnvelopeMode::from_code(
            STAT_VELOCITY_ENVELOPE.load(Ordering::Relaxed),
        )
        .map_or("", VelocityEnvelopeMode::name),
        cert_mode: match STAT_CERT_MODE.load(Ordering::Relaxed) {
            i32::MIN => "",
            mode => CudaDwSolverStats {
                cert_mode: mode,
                ..CudaDwSolverStats::default()
            }
            .cert_mode_name(),
        },
        cert_accept_norm_only: STAT_ACCEPT_NORM_ONLY.load(Ordering::Relaxed),
        cert_accept_cert_only: STAT_ACCEPT_CERT_ONLY.load(Ordering::Relaxed),
        cert_accept_both: STAT_ACCEPT_BOTH.load(Ordering::Relaxed),
        cert_accept_none: STAT_ACCEPT_NONE.load(Ordering::Relaxed),
        cert_sliver_cells: STAT_SLIVER_CELLS.load(Ordering::Relaxed),
        coarse_full: STAT_COARSE_FULL.load(Ordering::Relaxed),
        coarse_skipped: STAT_COARSE_SKIPPED.load(Ordering::Relaxed),
        coarse_retries: STAT_COARSE_RETRIES.load(Ordering::Relaxed),
        enclosure_shown: STAT_ENCLOSURE_SHOWN.load(Ordering::Relaxed),
        enclosure_not_shown: STAT_ENCLOSURE_NOT_SHOWN.load(Ordering::Relaxed),
        enclosure_extra_iters: STAT_ENCLOSURE_EXTRA_ITERS.load(Ordering::Relaxed),
        rebuilds_wet: STAT_REBUILDS_WET.load(Ordering::Relaxed),
        rebuilds_dt: STAT_REBUILDS_DT.load(Ordering::Relaxed),
        rebuilds_iters: STAT_REBUILDS_ITERS.load(Ordering::Relaxed),
    }
}

/// Fold the growth of one session's cumulative solver-policy counters into the process totals.
fn record_solver_policy(prev: &CudaDwSolverStats, now: &CudaDwSolverStats) {
    let add = |counter: &AtomicU64, a: u64, b: u64| {
        let d = b.saturating_sub(a);
        if d > 0 {
            counter.fetch_add(d, Ordering::Relaxed);
        }
    };
    STAT_CERT_MODE.store(now.cert_mode, Ordering::Relaxed);
    add(
        &STAT_ACCEPT_NORM_ONLY,
        prev.accept_norm_only,
        now.accept_norm_only,
    );
    add(
        &STAT_ACCEPT_CERT_ONLY,
        prev.accept_cert_only,
        now.accept_cert_only,
    );
    add(&STAT_ACCEPT_BOTH, prev.accept_both, now.accept_both);
    add(&STAT_ACCEPT_NONE, prev.accept_none, now.accept_none);
    add(&STAT_SLIVER_CELLS, prev.sliver_cells, now.sliver_cells);
    add(&STAT_REBUILDS_WET, prev.rebuilds_wet, now.rebuilds_wet);
    add(&STAT_REBUILDS_DT, prev.rebuilds_dt, now.rebuilds_dt);
    add(
        &STAT_REBUILDS_ITERS,
        prev.rebuilds_iters,
        now.rebuilds_iters,
    );
}

/// How a session applies the dry-step rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DryStepMode {
    /// The device leaves a dry, unfed step unsolved.
    Device,
    /// The rule is off: every step is solved.
    Off,
    /// The rule is on but the plugin lacks the switch: every step is solved.
    Unsupported,
}

impl DryStepMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Off => "off",
            Self::Unsupported => "unsupported",
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Device => 1,
            Self::Off => 2,
            Self::Unsupported => 3,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Device),
            2 => Some(Self::Off),
            3 => Some(Self::Unsupported),
            _ => None,
        }
    }
}

/// How a run formed its summary face-velocity extremes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityEnvelopeMode {
    /// Every accepted step, folded on the device.
    Device,
    /// Only the steps read back to the host (a plugin without the envelope exports).
    Readback,
}

impl VelocityEnvelopeMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Readback => "readback",
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Device => 1,
            Self::Readback => 2,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Device),
            2 => Some(Self::Readback),
            _ => None,
        }
    }
}

/// Record how the current run forms its summary face-velocity extremes (for the receipt).
pub fn record_velocity_envelope_mode(mode: VelocityEnvelopeMode) {
    STAT_VELOCITY_ENVELOPE.store(mode.code(), Ordering::Relaxed);
}

/// Whether `FAST_UNSTEADY_GPU_DW_VRAM` leaves an explicit VRAM-resident selection in force:
/// `false` only for an off value (`0`, `false`, `off` or `no`). Unset is not a selection.
pub fn vram_dw_env_enabled() -> bool {
    !crate::vram::off_value(settings::process_env(crate::VRAM_RESIDENT_ENV).as_deref())
}

/// Whether `FAST_UNSTEADY_GPU_DW_VRAM` explicitly forces the VRAM path even on small grids.
pub fn vram_dw_env_forced() -> bool {
    settings::process_env(crate::VRAM_RESIDENT_ENV)
        .is_some_and(|v| settings::flag(&v) == Some(true) || v.trim().eq_ignore_ascii_case("force"))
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
    pub face_output_inv_dist: &'a [f64],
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
    /// SCS curve-number loss evaluated on the device under uniform rainfall, when wanted.
    pub curve_number: Option<DwVramCurveNumber<'a>>,
    /// The bed each cell had before a connection crest lowered it to `cell_min_elev`; the bed
    /// step of a face runs between these. `None` where no crest lowered any.
    pub cell_own_bed: Option<&'a [f32]>,
}

/// Per-cell SCS curve-number parameters for the device loss step (each `len == num_cells`).
/// Depths are in feet and rates in ft/s.
pub struct DwVramCurveNumber<'a> {
    pub retention: &'a [f64],
    pub abstraction: &'a [f64],
    pub minimum_rate: &'a [f64],
    pub pervious: &'a [f64],
    /// Dry time after which the loss state resets, seconds.
    pub reset_seconds: f64,
    /// SCS denominator form selector.
    pub native_rounding: bool,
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
    /// Uniform gross rain rate over the step (ft/s), applied per cell on the device, with the
    /// curve-number loss when the mesh supplied one. Excludes `source_rates`.
    pub uniform_rain_rate: Option<f64>,
}

/// Safe RAII session owning a VRAM-resident 2D Diffusion Wave CUDA engine (`FuGpuDwHandle`).
pub struct GpuVramDwSession {
    handle: GpuDwHandle,
    /// Last cumulative solver-policy counters folded into the process totals.
    policy_seen: CudaDwSolverStats,
    enclosure_seen: CudaEnclosureStats,
    refresh_seen: [u64; 3],
    num_cells: usize,
    num_faces: usize,
    device: DeviceCapabilities,
    has_curve_number: bool,
    /// Registered calibration-region face count (0 = none).
    region_faces: usize,
    /// Registered watched cell and face counts (`set_watch`).
    watch: (usize, usize),
}

impl GpuVramDwSession {
    /// Upload static 2D mesh geometry, CSRs, `dw_gradient` stencils, CSR HTABs, and initial
    /// stage into GPU VRAM once, enforcing `MemoryBudget` before allocation.
    pub fn new(mesh: &DwVramMeshInput<'_>, opts: GpuAmgOptions) -> Result<Self, AccelError> {
        Self::with_breach_stop(mesh, opts, false)
    }

    /// Select the Schur-Collatz stop for a breach on this session alone.
    pub fn with_breach_stop(
        mesh: &DwVramMeshInput<'_>,
        opts: GpuAmgOptions,
        breach_cert: bool,
    ) -> Result<Self, AccelError> {
        let n = mesh.num_cells;
        let nf = mesh.num_faces;
        if n == 0 || nf == 0 {
            return Err(AccelError::Backend("VRAM DW mesh must be non-empty".into()));
        }
        if mesh.cell_min_elev.len() != n
            || mesh.cell_own_bed.is_some_and(|beds| beds.len() != n)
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
            || mesh.face_output_inv_dist.len() != nf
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

        if let Some(cn) = &mesh.curve_number {
            if cn.retention.len() != n
                || cn.abstraction.len() != n
                || cn.minimum_rate.len() != n
                || cn.pervious.len() != n
            {
                return Err(AccelError::Backend(
                    "VRAM DW curve-number slice lengths disagree with num_cells".into(),
                ));
            }
            // An infinite reset time (never reset) is allowed.
            if cn.reset_seconds.is_nan() || cn.reset_seconds <= 0.0 {
                return Err(AccelError::Backend(
                    "VRAM DW curve-number reset time must be positive".into(),
                ));
            }
        }

        crate::solver::settings_usable().map_err(AccelError::Unavailable)?;
        let lib = AgmgLibrary::global()?;
        if fast_unsteady_linalg::settings::switch("FAST_UNSTEADY_GPU_AMG_SELECTIVE_REFRESH", false)
            && !lib.has_refresh_stats()
        {
            return Err(AccelError::Unavailable(
                "loaded CUDA plugin lacks selective AMG refresh".into(),
            ));
        }
        if !lib.has_vram_dw() {
            return Err(AccelError::Unavailable(
                "loaded CUDA AGMG plugin does not export fu_gpu_dw_*".into(),
            ));
        }
        let candidates = devices::candidates(lib, &opts)?;
        let first = &candidates.devices[0];
        let cfg = CudaDwConfig {
            abi_version: DW_ABI_VERSION,
            breach_cert: i32::from(breach_cert),
            agmg: crate::loader::CudaSolveConfig {
                abi_version: ABI_VERSION,
                device_id: first.id,
                max_vram_bytes: first.vram_cap,
                tol: opts.tol,
                max_iters: opts.max_iters.min(i32::MAX as usize) as i32,
                cycle_mode: opts.cycle_mode,
                precision_mode: opts.precision_mode(),
                freeze_steps: opts.freeze_steps.min(i32::MAX as usize) as i32,
                use_cuda_graph: crate::loader::cuda_graph_flag(),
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
            face_output_inv_dist: mesh.face_output_inv_dist.as_ptr(),
            cn_retention: cn_ptr(mesh, |c| c.retention),
            cn_abstraction: cn_ptr(mesh, |c| c.abstraction),
            cn_minimum_rate: cn_ptr(mesh, |c| c.minimum_rate),
            cn_pervious: cn_ptr(mesh, |c| c.pervious),
            cn_reset_seconds: mesh.curve_number.as_ref().map_or(0.0, |c| c.reset_seconds),
            cn_native_rounding: mesh
                .curve_number
                .as_ref()
                .map_or(0, |c| i32::from(c.native_rounding)),
            _pad_cn: 0,
            cell_own_bed: mesh.cell_own_bed.map_or(std::ptr::null(), <[f32]>::as_ptr),
        };

        // SAFETY: all slice lengths were validated above and remain live for the duration of `create_dw`.
        let handle = unsafe { lib.create_dw(&desc, &cfg) }.map_err(map_dw_err)?;
        let device = match handle.device_id().filter(|_| candidates.placed_by_plugin) {
            Some(id) => candidates
                .devices
                .iter()
                .find(|d| d.id == id)
                .ok_or_else(|| {
                    AccelError::Backend(format!("the plugin chose device {id}, not in its list"))
                })?,
            None => first,
        };
        devices::record_session_device(device.id);
        let device = device.capabilities.clone();
        record_device_meta(&device);
        let has_curve_number = mesh.curve_number.is_some();
        if has_curve_number && !handle.has_cn_state() {
            return Err(AccelError::Unavailable(
                "loaded CUDA plugin does not export fu_gpu_dw_read_cn_state".into(),
            ));
        }
        Ok(Self {
            handle,
            policy_seen: CudaDwSolverStats::default(),
            enclosure_seen: CudaEnclosureStats::default(),
            refresh_seen: [0; 3],
            num_cells: n,
            num_faces: nf,
            device,
            has_curve_number,
            region_faces: 0,
            watch: (0, 0),
        })
    }

    /// Whether the loaded plugin exports the internal-connection entry points: the native
    /// iteration cap and the per-step watch of connection cells and faces.
    pub fn has_connections(&self) -> bool {
        self.handle.has_connections()
    }

    /// Replace the interior bridge multipliers. The plugin validates the face
    /// indices and factors before the next step. An empty iterator clears them.
    pub fn set_bridges(
        &mut self,
        drag: impl Iterator<Item = (usize, f64)>,
    ) -> Result<(), AccelError> {
        self.handle.set_bridges(drag).map_err(map_dw_err)
    }

    /// Turn the native iteration cap on or off for later steps: an outer iteration also ends
    /// after `max_iterations + 1` solves, and the step is accepted once all of its solves reach
    /// that count.
    pub fn set_iteration_cap(&mut self, on: bool) -> Result<(), AccelError> {
        self.handle.set_iteration_cap(on).map_err(map_dw_err)
    }

    /// Turn the HEC-RAS 6.6 empty-grid rule on or off for later steps: from the third outer
    /// iteration of a step with structure flows on, a local grid that no cell seeds ends the step.
    /// `false` when the plugin has no such entry point; the rule is then off.
    pub fn set_empty_grid_rule(&mut self, on: bool) -> Result<bool, AccelError> {
        self.handle.set_empty_grid_rule(on).map_err(map_dw_err)
    }

    /// Choose the step-start active grid of later steps as the host does, from the wet cells,
    /// these structure cells and these boundary-condition cells (once). `false` when the plugin
    /// has no such entry point; it then bounds local grids by the whole mesh.
    pub fn set_active_seeds(
        &mut self,
        structures: &[i32],
        boundaries: &[i32],
    ) -> Result<bool, AccelError> {
        self.handle
            .set_active_seeds(structures, boundaries)
            .map_err(map_dw_err)
    }

    /// Register the cells and faces whose state every later step gathers (once): the accepted
    /// and step-start stage of each cell and the discharge of each face.
    pub fn set_watch(&mut self, cells: &[i32], faces: &[i32]) -> Result<(), AccelError> {
        let out_of_range = |list: &[i32], len: usize| {
            list.iter()
                .any(|&i| usize::try_from(i).map_or(true, |i| i >= len))
        };
        if out_of_range(cells, self.num_cells) || out_of_range(faces, self.num_faces) {
            return Err(AccelError::Backend(
                "VRAM DW watch lists must hold cell and face indices".into(),
            ));
        }
        self.handle.set_watch(cells, faces).map_err(map_dw_err)?;
        self.watch = (cells.len(), faces.len());
        Ok(())
    }

    /// The last step's watched values, in registration order: accepted stage and step-start
    /// stage per watched cell, discharge per watched face. No device synchronization.
    pub fn read_watch(
        &mut self,
        stage: &mut [f64],
        start_stage: &mut [f64],
        discharge: &mut [f64],
    ) -> Result<(), AccelError> {
        let (cells, faces) = self.watch;
        if stage.len() != cells || start_stage.len() != cells || discharge.len() != faces {
            return Err(AccelError::Backend(
                "VRAM DW watch slices disagree with the registered lists".into(),
            ));
        }
        self.handle
            .read_watch(stage, start_stage, discharge)
            .map_err(map_dw_err)
    }

    /// Read back the device curve-number state (each slice `len == num_cells`): cumulative
    /// rainfall, infiltration and excess depths, dry time and total excess.
    pub fn read_cn_state(
        &mut self,
        rainfall: &mut [f64],
        infiltrated: &mut [f64],
        excess: &mut [f64],
        dry_seconds: &mut [f64],
        excess_total: &mut [f64],
    ) -> Result<(), AccelError> {
        if !self.has_curve_number {
            return Err(AccelError::Backend(
                "VRAM DW session has no device curve-number state".into(),
            ));
        }
        let n = self.num_cells;
        if [
            rainfall.len(),
            infiltrated.len(),
            excess.len(),
            dry_seconds.len(),
            excess_total.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(AccelError::Backend(
                "VRAM DW read_cn_state slice disagrees with num_cells".into(),
            ));
        }
        self.handle
            .read_cn_state(
                Some(rainfall),
                Some(infiltrated),
                Some(excess),
                Some(dry_seconds),
                Some(excess_total),
            )
            .map_err(map_dw_err)?;
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether this session carries device curve-number state.
    pub fn has_curve_number(&self) -> bool {
        self.has_curve_number
    }

    /// Whether the loaded plugin exports device curve-number state seeding.
    pub fn has_cn_set_state(&self) -> bool {
        self.handle.has_cn_set_state()
    }

    /// Whether the loaded plugin exports device curve-number rate readback.
    pub fn has_cn_rates(&self) -> bool {
        self.handle.has_cn_rates()
    }

    /// Whether the loaded plugin exports outer-iteration reference stage readback.
    pub fn has_outer_stage(&self) -> bool {
        self.handle.has_outer_stage()
    }

    /// Seed the device curve-number state from a restart file (each slice `len == num_cells`).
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
    ) -> Result<(), AccelError> {
        if !self.has_curve_number {
            return Err(AccelError::Backend(
                "VRAM DW session has no device curve-number state".into(),
            ));
        }
        let n = self.num_cells;
        if [
            rainfall.len(),
            infiltrated.len(),
            excess.len(),
            dry_seconds.len(),
            excess_total.len(),
            rate.len(),
            excess_rate.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(AccelError::Backend(
                "VRAM DW set_cn_state slice disagrees with num_cells".into(),
            ));
        }
        self.handle
            .set_cn_state(
                rainfall,
                infiltrated,
                excess,
                dry_seconds,
                excess_total,
                rate,
                excess_rate,
            )
            .map_err(map_dw_err)
    }

    /// Read back last-step device curve-number infiltration and excess rates (each `len == num_cells`).
    pub fn read_cn_rates(
        &mut self,
        rate: &mut [f64],
        excess_rate: &mut [f64],
    ) -> Result<(), AccelError> {
        if !self.has_curve_number {
            return Err(AccelError::Backend(
                "VRAM DW session has no device curve-number state".into(),
            ));
        }
        let n = self.num_cells;
        if rate.len() != n || excess_rate.len() != n {
            return Err(AccelError::Backend(
                "VRAM DW read_cn_rates slice disagrees with num_cells".into(),
            ));
        }
        self.handle
            .read_cn_rates(rate, excess_rate)
            .map_err(map_dw_err)?;
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether the plugin can take a step back.
    pub fn can_undo(&self) -> bool {
        self.handle.can_undo()
    }

    /// Keep what every later step changes, so that [`Self::undo_step`] can put it back.
    pub fn keep_start(&mut self) -> Result<(), AccelError> {
        self.handle.keep_start().map_err(map_dw_err)
    }

    /// Take the session back to the start of its last step.
    pub fn undo_step(&mut self) -> Result<(), AccelError> {
        self.handle.undo_step().map_err(map_dw_err)
    }

    /// Read back the cell stages at the start of the last accepted outer iteration (`len == num_cells`).
    pub fn read_outer_stage(&mut self, out_stage: &mut [f64]) -> Result<(), AccelError> {
        if out_stage.len() != self.num_cells {
            return Err(AccelError::Backend(
                "VRAM DW read_outer_stage slice disagrees with num_cells".into(),
            ));
        }
        self.handle
            .read_outer_stage(out_stage)
            .map_err(map_dw_err)?;
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn device(&self) -> &DeviceCapabilities {
        &self.device
    }

    /// Execute one full HEC-RAS 7.0.2 semi-implicit 2D DW timestep 100% in VRAM.
    pub fn step(&mut self, input: &DwVramStepInput<'_>) -> Result<CudaDwStepOutput, AccelError> {
        self.step_with(input, false, None)
    }

    /// Send gross precipitation in ft/s instead of volumetric cell sources.
    pub fn step_gridded(
        &mut self,
        input: &DwVramStepInput<'_>,
    ) -> Result<CudaDwStepOutput, AccelError> {
        check_gridded_rates(input)?;
        self.step_with(input, true, None)
    }

    /// Whether the loaded plugin exports the same-mesh structure entry points.
    pub fn has_structures(&self) -> bool {
        self.handle.has_structures()
    }

    /// One step with structure flows between cells of this mesh. `evaluate` gives at most
    /// `capacity` of them at the start of the step and entering every later outer iteration, from
    /// the stages of the watched cells; an error it returns stops the step. `gridded` takes the
    /// source rates as [`Self::step_gridded`] does.
    pub fn step_linked(
        &mut self,
        input: &DwVramStepInput<'_>,
        gridded: bool,
        capacity: usize,
        evaluate: &mut DwLinkEvaluation<'_>,
    ) -> Result<CudaDwStepOutput, AccelError> {
        if gridded {
            check_gridded_rates(input)?;
        }
        self.step_with(input, gridded, Some((capacity, evaluate)))
    }

    /// Read these faces another way, and lower these beds, from the next step on. The faces
    /// replace the last list; a bed that has been lowered stays so.
    pub fn set_sections(&mut self, sections: &DwSections) -> Result<(), AccelError> {
        let ends = &sections.row_ends;
        if sections.kinds.len() != sections.faces.len()
            || ends.len() != sections.faces.len()
            || !ends.is_sorted()
            || ends.last().map_or(0, |&end| end as usize) != sections.rows.len()
        {
            return Err(AccelError::Backend(
                "VRAM DW section lists disagree in length".into(),
            ));
        }
        self.handle.set_sections(sections).map_err(map_dw_err)
    }

    /// The flow areas the velocities of the step just accepted are reported over at `faces`.
    pub fn set_face_areas(&mut self, faces: &[i32], areas: &[f64]) -> Result<(), AccelError> {
        if faces.len() != areas.len() {
            return Err(AccelError::Backend(
                "VRAM DW face areas disagree with their faces".into(),
            ));
        }
        self.handle.set_face_areas(faces, areas).map_err(map_dw_err)
    }

    fn step_with(
        &mut self,
        input: &DwVramStepInput<'_>,
        gridded: bool,
        links: Option<(usize, &mut DwLinkEvaluation<'_>)>,
    ) -> Result<CudaDwStepOutput, AccelError> {
        if let Some(src) = input.source_rates
            && src.len() != self.num_cells
        {
            return Err(AccelError::Backend(
                "VRAM DW source_rates length disagrees with num_cells".into(),
            ));
        }
        if let Some(rate) = input.uniform_rain_rate
            && !(rate.is_finite() && rate >= 0.0 && input.source_rates.is_none())
        {
            return Err(AccelError::Backend(
                "VRAM DW uniform rain needs a finite non-negative rate and no source_rates".into(),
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
            uniform_rain_rate: input.uniform_rain_rate.unwrap_or(-1.0),
        };

        // SAFETY: all input slices remain valid for the duration of the step.
        let out = unsafe {
            match links {
                None => self.handle.step_kind(&c_in, gridded),
                Some((capacity, evaluate)) => {
                    self.handle
                        .step_linked(&c_in, gridded, self.watch.0, capacity, evaluate)
                }
            }
        }
        .map_err(map_dw_err)?;
        STAT_STEPS.fetch_add(1, Ordering::Relaxed);
        if out.refresh_kind == DRY_STEP_REFRESH_KIND {
            STAT_DRY_SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        STAT_SOLVES.fetch_add(
            u64::try_from(out.iterations).unwrap_or(0),
            Ordering::Relaxed,
        );
        STAT_OUTER.fetch_add(
            u64::try_from(out.outer_iterations).unwrap_or(0),
            Ordering::Relaxed,
        );
        STAT_KRYLOV.fetch_add(
            u64::try_from(out.total_krylov_iters).unwrap_or(0),
            Ordering::Relaxed,
        );
        STAT_VRAM_BYTES.fetch_max(out.vram_used_bytes, Ordering::Relaxed);
        add_ms(&STAT_FORCING_NS, out.forcing_ms);
        add_ms(&STAT_ASSEMBLE_NS, out.assemble_ms);
        add_ms(&STAT_REFRESH_NS, out.refresh_ms);
        add_ms(&STAT_ROWS_SPMV_NS, out.rows_spmv_ms);
        add_ms(&STAT_SOLVE_NS, out.solve_ms);
        if let Some(h) = self.handle.hierarchy_stats() {
            *STAT_HIERARCHY.lock().unwrap() = (
                h.num_levels,
                h.coarsest_n,
                h.operator_complexity,
                h.iters_median,
                h.iters_p95,
                h.iters_max,
            );
        }
        if let Some(p) = self.handle.solver_stats() {
            record_solver_policy(&self.policy_seen, &p);
            self.policy_seen = p;
        }
        if let Some(counts) = self.handle.refresh_stats() {
            let prev = std::mem::replace(&mut self.refresh_seen, counts);
            STAT_COARSE_FULL.fetch_add(counts[0] - prev[0], Ordering::Relaxed);
            STAT_COARSE_SKIPPED.fetch_add(counts[1] - prev[1], Ordering::Relaxed);
            STAT_COARSE_RETRIES.fetch_add(counts[2] - prev[2], Ordering::Relaxed);
        }
        if let Some(e) = self.handle.enclosure_stats() {
            let seen = std::mem::replace(&mut self.enclosure_seen, e);
            STAT_ENCLOSURE_SHOWN.fetch_add(e.shown - seen.shown, Ordering::Relaxed);
            STAT_ENCLOSURE_NOT_SHOWN.fetch_add(e.not_shown - seen.not_shown, Ordering::Relaxed);
            STAT_ENCLOSURE_EXTRA_ITERS
                .fetch_add(e.extra_iters - seen.extra_iters, Ordering::Relaxed);
        }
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
        let bytes = 8
            * (out_stage.as_ref().map_or(0, |s| s.len())
                + out_discharge.as_ref().map_or(0, |q| q.len()));
        let started = std::time::Instant::now();
        self.handle
            .read_state(out_stage, out_discharge)
            .map_err(map_dw_err)?;
        record_blocking_read(bytes, started);
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether the plugin has the asynchronous output rows.
    pub fn has_io(&self) -> bool {
        self.handle.has_io()
    }

    /// A ring for this session's output rows.
    pub fn io_ring(&mut self) -> Result<IoRing, AccelError> {
        self.handle.io_ring().map_err(map_dw_err)
    }

    /// Queue a copy of the last accepted step; the row is read with [`Self::snapshot_layout`].
    pub fn snapshot(&mut self, ring: &IoRing) -> Result<u64, AccelError> {
        self.handle.snapshot(ring).map_err(map_dw_err)
    }

    pub fn snapshot_layout(&self) -> DwSnapshotLayout {
        DwSnapshotLayout {
            cells: self.num_cells,
            faces: self.num_faces,
        }
    }

    /// Register calibration-region perimeter faces and start tracking the stage of the last
    /// cell-volume evaluation from the current stage. Call once, after any warm-up.
    pub fn set_region_faces(&mut self, faces: &[i32]) -> Result<(), AccelError> {
        if faces
            .iter()
            .any(|&f| usize::try_from(f).map_or(true, |f| f >= self.num_faces))
        {
            return Err(AccelError::Backend(
                "VRAM DW region faces must be face indices".into(),
            ));
        }
        self.handle.set_region_faces(faces).map_err(map_dw_err)?;
        self.region_faces = faces.len();
        Ok(())
    }

    /// The last step's value of each registered region face, in the face's stored direction.
    pub fn read_region_flows(&mut self, out: &mut [f64]) -> Result<(), AccelError> {
        if out.len() != self.region_faces {
            return Err(AccelError::Backend(
                "VRAM DW region flow slice disagrees with the registered faces".into(),
            ));
        }
        self.handle.read_region_flows(out).map_err(map_dw_err)
    }

    /// Read back the stage of the last cell-volume evaluation (`len == num_cells`).
    pub fn read_volume_stage(&mut self, out_stage: &mut [f64]) -> Result<(), AccelError> {
        if out_stage.len() != self.num_cells {
            return Err(AccelError::Backend(
                "VRAM DW read_volume_stage slice disagrees with num_cells".into(),
            ));
        }
        self.handle
            .read_volume_stage(out_stage)
            .map_err(map_dw_err)?;
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether the loaded plugin tracks the per-step water-surface envelope on the device.
    pub fn has_envelope(&self) -> bool {
        self.handle.has_envelope()
    }

    /// Start the device water-surface envelope from the current stage at `days` (elapsed days
    /// in binary32, as the summary records them). Later [`Self::envelope_update`] calls fold
    /// each accepted step's stage in without any readback.
    pub fn envelope_start(&mut self, days: f32) -> Result<(), AccelError> {
        self.handle.envelope_start(days).map_err(map_dw_err)
    }

    /// Fold the current device stage (one accepted step, ending at `days`) into the envelope.
    pub fn envelope_update(&mut self, days: f32) -> Result<(), AccelError> {
        self.handle.envelope_update(days).map_err(map_dw_err)
    }

    /// Read back the device water-surface envelope (each slice `len == num_cells`): the
    /// maximum and minimum binary32-rounded stage of every folded step and the day each was
    /// first reached. A cell no update reached keeps a minimum of `f64::MAX`.
    pub fn read_envelope(
        &mut self,
        maximum: &mut [f64],
        maximum_days: &mut [f32],
        minimum: &mut [f64],
        minimum_days: &mut [f32],
    ) -> Result<(), AccelError> {
        let n = self.num_cells;
        if maximum.len() != n
            || maximum_days.len() != n
            || minimum.len() != n
            || minimum_days.len() != n
        {
            return Err(AccelError::Backend(
                "VRAM DW read_envelope slice disagrees with num_cells".into(),
            ));
        }
        let begun = std::time::Instant::now();
        self.handle
            .read_envelope(maximum, maximum_days, minimum, minimum_days)
            .map_err(map_dw_err)?;
        record_blocking_read(24 * maximum.len(), begun);
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Whether the loaded plugin tracks the per-step face-velocity envelope on the device.
    pub fn has_velocity_envelope(&self) -> bool {
        self.handle.has_velocity_envelope()
    }

    /// Clear the device face-velocity envelope at `days` (elapsed days in binary32). Later
    /// [`Self::velocity_envelope_update`] calls fold each accepted step in without a readback.
    pub fn velocity_envelope_start(&mut self, days: f32) -> Result<(), AccelError> {
        self.handle
            .velocity_envelope_start(days)
            .map_err(map_dw_err)
    }

    /// Fold the face velocity of the step just accepted (ending at `days`) into the envelope;
    /// `solved` says whether that step's solve had a correction cell.
    pub fn velocity_envelope_update(&mut self, days: f32, solved: bool) -> Result<(), AccelError> {
        self.handle
            .velocity_envelope_update(days, solved)
            .map_err(map_dw_err)
    }

    /// Read back the device face-velocity envelope (each slice `len == num_faces`): the signed
    /// binary32 maximum and minimum of every folded step, the day each was first reached, and
    /// whether the face's maximum record started (its first nonzero velocity).
    pub fn read_velocity_envelope(
        &mut self,
        maximum: &mut [f32],
        maximum_days: &mut [f32],
        minimum: &mut [f32],
        minimum_days: &mut [f32],
        started: &mut [u8],
    ) -> Result<(), AccelError> {
        let nf = self.num_faces;
        if [
            maximum.len(),
            maximum_days.len(),
            minimum.len(),
            minimum_days.len(),
            started.len(),
        ]
        .iter()
        .any(|&len| len != nf)
        {
            return Err(AccelError::Backend(
                "VRAM DW read_velocity_envelope slice disagrees with num_faces".into(),
            ));
        }
        let begun = std::time::Instant::now();
        self.handle
            .read_velocity_envelope(maximum, maximum_days, minimum, minimum_days, started)
            .map_err(map_dw_err)?;
        record_blocking_read(17 * maximum.len(), begun);
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Sum the water balance of every step from here on over all cells, on the device. `false`
    /// when the plugin cannot.
    pub fn start_volume_audit(&mut self) -> Result<bool, AccelError> {
        self.handle.start_volume_audit().map_err(map_dw_err)
    }

    /// The balance since [`Self::start_volume_audit`]; `None` when the plugin has none.
    pub fn read_volume_audit(&mut self) -> Result<Option<CudaDwVolumeAudit>, AccelError> {
        self.handle.read_volume_audit().map_err(map_dw_err)
    }

    /// Apply the dry-step rule on the device when `on` and the plugin can; report the mode
    /// that holds. A plugin without the switch solves every step.
    pub fn set_dry_step_skip(&mut self, on: bool) -> Result<DryStepMode, AccelError> {
        let mode = if !on {
            if self.handle.has_dry_step_skip() {
                self.handle.set_dry_step_skip(false).map_err(map_dw_err)?;
            }
            DryStepMode::Off
        } else if self.handle.has_dry_step_skip() {
            self.handle.set_dry_step_skip(true).map_err(map_dw_err)?;
            DryStepMode::Device
        } else {
            DryStepMode::Unsupported
        };
        STAT_DRY_MODE.store(mode.code(), Ordering::Relaxed);
        Ok(mode)
    }

    /// Read back the cell stages the last accepted step started from (`len == num_cells`).
    /// Output rows rebuild that step's boundary forcing from these stages on the host.
    pub fn read_prev_stage(&mut self, out_stage: &mut [f64]) -> Result<(), AccelError> {
        if out_stage.len() != self.num_cells {
            return Err(AccelError::Backend(
                "VRAM DW read_prev_stage slice disagrees with num_cells".into(),
            ));
        }
        let started = std::time::Instant::now();
        self.handle.read_prev_stage(out_stage).map_err(map_dw_err)?;
        record_blocking_read(8 * out_stage.len(), started);
        STAT_READBACKS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Where a snapshot of a session keeps its fields, in device order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwSnapshotLayout {
    pub cells: usize,
    pub faces: usize,
}

impl DwSnapshotLayout {
    /// The accepted stage, the stage the step started from, and the discharge.
    pub fn fields<'a>(&self, row: &'a IoRow<'_>) -> Result<[&'a [f64]; 3], String> {
        let mut fields = Fields::of(row);
        Ok([
            fields.f64s(self.cells)?,
            fields.f64s(self.cells)?,
            fields.f64s(self.faces)?,
        ])
    }
}

fn cn_ptr<'a>(
    mesh: &DwVramMeshInput<'a>,
    field: impl Fn(&DwVramCurveNumber<'a>) -> &'a [f64],
) -> *const f64 {
    mesh.curve_number
        .as_ref()
        .map_or(std::ptr::null(), |c| field(c).as_ptr())
}

fn check_gridded_rates(input: &DwVramStepInput<'_>) -> Result<(), AccelError> {
    let rates = input.source_rates;
    if input.uniform_rain_rate.is_some()
        || rates.is_none_or(|r| r.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(AccelError::Backend(
            "gridded rain requires finite nonnegative rates".into(),
        ));
    }
    Ok(())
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

/// How the plugin reports a step whose outer iteration runs out of solves before its volumes
/// balance.
pub const DW_STEP_UNBALANCED: &str = "VRAM DW volume balance did not converge";

#[cfg(test)]
mod dry_step_tests {
    use super::*;

    #[test]
    fn the_plugin_reports_an_unbalanced_step_in_these_words() {
        let engine = include_str!("../cuda/dw_vram_engine.cu");
        assert_eq!(engine.matches(DW_STEP_UNBALANCED).count(), 1);
    }

    #[test]
    fn dry_step_modes_round_trip_their_stats_codes() {
        for mode in [
            DryStepMode::Device,
            DryStepMode::Off,
            DryStepMode::Unsupported,
        ] {
            assert_eq!(DryStepMode::from_code(mode.code()), Some(mode));
        }
        assert_eq!(DryStepMode::from_code(0), None);
        assert_eq!(DryStepMode::Device.name(), "device");
        assert_eq!(DRY_STEP_REFRESH_KIND, -1);
    }
}
