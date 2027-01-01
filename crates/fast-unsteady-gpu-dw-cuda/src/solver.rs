//! [`LinearSolver`] implementation backed by the dynamically loaded MIT CUDA AGMG-FCG plugin,
//! with automatic CPU [`AmgSpdSolver`] delegation for tiny partial subgrids (`N < min_n`).
//!
//! Environment variables (read once on first default solver construction). A switch is `1`, `true`,
//! `on`, `yes`, `0`, `false`, `off` or `no` in any case; a value that cannot be used, an empty one
//! included, is refused by the command line, and by the plugin for the variables it reads itself:
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_GPU_AMG_TOL` | `1e-9` | Relative residual stopping tolerance `||r||_2 / ||b||_2 <= tol`. Unset, the resident SWE engine uses `1e-12` with multigrid. |
//! | `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` | `1000` | Maximum outer Krylov iterations per solve: a cap only. The `adaptive` V-PCG probe budget is `min(max_iters, 160)` (`FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS`) and the K-cycle latches after two consecutive missed probes (re-probed every `FAST_UNSTEADY_GPU_AMG_K_REPROBE` = 20 K-solves), so a solve that ends below both caps takes the same path, bit for bit, at any `max_iters`. |
//! | `FAST_UNSTEADY_GPU_AMG_K_REPROBE` | `20` | K-cycle solves after which a latched adaptive solver re-probes the V-cycle (`0` = never; a K-solve of 12 or fewer iterations also re-probes). Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_REBUILD_WET_FRAC` | `0.02` | Rebuild the frozen hierarchy when more than this fraction of level-0 off-diagonals that were zero at build time became nonzero (wet-front drift; `0` = off). Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_REBUILD_DT_RATIO` | `4.0` | Rebuild the frozen hierarchy when the step `dt` leaves `[dt_build / r, dt_build * r]` (`0` = off). Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_LEGACY_DEGRADE` | `0` | `1` restores the earlier iteration-degradation rebuild thresholds (`max(60, 2 x base)` / `max(80, 3 x base)`). Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_REBUILD_BACKOFF` | `0` | Opt-in rules against host rebuilds that cannot help: `rows` (rows the build itself left outside the aggregates do not ask for a rebuild), `slow` (a slow-solve rebuild that did not help is not repeated at once), `1` (both). Results are not bitwise those of the default; see `docs/gpu-dw-vram.md`. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_PG_PCG_CAP` | `32` | Jacobi-PCG iterations a diffusion-wave local grid above 4096 cells may take before it builds an AMG hierarchy (`32`..`4096`). `256` saves nearly every such hierarchy on some plans and slows others; see `docs/gpu-dw-vram.md`. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_W_REGIME` | `0` | `n` in `1..=1000`: under `adaptive`, a converged V-PCG solve of `n` or more iterations moves the later solves to the relaxed W-cycle until a rebuild or the K re-probe (`0` = never). Slower on the cards tested so far. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_SWE_CERT_STOP` | `0`; `1` with Jacobi | `1` lets an estimate of the stage error also end a resident SWE pressure solve, and loosens the residual tolerance far from the solution (inexact Newton). Faster with multigrid, but not the results of HEC-RAS in cells that don't settle. `_CERT_TOL` (ft), `_CERT_VTOL` (ft/s), `_CERT_MODE` and `FAST_UNSTEADY_GPU_SWE_INEXACT` tune it; see `docs/gpu-swe-vram.md`. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_CERT_STRICT` | `0` | `1` forms the Q0.16 smoother weights with a round-down division instead of the stored reciprocal, and gives a VRAM-resident session the Schur-Collatz certified stop. Slower. `FAST_UNSTEADY_GPU_DW_CERT_MODE=enclosure` also checks each solution; see `docs/gpu-dw-vram.md`. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_AMG_MIN_N` | `4096` | Problems with `n < min_n` delegate to CPU `AmgSpdSolver`. |
//! | `FAST_UNSTEADY_GPU_AMG_DEVICE` | `0` | CUDA device ordinal. |
//! | `FAST_UNSTEADY_GPU_AMG_CYCLE` | `adaptive` | `adaptive` (`V-PCG` -> `K-top2 FCG(4)`), `v`, `ktop2`, or `relaxed-w` (dot-product-free relaxed W-cycle + FCG(4)). |
//! | `FAST_UNSTEADY_GPU_AMG_FP64` | `0` | `1` forces pure-FP64 smoothers instead of `MP-SafeF32-All`. |
//! | `FAST_UNSTEADY_GPU_AMG_V_FP32` | `0` | `1` runs the whole V-cycle in FP32 inside exact FP64 outer Krylov. |
//! | `FAST_UNSTEADY_GPU_AMG_PRECISION` | `rtz-q16-v32` | `rtz-q16-v32` (default: M-matrix RTZ Q0.16 smoothers + scaled FP32 V-cycle residual inside exact FP64 outer Krylov), `rtz-q16`, `v-fp32`, `mp-safe-f32`, or `fp64`. |
//! | `FAST_UNSTEADY_GPU_POD_K` | `0` | Ring of the last `k` (1..=4) accepted solution deltas; a tiny Galerkin solve over their span seeds each solve. Read by the plugin. |
//! | `FAST_UNSTEADY_GPU_VRAM_ACTIVE` | `1` | `1` (default) deduplicates plugin buffers and enables the 32-cell active-tile masks (`0` disables). |
//! | `FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS` | `60` | Timesteps to reuse frozen aggregation $\mathbf{P}$ via in-VRAM GPU Galerkin refresh with automatic wetting/iteration-degradation rebuild triggers (`0` = disable). |
//! | `FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB` | *(auto)* | Optional VRAM cap in MiB (intersected with `MemoryBudget`). |
//! | `FAST_UNSTEADY_GPU_AMG_LIB` | *(auto)* | Explicit path to `libfast_unsteady_gpu_agmg.{so,dll}`. |

use crate::backend::{CudaAgmgBackend, estimate_vram_bytes};
use crate::dw_vram::{GpuVramDwStats, vram_dw_stats};
use crate::loader::{
    AgmgLibrary, CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_RELAXED_W, CYCLE_V_PCG,
    CudaHierarchyStats, CudaSolveConfig, CudaSolveInfo, FfiStatus, GpuHandle,
};
use crate::precision::GpuPrecision;
use fast_unsteady_accel_abi::{ABI_VERSION, DeviceCapabilities, UnsteadyAccelBackend};
use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
use fast_unsteady_linalg::settings::{self, Env, InvalidSetting};
use fast_unsteady_linalg::{CsrMatrix, CsrPattern, LinearSolver, SolverError, spd_reuse};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Configuration options for [`GpuAmgSpdSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuAmgOptions {
    /// Relative residual stopping tolerance `||b - A x||_2 / ||b||_2 <= tol`.
    pub tol: f64,
    /// Maximum outer Krylov iterations per solve.
    pub max_iters: usize,
    /// Minimum matrix dimension for GPU dispatch; smaller systems delegate to CPU `AmgSpdSolver`.
    pub min_n: usize,
    /// CUDA device ordinal.
    pub device_id: i32,
    /// Cycle mode (`CYCLE_ADAPTIVE`, `CYCLE_V_PCG`, or `CYCLE_KTOP2_FCG1`).
    pub cycle_mode: i32,
    /// Arithmetic of the preconditioner.
    pub precision: GpuPrecision,
    /// POD/Galerkin predictor ring size (`FAST_UNSTEADY_GPU_POD_K`, 0 = off, max 4).
    /// Carried for validation and reporting; the plugin reads the variable itself.
    pub pod_k: usize,
    /// VRAM-resident active-tile mode (`FAST_UNSTEADY_GPU_VRAM_ACTIVE`). Carried for
    /// validation and reporting; the plugin reads the variable itself.
    pub vram_active: bool,
    /// Number of off-diagonal timesteps to reuse frozen aggregation $\mathbf{P}$ via atomic-free
    /// in-VRAM GPU Galerkin value refresh (`0` disables cross-step $\mathbf{P}$ reuse).
    pub freeze_steps: usize,
    /// Optional explicit VRAM cap in MiB (intersected with `MemoryBudget`).
    pub max_vram_mb: Option<usize>,
}

/// Default minimum matrix dimension for hybrid GPU dispatch; smaller systems delegate to CPU AMG.
pub const DEFAULT_MIN_N: usize = 4096;

impl Default for GpuAmgOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            // Stiff pressure systems can exhaust 100 iterations before
            // the adaptive cycle even reaches its default switch at 160.
            max_iters: 1000,
            min_n: DEFAULT_MIN_N,
            device_id: 0,
            cycle_mode: CYCLE_ADAPTIVE,
            precision: GpuPrecision::default(),
            pod_k: 0,
            vram_active: true,
            freeze_steps: 60,
            max_vram_mb: None,
        }
    }
}

impl GpuAmgOptions {
    /// The defaults, overridden by the environment ([`Self::resolve`]).
    pub fn from_env() -> Result<Self, InvalidSetting> {
        Self::resolve(&settings::process_env)
    }

    /// The defaults, overridden by the `FAST_UNSTEADY_GPU_*` settings `get` finds. A value that
    /// cannot be used is an error. The command line installs what this returns, so every entry
    /// point reads the settings alike.
    pub fn resolve(get: Env) -> Result<Self, InvalidSetting> {
        let d = Self::default();
        // The plugin reads these settings itself. Validate them before opening a plan.
        settings::read(
            get,
            "FAST_UNSTEADY_GPU_AMG_SETUP",
            "auto, host or device",
            |s| matches!(s, "auto" | "host" | "device").then_some(()),
        )?;
        settings::read(
            get,
            "FAST_UNSTEADY_GPU_AMG_HOST_THREADS",
            "an integer from 1 to 64",
            |s| settings::any_usize(s).filter(|v| (1..=64).contains(v)),
        )?;
        Ok(Self {
            tol: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_TOL",
                "a finite number above 0, for example 1e-9",
                settings::positive_f64,
            )?
            .unwrap_or(d.tol),
            max_iters: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_MAX_ITERS",
                "an integer of at least 1",
                settings::positive_usize,
            )?
            .unwrap_or(d.max_iters),
            min_n: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_MIN_N",
                "an integer (systems under this size go to the CPU AMG solver; 0 sends every \
                 system to the GPU)",
                settings::any_usize,
            )?
            .unwrap_or(d.min_n),
            device_id: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_DEVICE",
                "a CUDA device number, an integer of at least 0",
                |s| s.parse::<i32>().ok().filter(|&v| v >= 0),
            )?
            .unwrap_or(d.device_id),
            cycle_mode: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_CYCLE",
                "adaptive, v (v-pcg, vpcg), k (k-top2, ktop2, fcg) or relaxed-w",
                |s| match s.to_ascii_lowercase().as_str() {
                    "adaptive" => Some(CYCLE_ADAPTIVE),
                    "v" | "vpcg" | "v-pcg" => Some(CYCLE_V_PCG),
                    "k" | "ktop2" | "k-top2" | "fcg" => Some(CYCLE_KTOP2_FCG1),
                    "relaxed-w" | "relaxed_w" => Some(CYCLE_RELAXED_W),
                    _ => None,
                },
            )?
            .unwrap_or(d.cycle_mode),
            precision: GpuPrecision::resolve(get)?,
            pod_k: settings::read(
                get,
                "FAST_UNSTEADY_GPU_POD_K",
                "an integer from 0 to 4 (0 turns the POD predictor off)",
                |s| settings::any_usize(s).filter(|&v| v <= 4),
            )?
            .unwrap_or(d.pod_k),
            vram_active: settings::read_flag(get, "FAST_UNSTEADY_GPU_VRAM_ACTIVE")?
                .unwrap_or(d.vram_active),
            freeze_steps: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS",
                "an integer (0 turns frozen-aggregation reuse off)",
                settings::any_usize,
            )?
            .unwrap_or(d.freeze_steps),
            max_vram_mb: settings::read(
                get,
                "FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB",
                "an integer of at least 1 (megabytes); unset it for no cap",
                settings::positive_usize,
            )?
            .or(d.max_vram_mb),
        })
    }

    /// C ABI precision mode for these options.
    pub fn precision_mode(&self) -> i32 {
        self.precision.code()
    }
}

/// The options in force and, when the environment could not be read, why.
static OPTIONS: OnceLock<(GpuAmgOptions, Option<InvalidSetting>)> = OnceLock::new();

/// Set process-wide default GPU AMG options before the first default solver is constructed.
pub fn configure(options: GpuAmgOptions) -> Result<(), GpuAmgOptions> {
    OPTIONS.set((options, None)).map_err(|_| *self::options())
}

fn resolved() -> &'static (GpuAmgOptions, Option<InvalidSetting>) {
    OPTIONS.get_or_init(|| match GpuAmgOptions::from_env() {
        Ok(options) => (options, None),
        Err(e) => (GpuAmgOptions::default(), Some(e)),
    })
}

/// Process-wide default GPU AMG options: those of [`configure`], else of the environment.
pub fn options() -> &'static GpuAmgOptions {
    &resolved().0
}

/// Refuses to start a device session while the process-wide options rest on an environment
/// setting that could not be read: [`options`] then holds the defaults, which nobody asked for.
pub(crate) fn settings_usable() -> Result<(), String> {
    match &resolved().1 {
        None => Ok(()),
        Some(e) => Err(e.to_string()),
    }
}

/// Process-wide GPU AMG execution statistics (exposed in CLI JSON `engine_report`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuAmgStats {
    pub device_name: Option<String>,
    pub vram_bytes: u64,
    pub solves: u64,
    pub diag_refreshes: u64,
    pub galerkin_refreshes: u64,
    /// Solves of systems with fewer than `min_n` unknowns, which this solver hands to the CPU
    /// AMG solver. A GPU failure is an error and ends the solve; it never falls back to the CPU,
    /// so this counts delegations only.
    pub cpu_delegated_solves: u64,
    /// Largest matrix dimension (`n`) delegated to CPU AMG (`0` when no solve was delegated).
    pub max_delegated_n: u64,
    pub total_iters: u64,
    pub gpu_solve_s: f64,
    /// Sum of plugin setup/refresh times over the GPU solves.
    pub gpu_setup_s: f64,
    /// Median / 95th-percentile / maximum Krylov iterations of one GPU solve.
    pub iters_median: u64,
    pub iters_p95: u64,
    pub iters_max: u64,
    /// Hierarchy shape of the most recent GPU solve (0 before the first).
    pub num_levels: i32,
    pub coarsest_n: i32,
    pub operator_complexity: f64,
    /// Peak device VRAM bytes reported across hybrid GPU hierarchy setups.
    pub peak_vram_used_bytes: u64,
    pub vram_dw: GpuVramDwStats,
}

static DEVICE_META: Mutex<Option<(String, u64)>> = Mutex::new(None);
static STAT_SOLVES: AtomicU64 = AtomicU64::new(0);
static STAT_DIAG_REFRESHES: AtomicU64 = AtomicU64::new(0);
static STAT_GALERKIN_REFRESHES: AtomicU64 = AtomicU64::new(0);
static STAT_CPU_DELEGATED: AtomicU64 = AtomicU64::new(0);
static STAT_MAX_DELEGATED_N: AtomicU64 = AtomicU64::new(0);
static STAT_TOTAL_ITERS: AtomicU64 = AtomicU64::new(0);
static STAT_GPU_SOLVE_NS: AtomicU64 = AtomicU64::new(0);
static STAT_GPU_SETUP_NS: AtomicU64 = AtomicU64::new(0);
static STAT_PEAK_VRAM_USED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Iterations-per-solve histogram; the last bucket counts every larger solve.
static STAT_ITERS_HIST: Mutex<[u64; 2049]> = Mutex::new([0; 2049]);
/// (levels, coarsest dimension, operator complexity) of the most recent GPU solve.
static STAT_HIERARCHY: Mutex<(i32, i32, f64)> = Mutex::new((0, 0, 0.0));

fn iters_percentile(hist: &[u64; 2049], solves: u64, p: f64) -> u64 {
    if solves == 0 {
        return 0;
    }
    let rank = ((p * solves as f64).ceil() as u64).max(1);
    let mut cum = 0_u64;
    for (k, &count) in hist.iter().enumerate() {
        cum += count;
        if cum >= rank {
            return k as u64;
        }
    }
    (hist.len() - 1) as u64
}

pub(crate) fn record_device_meta(dev: &DeviceCapabilities) {
    let mut guard = DEVICE_META.lock().unwrap();
    *guard = Some((dev.name.clone(), dev.vram_bytes));
}

fn record_device(dev: &DeviceCapabilities) {
    record_device_meta(dev);
}

fn record_gpu_solve(info: &CudaSolveInfo, hierarchy: Option<CudaHierarchyStats>) {
    STAT_SOLVES.fetch_add(1, Ordering::Relaxed);
    if info.used_diag_refresh == 1 {
        STAT_DIAG_REFRESHES.fetch_add(1, Ordering::Relaxed);
    } else if info.used_diag_refresh == 3 {
        STAT_GALERKIN_REFRESHES.fetch_add(1, Ordering::Relaxed);
    }
    if info.iters > 0 {
        STAT_TOTAL_ITERS.fetch_add(info.iters as u64, Ordering::Relaxed);
    }
    if info.solve_ms.is_finite() && info.solve_ms > 0.0 {
        let ns = (info.solve_ms * 1e6) as u64;
        STAT_GPU_SOLVE_NS.fetch_add(ns, Ordering::Relaxed);
    }
    if info.setup_ms.is_finite() && info.setup_ms > 0.0 {
        let ns = (info.setup_ms * 1e6) as u64;
        STAT_GPU_SETUP_NS.fetch_add(ns, Ordering::Relaxed);
    }
    {
        let bucket = (info.iters.max(0) as usize).min(2048);
        STAT_ITERS_HIST.lock().unwrap()[bucket] += 1;
    }
    if info.vram_used_bytes > 0 {
        STAT_PEAK_VRAM_USED_BYTES.fetch_max(info.vram_used_bytes, Ordering::Relaxed);
    }
    let coarsest_n = hierarchy.map_or(0, |h| h.coarsest_n);
    *STAT_HIERARCHY.lock().unwrap() = (info.num_levels, coarsest_n, info.operator_complexity);
}

fn record_cpu_delegated(n: usize) {
    STAT_CPU_DELEGATED.fetch_add(1, Ordering::Relaxed);
    STAT_MAX_DELEGATED_N.fetch_max(n as u64, Ordering::Relaxed);
}

/// Snapshot process-wide GPU AMG statistics.
pub fn stats() -> GpuAmgStats {
    let (device_name, vram_bytes) = {
        let guard = DEVICE_META.lock().unwrap();
        match guard.as_ref() {
            Some((name, vram)) => (Some(name.clone()), *vram),
            None => (None, 0),
        }
    };
    let solves = STAT_SOLVES.load(Ordering::Relaxed);
    let (iters_median, iters_p95, iters_max) = {
        let hist = STAT_ITERS_HIST.lock().unwrap();
        (
            iters_percentile(&hist, solves, 0.50),
            iters_percentile(&hist, solves, 0.95),
            iters_percentile(&hist, solves, 1.00),
        )
    };
    let (num_levels, coarsest_n, operator_complexity) = *STAT_HIERARCHY.lock().unwrap();
    GpuAmgStats {
        device_name,
        vram_bytes,
        solves,
        diag_refreshes: STAT_DIAG_REFRESHES.load(Ordering::Relaxed),
        galerkin_refreshes: STAT_GALERKIN_REFRESHES.load(Ordering::Relaxed),
        cpu_delegated_solves: STAT_CPU_DELEGATED.load(Ordering::Relaxed),
        max_delegated_n: STAT_MAX_DELEGATED_N.load(Ordering::Relaxed),
        total_iters: STAT_TOTAL_ITERS.load(Ordering::Relaxed),
        gpu_solve_s: STAT_GPU_SOLVE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        gpu_setup_s: STAT_GPU_SETUP_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        iters_median,
        iters_p95,
        iters_max,
        num_levels,
        coarsest_n,
        operator_complexity,
        peak_vram_used_bytes: STAT_PEAK_VRAM_USED_BYTES.load(Ordering::Relaxed),
        vram_dw: vram_dw_stats(),
    }
}

/// What the solver needs from a GPU plugin handle: [`GpuHandle`] in production, a recording fake
/// in the tests that run without a GPU.
trait GpuSession: Send {
    fn set_warm_scale(&mut self, _scale: f64) {}
    fn analyze(
        &mut self,
        n: i32,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Result<(), (FfiStatus, String)>;

    fn factor_solve(
        &mut self,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        diag_only: bool,
        tol_scale: f64,
    ) -> Result<CudaSolveInfo, (FfiStatus, String)>;

    fn hierarchy_stats(&self) -> Option<CudaHierarchyStats> {
        None
    }
}

impl GpuSession for GpuHandle {
    fn set_warm_scale(&mut self, scale: f64) {
        GpuHandle::set_warm_scale(self, scale);
    }
    fn analyze(
        &mut self,
        n: i32,
        row_ptr: &[i32],
        col_idx: &[i32],
    ) -> Result<(), (FfiStatus, String)> {
        GpuHandle::analyze(self, n, row_ptr, col_idx)
    }

    fn factor_solve(
        &mut self,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        diag_only: bool,
        tol_scale: f64,
    ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
        GpuHandle::factor_solve_hinted(self, values, rhs, x, diag_only, tol_scale)
    }

    fn hierarchy_stats(&self) -> Option<CudaHierarchyStats> {
        GpuHandle::hierarchy_stats(self)
    }
}

enum ActiveBackend {
    None,
    Cpu(Box<AmgSpdSolver>),
    Gpu {
        handle: Box<dyn GpuSession>,
        cached_values: Vec<f64>,
        factored: bool,
    },
}

/// Zero-dependency MIT CUDA multi-level AGMG-FCG `LinearSolver` for symmetric positive definite
/// upper-triangular CSR matrices (`--solver gpu-amg`).
pub struct GpuAmgSpdSolver {
    opts: GpuAmgOptions,
    analyzed_n: usize,
    analyzed_nnz: usize,
    analyzed_key: Option<u64>,
    backend: ActiveBackend,
    last_info: Option<CudaSolveInfo>,
    device: Option<DeviceCapabilities>,
    /// Set when the environment asks for the VRAM-resident path, which this build does not have:
    /// [`LinearSolver::analyze`] then refuses instead of running another path.
    vram_request: Option<String>,
    /// One-shot hints from [`LinearSolver::hint_next_solve`], consumed by the next GPU solve.
    pending_diag_only: bool,
    pending_tol_scale: f64,
}

impl Default for GpuAmgSpdSolver {
    fn default() -> Self {
        Self::with_options(*options())
    }
}

impl GpuAmgSpdSolver {
    pub fn with_options(opts: GpuAmgOptions) -> Self {
        Self::with_vram_request(opts, crate::vram::vram_resident_request())
    }

    /// [`Self::with_options`] with the request for the VRAM-resident path given instead of read
    /// from the environment (tests).
    pub(crate) fn with_vram_request(opts: GpuAmgOptions, vram_request: Option<String>) -> Self {
        Self {
            opts,
            analyzed_n: 0,
            analyzed_nnz: 0,
            analyzed_key: None,
            backend: ActiveBackend::None,
            last_info: None,
            device: None,
            vram_request,
            pending_diag_only: false,
            pending_tol_scale: 1.0,
        }
    }

    /// Telemetry from the most recent GPU solve, if the last solve ran on GPU.
    pub fn last_gpu_info(&self) -> Option<CudaSolveInfo> {
        self.last_info
    }

    /// Capabilities of the probed CUDA device, once initialized.
    pub fn device(&self) -> Option<&DeviceCapabilities> {
        self.device.as_ref()
    }

    fn make_cpu_fallback(&self) -> AmgSpdSolver {
        let base = *fast_unsteady_linalg::amg::options();
        AmgSpdSolver::with_options(AmgOptions {
            tol: self.opts.tol.min(base.tol),
            max_iters: self.opts.max_iters.max(base.max_iters),
            ..base
        })
    }

    fn map_ffi_error(status: FfiStatus, msg: String) -> SolverError {
        match status {
            FfiStatus::NoDevice | FfiStatus::AbiMismatch => SolverError::Unavailable(msg),
            FfiStatus::Pattern => SolverError::Pattern(msg),
            FfiStatus::OutOfOrder => SolverError::OutOfOrder("gpu-amg called out of order"),
            FfiStatus::ZeroPivot => SolverError::Backend(msg),
            _ => SolverError::Backend(msg),
        }
    }

    fn run_gpu_factor_solve(
        handle: &mut dyn GpuSession,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        diag_only: bool,
        tol_scale: f64,
    ) -> Result<CudaSolveInfo, SolverError> {
        let _t = spd_reuse::timer("gpu_amg.factor_solve");
        let info = handle
            .factor_solve(values, rhs, x, diag_only, tol_scale)
            .map_err(|(s, m)| Self::map_ffi_error(s, m))?;
        record_gpu_solve(&info, handle.hierarchy_stats());
        match info.used_diag_refresh {
            0 => spd_reuse::count("gpu_amg.full_rebuild"),
            1 => spd_reuse::count("gpu_amg.diag_refresh"),
            2 => spd_reuse::count("gpu_amg.skip_equal"),
            3 => spd_reuse::count("gpu_amg.galerkin_refresh"),
            _ => {}
        }
        if info.used_k_cycle != 0 {
            spd_reuse::count("gpu_amg.k_cycle");
        }
        Ok(info)
    }
}

impl GpuAmgSpdSolver {
    /// Consume the one-shot hints for the next GPU solve.
    fn take_hints(&mut self) -> (bool, f64) {
        (
            std::mem::take(&mut self.pending_diag_only),
            std::mem::replace(&mut self.pending_tol_scale, 1.0),
        )
    }
}

impl LinearSolver for GpuAmgSpdSolver {
    fn name(&self) -> &'static str {
        "gpu-amg-spd"
    }

    fn hint_warm_scale(&mut self, scale: f64) {
        if let ActiveBackend::Gpu { handle, .. } = &mut self.backend {
            handle.set_warm_scale(scale);
        }
    }

    fn hint_next_solve(&mut self, diag_only: bool, tol_scale: f64) {
        self.pending_diag_only = diag_only;
        self.pending_tol_scale = if tol_scale.is_finite() && tol_scale > 1.0 {
            tol_scale
        } else {
            1.0
        };
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
        // Before the size check, so a small system is refused too, and never delegated.
        if let Some(message) = &self.vram_request {
            return Err(SolverError::Backend(message.clone()));
        }
        let _t = spd_reuse::timer("gpu_amg.analyze");
        pattern.validate_spd_upper()?;
        let n = pattern.n;
        let nnz = pattern.nnz();
        let key = spd_reuse::csr_key(pattern);
        spd_reuse::pattern("gpu-amg", key);

        self.analyzed_n = n;
        self.analyzed_nnz = nnz;
        self.analyzed_key = Some(key);
        self.last_info = None;
        self.pending_diag_only = false;
        self.pending_tol_scale = 1.0;

        // Delegate tiny partial/active subgrids to CPU AmgSpdSolver (zero PCIe/launch overhead).
        if n < self.opts.min_n {
            let mut cpu = match std::mem::replace(&mut self.backend, ActiveBackend::None) {
                ActiveBackend::Cpu(existing) => existing,
                _ => Box::new(self.make_cpu_fallback()),
            };
            cpu.analyze(pattern)?;
            self.backend = ActiveBackend::Cpu(cpu);
            spd_reuse::count("gpu_amg.cpu_delegated_analyze");
            return Ok(());
        }

        let n_i32 = i32::try_from(n)
            .map_err(|_| SolverError::Pattern("matrix dimension exceeds i32::MAX".into()))?;
        let row_ptr_i32: Vec<i32> = pattern
            .row_ptr
            .iter()
            .map(|&v| {
                i32::try_from(v)
                    .map_err(|_| SolverError::Pattern("CSR row_ptr exceeds i32::MAX".into()))
            })
            .collect::<Result<_, _>>()?;
        let col_idx_i32: Vec<i32> = pattern
            .col_idx
            .iter()
            .map(|&v| {
                i32::try_from(v)
                    .map_err(|_| SolverError::Pattern("CSR col_idx exceeds i32::MAX".into()))
            })
            .collect::<Result<_, _>>()?;

        settings_usable().map_err(SolverError::Unavailable)?;
        let lib = AgmgLibrary::global().map_err(|e| SolverError::Unavailable(e.to_string()))?;
        let backend_abi = CudaAgmgBackend::with_device(self.opts.device_id);
        let device = if let Some(dev) = self.device.clone() {
            dev
        } else {
            let devs = backend_abi
                .probe_devices()
                .map_err(|e| SolverError::Unavailable(e.to_string()))?;
            let dev = devs.into_iter().next().ok_or_else(|| {
                SolverError::Unavailable("no CUDA device reported by GPU AGMG plugin".into())
            })?;
            if !dev.supports_unsteady_l2_dw() {
                return Err(SolverError::Unavailable(format!(
                    "CUDA device '{}' does not meet L2 DW requirements (native_f64={}, bw={:?} GB/s)",
                    dev.name, dev.native_f64, dev.bandwidth_gb_s
                )));
            }
            record_device(&dev);
            self.device = Some(dev.clone());
            dev
        };

        let est_vram = estimate_vram_bytes(n, nnz);
        let vram_cap = CudaAgmgBackend::effective_vram_cap(&device, self.opts.max_vram_mb);
        if est_vram > vram_cap {
            return Err(SolverError::Backend(format!(
                "VRAM memory budget exceeded on '{}': estimated {} MiB > usable {} MiB",
                device.name,
                est_vram / (1 << 20),
                vram_cap / (1 << 20),
            )));
        }

        let previous = std::mem::replace(&mut self.backend, ActiveBackend::None);
        let mut handle: Box<dyn GpuSession> = match previous {
            ActiveBackend::Gpu { handle, .. } => handle,
            _ => {
                let cfg = CudaSolveConfig {
                    abi_version: ABI_VERSION,
                    device_id: self.opts.device_id,
                    max_vram_bytes: vram_cap,
                    tol: self.opts.tol,
                    max_iters: self.opts.max_iters.min(i32::MAX as usize) as i32,
                    cycle_mode: self.opts.cycle_mode,
                    precision_mode: self.opts.precision_mode(),
                    freeze_steps: self.opts.freeze_steps.min(i32::MAX as usize) as i32,
                    use_cuda_graph: crate::loader::cuda_graph_flag(),
                    ..CudaSolveConfig::default()
                };
                Box::new(
                    lib.create(&cfg)
                        .map_err(|(s, m)| Self::map_ffi_error(s, m))?,
                )
            }
        };

        handle
            .analyze(n_i32, &row_ptr_i32, &col_idx_i32)
            .map_err(|(s, m)| Self::map_ffi_error(s, m))?;

        self.backend = ActiveBackend::Gpu {
            handle,
            cached_values: Vec::new(),
            factored: false,
        };
        Ok(())
    }

    fn factor(&mut self, matrix: &CsrMatrix) -> Result<(), SolverError> {
        if self.analyzed_key.is_none() {
            return Err(SolverError::OutOfOrder("factor before analyze"));
        }
        if matrix.pattern.n != self.analyzed_n || matrix.values.len() != self.analyzed_nnz {
            return Err(SolverError::DimensionMismatch(
                "matrix dimensions disagree with analyzed pattern".into(),
            ));
        }
        match &mut self.backend {
            ActiveBackend::None => Err(SolverError::OutOfOrder("factor before analyze")),
            ActiveBackend::Cpu(cpu) => cpu.factor(matrix),
            ActiveBackend::Gpu {
                cached_values,
                factored,
                ..
            } => {
                cached_values.clear();
                cached_values.extend_from_slice(&matrix.values);
                *factored = true;
                Ok(())
            }
        }
    }

    fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolverError> {
        if self.analyzed_key.is_none() {
            return Err(SolverError::OutOfOrder("solve before analyze"));
        }
        if rhs.len() != self.analyzed_n || x.len() != self.analyzed_n {
            return Err(SolverError::DimensionMismatch(
                "rhs/x length disagrees with analyzed matrix size".into(),
            ));
        }
        let (diag_only, tol_scale) = self.take_hints();
        match &mut self.backend {
            ActiveBackend::None => Err(SolverError::OutOfOrder("solve before analyze")),
            ActiveBackend::Cpu(cpu) => {
                record_cpu_delegated(self.analyzed_n);
                cpu.solve(rhs, x)
            }
            ActiveBackend::Gpu {
                handle,
                cached_values,
                factored,
            } => {
                if !*factored {
                    return Err(SolverError::OutOfOrder("solve before factor"));
                }
                let info = Self::run_gpu_factor_solve(
                    &mut **handle,
                    cached_values,
                    rhs,
                    x,
                    diag_only,
                    tol_scale,
                )?;
                self.last_info = Some(info);
                Ok(())
            }
        }
    }

    fn factor_solve(
        &mut self,
        matrix: &CsrMatrix,
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<(), SolverError> {
        if self.analyzed_key.is_none() {
            return Err(SolverError::OutOfOrder("factor_solve before analyze"));
        }
        if matrix.pattern.n != self.analyzed_n || matrix.values.len() != self.analyzed_nnz {
            return Err(SolverError::DimensionMismatch(
                "matrix dimensions disagree with analyzed pattern".into(),
            ));
        }
        if rhs.len() != self.analyzed_n || x.len() != self.analyzed_n {
            return Err(SolverError::DimensionMismatch(
                "rhs/x length disagrees with analyzed matrix size".into(),
            ));
        }
        let (diag_only, tol_scale) = self.take_hints();
        match &mut self.backend {
            ActiveBackend::None => Err(SolverError::OutOfOrder("factor_solve before analyze")),
            ActiveBackend::Cpu(cpu) => {
                record_cpu_delegated(self.analyzed_n);
                cpu.factor_solve(matrix, rhs, x)
            }
            ActiveBackend::Gpu {
                handle,
                cached_values,
                factored,
            } => {
                // Keep the values: the trait's default `factor_solve` is `factor` then `solve`, and
                // the partial-pattern loop (`dw_partial`) calls `solve` again with a new right-hand
                // side on the same matrix. Clearing them here made that second call fail with
                // "solve before factor". The copy is O(nnz), small next to a GPU solve.
                cached_values.clear();
                cached_values.extend_from_slice(&matrix.values);
                *factored = true;
                let info = Self::run_gpu_factor_solve(
                    &mut **handle,
                    cached_values,
                    rhs,
                    x,
                    diag_only,
                    tol_scale,
                )?;
                self.last_info = Some(info);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direct Rust caller gets the mode of the shared table, in the options and in the
    /// configuration handed to the plugin.
    #[test]
    fn default_budget_allows_adaptive_escalation() {
        assert_eq!(GpuAmgOptions::default().max_iters, 1000);
    }

    #[test]
    fn the_environment_selects_the_precision_of_the_table() {
        for (table, code) in crate::precision::PRECISION_TABLE {
            let get = |name: &str| {
                let (_, value) = table.iter().find(|(variable, _)| *variable == name)?;
                Some((*value).to_owned())
            };
            let mode = GpuAmgOptions::resolve(&get)
                .ok()
                .map(|o| o.precision_mode());
            assert_eq!(mode, *code, "{table:?}");
        }
    }

    #[test]
    fn dt_warm_scale_clamps_step_ratios() {
        use fast_unsteady_linalg::dt_warm_scale;
        assert_eq!(dt_warm_scale(60.0, 60.0), 1.0);
        assert_eq!(dt_warm_scale(30.0, 60.0), 0.5);
        assert_eq!(dt_warm_scale(120.0, 60.0), 2.0);
        assert_eq!(dt_warm_scale(600.0, 60.0), 2.0);
        assert_eq!(dt_warm_scale(1.0, 60.0), 0.25);
        assert_eq!(dt_warm_scale(0.0, 60.0), 1.0);
        assert_eq!(dt_warm_scale(60.0, f64::NAN), 1.0);
    }

    fn synthetic_2d_spd(nx: usize, ny: usize) -> (CsrMatrix, Vec<f64>, Vec<f64>) {
        let n = nx * ny;
        let mut row_ptr = vec![0usize];
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut diag = 2500.0 + (i % 7) as f64 * 100.0;
                if x > 0 {
                    diag += 400.0;
                }
                if x + 1 < nx {
                    diag += 400.0;
                }
                if y > 0 {
                    diag += 350.0;
                }
                if y + 1 < ny {
                    diag += 350.0;
                }
                col_idx.push(i);
                values.push(diag);
                if x + 1 < nx {
                    col_idx.push(i + 1);
                    values.push(-400.0);
                }
                if y + 1 < ny {
                    col_idx.push(i + nx);
                    values.push(-350.0);
                }
                row_ptr.push(col_idx.len());
            }
        }
        let mat = CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        };
        let x_true: Vec<f64> = (0..n)
            .map(|i| 0.2 * ((i as f64) * 0.07).sin() + 0.05)
            .collect();
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            for k in mat.pattern.row_ptr[i]..mat.pattern.row_ptr[i + 1] {
                let j = mat.pattern.col_idx[k];
                let v = mat.values[k];
                rhs[i] += v * x_true[j];
                if j != i {
                    rhs[j] += v * x_true[i];
                }
            }
        }
        (mat, rhs, x_true)
    }

    #[test]
    fn small_grid_delegates_to_cpu_amg_accurately() {
        // 20x20 = 400 cells < default min_n (4096): delegates cleanly to CPU AmgSpdSolver
        // even on hosts without a GPU plugin.
        let (mat, rhs, x_true) = synthetic_2d_spd(20, 20);
        let before = stats().cpu_delegated_solves;
        let mut solver = GpuAmgSpdSolver::default();
        assert_eq!(solver.name(), "gpu-amg-spd");
        solver.analyze(&mat.pattern).unwrap();

        let mut x = vec![0.0; mat.pattern.n];
        solver.factor_solve(&mat, &rhs, &mut x).unwrap();
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_err < 1e-8, "max_err={max_err:.3e}");
        assert!(stats().cpu_delegated_solves > before);

        // Also verify split factor() + solve() path.
        let mut x2 = vec![0.0; mat.pattern.n];
        solver.factor(&mat).unwrap();
        solver.solve(&rhs, &mut x2).unwrap();
        let max_err2 = x2
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_err2 < 1e-8, "max_err2={max_err2:.3e}");
    }

    /// A request for the VRAM-resident path by variable alone is refused by `analyze`, even
    /// on a system small enough to be delegated to the CPU, and nothing runs in its place.
    #[test]
    fn a_request_for_the_vram_resident_path_is_refused_even_on_a_small_system() {
        let (mat, _rhs, _x_true) = synthetic_2d_spd(8, 8);
        let message = crate::vram::vram_resident_request_in(|_| Some("1".to_owned()))
            .expect("1 asks for the VRAM-resident path");
        let mut solver =
            GpuAmgSpdSolver::with_vram_request(GpuAmgOptions::default(), Some(message));
        match solver.analyze(&mat.pattern) {
            Err(SolverError::Backend(m)) => {
                assert!(m.contains("FAST_UNSTEADY_GPU_DW_VRAM=1"), "{m}");
                assert!(m.contains("does not select"), "{m}");
            }
            _ => panic!("a request for the VRAM-resident path must be refused by analyze"),
        }
        // Without a request the same system analyzes (and is delegated to the CPU solver).
        let mut plain = GpuAmgSpdSolver::with_vram_request(GpuAmgOptions::default(), None);
        plain
            .analyze(&mat.pattern)
            .expect("no request: analyze works");
    }

    #[test]
    fn gpu_path_runs_live_when_plugin_loaded_or_reports_unavailable() {
        let (mat, rhs, x_true) = synthetic_2d_spd(32, 32); // 1024 cells, forced onto GPU via min_n=0
        let mut solver = GpuAmgSpdSolver::with_options(GpuAmgOptions {
            min_n: 0,
            tol: 1e-9,
            ..GpuAmgOptions::default()
        });
        match solver.analyze(&mat.pattern) {
            Ok(()) => {
                // Live GPU plugin is present: verify full solve + O(N) diag refresh.
                let mut x = vec![0.0; mat.pattern.n];
                solver.factor_solve(&mat, &rhs, &mut x).unwrap();
                let info1 = solver.last_gpu_info().expect("GPU solve info present");
                assert_eq!(info1.converged, 1);
                let max_err = x
                    .iter()
                    .zip(&x_true)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(max_err < 1e-6, "live GPU max_err={max_err:.3e}");

                // Perturb diagonals only -> must trigger O(N) GPU diagonal refresh.
                let mut mat2 = mat.clone();
                for i in (0..mat2.pattern.n).step_by(5) {
                    let dslot = mat2.pattern.row_ptr[i];
                    mat2.values[dslot] += 500.0;
                }
                let mut rhs2 = vec![0.0; mat2.pattern.n];
                for i in 0..mat2.pattern.n {
                    for k in mat2.pattern.row_ptr[i]..mat2.pattern.row_ptr[i + 1] {
                        let j = mat2.pattern.col_idx[k];
                        let v = mat2.values[k];
                        rhs2[i] += v * x_true[j];
                        if j != i {
                            rhs2[j] += v * x_true[i];
                        }
                    }
                }
                solver.factor_solve(&mat2, &rhs2, &mut x).unwrap();
                let info2 = solver.last_gpu_info().unwrap();
                assert_eq!(info2.used_diag_refresh, 1);
                let max_err2 = x
                    .iter()
                    .zip(&x_true)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(max_err2 < 1e-6, "live GPU refresh max_err={max_err2:.3e}");
            }
            Err(SolverError::Unavailable(msg)) => {
                // Expected on CPU-only build hosts (no compiled CUDA plugin library).
                assert!(
                    msg.contains("fast_unsteady_gpu_agmg") || msg.contains("CUDA"),
                    "unexpected unavailable message: {msg}"
                );
            }
            Err(other) => panic!("unexpected error on GPU path: {other}"),
        }
    }

    /// Records what the solver hands to the plugin and solves a diagonal system, so the matrix a
    /// `solve` used can be told from a stale one. Stands in for the GPU handle.
    struct RecordingSession {
        diag_slots: Vec<usize>,
        calls: std::sync::Arc<Mutex<Vec<Vec<f64>>>>,
        hints: std::sync::Arc<Mutex<Vec<(bool, f64)>>>,
    }

    impl GpuSession for RecordingSession {
        fn analyze(
            &mut self,
            _n: i32,
            _row_ptr: &[i32],
            _col_idx: &[i32],
        ) -> Result<(), (FfiStatus, String)> {
            Ok(())
        }

        fn factor_solve(
            &mut self,
            values: &[f64],
            rhs: &[f64],
            x: &mut [f64],
            diag_only: bool,
            tol_scale: f64,
        ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
            self.hints.lock().unwrap().push((diag_only, tol_scale));
            for (i, &slot) in self.diag_slots.iter().enumerate() {
                x[i] = rhs[i] / values[slot];
            }
            self.calls.lock().unwrap().push(values.to_vec());
            Ok(CudaSolveInfo {
                converged: 1,
                iters: 1,
                ..CudaSolveInfo::default()
            })
        }
    }

    /// The partial-pattern loop calls `solve` with a new right-hand side after
    /// `factor_solve_analyzed` on the same matrix, as the `LinearSolver` contract allows (factor
    /// when the values change, then solve for each right-hand side). The GPU backend once cleared
    /// the matrix in `factor_solve` and failed that second call with "solve before factor". This
    /// test needs no GPU: a recording session stands in for the plugin handle and the matrix it
    /// receives on every call is compared with the one that was factored last.
    #[test]
    fn a_solve_after_factor_or_factor_solve_uses_the_last_factored_matrix_without_a_gpu() {
        let (mat, rhs, _) = synthetic_2d_spd(8, 8);
        let n = mat.pattern.n;
        let calls = std::sync::Arc::new(Mutex::new(Vec::new()));
        let hints = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut solver = GpuAmgSpdSolver {
            opts: GpuAmgOptions::default(),
            analyzed_n: n,
            analyzed_nnz: mat.values.len(),
            analyzed_key: Some(1),
            backend: ActiveBackend::Gpu {
                handle: Box::new(RecordingSession {
                    diag_slots: mat.pattern.row_ptr[..n].to_vec(),
                    calls: calls.clone(),
                    hints: hints.clone(),
                }),
                cached_values: Vec::new(),
                factored: false,
            },
            last_info: None,
            device: None,
            vram_request: None,
            pending_diag_only: false,
            pending_tol_scale: 1.0,
        };
        let diagonal_solution = |values: &[f64], rhs: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| rhs[i] / values[mat.pattern.row_ptr[i]])
                .collect()
        };
        let rhs2: Vec<f64> = rhs.iter().map(|v| 3.0 * v + 1.0).collect();
        let mut x = vec![0.0; n];
        let mut x2 = vec![0.0; n];

        // Nothing factored yet: a solve is out of order.
        assert!(matches!(
            solver.solve(&rhs, &mut x),
            Err(SolverError::OutOfOrder(_))
        ));

        // factor_solve, then a second right-hand side on the same matrix.
        solver.factor_solve(&mat, &rhs, &mut x).unwrap();
        assert_eq!(x, diagonal_solution(&mat.values, &rhs));
        solver
            .solve(&rhs2, &mut x2)
            .expect("solve after factor_solve must reuse the matrix");
        assert_eq!(x2, diagonal_solution(&mat.values, &rhs2));

        // New values: the solve that follows uses them, not the earlier matrix.
        let mut mat2 = mat.clone();
        for i in 0..n {
            let slot = mat2.pattern.row_ptr[i];
            mat2.values[slot] += 10.0;
        }
        solver.factor_solve(&mat2, &rhs, &mut x).unwrap();
        solver.solve(&rhs2, &mut x2).unwrap();
        assert_eq!(x2, diagonal_solution(&mat2.values, &rhs2));

        // factor then solve: the same rule.
        solver.factor(&mat).unwrap();
        solver.solve(&rhs2, &mut x2).unwrap();
        assert_eq!(x2, diagonal_solution(&mat.values, &rhs2));

        let seen = calls.lock().unwrap();
        assert_eq!(
            seen.len(),
            5,
            "one plugin call per factor_solve and per solve"
        );
        assert_eq!(seen[1], mat.values);
        assert_eq!(seen[3], mat2.values);
        assert_eq!(seen[4], mat.values);
        // The solves below record into `calls` again.
        drop(seen);
        assert_eq!(*hints.lock().unwrap(), vec![(false, 1.0); 5]);

        // A hint reaches exactly the next GPU solve and is then consumed.
        solver.hint_next_solve(true, 25.0);
        solver.factor_solve(&mat2, &rhs, &mut x).unwrap();
        solver.solve(&rhs2, &mut x2).unwrap();
        assert_eq!(x2, diagonal_solution(&mat2.values, &rhs2));
        assert_eq!(hints.lock().unwrap()[5..], [(true, 25.0), (false, 1.0)]);

        // A tolerance scale at or below 1 is never a tightening request.
        solver.hint_next_solve(false, 0.001);
        solver.solve(&rhs, &mut x).unwrap();
        assert_eq!(*hints.lock().unwrap().last().unwrap(), (false, 1.0));
    }

    /// The same check against the live plugin: runs on the GPU where one is present and passes
    /// where it is not (the test above covers the bookkeeping on every host).
    #[test]
    fn a_solve_after_factor_solve_reuses_the_matrix_on_the_gpu_path() {
        let (mat, rhs, x_true) = synthetic_2d_spd(32, 32);
        let mut solver = GpuAmgSpdSolver::with_vram_request(
            GpuAmgOptions {
                min_n: 0,
                tol: 1e-9,
                ..GpuAmgOptions::default()
            },
            None,
        );
        match solver.analyze(&mat.pattern) {
            Ok(()) => {
                let mut x = vec![0.0; mat.pattern.n];
                solver.factor_solve(&mat, &rhs, &mut x).unwrap();

                // A second right-hand side for the same matrix: A * (2 x_true), with no factor call.
                let rhs2: Vec<f64> = rhs.iter().map(|v| 2.0 * v).collect();
                let mut x2 = vec![0.0; mat.pattern.n];
                solver
                    .solve(&rhs2, &mut x2)
                    .expect("solve after factor_solve must reuse the matrix");
                let max_err = x2
                    .iter()
                    .zip(&x_true)
                    .map(|(a, b)| (a - 2.0 * b).abs())
                    .fold(0.0, f64::max);
                assert!(
                    max_err < 1e-6,
                    "solve after factor_solve max_err={max_err:.3e}"
                );
                assert!(solver.last_gpu_info().is_some(), "the solve ran on the GPU");
                eprintln!("gpu-live: solve after factor_solve max_err={max_err:.3e}");
            }
            Err(SolverError::Unavailable(_)) => {
                eprintln!("gpu-unavailable: no plugin on this host")
            }
            Err(other) => panic!("unexpected error on GPU path: {other}"),
        }
    }

    /// Stands in for a plugin that cannot run on this card or driver: every solve fails with the given
    /// status and message, as the plugin does when the file has no code for the card.
    struct UnusableSession {
        status: FfiStatus,
        message: &'static str,
    }

    impl GpuSession for UnusableSession {
        fn analyze(
            &mut self,
            _n: i32,
            _row_ptr: &[i32],
            _col_idx: &[i32],
        ) -> Result<(), (FfiStatus, String)> {
            Ok(())
        }

        fn factor_solve(
            &mut self,
            _values: &[f64],
            _rhs: &[f64],
            _x: &mut [f64],
            _diag_only: bool,
            _tol_scale: f64,
        ) -> Result<CudaSolveInfo, (FfiStatus, String)> {
            Err((self.status, self.message.to_owned()))
        }
    }

    /// A card or driver the plugin cannot run on stops the solve with the plugin's own message. The
    /// solver does not hand the system to the CPU AMG solver, does not write a solution, and fails
    /// again on the next call: there is no quiet switch to another solver. Needs no GPU.
    #[test]
    fn a_card_or_driver_the_plugin_cannot_run_on_stops_the_solve_and_never_falls_back() {
        let (mat, rhs, _) = synthetic_2d_spd(8, 8);
        let n = mat.pattern.n;
        let refused = |result: Result<(), SolverError>| match result {
            Err(SolverError::Unavailable(m) | SolverError::Backend(m)) => m,
            other => panic!("the solve must fail with the plugin's message: {other:?}"),
        };
        let cases = [
            (FfiStatus::NoDevice, "NVIDIA driver too old for this plugin"),
            (
                FfiStatus::Cuda,
                "GPU 'Test card' is not supported by this file",
            ),
        ];
        for (status, message) in cases {
            let mut solver = GpuAmgSpdSolver {
                opts: GpuAmgOptions::default(),
                analyzed_n: n,
                analyzed_nnz: mat.values.len(),
                analyzed_key: Some(1),
                backend: ActiveBackend::Gpu {
                    handle: Box::new(UnusableSession { status, message }),
                    cached_values: Vec::new(),
                    factored: false,
                },
                last_info: None,
                device: None,
                vram_request: None,
                pending_diag_only: false,
                pending_tol_scale: 1.0,
            };
            let mut x = vec![0.0; n];
            assert_eq!(refused(solver.factor_solve(&mat, &rhs, &mut x)), message);
            assert_eq!(
                refused(solver.solve(&rhs, &mut x)),
                message,
                "a second call fails too"
            );
            assert!(x.iter().all(|v| *v == 0.0), "no solution is written");
            assert!(solver.last_gpu_info().is_none());
        }
    }

    /// The plugin's "no device" status (no driver, an old driver, a card it has no code for) is the
    /// typed unavailable error, and the plugin's message reaches the caller unchanged.
    #[test]
    fn the_no_device_status_is_the_typed_unavailable_error_with_the_plugins_message() {
        let message = "GPU 'Test card' is not supported by this file";
        assert_eq!(
            GpuAmgSpdSolver::map_ffi_error(FfiStatus::NoDevice, message.to_owned()),
            SolverError::Unavailable(message.to_owned())
        );
        assert_eq!(
            GpuAmgSpdSolver::map_ffi_error(FfiStatus::Cuda, message.to_owned()),
            SolverError::Backend(message.to_owned())
        );
    }

    /// A GPU solve that stops at `max_iters` without meeting the tolerance is an error, never an
    /// answer: the plugin returns its not-converged status and the wrapper maps it to
    /// `SolverError::Backend`. Runs against the live plugin and passes where there is none.
    #[test]
    fn a_gpu_solve_that_misses_the_tolerance_is_an_error_not_an_answer() {
        let (mat, rhs, _x_true) = synthetic_2d_spd(32, 32);
        let mut solver = GpuAmgSpdSolver::with_vram_request(
            GpuAmgOptions {
                min_n: 0,
                tol: 1e-14,
                max_iters: 1,
                ..GpuAmgOptions::default()
            },
            None,
        );
        match solver.analyze(&mat.pattern) {
            Ok(()) => {
                let mut x = vec![0.0; mat.pattern.n];
                match solver.factor_solve(&mat, &rhs, &mut x) {
                    Err(SolverError::Backend(message)) => {
                        assert!(message.contains("did not converge"), "{message}");
                        eprintln!("gpu-live: a missed tolerance is an error: {message}");
                    }
                    other => {
                        panic!("a solve that misses the tolerance must be an error: {other:?}")
                    }
                }
            }
            Err(SolverError::Unavailable(_)) => {
                eprintln!("gpu-unavailable: no plugin on this host")
            }
            Err(other) => panic!("unexpected error on GPU path: {other}"),
        }
    }

    #[test]
    fn small_system_delegation_records_max_delegated_n() {
        let (mat, rhs, x_true) = synthetic_2d_spd(5, 5);
        let n = mat.pattern.n;
        let before = stats();
        let mut solver = GpuAmgSpdSolver::with_vram_request(
            GpuAmgOptions {
                min_n: n + 100,
                ..GpuAmgOptions::default()
            },
            None,
        );
        solver.analyze(&mat.pattern).unwrap();
        let mut x = vec![0.0; n];
        solver.factor_solve(&mat, &rhs, &mut x).unwrap();
        let err = x
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-8, "delegated solve err={err}");
        let after = stats();
        assert!(after.cpu_delegated_solves > before.cpu_delegated_solves);
        assert!(after.max_delegated_n >= n as u64, "{after:?}");
    }
}
