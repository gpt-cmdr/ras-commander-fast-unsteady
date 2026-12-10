//! [`LinearSolver`] implementation backed by the dynamically loaded MIT CUDA AGMG-FCG plugin,
//! with automatic CPU [`AmgSpdSolver`] delegation for tiny partial subgrids (`N < min_n`).
//!
//! Environment variables (read once on first default solver construction):
//!
//! | Variable | Default | Effect |
//! |---|---|---|
//! | `FAST_UNSTEADY_GPU_AMG_TOL` | `1e-9` | Relative residual stopping tolerance `||r||_2 / ||b||_2 <= tol`. |
//! | `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` | `100` | Maximum outer Krylov iterations per solve. |
//! | `FAST_UNSTEADY_GPU_AMG_MIN_N` | `4096` | Problems with `n < min_n` delegate to CPU `AmgSpdSolver`. |
//! | `FAST_UNSTEADY_GPU_AMG_DEVICE` | `0` | CUDA device ordinal. |
//! | `FAST_UNSTEADY_GPU_AMG_CYCLE` | `adaptive` | `adaptive` (`V-PCG` -> `K-top2 FCG(1)`), `v`, or `ktop2`. |
//! | `FAST_UNSTEADY_GPU_AMG_FP64` | `0` | `1` forces pure-FP64 smoothers instead of `MP-SafeF32-All`. |
//! | `FAST_UNSTEADY_GPU_AMG_BF16` | `0` | `1` stores the outer smoothers as BF16 edge weights and row masses. Read by the plugin when it creates a handle; ignored with `..._FP64`. |
//! | `FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS` | `20` | Timesteps to reuse frozen aggregation $\mathbf{P}$ via in-VRAM GPU Galerkin refresh (`0` = disable). |
//! | `FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB` | *(auto)* | Optional VRAM cap in MiB (intersected with `MemoryBudget`). |
//! | `FAST_UNSTEADY_GPU_AMG_LIB` | *(auto)* | Explicit path to `libfast_unsteady_gpu_agmg.{so,dll}`. |

use crate::backend::{CudaAgmgBackend, estimate_vram_bytes};
use crate::dw_vram::{GpuVramDwStats, vram_dw_stats};
use crate::loader::{
    AgmgLibrary, CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_V_PCG, CudaSolveConfig, CudaSolveInfo,
    FfiStatus, GpuHandle, PREC_FP64, PREC_MP_SAFE_F32_ALL,
};
use fast_unsteady_accel_abi::{ABI_VERSION, DeviceCapabilities, UnsteadyAccelBackend};
use fast_unsteady_linalg::amg::{AmgOptions, AmgSpdSolver};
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
    /// When true, uses pure FP64 smoothers instead of `MP-SafeF32-All`.
    pub use_fp64_smoothers: bool,
    /// Number of off-diagonal timesteps to reuse frozen aggregation $\mathbf{P}$ via atomic-free
    /// in-VRAM GPU Galerkin value refresh (`0` disables cross-step $\mathbf{P}$ reuse).
    pub freeze_steps: usize,
    /// Optional explicit VRAM cap in MiB (intersected with `MemoryBudget`).
    pub max_vram_mb: Option<usize>,
}

impl Default for GpuAmgOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_iters: 100,
            min_n: 4096,
            device_id: 0,
            cycle_mode: CYCLE_ADAPTIVE,
            use_fp64_smoothers: false,
            freeze_steps: 20,
            max_vram_mb: None,
        }
    }
}

impl GpuAmgOptions {
    /// Read options from environment variables, falling back to [`Self::default`].
    pub fn from_env() -> Self {
        let d = Self::default();
        let tol = std::env::var("FAST_UNSTEADY_GPU_AMG_TOL")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(d.tol);
        let max_iters = std::env::var("FAST_UNSTEADY_GPU_AMG_MAX_ITERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(d.max_iters);
        let min_n = std::env::var("FAST_UNSTEADY_GPU_AMG_MIN_N")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.min_n);
        let device_id = std::env::var("FAST_UNSTEADY_GPU_AMG_DEVICE")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|&v| v >= 0)
            .unwrap_or(d.device_id);
        let cycle_mode = std::env::var("FAST_UNSTEADY_GPU_AMG_CYCLE")
            .ok()
            .map(|v| match v.trim().to_ascii_lowercase().as_str() {
                "v" | "vpcg" | "v-pcg" => CYCLE_V_PCG,
                "k" | "ktop2" | "k-top2" | "fcg" => CYCLE_KTOP2_FCG1,
                _ => CYCLE_ADAPTIVE,
            })
            .unwrap_or(d.cycle_mode);
        let use_fp64_smoothers = std::env::var("FAST_UNSTEADY_GPU_AMG_FP64")
            .ok()
            .is_some_and(|v| {
                let s = v.trim();
                !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
            });
        let freeze_steps = std::env::var("FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(d.freeze_steps);
        let max_vram_mb = std::env::var("FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        Self {
            tol,
            max_iters,
            min_n,
            device_id,
            cycle_mode,
            use_fp64_smoothers,
            freeze_steps,
            max_vram_mb,
        }
    }
}

static OPTIONS: OnceLock<GpuAmgOptions> = OnceLock::new();

/// Set process-wide default GPU AMG options before the first default solver is constructed.
pub fn configure(options: GpuAmgOptions) -> Result<(), GpuAmgOptions> {
    OPTIONS.set(options).map_err(|_| *self::options())
}

/// Process-wide default GPU AMG options.
pub fn options() -> &'static GpuAmgOptions {
    OPTIONS.get_or_init(GpuAmgOptions::from_env)
}

/// Process-wide GPU AMG execution statistics (exposed in CLI JSON `engine_report`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuAmgStats {
    pub device_name: Option<String>,
    pub vram_bytes: u64,
    pub solves: u64,
    pub diag_refreshes: u64,
    pub galerkin_refreshes: u64,
    pub cpu_fallbacks: u64,
    pub total_iters: u64,
    pub gpu_solve_s: f64,
    pub vram_dw: GpuVramDwStats,
}

static DEVICE_META: Mutex<Option<(String, u64)>> = Mutex::new(None);
static STAT_SOLVES: AtomicU64 = AtomicU64::new(0);
static STAT_DIAG_REFRESHES: AtomicU64 = AtomicU64::new(0);
static STAT_GALERKIN_REFRESHES: AtomicU64 = AtomicU64::new(0);
static STAT_CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_TOTAL_ITERS: AtomicU64 = AtomicU64::new(0);
static STAT_GPU_SOLVE_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_device_meta(dev: &DeviceCapabilities) {
    let mut guard = DEVICE_META.lock().unwrap();
    *guard = Some((dev.name.clone(), dev.vram_bytes));
}

fn record_device(dev: &DeviceCapabilities) {
    record_device_meta(dev);
}

fn record_gpu_solve(info: &CudaSolveInfo) {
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
}

fn record_cpu_fallback() {
    STAT_CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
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
    GpuAmgStats {
        device_name,
        vram_bytes,
        solves: STAT_SOLVES.load(Ordering::Relaxed),
        diag_refreshes: STAT_DIAG_REFRESHES.load(Ordering::Relaxed),
        galerkin_refreshes: STAT_GALERKIN_REFRESHES.load(Ordering::Relaxed),
        cpu_fallbacks: STAT_CPU_FALLBACKS.load(Ordering::Relaxed),
        total_iters: STAT_TOTAL_ITERS.load(Ordering::Relaxed),
        gpu_solve_s: STAT_GPU_SOLVE_NS.load(Ordering::Relaxed) as f64 * 1e-9,
        vram_dw: vram_dw_stats(),
    }
}

enum ActiveBackend {
    None,
    Cpu(Box<AmgSpdSolver>),
    Gpu {
        handle: GpuHandle,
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
}

impl Default for GpuAmgSpdSolver {
    fn default() -> Self {
        Self::with_options(*options())
    }
}

impl GpuAmgSpdSolver {
    pub fn with_options(opts: GpuAmgOptions) -> Self {
        Self {
            opts,
            analyzed_n: 0,
            analyzed_nnz: 0,
            analyzed_key: None,
            backend: ActiveBackend::None,
            last_info: None,
            device: None,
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
        handle: &mut GpuHandle,
        values: &[f64],
        rhs: &[f64],
        x: &mut [f64],
    ) -> Result<CudaSolveInfo, SolverError> {
        let _t = spd_reuse::timer("gpu_amg.factor_solve");
        let info = handle
            .factor_solve(values, rhs, x)
            .map_err(|(s, m)| Self::map_ffi_error(s, m))?;
        record_gpu_solve(&info);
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

impl LinearSolver for GpuAmgSpdSolver {
    fn name(&self) -> &'static str {
        "gpu-amg-spd"
    }

    fn analyze(&mut self, pattern: &CsrPattern) -> Result<(), SolverError> {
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

        let mut handle = match std::mem::replace(&mut self.backend, ActiveBackend::None) {
            ActiveBackend::Gpu { handle, .. } => handle,
            _ => {
                let cfg = CudaSolveConfig {
                    abi_version: ABI_VERSION,
                    device_id: self.opts.device_id,
                    max_vram_bytes: vram_cap,
                    tol: self.opts.tol,
                    max_iters: self.opts.max_iters.min(i32::MAX as usize) as i32,
                    cycle_mode: self.opts.cycle_mode,
                    precision_mode: if self.opts.use_fp64_smoothers {
                        PREC_FP64
                    } else {
                        PREC_MP_SAFE_F32_ALL
                    },
                    freeze_steps: self.opts.freeze_steps.min(i32::MAX as usize) as i32,
                    ..CudaSolveConfig::default()
                };
                lib.create(&cfg)
                    .map_err(|(s, m)| Self::map_ffi_error(s, m))?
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
        match &mut self.backend {
            ActiveBackend::None => Err(SolverError::OutOfOrder("solve before analyze")),
            ActiveBackend::Cpu(cpu) => {
                record_cpu_fallback();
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
                let info = Self::run_gpu_factor_solve(handle, cached_values, rhs, x)?;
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
        match &mut self.backend {
            ActiveBackend::None => Err(SolverError::OutOfOrder("factor_solve before analyze")),
            ActiveBackend::Cpu(cpu) => {
                record_cpu_fallback();
                cpu.factor_solve(matrix, rhs, x)
            }
            ActiveBackend::Gpu {
                handle,
                cached_values,
                factored,
            } => {
                // Zero-copy direct dispatch to GPU plugin; mark `factored = false` so a standalone
                // `solve()` afterward cannot accidentally use stale `cached_values`.
                cached_values.clear();
                *factored = false;
                let info = Self::run_gpu_factor_solve(handle, &matrix.values, rhs, x)?;
                self.last_info = Some(info);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let before = stats().cpu_fallbacks;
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
        assert!(stats().cpu_fallbacks > before);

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
                // Live GPU plugin is present (e.g. desktop GPU workstation)! Verify full solve + O(N) diag refresh.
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
                // Expected on CPU-only build hosts (e.g. workstation CPU host without compiled CUDA DLL).
                assert!(
                    msg.contains("fast_unsteady_gpu_agmg") || msg.contains("CUDA"),
                    "unexpected unavailable message: {msg}"
                );
            }
            Err(other) => panic!("unexpected error on GPU path: {other}"),
        }
    }
}
