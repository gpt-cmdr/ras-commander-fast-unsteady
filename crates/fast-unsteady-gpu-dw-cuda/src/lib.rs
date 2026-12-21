//! Zero-dependency MIT CUDA Multi-Level AGMG-FCG `LinearSolver` plugin for `fast-unsteady`.
//!
//! Keeps the base solver 100% pure MIT Rust with zero CUDA SDK linkage at build time. At run time,
//! [`loader::AgmgLibrary`] dynamically loads the companion MIT CUDA shared library
//! (`libfast_unsteady_gpu_agmg.so` on Linux, `fast_unsteady_gpu_agmg.dll` on Windows) using
//! platform `dlopen`/`LoadLibraryW` FFI with zero external Cargo dependencies.
//!
//! Key guarantees for strict regulatory-grade L2 ($\le 0.01\text{ ft}$) parity:
//! - Full FP64 unscaled Notay double-pairwise aggregation, residuals, Krylov, and coarsest Cholesky.
//! - `MP-SafeF32-All` row-normalized FP32 smoothers (immune to FP32 diagonal absorption at $10^{16}\times$ contrast).
//! - Automatic $O(N)$ in-VRAM coarse-diagonal refresh when off-diagonals are bitwise unchanged.
//! - Adaptive cycle switching (`V-cycle PCG` default $\to$ `K-top2 + cheb4k3 FCG(1)` on stiff meshes).
//! - Strict [`fast_unsteady_accel_abi::MemoryBudget`] VRAM cap enforcement.
//! - Automatic CPU [`fast_unsteady_linalg::amg::AmgSpdSolver`] delegation for tiny partial subgrids
//!   with $N < \text{FAST\_UNSTEADY\_GPU\_AMG\_MIN\_N}$ (default `4096`).

pub mod backend;
pub mod devices;
pub mod dw_vram;
pub mod ensemble;
pub mod loader;
pub mod solver;
pub mod swe_vram;
pub mod vram;

pub use backend::{CudaAgmgBackend, PLUGIN_DESCRIPTOR, estimate_vram_bytes};
pub use devices::{
    SessionDeviceReport, SessionDevices, last_session_device, session_device_reports,
    set_session_devices,
};
pub use dw_vram::{
    DRY_STEP_REFRESH_KIND, DryStepMode, DwVramCurveNumber, DwVramMeshInput, DwVramStepInput,
    GpuVramDwSession, GpuVramDwStats, VelocityEnvelopeMode, record_velocity_envelope_mode,
    vram_dw_available, vram_dw_env_enabled, vram_dw_env_forced, vram_dw_stats,
};
pub use ensemble::{
    CudaEnsConfig, CudaEnsHierarchyInfo, CudaEnsSolveInfo, ENS_ABI_VERSION, ENS_MAX_BATCH,
    EnsLayout, EnsembleSolver,
};
pub use loader::{
    AgmgLibrary, CudaDeviceInfo, CudaDwConfig, CudaDwDeviceStats, CudaDwFluxBc, CudaDwMeshDesc,
    CudaDwNormalDepthBc, CudaDwSolverStats, CudaDwStageBc, CudaDwStepInput, CudaDwStepOutput,
    CudaHierarchyStats, CudaSolveConfig, CudaSolveInfo, CudaSweBoundaryFace, CudaSweStepOutput,
    FfiStatus, LIBRARY_STEM, SWE_BC_CONNECTION, SWE_BC_FLOW, SWE_BC_NORMAL, SWE_BC_STAGE,
    concurrent_sessions, set_concurrent_sessions,
};
pub use solver::{GpuAmgOptions, GpuAmgSpdSolver, GpuAmgStats, configure, options, stats};
pub use swe_vram::{
    GpuVramSweSession, GpuVramSweStats, SweVramControls, SweVramMesh, SweVramState,
    vram_swe_available, vram_swe_stats,
};
pub use vram::{VRAM_RESIDENT_ENV, vram_resident_request, vram_resident_request_in};

use fast_unsteady_accel_abi::{AccelError, DeviceCapabilities, UnsteadyAccelBackend};

/// Probe the primary CUDA device via the dynamically loaded AGMG plugin.
pub fn probe_device() -> Result<DeviceCapabilities, AccelError> {
    let backend = CudaAgmgBackend::new();
    let devices = backend.probe_devices()?;
    devices
        .into_iter()
        .next()
        .ok_or_else(|| AccelError::Unavailable("no CUDA device reported by GPU AGMG plugin".into()))
}
