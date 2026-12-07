//! Pure-Rust `wgpu` `AoSoA-32` `Fixed64` explicit 2D subgrid Local-Inertial engine (`P08`).
//!
//! Architectural properties:
//! - **Zero default dependency leak**: `wgpu` is strictly opt-in behind `--features gpu-wgpu`.
//! - **Hilbert spatial renumbering** at upload time with exact `orig_to_gpu` / `gpu_to_orig` maps.
//! - **Warp-coalesced `AoSoA-32` subgrid HTABs** packed per 32-lane warp with `u8` segment hints.
//! - **`Fixed64` (`vec2<u32>`, `2^-16 ft^3` quantum + local-datum `f32` stage)** achieving exact
//!   (`0.00e+00`) pairwise mass conservation with zero `SHADER_F64` hardware requirement.
//! - **Conservative GPU positivity-preserving outflow flux limiter** guaranteeing `V >= 0` with
//!   exact global volume conservation during aggressive wetting and drying.

pub mod backend;
pub mod layout;
#[cfg(feature = "gpu-wgpu")]
pub mod shaders;
pub mod solver;

pub use backend::{WgpuAdapterInfo, WgpuExplicitBackend, probe_wgpu_adapters};
pub use fast_unsteady_accel_abi::{
    AccelError, AcceleratorKind, AccuracyTier, DeviceCapabilities, MemoryBudget,
    UnsteadyAccelBackend,
};
pub use layout::{
    AoSoA32Packed, DEFAULT_GRAVITY_FT_S2, GpuBatchReport, GpuBoundaryTerm, GpuMeshInput,
    GpuSolverConfig, GpuSolverInfo, HilbertPermutation, MANNING_ENGLISH_SCALE, VOLUME_QUANTUM_INV,
    VOLUME_QUANTUM_SCALE, fixed64_to_u64, fixed64_to_volume_ft3, pack_aosoa32_warps,
    volume_ft3_to_fixed64, xy_to_hilbert,
};
pub use solver::WgpuExplicitSolver;
