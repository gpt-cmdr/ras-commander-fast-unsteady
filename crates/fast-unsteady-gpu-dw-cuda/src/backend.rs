//! [`UnsteadyAccelBackend`] implementation for the MIT CUDA Multi-Level AGMG-FCG plugin.

use crate::loader::{AgmgLibrary, CudaDeviceInfo, LIBRARY_STEM};
use fast_unsteady_accel_abi::{
    ABI_VERSION, AccelError, AcceleratorKind, AccuracyTier, BandwidthTier, DeviceCapabilities,
    DeviceVendor, MemoryBudget, PluginDescriptor, UnsteadyAccelBackend,
};

/// Static plugin descriptor registered with `fast-unsteady-accel-abi`.
pub const PLUGIN_DESCRIPTOR: PluginDescriptor = PluginDescriptor {
    abi_version: ABI_VERSION,
    id: "cuda-dw-agmg",
    display_name: "MIT CUDA Multi-Level AGMG-FCG",
    kind: AcceleratorKind::Cuda,
    accuracy_tier: AccuracyTier::L2Parity,
    library_stem: LIBRARY_STEM,
};

/// Conservative VRAM requirement estimate (bytes) for uploading a 2D SPD AGMG hierarchy
/// with `n` cells and `upper_nnz` upper-triangle entries (`C_op <= 1.6`, `C_grid <= 1.4`,
/// `MP-SafeF32-All` + `K-top2` workspaces).
///
/// At `N = 500,000` (`upper_nnz ≈ 1.4M`), yields ~265 MiB (conservatively above the
/// 164 MiB measured on GTX 1660 Ti so [`MemoryBudget`] admits safely before calling CUDA).
pub fn estimate_vram_bytes(n: usize, upper_nnz: usize) -> u64 {
    let n = n as u64;
    let full_nnz = (upper_nnz as u64).saturating_mul(2);
    // ~360 B/cell across hierarchy + outer Krylov + ~48 B/nnz across FP64 + FP32 normalized CSR.
    n.saturating_mul(360)
        .saturating_add(full_nnz.saturating_mul(48))
        .saturating_add(4 << 20) // +4 MiB fixed overhead for coarsest Cholesky & stream state
}

/// Convert a C ABI [`CudaDeviceInfo`] snapshot into [`DeviceCapabilities`].
pub fn device_capabilities_from_info(info: &CudaDeviceInfo) -> DeviceCapabilities {
    let bw = if info.peak_bandwidth_gb_s.is_finite() && info.peak_bandwidth_gb_s > 0.0 {
        Some(info.peak_bandwidth_gb_s as f32)
    } else {
        None
    };
    let tier = bw.map_or(BandwidthTier::Medium, BandwidthTier::from_gb_s);
    DeviceCapabilities {
        kind: AcceleratorKind::Cuda,
        vendor: DeviceVendor::Nvidia,
        name: info.name_string(),
        vram_bytes: info.total_vram_bytes,
        unified_memory: info.unified_memory != 0,
        native_f64: info.native_f64 != 0,
        bandwidth_gb_s: bw,
        bandwidth_tier: tier,
    }
}

/// Dynamically loaded CUDA AGMG accelerator backend.
#[derive(Debug, Clone, Copy)]
pub struct CudaAgmgBackend {
    device_id: i32,
}

impl Default for CudaAgmgBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaAgmgBackend {
    pub const fn new() -> Self {
        Self { device_id: 0 }
    }

    pub const fn with_device(device_id: i32) -> Self {
        Self { device_id }
    }

    /// Compute the effective VRAM cap in bytes for `device`, intersected with an optional user cap.
    pub fn effective_vram_cap(device: &DeviceCapabilities, max_vram_mb: Option<usize>) -> u64 {
        let budget = MemoryBudget::for_device(device).usable_bytes();
        match max_vram_mb {
            Some(mb) => budget.min((mb as u64).saturating_mul(1 << 20)),
            None => budget,
        }
    }
}

impl UnsteadyAccelBackend for CudaAgmgBackend {
    fn descriptor(&self) -> PluginDescriptor {
        PLUGIN_DESCRIPTOR
    }

    fn probe_devices(&self) -> Result<Vec<DeviceCapabilities>, AccelError> {
        self.descriptor().validate_abi()?;
        let lib = AgmgLibrary::global()?;
        let info = lib.probe(self.device_id)?;
        Ok(vec![device_capabilities_from_info(&info)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_and_vram_estimator_are_sane() {
        let backend = CudaAgmgBackend::new();
        let desc = backend.descriptor();
        assert_eq!(desc.abi_version, ABI_VERSION);
        assert_eq!(desc.kind, AcceleratorKind::Cuda);
        assert_eq!(desc.accuracy_tier, AccuracyTier::L2Parity);
        assert_eq!(desc.library_stem, "fast_unsteady_gpu_agmg");
        assert!(desc.validate_abi().is_ok());

        // 500k 2D DW (~1.5M upper nnz) fits comfortably inside a 6 GiB GTX 1660 Ti budget.
        let est_500k = estimate_vram_bytes(500_000, 1_500_000);
        assert!(
            est_500k > 150 << 20 && est_500k < 450 << 20,
            "est={est_500k}"
        );

        let gtx1660ti = DeviceCapabilities {
            kind: AcceleratorKind::Cuda,
            vendor: DeviceVendor::Nvidia,
            name: "NVIDIA GeForce GTX 1660 Ti".into(),
            vram_bytes: 6144 << 20,
            unified_memory: false,
            native_f64: true,
            bandwidth_gb_s: Some(288.0),
            bandwidth_tier: BandwidthTier::from_gb_s(288.0),
        };
        assert!(gtx1660ti.supports_unsteady_l2_dw());
        assert!(backend.can_admit(&gtx1660ti, est_500k).is_ok());
        assert_eq!(
            CudaAgmgBackend::effective_vram_cap(&gtx1660ti, Some(512)),
            512 << 20
        );
    }
}
