//! `fast-unsteady-accel-abi` backend implementation and live `wgpu` adapter probing.

use fast_unsteady_accel_abi::{
    ABI_VERSION, AccelError, AcceleratorKind, AccuracyTier, DeviceCapabilities, PluginDescriptor,
    UnsteadyAccelBackend,
};
#[cfg(feature = "gpu-wgpu")]
use fast_unsteady_accel_abi::{BandwidthTier, DeviceVendor};

/// Detailed metadata for one probed `wgpu` adapter.
#[derive(Debug, Clone)]
pub struct WgpuAdapterInfo {
    pub capabilities: DeviceCapabilities,
    pub backend_name: String,
    pub device_type_name: String,
    pub max_buffer_size: u64,
    pub max_storage_binding_size: u64,
    pub max_workgroups_per_dim: u32,
    pub supports_timestamps: bool,
}

/// Pure-Rust `wgpu` explicit Local-Inertial backend implementing [`UnsteadyAccelBackend`].
#[derive(Debug, Default, Clone, Copy)]
pub struct WgpuExplicitBackend;

impl WgpuExplicitBackend {
    pub const DESCRIPTOR: PluginDescriptor = PluginDescriptor {
        abi_version: ABI_VERSION,
        id: "wgpu-explicit-lia",
        display_name: "Pure-Rust wgpu AoSoA-32 Fixed64 Explicit LIA",
        kind: AcceleratorKind::Wgpu,
        accuracy_tier: AccuracyTier::FastExplicit,
        library_stem: "",
    };
}

impl UnsteadyAccelBackend for WgpuExplicitBackend {
    fn descriptor(&self) -> PluginDescriptor {
        Self::DESCRIPTOR
    }

    fn probe_devices(&self) -> Result<Vec<DeviceCapabilities>, AccelError> {
        let adapters = probe_wgpu_adapters()?;
        Ok(adapters.into_iter().map(|a| a.capabilities).collect())
    }
}

#[cfg(feature = "gpu-wgpu")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "gpu-wgpu")]
pub(crate) fn wgpu_init_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

#[cfg(feature = "gpu-wgpu")]
fn shared_instance() -> &'static wgpu::Instance {
    static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
    })
}

/// Probe all hardware `wgpu` compute adapters (sorted best-first: Vulkan/Metal > DX12, Discrete > Integrated).
#[cfg(feature = "gpu-wgpu")]
pub fn probe_wgpu_adapters() -> Result<Vec<WgpuAdapterInfo>, AccelError> {
    let _guard = wgpu_init_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let instance = shared_instance();
    let mut ranked: Vec<(u8, WgpuAdapterInfo)> = Vec::new();

    for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY)) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        let rank = adapter_priority(&info);
        ranked.push((rank, build_adapter_info(&adapter, &info)));
    }

    ranked.sort_by_key(|(rank, _)| *rank);
    Ok(ranked.into_iter().map(|(_, info)| info).collect())
}

/// Stub when compiled without `--features gpu-wgpu`.
#[cfg(not(feature = "gpu-wgpu"))]
pub fn probe_wgpu_adapters() -> Result<Vec<WgpuAdapterInfo>, AccelError> {
    Err(AccelError::Unavailable(
        "fast-unsteady-gpu-wgpu compiled without --features gpu-wgpu".into(),
    ))
}

#[cfg(feature = "gpu-wgpu")]
pub(crate) fn select_best_adapter() -> Result<(wgpu::Adapter, WgpuAdapterInfo), AccelError> {
    let _guard = wgpu_init_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let instance = shared_instance();
    let mut best: Option<(u8, wgpu::Adapter, WgpuAdapterInfo)> = None;

    for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY)) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        let rank = adapter_priority(&info);
        let parsed = build_adapter_info(&adapter, &info);
        if best.as_ref().is_none_or(|(best_rank, _, _)| rank < *best_rank) {
            best = Some((rank, adapter, parsed));
        }
    }

    if let Some((_, adapter, info)) = best {
        return Ok((adapter, info));
    }

    // Fallback to high-performance request_adapter in case enumerate_adapters was filtered.
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| AccelError::Unavailable(format!("no hardware wgpu adapter found: {e}")))?;

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(AccelError::Unavailable(format!(
            "only software wgpu adapter found ({})",
            info.name
        )));
    }
    let parsed = build_adapter_info(&adapter, &info);
    Ok((adapter, parsed))
}

#[cfg(feature = "gpu-wgpu")]
fn adapter_priority(info: &wgpu::AdapterInfo) -> u8 {
    // Prefer DiscreteGpu over IntegratedGpu, and Vulkan/Metal over DX12 (Vulkan exposes larger
    // max_buffer_size and native timestamps on Windows NVIDIA/AMD drivers).
    let dev_score: u8 = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 10,
        wgpu::DeviceType::VirtualGpu => 20,
        wgpu::DeviceType::Other => 30,
        wgpu::DeviceType::Cpu => 100,
    };
    let backend_score: u8 = match info.backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 0,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 4,
        _ => 6,
    };
    dev_score.saturating_add(backend_score)
}

#[cfg(feature = "gpu-wgpu")]
fn build_adapter_info(adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo) -> WgpuAdapterInfo {
    let features = adapter.features();
    let limits = adapter.limits();

    let vendor = match info.vendor {
        0x10de => DeviceVendor::Nvidia,
        0x1002 | 0x1022 => DeviceVendor::Amd,
        0x8086 => DeviceVendor::Intel,
        0x106b => DeviceVendor::Apple,
        _ => DeviceVendor::Other,
    };

    let unified_memory = info.device_type == wgpu::DeviceType::IntegratedGpu;
    let native_f64 = features.contains(wgpu::Features::SHADER_F64);
    let supports_timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);

    // Conservative VRAM estimate from reported max buffer allocation size.
    let vram_bytes = limits
        .max_buffer_size
        .max(limits.max_storage_buffer_binding_size);

    let bandwidth_tier = match (info.device_type, vendor) {
        (wgpu::DeviceType::DiscreteGpu, _) => BandwidthTier::Medium,
        (wgpu::DeviceType::IntegratedGpu, DeviceVendor::Apple) => BandwidthTier::High,
        (wgpu::DeviceType::IntegratedGpu, DeviceVendor::Amd) => BandwidthTier::Medium,
        (wgpu::DeviceType::IntegratedGpu, DeviceVendor::Intel) => BandwidthTier::Low,
        _ => BandwidthTier::Medium,
    };

    let capabilities = DeviceCapabilities {
        kind: AcceleratorKind::Wgpu,
        vendor,
        name: info.name.clone(),
        vram_bytes,
        unified_memory,
        native_f64,
        bandwidth_gb_s: None,
        bandwidth_tier,
    };

    WgpuAdapterInfo {
        capabilities,
        backend_name: format!("{:?}", info.backend),
        device_type_name: format!("{:?}", info.device_type),
        max_buffer_size: limits.max_buffer_size,
        max_storage_binding_size: limits.max_storage_buffer_binding_size,
        max_workgroups_per_dim: limits.max_compute_workgroups_per_dimension,
        supports_timestamps,
    }
}
