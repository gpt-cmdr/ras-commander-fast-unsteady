//! Zero-GPU-dependency accelerator plugin ABI for `fast-unsteady`.
//!
//! Keeps the base solver 100% pure MIT Rust with zero CUDA/HIP/Vulkan SDK linkage while defining
//! the shared types, UMA-safe memory admission guard, and plugin descriptor trait needed by
//! dynamically loaded Stage 2+ GPU solver plugins (`P06` L2 DW, `P08` explicit LIA/SWE).

use std::fmt;

/// ABI contract version checked before invoking any dynamically loaded accelerator plugin.
pub const ABI_VERSION: u32 = 1;

/// Minimum memory bandwidth (GB/s) required for an accelerator to outperform CPU AVX-512 on
/// DRAM-bandwidth-bound 2D hydraulic unsteady solvers.
pub const MIN_UNSTEADY_BANDWIDTH_GB_S: f32 = 120.0;

/// User-facing or automatic accelerator selection (`--accelerator auto|cpu|cuda|hip|wgpu`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AcceleratorKind {
    /// Select the fastest eligible backend for the requested accuracy tier, falling back to CPU.
    #[default]
    Auto,
    /// Pure-Rust CPU engine (always available; required for L1 strict mode).
    Cpu,
    /// NVIDIA CUDA SIMT plugin (discrete P2200/RTX/A100/H100).
    Cuda,
    /// AMD ROCm/HIP plugin (e.g., Strix Halo unified iGPU, MI-series).
    Hip,
    /// Cross-vendor WebGPU / Metal / Vulkan compute plugin (e.g., Apple M4 Max, AMD/Intel).
    Wgpu,
}

impl AcceleratorKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "cuda" => Some(Self::Cuda),
            "hip" => Some(Self::Hip),
            "wgpu" => Some(Self::Wgpu),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Wgpu => "wgpu",
        }
    }
}

impl fmt::Display for AcceleratorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware vendor reported by a probed compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceVendor {
    Cpu,
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
}

/// Coarse DRAM/VRAM bandwidth tier governing unsteady-solver viability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BandwidthTier {
    /// < 100 GB/s (e.g., dual-channel DDR4 or Intel 11th Gen UHD 750 / Iris Xe shared RAM).
    Low,
    /// 100–400 GB/s (e.g., Quadro P2200, GTX 1660 Ti, AMD Strix Halo).
    Medium,
    /// 400–1000 GB/s (e.g., Apple M4 Max, RTX 4080).
    High,
    /// > 1000 GB/s (e.g., A100, H100, RTX 4090/5090).
    Ultra,
}

impl BandwidthTier {
    pub fn from_gb_s(gb_s: f32) -> Self {
        if gb_s >= 1000.0 {
            Self::Ultra
        } else if gb_s >= 400.0 {
            Self::High
        } else if gb_s >= 100.0 {
            Self::Medium
        } else {
            Self::Low
        }
    }
}

/// Accuracy tier guaranteed by a solver backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccuracyTier {
    /// Bit-for-bit identical to strict reference CPU execution.
    L1Bitwise,
    /// Semi-implicit accuracy tier, evaluated against a retained HEC-RAS reference for each backend and plan.
    L2Parity,
    /// Explicit / fast-mode parity within <= 0.10 ft WSE on smooth floodplains.
    FastExplicit,
}

/// Hardware capabilities reported by an accelerator plugin for one candidate device.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceCapabilities {
    pub kind: AcceleratorKind,
    pub vendor: DeviceVendor,
    pub name: String,
    /// Total VRAM for discrete GPUs, or total unified RAM for UMA devices.
    pub vram_bytes: u64,
    /// True when the device shares host system memory (e.g., Intel iGPU, Strix Halo, Apple Silicon).
    pub unified_memory: bool,
    /// True when hardware supports native IEEE-754 `f64` compute instructions.
    pub native_f64: bool,
    /// Measured or nominal memory bandwidth in GB/s, when known.
    pub bandwidth_gb_s: Option<f32>,
    pub bandwidth_tier: BandwidthTier,
}

impl DeviceCapabilities {
    /// Returns true when the device is viable for DRAM-bound L2 semi-implicit 2D DW plugins (`P06`).
    ///
    /// Explicitly rejects low-bandwidth shared-DDR4 iGPUs (e.g., Intel 11th Gen UHD 750 / Iris Xe)
    /// where sharing host DDR4 with no native FP64 yields no speedup over CPU AVX-512.
    pub fn supports_unsteady_l2_dw(&self) -> bool {
        if self.kind == AcceleratorKind::Cpu {
            return true;
        }
        if !self.native_f64 {
            return false;
        }
        self.meets_bandwidth_floor()
    }

    /// Returns true when the device is viable for explicit local-inertial / FV SWE plugins (`P08`),
    /// which can use emulated FP64 (double-single) volume accumulation on high-bandwidth GPUs
    /// lacking native FP64 (e.g., Apple M4 Max via `wgpu`).
    pub fn supports_unsteady_explicit(&self) -> bool {
        if self.kind == AcceleratorKind::Cpu {
            return true;
        }
        self.meets_bandwidth_floor()
    }

    fn meets_bandwidth_floor(&self) -> bool {
        if let Some(gb_s) = self.bandwidth_gb_s {
            gb_s >= MIN_UNSTEADY_BANDWIDTH_GB_S
        } else {
            self.bandwidth_tier >= BandwidthTier::Medium
        }
    }
}

/// Reason a device allocation request was rejected by [`MemoryBudget::admit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetExceeded {
    pub required_bytes: u64,
    pub usable_bytes: u64,
    pub unified_memory: bool,
}

impl fmt::Display for BudgetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.unified_memory { "UMA" } else { "VRAM" };
        write!(
            f,
            "{kind} memory budget exceeded: requested {} MiB, usable {} MiB",
            self.required_bytes / (1 << 20),
            self.usable_bytes / (1 << 20),
        )
    }
}

impl std::error::Error for BudgetExceeded {}

/// Device memory admission guard with stricter headroom on unified-memory (UMA) systems so GPU
/// residency cannot starve the host OS or CPU 1D/structure coupling state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryBudget {
    pub total_bytes: u64,
    /// Fixed bytes reserved for driver, display, OS, and host coupling buffers.
    pub reserve_bytes: u64,
    /// Maximum fraction of `total_bytes` usable by the solver (clamped to `[0.0, 1.0]`).
    pub max_fraction: f64,
    pub unified_memory: bool,
}

impl MemoryBudget {
    /// Conservative default reserve for discrete VRAM (512 MiB).
    pub const DISCRETE_RESERVE_BYTES: u64 = 512 << 20;
    /// Conservative default reserve for unified memory (4 GiB for OS + host solver).
    pub const UMA_RESERVE_BYTES: u64 = 4 << 30;
    /// Default fraction cap for discrete VRAM (80%).
    pub const DISCRETE_MAX_FRACTION: f64 = 0.80;
    /// Default fraction cap for unified memory (50%).
    pub const UMA_MAX_FRACTION: f64 = 0.50;

    /// Construct a default UMA-aware budget from probed device capabilities.
    pub fn for_device(device: &DeviceCapabilities) -> Self {
        if device.unified_memory {
            Self {
                total_bytes: device.vram_bytes,
                reserve_bytes: Self::UMA_RESERVE_BYTES,
                max_fraction: Self::UMA_MAX_FRACTION,
                unified_memory: true,
            }
        } else {
            Self {
                total_bytes: device.vram_bytes,
                reserve_bytes: Self::DISCRETE_RESERVE_BYTES,
                max_fraction: Self::DISCRETE_MAX_FRACTION,
                unified_memory: false,
            }
        }
    }

    /// Effective usable bytes after applying both `reserve_bytes` and `max_fraction`.
    pub fn usable_bytes(&self) -> u64 {
        let fraction = if self.max_fraction.is_finite() {
            self.max_fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let after_reserve = self.total_bytes.saturating_sub(self.reserve_bytes);
        let by_fraction = (self.total_bytes as f64 * fraction) as u64;
        after_reserve.min(by_fraction)
    }

    /// Admit an allocation of `required_bytes`, returning remaining headroom on success.
    pub fn admit(&self, required_bytes: u64) -> Result<u64, BudgetExceeded> {
        let usable = self.usable_bytes();
        if required_bytes <= usable {
            Ok(usable - required_bytes)
        } else {
            Err(BudgetExceeded {
                required_bytes,
                usable_bytes: usable,
                unified_memory: self.unified_memory,
            })
        }
    }
}

/// Static metadata advertised by a compiled-in or dynamically loaded accelerator plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginDescriptor {
    pub abi_version: u32,
    pub id: &'static str,
    pub display_name: &'static str,
    pub kind: AcceleratorKind,
    pub accuracy_tier: AccuracyTier,
    /// Shared library base name without platform prefix/extension (e.g. `"fast_unsteady_gpu_dw_l2"`).
    pub library_stem: &'static str,
}

impl PluginDescriptor {
    pub fn validate_abi(&self) -> Result<(), AccelError> {
        if self.abi_version == ABI_VERSION {
            Ok(())
        } else {
            Err(AccelError::AbiVersionMismatch {
                expected: ABI_VERSION,
                found: self.abi_version,
            })
        }
    }
}

/// Errors produced during plugin discovery, capability probing, or memory admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccelError {
    AbiVersionMismatch { expected: u32, found: u32 },
    Unavailable(String),
    BudgetExceeded(BudgetExceeded),
    Backend(String),
}

impl From<BudgetExceeded> for AccelError {
    fn from(value: BudgetExceeded) -> Self {
        Self::BudgetExceeded(value)
    }
}

impl fmt::Display for AccelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiVersionMismatch { expected, found } => {
                write!(
                    f,
                    "accelerator plugin ABI mismatch: expected v{expected}, found v{found}"
                )
            }
            Self::Unavailable(msg) => write!(f, "accelerator unavailable: {msg}"),
            Self::BudgetExceeded(err) => write!(f, "{err}"),
            Self::Backend(msg) => write!(f, "accelerator backend error: {msg}"),
        }
    }
}

impl std::error::Error for AccelError {}

/// Thin trait implemented by CPU fallback and Stage 2+ dynamically loaded GPU plugins.
pub trait UnsteadyAccelBackend: Send + Sync {
    /// Static metadata describing this backend plugin.
    fn descriptor(&self) -> PluginDescriptor;

    /// Probe available devices supported by this plugin.
    fn probe_devices(&self) -> Result<Vec<DeviceCapabilities>, AccelError>;

    /// Compute the memory budget policy for a probed device.
    fn memory_budget(&self, device: &DeviceCapabilities) -> MemoryBudget {
        MemoryBudget::for_device(device)
    }

    /// Check whether `required_bytes` of resident SoA mesh, HTAB, and solver state fits on `device`.
    fn can_admit(
        &self,
        device: &DeviceCapabilities,
        required_bytes: u64,
    ) -> Result<u64, AccelError> {
        self.descriptor().validate_abi()?;
        self.memory_budget(device)
            .admit(required_bytes)
            .map_err(AccelError::from)
    }
}

/// Always-available pure-Rust CPU backend descriptor.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuFallbackBackend;

impl CpuFallbackBackend {
    pub const DESCRIPTOR: PluginDescriptor = PluginDescriptor {
        abi_version: ABI_VERSION,
        id: "cpu-builtin",
        display_name: "Pure-Rust CPU Solver",
        kind: AcceleratorKind::Cpu,
        accuracy_tier: AccuracyTier::L1Bitwise,
        library_stem: "",
    };
}

impl UnsteadyAccelBackend for CpuFallbackBackend {
    fn descriptor(&self) -> PluginDescriptor {
        Self::DESCRIPTOR
    }

    fn probe_devices(&self) -> Result<Vec<DeviceCapabilities>, AccelError> {
        Ok(vec![DeviceCapabilities {
            kind: AcceleratorKind::Cpu,
            vendor: DeviceVendor::Cpu,
            name: "Host CPU".into(),
            vram_bytes: 0,
            unified_memory: true,
            native_f64: true,
            bandwidth_gb_s: None,
            bandwidth_tier: BandwidthTier::Low,
        }])
    }

    fn can_admit(
        &self,
        _device: &DeviceCapabilities,
        _required_bytes: u64,
    ) -> Result<u64, AccelError> {
        self.descriptor().validate_abi()?;
        Ok(u64::MAX)
    }
}

/// Select the best matching backend from `candidates` for a requested [`AcceleratorKind`],
/// [`AccuracyTier`], and `required_bytes` of resident state.
pub fn select_backend<'a>(
    candidates: &'a [&'a dyn UnsteadyAccelBackend],
    requested: AcceleratorKind,
    required_tier: AccuracyTier,
    required_bytes: u64,
) -> Result<(&'a dyn UnsteadyAccelBackend, DeviceCapabilities), AccelError> {
    let mut best: Option<(&'a dyn UnsteadyAccelBackend, DeviceCapabilities, u32)> = None;
    for &backend in candidates {
        let desc = backend.descriptor();
        if desc.validate_abi().is_err() {
            continue;
        }
        if requested != AcceleratorKind::Auto && desc.kind != requested {
            continue;
        }
        if required_tier == AccuracyTier::L1Bitwise && desc.accuracy_tier != AccuracyTier::L1Bitwise
        {
            continue;
        }
        let Ok(devices) = backend.probe_devices() else {
            continue;
        };
        for device in devices {
            let eligible = match required_tier {
                AccuracyTier::L1Bitwise => device.kind == AcceleratorKind::Cpu,
                AccuracyTier::L2Parity => device.supports_unsteady_l2_dw(),
                AccuracyTier::FastExplicit => device.supports_unsteady_explicit(),
            };
            if !eligible {
                continue;
            }
            if backend.can_admit(&device, required_bytes).is_err() {
                continue;
            }
            let score = match device.kind {
                AcceleratorKind::Cpu => 0,
                _ => match device.bandwidth_tier {
                    BandwidthTier::Low => 1,
                    BandwidthTier::Medium => 10,
                    BandwidthTier::High => 20,
                    BandwidthTier::Ultra => 30,
                },
            };
            if best.as_ref().is_none_or(|(_, _, s)| score > *s) {
                best = Some((backend, device, score));
            }
        }
    }
    best.map(|(b, d, _)| (b, d)).ok_or_else(|| {
        AccelError::Unavailable(format!(
            "no eligible {requested} backend for {required_tier:?} ({} MiB required)",
            required_bytes / (1 << 20)
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockPlugin {
        descriptor: PluginDescriptor,
        devices: Vec<DeviceCapabilities>,
    }

    impl UnsteadyAccelBackend for MockPlugin {
        fn descriptor(&self) -> PluginDescriptor {
            self.descriptor
        }

        fn probe_devices(&self) -> Result<Vec<DeviceCapabilities>, AccelError> {
            Ok(self.devices.clone())
        }
    }

    #[test]
    fn parses_accelerator_kinds() {
        for (input, expected) in [
            ("auto", AcceleratorKind::Auto),
            ("CPU", AcceleratorKind::Cpu),
            ("cuda", AcceleratorKind::Cuda),
            ("hip", AcceleratorKind::Hip),
            ("wgpu", AcceleratorKind::Wgpu),
        ] {
            assert_eq!(AcceleratorKind::parse(input), Some(expected));
        }
        assert_eq!(AcceleratorKind::parse("opencl"), None);
    }

    #[test]
    fn rejects_low_bandwidth_igpu_for_unsteady() {
        let uhd750 = DeviceCapabilities {
            kind: AcceleratorKind::Wgpu,
            vendor: DeviceVendor::Intel,
            name: "Intel UHD Graphics 750".into(),
            vram_bytes: 32 << 30,
            unified_memory: true,
            native_f64: false,
            bandwidth_gb_s: Some(51.2),
            bandwidth_tier: BandwidthTier::from_gb_s(51.2),
        };
        assert_eq!(uhd750.bandwidth_tier, BandwidthTier::Low);
        assert!(!uhd750.supports_unsteady_l2_dw());
        assert!(!uhd750.supports_unsteady_explicit());

        let m4_max = DeviceCapabilities {
            kind: AcceleratorKind::Wgpu,
            vendor: DeviceVendor::Apple,
            name: "Apple M4 Max".into(),
            vram_bytes: 128 << 30,
            unified_memory: true,
            native_f64: false,
            bandwidth_gb_s: Some(546.0),
            bandwidth_tier: BandwidthTier::from_gb_s(546.0),
        };
        assert_eq!(m4_max.bandwidth_tier, BandwidthTier::High);
        assert!(!m4_max.supports_unsteady_l2_dw());
        assert!(m4_max.supports_unsteady_explicit());

        let p2200 = DeviceCapabilities {
            kind: AcceleratorKind::Cuda,
            vendor: DeviceVendor::Nvidia,
            name: "Quadro P2200".into(),
            vram_bytes: 5 << 30,
            unified_memory: false,
            native_f64: true,
            bandwidth_gb_s: Some(200.0),
            bandwidth_tier: BandwidthTier::from_gb_s(200.0),
        };
        assert!(p2200.supports_unsteady_l2_dw());
        assert!(p2200.supports_unsteady_explicit());
    }

    #[test]
    fn memory_budget_enforces_uma_and_discrete_guards() {
        let discrete = DeviceCapabilities {
            kind: AcceleratorKind::Cuda,
            vendor: DeviceVendor::Nvidia,
            name: "Quadro P2200".into(),
            vram_bytes: 5 << 30,
            unified_memory: false,
            native_f64: true,
            bandwidth_gb_s: Some(200.0),
            bandwidth_tier: BandwidthTier::Medium,
        };
        let budget = MemoryBudget::for_device(&discrete);
        // 80% of 5 GiB = 4 GiB; 5 GiB - 512 MiB = 4.5 GiB -> min = 4 GiB.
        assert_eq!(budget.usable_bytes(), 4 << 30);
        assert!(budget.admit(1500 << 20).is_ok());
        assert!(budget.admit((4 << 30) + 1).is_err());

        let uma = DeviceCapabilities {
            kind: AcceleratorKind::Hip,
            vendor: DeviceVendor::Amd,
            name: "Strix Halo".into(),
            vram_bytes: 64 << 30,
            unified_memory: true,
            native_f64: true,
            bandwidth_gb_s: Some(256.0),
            bandwidth_tier: BandwidthTier::Medium,
        };
        let uma_budget = MemoryBudget::for_device(&uma);
        // 50% of 64 GiB = 32 GiB; 64 GiB - 4 GiB = 60 GiB -> min = 32 GiB.
        assert_eq!(uma_budget.usable_bytes(), 32 << 30);
        assert!(uma_budget.admit(32 << 30).is_ok());
        assert!(uma_budget.admit((32 << 30) + 1).is_err());
    }

    #[test]
    fn select_backend_respects_tier_budget_and_fallback() {
        let cpu = CpuFallbackBackend;
        let cuda = MockPlugin {
            descriptor: PluginDescriptor {
                abi_version: ABI_VERSION,
                id: "cuda-dw-l2",
                display_name: "CUDA AmgX DW L2",
                kind: AcceleratorKind::Cuda,
                accuracy_tier: AccuracyTier::L2Parity,
                library_stem: "fast_unsteady_gpu_dw_l2",
            },
            devices: vec![DeviceCapabilities {
                kind: AcceleratorKind::Cuda,
                vendor: DeviceVendor::Nvidia,
                name: "Quadro P2200".into(),
                vram_bytes: 5 << 30,
                unified_memory: false,
                native_f64: true,
                bandwidth_gb_s: Some(200.0),
                bandwidth_tier: BandwidthTier::Medium,
            }],
        };
        let list: [&dyn UnsteadyAccelBackend; 2] = [&cpu, &cuda];

        // L1 strict always stays on CPU.
        let (picked, _) = select_backend(
            &list,
            AcceleratorKind::Auto,
            AccuracyTier::L1Bitwise,
            1 << 30,
        )
        .unwrap();
        assert_eq!(picked.descriptor().kind, AcceleratorKind::Cpu);

        // L2 auto picks CUDA when problem fits in P2200 VRAM.
        let (picked, dev) = select_backend(
            &list,
            AcceleratorKind::Auto,
            AccuracyTier::L2Parity,
            1 << 30,
        )
        .unwrap();
        assert_eq!(picked.descriptor().kind, AcceleratorKind::Cuda);
        assert_eq!(dev.name, "Quadro P2200");

        // L2 auto falls back to CPU when problem exceeds P2200 4 GiB usable VRAM.
        let (picked, _) = select_backend(
            &list,
            AcceleratorKind::Auto,
            AccuracyTier::L2Parity,
            6 << 30,
        )
        .unwrap();
        assert_eq!(picked.descriptor().kind, AcceleratorKind::Cpu);

        // Explicit CUDA request fails cleanly when budget is exceeded.
        assert!(
            select_backend(
                &list,
                AcceleratorKind::Cuda,
                AccuracyTier::L2Parity,
                6 << 30
            )
            .is_err()
        );
    }
}
