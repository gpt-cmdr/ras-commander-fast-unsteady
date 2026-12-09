//! Spatial layout, Hilbert renumbering, warp-coalesced `AoSoA-32` HTAB packing,
//! `Fixed64` volume quantization, and GPU POD buffer descriptors.

use std::fmt;

/// Fixed-point volume quantum scale: `2^16 = 65,536` quanta per cubic foot (`~1.526e-5 ft^3`).
pub const VOLUME_QUANTUM_SCALE: f64 = 65_536.0;
/// Inverse fixed-point volume quantum (`2^-16 ft^3`).
pub const VOLUME_QUANTUM_INV: f64 = 1.0 / VOLUME_QUANTUM_SCALE;
/// US-customary gravitational acceleration (ft/s²), matching `fast-unsteady-2d`.
pub const DEFAULT_GRAVITY_FT_S2: f64 = 32.17405;
/// English-units Manning conversion factor (`0.3048^(1/3)`), matching `fast-unsteady-2d`.
pub const MANNING_ENGLISH_SCALE: f64 = 0.6729843849755062;

/// Sentinel stored in `FaceMeta::cell_a` or `FaceMeta::cell_b` for ghost / external side.
pub const GHOST_CELL: u32 = u32::MAX;

/// Bit flags packed into `Params::flags`.
pub const PARAM_FLAG_USE_VEL: u32 = 1 << 0;
pub const PARAM_FLAG_ENABLE_LIMITER: u32 = 1 << 1;
pub const PARAM_FLAG_RECORD_BC_ACCUM: u32 = 1 << 2;

/// Bit flags packed into `FaceMeta::table_len_flags` (upper 16 bits; lower 16 bits = `n_knots`).
pub const FACE_FLAG_AXIS_Y: u32 = 1 << 16;
pub const FACE_FLAG_IS_BOUNDARY: u32 = 1 << 17;
pub const FACE_FLAG_ORIENT_NEG: u32 = 1 << 18;

/// Boundary condition kind discriminant for `BcTermGpu::kind`.
pub const BC_KIND_CLOSED: u32 = 0;
pub const BC_KIND_FLUX: u32 = 1;
pub const BC_KIND_STAGE: u32 = 2;
pub const BC_KIND_NORMAL_DEPTH: u32 = 3;

/// Compute workgroup size shared across all WGSL compute kernels.
pub const WORKGROUP_SIZE: u32 = 256;
/// Warp width for `AoSoA-32` hydraulic table interleaving.
pub const AOSOA_LANE_WIDTH: usize = 32;

/// External boundary face condition passed to [`crate::WgpuExplicitSolver`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum GpuBoundaryTerm {
    /// Zero-flux solid wall.
    #[default]
    Closed,
    /// Prescribed signed discharge (cfs) in the native face-normal direction (`cells[0] -> cells[1]`).
    Flux { discharge: f64 },
    /// Prescribed external ghost water surface elevation (ft).
    Stage { elevation: f64 },
    /// Manning normal-depth outflow boundary with energy slope `S_0`.
    NormalDepth { energy_slope: f64 },
}

/// Plain POD/slice mesh and subgrid HTAB descriptor transferred into [`crate::WgpuExplicitSolver`].
///
/// Decouples `fast-unsteady-gpu-wgpu` from `fast-unsteady-2d` (no circular dependency).
#[derive(Debug, Clone)]
pub struct GpuMeshInput {
    pub physical_cell_count: usize,
    pub face_count: usize,
    /// Physical cell centroid x-coordinates (length `physical_cell_count`).
    pub cell_center_x: Vec<f64>,
    /// Physical cell centroid y-coordinates (length `physical_cell_count`).
    pub cell_center_y: Vec<f64>,
    /// Physical cell minimum invert elevations in ft (length `physical_cell_count`).
    pub cell_min_elev: Vec<f32>,
    /// Physical cell planar surface areas in ft² (length `physical_cell_count`).
    pub cell_surface_area: Vec<f32>,
    /// Cell volume-elevation HTAB CSR offsets (length `physical_cell_count + 1`).
    pub cell_htab_offsets: Vec<u32>,
    /// Cell volume-elevation HTAB knot elevations in ft.
    pub cell_htab_elev: Vec<f32>,
    /// Cell volume-elevation HTAB knot volumes in ft³.
    pub cell_htab_volume: Vec<f32>,

    /// Face `cells[0]` indices (length `face_count`; `>= physical_cell_count` means ghost).
    pub face_cell_a: Vec<u32>,
    /// Face `cells[1]` indices (length `face_count`; `>= physical_cell_count` means ghost).
    pub face_cell_b: Vec<u32>,
    /// Face lengths in ft (length `face_count`).
    pub face_length: Vec<f32>,
    /// Face minimum invert elevations in ft (length `face_count`).
    pub face_min_elev: Vec<f32>,
    /// Projected normal separation distances between cell centers in ft (length `face_count`).
    pub face_dx: Vec<f64>,
    /// Face unit normal x-components (length `face_count`).
    pub face_normal_x: Vec<f32>,
    /// Face unit normal y-components (length `face_count`).
    pub face_normal_y: Vec<f32>,
    /// Face hydraulic HTAB CSR offsets (length `face_count + 1`).
    pub face_htab_offsets: Vec<u32>,
    /// Face hydraulic HTAB knot elevations in ft.
    pub face_htab_elev: Vec<f32>,
    /// Face hydraulic HTAB knot flow areas in ft².
    pub face_htab_area: Vec<f32>,
    /// Face hydraulic HTAB knot wetted perimeters in ft.
    pub face_htab_perimeter: Vec<f32>,
    /// Face hydraulic HTAB knot Manning's `n` values (SI, scaled by [`MANNING_ENGLISH_SCALE`] on upload).
    pub face_htab_manning_n: Vec<f32>,
}

impl GpuMeshInput {
    pub fn validate(&self) -> Result<(), String> {
        let n = self.physical_cell_count;
        let f = self.face_count;
        if n == 0 {
            return Err("GpuMeshInput: physical_cell_count must be > 0".into());
        }
        if f == 0 {
            return Err("GpuMeshInput: face_count must be > 0".into());
        }
        if self.cell_center_x.len() != n
            || self.cell_center_y.len() != n
            || self.cell_min_elev.len() != n
            || self.cell_surface_area.len() != n
        {
            return Err("GpuMeshInput: per-cell array length mismatch".into());
        }
        if self.cell_htab_offsets.len() != n + 1 {
            return Err(
                "GpuMeshInput: cell_htab_offsets length must be physical_cell_count + 1".into(),
            );
        }
        if self.cell_htab_elev.len() != self.cell_htab_volume.len() {
            return Err("GpuMeshInput: cell_htab_elev/volume length mismatch".into());
        }
        if self.face_cell_a.len() != f
            || self.face_cell_b.len() != f
            || self.face_length.len() != f
            || self.face_min_elev.len() != f
            || self.face_dx.len() != f
            || self.face_normal_x.len() != f
            || self.face_normal_y.len() != f
        {
            return Err("GpuMeshInput: per-face array length mismatch".into());
        }
        if self.face_htab_offsets.len() != f + 1 {
            return Err("GpuMeshInput: face_htab_offsets length must be face_count + 1".into());
        }
        let fk = self.face_htab_elev.len();
        if self.face_htab_area.len() != fk
            || self.face_htab_perimeter.len() != fk
            || self.face_htab_manning_n.len() != fk
        {
            return Err("GpuMeshInput: face HTAB value array length mismatch".into());
        }
        Ok(())
    }
}

/// Configuration for [`crate::WgpuExplicitSolver`].
#[derive(Debug, Clone)]
pub struct GpuSolverConfig {
    /// Gravitational acceleration in ft/s² (default [`DEFAULT_GRAVITY_FT_S2`]).
    pub gravity: f64,
    /// de Almeida (2012) inertial damping factor `theta_stab in (0, 1]` (`1.0` = pure Bates 2010).
    pub theta_stab: f32,
    /// Minimum hydraulic radius (ft) below which a face is treated as dry.
    pub r_min: f32,
    /// Optional uniform Manning's `n` override (SI); `None` uses tabulated per-face roughness.
    pub manning_n_override: Option<f64>,
    /// Enable Hilbert spatial renumbering at upload time (default `true`).
    pub enable_hilbert: bool,
    /// Enable conservative GPU positivity-preserving outflow flux limiter (default `true`).
    pub enable_positivity_limiter: bool,
    /// Enable hardware GPU timestamp queries when supported by the adapter (default `false`).
    pub enable_timestamps: bool,
    /// Optional explicit memory budget override (primarily for tests); `None` uses
    /// `MemoryBudget::for_device(&caps)`.
    pub memory_budget_override: Option<fast_unsteady_accel_abi::MemoryBudget>,
}

impl Default for GpuSolverConfig {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY_FT_S2,
            theta_stab: 1.0,
            r_min: 1e-6,
            manning_n_override: None,
            enable_hilbert: true,
            enable_positivity_limiter: true,
            enable_timestamps: false,
            memory_budget_override: None,
        }
    }
}

impl GpuSolverConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.gravity.is_finite() && self.gravity > 0.0) {
            return Err("GpuSolverConfig::gravity must be finite and > 0".into());
        }
        if !(self.theta_stab.is_finite() && self.theta_stab > 0.0 && self.theta_stab <= 1.0) {
            return Err("GpuSolverConfig::theta_stab must be in (0, 1]".into());
        }
        if !(self.r_min.is_finite() && self.r_min >= 0.0) {
            return Err("GpuSolverConfig::r_min must be finite and >= 0".into());
        }
        if let Some(n) = self.manning_n_override
            && !(n.is_finite() && n > 0.0)
        {
            return Err("GpuSolverConfig::manning_n_override must be finite and > 0".into());
        }
        Ok(())
    }
}

/// Bijective cell and face permutations mapping native HEC-RAS ordering to Hilbert GPU ordering.
#[derive(Debug, Clone)]
pub struct HilbertPermutation {
    pub orig_to_gpu_cell: Vec<u32>,
    pub gpu_to_orig_cell: Vec<usize>,
    pub orig_to_gpu_face: Vec<u32>,
    pub gpu_to_orig_face: Vec<usize>,
}

impl HilbertPermutation {
    /// Build a Hilbert spatial ordering for physical cells and adjacent faces.
    ///
    /// When `enable_hilbert` is `false`, returns the identity permutation.
    pub fn build(
        cell_x: &[f64],
        cell_y: &[f64],
        face_cell_a: &[u32],
        face_cell_b: &[u32],
        enable_hilbert: bool,
    ) -> Self {
        let n_cells = cell_x.len();
        let n_faces = face_cell_a.len();

        let gpu_to_orig_cell: Vec<usize> = if enable_hilbert && n_cells > 1 {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for i in 0..n_cells {
                let x = cell_x[i];
                let y = cell_y[i];
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
            let span_x = (max_x - min_x).max(1e-12);
            let span_y = (max_y - min_y).max(1e-12);
            let side: u32 = 65_536;
            let scale = (side - 1) as f64;
            let mut keyed: Vec<(u64, usize)> = Vec::with_capacity(n_cells);
            for i in 0..n_cells {
                let qx = (((cell_x[i] - min_x) / span_x).clamp(0.0, 1.0) * scale).round() as u32;
                let qy = (((cell_y[i] - min_y) / span_y).clamp(0.0, 1.0) * scale).round() as u32;
                keyed.push((xy_to_hilbert(side, qx, qy), i));
            }
            keyed.sort_unstable();
            keyed.into_iter().map(|(_, orig)| orig).collect()
        } else {
            (0..n_cells).collect()
        };

        let mut orig_to_gpu_cell = vec![0u32; n_cells];
        for (gpu_id, &orig_id) in gpu_to_orig_cell.iter().enumerate() {
            orig_to_gpu_cell[orig_id] = gpu_id as u32;
        }

        let gpu_to_orig_face: Vec<usize> = if enable_hilbert && n_faces > 1 {
            let mut keyed: Vec<(u32, u32, usize)> = Vec::with_capacity(n_faces);
            for orig_f in 0..n_faces {
                let a = face_cell_a[orig_f] as usize;
                let b = face_cell_b[orig_f] as usize;
                let ga = if a < n_cells {
                    orig_to_gpu_cell[a]
                } else {
                    GHOST_CELL
                };
                let gb = if b < n_cells {
                    orig_to_gpu_cell[b]
                } else {
                    GHOST_CELL
                };
                keyed.push((ga.min(gb), ga.max(gb), orig_f));
            }
            keyed.sort_unstable();
            keyed.into_iter().map(|(_, _, orig_f)| orig_f).collect()
        } else {
            (0..n_faces).collect()
        };

        let mut orig_to_gpu_face = vec![0u32; n_faces];
        for (gpu_f, &orig_f) in gpu_to_orig_face.iter().enumerate() {
            orig_to_gpu_face[orig_f] = gpu_f as u32;
        }

        Self {
            orig_to_gpu_cell,
            gpu_to_orig_cell,
            orig_to_gpu_face,
            gpu_to_orig_face,
        }
    }
}

/// Standard 2D Hilbert space-filling curve index `(x, y) -> d` for power-of-two grid `side`.
#[inline]
pub fn xy_to_hilbert(side: u32, mut x: u32, mut y: u32) -> u64 {
    let mut d: u64 = 0;
    let mut s = side >> 1;
    while s > 0 {
        let rx = u32::from((x & s) != 0);
        let ry = u32::from((y & s) != 0);
        d += u64::from(s) * u64::from(s) * u64::from((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = s.wrapping_sub(1).wrapping_sub(x);
                y = s.wrapping_sub(1).wrapping_sub(y);
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

/// Result of per-warp `AoSoA-32` HTAB packing.
#[derive(Debug, Clone)]
pub struct AoSoA32Packed<T> {
    /// Flat warp-interleaved array: knot `k` of entity `e` lives at `entity_bases[e] + (k << 5)`.
    pub data: Vec<T>,
    /// Per-entity base index (`warp_offset[e >> 5] + (e & 31)`).
    pub entity_bases: Vec<u32>,
    /// Per-entity valid knot count (`>= 2`).
    pub entity_lens: Vec<u32>,
}

/// Pack variable-length per-entity knot slices into warp-coalesced `AoSoA-32` storage.
///
/// Within each 32-entity warp `w`, all 32 lanes share stride `warp_max_knots[w]` so warp reads of
/// knot `k` hit a single contiguous cache line (`warp_offset[w] + k * 32 + lane`). Entities with
/// fewer knots than their warp's max are padded with their last knot value.
pub fn pack_aosoa32_warps<T: Copy + Default>(entities: &[Vec<T>]) -> AoSoA32Packed<T> {
    let n = entities.len();
    let n_warps = n.div_ceil(AOSOA_LANE_WIDTH);
    let mut warp_k = Vec::with_capacity(n_warps);
    let mut total_slots = 0usize;
    for w in 0..n_warps {
        let start = w * AOSOA_LANE_WIDTH;
        let end = (start + AOSOA_LANE_WIDTH).min(n);
        let max_k = entities[start..end]
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(2)
            .max(2);
        warp_k.push(max_k);
        total_slots += max_k * AOSOA_LANE_WIDTH;
    }

    let mut data = vec![T::default(); total_slots.max(AOSOA_LANE_WIDTH * 2)];
    let mut entity_bases = vec![0u32; n];
    let mut entity_lens = vec![0u32; n];

    let mut warp_offset = 0usize;
    for (w, &max_k) in warp_k.iter().enumerate() {
        let start = w * AOSOA_LANE_WIDTH;
        let end = (start + AOSOA_LANE_WIDTH).min(n);
        for (lane, e) in (start..end).enumerate() {
            let base = warp_offset + lane;
            entity_bases[e] = base as u32;
            let src = &entities[e];
            entity_lens[e] = src.len() as u32;
            let last = src.last().copied().unwrap_or_default();
            for k in 0..max_k {
                let val = if k < src.len() { src[k] } else { last };
                data[base + (k << 5)] = val;
            }
        }
        warp_offset += max_k * AOSOA_LANE_WIDTH;
    }

    AoSoA32Packed {
        data,
        entity_bases,
        entity_lens,
    }
}

/// Convert a non-negative volume in ft³ into `Fixed64` (`[lo, hi]`, `2^-16 ft^3` quantum).
#[inline]
pub fn volume_ft3_to_fixed64(volume_ft3: f64) -> [u32; 2] {
    if !volume_ft3.is_finite() || volume_ft3 <= 0.0 {
        return [0, 0];
    }
    let q = (volume_ft3 * VOLUME_QUANTUM_SCALE).round() as u64;
    [q as u32, (q >> 32) as u32]
}

/// Convert a `Fixed64` (`[lo, hi]`) volume quantum pair back into `u64` quanta.
#[inline]
pub const fn fixed64_to_u64(v: [u32; 2]) -> u64 {
    (v[0] as u64) | ((v[1] as u64) << 32)
}

/// Convert a `Fixed64` (`[lo, hi]`) volume quantum pair back into ft³.
#[inline]
pub fn fixed64_to_volume_ft3(v: [u32; 2]) -> f64 {
    fixed64_to_u64(v) as f64 * VOLUME_QUANTUM_INV
}

/// Quantize a single-substep flux or source magnitude using the exact same `floor(mag * dt * 2^16)`
/// rule used by the WGSL `Fixed64` kernels, returning exact `u64` quanta.
#[inline]
pub fn rate_to_substep_quanta_u64(rate_cfs: f32, dt: f32) -> u64 {
    let scale = dt * (VOLUME_QUANTUM_SCALE as f32);
    let mag = (rate_cfs.abs() * scale).floor();
    if !mag.is_finite() || mag <= 0.0 {
        return 0;
    }
    let hi_f = (mag * 2.328_306_4e-10_f32).floor();
    let hi = hi_f as u32;
    let rem = (mag - hi_f * 4_294_967_296.0_f32).max(0.0);
    let lo = rem as u32;
    (lo as u64) | ((hi as u64) << 32)
}

/// Pack 1-byte `u8` segment hints (4 per `u32` word) for GPU upload.
pub fn pack_u8_hints(hints: &[u8]) -> Vec<u32> {
    let words = hints.len().div_ceil(4).max(1);
    let mut out = vec![0u32; words];
    for (i, &h) in hints.iter().enumerate() {
        out[i >> 2] |= u32::from(h) << ((i & 3) * 8);
    }
    out
}

/// Uniform parameters struct matching WGSL `Params` (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ParamsGpu {
    pub n_cells: u32,
    pub n_faces: u32,
    pub dt: f32,
    pub g: f32,
    pub theta_stab: f32,
    pub r_min: f32,
    pub flags: u32,
    pub n_bc_faces: u32,
}

/// Per-face static metadata struct matching WGSL `FaceMeta` (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct FaceMetaGpu {
    pub cell_a: u32,
    pub cell_b: u32,
    pub inv_dx: f32,
    pub length: f32,
    pub z_min_rel: f32,
    pub table_base: u32,
    pub table_len_flags: u32,
    pub bc_index: u32,
}

/// Per-cell static metadata struct matching WGSL `CellMeta` (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CellMetaGpu {
    pub z_min_rel: f32,
    pub a_surf: f32,
    pub face_offset: u32,
    pub face_count: u32,
    pub table_base: u32,
    pub table_len: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Per-boundary-face forcing struct matching WGSL `BcTermGpu` (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct BcTermGpu {
    pub kind: u32,
    pub value: f32,
}

/// Diagnostic report returned by [`crate::WgpuExplicitSolver::step_batch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuBatchReport {
    pub steps_executed: usize,
    pub dt: f64,
    /// Wall-clock duration of GPU submission + completion (seconds).
    pub wall_seconds: f64,
    /// Hardware GPU compute duration from timestamp queries, when enabled and supported.
    pub gpu_timestamp_seconds: Option<f64>,
    /// Exact total boundary inflow volume over the batch in ft³ (`Fixed64` quanta).
    pub bc_inflow_volume_ft3: f64,
    /// Exact total boundary outflow volume over the batch in ft³ (`Fixed64` quanta).
    pub bc_outflow_volume_ft3: f64,
    /// Exact total cell-source volume added over the batch in ft³ (`Fixed64` quanta).
    pub source_volume_ft3: f64,
    /// Exact net inflow (source + bc_in - bc_out) in `Fixed64` quanta (signed).
    pub net_inflow_quanta: i128,
}

/// Summary of the selected GPU adapter and allocated VRAM.
#[derive(Debug, Clone)]
pub struct GpuSolverInfo {
    pub adapter_name: String,
    pub backend_name: String,
    pub vram_bytes: u64,
    pub usable_budget_bytes: u64,
    pub native_f64: bool,
    pub timestamps_enabled: bool,
    pub hilbert_enabled: bool,
    pub positivity_limiter_enabled: bool,
    pub physical_cells: usize,
    pub faces: usize,
    pub boundary_faces: usize,
    pub datum_ft: f64,
}

impl fmt::Display for GpuSolverInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}) — {:.1} MiB VRAM ({} cells, {} faces, {} bc faces)",
            self.adapter_name,
            self.backend_name,
            self.vram_bytes as f64 / (1024.0 * 1024.0),
            self.physical_cells,
            self.faces,
            self.boundary_faces,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_permutation_is_exact_bijection() {
        let nx = 17usize;
        let ny = 13usize;
        let n = nx * ny;
        let mut cx = Vec::with_capacity(n);
        let mut cy = Vec::with_capacity(n);
        for j in 0..ny {
            for i in 0..nx {
                cx.push(i as f64 * 50.0 + 25.0);
                cy.push(j as f64 * 50.0 + 25.0);
            }
        }
        let mut fa = Vec::new();
        let mut fb = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let c = (j * nx + i) as u32;
                if i + 1 < nx {
                    fa.push(c);
                    fb.push(c + 1);
                }
                if j + 1 < ny {
                    fa.push(c);
                    fb.push(c + nx as u32);
                }
            }
        }
        // Add a ghost boundary face too.
        fa.push(0);
        fb.push(n as u32);

        let perm = HilbertPermutation::build(&cx, &cy, &fa, &fb, true);
        assert_eq!(perm.orig_to_gpu_cell.len(), n);
        assert_eq!(perm.gpu_to_orig_cell.len(), n);
        for orig in 0..n {
            let gpu = perm.orig_to_gpu_cell[orig] as usize;
            assert_eq!(perm.gpu_to_orig_cell[gpu], orig);
        }
        let nf = fa.len();
        for orig in 0..nf {
            let gpu = perm.orig_to_gpu_face[orig] as usize;
            assert_eq!(perm.gpu_to_orig_face[gpu], orig);
        }
        // Verify ordering actually differs from trivial identity.
        assert!(
            perm.gpu_to_orig_cell
                .iter()
                .enumerate()
                .any(|(i, &o)| i != o)
        );
    }

    #[test]
    fn aosoa32_warp_packing_preserves_variable_knot_curves() {
        let n_entities = 70usize; // 3 warps: 32 + 32 + 6
        let mut curves: Vec<Vec<[f32; 2]>> = Vec::with_capacity(n_entities);
        for e in 0..n_entities {
            let k_len = if e < 32 {
                3 + (e % 5)
            } else if e < 64 {
                10 + (e % 4)
            } else {
                2 + (e % 3)
            };
            let mut c = Vec::with_capacity(k_len);
            for k in 0..k_len {
                c.push([k as f32 * 0.5, (e * 100 + k) as f32]);
            }
            curves.push(c);
        }

        let packed = pack_aosoa32_warps(&curves);
        for (e, curve) in curves.iter().enumerate() {
            assert_eq!(packed.entity_lens[e] as usize, curve.len());
            let base = packed.entity_bases[e] as usize;
            // Verify warp coalescing: adjacent entities within the same warp sit 1 slot apart!
            if e % 32 != 0 {
                assert_eq!(base, packed.entity_bases[e - 1] as usize + 1);
            }
            for (k, &expected) in curve.iter().enumerate() {
                assert_eq!(packed.data[base + (k << 5)], expected);
            }
        }
    }

    #[test]
    fn fixed64_quantum_roundtrip_and_cancellation() {
        let v = 12_345_678.25_f64;
        let f64_pair = volume_ft3_to_fixed64(v);
        assert_eq!(fixed64_to_volume_ft3(f64_pair), v);

        // Large volume > 2^32 quanta (~65,536 ft^3) exercises both lo and hi words.
        let big = 987_654_321.5_f64;
        let big_pair = volume_ft3_to_fixed64(big);
        assert!(big_pair[1] > 0);
        assert!((fixed64_to_volume_ft3(big_pair) - big).abs() < VOLUME_QUANTUM_INV);

        // Exact rate quantization matches u64 floor.
        let q = rate_to_substep_quanta_u64(125.5_f32, 0.25_f32);
        assert_eq!(q, (125.5_f64 * 0.25_f64 * 65536.0_f64).floor() as u64);
    }

    #[test]
    fn gpu_struct_sizes_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<ParamsGpu>(), 32);
        assert_eq!(std::mem::size_of::<FaceMetaGpu>(), 32);
        assert_eq!(std::mem::size_of::<CellMetaGpu>(), 32);
        assert_eq!(std::mem::size_of::<BcTermGpu>(), 8);
    }
}
